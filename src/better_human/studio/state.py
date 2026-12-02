"""Mutable session hub shared by every HumanStudio layer and editor.

`StudioSession` owns the current body, its configuration `q`, the active segmentation
and frame set, and the derived FK caches (world joint poses, posed vertices). It
recomputes those caches whenever the pose or the shape changes. It then notifies
subscribers with a change `kind`, so layers can update incrementally. It never imports
viser: it is the pure-state boundary between the viser front end (`app.py`) and the
deformation core.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, final

import torch
from better_robot.exceptions import ArgumentError

import better_human as bh
from better_human.mass import PartTopology, segment_vertices

from .posing import JointHandle, apply_local_rotation, joint_handles

# Change kinds broadcast to subscribers: "pose", "shape", "body", "segmentation" or
# "frames".
ChangeKind = str


@final
class FrameEntry(NamedTuple):
    """A named frame: an anchor vertex and an optional parent-joint override.

    Attributes:
        vertex: The anchor vertex.
        joint: Native joint index that overrides the default parent (the one
            `HumanModel.from_spec(contact_frames=...)` picks). None selects that
            default.
    """

    vertex: int
    joint: int | None = None


def contact_frames(
    frame_set: Mapping[str, FrameEntry], joint_names: Sequence[str]
) -> dict[str, tuple[int, str | None]]:
    """Convert a frame set into the form that `HumanModel.from_spec` takes.

    Args:
        frame_set: The studio's frames, by name.
        joint_names: Native joint names.

    Returns:
        (vertex, joint name or None) of each frame, by name: the `contact_frames`
        argument of `HumanModel.from_spec`.
    """
    return {
        name: (entry.vertex, None if entry.joint is None else joint_names[entry.joint])
        for name, entry in frame_set.items()
    }


def _part_representatives(
    part_ids: torch.Tensor, num_parts: int, vertex_native_joints: torch.Tensor
) -> list[int]:
    """Return the dominant native joint index for each part label."""
    representatives: list[int] = []
    for part in range(num_parts):
        members = vertex_native_joints[part_ids == part]
        representative = 0 if members.numel() == 0 else int(members.mode().values)
        representatives.append(representative)
    return representatives


def compact_segmentation(
    faces: torch.Tensor,
    part_ids: torch.Tensor,
    part_names: tuple[str, ...],
) -> tuple[torch.Tensor, tuple[str, ...]]:
    """Drop parts that own no majority face, so a closed topology can be built.

    `better_human.mass.PartTopology.from_part_ids` requires every part index to win
    the majority of at least one face. A user may add a part before painting it.
    Remapping dropped parts to -1 can flip a tiebreaker face's majority, so this
    iterates to a fixed point. It keeps only the parts that are the majority of some
    face under the current labeling, compacts their indices to 0..K-1 (everything
    else -1), and repeats until stable.

    Args:
        faces: The mesh faces.
        part_ids: (V,) part index of each vertex.
        part_names: The name of each part index.

    Returns:
        The compacted (V,) part ids and the kept part names, aligned by index.
    """
    ids = part_ids.clone()
    names = list(part_names)

    while True:
        # The parts that win some face under the current labeling.
        num_parts = len(names)
        face_parts = PartTopology.face_parts(faces, ids)
        present = sorted(
            {
                int(part)
                for part in face_parts.unique().tolist()
                if 0 <= part < num_parts
            }
        )
        if len(present) == num_parts:
            return ids, tuple(names)

        # Compact the kept parts to 0..K-1, and every other vertex to -1.
        compacted = torch.full_like(ids, -1)
        for new_index, original in enumerate(present):
            compacted[ids == original] = new_index
        ids = compacted
        names = [names[original] for original in present]


@final
class StudioSession:
    """The single mutable hub that the studio front end reads and mutates."""

    def __init__(
        self,
        body: bh.HumanModel,
        model_key: str,
        frame_set: dict[str, FrameEntry] | None = None,
    ) -> None:
        # The one studio lock: every GUI callback, the gizmo worker and each mutation
        # run under it (re-entrant: nested calls).
        self.lock = threading.RLock()
        self._subscribers: list[Callable[[ChangeKind], None]] = []
        self.load_body(body, model_key, frame_set, notify=False)

    # -- lifecycle -----------------------------------------------------------

    def load_body(
        self,
        body: bh.HumanModel,
        model_key: str,
        frame_set: dict[str, FrameEntry] | None = None,
        *,
        notify: bool = True,
    ) -> None:
        """Swap in a freshly loaded body and reset pose, shape, and selections.

        Args:
            body: The body.
            model_key: The key of the body's mesh topology.
            frame_set: The frames to place on the body, by name. None places none.
            notify: Whether to notify a body change.
        """
        with self.lock:
            self.body = body
            self.model_key = model_key

            # The zero shape, baked.
            self.shape = {
                name: torch.zeros(width, dtype=body.spec.dtype, device=body.spec.device)
                for name, width in body.spec.identity_groups.items()
            }
            identity = body.bake(**self.shape)
            self.handles = joint_handles(identity)

            # The strongest-weighted native skin joint of each vertex, (V,).
            self.vertex_native_joints = segment_vertices(
                body.spec.skin_weights, body.spec.skin_indices
            )
            self._reset_default_segmentation()
            self.frame_set = dict(frame_set) if frame_set else {}

            self._recompute(identity, identity.model.q_neutral.clone())
            if notify:
                self._notify("body")

    def _reset_default_segmentation(self) -> None:
        """Install the argmax segmentation with joint-derived part names."""
        part_ids = self.body.spec.parts.ids.clone().to(torch.long)
        num_parts = int(part_ids.max()) + 1
        representatives = _part_representatives(
            part_ids, num_parts, self.vertex_native_joints
        )

        # Name each part after its dominant native joint.
        joint_names = self.body.spec.joint_names
        self.part_ids = part_ids
        self.part_names = tuple(joint_names[rep] for rep in representatives)

    def _recompute(self, identity: bh.Identity, q: torch.Tensor) -> None:
        """Install an identity posed at `q`, with its state, vertices and poses.

        The poses are the native world joint poses (J, 7) and the frame poses (F, 7),
        and the vertices are (V, 3). Everything is computed before anything is
        assigned, so an edit the body refuses leaves the session unchanged.

        Args:
            identity: The baked subject.
            q: (nq,) configuration.
        """
        state = identity.forward(q)
        vertices, joint_poses = state.vertices, state.joint_poses
        frame_poses = state.contact_frame_poses(
            contact_frames(self.frame_set, self.body.spec.joint_names)
        )

        self.identity: bh.Identity = identity
        self.q = q
        self.state: bh.HumanState = state
        self.vertices, self.joint_poses, self.frame_poses = (
            vertices,
            joint_poses,
            frame_poses,
        )

    # -- pose ----------------------------------------------------------------

    def set_q(self, q: torch.Tensor) -> None:
        """Set the configuration, recompute caches, and notify a pose change.

        Args:
            q: (nq,) configuration, converted to the session's dtype and device.
        """
        with self.lock:
            self._recompute(
                self.identity, q.to(dtype=self.q.dtype, device=self.q.device)
            )
            self._notify("pose")

    def rotate_joint(
        self, handle: JointHandle, world_old: torch.Tensor, world_new: torch.Tensor
    ) -> None:
        """Apply a gizmo world-rotation edit to one joint's local `q` slots.

        Args:
            handle: The joint's handle.
            world_old: (7,) world pose of the joint before the edit.
            world_new: (7,) world pose of the joint after the edit.
        """
        with self.lock:
            self.set_q(apply_local_rotation(self.q, handle, world_old, world_new))

    def move_root(
        self, handle: JointHandle, world_old: torch.Tensor, world_new: torch.Tensor
    ) -> None:
        """Move the free-flyer root by the gizmo's world delta.

        The delta moves both the position and the rotation. The reported root frame can
        sit at a fixed offset from the free flyer (MHR's pelvis height, SOMA's T-pose
        Hips orientation). So `q` is nudged by the delta rather than overwritten: the
        translation delta is added to the position, and `apply_local_rotation` turns
        the quaternion.

        Args:
            handle: The root's handle.
            world_old: (7,) world pose of the root before the edit.
            world_new: (7,) world pose of the root after the edit.

        Raises:
            ArgumentError: A handle that is not a free flyer.
        """
        if handle.kind != "free_flyer":
            raise ArgumentError(
                f"move_root requires a free_flyer handle, got {handle.kind!r}"
            )

        with self.lock:
            q = apply_local_rotation(self.q, handle, world_old, world_new)
            start = handle.idx_q
            q[start : start + 3] = q[start : start + 3] + (
                world_new[:3] - world_old[:3]
            )
            self.set_q(q)

    def reset_pose(self) -> None:
        """Return the configuration to the model neutral pose."""
        self.set_q(self.identity.model.q_neutral.clone())

    # -- shape ---------------------------------------------------------------

    def set_shape(self, **groups: torch.Tensor) -> None:
        """Re-bake the identity with new identity groups and notify a shape change.

        Args:
            **groups: (n,) coefficients of each identity group, by group name.
        """
        with self.lock:
            shape = {**self.shape, **groups}
            self._recompute(self.body.bake(**shape), self.q)
            self.shape = shape
            self._notify("shape")

    def shape_tensor(self, group: str, values: list[float]) -> torch.Tensor:
        """Build a validated tensor for a named shape group from slider values.

        Args:
            group: Shape-group name. Its declared width bounds `values`.
            values: One coefficient per group slider.

        Returns:
            (width,) tensor in the body's dtype and device.

        Raises:
            ArgumentError: A number of values other than the group's width.
        """
        width = self.body.spec.identity_groups[group]
        if len(values) != width:
            raise ArgumentError(
                f"shape group {group!r} expects {width} values, got {len(values)}"
            )

        return torch.tensor(
            values, dtype=self.body.spec.dtype, device=self.body.spec.device
        )

    @property
    def total_mass(self) -> float | None:
        """The baked identity's total mass in kilograms.

        None when the identity carries no part inertias.
        """
        if not self.identity.has_mass:
            return None
        return float(self.identity.model.body_inertias[..., 0].sum())

    # -- segmentation and frames --------------------------------------------

    def set_segmentation(
        self, part_names: tuple[str, ...], part_ids: torch.Tensor
    ) -> None:
        """Install a new active segmentation and notify a segmentation change.

        Args:
            part_names: The name of each part index.
            part_ids: (V,) part index of each vertex, -1 for unassigned.
        """
        with self.lock:
            self.part_names = part_names
            self.part_ids = part_ids.to(dtype=torch.long, device=self.q.device)
            self._notify("segmentation")

    def reset_segmentation(self) -> None:
        """Restore the argmax segmentation and notify a segmentation change."""
        with self.lock:
            self._reset_default_segmentation()
            self._notify("segmentation")

    def set_frame_set(self, frame_set: dict[str, FrameEntry]) -> None:
        """Install a new active frame set and notify a frames change.

        A frame set the body refuses (MHR and SOMA take none) raises before anything
        changes.

        Args:
            frame_set: The frames, by name.
        """
        with self.lock:
            poses = self.state.contact_frame_poses(
                contact_frames(frame_set, self.body.spec.joint_names)
            )
            self.frame_set = dict(frame_set)
            self.frame_poses = poses
            self._notify("frames")

    def set_frame_joint(self, name: str, joint: int | None) -> None:
        """Override one frame's parent native joint index.

        Args:
            name: The frame's name. An unknown name changes nothing.
            joint: Native joint index, or None to clear the override.
        """
        with self.lock:
            entry = self.frame_set.get(name)
            if entry is None:
                return
            self.set_frame_set(
                {**self.frame_set, name: FrameEntry(entry.vertex, joint)}
            )

    # -- subscription --------------------------------------------------------

    def subscribe(self, callback: Callable[[ChangeKind], None]) -> None:
        """Register a callback invoked with the change kind after every update."""
        self._subscribers.append(callback)

    def _notify(self, kind: ChangeKind) -> None:
        for callback in self._subscribers:
            callback(kind)
