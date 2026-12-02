"""The studio's scene on the BetterRobot viewer.

The scene holds the body in one of three colour modes, the native skeleton with the
selected joint, the authored frames, the edit overlay and a ground under the feet.

Every layer draws exact vertices (no skinned mesh), so a body swap replaces plain
meshes only. Each group of layers has its own tag, so the viewer's Layers section shows
and hides it.
"""

from __future__ import annotations

import colorsys
from typing import Any, Literal, final

import numpy as np
import torch
from better_robot.exceptions import ArgumentError
from better_robot.lie import se3
from better_robot.viewer import (
    FramesLayer,
    GroundLayer,
    Layer,
    MeshLayer,
    MeshSpec,
    PointsLayer,
    RigidMeshLayer,
    SpheresLayer,
    Theme,
)

from better_human.mass import PartTopology
from better_human.viz import HUMAN_THEME, HumanView, mesh_layer

from .state import ChangeKind, StudioSession, compact_segmentation

MeshMode = Literal["skin", "segmentation", "parts"]
# The tag of every layer. The viewer's Layers section has one checkbox per tag but the
# ground's.
TAGS = {
    "mesh": "body",
    "joints": "skeleton",
    "bones": "skeleton",
    "frames": "frames",
    "selected": "selection",
    "edit": "selection",
    "ground": "ground",
}
_UNASSIGNED = (0.55, 0.55, 0.55)
_HIGHLIGHT = (1.0, 0.78, 0.16)
# The selected joint's sphere over the joint radius, so it covers the joint's own.
_HIGHLIGHT_SCALE = 1.6
_IDENTITY = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], np.float32)


def part_colors(num_parts: int) -> np.ndarray:
    """Return well-spread RGB colours in [0, 1].

    Args:
        num_parts: The number of colours, P.

    Returns:
        (P, 3) colours.
    """
    # Hues step by the golden ratio, so that consecutive parts get distant hues.
    return np.array(
        [colorsys.hsv_to_rgb((0.61803 * p) % 1.0, 0.55, 0.9) for p in range(num_parts)],
        np.float32,
    )


def frame_poses(session: StudioSession) -> np.ndarray:
    """Return the authored frames as poses, as the model's contact frames.

    Returns:
        (1, F, 7) poses, in the order of `session.frame_set`.
    """
    poses = session.frame_poses.detach().cpu().numpy()
    return poses.astype(np.float32).reshape(1, -1, 7)


def vertex_colors(session: StudioSession) -> np.ndarray:
    """Colour each vertex by its part, grey when it has none.

    Returns:
        (V, 3) colours.
    """
    palette = part_colors(len(session.part_names))
    colors = np.concatenate([palette, np.float32([_UNASSIGNED])])

    # A part id out of range takes index -1, the grey.
    ids = session.part_ids.cpu().numpy()
    return colors[np.where((ids >= 0) & (ids < len(session.part_names)), ids, -1)]


def part_meshes(
    session: StudioSession, rest_vertices: torch.Tensor
) -> tuple[list[tuple[int, np.ndarray, np.ndarray, np.ndarray]], bool]:
    """Cut the rest vertices into one mesh per part, all closed or all open.

    Closed meshes (`PartTopology.from_part_ids` on the compacted segmentation) append
    cap vertices after the n0 mesh vertices. If any part does not close (a part
    without faces, an unwalkable seam), every part draws as an open submesh of the
    labels as painted. Build bodies reports the reason.

    Args:
        rest_vertices: (V, 3) vertices to cut.

    Returns:
        The meshes and whether they are closed. Each mesh is (part, mesh vertex ids
        (n0,), vertices (n, 3), faces (f, 3)), and `part` indexes
        `session.part_names`.
    """
    faces = session.body.spec.faces
    ids, names = compact_segmentation(faces, session.part_ids, session.part_names)
    kept = [session.part_names.index(name) for name in names]

    try:
        topology = PartTopology.from_part_ids(faces, ids, num_parts=len(names))
        meshes = topology.meshes(rest_vertices)
    except ArgumentError:
        # The parts do not close: open submeshes of the labels as painted.
        labels = PartTopology.face_parts(faces, session.part_ids)
        face_parts = labels.cpu().numpy()
        faces_np, rest_np = faces.cpu().numpy(), rest_vertices.detach().cpu().numpy()

        open_meshes = []
        for part in range(len(session.part_names)):
            part_faces = faces_np[face_parts == part]
            if len(part_faces):
                used, local_faces = np.unique(part_faces, return_inverse=True)
                open_meshes.append(
                    (part, used, rest_np[used], local_faces.reshape(-1, 3))
                )
        return open_meshes, False

    closed_meshes = [
        (
            kept[p],
            used.cpu().numpy(),
            vertices.detach().cpu().numpy(),
            part_faces.cpu().numpy(),
        )
        for p, (used, (vertices, part_faces)) in enumerate(
            zip(topology.vertex_ids, meshes, strict=True)
        )
    ]
    return closed_meshes, True


@final
class StudioLayers:
    """The studio's layers, kept in sync with `session`.

    The layers are `mesh` (the body in colour `mode`), `joints`, `bones` and `selected`
    (the native skeleton and the selected joint), `frames`, `edit` (the vertices an
    editor marks) and `ground`, each under its tag of `TAGS`.

    Mode "skin" draws the exact mesh in the theme's body colour. Mode "segmentation"
    draws the exact mesh with each vertex in its part's colour (opaque). Mode "parts"
    draws closed part meshes riding each part's dominant native joint, pushed apart
    from the joints' centre by `explode`. A change of mode, segmentation, frame count
    or body replaces a layer, and a pose change writes the arrays in place. The layers
    bring their own ground: build `viewer` with `ground=False`.
    """

    def __init__(
        self, viewer: Any, session: StudioSession, *, theme: Theme = HUMAN_THEME
    ) -> None:
        self.viewer = viewer
        self.session = session
        self.theme = theme

        # What the layers draw. The set_* methods change it.
        self.mode: MeshMode = "skin"
        self.opacity = 1.0
        self.radius = 0.015
        self.explode = 0.0
        # Whether the parts mode draws closed meshes (`part_meshes`).
        self.closed = False
        self.highlight: int | None = None
        self.edit_vertices = np.zeros(0, dtype=np.int64)
        # (joint, local centre) of each part.
        self._parts: tuple[list[int], np.ndarray] = ([], np.zeros((0, 3), np.float32))

        self.layers: dict[str, Layer] = self._layers()
        for name, layer in self.layers.items():
            viewer.add(layer, tags=TAGS[name])
        session.subscribe(self._on_change)

    mesh = property(lambda self: self.layers["mesh"])
    joints = property(lambda self: self.layers["joints"])
    bones = property(lambda self: self.layers["bones"])
    selected = property(lambda self: self.layers["selected"])
    frames = property(lambda self: self.layers["frames"])
    edit = property(lambda self: self.layers["edit"])

    def _layers(self) -> dict[str, Layer]:
        """Build every layer from the session.

        `skeleton` is the view of the joints and bones that a pose moves.
        """
        self.skeleton = HumanView(self.session.state, mesh=None, theme=self.theme)
        joints, bones = self.skeleton
        joints.radii[...] = self.radius

        return {
            "mesh": self._mesh(),
            "joints": joints,
            "bones": bones,
            "selected": SpheresLayer(
                "selected",
                self._selected_center(),
                radii=self._selected_radius(),
                colors=_HIGHLIGHT,
                opacity=1.0,
            ),
            "frames": FramesLayer(
                "frames", frame_poses(self.session), axes_length=0.04
            ),
            "edit": PointsLayer(
                "edit", [self._edit_points()], colors=(1.0, 0.3, 0.2), point_size=0.012
            ),
            "ground": GroundLayer(height=self._floor()),
        }

    def _mesh(self) -> MeshLayer | RigidMeshLayer:
        state = self.session.state
        if self.mode == "skin":
            return mesh_layer(state, color=self.theme.hues[0], opacity=self.opacity)
        if self.mode == "segmentation":
            return mesh_layer(state, colors=vertex_colors(self.session))

        # Parts mode: the part meshes of the body at its neutral configuration.
        identity = self.session.identity
        rest = identity.forward(identity.model.q_neutral)
        rest_poses = rest.joint_poses.detach().cpu()
        vertex_joints = self.session.vertex_native_joints.cpu().numpy()
        colors = part_colors(len(self.session.part_names))
        rest_vertices = rest.vertices.detach().cpu()
        meshes, self.closed = part_meshes(self.session, rest_vertices)

        # Each part rides its dominant native joint, in that joint's rest frame.
        specs, joints, centres = [], [], []
        for part, used, vertices, faces in meshes:
            counts = np.bincount(vertex_joints[used])
            joint = int(counts.argmax())
            joint_inverse = se3.inverse(rest_poses[joint])
            part_vertices = torch.from_numpy(vertices).to(rest_poses)
            local = se3.act(joint_inverse, part_vertices).numpy()

            spec = MeshSpec(
                local.astype(np.float32),
                faces.astype(np.uint32),
                body=len(specs),
                origin=_IDENTITY,
                color=tuple(colors[part].tolist()),
            )
            specs.append(spec)
            joints.append(joint)
            centres.append(local.mean(axis=0))

        self._parts = joints, np.asarray(centres, np.float32).reshape(-1, 3)
        return RigidMeshLayer(
            "mesh", specs, body_poses=self._part_poses(), opacity=self.opacity
        )

    def _part_poses(self) -> np.ndarray:
        """Return each part's joint pose, moved by `explode` times an offset.

        The offset is the one of the part's centre from the centre of the joints.

        Returns:
            (1, P, 7) poses.
        """
        joints, centres = self._parts
        poses = self.session.joint_poses.detach().cpu()
        world = poses[joints].clone()

        part_centres = torch.from_numpy(centres).to(world)
        world_centres = se3.act(world, part_centres)
        offsets = world_centres - poses[:, :3].mean(dim=0)
        world[:, :3] += self.explode * offsets
        return world.numpy().astype(np.float32)[None]

    def _floor(self) -> float:
        """Return the body's lowest point at `q_neutral`, where the ground goes.

        The families stand there.
        """
        identity = self.session.identity
        neutral = identity.forward(identity.model.q_neutral)
        return float(neutral.vertices[..., 1].min())

    def _selected_center(self) -> np.ndarray:
        joint = 0 if self.highlight is None else self.highlight
        center = self.session.joint_poses[joint, :3].detach().cpu().numpy()
        return center.reshape(1, 1, 3)

    def _selected_radius(self) -> np.ndarray:
        # A zero radius hides the sphere.
        return np.float32(
            [0.0 if self.highlight is None else _HIGHLIGHT_SCALE * self.radius]
        )

    def _edit_points(self) -> np.ndarray:
        vertices = self.session.vertices.detach().cpu().numpy()
        return vertices[self.edit_vertices]

    def _replace(self, name: str, layer: Layer) -> None:
        # The new layer takes the old one's tag, place and visibility.
        self.viewer.replace(self.layers[name], layer)
        self.layers[name] = layer

    def set_mode(self, mode: MeshMode) -> None:
        """Draw the body in a colour mode.

        Args:
            mode: "skin", "segmentation" or "parts".

        Raises:
            ArgumentError: Another mode.
        """
        if mode not in ("skin", "segmentation", "parts"):
            raise ArgumentError(
                f"mode must be 'skin', 'segmentation' or 'parts', got {mode!r}"
            )

        self.mode = mode
        self._replace("mesh", self._mesh())

    def set_highlight(self, joint: int | None) -> None:
        """Mark a native joint with the highlight sphere.

        Args:
            joint: Native joint index, or None to hide the sphere.
        """
        self.highlight = joint
        self.selected.centers[...] = self._selected_center()
        self.selected.radii[...] = self._selected_radius()
        self.selected.redraw()

    def set_opacity(self, opacity: float) -> None:
        """Set the body opacity.

        The segmentation mode stays opaque.

        Args:
            opacity: Opacity in (0, 1].

        Raises:
            ArgumentError: An opacity outside (0, 1].
        """
        self.opacity = opacity
        self.mesh.set_opacity(opacity)

    def set_radius(self, radius: float) -> None:
        """Set the radius of the skeleton's joints.

        Args:
            radius: Joint radius in metres.
        """
        self.radius = radius
        self.joints.radii[...] = radius
        self.selected.radii[...] = self._selected_radius()
        self.viewer.show()

    def set_explode(self, explode: float) -> None:
        """Set the explode factor of the parts mode.

        Args:
            explode: How far the parts move apart. 0 keeps them assembled.
        """
        self.explode = explode
        if self.mode == "parts":
            self.mesh.body_poses[...] = self._part_poses()
            self.mesh.redraw()

    def set_edit_vertices(self, vertex_ids: np.ndarray) -> None:
        """Mark vertices in the edit overlay.

        Args:
            vertex_ids: (N,) vertex indices. An empty array hides the overlay.
        """
        self.edit_vertices = np.asarray(vertex_ids, dtype=np.int64)
        layer = PointsLayer(
            "edit", [self._edit_points()], colors=(1.0, 0.3, 0.2), point_size=0.012
        )
        self._replace("edit", layer)

    def refresh_frames(self) -> None:
        """Redraw the authored frames from `session.frame_set`.

        A changed frame count replaces the layer.
        """
        poses = frame_poses(self.session)
        if poses.shape == self.frames.poses.shape:
            self.frames.poses[...] = poses
            self.frames.redraw()
        else:
            self._replace("frames", FramesLayer("frames", poses, axes_length=0.04))

    def _on_change(self, kind: ChangeKind) -> None:
        if kind == "frames":
            self.refresh_frames()
        elif kind == "body":
            self.highlight = None
            self.edit_vertices = np.zeros(0, dtype=np.int64)
            for name, layer in self._layers().items():
                self._replace(name, layer)
        elif kind == "segmentation" and self.mode != "skin":
            self._replace("mesh", self._mesh())
        elif kind in ("pose", "shape"):
            self._pose(shape=kind == "shape")

    def _pose(self, *, shape: bool) -> None:
        """Write the session's pose into every layer.

        A new shape also rebuilds the parts and moves the ground.
        """
        session = self.session

        # The body: new parts for a new shape, else moved parts or vertices.
        if isinstance(self.mesh, RigidMeshLayer):
            if shape:
                self._replace("mesh", self._mesh())
            else:
                self.mesh.body_poses[...] = self._part_poses()
        else:
            self.mesh.vertices[...] = session.vertices.detach().cpu().numpy()

        self.skeleton.update(session.state)
        self.selected.centers[...] = self._selected_center()
        if len(self.edit_vertices):
            self.edit.points[0, : len(self.edit_vertices)] = self._edit_points()
        self.frames.poses[...] = frame_poses(session)

        if shape:
            ground = GroundLayer(height=self._floor())
            self._replace("ground", ground)
        self.viewer.show()
