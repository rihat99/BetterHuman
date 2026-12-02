"""SOMA rig: skeleton fit, repose, twist helpers and corrective features.

The rig fits the skeleton to the shaped mesh and reposes it to the template bind. It
mirrors NVIDIA SOMA-X v0.3.4 (`SOMALayer` with procedural twist joints, mid LOD). The
native joints are the 110 skin joints of the template rig, `Root` first. The 78 public
joints are BetterRobot joints: `Root` is the universe, always at the origin, `Hips` a
free flyer, and the rest spherical. The 32 twist helpers are fixed joints whose
rotation about their x axis is set after FK from the swing-twist of their limb segment
(`joint_transforms`).

`q_neutral` is the template T-pose. A public joint with upstream axis-angle `a`,
relative to the T-pose, has `q = exp(orient^T a)`, with `orient` its T-pose world
rotation, and its BetterRobot body frame is the upstream world frame. The free flyer
is world-aligned instead: `q[:3]` is the Hips world position, `q[3:7] = exp(a)`, and
`joint_transforms` turns the Hips body frame by `orient` into the upstream Hips frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, final

import torch
from better_robot import JointFreeFlyer, KinematicState, Model, ModelBuilder
from better_robot.exceptions import ArgumentError
from better_robot.io import build_model
from better_robot.lie import so3, tangents
from better_robot.model import JointFixed, JointSpherical

from better_human.core.rig import Rig, RigBake, gravity
from better_human.core.skinning import linear_blend_skinning
from better_human.io import FormatError

if TYPE_CHECKING:
    from better_human.core.spec import FamilySpec

# The iteration count of upstream `align_vectors`.
NEWTON_SCHULZ_STEPS = 30


@final
@dataclass(frozen=True, eq=False)
class SOMARig(Rig):
    """SOMA rig tensors.

    The rig has P = 78 public joints, J = 110 native joints and T = 32 twist helpers.

    Attributes:
        joint_regressor: (P, V) public joint positions from the shaped mesh.
        public_ids: (P,) native id of every public joint.
        public_parents: (P,) public parents. `Root` is its own parent.
        fit_vertices: (N,) vertex of every (joint, skinned vertex) pair of the
            inverse-LBS fit.
        fit_joints: (N,) public joint of every pair.
        fit_offsets: (N, 3) template bind vertex minus template bind joint position.
        fit_first: (P, 2) first two pairs of every fitted joint, for the virtual
            normal.
        fitted_ids: (F,) fitted joints: those with children, except `Root`.
        child_offsets: (P, 3) template bind offset of every joint from its parent.
        single_child: (P,) bool, true where the joint has one child, aligned by the
            shortest arc.
        only_child: (P,) that child, 0 elsewhere.
        multi_children: (M,) children of joints with several, aligned by Procrustes.
        multi_first: (P, 2) first two `multi_children` entries of every such joint.
        multi_parents: (K,) joints with several children.
        fitted_source: (P,) joint whose fitted rotation each joint takes. An end
            joint takes its parent's.
        public_weights: (V, P) skin weights with the twist helpers folded into their
            parents.
        ancestors: (P, P) one where the column joint is the row joint or one of its
            ancestors.
        parents: (J,) native parents. `Root` is its own parent.
        expansion: (J, P) native bind positions from public ones. The helpers
            interpolate their segment.
        bind_rotations: (J, 3, 3) template bind (A-pose) world rotations.
        inverse_bind_quaternions: (J, 4) their inverses.
        repose_mask: (P, 3) zero where upstream drops a local bind offset (Hips x
            and z).
        placement_frames: (J, 3, 3) world to BetterRobot parent frame at the
            template bind, per bone.
        placement_quaternions: (J, 4) T-pose local rotations, bind local ones for
            the twist helpers.
        helper_ids: (T,) native id of every twist helper.
        turned_ids: (1 + T,) the Hips and the twist helpers, whose BetterRobot body
            frames get turned.
        twist_joints: (24,) native ids of the segment end, start and parent joints.
        twist_offsets: (24, 4) `conj(q_bind) q_align` from BetterRobot body frames.
            For the Hips, `orient` times it.
        local_twist: (8, T) helper angles per radian of start-to-end twist.
        inherited_twist: (8, T) helper angles per radian of parent-to-start twist.
        t_pose_rotations: (P, 3, 3) T-pose world rotations. Upstream poses are
            relative to them.
        corrective_frames: (P, 3, 3) corrective bind transposed times T-pose local
            rotation, I for the Hips.
    """

    # Skeleton fit on the public joints (upstream `SkeletonTransfer`,
    # `rotation_method="auto"`).
    joint_regressor: torch.Tensor
    public_ids: torch.Tensor
    public_parents: torch.Tensor
    fit_vertices: torch.Tensor
    fit_joints: torch.Tensor
    fit_offsets: torch.Tensor
    fit_first: torch.Tensor
    fitted_ids: torch.Tensor
    child_offsets: torch.Tensor
    single_child: torch.Tensor
    only_child: torch.Tensor
    multi_children: torch.Tensor
    multi_first: torch.Tensor
    multi_parents: torch.Tensor
    fitted_source: torch.Tensor
    public_weights: torch.Tensor
    ancestors: torch.Tensor

    # Bind and BetterRobot placements of the native joints.
    parents: torch.Tensor
    expansion: torch.Tensor
    bind_rotations: torch.Tensor
    inverse_bind_quaternions: torch.Tensor
    repose_mask: torch.Tensor
    placement_frames: torch.Tensor
    placement_quaternions: torch.Tensor

    # Twist helpers (upstream `aligned_x_swing_twist` on 8 limb segments) and the
    # Hips frame.
    helper_ids: torch.Tensor
    turned_ids: torch.Tensor
    twist_joints: torch.Tensor
    twist_offsets: torch.Tensor
    local_twist: torch.Tensor
    inherited_twist: torch.Tensor

    # Pose conventions.
    t_pose_rotations: torch.Tensor
    corrective_frames: torch.Tensor

    def __repr__(self) -> str:
        vertices, public = self.public_weights.shape
        return (
            f"SOMARig(joints={self.parents.shape[0]}, public_joints={public}, "
            f"vertices={vertices}, dtype={self.public_weights.dtype}, "
            f"device={self.public_weights.device})"
        )

    @classmethod
    def from_arrays(
        cls, arrays: Mapping[str, Any], *, dtype: torch.dtype, device: torch.device
    ) -> SOMARig:
        """Build the rig from validated `soma_mid.npz` arrays.

        The rig is derived in float64 and built in `dtype`. The archive's rotations are
        rounded to float32, so they are projected onto the nearest rotations first.

        Args:
            arrays: The arrays of an archive that `tools/convert/soma` wrote.
            dtype: The dtype of the floating rig tensors.
            device: The device of the rig.

        Raises:
            FormatError: Twist segments that do not end on distinct joints, or one
                that ends on a joint that a reverse segment starts on.
        """

        def floats(name: str) -> torch.Tensor:
            return arrays[name].double()

        # The skeleton: parents, bind and T-pose rotations, and every joint's children.
        parents = arrays["joint_parents"].clamp_min(0)
        public = arrays["public_joint_ids"]
        public_parents = arrays["public_parents"].clamp_min(0).tolist()
        count = len(public)
        bind = floats("bind_pose_world")
        t_pose = floats("t_pose_world")
        bind_rotations = _nearest_rotations(bind[:, :3, :3])
        positions = bind[public, :3, 3]
        t_rotations = _nearest_rotations(t_pose[:, :3, :3])
        children = [
            [child for child in range(1, count) if public_parents[child] == joint]
            for joint in range(count)
        ]

        # The skeleton fit: the inverse-LBS pairs of the fitted joints, and how each
        # joint is aligned.
        fitted = torch.tensor(
            [joint > 0 and bool(kids) for joint, kids in enumerate(children)]
        )
        fit_joints, fit_vertices = (
            ((arrays["public_skin_weights"] > 0.01) & fitted).T.nonzero().T
        )
        multi = [child for kids in children if len(kids) > 1 for child in kids]
        fitted_source = [
            joint if kids else public_parents[joint]
            for joint, kids in enumerate(children)
        ]
        ancestors = torch.eye(count)
        for joint in range(1, count):  # parents precede children
            ancestors[joint] += ancestors[public_parents[joint]]
        repose_mask = torch.ones(count, 3)
        # Upstream align_translation: the Hips keep only their height above Root.
        repose_mask[1, 0::2] = 0.0

        # Each twist helper sits on its limb segment, `fraction` of the way from the
        # start to the end.
        helpers = arrays["twist_joint_ids"]
        segment = arrays["twist_segment"]
        fraction = floats("twist_fraction")
        start, end, parent, reverse = (
            arrays[f"segment_{role}"] for role in ("start", "end", "parent", "reverse")
        )
        targets = torch.cat((end, start[reverse])).tolist()
        if len(set(targets)) < len(targets):
            raise FormatError(
                "SOMA twist segments must end on distinct joints "
                "that no reverse segment starts on; "
                "convert the archive again with tools/convert/soma"
            )
        expansion = torch.zeros(len(parents), count, dtype=torch.float64)
        expansion[public, torch.arange(count)] = 1.0
        expansion[helpers, start[segment]] = 1.0 - fraction
        expansion[helpers, end[segment]] = fraction
        matrix = floats("twist_rotation_matrix")

        # The upstream segment frames, from the bind frames of each segment's end,
        # start and parent joints.
        public_bind = bind_rotations[public]
        roles = torch.cat((end, start, parent))
        align = _segment_alignments(
            public_bind[start], positions[end] - positions[start]
        )
        role_bind = so3.from_matrix(public_bind[roles])
        offsets = so3.compose(so3.inverse(role_bind), align.repeat(3, 1))

        # The free flyer is world-aligned (identity origin): the Hips' T-pose
        # orientation moves out of their placement into their children's placements,
        # their twist offsets and the frame `joint_transforms` reports.
        hips = t_rotations[1]
        on_hips = parents == 1
        local = t_rotations[parents].mT @ t_rotations
        local[helpers] = bind_rotations[parents][helpers].mT @ bind_rotations[helpers]
        local[1] = torch.eye(3, dtype=torch.float64)
        corrective_frames = (
            _nearest_rotations(floats("corrective_bind")).mT @ local[public]
        )
        local[on_hips] = hips @ local[on_hips]
        frames = bind_rotations[parents].mT
        frames[on_hips] = hips @ frames[on_hips]
        offsets[roles == 1] = so3.compose(so3.from_matrix(hips), offsets[roles == 1])

        tensors = {
            "joint_regressor": floats("joint_regressor"),
            "public_ids": public,
            "public_parents": torch.tensor(public_parents),
            "fit_vertices": fit_vertices,
            "fit_joints": fit_joints,
            "fit_offsets": floats("bind_vertices")[fit_vertices]
            - positions[fit_joints],
            "fit_first": _first_two(fit_joints, count),
            "fitted_ids": fitted.nonzero().squeeze(-1),
            "child_offsets": positions - positions[public_parents],
            "single_child": torch.tensor(
                [joint > 0 and len(kids) == 1 for joint, kids in enumerate(children)]
            ),
            "only_child": torch.tensor(
                [kids[0] if len(kids) == 1 else 0 for kids in children]
            ),
            "multi_children": torch.tensor(multi),
            "multi_first": _first_two(torch.tensor(public_parents)[multi], count),
            "multi_parents": torch.tensor(
                [joint for joint, kids in enumerate(children) if len(kids) > 1]
            ),
            "fitted_source": torch.tensor(fitted_source),
            "public_weights": floats("public_skin_weights"),
            "ancestors": ancestors,
            "parents": parents,
            "expansion": expansion,
            "bind_rotations": bind_rotations,
            "inverse_bind_quaternions": so3.from_matrix(bind_rotations.mT),
            "repose_mask": repose_mask,
            "placement_frames": frames,
            "placement_quaternions": so3.from_matrix(local),
            "helper_ids": helpers,
            "turned_ids": torch.cat((torch.tensor([1]), helpers)),
            "twist_joints": public[roles],
            "twist_offsets": offsets,
            "local_twist": matrix[:, end].T,
            "inherited_twist": (matrix[:, start] * reverse).T,
            "t_pose_rotations": t_rotations[public],
            "corrective_frames": corrective_frames,
        }

        # Integer tensors keep their dtype.
        return cls(
            **{
                name: value.to(
                    device=device,
                    dtype=dtype if value.is_floating_point() else value.dtype,
                )
                for name, value in tensors.items()
            }
        )

    def build_model(
        self, spec: FamilySpec, *, frames: Sequence[tuple[str, str, torch.Tensor]]
    ) -> Model:
        """Build the model with the template (mean shape) placements.

        `bake` replaces the placements per identity.

        Raises:
            ArgumentError: Any contact frames.
        """
        if frames:
            raise ArgumentError(
                "SOMA does not support contact frames; load it with contact_frames=None"
            )

        template_positions = self._fit_and_repose(spec.template_vertices)[0]
        placements = self._placements(template_positions).cpu()
        names = spec.joint_names
        helpers = set(self.helper_ids.tolist())
        builder = ModelBuilder(spec.name, gravity=gravity(spec.up_axis))
        for name in names[1:]:
            builder.add_body(name)

        # The Hips free flyer is world-aligned: an identity origin.
        builder.add_joint(
            names[1], kind=JointFreeFlyer(), parent="world", child=names[1]
        )

        # The twist helpers are fixed, and every other joint is spherical.
        for joint in range(2, len(names)):
            kind = JointFixed() if joint in helpers else JointSpherical()
            parent = names[spec.parents[joint]]
            builder.add_joint(
                names[joint],
                kind=kind,
                parent=parent,
                child=names[joint],
                origin=placements[joint],
            )
        return build_model(builder.finalize(), dtype=spec.dtype, device=spec.device)

    def bake(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        shaped_vertices: torch.Tensor,
        identity: Mapping[str, torch.Tensor],
    ) -> RigBake:
        """Fit and repose the skeleton to the shaped mesh.

        The reposed mesh is the skinning rest mesh.

        Args:
            shaped_vertices: (I..., V, 3) shaped mesh.
        """
        positions, repose = self._fit_and_repose(shaped_vertices)

        # Every inverse bind is [R_bind^T | -R_bind^T p].
        inverse_rotations = so3.to_matrix(self.inverse_bind_quaternions)
        rotations = inverse_rotations.expand(*positions.shape[:-1], 3, 3)
        translations = -(self.bind_rotations.mT @ positions[..., None])
        return RigBake(
            joint_placements=self._placements(positions),
            rest_vertices=linear_blend_skinning(
                shaped_vertices, repose, weights=self.public_weights
            ),
            rest_joint_translations=positions,
            inverse_bind_affines=torch.cat((rotations, translations), dim=-1),
            root_offset=positions.new_zeros((*positions.shape[:-2], 3)),
        )

    def joint_ids(self, spec: FamilySpec, model: Model) -> torch.Tensor:
        return torch.arange(spec.num_joints, device=self.parents.device)

    def joint_transforms(
        self, spec: FamilySpec, model: Model, *, kinematics: KinematicState
    ) -> torch.Tensor:
        """Return the (..., J, 3, 4) upstream world frames of the native joints.

        They are the BetterRobot body frames, with the Hips turned by their T-pose
        orientation. Each twist helper also turns about its x axis by the swing-twist
        of its segment. A segment twisted past 180° wraps to the opposite angle, as
        upstream.
        """
        # The twist angle of every helper, from the world rotations of the segment
        # joints.
        transforms = kinematics.joint_transforms
        segment_transforms = transforms.index_select(-3, self.twist_joints)
        angle = self._twist_angles(so3.from_matrix(segment_transforms[..., :3]))

        # Rx(angle) of every helper, row by row.
        cos, sin = angle.cos(), angle.sin()
        one, zero = torch.ones_like(cos), torch.zeros_like(cos)
        entries = torch.stack(
            (one, zero, zero, zero, cos, -sin, zero, sin, cos), dim=-1
        )
        spin = entries.unflatten(-1, (3, 3))

        # The Hips turn by their T-pose orientation, the helpers by their spin.
        turns = torch.cat(
            (self.t_pose_rotations[1].expand(*spin.shape[:-3], 1, 3, 3), spin), dim=-3
        )
        turned = transforms.index_select(-3, self.turned_ids)
        turned = torch.cat((turned[..., :3] @ turns, turned[..., 3:]), dim=-1)
        return transforms.index_copy(-3, self.turned_ids, turned)

    def corrective_features(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        q: torch.Tensor,
        identity: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute the corrective features of every public joint, `Root` included.

        Each feature is the first two columns of `corrective_bind^T R_local` minus the
        identity.

        Args:
            q: (..., nq) configuration.

        Returns:
            (..., P * 6) features.
        """
        quaternions = q[..., 3:].unflatten(-1, (-1, 4))
        rotations = so3.to_matrix(so3.normalize(quaternions))

        # Rows 0-11 of corrective_first_layer are zero: the Root and Hips features have
        # no effect. They are kept as upstream. `hips` is the upstream Hips world
        # rotation.
        hips = rotations[..., :1, :, :] @ self.t_pose_rotations[1]
        root = torch.eye(3, dtype=q.dtype, device=q.device).expand_as(hips)
        joint_rotations = torch.cat((root, hips, rotations[..., 1:, :, :]), dim=-3)
        columns = self.corrective_frames @ joint_rotations[..., :2]
        eye = torch.eye(3, 2, dtype=q.dtype, device=q.device)
        return (columns - eye).flatten(-3)

    def _fit_and_repose(
        self, v_shaped: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fit and repose the public skeleton to a shaped mesh.

        This is upstream `prepare_identity`: regress and orient the public skeleton,
        re-pose it to the template bind rotations with the Hips over the origin and the
        lowest joint at y = 0, pin `Root` to the origin, then place each twist helper
        on its segment. The affines skin `v_shaped` (`public_weights`) to the rest
        mesh.

        Args:
            v_shaped: (..., V, 3) shaped mesh.

        Returns:
            (..., J, 3) bind positions and (..., P, 3, 4) public repose affines.
        """
        parents = self.public_parents
        bind = self.bind_rotations[self.public_ids]
        positions = torch.einsum("jv,...vc->...jc", self.joint_regressor, v_shaped)
        rotations = self._fit_rotations(v_shaped, positions, bind)

        # Each bone, seen from its fitted parent, turns into the parent's template bind
        # frame.
        local = (
            rotations[..., parents, :, :].mT
            @ (positions - positions[..., parents, :])[..., None]
        ).squeeze(-1)
        offsets = (bind[parents] @ (local * self.repose_mask)[..., None]).squeeze(-1)
        reposed = torch.einsum("jk,...kc->...jc", self.ancestors, offsets)

        # Shift the lowest joint to y = 0, then pin `Root` to the origin.
        lowest = reposed[..., 1].amin(-1)[..., None, None]
        reposed = reposed - lowest * reposed.new_tensor((0.0, 1.0, 0.0))
        reposed = torch.cat(
            (torch.zeros_like(reposed[..., :1, :]), reposed[..., 1:, :]), dim=-2
        )

        # Each affine maps a joint's fitted frame onto its reposed bind frame.
        delta = bind @ rotations.mT
        affines = torch.cat(
            (delta, (reposed - (delta @ positions[..., None]).squeeze(-1))[..., None]),
            dim=-1,
        )
        return torch.einsum("jp,...pc->...jc", self.expansion, reposed), affines

    def _fit_rotations(
        self, v_shaped: torch.Tensor, positions: torch.Tensor, bind: torch.Tensor
    ) -> torch.Tensor:
        """Fit the bind rotation of every public joint.

        Inverse-LBS Procrustes gives an initial rotation, then each joint is aligned to
        the directions of its children.

        Returns:
            (..., P, 3, 3) fitted bind rotations.
        """
        # Procrustes from each fitted joint's template offsets to its shaped ones.
        parents = self.public_parents
        target = (
            v_shaped[..., self.fit_vertices, :] - positions[..., self.fit_joints, :]
        )
        covariance = _covariance(
            target, self.fit_offsets, self.fit_joints, self.fit_first
        )
        initial = _group_rotations(covariance, self.fitted_ids)

        # Align each bone: by the shortest arc for a single child, by Procrustes for
        # several.
        target = positions - positions[..., parents, :]
        rotated = initial[..., parents, :, :] @ self.child_offsets[..., None]
        source = rotated.squeeze(-1)
        single = _rodrigues(target, source).index_select(-3, self.only_child)

        members = self.multi_children
        covariance = _covariance(
            target[..., members, :],
            source[..., members, :],
            parents[members],
            self.multi_first,
        )
        multi = _group_rotations(covariance, self.multi_parents)
        align = torch.where(self.single_child[:, None, None], single, multi)
        return (align @ initial @ bind).index_select(-3, self.fitted_source)

    def _placements(self, positions: torch.Tensor) -> torch.Tensor:
        """Return the (..., J, 7) BetterRobot placements of native bind positions.

        BetterRobot joint ids are native ids.

        Args:
            positions: (..., J, 3) native bind positions.
        """
        bones = positions - positions[..., self.parents, :]
        translation = (self.placement_frames @ bones[..., None]).squeeze(-1)
        # Root is the universe and the Hips position is the free flyer's q.
        translation = torch.cat(
            (torch.zeros_like(translation[..., :2, :]), translation[..., 2:, :]), dim=-2
        )

        return torch.cat(
            (
                translation,
                self.placement_quaternions.expand(*translation.shape[:-1], 4),
            ),
            dim=-1,
        )

    def _twist_angles(self, quaternions: torch.Tensor) -> torch.Tensor:
        """Compute the (..., T) helper angles from the twist joints' rotations.

        Args:
            quaternions: (..., 24, 4) BetterRobot world quaternions of the
                `twist_joints`.
        """
        # The virtual segment frames of every segment's end, start and parent joints.
        virtual = so3.compose(quaternions, self.twist_offsets)
        end, start, parent = virtual.unflatten(-2, (3, -1)).unbind(-3)
        local = _twist_x(so3.compose(so3.inverse(start), end))
        inherited = _twist_x(so3.compose(so3.inverse(parent), start))
        return local @ self.local_twist + inherited @ self.inherited_twist


def _first_two(groups: torch.Tensor, count: int) -> torch.Tensor:
    """Locate the first two members of every group in sorted groups.

    Args:
        groups: (N,) sorted group of each item.
        count: The number of groups.

    Returns:
        (count, 2) positions of the first two members of every group, zeros where a
        group has fewer.
    """
    sizes = torch.bincount(groups, minlength=count)
    starts = sizes.cumsum(0) - sizes
    return torch.where((sizes >= 2)[:, None], torch.stack((starts, starts + 1), -1), 0)


def _covariance(
    target: torch.Tensor,
    source: torch.Tensor,
    groups: torch.Tensor,
    first: torch.Tensor,
) -> torch.Tensor:
    """Return the per-group sums of `target source^T`, plus a virtual normal.

    The virtual normal of a group is the outer product of the target normal `a0 x a1`
    and the source normal `b0 x b1`, the cross products of the target and the source
    vectors of its first two pairs.

    Args:
        target: (..., N, 3) target vectors.
        source: (..., N, 3) source vectors, paired with `target`.
        groups: (N,) group of each pair, in [0, G).
        first: (G, 2) first two pairs of every group.

    Returns:
        (..., G, 3, 3) covariances.
    """
    outer = target[..., :, None] * source[..., None, :]
    # The zeros stay inline, so they are freed inside this statement: as a named
    # local they raised the CUDA memory peak of a SOMA bake.
    covariance = outer.new_zeros((*outer.shape[:-3], len(first), 3, 3)).index_add(
        -3, groups, outer
    )

    # The normals of each group's first two vectors, scaled to the first one's length.
    a0, a1, b0, b1 = (
        vectors[..., first[:, k], :] for vectors in (target, source) for k in (0, 1)
    )
    normal_a = torch.linalg.cross(a0, a1)
    normal_b = torch.linalg.cross(b0, b1)
    length_a = normal_a.norm(dim=-1, keepdim=True)
    length_b = normal_b.norm(dim=-1, keepdim=True)
    normal_a = normal_a * (a0.norm(dim=-1, keepdim=True) / (length_a + 1e-8))
    normal_b = normal_b * (b0.norm(dim=-1, keepdim=True) / (length_b + 1e-8))

    # A normal counts only where both are nonzero.
    valid = (length_a > 1e-9) & (length_b > 1e-9)
    return covariance + torch.where(
        valid[..., None], normal_a[..., :, None] * normal_b[..., None, :], 0.0
    )


def _group_rotations(covariance: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Return `_auto_rotation` of the `groups` covariances, identity elsewhere.

    The other groups are empty, and an SVD of their zero covariance would have NaN
    gradients.

    Args:
        covariance: (..., G, 3, 3) covariances.
        groups: (K,) groups to rotate.

    Returns:
        (..., G, 3, 3) rotations.
    """
    identity = torch.eye(3, dtype=covariance.dtype, device=covariance.device)
    eye = identity.expand_as(covariance)
    rotations = _auto_rotation(covariance.index_select(-3, groups))
    return eye.index_copy(-3, groups, rotations)


def _auto_rotation(covariance: torch.Tensor) -> torch.Tensor:
    """Return the rotation that best aligns a covariance, as upstream does.

    This is upstream `align_vectors(method="auto")`. A weak identity prior conditions
    rank-deficient covariances, and Newton-Schulz gives the polar factor. Kabsch (SVD)
    takes over for reflections and for iterations that did not converge to a
    rotation.

    Args:
        covariance: (..., 3, 3) covariances.

    Returns:
        (..., 3, 3) rotations.
    """
    # The weak identity prior.
    eye = torch.eye(3, dtype=covariance.dtype, device=covariance.device)
    scale = covariance.abs().sum(-1).amax(-1).clamp_min(1e-8)
    volume = torch.linalg.det(covariance).abs() / scale**3
    covariance = (
        covariance
        + (0.05 * ((1e-6 - volume) / 1e-6).clamp(0.0, 1.0) * scale)[..., None, None]
        * eye
    )

    # Newton-Schulz from the normalised covariance.
    rotation = (
        covariance / covariance.abs().sum(-1).amax(-1).clamp_min(1e-8)[..., None, None]
    )
    for _ in range(NEWTON_SCHULZ_STEPS):
        rotation = rotation @ (3.0 * eye - rotation.mT @ rotation) * 0.5
    flip = torch.linalg.det(rotation)[..., None, None] < 0
    rotation = torch.cat(
        (rotation[..., :2], torch.where(flip, -rotation[..., 2:], rotation[..., 2:])),
        dim=-1,
    )

    # Kabsch takes over for a reflection or an iteration that did not converge.
    error = (rotation.mT @ rotation - eye).abs().amax((-2, -1))
    # False for NaN too.
    valid = ((torch.linalg.det(rotation) - 1.0).abs() <= 1e-2) & (error <= 1e-2)
    kabsch = ~valid | (torch.linalg.det(covariance) < 0)

    # Every entry takes the SVD (selecting some would sync with the host). Its gradient
    # is NaN at repeated singular values, and torch.where passes 0 * NaN, so an entry
    # Newton-Schulz serves takes distinct singular values instead.
    distinct = torch.diag(covariance.new_tensor((3.0, 2.0, 1.0)))
    kabsch_input = torch.where(kabsch[..., None, None], covariance, distinct)
    u, _, vh = torch.linalg.svd(kabsch_input)
    flip = torch.linalg.det(u @ vh)[..., None, None] < 0
    u = torch.cat((u[..., :2], torch.where(flip, -u[..., 2:], u[..., 2:])), -1)
    return torch.where(kabsch[..., None, None], u @ vh, rotation)


def _rodrigues(target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Return the shortest-arc rotation turning `source` towards `target`.

    Opposite vectors, with a cosine below -1 + 1e-6, get upstream's half turn about an
    axis normal to `source`.

    Args:
        target: (..., 3) target vectors.
        source: (..., 3) source vectors.

    Returns:
        (..., 3, 3) rotations.
    """
    a = source / source.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    b = target / target.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    skew = tangents.hat_so3(torch.linalg.cross(a, b))
    cosine = (a * b).sum(-1).clamp(-1.0, 1.0)
    opposite = cosine < -1.0 + 1e-6
    eye = torch.eye(3, dtype=a.dtype, device=a.device)

    # Rodrigues' formula for the shortest arc: I + K + K^2 / (1 + cos).
    shortest = (
        eye
        + skew
        + skew @ skew / torch.where(opposite, 1.0, 1.0 + cosine)[..., None, None]
    )

    # The half turn about an axis normal to `source`.
    axis = torch.linalg.cross(a, torch.where(a[..., :1].abs() > 0.6, eye[1], eye[0]))
    # Root's zero source has no axis.
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    half_turn = 2.0 * axis[..., :, None] * axis[..., None, :] - eye
    return torch.where(opposite[..., None, None], half_turn, shortest)


def _nearest_rotations(matrices: torch.Tensor) -> torch.Tensor:
    """Return the nearest rotations of nearly orthonormal matrices.

    They are the polar factors.

    Args:
        matrices: (..., 3, 3) nearly orthonormal matrices.

    Returns:
        (..., 3, 3) rotations.
    """
    u, _, vh = torch.linalg.svd(matrices)
    return u @ vh


def _twist_x(quaternion: torch.Tensor) -> torch.Tensor:
    """Return the twist angle about x of quaternions, as upstream.

    This is upstream `quaternion_twist_angle_xyzw` about x: `4 atan2(x, w + 1)` of the
    unit quaternion with `w >= 0`.

    Args:
        quaternion: (..., 4) xyzw quaternions.

    Returns:
        (...) twist angles.
    """
    quaternion = so3.normalize(quaternion)
    quaternion = torch.where(quaternion[..., 3:] < 0, -quaternion, quaternion)
    return 4.0 * torch.atan2(quaternion[..., 0], quaternion[..., 3] + 1.0)


def _segment_alignments(
    start_rotations: torch.Tensor, spans: torch.Tensor
) -> torch.Tensor:
    """Return the upstream segment frames as (S, 4) quaternions.

    The x axis runs along the bind span, signed to agree with the start joint's x, and
    y is the start joint's y made orthogonal to it.

    Args:
        start_rotations: (S, 3, 3) bind rotations of the segment start joints.
        spans: (S, 3) bind spans from start to end.
    """
    spans = spans / spans.norm(dim=-1, keepdim=True)
    x = torch.where(
        (start_rotations[..., 0] * spans).sum(-1, keepdim=True) >= 0, spans, -spans
    )
    z = torch.linalg.cross(x, start_rotations[..., 1])
    z = z / z.norm(dim=-1, keepdim=True)
    y = torch.linalg.cross(z, x)
    frames = torch.stack((x, y / y.norm(dim=-1, keepdim=True), z), dim=-1)
    return so3.from_matrix(frames)


__all__ = ["SOMARig"]
