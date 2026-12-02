"""The SMPL-family rig `RegressedRig`, and `drop_joints`.

`drop_joints` removes terminal subtrees from an SMPL-family spec.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, final

import torch
from better_robot import JointFreeFlyer, Model, ModelBuilder
from better_robot.exceptions import ArgumentError
from better_robot.io import build_model
from better_robot.lie import so3
from better_robot.model import JointSpherical

from better_human.core.rig import Rig, RigBake, gravity
from better_human.core.skinning import top_k_skin
from better_human.core.spec import FamilySpec, LinearCorrective, Parts


@final
@dataclass(frozen=True, eq=False)
class RegressedRig(Rig):
    """SMPL-family rig, with joints regressed from the shaped mesh.

    The joints are `J = joint_regressor @ v_shaped`. The root joint is a free-flyer,
    and every other joint is spherical. Everything is root-centred: the root joint
    sits at the native origin and `root_offset` records the regressed root position,
    so a classic `transl` becomes `transl + root_offset`.

    Attributes:
        joint_regressor: (J, V) joint regressor.
        parents: (J - 1,) native parent of every joint after the root.
    """

    joint_regressor: torch.Tensor
    parents: torch.Tensor

    def __repr__(self) -> str:
        joints, vertices = self.joint_regressor.shape
        return (
            f"RegressedRig(joints={joints}, vertices={vertices}, "
            f"dtype={self.joint_regressor.dtype}, "
            f"device={self.joint_regressor.device})"
        )

    def build_model(
        self, spec: FamilySpec, *, frames: Sequence[tuple[str, str, torch.Tensor]]
    ) -> Model:
        builder = ModelBuilder(spec.name, gravity=gravity(spec.up_axis))
        for name in spec.joint_names:
            builder.add_body(name)

        # The root moves freely in the world, and every other joint is spherical.
        builder.add_joint(
            spec.joint_names[0],
            kind=JointFreeFlyer(),
            parent="world",
            child=spec.joint_names[0],
        )
        for joint, parent in enumerate(spec.parents[1:], start=1):
            name = spec.joint_names[joint]
            builder.add_joint(
                name, kind=JointSpherical(), parent=spec.joint_names[parent], child=name
            )

        for name, parent, placement in frames:
            host_placement = placement.detach().cpu()
            builder.add_frame(name, parent=parent, placement=host_placement)
        return build_model(builder.finalize(), dtype=spec.dtype, device=spec.device)

    def bake(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        shaped_vertices: torch.Tensor,
        identity: Mapping[str, torch.Tensor],
    ) -> RigBake:
        # Regress the joints from the shaped mesh and move the root to the origin.
        joints = torch.einsum("jv,...vc->...jc", self.joint_regressor, shaped_vertices)
        root_offset = joints[..., 0, :]
        rest_joints = joints - root_offset[..., None, :]

        identity_rotation = torch.eye(
            3, dtype=rest_joints.dtype, device=rest_joints.device
        )
        eye = identity_rotation.expand(*rest_joints.shape[:-1], 3, 3)
        return RigBake(
            joint_placements=self.placements_from_rest(
                spec, model, rest_joint_translations=rest_joints
            ),
            rest_vertices=shaped_vertices - root_offset[..., None, :],
            rest_joint_translations=rest_joints,
            # Each bind is identity-oriented at its joint.
            inverse_bind_affines=torch.cat((eye, -rest_joints[..., None]), dim=-1),
            root_offset=root_offset,
        )

    def joint_ids(self, spec: FamilySpec, model: Model) -> torch.Tensor:
        return torch.arange(1, spec.num_joints + 1, device=spec.device)

    def corrective_features(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        q: torch.Tensor,
        identity: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        # After the root's free-flyer pose (7) comes one quaternion per joint.
        quaternions = q[..., 7:].unflatten(-1, (spec.num_joints - 1, 4))
        return _pose_feature_rotmat_minus_identity(quaternions)

    def stream_joint_basis(self, spec: FamilySpec, name: str) -> torch.Tensor:
        return torch.einsum(
            "jv,vcn->jcn", self.joint_regressor, spec.stream_bases[name]
        )

    def placements_from_rest(
        self, spec: FamilySpec, model: Model, *, rest_joint_translations: torch.Tensor
    ) -> torch.Tensor:
        # Each joint's offset from its parent, zero at the root.
        rest = rest_joint_translations
        offsets = torch.cat(
            (
                torch.zeros_like(rest[..., :1, :]),
                rest[..., 1:, :] - rest[..., self.parents, :],
            ),
            dim=-2,
        )

        # Row 0 is the model's universe joint, with a zero translation.
        placements = torch.cat((torch.zeros_like(offsets[..., :1, :]), offsets), dim=-2)
        leading = placements.shape[:-1]

        # The identity quaternion comes from constructors: a Python 1.0 written into a
        # CUDA tensor is read on the host.
        return torch.cat(
            (
                placements,
                placements.new_zeros((*leading, 3)),
                placements.new_ones((*leading, 1)),
            ),
            dim=-1,
        )

    def without_joints(self, spec: FamilySpec, dropped: Sequence[int]) -> FamilySpec:
        if not isinstance(spec.corrective, LinearCorrective):
            raise ArgumentError(
                "drop_joints needs a linear (R - I) corrective, "
                "as the SMPL family loaders build"
            )

        data = _JointData(
            spec.joint_names,
            spec.parents,
            spec.file_joint_ids,
            self.joint_regressor,
            spec.skin_weights,
            spec.skin_indices,
            spec.corrective.posedirs,
            spec.parts,
        )
        reduced = _reduce_joints(data, dropped)

        return replace(
            spec,
            joint_names=reduced.joint_names,
            parents=reduced.parents,
            file_joint_ids=reduced.file_joint_ids,
            skin_weights=reduced.skin_weights,
            skin_indices=reduced.skin_indices,
            corrective=LinearCorrective(reduced.posedirs),
            rig=RegressedRig(
                reduced.joint_regressor,
                torch.tensor(reduced.parents[1:], dtype=torch.long, device=spec.device),
            ),
            parts=reduced.parts,
        )


@final
class _JointData(NamedTuple):
    """Per-joint arrays of an SMPL-family spec that dropping joints reduces.

    Attributes:
        file_joint_ids: (J,) joint number of each joint in the weight file.
        joint_regressor: (J, V) joint regressor.
        skin_weights: (V, K) skin weights.
        skin_indices: (V, K) joint of each skin weight.
        posedirs: (P, V * 3) basis of the linear corrective.
    """

    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    file_joint_ids: torch.Tensor
    joint_regressor: torch.Tensor
    skin_weights: torch.Tensor
    skin_indices: torch.Tensor
    posedirs: torch.Tensor
    parts: Parts


def drop_joints(spec: FamilySpec, names: Sequence[str]) -> FamilySpec:
    """Remove the terminal subtrees rooted at the named joints from a spec.

    The skin weights of a dropped joint go to its surviving ancestor, and its part
    merges into the ancestor's part. Authored closed parts (SMPL) join their faces and
    lose the cap they shared, so the total volume is kept and every other part is
    unchanged. The merged part keeps the survivor's density category, so the dropped
    volume takes the survivor's density. The total mass is kept only where the merged
    parts share a density: a uniform density, or the loaders' `hands=False` and
    `face=False`. At "Dempster", dropping SMPL's left forearm
    (`["left_elbow", "left_wrist", "left_hand"]`) loses 0.085 kg.

    The spec's rig drops the joints (`Rig.without_joints`). Of the shipped rigs only
    the SMPL family's `RegressedRig` can.

    Args:
        spec: The spec to reduce.
        names: The roots of the subtrees to drop, as a list.

    Returns:
        The spec without the subtrees.

    Raises:
        ArgumentError: A rig that cannot drop joints, a bare string (pass a list), a
            repeated name, or joints that the spec's classic format cannot leave
            out. Some joints of a hand PCA field are such joints: load with
            `num_pca_comps=None`.
        UnknownNameError: An unknown name.
    """
    if isinstance(names, str):
        raise ArgumentError(
            f"drop_joints takes a list of joint names, got the string {names!r}; "
            f"pass [{names!r}]"
        )
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        raise ArgumentError(
            f"drop_joints names {repeated} more than once; name each joint once"
        )

    joint_ids = [spec.joint_id(name) for name in names]
    reduced = spec.rig.without_joints(spec, joint_ids)
    if reduced is None:
        raise ArgumentError(
            f"drop_joints: {type(spec.rig).__name__} cannot drop joints; "
            "the SMPL family's rig can"
        )

    # Raises here, at the drop, for joints the classic fields cannot lose.
    reduced.classic.field_shapes(reduced)
    return reduced


def _reduce_joints(data: _JointData, dropped: Sequence[int]) -> _JointData:
    """Remove the terminal subtrees rooted at the joints `dropped` from `data`.

    The result keeps `data`'s dtype. Each dropped joint's skin weights go to its
    nearest surviving ancestor, and every weight row is renormalised. The corrective
    keeps the nine (R - I) features of each surviving joint. The SMPL loader reduces
    its float64 arrays before it builds the spec at the requested dtype.

    Raises:
        ArgumentError: The root among `dropped`, an index out of range, joints that
            do not form terminal subtrees, parts that are not one per joint, or a
            weight row without a positive finite sum.
    """
    if not dropped:
        return data
    num_joints = len(data.joint_names)
    device = data.skin_weights.device
    dropped = set(dropped)

    # Rig.without_joints is public and takes indices, so they are checked here.
    if 0 in dropped:
        raise ArgumentError("The root joint cannot be dropped")
    invalid = sorted(joint for joint in dropped if not 0 <= joint < num_joints)
    if invalid:
        raise ArgumentError(
            f"Dropped joint indices are out of range [0, {num_joints}): {invalid}"
        )
    for child, parent in enumerate(data.parents):
        if parent in dropped and child not in dropped:
            raise ArgumentError(
                f"Dropped joints must form terminal subtrees; joint {parent} is "
                f"dropped but child {child} survives"
            )
    if data.parts.joints != tuple(range(num_joints)):
        raise ArgumentError("drop_joints expects one part per joint")

    # Every dropped joint maps to its nearest surviving ancestor.
    survivors = tuple(joint for joint in range(num_joints) if joint not in dropped)
    old_to_new = {old: new for new, old in enumerate(survivors)}
    ancestor = list(range(num_joints))
    for joint in dropped:
        while ancestor[joint] in dropped:
            ancestor[joint] = data.parents[ancestor[joint]]
    # (J,) surviving joint of each joint, in the new numbering.
    target = torch.tensor([old_to_new[joint] for joint in ancestor], device=device)
    survivor_ids = torch.tensor(survivors, device=device)

    # Move each skin weight to the surviving joint and renormalise every row.
    dense = data.skin_weights.new_zeros((data.skin_weights.shape[0], len(survivors)))
    dense = dense.scatter_add_(1, target[data.skin_indices], data.skin_weights)
    sums = dense.sum(dim=-1, keepdim=True)
    if not bool(torch.isfinite(sums).all()) or bool((sums <= 0).any()):
        raise ArgumentError("skinning weight rows must have positive finite sums")
    weights, indices = top_k_skin(dense / sums)

    # The authored closed parts that join a survivor merge their faces into it.
    closed_faces = None
    if data.parts.closed_faces is not None:
        joined = _closed_part_survivors(data, dropped)
        closed_faces = {
            new: _merged_closed_faces(
                data, [j for j in range(num_joints) if joined[j] == old], old_to_new
            )
            for new, old in enumerate(survivors)
        }

    return _JointData(
        tuple(data.joint_names[old] for old in survivors),
        tuple(-1 if old == 0 else old_to_new[data.parents[old]] for old in survivors),
        # An earlier drop already renumbered joints: keep the file numbering.
        data.file_joint_ids[survivor_ids],
        data.joint_regressor[survivor_ids],
        weights,
        indices,
        # The rows of joint j are 9(j-1) to 9j.
        data.posedirs.unflatten(0, (-1, 9))[survivor_ids[1:] - 1].flatten(0, 1),
        Parts(
            target[data.parts.ids],
            tuple(range(len(survivors))),
            tuple(data.parts.density_categories[old] for old in survivors),
            data.parts.density_tables,
            closed_faces,
        ),
    )


def _closed_part_survivors(data: _JointData, dropped: set[int]) -> list[int]:
    """Return the surviving part that each authored closed part joins.

    The joints `dropped` go. A dropped part joins the part it is capped against: the
    other part that holds the cap at its joint. The shared cap then cancels, whatever
    the file's joint tree is. A part without such a cap joins its joint's parent, for
    example an eyeball, a closed mesh of its own.
    """
    num_vertices = data.skin_weights.shape[0]

    # A face index from V up names the cap point of joint index - V.
    capped_against = dict(enumerate(data.parents))
    for part, faces in data.parts.closed_faces.items():
        cap_joints = faces[faces >= num_vertices] - num_vertices
        for joint in torch.unique(cap_joints).tolist():
            if joint != part:
                capped_against[joint] = part

    joined = list(range(len(data.joint_names)))
    for joint in dropped:
        while joined[joint] in dropped:
            joined[joint] = capped_against[joined[joint]]
    return joined


def _merged_closed_faces(
    data: _JointData, members: Sequence[int], old_to_new: Mapping[int, int]
) -> torch.Tensor:
    """Merge the authored closed faces of the parts `members` into one part.

    The cap joints are renumbered by `old_to_new`. A cap that two merged parts share
    appears once in each, as the same three indices, and closes neither part any more.
    So both copies go, and the rest is the union's closed surface.

    Returns:
        (F, 3) closed faces of the merged part.

    Raises:
        ArgumentError: A cap left at a dropped joint.
    """
    num_vertices = data.skin_weights.shape[0]
    faces = torch.cat([data.parts.closed_faces[member] for member in members])

    # A face that appears twice, in any vertex order, is a shared cap.
    sorted_faces = faces.sort(dim=1).values
    _, inverse, counts = torch.unique(
        sorted_faces, dim=0, return_inverse=True, return_counts=True
    )
    faces = faces[counts[inverse] == 1]

    # Renumber the cap joints. A dropped joint maps to -1.
    renumbered = torch.full(
        (len(data.joint_names),), -1, dtype=faces.dtype, device=faces.device
    )
    for old, new in old_to_new.items():
        renumbered[old] = new

    # Point each cap face at its joint's new number.
    caps = faces >= num_vertices
    joints = renumbered[(faces - num_vertices).clamp(min=0)]
    if bool((caps & (joints < 0)).any()):
        raise ArgumentError(
            f"drop_joints: the authored part of {data.joint_names[members[0]]} "
            "keeps a dropped joint cap"
        )
    return torch.where(caps, num_vertices + joints, faces)


def _pose_feature_rotmat_minus_identity(
    joint_quaternions: torch.Tensor,
) -> torch.Tensor:
    """Return the flattened (R - I) pose features of the non-root joints.

    Args:
        joint_quaternions: (..., J - 1, 4) scalar-last quaternions of the non-root
            joints only.

    Returns:
        (..., (J - 1) * 9) features.
    """
    rotation_matrices = so3.to_matrix(so3.normalize(joint_quaternions))
    identity = torch.eye(
        3, dtype=joint_quaternions.dtype, device=joint_quaternions.device
    )
    return (rotation_matrices - identity).flatten(start_dim=-3)


__all__ = ["RegressedRig", "drop_joints"]
