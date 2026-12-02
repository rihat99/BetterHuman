"""Every family's classic parameters (`*Classic`) and their formats.

`SMPLFamilyFormat` is one data-driven format for SMPL, SMPL-H, SMPL-X, MANO and
FLAME. `MHRFormat` and `SOMAFormat` map the MHR and SOMA reference inputs. Convert
with `better_human.from_classic(human, classic)` and
`better_human.to_classic(identity, q, streams=...)`. Every field is keyword-only and
optional, and an omitted field is zero. The expression of SMPL-X, FLAME and MHR is a
stream group, not shape state.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, final

import torch
from better_robot.exceptions import ArgumentError
from better_robot.lie import so3

from better_human.core.classic import ClassicFormat

from .mhr_rig import ROOT_COUNT

if TYPE_CHECKING:
    from better_human.core.human_model import HumanModel, Identity
    from better_human.core.spec import FamilySpec

_MHR_PARAMETER_COUNT = 204

# The public joints after the virtual Root, Hips first.
_SOMA_POSE_JOINT_COUNT = 77


def _classic_repr(record: object) -> str:
    """Return a one-line repr of a classic record.

    It holds the record's type, how many of its fields are given, and the dtype and
    device of the first given field.
    """
    values = [getattr(record, item.name) for item in fields(record)]
    given = [value for value in values if value is not None]
    head = f"{type(record).__name__}(given={len(given)}/{len(values)}"
    return (
        f"{head}, dtype={given[0].dtype}, device={given[0].device})"
        if given
        else f"{head})"
    )


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class SMPLClassic:
    """Classic SMPL parameters, the smplx package's `SMPL` inputs.

    Every field has arbitrary leading batch dimensions.

    Attributes:
        betas: (..., num_betas) shape coefficients.
        global_orient: (..., 3) root axis-angle.
        body_pose: (..., 69) axis-angles of the body joints.
        transl: (..., 3) root translation.
    """

    betas: torch.Tensor | None = None
    global_orient: torch.Tensor | None = None
    body_pose: torch.Tensor | None = None
    transl: torch.Tensor | None = None

    __repr__ = _classic_repr


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class SMPLHClassic:
    """Classic SMPL+H parameters.

    The hand poses are full axis-angle blocks, because the file ships no hand PCA.

    Attributes:
        betas: (..., num_betas) shape coefficients.
        global_orient: (..., 3) root axis-angle.
        body_pose: (..., 63) axis-angles of the body joints.
        left_hand_pose: (..., 45) axis-angles of the left hand joints.
        right_hand_pose: (..., 45) axis-angles of the right hand joints.
        transl: (..., 3) root translation.
    """

    betas: torch.Tensor | None = None
    global_orient: torch.Tensor | None = None
    body_pose: torch.Tensor | None = None
    left_hand_pose: torch.Tensor | None = None
    right_hand_pose: torch.Tensor | None = None
    transl: torch.Tensor | None = None

    __repr__ = _classic_repr


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class SMPLXClassic:
    """Classic SMPL-X parameters.

    The hand PCA width is the model's, `families.smplx(..., num_pca_comps=)`.

    Attributes:
        betas: (..., num_betas) shape coefficients.
        global_orient: (..., 3) root axis-angle.
        body_pose: (..., 63) axis-angles of the body joints.
        jaw_pose: (..., 3) jaw axis-angle.
        leye_pose: (..., 3) left eye axis-angle.
        reye_pose: (..., 3) right eye axis-angle.
        left_hand_pose: (..., 45) axis-angles, or (..., num_pca_comps) PCA
            coefficients, of the left hand.
        right_hand_pose: (..., 45) axis-angles, or (..., num_pca_comps) PCA
            coefficients, of the right hand.
        expression: (..., num_expression) expression coefficients.
        transl: (..., 3) root translation.
    """

    betas: torch.Tensor | None = None
    global_orient: torch.Tensor | None = None
    body_pose: torch.Tensor | None = None
    jaw_pose: torch.Tensor | None = None
    leye_pose: torch.Tensor | None = None
    reye_pose: torch.Tensor | None = None
    left_hand_pose: torch.Tensor | None = None
    right_hand_pose: torch.Tensor | None = None
    expression: torch.Tensor | None = None
    transl: torch.Tensor | None = None

    __repr__ = _classic_repr


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class MANOClassic:
    """Classic MANO parameters.

    The hand PCA width is the model's, `families.mano(..., num_pca_comps=)`.

    Attributes:
        betas: (..., num_betas) shape coefficients.
        global_orient: (..., 3) root axis-angle.
        hand_pose: (..., 45) axis-angles, or (..., num_pca_comps) PCA coefficients.
        transl: (..., 3) root translation.
    """

    betas: torch.Tensor | None = None
    global_orient: torch.Tensor | None = None
    hand_pose: torch.Tensor | None = None
    transl: torch.Tensor | None = None

    __repr__ = _classic_repr


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class FLAMEClassic:
    """Classic FLAME parameters.

    They hold the neck, jaw and eye axis-angles and the expression stream.

    Attributes:
        betas: (..., num_betas) shape coefficients.
        global_orient: (..., 3) root axis-angle.
        neck_pose: (..., 3) neck axis-angle.
        jaw_pose: (..., 3) jaw axis-angle.
        leye_pose: (..., 3) left eye axis-angle.
        reye_pose: (..., 3) right eye axis-angle.
        expression: (..., num_expression) expression coefficients.
        transl: (..., 3) root translation.
    """

    betas: torch.Tensor | None = None
    global_orient: torch.Tensor | None = None
    neck_pose: torch.Tensor | None = None
    jaw_pose: torch.Tensor | None = None
    leye_pose: torch.Tensor | None = None
    reye_pose: torch.Tensor | None = None
    expression: torch.Tensor | None = None
    transl: torch.Tensor | None = None

    __repr__ = _classic_repr


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class MHRClassic:
    """The MHR reference inputs.

    Attributes:
        identity_coeffs: (..., 45) identity coefficients.
        model_parameters: (..., 204) root, pose and proportion parameters.
        expression: (..., 72) expression coefficients.
    """

    identity_coeffs: torch.Tensor | None = None
    model_parameters: torch.Tensor | None = None
    expression: torch.Tensor | None = None

    __repr__ = _classic_repr


@final
@dataclass(frozen=True, eq=False, kw_only=True)
class SOMAClassic:
    """The upstream `SOMALayer` inputs.

    Attributes:
        identity_coeffs: (..., 128) identity coefficients.
        poses: (..., 77, 3) axis-angle of each public joint relative to its T-pose
            orientation, `Hips` first.
        transl: (..., 3) world position of the `Hips` joint, in metres.
    """

    identity_coeffs: torch.Tensor | None = None
    poses: torch.Tensor | None = None
    transl: torch.Tensor | None = None

    __repr__ = _classic_repr


@final
@dataclass(frozen=True, eq=False)
class SMPLFamilyFormat(ClassicFormat):
    """The SMPL family's classic parameters as data.

    One format serves SMPL, SMPL-H, SMPL-X, MANO and FLAME. Identity and stream fields
    are named like the spec's groups (`betas`, `expression`). `global_orient` and
    `transl` place the root, which pivots about the pelvis (`transl + root_offset`).

    A hand field in `hand_components` holds (..., C) coefficients of its (C, 3 n) PCA
    basis instead of axis-angles, and `hand_means[field]` (3 n,) is added to its
    axis-angles. Both are fixed at load (`num_pca_comps`, `flat_hand_mean`). A joint
    the model was loaded without reads zero in its field, before the hand mean. A PCA
    field cannot lose some of its joints: `field_shapes` raises `ArgumentError`, and
    so does `families.drop_joints`. Axis-angles keep their angle in [0, 2 pi], so a
    rotation by more than pi comes back as given, not as its principal equivalent.

    Attributes:
        classic_type: The classic record type, such as `SMPLXClassic`.
        pose_fields: Maps every axis-angle field (..., 3 n) to its n native joints,
            with the fields in native joint order after the root.
        hand_means: (3 n,) mean axis-angles of each hand field.
        hand_components: (C, 3 n) PCA basis of each hand field.
    """

    classic_type: type
    pose_fields: Mapping[str, tuple[str, ...]]
    hand_means: Mapping[str, torch.Tensor] = field(default_factory=dict)
    hand_components: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("pose_fields", "hand_means", "hand_components"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    def __repr__(self) -> str:
        components = {
            name: basis.shape[0] for name, basis in self.hand_components.items()
        }
        return (
            f"SMPLFamilyFormat({self.classic_type.__name__}, "
            f"hand_components={components})"
        )

    def field_shapes(self, spec: FamilySpec) -> dict[str, tuple[int, ...]]:
        # A field whose joints were all dropped has no shape.
        shapes = {"global_orient": (3,), "transl": (3,)}
        shapes.update(
            {
                name: (width,)
                for name, width in (
                    *spec.identity_groups.items(),
                    *spec.stream_groups.items(),
                )
            }
        )

        for name, joints in self.pose_fields.items():
            dropped = [joint for joint in joints if joint not in spec.joint_names]
            if len(dropped) == len(joints):
                continue
            components = self.hand_components.get(name)
            if components is None:
                shapes[name] = (3 * len(joints),)
                continue

            # A PCA coefficient moves every joint of the hand, so none can be left out.
            if dropped:
                raise ArgumentError(
                    f"{name} holds {components.shape[0]} hand PCA coefficients, "
                    "which move every joint of the hand, so "
                    f"{dropped} cannot be left out; "
                    "load the model with num_pca_comps=None (full axis-angle hands) "
                    "to drop single hand joints"
                )
            shapes[name] = (components.shape[0],)
        return shapes

    def from_fields(
        self, human: HumanModel, fields: Mapping[str, torch.Tensor], *, mass: bool
    ) -> tuple[Identity, torch.Tensor, dict[str, torch.Tensor]]:
        # Bake the identity, and broadcast the streams to the batch of all fields.
        spec = human.spec
        identity = human.bake(
            mass=mass, **{name: fields[name] for name in spec.identity_bases}
        )
        batch = torch.broadcast_shapes(*(value.shape[:-1] for value in fields.values()))
        streams = {
            name: fields[name].expand(*batch, width)
            for name, width in spec.stream_groups.items()
        }

        # The axis-angles of every joint of the pose fields.
        axes = []
        for name, joints in self.pose_fields.items():
            # Every joint of the field was dropped: no pose, no hand mean.
            if name not in fields:
                axes.append(identity.root_offset.new_zeros((*batch, len(joints), 3)))
                continue

            # Broadcast the field, and turn PCA coefficients into axis-angles.
            value = fields[name].expand(*batch, fields[name].shape[-1])
            if name in self.hand_components:
                value = value @ self.hand_components[name]
            dropped = [
                index
                for index, joint in enumerate(joints)
                if joint not in spec.joint_names
            ]

            # Checked before the hand mean: a dropped joint reads zero in the classic,
            # like to_classic writes it.
            if dropped and bool(
                value.unflatten(-1, (len(joints), 3))[..., dropped, :].any()
            ):
                raise ArgumentError(
                    f"from_classic: {name} sets "
                    f"{[joints[index] for index in dropped]}, "
                    "which this model was loaded without (drop_joints); leave them zero"
                )
            if name in self.hand_means:
                value = value + self.hand_means[name]
            axes.append(value.unflatten(-1, (len(joints), 3)))

        # Keep the model's joints, and place the root about the pelvis.
        reduced = torch.cat(axes, dim=-2).index_select(-2, spec.file_joint_ids[1:] - 1)
        pelvis = _pelvis(identity, streams).expand(*batch, 3)
        root = torch.cat(
            (
                fields["transl"].expand(*batch, 3) + pelvis,
                so3.exp(fields["global_orient"].expand(*batch, 3)),
            ),
            dim=-1,
        )
        return (
            identity,
            torch.cat((root, so3.exp(reduced).flatten(-2)), dim=-1),
            streams,
        )

    def to_fields(
        self,
        identity: Identity,
        q: torch.Tensor,
        *,
        streams: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | None]:
        # The root and the identity and stream groups.
        spec = identity.human.spec
        batch = q.shape[:-1]
        fields: dict[str, torch.Tensor | None] = {
            "global_orient": _axis_angle(q[..., 3:7]),
            "transl": q[..., :3] - _pelvis(identity, streams).expand(*batch, 3),
            **{
                name: identity.values[name].expand(*batch, width)
                for name, width in spec.identity_groups.items()
            },
            **streams,
        }

        # The axis-angles of every joint of the pose fields, zero at a dropped joint.
        num_axes = sum(len(joints) for joints in self.pose_fields.values())
        reduced = _axis_angle(q[..., 7:].unflatten(-1, (-1, 4)))
        axes = q.new_zeros((*batch, num_axes, 3)).index_copy(
            -2, spec.file_joint_ids[1:] - 1, reduced
        )

        # Cut the axis-angles into the pose fields.
        start = 0
        for name, joints in self.pose_fields.items():
            value = axes[..., start : start + len(joints), :].flatten(-2)
            start += len(joints)
            # Structure only: decided on the host.
            kept = [joint in spec.joint_names for joint in joints]
            if not any(kept):
                continue

            # A dropped joint keeps the mean, so it reads zero, as from_classic
            # requires.
            if name in self.hand_means:
                mean = self.hand_means[name]
                value = value - (
                    mean
                    if all(kept)
                    else mean * mean.new_tensor(kept).repeat_interleave(3)
                )

            # A PCA field holds the coefficients that give back its axis-angles.
            components = self.hand_components.get(name)
            if components is not None:
                delta = value
                value = delta @ torch.linalg.pinv(components)
                if not torch.allclose(value @ components, delta, rtol=2e-5, atol=2e-5):
                    raise ArgumentError(
                        f"to_classic: {name} is outside the model's first "
                        f"{components.shape[0]} hand PCA components; "
                        "load the model with num_pca_comps=None "
                        "for full axis-angle hands"
                    )
            fields[name] = value
        return fields


@final
@dataclass(frozen=True)
class MHRFormat(ClassicFormat):
    """MHR's reference inputs as a classic format.

    The fields are `identity_coeffs`, `model_parameters` (root, pose and proportion
    parameters) and `expression`. The root's Euler angles come back on BetterRobot's
    principal branch.
    """

    classic_type: ClassVar[type] = MHRClassic

    def field_shapes(self, spec: FamilySpec) -> dict[str, tuple[int, ...]]:
        return {
            "identity_coeffs": (spec.identity_groups["identity"],),
            "model_parameters": (_MHR_PARAMETER_COUNT,),
            **{name: (width,) for name, width in spec.stream_groups.items()},
        }

    def from_fields(
        self, human: HumanModel, fields: Mapping[str, torch.Tensor], *, mass: bool
    ) -> tuple[Identity, torch.Tensor, dict[str, torch.Tensor]]:
        rig = human.spec.rig
        batch = torch.broadcast_shapes(*(value.shape[:-1] for value in fields.values()))
        coefficients = fields["identity_coeffs"].expand(
            *batch, fields["identity_coeffs"].shape[-1]
        )
        model_parameters = fields["model_parameters"].expand(
            *batch, _MHR_PARAMETER_COUNT
        )

        identity = human.bake(
            mass=mass,
            identity=coefficients,
            proportions=model_parameters.index_select(-1, rig.proportion_columns),
        )
        streams = {
            name: fields[name].expand(*batch, width)
            for name, width in human.spec.stream_groups.items()
        }

        # The root channels come from the root parameters, and each host angle is its
        # parameter times the host's weight.
        root = model_parameters[..., :ROOT_COUNT] @ rig.root_transform.mT
        pose = model_parameters.index_select(-1, rig.pose_columns) * rig.host_weights
        return (
            identity,
            torch.cat((root[..., :3], so3.from_euler(root[..., 3:]), pose), dim=-1),
            streams,
        )

    def to_fields(
        self,
        identity: Identity,
        q: torch.Tensor,
        *,
        streams: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | None]:
        rig = identity.human.spec.rig
        batch = q.shape[:-1]

        # Where the Euler angles give the negated quaternion, a roll 2 pi further gives
        # the quaternion itself.
        root_quaternion = so3.normalize(q[..., 3:7])
        root_euler = so3.to_euler(root_quaternion)
        alignment = (so3.from_euler(root_euler) * root_quaternion).sum(
            dim=-1, keepdim=True
        )
        flip = alignment < 0
        roll = root_euler[..., :1] + torch.where(
            flip, root_euler.new_tensor(2.0 * torch.pi), root_euler.new_tensor(0.0)
        )

        # Invert the root transform of from_classic.
        root_channels = torch.cat((q[..., :3], roll, root_euler[..., 1:]), dim=-1)
        root_parameters = root_channels @ torch.linalg.inv(rig.root_transform).mT

        # The root parameters, then the pose and proportion parameters in their
        # columns.
        model_parameters = torch.cat(
            (root_parameters, q.new_zeros((*batch, _MHR_PARAMETER_COUNT - ROOT_COUNT))),
            dim=-1,
        )
        model_parameters = model_parameters.index_copy(
            -1, rig.pose_columns, q[..., 7:] / rig.host_weights
        )
        proportions = identity.values["proportions"].expand(
            *batch, len(rig.proportion_columns)
        )
        model_parameters = model_parameters.index_copy(
            -1, rig.proportion_columns, proportions
        )

        coefficients = identity.values["identity"]
        return {
            "identity_coeffs": coefficients.expand(*batch, coefficients.shape[-1]),
            "model_parameters": model_parameters,
            **streams,
        }


@final
@dataclass(frozen=True)
class SOMAFormat(ClassicFormat):
    """SOMA's reference inputs as a classic format.

    `q` holds the world-aligned Hips free flyer `(transl, exp(a_Hips))`, then
    `exp(orient_j^T a_j)` per public joint, with `orient_j` its T-pose world rotation.
    So `q_neutral` is the T-pose. The identity bakes over the own batch of
    `identity_coeffs`, and angles come back on the principal branch.
    """

    classic_type: ClassVar[type] = SOMAClassic

    def field_shapes(self, spec: FamilySpec) -> dict[str, tuple[int, ...]]:
        return {
            "identity_coeffs": (spec.identity_groups["shape"],),
            "poses": (_SOMA_POSE_JOINT_COUNT, 3),
            "transl": (3,),
        }

    def from_fields(
        self, human: HumanModel, fields: Mapping[str, torch.Tensor], *, mass: bool
    ) -> tuple[Identity, torch.Tensor, dict[str, torch.Tensor]]:
        poses = fields["poses"]
        transl = fields["transl"]
        orient = human.spec.rig.t_pose_rotations[2:]
        axis_angles = torch.cat(
            (poses[..., :1, :], (orient.mT @ poses[..., 1:, :, None]).squeeze(-1)),
            dim=-2,
        )
        rotations = so3.exp(axis_angles)

        batch = torch.broadcast_shapes(transl.shape[:-1], rotations.shape[:-2])
        q = torch.cat(
            (
                transl.expand(*batch, 3),
                rotations.expand(*batch, _SOMA_POSE_JOINT_COUNT, 4).flatten(-2),
            ),
            dim=-1,
        )
        return human.bake(mass=mass, shape=fields["identity_coeffs"]), q, {}

    def to_fields(
        self,
        identity: Identity,
        q: torch.Tensor,
        *,
        streams: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | None]:
        coefficients = identity.values["shape"]
        orient = identity.human.spec.rig.t_pose_rotations[2:]

        # Each pose is orient_j log(q_j), and the Hips' is log(q_Hips).
        quaternions = q[..., 3:].unflatten(-1, (_SOMA_POSE_JOINT_COUNT, 4))
        rotations = so3.log(so3.normalize(quaternions))
        poses = torch.cat(
            (rotations[..., :1, :], (orient @ rotations[..., 1:, :, None]).squeeze(-1)),
            dim=-2,
        )

        return {
            "identity_coeffs": coefficients.expand(
                *q.shape[:-1], coefficients.shape[-1]
            ),
            "poses": poses,
            "transl": q[..., :3].clone(),
        }


def _pelvis(identity: Identity, streams: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Return the (..., 3) root offset of `identity`, moved by the streams.

    Only the stream groups that move joints add a motion.
    """
    pelvis = identity.root_offset
    for name, value in streams.items():
        basis = identity.human.stream_joint_bases.get(name)
        if basis is not None:
            pelvis = pelvis + torch.einsum("...n,cn->...c", value, basis[0])
    return pelvis


def _axis_angle(quaternion: torch.Tensor) -> torch.Tensor:
    """Return the axis-angles of scalar-last quaternions, keeping their sign.

    Unlike the principal SO(3) logarithm, a negative-scalar quaternion maps to an
    angle in (pi, 2 pi], so `so3.exp` gives back the quaternion itself, not only its
    rotation.

    Args:
        quaternion: (..., 4) scalar-last quaternions.

    Returns:
        (..., 3) axis-angles.
    """
    quaternion = so3.normalize(quaternion)
    vector = quaternion[..., :3]
    scalar = quaternion[..., 3:4]

    # The squared norm, not the norm, so that every derivative is finite at a zero
    # vector.
    sin_half_squared = vector.square().sum(dim=-1, keepdim=True)

    # The series takes over below a squared half-angle sine s^2 of 2e-4 (float64:
    # 1e-8), where its first dropped term in the second derivative (about 3 s^3) meets
    # the closed form's rounding there (about eps / s).
    series_cutoff = 1e-8 if quaternion.dtype == torch.float64 else 2e-4
    positive_singularity = (sin_half_squared < series_cutoff) & (scalar >= 0)

    # The closed form is selected only above 1e-14, so the clamp changes no selected
    # entry. Below, it keeps the unselected entries' derivatives finite, so none
    # passes 0 * inf through torch.where.
    safe_sin_half = sin_half_squared.clamp(min=1e-14).sqrt()
    angle = 2.0 * torch.atan2(safe_sin_half, scalar)
    full_factor = angle / safe_sin_half
    # 2 asin(s) / s = 2 + s^2 / 3 + O(s^4)
    taylor_factor = 2.0 + sin_half_squared / 3.0
    axis_angle = torch.where(positive_singularity, taylor_factor, full_factor) * vector

    negative_singularity = (sin_half_squared < 1e-14) & (scalar < 0)
    # Built without an item assignment: on CUDA, `fallback[..., 0] = x` fills through
    # a host read of x.
    fallback = torch.nn.functional.pad(torch.full_like(scalar, 2.0 * torch.pi), (0, 2))
    return torch.where(negative_singularity.expand_as(axis_angle), fallback, axis_angle)


__all__ = [
    "FLAMEClassic",
    "MANOClassic",
    "MHRClassic",
    "MHRFormat",
    "SMPLClassic",
    "SMPLFamilyFormat",
    "SMPLHClassic",
    "SMPLXClassic",
    "SOMAClassic",
    "SOMAFormat",
]
