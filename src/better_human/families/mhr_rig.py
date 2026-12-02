"""MHR rig: the authored joint tree as chains of BetterRobot revolutes.

The rig mirrors the Momentum Human Rig (pymomentum), with placements driven by the
proportions and Euler-angle corrective features. The native joints are the archive's
127 joints: `body_world` (the BetterRobot universe), `root` (a free flyer), then joints
whose local rotation is `pre_rotation Rz(z) Ry(y) Rx(x)`. Each of those is a chain of
BetterRobot revolutes, one per parameter-transform entry of its rotation rows, about
z, then y, then x. A joint without entries is fixed. Each pose parameter drives one
host revolute, its first entry of weight 1, else its first entry. Its other entries
mimic the host.

`q` (..., 132) is the root translation and quaternion, then the 125 host angles in
BetterRobot joint order, each its pose parameter times the host's weight. The 73
proportion parameters `p` place every joint at
`(offset + translation_basis p) s_parent` and scale it by
`s = s_parent exp2(scale_basis p)`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, final

import torch
from better_robot import JointFreeFlyer, Model, ModelBuilder
from better_robot.exceptions import ArgumentError
from better_robot.io import build_model
from better_robot.kinematics import full_configuration
from better_robot.lie import se3, so3
from better_robot.model import JointFixed, JointRevolute

from better_human.core.rig import Rig, RigBake, gravity
from better_human.io import FormatError

if TYPE_CHECKING:
    from better_human.core.spec import FamilySpec

# Model parameters 0 to 5 drive the root: translation, then Euler angles.
ROOT_COUNT = 6

# Parameter-transform rows per joint: translation xyz, rotation xyz, log2 scale.
CHANNELS = 7


@final
@dataclass(frozen=True, eq=False)
class MHRRig(Rig):
    """MHR rig tensors.

    The rig has J = 127 native joints, N = 125 pose parameters and P = 73 proportion
    parameters.

    Attributes:
        model: The BetterRobot model at zero proportions. `bake` re-places its
            `origin_joints`.
        native_joints: (J,) BetterRobot joint whose child body is each native joint,
            0 for `body_world`.
        origin_joints: (J - 1,) first BetterRobot joint of every native joint after
            `body_world`.
        parents: (J - 1,) native parent of every native joint after `body_world`.
        offsets: (J, 3) joint offsets in the parent frame, in metres.
        pre_rotations: (J, 4) xyzw pre-rotations.
        translation_basis: (J, 3, P) offset change per proportion parameter.
        scale_basis: (J, P) local log2 scale per proportion parameter.
        inverse_bind_poses: (J, 7) authored inverse bind poses.
        bind_joint_positions: (J, 3) bind pivots of the accumulated joint scales,
            which are the rest joints.
        root_transform: (6, 6) root channels (translation, Euler xyz) from the root
            parameters.
        pose_columns: (N,) model parameter of every host angle `q[..., 7:]`.
        host_weights: (N,) host angle per unit of its model parameter.
        proportion_columns: (P,) model parameters of the proportions.
        corrective_entries: (E,) full-configuration slot of every rotation entry of
            joints 2 and up.
        corrective_rows: (E, 3 (J - 2)) one-hot Euler angle of every entry, as the
            x, y and z of joints 2 and up.
    """

    model: Model
    native_joints: torch.Tensor
    origin_joints: torch.Tensor
    parents: torch.Tensor
    offsets: torch.Tensor
    pre_rotations: torch.Tensor
    translation_basis: torch.Tensor
    scale_basis: torch.Tensor
    inverse_bind_poses: torch.Tensor
    bind_joint_positions: torch.Tensor
    root_transform: torch.Tensor
    pose_columns: torch.Tensor
    host_weights: torch.Tensor
    proportion_columns: torch.Tensor
    corrective_entries: torch.Tensor
    corrective_rows: torch.Tensor

    def __repr__(self) -> str:
        return (
            f"MHRRig(joints={self.offsets.shape[0]}, "
            f"pose={self.pose_columns.shape[0]}, "
            f"proportions={self.proportion_columns.shape[0]}, "
            f"dtype={self.offsets.dtype}, device={self.offsets.device})"
        )

    @classmethod
    def from_arrays(
        cls, arrays: Mapping[str, Any], *, dtype: torch.dtype, device: torch.device
    ) -> MHRRig:
        """Build the rig from validated `mhr_lod*.npz` arrays.

        Args:
            arrays: The arrays of an archive that `tools/convert/mhr` wrote.
            dtype: The dtype of the floating rig tensors.
            device: The device of the rig.

        Raises:
            FormatError: Joint parents that do not precede their children, or a root
                pre-rotation that is not the identity.
        """
        if any(
            parent >= joint
            for joint, parent in enumerate(arrays["joint_parents"].tolist())
        ):
            raise FormatError(
                "MHR joint parents must precede their children; "
                "convert the archive again"
            )

        offsets = arrays["joint_translation_offsets"].to(dtype)
        pre_rotations = so3.normalize(arrays["joint_pre_rotations"].to(dtype))
        if not torch.equal(
            pre_rotations[1], pre_rotations.new_tensor((0.0, 0.0, 0.0, 1.0))
        ):
            raise FormatError(
                "MHR root pre-rotation must be the identity: "
                "q[:3] is the root's world translation"
            )

        kinds = arrays["model_parameter_channel_types"].tolist()
        proportions = [
            column
            for column, kind in enumerate(kinds)
            if kind in (0, 2) and column >= ROOT_COUNT
        ]

        # The dense parameter transform, (J, CHANNELS, model parameters), from its
        # sparse entries.
        rows = arrays["parameter_transform_rows"]
        columns = arrays["parameter_transform_columns"]
        transform = torch.zeros(len(offsets) * CHANNELS, len(kinds), dtype=dtype)
        values = arrays["parameter_transform_values"].to(dtype)
        transform.index_put_((rows, columns), values)
        transform = transform.unflatten(0, (len(offsets), CHANNELS))

        tensors = {
            **_joint_tree(arrays, offsets, pre_rotations, dtype, device),
            "offsets": offsets,
            "pre_rotations": pre_rotations,
            "translation_basis": transform[:, :3, proportions],
            "scale_basis": transform[:, 6, proportions],
            "inverse_bind_poses": se3.from_matrix(
                arrays["inverse_bind_matrices"].to(dtype)
            ),
            "bind_joint_positions": arrays["bind_matrices"].to(dtype)[..., :3, 3],
            "root_transform": transform[1, :ROOT_COUNT, :ROOT_COUNT].clone(),
            "parents": arrays["joint_parents"][1:],
            "proportion_columns": torch.tensor(proportions),
        }

        # `_joint_tree` builds the model on `device` already.
        return cls(
            **{
                name: value if name == "model" else value.to(device)
                for name, value in tensors.items()
            }
        )

    def build_model(
        self, spec: FamilySpec, *, frames: Sequence[tuple[str, str, torch.Tensor]]
    ) -> Model:
        """Return the model at zero proportions.

        `bake` re-places it per identity.

        Raises:
            ArgumentError: Any contact frames.
        """
        if frames:
            raise ArgumentError(
                "MHR does not support contact frames; load it with contact_frames=None"
            )
        return self.model

    def bake(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        shaped_vertices: torch.Tensor,
        identity: Mapping[str, torch.Tensor],
    ) -> RigBake:
        """Compute the placements and scaled inverse binds of the proportions.

        The accumulated joint scales `s` fold into the inverse binds
        `[s R_b | t_b - (s - 1) R_b c]`, with bind rotation `R_b`, translation `t_b`
        and pivot `c`, so skinning is one affine per joint. Each affine carries its
        pivot `c` to the joint whatever the proportions, so the rest joints are the
        pivots.

        Args:
            shaped_vertices: (I..., V, 3) rest vertices, kept as they are.
            identity: Holds the proportions `identity["proportions"]` (I..., P).
        """
        # Place every joint after `body_world` at (offset + translation_basis p)
        # s_parent, with its pre-rotation.
        proportions = identity["proportions"]
        delta = torch.einsum("...p,jcp->...jc", proportions, self.translation_basis)
        scales = self.joint_scales(spec, proportions)
        shifted_offsets = self.offsets[1:] + delta[..., 1:, :]
        translations = (
            shifted_offsets * scales.index_select(-1, self.parents)[..., None]
        )
        rotations = self.pre_rotations[1:].expand(*translations.shape[:-1], 4)

        # The placements re-place the first BetterRobot joint of each native joint.
        base = model.joint_placements
        expanded = base.expand(*translations.shape[:-2], *base.shape)
        # The new origins stay inline, so they are freed inside this statement: as a
        # named local they raised the CUDA memory peak of an MHR bake.
        placements = expanded.index_copy(
            -2, self.origin_joints, torch.cat((translations, rotations), dim=-1)
        )

        # Fold the joint scales into the inverse binds about their pivots.
        bind_rotations = so3.to_matrix(self.inverse_bind_poses[..., 3:])
        pivots = (bind_rotations @ self.bind_joint_positions[..., None]).squeeze(-1)
        bind_translations = (
            self.inverse_bind_poses[..., :3] - (scales - 1.0)[..., None] * pivots
        )

        return RigBake(
            joint_placements=placements,
            rest_vertices=shaped_vertices,
            rest_joint_translations=self.bind_joint_positions.expand(*scales.shape, 3),
            inverse_bind_affines=torch.cat(
                (
                    scales[..., None, None] * bind_rotations,
                    bind_translations[..., None],
                ),
                -1,
            ),
            root_offset=placements.new_zeros((*placements.shape[:-2], 3)),
        )

    def joint_scales(self, spec: FamilySpec, proportions: torch.Tensor) -> torch.Tensor:
        """Compute the accumulated uniform scale of every joint.

        Args:
            proportions: (I..., P) proportion parameters.

        Returns:
            (I..., J) accumulated joint scales.
        """
        logs = torch.einsum("...p,jp->...j", proportions, self.scale_basis)

        # exp2 joint by joint (torch's scalar path) matches the float32 oracle on every
        # golden. One vectorised exp2 over all joints differs by up to an ulp, more than
        # the 1e-7 scale gate allows above 1.
        scales = [torch.exp2(logs[..., 0])]
        for joint, parent in enumerate(spec.parents[1:], start=1):
            scales.append(scales[parent] * torch.exp2(logs[..., joint]))
        return torch.stack(scales, dim=-1)

    def joint_ids(self, spec: FamilySpec, model: Model) -> torch.Tensor:
        return self.native_joints

    def corrective_features(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        q: torch.Tensor,
        identity: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute the 6D features of the Euler angles of every joint after `root`.

        Args:
            q: (..., 132) configuration.

        Returns:
            (..., 6 (J - 2)) features.
        """
        # Each Euler angle sums the revolutes of its entries, read from the full
        # configuration.
        entries = full_configuration(model, q).index_select(-1, self.corrective_entries)
        euler_angles = (entries @ self.corrective_rows).unflatten(-1, (-1, 3))
        return _pose_feature_6d_from_euler(euler_angles)


def _joint_tree(
    arrays: Mapping[str, Any],
    offsets: torch.Tensor,
    pre_rotations: torch.Tensor,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Build the BetterRobot tree and its `MHRRig` bindings.

    The tree comes from the rotation entries of the parameter transform. The keys are
    `model`, `native_joints`, `origin_joints`, `pose_columns`, `host_weights`,
    `corrective_entries` and `corrective_rows`.
    """
    names = [str(name) for name in arrays["joint_names"]]
    parameters = [str(name) for name in arrays["model_parameter_names"]]
    parents = arrays["joint_parents"].tolist()
    lower = arrays["model_parameter_lower_limits"].tolist()
    upper = arrays["model_parameter_upper_limits"].tolist()
    sparse = zip(
        *(
            arrays[f"parameter_transform_{key}"].tolist()
            for key in ("rows", "columns", "values")
        )
    )

    # The rotation entries (entry, joint, channel, column, weight) of joints 2 and up.
    entries = [
        (entry, *divmod(row, CHANNELS), column, weight)
        for entry, (row, column, weight) in enumerate(sparse)
        if row // CHANNELS >= 2 and row % CHANNELS in (3, 4, 5)
    ]

    # The host entry of every pose parameter: its first entry of weight 1, else its
    # first entry.
    hosts: dict[int, tuple[int, float]] = {}
    for entry, _, _, column, weight in sorted(
        entries, key=lambda item: (item[4] != 1.0, item[0])
    ):
        hosts.setdefault(column, (entry, weight))

    # The root is a free flyer under the world.
    up_axis = str(arrays["up_axis"])
    builder = ModelBuilder("mhr", gravity=gravity(up_axis))
    root = builder.add_body(names[1])
    builder.add_joint(
        "root",
        kind=JointFreeFlyer(),
        parent="world",
        child=root,
        origin=torch.cat((offsets[1], pre_rotations[1])),
    )

    # Each native joint after the root becomes a chain of revolutes, or a fixed joint.
    # Per native joint, `bodies` holds its last body, `first` its first BetterRobot
    # joint and `last` its last one.
    bodies = ["world", root]
    first = ["root"]
    last = ["universe", "root"]
    entry_joints = {}
    axes = {3: (1.0, 0.0, 0.0), 4: (0.0, 1.0, 0.0), 5: (0.0, 0.0, 1.0)}
    for joint in range(2, len(names)):
        parent = bodies[parents[joint]]
        origin = torch.cat((offsets[joint], pre_rotations[joint]))

        # The joint's revolutes about z, then y, then x, each in entry order.
        chain = sorted(
            (item for item in entries if item[1] == joint),
            key=lambda item: (-item[2], item[0]),
        )

        # A joint without entries is fixed.
        if not chain:
            child = builder.add_body(names[joint])
            name = builder.add_joint(
                f"mhr_fixed_{names[joint]}",
                kind=JointFixed(),
                parent=parent,
                child=child,
                origin=origin,
            )
            parent = child

        # The last revolute's child body carries the native joint's name.
        for link, (entry, _, channel, column, weight) in enumerate(chain):
            child = builder.add_body(
                names[joint] if link == len(chain) - 1 else f"mhr_node_{joint}_{link}"
            )

            # A host revolute takes its parameter's limits, and any other entry mimics
            # its host.
            host, host_weight = hosts[column]
            if entry == host:
                name = parameters[column]
                low, high = sorted(
                    (lower[column] * host_weight, upper[column] * host_weight)
                )
                drive = {"lower": low, "upper": high}
            else:
                name = f"mhr_mimic_{entry}_{parameters[column]}"
                drive = {
                    "mimic_source": parameters[column],
                    "mimic_multiplier": weight / host_weight,
                }

            # The first revolute carries the joint's offset and pre-rotation.
            kind = JointRevolute(axis=axes[channel])
            at = origin if link == 0 else None
            builder.add_joint(
                name, kind=kind, parent=parent, child=child, origin=at, **drive
            )
            entry_joints[entry] = name
            parent = child

        bodies.append(parent)
        first.append(entry_joints[chain[0][0]] if chain else name)
        last.append(name)

    model = build_model(builder.finalize(), dtype=dtype, device=device)
    dims = (model.nq, model.nv, model.nq_full, model.nv_full)
    if (
        dims != (132, 131, 179, 178)
        or model.joint_names[1] != "root"
        or model.idx_qs[1] != 0
    ):
        raise FormatError(
            f"unexpected MHR tree: (nq, nv, nq_full, nv_full) = {dims}, "
            "root free flyer not at q[:7]"
        )

    # Every host angle has one q slot after the root: sorting the hosts by slot gives
    # the q order.
    pose_columns = sorted(
        hosts, key=lambda column: model.idx_qs[model.joint_id(parameters[column])]
    )

    # The corrective reads every entry's full-configuration slot into its Euler angle.
    full_slots = [
        model.idx_qs_full[model.joint_id(entry_joints[entry])] for entry, *_ in entries
    ]
    euler_ids = torch.tensor(
        [(joint - 2) * 3 + channel - 3 for _, joint, channel, _, _ in entries]
    )

    return {
        "model": model,
        "native_joints": torch.tensor([model.joint_id(name) for name in last]),
        "origin_joints": torch.tensor([model.joint_id(name) for name in first]),
        "pose_columns": torch.tensor(pose_columns),
        "host_weights": torch.tensor(
            [hosts[column][1] for column in pose_columns], dtype=dtype
        ),
        "corrective_entries": torch.tensor(full_slots),
        "corrective_rows": torch.nn.functional.one_hot(
            euler_ids, 3 * (len(names) - 2)
        ).to(dtype),
    }


def _pose_feature_6d_from_euler(joint_euler_angles: torch.Tensor) -> torch.Tensor:
    """Return MHR-style 6D features from local XYZ Euler channels.

    The local rotation is `Rz(rz) @ Ry(ry) @ Rx(rx)`. The first two matrix columns,
    minus their identity values, are flattened.

    Args:
        joint_euler_angles: (..., J, 3) angles `rx, ry, rz` of each joint.

    Returns:
        (..., J * 6) features.
    """
    cosine = torch.cos(joint_euler_angles)
    sine = torch.sin(joint_euler_angles)
    cx, cy, cz = cosine.unbind(dim=-1)
    sx, sy, sz = sine.unbind(dim=-1)

    # The first two columns of Rz Ry Rx.
    feature = torch.stack(
        (
            cy * cz,
            cy * sz,
            -sy,
            -cx * sz + sx * sy * cz,
            cx * cz + sx * sy * sz,
            sx * cy,
        ),
        dim=-1,
    )

    identity = feature.new_tensor((1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
    return (feature - identity).flatten(start_dim=-2)


__all__ = ["MHRRig"]
