"""One loader for the SMPL family: SMPL, SMPL-H, SMPL-X, MANO and FLAME.

Each model is a weight file plus a table. Each loader builds in `dtype` torch.float32
or torch.float64 and raises `DtypeMismatchError` for another, like every family
loader.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import torch
from better_robot.exceptions import ArgumentError, UnknownNameError
from better_robot.lie.checks import check_dtype

from better_human.core.skinning import top_k_skin
from better_human.core.spec import FamilySpec, Landmarks, LinearCorrective, Parts
from better_human.io import FormatError, weight_path
from better_human.io.load import load_model_npz
from better_human.io.mass_data import shipped_density_tables, shipped_segmentation
from better_human.io.schema import (
    FLAME_SCHEMA,
    MANO_SCHEMA,
    SMPL_SCHEMA,
    SMPLH_SCHEMA,
    SMPLX_SCHEMA,
)
from better_human.mass import segment_vertices

from . import _tables
from ._checks import check_flags
from .classic import (
    FLAMEClassic,
    MANOClassic,
    SMPLClassic,
    SMPLFamilyFormat,
    SMPLHClassic,
    SMPLXClassic,
)
from .regressed_rig import RegressedRig, _JointData, _reduce_joints

SMPLX_SHAPE_DIM, SMPLX_EXPRESSION_DIM = 300, 100
FLAME_SHAPE_DIM, FLAME_EXPRESSION_DIM = 300, 100
HAND_DIM = 45


def _gender(
    gender: str, choices: tuple[str, ...] = ("female", "male", "neutral")
) -> str:
    normalized = gender.lower()
    if normalized not in choices:
        raise UnknownNameError("gender", gender, valid=list(choices))
    return normalized


def _check_width(name: str, value: int, limit: int) -> int:
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 1
        or value > limit
    ):
        raise ArgumentError(f"{name} must be an int in [1, {limit}], got {value!r}")
    return value


def _pose_fields(
    table: _tables.FamilyTable, *counts: tuple[str, int]
) -> dict[str, tuple[str, ...]]:
    """Map each classic pose field to its native joints.

    Args:
        table: The family's table.
        counts: (field, joint count) pairs, in native order after the root.
    """
    fields = {}
    start = 1
    for name, count in counts:
        fields[name] = table.joint_names[start : start + count]
        start += count
    return fields


def _parents_from_kintree(kintree_table: torch.Tensor) -> tuple[int, ...]:
    """Resolve a two-row native-id kintree table to column parent indices."""
    joint_ids = [int(value) for value in kintree_table[1].tolist()]
    columns_by_id = {joint_id: column for column, joint_id in enumerate(joint_ids)}

    parents = [-1]
    for column in range(1, len(joint_ids)):
        parent_id = int(kintree_table[0, column])
        if parent_id not in columns_by_id:
            raise FormatError(
                f"kintree parent id {parent_id} for joint column {column} "
                "does not exist"
            )
        parents.append(columns_by_id[parent_id])
    return tuple(parents)


def _load_family(
    table: _tables.FamilyTable,
    path: Path,
    arrays: Mapping[str, torch.Tensor],
    *,
    identity: Mapping[str, int],
    streams: Mapping[str, int] = {},
    columns: Mapping[str, slice] | None = None,
    drop: Sequence[str] = (),
    side: str | None = None,
    classic: SMPLFamilyFormat,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> FamilySpec:
    """Build a `FamilySpec` from the arrays of the SMPL-family file `path`.

    The arrays are reduced in float64, then the spec is built once in `dtype` on
    `device`. `classic`, with the hand pose PCA, must already be there.

    Args:
        table: The family's table.
        path: The weight file, named in errors.
        arrays: The file's arrays, from `io.load.load_model_npz`.
        identity: The requested width of each identity blend group.
        streams: The requested width of each stream blend group.
        columns: Where each group lives in `shapedirs`. None means one group `betas`
            that spans the file.
        drop: Terminal joints to remove (hands, face).
        side: MANO's side, which fills its `{side}` density categories.
        classic: The family's classic format.

    Raises:
        FormatError: A file with another vertex or joint count than the table.
        ArgumentError: A group wider than its columns in the file.
    """
    num_vertices = arrays["v_template"].shape[0]
    if num_vertices != table.num_vertices:
        raise FormatError(
            f"{path}: {table.name} weights hold {num_vertices} vertices; "
            f"expected {table.num_vertices}. "
            f"Pass an unmodified {table.name} file."
        )
    joint_count = arrays["weights"].shape[-1]
    if joint_count != len(table.joint_names):
        raise FormatError(
            f"{table.name} weights hold {joint_count} joints; "
            f"expected {len(table.joint_names)}. "
            f"Pass an unmodified {table.name} file."
        )

    # Cut each blend group to its requested width.
    device = torch.device("cpu" if device is None else device)
    shapedirs = arrays["shapedirs"]
    columns = columns or {"betas": slice(0, shapedirs.shape[-1])}
    bases: dict[str, torch.Tensor] = {}
    for name, width in (*identity.items(), *streams.items()):
        start = columns[name].start
        available = columns[name].stop - columns[name].start
        if width > available:
            raise ArgumentError(
                f"num_{name}={width} exceeds the {available} {name} columns of "
                f"{path}; pass at most that"
            )
        # A copy: a view would keep every column of the file alive (SMPL-X: 400 of
        # them) in the spec.
        bases[name] = shapedirs[..., start : start + width].to(
            device=device, dtype=dtype, copy=True
        )

    # The file's per-joint arrays in float64, with one part per joint.
    posedirs = arrays["posedirs"].to(torch.float64)
    weights, indices = top_k_skin(arrays["weights"].to(torch.float64))
    closed_faces = None
    if table.closed_segmentation is not None:
        _, closed_faces = shipped_segmentation(table.closed_segmentation)
        closed_faces = {part: faces.to(device) for part, faces in closed_faces.items()}
    density_tables = shipped_density_tables()
    file_data = _JointData(
        table.joint_names,
        _parents_from_kintree(arrays["kintree_table"]),
        torch.arange(joint_count),
        arrays["J_regressor"].to(torch.float64),
        weights,
        indices,
        posedirs.reshape(-1, posedirs.shape[-1]).T.contiguous(),
        Parts(
            segment_vertices(weights, indices),
            tuple(range(joint_count)),
            tuple(category.format(side=side) for category in table.density_categories),
            density_tables,
            closed_faces,
        ),
    )

    # Drop the joints of `drop`.
    data = _reduce_joints(file_data, [table.joint_names.index(name) for name in drop])

    landmarks = None
    if table.keypoint_vertex_ids:
        landmarks = Landmarks(
            table.keypoint_names, torch.tensor(table.keypoint_vertex_ids, device=device)
        )

    return FamilySpec(
        name=table.name,
        template_vertices=arrays["v_template"].to(device=device, dtype=dtype),
        faces=arrays["f"].to(device=device, dtype=torch.long),
        joint_names=data.joint_names,
        parents=data.parents,
        file_joint_ids=data.file_joint_ids.to(device),
        skin_weights=data.skin_weights.to(device=device, dtype=dtype),
        skin_indices=data.skin_indices.to(device),
        identity_bases={name: bases[name] for name in identity},
        stream_bases={name: bases[name] for name in streams},
        corrective=LinearCorrective(data.posedirs.to(device=device, dtype=dtype)),
        rig=RegressedRig(
            data.joint_regressor.to(device=device, dtype=dtype),
            torch.tensor(data.parents[1:], dtype=torch.long, device=device),
        ),
        parts=replace(data.parts, ids=data.parts.ids.to(device)),
        classic=classic,
        landmarks=landmarks,
    )


def smpl(
    path: str | Path | None = None,
    *,
    gender: str = "neutral",
    num_betas: int = 10,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> FamilySpec:
    """Load SMPL, with 24 joints and 6890 vertices.

    Args:
        path: The weight file, or None for the file of `gender` under
            `$BETTERHUMAN_MODELS_DIR/smpl`.
        gender: "female", "male" or "neutral", in any case.
        num_betas: The width of the identity group `betas`, 1 to 300.
        dtype: float32 or float64.
        device: The device of the spec, the CPU when None.

    Raises:
        ArgumentError: A `num_betas` out of range or wider than the file.
        DtypeMismatchError: Another `dtype`.
        FormatError: A file with another vertex or joint count.
        UnknownNameError: Another `gender`.
    """
    check_dtype(dtype)
    gender = _gender(gender)

    filename = _tables.SMPL.file_pattern.format(gender=gender.upper())
    path = weight_path(_tables.SMPL.folder, filename, path=path)

    return _load_family(
        _tables.SMPL,
        path,
        load_model_npz(path, SMPL_SCHEMA),
        identity={"betas": _check_width("num_betas", num_betas, 300)},
        classic=SMPLFamilyFormat(
            SMPLClassic, _pose_fields(_tables.SMPL, ("body_pose", 23))
        ),
        dtype=dtype,
        device=device,
    )


def smplh(
    path: str | Path | None = None,
    *,
    gender: str = "neutral",
    num_betas: int = 16,
    hands: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> FamilySpec:
    """Load SMPL+H, with 52 joints.

    The hand pose is given per joint, because the file ships no hand PCA.

    Args:
        path: The weight file, or None for the file of `gender` under
            `$BETTERHUMAN_MODELS_DIR/smplh`.
        gender: "female", "male" or "neutral", in any case.
        num_betas: The width of the identity group `betas`, 1 to 300.
        hands: False drops the hand joints.
        dtype: float32 or float64.
        device: The device of the spec, the CPU when None.

    Raises:
        ArgumentError: A `num_betas` out of range or wider than the file, or a flag
            that is not a bool.
        DtypeMismatchError: Another `dtype`.
        FormatError: A file with another vertex or joint count.
        UnknownNameError: Another `gender`.
    """
    check_flags(hands=hands)
    check_dtype(dtype)
    gender = _gender(gender)
    table = _tables.SMPLH
    path = weight_path(
        table.folder, table.file_pattern.format(gender_lower=gender), path=path
    )

    drop = (
        ()
        if hands
        else tuple(
            table.joint_names[j]
            for j in (*table.left_hand_joints, *table.right_hand_joints)
        )
    )

    return _load_family(
        table,
        path,
        load_model_npz(path, SMPLH_SCHEMA),
        identity={"betas": _check_width("num_betas", num_betas, 300)},
        drop=drop,
        classic=SMPLFamilyFormat(
            SMPLHClassic,
            _pose_fields(
                table,
                ("body_pose", 21),
                ("left_hand_pose", 15),
                ("right_hand_pose", 15),
            ),
        ),
        dtype=dtype,
        device=device,
    )


def smplx(
    path: str | Path | None = None,
    *,
    gender: str = "neutral",
    num_betas: int = 16,
    num_expression: int = 10,
    hands: bool = True,
    face: bool = True,
    flat_hand_mean: bool = False,
    num_pca_comps: int | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> FamilySpec:
    """Load SMPL-X, with 55 joints and 10475 vertices.

    Expression is a stream group.

    Args:
        path: The weight file, or None for the file of `gender` under
            `$BETTERHUMAN_MODELS_DIR/smplx`.
        gender: "female", "male" or "neutral", in any case.
        num_betas: The width of the identity group `betas`, 1 to 300.
        num_expression: The width of the stream group `expression`, 1 to 100.
        hands: False drops the hand joints.
        face: False drops the expression and the face joints.
        flat_hand_mean: True drops the hand mean pose.
        num_pca_comps: 1 to 45 makes the classic hand poses (..., num_pca_comps)
            PCA coefficients. None keeps full 45-D axis-angles.
        dtype: float32 or float64.
        device: The device of the spec, the CPU when None.

    Raises:
        ArgumentError: A width out of range or wider than the file, or a flag that is
            not a bool.
        DtypeMismatchError: Another `dtype`.
        FormatError: A file with another vertex or joint count.
        UnknownNameError: Another `gender`.
    """
    check_flags(hands=hands, face=face, flat_hand_mean=flat_hand_mean)
    check_dtype(dtype)
    gender = _gender(gender)
    if num_pca_comps is not None:
        _check_width("num_pca_comps", num_pca_comps, HAND_DIM)

    table = _tables.SMPLX
    filename = table.file_pattern.format(gender=gender.upper())
    path = weight_path(table.folder, filename, path=path)
    arrays = load_model_npz(path, SMPLX_SCHEMA)

    def floats(name: str) -> torch.Tensor:
        return arrays[name].to(device=device, dtype=dtype)

    # The classic format holds the hand mean pose and the hand PCA.
    hand_fields = {"left_hand_pose": "l", "right_hand_pose": "r"}
    classic = SMPLFamilyFormat(
        SMPLXClassic,
        _pose_fields(
            table,
            ("body_pose", 21),
            ("jaw_pose", 1),
            ("leye_pose", 1),
            ("reye_pose", 1),
            ("left_hand_pose", 15),
            ("right_hand_pose", 15),
        ),
        hand_means={}
        if flat_hand_mean
        else {
            name: floats(f"hands_mean{suffix}") for name, suffix in hand_fields.items()
        },
        hand_components={}
        if num_pca_comps is None
        else {
            name: floats(f"hands_components{suffix}")[:num_pca_comps]
            for name, suffix in hand_fields.items()
        },
    )

    drop = []
    if not face:
        drop += [table.joint_names[j] for j in table.face_joints]
    if not hands:
        drop += [
            table.joint_names[j]
            for j in (*table.left_hand_joints, *table.right_hand_joints)
        ]

    streams = (
        {
            "expression": _check_width(
                "num_expression", num_expression, SMPLX_EXPRESSION_DIM
            )
        }
        if face
        else {}
    )

    return _load_family(
        table,
        path,
        arrays,
        identity={"betas": _check_width("num_betas", num_betas, SMPLX_SHAPE_DIM)},
        streams=streams,
        columns={
            "betas": slice(0, SMPLX_SHAPE_DIM),
            "expression": slice(
                SMPLX_SHAPE_DIM, SMPLX_SHAPE_DIM + SMPLX_EXPRESSION_DIM
            ),
        },
        drop=drop,
        classic=classic,
        dtype=dtype,
        device=device,
    )


def mano(
    path: str | Path | None = None,
    *,
    side: str = "right",
    num_betas: int = 10,
    flat_hand_mean: bool = False,
    num_pca_comps: int | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> FamilySpec:
    """Load the MANO hand, with 16 joints and 778 vertices.

    Args:
        path: The weight file, or None for the file of `side` under
            `$BETTERHUMAN_MODELS_DIR/mano`.
        side: "left" or "right".
        num_betas: The width of the identity group `betas`, 1 to 10.
        flat_hand_mean: True drops the hand mean pose.
        num_pca_comps: 1 to 45 makes the classic hand pose (..., num_pca_comps) PCA
            coefficients. None keeps full 45-D axis-angles.
        dtype: float32 or float64.
        device: The device of the spec, the CPU when None.

    Raises:
        ArgumentError: A width out of range or wider than the file, or a flag that is
            not a bool.
        DtypeMismatchError: Another `dtype`.
        FormatError: A file with another vertex or joint count.
        UnknownNameError: Another `side`.
    """
    check_flags(flat_hand_mean=flat_hand_mean)
    check_dtype(dtype)
    if side not in {"left", "right"}:
        raise UnknownNameError("side", side, valid=["left", "right"])
    if num_pca_comps is not None:
        _check_width("num_pca_comps", num_pca_comps, HAND_DIM)

    table = _tables.MANO
    filename = table.file_pattern.format(side=side.upper())
    path = weight_path(table.folder, filename, path=path)
    arrays = load_model_npz(path, MANO_SCHEMA)

    # The classic format holds the hand mean pose and the hand PCA.
    components = arrays["hands_components"].to(device=device, dtype=dtype)
    classic = SMPLFamilyFormat(
        MANOClassic,
        _pose_fields(table, ("hand_pose", 15)),
        hand_means={}
        if flat_hand_mean
        else {"hand_pose": arrays["hands_mean"].to(device=device, dtype=dtype)},
        hand_components={}
        if num_pca_comps is None
        else {"hand_pose": components[:num_pca_comps]},
    )

    return _load_family(
        table,
        path,
        arrays,
        identity={"betas": _check_width("num_betas", num_betas, 10)},
        side=side,
        classic=classic,
        dtype=dtype,
        device=device,
    )


def flame(
    path: str | Path | None = None,
    *,
    gender: str = "generic",
    num_betas: int = 100,
    num_expression: int = 50,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> FamilySpec:
    """Load the FLAME head, with 5 joints and 5023 vertices.

    Expression is a stream group, as in SMPL-X.

    Args:
        path: The weight file, or None for the file of `gender` under
            `$BETTERHUMAN_MODELS_DIR/flame`.
        gender: "female", "generic" or "male", in any case.
        num_betas: The width of the identity group `betas`, 1 to 300.
        num_expression: The width of the stream group `expression`, 1 to 100.
        dtype: float32 or float64.
        device: The device of the spec, the CPU when None.

    Raises:
        ArgumentError: A width out of range or wider than the file.
        DtypeMismatchError: Another `dtype`.
        FormatError: A file with another vertex or joint count.
        UnknownNameError: Another `gender`.
    """
    check_dtype(dtype)
    gender = _gender(gender, ("female", "generic", "male"))

    table = _tables.FLAME
    path = weight_path(
        table.folder, table.file_pattern.format(gender=gender), path=path
    )

    return _load_family(
        table,
        path,
        load_model_npz(path, FLAME_SCHEMA),
        identity={"betas": _check_width("num_betas", num_betas, FLAME_SHAPE_DIM)},
        streams={
            "expression": _check_width(
                "num_expression", num_expression, FLAME_EXPRESSION_DIM
            )
        },
        columns={
            "betas": slice(0, FLAME_SHAPE_DIM),
            "expression": slice(
                FLAME_SHAPE_DIM, FLAME_SHAPE_DIM + FLAME_EXPRESSION_DIM
            ),
        },
        classic=SMPLFamilyFormat(
            FLAMEClassic,
            _pose_fields(
                table,
                ("neck_pose", 1),
                ("jaw_pose", 1),
                ("leye_pose", 1),
                ("reye_pose", 1),
            ),
        ),
        dtype=dtype,
        device=device,
    )


__all__ = ["flame", "mano", "smpl", "smplh", "smplx"]
