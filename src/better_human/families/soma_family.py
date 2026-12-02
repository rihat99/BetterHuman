"""Loader of the NVIDIA SOMA family (SOMA-X v0.3.4, mid LOD).

`soma(...)` returns a `better_human.FamilySpec` with a `SOMARig`. Its identity group
`shape` takes the 128 upstream `identity_coeffs`. Upstream poses enter through
`better_human.from_classic` with a `better_human.families.SOMAClassic`.
"""

from __future__ import annotations

from pathlib import Path

import torch
from better_robot.lie.checks import check_dtype

from better_human.core.spec import FamilySpec, MLPCorrective, Parts
from better_human.io import FormatError, weight_path
from better_human.io.load import load_model_npz
from better_human.io.mass_data import shipped_density_tables
from better_human.io.schema import SOMA_CORRECTIVE_FIELDS, SOMA_SCHEMA

from ._checks import check_flags
from .classic import SOMAFormat
from .soma_rig import SOMARig

# The density category of each part, by its joint. The categories are SMPL's part
# names, each named after the joint at its proximal end, so a part takes the SMPL part
# that covers the same body segment. SOMA's Shoulder is the clavicle (SMPL collar), Arm
# the upper arm (SMPL shoulder), Leg the thigh (SMPL hip), Hand the palm (SMPL wrist),
# Foot the foot (SMPL ankle) and ToeBase the toes (SMPL foot).
_DENSITY_CATEGORIES = {
    "Hips": "pelvis",
    "Spine1": "spine1",
    "Spine2": "spine2",
    "Chest": "spine3",
    "Neck1": "neck",
    "Neck2": "neck",
    "Head": "head",
    "Jaw": "head",
    **{
        f"{side.title()}{segment}": f"{side}_{category}"
        for side in ("left", "right")
        for segment, category in (
            ("Shoulder", "collar"),
            ("Arm", "shoulder"),
            ("ForeArm", "elbow"),
            ("Hand", "wrist"),
            ("Leg", "hip"),
            ("Shin", "knee"),
            ("Foot", "ankle"),
            ("ToeBase", "foot"),
        )
    },
    **{
        f"{side.title()}Hand{finger}{segment}": f"{side}_hand"
        for side in ("left", "right")
        for finger, segments in (
            ("Thumb", "123"),
            ("Index", "1234"),
            ("Middle", "1234"),
            ("Ring", "1234"),
            ("Pinky", "1234"),
        )
        for segment in (*segments, "End")
    },
}


def soma(
    path: str | Path | None = None,
    *,
    correctives: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> FamilySpec:
    """Load the SOMA spec from a converted SOMA-X archive.

    The default archive is `$BETTERHUMAN_MODELS_DIR/SOMA/soma_mid.npz`, written by
    `tools/convert/soma`. The spec has 18056 vertices and 110 skin joints, and the
    identity basis `shape` (V, 3, 128). The 78 public joints are posable, and the 32
    twist helpers follow their limb segments. The spec is built once in `dtype` on
    `device`.

    Args:
        path: The archive, or None for the default archive.
        correctives: False drops the pose-corrective MLP.
        dtype: float32 or float64.
        device: The device of the spec, the CPU when None.

    Raises:
        ArgumentError: A `correctives` that is not a bool.
        DtypeMismatchError: A `dtype` that is not float32 or float64.
        FormatError: Correctives with a tanh hidden layer, or a part whose joint has
            no SOMA density category.
    """
    check_flags(correctives=correctives)
    check_dtype(dtype)
    device = torch.device("cpu" if device is None else device)

    path = weight_path("SOMA", "soma_mid.npz", path=path)
    arrays = load_model_npz(
        path, SOMA_SCHEMA, exclude_fields=() if correctives else SOMA_CORRECTIVE_FIELDS
    )

    def floats(name: str) -> torch.Tensor:
        return arrays[name].to(device=device, dtype=dtype)

    # The archive stores the corrective's output layer sparse, as row and column
    # indices, values and a dense shape.
    corrective = None
    if correctives:
        if bool(arrays["corrective_tanh"]):
            raise FormatError(
                "SOMA correctives with a tanh hidden layer are not supported; "
                "load with correctives=False"
            )
        rows, columns = arrays["corrective_output_indices"].to(device)
        values = floats("corrective_output_values")
        output_shape = arrays["corrective_output_shape"].tolist()
        output = values.new_zeros(output_shape).index_put_((rows, columns), values)
        first_layer = floats("corrective_first_layer").T.contiguous()
        corrective = MLPCorrective(first_layer, output)

    # A vertex joins the part of the public joint with its largest public skin weight,
    # so twist helpers count for their parent. The weights stay inline, so they are
    # freed inside the statement: as a named local they stayed on the device until
    # the loader returned.
    public_ids = arrays["public_joint_ids"].to(device)
    strongest = public_ids[arrays["public_skin_weights"].to(device).argmax(-1)]
    part_joints, part_ids = torch.unique(strongest, return_inverse=True)

    joint_names = tuple(str(name) for name in arrays["joint_names"])
    density_tables = shipped_density_tables()
    try:
        categories = tuple(
            _DENSITY_CATEGORIES[joint_names[joint]] for joint in part_joints.tolist()
        )
    except KeyError as error:
        raise FormatError(
            f"{path}: the part of joint {error.args[0]!r} has no SOMA density "
            "category; pass an archive tools/convert/soma wrote from SOMA-X"
        ) from None

    return FamilySpec(
        name="soma",
        template_vertices=floats("shape_mean"),
        faces=arrays["faces"].to(device),
        joint_names=joint_names,
        parents=tuple(arrays["joint_parents"].tolist()),
        file_joint_ids=torch.arange(len(joint_names), device=device),
        skin_weights=floats("skin_weights"),
        skin_indices=arrays["skin_indices"].to(device),
        identity_bases={"shape": floats("shape_basis")},
        stream_bases={},
        corrective=corrective,
        rig=SOMARig.from_arrays(arrays, dtype=dtype, device=device),
        parts=Parts(part_ids, tuple(part_joints.tolist()), categories, density_tables),
        classic=SOMAFormat(),
        up_axis=str(arrays["up_axis"]),
        provenance={"archive": str(arrays["provenance"])},
    )


__all__ = ["soma"]
