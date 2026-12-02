"""Where SMPL-X's vertices lie on the MHR mesh, from MHR's authors.

`assets/NOTICE` names the source.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

_MAPPING = Path(__file__).parent / "assets" / "mhr2smplx_mapping.npz"


def mhr_to_smplx_mapping(
    *, dtype: torch.dtype = torch.float32, device: torch.device | str | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the MHR triangle that each SMPL-X vertex lies on.

    The triangles are those of MHR at level of detail 1 (`bh.load("mhr").spec.faces`),
    so SMPL-X's vertices on an MHR mesh `vertices (..., V, 3)` are
    `(vertices[..., faces[triangle_ids], :] * barycentric[..., None]).sum(-2)`. The
    table is MHR's `mhr2smplx_mapping.npz` (Apache-2.0), shipped unchanged.

    Args:
        dtype: The dtype of `barycentric`, which is cast to it.
        device: The device of both tensors.

    Returns:
        (10475,) long `triangle_ids`, the MHR triangle of each SMPL-X vertex, and
        (10475, 3) `barycentric`, the vertex's barycentric coordinates in it.
    """
    with np.load(_MAPPING, allow_pickle=False) as mapping:
        triangle_ids = torch.as_tensor(
            mapping["triangle_ids"], dtype=torch.long, device=device
        )
        barycentric = torch.as_tensor(
            mapping["baryc_coords"], dtype=dtype, device=device
        )
    return triangle_ids, barycentric
