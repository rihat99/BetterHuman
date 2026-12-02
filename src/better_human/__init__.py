"""BetterHuman's public API.

Families are data, identities are baked once, and poses are streamed.
`__version__` is the installed distribution's version.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib import metadata as _metadata
from pathlib import Path
from typing import Literal

import torch
from better_robot.exceptions import UnknownNameError

from . import core, families, io, mass, studio, terms, viz
from .core import FamilySpec, HumanModel, HumanState, Identity
from .core.classic import from_classic, to_classic

__version__ = _metadata.version("better-human")

_LOADERS: dict[str, Callable[..., FamilySpec]] = {
    "flame": families.flame,
    "mano": families.mano,
    "mhr": families.mhr,
    "smpl": families.smpl,
    "smplh": families.smplh,
    "smplx": families.smplx,
    "soma": families.soma,
}


def load(
    family: Literal["flame", "mano", "mhr", "smpl", "smplh", "smplx", "soma"],
    path: str | Path | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
    density: str | float | torch.Tensor | None = "Dempster",
    contact_frames: Mapping[str, tuple[int, str | None]] | None = None,
    stream_joints: bool = True,
) -> HumanModel:
    """Load the `HumanModel` of a family with the family's default options.

    Family options (gender, `num_betas`, ...) go through
    `HumanModel.from_spec(families.smplx(path, gender=...), ...)`.

    Args:
        family: The body family.
        path: The weight file; by default it is found under `$BETTERHUMAN_MODELS_DIR`.
        dtype: The dtype the model is built in.
        device: The device the model is built on.
        density: As in `HumanModel.from_spec`.
        contact_frames: As in `HumanModel.from_spec`.
        stream_joints: As in `HumanModel.from_spec`.

    Raises:
        UnknownNameError: An unknown family.
        DtypeMismatchError: From the family loader, a `dtype` other than
            `torch.float32` or `torch.float64`, the floating dtypes BetterRobot
            computes in.
    """
    if family not in _LOADERS:
        raise UnknownNameError("family", family, valid=list(_LOADERS))

    spec = _LOADERS[family](path, dtype=dtype, device=device)
    return HumanModel.from_spec(
        spec,
        density=density,
        contact_frames=contact_frames,
        stream_joints=stream_joints,
    )


__all__ = [
    # subpackages
    "core",
    "families",
    "io",
    "mass",
    "terms",
    "viz",
    "studio",
    # first-level names
    "load",
    "HumanModel",
    "Identity",
    "HumanState",
    "FamilySpec",
    "from_classic",
    "to_classic",
    "__version__",
]
