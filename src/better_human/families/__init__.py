"""Human families: their loaders and classic formats.

A loader turns weight files into a `better_human.FamilySpec`.
"""

from .classic import (
    FLAMEClassic,
    MANOClassic,
    MHRClassic,
    MHRFormat,
    SMPLClassic,
    SMPLFamilyFormat,
    SMPLHClassic,
    SMPLXClassic,
    SOMAClassic,
    SOMAFormat,
)
from .mhr_family import mhr
from .mhr_rig import MHRRig
from .regressed_rig import RegressedRig, drop_joints
from .smpl_family import flame, mano, smpl, smplh, smplx
from .soma_family import soma
from .soma_rig import SOMARig

__all__ = [
    "FLAMEClassic",
    "MANOClassic",
    "MHRClassic",
    "MHRFormat",
    "MHRRig",
    "RegressedRig",
    "SMPLClassic",
    "SMPLFamilyFormat",
    "SMPLHClassic",
    "SMPLXClassic",
    "SOMAClassic",
    "SOMAFormat",
    "SOMARig",
    "drop_joints",
    "flame",
    "mano",
    "mhr",
    "smpl",
    "smplh",
    "smplx",
    "soma",
]
