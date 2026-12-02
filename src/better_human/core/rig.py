"""`Rig`: identity to joint placements, configuration to the corrective.

A rig is the one behavioural part of a `better_human.FamilySpec`. The families define
three: `RegressedRig` (SMPL family), `MHRRig` and `SOMARig`.

A rig implements the four abstract members. The four hooks below have defaults for a
rig whose streams move no joint, whose native joint frames are BetterRobot's, and
that cannot drop joints.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, final

import torch
from better_robot import KinematicState, Model
from better_robot.exceptions import ArgumentError

if TYPE_CHECKING:
    from .spec import FamilySpec


@final
@dataclass(frozen=True, eq=False)
class RigBake:
    """The identity-dependent kinematic values of one bake.

    The leading dims are the identity batch I....

    Attributes:
        joint_placements: (I..., nj, 7) placements for the BetterRobot model, whose
            joint 0 is the universe.
        rest_vertices: (I..., V, 3) skinning rest mesh, with the root at the origin.
        rest_joint_translations: (I..., J, 3) native joints in the skinning rest
            frame.
        inverse_bind_affines: (I..., J, 3, 4) affine map from the rest frame into
            each native joint's frame. Skinning composes the world joint transforms
            with it (`skin_affines`).
        root_offset: (I..., 3) root position from the native origin;
            `transl + root_offset` places the root.
    """

    joint_placements: torch.Tensor
    rest_vertices: torch.Tensor
    rest_joint_translations: torch.Tensor
    inverse_bind_affines: torch.Tensor
    root_offset: torch.Tensor

    def __repr__(self) -> str:
        vertices = self.rest_vertices.shape[-2]
        joints = self.rest_joint_translations.shape[-2]
        return (
            f"RigBake(batch={tuple(self.root_offset.shape[:-1])}, vertices={vertices}, "
            f"joints={joints}, dtype={self.root_offset.dtype}, "
            f"device={self.root_offset.device})"
        )


class Rig(ABC):
    """The behaviour of a family.

    A rig builds the family's BetterRobot model, bakes an identity, numbers the
    joints and computes the corrective features.
    """

    @abstractmethod
    def build_model(
        self,
        spec: FamilySpec,
        *,
        frames: Sequence[tuple[str, str, torch.Tensor]],
    ) -> Model:
        """Build the BetterRobot model, with bodies named after `spec.joint_names`.

        The model has the spec's dtype and device.

        Args:
            frames: Operational frames to attach, each as
                `(name, parent joint name, placement (7,))`. A rig that cannot
                place them raises.
        """

    @abstractmethod
    def bake(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        shaped_vertices: torch.Tensor,
        identity: Mapping[str, torch.Tensor],
    ) -> RigBake:
        """Bake one identity, or an identity batch, into kinematic values.

        Args:
            shaped_vertices: (I..., V, 3) template plus the identity blend shapes.
            identity: (I..., n) value of each identity group, by group name.
        """

    @abstractmethod
    def joint_ids(self, spec: FamilySpec, model: Model) -> torch.Tensor:
        """Return the (J,) BetterRobot joint id of each native joint."""

    @abstractmethod
    def corrective_features(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        q: torch.Tensor,
        identity: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute the features that the corrective reads.

        Args:
            q: (..., nq) configuration.
            identity: (I..., n) identity group values of the bake. A rig whose
                corrective depends on shape (STAR, SUPR) reads them.

        Returns:
            (..., P) features.
        """

    def joint_transforms(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        kinematics: KinematicState,
    ) -> torch.Tensor:
        """Return the (..., J, 3, 4) world `[R | p]` of the native joints.

        By default they are BetterRobot's joint transforms. Positions are
        BetterRobot's joint translations, and a rig only post-processes the
        rotations that BetterRobot cannot model.
        """
        return kinematics.joint_transforms.index_select(-3, self.joint_ids(spec, model))

    def stream_joint_basis(self, spec: FamilySpec, name: str) -> torch.Tensor | None:
        """Return the (J, 3, n) joint motion of stream group `name`, or None.

        None, the default, means that the group moves no joint. A rig whose streams
        move joints returns a basis here and placements from `placements_from_rest`.
        It binds every joint at its rest joint translation, so a stream shift of the
        rest joints shifts the binds.
        """
        return None

    def placements_from_rest(
        self,
        spec: FamilySpec,
        model: Model,
        *,
        rest_joint_translations: torch.Tensor,
    ) -> torch.Tensor | None:
        """Return the (..., nj, 7) placements for shifted rest joints, or None.

        None, the default, means that streams move no joint.

        Args:
            rest_joint_translations: (..., J, 3) rest joints after the stream shift.
        """
        return None

    def without_joints(
        self,
        spec: FamilySpec,
        dropped: Sequence[int],
    ) -> FamilySpec | None:
        """Return `spec` without the terminal subtrees rooted at joints `dropped`.

        `dropped` holds native joint indices. None, the default, means that the rig
        cannot drop joints, and `families.drop_joints` then raises.
        """
        return None


def gravity(up_axis: str) -> tuple[float, float, float]:
    """Return the (3,) world gravity, 9.81 m/s² against `up_axis`.

    Args:
        up_axis: A sign and an axis, such as "+y" or "-z".

    Raises:
        ArgumentError: Another `up_axis`.
    """
    if up_axis not in _UP_AXES:
        raise ArgumentError(
            f"up_axis={up_axis!r} is not one of {list(_UP_AXES)}; "
            "pass a sign and an axis, e.g. '+y'",
        )

    sign = up_axis[0]
    axis = "xyz".index(up_axis[1])
    value = -9.81 if sign == "+" else 9.81
    return tuple(value if i == axis else 0.0 for i in range(3))


_UP_AXES = ("+x", "-x", "+y", "-y", "+z", "-z")

__all__ = ["Rig", "RigBake", "gravity"]
