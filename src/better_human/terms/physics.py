"""Physics terms: the free-flyer rows of inverse dynamics with contacts."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from better_robot import forward_kinematics, inverse_dynamics
from better_robot.dynamics import contact_wrenches
from better_robot.exceptions import ArgumentError, ShapeError
from better_robot.kinematics import difference
from better_robot.optim import TermFn

from better_human.core import Identity


def root_wrench(
    identity: Identity,
    contacts: Sequence[str],
    *,
    dt: float,
    q: str = "q",
    forces: str = "forces",
) -> TermFn:
    """Return the physics residual of a motion with contact forces.

    The residual is the root rows of inverse dynamics along the trajectory: the
    free-flyer torque `τ_root = (M a + b - Jᵀ f)[:6]` at the interior knots, zero for
    a physically consistent motion. Velocities and accelerations are central
    differences. The term is time-local (`window=3`). Stream groups are ignored,
    because inertias depend on identity only.

    Args:
        contacts: The model frames at which the forces act.
        dt: The time step between two knots.
        q: The name of the (B, T, nq) trajectory.
        forces: The name of the (B, T, C, 3) world forces at the frames named in
            `contacts`.

    Returns:
        A term whose residual is (B, T - 2, 6).

    Raises:
        ArgumentError: An identity whose bodies carry no mass. Then
            `identity.has_mass` is False: it was baked with `mass=False`, built by
            hand without `has_mass=True`, or is of a body loaded with
            `density=None`.
        ShapeError: On evaluation, a `q` that is not a batched trajectory of three
            or more knots, or `forces` that do not match it.
    """
    if identity.human.density is None:
        raise ArgumentError(
            "root_wrench needs body inertias, and this identity's body was loaded "
            "with density=None: the residual would be -(J^T f)[:6], the contact "
            "forces alone, whatever the motion. Load it with a density "
            '(the default "Dempster", or kg/m^3).'
        )

    if not identity.has_mass:
        raise ArgumentError(
            "root_wrench needs body inertias, and this identity carries no baked "
            "mass (identity.has_mass is False): the residual would be -(J^T f)[:6], "
            "the contact forces alone, whatever the motion. Bake it with mass=True "
            "(the default) or pass identity.with_mass(); an Identity built by hand "
            "whose model carries the inertias takes has_mass=True."
        )

    # An unknown frame raises here, not at the first evaluation.
    model = identity.model
    contacts = tuple(contacts)
    for name in contacts:
        model.frame_id(name)

    def residual(pose: torch.Tensor, force: torch.Tensor) -> torch.Tensor:
        if pose.ndim != 3 or pose.shape[1] < 3:
            raise ShapeError(
                f"root_wrench needs q (B, T >= 3, nq); got {tuple(pose.shape)}"
            )
        if force.shape[:2] != pose.shape[:2] or force.shape[-2:] != (len(contacts), 3):
            raise ShapeError(
                f"forces must be (B, T, {len(contacts)}, 3) matching q; "
                f"got {tuple(force.shape)}"
            )

        # Central differences: the velocities at the half steps, the accelerations
        # and mean velocities at the interior knots.
        velocity = difference(model, pose[:, :-1], pose[:, 1:]) / dt  # (B, T-1, nv)
        acceleration = (velocity[:, 1:] - velocity[:, :-1]) / dt  # (B, T-2, nv)
        mid_velocity = 0.5 * (velocity[:, 1:] + velocity[:, :-1])

        kinematics = forward_kinematics(model, pose[:, 1:-1])
        wrenches = contact_wrenches(
            model, kinematics, forces=force[:, 1:-1], frames=contacts
        )
        torques = inverse_dynamics(
            model, kinematics, v=mid_velocity, a=acceleration, external_forces=wrenches
        )
        return torques[..., :6]

    return TermFn(fn=residual, reads=(q, forces), window=3)
