"""Fitting terms: positions, 2D reprojections, the ground plane and priors.

The position terms fit joints, markers and landmarks, and the priors act on the pose
and the shape.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from better_robot.exceptions import ArgumentError, ShapeError, UnknownNameError
from better_robot.kinematics import difference
from better_robot.optim import TermFn

from better_human.core import HumanState, Identity
from better_human.core.rig import gravity


def joints(
    *, target: str, state: str = "state", joint_names: Sequence[str] | None = None
) -> TermFn:
    """Return the 3D joint error against data.

    Args:
        target: The name of the (..., J, 3) joint positions to fit.
        state: The name of the cached `HumanState`.
        joint_names: The joints that `target` holds, in its order; every native
            joint by default.

    Returns:
        A term whose residual is (..., J * 3).

    Raises:
        UnknownNameError: On evaluation, a name the family does not have.
    """
    names = None if joint_names is None else tuple(joint_names)

    def residual(human: HumanState, goal: torch.Tensor) -> torch.Tensor:
        positions = human.joint_translations

        # Select the named joints, in the order of `target`.
        if names is not None:
            known = human.identity.human.spec.joint_names
            for name in names:
                if name not in known:
                    raise UnknownNameError("joint", name, valid=known)
            ids = torch.tensor(
                [known.index(name) for name in names], device=positions.device
            )
            positions = positions.index_select(-2, ids)
        return (positions - goal).flatten(-2)

    return TermFn(fn=residual, reads=(state, target))


def points(
    vertex_ids: Sequence[int] | torch.Tensor, *, target: str, state: str = "state"
) -> TermFn:
    """Return the marker fit of posed vertices against data.

    A stationary contact is the same term with the contact positions as `target`.

    Args:
        vertex_ids: (M,) the vertices to fit.
        target: The name of the (..., M, 3) positions to fit.
        state: The name of the cached `HumanState`.

    Returns:
        A term whose residual is (..., M * 3).
    """
    ids = torch.as_tensor(vertex_ids, dtype=torch.long)

    def residual(human: HumanState, goal: torch.Tensor) -> torch.Tensor:
        return (human.points(ids) - goal).flatten(-2)

    return TermFn(fn=residual, reads=(state, target))


def landmarks(*, target: str, state: str = "state") -> TermFn:
    """Return the error of the family's landmarks against data.

    The landmarks are `spec.landmarks`.

    Args:
        target: The name of the (..., L, 3) positions to fit.
        state: The name of the cached `HumanState`.

    Returns:
        A term whose residual is (..., L * 3).

    Raises:
        ArgumentError: On evaluation, a family without landmarks.
    """

    def residual(human: HumanState, goal: torch.Tensor) -> torch.Tensor:
        return (human.landmarks() - goal).flatten(-2)

    return TermFn(fn=residual, reads=(state, target))


def reprojection(
    *,
    target: str,
    camera: str = "camera",
    vertex_ids: Sequence[int] | torch.Tensor | None = None,
    joints: bool = False,
    confidence: str | None = None,
    state: str = "state",
) -> TermFn:
    """Return the 2D reprojection error of landmarks, vertices or joints.

    The term projects the landmarks, or the `vertex_ids`, or with `joints=True` all
    joints.

    Args:
        target: The name of the (..., M, 2) pixels to fit.
        camera: The name of the (..., 3, 4) world-to-pixel projection `K [R | t]`.
            Its batch axes align with the leading batch axes of the points: a
            per-sequence camera (B, 3, 4) applies to points (B, T, M, 3).
        vertex_ids: (M,) vertices to project instead of the landmarks.
        joints: Project all joints instead of the landmarks.
        confidence: The name of the (..., M) weights that scale the rows.
        state: The name of the cached `HumanState`.

    Returns:
        A term whose residual is (..., M * 2).

    Raises:
        ArgumentError: `vertex_ids` with `joints=True`, here. Without `vertex_ids`
            or `joints`, a family without landmarks, on evaluation.
    """
    if vertex_ids is not None and joints:
        raise ArgumentError("reprojection: pass vertex_ids or joints=True, not both")
    ids = None if vertex_ids is None else torch.as_tensor(vertex_ids, dtype=torch.long)

    def positions(human: HumanState) -> torch.Tensor:
        if ids is not None:
            return human.points(ids)
        return human.joint_translations if joints else human.landmarks()

    def residual(
        human: HumanState,
        goal: torch.Tensor,
        projection: torch.Tensor,
        *weight: torch.Tensor,
    ) -> torch.Tensor:
        error = _project(positions(human), projection) - goal
        if weight:
            error = error * weight[0][..., None]
        return error.flatten(-2)

    reads = (state, target, camera) + ((confidence,) if confidence else ())
    return TermFn(fn=residual, reads=reads)


def _project(points: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
    """Project points with a pinhole camera.

    Args:
        points: (..., M, 3) points.
        camera: (..., 3, 4) projection, whose batch axes lead those of `points`.

    Returns:
        (..., M, 2) pixels.
    """
    missing = (points.ndim - 2) - (camera.ndim - 2)
    if missing < 0 or camera.shape[:-2] != points.shape[: camera.ndim - 2]:
        raise ShapeError(
            f"camera batch {tuple(camera.shape[:-2])} "
            f"must lead the points batch {tuple(points.shape[:-2])}"
        )

    # Unit axes after the camera's own batch axes broadcast it over the points batch.
    camera = camera.reshape(*camera.shape[:-2], *([1] * missing), 3, 4)
    homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    pixels = homogeneous @ camera.mT
    return pixels[..., :2] / pixels[..., 2:3]


def ground(
    vertex_ids: Sequence[int] | torch.Tensor | None = None,
    *,
    height: float = 0.0,
    up: Sequence[float] | None = None,
    hinge: bool = True,
    state: str = "state",
) -> TermFn:
    """Return the ground penetration of vertices below a plane.

    The plane lies at `height` along `up`.

    Args:
        vertex_ids: (M,) the vertices to test; every vertex by default.
        height: The height of the plane along `up`.
        up: The plane's normal. By default it is the family's `spec.up_axis`
            (against its gravity), read from the state on evaluation.
        hinge: If True, the residual is `min(h - height, 0)`. Else it is the signed
            height, for `solve_constrained`.
        state: The name of the cached `HumanState`.

    Returns:
        A term whose residual is (..., M).
    """
    ids = None if vertex_ids is None else torch.as_tensor(vertex_ids, dtype=torch.long)
    fixed = None if up is None else torch.tensor(up, dtype=torch.float64)

    def residual(human: HumanState) -> torch.Tensor:
        positions = human.vertices if ids is None else human.points(ids)

        # The fixed normal, or the family's up axis, against its gravity.
        up_axis = human.identity.human.spec.up_axis
        normal = (
            -torch.tensor(gravity(up_axis), dtype=torch.float64)
            if up is None
            else fixed
        )
        unit_normal = (normal / normal.norm()).to(positions)
        clearance = positions @ unit_normal - height
        return clearance.clamp_max(0.0) if hinge else clearance

    return TermFn(fn=residual, reads=(state,))


def pose_prior(
    identity: Identity,
    *,
    q: str = "q",
    mean: torch.Tensor | None = None,
    root: bool = False,
) -> TermFn:
    """Return the tangent distance of the joint rotations to a mean pose.

    This is a Gaussian prior with unit precision. Scale it with the term weight, or
    pre-whiten `q`.

    Args:
        q: The name of the configuration variable.
        mean: The mean configuration, expanded to the shape of `q`; the neutral pose
            by default.
        root: Also include the six free-flyer coordinates.

    Returns:
        A term whose residual is (..., nv - 6), or (..., nv) with `root=True`.
    """
    model = identity.model
    reference = model.q_neutral if mean is None else mean
    start = 0 if root else 6

    def residual(pose: torch.Tensor) -> torch.Tensor:
        return difference(model, reference.expand_as(pose), pose)[..., start:]

    return TermFn(fn=residual, reads=(q,))


def shape_prior(group: str = "betas") -> TermFn:
    """Return an L2 prior on an identity group variable.

    The residual is the coefficient vector itself.

    Args:
        group: The name of the identity group variable.
    """
    return TermFn(fn=lambda value: value, reads=(group,))
