"""Map transform-gizmo edits onto a BetterRobot configuration ``q``.

Pure torch plus :mod:`better_robot.lie.so3`; no viser import.  One
:class:`JointHandle` is built per poseable native skin joint, and
:func:`apply_local_rotation` turns a joint's world-pose edit into a safe local
``q`` update.

The MHR channel convention was verified empirically against
``HumanState.joint_poses``: each native rotation joint is a chain of revolute
hosts added in archive channel order ``z, y, x``
(``src/better_human/families/mhr_rig.py``), so its local rotation composes
``Rz(z) @ Ry(y) @ Rx(x)`` -- exactly the ``so3.from_euler`` /
``so3.to_euler`` extrinsic-XYZ convention.  Mimic joints carry no public
coordinate (``robot.nqs == 0`` and ``robot.mimic_source_ids != joint_id``) and are
skipped; they follow their source host automatically through FK.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import final

import torch
from better_robot.exceptions import ArgumentError
from better_robot.lie import so3

import better_human as bh

_AXIS_NAME = {(1.0, 0.0, 0.0): "x", (0.0, 1.0, 0.0): "y", (0.0, 0.0, 1.0): "z"}
_EULER_INDEX = {"x": 0, "y": 1, "z": 2}
_QUATERNION_KIND = {
    "rigid": "free_flyer",
    "rotation": "spherical",
}  #: joint manifold name -> handle kind


@final
@dataclass(frozen=True)
class JointHandle:
    """One editable native joint mapped to its BetterRobot ``q`` slots."""

    #: Index into ``structure.joint_names``.
    native_index: int
    #: Native joint name.
    name: str
    #: Joint model family: ``"free_flyer"``, ``"spherical"`` or ``"channels"``.
    kind: str
    #: Start of the ``q`` slot for free-flyer/spherical; ``-1`` for channels.
    idx_q: int
    #: ``(axis, idx_q)`` per revolute host in application order (outermost
    #: ``z`` first, then ``y``, then ``x``); empty unless ``kind == "channels"``.
    channels: tuple[tuple[str, int], ...]


def joint_handles(identity: bh.Identity) -> tuple[JointHandle, ...]:
    """Return one handle per poseable native skin joint of ``identity.model``.

    A native joint whose BetterRobot joint ``human.joint_ids[j]`` is a
    free-flyer or a spherical joint (SMPL family, SOMA) edits that joint's
    ``q`` slot.  Otherwise (MHR) the walk goes upward from it to the parent
    native joint, collecting revolute host joints and skipping fixed and mimic
    joints; a joint without any host (MHR's world anchor, SOMA's ``Root`` and
    twist helpers) is not returned.
    """
    human = identity.human
    robot = identity.model
    joint_names = human.spec.joint_names
    native_leaves = [int(value) for value in human.joint_ids.tolist()]
    native_set = set(native_leaves)
    handles = []
    for native_index, leaf in enumerate(native_leaves):
        kind = _QUATERNION_KIND.get(robot.joints[leaf].manifold.name)
        if kind is not None:
            handles.append(
                JointHandle(
                    native_index,
                    joint_names[native_index],
                    kind,
                    robot.idx_qs[leaf],
                    (),
                )
            )
            continue
        hosts: list[tuple[str, int]] = []
        current = leaf
        while True:
            # The MHR rig adds every coordinate-carrying joint of a chain as a JointRevolute about a unit axis.
            axis = robot.joints[current].axis
            if robot.nqs[current] > 0 and axis in _AXIS_NAME:
                hosts.append((_AXIS_NAME[axis], robot.idx_qs[current]))
            parent = robot.parent_joint_ids[current]
            if parent in native_set or parent < 0:
                break
            current = parent
        if not hosts:
            continue
        # Walking up yields leaf-first (x, y, z); reverse to z, y, x order.
        channels = tuple(reversed(hosts))
        handles.append(
            JointHandle(
                native_index, joint_names[native_index], "channels", -1, channels
            )
        )
    return tuple(handles)


def _local_delta(world_old: torch.Tensor, world_new: torch.Tensor) -> torch.Tensor:
    """Return the ``so3`` tangent taking ``world_old`` to ``world_new`` locally."""
    old_quat = so3.normalize(world_old[3:7])
    new_quat = so3.normalize(world_new[3:7])
    return so3.log(so3.compose(so3.inverse(old_quat), new_quat))


def apply_local_rotation(
    q: torch.Tensor,
    handle: JointHandle,
    world_old: torch.Tensor,
    world_new: torch.Tensor,
) -> torch.Tensor:
    """Return ``q`` updated so the joint's world rotation becomes ``world_new``.

    :param q: Current configuration ``(nq,)``.
    :param world_old: The joint's current world pose ``(7,)`` (scalar-last).
    :param world_new: The desired world pose ``(7,)`` from the gizmo.

    Free-flyer edits touch the rotation only: the world rotation
    ``R_new R_old^-1`` left-multiplies the free-flyer quaternion, because the
    reported root frame can sit at a fixed rotation from it (SOMA's T-pose Hips
    orientation).  Spherical edits right-multiply the local quaternion by the
    world-frame delta.  Channel edits recompose the current euler rotation with
    the delta and re-decompose it, dropping any missing channel (a best-effort
    projection onto the reachable axes) and splitting a shared axis equally
    between its hosts.
    """
    q = q.clone()
    if handle.kind == "free_flyer":
        idx = handle.idx_q + 3
        turn = so3.compose(
            so3.normalize(world_new[3:7]), so3.inverse(so3.normalize(world_old[3:7]))
        )
        q[idx : idx + 4] = so3.normalize(so3.compose(turn, q[idx : idx + 4]))
        return q

    delta = _local_delta(world_old, world_new)
    if handle.kind == "spherical":
        idx = handle.idx_q
        local = so3.normalize(q[idx : idx + 4])
        q[idx : idx + 4] = so3.normalize(so3.compose(local, so3.exp(delta)))
        return q

    if handle.kind == "channels":
        euler_old = q.new_zeros(3)
        counts = {"x": 0, "y": 0, "z": 0}
        for axis, idx_q in handle.channels:
            euler_old[_EULER_INDEX[axis]] = euler_old[_EULER_INDEX[axis]] + q[idx_q]
            counts[axis] += 1
        rotation_new = so3.compose(so3.from_euler(euler_old), so3.exp(delta))
        euler_new = so3.to_euler(rotation_new)
        for axis, idx_q in handle.channels:
            q[idx_q] = euler_new[_EULER_INDEX[axis]] / counts[axis]
        return q

    raise ArgumentError(
        f"unknown joint handle kind {handle.kind!r}; expected free_flyer, spherical or channels"
    )
