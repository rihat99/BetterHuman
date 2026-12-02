"""Map transform-gizmo edits onto a BetterRobot configuration `q`.

The module is pure torch plus `better_robot.lie.so3`, with no viser import.
`joint_handles` builds one `JointHandle` per poseable native skin joint, and
`apply_local_rotation` turns a joint's world-pose edit into a safe local `q` update.

The MHR channel convention was verified empirically against `HumanState.joint_poses`.
Each native rotation joint is a chain of revolute hosts added in archive channel order
z, y, x (`src/better_human/families/mhr_rig.py`). So its local rotation composes
`Rz(z) @ Ry(y) @ Rx(x)`, which is exactly the extrinsic-XYZ convention of
`so3.from_euler` and `so3.to_euler`. Mimic joints carry no public coordinate
(`robot.nqs == 0` and `robot.mimic_source_ids != joint_id`) and are skipped. They
follow their source host automatically through FK.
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

# Joint manifold name -> handle kind.
_QUATERNION_KIND = {
    "rigid": "free_flyer",
    "rotation": "spherical",
}


@final
@dataclass(frozen=True)
class JointHandle:
    """One editable native joint mapped to its BetterRobot `q` slots.

    Attributes:
        native_index: Index into the native joint names, `spec.joint_names`.
        name: Native joint name.
        kind: Joint model family: "free_flyer", "spherical" or "channels".
        idx_q: Start of the `q` slot for a free-flyer or spherical joint, -1 for
            channels.
        channels: (axis, idx_q) of each revolute host in application order
            (outermost z first, then y, then x). Empty unless `kind == "channels"`.
    """

    native_index: int
    name: str
    kind: str
    idx_q: int
    channels: tuple[tuple[str, int], ...]


def joint_handles(identity: bh.Identity) -> tuple[JointHandle, ...]:
    """Return one handle per poseable native skin joint of `identity.model`.

    A native joint whose BetterRobot joint `human.joint_ids[j]` is a free-flyer or a
    spherical joint (SMPL family, SOMA) edits that joint's `q` slot. Otherwise (MHR) the
    walk goes up from it to the parent native joint. It collects revolute host joints
    and skips fixed and mimic joints. A joint without any host (MHR's world anchor,
    SOMA's `Root` and twist helpers) is not returned.

    Args:
        identity: The baked subject to pose.

    Returns:
        The handles, in native joint order.
    """
    human = identity.human
    robot = identity.model
    joint_names = human.spec.joint_names
    native_leaves = [int(value) for value in human.joint_ids.tolist()]
    native_set = set(native_leaves)

    handles = []
    for native_index, leaf in enumerate(native_leaves):
        # A free-flyer or spherical joint is edited through its own quaternion.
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

        # Otherwise collect the revolute hosts from the leaf up to the parent native
        # joint.
        hosts: list[tuple[str, int]] = []
        current = leaf
        while True:
            # The MHR rig adds every coordinate-carrying joint of a chain as a
            # JointRevolute about a unit axis.
            axis = robot.joints[current].axis
            if robot.nqs[current] > 0 and axis in _AXIS_NAME:
                hosts.append((_AXIS_NAME[axis], robot.idx_qs[current]))
            parent = robot.parent_joint_ids[current]
            if parent in native_set or parent < 0:
                break
            current = parent

        if not hosts:
            continue

        # Walking up yields leaf-first (x, y, z), so reverse to z, y, x order.
        channels = tuple(reversed(hosts))
        handles.append(
            JointHandle(
                native_index, joint_names[native_index], "channels", -1, channels
            )
        )

    return tuple(handles)


def _local_delta(world_old: torch.Tensor, world_new: torch.Tensor) -> torch.Tensor:
    """Return the `so3` tangent taking `world_old` to `world_new` locally."""
    old_quat = so3.normalize(world_old[3:7])
    new_quat = so3.normalize(world_new[3:7])
    delta_quat = so3.compose(so3.inverse(old_quat), new_quat)
    return so3.log(delta_quat)


def apply_local_rotation(
    q: torch.Tensor,
    handle: JointHandle,
    world_old: torch.Tensor,
    world_new: torch.Tensor,
) -> torch.Tensor:
    """Return `q` updated so the joint's world rotation becomes `world_new`.

    A free-flyer edit touches the rotation only. The world rotation `R_new R_old^-1`
    left-multiplies the free-flyer quaternion, because the reported root frame can sit
    at a fixed rotation from it (SOMA's T-pose Hips orientation). A spherical edit
    right-multiplies the local quaternion by the delta from the old to the new world
    rotation, taken in the joint's frame. A channel edit recomposes the current Euler
    rotation with that delta and decomposes it again. It drops any missing channel (a
    best-effort projection onto the reachable axes) and splits a shared axis equally
    between its hosts.

    Args:
        q: (nq,) current configuration.
        handle: The joint to edit.
        world_old: (7,) current world pose of the joint, scalar-last.
        world_new: (7,) desired world pose from the gizmo.

    Returns:
        (nq,) updated copy of `q`.

    Raises:
        ArgumentError: A handle of another kind.
    """
    q = q.clone()
    if handle.kind == "free_flyer":
        idx = handle.idx_q + 3
        new_rotation = so3.normalize(world_new[3:7])
        old_rotation = so3.normalize(world_old[3:7])
        turn = so3.compose(new_rotation, so3.inverse(old_rotation))
        q[idx : idx + 4] = so3.normalize(so3.compose(turn, q[idx : idx + 4]))
        return q

    delta = _local_delta(world_old, world_new)
    if handle.kind == "spherical":
        idx = handle.idx_q
        local = so3.normalize(q[idx : idx + 4])
        rotated = so3.compose(local, so3.exp(delta))
        q[idx : idx + 4] = so3.normalize(rotated)
        return q

    if handle.kind == "channels":
        # One Euler angle per axis, the sum of that axis's hosts.
        euler_old = q.new_zeros(3)
        counts = {"x": 0, "y": 0, "z": 0}
        for axis, idx_q in handle.channels:
            euler_old[_EULER_INDEX[axis]] = euler_old[_EULER_INDEX[axis]] + q[idx_q]
            counts[axis] += 1

        # Apply the delta, then split each new angle equally between its hosts.
        rotation_new = so3.compose(so3.from_euler(euler_old), so3.exp(delta))
        euler_new = so3.to_euler(rotation_new)
        for axis, idx_q in handle.channels:
            q[idx_q] = euler_new[_EULER_INDEX[axis]] / counts[axis]
        return q

    raise ArgumentError(
        f"unknown joint handle kind {handle.kind!r}; expected free_flyer, "
        "spherical or channels"
    )
