"""Joint posing gizmo: BetterRobot's `PoseGizmo` at the selected joint.

The gizmo sits at the joint's world pose. A non-root joint gets a rotation-only handle,
and the free-flyer root gets a 6-DoF handle. A joint with no pose coordinate (a fixed
MHR joint) gets no handle, and the status callback reports it instead.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final

import numpy as np
import torch
from better_robot.viewer.tools import PoseGizmo

from .posing import JointHandle
from .state import ChangeKind, StudioSession


@final
class GizmoController:
    """Owner of at most one `PoseGizmo`, bound to a native joint of `session`.

    The gizmo follows its joint when the pose or the shape changes, and a new body
    clears it.
    """

    def __init__(
        self,
        viewer: Any,
        session: StudioSession,
        *,
        on_status: Callable[[str], None],
        scale: float = 0.20,
    ) -> None:
        self.viewer = viewer
        self.session = session
        self.on_status = on_status
        self.scale = scale
        self.joint: int | None = None
        self.gizmo: PoseGizmo | None = None
        session.subscribe(self._on_change)

    def handle_for(self, joint: int) -> JointHandle | None:
        """Return the pose handle of a native joint.

        Args:
            joint: Native joint index.

        Returns:
            The joint's handle, or None if the joint has no degree of freedom.
        """
        return next(
            (handle for handle in self.session.handles if handle.native_index == joint),
            None,
        )

    def select(self, joint: int | None) -> None:
        """Bind the gizmo to a native joint.

        Args:
            joint: Native joint index, or None to clear the gizmo.
        """
        self.clear()
        self.joint = joint
        if joint is None:
            return

        handle = self.handle_for(joint)
        name = self.session.body.spec.joint_names[joint]
        if handle is None:
            self.on_status(f"joint {name!r} has no degree of freedom")
            return

        # Only the free-flyer root translates. Every other joint only rotates.
        rotation_only = handle.kind != "free_flyer"
        self.gizmo = gizmo = PoseGizmo(
            self.viewer,
            "joint_gizmo",
            pose=self._world_pose(joint),
            on_change=lambda pose: self._drag_locked(gizmo, handle, pose),
            scale=self.scale,
            translation=not rotation_only,
            # Joints sit inside the mesh, so the gizmo draws through it instead of
            # being hidden.
            on_top=True,
        )

        self.on_status(f"posing {name!r} ({handle.kind})")

    def clear(self) -> None:
        """Remove the gizmo, if any."""
        gizmo, self.gizmo, self.joint = self.gizmo, None, None
        if gizmo is not None:
            gizmo.remove()

    def _world_pose(self, joint: int) -> np.ndarray:
        pose = self.session.joint_poses[joint].detach().cpu()
        return pose.numpy().astype(np.float32)

    def _drag_locked(
        self, gizmo: PoseGizmo, handle: JointHandle, pose: np.ndarray
    ) -> None:
        # Drags arrive on the gizmo's worker thread and take the viewer's lock first, as
        # the sidebar's callbacks do. `clear` joins that thread while it may hold the
        # lock, so the worker waits in slices and gives up once its gizmo was cleared.
        while not self.viewer.lock.acquire(timeout=0.05):
            if self.gizmo is not gizmo:
                return
        try:
            with self.session.lock:
                if self.gizmo is gizmo:
                    self._on_drag(handle, pose)
        finally:
            self.viewer.lock.release()

    def _on_drag(self, handle: JointHandle, pose: np.ndarray) -> None:
        world_old = self.session.joint_poses[handle.native_index]
        world_new = torch.as_tensor(
            pose, dtype=world_old.dtype, device=world_old.device
        )
        if handle.kind == "free_flyer":
            self.session.move_root(handle, world_old, world_new)
        else:
            self.session.rotate_joint(handle, world_old, world_new)

    def _on_change(self, kind: ChangeKind) -> None:
        if kind == "body":
            self.clear()
        elif (
            kind in ("pose", "shape")
            and self.gizmo is not None
            and self.joint is not None
        ):
            self.gizmo.pose = self._world_pose(self.joint)
