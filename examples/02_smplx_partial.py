"""Full SMPL-X next to a body-only SMPL-X, same pose, one metre apart.

The body-only SMPL-X has its hands and face dropped.

uv run python examples/02_smplx_partial.py [--check]   # --check: build on the stand-in
                                                         server, check the swing, exit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

import better_human as bh
from better_human.families import SMPLXClassic
from better_human.viz import HUMAN_THEME, human_layers
from better_robot import Viewer
from better_robot.testing import FakeServer
from better_robot.viewer import GroundLayer


def main() -> None:
    """Build the scene, then serve it, or play it once and check it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--port", type=int, help="default 8080, or the next free port")
    args = parser.parse_args()

    spec = bh.families.smplx(
        args.model_path, num_betas=10, num_expression=10, num_pca_comps=6
    )
    full = bh.HumanModel.from_spec(spec, density=None)

    # The face and hand joints follow the 22 body joints, so dropping them from the
    # same spec reads the file once.
    body_spec = bh.families.drop_joints(spec, spec.joint_names[22:])
    partial = bh.HumanModel.from_spec(body_spec, density=None)

    # One period of a swing over 90 frames. The left shoulder (joint 16) turns about
    # z and the left elbow (joint 18) about y, and the hands and face move with them.
    frames = 90
    phase = torch.linspace(0.0, 2.0 * torch.pi, frames)
    body_pose = torch.zeros(frames, 63)
    body_pose[:, 3 * 15 + 2] = 0.8 * torch.sin(phase)
    body_pose[:, 3 * 17 + 1] = 0.6 * torch.sin(phase)
    hands = 0.5 * torch.sin(phase)[:, None] * torch.ones(frames, 6)
    expression = 2.0 * torch.sin(phase)[:, None] * torch.ones(frames, 10)

    viewer = Viewer(
        port=args.port,
        theme=HUMAN_THEME,
        ground=False,
        server=FakeServer() if args.check else None,
    )

    # The full body moves its hands and face too, and the body-only one has neither.
    shoulders = {}
    full_classic = SMPLXClassic(
        body_pose=body_pose,
        left_hand_pose=hands,
        right_hand_pose=hands,
        expression=expression,
    )
    body_classic = SMPLXClassic(body_pose=body_pose)

    # Draw each body half a metre from the origin, and keep the (T, 4) xyzw rotation
    # of its left shoulder: the swing reaches the joint the classic names.
    for body, name, classic, offset in (
        (full, "full", full_classic, (-0.5, 0.0, 0.0)),
        (partial, "body_only", body_classic, (0.5, 0.0, 0.0)),
    ):
        identity, q, stream = bh.from_classic(body, classic)
        state = identity.forward(q, stream)
        viewer.add(human_layers(state), tags=name, pose=offset)
        start = body.model.idx_qs[body.model.joint_id("left_shoulder")]
        shoulders[name] = q[:, start : start + 4]

    # The ground lies under the feet, because the pelvis is at the origin.
    floor_height = float(state.vertices[..., 1].min())
    viewer.add(GroundLayer(height=floor_height))

    if args.check:
        viewer.show(45)
        for name, rotation in shoulders.items():
            # Frame 22 is the swing's peak, 0.8 rad (sin = 1.0).
            half_angle = torch.atan2(rotation[22, :3].norm(), rotation[22, 3].abs())
            angle = float(2.0 * half_angle)
            if abs(angle - 0.8) > 1e-3:
                sys.exit(
                    f"--check: the {name} left shoulder turns {angle:.4f} rad at the "
                    "peak; expected 0.8"
                )

        print(
            f"{frames} frames, {len(viewer.layers)} layers; full nq={full.model.nq}, "
            f"body-only nq={partial.model.nq}"
        )
        return

    print(f"open {viewer.url}; Ctrl-C to exit")
    viewer.serve()


if __name__ == "__main__":
    main()
