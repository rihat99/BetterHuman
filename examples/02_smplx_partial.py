"""Full SMPL-X next to a body-only SMPL-X (hands and face dropped), same pose, one metre apart.

uv run python examples/02_smplx_partial.py [--check]   # --check: build on the stand-in server, check the swing, exit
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--port", type=int, help="default 8080, or the next free port")
    args = parser.parse_args()

    spec = bh.families.smplx(
        args.model_path, num_betas=10, num_expression=10, num_pca_comps=6
    )
    full = bh.HumanModel.from_spec(spec, density=None)
    # The face and hand joints follow the 22 body joints; dropping them from the same spec reads the file once.
    partial = bh.HumanModel.from_spec(
        bh.families.drop_joints(spec, spec.joint_names[22:]), density=None
    )
    frames = 90
    phase = torch.linspace(0.0, 2.0 * torch.pi, frames)
    body_pose = torch.zeros(frames, 63)
    body_pose[:, 3 * 15 + 2] = 0.8 * torch.sin(
        phase
    )  # left shoulder (joint 16) about z
    body_pose[:, 3 * 17 + 1] = 0.6 * torch.sin(phase)  # left elbow (joint 18) about y
    hands = 0.5 * torch.sin(phase)[:, None] * torch.ones(frames, 6)
    expression = 2.0 * torch.sin(phase)[:, None] * torch.ones(frames, 10)

    viewer = Viewer(
        port=args.port,
        theme=HUMAN_THEME,
        ground=False,
        server=FakeServer() if args.check else None,
    )
    shoulders = {}
    for body, name, classic, offset in (
        (
            full,
            "full",
            SMPLXClassic(
                body_pose=body_pose,
                left_hand_pose=hands,
                right_hand_pose=hands,
                expression=expression,
            ),
            (-0.5, 0.0, 0.0),
        ),
        (partial, "body_only", SMPLXClassic(body_pose=body_pose), (0.5, 0.0, 0.0)),
    ):
        identity, q, stream = bh.from_classic(body, classic)
        state = identity.forward(q, stream)
        viewer.add(human_layers(state), tags=name, pose=offset)
        start = body.model.idx_qs[body.model.joint_id("left_shoulder")]
        shoulders[name] = q[
            :, start : start + 4
        ]  # (T, 4) xyzw: the swing reaches the joint the classic names
    viewer.add(
        GroundLayer(height=float(state.vertices[..., 1].min()))
    )  # under the feet: the pelvis is at the origin
    if args.check:
        viewer.show(45)
        for name, rotation in shoulders.items():
            # Frame 22 is the swing's peak, 0.8 rad (sin = 1.0).
            angle = float(
                2.0 * torch.atan2(rotation[22, :3].norm(), rotation[22, 3].abs())
            )
            if abs(angle - 0.8) > 1e-3:
                sys.exit(
                    f"--check: the {name} left shoulder turns {angle:.4f} rad at the peak; expected 0.8"
                )
        print(
            f"{frames} frames, {len(viewer.layers)} layers; full nq={full.model.nq}, body-only nq={partial.model.nq}"
        )
        return
    print(f"open {viewer.url}; Ctrl-C to exit")
    viewer.serve()


if __name__ == "__main__":
    main()
