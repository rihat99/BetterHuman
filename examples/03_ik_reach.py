"""Drag a target, the SMPL left wrist follows.

The solver is LM on `better_human.terms` + `better_robot.terms`.

uv run python examples/03_ik_reach.py [--check]   # --check: move the target once on the
                                                    stand-in server, exit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

import better_human as bh
from better_human import terms
from better_human.viz import HUMAN_THEME, HumanView
from better_robot import Viewer
from better_robot.optim import LevenbergMarquardt, Problem, solve
from better_robot.terms import RobotManifold
from better_robot.testing import FakeServer
from better_robot.viewer import GroundLayer
from better_robot.viewer.tools import PoseGizmo

WRIST = "left_wrist"

# The wrist reaches the moved target to this distance (metres). A solve that does not
# converge misses by about 0.19 m.
REACH_TOLERANCE_M = 1e-4


def main() -> None:
    """Build the scene, then serve it, or move the target once and check it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--port", type=int, help="default 8080, or the next free port")
    args = parser.parse_args()

    spec = bh.families.smpl(args.model_path, num_betas=10)
    human = bh.HumanModel.from_spec(spec, density=None)
    identity = human.bake()
    model = identity.model
    q = identity.model.q_neutral[None].clone()
    state = identity.forward(q)
    view = HumanView(state)

    # The ground lies under the feet, because the pelvis is at the origin.
    viewer = Viewer(
        port=args.port,
        theme=HUMAN_THEME,
        ground=False,
        server=FakeServer() if args.check else None,
    )
    floor_height = float(state.vertices[..., 1].min())
    viewer.add(GroundLayer(height=floor_height))
    viewer.add(view, tags="smpl")

    # Fit q so that the wrist reaches the target, under a pose prior of weight 0.05.
    wrist = human.spec.joint_id(WRIST)
    target = state.joint_poses[0, wrist].clone()
    problem = Problem(
        {"q": q},
        manifolds={"q": RobotManifold(model)},
        data={"target": target[None, :3]},
    )
    problem.cached(terms.human_state(identity), name="state")
    problem.residual("wrist", terms.joints(target="target", joint_names=[WRIST]))
    problem.residual("prior", terms.pose_prior(identity), weight=0.05)
    current = {"q": q}

    def follow(pose: np.ndarray) -> None:
        # A Problem is read-only: each drag solves a copy that holds the new target.
        new_target = torch.from_numpy(pose[:3]).to(q)[None]
        moved = problem.with_(data={"target": new_target})
        result = solve(moved, LevenbergMarquardt(), iterations=20, x=current)
        current["q"] = result.x["q"]
        view.update(identity.forward(current["q"]))

    gizmo = PoseGizmo(
        viewer, "wrist target", pose=target.numpy(), on_change=follow, scale=0.1
    )

    if args.check:
        # Move the target once, then measure how far the drawn wrist is from it.
        moved = target.clone()
        moved[:3] += torch.tensor([0.15, 0.10, 0.05])
        follow(moved.numpy())
        wrist_error = view.layers[1].centers[0, wrist] - moved[:3].numpy()
        residual = float(np.linalg.norm(wrist_error))
        if residual > REACH_TOLERANCE_M:
            sys.exit(
                f"--check: the drawn wrist is {residual:.1e} m from the moved target; "
                "expected under 1e-4 m"
            )

        print(f"target moved, residual {residual:.1e} m")
        return

    print(f"drag the gizmo (at {gizmo.pose[:3]}) at {viewer.url}; Ctrl-C to exit")
    viewer.serve()


if __name__ == "__main__":
    main()
