"""Command-line entry point of the studio.

Run `python -m better_human.studio --data-root DIR`. The weights come from
`io.models_dir()`.
"""

from __future__ import annotations

import argparse

import numpy as np

from .app import HumanStudio


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the HumanStudio viser app.")

    # The body to load.
    parser.add_argument("--family", default="smpl", choices=("smpl", "smplx", "mhr"))
    parser.add_argument(
        "--gender", default="neutral", choices=("neutral", "male", "female")
    )
    parser.add_argument("--lod", type=int, default=1, help="MHR level of detail")

    # The server, the folder of the studio's files and the random shapes.
    parser.add_argument(
        "--port", type=int, help="Port to serve on (default 8080, or the next free one)"
    )
    parser.add_argument(
        "--data-root",
        required=True,
        help=(
            "Directory the studio reads and writes its segmentations, frames and poses"
        ),
    )

    parser.add_argument(
        "--host", help="Address to listen on (default 127.0.0.1, this machine only)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the random shapes the Body tab draws",
    )

    return parser.parse_args()


def main() -> None:
    """Parse CLI arguments and run the studio (blocking)."""
    args = _parse_args()

    studio = HumanStudio(
        family=args.family,
        gender=args.gender,
        lod=args.lod,
        port=args.port,
        host=args.host,
        data_root=args.data_root,
        generator=np.random.default_rng(args.seed),
    )
    studio.run()


if __name__ == "__main__":
    main()
