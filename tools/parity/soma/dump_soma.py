"""Dump deterministic float32 SOMA-X parity goldens from the reference package.

The goldens are of the mid LOD. Run with the upstream reference environment and
``CUDA_VISIBLE_DEVICES=""`` (warp enumerates GPUs otherwise). Writes one ``np.savez``
archive per case: float32 unless noted, metres, y-up, column-vector 4x4 transforms
(``M @ [p; 1]``), joints in the converted archive's order (V = 18056 vertices, J = 110
skin joints, P = 78 public):

- ``format_version`` () int64 = 2, ``case_name`` () str, ``seed`` () int64,
  ``apply_correctives`` () bool.
- ``identity_coeffs`` (128,); ``poses`` (77, 3) axis-angle of the public joints after
  Root, relative to the T-pose; ``transl`` (3,) world position of Hips.
- ``vertices`` (V, 3), ``joints`` (77, 3), ``transforms`` (P, 4, 4): the outputs of
  ``SOMALayer.pose``.
- ``skin_transforms`` (J, 4, 4): posed world transforms of all skin joints, twist
  helpers included, as passed to linear blend skinning (new in version 2).
- ``rest_shape`` (V, 3), ``bind_transforms`` (J, 4, 4): reposed rest mesh and bind
  transforms cached by ``SOMALayer.prepare_identity``.
- ``provenance`` () str: JSON ``{oracle, generator, asset_sha256, dtype, seed}``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from soma import SOMALayer
from soma.units import Unit

FORMAT_VERSION = 2
# The release files SOMALayer reads for the SOMA identity model.
ASSET_FILES = (
    "SOMA_neutral.npz",
    "SOMA_procedural_transforms.json",
    "SOMA_template_rig.usda",
    "correctives_model.pt",
)
BASE_SEED = 20261030
SHAPE_COUNT = 128
POSE_JOINT_COUNT = 77
VERTEX_COUNT = 18056
PUBLIC_JOINT_COUNT = 78
JOINT_COUNT = 110
POSE_SIGMA = 0.4
TRANSL_SIGMA = 0.5
BIG_SHAPE_SIGMA = 2.5
TWIST_ANGLE_RANGE = (1.0, 1.5)

# Pose rotations are relative to the T-pose world axes: arm bones lie along x, leg
# bones along -y.
ARM_TWISTS = (
    ("LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand"),
    0,
)
LEG_TWISTS = (
    ("LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"),
    1,
)

LOGGER = logging.getLogger(__name__)


class _Case(NamedTuple):
    """One golden case: the oracle's inputs and the seed that drew them.

    Attributes:
        identity_coeffs: (128,) identity coefficients.
        poses: (77, 3) axis-angle of the public joints after Root, relative to the
            T-pose.
        transl: (3,) world position of Hips.
        apply_correctives: Whether the pose applies the correctives model.
        seed: The seed of the case.
    """

    identity_coeffs: np.ndarray
    poses: np.ndarray
    transl: np.ndarray
    apply_correctives: bool
    seed: int


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets-dir",
        type=Path,
        required=True,
        help="Directory with the SOMA-X release assets",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help=(
            "Directory for the golden archives: "
            "$BETTERHUMAN_MODELS_DIR/goldens/soma_mid"
        ),
    )
    return parser.parse_args()


def _asset_sha256(directory: Path, names: tuple[str, ...]) -> str:
    """Return the provenance `asset_sha256` of the oracle's asset files.

    It is the sha256 of the `sha256sum` listing of the files, names sorted. Shell
    equivalent: `cd DIR && sha256sum NAMES | sha256sum`.
    """
    lines = []
    for name in sorted(names):
        digest = hashlib.sha256()
        with (directory / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 24), b""):
                digest.update(block)
        lines.append(f"{digest.hexdigest()}  {name}\n")

    listing = "".join(lines).encode()
    return hashlib.sha256(listing).hexdigest()


def _random_case(
    seed: int,
    *,
    identity_sigma: float,
    pose_sigma: float,
    transl_sigma: float,
    apply_correctives: bool = True,
) -> _Case:
    """Draw a case with normally distributed identity, pose and translation.

    Each of the three has its own sigma.
    """
    generator = np.random.default_rng(seed)
    identity = identity_sigma * generator.standard_normal(SHAPE_COUNT)
    poses = pose_sigma * generator.standard_normal((POSE_JOINT_COUNT, 3))
    transl = transl_sigma * generator.standard_normal(3)

    return _Case(
        identity.astype(np.float32),
        poses.astype(np.float32),
        transl.astype(np.float32),
        apply_correctives,
        seed,
    )


def _twist_case(
    seed: int, public_joint_names: tuple[str, ...], joints: tuple[str, ...], axis: int
) -> _Case:
    """Draw a random identity with large twists about the named bones.

    The pose is zero except a single-axis twist of each named bone about `axis`.
    """
    generator = np.random.default_rng(seed)
    identity = generator.standard_normal(SHAPE_COUNT).astype(np.float32)

    # The rows of the pose start after Root, the first public joint.
    poses = np.zeros((POSE_JOINT_COUNT, 3), dtype=np.float32)
    for name in joints:
        angle = generator.uniform(*TWIST_ANGLE_RANGE) * generator.choice((-1.0, 1.0))
        poses[public_joint_names.index(name) - 1, axis] = angle
    return _Case(identity, poses, np.zeros(3, dtype=np.float32), True, seed)


def _big_shape_case(seed: int) -> _Case:
    """Draw every shape coefficient at +-2.5 sigma, plus a random pose."""
    generator = np.random.default_rng(seed)
    identity = BIG_SHAPE_SIGMA * generator.choice((-1.0, 1.0), size=SHAPE_COUNT)
    poses = POSE_SIGMA * generator.standard_normal((POSE_JOINT_COUNT, 3))

    return _Case(
        identity.astype(np.float32),
        poses.astype(np.float32),
        np.zeros(3, dtype=np.float32),
        True,
        seed,
    )


def _reflect_case(seed: int) -> _Case:
    """Build the case whose skeleton fit takes the Kabsch reflection branch.

    Its 5-sigma identity gives a covariance with det < 0. The identity is the review
    search's pick (most negative covariance determinant among 64 identities): row 40
    of the third float64 `torch.randn(64, 128)` draw from seed 5, times 5. Pose and
    transl are random.
    """
    # Skip the first two draws of the search.
    search = torch.Generator().manual_seed(5)
    for _ in range(2):
        torch.randn(64, SHAPE_COUNT, generator=search, dtype=torch.float64)
    third_draw = torch.randn(64, SHAPE_COUNT, generator=search, dtype=torch.float64)
    identity = 5.0 * third_draw[40]

    generator = np.random.default_rng(seed)
    poses = POSE_SIGMA * generator.standard_normal((POSE_JOINT_COUNT, 3))
    transl = TRANSL_SIGMA * generator.standard_normal(3)
    return _Case(
        identity.numpy().astype(np.float32),
        poses.astype(np.float32),
        transl.astype(np.float32),
        True,
        seed,
    )


def _cases(public_joint_names: tuple[str, ...]) -> dict[str, _Case]:
    """Build the 14 golden cases, case k with seed BASE_SEED + k."""
    names = [
        "zero",
        *(f"identity_{index:02d}" for index in range(3)),
        *(f"pose_{index:02d}" for index in range(5)),
        "twist_00",
        "twist_01",
        "correctives_off",
        "big_shape",
        "reflect_00",
    ]
    seeds = {name: BASE_SEED + index for index, name in enumerate(names)}

    cases = {
        "zero": _random_case(
            seeds["zero"], identity_sigma=0.0, pose_sigma=0.0, transl_sigma=0.0
        )
    }

    # Identity alone, then identity, pose and translation.
    for name in names[1:4]:
        cases[name] = _random_case(
            seeds[name], identity_sigma=1.0, pose_sigma=0.0, transl_sigma=0.0
        )
    for name in names[4:9]:
        cases[name] = _random_case(
            seeds[name],
            identity_sigma=1.0,
            pose_sigma=POSE_SIGMA,
            transl_sigma=TRANSL_SIGMA,
        )

    # Twists, correctives off, a big shape and the reflection branch.
    cases["twist_00"] = _twist_case(seeds["twist_00"], public_joint_names, *ARM_TWISTS)
    cases["twist_01"] = _twist_case(seeds["twist_01"], public_joint_names, *LEG_TWISTS)
    cases["correctives_off"] = _random_case(
        seeds["correctives_off"],
        identity_sigma=1.0,
        pose_sigma=POSE_SIGMA,
        transl_sigma=TRANSL_SIGMA,
        apply_correctives=False,
    )
    cases["big_shape"] = _big_shape_case(seeds["big_shape"])
    cases["reflect_00"] = _reflect_case(seeds["reflect_00"])
    return cases


def _record_skin_transforms(layer: SOMALayer) -> dict[str, torch.Tensor]:
    """Wrap the layer's skinning so that its latest transforms stay readable.

    The world transforms of the latest call are under "skin_transforms".
    """
    record: dict[str, torch.Tensor] = {}
    skin = layer.batched_skinning.linear_blend_skinning

    def recording_skin(
        world_transforms: torch.Tensor, **kwargs: torch.Tensor
    ) -> torch.Tensor:
        """Record the world transforms, then skin as the layer does."""
        record["skin_transforms"] = world_transforms
        return skin(world_transforms, **kwargs)

    layer.batched_skinning.linear_blend_skinning = recording_skin
    return record


def _evaluate(
    layer: SOMALayer, case: _Case, record: dict[str, torch.Tensor]
) -> tuple[dict[str, np.ndarray], float, float]:
    """Run upstream prepare_identity and pose on one case.

    Returns:
        The float32 outputs by name, and the seconds of prepare_identity and of pose.

    Raises:
        ValueError: An output with another dtype or shape.
    """
    start = time.perf_counter()
    layer.prepare_identity(torch.from_numpy(case.identity_coeffs)[None])
    prepared = time.perf_counter()

    record.clear()
    output = layer.pose(
        torch.from_numpy(case.poses)[None],
        transl=torch.from_numpy(case.transl)[None],
        apply_correctives=case.apply_correctives,
    )
    posed = time.perf_counter()

    arrays = {
        "vertices": output.vertices[0],
        "joints": output.joints[0],
        "transforms": output.transforms[0],
        "skin_transforms": record["skin_transforms"][0],
        "rest_shape": layer._cached_rest_shape[0],
        "bind_transforms": layer._cached_bind_transforms_world[0],
    }

    # Every output is float32 with its documented shape.
    expected_shapes = {
        "vertices": (VERTEX_COUNT, 3),
        "joints": (POSE_JOINT_COUNT, 3),
        "transforms": (PUBLIC_JOINT_COUNT, 4, 4),
        "skin_transforms": (JOINT_COUNT, 4, 4),
        "rest_shape": (VERTEX_COUNT, 3),
        "bind_transforms": (JOINT_COUNT, 4, 4),
    }
    for key, value in arrays.items():
        if value.dtype != torch.float32 or tuple(value.shape) != expected_shapes[key]:
            raise ValueError(
                f"Unexpected upstream {key}: {value.dtype} {tuple(value.shape)}"
            )

    return (
        {key: value.detach().cpu().numpy() for key, value in arrays.items()},
        prepared - start,
        posed - prepared,
    )


def main() -> None:
    """Write one golden archive per fixed SOMA case, from upstream SOMALayer."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args()

    # Pin the oracle's global RNG for the dump; C-DEP-3 binds the library only.
    torch.manual_seed(BASE_SEED)  # noqa: TID251
    layer = SOMALayer(
        data_root=args.assets_dir,
        device="cpu",
        identity_model_type="soma",
        mode="dense",
        output_unit=Unit.METERS,
    )
    record = _record_skin_transforms(layer)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = _cases(layer.public_joint_names)
    provenance = {
        "oracle": f"py-soma-x=={importlib.metadata.version('py-soma-x')}",
        "generator": "tools/parity/soma/dump_soma.py",
        "asset_sha256": _asset_sha256(args.assets_dir, ASSET_FILES),
        "dtype": "float32",
    }

    with torch.no_grad():
        for name, case in cases.items():
            arrays, prepare_seconds, pose_seconds = _evaluate(layer, case, record)
            np.savez(
                args.output_dir / f"{name}.npz",
                format_version=np.asarray(FORMAT_VERSION, dtype=np.int64),
                case_name=np.asarray(name),
                seed=np.asarray(case.seed, dtype=np.int64),
                identity_coeffs=case.identity_coeffs,
                poses=case.poses,
                transl=case.transl,
                apply_correctives=np.asarray(case.apply_correctives),
                **arrays,
                provenance=np.asarray(
                    json.dumps(provenance | {"seed": case.seed}, sort_keys=True)
                ),
            )
            LOGGER.info(
                "%-16s prepare_identity %.3f s, pose %.3f s",
                name,
                prepare_seconds,
                pose_seconds,
            )
    LOGGER.info("Wrote %d SOMA goldens to %s", len(cases), args.output_dir)


if __name__ == "__main__":
    main()
