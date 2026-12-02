"""The benchmark runner: counters and wall time of BetterHuman's hot entry points.

It reports them with the context to read them. Usage, from the repository root:

    # The counter rows, checked against the thresholds.
    uv run python benchmarks/run.py --counters-only
    # The counter rows with wall time.
    uv run python benchmarks/run.py
    # Also the sweep and the load rows.
    NUMPY_MADVISE_HUGEPAGE=0 uv run python benchmarks/run.py --licensed
    # The memory rows, checked against their thresholds.
    uv run python benchmarks/run.py --device cuda --memory-only

Counter rows (principle 5.8) run on the tracked random-weight archives
(`tests/support/random_weights`), so the gate needs no licensed weights. Those
archives have the families' vertex and joint counts but a random kinematic tree and
face strip: graph breaks, recompiles and host syncs equal the licensed archives', the
operator counts do not. Every counter row runs in the neutral pose with seeded
identity coefficients:

- `fk_vertices/smplx/B{1,64}`: `identity.forward(q).vertices` of one baked SMPL-X
  identity without part inertias.
- `fk_streams/smplx/B{1,64}`: the same with the expression stream.
- `joint_poses/smplx/B{1,64}`: `identity.forward(q).joint_poses`.
- `contact_frame_poses/smplx/B{1,64}`:
  `identity.forward(q).contact_frame_poses(CONTACT_FRAMES)`, with the identity's
  placements cached by the warm-up call.
- `to_classic/smplx/B{1,64}`: `better_human.to_classic(identity, q)`.
- `to_classic_pca/smplx/B{1,64}`: the same of the archive loaded with
  `num_pca_comps=6`, at the pose `from_classic` gives for zero hand coefficients. It
  runs the hand PCA's pseudo-inverse and span check.
- `bake_forward/smpl/B{1,64}`: `body.bake(betas=betas).forward(q).vertices`, one
  identity per pose, `density=None`.
- `bake_forward_dempster/smpl/B{1,64}`: the same with the default
  `density="Dempster"`, so 24 part inertias per bake.
- `bake_forward_massless/smpl/B{1,64}`: the Dempster body baked with `mass=False`, so
  no part inertias.

Each row has four counters, deterministic for one torch version and device:

- `graph_breaks`: from `torch._dynamo.explain`.
- `recompiles`: the frames compiled when `torch.compile(fn, backend="eager")`, first
  called at the row's batch, is called at each batch of `SWEEP`.
- `ops`: the top-level `aten::` operators of one call.
- `host_syncs`: the calls of the operators that make the host wait for a CUDA queue.

The last two come from `better_robot.testing.bench.profile_counts`, which
BetterRobot's runner shares. The first two need the compiler, which BetterRobot's
contract C-PERF-5 keeps out of its library, so `compile_counts` stays here. The run
exits 1 when a counter row exceeds its threshold in
`benchmarks/thresholds/torch-<version>.json`, has none, or no such file exists for
the installed torch. A thresholds file is this runner's `--counters-only` output from
a clean commit, changed only in a commit of its own.

Memory rows run on CUDA only (`--memory-only`): `memory/<bake row>/smpl/B{1,64,1024}`
for each of the three bake rows above, on the same archive and coefficients.
`forward_bytes` is the peak CUDA memory the row's call allocates above what was
allocated before it (`torch.cuda.max_memory_allocated` after
`reset_peak_memory_stats`, after one warm-up call). `backward_bytes` is the same of
`bake_gradient`, the gradient with respect to `betas` of the sum of the posed
vertices and the body inertias. At 1024 bodies `better_human.mass.part_inertias`
integrates the faces in chunks on CUDA. In one piece, the Dempster row's forward took
6.7 times the memory. The peaks count this process's allocations alone, so other
processes on the GPU do not change them, and they repeat from run to run
(`MEMORY_MARGIN` says how closely). The run exits 1 when a peak exceeds its threshold
in `benchmarks/thresholds/torch-<version>-cuda.json` by more than `MEMORY_MARGIN`, a
row has none, or the file is missing. That file is this runner's
`--device cuda --memory-only` output from a clean commit, changed only in a commit of
its own.

`--licensed` adds the rows that read licensed weights through `better_human.io`
(`$BETTERHUMAN_MODELS_DIR`):

- Sweep rows (principle 5.7) of SMPL, SMPL-X, MHR (LOD 1) and SOMA, with the ids
  `<family>/<op>/B<batch>/<variant>`. These are the earlier runner's keys, so its
  result files compare row by row. `bake` runs at batch 1 with part inertias (`mass`,
  the default density) and without (`no_mass`). At each `--batches` size come
  `vertices` under `no_grad` and `vertices_backward` (the gradient of `sum(vertices)`
  with respect to `q`) of one baked identity. Its variants are `default` (no stream,
  except MHR's expression), for SMPL-X also `expression_stream_joints` and
  `expression_frozen_joints` (its expression stream moving the joints, and not), and
  `compiled`. That last one is the default identity's `vertices` through
  `better_robot.kinematics.compiled`, timed after the two warm-up calls in which it
  runs eagerly and compiles, without its backward: torch 2.13's compiled MHR backward
  aborts the process on CPU. BetterRobot's `fk` and `rnea` (on a precomputed state)
  run on the baked model, and MHR's parity oracle, its released TorchScript model,
  runs beside them (variant `torchscript`).
- Load rows `load/{smpl,smplx,mhr_lod1,soma}`: the family loader's time beside the raw
  read of the same archive (each member's bytes, then `np.load` of every member
  without object dtype), and their `ratio`.

Wall time is the median of up to `--repeats` calls (at least 3, and fewer once a row
has run 2 s) after one warm-up call, with the minor page faults per call. The counters
are taken after it. Wall time is recorded, never gated: the load average sits beside
every row. For rows at batch >= `LARGE_BATCH` the runner re-executes itself with
glibc's allocator thresholds fixed (`FIXED_MALLOC`, which must be set before the
process starts). It records that time and its page faults beside the default ones,
because the default allocator's dynamic mmap threshold depends on what the process
freed before. On a host with transparent huge pages a load can stall for seconds
(`CLAUDE.md`, "What the tiers need"), so time loads with `NUMPY_MADVISE_HUGEPAGE=0`.
`meta` records the setting.

Every number is float32, with `--threads` Torch threads (default 1) and
`BETTER_ROBOT_INTERNAL_CHECKS` off. The output is
`{"meta": {...}, "rows": [{"row": id, ...}, ...]}` in `--out` (default
`benchmarks/results/<commit>_<device>.json`, never tracked). `meta` records the
commit, dirty flag, command, the BetterRobot file imported, torch, Python, device,
CPU, threads, affinity, the allocator and huge-page variables, and the load average at
start and end.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import better_robot as br
import numpy as np
import torch
import torch._dynamo
from better_robot.testing import bench
from torch._dynamo.utils import counters as dynamo_counters

import better_human as bh

REPO_ROOT = Path(__file__).resolve().parent.parent
# Tracked random weights: no licence.
ARCHIVES = REPO_ROOT / "tests" / "support" / "random_weights"
THRESHOLDS = (
    REPO_ROOT
    / "benchmarks"
    / "thresholds"
    / f"torch-{torch.__version__.split('+')[0]}.json"
)
CUDA_THRESHOLDS = THRESHOLDS.with_name(f"{THRESHOLDS.stem}-cuda.json")
# How far a memory row's peak may rise above its threshold. Three runs repeated every
# peak to the byte. A row run alone (`--rows`) moved by up to 0.45 %, as the caching
# allocator reused other blocks. One piece of `part_inertias` raised the Dempster
# rows' peaks by 58 % (B64, with backward) to 566 % (B1024, forward).
MEMORY_MARGIN = 0.05

# On CUDA `part_inertias` integrates 1 SMPL body in one piece, and 64 and 1024 bodies
# in 2 and 30 chunks of 35 bodies.
MEMORY_BATCHES = (1, 64, 1024)

# The bake rows: `(prefix, density, mass)` of
# `body.bake(betas=betas, mass=mass).forward(q).vertices`.
BAKES = (
    ("bake_forward", None, True),
    ("bake_forward_dempster", "Dempster", True),
    ("bake_forward_massless", "Dempster", False),
)
DTYPE = torch.float32
SWEEP = (1, 2, 3, 64)

# Two frames whose parents the frame check resolves from the part ids (the
# `contact_frame_poses` rows).
CONTACT_FRAMES = {"left_heel": (8846, None), "right_heel": (8635, None)}
LARGE_BATCH = 1024
FIXED_MALLOC = {
    "MALLOC_MMAP_THRESHOLD_": "134217728",
    "MALLOC_TRIM_THRESHOLD_": "268435456",
}
# Each load row's archive under `$BETTERHUMAN_MODELS_DIR`, as (folder, file), and the
# family loader that reads it.
LOADS: dict[str, tuple[tuple[str, str], Callable[..., bh.FamilySpec]]] = {
    "smpl": (("smpl", "SMPL_NEUTRAL.npz"), bh.families.smpl),
    "smplx": (("smplx", "SMPLX_NEUTRAL.npz"), bh.families.smplx),
    "mhr_lod1": (("MHR/converted", "mhr_lod1.npz"), partial(bh.families.mhr, lod=1)),
    "soma": (("SOMA", "soma_mid.npz"), bh.families.soma),
}


@dataclass(frozen=True)
class Case:
    """One benchmark row.

    `call()` is timed. A counter row also profiles it, and compiles `fn` at `args` and
    at each entry of `sweep`.

    Attributes:
        row: The row id.
        batch: The batch size.
        call: The timed call.
        fields: Extra fields of the row's record.
        fn: The function a counter row compiles, or None for a sweep row.
        args: The arguments `fn` is first compiled at.
        sweep: The arguments of each later call, which count the recompiles.
        warmups: The number of warm-up calls before the measurements.
    """

    row: str
    batch: int
    call: Callable[[], Any]
    fields: dict[str, Any]
    fn: Callable[..., Any] | None = None
    args: tuple[torch.Tensor, ...] = ()
    sweep: tuple[tuple[torch.Tensor, ...], ...] = ()
    warmups: int = 1


def identity_coefficients(
    spec: bh.FamilySpec, device: torch.device
) -> dict[str, torch.Tensor]:
    """Draw seeded coefficients for every identity group of a spec.

    Returns:
        The (n,) coefficients of each group on `device`, by group name.
    """
    generator = torch.Generator().manual_seed(1)
    groups = spec.identity_groups.items()
    return {
        name: (0.5 * torch.randn(width, generator=generator)).to(device)
        for name, width in groups
    }


def counter_cases(device: torch.device) -> list[Case]:
    """Build the counter rows of the module docstring.

    The inputs are seeded and on `device`.
    """
    # One SMPL-X identity without part inertias, and pools of 64 poses and expressions
    # that each row cuts to its batch.
    smplx_spec = bh.families.smplx(ARCHIVES / "smplx_random.npz", device=device)
    smplx = bh.HumanModel.from_spec(smplx_spec, density=None)
    identity = smplx.bake(**identity_coefficients(smplx.spec, device))
    pool = identity.model.q_neutral.expand(64, identity.model.nq).clone()

    generator = torch.Generator().manual_seed(1)
    width = smplx.spec.stream_groups["expression"]
    expression_pool = (0.5 * torch.randn(64, width, generator=generator)).to(device)

    # The functions the rows call, each on the baked identity.
    def fk_vertices(q: torch.Tensor) -> torch.Tensor:
        return identity.forward(q).vertices

    def fk_streams(q: torch.Tensor, expression: torch.Tensor) -> torch.Tensor:
        return identity.forward(q, {"expression": expression}).vertices

    def joint_poses(q: torch.Tensor) -> torch.Tensor:
        return identity.forward(q).joint_poses

    def contact_frame_poses(q: torch.Tensor) -> torch.Tensor:
        return identity.forward(q).contact_frame_poses(CONTACT_FRAMES)

    def to_classic(q: torch.Tensor) -> Any:
        return bh.to_classic(identity, q)

    # The same archive with 6 hand PCA components, at the pose `from_classic` gives
    # for zero hand coefficients.
    pca_spec = bh.families.smplx(
        ARCHIVES / "smplx_random.npz", num_pca_comps=6, device=device
    )
    pca = bh.HumanModel.from_spec(pca_spec, density=None)

    # Zero coefficients are the hand mean; the neutral pose lies outside the PCA span.
    hands = torch.zeros(64, 6, device=device)
    classic = bh.families.SMPLXClassic(
        **identity_coefficients(pca.spec, device),
        left_hand_pose=hands,
        right_hand_pose=hands,
    )
    pca_identity, pca_pool, _ = bh.from_classic(pca, classic)

    def to_classic_pca(q: torch.Tensor) -> Any:
        return bh.to_classic(pca_identity, q)

    # Every row at batch 1 and 64, cut from its pools.
    rows = {
        "fk_vertices": (fk_vertices, (pool,)),
        "fk_streams": (fk_streams, (pool, expression_pool)),
        "joint_poses": (joint_poses, (pool,)),
        "contact_frame_poses": (contact_frame_poses, (pool,)),
        "to_classic": (to_classic, (pool,)),
        "to_classic_pca": (to_classic_pca, (pca_pool,)),
    }

    cases = [
        counter_case(f"{name}/smplx/B{batch}", fn, pools, batch)
        for name, (fn, pools) in rows.items()
        for batch in (1, 64)
    ]

    # The bake rows: one SMPL body per entry of BAKES, baked from 64 seeded betas.
    smpl = bh.families.smpl(ARCHIVES / "smpl_random.npz", device=device)
    for prefix, density, mass in BAKES:
        body = bh.HumanModel.from_spec(smpl, density=density)
        generator = torch.Generator().manual_seed(1)
        num_betas = smpl.identity_groups["betas"]
        betas = (0.5 * torch.randn(64, num_betas, generator=generator)).to(device)
        q_pool = body.model.q_neutral.expand(64, body.model.nq).clone()

        # The defaults bind this iteration's body and mass.
        def bake_forward(
            betas: torch.Tensor,
            q: torch.Tensor,
            body: bh.HumanModel = body,
            *,
            mass: bool = mass,
        ) -> torch.Tensor:
            return body.bake(betas=betas, mass=mass).forward(q).vertices

        cases += [
            counter_case(
                f"{prefix}/smpl/B{batch}", bake_forward, (betas, q_pool), batch
            )
            for batch in (1, 64)
        ]
    return cases


def counter_case(
    row: str, fn: Callable[..., Any], pools: tuple[torch.Tensor, ...], batch: int
) -> Case:
    """Build a counter row of `fn` on the first `batch` entries of each pool.

    The recompile count sweeps the batch over `SWEEP`.

    Args:
        row: The row id.
        fn: The function the row calls and compiles.
        pools: The inputs of `fn`, each with 64 entries along its first axis.
        batch: The number of entries the row takes from each pool.
    """
    args = tuple(pool[:batch] for pool in pools)
    sweep = tuple(tuple(pool[:size] for pool in pools) for size in SWEEP)
    return Case(row, batch, lambda: fn(*args), {}, fn, args, sweep)


def memory_rows(
    device: torch.device, selected: set[str] | None
) -> list[dict[str, Any]]:
    """Measure the memory rows of the module docstring on `device`.

    Args:
        device: The CUDA device.
        selected: The row ids to measure, or None for every row.
    """
    smpl = bh.families.smpl(ARCHIVES / "smpl_random.npz", device=device)
    generator = torch.Generator().manual_seed(1)
    width = smpl.identity_groups["betas"]
    pool_size = max(MEMORY_BATCHES)
    pool = (0.5 * torch.randn(pool_size, width, generator=generator)).to(device)

    rows = []
    for prefix, density, mass in BAKES:
        body = bh.HumanModel.from_spec(smpl, density=density)
        for batch in MEMORY_BATCHES:
            row: dict[str, Any] = {
                "row": f"memory/{prefix}/smpl/B{batch}",
                "batch": batch,
            }
            if selected is not None and row["row"] not in selected:
                continue

            betas = pool[:batch]
            q = body.model.q_neutral.expand(batch, body.model.nq)
            row["forward_bytes"] = peak_bytes(
                lambda: body.bake(betas=betas, mass=mass).forward(q).vertices
            )
            row["backward_bytes"] = peak_bytes(
                partial(bake_gradient, body, betas, q, mass=mass)
            )

            print(
                f"{row['row']:48} forward {row['forward_bytes'] / 2**20:10.1f} MiB, "
                f"with backward {row['backward_bytes'] / 2**20:10.1f} MiB",
                flush=True,
            )
            rows.append(row)
    return rows


def bake_gradient(
    body: bh.HumanModel, betas: torch.Tensor, q: torch.Tensor, *, mass: bool
) -> torch.Tensor:
    """Differentiate the posed vertices and inertias of a bake by its betas.

    The gradient is that of the sum of the vertices of
    `body.bake(betas=betas, mass=mass)` posed at `q`, and of its body inertias.

    Args:
        betas: (B, n) shape coefficients.
        q: (B, nq) configuration.

    Returns:
        (B, n) gradient with respect to `betas`.
    """
    leaf = betas.detach().requires_grad_(True)
    identity = body.bake(betas=leaf, mass=mass)
    total = identity.forward(q).vertices.sum() + identity.model.body_inertias.sum()
    (gradient,) = torch.autograd.grad(total, leaf)
    return gradient


def peak_bytes(call: Callable[[], Any]) -> int:
    """Measure the peak CUDA memory that one call allocates.

    The peak counts above what was allocated before the call, after one warm-up call.
    """
    call()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    call()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


def check_memory(rows: list[dict[str, Any]], selected: set[str] | None) -> list[str]:
    """List the problems of the memory rows against `CUDA_THRESHOLDS`.

    Args:
        rows: The measured memory rows.
        selected: The row ids the run selected, or None for every row.

    Returns:
        One line per problem, which names its fix (module docstring).
    """
    if not CUDA_THRESHOLDS.exists():
        return [
            f"no memory thresholds for torch {torch.__version__}: on a clean commit "
            "run `uv run python benchmarks/run.py --device cuda --memory-only --out "
            f"{CUDA_THRESHOLDS.relative_to(REPO_ROOT)}` and commit that file alone"
        ]

    limits = {
        row["row"]: row for row in json.loads(CUDA_THRESHOLDS.read_text())["rows"]
    }
    measured = {row["row"]: row for row in rows}

    problems = [
        f"{key}: has a threshold but was not measured"
        for key in sorted(limits.keys() - measured.keys())
        if selected is None or key in selected
    ]

    for key, row in sorted(measured.items()):
        if key not in limits:
            problems.append(
                f"{key}: no threshold; measure it on a clean commit and add it in a "
                "commit of its own"
            )
            continue

        for field in ("forward_bytes", "backward_bytes"):
            limit = limits[key][field]
            if row[field] > limit * (1 + MEMORY_MARGIN):
                problems.append(
                    f"{key}: {field} {row[field]} > threshold {limit} "
                    f"+ {MEMORY_MARGIN:.0%}"
                )
    return problems


def family_spec(family: str, device: torch.device) -> bh.FamilySpec:
    """Load a sweep family from the licensed weights.

    The options are the earlier runner's.

    Args:
        family: "SMPL", "SMPL-X", "MHR" (at LOD 1) or, for any other name, "SOMA".
    """
    if family == "SMPL":
        return bh.families.smpl(num_betas=10, device=device)
    if family == "SMPL-X":
        return bh.families.smplx(num_betas=10, num_expression=10, device=device)
    if family == "MHR":
        return bh.families.mhr(lod=1, device=device)
    return bh.families.soma(device=device)


def sweep_cases(args: argparse.Namespace, device: torch.device) -> list[Case]:
    """Build the sweep rows of the module docstring for every family.

    The inputs are seeded and on `device`.

    Args:
        args: The command line, whose `--batches` sizes set the batches.
        device: The device of the inputs.
    """
    cases = []
    for family in ("SMPL", "SMPL-X", "MHR", "SOMA"):
        spec = family_spec(family, device)
        coefficients = identity_coefficients(spec, device)

        # The bake rows, with part inertias and without.
        bodies = {
            "mass": bh.HumanModel.from_spec(spec),
            "no_mass": bh.HumanModel.from_spec(spec, density=None),
        }
        for variant, body in bodies.items():
            bake = partial(body.bake, **coefficients)
            cases.append(sweep_case(family, "bake", 1, variant, bake))

        # Each identity the vertex rows pose, and whether its rows pass the streams.
        identity = bodies["mass"].bake(**coefficients)
        identities = {"default": (identity, family == "MHR")}
        if family == "SMPL-X":
            frozen_body = bh.HumanModel.from_spec(
                spec, density=None, stream_joints=False
            )
            frozen = frozen_body.bake(**coefficients)
            identities |= {
                "expression_stream_joints": (identity, True),
                "expression_frozen_joints": (frozen, True),
            }

        # The forward of each vertex row; the default one is also compiled.
        forwards = {
            variant: (partial(posed_vertices, posed), with_streams)
            for variant, (posed, with_streams) in identities.items()
        }
        forwards["compiled"] = (
            br.kinematics.compiled(forwards["default"][0]),
            forwards["default"][1],
        )
        model = identity.model

        # torch 2.13 deprecates torch.jit.load and still loads the released file.
        oracle = (
            torch.jit.load(
                bh.io.weight_path("MHR/assets", "mhr_model.pt"), map_location=device
            )
            if family == "MHR"
            else None
        )

        for batch in args.batches:
            q = model.q_neutral.expand(batch, model.nq).clone()
            generator = torch.Generator().manual_seed(2)
            streams = {
                name: (0.3 * torch.randn(batch, width, generator=generator)).to(device)
                for name, width in spec.stream_groups.items()
            }

            # The compiled forward runs no backward and warms up twice: once eagerly,
            # once compiling.
            for variant, (forward, with_streams) in forwards.items():
                for op in (
                    ("vertices",)
                    if variant == "compiled"
                    else ("vertices", "vertices_backward")
                ):
                    row_streams = streams if with_streams else None
                    backward = op != "vertices"
                    call = partial(vertices, forward, q, row_streams, backward=backward)

                    warmups = 2 if variant == "compiled" else 1
                    cases.append(
                        sweep_case(family, op, batch, variant, call, warmups=warmups)
                    )

            # BetterRobot's fk, and its rnea at seeded v and a, on the baked model.
            generator = torch.Generator().manual_seed(3)
            v, a = (
                (0.1 * torch.randn(batch, model.nv, generator=generator)).to(device)
                for _ in range(2)
            )
            state = br.forward_kinematics(model, q)
            fk = partial(no_grad, br.forward_kinematics, model, q)
            cases.append(sweep_case(family, "fk", batch, "default", fk))
            rnea = partial(no_grad, br.inverse_dynamics, model, state, v=v, a=a)
            cases.append(sweep_case(family, "rnea", batch, "default", rnea))

            # MHR's TorchScript oracle beside them.
            if oracle is not None:
                oracle_call = mhr_oracle(oracle, batch, device)
                cases.append(
                    sweep_case(family, "vertices", batch, "torchscript", oracle_call)
                )
    return cases


def sweep_case(
    family: str,
    op: str,
    batch: int,
    variant: str,
    call: Callable[[], Any],
    *,
    warmups: int = 1,
) -> Case:
    """Build the sweep row `<family>/<op>/B<batch>/<variant>`.

    Args:
        call: The timed call.
        warmups: The number of warm-up calls before the timed ones.
    """
    fields = {"family": family, "op": op, "variant": variant}
    return Case(
        f"{family}/{op}/B{batch}/{variant}", batch, call, fields, warmups=warmups
    )


def posed_vertices(
    identity: bh.Identity,
    q: torch.Tensor,
    streams: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Return `identity.forward(q, streams).vertices`.

    A `compiled` row compiles this function.

    Args:
        q: (B, nq) configuration.

    Returns:
        (B, V, 3) posed vertices.
    """
    return identity.forward(q, streams).vertices


def vertices(
    forward: Callable[..., torch.Tensor],
    q: torch.Tensor,
    streams: dict[str, torch.Tensor] | None,
    *,
    backward: bool,
) -> Any:
    """Run `forward` under `no_grad`, or take the gradient of its sum.

    Args:
        forward: Returns the (B, V, 3) vertices of `q` and `streams`.
        q: (B, nq) configuration.
        backward: Whether to return the gradient of the vertices' sum with respect to
            `q` instead of the vertices.
    """
    if backward:
        leaf = q.detach().requires_grad_(True)
        total = forward(leaf, streams).sum()
        return torch.autograd.grad(total, leaf)
    return no_grad(forward, q, streams)


def no_grad(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call `fn(*args, **kwargs)` under `torch.no_grad`."""
    with torch.no_grad():
        return fn(*args, **kwargs)


def mhr_oracle(
    model: torch.jit.ScriptModule, batch: int, device: torch.device
) -> Callable[[], torch.Tensor]:
    """Build a call of MHR's released TorchScript model at fixed inputs.

    The call returns the (B, V, 3) vertices at fixed identity, pose and expression
    inputs.

    Args:
        model: The released TorchScript model.
        batch: The batch size B of the inputs.
        device: The device of the inputs.
    """
    inputs = (
        torch.linspace(-0.02, 0.02, 45, device=device).repeat(batch, 1),
        torch.linspace(-0.04, 0.04, 204, device=device).repeat(batch, 1),
        torch.linspace(0.015, -0.015, 72, device=device).repeat(batch, 1),
    )
    return partial(no_grad, lambda: model(*inputs, True)[0])


def raw_read(path: Path) -> dict[str, np.ndarray]:
    """Read every member's bytes, then load each member without object dtype.

    A member whose dtype holds Python objects needs pickle, so it is not loaded.
    """
    # NumPy's header reader of each .npy format version.
    headers = {
        (1, 0): np.lib.format.read_array_header_1_0,
        (2, 0): np.lib.format.read_array_header_2_0,
    }

    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            buffer = io.BytesIO(archive.read(name))
            version = np.lib.format.read_magic(buffer)
            _, _, dtype = headers[version](buffer)
            if not dtype.hasobject:
                buffer.seek(0)
                arrays[name] = np.load(buffer, allow_pickle=False)
    return arrays


def load_rows(
    args: argparse.Namespace, device: torch.device, sync: Callable[[], None]
) -> list[dict[str, Any]]:
    """Measure the load rows: the loader and the raw read of each archive.

    Each is timed after one warm-up call.

    Args:
        args: The command line, whose `--rows` and `--repeats` apply.
        device: The device the loader loads to.
        sync: Waits for the device before a time is read.
    """
    rows = []
    for name, ((folder, file), loader) in LOADS.items():
        row: dict[str, Any] = {"row": f"load/{name}", "loadavg": bench.load_average()}
        if args.rows is not None and row["row"] not in args.rows:
            continue

        path = bh.io.weight_path(folder, file)
        load = partial(loader, path, device=device)
        read = partial(raw_read, path)
        load()
        read()

        row |= bench.wall_time(load, sync, repeats=args.repeats)
        raw_time = bench.wall_time(read, lambda: None, repeats=args.repeats)
        row["raw_read_ms"] = raw_time["median_ms"]
        row["ratio"] = row["median_ms"] / row["raw_read_ms"]
        rows.append(row)
        times = f"{row['median_ms']:10.1f} ms, raw read {row['raw_read_ms']:.1f} ms"
        print(f"{row['row']:48} {times}, ratio {row['ratio']:.2f}", flush=True)
    return rows


def compile_counts(
    fn: Callable[..., Any], args: tuple, sweep: tuple[tuple, ...]
) -> tuple[int, int]:
    """Count the graph breaks and recompiles of `fn` (module docstring).

    Dynamo's state is reset before and after.

    Args:
        fn: The function to compile.
        args: The arguments of the first compiled call.
        sweep: The arguments of each later call.

    Returns:
        `(graph_breaks, recompiles)`.
    """
    torch._dynamo.reset()
    graph_breaks = torch._dynamo.explain(fn)(*args).graph_break_count

    # Compile at `args`, then count the frames each call of the sweep compiles anew.
    torch._dynamo.reset()
    dynamo_counters.clear()
    compiled = torch.compile(fn, backend="eager")
    compiled(*args)
    after_first = dynamo_counters["frames"]["ok"]
    for sweep_args in sweep:
        compiled(*sweep_args)
    recompiles = dynamo_counters["frames"]["ok"] - after_first
    torch._dynamo.reset()
    return graph_breaks, recompiles


def measure(
    case: Case, args: argparse.Namespace, sync: Callable[[], None]
) -> dict[str, Any]:
    """Measure one case's row and print it.

    The case runs its warm-up calls, then wall time unless `--counters-only`, and the
    counters unless `--timing-only`.

    Args:
        case: The row to measure.
        args: The command line.
        sync: Waits for the device before a time is read.
    """
    row: dict[str, Any] = {
        "row": case.row,
        "batch": case.batch,
        **case.fields,
        "loadavg": bench.load_average(),
    }
    for _ in range(case.warmups):
        case.call()

    if not args.counters_only:
        row |= bench.wall_time(case.call, sync, repeats=args.repeats)
    if not args.timing_only and case.fn is not None:
        row["ops"], row["host_syncs"] = bench.profile_counts(case.call)
        row["graph_breaks"], row["recompiles"] = compile_counts(
            case.fn, case.args, case.sweep
        )
    print(bench.row_line(row), flush=True)
    return row


def measure_sweep(
    cases: list[Case], args: argparse.Namespace, sync: Callable[[], None]
) -> list[dict[str, Any]]:
    """Measure the sweep rows.

    A row that raises records its error, and the larger batches of a row that ran too
    slowly are skipped.

    Args:
        cases: The sweep rows to measure.
        args: The command line, whose `--max-call-s` sets the limit.
        sync: Waits for the device before a time is read.
    """
    rows: list[dict[str, Any]] = []
    # (family, op, variant) -> the batch whose call exceeded --max-call-s.
    slow: dict[tuple, int] = {}
    for case in cases:
        key = (case.fields["family"], case.fields["op"], case.fields["variant"])
        if key in slow:
            error = f"skipped: batch {slow[key]} exceeded --max-call-s"
            rows.append(
                {"row": case.row, "batch": case.batch, **case.fields, "error": error}
            )
            continue

        # One row's failure (memory at a large batch) is recorded, not fatal.
        try:
            rows.append(measure(case, args, sync))
        except Exception as exc:  # noqa: BLE001
            failure = f"{type(exc).__name__}: {exc}"
            rows.append(
                {"row": case.row, "batch": case.batch, **case.fields, "error": failure}
            )
            print(f"{case.row:<48} ERROR {rows[-1]['error'][:80]}")
            continue

        if rows[-1].get("median_ms", 0.0) > args.max_call_s * 1e3:
            slow[key] = case.batch
    return rows


def fixed_malloc_numbers(rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    """Re-run the rows at batch >= `LARGE_BATCH` with `FIXED_MALLOC` set.

    The rows run in a child process, and its time and page faults join each row.

    Args:
        rows: The measured rows. Each re-run row gains `fixed_malloc_median_ms` and
            `fixed_malloc_page_faults`.
        args: The command line, whose options the child run repeats.
    """
    selected = [
        row["row"]
        for row in rows
        if row.get("batch", 0) >= LARGE_BATCH and "median_ms" in row
    ]
    if not selected:
        return

    with tempfile.TemporaryDirectory() as directory:
        out = Path(directory) / "fixed.json"

        # The child measures the selected rows with this run's options.
        script = Path(__file__).resolve()
        command = [
            sys.executable,
            str(script),
            "--timing-only",
            "--rows",
            ",".join(selected),
        ]

        command += [
            "--device",
            args.device,
            "--threads",
            str(args.threads),
            "--repeats",
            str(args.repeats),
        ]
        command += ["--batches", ",".join(map(str, args.batches)), "--out", str(out)]
        command += ["--licensed"] if args.licensed else []

        settings = " ".join(f"{k}={v}" for k, v in FIXED_MALLOC.items())
        print(f"fixed allocator thresholds ({settings}):", flush=True)
        subprocess.run(command, env={**os.environ, **FIXED_MALLOC}, check=True)
        fixed = {row["row"]: row for row in json.loads(out.read_text())["rows"]}

    for row in rows:
        if row["row"] in fixed and "median_ms" in fixed[row["row"]]:
            row["fixed_malloc_median_ms"] = fixed[row["row"]]["median_ms"]
            row["fixed_malloc_page_faults"] = fixed[row["row"]]["page_faults"]


def parse_args() -> argparse.Namespace:
    """Parse the command line and split its comma lists."""
    # The description is the first line of the module docstring.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--batches", default="1,64,1024", help="sweep batch sizes, ascending"
    )
    parser.add_argument(
        "--licensed",
        action="store_true",
        help="also the rows that read $BETTERHUMAN_MODELS_DIR",
    )

    # How each row is timed.
    parser.add_argument(
        "--repeats",
        type=int,
        default=20,
        help="max timed calls per row (fewer once a row passes 2 s)",
    )
    parser.add_argument("--threads", type=int, default=1)

    # Which rows run.
    parser.add_argument(
        "--rows",
        default=None,
        help="measure these comma-separated row ids only; each must exist",
    )
    parser.add_argument(
        "--max-call-s",
        type=float,
        default=20.0,
        help="skip larger sweep batches past this call time",
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--counters-only",
        action="store_true",
        help="counter rows only, no wall time; check thresholds",
    )
    mode.add_argument(
        "--timing-only", action="store_true", help="wall time only, no counters"
    )
    mode.add_argument(
        "--memory-only",
        action="store_true",
        help="memory rows only, on CUDA; check their thresholds",
    )

    parser.add_argument("--out", type=Path, default=None)

    args = parser.parse_args()

    if args.memory_only and args.device != "cuda":
        parser.error("--memory-only measures CUDA memory: add --device cuda")
    args.batches = [int(b) for b in args.batches.split(",")]
    # The sweep skips every batch after one past --max-call-s, so those must be larger.
    if args.batches != sorted(args.batches):
        parser.error(f"--batches must be ascending, got {args.batches}")
    args.rows = None if args.rows is None else set(args.rows.split(","))
    return args


def main() -> None:
    """Measure the rows, write the JSON, and check counters or memory peaks.

    The process exits 1 on a problem.
    """
    args = parse_args()
    if os.environ.get("BETTER_ROBOT_INTERNAL_CHECKS") == "1":
        sys.exit(
            "BETTER_ROBOT_INTERNAL_CHECKS=1 adds host syncs and operators: "
            "unset it to benchmark"
        )

    # A benchmark pins its threads so rows compare; C-DEP-3 binds the library.
    torch.set_num_threads(args.threads)  # noqa: TID251
    device = torch.device(args.device)
    sync = (
        (lambda: torch.cuda.synchronize(device))
        if device.type == "cuda"
        else (lambda: None)
    )
    meta = bench.context(REPO_ROOT, device, dtype=DTYPE)

    # The BetterRobot file goes under the repository's name, as BetterHuman cites
    # BetterRobot paths (no lane or home directory in a tracked file):
    # src/better_robot/... from a checkout on PYTHONPATH, site-packages/better_robot/...
    # from the pinned copy.
    meta["better_robot_file"] = "BetterRobot/" + os.path.relpath(
        br.__file__, Path(br.__file__).parents[2]
    )
    meta["env"] = {
        name: os.environ.get(name) for name in (*FIXED_MALLOC, "NUMPY_MADVISE_HUGEPAGE")
    }
    started = time.perf_counter()

    # The counter rows, or the memory rows with --memory-only.
    cases = (
        []
        if args.memory_only
        else [
            case
            for case in counter_cases(device)
            if args.rows is None or case.row in args.rows
        ]
    )

    print(
        f"{'row':48} peak CUDA memory above the allocation before the call"
        if args.memory_only
        else bench.HEADER
    )
    counter_rows = [measure(case, args, sync) for case in cases]
    memory = memory_rows(device, args.rows) if args.memory_only else []
    rows = counter_rows + memory

    # The licensed rows go with wall time only.
    if args.licensed and not (args.counters_only or args.memory_only):
        cases = [
            case
            for case in sweep_cases(args, device)
            if args.rows is None or case.row in args.rows
        ]
        rows += measure_sweep(cases, args, sync)
        rows += load_rows(args, device, sync)

    # A gate that measured nothing would pass.
    unmeasured = (
        sorted(args.rows - {row["row"] for row in rows})
        if args.rows is not None
        else []
    )
    if unmeasured:
        sys.exit(f"--rows names rows this run does not measure: {unmeasured}")

    # Re-run the large rows with the allocator fixed. The child run sets FIXED_MALLOC,
    # so it starts no other.
    if not (args.counters_only or args.memory_only):
        if not any(os.environ.get(name) for name in FIXED_MALLOC):
            fixed_malloc_numbers(rows, args)

    meta["loadavg_end"] = bench.load_average()
    meta["total_s"] = round(time.perf_counter() - started, 1)
    out = (
        args.out
        or REPO_ROOT / "benchmarks" / "results" / f"{meta['commit']}_{args.device}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=1) + "\n")
    print(f"wrote {out} ({meta['total_s']} s)")
    if args.timing_only:
        return

    if args.memory_only:
        problems = check_memory(memory, args.rows)
        print(
            f"memory against {CUDA_THRESHOLDS.relative_to(REPO_ROOT)}: "
            f"{len(problems)} problems"
        )
    else:
        problems = bench.check_thresholds(counter_rows, THRESHOLDS, selected=args.rows)
        print(
            f"counters against {THRESHOLDS.relative_to(REPO_ROOT)}: "
            f"{len(problems)} problems"
        )

    for problem in problems:
        print(f"  {problem}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
