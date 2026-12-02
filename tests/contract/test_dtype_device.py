"""Dtype and device are chosen once, at load.

No BetterHuman object has `to`, and a tensor in another dtype than the model's raises
instead of being cast.
"""

from __future__ import annotations

import ast
import dataclasses
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest
import torch
from better_robot.exceptions import DtypeMismatchError

import better_human as bh
from tests.support.synthetic import flame_spec

SRC = Path(__file__).resolve().parents[2] / "src" / "better_human"


def test_no_class_or_function_in_src_is_named_to() -> None:
    """No function or method in `src` is named `to`."""
    defined = [
        f"{path.relative_to(SRC.parent)}:{node.lineno}"
        for path in sorted(SRC.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "to"
    ]

    assert defined == [], f"load at the dtype and device instead: {defined}"


@pytest.mark.parametrize(
    "dtype", [torch.int64, torch.float16, torch.bfloat16, torch.complex64, "float32"]
)
def test_load_accepts_only_float32_and_float64(dtype: object) -> None:
    """Loading at any other dtype raises with the fix."""
    with pytest.raises(
        DtypeMismatchError,
        match=r"is not float32 or float64; pass torch\.float32 or torch\.float64",
    ):
        bh.load("smpl", dtype=dtype)


def _tensors(
    value: object, path: str, seen: set[int]
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield every tensor reachable from `value`, with its path.

    The walk goes through dataclass fields, mappings, sequences and the attributes of
    BetterHuman and BetterRobot objects.
    """
    # Each object once, and no walk into atoms.
    if id(value) in seen or isinstance(
        value, (str, bytes, int, float, bool, type(None), torch.dtype, torch.device)
    ):
        return
    seen.add(id(value))

    if isinstance(value, torch.Tensor):
        yield path, value
    elif dataclasses.is_dataclass(value):
        for item in dataclasses.fields(value):
            yield from _tensors(getattr(value, item.name), f"{path}.{item.name}", seen)

    # Containers, by key or by position.
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _tensors(item, f"{path}[{key!r}]", seen)
    elif isinstance(value, (tuple, list, set, frozenset)):
        for index, item in enumerate(value):
            yield from _tensors(item, f"{path}[{index}]", seen)

    # A BetterHuman or BetterRobot object, through its attributes.
    elif type(value).__module__.startswith(
        ("better_human.", "better_robot.")
    ) and hasattr(value, "__dict__"):
        yield from _tensors(vars(value), path, seen)


@pytest.mark.slow
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_loader_builds_every_tensor_at_the_requested_dtype(
    tmp_path: Path, dtype: torch.dtype
) -> None:
    """A posed body's floating tensors have the requested dtype and device."""
    spec = flame_spec(tmp_path, dtype=dtype)
    human = bh.HumanModel.from_spec(
        spec, density=None, contact_frames={"chin": (0, None)}
    )
    identity = human.bake()
    state = identity.forward(human.model.q_neutral)

    # Fill the memo, so the walk reaches every output.
    state.vertices, state.joint_poses
    tensors = list(_tensors(state, "state", set()))
    floating = [
        (path, tensor.dtype) for path, tensor in tensors if tensor.is_floating_point()
    ]

    assert len(floating) > 30
    assert [(path, found) for path, found in floating if found != dtype] == []
    assert [path for path, tensor in tensors if tensor.device != spec.device] == []


@pytest.mark.slow
def test_identity_values_in_another_dtype_raise(tmp_path: Path) -> None:
    """Baking with float32 betas on a float64 model raises instead of casting."""
    human = bh.HumanModel.from_spec(flame_spec(tmp_path), density=None)

    with pytest.raises(
        DtypeMismatchError,
        match=(
            r"betas.dtype=torch.float32 != model.dtype=torch.float64; "
            r"pass betas.to\(torch.float64\)"
        ),
    ):
        human.bake(betas=torch.zeros(100, dtype=torch.float32))
