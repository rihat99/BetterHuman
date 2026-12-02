"""The declared caches and no other (principles 5.6 and 11.6).

`HumanState._memo` (a state's outputs) and `Identity._frame_placements` (an identity's
contact-frame placements) are the only caches. Both are `init=False`, so
`dataclasses.replace` starts them empty, and each is reached by one function. Each key
carries the grad mode and the inference mode. So a value made under `no_grad` never
serves a differentiable call, and an inference tensor never serves a call outside
`inference_mode`.

A new cache fails here:
- a dataclass field with `init=False`;
- a module-level empty container;
- a `functools` cache outside `FUNCTOOLS_CACHES` (each entry with its reason; none
  today);
- a declared cache reached from another function.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import better_human as bh
from tests.support.random_archives import random_weight_spec

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "better_human"
HUMAN_MODEL = "src/better_human/core/human_model.py"
CACHES = {
    "Identity._frame_placements": (HUMAN_MODEL, "_contact_placements"),
    "HumanState._memo": (HUMAN_MODEL, "_memoised"),
}

FUNCTOOLS_CACHE_NAMES = {"cache", "lru_cache", "cached_property"}
FUNCTOOLS_CACHES: dict[str, str] = {}
STORES = {
    "dict",
    "list",
    "set",
    "defaultdict",
    "OrderedDict",
    "Counter",
    "WeakKeyDictionary",
    "WeakValueDictionary",
}

FRAMES = {"heel": (3458, None), "tip": (412, "neck")}


def _modules() -> list[tuple[str, ast.Module]]:
    """Parse every module of `src`, by its path from the repository root."""
    return [
        (file.relative_to(REPO).as_posix(), ast.parse(file.read_text()))
        for file in sorted(SRC.rglob("*.py"))
    ]


def _late_fields(tree: ast.Module) -> list[str]:
    """List `Class.field` of every field declared `field(..., init=False)`."""
    return [
        f"{node.name}.{ast.unparse(item.target)}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        for item in node.body
        if isinstance(item, ast.AnnAssign)
        and isinstance(item.value, ast.Call)
        and any(
            keyword.arg == "init"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False
            for keyword in item.value.keywords
        )
    ]


def _module_stores(tree: ast.Module) -> list[str]:
    """List every module-level binding of a name to an empty container.

    Such a store is one that a function could fill as a cache.
    """
    found = []
    for statement in tree.body:
        # An empty `{}` or `[]` literal.
        value = (
            statement.value
            if isinstance(statement, ast.Assign | ast.AnnAssign)
            else None
        )
        empty_literal = isinstance(
            value, ast.Dict | ast.List | ast.Set
        ) and not ast.unparse(value).strip("{}[]")

        # Or a call of a store type with no arguments, such as `defaultdict()`.
        call = value.func if isinstance(value, ast.Call) else None
        name = (
            call.id
            if isinstance(call, ast.Name)
            else call.attr
            if isinstance(call, ast.Attribute)
            else None
        )

        if empty_literal or (name in STORES and not value.args):
            found.append(ast.unparse(statement))

    return found


def _reaches(tree: ast.Module) -> list[tuple[str, str | None]]:
    """List every reach of a cache by attribute or by string.

    Each reach is `(cache attribute, enclosing function or None)`.
    """
    names = {cache.split(".")[1] for cache in CACHES}
    reaches: list[tuple[str, str | None]] = []

    def visit(node: ast.AST, function: str | None) -> None:
        """Record the reaches under `node`, by their enclosing function."""
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name

        name = (
            node.attr
            if isinstance(node, ast.Attribute)
            else node.value
            if isinstance(node, ast.Constant)
            else None
        )
        if isinstance(name, str) and name in names:
            reaches.append((name, function))

        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, None)

    return reaches


def _functools_caches(tree: ast.Module) -> list[str | None]:
    """List the function around each `functools` cache, None at module level.

    A cache counts reached through the module or by an imported name.
    """
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "functools"
        for alias in node.names
        if alias.name in FUNCTOOLS_CACHE_NAMES
    }
    found: list[str | None] = []

    def visit(node: ast.AST, function: str | None) -> None:
        """Record the caches under `node`, by their enclosing function."""
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = node.name

        through_module = (
            isinstance(node, ast.Attribute)
            and node.attr in FUNCTOOLS_CACHE_NAMES
            and isinstance(node.value, ast.Name)
            and node.value.id == "functools"
        )
        if through_module or (isinstance(node, ast.Name) and node.id in imported):
            found.append(function)

        for child in ast.iter_child_nodes(node):
            visit(child, function)

    visit(tree, None)

    return found


def _state(*, grad: bool) -> bh.HumanState:
    """Pose a random-weight SMPL body in float64, `q` requiring grad or not."""
    human = bh.HumanModel.from_spec(
        random_weight_spec("smpl", dtype=torch.float64), density=None
    )
    return human.bake().forward(human.model.q_neutral.clone().requires_grad_(grad))


def test_the_declared_caches_are_the_only_late_fields() -> None:
    """The declared caches are the only fields outside the constructor.

    A field outside the constructor is a cache. The declared ones stay out of `init`
    and `repr`, and their classes compare by identity, so a cache never enters `==`.
    """
    found = {field for _, tree in _modules() for field in _late_fields(tree)}
    assert found == CACHES.keys(), (
        f"a new cache is the owner's decision; declare it in CACHES: {sorted(found)}"
    )

    for cls in (bh.Identity, bh.HumanState):
        assert cls.__eq__ is object.__eq__, cls.__name__
        for field in dataclasses.fields(cls):
            if f"{cls.__name__}.{field.name}" in CACHES:
                assert not field.init and not field.repr, f"{cls.__name__}.{field.name}"


def test_no_module_level_store_in_src() -> None:
    """No module binds a name to an empty container.

    A function would fill such a container as a process-wide cache.
    """
    found = [
        f"{path}: {store}"
        for path, tree in _modules()
        for store in _module_stores(tree)
    ]

    assert found == [], "a store that outlives its call is a cache:\n  " + "\n  ".join(
        found
    )


def test_only_its_function_reaches_a_cache() -> None:
    """Every reach of a cache sits in the one function that owns it.

    A reach is a read or a write, by attribute or by string.
    """
    owners = {cache.split(".")[1]: owner for cache, owner in CACHES.items()}
    found = [
        f"{path}: {function} reaches {name}; only {owners[name][1]} may"
        for path, tree in _modules()
        for name, function in _reaches(tree)
        if (path, function) != owners[name]
    ]

    assert found == []


def test_functools_caches_are_the_reasoned_ones() -> None:
    """Every `functools` cache has its reason in `FUNCTOOLS_CACHES`.

    A `functools` cache lives as long as the process.
    """
    found = {
        f"{path}::{function}"
        for path, tree in _modules()
        for function in _functools_caches(tree)
    }

    assert found == FUNCTOOLS_CACHES.keys(), (
        "functools caches without a reason: "
        f"{sorted(found - FUNCTOOLS_CACHES.keys())}; "
        f"entries whose cache is gone: {sorted(FUNCTOOLS_CACHES.keys() - found)}"
    )


def test_replace_starts_with_empty_caches() -> None:
    """`dataclasses.replace` on an identity or a state carries no cache over."""
    # Fill both caches.
    state = _state(grad=False)
    state.contact_frame_poses(FRAMES)
    state.vertices
    assert state.identity._frame_placements and state._memo

    assert dataclasses.replace(state.identity)._frame_placements == {}
    assert dataclasses.replace(state)._memo == {}


def test_a_value_made_under_no_grad_never_serves_a_grad_call() -> None:
    """Both caches key by the grad mode.

    After a `no_grad` read, a differentiable read gets a graph.
    """
    state = _state(grad=True)
    with torch.no_grad():
        assert not state.vertices.requires_grad
        assert not state.contact_frame_poses(FRAMES).requires_grad

    vertices, frames = state.vertices, state.contact_frame_poses(FRAMES)
    assert vertices.requires_grad and frames.requires_grad
    torch.autograd.grad((vertices.sum() + frames.sum()), state.q)

    # Each cache now holds entries for both grad modes.
    assert {key.rsplit("/", 1)[1] for key in state._memo} == {"False", "True"}
    assert {key[1] for key in state.identity._frame_placements} == {False, True}


def test_an_inference_tensor_never_serves_a_call_outside_inference_mode() -> None:
    """Both caches key by the inference mode too.

    After an `inference_mode` read, a `no_grad` read gets normal tensors, which a later
    differentiable loss may save. Keyed by the grad mode alone, it got the inference
    tensors, and a loss on the vertices raised in backward.
    """
    state = _state(grad=False)
    with torch.inference_mode():
        assert state.vertices.is_inference()
        assert state.identity._contact_placements(FRAMES)[1].is_inference()

    with torch.no_grad():
        vertices, skin_affines = state.vertices, state.skin_affines
        placements = state.identity._contact_placements(FRAMES)[1]
    assert not any(
        value.is_inference() for value in (vertices, skin_affines, placements)
    )

    # A differentiable loss on the vertices runs backward.
    weights = torch.ones(3, dtype=vertices.dtype, requires_grad=True)
    (vertices * weights).sum().backward()


@pytest.mark.slow
def test_a_compiled_call_stores_placements_made_outside_inference_mode() -> None:
    """A compiled call stores placements made outside `inference_mode`, once.

    Dynamo cannot trace the inference-mode check, so a compiled call keys its
    placements as outside `inference_mode` and computes a miss eagerly outside it.
    Computed in the trace, a call inside `inference_mode` stored its inference tensors
    under that key, and a later eager `no_grad` read got them. Storing none, a compiled
    caller recomputed them on every call.
    """
    state = _state(grad=False)
    compiled = torch.compile(
        lambda state: state.contact_frame_poses(FRAMES), backend="eager"
    )
    with torch.inference_mode():
        assert compiled(state).is_inference()

    # One entry, keyed with grad off and outside `inference_mode`, a normal tensor.
    ((key, (_, local)),) = state.identity._frame_placements.items()
    assert key[1:] == (False, False) and not local.is_inference()

    # An eager read and a compiled call both reuse it.
    with torch.no_grad():
        assert state.identity._contact_placements(FRAMES)[1] is local
        with patch.object(
            bh.Identity, "_placements", side_effect=AssertionError("computed again")
        ):
            compiled(state)
