"""Imports follow two edge tables, within BetterHuman and into BetterRobot.

One table holds the edges among BetterHuman's units, the other the edges into
BetterRobot's. `viz` imports `core` only, and the root and the studio import what they
list.

A unit is a first-level subpackage or module of `better_human`, and the root
`__init__` is the unit `better_human`. `better_robot.testing.imported_packages` walks
every import, wherever it sits (module level, inside a function, under
`TYPE_CHECKING`). It resolves `from pkg import sub` to the unit `sub`. It reports a
BetterRobot target as its first-level unit (`better_robot.lie`), or as `better_robot`
for a name of BetterRobot's root. So a `better_robot.viewer.tools` import is part of
`better_robot.viewer`. Imports of other packages are not this test's subject.

An edge outside the tables that exists today sits in
`tests/contract/ratchets/edges.json` (`"from -> to"` -> the `path::symbol` that makes
it and why it goes). The ratchet only shrinks, and the fix that removes an edge
removes its entry.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from better_robot.testing import imported_packages

ROOT = "better_human"
SRC = Path(__file__).resolve().parents[2] / "src"
EDGE_RATCHET: dict[str, str] = json.loads(
    (Path(__file__).parent / "ratchets" / "edges.json").read_text()
)

ALLOWED: dict[str, set[str]] = {
    "io": set(),
    "mass": set(),
    "core": {"mass"},
    "families": {"core", "io", "mass"},
    "terms": {"core"},
    # The studio, not viz, reads and writes files.
    "viz": {"core"},
    "studio": {ROOT, "core", "families", "io", "mass", "viz"},
    # The root lists them all.
    ROOT: {
        "core",
        "families",
        "io",
        "mass",
        "studio",
        "terms",
        "viz",
    },
}

# Every row may import `better_robot.exceptions`: BetterHuman raises BetterRobot's
# errors and roots its own under `BetterRobotError`.
BR_ALLOWED: dict[str, set[str]] = {
    unit: {"better_robot.exceptions"} | targets
    for unit, targets in {
        "io": set(),
        "mass": {"better_robot.lie", "better_robot.spatial"},
        "core": {"better_robot", "better_robot.kinematics", "better_robot.lie"},
        # A rig builds its tree with ModelBuilder.add_joint and the joint kinds of
        # better_robot.model.
        "families": {
            "better_robot",
            "better_robot.io",
            "better_robot.kinematics",
            "better_robot.lie",
            "better_robot.model",
        },
        "terms": {
            "better_robot",
            "better_robot.dynamics",
            "better_robot.kinematics",
            "better_robot.optim",
        },
        # viz.skin checks that the binds are the model's joint poses at q_neutral
        # (so3).
        "viz": {"better_robot.lie", "better_robot.viewer"},
        # The studio takes Viewer, a first-level name, from BetterRobot's root.
        "studio": {"better_robot", "better_robot.lie", "better_robot.viewer"},
        ROOT: set(),
    }.items()
}


def _forbidden_edges(src: Path) -> set[str]:
    """Find every import of `src / "better_human"` outside the two tables.

    Each edge reads `"unit -> target"`.
    """
    edges = imported_packages(src, ROOT)
    new_units = sorted(edges.keys() - ALLOWED.keys())
    assert not new_units, (
        f"new units {new_units}: the owner's decision adds their rows to ALLOWED and "
        "BR_ALLOWED"
    )

    return {
        f"{unit} -> {target}"
        for unit, targets in edges.items()
        for target in targets
        if (target in edges and target not in ALLOWED[unit])
        or (target.split(".")[0] == "better_robot" and target not in BR_ALLOWED[unit])
    }


def _dynamic_imports(src: Path) -> list[str]:
    """List every dynamic import that the static walker misses.

    Each entry reads `"<path>, line <n>"`. A dynamic import is an `import_module` or
    `__import__` call. A call is flagged when its module name is not a string constant,
    or names `better_human`, `better_robot` or a relative module: such an import makes
    an edge that `imported_packages` never sees.
    """
    found = []
    for path in sorted((src / ROOT).rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (isinstance(node, ast.Call) and node.args):
                continue

            callee = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else getattr(node.func, "id", None)
            )
            if callee not in ("import_module", "__import__"):
                continue

            # Flag a computed name, or a literal one in either library or relative.
            name = node.args[0]
            if not (
                isinstance(name, ast.Constant) and isinstance(name.value, str)
            ) or name.value.startswith((ROOT, "better_robot", ".")):
                found.append(f"{path.relative_to(src)}, line {node.lineno}")

    return found


def test_no_dynamic_import_hides_an_edge() -> None:
    """No dynamic import hides an edge from the tables.

    `importlib.import_module("better_human.families")` would make an edge the tables
    never see.
    """
    found = _dynamic_imports(SRC)
    assert not found, (
        "dynamic imports of BetterHuman or BetterRobot units: import them "
        "statically:\n  " + "\n  ".join(found)
    )


def test_imports_follow_the_edge_tables() -> None:
    """Every import between units, and into BetterRobot, is in a table.

    Until its fix lands, an edge may sit in the ratchet instead.
    """
    new = sorted(_forbidden_edges(SRC) - EDGE_RATCHET.keys())
    assert not new, (
        "imports outside the edge tables (tests/contract/test_layer_dependencies.py): "
        "move the code to a unit the importer may import, or change the tables by the "
        "owner's decision:\n  " + "\n  ".join(new)
    )


def test_edge_ratchet_has_no_stale_entries() -> None:
    """Every ratchet entry is an edge that still exists.

    An edge that no longer exists leaves `tests/contract/ratchets/edges.json` in the
    commit that removes it.
    """
    stale = sorted(EDGE_RATCHET.keys() - _forbidden_edges(SRC))
    assert not stale, (
        "remove these edges from tests/contract/ratchets/edges.json:\n  "
        + "\n  ".join(stale)
    )


def test_a_planted_import_is_a_forbidden_edge(tmp_path: Path) -> None:
    """Planted imports show up as forbidden edges on the real walker.

    An import between units, one into BetterRobot and a dynamic import each show up.
    """
    sources = {
        "__init__": "from . import core\n",
        "core/__init__": "from better_human.viz import layers\n",
        "viz/__init__": "",
        "viz/layers": "import better_robot.viewer\n",
        "io": "from better_robot.lie import so3\n",
    }
    for module, source in sources.items():
        path = tmp_path / ROOT / f"{module}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)

    assert _forbidden_edges(tmp_path) == {"core -> viz", "io -> better_robot.lie"}

    (tmp_path / ROOT / "terms.py").write_text(
        "import importlib\n"
        "families = importlib.import_module('better_human.families')\n"
        "np = __import__('numpy')\n"
    )
    assert _dynamic_imports(tmp_path) == [f"{ROOT}/terms.py, line 2"]
