"""The package and its scripts find weights only through `better_human.io`.

The scan covers the package, tests, examples, tools, benchmarks and docs scripts. There
is one way to find the weights: `io.models_dir()` is the one reader of
`$BETTERHUMAN_MODELS_DIR`, and `io.weight_path` the one way to name a file under it. A
second lookup rule comes back through one of these, and the scan rejects each:
- a `models` path joined onto a base built from `__file__`, the working directory
  (`cwd()`, `getcwd()`) or the home directory (`home()`, `expanduser`), directly or
  through a name assigned from one, with `/`, `+`, `joinpath`, `os.path.join`,
  `Path(base, ...)` or an f-string;
- a relative or home-relative `Path("models/...")`, `Path("~/models/...")` or
  `os.path.join("models", ...)`;
- `__file__` of `better_human` or one of its modules;
- a read of the variable itself (`os.environ[...]`, `.get`, `getenv`) anywhere but
  `src/better_human/io/load.py`.
"""

from __future__ import annotations

import ast
from itertools import pairwise
from pathlib import Path

REPO = Path(__file__).parents[2]
SCANNED = ("src", "tests", "examples", "tools", "benchmarks", "docs")

# The one module that reads the variable: `io.models_dir`.
READER = Path("src/better_human/io/load.py")
BASE_CALLS = {"cwd", "getcwd", "home", "expanduser"}
JOIN_CALLS = {"Path", "PurePath", "join", "expanduser"}

# The variable's name and the constant `better_human.io.load` spells it with.
MODELS_ENV_SPELLINGS = {"BETTERHUMAN_MODELS_DIR", "MODELS_ENV"}


def _call_name(node: ast.AST) -> str:
    """Return the name a call calls, or "" when `node` is no call."""
    if not isinstance(node, ast.Call):
        return ""
    return getattr(node.func, "attr", getattr(node.func, "id", ""))


def _is_base(node: ast.AST, derived: set[str]) -> bool:
    """Say whether `node` uses `__file__`, the working or home directory.

    A name assigned from one of them, listed in `derived`, counts too.
    """
    return any(
        (isinstance(sub, ast.Name) and (sub.id == "__file__" or sub.id in derived))
        or _call_name(sub) in BASE_CALLS
        for sub in ast.walk(node)
    )


def _is_models(node: ast.AST) -> bool:
    """Say whether `node` is a string whose first path part is `models`.

    An f-string counts by its leading text, and a leading `./` or `~/` is skipped.
    """
    if isinstance(node, ast.JoinedStr) and node.values:
        node = node.values[0]
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.lstrip("./~").split("/")[0] == "models"
    )


def _names(tree: ast.AST) -> tuple[set[str], set[str]]:
    """Find the aliases of `better_human` and the names derived from a base.

    The aliases are the names bound to `better_human` or its modules. The derived names
    are those assigned from a base or from such a name.
    """
    aliases: set[str] = set()
    for node in ast.walk(tree):
        # `import better_human.x` binds `better_human` unless it names an alias.
        if isinstance(node, ast.Import):
            aliases |= {
                a.asname or "better_human"
                for a in node.names
                if a.name.split(".")[0] == "better_human"
            }

        # `from better_human.x import y` binds `y`, or its alias.
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] == "better_human"
        ):
            aliases |= {a.asname or a.name for a in node.names}

    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value
    ]

    # Names assigned from a base, then from those names, until nothing new.
    derived: set[str] = set()
    while True:
        new = {
            target.id
            for node in assignments
            if _is_base(node.value, derived)
            for target in (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            if isinstance(target, ast.Name) and target.id not in derived
        }

        if not new:
            return aliases, derived
        derived |= new


def _joined_parts(node: ast.AST) -> list[ast.AST]:
    """List the operands `node` joins into one path or string, in order.

    The list is empty when `node` joins nothing.
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div | ast.Add):
        return [node.left, node.right]
    if _call_name(node) == "joinpath":
        return [node.func.value, *node.args]
    if _call_name(node) in JOIN_CALLS:
        return node.args
    if isinstance(node, ast.JoinedStr):
        return node.values
    return []


def _builds_weights_path(node: ast.AST, aliases: set[str], derived: set[str]) -> bool:
    """Say whether `node` builds a path to the weights by hand."""
    # `__file__` of `better_human` or one of its modules.
    if isinstance(node, ast.Attribute) and node.attr == "__file__":
        root = node.value
        while isinstance(root, ast.Attribute):
            root = root.value
        return isinstance(root, ast.Name) and root.id in aliases

    if _call_name(node) in JOIN_CALLS and node.args and _is_models(node.args[0]):
        return True  # relative to the working directory

    # A `models` part joined right after a base.
    return any(
        _is_base(left, derived) and _is_models(right)
        for left, right in pairwise(_joined_parts(node))
    )


def _names_models_env(node: ast.AST) -> bool:
    """Say whether `node` spells the variable's name or its constant."""
    return (isinstance(node, ast.Constant) and node.value in MODELS_ENV_SPELLINGS) or (
        getattr(node, "id", getattr(node, "attr", None)) in MODELS_ENV_SPELLINGS
    )


def _reads_models_env(node: ast.AST) -> bool:
    """Say whether `node` reads the variable.

    A read is `environ[...]` (not an assignment), `.get(...)` or `getenv(...)`.
    """
    if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
        return _names_models_env(node.slice)
    return (
        _call_name(node) in ("get", "getenv")
        and bool(node.args)
        and _names_models_env(node.args[0])
    )


def _offences(tree: ast.AST, reader: bool = False) -> list[tuple[int, str]]:
    """List `(line, source)` of every hand-built weights path in `tree`.

    A read of the variable counts too, unless `reader` marks the module that may read
    it.
    """
    aliases, derived = _names(tree)

    return [
        (node.lineno, ast.unparse(node))
        for node in ast.walk(tree)
        if _builds_weights_path(node, aliases, derived)
        or (not reader and _reads_models_env(node))
    ]


def test_weights_are_found_through_io() -> None:
    """No scanned script builds a weights path by hand or reads the variable."""
    offences = [
        f"{path.relative_to(REPO)}:{line}: {what}"
        for folder in SCANNED
        for path in sorted((REPO / folder).rglob("*.py"))
        for line, what in _offences(
            ast.parse(path.read_text()), reader=path.relative_to(REPO) == READER
        )
    ]

    assert not offences, (
        "weights paths built by hand (use better_human.io.weight_path):\n"
        + "\n".join(offences)
    )


def test_the_scan_sees_every_spelling() -> None:
    """The scan flags each planted spelling by line and passes the fine ones."""
    source = (
        "import os\nfrom pathlib import Path\nimport better_human as bh\n"
        "import better_human.io\n"
        "from better_human import io\n"
        "a = Path(__file__).parents[2] / 'models' / 'smpl'\n"
        "ROOT = Path(__file__).parent\nBASE = ROOT.parent\n"
        "b = BASE / 'models/smplx'\nc = Path(bh.__file__)\n"
        "d = better_human.io.__file__\ne = io.__file__\n"
        "f = ROOT.joinpath('models', 'smpl')\n"
        "g = os.path.join(os.path.dirname(__file__), 'models')\n"
        "h = f'{ROOT}/models/smpl'\ni = str(BASE) + '/models'\n"
        "j = Path('models/SOMA')\nk = Path.cwd() / 'models'\n"
        "m = os.path.join('models', 'smpl')\nn = Path(os.getcwd(), './models')\n"
        "fine = Path(tmp) / 'models'\nfine = Path(tmp).joinpath('models')\n"
        "fine = f'{tmp}/models'\n"
        "fine = ', '.join(['models'])\nfine = Path(__file__).parent / 'goldens.py'\n"
        "o = Path.home() / 'models' / 'smpl'\np = Path('~/models/smpl').expanduser()\n"
        "q = os.path.expanduser('~/models')\n"
        "r = Path(os.environ['BETTERHUMAN_MODELS_DIR'])\n"
        "s = os.environ.get(io.load.MODELS_ENV)\nt = os.getenv(MODELS_ENV)\n"
        "fine = os.environ['HOME']\nos.environ['BETTERHUMAN_MODELS_DIR'] = str(tmp)\n"
    )

    # Lines 6, 9 to 20 and 26 to 31 hold an offence; the "fine" lines do not.
    assert sorted({line for line, _ in _offences(ast.parse(source))}) == [
        6,
        *range(9, 21),
        *range(26, 32),
    ]
