"""Run every Python fence of the docs and compare every output fence.

Each Python fence of `docs/**/*.md` and `README.md` runs once, and every `output` fence
is compared in full. `better_robot.testing.snippets.check_page` does the run and the
comparison. Its docstring has the rules: seeded, CPU only, a fake viser server, floats
to half a unit of their last printed digit, and an opt-out only with a reason.

A page runs on the random-weight archives of `tests/support/random_weights/` with
`$BETTERHUMAN_MODELS_DIR` unset. An audit hook (`WEIGHTS_GUARD`, installed in the
runner's interpreter through a `sitecustomize`) refuses to open a weights file outside
`tests/support/` and the packaged assets. So a fence that reaches for licensed weights
fails, by the variable or by an explicit path. A page that needs them is a key of
`LICENSED`, with its reason, and runs in the release tier.

This module also checks that output fences dock under a Python fence and that every
referenced image exists.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest
from better_robot.testing.snippets import check_page

REPO = Path(__file__).parents[2]
DOCS = REPO / "docs"
OUTPUT_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```[ \t]*output[^\n]*\n(?P<body>.*?)^[ \t]*```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
IMAGE = re.compile(r"!\[[^\]]*\]\((?P<path>[^)\s]+)")
VIDEO_SRC = re.compile(r"""(?:src|poster)=["'](?P<path>[^"']+)["']""")
FIGURE = re.compile(
    r"(?<![\w/])(?P<path>(?:\.\./)*(?:figures|images)/"
    r"[\w./-]+\.(?:svg|png|jpg|gif|webm|mp4|webp))"
)
LICENSED = {
    "docs/install.md": (
        "it loads the licensed SMPL, SMPL-X, MHR and SOMA weights from "
        "$BETTERHUMAN_MODELS_DIR"
    ),
    "docs/mass.md": (
        "it prints the masses of the licensed SMPL-X body, from $BETTERHUMAN_MODELS_DIR"
    ),
}

# The folders an unlisted page may read weights from: the random-weight archives and
# the package data.
WEIGHT_FOLDERS = (
    REPO / "tests" / "support",
    REPO / "src" / "better_human" / "io" / "assets",
)

# The runner's sitecustomize: an open of a .npz, .pkl or .pt file outside WEIGHT_FOLDERS
# raises.
WEIGHTS_GUARD = """
import os, sys

_ALLOWED = tuple(os.path.realpath(folder) + os.sep for folder in os.environ["BH_DOCS_WEIGHT_FOLDERS"].split(os.pathsep))


def _guard(event, args):
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.fsdecode(args[0])
        if path.endswith((".npz", ".pkl", ".pt")) and not os.path.realpath(path).startswith(_ALLOWED):
            raise PermissionError(f"{path}: a page outside LICENSED reads weights from tests/support/ only")


sys.addaudithook(_guard)
"""  # noqa: E501

# Loading MHR, SOMA and SMPL-X from licensed files takes about a minute on a host whose
# transparent huge pages stall large reads (NUMPY_MADVISE_HUGEPAGE=0 avoids it,
# CLAUDE.md). A page that does it gets the time.
LICENSED_TIMEOUT_S = 600.0


def _pages() -> list[Path]:
    """Return every docs page and the README."""
    return [*sorted(DOCS.rglob("*.md")), REPO / "README.md"]


def _name(page: Path) -> str:
    """Return a page's path from the repository root."""
    return page.relative_to(REPO).as_posix()


@pytest.mark.parametrize(
    "page",
    [
        pytest.param(
            p, id=_name(p), marks=[pytest.mark.licensed] if _name(p) in LICENSED else []
        )
        for p in _pages()
    ],
)
def test_page_fences_run_and_print_their_output_fences(
    page: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A page's fences run once, and every output fence is compared in full.

    Only a `LICENSED` page sees the weights.
    """
    # An unlisted page runs without the variable and under the weights guard.
    if _name(page) not in LICENSED:
        monkeypatch.delenv("BETTERHUMAN_MODELS_DIR", raising=False)
        (tmp_path / "sitecustomize.py").write_text(WEIGHTS_GUARD)
        python_path = os.pathsep.join(
            filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")])
        )
        monkeypatch.setenv("PYTHONPATH", python_path)
        weight_folders = os.pathsep.join(map(str, WEIGHT_FOLDERS))
        monkeypatch.setenv("BH_DOCS_WEIGHT_FOLDERS", weight_folders)

    timeout_s = LICENSED_TIMEOUT_S if _name(page) in LICENSED else 120.0
    compared = check_page(page, root=REPO, timeout_s=timeout_s)
    assert compared == len(OUTPUT_FENCE.findall(page.read_text())), (
        f"{page.name}: an output fence went unchecked"
    )


def test_licensed_pages_exist() -> None:
    """Every `LICENSED` key names a page.

    So a moved page cannot leave the release tier silently.
    """
    assert all((REPO / name).is_file() for name in LICENSED), sorted(LICENSED)


def _output_fences(page: Path) -> list[tuple[int, str, str]]:
    """Return the line, indent and body of every output fence on the page.

    The line is 0-based.
    """
    text = page.read_text()
    return [
        (text.count("\n", 0, m.start()), m["indent"], m["body"])
        for m in OUTPUT_FENCE.finditer(text)
    ]


@pytest.mark.parametrize("page", _pages(), ids=_name)
def test_output_fences_follow_python(page: Path) -> None:
    """Every output fence docks under a Python fence closed on the line above."""
    lines = page.read_text().splitlines()
    for line, indent, _ in _output_fences(page):
        assert line > 0 and lines[line - 1] == indent + "```", (
            f"{page.relative_to(REPO)}:{line + 1} output fence is not docked"
        )

        # The fence that closed there must have opened as a Python fence.
        start = next(
            i for i in range(line - 2, -1, -1) if lines[i].startswith(indent + "```")
        )
        assert lines[start].startswith(indent + "```python"), (
            f"{page.relative_to(REPO)}:{line + 1} output follows a non-python fence"
        )


def test_index_has_runnable_snippet() -> None:
    """The landing page example is part of the snippet run."""
    assert re.search(r"^```python\n", (DOCS / "index.md").read_text(), re.MULTILINE)


@pytest.mark.parametrize("page", _pages(), ids=_name)
def test_referenced_images_exist(page: Path) -> None:
    """Every image and video a page references exists.

    The references are each `![...](path)`, `figures/*.svg` and `images/*` path of the
    docs and the README, and the sources of each `<video>`.
    """
    text = page.read_text()
    paths = {m["path"] for m in IMAGE.finditer(text)} | {
        m["path"] for m in FIGURE.finditer(text)
    }

    # mkdocs rewrites Markdown links but leaves raw HTML alone, and with directory URLs
    # a page lives one level deeper in the built site than its source: a page becomes
    # the index page of a folder named after it.
    built_dir = page.parent if page.name == "index.md" else page.parent / page.stem
    video_paths = {
        m["path"]
        for video in re.findall(r"<video.*?</video>", text, re.DOTALL)
        for m in VIDEO_SRC.finditer(video)
    }

    missing = [
        path
        for path in sorted(paths)
        if "://" not in path
        and not (page.parent / path.split("#")[0]).resolve().exists()
    ] + [
        path
        for path in sorted(video_paths)
        if not (built_dir / path).resolve().exists()
    ]
    assert not missing, f"{page.relative_to(REPO)} references missing files: {missing}"
