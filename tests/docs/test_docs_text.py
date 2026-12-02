"""The docs say what holds now, and their typed tables equal their source.

The tests check principles 7.7 and 7.9. What changed, and the code of the plan that
changed it, belong in the commit messages. No page of `docs/` and not the README names a
plan code (a work package, lane, ruling, review finding or phase such as `H9` or
`P10-D`) or tells history (`no longer`, `was moved`, `was added ... on <date>`).

Two tables are typed by hand and read here against what they copy. The README's family
table is read against each family's `FamilySpec`: its identity and stream groups, where
MHR and SOMA need the licensed weights. The weights layout of `docs/install.md` is read
against the folder and file each loader asks `io.weight_path` for.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import better_human as bh
from better_human.families import mhr_family, smpl_family, soma_family
from tests.support.random_archives import random_weight_spec
from tests.support.synthetic import write_family

REPO = Path(__file__).resolve().parents[2]
HISTORY = re.compile(
    r"\bruling\b|\bwp/[A-Z]|\blane [A-Z]\b|\bwork package\b"
    r"|\breview (?:finding|[HML]\d)|\b[GHRX]\d+(?:fix)?\b"
    r"|\bP\d+-[A-Z]|(?i:\bno\s+longer\b|\bwas\s+moved\b"
    r"|\bwas\s+added\b[^.]*?\bon\s+\d{4}-\d{2}-\d{2})"
)


def test_docs_pages_tell_no_history() -> None:
    """No page names a plan code or tells history.

    No page says "no longer", "was moved" or "was added ... on <date>".
    """
    found = []
    for page in [REPO / "README.md", *sorted((REPO / "docs").rglob("*.md"))]:
        relative = page.relative_to(REPO).as_posix()
        found += [
            f"{relative}: {' '.join(match[0].split())}"
            for match in HISTORY.finditer(page.read_text())
        ]

    assert found == [], "state what holds now instead:\n  " + "\n  ".join(found)


def _table(text: str, header: str) -> list[list[str]]:
    """Return the body rows of the Markdown table under a header.

    The header row starts with `header`. Each row is a list of stripped cells.
    """
    lines = text.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith(header))

    # The body starts under the separator row and ends at the first non-table line.
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def _ticked(cell: str) -> list[str]:
    """Return the backticked spans of a table cell."""
    return re.findall(r"`([^`]+)`", cell)


# How to build each family of the README's table without the user's weights; MHR and
# SOMA read them.
README_FAMILIES: dict[str, Callable[[Path], bh.FamilySpec]] = {
    "SMPL": lambda _: random_weight_spec("smpl"),
    "SMPL-H": lambda _: random_weight_spec("smplh"),
    "SMPL-X": lambda _: random_weight_spec("smplx"),
    "MANO": lambda folder: bh.families.mano(write_family(folder, "mano")),
    "FLAME": lambda folder: bh.families.flame(write_family(folder, "flame")),
    "MHR": lambda _: bh.families.mhr(),
    "SOMA": lambda _: bh.families.soma(),
}


def test_the_readme_family_table_lists_every_family() -> None:
    families = [
        row[0]
        for row in _table((REPO / "README.md").read_text(), "| family | loader |")
    ]
    assert families == list(README_FAMILIES)


@pytest.mark.parametrize(
    "family",
    [
        pytest.param(name, marks=pytest.mark.licensed)
        if name in ("MHR", "SOMA")
        else name
        for name in README_FAMILIES
    ],
)
def test_the_readme_family_table_gives_each_familys_groups(
    family: str, tmp_path: Path
) -> None:
    """Each row names the identity and stream groups of the family's spec.

    The spec is the one the family's default loader gives.
    """
    rows = {
        row[0]: row
        for row in _table((REPO / "README.md").read_text(), "| family | loader |")
    }
    spec = README_FAMILIES[family](tmp_path)

    assert (_ticked(rows[family][2]), _ticked(rows[family][3])) == (
        list(spec.identity_groups),
        list(spec.stream_groups),
    )


class _Asked(Exception):
    """The error the stand-in `weight_path` raises.

    Its arguments are the folder and file a loader asked for.
    """


# Each loader and the options that choose its file: every file of the layout table is
# one of these calls.
LAYOUT_LOADERS: dict[str, tuple[Callable[..., Any], list[dict[str, Any]]]] = {
    "SMPL": (
        bh.families.smpl,
        [{"gender": gender} for gender in ("neutral", "male", "female")],
    ),
    "SMPL-H": (
        bh.families.smplh,
        [{"gender": gender} for gender in ("neutral", "male", "female")],
    ),
    "SMPL-X": (
        bh.families.smplx,
        [{"gender": gender} for gender in ("neutral", "male", "female")],
    ),
    "MANO": (bh.families.mano, [{"side": side} for side in ("right", "left")]),
    "FLAME": (
        bh.families.flame,
        [{"gender": gender} for gender in ("generic", "male", "female")],
    ),
    "MHR": (bh.families.mhr, [{"lod": lod} for lod in range(7)]),
    "SOMA": (bh.families.soma, [{}]),
}


def _expand(pattern: str) -> list[str]:
    """Expand the brace patterns of a file name in the layout table.

    `a{x,y}b` gives `axb` and `ayb`, and `a{0..2}` gives `a0`, `a1` and `a2`.
    """
    match = re.search(r"\{([^}]*)\}", pattern)
    if match is None:
        return [pattern]

    # The first brace holds a range "first..last" or a list "x,y"; later braces recurse.
    first, _, last = match[1].partition("..")
    choices = (
        [str(value) for value in range(int(first), int(last) + 1)]
        if last
        else match[1].split(",")
    )

    return [
        path
        for choice in choices
        for path in _expand(pattern[: match.start()] + choice + pattern[match.end() :])
    ]


def test_the_weights_layout_is_where_each_loader_looks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The layout table lists the files each loader asks for.

    Each row's folder and files are the `io.weight_path(folder, file)` calls of its
    loader, over its options.
    """

    # The stand-in stops each loader at its weight_path call and reports the call.
    def asked(folder: str, filename: str, *, path: object = None) -> Path:
        raise _Asked(folder, filename)

    for module in (smpl_family, mhr_family, soma_family):
        monkeypatch.setattr(module, "weight_path", asked)

    rows = _table(
        (REPO / "docs" / "install.md").read_text(), "| Family | Folder | File |"
    )
    assert [row[0] for row in rows] == list(LAYOUT_LOADERS)

    for family, folder, files in rows:
        loader, options = LAYOUT_LOADERS[family]
        calls = set()
        for option in options:
            with pytest.raises(_Asked) as call:
                loader(**option)
            calls.add(call.value.args)

        listed = {
            (_ticked(folder)[0], path)
            for pattern in _ticked(files)
            for path in _expand(pattern)
        }
        assert listed == calls, family
