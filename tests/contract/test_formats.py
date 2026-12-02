"""Each file format names itself and its version, and old files still load.

For each BetterHuman format in `io.formats.LATEST`:
- the latest version round-trips;
- a fixture of every past version in `tests/support/formats/` reads through its
  migration and equals the latest fixture;
- a later version and another format are refused, naming both;
- `docs/reference/formats/<name>.md` specifies it.

No module but `src/better_human/io/formats.py` and `src/better_human/io/schema.py`
names `format_version` (8.8), and none loads a pickle but the listed exception.

The fixtures are synthetic and frozen. `tests/support/formats/make_fixtures.py` wrote
them (every field a distinct constant, the v1 archives as the converters first wrote
them), `SHA256SUMS` there lists them, and a rerun writes the same bytes. Each spec
page's field tables equal the reader's schema, field by field. Each `json` example of a
spec page names its format at the latest version and reads through the format's
reader.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import runpy
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from better_robot.exceptions import UnknownNameError

from better_human.io import FormatError, check_format, read_frame_set, write_frame_set
from better_human.io.formats import (
    DENSITY_TABLES,
    FRAME_SET,
    LATEST,
    MHR,
    MIGRATIONS,
    SEGMENTATION,
    SOMA,
    header,
    upgrade,
)
from better_human.io.load import load_model_npz
from better_human.io.schema import (
    DENSITY_TABLES_SCHEMA,
    MHR_SCHEMA,
    SEGMENTATION_SCHEMA,
    SOMA_SCHEMA,
    ModelSchema,
)
from better_human.studio.persistence import (
    POSE_FORMAT,
    SEGMENTATION_FORMAT,
    read_pose,
    read_segmentation,
    write_pose,
    write_segmentation,
)

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "better_human"
FIXTURES = REPO / "tests" / "support" / "formats"
CONVERTERS = REPO / "tools" / "convert"

# The modules that may name `format_version`: the one check with its migrations, and
# the archive schemas.
FORMAT_VERSION_MODULES = ("io/formats.py", "io/schema.py")

# `path -> reason` for each module that still loads a pickle; an entry leaves with its
# fix.
ALLOW_PICKLE_EXCEPTIONS: dict[str, str] = {}

READERS: dict[str, tuple[str, Callable[[Path], Any]]] = {
    MHR: ("npz", lambda path: load_model_npz(path, MHR_SCHEMA)),
    SOMA: ("npz", lambda path: load_model_npz(path, SOMA_SCHEMA)),
    FRAME_SET: ("json", read_frame_set),
    SEGMENTATION: ("npz", lambda path: load_model_npz(path, SEGMENTATION_SCHEMA)),
    DENSITY_TABLES: ("npz", lambda path: load_model_npz(path, DENSITY_TABLES_SCHEMA)),
    SEGMENTATION_FORMAT: ("json", read_segmentation),
    POSE_FORMAT: ("json", read_pose),
}

# The writer of each JSON format, which takes what its reader returns (the archive
# writers are the converters).
JSON_WRITERS: dict[str, Callable[[Path, Any], None]] = {
    FRAME_SET: write_frame_set,
    SEGMENTATION_FORMAT: write_segmentation,
    POSE_FORMAT: write_pose,
}

# The provenance a v1 archive migrates to: an MHR v1 archive has none, and a SOMA v1
# archive carries it as `source`.
V1_PROVENANCE = {MHR: "unknown (v1)", SOMA: '{"package": "py-soma-x"}'}

# Every format. SOMA's write cases run in the full tier: rewriting its archive
# compresses the schema's fixed sizes (18056 vertices, 40 MB), seconds on this host.
WRITTEN_FORMATS = [
    pytest.param(name, marks=pytest.mark.slow) if name == SOMA else name
    for name in LATEST
]

# Every migration. SOMA's is full tier: its 40 MB fixtures stall on hosts with
# transparent huge pages (fast: ~1 s).
MIGRATION_CASES = [
    pytest.param(
        name,
        version,
        id=f"{name}_v{version}",
        marks=pytest.mark.slow if name == SOMA else (),
    )
    for name, version in sorted(MIGRATIONS)
]


def _short(format: str) -> str:
    """Return the file stem of a format's fixtures and spec page.

    For example `better_human.studio.pose` -> `studio_pose`.
    """
    return format.removeprefix("better_human.").replace(".", "_")


def _fixture(format: str, version: int) -> Path:
    """Return the fixture of `format` at `version`."""
    return FIXTURES / f"{_short(format)}_v{version}.{READERS[format][0]}"


def _read(format: str, path: Path) -> Any:
    """Return what the reader returns, with archive fields as NumPy arrays."""
    value = READERS[format][1](path)
    if format in JSON_WRITERS:
        return value

    return {
        name: array if isinstance(array, np.ndarray) else array.numpy()
        for name, array in value.items()
    }


def _comparable(format: str, value: Any) -> Any:
    """Return archive fields as `name -> (dtype, shape, bytes)`.

    What a JSON reader returns stays as it is.
    """
    if format in JSON_WRITERS:
        return value

    return {
        name: (array.dtype, array.shape, array.tobytes())
        for name, array in value.items()
    }


def _rewrite(source: Path, destination: Path, changes: dict[str, Any]) -> Path:
    """Write `source` with the `changes` header fields to `destination`."""
    if source.suffix == ".json":
        fields = {**json.loads(source.read_text()), **changes}
        destination.write_text(json.dumps(fields))
    else:
        with np.load(source, allow_pickle=False) as archive:
            np.savez_compressed(
                destination,
                **{**{name: archive[name] for name in archive.files}, **changes},
            )

    return destination


@pytest.mark.parametrize("format", WRITTEN_FORMATS)
def test_latest_version_round_trips(format: str, tmp_path: Path) -> None:
    """What the reader returns, written back, is the file again.

    The archive writers are the converters, so an archive is written back with NumPy.
    """
    fixture = _fixture(format, LATEST[format])
    latest = _read(format, fixture)

    copy = tmp_path / fixture.name
    if format in JSON_WRITERS:
        JSON_WRITERS[format](copy, latest)
        assert copy.read_text() == fixture.read_text()
    else:
        np.savez_compressed(copy, **latest)

    assert _comparable(format, _read(format, copy)) == _comparable(format, latest)


@pytest.mark.parametrize(("format", "version"), MIGRATION_CASES)
def test_past_version_reads_through_migration_as_the_latest(
    format: str, version: int
) -> None:
    """A past version reads through its migration as the latest fixture."""
    past_file = _fixture(format, version)
    past = _comparable(format, _read(format, past_file))
    latest_file = _fixture(format, LATEST[format])
    latest = _comparable(format, _read(format, latest_file))

    if format not in JSON_WRITERS:
        # A v1 archive's provenance is its own; everything else is the v2 archive's.
        assert past.pop("provenance")[2] == np.asarray(V1_PROVENANCE[format]).tobytes()
        latest.pop("provenance")

    assert past == latest


@pytest.mark.parametrize("format", WRITTEN_FORMATS)
def test_an_added_field_is_ignored(format: str, tmp_path: Path) -> None:
    """A file may carry a field its reader does not know (Law 7).

    The reader returns what it returns without the field.
    """
    fixture = _fixture(format, LATEST[format])
    added = (
        np.asarray([1.0, 2.0])
        if READERS[format][0] == "npz"
        else {"note": "written by a later tool"}
    )
    path = _rewrite(fixture, tmp_path / fixture.name, {"added_field": added})

    assert _comparable(format, _read(format, path)) == _comparable(
        format, _read(format, fixture)
    )


@pytest.mark.parametrize("format", WRITTEN_FORMATS)
def test_later_version_is_refused_naming_both(format: str, tmp_path: Path) -> None:
    """A later version is refused, naming the format and both versions."""
    later = LATEST[format] + 1
    fixture = _fixture(format, LATEST[format])
    path = _rewrite(fixture, tmp_path / fixture.name, {"format_version": later})

    with pytest.raises(
        FormatError,
        match=rf"{format} format_version {later} is later than {LATEST[format]}",
    ):
        _read(format, path)


@pytest.mark.parametrize("format", WRITTEN_FORMATS)
def test_another_format_is_refused_naming_both(format: str, tmp_path: Path) -> None:
    """A file of another format is refused, naming both formats."""
    fixture = _fixture(format, LATEST[format])
    path = _rewrite(fixture, tmp_path / fixture.name, {"format": "x.y"})

    with pytest.raises(
        FormatError, match=rf"expected a {format} file, got format 'x.y'"
    ):
        _read(format, path)


def test_another_format_is_refused_before_any_migration(tmp_path: Path) -> None:
    """A v1 archive naming another format is refused before any migration.

    It is not migrated into an MHR archive.
    """
    path = _rewrite(_fixture(MHR, 1), tmp_path / "mhr_v1.npz", {"format": SOMA})

    with pytest.raises(
        FormatError, match=rf"expected a {MHR} file, got format '{SOMA}'"
    ):
        _read(MHR, path)


def test_a_format_without_its_version_is_refused() -> None:
    """A file that names its format without `format_version` is refused."""
    with pytest.raises(
        FormatError, match=rf"a {FRAME_SET} file without format_version"
    ):
        check_format(
            {"format": FRAME_SET, "frames": {}},
            format=FRAME_SET,
            version=LATEST[FRAME_SET],
        )


@pytest.mark.parametrize("format", [FRAME_SET, SEGMENTATION_FORMAT])
def test_a_file_that_names_its_format_at_version_0_is_refused(format: str) -> None:
    """A file that names its format at version 0 is refused.

    Version 0 is the file without a header, so a header that says 0 is malformed. Such
    a file was migrated as a version-0 one: its header became a frame, or a part, of the
    result.
    """
    fields = {"format": format, "format_version": 0, "pelvis": [1, 2]}

    with pytest.raises(
        FormatError,
        match=(
            rf"f\.json: a {format} file that names its format is "
            rf"format_version 1 or"
        ),
    ):
        upgrade(fields, format=format, source="f.json")


@pytest.mark.parametrize("format", [FRAME_SET, SEGMENTATION_FORMAT])
def test_a_file_at_version_0_without_its_format_is_refused(format: str) -> None:
    """A file at version 0 that does not name its format is refused.

    A `format_version` without `format` is a header too, so the file is not version 0.
    Such a file was migrated as a version-0 one: its `format_version` became a frame, or
    a part, of the result.
    """
    fields = {"format_version": 0, "pelvis": 3458}

    with pytest.raises(
        FormatError,
        match=(
            rf"f\.json: a {format} file with format_version 0 and no format; "
            rf"version 0"
        ),
    ):
        upgrade(fields, format=format, source="f.json")


@pytest.mark.parametrize("version", ["1", 1.0, None, True])
def test_a_version_that_is_not_an_integer_is_refused(version: object) -> None:
    """A `format_version` that is not an `int` is refused, naming the value."""
    with pytest.raises(
        FormatError,
        match=rf"format_version {version!r} is not an integer\. Write the file",
    ):
        check_format(
            {"format": FRAME_SET, "format_version": version},
            format=FRAME_SET,
            version=LATEST[FRAME_SET],
        )


@pytest.mark.parametrize("fields", [[1, 2], "abc", 5, None])
@pytest.mark.parametrize("format", [FRAME_SET, POSE_FORMAT])
def test_fields_that_are_not_a_mapping_are_refused(format: str, fields: object) -> None:
    """Fields that are not a mapping are refused, naming their type.

    The check reads the format only to name it. Two formats stand for all seven, so a
    fixed name fails one.
    """
    with pytest.raises(
        FormatError,
        match=(
            rf"f\.json: a {format} file is a mapping of fields "
            rf".*got {type(fields).__name__}"
        ),
    ):
        upgrade(fields, format=format, source="f.json")


def test_an_unknown_format_is_an_unknown_name() -> None:
    """An unknown format raises `UnknownNameError`, naming it."""
    with pytest.raises(UnknownNameError, match=r"unknown file format 'x\.y'"):
        upgrade({}, format="x.y")


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        pytest.param(
            {"format": FRAME_SET, "format_version": 1}, "expected a", id="other_format"
        ),
        pytest.param(
            {"format": POSE_FORMAT}, "without format_version", id="no_version"
        ),
        pytest.param(
            {"format": POSE_FORMAT, "format_version": "1"},
            "is not an integer",
            id="string_version",
        ),
        pytest.param(
            {"format": POSE_FORMAT, "format_version": 2}, "is later than 1", id="later"
        ),
    ],
)
def test_a_refused_studio_file_names_the_studio_as_the_fix(
    fields: dict, match: str
) -> None:
    """A refused studio file names re-saving it in the studio as the fix.

    No converter writes the studio's files, so a refusal tells the user to re-save the
    file in the studio.
    """
    with pytest.raises(
        FormatError, match=rf"{match}.*[Rr]e-save it in the studio\.$"
    ) as refused:
        upgrade(fields, format=POSE_FORMAT, source="pose.json")

    assert "converter" not in str(refused.value)


def test_a_version_0_studio_pose_is_refused_naming_why_and_the_fix() -> None:
    """A version-0 studio pose is refused, naming why and the fix.

    The pre-format studio saved no joint_names, and neither a migration nor re-saving
    the file can bring them back.
    """
    with pytest.raises(
        FormatError,
        match=(
            r"format_version 0 has no migration .*no joint_names"
            r".*pose the model again .*save it\.$"
        ),
    ):
        upgrade(
            {"model_key": "smpl_neutral", "q": [0.0]},
            format=POSE_FORMAT,
            source="pose.json",
        )


def test_a_past_version_without_the_field_its_migration_reads_is_refused() -> None:
    """A past file without the field its migration reads is refused, naming it."""
    v1 = {"format": SOMA, "format_version": np.int64(1)}

    with pytest.raises(
        FormatError,
        match=(
            r"v1\.npz: a better_human\.soma format_version 1 file without "
            r".*'source'"
        ),
    ):
        upgrade(v1, format=SOMA, source="v1.npz")


def _spec_page(format: str) -> Path:
    """Return the spec page of `format`."""
    return REPO / "docs" / "reference" / "formats" / f"{_short(format)}.md"


@pytest.mark.parametrize("format", LATEST)
def test_every_format_has_a_spec_page(format: str) -> None:
    """Every format has its page under `docs/reference/formats/`."""
    page = _spec_page(format)
    assert page.is_file(), f"{format} has no spec page {page.relative_to(REPO)}"


JSON_FORMATS = [name for name, (suffix, _) in READERS.items() if suffix == "json"]


@pytest.mark.parametrize("format", JSON_FORMATS)
def test_each_json_example_of_a_spec_page_is_read_by_its_reader(
    format: str, tmp_path: Path
) -> None:
    """Each `json` example of a spec page is at the latest version and reads.

    Another repository copies a spec page's example. So each `json` fence names its
    format at the latest version, and the format's reader reads it.
    """
    page = _spec_page(format).read_text()
    examples = re.findall(r"^```json\n(.*?)^```$", page, re.MULTILINE | re.DOTALL)
    assert examples, f"{_spec_page(format).name} shows no json example"

    for index, example in enumerate(examples):
        fields = json.loads(example)
        assert (fields.get("format"), fields.get("format_version")) == (
            format,
            LATEST[format],
        )

        path = tmp_path / f"example_{index}.json"
        path.write_text(example)
        READERS[format][1](path)


def _spec_fields(page: Path) -> dict[str, tuple[str, str]]:
    """Read `name -> (dtype, shape)` from the page's field tables.

    A field table has the header `| field | dtype | shape | meaning |`. A row may list
    several fields, with one dtype and one shape each or one for all of them.
    """
    fields = {}
    in_table = False
    for line in page.read_text().splitlines():
        # A table starts at its header and ends at the first line that is no row.
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells == ["field", "dtype", "shape", "meaning"]:
            in_table = True
            continue
        in_table = in_table and line.startswith("|")
        if not in_table or set(cells[0]) == {"-"}:
            continue

        names = re.findall(r"`([^`]+)`", cells[0])
        dtypes = [dtype.strip().strip("`") for dtype in cells[1].split(",")]
        shapes = [
            shape.replace(" ", "") for shape in re.findall(r"`([^`]+)`", cells[2])
        ]

        # One dtype or shape serves every field of the row.
        for index, name in enumerate(names):
            fields[name] = (
                dtypes[index if len(dtypes) > 1 else 0],
                shapes[index if len(shapes) > 1 else 0],
            )

    return fields


SCHEMAS = [MHR_SCHEMA, SOMA_SCHEMA, SEGMENTATION_SCHEMA, DENSITY_TABLES_SCHEMA]


@pytest.mark.parametrize("schema", SCHEMAS, ids=[schema.format for schema in SCHEMAS])
def test_spec_page_fields_are_the_schema(schema: ModelSchema) -> None:
    """A spec page's field rows are exactly the reader's schema.

    Every field the reader reads has a row with its name, dtype and shape, and no row
    names another field.
    """
    expected = {
        name: (
            spec.dtype,
            "("
            + ",".join(str(axis) for axis in spec.shape)
            + ("," if len(spec.shape) == 1 else "")
            + ")",
        )
        for name, spec in schema.fields.items()
    }

    assert _spec_fields(_spec_page(schema.format)) == expected


def test_fixtures_are_the_listed_files() -> None:
    """The fixtures on disk are the files `SHA256SUMS` lists, hash for hash.

    The fixtures are frozen: `make_fixtures.py` wrote `SHA256SUMS` with them.
    """
    listed = dict(
        reversed(line.split("  "))
        for line in (FIXTURES / "SHA256SUMS").read_text().splitlines()
    )
    on_disk = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in FIXTURES.iterdir()
        if path.suffix in {".npz", ".json"}
    }

    assert on_disk == listed


@pytest.mark.slow
def test_make_fixtures_writes_the_listed_files_again(tmp_path: Path) -> None:
    """A rerun of `make_fixtures.py` writes the bytes `SHA256SUMS` lists.

    A frozen fixture must stay reproducible.
    """
    maker = runpy.run_path(str(FIXTURES / "make_fixtures.py"))
    maker["main"](tmp_path)

    assert (tmp_path / "SHA256SUMS").read_text() == (
        FIXTURES / "SHA256SUMS"
    ).read_text()


def _nodes(package: Path) -> Iterator[tuple[str, ast.AST]]:
    """Yield `(path relative to package, node)` for every node under `package`.

    The nodes are the syntax nodes of every module under `package`.
    """
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package).as_posix()
        for node in ast.walk(ast.parse(path.read_text())):
            yield relative, node


def _format_version_names(package: Path) -> list[str]:
    """List `"<path>, line <n>"` for each stray `"format_version"` constant.

    The list is `FORMAT_VERSION_MODULES`. Any string constant counts, not only a
    comparison: a version check can hide in a dict compared whole, a variable or a
    match.
    """
    return [
        f"{path}, line {node.lineno}"
        for path, node in _nodes(package)
        if path not in FORMAT_VERSION_MODULES
        and isinstance(node, ast.Constant)
        and node.value == "format_version"
    ]


# The modules whose import means a module unpickles: the standard one, its C half, and
# the two extensions.
PICKLE_MODULES = {"pickle", "_pickle", "dill", "cloudpickle"}

# `keyword -> the one constant that keeps a load from unpickling`: NumPy's and torch's
# switch.
SAFE_LOAD_KEYWORDS = {"allow_pickle": False, "weights_only": True}


def _pickle_loads(package: Path) -> list[str]:
    """List `"<path>, line <n>"` for each pickle import and unsafe load switch.

    A pickle import imports a pickle module. An unsafe switch is an `allow_pickle=` or
    `weights_only=` argument that is not the constant that refuses a pickle.
    """
    found = []
    for path, node in _nodes(package):
        # The modules an import statement names.
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
        else:
            modules = []

        if any(module.split(".")[0] in PICKLE_MODULES for module in modules) or (
            isinstance(node, ast.keyword)
            and node.arg in SAFE_LOAD_KEYWORDS
            and not (
                isinstance(node.value, ast.Constant)
                and node.value.value is SAFE_LOAD_KEYWORDS[node.arg]
            )
        ):
            found.append(
                f"{path}, line {node.lineno if not isinstance(node, ast.keyword) else node.value.lineno}"  # noqa: E501
            )

    return found


def _converter_headers() -> dict[str, dict[str, Any]]:
    """Map each converter to the header its dict literal spells.

    The result is `path -> {format, format_version}` for each dict literal under
    `tools/convert` that holds both header keys. A value is a literal or
    `np.asarray(<literal>, ...)`, and anything else fails `ast.literal_eval`.
    """
    found = {}
    for path in sorted(CONVERTERS.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Dict):
                continue

            fields = {
                key.value: ast.literal_eval(
                    value.args[0] if isinstance(value, ast.Call) else value
                )
                for key, value in zip(node.keys, node.values)
                if isinstance(key, ast.Constant)
                and key.value in ("format", "format_version")
            }
            if len(fields) == 2:
                found[str(path.relative_to(REPO))] = fields

    return found


def test_each_converter_writes_the_header_of_its_format() -> None:
    """Each converter's spelled-out header equals `header(format)`.

    The converters run without BetterHuman installed, so each spells the header out.
    """
    found = _converter_headers()
    assert {fields["format"] for fields in found.values()} == {MHR, SOMA}, found

    for path, fields in found.items():
        assert fields == header(fields["format"]), (
            f"{path} writes {fields}; header() gives {header(fields['format'])}"
        )


def test_format_version_is_named_only_in_io_formats_and_schema() -> None:
    """No module but `io/formats.py` and `io/schema.py` names `format_version`."""
    offences = _format_version_names(PACKAGE)
    assert not offences, (
        "read and write format_version through better_human.io.formats (upgrade, "
        "check_format, header):\n  " + "\n  ".join(offences)
    )


def test_a_planted_format_version_is_found(tmp_path: Path) -> None:
    """A planted comparison, metadata equality and match are each found.

    The metadata equality is the one the MHR loader (`families.mhr`) once had. The two
    allowed modules pass.
    """
    planted = {
        "io/formats.py": "ok = data['format_version'] < 2\n",
        "io/schema.py": "FIELDS = {'format_version': ()}\n",
        "compare.py": (
            "found = int(data.get('format_version', 0))\nif found > 2:\n"
            "    raise ValueError\n"
        ),
        "metadata.py": (
            "METADATA = {'format_version': 1, 'up_axis': '+y'}\n"
            "if header != METADATA:\n    raise ValueError\n"
        ),
        "match.py": "match data['format_version']:\n    case 1:\n        pass\n",
    }
    for name, text in planted.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)

    assert _format_version_names(tmp_path) == [
        "compare.py, line 1",
        "match.py, line 1",
        "metadata.py, line 1",
    ]


def test_no_module_loads_a_pickle() -> None:
    """No shipped file executes pickle, beyond the listed exceptions.

    `ALLOW_PICKLE_EXCEPTIONS` names the modules that still do.
    """
    found = _pickle_loads(PACKAGE)
    offences = [
        hit for hit in found if hit.split(",")[0] not in ALLOW_PICKLE_EXCEPTIONS
    ]
    stale = sorted(
        ALLOW_PICKLE_EXCEPTIONS.keys() - {hit.split(",")[0] for hit in found}
    )

    assert not offences, (
        "load without pickle: no pickle module, allow_pickle=False, "
        "weights_only=True:\n  " + "\n  ".join(offences)
    )
    assert not stale, (
        "these modules no longer load a pickle; remove them from "
        f"ALLOW_PICKLE_EXCEPTIONS: {stale}"
    )


def test_a_planted_pickle_load_is_found(tmp_path: Path) -> None:
    """Each planted pickle import and unsafe switch is found, safe ones not."""
    (tmp_path / "reader.py").write_text(
        "np.load(path, allow_pickle=True)\nnp.load(path, allow_pickle=False)\n"
        "np.load(path)\nnp.load(path, allow_pickle=ok)\n"
    )
    (tmp_path / "unpickle.py").write_text(
        "import pickle\nfrom dill import load\nimport cloudpickle as cp\n"
        "import pickletools\n"
        "torch.load(path, weights_only=False)\ntorch.load(path, weights_only=True)\n"
    )

    assert _pickle_loads(tmp_path) == [
        "reader.py, line 1",
        "reader.py, line 4",
        "unpickle.py, line 1",
        "unpickle.py, line 2",
        "unpickle.py, line 3",
        "unpickle.py, line 5",
    ]
