# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "scipy>=1.11"]
# ///
"""Convert a legacy Chumpy-backed SMPL pickle into the NPZ file the SMPL loader reads.

Self-contained (run it with
``uv run tools/convert/smpl/convert_chumpy.py IN.pkl OUT.npz --model smpl``): it stubs
Chumpy and the NumPy and ``inspect`` names old pickles need, which the library never
does. The loader, ``better_human.families.smpl``, validates the written file.
"""

from __future__ import annotations

import argparse
import inspect
import pickle
import sys
import types
from collections import namedtuple
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

# The fields the SMPL loader reads, in file order.
SMPL_FIELDS = (
    "v_template",
    "shapedirs",
    "posedirs",
    "J_regressor",
    "weights",
    "kintree_table",
    "f",
)
FIELD_ALIASES: Mapping[str, tuple[str, ...]] = {
    "f": ("f", "faces"),
    "weights": ("weights", "lbs_weights"),
}


def ensure_chumpy_pickle_compatibility() -> None:
    """Install the minimal compatibility surface needed by legacy pickles."""
    # inspect.getargspec, which Python 3.11 removed.
    if not hasattr(inspect, "getargspec"):
        arg_spec = namedtuple("ArgSpec", "args varargs keywords defaults")

        def getargspec(function: Any) -> tuple[Any, ...]:
            """Return the old `ArgSpec` of `function`."""
            spec = inspect.getfullargspec(function)
            return arg_spec(spec.args, spec.varargs, spec.varkw, spec.defaults)

        inspect.getargspec = getargspec  # type: ignore[attr-defined]

    # The NumPy aliases of builtin types that old pickles name and NumPy removed.
    removed_numpy_aliases: Mapping[str, type[Any]] = {
        "bool": bool,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "str": str,
        "unicode": str,
    }
    for name, value in removed_numpy_aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)

    # The real Chumpy when it is installed, else the stub.
    try:
        import chumpy  # noqa: F401, PLC0415
    except ModuleNotFoundError:
        _install_chumpy_stub()


def _install_chumpy_stub() -> None:
    """Register a minimal `chumpy` that unpickles `Ch` and `Select` arrays."""

    class Ch:
        """Stand-in for Chumpy's `Ch`: its pickled state, read as its `x` array."""

        def __setstate__(self, state: dict[str, Any]) -> None:
            self.__dict__.update(state)

        @property
        def r(self) -> np.ndarray:
            return np.asarray(self)

        @property
        def shape(self) -> tuple[int, ...]:
            return self.r.shape

        def __array__(
            self, dtype: np.dtype[Any] | type[Any] | None = None
        ) -> np.ndarray:
            if not hasattr(self, "x"):
                raise TypeError("Unsupported Chumpy object without stored 'x' data.")
            array = np.asarray(self.x)
            return array.astype(dtype, copy=False) if dtype is not None else array

    class Select(Ch):
        """Stand-in for Chumpy's `Select`: the entries `idxs` of the flattened `a`."""

        def __array__(
            self, dtype: np.dtype[Any] | type[Any] | None = None
        ) -> np.ndarray:
            source = np.asarray(self.a).reshape(-1)
            selected = source[np.asarray(self.idxs, dtype=np.int64)]

            preferred_shape = getattr(self, "preferred_shape", None)
            if preferred_shape is not None:
                selected = selected.reshape(preferred_shape)
            return selected.astype(dtype, copy=False) if dtype is not None else selected

    # The modules and class names that the pickles refer to.
    Ch.__module__ = "chumpy.ch"
    Select.__module__ = "chumpy.reordering"

    chumpy_module = types.ModuleType("chumpy")
    ch_module = types.ModuleType("chumpy.ch")
    reordering_module = types.ModuleType("chumpy.reordering")
    ch_module.Ch = Ch
    reordering_module.Select = Select
    chumpy_module.Ch = Ch
    chumpy_module.ch = ch_module
    chumpy_module.reordering = reordering_module

    sys.modules.setdefault("chumpy", chumpy_module)
    sys.modules.setdefault("chumpy.ch", ch_module)
    sys.modules.setdefault("chumpy.reordering", reordering_module)


def load_chumpy_pickle(path: str | Path) -> dict[str, Any]:
    """Load a legacy model pickle using the Chumpy compatibility stub.

    Args:
        path: The pickle to read.

    Returns:
        The pickled dictionary.

    Raises:
        FileNotFoundError: `path` is not a file.
        TypeError: The pickle holds something other than a dictionary.
    """
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Input model file not found: {model_path}.")

    ensure_chumpy_pickle_compatibility()
    with model_path.open("rb") as handle:
        loaded = pickle.load(handle, encoding="latin1")
    if not isinstance(loaded, dict):
        raise TypeError(
            f"Expected {model_path} to contain a dictionary, "
            f"got {type(loaded).__name__}."
        )
    return loaded


def convert_model(
    input_path: str | Path,
    output_path: str | Path,
    *,
    model: str,
    force: bool = False,
) -> Path:
    """Convert one legacy model pickle and return the written NPZ path.

    Args:
        input_path: The Chumpy-backed pickle.
        output_path: The `.npz` file to write.
        model: The family, "smpl".
        force: Replace an existing `output_path`.

    Returns:
        `output_path` as a `Path`.

    Raises:
        FileExistsError: `output_path` exists and `force` is false.
        FileNotFoundError: `input_path` is not a file.
        TypeError: The pickle holds something other than a dictionary.
        KeyError: The pickle lacks a field the SMPL loader reads.
    """
    source = Path(input_path)
    destination = Path(output_path)
    if destination.exists() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing file: {destination}. "
            "Pass --force to replace it."
        )

    raw = load_chumpy_pickle(source)
    payload = _conversion_payload(raw, source)
    with destination.open("wb") as handle:
        np.savez(handle, **payload)
    return destination


def _conversion_payload(raw: Mapping[str, Any], source: Path) -> dict[str, np.ndarray]:
    """Gather the fields that the SMPL loader reads.

    A sparse `J_regressor` becomes dense.
    """
    payload: dict[str, np.ndarray] = {}
    for field_name in SMPL_FIELDS:
        value = _required_value(raw, field_name, source)
        if field_name == "J_regressor" and sparse.issparse(value):
            value = value.todense()
        payload[field_name] = np.asarray(value)
    return payload


def _required_value(raw: Mapping[str, Any], field_name: str, source: Path) -> Any:
    """Return a field of the pickle under its name or one of its aliases."""
    for candidate in FIELD_ALIASES.get(field_name, (field_name,)):
        if candidate in raw:
            return raw[candidate]
    raise KeyError(
        f"{source}: missing required field {field_name!r}; "
        "cannot create an SMPL NPZ file."
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Original Chumpy-backed .pkl model")
    parser.add_argument("output", type=Path, help="Destination .npz file")
    parser.add_argument("--model", required=True, choices=("smpl",))
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing output file"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line converter.

    Args:
        argv: The arguments after the program name; None reads `sys.argv`.

    Returns:
        The exit status, 0.
    """
    arguments = _parser().parse_args(argv)
    convert_model(
        arguments.input, arguments.output, model=arguments.model, force=arguments.force
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
