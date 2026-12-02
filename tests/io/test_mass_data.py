"""The shipped mass data readers check the archive's semantics.

They check more than the shapes and dtypes of the fields.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from better_human.io import FormatError, mass_data


@pytest.mark.parametrize(
    ("corruption", "match"),
    [
        ("reversed_offsets", "part_offsets must run from 0 to the face count"),
        ("short_offsets", "part_offsets must run from 0 to the face count"),
        ("negative_face", "a face index is negative"),
    ],
)
def test_a_segmentation_with_broken_semantics_is_a_format_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: str, match: str
) -> None:
    with np.load(mass_data._ASSETS / "smpl_segmentation.npz") as archive:
        fields = {name: archive[name] for name in archive.files}

    # Break one rule in a copy of the shipped archive, and read the copy instead.
    if corruption == "reversed_offsets":
        fields["part_offsets"] = fields["part_offsets"][::-1].copy()
    elif corruption == "short_offsets":
        fields["part_offsets"] = fields["part_offsets"][:-1].copy()
    else:
        fields["faces"] = fields["faces"].copy()
        fields["faces"][7, 1] = -1
    np.savez(tmp_path / "smpl_segmentation.npz", **fields)
    monkeypatch.setattr(mass_data, "_ASSETS", tmp_path)

    with pytest.raises(
        FormatError, match=rf"smpl_segmentation\.npz: {match}.*Reconvert"
    ):
        mass_data.shipped_segmentation("smpl")


@pytest.mark.parametrize(
    ("family", "vertex_count", "part_count"), [("smpl", 6890, 24), ("smplx", 10475, 55)]
)
def test_the_shipped_segmentations_pass_their_checks(
    family: str, vertex_count: int, part_count: int
) -> None:
    num_vertices, parts = mass_data.shipped_segmentation(family)
    assert num_vertices == vertex_count and sorted(parts) == list(range(part_count))
