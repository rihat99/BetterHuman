"""Tests of part topologies, checked when they are built.

The closed parts come from authored faces or from a vertex labelling.
"""

from __future__ import annotations

import math

import pytest
import torch
from better_robot.exceptions import ArgumentError
from better_robot.spatial import inertia_of_mesh

from better_human.mass import PartTopology


def _uv_sphere(rings: int = 8, segments: int = 12) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a closed, outward-wound UV sphere.

    Returns:
        (V, 3) float64 vertices and (F, 3) long faces.
    """
    # The north pole, the rings from north to south, and the south pole.
    points = [(0.0, 0.0, 1.0)]
    for ring in range(1, rings):
        polar = math.pi * ring / rings
        for segment in range(segments):
            azimuth = 2 * math.pi * segment / segments
            points.append(
                (
                    math.sin(polar) * math.cos(azimuth),
                    math.sin(polar) * math.sin(azimuth),
                    math.cos(polar),
                )
            )

    points.append((0.0, 0.0, -1.0))
    south = len(points) - 1

    def ring_vertex(ring: int, segment: int) -> int:
        return 1 + (ring - 1) * segments + segment % segments

    # A fan at each pole, and two triangles for each quad between two rings.
    faces = [(0, ring_vertex(1, s), ring_vertex(1, s + 1)) for s in range(segments)]
    for ring in range(1, rings - 1):
        for s in range(segments):
            a = ring_vertex(ring, s)
            b = ring_vertex(ring, s + 1)
            c = ring_vertex(ring + 1, s)
            d = ring_vertex(ring + 1, s + 1)
            faces += [(a, c, d), (a, d, b)]
    faces += [
        (south, ring_vertex(rings - 1, s + 1), ring_vertex(rings - 1, s))
        for s in range(segments)
    ]
    return torch.tensor(points, dtype=torch.float64), torch.tensor(faces)


def _volume(vertices: torch.Tensor, faces: torch.Tensor) -> float:
    """Return the volume of a closed mesh, its mass at unit density."""
    return float(inertia_of_mesh(vertices, faces, density=1.0)[0])


@pytest.mark.parametrize(
    "island", [None, 40], ids=["cap-and-halves", "chord-on-own-edge"]
)
def test_parts_meeting_at_junctions_close_with_shared_caps(island: int | None) -> None:
    vertices, faces = _uv_sphere()

    # A top cap bordering two halves: each loop meets two neighbours, and three parts
    # meet at two junctions.
    part_ids = torch.where(
        vertices[:, 2] > 0.4, 0, torch.where(vertices[:, 0] >= 0, 1, 2)
    )
    if island is not None:
        # Vertex 40 to the cap gives the cap a lone face. Part 1's cap chord 40-28 then
        # lies on its own mesh edge 40-28, which the closed part uses four times (as on
        # MHR's and SOMA's coarse meshes).
        part_ids[island] = 0

    # The closed parts have positive volumes that sum to the sphere's.
    topology = PartTopology.from_part_ids(faces, part_ids, num_parts=3)
    parts = [
        _volume(part_vertices, part_faces)
        for part_vertices, part_faces in topology.meshes(vertices)
    ]
    assert min(parts) > 0
    assert sum(parts) == pytest.approx(_volume(vertices, faces), rel=1e-12)


@pytest.mark.parametrize(
    ("faces", "match"),
    [
        ([[0, 1, 2], [0, 1, 3]], "not a consistently wound manifold surface"),
        ([[0, 0, 1], [0, 1, 2]], "not a consistently wound manifold surface"),
    ],
    ids=["edge twice in one direction", "degenerate face"],
)
def test_a_part_that_cannot_be_closed_is_an_argument_error(
    faces: list[list[int]], match: str
) -> None:
    with pytest.raises(ArgumentError, match=rf"part 0's faces are {match}"):
        PartTopology.from_part_ids(
            torch.tensor(faces), torch.zeros(4, dtype=torch.long), num_parts=1
        )


def test_a_random_mesh_raises_instead_of_walking_forever() -> None:
    generator = torch.Generator().manual_seed(0)
    # Random faces form no consistently wound surface.
    faces = torch.randint(0, 50, (80, 3), generator=generator)
    part_ids = torch.randint(0, 5, (50,), generator=generator)

    with pytest.raises(ArgumentError, match=r"part \d+"):
        PartTopology.from_part_ids(faces, part_ids, num_parts=5)


def test_an_authored_part_indexing_past_the_joints_is_an_argument_error() -> None:
    vertices = torch.eye(4, 3, dtype=torch.float64)
    joints = torch.zeros(1, 3, dtype=torch.float64)
    faces = {
        0: torch.tensor([[0, 1, 2], [0, 2, 4], [0, 4, 1], [1, 4, 2]]),
        1: torch.tensor([[0, 1, 5]]),
    }

    with pytest.raises(ArgumentError, match=r"closed part 1 indexes outside \[0, 5\)"):
        PartTopology.from_closed_faces(
            faces, reference_vertices=vertices, reference_joints=joints
        )


def test_an_authored_part_that_is_open_is_an_argument_error() -> None:
    vertices = torch.eye(4, 3, dtype=torch.float64)
    joints = torch.zeros(1, 3, dtype=torch.float64)
    tetrahedron = torch.tensor([[0, 1, 2], [0, 2, 4], [0, 4, 1], [1, 4, 2]])

    with pytest.raises(
        ArgumentError, match="closed part 1 is not a closed, consistently wound mesh"
    ):
        PartTopology.from_closed_faces(
            {0: tetrahedron, 1: tetrahedron[:3]},
            reference_vertices=vertices,
            reference_joints=joints,
        )


def test_a_face_joins_the_part_two_of_its_vertices_hold_else_its_first_vertex_part() -> (  # noqa: E501
    None
):
    faces = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 4], [0, 2, 4]])
    part_ids = torch.tensor([0, 0, 1, 1, 2])
    assert PartTopology.face_parts(faces, part_ids).tolist() == [0, 1, 1, 0]
