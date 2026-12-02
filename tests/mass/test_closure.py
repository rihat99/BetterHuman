"""Tests that the SMPL family's parts close and sum to the mesh volume.

Every part of the SMPL family closes, and the part volumes sum to the mesh volume.

The sum meets two references. The first is the mesh closed the way its parts are. A
hole takes the parts' faces of mesh vertices that the mesh lacks (SMPL-X's jaw closes
the mouth with 30), and a hole that no such face closes gets a cap about its centroid.
The second closes every hole with a cap about its centroid, independently of the
parts. So a change of the parts' own closing faces moves the sum away from it: a fan
from the farthest jaw vertex over the mouth (jaw 262.1 mL to 256.8 mL) leaves the
first residual at 0 and moves the second to -8.71e-5. Each tolerance bounds the
measured residual, whose cause is:

- SMPL, authored parts: where spine3 meets a collar, three cap triangles per shoulder
  and the dropped shoulder face leave a 2.6 mL sliver in no part. Measured -7.06e-5
  against both references (SMPL and SMPL-H have no closing face).
- SMPL-H, parts from part ids: at the hands two junction polygons, and five runs whose
  neighbour cuts the seam at another vertex (where a third part touches it at one
  vertex), do not cancel: +3.7e-4 and -3.8e-4, net -4.1e-6.
- SMPL-X, authored parts, and SMPL-H without hands: every cap is shared and the mouth
  closes with the jaw's faces in both sums, so the sum is exact up to rounding:
  -1.8e-16 and -1.9e-16. Against the centroid caps SMPL-X differs by the mouth alone.
  The jaw closes it with a fan from one corner, -1.3 mL, -1.73e-5, with or without
  hands and face.
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch
from better_robot.spatial import inertia_of_mesh

import better_human as bh
from better_human.mass import PartTopology

pytestmark = pytest.mark.licensed


def _volume(vertices: torch.Tensor, faces: torch.Tensor) -> float:
    """Return the volume of a closed mesh, its mass at unit density."""
    return float(inertia_of_mesh(vertices, faces, density=1.0)[0])


def _is_closed(faces: torch.Tensor) -> bool:
    """Return whether each directed edge occurs once, and its reverse once too."""
    counts = Counter(
        (a, b) for face in faces.tolist() for a, b in zip(face, face[1:] + face[:1])
    )
    return all(count == 1 and counts[(b, a)] == 1 for (a, b), count in counts.items())


@pytest.mark.parametrize(
    ("family", "options", "tolerance", "centroid_tolerance"),
    [
        ("smpl", {}, 1e-4, 1e-4),
        ("smplh", {}, 1e-5, 1e-5),
        ("smplh", {"hands": False}, 1e-12, 1e-12),
        ("smplx", {}, 1e-12, 3e-5),
        ("smplx", {"face": False}, 1e-12, 3e-5),
        ("smplx", {"hands": False, "face": False}, 1e-12, 3e-5),
    ],
    ids=[
        "smpl",
        "smplh",
        "smplh-no-hands",
        "smplx",
        "smplx-no-face",
        "smplx-no-hands-no-face",
    ],
)
def test_parts_are_closed_and_their_volumes_sum_to_the_mesh(
    family: str, options: dict, tolerance: float, centroid_tolerance: float
) -> None:
    spec = getattr(bh.families, family)(dtype=torch.float64, **options)
    human = bh.HumanModel.from_spec(spec, density=1000.0)
    identity = human.bake()
    topology = human.part_topology
    meshes = topology.meshes(identity.rest_vertices, identity.rest_joint_translations)

    assert [
        part for part, (_, faces) in enumerate(meshes) if not _is_closed(faces)
    ] == []

    # The first reference: the mesh and the parts' faces of mesh vertices that the
    # mesh lacks.
    mesh_faces = {tuple(sorted(face)) for face in spec.faces.tolist()}
    closing = [
        face
        for vertex_ids, faces in zip(topology.vertex_ids, topology.faces, strict=True)
        for face in vertex_ids[
            faces[(faces < vertex_ids.shape[0]).all(dim=-1)]
        ].tolist()
        if tuple(sorted(face)) not in mesh_faces
    ]

    closing_faces = torch.tensor(closing, dtype=spec.faces.dtype).reshape(-1, 3)
    closed = torch.cat((spec.faces, closing_faces))

    # The second reference, the mesh's own faces as one part, closes every hole with a
    # cap about its centroid.
    part_volume = sum(_volume(vertices, faces) for vertices, faces in meshes)
    for reference, bound in ((closed, tolerance), (spec.faces, centroid_tolerance)):
        whole = PartTopology.from_part_ids(
            reference, torch.zeros(spec.num_vertices, dtype=torch.long), num_parts=1
        )
        ((mesh_vertices, mesh_faces),) = whole.meshes(identity.rest_vertices)
        mesh_volume = _volume(mesh_vertices, mesh_faces)
        assert abs(part_volume - mesh_volume) / mesh_volume <= bound


@pytest.mark.parametrize(
    "dropped",
    [["left_hand", "right_hand"], ["left_elbow", "left_wrist", "left_hand"]],
    ids=["hands", "left-forearm"],
)
def test_drop_joints_merges_authored_parts_and_conserves_mass(
    dropped: list[str],
) -> None:
    """Dropping joints keeps the baked total mass and the untouched parts.

    The baked total mass is kept, and each untouched part's closed mesh integrates
    bitwise as before. The baked inertias of untouched parts differ from the full
    model's in the last bits (about 4e-14 relative). The bake skins the rest mesh into
    the neutral pose with the reduced skin weights, whose sums round differently.
    """
    spec = bh.families.smpl(dtype=torch.float64)
    reduced = bh.families.drop_joints(spec, dropped)

    # The total mass, and each part's closed-mesh inertia, of both models.
    totals = []
    parts = []
    for current in (spec, reduced):
        human = bh.HumanModel.from_spec(current, density=1000.0)
        identity = human.bake()
        mass = identity.model.body_inertias[..., 0].sum()
        totals.append(float(mass))

        meshes = human.part_topology.meshes(
            identity.rest_vertices, identity.rest_joint_translations
        )
        names = [current.joint_names[joint] for joint in current.parts.joints]
        parts.append(
            {
                name: inertia_of_mesh(*mesh, density=1000.0)
                for name, mesh in zip(names, meshes, strict=True)
            }
        )

    assert abs(totals[1] - totals[0]) / totals[0] <= 1e-6

    # Only the survivors that took in a dropped part may change.
    full, merged = parts
    ancestors = {
        spec.joint_names[spec.parents[spec.joint_id(name)]] for name in dropped
    } - set(dropped)
    assert {
        name for name in merged if not torch.equal(merged[name], full[name])
    } <= ancestors


def test_drop_joints_keeps_the_volume_and_gives_the_merged_volume_the_survivor_density() -> (  # noqa: E501
    None
):
    """At a non-uniform density the merged part keeps its survivor's density.

    The total volume is kept. The total mass changes by each dropped part's volume times
    its density difference to the survivor. SMPL's left forearm and hand (Dempster 1130
    and 1160 kg/m³) join the upper arm (1070), -0.085 kg. Measured residuals
    (2026-11-10): volume 0, mass 2.4e-16 relative.
    """
    spec = bh.families.smpl(dtype=torch.float64)
    dropped = ["left_elbow", "left_wrist", "left_hand"]

    # Each part's volume and density, and the total mass, of both models.
    volumes = []
    densities = []
    masses = []
    for current in (spec, bh.families.drop_joints(spec, dropped)):
        human = bh.HumanModel.from_spec(current, density="Dempster")
        identity = human.bake()
        meshes = human.part_topology.meshes(
            identity.rest_vertices, identity.rest_joint_translations
        )
        names = [current.joint_names[joint] for joint in current.parts.joints]

        part_volumes = dict(
            zip(names, (_volume(*mesh) for mesh in meshes), strict=True)
        )
        volumes.append(part_volumes)
        part_densities = dict(zip(names, human.density.tolist(), strict=True))
        densities.append(part_densities)
        mass = identity.model.body_inertias[..., 0].sum()
        masses.append(float(mass))

    full, reduced = volumes
    full_density, reduced_density = densities
    assert abs(sum(reduced.values()) - sum(full.values())) <= 1e-12 * sum(full.values())
    assert reduced_density["left_shoulder"] == full_density["left_shoulder"]

    # The mass changes by each dropped part's volume times its density difference to
    # the survivor.
    change = sum(
        full[name] * (full_density["left_shoulder"] - full_density[name])
        for name in dropped
    )
    assert change < -0.08
    assert abs((masses[1] - masses[0]) - change) <= 1e-12 * masses[0]
