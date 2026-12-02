"""Tests of closed part meshes and shape-dependent part inertias.

The code under test is `better_human.mass`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest
import torch
from better_robot.lie import se3, so3
from better_robot.spatial import inertia_of_mesh

import better_human as bh
from better_robot.exceptions import ArgumentError, ShapeError

from better_human.io import weight_path
from better_human.io.mass_data import shipped_density_tables, shipped_segmentation
from better_human.mass import PartTopology, part_inertias, segment_vertices
from tests.support.marks import FLOAT32_GRADCHECK
from tests.support.random_archives import SMPLX_FRAMES, random_weight_spec

CONSERVATION_RTOL = 2e-2
AUTHORED_VOLUME_RTOL = 1e-4
COM_ATOL = 3e-3
GRADCHECK_BETAS = 10


def _parts(identity: bh.Identity) -> torch.Tensor:
    """Return the part inertias in part order, from the baked model's bodies.

    Returns:
        (..., P, 10) inertia of each part.
    """
    return identity.model.body_inertias[..., identity.human.part_body_ids, :]


@pytest.fixture(scope="module")
def mass_body() -> bh.HumanModel:
    """Neutral SMPL at a uniform density of 1000 kg/m³.

    The volume checks below divide by this density.
    """
    spec = bh.families.smpl(weight_path("smpl", "SMPL_NEUTRAL.npz"))
    return bh.HumanModel.from_spec(spec, density=1000.0)


def _box_mesh() -> tuple[torch.Tensor, torch.Tensor]:
    """Return a cube of side 2 about the origin, as 12 outward-wound triangles."""
    vertices = torch.tensor(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )

    faces = torch.tensor(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=torch.long,
    )
    return vertices, faces


def _assert_closed_edges(faces: torch.Tensor) -> None:
    """Assert that exactly two faces share each undirected edge."""
    directed = torch.cat(
        (faces[:, (0, 1)], faces[:, (1, 2)], faces[:, (2, 0)]),
        dim=0,
    )
    edges = directed.sort(dim=-1).values
    _, counts = torch.unique(edges, dim=0, return_counts=True)
    torch.testing.assert_close(counts, torch.full_like(counts, 2))


def test_segment_vertices_selects_strongest_padded_influence() -> None:
    weights = torch.tensor([[0.2, 0.8, 0.0], [0.6, 0.1, 0.3]], dtype=torch.float32)
    indices = torch.tensor([[0, 3, 0], [2, 1, 4]], dtype=torch.long)
    torch.testing.assert_close(segment_vertices(weights, indices), torch.tensor([3, 2]))


def test_part_meshes_caps_mixed_face_partition_as_closed_surfaces() -> None:
    vertices, faces = _box_mesh()
    part_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    largest_id = part_ids.max().item()
    num_parts = int(largest_id) + 1
    topology = PartTopology.from_part_ids(faces, part_ids, num_parts=num_parts)
    meshes = topology.meshes(vertices)

    # Each part closes, and the part masses sum to the box's.
    masses = []
    for part_vertices, part_faces in meshes:
        _assert_closed_edges(part_faces)
        masses.append(inertia_of_mesh(part_vertices, part_faces)[0])

    torch.testing.assert_close(
        torch.stack(masses).sum(), inertia_of_mesh(vertices, faces)[0]
    )


def test_authored_caps_accept_rotated_se3_part_frames() -> None:
    vertices = torch.tensor(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        dtype=torch.float32,
    )
    faces = torch.tensor(((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)), dtype=torch.long)

    # One part, capped at joint 0, in a rotated frame.
    topology = PartTopology(
        vertex_ids=(torch.arange(3),),
        cap_joint_ids=(torch.tensor([0]),),
        cap_centroid_ids=((),),
        faces=(faces,),
    )
    translation = torch.tensor((0.0, 0.0, 1.0))
    rotation = so3.from_euler(torch.tensor((0.2, -0.3, 0.4)))
    pose = torch.cat((translation, rotation)).unsqueeze(0)

    actual = part_inertias(
        vertices, pose, topology=topology, density=torch.tensor(1000.0)
    )[0]

    # The oracle: the mesh with its cap vertex at the frame's origin, moved into the
    # part frame.
    capped = torch.cat((vertices, pose[:, :3]), dim=0)
    local = se3.act(se3.inverse(pose)[..., None, :], capped).squeeze(0)
    expected = inertia_of_mesh(local, faces, density=1000.0)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    "family", ["smpl", "smplh"], ids=["joint-caps", "centroid-caps"]
)
def test_all_parts_at_once_match_each_part_integrated_alone(family: str) -> None:
    """All parts integrated at once match each part integrated alone.

    `part_inertias` integrates every part in one pass. The oracle is the plain path:
    `inertia_of_mesh` on each part's closed mesh (`PartTopology.meshes`) in that part's
    frame, in float64. Random SMPL closes its authored parts with joint caps, random
    SMPL-H its parts from part ids with centroid caps. The part frames are random
    rotations, the densities differ per part, and two shapes share one set of frames by
    broadcasting.
    """
    human = bh.HumanModel.from_spec(
        random_weight_spec(family, dtype=torch.float64), density=1000.0
    )
    topology = human.part_topology

    generator = torch.Generator().manual_seed(0)
    betas = 0.5 * torch.randn(
        2, human.spec.identity_groups["betas"], generator=generator, dtype=torch.float64
    )
    identity = human.bake(betas=betas)
    vertices = identity.rest_vertices  # (2, V, 3)

    # Random part rotations about the rest joints, and a density per part.
    rotations = so3.exp(
        0.5
        * torch.randn(topology.num_parts, 3, generator=generator, dtype=torch.float64)
    )
    part_poses = torch.cat(
        (identity.rest_joint_translations[0, human.spec.parts.joints, :], rotations),
        dim=-1,
    )
    density = torch.linspace(900.0, 1100.0, topology.num_parts, dtype=torch.float64)

    # Full frames, then positions alone with world-aligned frames.
    for poses in (part_poses, part_poses[:, :3]):
        expected = torch.stack(
            [
                inertia_of_mesh(
                    part_vertices - poses[part, :3]
                    if poses.shape[-1] == 3
                    else se3.act(se3.inverse(poses[part]), part_vertices),
                    faces,
                    density=density[part],
                )
                for part, (part_vertices, faces) in enumerate(
                    topology.meshes(vertices, poses[:, :3].expand(2, -1, 3))
                )
            ],
            dim=-2,
        )

        actual = part_inertias(vertices, poses, topology=topology, density=density)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-14)


def test_a_part_without_faces_raises_a_shape_error() -> None:
    """A part without faces, or a topology without any, raises a ShapeError.

    Unchecked, a part without faces integrated to NaN, and a topology without any face
    raised a builtin `ZeroDivisionError`.
    """
    human = bh.HumanModel.from_spec(
        random_weight_spec("smpl", dtype=torch.float64), density=1000.0
    )
    identity = human.bake()
    topology = human.part_topology
    joints = identity.rest_joint_translations[human.spec.parts.joints, :]
    no_faces = topology.faces[0][:0]

    for faces, empty in (
        ((no_faces, *topology.faces[1:]), r"\[0\] "),
        ((no_faces,) * 24, r"\[0, 1, 2, "),
    ):
        with pytest.raises(ShapeError, match=rf"part_inertias: part\(s\) {empty}"):
            part_inertias(
                identity.rest_vertices,
                joints,
                topology=replace(topology, faces=faces),
                density=torch.tensor(1000.0, dtype=torch.float64),
            )


def test_a_bake_without_mass_is_the_bake_of_a_body_without_density_and_with_mass_adds_it() -> (  # noqa: E501
    None
):
    """One body bakes with and without the part inertias.

    `bake(mass=False)` equals, tensor for tensor, the bake of the same spec loaded with
    `density=None`, which never integrates them. Its `with_mass()` equals the default
    bake, bit for bit. Random SMPL-X with contact frames, two shapes, float64.
    """
    spec = random_weight_spec("smplx", num_betas=10, dtype=torch.float64)
    body, without_density = (
        bh.HumanModel.from_spec(spec, density=density, contact_frames=SMPLX_FRAMES)
        for density in ("Dempster", None)
    )

    generator = torch.Generator().manual_seed(0)
    betas = torch.randn(2, 10, generator=generator, dtype=torch.float64)
    massless = body.bake(betas=betas, mass=False)
    default = body.bake(betas=betas)

    for identity, expected in (
        (massless, without_density.bake(betas=betas)),
        (massless.with_mass(), default),
    ):
        assert identity.has_mass is expected.has_mass
        for name in (
            "rest_vertices",
            "rest_joint_translations",
            "inverse_bind_affines",
            "root_offset",
        ):
            assert torch.equal(getattr(identity, name), getattr(expected, name)), name

        for name in ("joint_placements", "frame_placements", "body_inertias"):
            assert torch.equal(
                getattr(identity.model, name), getattr(expected.model, name)
            ), name

    assert not massless.has_mass and default.has_mass and default.with_mass() is default
    assert not torch.equal(massless.model.body_inertias, default.model.body_inertias)


def test_with_mass_of_a_body_without_density_and_a_mass_that_is_not_a_bool_raise() -> (
    None
):
    body = bh.HumanModel.from_spec(random_weight_spec("smpl"), density=None)
    with pytest.raises(
        ArgumentError,
        match=r"with_mass needs a density.*density=None.*Load it with a density",
    ):
        body.bake(mass=True).with_mass()

    with pytest.raises(
        ArgumentError, match=r"mass must be bool \(True or False\), got 1"
    ):
        body.bake(mass=1)


@pytest.mark.licensed
def test_uniform_density_opt_out_and_per_part_density(mass_body: bh.HumanModel) -> None:
    assert mass_body.part_topology is not None
    assert mass_body.part_topology.num_parts == len(mass_body.spec.joint_names)
    torch.testing.assert_close(
        mass_body.density, torch.full_like(mass_body.density, 1000.0)
    )

    spec = bh.families.smpl(weight_path("smpl", "SMPL_NEUTRAL.npz"))
    opt_out = bh.HumanModel.from_spec(spec, density=None)
    assert opt_out.part_topology is None

    # Per-part densities scale each part's mass by its density ratio.
    densities = torch.linspace(900.0, 1100.0, len(mass_body.spec.joint_names))
    varied = part_inertias(
        mass_body.bake().rest_vertices,
        mass_body.bake().rest_joint_translations,
        topology=mass_body.part_topology,
        density=densities,
    )
    expected_ratio = densities / mass_body.density

    torch.testing.assert_close(
        varied[:, 0] / _parts(mass_body.bake())[:, 0],
        expected_ratio,
        rtol=2e-5,
        atol=2e-5,
    )

    with pytest.raises(
        ShapeError, match=r"density must be a \(\) or \(24,\) tensor; got \(23,\)"
    ):
        bh.HumanModel.from_spec(
            bh.families.smpl(weight_path("smpl", "SMPL_NEUTRAL.npz")),
            density=torch.ones(23),
        )


@pytest.mark.licensed
def test_a_bad_density_or_degenerate_part_raises_at_build() -> None:
    """The build refuses a bad density or a degenerate part.

    Bakes integrate the parts unchecked (no host sync). The build checks the density and
    the part meshes once.
    """
    spec = bh.families.smpl(weight_path("smpl", "SMPL_NEUTRAL.npz"))

    for density in (-1.0, float("nan")):
        with pytest.raises(
            ArgumentError, match="density must contain only finite positive values"
        ):
            bh.HumanModel.from_spec(spec, density=density)

    # A flat body encloses no volume.
    flat = spec.template_vertices.clone()
    flat[..., 2] = 0.0
    with pytest.raises(ArgumentError, match="degenerate enclosed volume"):
        bh.HumanModel.from_spec(replace(spec, template_vertices=flat), density=1000.0)


@pytest.mark.licensed
@pytest.mark.parametrize(
    ("use_hands", "use_face", "expected_parts"),
    [(True, True, 55), (False, True, 25), (True, False, 52), (False, False, 22)],
)
def test_smplx_full_and_partial_spawns_receive_mass(
    use_hands: bool, use_face: bool, expected_parts: int
) -> None:
    """Every part of every SMPL-X spawn gets a positive mass by default.

    The default density is "Dempster".
    """
    spec = bh.families.smplx(
        weight_path("smplx", "SMPLX_NEUTRAL.npz"), hands=use_hands, face=use_face
    )
    body = bh.HumanModel.from_spec(spec)

    parts = _parts(body.bake())
    assert parts.shape == (expected_parts, 10)
    assert torch.isfinite(parts).all()
    assert parts[:, 0].min() > 0


@pytest.mark.licensed
def test_neutral_mass_conservation_and_com_plausibility(
    mass_body: bh.HumanModel,
) -> None:
    # The parts' mass matches the whole mesh's at the same density.
    packed = _parts(mass_body.bake())
    part_mass = packed[:, 0].sum()
    whole = inertia_of_mesh(
        mass_body.bake().rest_vertices,
        mass_body.spec.faces,
        density=1000.0,
    )
    relative_error = (part_mass - whole[0]).abs() / whole[0]
    assert relative_error <= CONSERVATION_RTOL
    assert 70.0 <= part_mass <= 90.0

    # The parts' aggregate centre of mass matches the mesh's, inside its bounding box
    # and near the origin.
    global_part_com = packed[:, 1:4] + mass_body.bake().rest_joint_translations
    aggregate_com = (packed[:, 0, None] * global_part_com).sum(dim=0) / part_mass
    torch.testing.assert_close(aggregate_com, whole[1:4], rtol=0, atol=COM_ATOL)

    lower = mass_body.bake().rest_vertices.amin(dim=-2)
    upper = mass_body.bake().rest_vertices.amax(dim=-2)
    assert bool(((aggregate_com >= lower) & (aggregate_com <= upper)).all())
    assert aggregate_com.norm() < 0.1


@pytest.mark.licensed
def test_argmax_segmentation_cross_check_against_canonical_membership(
    mass_body: bh.HumanModel,
) -> None:
    """Argmax parts checked against the vertices of the authored closed parts."""
    num_vertices, closed_faces = shipped_segmentation("smpl")
    memberships = {
        part: {
            vertex for vertex in torch.unique(faces).tolist() if vertex < num_vertices
        }
        for part, faces in closed_faces.items()
    }

    mismatches = sum(
        vertex not in memberships[part]
        for vertex, part in enumerate(mass_body.spec.parts.ids.cpu().tolist())
    )
    overlap_counts = Counter(
        vertex for vertices in memberships.values() for vertex in vertices
    )
    assert mismatches == 113

    # 580 vertices lie in more than one part, 582 with the two shoulder fin faces.
    assert sum(count > 1 for count in overlap_counts.values()) == 580


@pytest.mark.licensed
def test_authored_segmentation_volume_matches_whole_mesh(
    mass_body: bh.HumanModel,
) -> None:
    packed = _parts(mass_body.bake())
    part_volume = (packed[:, 0] / mass_body.density).sum()
    whole = inertia_of_mesh(
        mass_body.bake().rest_vertices, mass_body.spec.faces, density=1000.0
    )
    whole_volume = whole[0] / 1000.0

    relative_error = (part_volume - whole_volume).abs() / whole_volume
    assert relative_error < AUTHORED_VOLUME_RTOL, (
        f"authored volume gap {relative_error * 1e6:.1f} ppm"
    )

    total_mass = packed[:, 0].sum()
    assert 74.0 <= total_mass <= 75.5


@pytest.mark.licensed
def test_authored_segmentation_is_batched_and_finite(mass_body: bh.HumanModel) -> None:
    betas = torch.stack(
        (torch.zeros(GRADCHECK_BETAS), torch.linspace(-0.4, 0.4, GRADCHECK_BETAS))
    )
    inertias = _parts(mass_body.bake(betas=betas))

    assert inertias.shape == (2, len(mass_body.spec.joint_names), 10)
    assert torch.isfinite(inertias).all()
    assert inertias[..., 0].min() > 0


@pytest.mark.licensed
def test_named_density_table_feeds_per_part_density(mass_body: bh.HumanModel) -> None:
    spec = bh.families.smpl(weight_path("smpl", "SMPL_NEUTRAL.npz"))
    body = bh.HumanModel.from_spec(spec, density="Chandler")

    chandler = body.density
    assert chandler.shape == (len(mass_body.spec.joint_names),)
    torch.testing.assert_close(chandler[0], chandler.new_tensor(853.0))
    torch.testing.assert_close(chandler[16], chandler.new_tensor(1005.0))

    # The part volumes match those of the uniform body.
    part_volumes = _parts(body.bake())[:, 0] / chandler
    reference_volumes = _parts(mass_body.bake())[:, 0] / mass_body.density
    torch.testing.assert_close(part_volumes, reference_volumes, rtol=2e-5, atol=2e-5)


@pytest.mark.licensed
def test_named_density_table_maps_smplx_parts_by_name() -> None:
    table = shipped_density_tables()["Dempster"]
    smpl = bh.families.smpl(weight_path("smpl", "SMPL_NEUTRAL.npz"))
    smpl_names = list(smpl.joint_names)
    spec = bh.families.smplx(weight_path("smplx", "SMPLX_NEUTRAL.npz"), face=False)
    uniform = bh.HumanModel.from_spec(spec, density=1000.0)
    body = bh.HumanModel.from_spec(spec)
    names = list(body.spec.joint_names)
    density = body.density

    assert density.shape == (len(names),)
    for index, name in enumerate(names):
        # SMPL's own joints keep their entry; a finger takes its hand's entry.
        category = name if name in smpl_names else f"{name.split('_')[0]}_hand"
        assert float(density[index]) == pytest.approx(table[category])

    # The part volumes are the same, so every packed inertia row scales with its own
    # density, at the neutral shape and after shaping.
    betas = torch.linspace(-0.4, 0.4, 16)
    for dempster, plain in (
        (_parts(body.bake()), _parts(uniform.bake())),
        (_parts(body.bake(betas=betas)), _parts(uniform.bake(betas=betas))),
    ):
        torch.testing.assert_close(
            dempster / density[:, None], plain / uniform.density, rtol=2e-5, atol=2e-5
        )


@FLOAT32_GRADCHECK
@pytest.mark.licensed
def test_float32_gradcheck_betas_to_total_mass(mass_body: bh.HumanModel) -> None:
    generator = torch.Generator().manual_seed(0)
    betas = (
        torch.randn(GRADCHECK_BETAS, dtype=torch.float32, generator=generator) * 0.03
    ).requires_grad_()

    def total_mass(value: torch.Tensor) -> torch.Tensor:
        parts = _parts(mass_body.bake(betas=value))
        return parts[:, 0].sum()

    assert torch.autograd.gradcheck(
        total_mass,
        (betas,),
        eps=1e-3,
        atol=4e-2,
        rtol=5e-2,
        fast_mode=True,
    )
