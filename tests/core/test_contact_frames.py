"""Tests of the contact frames baked onto a body.

SMPL-X covers parents, rest placements and the shape rebake. A synthetic FLAME covers
the checks of vertex ids.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from better_robot.exceptions import ArgumentError, UnknownNameError
from better_robot.kinematics import integrate
from better_robot.lie import so3

import better_human as bh
from better_human.core import Parts, vertex_normals
from better_human.io import weight_path
from tests.support.random_archives import SMPLX_FRAMES, random_weight_spec
from tests.support.synthetic import flame_spec

REPO_ROOT = Path(__file__).parents[2]
CONTACTS_PATH = REPO_ROOT / "tests" / "support" / "contacts.json"


@pytest.fixture(scope="module")
def body() -> bh.HumanModel:
    """Neutral SMPL-X with hands, no face, and the authored contact frames."""
    spec = bh.families.smplx(
        weight_path("smplx", "SMPLX_NEUTRAL.npz"), face=False, num_betas=10
    )
    frames = bh.io.read_frame_set(CONTACTS_PATH)
    return bh.HumanModel.from_spec(spec, contact_frames=frames)


def _frame_poses(identity: bh.Identity) -> torch.Tensor:
    """Return the world poses of the contact frames at the neutral pose.

    Returns:
        (..., 12, 7) world pose of each contact frame of the body, at the identity's
        neutral pose.
    """
    frame_ids = torch.tensor(identity.human.contact_frames.frame_ids, dtype=torch.long)
    state = identity.forward(identity.model.q_neutral)
    return state.frame_poses.index_select(-2, frame_ids)


@pytest.mark.licensed
def test_frames_are_appended_in_authored_order(body: bh.HumanModel) -> None:
    text = CONTACTS_PATH.read_text()
    authored = list(json.loads(text))
    contact_frames = body.contact_frames

    assert body.model.nframes == body.model.nbodies + len(authored)
    assert contact_frames.names == tuple(authored)
    assert body.model.frame_names[body.model.nbodies :] == tuple(authored)
    assert contact_frames.frame_ids == tuple(
        range(body.model.nbodies, body.model.nbodies + len(authored))
    )

    # The ids are assigned by formula at build time, and they must match the robot's
    # own table.
    assert contact_frames.frame_ids == tuple(
        body.model.frame_id(name) for name in authored
    )


@pytest.mark.licensed
def test_explicit_joint_name_wins_over_argmax_skinning(body: bh.HumanModel) -> None:
    joint_names = body.spec.joint_names
    parents = dict(zip(body.contact_frames.names, body.contact_frames.parent_joints))
    vertices = dict(zip(body.contact_frames.names, body.contact_frames.vertex_ids))

    # "knee_left" is the one authored override, and it disagrees with argmax.
    assert joint_names[parents["knee_left"]] == "left_knee"
    assert joint_names[int(body.spec.parts.ids[vertices["knee_left"]])] == "left_hip"


@pytest.mark.licensed
@pytest.mark.parametrize(
    "name", ["toe_under_left", "heel_right", "palm_left", "finger_left"]
)
def test_null_joint_falls_back_to_argmax_skinning(
    body: bh.HumanModel, name: str
) -> None:
    parents = dict(zip(body.contact_frames.names, body.contact_frames.parent_joints))
    vertices = dict(zip(body.contact_frames.names, body.contact_frames.vertex_ids))
    assert parents[name] == int(body.spec.parts.ids[vertices[name]])


@pytest.mark.licensed
def test_rest_pose_frames_sit_on_their_vertex_with_the_normal_as_z(
    body: bh.HumanModel,
) -> None:
    identity = body.bake()
    poses = _frame_poses(identity)
    vertices = torch.tensor(body.contact_frames.vertex_ids, dtype=torch.long)

    # Both sides are pelvis-centered: q_neutral puts the free-flyer root at the origin.
    assert torch.allclose(poses[:, :3], identity.rest_vertices[vertices], atol=1e-5)

    normals = vertex_normals(identity.rest_vertices, body.spec.faces)[vertices]
    assert torch.allclose(so3.to_matrix(poses[:, 3:])[..., :, 2], normals, atol=1e-5)


@pytest.mark.licensed
def test_shape_rebake_moves_frames_onto_the_new_vertices(body: bh.HumanModel) -> None:
    generator = torch.Generator().manual_seed(0)
    betas = torch.randn(10, generator=generator) * 0.5
    shaped = body.bake(betas=betas)
    vertices = torch.tensor(body.contact_frames.vertex_ids, dtype=torch.long)
    targets = shaped.rest_vertices[vertices]

    # The shape must actually move these vertices, or the test proves nothing.
    assert (targets - body.bake().rest_vertices[vertices]).abs().max() > 1e-3

    poses = _frame_poses(shaped)
    assert torch.allclose(poses[:, :3], targets, atol=1e-5)
    normals = vertex_normals(shaped.rest_vertices, body.spec.faces)[vertices]
    assert torch.allclose(so3.to_matrix(poses[:, 3:])[..., :, 2], normals, atol=1e-5)


@pytest.mark.licensed
def test_shape_rebake_is_batched(body: bh.HumanModel) -> None:
    generator = torch.Generator().manual_seed(1)
    betas = torch.randn(3, 10, generator=generator) * 0.5
    shaped = body.bake(betas=betas)
    assert shaped.model.frame_placements.shape == (3, body.model.nframes, 7)

    poses = _frame_poses(shaped)
    vertices = torch.tensor(body.contact_frames.vertex_ids, dtype=torch.long)
    assert torch.allclose(poses[..., :3], shaped.rest_vertices[:, vertices], atol=1e-5)


@pytest.mark.licensed
def test_body_without_contact_frames_keeps_only_body_frames() -> None:
    spec = bh.families.smplx(
        weight_path("smplx", "SMPLX_NEUTRAL.npz"), face=False, num_betas=10
    )
    plain = bh.HumanModel.from_spec(spec, density=None)

    assert plain.contact_frames is None
    assert plain.model.nframes == plain.model.nbodies
    assert plain.bake(betas=torch.zeros(10)).model.nframes == plain.model.nbodies


@pytest.mark.licensed
def test_unknown_explicit_joint_name_raises() -> None:
    with pytest.raises(
        UnknownNameError, match=r"unknown parent joint 'not_a_joint' \(52 valid names\)"
    ):
        spec = bh.families.smplx(weight_path("smplx", "SMPLX_NEUTRAL.npz"), face=False)
        bh.HumanModel.from_spec(
            spec,
            density=None,
            contact_frames={"tip": (0, "not_a_joint")},
        )


@pytest.fixture(scope="module")
def flame(tmp_path_factory: pytest.TempPathFactory) -> bh.FamilySpec:
    """Synthetic FLAME of 5023 vertices.

    Its joints are global, neck, jaw, left_eye and right_eye.
    """
    return flame_spec(tmp_path_factory.mktemp("flame"))


@pytest.mark.parametrize(
    "vertex",
    [-1, 5023, True, np.int64(-1)],
    ids=["negative", "past_the_mesh", "bool", "numpy"],
)
def test_a_vertex_outside_the_mesh_is_refused(
    flame: bh.FamilySpec, vertex: int
) -> None:
    # The frame-set reader cannot know the mesh, so the first place that does checks
    # every id.
    with pytest.raises(
        ArgumentError, match=r"'tip': vertex id .* is not an int in \[0, 5023\)"
    ):
        bh.HumanModel.from_spec(
            flame, density=None, contact_frames={"tip": (vertex, None)}
        )


def test_any_integer_vertex_id_takes_its_parent_from_the_name_or_the_skinning(
    flame: bh.FamilySpec,
) -> None:
    frames = {"a": (np.int64(1), None), "b": (np.int32(3), "jaw")}
    human = bh.HumanModel.from_spec(flame, density=None, contact_frames=frames)
    assert human.contact_frames.parent_joints == (
        int(flame.parts.ids[1]),
        flame.joint_id("jaw"),
    )


def test_a_frame_without_a_joint_rides_the_joint_of_its_vertexs_part() -> None:
    """A frame without a joint name rides the joint of its vertex's part.

    That joint is `parts.joints[parts.ids[vertex]]`, in `from_spec` and in
    `contact_frame_poses`. Both used to take the part index for the joint. On an SMPL
    cut into two parts, the head region on the head joint (15), a crown frame then
    rode joint 1, `left_hip`.
    """
    # Part 1 is the head's skinning region, on the head joint. Part 0 is the rest, on
    # the pelvis.
    spec = random_weight_spec("smpl")
    head = spec.joint_id("head")
    ids = (spec.parts.ids == head).long()
    spec = replace(spec, parts=Parts(ids, (0, head), (None, None), {}))

    # The crown frame takes its parent from its vertex's part, so it lands on the head.
    vertex = int(torch.nonzero(ids)[0])
    frames = {"crown": (vertex, None)}
    named = {"crown": (vertex, "head")}
    human = bh.HumanModel.from_spec(spec, density=None, contact_frames=frames)
    assert human.contact_frames.parent_joints == (head,)

    # At a random pose the frame posed without a joint matches the one named "head".
    identity = human.bake()
    generator = torch.Generator().manual_seed(0)
    tangent = 0.3 * torch.randn(identity.model.nv, generator=generator)
    q = integrate(identity.model, identity.model.q_neutral, tangent)
    state = identity.forward(q)
    torch.testing.assert_close(
        state.contact_frame_poses(frames), state.contact_frame_poses(named)
    )


@pytest.mark.licensed
def test_rig_corrective_features_receives_the_baked_identity(
    body: bh.HumanModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig_type = type(body.spec.rig)
    original = rig_type.corrective_features
    seen = []

    def spy(self, spec, model, *, q, identity):  # noqa: ANN001, ANN202
        seen.append(identity)
        return original(self, spec, model, q=q, identity=identity)

    monkeypatch.setattr(rig_type, "corrective_features", spy)
    identity = body.bake()
    state = identity.forward(identity.model.q_neutral)

    assert state.vertices.shape[-2:] == (body.spec.num_vertices, 3)
    assert len(seen) == 1 and seen[0] is identity.values


@pytest.mark.cuda
def test_a_cuda_bake_of_two_people_in_deterministic_mode_places_each_ones_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two people baked on CUDA in deterministic mode match the CPU bake.

    Under `torch.use_deterministic_algorithms(True)` they get the CPU bake's contact
    frames and root offsets. The rest vertices of such a bake have strides
    `(V*3, 2*V*3, 3, 1)`. When the normals summed into a tensor of that layout, torch
    2.13's deterministic CUDA `index_add_` wrote the second person's normals past its
    end (pytorch/pytorch#203889). That person's frames turned (quaternion error 1.46),
    and the stray writes could land in any other tensor.
    """
    cpu, cuda = (
        bh.HumanModel.from_spec(
            random_weight_spec(
                "smplx", num_betas=10, face=False, dtype=torch.float64, device=device
            ),
            contact_frames=SMPLX_FRAMES,
        )
        for device in ("cpu", "cuda")
    )

    generator = torch.Generator().manual_seed(0)
    betas = torch.randn(2, 1, 10, generator=generator, dtype=torch.float64)
    expected = cpu.bake(betas=betas)

    # Deterministic mode refuses cuBLAS without this workspace setting.
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()

    # The mode under test, restored in the finally block. C-DEP-3 (TID251) bans
    # process-wide settings inside the library only.
    torch.use_deterministic_algorithms(True)  # noqa: TID251
    try:
        identity = cuda.bake(betas=betas.cuda())
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)  # noqa: TID251

    for person in range(2):
        torch.testing.assert_close(
            identity.model.frame_placements[person].cpu(),
            expected.model.frame_placements[person],
            rtol=0,
            atol=1e-9,
        )

        torch.testing.assert_close(
            identity.root_offset[person].cpu(),
            expected.root_offset[person],
            rtol=0,
            atol=1e-9,
        )
