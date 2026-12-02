"""Contact frames baked onto SMPL-X: parents, rest placements, shape rebake; vertex ids checked on synthetic FLAME."""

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
    return bh.HumanModel.from_spec(
        bh.families.smplx(
            weight_path("smplx", "SMPLX_NEUTRAL.npz"), face=False, num_betas=10
        ),
        contact_frames=bh.io.read_frame_set(CONTACTS_PATH),
    )


def _frame_poses(identity: bh.Identity) -> torch.Tensor:
    """World poses ``(..., 12, 7)`` of the body's contact frames at the identity's neutral pose."""
    frame_ids = torch.tensor(identity.human.contact_frames.frame_ids, dtype=torch.long)
    return identity.forward(identity.model.q_neutral).frame_poses.index_select(
        -2, frame_ids
    )


@pytest.mark.licensed
def test_frames_are_appended_in_authored_order(body: bh.HumanModel) -> None:
    authored = list(json.loads(CONTACTS_PATH.read_text()))
    contact_frames = body.contact_frames
    assert body.model.nframes == body.model.nbodies + len(authored)
    assert contact_frames.names == tuple(authored)
    assert body.model.frame_names[body.model.nbodies :] == tuple(authored)
    assert contact_frames.frame_ids == tuple(
        range(body.model.nbodies, body.model.nbodies + len(authored))
    )
    # The ids are assigned by formula at build time; they must match the robot's own table.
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
    shaped = body.bake(
        betas=torch.randn(10, generator=torch.Generator().manual_seed(0)) * 0.5
    )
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
    shaped = body.bake(
        betas=torch.randn(3, 10, generator=torch.Generator().manual_seed(1)) * 0.5
    )
    assert shaped.model.frame_placements.shape == (3, body.model.nframes, 7)

    poses = _frame_poses(shaped)
    vertices = torch.tensor(body.contact_frames.vertex_ids, dtype=torch.long)
    assert torch.allclose(poses[..., :3], shaped.rest_vertices[:, vertices], atol=1e-5)


@pytest.mark.licensed
def test_body_without_contact_frames_keeps_only_body_frames() -> None:
    plain = bh.HumanModel.from_spec(
        bh.families.smplx(
            weight_path("smplx", "SMPLX_NEUTRAL.npz"), face=False, num_betas=10
        ),
        density=None,
    )
    assert plain.contact_frames is None
    assert plain.model.nframes == plain.model.nbodies
    assert plain.bake(betas=torch.zeros(10)).model.nframes == plain.model.nbodies


@pytest.mark.licensed
def test_unknown_explicit_joint_name_raises() -> None:
    with pytest.raises(
        UnknownNameError, match=r"unknown parent joint 'not_a_joint' \(52 valid names\)"
    ):
        bh.HumanModel.from_spec(
            bh.families.smplx(weight_path("smplx", "SMPLX_NEUTRAL.npz"), face=False),
            density=None,
            contact_frames={"tip": (0, "not_a_joint")},
        )


@pytest.fixture(scope="module")
def flame(tmp_path_factory: pytest.TempPathFactory) -> bh.FamilySpec:
    """Synthetic FLAME, 5023 vertices; joints global, neck, jaw, left_eye, right_eye."""
    return flame_spec(tmp_path_factory.mktemp("flame"))


@pytest.mark.parametrize(
    "vertex",
    [-1, 5023, True, np.int64(-1)],
    ids=["negative", "past_the_mesh", "bool", "numpy"],
)
def test_a_vertex_outside_the_mesh_is_refused(
    flame: bh.FamilySpec, vertex: int
) -> None:
    # The frame-set reader cannot know the mesh; the first place that does checks every id.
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
    """A frame without a joint name rides ``parts.joints[parts.ids[vertex]]``, in ``from_spec`` and in
    ``contact_frame_poses``. Both took the part index for the joint: on an SMPL cut into two parts, the head region on
    the head joint (15), a crown frame rode joint 1, ``left_hip``."""
    spec = random_weight_spec("smpl")
    head = spec.joint_id("head")
    ids = (
        spec.parts.ids == head
    ).long()  # part 1: the head's skinning region; part 0: the rest, on the pelvis
    spec = replace(spec, parts=Parts(ids, (0, head), (None, None), {}))
    vertex = int(torch.nonzero(ids)[0])
    frames, named = {"crown": (vertex, None)}, {"crown": (vertex, "head")}
    human = bh.HumanModel.from_spec(spec, density=None, contact_frames=frames)
    assert human.contact_frames.parent_joints == (head,)
    identity = human.bake()
    tangent = 0.3 * torch.randn(
        identity.model.nv, generator=torch.Generator().manual_seed(0)
    )
    state = identity.forward(
        integrate(identity.model, identity.model.q_neutral, tangent)
    )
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
    """Two people baked on CUDA under ``torch.use_deterministic_algorithms(True)`` get the CPU bake's contact frames
    and root offsets. The rest vertices of such a bake have strides ``(V*3, 2*V*3, 3, 1)``; when the normals summed
    into a tensor of that layout, torch 2.13's deterministic CUDA ``index_add_`` wrote the second person's normals past
    its end (pytorch/pytorch#203889): that person's frames turned (quaternion error 1.46) and the stray writes could
    land in any other tensor."""
    cpu, cuda = (
        bh.HumanModel.from_spec(
            random_weight_spec(
                "smplx", num_betas=10, face=False, dtype=torch.float64, device=device
            ),
            contact_frames=SMPLX_FRAMES,
        )
        for device in ("cpu", "cuda")
    )
    betas = torch.randn(
        2, 1, 10, generator=torch.Generator().manual_seed(0), dtype=torch.float64
    )
    expected = cpu.bake(betas=betas)
    monkeypatch.setenv(
        "CUBLAS_WORKSPACE_CONFIG", ":4096:8"
    )  # deterministic mode refuses cuBLAS without it
    enabled, warn_only = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    torch.use_deterministic_algorithms(True)  # noqa: TID251 - the mode under test, restored below; C-DEP-3 binds the library
    try:
        identity = cuda.bake(betas=betas.cuda())
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)  # noqa: TID251 - restores the caller's mode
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
