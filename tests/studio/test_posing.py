"""Tests of joint handles and local-rotation posing.

SMPL and SOMA pose a free flyer and spherical joints, and MHR poses revolute channels.
SMPL runs on the random-weight archive in the full tier, and MHR and SOMA read the
licensed weights.
"""

from __future__ import annotations

import pytest
import torch
from better_robot.exceptions import ArgumentError

import better_human as bh
from better_human.io import weight_path
from better_human.studio.posing import apply_local_rotation, joint_handles
from better_human.studio.state import FrameEntry, StudioSession
from tests.support.random_archives import random_weight_spec


@pytest.fixture(scope="module")
def smpl() -> bh.HumanModel:
    """Random-weight SMPL at the default density."""
    return bh.HumanModel.from_spec(random_weight_spec("smpl"))


@pytest.fixture(scope="module")
def mhr() -> bh.HumanModel:
    """Licensed MHR at LOD 1."""
    return bh.load("mhr", weight_path("MHR/converted", "mhr_lod1.npz"))


@pytest.fixture(scope="module")
def soma() -> bh.HumanModel:
    """Licensed SOMA mid without correctives or mass."""
    spec = bh.families.soma(weight_path("SOMA", "soma_mid.npz"), correctives=False)
    return bh.HumanModel.from_spec(spec, density=None)


def _rotated(world: torch.Tensor, quat: list[float]) -> torch.Tensor:
    """Return the (7,) pose `world`, its rotation left-multiplied by `quat`.

    `quat` is scalar-last, and it is normalised first.
    """
    unit = torch.tensor(quat, dtype=world.dtype)
    x1, y1, z1, w1 = unit / unit.norm()
    x2, y2, z2, w2 = world[3:]

    # The Hamilton product of the two quaternions, scalar last.
    new = world.clone()
    new[3:] = torch.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )
    return new


def _angle(quat_a: torch.Tensor, quat_b: torch.Tensor) -> float:
    """Return the angle in radians between two quaternions."""
    # Normalised in float64: in float32 a unit quaternion's dot with itself can round
    # one ulp below 1, and 2 acos(1 - 6e-8) reads 6.9e-4 rad for two equal rotations.
    quat_a, quat_b = (quat.double() / quat.double().norm() for quat in (quat_a, quat_b))
    dot = (quat_a * quat_b).sum().abs()
    cosine = torch.clamp(dot, max=1.0)
    return float(2 * torch.acos(cosine))


def _pose_with(
    body: bh.HumanModel, handle_name: str, quat: list[float]
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Rotate one joint by `quat` in the world and pose the body to match.

    Returns:
        The (7,) target pose, the (7,) posed pose and the joint's native index.
    """
    identity = body.bake()
    handle = next(h for h in joint_handles(identity) if h.name == handle_name)

    q = identity.model.q_neutral.clone()
    world_old = identity.forward(q).joint_poses[handle.native_index]
    world_new = _rotated(world_old, quat)
    q_new = apply_local_rotation(q, handle, world_old, world_new)
    posed = identity.forward(q_new).joint_poses[handle.native_index]
    return world_new, posed, handle.native_index


def test_smpl_handle_table(smpl: bh.HumanModel) -> None:
    identity = smpl.bake()
    handles = joint_handles(identity)
    assert len(handles) == len(smpl.spec.joint_names)

    # The root is a free flyer at q[0:7], then each joint takes a 4-slot quaternion.
    root, *rest = handles
    assert (root.kind, root.idx_q, root.native_index) == ("free_flyer", 0, 0)
    assert all(h.kind == "spherical" and not h.channels for h in rest)
    starts = [h.idx_q for h in rest]
    assert starts == list(range(7, 7 + 4 * len(rest), 4))
    assert 7 + 4 * len(rest) == identity.model.q_neutral.shape[-1]


@pytest.mark.licensed
def test_mhr_handle_table(mhr: bh.HumanModel) -> None:
    handles = joint_handles(mhr.bake())
    assert 0 < len(handles) < len(mhr.spec.joint_names), (
        "fixed MHR joints must have no handle"
    )
    assert [h.kind for h in handles].count("free_flyer") == 1

    # Each channel joint owns its own slots of q, about x, y or z.
    channels = [h for h in handles if h.kind == "channels"]
    assert channels and all(h.idx_q == -1 and h.channels for h in channels)
    slots = [idx for h in channels for _, idx in h.channels]
    assert len(slots) == len(set(slots))
    assert all(axis in ("x", "y", "z") for h in channels for axis, _ in h.channels)
    assert len({h.native_index for h in handles}) == len(handles)


@pytest.mark.licensed
def test_soma_handle_table_and_spherical_round_trip(soma: bh.HumanModel) -> None:
    """Every public SOMA joint but the universe `Root` takes a handle.

    The handles are the Hips free flyer and 76 spherical joints, each a 4-slot
    quaternion of `q`. SOMA's joint ids start at 0, so all but the Hips were dropped.
    """
    handles = joint_handles(soma.bake())
    public = [
        soma.spec.joint_names[joint] for joint in soma.spec.rig.public_ids.tolist()
    ]
    assert [h.name for h in handles] == public[1:]
    assert [h.kind for h in handles] == ["free_flyer"] + ["spherical"] * (
        len(public) - 2
    )
    assert [h.idx_q for h in handles[1:]] == list(
        range(7, 7 + 4 * (len(public) - 2), 4)
    )

    target, posed, _ = _pose_with(soma, "LeftForeArm", [0.0, 0.0, 0.3827, 0.9239])
    assert _angle(target[3:], posed[3:]) < 1e-4
    torch.testing.assert_close(posed[:3], target[:3], atol=1e-5, rtol=0)


def test_smpl_spherical_round_trip(smpl: bh.HumanModel) -> None:
    target, posed, _ = _pose_with(smpl, "left_elbow", [0.0, 0.0, 0.3827, 0.9239])
    assert _angle(target[3:], posed[3:]) < 1e-4
    torch.testing.assert_close(posed[:3], target[:3], atol=1e-5, rtol=0)


def test_smpl_free_flyer_rotation_only(smpl: bh.HumanModel) -> None:
    identity = smpl.bake()
    root = joint_handles(identity)[0]

    # Turn and move the root: only the turn applies.
    q = identity.model.q_neutral.clone()
    world_old = identity.forward(q).joint_poses[0]
    world_new = _rotated(world_old, [0.0, 0.3827, 0.0, 0.9239])
    world_new[:3] += 0.5
    q_new = apply_local_rotation(q, root, world_old, world_new)
    posed = identity.forward(q_new).joint_poses[0]

    assert _angle(world_new[3:], posed[3:]) < 1e-4
    torch.testing.assert_close(posed[:3], world_old[:3], atol=1e-5, rtol=0)


@pytest.mark.licensed
def test_mhr_three_channel_round_trip(mhr: bh.HumanModel) -> None:
    handle = next(
        h
        for h in joint_handles(mhr.bake())
        if h.kind == "channels" and len(h.channels) == 3
    )
    target, posed, _ = _pose_with(mhr, handle.name, [0.1, -0.2, 0.15, 0.9618])
    assert _angle(target[3:], posed[3:]) < 1e-3


@pytest.mark.licensed
def test_mhr_missing_channels_touch_only_their_slots(mhr: bh.HumanModel) -> None:
    identity = mhr.bake()
    handle = next(
        h
        for h in joint_handles(identity)
        if h.kind == "channels" and len(h.channels) < 3
    )

    q = identity.model.q_neutral.clone()
    world_old = identity.forward(q).joint_poses[handle.native_index]
    world_new = _rotated(world_old, [0.2, 0.2, 0.2, 0.9381])
    q_new = apply_local_rotation(q, handle, world_old, world_new)

    changed_ids = torch.nonzero(q_new != q).flatten()
    changed = set(changed_ids.tolist())
    assert changed and changed <= {idx for _, idx in handle.channels}


def test_session_rotate_joint_and_move_root(smpl: bh.HumanModel) -> None:
    session = StudioSession(smpl, "smpl")
    kinds: list[str] = []
    session.subscribe(kinds.append)

    # Rotate the elbow.
    elbow = next(h for h in session.handles if h.name == "left_elbow")
    old = session.joint_poses[elbow.native_index].clone()
    new = _rotated(old, [0.0, 0.0, 0.3827, 0.9239])
    session.rotate_joint(elbow, old, new)
    assert (
        _angle(
            _rotated(old, [0.0, 0.0, 0.3827, 0.9239])[3:],
            session.joint_poses[elbow.native_index, 3:],
        )
        < 1e-4
    )

    # Move the root. Each edit notifies "pose".
    root = session.handles[0]
    old_root = session.joint_poses[0].clone()
    moved = old_root.clone()
    moved[:3] += torch.tensor([0.1, 0.2, -0.3], dtype=moved.dtype)
    session.move_root(root, old_root, moved)
    torch.testing.assert_close(session.joint_poses[0, :3], moved[:3], atol=1e-5, rtol=0)
    assert kinds == ["pose", "pose"]


@pytest.mark.licensed
def test_session_move_root_applies_the_gizmo_delta_to_soma(soma: bh.HumanModel) -> None:
    """Moving SOMA's root applies the gizmo's delta to `q`.

    SOMA reports its Hips turned by their T-pose orientation, which `q[3:7]` does not
    hold.
    """
    session = StudioSession(soma, "soma")
    root = session.handles[0]

    # A translation leaves the root's rotation in q alone.
    old_root = session.joint_poses[root.native_index].clone()
    moved = old_root.clone()
    moved[:3] += torch.tensor([0.1, 0.2, -0.3], dtype=moved.dtype)
    session.move_root(root, old_root, moved)
    torch.testing.assert_close(
        session.q[3:7], session.identity.model.q_neutral[3:7], atol=1e-6, rtol=0
    )

    # A turn reaches the gizmo's target and keeps the position.
    turned = _rotated(moved, [0.0, 0.3827, 0.0, 0.9239])
    session.move_root(root, moved, turned)
    assert _angle(turned[3:], session.joint_poses[root.native_index, 3:]) < 1e-4
    torch.testing.assert_close(
        session.joint_poses[root.native_index, :3], moved[:3], atol=1e-5, rtol=0
    )


@pytest.mark.licensed
def test_soma_free_flyer_rotation_reaches_the_gizmo_target(soma: bh.HumanModel) -> None:
    """Turning SOMA's free flyer reaches the gizmo's target.

    The reported Hips rotation includes their T-pose orientation, so `q[3:7]` takes the
    world delta.
    """
    target, posed, _ = _pose_with(soma, "Hips", [0.0, 0.3827, 0.0, 0.9239])
    assert _angle(target[3:], posed[3:]) < 1e-4
    torch.testing.assert_close(posed[:3], target[:3], atol=1e-5, rtol=0)


@pytest.mark.licensed
@pytest.mark.parametrize("family", ["mhr", "soma"])
def test_a_body_without_contact_frames_refuses_a_frame_set(
    family: str, request: pytest.FixtureRequest
) -> None:
    """MHR and SOMA refuse a frame set, and the session keeps its empty one.

    This is the model's rule: MHR and SOMA take no contact frames.
    """
    session = StudioSession(request.getfixturevalue(family), family)

    with pytest.raises(ArgumentError, match="does not support contact frames"):
        session.set_frame_set({"heel": FrameEntry(10)})

    assert session.frame_set == {} and session.frame_poses.shape == (0, 7)
