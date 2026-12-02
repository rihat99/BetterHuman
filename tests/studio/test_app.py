"""Headless HumanStudio tests on BetterRobot's stand-in viser server.

The server is `better_robot.testing.FakeServer`. The unmarked tests run the app on the
random-weight SMPL archive in the full tier, found through `$BETTERHUMAN_MODELS_DIR` as
a user's weights are. The `licensed` ones run on the real weights.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import viser

from better_robot.exceptions import ArgumentError, ShapeError, UnknownNameError
from better_robot.kinematics import integrate
from better_robot.lie import so3
from better_robot.testing import FakeServer

import better_human.studio.__main__ as command_line
import better_human as bh
from better_human.io import weight_path
from better_human.studio import layers as studio_layers
from better_human.studio.app import HumanStudio
from tests.support.random_archives import random_weight_spec


@pytest.fixture
def studio(tmp_path: Path):
    """Build the app with its data under `tmp_path`."""
    return HumanStudio(
        server=FakeServer(), data_root=tmp_path, generator=np.random.default_rng(0)
    )


SMPL_RANDOM = (
    Path(__file__).parents[1] / "support" / "random_weights" / "smpl_random.npz"
)


@pytest.fixture
def random_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Place the random SMPL archive where `families.smpl` looks for models.

    It stands in for the neutral and the female model.
    """
    models = tmp_path / "models"
    (models / "smpl").mkdir(parents=True)
    for gender in ("NEUTRAL", "FEMALE"):
        shutil.copy(SMPL_RANDOM, models / "smpl" / f"SMPL_{gender}.npz")
    monkeypatch.setenv("BETTERHUMAN_MODELS_DIR", str(models))
    return models


@pytest.fixture
def random_studio(tmp_path: Path, random_models: Path) -> HumanStudio:
    """Build the app on the random SMPL archive."""
    return HumanStudio(
        server=FakeServer(),
        data_root=tmp_path / "data",
        generator=np.random.default_rng(0),
    )


def test_the_studio_runs_on_the_stand_in_server(random_studio: HumanStudio) -> None:
    """Smoke test of the studio on the random-weight archive.

    It loads, poses, shapes, segments, adds a frame and saves.
    """
    studio = random_studio
    assert studio.status.startswith("smpl_neutral loaded")

    # A click on joint 5 picks it for the gizmo.
    joints = studio.session.state.joint_translations.detach().reshape(-1, 3)
    joint = joints[5].numpy()
    _click(studio, joint + np.array([0.0, 0.0, 2.0]), joint)
    assert studio.gizmo.joint == 5

    before = studio.session.vertices.clone()
    _control(studio, "Random betas").fire()
    assert not torch.equal(before, studio.session.vertices)

    # Save a segmentation, a frame set and a pose, each in its own folder.
    studio.segment.load_builtin()
    assert len(studio.session.part_names) == 24
    studio.segment.save("builtin")
    studio.frames.add_at(studio.session.vertices[100].detach().numpy())
    studio.frames.save("frames")
    path = studio.save_pose("pose")

    saved = sorted(
        file.relative_to(studio.paths.root).parts
        for file in studio.paths.root.rglob("*.json")
    )
    assert saved == [
        ("frames", "smpl_neutral", "frames.json"),
        ("poses", "smpl_neutral", "pose.json"),
        ("segmentations", "smpl_neutral", "builtin.json"),
    ]
    assert json.loads(path.read_text())["joint_names"] == list(
        studio.session.identity.model.joint_names
    )


def test_every_control_drives_the_state_it_names(random_studio: HumanStudio) -> None:
    """Smoke test: every control and the pose gizmo drive the state they name.

    Every GUI control and the pose gizmo is fired as the browser fires it, and the
    session field, layer, scene node or file it drives is checked. A control with a
    callback that is neither removed nor fired fails.
    """
    studio = random_studio
    fired: list[Any] = []
    fire = partial(_fire, studio, fired)

    _body_section(studio, fire)
    _gizmo_and_selection_row(studio, fire)
    _display_section(studio, fire)
    _segment_section(studio, fire)
    _frames_section(studio, fire)
    _layers_folder(studio, fire)
    _model_section(studio, fire, fired)


def _fire(studio: HumanStudio, fired: list[Any], control: Any, *value: object) -> Any:
    """Fire a control as the browser does, after setting `value` if given.

    The control is a label or a handle. The fired handle is added to `fired` and
    returned.
    """
    handle = _control(studio, control) if isinstance(control, str) else control
    if value:
        handle.value = value[0]
    handle.fire()
    fired.append(handle)
    return handle


def _control(studio: HumanStudio, label: str) -> Any:
    """Return the one control labelled `label` that was not removed.

    A rebuilt layer leaves its removed controls behind.
    """
    (control,) = [
        control
        for control in studio.viewer.server.gui.controls
        if control.name == label and not control.removed
    ]
    return control


def _body_section(studio: HumanStudio, fire: Any) -> None:
    """Fire and check the Body and Pose sections.

    They hold the shape sliders and buttons, the density and the saved poses.
    """
    session = studio.session

    for k in range(10):
        fire(f"betas[{k}]", 0.5 * (k + 1))
        assert session.shape["betas"][k].item() == 0.5 * (k + 1)

    fire("Reset betas")
    assert (
        not session.shape["betas"].any() and _control(studio, "betas[0]").value == 0.0
    )

    fire("Random betas")
    drawn = [_control(studio, f"betas[{k}]").value for k in range(10)]
    assert any(drawn) and session.shape["betas"][:10].tolist() == pytest.approx(drawn)

    # The app starts at "Dempster".
    _control(studio, "Density table").value = "uniform 1000 kg/m^3"
    fire("Apply density")
    assert studio.density == 1000.0 and session.body.density.tolist() == 1000.0
    _control(studio, "Density table").value = "Dempster"
    fire("Apply density")
    assert studio.density == "Dempster" and session.body.density.numel() > 1

    # Save a pose, reset it, and load it back.
    tangent = torch.zeros(session.identity.model.nv)
    tangent[6 + 3 * 15] = 0.7
    posed = integrate(session.identity.model, session.q, tangent)
    session.set_q(posed)
    _control(studio, "Pose name").value = "p1"
    fire("Save pose")
    assert (studio.paths.pose_dir("smpl_neutral") / "p1.json").is_file()
    assert studio.saved_poses.options == ("p1",) and studio.saved_poses.value == "p1"

    fire("Reset pose")
    assert torch.equal(session.q, session.identity.model.q_neutral)
    _control(studio, "Saved poses").value = "p1"
    fire("Load pose")
    assert torch.allclose(session.q, posed)


def _gizmo_and_selection_row(studio: HumanStudio, fire: Any) -> None:
    """Fire the pose gizmo, picked by a click, and the Status joint buttons."""
    session = studio.session
    joints = session.state.joint_translations.detach().reshape(-1, 3)
    joint = joints[5].numpy()
    _click(studio, joint + np.array([0.0, 0.0, 2.0]), joint)
    assert studio.gizmo.joint == 5

    # A gizmo turn moves the mesh.
    before = session.vertices.clone()
    handle = studio.gizmo.gizmo.handle
    handle.wxyz = (np.cos(0.2), np.sin(0.2), 0.0, 0.0)
    fire(handle)
    studio.gizmo.gizmo.wait()
    assert (session.vertices - before).abs().max() > 1e-3

    fire("Deselect joint")
    assert studio.gizmo.joint is None
    fire("Reset pose")


def _display_section(studio: HumanStudio, fire: Any) -> None:
    """Fire the Display section: opacity, joint radius and explode.

    The colour modes are fired with the Segment section.
    """
    scene = studio.viewer.server.scene

    fire("Opacity", 0.6)
    mesh_node = scene.nodes["/body/mesh/mesh"]
    assert studio.opacity == 0.6 and studio.layers.mesh.opacity == pytest.approx(0.6)
    assert mesh_node.opacity == pytest.approx(0.6)

    fire("Joint radius", 0.03)
    assert studio.layers.radius == 0.03 and np.all(
        studio.layers.joints.radii == np.float32(0.03)
    )

    fire("Explode", 0.5)
    assert studio.layers.explode == 0.5
    fire("Explode", 0.0)


def _segment_section(studio: HumanStudio, fire: Any) -> None:
    """Fire the Segment section and the Display section's colour modes.

    The checks read the scene as it draws the parts, painting, files, the marquee and
    bodies.
    """
    session = studio.session
    scene = studio.viewer.server.scene

    # The segmentation colours show the 24 built-in parts.
    fire("Load built-in")
    assert len(session.part_names) == 24
    fire("Colour", "segmentation")
    assert (
        studio.layers.mode == "segmentation"
        and scene.nodes["/body/mesh/mesh"].kind == "GlbHandle"
    )
    assert len(np.unique(studio.layers.mesh.colors, axis=0)) == 24

    fire("Colour", "parts")
    assert studio.layers.mode == "parts"

    neutral = session.identity.forward(
        session.identity.model.q_neutral
    ).vertices.detach()
    for index, (part, used, _, _) in enumerate(
        studio_layers.part_meshes(session, neutral)[0]
    ):
        # A part mesh rides its joint rigidly: at the neutral pose it lies on the posed
        # mesh.
        node = scene.nodes[f"/body/mesh/mesh_{index}"]
        wxyz = np.asarray(node.wxyz, dtype=np.float32)
        quaternion = torch.from_numpy(wxyz[[1, 2, 3, 0]])
        rotation = so3.to_matrix(quaternion).numpy()
        world = node.props["vertices"][: len(used)] @ rotation.T + np.asarray(
            node.position
        )
        np.testing.assert_allclose(
            world, neutral[used].numpy(), atol=1e-4, err_msg=f"part {part}"
        )

    fire("Colour", "skin")
    fire("Part", session.part_names[3])
    assert studio.segment.part == session.part_names[3]

    # Paint a new part with a click.
    _control(studio, "New part").value = "blob"
    fire("Add part")
    assert session.part_names[-1] == "blob" and studio.segment.part == "blob"
    fire("Paint (click mesh)", True)
    assert studio.segment.painting and studio.mode == "segment"
    _control(studio, "Brush radius").value = 0.05
    center = session.vertices[0].detach().numpy()
    _click(studio, center + np.array([0.0, 0.0, 2.0]), center)
    assert int((session.part_ids == session.part_names.index("blob")).sum()) > 0
    fire("Paint (click mesh)", False)
    assert not studio.segment.painting and studio.mode == "pose"

    # Save the segmentation, reset it, and load it back.
    studio.segment.save_name.value = "seg1"
    fire("Save segmentation")
    assert (studio.paths.segmentation_dir("smpl_neutral") / "seg1.json").is_file()
    fire("Reset to skinning")
    assert "blob" not in session.part_names
    studio.segment.saved.value = "seg1"
    fire("Load segmentation")
    assert session.part_names[-1] == "blob"

    # A marquee over the whole screen paints every vertex.
    fire("Part", "blob")
    fire("Marquee select")
    assert _pointer_events(studio) == ["rect-select"]
    camera = SimpleNamespace(
        position=(0.0, -0.3, 4.0), wxyz=(0.0, 0.0, 1.0, 0.0), fov=1.0, aspect=1.0
    )
    rect = SimpleNamespace(
        client=SimpleNamespace(camera=camera),
        screen_min=(0.0, 0.0),
        screen_max=(1.0, 1.0),
    )
    _pointer(studio, "rect-select")(rect)
    assert bool((session.part_ids == session.part_names.index("blob")).all())
    assert _pointer_events(studio) == ["click"]

    fire("Load built-in")
    fire("Build bodies")
    assert "| total |" in studio.segment.mass_table.content


def _frames_section(studio: HumanStudio, fire: Any) -> None:
    """Fire the Frames section and the Status section's frame button."""
    session = studio.session

    # Add two frames by clicking their vertices.
    fire("Add frames (click mesh)", True)
    assert studio.frames.adding and studio.mode == "frames"
    for vertex in (100, 2000):
        point = session.vertices[vertex].detach().numpy()
        _click(studio, point + np.array([0.0, 0.0, 2.0]), point)
    first, second = session.frame_set
    fire("Add frames (click mesh)", False)
    assert not studio.frames.adding and studio.mode == "pose"

    # Edit, save and export the first frame.
    fire("Frame", first)
    assert studio.frames.active == first
    fire("Parent joint", session.body.spec.joint_names[1])
    assert session.frame_set[first].joint == 1
    _control(studio, "Name").value = "toe"
    fire("Rename")
    assert list(session.frame_set) == ["toe", second] and studio.frames.active == "toe"
    studio.frames.save_name.value = "set1"
    fire("Save frames")
    assert (studio.paths.frame_dir("smpl_neutral") / "set1.json").is_file()

    fire("Export as config")
    # The snippet is the studio's own output.
    exported: dict[str, Any] = {}
    exec(studio.frames.snippet, {}, exported)  # noqa: S102
    assert exported["contact_frames"]["toe"] == (
        session.frame_set["toe"].vertex,
        session.body.spec.joint_names[1],
    )
    assert studio.frames.snippet in studio.frames.export_box.content

    # Delete the frame, load it back, and deselect.
    fire("Delete")
    assert list(session.frame_set) == [second]
    studio.frames.saved.value = "set1"
    fire("Load frames")
    assert list(session.frame_set) == ["toe", second]
    fire("Frame", second)
    fire("Deselect frame")
    assert studio.frames.active is None


def _layers_folder(studio: HumanStudio, fire: Any) -> None:
    """Fire the viewer's Layers checkboxes, one per tag."""
    gui = studio.viewer.server.gui
    for tag in ("body", "skeleton", "selection", "frames"):
        (box,) = [
            c
            for c in gui.controls
            if c.name == tag.capitalize() and c.kind == "GuiCheckboxHandle"
        ]
        tagged = [layer for layer in studio.viewer.layers if tag in layer.tags]

        fire(box, False)
        assert tagged and not any(layer.visible for layer in tagged)
        fire(box, True)
        assert all(layer.visible for layer in tagged)


def _model_section(studio: HumanStudio, fire: Any, fired: list[Any]) -> None:
    """Fire the Model section, after every other control was fired.

    Load rebuilds the sections after it, so it goes last.
    """
    session = studio.session
    gui = studio.viewer.server.gui

    fire("Family", "mhr")
    assert _control(studio, "Gender").disabled and not _control(studio, "LOD").disabled
    fire("Family", "smpl")
    assert not _control(studio, "Gender").disabled and _control(studio, "LOD").disabled

    # Load is the one control left to fire.
    unfired = [
        control.name
        for control in gui.controls
        if not control.removed and control.callbacks and control not in fired
    ]
    assert unfired == ["Load"]

    _control(studio, "Gender").value = "female"
    _control(studio, "LOD").value = 3
    fire("Load")
    assert (session.model_key, studio.lod) == ("smpl_female", 3)


def test_an_error_that_is_not_the_users_escapes_the_callback(
    random_studio: HumanStudio, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A control lets an exception that is not a BetterRobotError through.

    A control shows a BetterRobotError on the status line and lets any other exception
    through.
    """
    monkeypatch.setattr(random_studio.session, "reset_pose", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _control(random_studio, "Reset pose").fire()


def test_the_same_seed_draws_the_same_shape(
    random_studio: HumanStudio, tmp_path: Path
) -> None:
    other = HumanStudio(
        server=FakeServer(),
        data_root=tmp_path / "other",
        generator=np.random.default_rng(0),
    )

    for studio in (random_studio, other):
        _control(studio, "Random betas").fire()
    assert torch.equal(random_studio.session.vertices, other.session.vertices)


def test_a_pose_saved_on_other_joints_is_refused_on_the_status_line(
    random_studio: HumanStudio,
) -> None:
    path = random_studio.save_pose("pose")
    payload = json.loads(path.read_text())
    path.write_text(json.dumps({**payload, "joint_names": payload["joint_names"][:-1]}))

    with pytest.raises(
        ArgumentError, match="follows other joints than the smpl_neutral model's"
    ):
        random_studio.load_pose("pose")

    _load(random_studio, random_studio.saved_poses, "pose", "Load pose")
    assert (
        random_studio.status.startswith("ArgumentError: ")
        and "other joints" in random_studio.status
    )


def test_a_pose_of_another_length_is_refused_and_leaves_the_session_unchanged(
    random_studio: HumanStudio,
) -> None:
    studio = random_studio
    nq = studio.session.identity.model.nq

    # A saved pose one value short.
    path = studio.save_pose("short")
    payload = json.loads(path.read_text())
    path.write_text(json.dumps({**payload, "q": payload["q"][:-1]}))

    q = studio.session.q.clone()
    _load(studio, studio.saved_poses, "short", "Load pose")
    assert (
        studio.status.startswith("ArgumentError: ")
        and f"holds {nq - 1} values of q" in studio.status
    )
    assert "re-save it in the studio" in studio.status

    assert torch.equal(studio.session.q, q) and torch.equal(studio.session.state.q, q)
    assert len(json.loads(studio.save_pose("after").read_text())["q"]) == nq


def test_a_refused_pose_edit_leaves_the_session_unchanged(
    random_studio: HumanStudio,
) -> None:
    session = random_studio.session
    q = session.q.clone()
    state = session.state

    with pytest.raises(ShapeError):
        session.set_q(q[:-1])
    assert torch.equal(session.q, q) and session.state is state


def test_a_segmentation_of_the_pre_format_studio_loads_and_saves_as_version_1(
    random_studio: HumanStudio,
) -> None:
    studio = random_studio

    # A file of the pre-format studio: a bare map from part to vertex ids.
    directory = studio.paths.segmentation_dir(studio.session.model_key)
    directory.mkdir(parents=True)
    (directory / "old.json").write_text(
        json.dumps({"head": [0, 1, 2], "rest": list(range(3, 6890))}, indent=2)
    )
    _load(studio, studio.segment.saved, "old", "Load segmentation")
    assert studio.session.part_names == ("head", "rest")

    # It saves back as version 1.
    studio.segment.save("old")
    saved = json.loads((directory / "old.json").read_text())
    assert (saved["format"], saved["format_version"], list(saved["parts"])) == (
        "better_human.studio.segmentation",
        1,
        ["head", "rest"],
    )


@pytest.mark.parametrize(
    ("folder", "payload", "load", "match"),
    [
        pytest.param(
            "poses", [1, 2, 3], "pose", "FormatError: .*got list", id="pose_list"
        ),
        pytest.param(
            "poses",
            {"model_key": "smpl_neutral", "q": []},
            "pose",
            (
                "FormatError: .*no migration "
                ".*pose the model again in the studio and save it"
            ),
            id="pose_v0",
        ),
        pytest.param(
            "segmentations",
            "abc",
            "segment",
            "FormatError: .*got str",
            id="segmentation_string",
        ),
        pytest.param(
            "frames",
            {
                "format": "better_human.frame_set",
                "format_version": 1,
                "frames": {"toe": {"vertex_id": 1, "joint_name": "x"}},
            },
            "frames",
            "UnknownNameError: unknown parent joint in .*'x'",
            id="frame_set_unknown_joint",
        ),
    ],
)
def test_a_refused_file_shows_on_the_status_line(
    random_studio: HumanStudio, folder: str, payload: object, load: str, match: str
) -> None:
    studio = random_studio
    directory = studio.paths.root / folder / studio.session.model_key
    directory.mkdir(parents=True)
    (directory / "bad.json").write_text(json.dumps(payload))

    dropdown, button = {
        "pose": (studio.saved_poses, "Load pose"),
        "segment": (studio.segment.saved, "Load segmentation"),
        "frames": (studio.frames.saved, "Load frames"),
    }[load]
    _load(studio, dropdown, "bad", button)
    assert re.match(match, studio.status), studio.status


@pytest.mark.parametrize(
    "name", ["../x", "absolute", ""], ids=["parent", "absolute", "empty"]
)
def test_a_save_name_that_is_not_one_file_name_is_refused_and_writes_nothing(
    random_studio: HumanStudio, tmp_path: Path, name: str
) -> None:
    """Each Save button refuses a name that is not one file name.

    Rule H-STUDIO-2: each Save button refuses a name that would leave
    `<data root>/<kind>/<model key>/`.
    """
    studio = random_studio
    name = str(tmp_path / "outside" / "x") if name == "absolute" else name
    studio.segment.load_builtin()
    studio.frames.add_at(studio.session.vertices[100].detach().numpy())

    for field, button in (
        (studio.pose_name, "Save pose"),
        (studio.segment.save_name, "Save segmentation"),
        (studio.frames.save_name, "Save frames"),
    ):
        field.value = name
        studio._set_status("")
        _control(studio, button).fire()
        assert studio.status.startswith(
            f"ArgumentError: the name {name!r} is not one file name"
        ), studio.status

    assert sorted(tmp_path.rglob("*.json")) == []


@pytest.mark.parametrize("family", ["soma", "mano", "nope"])
def test_a_family_the_studio_does_not_edit_is_an_unknown_name(
    random_studio: HumanStudio, tmp_path: Path, family: str
) -> None:
    with pytest.raises(UnknownNameError, match="unknown studio family"):
        HumanStudio(
            server=FakeServer(),
            data_root=tmp_path,
            generator=np.random.default_rng(0),
            family=family,
        )

    _control(random_studio, "Family").value = family
    _control(random_studio, "Load").fire()
    assert (
        random_studio.status.startswith("UnknownNameError: ")
        and random_studio.session.model_key == "smpl_neutral"
    )


def test_the_command_line_serves_the_studio(
    random_models: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
) -> None:
    """`python -m better_human.studio` builds the app and prints its URL.

    It then blocks in `run`. Here it runs on the stand-in server, whose `sleep_forever`
    returns at once.
    """
    built: list[HumanStudio] = []

    def on_the_stand_in(**arguments: Any) -> HumanStudio:
        built.append(HumanStudio(server=FakeServer(), **arguments))
        return built[-1]

    monkeypatch.setattr(command_line, "HumanStudio", on_the_stand_in)
    argv = [
        "python -m better_human.studio",
        "--data-root",
        str(tmp_path / "cli"),
        "--gender",
        "female",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    command_line.main()

    (studio,) = built
    assert (studio.session.model_key, studio.paths.root) == (
        "smpl_female",
        tmp_path / "cli",
    )
    assert capsys.readouterr().out.splitlines() == [
        f"HumanStudio at {studio.viewer.url}"
    ]


def test_the_command_line_requires_a_data_root(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["python -m better_human.studio", "--family", "smpl"]
    )
    with pytest.raises(SystemExit) as exit_info:
        command_line.main()

    assert exit_info.value.code == 2
    assert (
        "the following arguments are required: --data-root" in capsys.readouterr().err
    )


def _load(studio: HumanStudio, dropdown: Any, name: str, button: str) -> None:
    """Pick `name` in a Saved dropdown and click its Load `button`."""
    dropdown.value = name
    _control(studio, button).fire()


def _click(studio, origin, target) -> None:
    """Click from `origin` toward `target`, as the browser's ray does."""
    origin = np.asarray(origin, float)
    event = SimpleNamespace(
        ray_origin=origin, ray_direction=np.asarray(target, float) - origin
    )
    _pointer(studio, "click")(event)


def _pointer_events(studio: HumanStudio) -> list[str]:
    """Return the scene's pointer event types, in registration order."""
    return [event_type for event_type, _ in studio.viewer.server.scene.pointers]


def _pointer(studio: HumanStudio, event_type: str) -> Any:
    """Return the one scene callback registered for `event_type`.

    The event type is "click" or "rect-select".
    """
    (callback,) = [
        callback
        for held, callback in studio.viewer.server.scene.pointers
        if held == event_type
    ]
    return callback


@pytest.mark.licensed
def test_segment_paint_and_build_bodies(studio) -> None:
    studio.segment.load_builtin()
    studio.segment.add_part("blob")
    studio.segment.set_painting(True)
    assert studio.mode == "segment"

    center = studio.session.vertices[0].detach().numpy()
    _click(studio, center + np.array([0.0, 0.0, 2.0]), center)

    rows = studio.segment.build_bodies()
    assert rows[-1][0] == "total" and rows[-1][1] > 10.0
    assert "blob" in dict(rows)


def test_joint_selection_highlights_dims_and_reverts(
    random_studio: HumanStudio,
) -> None:
    studio = random_studio
    selected = studio.layers.selected
    studio.select_joint(5)
    joint = studio.session.state.joint_translations[5].detach().numpy()
    assert studio.layers.highlight == 5 and selected.radii[0] > studio.layers.radius
    np.testing.assert_allclose(selected.centers[0, 0], joint, atol=1e-6)

    _control(studio, "Opacity").value = 0.8
    _control(studio, "Opacity").fire()
    assert studio.layers.opacity < 0.8  # dimmed while a joint is selected

    studio.select_joint(None)
    assert studio.layers.opacity == pytest.approx(0.8)
    assert studio.layers.highlight is None and selected.radii[0] == 0.0


def test_selection_row_buttons_and_label(random_studio: HumanStudio) -> None:
    studio = random_studio
    gui = studio.viewer.server.gui
    # Only the Status section's buttons carry these labels.
    for name in ("Reset pose", "Deselect joint"):
        assert [c for c in gui.controls if c.name == name] == [_control(studio, name)]

    joint_name = studio.session.body.spec.joint_names[5]
    studio.select_joint(5)
    assert f"joint: {joint_name}" in studio.selection_text.content

    # Add and select a frame, and pose a joint.
    studio.frames.add_at(studio.session.vertices[100].detach().numpy())
    assert "frame: —" not in studio.selection_text.content
    studio.gizmo._on_drag(studio.gizmo.handle_for(5), _rotated(studio, 5))

    # The Status buttons clear both selections and the pose.
    for action in ("Deselect joint", "Deselect frame", "Reset pose"):
        _control(studio, action).fire()
    assert studio.selection_text.content.endswith("joint: — · frame: —")
    assert studio.frames.active is None
    assert torch.equal(studio.session.q, studio.session.identity.model.q_neutral)


def _rotated(studio, joint: int) -> np.ndarray:
    """Return the joint's (7,) pose with its rotation set to 0.8 rad about x."""
    pose = studio.session.joint_poses[joint].detach().numpy().copy()
    pose[3:] = [np.sin(0.4), 0.0, 0.0, np.cos(0.4)]
    return pose


def test_frame_click_selects_and_syncs_editor(random_studio: HumanStudio) -> None:
    """In pose mode a click on a frame's vertex selects the frame.

    The Frames section shows it.
    """
    studio = random_studio

    # Add a frame, then clear its selection.
    studio.frames.set_adding(True)
    point = studio.session.vertices[100].detach().numpy()
    _click(studio, point + np.array([0.0, 0.0, 2.0]), point)
    name = studio.frames.active
    studio.frames.set_adding(False)
    studio.frames.active = None
    studio.frames.frame_dropdown.value = None

    vertex_id = studio.session.frame_set[name].vertex
    vertex = studio.session.vertices[vertex_id].detach().numpy()
    _click(studio, vertex + np.array([0.0, 0.0, 2.0]), vertex)
    assert studio.frames.active == name
    assert studio.frames.frame_dropdown.value == name


def test_a_reset_that_removes_the_paint_target_leaves_painting_unassigned(
    random_studio: HumanStudio,
) -> None:
    """Reset to skinning moves the paint target to unassigned.

    It removes an added part, so the paint target falls back to unassigned, as the Part
    dropdown shows, and painting unassigns. The target used to stay the removed part,
    the dropdown never showed it, and painting raised a builtin ValueError.
    """
    studio = random_studio
    studio.segment.add_part("blob")
    assert studio.segment.part == "blob" == studio.segment.part_dropdown.value

    _control(studio, "Reset to skinning").fire()
    assert studio.segment.part == "(unassigned)" == studio.segment.part_dropdown.value

    studio.segment.assign(np.arange(10))
    assert bool((studio.session.part_ids[:10] == -1).all())


def test_apply_density_keeps_the_shape_on_the_sliders_and_the_segmentation(
    random_studio: HumanStudio,
) -> None:
    """Apply density keeps the shape, the painted parts and the pose.

    It reloads the body at the new density with the shape the sliders show, the painted
    parts and the pose. The reload used to bake the zero shape under sliders that still
    showed the old one, and put the skinning parts back. Oracle for the mass: the same
    shape baked by a body loaded at 1000 kg/m^3.
    """
    studio = random_studio
    session = random_studio.session

    # A shape on the sliders and a painted part.
    _control(studio, "betas[0]").value = 1.5
    _control(studio, "betas[0]").fire()
    studio.segment.add_part("blob")
    studio.segment.assign(np.arange(200))
    names = session.part_names
    part_ids = session.part_ids.clone()
    vertices = session.vertices.clone()

    _control(studio, "Density table").value = "uniform 1000 kg/m^3"
    _control(studio, "Apply density").fire()
    assert session.body.density.tolist() == 1000.0
    assert session.shape["betas"][0].item() == 1.5 == _control(studio, "betas[0]").value
    assert session.part_names == names and torch.equal(session.part_ids, part_ids)
    torch.testing.assert_close(session.vertices, vertices, rtol=0, atol=0)

    uniform = bh.HumanModel.from_spec(session.body.spec, density=1000.0)
    expected = uniform.bake(betas=session.shape["betas"])
    assert session.total_mass == pytest.approx(
        float(expected.model.body_inertias[..., 0].sum()), rel=1e-6
    )


def _assert_build_bodies_reports_the_baked_part_masses(
    studio: HumanStudio, body: bh.HumanModel
) -> None:
    """Assert that Build bodies reports the part masses that `body` bakes.

    It runs on `body`'s own segmentation, with a shape, against
    `identity.model.body_inertias`.
    """
    studio.session.load_body(body, body.spec.name)
    group, width = next(iter(body.spec.identity_groups.items()))
    studio.session.set_shape(**{group: torch.linspace(-2.0, 2.0, width)})

    rows = studio.segment.build_bodies()
    baked = studio.session.identity.model.body_inertias[body.part_body_ids, 0]
    built = torch.tensor([mass for _, mass in rows[:-1]])
    torch.testing.assert_close(
        built,
        baked,
        rtol=1e-5,
        atol=1e-6,
        msg=lambda message: f"{body.spec.name}: {message}",
    )


def test_build_bodies_on_the_bodys_parts_reports_the_baked_part_masses(
    random_studio: HumanStudio,
) -> None:
    """Build bodies reports each part's mass as `HumanModel.bake` bakes it.

    It runs on the body's own segmentation. The oracle is
    `identity.model.body_inertias`, on SMPL, SMPL-X and SMPL-H with a shape. The
    authored parts close at their joints, which Build bodies placed at the origin: the
    licensed SMPL's pelvis came out 4.5 kg heavy.
    """
    for body in (
        random_studio.session.body,
        bh.HumanModel.from_spec(random_weight_spec("smplx")),
        bh.HumanModel.from_spec(random_weight_spec("smplh")),
    ):
        _assert_build_bodies_reports_the_baked_part_masses(random_studio, body)


@pytest.mark.licensed
def test_build_bodies_reports_the_baked_part_masses_of_mhr_and_soma(
    studio: HumanStudio,
) -> None:
    """Build bodies reports the baked part masses of MHR and SOMA too.

    SOMA's neutral configuration is not its rest pose, and Build bodies integrated the
    rest mesh, which the bake does not: a part came out 1.66 kg (13 %) light.
    """
    for spec in (
        bh.families.mhr(weight_path("MHR/converted", "mhr_lod1.npz")),
        bh.families.soma(weight_path("SOMA", "soma_mid.npz")),
    ):
        body = bh.HumanModel.from_spec(spec)
        _assert_build_bodies_reports_the_baked_part_masses(studio, body)


@pytest.mark.licensed
def test_build_bodies_total_matches_session_mass(studio) -> None:
    rows = studio.segment.build_bodies()
    assert rows[-1][1] == pytest.approx(float(studio.session.total_mass), rel=0.01)


@pytest.mark.licensed
def test_frames_layer_follows_frame_set(tmp_path: Path) -> None:
    # The test contact set, saved as the studio's "contacts" frame set.
    frames = tmp_path / "frames" / "smplx_neutral"
    frames.mkdir(parents=True)
    shutil.copy(Path(__file__).parents[1] / "support" / "contacts.json", frames)
    studio = HumanStudio(
        family="smplx",
        server=FakeServer(),
        data_root=tmp_path,
        generator=np.random.default_rng(0),
    )

    studio.frames.load("contacts")
    count = len(studio.session.frame_set)
    assert count > 0 and studio.layers.frames.poses.shape == (1, count, 7)

    studio.frames.add_at(studio.session.vertices[0].detach().numpy())
    assert studio.layers.frames.poses.shape == (1, count + 1, 7)


@pytest.mark.licensed
def test_model_switch_rebuilds_body_widgets(studio) -> None:
    for family, key in (("smplx", "smplx_neutral"), ("mhr", "mhr_lod1")):
        studio.load_model(family, gender="neutral", lod=1)
        body = studio.session.body
        assert studio.session.model_key == key and body.spec.name == family

        groups = body.spec.identity_groups
        assert set(studio.shape_sliders) == set(groups)
        assert all(
            len(studio.shape_sliders[g]) == min(w, 10) for g, w in groups.items()
        )

        names = [layer.name for layer in studio.layers.layers.values()]
        assert len(names) == len(set(names)) and "frames" in names
        assert key in studio.status


def test_model_switch_clears_active_frame(random_studio: HumanStudio) -> None:
    studio = random_studio
    studio.frames.set_adding(True)
    point = studio.session.vertices[100].detach().numpy()
    _click(studio, point + np.array([0.0, 0.0, 2.0]), point)
    assert studio.frames.active in studio.session.frame_set

    studio.load_model("smpl", gender="female")
    assert studio.session.model_key == "smpl_female"
    assert studio.frames.active is None


def test_model_switch_on_real_viser_server(tmp_path: Path, random_models: Path) -> None:
    """A body swap rebuilds the sidebar and the layers on a real viser server.

    It removes and rebuilds the sidebar sections and the scene's layers.
    """
    server = viser.ViserServer(host="127.0.0.1", port=8097, verbose=False)
    try:
        studio = HumanStudio(
            server=server,
            data_root=tmp_path / "data",
            generator=np.random.default_rng(0),
        )

        studio.load_model("smpl", gender="neutral")
        assert studio.status.startswith("smpl_neutral loaded")
    finally:
        server.stop()
