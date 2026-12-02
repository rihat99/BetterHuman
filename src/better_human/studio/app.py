"""`HumanStudio`, an interactive body editor on `better_robot.Viewer`."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, final

import numpy as np
import torch
from better_robot import Viewer
from better_robot.exceptions import ArgumentError, BetterRobotError, UnknownNameError
from better_robot.viewer.tools import (
    CameraFrustum,
    nearest_on_ray,
    ray_hit,
    vertices_in_rect,
)

import better_human as bh
from better_human.studio import persistence
from better_human.studio.frames_editor import FramesEditor
from better_human.studio.gizmo import GizmoController
from better_human.studio.layers import StudioLayers
from better_human.studio.segment_editor import SegmentEditor
from better_human.studio.state import FrameEntry, StudioSession
from better_human.viz import HUMAN_THEME

if TYPE_CHECKING:
    from viser import SceneClickEvent, SceneRectSelectEvent

# Mesh opacity factor while a joint is selected.
_DIM = 0.35
# The Model section's choices.
_FAMILIES = ("smpl", "smplx", "mhr")
_GENDERS = ("neutral", "male", "female")
_MHR_LODS = 7
# The sidebar sections a body swap builds again, in their order (Status and Model
# stay).
_BODY_SECTIONS = ("Display", "Body", "Pose", "Segment", "Frames")


def _family(name: str) -> str:
    """Return a family name in lower case.

    Args:
        name: Family name, in any case.

    Raises:
        UnknownNameError: A family the studio does not edit.
    """
    family = name.lower()
    if family not in _FAMILIES:
        raise UnknownNameError("studio family", name, valid=list(_FAMILIES))
    return family


@final
class HumanStudio:
    """Browser app to pose, shape, segment and frame-edit one body family.

    The click modes are "pose" (pick a joint, drag its gizmo), "segment" (sphere-brush
    painting) and "frames" (add a frame on the nearest vertex). A script drives the
    studio through `load_model`, `select_joint`, `set_mode`, `save_pose`, `load_pose`
    and `run`. The other methods are the callbacks of its controls.

    Args:
        data_root: The directory the studio reads and writes its segmentations, frame
            sets and poses in. The weights come from `better_human.io.models_dir()`.
        family: "smpl", "smplx" or "mhr".
        gender: Gender of an SMPL-family body.
        lod: Level of detail of an MHR body.
        port: Port to serve on. None takes the viewer's default, 8080.
        host: Address to listen on. None takes the viewer's default, 127.0.0.1.
        generator: Draws the random shapes.
        density: The body's density at start and after a family switch: a table
            name (the library's default, "Dempster") or kg/m^3.
        server: A viser-compatible server to use instead (tests).

    Raises:
        UnknownNameError: Another family.
    """

    def __init__(
        self,
        *,
        data_root: str | Path,
        family: str = "smpl",
        gender: str = "neutral",
        lod: int = 1,
        port: int | None = None,
        host: str | None = None,
        generator: np.random.Generator,
        density: str | float = "Dempster",
        server: Any = None,
    ) -> None:
        self.family, self.gender, self.lod = _family(family), gender, lod
        self.generator = generator
        self.density, self._start_density, self.opacity = density, density, 1.0
        # The density dropdown's uniform entry.
        self._uniform_density = 1000.0 if isinstance(density, str) else float(density)
        root = Path(data_root).expanduser()
        self.paths = persistence.StudioPaths(root)
        self.mode = "pose"
        self.status = ""

        # The body, its session and the viewer.
        started = time.perf_counter()
        body = self._load_body()
        self.session = StudioSession(body, self._key(), self._default_frames(body))
        self.viewer = Viewer(
            host=host, port=port, theme=HUMAN_THEME, ground=False, server=server
        )
        self.sidebar = self.viewer.sidebar

        # The scene and the joint gizmo.
        self.layers = StudioLayers(self.viewer, self.session, theme=self.viewer.theme)
        self.gizmo = GizmoController(
            self.viewer, self.session, on_status=self._set_status
        )

        # The editors of the Segment and Frames tabs.
        self.segment = SegmentEditor(
            self,
            locked=self._locked,
            on_status=self._set_status,
            start_marquee=self._start_marquee,
        )
        self.frames = FramesEditor(
            self, locked=self._locked, on_status=self._set_status
        )

        # Follow the session, build the sidebar and take scene clicks.
        self.session.subscribe(self._on_change)
        self._build_sidebar()
        self.viewer.on_pointer("click", self._locked(self._on_click))
        self._set_status(
            f"{self._key()} loaded in {time.perf_counter() - started:.1f}s"
        )

    def __repr__(self) -> str:
        return f"HumanStudio({self._key()}, mode={self.mode})"

    def _key(self) -> str:
        if self.family == "mhr":
            return persistence.model_key("mhr", lod=self.lod)
        return persistence.model_key(self.family, gender=self.gender)

    def _load_body(self) -> bh.HumanModel:
        if self.family == "mhr":
            spec = bh.families.mhr(lod=self.lod)
        elif self.family == "smplx":
            spec = bh.families.smplx(gender=self.gender)
        else:
            spec = bh.families.smpl(gender=self.gender)
        return bh.HumanModel.from_spec(spec, density=self.density)

    @staticmethod
    def _default_frames(body: bh.HumanModel) -> dict[str, FrameEntry]:
        frames = body.contact_frames
        if frames is None:
            return {}
        return {
            name: FrameEntry(int(vertex))
            for name, vertex in zip(frames.names, frames.vertex_ids, strict=True)
        }

    def _build_sidebar(self) -> None:
        # Status and Model stay for the whole run. The sections after them depend on
        # the body (_build_body_sections).
        sidebar, gui, locked = self.sidebar, self.sidebar.gui, self._locked

        # Status: the status line, the selection and the reset buttons.
        with sidebar.section("Status"):
            self.status_text = gui.add_markdown("")
            self.selection_text = gui.add_markdown("")
        on_reset_pose = locked(lambda _=None: self.session.reset_pose())
        sidebar.button("Status", "Reset pose", on_click=on_reset_pose)
        on_deselect_joint = locked(lambda _=None: self.select_joint(None))
        sidebar.button("Status", "Deselect joint", on_click=on_deselect_joint)
        on_deselect_frame = locked(lambda _=None: self._deselect_frame())
        sidebar.button("Status", "Deselect frame", on_click=on_deselect_frame)

        # Model: the body to load.
        self.family_input = sidebar.dropdown(
            "Model",
            "Family",
            options=_FAMILIES,
            value=self.family,
            on_change=locked(self._sync_model_inputs),
        )

        with sidebar.section("Model"):
            self.gender_input = gui.add_dropdown(
                "Gender",
                options=_GENDERS,
                initial_value=self.gender,
                disabled=self.family == "mhr",
            )

            self.lod_input = gui.add_slider(
                "LOD",
                min=0,
                max=_MHR_LODS - 1,
                step=1,
                initial_value=self.lod,
                disabled=self.family != "mhr",
            )

        on_load = locked(
            lambda _=None: self.load_model(
                self.family_input.value,
                gender=self.gender_input.value,
                lod=int(self.lod_input.value),
            )
        )
        sidebar.button("Model", "Load", on_click=on_load)

        self._build_body_sections()
        self._show_selection()

    def _build_body_sections(self) -> None:
        sidebar = self.sidebar
        gui = self.sidebar.gui
        layers = self.layers
        locked = self._locked

        # Display: the colour mode, the opacity, the joint radius and the explode
        # factor.
        sidebar.dropdown(
            "Display",
            "Colour",
            options=("skin", "segmentation", "parts"),
            value=layers.mode,
            on_change=locked(layers.set_mode),
        )

        on_opacity = locked(lambda value: self._set_opacity(float(value)))
        sidebar.slider(
            "Display",
            "Opacity",
            low=0.1,
            high=1.0,
            step=0.05,
            value=self.opacity,
            on_change=on_opacity,
        )

        on_radius = locked(lambda value: layers.set_radius(float(value)))
        sidebar.slider(
            "Display",
            "Joint radius",
            low=0.005,
            high=0.05,
            step=0.005,
            value=layers.radius,
            on_change=on_radius,
        )

        on_explode = locked(lambda value: layers.set_explode(float(value)))
        sidebar.slider(
            "Display",
            "Explode",
            low=0.0,
            high=1.0,
            step=0.05,
            value=layers.explode,
            on_change=on_explode,
        )

        # Body: up to ten sliders per identity group, with reset and random buttons.
        self.shape_sliders: dict[str, list[Any]] = {}

        for group, width in self.session.body.spec.identity_groups.items():
            self.shape_sliders[group] = [
                sidebar.slider(
                    "Body",
                    f"{group}[{k}]",
                    low=-5.0,
                    high=5.0,
                    step=0.05,
                    value=0.0,
                    on_change=locked(lambda _, group=group: self._apply_shape(group)),
                )
                for k in range(min(width, 10))
            ]

            on_reset = locked(lambda _=None, g=group: self._reset_shape(g))
            sidebar.button("Body", f"Reset {group}", on_click=on_reset)
            on_random = locked(lambda _=None, g=group: self._random_shape(g))
            sidebar.button("Body", f"Random {group}", on_click=on_random)

        # Body: the density, a table or a uniform value, applied by a reload.
        tables = tuple(self.session.body.spec.parts.density_tables)
        with sidebar.section("Body"):
            if tables:
                self._uniform = f"uniform {self._uniform_density:g} kg/m^3"
                start = self.density if self.density in tables else self._uniform

                self.density_input = gui.add_dropdown(
                    "Density table",
                    options=(self._uniform, *tables),
                    initial_value=start,
                )
            else:
                self.density_input = gui.add_number(
                    "Density (kg/m^3)", initial_value=self._uniform_density
                )

        on_density = locked(lambda _=None: self._reload(self._chosen_density()))
        sidebar.button("Body", "Apply density", on_click=on_density)
        with sidebar.section("Body"):
            self.mass_text = gui.add_markdown("")

        # Pose: save and load named poses.
        with sidebar.section("Pose"):
            self.pose_name = gui.add_text("Pose name", initial_value="pose")
            self.saved_poses = gui.add_dropdown(
                "Saved poses", options=self._pose_options()
            )
        on_save_pose = locked(lambda _=None: self.save_pose(self.pose_name.value))
        sidebar.button("Pose", "Save pose", on_click=on_save_pose)
        on_load_pose = locked(lambda _=None: self.load_pose(self.saved_poses.value))
        sidebar.button("Pose", "Load pose", on_click=on_load_pose)

        # The Segment and Frames tabs, and the mass the Body section shows.
        self.segment.build(sidebar)
        self.frames.build(sidebar)
        self._update_mass()

    def _locked(self, callback: Callable[[Any], None]) -> Callable[..., None]:
        """Wrap a sidebar or scene callback to run under both locks.

        The wrapper runs the callback under the viewer's lock and `session.lock` and
        shows a refused edit on the status line. It takes the control's value, the
        scene event, or nothing (a button). A `BetterRobotError` (a file of another
        format, data authored on another body, parts that do not close) is the user's
        to fix, so the app shows its message instead of stopping the callback thread.
        Any other exception propagates.
        """

        def run(argument: Any = None) -> None:
            with self.viewer.lock, self.session.lock:
                try:
                    callback(argument)
                except BetterRobotError as error:
                    self._set_status(f"{type(error).__name__}: {error}")

        return run

    def _sync_model_inputs(self, family: str) -> None:
        mhr = family == "mhr"
        self.gender_input.disabled, self.lod_input.disabled = mhr, not mhr

    def load_model(self, family: str, *, gender: str = "neutral", lod: int = 1) -> None:
        """Switch to another body and rebuild the sections that depend on it.

        Args:
            family: "smpl", "smplx" or "mhr", in any case.
            gender: Gender of an SMPL-family body.
            lod: Level of detail of an MHR body.

        Raises:
            UnknownNameError: Another family.
        """
        started = time.perf_counter()
        family = _family(family)
        self.set_mode("pose")
        self.family, self.gender, self.lod = family, gender, lod
        self.density = self._start_density

        body = self._load_body()
        self.session.load_body(body, self._key(), self._default_frames(body))
        # Frame names belong to the previous model.
        self.frames.active = None

        for section in _BODY_SECTIONS:
            self.sidebar.remove(section)
        self._build_body_sections()
        self._set_status(
            f"{self._key()} loaded in {time.perf_counter() - started:.1f}s"
        )

    def _set_status(self, message: str) -> None:
        """Show a message on the status line."""
        self.status = message
        self.status_text.content = message
        # The frames editor reports every frame selection through this line, so the
        # selection label follows it here.
        self._show_selection()

    def _show_selection(self) -> None:
        detail = self.gender if self.family != "mhr" else f"lod {self.lod}"
        model = f"{self.family} {detail}"
        joint = self.gizmo.joint
        joint_name = "—" if joint is None else self.session.body.spec.joint_names[joint]
        frame = (
            self.frames.active if self.frames.active in self.session.frame_set else "—"
        )
        self.selection_text.content = f"{model} · joint: {joint_name} · frame: {frame}"

    def _deselect_frame(self) -> None:
        """Drop the active frame of the Frames section and its vertex highlight.

        Deleting a frame does the same.
        """
        self.frames.active = None
        self.layers.set_edit_vertices([])
        self._show_selection()

    def set_mode(self, mode: str) -> None:
        """Switch the click mode.

        Entering an edit mode drops the gizmo.

        Args:
            mode: "pose", "segment" or "frames".
        """
        self.mode = mode
        if mode != "pose":
            self.select_joint(None)

        # Leave the other edit modes and clear their checkboxes.
        if mode != "segment" and self.segment.painting:
            self.segment.painting = False
            self.sidebar.set_value("Segment", "Paint (click mesh)", value=False)
        if mode != "frames" and self.frames.adding:
            self.frames.adding = False
            self.sidebar.set_value("Frames", "Add frames (click mesh)", value=False)

    def select_joint(self, joint: int | None) -> None:
        """Attach the gizmo to a joint and highlight its sphere.

        Args:
            joint: Native joint index, or None to clear both.
        """
        self.gizmo.select(joint)
        self.layers.set_highlight(joint)
        # Dim the mesh while a joint is selected.
        self.layers.set_opacity(self.opacity if joint is None else self.opacity * _DIM)
        self._show_selection()

    def _set_opacity(self, opacity: float) -> None:
        """Set the mesh opacity that the user chose.

        It stays dimmed while a joint is selected.
        """
        self.opacity = opacity
        self.layers.set_opacity(opacity if self.gizmo.joint is None else opacity * _DIM)

    def _pick_joint(self, origin: np.ndarray, direction: np.ndarray) -> int | None:
        """Return the nearest joint, along the ray, whose sphere the ray crosses.

        The sphere's radius is `layers.radius`.
        """
        translations = self.session.state.joint_translations.detach().reshape(-1, 3)
        joints = translations.cpu().numpy()
        return nearest_on_ray(
            joints, origin, direction=direction, radius=self.layers.radius
        )

    def _pick_frame(self, origin: np.ndarray, direction: np.ndarray) -> str | None:
        """Return the nearest frame, along the ray, whose vertex lies near the ray.

        Near means within `layers.radius`.
        """
        names = list(self.session.frame_set)
        if not names:
            return None

        vertices = self.session.vertices.detach().cpu().numpy()
        points = vertices[[self.session.frame_set[name].vertex for name in names]]
        index = nearest_on_ray(
            points, origin, direction=direction, radius=self.layers.radius
        )
        return None if index is None else names[index]

    def _on_click(self, event: SceneClickEvent) -> None:
        """Dispatch a scene click to the active mode.

        The click's ray is `event.ray_origin` and `event.ray_direction`.
        """
        if event.ray_origin is None or event.ray_direction is None:
            return
        origin = np.asarray(event.ray_origin, float)
        direction = np.asarray(event.ray_direction, float)

        # In pose mode a joint or a frame on the ray wins over the mesh.
        if self.mode == "pose":
            joint = self._pick_joint(origin, direction)
            if joint is not None:
                self.select_joint(joint)
                return
            frame = self._pick_frame(origin, direction)
            if frame is not None:
                self.frames.select_frame(frame)
                return

        # Otherwise the click acts on the mesh point it hits.
        vertices = self.session.vertices.detach().cpu().numpy()
        faces = self.session.body.spec.faces.cpu().numpy()
        hit = ray_hit(origin, direction, vertices=vertices, faces=faces)
        if hit is None:
            return

        point, face = hit
        if self.mode == "segment":
            self.segment.paint(point)
        elif self.mode == "frames":
            self.frames.add_at(point)
        else:
            # Select the strongest skin joint of the hit face's first vertex.
            vertex_joints = self.session.vertex_native_joints
            nearest = int(self.session.body.spec.faces[face, 0])
            self.select_joint(int(vertex_joints[nearest]))

    def _start_marquee(self) -> None:
        """Arm one rectangle selection for the active segment part.

        The selection assigns the enclosed vertices to that part.
        """

        def _on_rect(event: SceneRectSelectEvent) -> None:
            self.viewer.clear_pointer()
            camera = CameraFrustum.from_camera(event.client.camera)
            vertices = self.session.vertices.detach().cpu().numpy()
            ids = vertices_in_rect(
                vertices,
                camera,
                rect_min=np.asarray(event.screen_min, float),
                rect_max=np.asarray(event.screen_max, float),
            )
            self.segment.assign(ids)

            # One rectangle only: clicks take the pointer back.
            self.viewer.on_pointer("click", self._locked(self._on_click))

        self.viewer.clear_pointer()
        self.viewer.on_pointer("rect-select", self._locked(_on_rect))
        self._set_status("drag a rectangle to select vertices")

    def _apply_shape(self, group: str) -> None:
        """Push a group's sliders into the session, which re-bakes the identity."""
        width = self.session.body.spec.identity_groups[group]

        # A group wider than its sliders gets zeros for the rest.
        slider_values = [float(slider.value) for slider in self.shape_sliders[group]]
        values = slider_values + [0.0] * width
        coefficients = self.session.shape_tensor(group, values[:width])
        self.session.set_shape(**{group: coefficients})

    def _set_sliders(self, group: str, values: list[float]) -> None:
        """Show values on the sliders of a group, then apply them once.

        Setting the sliders runs none of their callbacks.
        """
        for k, value in enumerate(values):
            self.sidebar.set_value("Body", f"{group}[{k}]", value=value)
        self._apply_shape(group)

    def _reset_shape(self, group: str) -> None:
        """Zero the sliders and coefficients of a group."""
        self._set_sliders(group, [0.0] * len(self.shape_sliders[group]))

    def _random_shape(self, group: str) -> None:
        """Draw the sliders of a group from N(0, 1)."""
        values = [
            round(float(self.generator.normal()), 2) for _ in self.shape_sliders[group]
        ]
        self._set_sliders(group, values)

    def _chosen_density(self) -> float | str:
        """Return the density control's value, in kg/m^3 or as a table name.

        The value is a table name when the body has density tables and one of them is
        chosen, else a density in kg/m^3.
        """
        value = self.density_input.value
        if not self.session.body.spec.parts.density_tables:
            return float(value)
        return self._uniform_density if value == self._uniform else value

    def _pose_options(self) -> tuple[str, ...]:
        pose_dir = self.paths.pose_dir(self.session.model_key)
        return tuple(persistence.list_saved(pose_dir)) or ("(none)",)

    def save_pose(self, name: str) -> Path:
        """Save `q` to `<data>/poses/<model_key>/<name>.json`.

        Args:
            name: One file name.

        Returns:
            The path of the saved file.

        Raises:
            ArgumentError: A name that is not one file name.
        """
        path = persistence.saved_path(self.paths.pose_dir(self.session.model_key), name)
        model = self.session.identity.model
        q = tuple(self.session.q.tolist())
        pose = persistence.Pose(joint_names=model.joint_names, q=q)
        persistence.write_pose(path, pose)

        self.saved_poses.options = self._pose_options()
        self.saved_poses.value = name
        self._set_status(f"saved pose {path}")
        return path

    def load_pose(self, name: str) -> None:
        """Load a saved pose by name.

        A name with no saved file only shows a message on the status line.

        Args:
            name: The saved file's name, without `.json`.

        Raises:
            ArgumentError: A name that is not one file name, or a pose that follows
                other joints or holds another number of values than the model.
            FormatError: A file that is not a pose file of this format.
        """
        path = persistence.saved_path(self.paths.pose_dir(self.session.model_key), name)
        if not path.is_file():
            self._set_status(f"no saved pose {name!r}")
            return

        # The pose must fit this model.
        pose = persistence.read_pose(path)
        model = self.session.identity.model
        if pose.joint_names != model.joint_names:
            raise ArgumentError(
                f"{path}: the pose follows other joints than the "
                f"{self.session.model_key} model's; load a pose saved on it"
            )

        if len(pose.q) != model.nq:
            raise ArgumentError(
                f"{path}: the pose holds {len(pose.q)} values of q, the "
                f"{self.session.model_key} model takes nq={model.nq}; "
                "re-save it in the studio"
            )

        self.session.set_q(torch.tensor(pose.q))

    def _reload(self, density: float | str) -> None:
        """Reload the body at a new density.

        The new body keeps the shape that the sliders show, the segmentation, the pose
        and the frames.
        """
        self.density = density
        session = self.session
        q = session.q.clone()
        frames = dict(session.frame_set)
        shape = dict(session.shape)
        names, part_ids = session.part_names, session.part_ids

        session.load_body(self._load_body(), self._key(), frames)
        session.set_shape(**shape)
        session.set_segmentation(names, part_ids)
        session.set_q(q)

    def _on_change(self, kind: str) -> None:
        if kind in ("body", "shape"):
            self._update_mass()
        if kind in ("body", "segmentation"):
            self.segment.refresh()
        if kind in ("body", "frames"):
            self.frames.refresh()
            self._show_selection()

    def _update_mass(self) -> None:
        mass = self.session.total_mass
        self.mass_text.content = (
            "mass: n/a" if mass is None else f"mass: {float(mass):.2f} kg"
        )

    def run(self) -> None:
        """Print the address to open and serve the page until interrupted."""
        # The one line a user needs: where to open the page.
        print(f"HumanStudio at {self.viewer.url}")  # noqa: T201
        self.viewer.serve()
