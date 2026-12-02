"""Segment tab: vertices painted into named parts.

The tab paints vertices into parts, saves and loads segmentations and builds the part
bodies.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any, final

import numpy as np
import torch
from better_robot.viewer.tools import vertices_in_sphere

from better_human.core import linear_blend_skinning
from better_human.mass import PartTopology, part_inertias
from better_human.studio import persistence

if TYPE_CHECKING:
    from pathlib import Path

    from better_human.studio.app import HumanStudio
    from better_human.studio.state import StudioSession

_UNASSIGNED = "(unassigned)"


@final
class SegmentEditor:
    """Owner of the Segment tab.

    It paints through `paint` (a sphere brush) and `assign` (a marquee). `locked` wraps
    each control's callback as the studio runs it, `on_status` shows a message on the
    studio's status line and `start_marquee` arms its rectangle selection.
    """

    def __init__(
        self,
        studio: HumanStudio,
        *,
        locked: Callable[[Callable[[Any], None]], Callable[..., None]],
        on_status: Callable[[str], None],
        start_marquee: Callable[[], None],
    ) -> None:
        self.studio = studio
        self.locked, self.on_status, self.start_marquee = (
            locked,
            on_status,
            start_marquee,
        )
        self.painting = False
        self.part = _UNASSIGNED

    @property
    def session(self) -> StudioSession:
        """The studio's current session."""
        return self.studio.session

    def build(self, sidebar: Any) -> None:
        """Add the Segment section to the viewer's sidebar.

        Args:
            sidebar: The viewer's `Sidebar`.
        """
        locked, gui = self.locked, sidebar.gui

        # The paint target, which the new dropdown shows, and a field to add a part.
        self.part = _UNASSIGNED
        self.part_dropdown = sidebar.dropdown(
            "Segment",
            "Part",
            options=self._options(),
            value=_UNASSIGNED,
            on_change=locked(self._set_part),
        )
        with sidebar.section("Segment"):
            self.new_part = gui.add_text("New part", initial_value="")
        on_add = locked(lambda _=None: self.add_part(self.new_part.value))
        sidebar.button("Segment", "Add part", on_click=on_add)

        # Paint with a sphere brush of the chosen radius.
        on_paint = locked(lambda value: self.set_painting(bool(value)))
        self.paint_toggle = sidebar.checkbox(
            "Segment",
            "Paint (click mesh)",
            value=False,
            on_change=on_paint,
        )
        with sidebar.section("Segment"):
            self.brush = gui.add_slider(
                "Brush radius", min=0.005, max=0.2, step=0.005, initial_value=0.03
            )

        # Or select vertices with a marquee.
        on_marquee = locked(lambda _=None: self.start_marquee())
        sidebar.button("Segment", "Marquee select", on_click=on_marquee)

        # Save and load segmentations, and build the part bodies into a mass table.
        with sidebar.section("Segment"):
            self.saved = gui.add_dropdown("Saved", options=self._saved_options())
            self.save_name = gui.add_text("Save as", initial_value="custom")
        for label, action in (
            ("Save segmentation", lambda: self.save(self.save_name.value)),
            ("Load segmentation", lambda: self.load(self.saved.value)),
            ("Load built-in", self.load_builtin),
            ("Reset to skinning", self.session.reset_segmentation),
            ("Build bodies", self.build_bodies),
        ):
            on_click = locked(lambda _=None, action=action: action())
            sidebar.button("Segment", label, on_click=on_click)
        with sidebar.section("Segment"):
            self.mass_table = gui.add_markdown("")

    def _set_part(self, part: str) -> None:
        self.part = part

    def _options(self) -> tuple[str, ...]:
        return (_UNASSIGNED, *self.session.part_names)

    def _directory(self) -> Path:
        return self.studio.paths.segmentation_dir(self.session.model_key)

    def _saved_options(self) -> tuple[str, ...]:
        saved = persistence.list_saved(self._directory())
        return tuple(saved) or ("(none)",)

    def refresh(self) -> None:
        """Re-sync the dropdowns after a body or segmentation change.

        A paint target that the parts lost becomes unassigned, and the Part dropdown
        shows the paint target.
        """
        if self.part not in self.session.part_names:
            self.part = _UNASSIGNED
        self.part_dropdown.options = self._options()
        self.studio.sidebar.set_value("Segment", "Part", value=self.part)
        self.saved.options = self._saved_options()

    def set_painting(
        self,
        enabled: bool,  # noqa: FBT001 - the switch is the main operand
    ) -> None:
        """Enter or leave sphere-brush painting.

        The mode excludes the other click modes.

        Args:
            enabled: Whether to start painting.
        """
        self.painting = enabled
        if enabled:
            self.studio.set_mode("segment")
        elif self.studio.mode == "segment":
            self.studio.set_mode("pose")

    def add_part(self, name: str) -> None:
        """Append an empty part and make it the paint target.

        An empty or taken name only shows a message on the status line.

        Args:
            name: The part's name, stripped of surrounding whitespace.
        """
        name = name.strip()
        if not name or name in self.session.part_names:
            self.on_status(f"part name {name!r} is empty or taken")
            return

        self.session.set_segmentation(
            (*self.session.part_names, name), self.session.part_ids
        )
        self.part = name
        self.refresh()

    def paint(self, center: np.ndarray) -> None:
        """Assign the vertices near a point to the active part.

        Near means within the brush radius.

        Args:
            center: (3,) center of the brush.
        """
        vertices = self.session.vertices.detach().cpu().numpy()
        ids = vertices_in_sphere(vertices, center, radius=float(self.brush.value))
        self.assign(ids)

    def assign(self, vertex_ids: np.ndarray) -> None:
        """Assign vertices to the active part.

        The edit overlay then marks the part's vertices. The unassigned part stores the
        label -1, and the overlay then marks nothing.

        Args:
            vertex_ids: (n,) vertex indices.
        """
        label = (
            -1 if self.part == _UNASSIGNED else self.session.part_names.index(self.part)
        )
        part_ids = self.session.part_ids.clone()
        part_ids[torch.as_tensor(np.asarray(vertex_ids), dtype=torch.long)] = label
        self.session.set_segmentation(self.session.part_names, part_ids)

        part_vertices = (
            np.flatnonzero(part_ids.cpu().numpy() == label) if label >= 0 else []
        )
        self.studio.layers.set_edit_vertices(part_vertices)

    def _as_parts(self) -> dict[str, list[int]]:
        ids = self.session.part_ids
        parts = {
            name: torch.nonzero(ids == k).flatten().tolist()
            for k, name in enumerate(self.session.part_names)
        }
        return {name: vertices for name, vertices in parts.items() if vertices}

    def _apply(self, parts: dict[str, list[int]], *, source: str) -> None:
        persistence.check_vertex_ids(
            (vertex for ids in parts.values() for vertex in ids),
            self.session.vertices.shape[0],
            source=source,
        )

        part_ids = torch.full((self.session.vertices.shape[0],), -1, dtype=torch.long)
        for k, vertices in enumerate(parts.values()):
            part_ids[torch.as_tensor(vertices, dtype=torch.long)] = k
        self.session.set_segmentation(tuple(parts), part_ids)
        self.refresh()

    def save(self, name: str) -> None:
        """Write the current segmentation under a name.

        The file is `<data>/segmentations/<model_key>/<name>.json`.

        Args:
            name: One file name.

        Raises:
            ArgumentError: A name that is not one file name.
        """
        path = persistence.saved_path(self._directory(), name)
        persistence.write_segmentation(path, self._as_parts())
        self.refresh()
        self.on_status(f"saved segmentation {path}")

    def load(self, name: str) -> None:
        """Load a saved segmentation by name.

        A name with no saved file only shows a message on the status line.

        Args:
            name: The saved file's name, without `.json`.

        Raises:
            ArgumentError: A vertex id outside the mesh.
        """
        saved = persistence.list_saved(self._directory())
        path = saved.get(name)
        if path is None:
            self.on_status(f"no saved segmentation {name!r}")
            return
        self._apply(persistence.read_segmentation(path), source=str(path))

    def load_builtin(self) -> None:
        """Load the shipped vertex segmentation of SMPL or SMPL-X."""
        family = self.studio.family
        self._apply(
            persistence.builtin_segmentation(family),
            source=f"built-in segmentation {family!r}",
        )

    def build_bodies(self) -> list[tuple[str, float]]:
        """Close each part mesh, integrate its mass and fill the mass table.

        The density is the session's. The masses use the mesh that `HumanModel.bake`
        integrates: the rest mesh skinned to the neutral configuration
        (`model.q_neutral`, no corrective), with authored caps at the part joints there.

        Returns:
            (part, kg) of each part, then ("total", kg).
        """
        session, num_parts = self.session, len(self.session.part_names)
        body, identity = session.body, session.identity

        # The mesh the bake integrates.
        neutral = identity.forward(identity.model.q_neutral)
        vertices = linear_blend_skinning(
            identity.rest_vertices, neutral.skin_affines, weights=body.skin_matrix
        ).detach()

        # The parts and their frames: the body's own parts while the segmentation is
        # theirs, else the painted parts with centroid caps.
        authored = body.part_topology is not None and num_parts == body.spec.parts.count

        if authored and torch.equal(
            torch.as_tensor(session.part_ids).to(body.spec.parts.ids),
            body.spec.parts.ids,
        ):
            # The body's own (possibly authored, closed) parts in their frames: the
            # masses of the bake.
            topology = body.part_topology
            part_poses = neutral.kinematics.joint_poses.index_select(
                -2, body.part_joint_ids
            ).detach()
        else:
            topology = PartTopology.from_part_ids(
                body.spec.faces, session.part_ids, num_parts=num_parts
            )
            # Centroid caps: a position only moves the part frame.
            part_poses = vertices.new_zeros(num_parts, 3)

        # One density per part. A density of another size gives each part its mean.
        density = session.body.density
        if density.numel() != num_parts:
            density = density.mean().expand(num_parts)
        inertias = part_inertias(
            vertices, part_poses, topology=topology, density=density, check_mesh=True
        )

        # The mass table: a row per part, then the total.
        masses = inertias[:, 0].tolist()
        rows = [
            *zip(session.part_names, masses, strict=True),
            ("total", float(sum(masses))),
        ]
        table = "\n".join(f"| {name} | {mass:.2f} |" for name, mass in rows)
        self.mass_table.content = f"| part | kg |\n|---|---|\n{table}"
        self.on_status(f"built {num_parts} part bodies, total {rows[-1][1]:.2f} kg")
        return rows
