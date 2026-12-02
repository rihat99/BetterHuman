"""The three objects of a body: `HumanModel`, `Identity` and `HumanState`.

`HumanModel` is a body family ready to bake. `Identity` is one subject baked from it,
and `HumanState` is one posed batch of that subject.

All three are frozen and compare by identity (`eq=False`), because they hold tensors,
whose `==` is elementwise. Their mapping fields are read-only copies
(`MappingProxyType`).

Memos. `HumanState` computes `joint_transforms`, `skin_affines`, `corrective_features`
and `vertices` on first use and keeps them in `_memo`. The key is the output, the
inference mode and the grad mode:
`"<key>/<torch.is_inference_mode_enabled()>/<torch.is_grad_enabled()>"`. So a value
computed under `no_grad` never serves a grad-enabled caller, and an inference tensor
never serves a caller outside `inference_mode`.

`Identity` keeps the contact-frame placements of each frame set in
`_frame_placements`, keyed by the frames as given and the same two modes. Every pose
of the identity reuses them (`HumanState.contact_frame_poses`). Each memo is read and
written only by its own class.

Dynamo cannot trace the inference-mode check. Under `torch.compile` a state's outputs
are therefore traced, not memoised. The placements are keyed as outside
`inference_mode`: a miss computes them eagerly outside it and stores them, so a later
compiled call, or an eager call outside `inference_mode`, reuses them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import final
from numbers import Real

import torch
from better_robot import KinematicState, Model, forward_kinematics
from better_robot.exceptions import ArgumentError, ShapeError, UnknownNameError
from better_robot.lie import se3, so3
from better_robot.lie.checks import check_broadcast, check_tensor

from better_human.mass import PartTopology, part_densities, part_inertias

from .contact_frames import ContactFrames, _frame_local_placements, _resolve_parents
from .skinning import blend_shapes, linear_blend_skinning, skin_affines
from .rig import RigBake
from .spec import FamilySpec, _read_only

Tensors = Mapping[str, torch.Tensor]


@final
@dataclass(frozen=True, eq=False)
class HumanModel:
    """A body family, ready to bake subjects.

    It holds the BetterRobot model and what skinning, segmentation, mass and contact
    frames need on every bake. Build it with `from_spec` or `better_human.load`; the
    dtype and device are the spec's.

    Attributes:
        model: The BetterRobot model at zero identity, contact frames attached.
        skin_matrix: (V, J) dense skin weights.
        joint_ids: (J,) BetterRobot joint id of each native joint.
        part_body_ids: (P,) BetterRobot body id that carries each part.
        part_joint_ids: (P,) BetterRobot joint id of each part's joint
            (`spec.parts.joints`).
        density: () or (P,) density in kg/m³, or None when the baked models carry
            no inertias.
        part_topology: The closed part meshes for the inertias; None without
            density.
        contact_frames: The frames attached to the model, or None.
        stream_joint_bases: (J, 3, n) joint motion of each stream group, by group
            name. A group that moves no joint is absent.
    """

    spec: FamilySpec
    model: Model
    skin_matrix: torch.Tensor
    joint_ids: torch.Tensor
    part_body_ids: torch.Tensor
    part_joint_ids: torch.Tensor
    density: torch.Tensor | None
    part_topology: PartTopology | None
    contact_frames: ContactFrames | None
    stream_joint_bases: Tensors

    def __post_init__(self) -> None:
        if (self.density is None) != (self.part_topology is None):
            raise ArgumentError(
                "HumanModel: density and part_topology are both None or both set; "
                "build it with HumanModel.from_spec"
            )
        read_only = _read_only(self.stream_joint_bases)
        object.__setattr__(self, "stream_joint_bases", read_only)

    @classmethod
    def from_spec(
        cls,
        spec: FamilySpec,
        *,
        density: str | float | torch.Tensor | None = "Dempster",
        contact_frames: Mapping[str, tuple[int, str | None]] | None = None,
        stream_joints: bool = True,
    ) -> HumanModel:
        """Build the model of a body family.

        Every input is computed from `spec` first, and the record is built once.

        Args:
            density: A density table name, a density in kg/m³, or None for no
                inertias. The table `"Dempster"` puts each part at its category's
                density, from `spec.parts`. A density is a float or a () or (P,)
                tensor on the spec's dtype and device.
            contact_frames: Frames as `name -> (vertex_id, parent joint name or
                None)`; `better_human.io.read_frame_set` reads them from a file.
                Each becomes an operational frame of the model, re-placed on every
                bake.
            stream_joints: If False, stream groups (expression) move vertices but
                not joints: faster, and slightly off upstream.

        Raises:
            UnknownNameError: An unknown density table or category.
            ArgumentError: Parts without a category (the message names them), a
                density that is not finite and positive, or a degenerate part mesh.
            DtypeMismatchError: A density tensor of another dtype.
            DeviceMismatchError: A density tensor on another device.
        """
        model = spec.rig.build_model(spec, frames=())
        density = None if density is None else _density(density, spec)

        # The zero identity's rest mesh places the contact frames and checks the parts.
        zero = None
        if contact_frames is not None or density is not None:
            exemplar = spec.template_vertices
            zero_groups = _checked_groups({}, spec.identity_groups, exemplar)
            zero = _bake(spec, model, zero_groups)

        frames = None
        if contact_frames is not None:
            model, frames = _attach(spec, contact_frames, zero)

        part_joints = torch.as_tensor(spec.parts.joints, device=spec.device)
        topology = None
        if density is not None:
            closed = spec.parts.closed_faces

            # Close the parts with the family's authored meshes, or from the part
            # ids alone.
            topology = (
                PartTopology.from_closed_faces(
                    closed,
                    reference_vertices=zero.rest_vertices,
                    reference_joints=zero.rest_joint_translations,
                )
                if closed is not None
                else PartTopology.from_part_ids(
                    spec.faces, spec.parts.ids, num_parts=spec.parts.count
                )
            )

            # A bake integrates the parts without reading values (no host sync), so
            # the density and the part meshes are checked once, here, on the zero
            # identity's rest mesh.
            part_inertias(
                zero.rest_vertices,
                zero.rest_joint_translations.index_select(-2, part_joints),
                topology=topology,
                density=density,
                check_mesh=True,
            )

        stream_bases = {}
        if stream_joints:
            for name in spec.stream_bases:
                basis = spec.rig.stream_joint_basis(spec, name)
                if basis is not None:
                    stream_bases[name] = basis

        part_body_ids = [
            model.body_id(spec.joint_names[joint]) for joint in spec.parts.joints
        ]
        joint_ids = spec.rig.joint_ids(spec, model)
        return cls(
            spec=spec,
            model=model,
            skin_matrix=spec.skin_matrix(),
            joint_ids=joint_ids,
            part_body_ids=torch.tensor(
                part_body_ids, dtype=torch.long, device=spec.device
            ),
            part_joint_ids=joint_ids.index_select(0, part_joints),
            density=density,
            part_topology=topology,
            contact_frames=frames,
            stream_joint_bases=stream_bases,
        )

    def bake(self, *, mass: bool = True, **identity: torch.Tensor) -> Identity:
        """Bake one subject, or a batch of subjects, from identity coefficients.

        Args:
            mass: Whether to bake the part inertias. False skips them, which is most
                of a bake's time and memory. The identity's model then carries none,
                as with a body loaded with `density=None`, and `Identity.with_mass`
                adds them later.
            **identity: (..., n) coefficients of each identity group, by group name.
                An omitted group is zero, and the leading dims broadcast.

        Returns:
            The subject's `Identity`.

        Raises:
            UnknownNameError: A group the family does not have.
            ShapeError: Groups whose leading dims do not broadcast.
            ArgumentError: A `mass` that is not a bool.
        """
        if not isinstance(mass, bool):
            raise ArgumentError(f"mass must be bool (True or False), got {mass!r}")

        spec = self.spec
        for name in identity:
            if name not in spec.identity_bases:
                raise UnknownNameError(
                    "identity group",
                    name,
                    valid=list(spec.identity_bases),
                )

        values = _checked_groups(identity, spec.identity_groups, spec.template_vertices)
        bake = _bake(spec, self.model, values)
        model = self.model.with_values(joint_placements=bake.joint_placements)

        # Contact frames, re-placed on this subject's rest mesh.
        if self.contact_frames is not None:
            frames = self.contact_frames
            local = _frame_local_placements(
                bake.rest_vertices,
                bake.rest_joint_translations,
                spec.faces,
                frames.vertex_ids,
                frames.parent_joints,
            )

            # Every other model frame gets the identity placement.
            placements = local.new_zeros((*local.shape[:-2], self.model.nframes, 7))
            placements[..., 6] = 1.0
            frame_ids = torch.as_tensor(frames.frame_ids, device=spec.device)
            placements[..., frame_ids, :] = local
            model = model.with_values(frame_placements=placements)

        baked = Identity(
            human=self,
            values=values,
            rest_vertices=bake.rest_vertices,
            rest_joint_translations=bake.rest_joint_translations,
            inverse_bind_affines=bake.inverse_bind_affines,
            root_offset=bake.root_offset,
            model=model,
        )
        return baked.with_mass() if mass and self.density is not None else baked

    def __repr__(self) -> str:
        spec = self.spec
        return (
            f"HumanModel({spec.name}, vertices={spec.num_vertices}, "
            f"joints={spec.num_joints}, dtype={spec.dtype}, device={spec.device})"
        )


@final
@dataclass(frozen=True, eq=False)
class Identity:
    """One subject, or an identity batch I..., baked by `HumanModel.bake`.

    It holds the subject's rest mesh, rest joints and baked BetterRobot model.

    Attributes:
        human: The model the subject was baked from.
        values: (I..., n) value of each identity group, by group name.
        rest_vertices: (I..., V, 3) rest mesh in the skinning rest frame, with the
            root at the origin.
        rest_joint_translations: (I..., J, 3) native joints in the skinning rest
            frame.
        inverse_bind_affines: (I..., J, 3, 4) map from the rest frame into each
            joint's frame (`RigBake`).
        root_offset: (I..., 3) root position from the native origin;
            `transl + root_offset` places the root.
        model: The BetterRobot model with the placements and contact frames baked,
            and the part inertias when `has_mass`.
        has_mass: Whether `model` carries the part inertias: `bake(mass=True)` of a
            body with a density, or `with_mass`. It is a field, not read from
            `model`, so an `Identity` built by hand whose model carries them passes
            True. `dataclasses.replace` keeps it and `model` as given: a new
            `rest_vertices` leaves the joint placements and inertias of the old
            mesh in `model`, so bake again for those of the new one.
    """

    human: HumanModel
    values: Tensors
    rest_vertices: torch.Tensor
    rest_joint_translations: torch.Tensor
    inverse_bind_affines: torch.Tensor
    root_offset: torch.Tensor
    model: Model

    # init=False: dataclasses.replace (a new rest mesh) starts a fresh memo instead of
    # sharing the old one.
    _frame_placements: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict,
        init=False,
        repr=False,
    )
    has_mass: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", _read_only(self.values))

    def with_mass(self) -> Identity:
        """Return this identity with the part inertias in its model.

        The result equals `bake(mass=True)` of the identity's groups. The parts are
        integrated once, without baking again, and an identity that carries them is
        returned as it is.

        Raises:
            ArgumentError: A body loaded with `density=None`.
        """
        human = self.human
        model = self.model
        if human.density is None or human.part_topology is None:
            raise ArgumentError(
                "with_mass needs a density, and this identity's body was loaded with "
                "density=None. Load it with a density "
                '(the default "Dempster", or kg/m^3).'
            )
        if self.has_mass:
            return self

        # The parts are integrated in the neutral configuration: their frames and the
        # mesh posed there.
        spec = human.spec
        neutral = forward_kinematics(model, model.q_neutral)
        transforms = spec.rig.joint_transforms(spec, model, kinematics=neutral)
        # The affines stay inline, so they are freed before part_inertias runs: as a
        # named local they raised the CUDA memory peak of a bake with mass.
        vertices = linear_blend_skinning(
            self.rest_vertices,
            skin_affines(transforms, self.inverse_bind_affines),
            weights=human.skin_matrix,
        )

        part_poses = neutral.joint_poses.index_select(-2, human.part_joint_ids)
        parts = part_inertias(
            vertices, part_poses, topology=human.part_topology, density=human.density
        )

        # A body that carries no part keeps zero inertia.
        zeros = parts.new_zeros((*parts.shape[:-2], model.nbodies, 10))
        inertias = zeros.index_copy(-2, human.part_body_ids, parts)
        return replace(
            self, model=model.with_values(body_inertias=inertias), has_mass=True
        )

    def forward(self, q: torch.Tensor, streams: Tensors | None = None) -> HumanState:
        """Pose the subject.

        Args:
            q: (B..., nq) configuration. Its batch B... broadcasts with the
                identity's.
            streams: (B..., n) value of each stream group, by group name.

        Returns:
            The posed `HumanState`.

        Raises:
            UnknownNameError: A stream group the family does not have.
        """
        spec = self.human.spec
        streams = dict(streams or {})
        for name in streams:
            if name not in spec.stream_bases:
                raise UnknownNameError(
                    "stream group",
                    name,
                    valid=list(spec.stream_bases),
                )

        streams = _checked_groups(
            streams,
            spec.stream_groups,
            spec.template_vertices,
            require_all=False,
        )

        # Sum the stream blend shapes into vertex offsets. A group that moves joints
        # also adds its joint motion to the rest-joint shift.
        offsets = None
        joint_shift = None
        for name, coefficients in streams.items():
            term = blend_shapes(coefficients, spec.stream_bases[name])
            offsets = term if offsets is None else offsets + term
            basis = self.human.stream_joint_bases.get(name)
            if basis is not None:
                motion = torch.einsum("...n,jcn->...jc", coefficients, basis)
                joint_shift = motion if joint_shift is None else joint_shift + motion

        model = self.model
        rest_joints = self.rest_joint_translations
        root_offset = self.root_offset
        inverse_binds = self.inverse_bind_affines

        # The rest frame keeps the root at the origin. The root's own shift goes into
        # the root offset, and the joints and vertices shift relative to the root.
        if joint_shift is not None:
            root_shift = joint_shift[..., :1, :]
            rest_joints = rest_joints + joint_shift - root_shift
            offsets = offsets - root_shift
            root_offset = root_offset + root_shift[..., 0, :]
            placements = spec.rig.placements_from_rest(
                spec,
                model,
                rest_joint_translations=rest_joints,
            )
            model = model.with_values(joint_placements=placements)

            # A rig whose streams move joints binds each joint at its rest translation
            # (Rig.stream_joint_basis), so the binds move with the joints.
            rotations = inverse_binds[..., :3]
            translations = -(rotations @ rest_joints[..., None])
            rotations = rotations.expand(*translations.shape[:-1], 3)
            inverse_binds = torch.cat((rotations, translations), dim=-1)

        kinematics = forward_kinematics(model, q)
        return HumanState(
            self,
            q,
            streams,
            model,
            kinematics,
            rest_joints,
            inverse_binds,
            root_offset,
            offsets,
        )

    def _contact_placements(
        self,
        frames: Mapping[str, tuple[int, str | None]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the parent joints and local placements of a contact frame set.

        The value is checked and computed once per frame set, grad mode and inference
        mode, for `HumanState.contact_frame_poses`.

        Returns:
            (N,) model joint id that carries each frame, and the (I..., N, 7)
            placement of each frame in that joint.
        """
        # A pose update reuses the placements: the rest mesh, the parents and the
        # check depend on the frames alone. The key holds each vertex id's type, so an
        # entry the check would refuse never matches a checked one.
        entries = tuple(
            (name, type(vertex), vertex, joint)
            for name, (vertex, joint) in frames.items()
        )

        # Dynamo cannot trace the inference-mode check, so a compiled call keys as
        # outside inference_mode, and its miss computes eagerly outside it
        # (_placements): each entry holds inference tensors only if its key says so.
        compiling = torch.compiler.is_compiling()
        inference = not compiling and torch.is_inference_mode_enabled()
        key = (entries, torch.is_grad_enabled(), inference)
        if key not in self._frame_placements:
            self._frame_placements[key] = self._placements(frames, inference=inference)
        return self._frame_placements[key]

    # Eager under compile too: it reads the inference mode and the frame check's ids
    # on the host.
    @torch.compiler.disable
    def _placements(
        self,
        frames: Mapping[str, tuple[int, str | None]],
        *,
        inference: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `_contact_placements`' value in the caller's grad mode.

        It runs outside `inference_mode` unless `inference` is True.
        """
        spec = self.human.spec

        # A compiled call inside inference_mode leaves it here. The grad mode is read
        # first, because leaving inference_mode turns grad mode on.
        leave_inference = torch.is_inference_mode_enabled() and not inference
        grad = torch.is_grad_enabled()
        mode_context = torch.inference_mode(False) if leave_inference else nullcontext()
        grad_context = nullcontext() if grad else torch.no_grad()

        with mode_context, grad_context:
            parents = _resolve_parents(frames, spec.joint_names, spec.parts)
            vertices = [int(vertex) for vertex, _ in frames.values()]
            local = _frame_local_placements(
                self.rest_vertices,
                self.rest_joint_translations,
                spec.faces,
                vertices,
                parents,
            )

            if parents:
                # The rig alone knows which bodies take contact frames: it builds the
                # model that from_spec would, or raises. The first identity of the
                # batch stands for all of them.
                parent_names = [spec.joint_names[parent] for parent in parents]
                first_identity = local[(0,) * (local.dim() - 2)]
                checked_frames = list(zip(frames, parent_names, first_identity))
                spec.rig.build_model(spec, frames=checked_frames)

            ids = torch.as_tensor(parents, dtype=torch.long, device=spec.device)
            return self.human.joint_ids.index_select(0, ids), local

    def __repr__(self) -> str:
        batch = tuple(self.root_offset.shape[:-1])
        return f"Identity({self.human.spec.name}, batch={batch})"


@final
@dataclass(frozen=True, eq=False)
class HumanState:
    """One posed batch of a subject.

    Outputs are computed on first use and memoised. Shapes lead with the execution
    batch.

    Attributes:
        q: The configuration as given.
        streams: (..., n) stream group values as given; an omitted group is absent.
        model: The model the kinematics were computed with. It has per-frame
            placements when streams move joints.
        rest_joint_translations: (..., J, 3) rest joints after the stream joint
            shift.
        inverse_bind_affines: (..., J, 3, 4) the identity's, shifted with the rest
            joints.
        root_offset: (..., 3) root position from the native origin.
        stream_offsets: (..., V, 3) stream vertex offsets, or None without streams.
    """

    identity: Identity
    q: torch.Tensor
    streams: Tensors
    model: Model
    kinematics: KinematicState
    rest_joint_translations: torch.Tensor
    inverse_bind_affines: torch.Tensor
    root_offset: torch.Tensor
    stream_offsets: torch.Tensor | None

    # init=False: dataclasses.replace (a new identity, say) starts a fresh memo
    # instead of sharing the old one.
    _memo: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "streams", _read_only(self.streams))

    @property
    def joint_poses(self) -> torch.Tensor:
        """World poses (..., J, 7) of the native joints, in native order.

        They are `joint_transforms` as poses.
        """
        transforms = self.joint_transforms
        translations = transforms[..., 3]
        rotations = so3.from_matrix(transforms[..., :3])
        return torch.cat((translations, rotations), dim=-1)

    @property
    def joint_translations(self) -> torch.Tensor:
        """World positions (..., J, 3) of the native joints, in native order."""
        joint_ids = self.identity.human.joint_ids
        return self.kinematics.joint_translations.index_select(-2, joint_ids)

    @property
    def joint_transforms(self) -> torch.Tensor:
        """World `[R | p]` (..., J, 3, 4) of the native joints.

        They are as the rig's `joint_transforms` reports them. The value is a copy of
        the memo, which skinning reads.
        """
        spec = self.identity.human.spec
        transforms = self._memoised(
            "joint_transforms",
            lambda: spec.rig.joint_transforms(
                spec,
                self.model,
                kinematics=self.kinematics,
            ),
        )

        # The memo feeds skinning: editing the result in place must not move vertices.
        return transforms.clone()

    @property
    def skin_affines(self) -> torch.Tensor:
        """Rest-to-world affine map (..., J, 3, 4) of every joint.

        This is the memoised tensor itself, which `vertices` was or will be skinned
        with. Treat it as read-only: an in-place edit changes what this state reports.
        `joint_transforms` returns a copy instead.
        """
        return self._memoised(
            "skin_affines",
            lambda: skin_affines(self.joint_transforms, self.inverse_bind_affines),
        )

    @property
    def corrective_features(self) -> torch.Tensor | None:
        """Features (..., P) that the family's corrective reads.

        None for a family without a corrective.
        """
        spec = self.identity.human.spec
        if spec.corrective is None:
            return None

        return self._memoised(
            "corrective_features",
            lambda: spec.rig.corrective_features(
                spec,
                self.model,
                q=self.q,
                identity=self.identity.values,
            ),
        )

    def rest_vertices(self, vertex_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Return the vertices before skinning.

        They are the identity's rest mesh plus the stream and corrective offsets.

        Args:
            vertex_ids: (M,) ids of the vertices to return, or None for all V.

        Returns:
            (..., V, 3) vertices, or (..., M, 3) with `vertex_ids`.
        """
        vertices = self.identity.rest_vertices
        offsets = self.stream_offsets
        if vertex_ids is not None:
            vertices = vertices[..., vertex_ids, :]
            offsets = None if offsets is None else offsets[..., vertex_ids, :]
        if offsets is not None:
            vertices = vertices + offsets

        features = self.corrective_features
        corrective = (
            None
            if features is None
            else self.identity.human.spec.corrective.apply(features, vertex_ids)
        )
        return vertices if corrective is None else vertices + corrective

    @property
    def vertices(self) -> torch.Tensor:
        """Posed mesh (..., V, 3).

        This is the memoised tensor itself, returned on every read. Treat it as
        read-only: an in-place edit changes what this state reports.
        """
        return self._memoised(
            "vertices",
            lambda: linear_blend_skinning(
                self.rest_vertices(),
                self.skin_affines,
                weights=self.identity.human.skin_matrix,
            ),
        )

    def points(self, vertex_ids: torch.Tensor) -> torch.Tensor:
        """Pose some vertices, skinning only those.

        Args:
            vertex_ids: (M,) ids of the vertices.

        Returns:
            (..., M, 3) posed positions.
        """
        vertex_ids = torch.as_tensor(vertex_ids, dtype=torch.long, device=self.q.device)
        skin = self.identity.human.skin_matrix[vertex_ids]
        rest_vertices = self.rest_vertices(vertex_ids)
        return linear_blend_skinning(rest_vertices, self.skin_affines, weights=skin)

    def landmarks(self) -> torch.Tensor:
        """Return the (..., L, 3) posed landmarks of the family (`spec.landmarks`).

        Raises:
            ArgumentError: A family without landmarks (MHR, SOMA).
        """
        spec = self.identity.human.spec
        if spec.landmarks is None:
            raise ArgumentError(
                f"the {spec.name} family has no landmarks (spec.landmarks is None); "
                "name vertices instead: state.points(vertex_ids), terms.points, or "
                "terms.reprojection(vertex_ids=...) or (joints=True)"
            )
        return self.points(spec.landmarks.vertex_ids)

    @property
    def frame_poses(self) -> torch.Tensor:
        """World poses (..., nframes, 7) of the model frames, contact frames too."""
        return self.kinematics.frame_poses

    def contact_frame_poses(
        self,
        frames: Mapping[str, tuple[int, str | None]],
    ) -> torch.Tensor:
        """Return the world poses of a set of contact frames.

        These are the poses that `frame_poses` reports for a model built with
        `contact_frames=frames`. Each frame is rigid with its parent joint, has its
        origin on the rest vertex, and has its z axis along the rest mesh normal. The
        placements and their check run once per identity and frame set, and a later
        pose of the identity reuses them.

        Args:
            frames: Frames as `name -> (vertex_id, joint_name or None)`.

        Returns:
            (..., N, 7) world pose of each frame, in the order of `frames`.

        Raises:
            ArgumentError: A vertex id the body lacks, or a family whose rig takes no
                contact frames (MHR, SOMA).
            UnknownNameError: A joint name the body lacks.
        """
        joints, local = self.identity._contact_placements(frames)
        parent_poses = self.kinematics.joint_poses.index_select(-2, joints)
        return se3.compose(parent_poses, local)

    def _memoised(self, key: str, compute: Callable[[], torch.Tensor]) -> torch.Tensor:
        # Dynamo cannot trace the inference-mode check, so a trace computes instead.
        if torch.compiler.is_compiling():
            return compute()
        key = f"{key}/{torch.is_inference_mode_enabled()}/{torch.is_grad_enabled()}"
        if key not in self._memo:
            self._memo[key] = compute()
        return self._memo[key]

    def __repr__(self) -> str:
        batch = tuple(self.q.shape[:-1])
        return f"HumanState({self.identity.human.spec.name}, batch={batch})"


def _bake(spec: FamilySpec, model: Model, values: Tensors) -> RigBake:
    """Add the blend shapes of identity group values, then let the rig bake."""
    shaped = spec.template_vertices
    for name, coefficients in values.items():
        shaped = shaped + blend_shapes(coefficients, spec.identity_bases[name])
    return spec.rig.bake(spec, model, shaped_vertices=shaped, identity=values)


def _attach(
    spec: FamilySpec,
    source: Mapping[str, tuple[int, str | None]],
    bake: RigBake,
) -> tuple[Model, ContactFrames]:
    """Attach the contact frames of `source` to a new model.

    Returns:
        The model, and the frames resolved against it.
    """
    entries = dict(source)
    parents = _resolve_parents(entries, spec.joint_names, spec.parts)
    vertex_ids = tuple(int(vertex) for vertex, _ in entries.values())
    placements = _frame_local_placements(
        bake.rest_vertices,
        bake.rest_joint_translations,
        spec.faces,
        vertex_ids,
        parents,
    )

    frames = [
        (name, spec.joint_names[parent], placement)
        for name, parent, placement in zip(entries, parents, placements)
    ]
    model = spec.rig.build_model(spec, frames=frames)

    resolved = ContactFrames(
        names=tuple(entries),
        vertex_ids=vertex_ids,
        parent_joints=tuple(parents),
        frame_ids=tuple(model.frame_id(name) for name in entries),
    )
    return model, resolved


def _checked_groups(
    values: Tensors,
    widths: Mapping[str, int],
    exemplar: torch.Tensor,
    *,
    require_all: bool = True,
) -> dict[str, torch.Tensor]:
    """Check group tensors against their widths.

    With `require_all`, an omitted group is filled with zeros, and every group is
    expanded to one broadcast batch.
    """
    checked: dict[str, torch.Tensor] = {}
    for name, width in widths.items():
        value = values.get(name)
        if value is None:
            if require_all:
                checked[name] = exemplar.new_zeros((width,))
            continue

        checked[name] = check_tensor(
            name,
            value,
            shape=(width,),
            dtype=exemplar.dtype,
            device=exemplar.device,
        )

    if require_all and checked:
        batch_shapes = {name: value.shape[:-1] for name, value in checked.items()}
        batch = check_broadcast(**batch_shapes)
        checked = {
            name: value.expand(*batch, widths[name]) for name, value in checked.items()
        }
    return checked


def _density(density: str | float | torch.Tensor, spec: FamilySpec) -> torch.Tensor:
    """Return the () or (P,) density in kg/m³ on the spec's dtype and device.

    It never casts a tensor.
    """
    parts = spec.parts
    exemplar = spec.template_vertices

    # A table name puts each part at its category's density.
    if isinstance(density, str):
        return part_densities(
            parts.density_tables,
            density,
            categories=parts.density_categories,
            part_names=[spec.joint_names[joint] for joint in parts.joints],
            dtype=exemplar.dtype,
            device=exemplar.device,
        )

    # A number, or a () or (P,) floating tensor of the spec's dtype and device.
    if isinstance(density, Real) and not isinstance(density, bool):
        value = exemplar.new_tensor(float(density))
    elif isinstance(density, torch.Tensor) and density.is_floating_point():
        if density.shape not in ((), (parts.count,)):
            raise ShapeError(
                f"density must be a () or ({parts.count},) tensor; "
                f"got {tuple(density.shape)}"
            )

        value = check_tensor(
            "density",
            density,
            shape=(),
            dtype=exemplar.dtype,
            device=exemplar.device,
            owner="spec",
        )
    else:
        raise TypeError(
            "density must be a table name, a positive real number, "
            "a floating torch.Tensor or None"
        )

    if not bool(torch.isfinite(value).all()) or bool((value <= 0).any()):
        raise ArgumentError("density must contain only finite positive values")
    return value


__all__ = ["HumanModel", "HumanState", "Identity"]
