"""Classic parameters, the upstream libraries' inputs, to and from ours.

Our inputs are an identity, a configuration `q` and the stream groups. Every family's
spec carries one `ClassicFormat` (`FamilySpec.classic`). `from_classic` and
`to_classic` are the one way in and out for every family. They check every tensor in
one place, so a format maps checked tensors only.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from better_robot.exceptions import ArgumentError, UnknownNameError
from better_robot.lie.checks import check_broadcast, check_tensor

from .human_model import HumanModel, Identity, _checked_groups

if TYPE_CHECKING:
    from .spec import FamilySpec


class ClassicFormat(ABC):
    """The map from one family's `*Classic` dataclass to our inputs and back.

    Our inputs are `(identity, q, streams)`, and `classic_type` is that dataclass.
    Each of its fields is a tensor, or None for zero. The hooks see checked tensors
    only.
    """

    classic_type: type

    @abstractmethod
    def field_shapes(self, spec: FamilySpec) -> dict[str, tuple[int, ...]]:
        """Return the trailing shape of every field that a model of `spec` takes.

        A field left out was not loaded and stays None.

        Raises:
            ArgumentError: The format cannot map the joints of `spec`.
        """

    @abstractmethod
    def from_fields(
        self,
        human: HumanModel,
        fields: Mapping[str, torch.Tensor],
        *,
        mass: bool,
    ) -> tuple[Identity, torch.Tensor, dict[str, torch.Tensor]]:
        """Convert checked fields to `(identity, q, streams)`.

        The identity is `human.bake(mass=mass, ...)`.

        Args:
            fields: (..., *shape) value of each field. An omitted field arrives as
                zeros.

        Returns:
            The identity, the (..., nq) configuration and the stream groups.
        """

    @abstractmethod
    def to_fields(
        self,
        identity: Identity,
        q: torch.Tensor,
        *,
        streams: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor | None]:
        """Convert a pose and its streams to the fields of `classic_type`.

        All fields come back at one batch that covers the identity's.

        Args:
            q: (..., nq) configuration.
            streams: (..., n) value of every stream group.
        """


def from_classic(
    human: HumanModel,
    classic: Any,
    *,
    mass: bool = True,
) -> tuple[Identity, torch.Tensor, dict[str, torch.Tensor]]:
    """Convert `*Classic` parameters to an identity, a pose and streams.

    The identity is baked from the parameters. An omitted field is zero.

    Args:
        mass: `HumanModel.bake`'s argument. False leaves out the part inertias.

    Returns:
        The baked `Identity`, the (..., nq) configuration and the stream groups.

    Raises:
        ArgumentError: `human` is not a `HumanModel`, `classic` is not the family's
            `*Classic`, or `classic` sets a field the model was loaded without
            (`hands=False`, `face=False`, `expression=False`).
        ShapeError: A field of another trailing shape, or fields whose batch shapes
            do not broadcast.
        DtypeMismatchError: A field of another dtype (float32 and float64 only).
        DeviceMismatchError: A field on another device.
        TypeError: A field that is not a tensor.
    """
    if not isinstance(human, HumanModel):
        raise ArgumentError(
            f"from_classic takes a HumanModel first, got {type(human).__name__}",
        )

    spec = human.spec
    classic_format = spec.classic
    if not isinstance(classic, classic_format.classic_type):
        raise ArgumentError(
            f"from_classic: a {spec.name} model takes "
            f"{classic_format.classic_type.__name__}, got {type(classic).__name__}"
        )

    # Check every field the model takes; a field left at None becomes zeros.
    shapes = classic_format.field_shapes(spec)
    exemplar = spec.template_vertices
    fields = {}
    batches = {}
    for name in (field.name for field in dataclasses.fields(classic)):
        value = getattr(classic, name)
        if name in shapes:
            if value is None:
                fields[name] = exemplar.new_zeros(shapes[name])
                continue

            fields[name] = check_tensor(
                name,
                value,
                shape=shapes[name],
                dtype=exemplar.dtype,
                device=exemplar.device,
            )
            batches[name] = value.shape[: value.dim() - len(shapes[name])]
        elif value is not None:
            raise ArgumentError(
                f"from_classic: this {spec.name} model was loaded without {name} "
                "(hands=False, face=False or expression=False); leave it None"
            )

    check_broadcast(**batches)
    return classic_format.from_fields(human, fields, mass=mass)


def to_classic(
    identity: Identity,
    q: torch.Tensor,
    *,
    streams: Mapping[str, torch.Tensor] | None = None,
) -> Any:
    """Convert a posed identity to the family's `*Classic` parameters.

    Every field comes back at one batch: the batches of `q`, the streams and the
    identity broadcast together. An omitted stream group is zero, and a field the
    model was loaded without is None.

    Args:
        q: (..., nq) configuration.
        streams: (..., n) value of each stream group, by group name.

    Raises:
        ArgumentError: `identity` is not an `Identity`.
        UnknownNameError: A stream group the family does not have.
        ShapeError, DtypeMismatchError, DeviceMismatchError: As `from_classic`, for
            `q` or a stream of another shape, dtype or device, or for batch shapes
            that do not broadcast with each other and the identity's.
    """
    if not isinstance(identity, Identity):
        raise ArgumentError(
            "to_classic takes an Identity first (HumanModel.bake or from_classic "
            f"returns one), got {type(identity).__name__}"
        )

    spec = identity.human.spec
    exemplar = spec.template_vertices
    streams = dict(streams or {})
    for name in streams:
        if name not in spec.stream_bases:
            raise UnknownNameError("stream group", name, valid=list(spec.stream_bases))

    nq = identity.model.nq
    q = check_tensor("q", q, shape=(nq,), dtype=exemplar.dtype, device=exemplar.device)
    streams = _checked_groups(streams, spec.stream_groups, exemplar, require_all=False)
    batch = check_broadcast(
        q=q.shape[:-1],
        identity=identity.root_offset.shape[:-1],
        **{name: value.shape[:-1] for name, value in streams.items()},
    )

    # Every stream group at the common batch; an omitted group is zero.
    streams = {
        name: streams[name].expand(*batch, width)
        if name in streams
        else exemplar.new_zeros((*batch, width))
        for name, width in spec.stream_groups.items()
    }

    q = q.expand(*batch, nq)
    fields = spec.classic.to_fields(identity, q, streams=streams)
    return spec.classic.classic_type(**fields)


__all__ = ["ClassicFormat", "from_classic", "to_classic"]
