"""The cached values the terms read: a baked identity and the posed state."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from better_robot.exceptions import ArgumentError, UnknownNameError
from better_robot.optim import TermFn

from better_human.core import HumanModel, HumanState, Identity


def baked_identity(human: HumanModel, *groups: str, mass: bool = True) -> TermFn:
    """Return the cached value that bakes `human` from group variables.

    The value is `human.bake(mass=mass, **groups)`, with each group read from the
    variable named after it.

    Args:
        *groups: The identity groups to read; all by default.
        mass: False leaves out the part inertias, which a fit without dynamics never
            reads (`HumanModel.bake`).

    Raises:
        UnknownNameError: A group the family does not have, here and not at the
            first evaluation.
        ArgumentError: A `mass` that is not a bool, here and not at the first
            evaluation.
    """
    if not isinstance(mass, bool):
        raise ArgumentError(f"mass must be bool (True or False), got {mass!r}")

    for name in groups:
        if name not in human.spec.identity_bases:
            raise UnknownNameError(
                "identity group", name, valid=list(human.spec.identity_bases)
            )
    names = groups or tuple(human.spec.identity_groups)
    return TermFn(
        fn=lambda *values: human.bake(
            mass=mass, **dict(zip(names, values, strict=True))
        ),
        reads=names,
    )


def human_state(
    identity: Identity | None = None,
    *,
    q: str = "q",
    streams: Sequence[str] = (),
    identity_name: str | None = None,
) -> TermFn:
    """Return the cached value `identity.forward(q, streams)`.

    Pass `identity` for a fixed subject, or `identity_name` to read a cached or
    variable identity (see `baked_identity`).

    Args:
        identity: A fixed subject.
        q: The name of the configuration variable.
        streams: The names of the variables or data of per-frame groups
            ("expression").
        identity_name: The name of a cached or variable identity.

    Raises:
        UnknownNameError: A stream group the family does not have. It raises here
            when `identity` is given, else on the first evaluation, when the
            identity is known.
        ArgumentError: Not exactly one of `identity` and `identity_name` given.
    """
    if (identity is None) == (identity_name is None):
        raise ArgumentError(
            "human_state: give exactly one of identity and identity_name"
        )

    streams = tuple(streams)
    if identity is not None:
        known = identity.human.spec.stream_bases
        for name in streams:
            if name not in known:
                raise UnknownNameError("stream group", name, valid=list(known))

    # The identity is fixed, or read as the first value.
    def fixed(pose: torch.Tensor, *values: torch.Tensor) -> HumanState:
        stream_values = dict(zip(streams, values, strict=True))
        return identity.forward(pose, stream_values)

    def variable(
        subject: Identity, pose: torch.Tensor, *values: torch.Tensor
    ) -> HumanState:
        stream_values = dict(zip(streams, values, strict=True))
        return subject.forward(pose, stream_values)

    if identity is not None:
        return TermFn(fn=fixed, reads=(q, *streams))
    return TermFn(fn=variable, reads=(identity_name, q, *streams))
