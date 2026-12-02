"""Terms and states raise library errors that name the fix.

The tests run on a synthetic FLAME model and need no weights.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from better_robot.exceptions import ArgumentError, UnknownNameError

import better_human as bh
from better_human import terms
from better_human.core.rig import gravity
from tests.support.random_archives import random_weight_spec
from tests.support.synthetic import flame_spec


@pytest.fixture(scope="module")
def human(tmp_path_factory: pytest.TempPathFactory) -> bh.HumanModel:
    """Return a synthetic FLAME model without inertias."""
    spec = flame_spec(tmp_path_factory.mktemp("flame"))
    return bh.HumanModel.from_spec(spec, density=None)


def test_a_family_without_landmarks_raises_an_argument_error(
    human: bh.HumanModel,
) -> None:
    assert human.spec.landmarks is None
    state = human.bake().forward(human.model.q_neutral)
    fix = r"the flame family has no landmarks.*state\.points\(vertex_ids\).*joints=True"

    # The state, the landmark term and the reprojection term all refuse.
    with pytest.raises(ArgumentError, match=fix):
        state.landmarks()
    with pytest.raises(ArgumentError, match=fix):
        terms.landmarks(target="t").fn(state, torch.zeros(0, 3, dtype=human.spec.dtype))
    camera = torch.eye(3, 4, dtype=human.spec.dtype)
    with pytest.raises(ArgumentError, match=fix):
        terms.reprojection(target="pixels").fn(
            state, torch.zeros(0, 2, dtype=human.spec.dtype), camera
        )


def test_misspelled_groups_raise_when_the_term_is_built(human: bh.HumanModel) -> None:
    with pytest.raises(
        UnknownNameError,
        match=r"unknown identity group 'beta' \(valid names: \['betas'\]\)",
    ):
        terms.baked_identity(human, "beta")

    with pytest.raises(
        UnknownNameError, match=r"unknown stream group 'expresion'.*\['expression'\]"
    ):
        terms.human_state(human.bake(), streams=["expresion"])

    # Given only identity_name, the term cannot know the family, so the name passes.
    assert terms.human_state(identity_name="identity", streams=["expresion"]).reads == (
        "identity",
        "q",
        "expresion",
    )


@pytest.mark.parametrize("mass", [0, None, "False"])
def test_baked_identity_refuses_a_mass_that_is_not_a_bool_when_built(
    human: bh.HumanModel, mass: object
) -> None:
    """A `mass` that is not a bool raises when the term is built.

    The bake read `mass` only at the first evaluation, so a wrong value raised far from
    the line that set it.
    """
    with pytest.raises(
        ArgumentError, match=r"mass must be bool \(True or False\), got"
    ):
        terms.baked_identity(human, mass=mass)


def test_ground_defaults_to_the_family_up_axis(human: bh.HumanModel) -> None:
    z_up = bh.HumanModel.from_spec(
        dataclasses.replace(human.spec, up_axis="+z"), density=None
    )

    for model, up in ((human, (0.0, 1.0, 0.0)), (z_up, (0.0, 0.0, 1.0))):
        state = model.bake().forward(model.model.q_neutral)
        default = terms.ground(hinge=False).fn(state)
        explicit = terms.ground(up=up, hinge=False).fn(state)
        torch.testing.assert_close(default, explicit)


@pytest.mark.parametrize("up_axis", ["y", "+w", "up", ""])
def test_gravity_of_an_unknown_up_axis_is_an_argument_error(up_axis: str) -> None:
    with pytest.raises(ArgumentError, match=r"is not one of \['\+x', '-x', '\+y'"):
        gravity(up_axis)


def test_reprojection_of_both_vertex_ids_and_joints_is_refused() -> None:
    """A reprojection term given both `vertex_ids` and `joints=True` raises.

    `joints=True` beside `vertex_ids` was ignored: the term projected the vertices
    alone.
    """
    with pytest.raises(
        ArgumentError, match=r"pass vertex_ids or joints=True, not both"
    ):
        terms.reprojection(target="pixels", vertex_ids=[0], joints=True)


def test_root_wrench_of_a_body_without_inertias_is_refused(
    human: bh.HumanModel,
) -> None:
    """A root wrench term of a body without inertias raises.

    A body loaded with `density=None` has no mass, so the residual ignored the motion:
    it was `-(J^T f)[:6]`.
    """
    with pytest.raises(
        ArgumentError,
        match=r"root_wrench needs body inertias.*density=None.*Load it with a density",
    ):
        terms.root_wrench(human.bake(), [], dt=1e-2)


def test_root_wrench_of_an_identity_baked_without_mass_is_refused() -> None:
    """A root wrench term of an identity baked with `mass=False` raises.

    `bake(mass=False)` leaves the inertias out as `density=None` does, so the residual
    would ignore the motion. `with_mass()` puts them in.
    """
    smpl = bh.HumanModel.from_spec(random_weight_spec("smpl"))
    identity = smpl.bake(mass=False)

    with pytest.raises(
        ArgumentError,
        match=r"root_wrench needs body inertias.*mass=True.*identity\.with_mass\(\)",
    ):
        terms.root_wrench(identity, [], dt=1e-2)

    assert terms.root_wrench(identity.with_mass(), [], dt=1e-2).reads == ("q", "forces")


def test_root_wrench_of_a_hand_built_identity_names_its_flag() -> None:
    """The error for an identity built by hand names its `has_mass` flag.

    An `Identity` built by hand has `has_mass=False` whatever its model carries, and the
    message said it "was baked with mass=False". It names `has_mass=True` beside the
    bake and `with_mass()`.
    """
    smpl = bh.HumanModel.from_spec(random_weight_spec("smpl"))
    baked = smpl.bake()
    fields = {
        field.name: getattr(baked, field.name)
        for field in dataclasses.fields(baked)
        if field.init
    }
    by_hand = bh.Identity(**{**fields, "has_mass": False})

    with pytest.raises(
        ArgumentError,
        match=r"carries no baked mass.*identity\.with_mass\(\).*has_mass=True",
    ):
        terms.root_wrench(by_hand, [], dt=1e-2)

    assert terms.root_wrench(bh.Identity(**fields), [], dt=1e-2).reads == (
        "q",
        "forces",
    )
