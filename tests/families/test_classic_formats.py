"""Tests of every family's `ClassicFormat` by one round-trip checker.

The checker runs both ways, and its oracle is the input itself. `bh.to_classic` of
`bh.from_classic(human, classic)` gives back `classic`, an omitted field as zeros and a
field the model was loaded without as `None`. `bh.from_classic` of that classic gives
back the same identity, `q` and streams. Random fields come from a generator seeded
with 0 in each case. FLAME and MANO run on synthetic weight files (full tier). The
other families, and MANO's real hand PCA, read the licensed weights (release tier).
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from better_robot.exceptions import ArgumentError, ShapeError

import better_human as bh
from better_human.core import ClassicFormat
from better_human.families import (
    FLAMEClassic,
    MHRClassic,
    SMPLFamilyFormat,
    SOMAClassic,
)
from better_human.io import weight_path
from tests.support.random_archives import random_weight_spec
from tests.support.synthetic import flame_spec, write_family

# Leading batch shapes the drawn fields take in turn: two axes, broadcast between the
# fields to `BROADCAST`.
BATCHES = ((2, 1), (3,))
BROADCAST = (2, 3)
F64, F32 = torch.float64, torch.float32


def _licensed(loader: Callable[[], bh.FamilySpec]) -> Callable[[Path], bh.FamilySpec]:
    """Wrap a licensed loader as a case loader that ignores its path."""
    return lambda _: loader()


# case id -> (spec of the case, the format it must carry, absolute tolerance of the
# round trip). The tolerances are those of the per-family round-trip tests this checker
# replaces: float64 rounding, the PCA pseudo-inverse (SMPL-X 1e-8, MANO 1e-9) and
# float32 (MHR, SOMA 1e-6). The SMPL family's float32 cases take the same 1e-6.
CASES: dict[str, tuple[Callable[[Path], bh.FamilySpec], type[ClassicFormat], float]] = {
    "flame": (flame_spec, SMPLFamilyFormat, 1e-10),
    "flame-without-jaw": (
        lambda path: bh.families.drop_joints(flame_spec(path), ["jaw"]),
        SMPLFamilyFormat,
        1e-10,
    ),
    "flame-float32": (lambda path: flame_spec(path, dtype=F32), SMPLFamilyFormat, 1e-6),
    "mano-pca6": (
        lambda path: bh.families.mano(
            write_family(path, "mano"), num_pca_comps=6, dtype=F64
        ),
        SMPLFamilyFormat,
        1e-9,
    ),
    "mano-pca6-float32": (
        lambda path: bh.families.mano(
            write_family(path, "mano"), num_pca_comps=6, dtype=F32
        ),
        SMPLFamilyFormat,
        1e-6,
    ),
    "mano-flat": (
        lambda path: bh.families.mano(
            write_family(path, "mano"), flat_hand_mean=True, dtype=F64
        ),
        SMPLFamilyFormat,
        1e-9,
    ),
    "mano-without-index3": (
        lambda path: bh.families.drop_joints(
            bh.families.mano(write_family(path, "mano"), dtype=F64), ["index3"]
        ),
        SMPLFamilyFormat,
        1e-9,
    ),
    "mano-pca6-weights": (
        _licensed(
            lambda: bh.families.mano(
                weight_path("mano", "MANO_RIGHT.npz"), num_pca_comps=6, dtype=F64
            )
        ),
        SMPLFamilyFormat,
        1e-9,
    ),
    "smpl": (
        _licensed(
            lambda: bh.families.smpl(weight_path("smpl", "SMPL_NEUTRAL.npz"), dtype=F64)
        ),
        SMPLFamilyFormat,
        1e-10,
    ),
    "smplh": (
        _licensed(
            lambda: bh.families.smplh(
                weight_path("smplh/smplh/neutral", "model.npz"), dtype=F64
            )
        ),
        SMPLFamilyFormat,
        1e-10,
    ),
    "smplx-pca6": (
        _licensed(
            lambda: bh.families.smplx(
                weight_path("smplx", "SMPLX_NEUTRAL.npz"), num_pca_comps=6, dtype=F64
            )
        ),
        SMPLFamilyFormat,
        1e-8,
    ),
    "smplx-pca6-float32": (
        _licensed(
            lambda: bh.families.smplx(
                weight_path("smplx", "SMPLX_NEUTRAL.npz"), num_pca_comps=6, dtype=F32
            )
        ),
        SMPLFamilyFormat,
        1e-6,
    ),
    "smplx-pca6-flat": (
        _licensed(
            lambda: bh.families.smplx(
                weight_path("smplx", "SMPLX_NEUTRAL.npz"),
                num_pca_comps=6,
                flat_hand_mean=True,
                dtype=F64,
            )
        ),
        SMPLFamilyFormat,
        1e-8,
    ),
    "smplx-without-left_index3": (
        _licensed(
            lambda: bh.families.drop_joints(
                bh.families.smplx(weight_path("smplx", "SMPLX_NEUTRAL.npz"), dtype=F64),
                ["left_index3"],
            )
        ),
        SMPLFamilyFormat,
        1e-10,
    ),
    "smplx-body-only": (
        _licensed(
            lambda: bh.families.smplx(
                weight_path("smplx", "SMPLX_NEUTRAL.npz"),
                hands=False,
                face=False,
                dtype=F64,
            )
        ),
        SMPLFamilyFormat,
        1e-10,
    ),
    "mhr": (
        _licensed(
            lambda: bh.families.mhr(
                weight_path("MHR/converted", "mhr_lod6.npz"), lod=6, correctives=False
            )
        ),
        bh.families.MHRFormat,
        1e-6,
    ),
    "soma-float32": (
        _licensed(
            lambda: bh.families.soma(
                weight_path("SOMA", "soma_mid.npz"), correctives=False
            )
        ),
        bh.families.SOMAFormat,
        1e-6,
    ),
    "soma-float64": (
        _licensed(
            lambda: bh.families.soma(
                weight_path("SOMA", "soma_mid.npz"), correctives=False, dtype=F64
            )
        ),
        bh.families.SOMAFormat,
        1e-12,
    ),
}

# The cases that read no licensed weights.
SYNTHETIC = (
    "flame",
    "flame-without-jaw",
    "flame-float32",
    "mano-pca6",
    "mano-pca6-float32",
    "mano-flat",
    "mano-without-index3",
)


def check_round_trip(
    human: bh.HumanModel, generator: torch.Generator, atol: float
) -> None:
    """Check that `to_classic` and `from_classic` invert each other.

    The classic is a random one of `human`'s format. Every field the model takes is
    drawn `(*batch, *shape)`, `batch` taking each of `BATCHES` in turn, and comes back
    at `BROADCAST`, an identity field exactly. Every field of an empty classic comes
    back as zeros. A field the model was loaded without must raise when set and come
    back `None`. So must a joint the model was loaded without in a field it keeps
    (drawn zero, read zero). Another family's classic must raise.

    Args:
        human: The model whose classic format is checked.
        generator: The generator of the random fields.
        atol: Absolute tolerance of the round trip.
    """
    spec = human.spec
    classic_type = spec.classic.classic_type
    shapes = spec.classic.field_shapes(spec)
    names = [field.name for field in dataclasses.fields(classic_type)]
    taken = [name for name in names if name in shapes]

    # Draw every field the model takes, each batch of BATCHES in turn.
    values = {
        name: 0.3
        * torch.randn(
            *BATCHES[index % len(BATCHES)],
            *shapes[name],
            generator=generator,
            dtype=spec.dtype,
        )
        for index, name in enumerate(taken)
    }

    # field -> its axis-angle entries of joints the model was loaded without. They are
    # drawn zero, and they raise when set.
    dropped_entries = {}
    pose_fields = (
        spec.classic.pose_fields if isinstance(spec.classic, SMPLFamilyFormat) else {}
    )
    for name, joints in pose_fields.items():
        dropped = torch.tensor(
            [joint not in spec.joint_names for joint in joints]
        ).repeat_interleave(3)
        if name in values and bool(dropped.any()):
            dropped_entries[name] = dropped
            values[name] = values[name].masked_fill(dropped, 0.0)

    for name, dropped in dropped_entries.items():
        with pytest.raises(ArgumentError, match="loaded without"):
            refused = classic_type(**{name: values[name].masked_fill(dropped, 0.3)})
            bh.from_classic(human, refused)

    # The drawn classic and an empty one, there and back.
    identity, q, streams = bh.from_classic(human, classic_type(**values))
    back = bh.to_classic(identity, q, streams=streams)
    empty_identity, empty_q, empty_streams = bh.from_classic(human, classic_type())
    empty = bh.to_classic(empty_identity, empty_q, streams=empty_streams)
    assert type(back) is classic_type and type(empty) is classic_type

    # Each field comes back as drawn, or as zeros from the empty classic. A field the
    # model lacks comes back None and raises when set.
    for name in names:
        if name not in shapes:
            assert getattr(back, name) is None and getattr(empty, name) is None, (
                f"{name}: the model was loaded without it, so to_classic returns None"
            )
            with pytest.raises(ArgumentError, match=f"loaded without {name}"):
                refused = classic_type(**{name: torch.zeros(3, dtype=spec.dtype)})
                bh.from_classic(human, refused)
            continue

        torch.testing.assert_close(
            getattr(back, name),
            values[name].expand(*BROADCAST, *shapes[name]),
            rtol=0,
            atol=0 if name in identity.values else atol,
            msg=lambda text, name=name: f"{name}: {text}",
        )

        torch.testing.assert_close(
            getattr(empty, name),
            torch.zeros(shapes[name], dtype=spec.dtype),
            rtol=0,
            atol=atol,
            msg=lambda text, name=name: f"{name} omitted: {text}",
        )

    # The returned classic gives back the same q, streams and identity.
    identity_back, q_back, streams_back = bh.from_classic(human, back)
    torch.testing.assert_close(q_back, q, rtol=0, atol=atol)
    assert streams_back.keys() == streams.keys()
    for name, value in streams.items():
        torch.testing.assert_close(streams_back[name], value, rtol=0, atol=atol)

    for name, value in identity.values.items():
        torch.testing.assert_close(
            identity_back.values[name],
            value.expand_as(identity_back.values[name]),
            rtol=0,
            atol=atol,
        )

    wrong = MHRClassic if classic_type is not MHRClassic else SOMAClassic
    with pytest.raises(
        ArgumentError, match=f"takes {classic_type.__name__}, got {wrong.__name__}"
    ):
        bh.from_classic(human, wrong())


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, marks=() if case in SYNTHETIC else pytest.mark.licensed)
        for case in CASES
    ],
)
def test_classic_round_trip(tmp_path: Path, case: str) -> None:
    load, expected_format, atol = CASES[case]
    human = bh.HumanModel.from_spec(load(tmp_path), density=None)
    assert type(human.spec.classic) is expected_format

    generator = torch.Generator().manual_seed(0)
    check_round_trip(human, generator, atol)


def test_the_cases_cover_every_family_and_format() -> None:
    """Every family loader and every exported `ClassicFormat` has a case.

    Principle 6.7: the checker sees every format.
    """
    loaders = {
        name
        for name in bh.families.__all__
        if inspect.isfunction(getattr(bh.families, name))
        and next(iter(inspect.signature(getattr(bh.families, name)).parameters))
        == "path"
    }
    assert {case.split("-")[0] for case in CASES} == loaders

    formats = {getattr(bh.families, name) for name in bh.families.__all__}
    formats = {
        value
        for value in formats
        if inspect.isclass(value) and issubclass(value, ClassicFormat)
    }
    assert {expected for _, expected, _ in CASES.values()} == formats


# One case per classic format whose part meshes close, so its body carries inertias.
# The synthetic FLAME and MANO meshes do not close.
MASS_CASES: dict[str, Callable[[Path], bh.FamilySpec]] = {
    "smpl-random": lambda _: random_weight_spec("smpl", dtype=F64),
    "mhr": CASES["mhr"][0],
    "soma-float64": CASES["soma-float64"][0],
}


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(case, marks=() if case == "smpl-random" else pytest.mark.licensed)
        for case in MASS_CASES
    ],
)
def test_from_classic_passes_mass_to_the_bake(tmp_path: Path, case: str) -> None:
    """`from_classic(mass=False)` bakes without the part inertias.

    Their `with_mass()` equals the default call's, bit for bit, and `q` and the streams
    do not depend on `mass`.
    """
    human = bh.HumanModel.from_spec(MASS_CASES[case](tmp_path))
    spec = human.spec

    generator = torch.Generator().manual_seed(0)
    fields = {
        name: 0.3 * torch.randn(2, *shape, generator=generator, dtype=spec.dtype)
        for name, shape in spec.classic.field_shapes(spec).items()
    }
    classic = spec.classic.classic_type(**fields)

    massless, q, streams = bh.from_classic(human, classic, mass=False)
    default, q_default, streams_default = bh.from_classic(human, classic)

    assert not massless.has_mass and default.has_mass
    assert torch.equal(
        massless.with_mass().model.body_inertias, default.model.body_inertias
    )
    assert torch.equal(q, q_default) and streams.keys() == streams_default.keys()
    for name, value in streams.items():
        assert torch.equal(value, streams_default[name]), name


def test_smpl_family_axis_angles_keep_the_quaternion_sign(tmp_path: Path) -> None:
    """An axis-angle beyond pi and a negated quaternion survive the round trip.

    An angle beyond pi comes back as given, and a negated joint quaternion of `q`
    survives the round trip.
    """
    human = bh.HumanModel.from_spec(flame_spec(tmp_path), density=None)
    classic = FLAMEClassic(global_orient=torch.tensor([4.0, 0.0, 0.0], dtype=F64))

    identity, q, streams = bh.from_classic(human, classic)
    assert q[6] < 0, "4 rad is beyond pi: the root quaternion's scalar is negative"
    back = bh.to_classic(identity, q, streams=streams)
    torch.testing.assert_close(
        back.global_orient, classic.global_orient, rtol=0, atol=1e-12
    )

    negated = torch.cat((q[:7], -q[7:]))
    negated_classic = bh.to_classic(identity, negated, streams=streams)
    _, q_back, _ = bh.from_classic(human, negated_classic)
    torch.testing.assert_close(q_back, negated, rtol=0, atol=1e-12)


def _quaternion_series(w: torch.Tensor) -> torch.Tensor:
    """Return the scalar-last quaternion of the (3,) axis-angle `w`.

    It uses the Taylor series to degree 5, whose derivatives at 0 are exact.
    """
    t2 = w.square().sum()
    return torch.cat(
        (w * (0.5 - t2 / 48 + t2 * t2 / 3840), (1 - t2 / 8 + t2 * t2 / 384)[None])
    )


def test_smpl_family_axis_angle_derivatives_are_finite_at_both_singularities(
    tmp_path: Path,
) -> None:
    """Axis-angle derivatives are finite at both singularities.

    `to_classic` turns the root quaternion of `exp(w)` back into `w`. At `w = 0` its
    first three derivatives are the identity map's, 1, 0 and 0 (float64). A norm under
    the Taylor branch made the second NaN, and the Taylor coefficient 2/3 in place of
    1/3 (`2 asin(s) / s = 2 + s^2 / 3`) made the third 0.25. At the float32 root
    quaternion `(1e-20, 0, 0, -1)` the unselected division by `1e-20` overflowed and the
    gradient was NaN.
    """
    # Float64 at w = 0.
    human = bh.HumanModel.from_spec(flame_spec(tmp_path), density=None)
    identity = human.bake()
    neutral = identity.model.q_neutral
    w = torch.zeros(3, dtype=F64, requires_grad=True)
    q = torch.cat((neutral[:3], _quaternion_series(w), neutral[7:]))
    angle = bh.to_classic(identity, q).global_orient[0]

    (first,) = torch.autograd.grad(angle, w, create_graph=True)
    (second,) = torch.autograd.grad(first[0], w, create_graph=True)
    (third,) = torch.autograd.grad(second[0], w)
    expected = torch.tensor([1.0, 0.0, 0.0], dtype=F64)
    torch.testing.assert_close(
        torch.stack((first[0], second[0], third[0])), expected, rtol=0, atol=1e-12
    )

    # Float32 at the root quaternion (1e-20, 0, 0, -1).
    human = bh.HumanModel.from_spec(flame_spec(tmp_path, dtype=F32), density=None)
    identity = human.bake()
    neutral = identity.model.q_neutral
    q = torch.cat(
        (neutral[:3], neutral.new_tensor((1e-20, 0.0, 0.0, -1.0)), neutral[7:])
    ).requires_grad_()
    orient = bh.to_classic(identity, q).global_orient
    orient.sum().backward()
    assert torch.isfinite(q.grad).all()


# Angles of the rotation path below, from the series' range through pi to 5 rad (a
# negative quaternion scalar).
PATH_ANGLES = (
    0.0,
    1e-7,
    1e-5,
    1e-4,
    1e-3,
    1e-2,
    0.1,
    1.0,
    2.0,
    torch.pi - 1e-3,
    torch.pi + 1e-3,
    5.0,
)

# dtype -> absolute tolerance of the value, the first and the second derivative along
# the path.
PATH_ATOLS = {F32: (1e-6, 1e-6, 4e-6), F64: (1e-14, 1e-14, 1e-12)}


@pytest.mark.parametrize("angle", PATH_ANGLES)
@pytest.mark.parametrize("dtype", [F32, F64])
def test_smpl_family_axis_angle_derivatives_hold_float_accuracy_along_a_rotation(
    tmp_path: Path, dtype: torch.dtype, angle: float
) -> None:
    """Axis-angle derivatives hold float accuracy along a rotation.

    `to_classic` of the root quaternion `(sin(t/2) a, cos(t/2))` is `t a` for `t` in
    `[0, 2 pi)`. So its first and second derivatives in `t` are `a` and 0 (worked by
    hand), within `PATH_ATOLS`. A series cutoff of 1e-14 on the squared half-angle sine,
    for both dtypes, left the closed form's rounding in the second derivative: 4.8e-3 at
    `t = 1e-5` in float32, 1.8e-11 in float64.
    """
    human = bh.HumanModel.from_spec(flame_spec(tmp_path, dtype=dtype), density=None)
    identity = human.bake()
    neutral = identity.model.q_neutral

    # The root turned by t about a unit axis.
    axis = torch.tensor([0.36, -0.48, 0.80], dtype=dtype)
    t = torch.tensor(angle, dtype=dtype, requires_grad=True)
    root = torch.cat((torch.sin(t / 2) * axis, torch.cos(t / 2)[None]))
    q = torch.cat((neutral[:3], root, neutral[7:]))
    value = bh.to_classic(identity, q).global_orient

    first = torch.stack(
        [torch.autograd.grad(component, t, create_graph=True)[0] for component in value]
    )
    second = torch.stack(
        [torch.autograd.grad(component, t, retain_graph=True)[0] for component in first]
    )

    expected = axis.double()
    value_atol, first_atol, second_atol = PATH_ATOLS[dtype]
    torch.testing.assert_close(
        value.double(), t.item() * expected, rtol=0, atol=value_atol
    )
    torch.testing.assert_close(first.double(), expected, rtol=0, atol=first_atol)
    torch.testing.assert_close(
        second.double(), torch.zeros_like(expected), rtol=0, atol=second_atol
    )


def test_misused_arguments_raise_library_errors(tmp_path: Path) -> None:
    """Misused arguments raise library errors, not torch's or Python's.

    Principle 2.7: batches that do not broadcast raise `ShapeError` naming them, and the
    other function's first argument raises `ArgumentError`, instead of torch's
    `RuntimeError` or an `AttributeError`.
    """
    human = bh.HumanModel.from_spec(flame_spec(tmp_path), density=None)
    betas = torch.zeros(2, 100, dtype=F64)
    global_orient = torch.zeros(3, 3, dtype=F64)

    with pytest.raises(
        ShapeError, match=r"betas has batch axes \(2,\) and global_orient \(3,\)"
    ):
        bh.from_classic(human, FLAMEClassic(betas=betas, global_orient=global_orient))

    identity = human.bake(betas=betas)
    with pytest.raises(
        ShapeError, match=r"q has batch axes \(3,\) and identity \(2,\)"
    ):
        bh.to_classic(identity, human.model.q_neutral.expand(3, -1))

    with pytest.raises(ArgumentError, match="to_classic takes an Identity first"):
        bh.to_classic(human, human.model.q_neutral)

    with pytest.raises(ArgumentError, match="from_classic takes a HumanModel first"):
        bh.from_classic(identity, FLAMEClassic())


def test_identity_groups_that_do_not_broadcast_raise_shape_error(
    tmp_path: Path,
) -> None:
    """Identity groups whose batch shapes do not broadcast raise a ShapeError.

    `bake` with two identity groups whose batch shapes do not broadcast raises
    `ShapeError` naming both, not torch's `RuntimeError`. MHR's `identity` and
    `proportions` are two identity groups.
    """
    # FLAME with a second identity group.
    spec = flame_spec(tmp_path)
    extra = spec.template_vertices.new_zeros((len(spec.template_vertices), 3, 2))
    extended = dataclasses.replace(
        spec, identity_bases={**spec.identity_bases, "extra": extra}
    )
    human = bh.HumanModel.from_spec(extended, density=None)

    betas = torch.zeros(2, spec.identity_groups["betas"], dtype=F64)
    with pytest.raises(
        ShapeError, match=r"betas has batch axes \(2,\) and extra \(3,\)"
    ):
        human.bake(betas=betas, extra=torch.zeros(3, 2, dtype=F64))


def test_a_hand_pca_field_cannot_lose_some_of_its_joints(tmp_path: Path) -> None:
    """Dropping one finger joint of a PCA hand raises with the fix.

    A PCA coefficient moves every joint of the hand.
    """
    for flat_hand_mean in (False, True):
        spec = bh.families.mano(
            write_family(tmp_path, "mano"),
            num_pca_comps=6,
            flat_hand_mean=flat_hand_mean,
            dtype=F64,
        )

        with pytest.raises(
            ArgumentError,
            match=r"\['index3'\] cannot be left out; load the model with num_pca_comps",
        ):
            bh.families.drop_joints(spec, ["index3"])


@pytest.mark.parametrize("num_pca_comps", (0, 46, 6.0, True))
def test_the_hand_pca_width_is_checked_at_load(
    tmp_path: Path, num_pca_comps: object
) -> None:
    for loader in (bh.families.smplx, bh.families.mano):
        with pytest.raises(
            ArgumentError, match=r"num_pca_comps must be an int in \[1, 45\]"
        ):
            loader(tmp_path / "unread.npz", num_pca_comps=num_pca_comps)
