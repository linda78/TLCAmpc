"""Tests for the environment objects in drone_sim.domain.config (file and scenario input)."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from drone_sim.domain.config import EnvironmentObjectConfig
from drone_sim.domain.environment import box, cylinder, fir, house, sphere

_VALID: dict[str, dict[str, Any]] = {
    "box": {"kind": "box", "position": [-1.0, 1.0], "size": [0.3, 5.0, 2.0]},
    "house": {"kind": "house", "position": [-4.0, 0.0], "size": [6.0, 4.0, 5.0], "yaw_deg": 90},
    "cylinder": {"kind": "cylinder", "position": [3.0, 3.0], "radius": 0.6, "height": 6.0},
    "sphere": {"kind": "sphere", "position": [0.0, 4.0], "radius": 0.8, "z": 3.0},
    "fir": {
        "kind": "fir",
        "position": [1.0, -2.0],
        "radius": 1.2,
        "height": 5.0,
        "trunk_radius": 0.2,
        "trunk_height": 1.0,
    },
}


def _with(kind: str, **changes: Any) -> dict[str, Any]:
    return {**_VALID[kind], **changes}


@pytest.mark.parametrize("kind", list(_VALID))
def test_valid_object_for_every_kind(kind: str) -> None:
    obj = EnvironmentObjectConfig(**_VALID[kind])
    assert obj.kind == kind


def test_defaults() -> None:
    obj = EnvironmentObjectConfig(**_VALID["box"])
    assert obj.id is None
    assert obj.z == 0.0
    assert obj.yaw_deg == 0
    assert obj.radius is None


def test_fir_trunk_fields_are_optional() -> None:
    obj = EnvironmentObjectConfig(kind="fir", position=[0.0, 0.0], radius=1.2, height=5.0)
    assert obj.trunk_radius is None
    assert obj.trunk_height is None


def test_object_from_json_text() -> None:
    obj = EnvironmentObjectConfig.model_validate_json(
        '{"id": "fir-1", "kind": "fir", "position": [1.0, -2.0], "radius": 1.2, "height": 5.0}'
    )
    assert obj.id == "fir-1"
    assert obj.position == [1.0, -2.0]


def test_unknown_field_is_an_error() -> None:
    with pytest.raises(ValidationError, match="radus"):
        EnvironmentObjectConfig(**_with("fir", radus=1.2))


def test_typo_in_optional_field_is_an_error() -> None:
    with pytest.raises(ValidationError, match="trunk_radus"):
        EnvironmentObjectConfig(**_with("fir", trunk_radus=0.3))


def test_unknown_kind_is_an_error() -> None:
    with pytest.raises(ValidationError):
        EnvironmentObjectConfig(**{**_VALID["box"], "kind": "pyramid"})


@pytest.mark.parametrize(
    "kind, missing",
    [
        ("box", "size"),
        ("house", "size"),
        ("cylinder", "radius"),
        ("cylinder", "height"),
        ("sphere", "radius"),
        ("fir", "radius"),
        ("fir", "height"),
    ],
)
def test_missing_required_field_is_an_error(kind: str, missing: str) -> None:
    data = {k: v for k, v in _VALID[kind].items() if k != missing}
    with pytest.raises(ValidationError, match=missing):
        EnvironmentObjectConfig(**data)


@pytest.mark.parametrize(
    "kind, extra",
    [
        ("box", {"radius": 1.0}),
        ("house", {"height": 2.0}),
        ("cylinder", {"size": [1.0, 1.0, 1.0]}),
        ("cylinder", {"trunk_radius": 0.2}),
        ("sphere", {"height": 2.0}),
        ("sphere", {"trunk_height": 1.0}),
    ],
)
def test_field_of_another_kind_is_an_error(kind: str, extra: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="does not use"):
        EnvironmentObjectConfig(**_with(kind, **extra))


@pytest.mark.parametrize("size", [[0.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, float("nan"), 1.0], [1.0, 1.0, float("inf")]])
def test_bad_size_is_an_error(size: list[float]) -> None:
    with pytest.raises(ValidationError):
        EnvironmentObjectConfig(**_with("box", size=size))


@pytest.mark.parametrize("size", [[1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
def test_size_needs_three_values(size: list[float]) -> None:
    with pytest.raises(ValidationError):
        EnvironmentObjectConfig(**_with("box", size=size))


@pytest.mark.parametrize("field", ["radius", "height", "trunk_radius", "trunk_height"])
@pytest.mark.parametrize("bad", [0.0, -0.5, float("nan"), float("inf")])
def test_bad_fir_dimension_is_an_error(field: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        EnvironmentObjectConfig(**_with("fir", **{field: bad}))


@pytest.mark.parametrize("position", [[0.0], [0.0, 0.0, 0.0], [float("nan"), 0.0], [0.0, float("inf")]])
def test_bad_position_is_an_error(position: list[float]) -> None:
    with pytest.raises(ValidationError):
        EnvironmentObjectConfig(**_with("box", position=position))


@pytest.mark.parametrize("bad_z", [-0.1, float("nan"), float("inf")])
def test_bad_z_is_an_error(bad_z: float) -> None:
    with pytest.raises(ValidationError):
        EnvironmentObjectConfig(**_with("box", z=bad_z))


@pytest.mark.parametrize("yaw_deg", [0, 90, 180, 270])
def test_yaw_in_90_degree_steps_is_accepted(yaw_deg: int) -> None:
    assert EnvironmentObjectConfig(**_with("house", yaw_deg=yaw_deg)).yaw_deg == yaw_deg


@pytest.mark.parametrize("yaw_deg", [45, 360, -90, 91])
def test_other_yaw_is_an_error(yaw_deg: int) -> None:
    with pytest.raises(ValidationError):
        EnvironmentObjectConfig(**_with("house", yaw_deg=yaw_deg))


def test_yaw_on_round_kind_is_accepted_and_has_no_effect_on_fields() -> None:
    obj = EnvironmentObjectConfig(**_with("cylinder", yaw_deg=90))
    assert obj.radius == 0.6


def test_json_nan_literal_is_an_error() -> None:
    text = '{"kind": "sphere", "position": [0.0, 0.0], "radius": NaN}'
    with pytest.raises(ValidationError):
        EnvironmentObjectConfig.model_validate_json(text)


def test_to_object_equals_the_builder_call_for_every_kind() -> None:
    expected = {
        "box": box("o", (-1.0, 1.0), (0.3, 5.0, 2.0)),
        "house": house("o", (-4.0, 0.0), (6.0, 4.0, 5.0), yaw_deg=90),
        "cylinder": cylinder("o", (3.0, 3.0), 0.6, 6.0),
        "sphere": sphere("o", (0.0, 4.0), 0.8, z=3.0),
        "fir": fir("o", (1.0, -2.0), 1.2, 5.0, trunk_radius=0.2, trunk_height=1.0),
    }
    for kind, obj in expected.items():
        assert EnvironmentObjectConfig(**_VALID[kind]).to_object("o") == obj, kind


def test_to_object_uses_the_id_of_the_configuration() -> None:
    config = EnvironmentObjectConfig(**_with("sphere", id="ball-1"))
    assert config.to_object().id == "ball-1"


def test_to_object_argument_overrides_the_id() -> None:
    config = EnvironmentObjectConfig(**_with("sphere", id="ball-1"))
    assert config.to_object("ball-2").id == "ball-2"


def test_to_object_without_any_id_is_an_error() -> None:
    with pytest.raises(ValueError, match="no id"):
        EnvironmentObjectConfig(**_VALID["sphere"]).to_object()


def test_to_object_keeps_z_and_yaw() -> None:
    low, _ = EnvironmentObjectConfig(**_VALID["sphere"]).to_object("s").bounding_box(floor_z=1.0)
    assert low[2] == pytest.approx(1.0 + 3.0)
    low, high = EnvironmentObjectConfig(**_VALID["house"]).to_object("h").bounding_box()
    assert (low[:2] == pytest.approx([-6.0, -3.0])) and (high[:2] == pytest.approx([-2.0, 3.0]))


def test_fir_without_trunk_fields_uses_the_builder_defaults() -> None:
    config = EnvironmentObjectConfig(kind="fir", position=[1.0, -2.0], radius=1.2, height=5.0)
    assert config.to_object("f") == fir("f", (1.0, -2.0), 1.2, 5.0)


@pytest.mark.parametrize("changes", [{"trunk_radius": 1.2}, {"trunk_radius": 2.0}, {"trunk_height": 5.0}, {"trunk_height": 6.0}])
def test_fir_with_too_large_trunk_is_an_error_at_load_time(changes: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="trunk"):
        EnvironmentObjectConfig(**_with("fir", **changes))
