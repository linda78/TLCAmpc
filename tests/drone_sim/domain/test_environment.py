"""Tests for drone_sim.domain.environment."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from drone_sim.domain.constraints import points_to_box_dist
from drone_sim.domain.environment import (
   Box,
   Cone,
   Cylinder,
   EnvironmentObject,
   Part,
   Sphere,
   box,
   composite,
   cylinder,
   fir,
   house,
   shape_half_sizes,
   solver_primitives,
   sphere,
)


def test_box_keeps_size() -> None:
   assert Box((6.0, 4.0, 5.0)).size == (6.0, 4.0, 5.0)


@pytest.mark.parametrize(
   "size", [(0.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0), (float("nan"), 1.0, 1.0), (1.0, float("inf"), 1.0)]
)
def test_box_rejects_bad_size(size: tuple[float, ...]) -> None:
   with pytest.raises(ValueError):
      Box(size)


def test_box_is_frozen() -> None:
   box = Box((1.0, 1.0, 1.0))
   with pytest.raises(dataclasses.FrozenInstanceError):
      box.size = (2.0, 2.0, 2.0)


def test_cylinder_keeps_values() -> None:
   cyl = Cylinder(radius=0.6, height=6.0)
   assert (cyl.radius, cyl.height) == (0.6, 6.0)


@pytest.mark.parametrize("radius, height", [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0)])
def test_cylinder_rejects_bad_values(radius: float, height: float) -> None:
   with pytest.raises(ValueError):
      Cylinder(radius, height)


def test_cylinder_is_frozen() -> None:
   cyl = Cylinder(1.0, 1.0)
   with pytest.raises(dataclasses.FrozenInstanceError):
      cyl.radius = 2.0


def test_sphere_keeps_radius() -> None:
   assert Sphere(0.8).radius == 0.8


@pytest.mark.parametrize("radius", [0.0, -0.5])
def test_sphere_rejects_bad_radius(radius: float) -> None:
   with pytest.raises(ValueError):
      Sphere(radius)


def test_sphere_is_frozen() -> None:
   sphere = Sphere(1.0)
   with pytest.raises(dataclasses.FrozenInstanceError):
      sphere.radius = 2.0


def test_cone_keeps_values() -> None:
   cone = Cone(radius=1.2, height=4.0)
   assert (cone.radius, cone.height) == (1.2, 4.0)


@pytest.mark.parametrize("radius, height", [(0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0)])
def test_cone_rejects_bad_values(radius: float, height: float) -> None:
   with pytest.raises(ValueError):
      Cone(radius, height)


def test_cone_is_frozen() -> None:
   cone = Cone(1.0, 1.0)
   with pytest.raises(dataclasses.FrozenInstanceError):
      cone.height = 2.0


def _fir(footpoint: tuple[float, float] = (1.0, -2.0), z: float = 0.0) -> EnvironmentObject:
   return EnvironmentObject(
      id="fir-1",
      kind="fir",
      footpoint=footpoint,
      parts=(
         Part("trunk", Cylinder(0.2, 1.0), (0.0, 0.0, 0.5)),
         Part("crown", Cone(1.2, 4.0), (0.0, 0.0, 3.0)),
      ),
      z=z,
   )


@pytest.mark.parametrize(
   "shape, expected",
   [
      (Box((6.0, 4.0, 5.0)), (3.0, 2.0, 2.5)),
      (Cylinder(0.6, 6.0), (0.6, 0.6, 3.0)),
      (Sphere(0.8), (0.8, 0.8, 0.8)),
      (Cone(1.2, 4.0), (1.2, 1.2, 2.0)),
   ],
)
def test_shape_half_sizes(shape: Box | Cylinder | Sphere | Cone, expected: tuple[float, ...]) -> None:
   assert shape_half_sizes(shape) == pytest.approx(expected)


def test_shape_half_sizes_rejects_unknown_shape() -> None:
   with pytest.raises(TypeError):
      shape_half_sizes("not a shape")  # type: ignore[arg-type]


@pytest.mark.parametrize("center", [(0.0, 0.5), (0.0, float("nan"), 0.5), (float("inf"), 0.0, 0.5)])
def test_part_rejects_bad_center(center: tuple[float, ...]) -> None:
   with pytest.raises(ValueError):
      Part("trunk", Cylinder(0.2, 1.0), center)  # type: ignore[arg-type]


def test_object_rejects_no_parts() -> None:
   with pytest.raises(ValueError):
      EnvironmentObject("empty", "box", (0.0, 0.0), ())


@pytest.mark.parametrize("footpoint", [(0.0, 0.0, 0.0), (float("nan"), 0.0), (0.0, -float("inf"))])
def test_object_rejects_bad_footpoint(footpoint: tuple[float, ...]) -> None:
   part = Part("b", Box((1.0, 1.0, 1.0)), (0.0, 0.0, 0.5))
   with pytest.raises(ValueError):
      EnvironmentObject("b", "box", footpoint, (part,))  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_shapes_reject_non_finite_values(bad: float) -> None:
   for make in (
      lambda: Cylinder(bad, 1.0),
      lambda: Cylinder(1.0, bad),
      lambda: Sphere(bad),
      lambda: Cone(bad, 1.0),
      lambda: Cone(1.0, bad),
   ):
      with pytest.raises(ValueError):
         make()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_builders_reject_non_finite_sizes(bad: float) -> None:
   """A NaN size must not slip through the floor check (abs(nan) > tolerance is False)."""
   for make in (
      lambda: fir("f", (0.0, 0.0), 1.2, bad),
      lambda: fir("f", (0.0, 0.0), bad, 5.0),
      lambda: cylinder("c", (0.0, 0.0), 0.5, bad),
      lambda: sphere("s", (bad, 0.0), 0.5),
      lambda: house("h", (0.0, 0.0), (6.0, 4.0, bad)),
      lambda: box("b", (0.0, 0.0), (bad, 1.0, 1.0)),
   ):
      with pytest.raises(ValueError):
         make()


@pytest.mark.parametrize("center_z", [0.0, 0.4, 2.0])
def test_object_rejects_part_not_on_floor(center_z: float) -> None:
   part = Part("b", Box((1.0, 1.0, 1.0)), (0.0, 0.0, center_z))
   with pytest.raises(ValueError):
      EnvironmentObject("b", "box", (0.0, 0.0), (part,))


@pytest.mark.parametrize("bad_z", [-0.1, float("nan"), float("inf"), float("-inf")])
def test_object_rejects_negative_or_non_finite_z(bad_z: float) -> None:
   part = Part("b", Box((1.0, 1.0, 1.0)), (0.0, 0.0, 0.5))
   with pytest.raises(ValueError):
      EnvironmentObject("b", "box", (0.0, 0.0), (part,), z=bad_z)


@pytest.mark.parametrize("bad_z", [-1.0, float("nan")])
def test_builders_reject_negative_or_non_finite_z(bad_z: float) -> None:
   with pytest.raises(ValueError):
      box("b", (0.0, 0.0), (1.0, 1.0, 1.0), z=bad_z)
   with pytest.raises(ValueError):
      fir("f", (0.0, 0.0), 1.2, 5.0, z=bad_z)
   with pytest.raises(ValueError):
      house("h", (0.0, 0.0), (6.0, 4.0, 5.0), z=bad_z)


def test_world_parts_moves_centres_to_footpoint() -> None:
   parts = {p.name: p for p in _fir().world_parts(floor_z=0.0)}
   assert parts["trunk"].center == pytest.approx((1.0, -2.0, 0.5))
   assert parts["crown"].center == pytest.approx((1.0, -2.0, 3.0))


def test_world_parts_applies_floor_and_z() -> None:
   parts = {p.name: p for p in _fir(z=1.0).world_parts(floor_z=2.0)}
   assert parts["trunk"].center == pytest.approx((1.0, -2.0, 3.5))
   assert parts["crown"].center == pytest.approx((1.0, -2.0, 6.0))


def test_world_parts_keeps_shapes_and_leaves_object_unchanged() -> None:
   fir = _fir()
   world = fir.world_parts(floor_z=2.0)
   assert [p.shape for p in world] == [p.shape for p in fir.parts]
   assert fir.parts[0].center == (0.0, 0.0, 0.5)


def test_bounding_box_of_fir() -> None:
   low, high = _fir().bounding_box(floor_z=0.0)
   np.testing.assert_allclose(low, [-0.2, -3.2, 0.0])
   np.testing.assert_allclose(high, [2.2, -0.8, 5.0])


def test_bounding_box_lowest_point_is_floor_plus_z() -> None:
   low, high = _fir(z=1.0).bounding_box(floor_z=2.0)
   assert low[2] == pytest.approx(3.0)
   assert high[2] == pytest.approx(8.0)


def _part(obj: EnvironmentObject, name: str) -> Part:
   return next(p for p in obj.parts if p.name == name)


def test_box_builder() -> None:
   obj = box("wall-1", [-1.0, 1.0], [0.3, 5.0, 2.0])
   assert (obj.id, obj.kind, obj.footpoint) == ("wall-1", "box", (-1.0, 1.0))
   assert _part(obj, "body").shape == Box((0.3, 5.0, 2.0))
   assert _part(obj, "body").center == pytest.approx((0.0, 0.0, 1.0))


def test_cylinder_builder() -> None:
   obj = cylinder("tower-1", (3.0, 3.0), radius=0.6, height=6.0)
   assert obj.kind == "cylinder"
   assert _part(obj, "body").shape == Cylinder(0.6, 6.0)
   assert _part(obj, "body").center == pytest.approx((0.0, 0.0, 3.0))


def test_sphere_builder_rests_on_floor() -> None:
   obj = sphere("ball-1", (0.0, 4.0), radius=0.8)
   assert obj.kind == "sphere"
   assert _part(obj, "body").center == pytest.approx((0.0, 0.0, 0.8))


def test_fir_builder_uses_default_proportions() -> None:
   obj = fir("fir-1", (1.0, -2.0), radius=1.2, height=5.0)
   assert obj.kind == "fir"
   trunk, crown = _part(obj, "trunk"), _part(obj, "crown")
   assert (trunk.shape.radius, trunk.shape.height) == pytest.approx((0.2, 1.0))
   assert (crown.shape.radius, crown.shape.height) == pytest.approx((1.2, 4.0))
   assert trunk.center == pytest.approx((0.0, 0.0, 0.5))
   assert crown.center == pytest.approx((0.0, 0.0, 3.0))


def test_fir_builder_accepts_every_size() -> None:
   obj = fir("fir-2", (0.0, 0.0), radius=2.0, height=8.0, trunk_radius=0.5, trunk_height=2.0)
   assert _part(obj, "trunk").shape == Cylinder(0.5, 2.0)
   assert _part(obj, "crown").shape == Cone(2.0, 6.0)
   assert _part(obj, "crown").center == pytest.approx((0.0, 0.0, 5.0))


@pytest.mark.parametrize("trunk_radius, trunk_height", [(1.2, 1.0), (0.2, 5.0), (0.2, 6.0), (2.0, None)])
def test_fir_builder_rejects_trunk_not_smaller(trunk_radius: float, trunk_height: float | None) -> None:
   with pytest.raises(ValueError):
      fir("fir-1", (0.0, 0.0), 1.2, 5.0, trunk_radius=trunk_radius, trunk_height=trunk_height)


def test_house_builder_splits_walls_and_roof() -> None:
   obj = house("house-1", (-4.0, 0.0), [6.0, 4.0, 5.0])
   assert obj.kind == "house"
   walls, roof = _part(obj, "walls"), _part(obj, "roof")
   assert walls.shape.size == pytest.approx((6.0, 4.0, 4.0))
   assert roof.shape.size == pytest.approx((6.0, 4.0, 1.0))
   assert walls.center == pytest.approx((0.0, 0.0, 2.0))
   assert roof.center == pytest.approx((0.0, 0.0, 4.5))


def test_composite_builder_moves_lowest_point_to_floor() -> None:
   parts = [
      Part("pole", Cylinder(0.6, 5.0), (0.0, 0.0, 12.5)),
      Part("roof", Cone(0.8, 1.0), (0.0, 0.0, 15.5)),
   ]
   obj = composite("tower-2", (3.0, 3.0), parts)
   assert obj.kind == "composite"
   assert _part(obj, "pole").center == pytest.approx((0.0, 0.0, 2.5))
   assert _part(obj, "roof").center == pytest.approx((0.0, 0.0, 5.5))
   assert parts[0].center == (0.0, 0.0, 12.5)


def test_composite_builder_keeps_xy_offsets() -> None:
   parts = [Part("a", Box((1.0, 1.0, 1.0)), (2.0, 0.0, 0.5)), Part("b", Box((1.0, 1.0, 1.0)), (-2.0, 0.0, 0.5))]
   obj = composite("pair", (0.0, 0.0), parts)
   assert [p.center[:2] for p in obj.parts] == [(2.0, 0.0), (-2.0, 0.0)]


def test_composite_builder_rejects_no_parts() -> None:
   with pytest.raises(ValueError):
      composite("empty", (0.0, 0.0), [])


@pytest.mark.parametrize("floor_z, z", [(0.0, 0.0), (2.0, 0.0), (2.0, 1.5)])
def test_every_builder_puts_lowest_point_on_floor(floor_z: float, z: float) -> None:
   objects = [
      box("b", (0.0, 0.0), (1.0, 2.0, 3.0), z=z),
      cylinder("c", (0.0, 0.0), 0.5, 2.0, z=z),
      sphere("s", (0.0, 0.0), 0.7, z=z),
      fir("f", (0.0, 0.0), 1.2, 5.0, z=z),
      house("h", (0.0, 0.0), (6.0, 4.0, 5.0), z=z),
      composite("k", (0.0, 0.0), [Part("p", Sphere(1.0), (0.0, 0.0, 9.0))], z=z),
   ]
   for obj in objects:
      low, _ = obj.bounding_box(floor_z=floor_z)
      assert low[2] == pytest.approx(floor_z + z), obj.id


def test_builders_accept_lists_and_store_tuples() -> None:
   obj = house("h", [1, 2], [6, 4, 5])
   assert obj.footpoint == (1.0, 2.0)
   assert isinstance(obj.parts, tuple)


@pytest.mark.parametrize("yaw_deg, expected", [(0, (6.0, 4.0)), (90, (4.0, 6.0)), (180, (6.0, 4.0)), (270, (4.0, 6.0))])
def test_house_yaw_swaps_x_and_y(yaw_deg: int, expected: tuple[float, float]) -> None:
   obj = house("house-1", (0.0, 0.0), [6.0, 4.0, 5.0], yaw_deg=yaw_deg)
   low, high = obj.bounding_box(floor_z=0.0)
   assert tuple(high[:2] - low[:2]) == pytest.approx(expected)
   assert high[2] - low[2] == pytest.approx(5.0)


def test_house_yaw_keeps_footpoint_as_centre() -> None:
   low, high = house("house-1", (-4.0, 0.0), [6.0, 4.0, 5.0], yaw_deg=90).bounding_box(floor_z=0.0)
   np.testing.assert_allclose(low, [-6.0, -3.0, 0.0])
   np.testing.assert_allclose(high, [-2.0, 3.0, 5.0])


def test_box_yaw_swaps_size() -> None:
   obj = box("wall-1", (0.0, 0.0), [0.3, 5.0, 2.0], yaw_deg=90)
   assert _part(obj, "body").shape == Box((5.0, 0.3, 2.0))


@pytest.mark.parametrize(
   "yaw_deg, expected",
   [(0, (2.0, 0.0)), (90, (0.0, 2.0)), (180, (-2.0, 0.0)), (270, (0.0, -2.0))],
)
def test_composite_yaw_moves_part_centres(yaw_deg: int, expected: tuple[float, float]) -> None:
   parts = [Part("a", Sphere(0.5), (2.0, 0.0, 0.5))]
   obj = composite("k", (0.0, 0.0), parts, yaw_deg=yaw_deg)
   assert obj.parts[0].center[:2] == pytest.approx(expected)
   assert obj.parts[0].center[2] == pytest.approx(0.5)


def test_composite_yaw_turns_offset_box() -> None:
   parts = [Part("a", Box((2.0, 1.0, 1.0)), (2.0, 0.0, 0.5))]
   part = composite("k", (0.0, 0.0), parts, yaw_deg=90).parts[0]
   assert part.shape == Box((1.0, 2.0, 1.0))
   assert part.center == pytest.approx((0.0, 2.0, 0.5))


def test_yaw_leaves_round_shapes_unchanged() -> None:
   parts = [Part("p", Cylinder(0.6, 5.0), (0.0, 0.0, 2.5)), Part("c", Cone(0.8, 1.0), (0.0, 0.0, 5.5))]
   obj = composite("tower", (3.0, 3.0), parts, yaw_deg=90)
   assert [p.shape for p in obj.parts] == [p.shape for p in parts]


@pytest.mark.parametrize("yaw_deg", [45, 360, -90, 91])
def test_yaw_rejects_other_angles(yaw_deg: int) -> None:
   with pytest.raises(ValueError):
      house("h", (0.0, 0.0), (6.0, 4.0, 5.0), yaw_deg=yaw_deg)
   with pytest.raises(ValueError):
      box("b", (0.0, 0.0), (1.0, 1.0, 1.0), yaw_deg=yaw_deg)
   with pytest.raises(ValueError):
      composite("k", (0.0, 0.0), [Part("p", Sphere(1.0), (0.0, 0.0, 1.0))], yaw_deg=yaw_deg)
   with pytest.raises(ValueError):
      cylinder("c", (0.0, 0.0), 0.5, 2.0, yaw_deg=yaw_deg)
   with pytest.raises(ValueError):
      sphere("s", (0.0, 0.0), 0.5, yaw_deg=yaw_deg)
   with pytest.raises(ValueError):
      fir("f", (0.0, 0.0), 1.2, 5.0, yaw_deg=yaw_deg)


@pytest.mark.parametrize("yaw_deg", [90, 180, 270])
def test_round_kinds_accept_yaw_without_effect(yaw_deg: int) -> None:
   """cylinder, sphere and fir take yaw_deg like every kind of the file format; a turn changes nothing."""
   builders = [
      lambda yaw: cylinder("c", (1.0, 2.0), 0.5, 2.0, yaw_deg=yaw),
      lambda yaw: sphere("s", (1.0, 2.0), 0.5, yaw_deg=yaw),
      lambda yaw: fir("f", (1.0, 2.0), 1.2, 5.0, yaw_deg=yaw),
   ]
   for build in builders:
      turned, plain = build(yaw_deg), build(0)
      assert [p.shape for p in turned.parts] == [p.shape for p in plain.parts]
      assert [p.center for p in turned.parts] == [p.center for p in plain.parts]
      for a, b in zip(turned.bounding_box(floor_z=0.0), plain.bounding_box(floor_z=0.0)):
         np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("yaw_deg", [0, 90, 180, 270])
def test_yaw_keeps_lowest_point_on_floor(yaw_deg: int) -> None:
   obj = house("h", (1.0, 1.0), (6.0, 4.0, 5.0), z=1.0, yaw_deg=yaw_deg)
   low, _ = obj.bounding_box(floor_z=2.0)
   assert low[2] == pytest.approx(3.0)


def test_system_a_box_is_one_box() -> None:
   boxes = solver_primitives(box("b", (1.0, 2.0), (2.0, 4.0, 6.0)), "A", floor_z=0.0)
   assert len(boxes) == 1
   center, half = boxes[0]
   np.testing.assert_allclose(center, [1.0, 2.0, 3.0])
   np.testing.assert_allclose(half, [1.0, 2.0, 3.0])


@pytest.mark.parametrize(
   "obj, half",
   [
      (cylinder("c", (0.0, 0.0), 0.6, 6.0), [0.6, 0.6, 3.0]),
      (sphere("s", (0.0, 0.0), 0.8), [0.8, 0.8, 0.8]),
   ],
)
def test_system_a_round_shape_is_one_box(obj: EnvironmentObject, half: list[float]) -> None:
   boxes = solver_primitives(obj, "A", floor_z=0.0)
   assert len(boxes) == 1
   np.testing.assert_allclose(boxes[0][1], half)


@pytest.mark.parametrize("slices, count", [(1, 2), (3, 4), (6, 7)])
def test_system_a_fir_box_count(slices: int, count: int) -> None:
   assert len(solver_primitives(_fir(), "A", slices=slices, floor_z=0.0)) == count


def test_system_a_fir_three_slices() -> None:
   boxes = solver_primitives(_fir(), "A", slices=3, floor_z=0.0)
   trunk_center, trunk_half = boxes[0]
   np.testing.assert_allclose(trunk_center, [1.0, -2.0, 0.5])
   np.testing.assert_allclose(trunk_half, [0.2, 0.2, 0.5])
   third = 4.0 / 3
   for i, (center, half) in enumerate(boxes[1:]):
      width = 1.2 * (1 - i / 3)
      np.testing.assert_allclose(center, [1.0, -2.0, 1.0 + (i + 0.5) * third])
      np.testing.assert_allclose(half, [width, width, third / 2])


def test_system_a_slices_stack_without_gap() -> None:
   crown = solver_primitives(_fir(), "A", slices=6, floor_z=0.0)[1:]
   tops = [c[2] + h[2] for c, h in crown]
   bottoms = [c[2] - h[2] for c, h in crown]
   assert bottoms[0] == pytest.approx(1.0)
   assert tops[-1] == pytest.approx(5.0)
   assert bottoms[1:] == pytest.approx(tops[:-1])


def test_system_a_house_is_one_box() -> None:
   """Walls and roof have the same footprint, so the solver gets one box of the full height."""
   boxes = solver_primitives(house("h", (1.0, 2.0), (6.0, 4.0, 5.0)), "A", floor_z=-5.0)
   assert len(boxes) == 1
   np.testing.assert_allclose(boxes[0][0], [1.0, 2.0, -2.5])
   np.testing.assert_allclose(boxes[0][1], [3.0, 2.0, 2.5])


def test_house_keeps_walls_and_roof_as_parts() -> None:
   """The merge is only for the solver; the object keeps both parts for drawing and colours."""
   obj = house("h", (0.0, 0.0), (6.0, 4.0, 5.0))
   assert [p.name for p in obj.parts] == ["walls", "roof"]
   assert [p.name for p in solver_primitives(obj, "B", floor_z=0.0)] == ["walls", "roof"]


def test_merge_keeps_boxes_with_other_footprint_or_gap() -> None:
   parts = [
      Part("low", Box((2.0, 2.0, 1.0)), (0.0, 0.0, 0.5)),
      Part("narrow", Box((1.0, 2.0, 1.0)), (0.0, 0.0, 1.5)),
      Part("shifted", Box((2.0, 2.0, 1.0)), (0.5, 0.0, 2.5)),
      Part("floating", Box((2.0, 2.0, 1.0)), (0.0, 0.0, 4.0)),
   ]
   boxes = solver_primitives(composite("k", (0.0, 0.0), parts), "A", floor_z=0.0)
   assert len(boxes) == 4


def test_merge_joins_three_stacked_boxes_in_any_order() -> None:
   parts = [
      Part("top", Box((2.0, 2.0, 1.0)), (0.0, 0.0, 2.5)),
      Part("bottom", Box((2.0, 2.0, 1.0)), (0.0, 0.0, 0.5)),
      Part("middle", Box((2.0, 2.0, 1.0)), (0.0, 0.0, 1.5)),
   ]
   boxes = solver_primitives(composite("k", (0.0, 0.0), parts), "A", floor_z=0.0)
   assert len(boxes) == 1
   np.testing.assert_allclose(boxes[0][0], [0.0, 0.0, 1.5])
   np.testing.assert_allclose(boxes[0][1], [1.0, 1.0, 1.5])


def test_system_a_uses_floor_and_z() -> None:
   center, half = solver_primitives(box("b", (0.0, 0.0), (1.0, 1.0, 2.0), z=1.0), "A", floor_z=2.0)[0]
   assert center[2] - half[2] == pytest.approx(3.0)


def test_system_b_fir_gives_world_parts() -> None:
   parts = solver_primitives(_fir(), "B", floor_z=0.0)
   assert [p.name for p in parts] == ["trunk", "crown"]
   assert isinstance(parts[1].shape, Cone)
   assert (parts[1].shape.radius, parts[1].shape.height) == pytest.approx((1.2, 4.0))
   assert parts[1].center == pytest.approx((1.0, -2.0, 3.0))


def test_system_b_ignores_slices() -> None:
   assert len(solver_primitives(_fir(), "B", slices=6, floor_z=0.0)) == 2


def test_hybrid_fir_gives_round_parts() -> None:
   prims = solver_primitives(_fir(), "hybrid", floor_z=0.0)
   assert all(isinstance(p, Part) for p in prims)
   assert [type(p.shape) for p in prims] == [Cylinder, Cone]


@pytest.mark.parametrize(
   "obj, expected_center, expected_half",
   [
      (box("b", (1.0, 2.0), (2.0, 4.0, 6.0)), [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
      (house("h", (0.0, 0.0), (6.0, 4.0, 5.0), yaw_deg=90), [0.0, 0.0, 2.5], [2.0, 3.0, 2.5]),
   ],
   ids=["box", "house"],
)
def test_hybrid_box_objects_give_solver_boxes(
   obj: EnvironmentObject, expected_center: list[float], expected_half: list[float]
) -> None:
   """Boxes come in the (center, half_extents) form of the existing solver path, a house as one box."""
   prims = solver_primitives(obj, "hybrid", floor_z=0.0)
   assert len(prims) == 1
   center, half = prims[0]
   np.testing.assert_allclose(center, expected_center)
   np.testing.assert_allclose(half, expected_half)


def test_hybrid_box_equals_system_a_box() -> None:
   """For box objects hybrid and A are the same, so the box path stays bit-identical."""
   obj = house("h", (-4.0, 0.0), (6.0, 4.0, 5.0), z=1.0, yaw_deg=90)
   (ca, ha), = solver_primitives(obj, "A", floor_z=-5.0)
   (cb, hb), = solver_primitives(obj, "hybrid", floor_z=-5.0)
   assert ca.tolist() == cb.tolist() and ha.tolist() == hb.tolist()


def test_hybrid_mixed_composite_gives_boxes_then_round_parts() -> None:
   parts = [
      Part("base", Box((2.0, 2.0, 1.0)), (0.0, 0.0, 0.5)),
      Part("pole", Cylinder(0.3, 3.0), (0.0, 0.0, 2.5)),
      Part("ball", Sphere(0.5), (0.0, 0.0, 4.5)),
   ]
   prims = solver_primitives(composite("k", (1.0, 1.0), parts), "hybrid", slices=3, floor_z=0.0)
   assert isinstance(prims[0], tuple)
   np.testing.assert_allclose(prims[0][0], [1.0, 1.0, 0.5])
   assert [p.name for p in prims[1:]] == ["pole", "ball"]
   assert prims[2].center == pytest.approx((1.0, 1.0, 4.5))


@pytest.mark.parametrize("system", ["A", "B", "hybrid"])
def test_solver_primitives_needs_floor_z(system: str) -> None:
   with pytest.raises(TypeError):
      solver_primitives(_fir(), system)  # type: ignore[call-overload]


def test_world_parts_and_bounding_box_need_floor_z() -> None:
   with pytest.raises(TypeError):
      _fir().world_parts()  # type: ignore[call-arg]
   with pytest.raises(TypeError):
      _fir().bounding_box()  # type: ignore[call-arg]


def test_solver_primitives_rejects_unknown_system() -> None:
   with pytest.raises(ValueError):
      solver_primitives(_fir(), "C", floor_z=0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("slices", [0, -1, 2.5, True])
def test_system_a_rejects_bad_slices(slices: int) -> None:
   with pytest.raises(ValueError):
      solver_primitives(_fir(), "A", slices=slices, floor_z=0.0)


def _surface_points(part: Part, count: int, rng: np.random.Generator) -> np.ndarray:
   """Points on the true surface of a part (world centre), including edges and corners."""
   c = np.asarray(part.center, dtype=float)
   shape = part.shape
   if isinstance(shape, Sphere):
      v = rng.normal(size=(count, 3))
      return c + shape.radius * v / np.linalg.norm(v, axis=1, keepdims=True)
   if isinstance(shape, Box):
      half = np.asarray(shape.size) / 2
      pts = rng.uniform(-1.0, 1.0, size=(count, 3))
      axis = rng.integers(0, 3, size=count)
      pts[np.arange(count), axis] = rng.choice([-1.0, 1.0], size=count)
      corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float)
      return c + np.vstack([pts, corners]) * half
   bottom = c[2] - shape.height / 2
   angle = rng.uniform(0.0, 2 * np.pi, size=count)
   t = rng.uniform(0.0, 1.0, size=count)
   if isinstance(shape, Cylinder):
      side_r = np.full(count, shape.radius)
   else:
      side_r = shape.radius * (1 - t)
   side = np.column_stack([side_r * np.cos(angle), side_r * np.sin(angle), bottom + t * shape.height])
   disc_r = shape.radius * np.sqrt(rng.uniform(0.0, 1.0, size=count))
   base = np.column_stack([disc_r * np.cos(angle), disc_r * np.sin(angle), np.full(count, bottom)])
   rim = np.column_stack([shape.radius * np.cos(angle), shape.radius * np.sin(angle), np.full(count, bottom)])
   pts = [side, base, rim]
   if isinstance(shape, Cylinder):
      top = bottom + shape.height
      pts.append(np.column_stack([base[:, 0], base[:, 1], np.full(count, top)]))
      pts.append(np.column_stack([rim[:, 0], rim[:, 1], np.full(count, top)]))
   else:
      pts.append(np.array([[0.0, 0.0, bottom + shape.height]]))
   return c * [1.0, 1.0, 0.0] + np.vstack(pts)


def _largest_gap(points: np.ndarray, boxes: list[tuple[np.ndarray, np.ndarray]]) -> float:
   """Largest distance of any point to its nearest box; at most 0 means every point is enclosed."""
   dists = np.stack([points_to_box_dist(points, center, half, eps=0.0) for center, half in boxes])
   return float(np.max(np.min(dists, axis=0)))


_ENCLOSURE_OBJECTS = [
   fir("fir-1", (1.0, -2.0), 1.2, 5.0),
   fir("fir-2", (0.0, 0.0), 2.0, 8.0, trunk_radius=0.5, trunk_height=2.0, z=1.0),
   cylinder("tower-1", (3.0, 3.0), 0.6, 6.0),
   sphere("ball-1", (0.0, 4.0), 0.8, z=3.0),
   box("wall-1", (-1.0, 1.0), (0.3, 5.0, 2.0), yaw_deg=90),
   house("house-1", (-4.0, 0.0), (6.0, 4.0, 5.0), yaw_deg=90),
   composite(
      "tower-2",
      (2.0, 1.0),
      [Part("pole", Cylinder(0.6, 5.0), (1.0, 0.0, 2.5)), Part("roof", Cone(0.8, 1.0), (1.0, 0.0, 5.5))],
      yaw_deg=270,
   ),
]


@pytest.mark.parametrize("slices", [1, 3, 6])
@pytest.mark.parametrize("obj", _ENCLOSURE_OBJECTS, ids=lambda o: o.id)
def test_system_a_encloses_true_shape(obj: EnvironmentObject, slices: int) -> None:
   rng = np.random.default_rng(0)
   floor_z = 0.5
   points = np.vstack([_surface_points(p, 2000, rng) for p in obj.world_parts(floor_z=floor_z)])
   boxes = solver_primitives(obj, "A", slices=slices, floor_z=floor_z)
   assert _largest_gap(points, boxes) <= 1e-9


def test_enclosure_check_finds_points_outside() -> None:
   rng = np.random.default_rng(0)
   crown = _fir().world_parts(floor_z=0.0)[1]
   points = _surface_points(crown, 2000, rng)
   too_thin = [
      (center, half * [0.9, 0.9, 1.0]) for center, half in solver_primitives(_fir(), "A", slices=3, floor_z=0.0)[1:]
   ]
   assert _largest_gap(points, too_thin) > 0.05


def test_surface_points_lie_on_the_cone() -> None:
   rng = np.random.default_rng(0)
   crown = _fir().world_parts(floor_z=0.0)[1]
   points = _surface_points(crown, 500, rng)
   rho = np.hypot(points[:, 0] - 1.0, points[:, 1] + 2.0)
   height_above_base = points[:, 2] - 1.0
   assert np.all(height_above_base >= -1e-12) and np.all(height_above_base <= 4.0 + 1e-12)
   assert np.all(rho <= 1.2 * (1 - height_above_base / 4.0) + 1e-12)


def test_system_a_one_slice_cone_is_base_box() -> None:
   _, crown_half = solver_primitives(_fir(), "A", slices=1, floor_z=0.0)[1]
   np.testing.assert_allclose(crown_half, [1.2, 1.2, 2.0])


def test_system_a_turned_house_box() -> None:
   (_, half), = solver_primitives(house("h", (0.0, 0.0), (6.0, 4.0, 5.0), yaw_deg=90), "A", floor_z=0.0)
   np.testing.assert_allclose(half, [2.0, 3.0, 2.5])


_CONTAINS_CASES = [
   # box with full size (2, 4, 6) on the floor
   (box("b", (0.0, 0.0), (2.0, 4.0, 6.0)), (0.0, 0.0, 3.0), True),
   (box("b", (0.0, 0.0), (2.0, 4.0, 6.0)), (1.0, 2.0, 6.0), True),
   (box("b", (0.0, 0.0), (2.0, 4.0, 6.0)), (1.01, 0.0, 3.0), False),
   (box("b", (0.0, 0.0), (2.0, 4.0, 6.0)), (0.0, 2.01, 3.0), False),
   (box("b", (0.0, 0.0), (2.0, 4.0, 6.0)), (0.0, 0.0, 6.01), False),
   # sphere with radius 1 on the floor, centre at z = 1
   (sphere("s", (0.0, 0.0), 1.0), (0.0, 0.0, 1.0), True),
   (sphere("s", (0.0, 0.0), 1.0), (1.0, 0.0, 1.0), True),
   # in the corner of the bounding box, but outside the sphere
   (sphere("s", (0.0, 0.0), 1.0), (0.7, 0.7, 1.7), False),
   # cylinder with radius 1 and height 2
   (cylinder("c", (0.0, 0.0), 1.0, 2.0), (0.0, 1.0, 2.0), True),
   (cylinder("c", (0.0, 0.0), 1.0, 2.0), (0.8, 0.8, 1.0), False),
   (cylinder("c", (0.0, 0.0), 1.0, 2.0), (0.0, 0.0, 2.01), False),
   # fir: trunk radius 0.2 up to z = 1, crown from radius 1.2 at z = 1 to the apex at z = 5
   (fir("f", (0.0, 0.0), 1.2, 5.0), (0.0, 0.0, 0.5), True),
   (fir("f", (0.0, 0.0), 1.2, 5.0), (0.5, 0.0, 0.5), False),
   (fir("f", (0.0, 0.0), 1.2, 5.0), (0.59, 0.0, 3.0), True),
   (fir("f", (0.0, 0.0), 1.2, 5.0), (0.61, 0.0, 3.0), False),
   (fir("f", (0.0, 0.0), 1.2, 5.0), (0.0, 0.0, 5.0), True),
   (fir("f", (0.0, 0.0), 1.2, 5.0), (0.0, 0.0, 5.01), False),
]


@pytest.mark.parametrize("obj, point, inside", _CONTAINS_CASES)
def test_contains_uses_the_exact_shapes(obj: EnvironmentObject, point: tuple[float, ...], inside: bool) -> None:
   assert obj.contains(point, floor_z=0.0) is inside


def test_contains_uses_footpoint_floor_and_z() -> None:
   obj = box("b", (10.0, -10.0), (1.0, 1.0, 1.0), z=2.0)
   assert obj.contains((10.0, -10.0, 4.5), floor_z=2.0)
   assert not obj.contains((10.0, -10.0, 3.5), floor_z=2.0)
   assert not obj.contains((0.0, 0.0, 4.5), floor_z=2.0)
