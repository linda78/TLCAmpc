"""Shapes and objects of the environment (houses, towers, fir trees, blocks).

Units are metres, z points up. Shapes only know their size; a Part places a shape.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, overload

import numpy as np


def _all_finite(values: Sequence[float]) -> bool:
   return all(math.isfinite(v) for v in values)


def _positive(*values: float) -> bool:
   """True if every value is a finite number greater than 0 (NaN and inf are rejected)."""
   return all(math.isfinite(v) and v > 0 for v in values)


@dataclass(frozen=True)
class Box:
   """Axis-aligned box.

   :param size: full side lengths (x, y, z), each a finite number greater than 0
   """

   size: tuple[float, float, float]

   def __post_init__(self) -> None:
      if len(self.size) != 3 or not _positive(*self.size):
         raise ValueError(f"Box size must be three finite values greater than 0, got {self.size}")


@dataclass(frozen=True)
class Cylinder:
   """Cylinder with its axis along z.

   :param radius: radius in metres, a finite number greater than 0
   :param height: full height in metres, a finite number greater than 0
   """

   radius: float
   height: float

   def __post_init__(self) -> None:
      if not _positive(self.radius, self.height):
         raise ValueError(
            f"Cylinder radius and height must be finite and greater than 0, got {self.radius}, {self.height}"
         )


@dataclass(frozen=True)
class Sphere:
   """Sphere.

   :param radius: radius in metres, a finite number greater than 0
   """

   radius: float

   def __post_init__(self) -> None:
      if not _positive(self.radius):
         raise ValueError(f"Sphere radius must be finite and greater than 0, got {self.radius}")


@dataclass(frozen=True)
class Cone:
   """Cone with its axis along z: base at the bottom, apex on top.

   :param radius: radius of the base in metres, a finite number greater than 0
   :param height: full height from base to apex in metres, a finite number greater than 0
   """

   radius: float
   height: float

   def __post_init__(self) -> None:
      if not _positive(self.radius, self.height):
         raise ValueError(
            f"Cone radius and height must be finite and greater than 0, got {self.radius}, {self.height}"
         )


type Shape = Box | Cylinder | Sphere | Cone

# A box for the solver in the form it already uses for obstacles: (center, half_extents), each shape (3,).
type BoxPrimitive = tuple[np.ndarray, np.ndarray]

_FLOOR_TOLERANCE = 1e-9
_MERGE_TOLERANCE = 1e-9

# Default proportions, used when a builder is not given the size (every size can be set).
FIR_TRUNK_HEIGHT_FRACTION = 0.2  # of the total height
FIR_TRUNK_RADIUS_FRACTION = 1 / 6  # of the crown radius
HOUSE_ROOF_FRACTION = 0.2  # of the total height; the walls get the rest


def shape_half_sizes(shape: Shape) -> tuple[float, float, float]:
   """Half the side lengths (x, y, z) of the bounding box of a shape.

   :param shape: a Box, Cylinder, Sphere or Cone
   :return: (half x, half y, half z) in metres
   """
   if isinstance(shape, Box):
      return (shape.size[0] / 2, shape.size[1] / 2, shape.size[2] / 2)
   if isinstance(shape, (Cylinder, Cone)):
      return (shape.radius, shape.radius, shape.height / 2)
   if isinstance(shape, Sphere):
      return (shape.radius, shape.radius, shape.radius)
   raise TypeError(f"Unknown shape: {shape!r}")


@dataclass(frozen=True)
class Part:
   """One shape placed inside an object.

   :param name: name of the part, for example "trunk" or "crown"
   :param shape: the shape of the part
   :param center: middle of the shape's bounding box (x, y, z) in the object's frame, finite values
   """

   name: str
   shape: Shape
   center: tuple[float, float, float]

   def __post_init__(self) -> None:
      if len(self.center) != 3 or not _all_finite(self.center):
         raise ValueError(f"Part center must be three finite values, got {self.center}")
      shape_half_sizes(self.shape)


def _part_contains(part: Part, point: Sequence[float]) -> bool:
   """Whether a point lies inside or on a part whose centre is in the same frame as the point."""
   dx, dy, dz = (float(p) - c for p, c in zip(point, part.center, strict=True))
   shape = part.shape
   if isinstance(shape, Box):
      return all(abs(d) <= s / 2 for d, s in zip((dx, dy, dz), shape.size, strict=True))
   if isinstance(shape, Sphere):
      return math.hypot(dx, dy, dz) <= shape.radius
   if abs(dz) > shape.height / 2:
      return False
   if isinstance(shape, Cylinder):
      return math.hypot(dx, dy) <= shape.radius
   # Cone: the radius shrinks from the base to zero at the apex.
   height_above_base = dz + shape.height / 2
   return math.hypot(dx, dy) <= shape.radius * (1 - height_above_base / shape.height)


@dataclass(frozen=True)
class EnvironmentObject:
   """An object of the environment, made of one or more parts.

   The object's own frame has its origin above the footpoint, with z = 0 at the lowest point
   of the parts. The world position of a part is (fx + cx, fy + cy, floor_z + z + cz).

   :param id: name of the object, for example "fir-1"
   :param kind: type of the object, for example "fir" or "house"
   :param footpoint: (x, y) centre of the footprint in metres, finite values
   :param parts: the parts, at least one; the lowest point of all parts must be at z = 0
   :param z: height of the lowest point above the floor in metres, a finite number of at least 0
   """

   id: str
   kind: str
   footpoint: tuple[float, float]
   parts: tuple[Part, ...]
   z: float = 0.0

   def __post_init__(self) -> None:
      if len(self.footpoint) != 2 or not _all_finite(self.footpoint):
         raise ValueError(f"Footpoint must be two finite values (x, y), got {self.footpoint}")
      if not math.isfinite(self.z) or self.z < 0:
         raise ValueError(f"Object {self.id!r}: z must be a finite number of at least 0, got {self.z}")
      if not self.parts:
         raise ValueError(f"Object {self.id!r} needs at least one part")
      lowest = min(p.center[2] - shape_half_sizes(p.shape)[2] for p in self.parts)
      if abs(lowest) > _FLOOR_TOLERANCE:
         raise ValueError(f"Object {self.id!r}: lowest point must be at local z = 0, got {lowest}")

   def world_parts(self, *, floor_z: float) -> list[Part]:
      """Parts with their centres in world coordinates.

      :param floor_z: height of the floor in metres, normally ``room.min[2]``
      :return: new parts with the same names and shapes, centres moved to the world frame
      """
      fx, fy = self.footpoint
      return [
         replace(p, center=(fx + p.center[0], fy + p.center[1], floor_z + self.z + p.center[2]))
         for p in self.parts
      ]

   def contains(self, point: Sequence[float], *, floor_z: float) -> bool:
      """Whether a point lies inside the object or on its surface (exact shapes).

      :param point: (x, y, z) in world coordinates, metres
      :param floor_z: height of the floor in metres, normally ``room.min[2]``
      """
      return any(_part_contains(part, point) for part in self.world_parts(floor_z=floor_z))

   def bounding_box(self, *, floor_z: float) -> tuple[np.ndarray, np.ndarray]:
      """Smallest axis-aligned box around all parts in world coordinates.

      :param floor_z: height of the floor in metres, normally ``room.min[2]``
      :return: (min corner, max corner), each an array of shape (3,)
      """
      lows = []
      highs = []
      for p in self.world_parts(floor_z=floor_z):
         center = np.asarray(p.center, dtype=float)
         half = np.asarray(shape_half_sizes(p.shape), dtype=float)
         lows.append(center - half)
         highs.append(center + half)
      return np.min(lows, axis=0), np.max(highs, axis=0)


_YAW_STEPS = (0, 90, 180, 270)

# _ROUND_YAW_NOTE: cylinder, sphere and fir are round about their vertical axis, so a turn changes
# nothing. They still take yaw_deg because the file format allows the field for every kind: the
# loader (T1.3) can then pass the same fields to every builder without a special case per kind,
# and a wrong value (for example 45) is an error for a fir just as for a house instead of being
# silently ignored. If a round kind ever gets an off-axis part, the turn then already works.


def _rotate_parts(parts: Sequence[Part], yaw_deg: int) -> list[Part]:
   """Turn parts about the vertical axis in steps of 90 degrees, seen from above.

   One 90 degree step maps a centre (x, y) to (-y, x) and swaps the x and y size of boxes.
   Round shapes keep their size, so only their centre moves.

   :param parts: parts in the object's frame
   :param yaw_deg: 0, 90, 180 or 270
   """
   if yaw_deg not in _YAW_STEPS:
      raise ValueError(f"yaw_deg must be one of {_YAW_STEPS}, got {yaw_deg}")
   turned = []
   for part in parts:
      x, y, cz = part.center
      shape = part.shape
      for _ in range(int(yaw_deg) // 90):
         x, y = -y, x
         if isinstance(shape, Box):
            shape = Box((shape.size[1], shape.size[0], shape.size[2]))
      turned.append(replace(part, shape=shape, center=(x, y, cz)))
   return turned


def _object(
   id: str,
   kind: str,
   footpoint: Sequence[float],
   parts: Sequence[Part],
   z: float,
   yaw_deg: int = 0,
) -> EnvironmentObject:
   return EnvironmentObject(
      id=id,
      kind=kind,
      footpoint=tuple(float(v) for v in footpoint),  # type: ignore[arg-type]
      parts=tuple(_rotate_parts(parts, yaw_deg)),
      z=float(z),
   )


def box(
   id: str, footpoint: Sequence[float], size: Sequence[float], z: float = 0.0, yaw_deg: int = 0
) -> EnvironmentObject:
   """Build a box standing on the floor.

   :param id: name of the object
   :param footpoint: (x, y) centre of the footprint in metres
   :param size: full side lengths (x, y, z) in metres, before turning
   :param z: height of the lowest point above the floor in metres
   :param yaw_deg: turn about the vertical axis, 0, 90, 180 or 270 degrees
   """
   full = tuple(float(v) for v in size)
   part = Part("body", Box(full), (0.0, 0.0, full[2] / 2))  # type: ignore[arg-type]
   return _object(id, "box", footpoint, [part], z, yaw_deg)


def cylinder(
   id: str, footpoint: Sequence[float], radius: float, height: float, z: float = 0.0, yaw_deg: int = 0
) -> EnvironmentObject:
   """Build a cylinder standing on the floor.

   :param id: name of the object
   :param footpoint: (x, y) centre of the footprint in metres
   :param radius: radius in metres
   :param height: full height in metres
   :param z: height of the lowest point above the floor in metres
   :param yaw_deg: 0, 90, 180 or 270 degrees; checked like for the other kinds, but without effect
      (see _ROUND_YAW_NOTE)
   """
   part = Part("body", Cylinder(radius, height), (0.0, 0.0, height / 2))
   return _object(id, "cylinder", footpoint, [part], z, yaw_deg)


def sphere(
   id: str, footpoint: Sequence[float], radius: float, z: float = 0.0, yaw_deg: int = 0
) -> EnvironmentObject:
   """Build a sphere resting on the floor.

   :param id: name of the object
   :param footpoint: (x, y) centre of the footprint in metres
   :param radius: radius in metres
   :param z: height of the lowest point above the floor in metres
   :param yaw_deg: 0, 90, 180 or 270 degrees; checked like for the other kinds, but without effect
      (see _ROUND_YAW_NOTE)
   """
   part = Part("body", Sphere(radius), (0.0, 0.0, radius))
   return _object(id, "sphere", footpoint, [part], z, yaw_deg)


def fir(
   id: str,
   footpoint: Sequence[float],
   radius: float,
   height: float,
   trunk_radius: float | None = None,
   trunk_height: float | None = None,
   z: float = 0.0,
   yaw_deg: int = 0,
) -> EnvironmentObject:
   """Build a fir tree: a cylinder trunk with a cone crown on top.

   :param id: name of the object
   :param footpoint: (x, y) centre of the footprint in metres
   :param radius: radius of the crown at its base in metres
   :param height: total height (trunk plus crown) in metres
   :param trunk_radius: radius of the trunk, default FIR_TRUNK_RADIUS_FRACTION of radius
   :param trunk_height: height of the trunk, default FIR_TRUNK_HEIGHT_FRACTION of height
   :param z: height of the lowest point above the floor in metres
   :param yaw_deg: 0, 90, 180 or 270 degrees; checked like for the other kinds, but without effect
      (see _ROUND_YAW_NOTE)
   """
   if not _positive(radius, height):
      raise ValueError(f"Fir radius and height must be finite and greater than 0, got {radius}, {height}")
   if trunk_radius is None:
      trunk_radius = radius * FIR_TRUNK_RADIUS_FRACTION
   if trunk_height is None:
      trunk_height = height * FIR_TRUNK_HEIGHT_FRACTION
   if trunk_radius >= radius or trunk_height >= height:
      raise ValueError(
         f"Fir trunk must be smaller than the tree: trunk_radius {trunk_radius} < radius {radius}, "
         f"trunk_height {trunk_height} < height {height}"
      )
   crown_height = height - trunk_height
   parts = [
      Part("trunk", Cylinder(trunk_radius, trunk_height), (0.0, 0.0, trunk_height / 2)),
      Part("crown", Cone(radius, crown_height), (0.0, 0.0, trunk_height + crown_height / 2)),
   ]
   return _object(id, "fir", footpoint, parts, z, yaw_deg)


def house(
   id: str, footpoint: Sequence[float], size: Sequence[float], z: float = 0.0, yaw_deg: int = 0
) -> EnvironmentObject:
   """Build a house: a box for the walls with a flat box roof over the full footprint.

   Walls and roof are two parts so that they can get their own colour later. For the solver
   they are one box, because ``solver_primitives`` merges stacked boxes of the same footprint.

   :param id: name of the object
   :param footpoint: (x, y) centre of the footprint in metres
   :param size: full side lengths (x, y, z) in metres, before turning; z is the total height
   :param z: height of the lowest point above the floor in metres
   :param yaw_deg: turn about the vertical axis, 0, 90, 180 or 270 degrees
   """
   lx, ly, lz = (float(v) for v in size)
   roof_height = lz * HOUSE_ROOF_FRACTION
   walls_height = lz - roof_height
   parts = [
      Part("walls", Box((lx, ly, walls_height)), (0.0, 0.0, walls_height / 2)),
      Part("roof", Box((lx, ly, roof_height)), (0.0, 0.0, walls_height + roof_height / 2)),
   ]
   return _object(id, "house", footpoint, parts, z, yaw_deg)


def composite(
   id: str, footpoint: Sequence[float], parts: Sequence[Part], z: float = 0.0, yaw_deg: int = 0
) -> EnvironmentObject:
   """Build an object from explicit parts; the lowest point is moved to the floor.

   The part centres are relative to the footpoint in x and y. Only z is shifted. A turn by
   yaw_deg moves the part centres around the footpoint and swaps the x and y size of boxes.

   :param id: name of the object
   :param footpoint: (x, y) centre of the footprint in metres
   :param parts: the parts, at least one, as they are before turning
   :param z: height of the lowest point above the floor in metres
   :param yaw_deg: turn about the vertical axis, 0, 90, 180 or 270 degrees
   """
   if not parts:
      raise ValueError(f"Object {id!r} needs at least one part")
   lowest = min(p.center[2] - shape_half_sizes(p.shape)[2] for p in parts)
   shifted = [replace(p, center=(p.center[0], p.center[1], p.center[2] - lowest)) for p in parts]
   return _object(id, "composite", footpoint, shifted, z, yaw_deg)


def _cone_slices(center: np.ndarray, cone: Cone, slices: int) -> list[BoxPrimitive]:
   """Stack of boxes around a cone: slice i is as wide as the cone at its lower edge."""
   base_z = center[2] - cone.height / 2
   slice_height = cone.height / slices
   boxes = []
   for i in range(slices):
      half_width = cone.radius * (1 - i / slices)
      box_center = np.array([center[0], center[1], base_z + (i + 0.5) * slice_height])
      boxes.append((box_center, np.array([half_width, half_width, slice_height / 2])))
   return boxes


def _box_primitive(part: Part) -> BoxPrimitive:
   return np.asarray(part.center, dtype=float), np.asarray(shape_half_sizes(part.shape), dtype=float)


def _merge_stacked_boxes(boxes: list[BoxPrimitive]) -> list[BoxPrimitive]:
   """Merge boxes with the same footprint (x, y centre and x, y size) that touch or overlap in z.

   Their union is again one box, so the solver gets one inequality instead of several, with the same
   geometry. A merged box takes the place of the first box of its group; the order stays otherwise.
   """
   merged = [(c.copy(), h.copy()) for c, h in boxes]
   changed = True
   while changed:
      changed = False
      for i in range(len(merged)):
         for j in range(i + 1, len(merged)):
            (ci, hi), (cj, hj) = merged[i], merged[j]
            same_footprint = np.allclose(ci[:2], cj[:2], rtol=0.0, atol=_MERGE_TOLERANCE) and np.allclose(
               hi[:2], hj[:2], rtol=0.0, atol=_MERGE_TOLERANCE
            )
            low_i, high_i = ci[2] - hi[2], ci[2] + hi[2]
            low_j, high_j = cj[2] - hj[2], cj[2] + hj[2]
            touching = low_j <= high_i + _MERGE_TOLERANCE and low_i <= high_j + _MERGE_TOLERANCE
            if same_footprint and touching:
               low, high = min(low_i, low_j), max(high_i, high_j)
               merged[i] = (
                  np.array([ci[0], ci[1], (low + high) / 2]),
                  np.array([hi[0], hi[1], (high - low) / 2]),
               )
               del merged[j]
               changed = True
               break
         if changed:
            break
   return merged


@overload
def solver_primitives(
   obj: EnvironmentObject, system: Literal["A"], slices: int = 6, *, floor_z: float
) -> list[BoxPrimitive]: ...


@overload
def solver_primitives(
   obj: EnvironmentObject, system: Literal["B"], slices: int = 6, *, floor_z: float
) -> list[Part]: ...


@overload
def solver_primitives(
   obj: EnvironmentObject, system: Literal["hybrid"], slices: int = 6, *, floor_z: float
) -> list[BoxPrimitive | Part]: ...


def solver_primitives(
   obj: EnvironmentObject,
   system: Literal["A", "B", "hybrid"],
   slices: int = 6,
   *,
   floor_z: float,
) -> list[BoxPrimitive] | list[Part] | list[BoxPrimitive | Part]:
   """Simplified shapes of an object for the solver, in world coordinates.

   - ``"A"``: axis-aligned boxes as (center, half_extents) arrays, the form the solver already uses
     for obstacles. A box stays one box, a cylinder or sphere becomes one box around it, and a cone
     becomes ``slices`` stacked boxes that enclose it.
   - ``"B"``: the parts themselves with world centres (boxes stay Box parts); ``slices`` is not used.
   - ``"hybrid"`` (the T1.1 decision): boxes as (center, half_extents) arrays, so they take the
     existing, unchanged box path in the solver, and round parts (cylinder, sphere, cone) as Part
     with world centres for their own distance functions; the boxes come first, then the round parts
     in their order. ``slices`` is not used.

   In ``"A"`` and ``"hybrid"`` boxes of one object with the same footprint that touch in z are merged
   into one box (a house is one box for the solver, not walls plus roof).

   :param obj: the object
   :param system: "A" (boxes), "B" (exact shapes) or "hybrid" (boxes plus exact round shapes)
   :param slices: number of boxes per cone for system "A", at least 1
   :param floor_z: height of the floor in metres, normally ``room.min[2]``
   :return: list of (center, half_extents) for "A", list of Part for "B", both mixed for "hybrid"
   """
   parts = obj.world_parts(floor_z=floor_z)
   if system == "B":
      return parts
   if system == "hybrid":
      boxes = _merge_stacked_boxes([_box_primitive(p) for p in parts if isinstance(p.shape, Box)])
      return [*boxes, *(p for p in parts if not isinstance(p.shape, Box))]
   if system != "A":
      raise ValueError(f"system must be 'A', 'B' or 'hybrid', got {system!r}")
   if isinstance(slices, bool) or not isinstance(slices, int) or slices < 1:
      raise ValueError(f"slices must be an integer of at least 1, got {slices!r}")
   result: list[BoxPrimitive] = []
   for part in parts:
      if isinstance(part.shape, Cone):
         result.extend(_cone_slices(np.asarray(part.center, dtype=float), part.shape, slices))
      else:
         result.append(_box_primitive(part))
   return _merge_stacked_boxes(result)
