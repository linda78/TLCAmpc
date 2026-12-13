from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationInfo, model_validator

from drone_sim.domain.environment import EnvironmentObject, box, cylinder, fir, house, sphere

ColorValue = str | list[float]

# Numbers in environment files: finite, and for sizes also greater than 0.
_Finite = Annotated[float, Field(allow_inf_nan=False)]
_Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]

EnvironmentKind = Literal["box", "house", "cylinder", "sphere", "fir"]

# Size fields each kind needs, and the ones it may have in addition.
_REQUIRED_SIZE_FIELDS: dict[str, frozenset[str]] = {
   "box": frozenset({"size"}),
   "house": frozenset({"size"}),
   "cylinder": frozenset({"radius", "height"}),
   "sphere": frozenset({"radius"}),
   "fir": frozenset({"radius", "height"}),
}
_OPTIONAL_SIZE_FIELDS: dict[str, frozenset[str]] = {
   "fir": frozenset({"trunk_radius", "trunk_height"}),
}
_SIZE_FIELDS = ("size", "radius", "height", "trunk_radius", "trunk_height")


class PhysicsSpec(BaseModel):
   type: str
   id: str | None = None
   params: dict[str, Any] = Field(default_factory=dict)


class ControllerSpec(BaseModel):
   type: str
   params: dict[str, Any] = Field(default_factory=dict)


class DroneConfig(BaseModel):
   drone_id: str
   start: list[float] = Field(..., min_length=3, max_length=3)
   waypoints: list[list[float]] = Field(default_factory=list)
   target: list[float] = Field(..., min_length=3, max_length=3)

   # Optional per-drone controller override (otherwise ScenarioConfig.controller is used).
   controller: ControllerSpec | None = None

   # Physics model ID referencing a PhysicsSpec by name (None = use global physics).
   physics: str | None = None

   # Drone physical radius (used for room clamping and visualization).
   radius: float = 0.2

   # Visualization / safety bubble radius around the drone.
   safety_zone: float = 1.0

   # Conservative stopping addition, like it is shown in the paper
   cons_stop: float = 0.0

   # Adaptive safety zone parameter. When set, the drone uses a velocity-dependent
   # safety radius: r(t) = r_min + alpha * ||v||^2 / (2 * U_max).
   # When None, the fixed safety_zone is used instead.
   alpha: float | None = None

   # Safety zone mode. "fixed" uses the static safety_zone, "adaptive" uses
   # velocity-dependent radius (requires alpha), "lstm" uses LSTM-predicted radii.
   # Default "fixed" is backward compatible with all existing configs.
   safety_zone_mode: Literal["fixed", "adaptive", "lstm"] = "fixed"

   # Colors used by the renderer. Each field accepts either:
   # - a matplotlib-compatible color string (e.g. "red", "tab:blue", "#ff00aa")
   # - an RGB list [r,g,b] either in 0..1 or 0..255.
   drone_color: ColorValue = "tab:blue"
   # If omitted, the renderer uses the drone_color.
   safety_color: ColorValue | None = None
   # If omitted, the renderer uses the drone_color.
   trace_color: ColorValue | None = None

   @model_validator(mode="after")
   def _validate_alpha(self) -> DroneConfig:
      if self.alpha is not None and self.alpha <= 0:
         raise ValueError("alpha must be positive when set")
      return self


class ObstacleConfig(BaseModel):
   center: list[float] = Field(..., min_length=3, max_length=3)
   half_extents: list[float] = Field(..., min_length=3, max_length=3)


class RoomConfig(BaseModel):
   """Axis-aligned room bounds used for visualization (and later constraints).
   """

   min: list[float] = Field(..., min_length=3, max_length=3)
   max: list[float] = Field(..., min_length=3, max_length=3)


class EnvironmentObjectConfig(BaseModel):
   """One object of the environment as written in a scenario or environment file.

   The fields depend on ``kind``: box and house need ``size``; cylinder needs ``radius`` and
   ``height``; sphere needs ``radius``; fir needs ``radius`` and ``height`` and may have
   ``trunk_radius`` and ``trunk_height``. A field that does not belong to the kind is an error,
   and so is a field name this class does not know (for example a typo).

   Units are metres and degrees. ``position`` is the centre of the footprint and ``z`` the height
   of the lowest point above the floor. ``yaw_deg`` turns box and house in 90 degree steps and
   has no effect on the round kinds. The ``id`` may be omitted; the scenario gives it a name.
   """

   model_config = ConfigDict(extra="forbid")

   id: str | None = None
   kind: EnvironmentKind
   position: list[_Finite] = Field(..., min_length=2, max_length=2)
   z: float = Field(0.0, ge=0, allow_inf_nan=False)
   size: list[_Positive] | None = Field(None, min_length=3, max_length=3)
   yaw_deg: Literal[0, 90, 180, 270] = 0
   radius: _Positive | None = None
   height: _Positive | None = None
   trunk_radius: _Positive | None = None
   trunk_height: _Positive | None = None

   @model_validator(mode="after")
   def _validate_fields_for_kind(self) -> EnvironmentObjectConfig:
      label = f"{self.kind} {self.id!r}" if self.id is not None else self.kind
      given = {name for name in _SIZE_FIELDS if getattr(self, name) is not None}
      required = _REQUIRED_SIZE_FIELDS[self.kind]
      missing = required - given
      if missing:
         raise ValueError(f"{label} needs {sorted(missing)}")
      unused = given - required - _OPTIONAL_SIZE_FIELDS.get(self.kind, frozenset())
      if unused:
         raise ValueError(f"{label} does not use {sorted(unused)}")
      return self

   @model_validator(mode="after")
   def _validate_domain_rules(self) -> EnvironmentObjectConfig:
      # Building the object once makes the rules of the domain builders errors at load time.
      self._build(self.id if self.id is not None else self.kind)
      return self

   def to_object(self, object_id: str | None = None) -> EnvironmentObject:
      """Build the domain object described by this configuration.

      :param object_id: name for the object; defaults to ``id`` of the configuration
      :return: the environment object, standing at ``position`` with its lowest point at ``z``
      :raises ValueError: if neither ``object_id`` nor ``id`` is set
      """
      name = object_id if object_id is not None else self.id
      if name is None:
         raise ValueError(f"{self.kind} has no id; pass object_id")
      return self._build(name)

   def _build(self, name: str) -> EnvironmentObject:
      if self.kind == "box":
         return box(name, self.position, self.size, self.z, self.yaw_deg)  # type: ignore[arg-type]
      if self.kind == "house":
         return house(name, self.position, self.size, self.z, self.yaw_deg)  # type: ignore[arg-type]
      if self.kind == "cylinder":
         return cylinder(name, self.position, self.radius, self.height, self.z)  # type: ignore[arg-type]
      if self.kind == "sphere":
         return sphere(name, self.position, self.radius, self.z)  # type: ignore[arg-type]
      return fir(
         name, self.position, self.radius, self.height, self.trunk_radius, self.trunk_height, self.z  # type: ignore[arg-type]
      )


class EnvironmentFileConfig(BaseModel):
   """Content of an environment file: a list of objects and optionally the room they stand in.

   Unknown top-level fields are errors, like in the objects.
   """

   model_config = ConfigDict(extra="forbid")

   objects: list[EnvironmentObjectConfig] = Field(default_factory=list)
   room: RoomConfig | None = None


def _build_environment_objects(configs: list[EnvironmentObjectConfig]) -> list[EnvironmentObject]:
   """Give every object a unique id and build the domain objects, keeping the order.

   An object without an id is called ``kind-N``, counted per kind and skipping names that are
   already used.

   :param configs: the objects in their final order
   :return: one environment object per configuration
   :raises ValueError: if two objects were given the same id
   """
   taken: set[str] = set()
   for config in configs:
      if config.id is None:
         continue
      if config.id in taken:
         raise ValueError(f"Duplicate environment object id {config.id!r}")
      taken.add(config.id)

   numbers: dict[str, int] = {}
   objects = []
   for config in configs:
      name = config.id
      if name is None:
         number = numbers.get(config.kind, 0)
         while name is None or name in taken:
            number += 1
            name = f"{config.kind}-{number}"
         numbers[config.kind] = number
         taken.add(name)
      objects.append(config.to_object(name))
   return objects


# Rounding allowance when testing whether an object fits into the room, in metres.
_ROOM_TOLERANCE = 1e-9


def _check_environment(objects: list[EnvironmentObject], room: RoomConfig | None, floor_z: float, drones: list[DroneConfig]) -> None:
   """Check that the objects fit into the room and leave the drones' start and target free.

   Only the drone centre is tested, not its radius or safety zone.

   :param objects: the environment objects
   :param room: room they have to lie in, or None to skip this check
   :param floor_z: height of the floor in metres
   :param drones: drones of the scenario
   :raises ValueError: for the first object outside the room or the first blocked point
   """
   for obj in objects:
      if room is not None:
         low, high = obj.bounding_box(floor_z=floor_z)
         for axis, name in enumerate("xyz"):
            if low[axis] < room.min[axis] - _ROOM_TOLERANCE or high[axis] > room.max[axis] + _ROOM_TOLERANCE:
               raise ValueError(
                  f"Environment object {obj.id!r} is outside the room in {name}: it reaches from "
                  f"{low[axis]:g} to {high[axis]:g}, the room from {room.min[axis]:g} to {room.max[axis]:g}"
               )
      for drone in drones:
         for label, point in (("start", drone.start), ("target", drone.target)):
            if obj.contains(point, floor_z=floor_z):
               raise ValueError(f"The {label} of drone {drone.drone_id!r} is inside environment object {obj.id!r}")


class ScenarioConfig(BaseModel):
   dt: float = 0.1
   physics: PhysicsSpec | list[PhysicsSpec]

   # Default controller used for drones that do not define DroneConfig.controller.
   controller: ControllerSpec

   # Optional coordinator used for distributed MPC neighbor discovery.
   coordinator: ControllerSpec | None = None

   # Communication radius for distributed MPC neighbor discovery.
   # When None, all drones are considered neighbors (backward compatible with centralized mode).
   # When set to a positive float, only drones within this distance are neighbors.
   comm_radius: float | None = None

   drones: list[DroneConfig]
   obstacles: list[ObstacleConfig] = Field(default_factory=list)

   # Environment objects written in the scenario, and a JSON file with more of them.
   # The merged and named result is in ``environment_objects``. A relative file name is looked
   # up next to the scenario file (pass ``context={"scenario_dir": ...}`` when validating) and
   # then in configs/environments/.
   environment: list[EnvironmentObjectConfig] = Field(default_factory=list)
   environment_file: str | None = None

   _environment_objects: list[EnvironmentObject] = PrivateAttr(default_factory=list)
   _environment_floor_z: float = PrivateAttr(default=0.0)

   # Optional visualization bounds.
   room: RoomConfig | None = None

   # Path to a trained LSTM model checkpoint (.pt file). Required when any
   # drone has safety_zone_mode="lstm". Defaults to None for backward compat.
   lstm_model_path: str | None = None

   # Look-ahead step index for LSTM uncertainty extraction (1-indexed).
   # When None, uses sigma[:horizon] (first H steps — small near-term sigma).
   # When set to N, uses sigma[N-1] (0-indexed) tiled across all H steps.
   # sigma grows with autoregressive step count: look_ahead=20 gives ~T/4
   # accumulated uncertainty, typically 3-5x larger than first-step sigma.
   # Start with 20 for H=4, T=80 models; increase if floor still dominates.
   lstm_look_ahead: int | None = None

   # Enable the BoF (Backoff-Function) safety-zone provider as a parallel
   # alternative to the LSTM provider. When True, BoFSafetyZoneProvider is
   # instantiated and supplied to coordinators in place of the LSTM one.
   # The actual tool call lives in BoFSafetyZoneProvider._call_bof_tool.
   bof_enabled: bool = False

   # Which BoF adapter to use. "library" calls Brian's BoFPredictor in-process
   # (default — no network IO in the MPC hot path). "rest" POSTs each history
   # window to a Flask endpoint at ``bof_url``.
   bof_backend: Literal["library", "rest"] = "library"

   # Endpoint base URL for the REST adapter, e.g. "http://localhost:5005".
   # Required when ``bof_backend == "rest"``.
   bof_url: str | None = None

   # When True, forward the velocity columns of the history buffer to BoF
   # (sends 6 columns instead of 3). The returned trajectory is sliced back
   # to (H, 3) by the adapter regardless. Default is positions only.
   bof_has_velocity: bool = False

   # History window size m (rows of [px,py,pz,vx,vy,vz]) the BoF predictor
   # expects per neighbor. Drives TrajectoryHistoryBuffer capacity.
   bof_history_size: int = 100

   # How many steps BoF predicts into the future per call. Independent of
   # the MPC horizon (which controls how far the planner enforces
   # constraints). The provider takes the first ``coordinator.params.horizon``
   # radii as the planner's per-step constraint and caches the full
   # ``bof_horizon``-length trajectory + radii for the GUI prediction tube.
   # Default 50 ≈ 5 s of lookahead at dt=0.1; bump to 100 for longer tubes.
   bof_horizon: int = 50

   # Time-decay constant for BoF's per-step σ growth. ``None`` (default)
   # leaves the predictor's σ flat over the horizon — radii are constant.
   # When set to a positive float, BoF scales radii by ``sqrt(1 + k/tau)``
   # at horizon step k, producing growing-funnel uncertainty that flows
   # through to both the MPC constraint and the GUI tube. Smaller tau =
   # faster growth (tau≈horizon/4 for visibly cone-shaped tubes).
   bof_growth_tau: float | None = None

   @property
   def environment_objects(self) -> list[EnvironmentObject]:
      """Objects of ``environment_file`` followed by those of ``environment``, all with an id."""
      return list(self._environment_objects)

   @property
   def environment_floor_z(self) -> float:
      """Height the environment objects stand on: ``room.min`` in z of the scenario or, without
      one, of the environment file; 0 without any room."""
      return self._environment_floor_z

   @model_validator(mode="after")
   def _build_environment(self, info: ValidationInfo) -> ScenarioConfig:
      configs = list(self.environment)
      room = self.room
      if self.environment_file is not None:
         # Imported here because environment_file imports the config classes of this module.
         from drone_sim.domain.environment_file import load_environment_file

         scenario_dir = (info.context or {}).get("scenario_dir")
         try:
            file_config = load_environment_file(self.environment_file, scenario_dir)
         except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc
         configs = file_config.objects + configs
         if room is None:
            room = file_config.room
      self._environment_objects = _build_environment_objects(configs)
      self._environment_floor_z = room.min[2] if room is not None else 0.0
      _check_environment(self._environment_objects, room, self._environment_floor_z, self.drones)
      return self

   @model_validator(mode="after")
   def _validate_bof(self) -> ScenarioConfig:
      if self.bof_backend == "rest" and not self.bof_url:
         raise ValueError("bof_url must be set when bof_backend='rest'")
      if self.bof_history_size <= 0:
         raise ValueError("bof_history_size must be positive")
      if self.bof_horizon <= 0:
         raise ValueError("bof_horizon must be positive")
      if self.bof_growth_tau is not None and self.bof_growth_tau <= 0:
         raise ValueError("bof_growth_tau must be positive when set")
      return self
