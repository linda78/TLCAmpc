"""Tests for drone_sim.domain.config module.

Tests Pydantic model validation for:
- PhysicsSpec, ControllerSpec
- DroneConfig
- ObstacleConfig, RoomConfig
- ScenarioConfig
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from drone_sim.domain.config import (PhysicsSpec, ControllerSpec, DroneConfig, ObstacleConfig, RoomConfig, ScenarioConfig)
from drone_sim.gui.direct_backend import DirectBackend
from drone_sim.gui.replay_backend import ReplayBackend


class TestPhysicsSpec:
   """Tests for PhysicsSpec model."""

   def test_physics_spec_valid(self):
      """Test PhysicsSpec creation with valid inputs."""
      spec = PhysicsSpec(type="linear_kinematics", params={"dt": 0.1})
      assert spec.type == "linear_kinematics"
      assert spec.params == {"dt": 0.1}

   def test_physics_spec_default_params(self):
      """Test PhysicsSpec uses empty dict for params by default."""
      spec = PhysicsSpec(type="custom_physics")
      assert spec.type == "custom_physics"
      assert spec.params == {}

   def test_physics_spec_missing_type_raises(self):
      """Test PhysicsSpec raises ValidationError when type is missing."""
      with pytest.raises(ValidationError, match="type"):
         PhysicsSpec()  # type: ignore[call-arg]


class TestControllerSpec:
   """Tests for ControllerSpec model."""

   def test_controller_spec_valid(self):
      """Test ControllerSpec creation with valid inputs."""
      spec = ControllerSpec(type="mpc_agent", params={"horizon": 10})
      assert spec.type == "mpc_agent"
      assert spec.params["horizon"] == 10

   def test_controller_spec_default_params(self):
      """Test ControllerSpec uses empty dict for params by default."""
      spec = ControllerSpec(type="pid")
      assert spec.params == {}

   def test_controller_spec_missing_type_raises(self):
      """Test ControllerSpec raises ValidationError when type is missing."""
      with pytest.raises(ValidationError, match="type"):
         ControllerSpec()  # type: ignore[call-arg]


class TestDroneConfig:
   """Tests for DroneConfig model."""

   def test_drone_config_valid_minimal(self):
      """Test DroneConfig with minimal required fields."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])
      assert cfg.drone_id == "d1"
      assert cfg.start == [0.0, 0.0, 0.0]
      assert cfg.target == [5.0, 5.0, 5.0]
      assert cfg.waypoints == []
      assert cfg.radius == 0.2  # default
      assert cfg.safety_zone == 1.0  # default

   def test_drone_config_valid_full(self):
      """Test DroneConfig with all fields specified."""
      cfg = DroneConfig(
         drone_id="drone-alpha",
         start=[1.0, 2.0, 3.0],
         waypoints=[[2.0, 3.0, 4.0], [3.0, 4.0, 5.0]],
         target=[10.0, 10.0, 10.0],
         controller=ControllerSpec(type="mpc_agent"),
         radius=0.3,
         safety_zone=1.5,
         cons_stop=0.1,
         drone_color="red",
         safety_color="orange",
         trace_color="blue"
      )
      assert cfg.drone_id == "drone-alpha"
      assert len(cfg.waypoints) == 2
      assert cfg.radius == 0.3
      assert cfg.cons_stop == 0.1

   def test_drone_config_start_wrong_length_raises(self):
      """Test DroneConfig raises ValidationError for start with wrong length."""
      with pytest.raises(ValidationError, match="start"):
         DroneConfig(drone_id="d1", start=[0.0, 0.0], target=[5.0, 5.0, 5.0])

   def test_drone_config_target_wrong_length_raises(self):
      """Test DroneConfig raises ValidationError for target with wrong length."""
      with pytest.raises(ValidationError, match="target"):
         DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0])

   def test_drone_config_missing_drone_id_raises(self):
      """Test DroneConfig raises ValidationError when drone_id is missing."""
      with pytest.raises(ValidationError, match="drone_id"):
         DroneConfig(start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])  # type: ignore[call-arg]

   def test_drone_config_color_as_rgb_list(self):
      """Test DroneConfig accepts RGB list for colors."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0], drone_color=[0.5, 0.2, 0.8])
      assert cfg.drone_color == [0.5, 0.2, 0.8]

   def test_drone_config_edge_case_zero_radius(self):
      """Test DroneConfig allows zero radius (edge case)."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0], radius=0.0)
      assert cfg.radius == 0.0

   def test_drone_config_edge_case_empty_waypoints(self):
      """Test DroneConfig with explicit empty waypoints."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], waypoints=[], target=[5.0, 5.0, 5.0])
      assert cfg.waypoints == []

   def test_drone_config_default_alpha_is_none(self):
      """Test default config has alpha=None (fixed mode)."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])
      assert cfg.alpha is None

   def test_drone_config_with_alpha(self):
      """Test setting alpha makes config adaptive."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0], alpha=0.5)
      assert cfg.alpha == 0.5

   def test_drone_config_alpha_must_be_positive(self):
      """Test alpha=0 or alpha=-1 raises validation error."""
      with pytest.raises(ValidationError, match="alpha must be positive"):
         DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0], alpha=0.0)
      with pytest.raises(ValidationError, match="alpha must be positive"):
         DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0], alpha=-1.0)

   def test_drone_config_existing_configs_unchanged(self):
      """Test existing config without alpha works exactly as before."""
      cfg = DroneConfig(
         drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0],
         radius=0.3, safety_zone=1.5, cons_stop=0.1,
      )
      assert cfg.alpha is None
      assert cfg.radius == 0.3
      assert cfg.safety_zone == 1.5
      assert cfg.cons_stop == 0.1


class TestDroneConfigSafetyZoneMode:
   """Tests for DroneConfig.safety_zone_mode field (Phase 23)."""

   def test_default_is_fixed(self):
      """Default safety_zone_mode is 'fixed' — backward compatible."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])
      assert cfg.safety_zone_mode == "fixed"

   def test_accepts_adaptive_mode(self):
      """safety_zone_mode='adaptive' is valid."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0],
                        safety_zone_mode="adaptive")
      assert cfg.safety_zone_mode == "adaptive"

   def test_accepts_lstm_mode(self):
      """safety_zone_mode='lstm' is valid."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0],
                        safety_zone_mode="lstm")
      assert cfg.safety_zone_mode == "lstm"

   def test_invalid_mode_raises(self):
      """Unknown safety_zone_mode raises ValidationError."""
      with pytest.raises(ValidationError):
         DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0],
                     safety_zone_mode="unknown_mode")

   def test_existing_configs_unaffected(self):
      """Existing DroneConfig without safety_zone_mode still works (backward compat)."""
      cfg = DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0],
                        radius=0.3, safety_zone=1.5, cons_stop=0.1, alpha=0.5)
      assert cfg.safety_zone_mode == "fixed"  # default
      assert cfg.alpha == 0.5  # existing field unchanged


class TestObstacleConfig:
   """Tests for ObstacleConfig model."""

   def test_obstacle_config_valid(self):
      """Test ObstacleConfig creation with valid inputs."""
      obs = ObstacleConfig(center=[2.0, 3.0, 4.0], half_extents=[0.5, 0.5, 0.5])
      assert obs.center == [2.0, 3.0, 4.0]
      assert obs.half_extents == [0.5, 0.5, 0.5]

   def test_obstacle_config_center_wrong_length_raises(self):
      """Test ObstacleConfig raises ValidationError for center with wrong length."""
      with pytest.raises(ValidationError, match="center"):
         ObstacleConfig(center=[1.0, 2.0], half_extents=[0.5, 0.5, 0.5])

   def test_obstacle_config_missing_half_extents_raises(self):
      """Test ObstacleConfig raises ValidationError when half_extents is missing."""
      with pytest.raises(ValidationError):
         ObstacleConfig(center=[1.0, 2.0, 3.0])  # missing half_extents

   def test_obstacle_config_edge_case_zero_half_extents(self):
      """Test ObstacleConfig allows zero half_extents (point obstacle)."""
      obs = ObstacleConfig(center=[0.0, 0.0, 0.0], half_extents=[0.0, 0.0, 0.0])
      assert obs.half_extents == [0.0, 0.0, 0.0]


class TestRoomConfig:
   """Tests for RoomConfig model."""

   def test_room_config_valid(self):
      """Test RoomConfig creation with valid inputs."""
      room = RoomConfig(min=[-10.0, -10.0, 0.0], max=[10.0, 10.0, 10.0])
      assert room.min == [-10.0, -10.0, 0.0]
      assert room.max == [10.0, 10.0, 10.0]

   def test_room_config_min_wrong_length_raises(self):
      """Test RoomConfig raises ValidationError for min with wrong length."""
      with pytest.raises(ValidationError, match="min"):
         RoomConfig(min=[-10.0, -10.0], max=[10.0, 10.0, 10.0])

   def test_room_config_max_wrong_length_raises(self):
      """Test RoomConfig raises ValidationError for max with wrong length."""
      with pytest.raises(ValidationError, match="max"):
         RoomConfig(min=[-10.0, -10.0, 0.0], max=[10.0, 10.0])


class TestScenarioConfig:
   """Tests for ScenarioConfig model."""

   def test_scenario_config_valid_minimal(self):
      """Test ScenarioConfig with minimal required fields."""
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])]
      )
      assert cfg.dt == 0.1
      assert cfg.coordinator is None
      assert cfg.obstacles == []
      assert cfg.room is None

   def test_scenario_config_valid_full(self):
      """Test ScenarioConfig with all fields specified."""
      cfg = ScenarioConfig(
         dt=0.05,
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent", params={"horizon": 10}),
         coordinator=ControllerSpec(type="mpc_central", params={"horizon": 5}),
         drones=[
            DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0]),
            DroneConfig(drone_id="d2", start=[5.0, 5.0, 5.0], target=[0.0, 0.0, 0.0])
         ],
         obstacles=[ObstacleConfig(center=[2.5, 2.5, 2.5], half_extents=[0.3, 0.3, 0.3])],
         room=RoomConfig(min=[-10.0, -10.0, 0.0], max=[10.0, 10.0, 10.0])
      )
      assert cfg.dt == 0.05
      assert len(cfg.drones) == 2
      assert len(cfg.obstacles) == 1
      assert cfg.room is not None

   def test_scenario_config_missing_physics_raises(self):
      """Test ScenarioConfig raises ValidationError when physics is missing."""
      with pytest.raises(ValidationError, match="physics"):
         ScenarioConfig(
            controller=ControllerSpec(type="mpc_agent"),
            drones=[DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])]
         )  # type: ignore[call-arg]

   def test_scenario_config_missing_controller_raises(self):
      """Test ScenarioConfig raises ValidationError when controller is missing."""
      with pytest.raises(ValidationError, match="controller"):
         ScenarioConfig(
            physics=PhysicsSpec(type="linear_kinematics"),
            drones=[DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])]
         )  # type: ignore[call-arg]

   def test_scenario_config_missing_drones_raises(self):
      """Test ScenarioConfig raises ValidationError when drones is missing."""
      with pytest.raises(ValidationError, match="drones"):
         ScenarioConfig(
            physics=PhysicsSpec(type="linear_kinematics"),
            controller=ControllerSpec(type="mpc_agent"),
         )  # type: ignore[call-arg]

   def test_scenario_config_edge_case_empty_drones_list(self):
      """Test ScenarioConfig allows empty drones list (edge case)."""
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[],
      )
      assert cfg.drones == []

   def test_scenario_config_edge_case_zero_dt(self):
      """Test ScenarioConfig allows zero dt (edge case, though impractical)."""
      cfg = ScenarioConfig(
         dt=0.0,
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])]
      )
      assert cfg.dt == 0.0

   def test_scenario_config_many_drones(self):
      """Test ScenarioConfig with many drones."""
      drones = [DroneConfig(drone_id=f"d{i}", start=[float(i), 0.0, 0.0], target=[float(i), 10.0, 10.0]) for i in range(100)]
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=drones,
      )
      assert len(cfg.drones) == 100

   def test_scenario_config_default_lstm_model_path_is_none(self):
      """Default lstm_model_path is None — backward compatible."""
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])]
      )
      assert cfg.lstm_model_path is None

   def test_scenario_config_accepts_lstm_model_path(self):
      """ScenarioConfig accepts a string lstm_model_path."""
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])],
         lstm_model_path="/path/to/model.pt"
      )
      assert cfg.lstm_model_path == "/path/to/model.pt"


class TestScenarioConfigBoF:
   """Tests for the BoF-related ScenarioConfig fields and validator."""

   def _drone(self):
      return DroneConfig(drone_id="d1", start=[0.0, 0.0, 0.0], target=[5.0, 5.0, 5.0])

   def test_defaults(self):
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[self._drone()],
      )
      assert cfg.bof_enabled is False
      assert cfg.bof_backend == "library"
      assert cfg.bof_url is None
      assert cfg.bof_has_velocity is False
      assert cfg.bof_history_size == 100
      assert cfg.bof_horizon == 50
      assert cfg.bof_growth_tau is None

   def test_library_backend_does_not_require_url(self):
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[self._drone()],
         bof_enabled=True,
         bof_backend="library",
      )
      assert cfg.bof_url is None

   def test_rest_backend_requires_url(self):
      with pytest.raises(ValidationError, match="bof_url"):
         ScenarioConfig(
            physics=PhysicsSpec(type="linear_kinematics"),
            controller=ControllerSpec(type="mpc_agent"),
            drones=[self._drone()],
            bof_enabled=True,
            bof_backend="rest",
         )

   def test_rest_backend_with_url_ok(self):
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[self._drone()],
         bof_enabled=True,
         bof_backend="rest",
         bof_url="http://localhost:5050",
      )
      assert cfg.bof_url == "http://localhost:5050"

   def test_invalid_backend_raises(self):
      with pytest.raises(ValidationError):
         ScenarioConfig(
            physics=PhysicsSpec(type="linear_kinematics"),
            controller=ControllerSpec(type="mpc_agent"),
            drones=[self._drone()],
            bof_backend="grpc",  # not in Literal
         )  # type: ignore[arg-type]

   def test_history_size_must_be_positive(self):
      with pytest.raises(ValidationError, match="bof_history_size"):
         ScenarioConfig(
            physics=PhysicsSpec(type="linear_kinematics"),
            controller=ControllerSpec(type="mpc_agent"),
            drones=[self._drone()],
            bof_history_size=0,
         )

   def test_bof_horizon_must_be_positive(self):
      with pytest.raises(ValidationError, match="bof_horizon"):
         ScenarioConfig(
            physics=PhysicsSpec(type="linear_kinematics"),
            controller=ControllerSpec(type="mpc_agent"),
            drones=[self._drone()],
            bof_horizon=0,
         )

   def test_bof_growth_tau_accepts_positive(self):
      cfg = ScenarioConfig(
         physics=PhysicsSpec(type="linear_kinematics"),
         controller=ControllerSpec(type="mpc_agent"),
         drones=[self._drone()],
         bof_growth_tau=12.0,
      )
      assert cfg.bof_growth_tau == 12.0

   def test_bof_growth_tau_zero_or_negative_raises(self):
      with pytest.raises(ValidationError, match="bof_growth_tau"):
         ScenarioConfig(
            physics=PhysicsSpec(type="linear_kinematics"),
            controller=ControllerSpec(type="mpc_agent"),
            drones=[self._drone()],
            bof_growth_tau=0.0,
         )
      with pytest.raises(ValidationError, match="bof_growth_tau"):
         ScenarioConfig(
            physics=PhysicsSpec(type="linear_kinematics"),
            controller=ControllerSpec(type="mpc_agent"),
            drones=[self._drone()],
            bof_growth_tau=-1.0,
         )


_BOX = {"kind": "box", "position": [0.0, 0.0], "size": [1.0, 1.0, 1.0]}
_SPHERE = {"kind": "sphere", "position": [2.0, 0.0], "radius": 0.5}
_SCENARIO = Path(__file__).resolve().parents[3] / "configs" / "narrow_gap" / "NarrowGapBaseline.json"


def _scenario(**changes):
   return {**json.loads(_SCENARIO.read_text(encoding="utf-8")), **changes}


def _write_env(folder, name, objects):
   folder.mkdir(parents=True, exist_ok=True)
   path = folder / name
   path.write_text(json.dumps({"objects": objects}), encoding="utf-8")
   return path


class TestScenarioEnvironment:
   """Tests for the environment fields of ScenarioConfig."""

   def test_scenario_without_environment_has_no_objects(self):
      cfg = ScenarioConfig.model_validate(_scenario())
      assert cfg.environment == []
      assert cfg.environment_file is None
      assert cfg.environment_objects == []

   def test_inline_objects_are_built_in_order_with_names(self):
      cfg = ScenarioConfig.model_validate(_scenario(environment=[_BOX, _SPHERE, _BOX]))
      assert [o.id for o in cfg.environment_objects] == ["box-1", "sphere-1", "box-2"]
      assert [o.kind for o in cfg.environment_objects] == ["box", "sphere", "box"]

   def test_automatic_id_skips_a_given_one(self):
      cfg = ScenarioConfig.model_validate(_scenario(environment=[_BOX, {**_BOX, "id": "box-1"}]))
      assert [o.id for o in cfg.environment_objects] == ["box-2", "box-1"]

   def test_duplicate_inline_id_is_an_error(self):
      objects = [{**_BOX, "id": "a"}, {**_SPHERE, "id": "a"}]
      with pytest.raises(ValidationError, match="Duplicate environment object id 'a'"):
         ScenarioConfig.model_validate(_scenario(environment=objects))

   def test_file_objects_come_first(self, tmp_path):
      _write_env(tmp_path, "env.json", [_SPHERE])
      cfg = ScenarioConfig.model_validate(
         _scenario(environment_file="env.json", environment=[_BOX]), context={"scenario_dir": tmp_path}
      )
      assert [o.id for o in cfg.environment_objects] == ["sphere-1", "box-1"]
      assert len(cfg.environment) == 1

   def test_duplicate_id_between_file_and_inline_is_an_error(self, tmp_path):
      path = _write_env(tmp_path, "env.json", [{**_SPHERE, "id": "a"}])
      with pytest.raises(ValidationError, match="Duplicate"):
         ScenarioConfig.model_validate(_scenario(environment_file=str(path), environment=[{**_BOX, "id": "a"}]))

   def test_absolute_file_path_needs_no_context(self, tmp_path):
      path = _write_env(tmp_path, "env.json", [_BOX])
      cfg = ScenarioConfig.model_validate(_scenario(environment_file=str(path)))
      assert [o.id for o in cfg.environment_objects] == ["box-1"]

   def test_relative_file_without_context_is_not_found(self, tmp_path):
      _write_env(tmp_path, "only_next_to_scenario.json", [_BOX])
      with pytest.raises(ValidationError, match="not found"):
         ScenarioConfig.model_validate(_scenario(environment_file="only_next_to_scenario.json"))

   def test_bad_environment_file_is_a_validation_error(self, tmp_path):
      path = _write_env(tmp_path, "env.json", [{**_BOX, "radus": 1.0}])
      with pytest.raises(ValidationError, match="radus"):
         ScenarioConfig.model_validate(_scenario(environment_file=str(path)))

   def test_saved_copy_does_not_add_the_file_objects_twice(self, tmp_path):
      _write_env(tmp_path, "env.json", [_SPHERE])
      context = {"scenario_dir": tmp_path}
      first = ScenarioConfig.model_validate(_scenario(environment_file="env.json", environment=[_BOX]), context=context)
      second = ScenarioConfig.model_validate_json(first.model_dump_json(), context=context)
      assert second.environment_objects == first.environment_objects

   def test_environment_objects_returns_a_copy(self):
      cfg = ScenarioConfig.model_validate(_scenario(environment=[_BOX]))
      cfg.environment_objects.clear()
      assert len(cfg.environment_objects) == 1

   @pytest.mark.parametrize("backend_class", [DirectBackend, ReplayBackend])
   def test_gui_backends_find_the_file_next_to_the_scenario(self, tmp_path, backend_class):
      _write_env(tmp_path, "env.json", [_BOX])
      scenario_path = tmp_path / "scenario.json"
      scenario_path.write_text(json.dumps(_scenario(environment_file="env.json")), encoding="utf-8")
      backend = backend_class()
      backend.load_config(scenario_path)
      assert [o.id for o in backend._cfg.environment_objects] == ["box-1"]


_ROOM = {"min": [-5.0, -5.0, -5.0], "max": [5.0, 5.0, 5.0]}


def _box_around(point, floor_z=-5.0):
   """A 1 m box in an environment file or scenario with the point at its centre."""
   return {"kind": "box", "position": [point[0], point[1]], "size": [1.0, 1.0, 1.0], "z": point[2] - floor_z - 0.5}


class TestScenarioEnvironmentChecks:
   """Objects must lie inside the room and leave the drones' start and target free."""

   def test_object_touching_the_walls_is_inside(self):
      wall = {"kind": "box", "position": [0.0, 0.0], "size": [10.0, 1.0, 10.0]}
      cfg = ScenarioConfig.model_validate(_scenario(room=_ROOM, environment=[wall]))
      assert len(cfg.environment_objects) == 1

   @pytest.mark.parametrize("changes, axis", [
      ({"position": [4.6, 0.0]}, "in x"),
      ({"position": [0.0, -4.6]}, "in y"),
      ({"z": 9.5}, "in z"),
   ])
   def test_object_outside_the_room_is_an_error(self, changes, axis):
      with pytest.raises(ValidationError, match=f"'box-1' is outside the room {axis}"):
         ScenarioConfig.model_validate(_scenario(room=_ROOM, environment=[{**_BOX, **changes}]))

   def test_without_any_room_there_is_no_room_check(self):
      cfg = ScenarioConfig.model_validate(_scenario(room=None, environment=[{**_BOX, "position": [100.0, 0.0]}]))
      assert cfg.environment_floor_z == 0.0

   def test_floor_is_the_bottom_of_the_room(self):
      cfg = ScenarioConfig.model_validate(_scenario(room=_ROOM, environment=[_BOX]))
      assert cfg.environment_floor_z == -5.0

   def test_room_of_the_file_is_used_when_the_scenario_has_none(self, tmp_path):
      path = tmp_path / "env.json"
      path.write_text(json.dumps({"room": {"min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 1.0]},
                                  "objects": [{**_BOX, "position": [3.0, 0.0]}]}), encoding="utf-8")
      with pytest.raises(ValidationError, match="outside the room"):
         ScenarioConfig.model_validate(_scenario(room=None, environment_file=str(path)))

   def test_room_of_the_scenario_wins_over_the_file(self, tmp_path):
      path = tmp_path / "env.json"
      path.write_text(json.dumps({"room": {"min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 1.0]},
                                  "objects": [{**_BOX, "position": [3.0, 0.0]}]}), encoding="utf-8")
      cfg = ScenarioConfig.model_validate(_scenario(room=_ROOM, environment_file=str(path)))
      assert cfg.environment_floor_z == -5.0
      assert cfg.room.max == [5.0, 5.0, 5.0]

   @pytest.mark.parametrize("label", ["start", "target"])
   @pytest.mark.parametrize("index", [0, 1])
   def test_object_on_a_start_or_target_is_an_error(self, label, index):
      drone = _scenario()["drones"][index]
      with pytest.raises(ValidationError, match=f"The {label} of drone '{drone['drone_id']}' is inside"):
         ScenarioConfig.model_validate(_scenario(room=_ROOM, environment=[_box_around(drone[label])]))

   def test_object_from_the_file_is_checked_too(self, tmp_path):
      path = _write_env(tmp_path, "env.json", [_box_around(_scenario()["drones"][0]["start"])])
      with pytest.raises(ValidationError, match="is inside environment object"):
         ScenarioConfig.model_validate(_scenario(room=_ROOM, environment_file=str(path)))

   def test_old_obstacles_are_not_checked(self):
      start = _scenario()["drones"][0]["start"]
      obstacle = {"center": start, "half_extents": [1.0, 1.0, 1.0]}
      cfg = ScenarioConfig.model_validate(_scenario(obstacles=[obstacle]))
      assert len(cfg.obstacles) == 1
