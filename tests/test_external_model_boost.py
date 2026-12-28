"""Tests for external-model acceleration: C-API ego/trajectory builders, NativeCityMapHandle,
batched wave inference, pipelined C++20/GPU execution, and ModelLoader fast paths.
"""

from __future__ import annotations

import math
import pathlib
import sqlite3
import struct
import sys
import types
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import pytest
from test_native_features_and_fast_pdf import _write_epsg4326_gpkg

from nuplan._fast.external_eval import try_fast_execute_external_planner_runners
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.metric_handoff import consume_pending_metric_handoff, metric_file_handoff_context
from nuplan._fast.native_map_api import (
    _UNSUPPORTED_GPKG_CACHE,
    clear_native_backed_map_api_cache,
    get_native_backed_map_api,
)
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.planning.metrics.evaluation_metrics.base.metric_base import MetricBase
from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import DrivableAreaComplianceStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import EgoLaneChangeStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_lon_acceleration import EgoLonAccelerationStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_mean_speed import EgoMeanSpeedStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route import (
    EgoProgressAlongExpertRouteStatistics,
)
from nuplan.planning.metrics.metric_engine import MetricsEngine
from nuplan.planning.metrics.metric_result import MetricStatistics, MetricStatisticsType, Statistic
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.history.simulation_history import SimulationHistory
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks, Observation
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner, PlannerInitialization, PlannerInput
from nuplan.planning.simulation.runner.executor import execute_runners
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation import Simulation
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.utils.multithreading.worker_sequential import Sequential


def _f64_bits(v: float) -> bytes:
    if math.isnan(v):
        return b"NaN"
    return struct.pack("!d", float(v))


def _create_synthetic_db(
    db_path: pathlib.Path,
    log_name: str,
    map_name: str,
    map_version: str,
    x0: float,
    y0: float,
    scenario_specs: List[Tuple[int, float, int]],
) -> List[Tuple[str, int]]:
    """Create a synthetic SQLite nuPlan DB with multiple scenarios.

    ``scenario_specs`` is a list of ``(n_frames, dx_offset, n_agents)`` tuples.
    Returns ``[(initial_lidar_token_hex, initial_timestamp_us), ...]``.
    """
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE log (
            token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER,
            logfile TEXT, location TEXT, map_version TEXT
        );
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT, model TEXT);
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL,
            qw REAL, qx REAL, qy REAL, qz REAL,
            vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL, epsg INTEGER
        );
        CREATE TABLE scene (
            token BLOB PRIMARY KEY, log_token BLOB, name TEXT,
            goal_ego_pose_token BLOB, roadblock_ids TEXT
        );
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            filename TEXT, timestamp INTEGER
        );
        CREATE TABLE scenario_tag (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT, agent_track_token BLOB
        );
        CREATE TABLE track (
            token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL
        );
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB,
            x REAL, y REAL, z REAL, width REAL, length REAL, height REAL,
            vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL
        );
        CREATE TABLE traffic_light_status (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, lane_connector_id INTEGER, status TEXT
        );
        """
    )
    log_tok = b"LOG0000000000001"
    lidar_tok = b"LID0000000000001"
    cur.execute(
        "INSERT INTO log VALUES (?,?,?,?,?,?,?)",
        (log_tok, "pacifica", "2024-01-01", 0, log_name, map_name, map_version),
    )
    cur.execute("INSERT INTO lidar VALUES (?,?,?,?)", (lidar_tok, log_tok, "MergedPointCloud", "sim"))
    cat_veh = b"CAT_VEH_00000001"
    cat_ped = b"CAT_PED_00000002"
    cat_cone = b"CAT_CON_00000003"
    cur.execute("INSERT INTO category VALUES (?,?)", (cat_veh, "vehicle"))
    cur.execute("INSERT INTO category VALUES (?,?)", (cat_ped, "pedestrian"))
    cur.execute("INSERT INTO category VALUES (?,?)", (cat_cone, "traffic_cone"))

    results: List[Tuple[str, int]] = []
    dt_us = 100_000  # 10 Hz
    t_cursor = 10_000_000

    for si, (n_frames, dx_off, n_agents) in enumerate(scenario_specs):
        scene_tok = f"SCN_{si:012d}".encode()
        track_toks: List[bytes] = []
        for ai in range(n_agents):
            tt = f"TRK_{si:04d}_{ai:07d}".encode()
            cat = cat_veh if ai % 3 == 0 else (cat_ped if ai % 3 == 1 else cat_cone)
            w, ln, h = (2.0, 4.5, 1.6) if cat == cat_veh else ((0.7, 0.7, 1.7) if cat == cat_ped else (0.4, 0.4, 0.8))
            cur.execute("INSERT INTO track VALUES (?,?,?,?,?)", (tt, cat, w, ln, h))
            track_toks.append(tt)

        ego_toks = [f"EGO_{si:04d}_{fi:07d}".encode() for fi in range(n_frames)]
        lpc_toks = [f"LPC_{si:04d}_{fi:07d}".encode() for fi in range(n_frames)]
        goal_tok = ego_toks[-1]
        cur.execute("INSERT INTO scene VALUES (?,?,?,?,?)", (scene_tok, log_tok, f"scene_{si}", goal_tok, "5000 5001"))

        for fi in range(n_frames):
            ts = t_cursor + fi * dt_us
            x = x0 + dx_off + 0.8 * fi
            y = y0
            cur.execute(
                "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    ego_toks[fi],
                    ts,
                    x,
                    y,
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    8.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    32611,
                ),
            )
            nxt = lpc_toks[fi + 1] if fi + 1 < n_frames else b""
            prv = lpc_toks[fi - 1] if fi > 0 else b""
            cur.execute(
                "INSERT INTO lidar_pc VALUES (?,?,?,?,?,?,?,?)",
                (lpc_toks[fi], nxt, prv, ego_toks[fi], lidar_tok, scene_tok, f"f_{si}_{fi}.pcd", ts),
            )
            for ai, tt in enumerate(track_toks):
                box_tok = f"BOX_{si:03d}_{fi:04d}_{ai:03d}".encode()
                ax = x + 15.0 + 4.0 * ai
                ay = y - 1.0 + 1.5 * (ai % 3)
                cur.execute(
                    "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (box_tok, lpc_toks[fi], tt, None, None, ax, ay, 0.0, 2.0, 4.5, 1.6, 5.0, 0.0, 0.0, 0.0, 1.0),
                )

        init_fi = 3
        cur.execute(
            "INSERT INTO scenario_tag VALUES (?,?,?,?)",
            (f"TAG_{si:012d}".encode(), lpc_toks[init_fi], "stationary", None),
        )
        results.append((lpc_toks[init_fi].hex(), t_cursor + init_fi * dt_us))
        t_cursor += (n_frames + 10) * dt_us

    conn.commit()
    conn.close()
    return results


class _StandaloneNeuralPlanner(AbstractPlanner):
    """Standalone NumPy/BLAS 2-layer MLP planner supporting batched & unbatched inference."""

    def __init__(
        self,
        *,
        batched: bool = False,
        use_init_batch: bool = False,
        stateless_batched: bool = False,
        fail_on_scenario_x_gt: Optional[float] = None,
        seed: int = 7,
    ) -> None:
        self.consume_batched_inputs = batched
        self.stateless_batched_inference = stateless_batched
        self._use_init_batch = use_init_batch
        self._fail_on_x_gt = fail_on_scenario_x_gt
        rng = np.random.default_rng(seed)
        self._w1 = rng.normal(0.0, 0.05, size=(6, 32)).astype(np.float64)
        self._b1 = np.zeros(32, dtype=np.float64)
        self._w2 = rng.normal(0.0, 0.01, size=(32, 2)).astype(np.float64)
        self._b2 = np.array([8.0, 0.0], dtype=np.float64)
        self._goal_x = 0.0
        self._batch_goals: List[float] = []
        self._map_api: Any = None
        self.batched_calls = 0
        self.max_batch_seen = 0
        self.init_batch_calls = 0
        if not use_init_batch:
            # Remove initialize_batch from instance so hasattr/callable reflects config
            self._init_batch_enabled = False
        else:
            self._init_batch_enabled = True

    def name(self) -> str:
        return "StandaloneNeuralPlanner"

    def observation_type(self) -> Type[Observation]:
        return DetectionsTracks

    def initialize(self, initialization: PlannerInitialization) -> None:
        self._map_api = initialization.map_api
        self._goal_x = float(initialization.mission_goal.x) if initialization.mission_goal is not None else 0.0
        self._batch_goals = [self._goal_x]

    def __getattribute__(self, name: str) -> Any:
        if name == "initialize_batch" and not super().__getattribute__("_init_batch_enabled"):
            raise AttributeError(name)
        return super().__getattribute__(name)

    def initialize_batch(self, initializations: List[PlannerInitialization]) -> None:
        self.init_batch_calls += 1
        self._map_api = initializations[0].map_api if initializations else None
        self._batch_goals = [
            float(init.mission_goal.x) if init.mission_goal is not None else 0.0 for init in initializations
        ]

    def _featurize(self, inp: PlannerInput, goal_x: float) -> np.ndarray:
        ego = inp.history.ego_states[-1]
        obs = inp.history.current_state[1]
        n_veh = float(len(obs.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE)))
        ra = ego.rear_axle
        vel = ego.dynamic_car_state.rear_axle_velocity_2d
        return np.array(
            [ra.x * 1e-3, ra.y * 1e-2, ra.heading, vel.x * 0.1, (goal_x - ra.x) * 1e-3, n_veh * 0.1],
            dtype=np.float64,
        )

    def _build_traj(self, ego: EgoState, out: np.ndarray) -> InterpolatedTrajectory:
        speed = float(np.clip(out[0], 2.0, 12.0))
        lat_rate = float(np.clip(out[1], -0.05, 0.05))
        ra = ego.rear_axle
        t0 = int(ego.time_point.time_us)
        k = 16
        dt = 0.5
        steps = np.arange(1, k + 1, dtype=np.float64) * dt
        fut_t = np.array([t0 + int(i * dt * 1e6) for i in range(1, k + 1)], dtype=np.int64)
        fut_xyh = np.column_stack(
            [ra.x + speed * steps, ra.y + lat_rate * steps, np.full(k, float(ra.heading), dtype=np.float64)]
        )
        fut_vel = np.column_stack([np.full(k, speed, dtype=np.float64), np.zeros(k, dtype=np.float64)])
        fut_acc = np.zeros((k, 2), dtype=np.float64)
        return InterpolatedTrajectory.from_ego_arrays(ego, fut_t, fut_xyh, fut_vel, fut_acc)

    def compute_planner_trajectory(self, current_input: PlannerInput) -> AbstractTrajectory:
        ego = current_input.history.ego_states[-1]
        if self._fail_on_x_gt is not None and ego.rear_axle.x > self._fail_on_x_gt:
            raise ValueError(f"Injected planner failure at x={ego.rear_axle.x}")
        gx = 0.0 if self.stateless_batched_inference else self._goal_x
        feat = self._featurize(current_input, gx)[None, :]
        h = np.tanh(feat @ self._w1 + self._b1)
        out = (h @ self._w2 + self._b2)[0]
        return self._build_traj(ego, out)

    def compute_planner_trajectories(self, current_inputs: List[PlannerInput]) -> List[AbstractTrajectory]:
        self.batched_calls += 1
        self.max_batch_seen = max(self.max_batch_seen, len(current_inputs))
        goals = (
            [0.0] * len(current_inputs)
            if self.stateless_batched_inference
            else (
                self._batch_goals
                if len(self._batch_goals) == len(current_inputs)
                else [self._goal_x] * len(current_inputs)
            )
        )
        feats = np.empty((len(current_inputs), 6), dtype=np.float64)
        egos: List[EgoState] = []
        for i, (inp, gx) in enumerate(zip(current_inputs, goals)):
            ego = inp.history.ego_states[-1]
            if self._fail_on_x_gt is not None and ego.rear_axle.x > self._fail_on_x_gt:
                raise ValueError(f"Injected batched planner failure at x={ego.rear_axle.x}")
            egos.append(ego)
            feats[i] = self._featurize(inp, gx)
        h = np.tanh(feats @ self._w1 + self._b1)
        outs = h @ self._w2 + self._b2
        return [self._build_traj(egos[i], outs[i]) for i in range(len(current_inputs))]


class _SimpleExtraMetric(MetricBase):
    """Independent custom Python metric to verify hybrid C++20 + Python metrics."""

    def __init__(self) -> None:
        super().__init__(name="custom_ego_x_span", category="Custom")

    def compute_score(self, scenario: Any, metric_statistics: List[MetricStatistics], time_series: Any) -> float:
        return float(metric_statistics[0].statistics[0].value)

    def compute(self, history: SimulationHistory, scenario: Any) -> List[MetricStatistics]:
        xs = [s.ego_state.rear_axle.x for s in history.data]
        span = float(max(xs) - min(xs)) if xs else 0.0
        stat = Statistic(name="x_span", unit="meters", value=span, type=MetricStatisticsType.VALUE)
        return [
            MetricStatistics(
                metric_computator=self.name,
                name=self.name,
                statistics=[stat],
                time_series=None,
                metric_category=self.category,
                metric_score=span,
                metric_score_unit="meters",
            )
        ]


def _make_runners(
    db_specs: List[Tuple[pathlib.Path, str, List[Tuple[str, int]], float]],
    map_root: pathlib.Path,
    map_version: str,
    map_name: str,
    planners: List[AbstractPlanner],
    metric_dir: pathlib.Path,
    *,
    include_extra_metric: bool = False,
) -> List[SimulationRunner]:
    lane_change = EgoLaneChangeStatistics("ego_lane_change", "Planning", max_fail_rate=0.3)
    metrics: List[MetricBase] = [
        EgoMeanSpeedStatistics("ego_mean_speed", "Dynamics"),
        EgoLonAccelerationStatistics("ego_lon_acceleration", "Dynamics", min_lon_accel=-4.05, max_lon_accel=2.40),
        lane_change,
        DrivableAreaComplianceStatistics(
            "drivable_area_compliance", "Planning", max_violation_threshold=0.3, lane_change_metric=lane_change
        ),
        EgoProgressAlongExpertRouteStatistics(
            "ego_progress_along_expert_route", "Planning", score_progress_threshold=2.0
        ),
    ]
    if include_extra_metric:
        metrics.append(_SimpleExtraMetric())
    me = MetricsEngine(main_save_path=metric_dir, metrics=metrics)
    mc = MetricCallback(metric_engine=me)
    cb = MultiCallback([mc])

    runners: List[SimulationRunner] = []
    pi = 0
    for db_path, log_name, tok_list, dur_s in db_specs:
        for tok, ts in tok_list:
            sc = NuPlanScenario(
                data_root=str(db_path.parent),
                log_file_load_path=str(db_path),
                initial_lidar_token=tok,
                initial_lidar_timestamp=ts,
                scenario_type="stationary",
                map_root=str(map_root),
                map_version=map_version,
                map_name=map_name,
                scenario_extraction_info=ScenarioExtractionInfo(
                    scenario_name=tok, scenario_duration=dur_s, extraction_offset=0.0, subsample_ratio=1.0
                ),
                ego_vehicle_parameters=get_pacifica_parameters(),
            )
            tracker = LQRTracker(
                q_longitudinal=[10.0],
                r_longitudinal=[1.0],
                q_lateral=[1.0, 10.0, 0.0],
                r_lateral=[1.0],
                discretization_time=0.1,
                tracking_horizon=10,
                jerk_penalty=1e-4,
                curvature_rate_penalty=1e-2,
                stopping_proportional_gain=0.5,
                stopping_velocity=0.2,
            )
            motion = KinematicBicycleModel(vehicle=get_pacifica_parameters())
            setup = SimulationSetup(
                time_controller=StepSimulationTimeController(sc),
                observations=TracksObservation(sc),
                ego_controller=TwoStageController(sc, tracker, motion),
                scenario=sc,
            )
            sim = Simulation(simulation_setup=setup, callback=cb, simulation_history_buffer_duration=0.2)
            runners.append(SimulationRunner(sim, planners[pi]))
            pi += 1
    return runners


# ---------------------------------------------------------------------------
# 1. C-API EgoState.build_from_rear_axle bit-exact parity & edge cases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_build_ego_state_from_rear_axle_c_parity_and_edges(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    cpp = get_fast_sim_cpp()
    if cpp is None or not hasattr(cpp, "build_ego_state_from_rear_axle_c"):
        pytest.skip("build_ego_state_from_rear_axle_c unavailable")

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", mode)

    vp_stock = get_pacifica_parameters()
    vp_no_height = VehicleParameters(
        width=2.0,
        front_length=4.0,
        rear_length=1.0,
        wheel_base=3.0,
        cog_position_from_rear_axle=1.5,
        height=None,
        vehicle_name="test",
        vehicle_type="sedan",
    )

    poses = [
        StateSE2(0.0, 0.0, 0.0),
        StateSE2(123456.789, -98765.432, 1.234567890123456),
        StateSE2(-10.5, 20.25, -math.pi),
        StateSE2(10.0, -20.0, math.pi),
        StateSE2(5.0, 5.0, 1e6),
        StateSE2(1.0, 2.0, float("nan")),
        StateSE2(1.0, 2.0, float("inf")),
    ]
    vel = StateVector2D(7.5, -0.25)
    acc = StateVector2D(0.5, 0.1)
    tp = TimePoint(1_234_567)

    # Confirm the C-API fast path actually engages (does not silently fall back to None)
    assert (
        cpp.build_ego_state_from_rear_axle_c(
            poses[1], vel, acc, 0.05, tp, vp_stock, False, 0.2, -0.1, 0.03, mode == "math_exact"
        )
        is not None
    )

    for vp in (vp_stock, vp_no_height):
        for pose in poses:
            monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
            e_fast = EgoState.build_from_rear_axle(
                pose, vel, acc, 0.05, tp, vp, is_in_auto_mode=False, angular_vel=0.2, angular_accel=-0.1, tire_steering_rate=0.03
            )
            monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
            e_py = EgoState.build_from_rear_axle(
                pose, vel, acc, 0.05, tp, vp, is_in_auto_mode=False, angular_vel=0.2, angular_accel=-0.1, tire_steering_rate=0.03
            )
            assert _f64_bits(e_fast.center.x) == _f64_bits(e_py.center.x)
            assert _f64_bits(e_fast.center.y) == _f64_bits(e_py.center.y)
            assert _f64_bits(e_fast.center.heading) == _f64_bits(e_py.center.heading)
            assert _f64_bits(e_fast.rear_axle.x) == _f64_bits(e_py.rear_axle.x)
            assert _f64_bits(e_fast.rear_axle.y) == _f64_bits(e_py.rear_axle.y)
            assert _f64_bits(e_fast.rear_axle.heading) == _f64_bits(e_py.rear_axle.heading)
            assert e_fast.tire_steering_angle == e_py.tire_steering_angle
            assert e_fast.is_in_auto_mode == e_py.is_in_auto_mode
            assert e_fast.time_point == e_py.time_point
            assert e_fast.dynamic_car_state.angular_velocity == e_py.dynamic_car_state.angular_velocity
            assert e_fast.car_footprint.height == e_py.car_footprint.height

    # Guard checks: EgoState subclass, non-float coords, NUPLAN_FAST=0, and mutable StateSE2 non-aliasing
    class _SubEgo(EgoState):
        pass

    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    sub_e = _SubEgo.build_from_rear_axle(StateSE2(1.0, 2.0, 0.3), vel, acc, 0.0, tp, vp_stock)
    assert type(sub_e) is _SubEgo

    np_pose = StateSE2(np.float32(1.5), np.float32(2.5), np.float32(0.1))  # type: ignore[arg-type]
    e_np = EgoState.build_from_rear_axle(np_pose, vel, acc, 0.0, tp, vp_stock)
    assert math.isclose(e_np.rear_axle.x, 1.5, abs_tol=1e-6)

    # Mutable StateSE2 passed into build_from_rear_axle must NOT alias algo_exact ego.rear_axle
    if mode == "algo_exact":
        ra_mut = StateSE2(0.0, 0.0, 0.0)
        e_mut = EgoState.build_from_rear_axle(ra_mut, vel, acc, 0.0, tp, vp_stock)
        assert e_mut.rear_axle is not ra_mut
        ra_mut.x = 999.0
        assert e_mut.rear_axle.x == 0.0

    # NUPLAN_FAST=0 must bypass the C++ fast path even when NUPLAN_FAST_CPP=1
    monkeypatch.setenv("NUPLAN_FAST", "0")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    e_off = EgoState.build_from_rear_axle(StateSE2(1.0, 2.0, 0.5), vel, acc, 0.0, tp, vp_stock)
    assert "rear_axle" not in e_off.car_footprint.__dict__
    monkeypatch.setenv("NUPLAN_FAST", "1")


# ---------------------------------------------------------------------------
# 2. C++20 unwrap_1d_f64_c & build_trajectory_from_ego_arrays_c parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_unwrap_and_build_trajectory_from_ego_arrays_c_parity(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    cpp = get_fast_sim_cpp()
    if cpp is None or not hasattr(cpp, "unwrap_1d_f64_c"):
        pytest.skip("C++20 unwrap/trajectory builders unavailable")

    # 1. Exact unwrap parity on boundary cases
    test_arrays = [
        np.array([], dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        np.array([-math.pi + 1e-4, math.pi - 1e-4, -math.pi + 2e-4], dtype=np.float64),
        np.array([0.0, math.pi, -math.pi, 3.0 * math.pi, -7.2 * math.pi], dtype=np.float64),
        np.linspace(-10.0, 10.0, 64, dtype=np.float64),
        np.array([0.0, float("nan"), 1.0, -3.0], dtype=np.float64),
        np.array([0.0, float("inf"), 0.0], dtype=np.float64),
        np.array([0.0, -float("inf"), 0.0], dtype=np.float64),
        np.array([0.0, -math.pi - 1e-16, math.pi + 1e-15], dtype=np.float64),
    ]
    for arr in test_arrays:
        got = cpp.unwrap_1d_f64_c(arr)
        exp = np.unwrap(arr)
        assert got.shape == exp.shape
        for a, b in zip(got.tolist(), exp.tolist()):
            if math.isnan(b):
                assert math.isnan(a)
            else:
                assert math.isclose(a, b, rel_tol=0.0, abs_tol=1e-13)

    # 2. InterpolatedTrajectory.from_ego_arrays parity + mode switch
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", mode)
    vp = get_pacifica_parameters()
    cur_ego = EgoState.build_from_rear_axle(
        StateSE2(10.0, 0.0, math.pi - 0.15),
        StateVector2D(8.0, 0.0),
        StateVector2D(0.0, 0.0),
        0.0,
        TimePoint(1_000_000),
        vp,
    )
    fut_t = np.array([1_000_000 + (i + 1) * 500_000 for i in range(12)], dtype=np.int64)
    xs = np.linspace(15.0, 70.0, 12, dtype=np.float64)
    ys = np.sin(np.linspace(0.0, 3.0, 12, dtype=np.float64))
    hs = np.array([math.pi - 0.1 + 0.05 * i for i in range(12)], dtype=np.float64)
    hs = (hs + math.pi) % (2.0 * math.pi) - math.pi  # wraps across +pi / -pi!
    fut_xyh = np.column_stack([xs, ys, hs])
    fut_vel = np.column_stack([np.full(12, 8.0, dtype=np.float64), np.zeros(12, dtype=np.float64)])
    fut_acc = np.zeros((12, 2), dtype=np.float64)

    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    tr_fast = InterpolatedTrajectory.from_ego_arrays(cur_ego, fut_t, fut_xyh, fut_vel, fut_acc)
    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    tr_py = InterpolatedTrajectory.from_ego_arrays(cur_ego, fut_t, fut_xyh, fut_vel, fut_acc)

    query_ts = [TimePoint(int(1_000_000 + i * 125_000)) for i in range(44)]
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    s_fast = tr_fast.get_state_at_times(query_ts)
    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    s_py = tr_py.get_state_at_times(query_ts)

    for a, b in zip(s_fast, s_py):
        assert math.isclose(a.rear_axle.x, b.rear_axle.x, abs_tol=1e-12)
        assert math.isclose(a.rear_axle.y, b.rear_axle.y, abs_tol=1e-12)
        assert math.isclose(a.rear_axle.heading, b.rear_axle.heading, abs_tol=1e-12)
        assert math.isclose(a.dynamic_car_state.rear_axle_velocity_2d.x, b.dynamic_car_state.rear_axle_velocity_2d.x, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 3. NativeCityMapHandle & negative GPKG cache parity
# ---------------------------------------------------------------------------
def test_native_city_map_handle_and_negative_gpkg_cache(tmp_path: pathlib.Path) -> None:
    cpp = get_fast_sim_cpp()
    if cpp is None or not hasattr(cpp, "NativeCityMapHandle"):
        pytest.skip("NativeCityMapHandle unavailable")

    gpkg, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)

    clear_native_backed_map_api_cache()
    nmap = get_native_backed_map_api(str(gpkg), str(map_root), map_version, map_name)
    assert nmap._handle is not None

    stock_map = get_maps_api(str(map_root), map_version, map_name)
    pt = Point2D(x0 + 25.0, y0 + 0.5)
    layers = [SemanticMapLayer.LANE, SemanticMapLayer.ROADBLOCK, SemanticMapLayer.LANE_CONNECTOR]

    prox_n = nmap.get_proximal_map_objects(pt, 40.0, layers)
    prox_s = stock_map.get_proximal_map_objects(pt, 40.0, layers)
    assert [o.id for o in prox_n[SemanticMapLayer.LANE]] == [o.id for o in prox_s[SemanticMapLayer.LANE]]
    assert [o.id for o in prox_n[SemanticMapLayer.ROADBLOCK]] == [o.id for o in prox_s[SemanticMapLayer.ROADBLOCK]]
    assert [o.id for o in prox_n[SemanticMapLayer.LANE_CONNECTOR]] == [
        o.id for o in prox_s[SemanticMapLayer.LANE_CONNECTOR]
    ]

    # Repeated calls hit int-keyed cache & return exact same cached objects
    prox_n2 = nmap.get_proximal_map_objects(pt, 40.0, layers)
    assert prox_n2[SemanticMapLayer.LANE][0] is prox_n[SemanticMapLayer.LANE][0]

    # Regression: nearest() MUST match stock NuPlanMap ID & distance even when a farther
    # polygon has a smaller fid/rowid than the nearest polygon (both d > 0 and d == 0.0).
    for qpt in (
        Point2D(x0 + 25.0, y0 + 0.5),
        Point2D(x0 + 95.0, y0 + 0.5),
        Point2D(x0 + 95.0, y0 + 12.0),
        Point2D(x0 + 150.0, y0 + 8.0),
    ):
        for ly in (SemanticMapLayer.LANE, SemanticMapLayer.ROADBLOCK, SemanticMapLayer.INTERSECTION):
            nid, nd = nmap.get_distance_to_nearest_map_object(qpt, ly)
            sid, sd = stock_map.get_distance_to_nearest_map_object(qpt, ly)
            if sid is None:
                assert nid is None
            else:
                assert nid is not None and math.isclose(float(nd), float(sd), rel_tol=1e-6, abs_tol=1e-6)
                # Confirm the returned object itself actually achieves distance nd (never a pruned farther fid!)
                got_obj = stock_map.get_map_object(nid, ly)
                assert got_obj is not None
                from shapely.geometry import Point as _ShapelyPoint
                actual_d = float(got_obj.polygon.distance(_ShapelyPoint(qpt.x, qpt.y)))
                assert math.isclose(actual_d, float(sd), rel_tol=1e-6, abs_tol=1e-6), (
                    f"Wrong nearest fid on {ly}: got {nid} (actual_d={actual_d}) vs stock {sid} (sd={sd})"
                )
    first_lane_id = prox_n[SemanticMapLayer.LANE][0].id
    assert nmap.get_map_object(first_lane_id, SemanticMapLayer.LANE) is prox_n[SemanticMapLayer.LANE][0]

    assert nmap.is_in_layer(pt, SemanticMapLayer.LANE) == stock_map.is_in_layer(pt, SemanticMapLayer.LANE)
    assert nmap.is_in_layer(pt, SemanticMapLayer.DRIVABLE_AREA) == stock_map.is_in_layer(
        pt, SemanticMapLayer.DRIVABLE_AREA
    )
    lane_n = prox_n[SemanticMapLayer.LANE][0]
    lane_s = prox_s[SemanticMapLayer.LANE][0]
    assert lane_n.contains_point(pt) == lane_s.contains_point(pt)
    pose_n = lane_n.baseline_path.get_nearest_pose_from_position(pt)
    pose_s = lane_s.baseline_path.get_nearest_pose_from_position(pt)
    assert math.isclose(pose_n.x, pose_s.x, abs_tol=1e-6)
    assert math.isclose(pose_n.y, pose_s.y, abs_tol=1e-6)
    assert math.isclose(pose_n.heading, pose_s.heading, abs_tol=1e-6)

    fid_n, d_n = nmap.get_distance_to_nearest_map_object(pt, SemanticMapLayer.LANE)
    fid_s, d_s = stock_map.get_distance_to_nearest_map_object(pt, SemanticMapLayer.LANE)
    assert fid_n == fid_s and math.isclose(float(d_n), float(d_s), abs_tol=1e-6)

    # Negative GPKG cache: invalid file cached on first failure and cleared cleanly
    bad_gpkg = tmp_path / "corrupt.gpkg"
    bad_gpkg.write_bytes(b"not a valid sqlite gpkg")
    with pytest.raises(RuntimeError):
        get_native_backed_map_api(str(bad_gpkg), str(map_root), map_version, "corrupt")
    assert any(k[1] == str(bad_gpkg) for k in _UNSUPPORTED_GPKG_CACHE)
    with pytest.raises(RuntimeError):
        get_native_backed_map_api(str(bad_gpkg), str(map_root), map_version, "corrupt")
    clear_native_backed_map_api_cache()
    assert not _UNSUPPORTED_GPKG_CACHE


# ---------------------------------------------------------------------------
# 4. C++ TrackedObjects._ranges_per_type & step_batch_groups_c validation
# ---------------------------------------------------------------------------
def test_tracked_objects_ranges_and_step_batch_groups_validation(tmp_path: pathlib.Path) -> None:
    cpp = get_fast_sim_cpp()
    if cpp is None or not hasattr(cpp, "step_batch_groups_c"):
        pytest.skip("step_batch_groups_c unavailable")

    gpkg, _map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    db1 = tmp_path / "log1.db"
    db2 = tmp_path / "log2.db"
    toks1 = _create_synthetic_db(db1, "log1", map_name, map_version, x0, y0, [(12, 5.0, 0), (12, 15.0, 6)])
    toks2 = _create_synthetic_db(db2, "log2", map_name, map_version, x0, y0, [(12, 25.0, 3)])

    vp = get_pacifica_parameters()
    vp_t = (
        float(vp.width),
        float(vp.length),
        float(vp.height),
        float(vp.wheel_base),
        float(vp.rear_axle_to_center),
        float(vp.cog_position_from_rear_axle),
        float(vp.front_length),
        float(vp.rear_length),
    )
    ct_t = (10.0, 1.0, 1.0, 10.0, 0.0, 1.0, 0.1, 10, 1e-4, 1e-2, 1e-2, 0.5, 0.2, 1.0471975511965976, 0.2, 0.05)

    def _spec(db: pathlib.Path, lname: str, tok: str, ts: int) -> Tuple[Any, ...]:
        return (str(db), lname, tok, "stationary", str(gpkg), "P", ts, True, 0.8, 0.0, 1.0, vp_t, (), ct_t, (False,), 3)

    mcfg = {"compute_metrics": False}
    g1 = cpp.NativeExternalDbGroup([_spec(db1, "log1", t, ts) for t, ts in toks1], mcfg, False, 1)
    g2 = cpp.NativeExternalDbGroup([_spec(db2, "log2", t, ts) for t, ts in toks2], mcfg, False, 1)
    assert g1.ok and g2.ok

    r0 = g1.init_scenario(0, vp)
    r1 = g1.init_scenario(1, vp)
    r2 = g2.init_scenario(0, vp)
    assert r0[0] and r1[0] and r2[0]

    # Verify TrackedObjects._ranges_per_type pre-populated in C++ for both 0 objects & multi-type objects
    tos_empty = g1.materialize_tracked_objects(0, False, 0)
    assert len(tos_empty) == 0
    assert tos_empty._ranges_per_type == {}
    assert tos_empty.get_tracked_objects_of_type(TrackedObjectType.VEHICLE) == []
    assert tos_empty.get_tracked_objects_of_type(TrackedObjectType.EGO) == []

    tos_multi = g1.materialize_tracked_objects(1, False, 0)
    assert len(tos_multi) == 6
    ref_tos = TrackedObjects(list(tos_multi.tracked_objects))
    assert tos_multi._ranges_per_type == ref_tos._ranges_per_type
    for ot in TrackedObjectType:
        assert len(tos_multi.get_tracked_objects_of_type(ot)) == len(ref_tos.get_tracked_objects_of_type(ot))
    assert len(tos_multi.get_agents()) == len(ref_tos.get_agents())
    assert len(tos_multi.get_static_objects()) == len(ref_tos.get_static_objects())

    # step_batch_groups_c validation edge cases
    t_ok = np.array([toks1[0][1], toks1[0][1] + 500_000], dtype=np.int64)
    x_ok = np.array([x0 + 5.0, x0 + 9.0], dtype=np.float64)
    y_ok = np.array([y0, y0], dtype=np.float64)
    h_ok = np.array([0.0, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match="Duplicate"):
        cpp.step_batch_groups_c(
            [(g1, 0, t_ok, x_ok, y_ok, h_ok, None, vp), (g1, 0, t_ok, x_ok, y_ok, h_ok, None, vp)], 2
        )
    with pytest.raises(ValueError, match="int64"):
        cpp.step_batch_groups_c([(g1, 0, x_ok, x_ok, y_ok, h_ok, None, vp)], 1)
    with pytest.raises(ValueError, match="float64"):
        cpp.step_batch_groups_c([(g1, 0, t_ok, t_ok, y_ok, h_ok, None, vp)], 1)
    with pytest.raises(IndexError):
        cpp.step_batch_groups_c([(g1, 99, t_ok, x_ok, y_ok, h_ok, None, vp)], 1)

    # Valid cross-group parallel stepping
    t1 = np.array([toks1[1][1], toks1[1][1] + 500_000], dtype=np.int64)
    t2 = np.array([toks2[0][1], toks2[0][1] + 500_000], dtype=np.int64)
    res = cpp.step_batch_groups_c(
        [
            (g1, 0, t_ok, x_ok, y_ok, h_ok, None, vp),
            (g1, 1, t1, x_ok + 10.0, y_ok, h_ok, None, vp),
            (g2, 0, t2, x_ok + 20.0, y_ok, h_ok, None, vp),
        ],
        3,
    )
    assert len(res) == 3
    assert all(r[0] is True and r[2] is False for r in res)


# ---------------------------------------------------------------------------
# 5. End-to-end batched external neural planner parity (3 modes + hybrid metrics + failures)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "use_init_batch,stateless",
    [(True, False), (False, True), (False, False)],
)
def test_batched_external_neural_planner_end_to_end_parity(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    use_init_batch: bool,
    stateless: bool,
) -> None:
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")

    _gpkg, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    db1 = tmp_path / "log1.db"
    db2 = tmp_path / "log2.db"
    # Varying lengths and starts across 2 DBs!
    toks1 = _create_synthetic_db(db1, "log1", map_name, map_version, x0, y0, [(18, 5.0, 4), (24, 15.0, 5)])
    toks2 = _create_synthetic_db(db2, "log2", map_name, map_version, x0, y0, [(18, 25.0, 3), (22, 35.0, 6)])
    db_specs = [(db1, "log1", toks1, 1.2), (db2, "log2", toks2, 1.5)]

    # Reference: stock Python SimulationRunner (NUPLAN_FAST_NATIVE_EXTERNAL=0)
    ref_dir = tmp_path / "ref_metrics"
    ref_planner = _StandaloneNeuralPlanner(batched=False, stateless_batched=stateless)
    ref_runners = _make_runners(
        db_specs, map_root, map_version, map_name, [ref_planner] * 4, ref_dir, include_extra_metric=True
    )
    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "0")
    ref_reports = execute_runners(ref_runners, Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True)
    assert all(r.succeeded for r in ref_reports)

    # Fast: batched C++20 wave engine
    fast_dir = tmp_path / "fast_metrics"
    fast_planner = _StandaloneNeuralPlanner(
        batched=True, use_init_batch=use_init_batch, stateless_batched=stateless
    )
    fast_runners = _make_runners(
        db_specs, map_root, map_version, map_name, [fast_planner] * 4, fast_dir, include_extra_metric=True
    )
    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "1")
    monkeypatch.setenv("NUPLAN_EXTERNAL_BATCH_SIZE", "4")
    with metric_file_handoff_context([fast_dir]):
        fast_reports = try_fast_execute_external_planner_runners(
            fast_runners, worker=Sequential(), exit_on_failure=True
        )
        assert fast_reports is not None
        assert all(r.succeeded for r in fast_reports)
        assert fast_planner.batched_calls > 0
        if use_init_batch or stateless:
            assert fast_planner.max_batch_seen == 4
        else:
            # Distinct mission goals -> enforce_same_init_wave prevents state clobber!
            assert fast_planner.max_batch_seen == 1
        if use_init_batch:
            # Must re-invoke initialize_batch when shorter scenarios complete!
            assert fast_planner.init_batch_calls >= 2
        tables_lists, extra_recs = consume_pending_metric_handoff(fast_dir)

    # Compare every native metric score & custom extra metric score against reference pickle files
    import pickle

    ref_scores: Dict[Tuple[str, str], Optional[float]] = {}
    for pfile in sorted(ref_dir.glob("*.pickle.temp")):
        with open(pfile, "rb") as f:
            recs = pickle.load(f)
        for rec in recs:
            v = rec["metric_score"]
            ref_scores[(rec["scenario_name"], rec["metric_statistics_name"])] = None if v is None else float(v)

    fast_scores: Dict[Tuple[str, str], Optional[float]] = {}
    for mname, tbls in tables_lists.items():
        for tbl in tbls:
            snames = tbl.column("scenario_name").to_pylist()
            scores = tbl.column("metric_score").to_pylist()
            for sn, sc in zip(snames, scores):
                fast_scores[(sn, mname)] = None if sc is None else float(sc)
    for scen_recs in extra_recs:
        for rec in scen_recs:
            v = rec["metric_score"]
            fast_scores[(rec["scenario_name"], rec["metric_statistics_name"])] = None if v is None else float(v)

    assert set(fast_scores.keys()) == set(ref_scores.keys())
    for k, ref_v in ref_scores.items():
        fast_v = fast_scores[k]
        if ref_v is None:
            assert fast_v is None, f"Mismatch for {k}: {fast_v} vs None"
        elif math.isnan(ref_v):
            assert fast_v is not None and math.isnan(fast_v), f"Mismatch for {k}: {fast_v} vs NaN"
        else:
            assert fast_v is not None and math.isclose(fast_v, ref_v, rel_tol=1e-9, abs_tol=1e-9), (
                f"Mismatch for {k}: {fast_v} vs {ref_v}"
            )


def test_batched_failure_isolation_and_exit_on_failure(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")

    _gpkg, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    db1 = tmp_path / "log1.db"
    # Scenario 2 starts at x0 + 60 (> x0 + 50 threshold -> injected failure), scenarios 0 & 1 succeed!
    toks = _create_synthetic_db(db1, "log1", map_name, map_version, x0, y0, [(16, 5.0, 2), (16, 20.0, 2), (16, 60.0, 2)])
    db_specs = [(db1, "log1", toks, 1.0)]

    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "1")
    monkeypatch.setenv("NUPLAN_EXTERNAL_BATCH_SIZE", "4")

    # exit_on_failure=False: failing scenario isolated, other 2 succeed!
    p_iso = _StandaloneNeuralPlanner(batched=True, use_init_batch=True, fail_on_scenario_x_gt=x0 + 50.0)
    runners_iso = _make_runners(db_specs, map_root, map_version, map_name, [p_iso] * 3, tmp_path / "m_iso")
    reps = try_fast_execute_external_planner_runners(runners_iso, worker=Sequential(), exit_on_failure=False)
    assert reps is not None
    assert [r.succeeded for r in reps] == [True, True, False]
    assert reps[2].error_message and "Injected batched planner failure" in reps[2].error_message

    # exit_on_failure=True: raises RuntimeError("Simulation failed")
    p_fail = _StandaloneNeuralPlanner(batched=True, use_init_batch=True, fail_on_scenario_x_gt=x0 + 50.0)
    runners_fail = _make_runners(db_specs, map_root, map_version, map_name, [p_fail] * 3, tmp_path / "m_fail")
    with pytest.raises(RuntimeError, match="Simulation failed"):
        try_fast_execute_external_planner_runners(runners_fail, worker=Sequential(), exit_on_failure=True)


# ---------------------------------------------------------------------------
# 6. Pipelined ring (distinct planners) & prefetch/async-metrics (shared planner) parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("distinct_planners", [True, False])
def test_pipelined_external_execution_parity(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    distinct_planners: bool,
) -> None:
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")

    _gpkg, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    db1 = tmp_path / "log1.db"
    toks = _create_synthetic_db(db1, "log1", map_name, map_version, x0, y0, [(16, 5.0, 3), (20, 15.0, 4), (16, 25.0, 2)])
    db_specs = [(db1, "log1", toks, 1.0)]

    # Reference without pipeline
    ref_dir = tmp_path / "ref_pipe"
    ref_planners = [_StandaloneNeuralPlanner(batched=False) for _ in range(3)] if distinct_planners else [_StandaloneNeuralPlanner(batched=False)] * 3
    ref_runners = _make_runners(db_specs, map_root, map_version, map_name, ref_planners, ref_dir, include_extra_metric=True)
    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "1")
    monkeypatch.setenv("NUPLAN_EXTERNAL_PIPELINE", "0")
    with metric_file_handoff_context([ref_dir]):
        ref_reps = try_fast_execute_external_planner_runners(ref_runners, worker=Sequential(), exit_on_failure=True)
        assert ref_reps is not None and all(r.succeeded for r in ref_reps)
        ref_tables_lists, ref_extra = consume_pending_metric_handoff(ref_dir)

    # Pipelined execution (ring for distinct planners, prefetch+async-finish for shared planner)
    pipe_dir = tmp_path / "fast_pipe"
    pipe_planners = [_StandaloneNeuralPlanner(batched=False) for _ in range(3)] if distinct_planners else [_StandaloneNeuralPlanner(batched=False)] * 3
    pipe_runners = _make_runners(db_specs, map_root, map_version, map_name, pipe_planners, pipe_dir, include_extra_metric=True)
    monkeypatch.setenv("NUPLAN_EXTERNAL_PIPELINE", "1")
    with metric_file_handoff_context([pipe_dir]):
        pipe_reps = try_fast_execute_external_planner_runners(pipe_runners, worker=Sequential(), exit_on_failure=True)
        assert pipe_reps is not None and all(r.succeeded for r in pipe_reps)
        pipe_tables_lists, pipe_extra = consume_pending_metric_handoff(pipe_dir)

    assert set(pipe_tables_lists.keys()) == set(ref_tables_lists.keys())
    for mname in ref_tables_lists:
        ref_map: Dict[str, Any] = {}
        for tbl in ref_tables_lists[mname]:
            ref_map.update(zip(tbl.column("scenario_name").to_pylist(), tbl.column("metric_score").to_pylist()))
        pipe_map: Dict[str, Any] = {}
        for tbl in pipe_tables_lists[mname]:
            pipe_map.update(zip(tbl.column("scenario_name").to_pylist(), tbl.column("metric_score").to_pylist()))
        assert ref_map.keys() == pipe_map.keys()
        for sn, rv in ref_map.items():
            pv = pipe_map[sn]
            if rv is None:
                assert pv is None
            elif math.isnan(float(rv)):
                assert pv is not None and math.isnan(float(pv))
            else:
                assert pv is not None and math.isclose(float(pv), float(rv), abs_tol=1e-12)
    assert len(pipe_extra) == len(ref_extra) == 3


# ---------------------------------------------------------------------------
# 7. ModelLoader.build_features fast path parity (works with or without torch)
# ---------------------------------------------------------------------------
def test_model_loader_build_features_fast_path_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    if "torch" not in sys.modules:
        fake_torch = types.ModuleType("torch")
        fake_torch.__path__ = []  # type: ignore[attr-defined]
        fake_torch.Tensor = type("Tensor", (), {})  # type: ignore[attr-defined]
        fake_torch.device = lambda s: types.SimpleNamespace(type=str(s))  # type: ignore[attr-defined]
        fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
        fake_nn = types.ModuleType("torch.nn")
        fake_nn.Module = object  # type: ignore[attr-defined]
        fake_torch.nn = fake_nn  # type: ignore[attr-defined]
        fake_utils = types.ModuleType("torch.utils")
        fake_utils.__path__ = []  # type: ignore[attr-defined]
        fake_data = types.ModuleType("torch.utils.data")
        fake_data.__path__ = []  # type: ignore[attr-defined]
        fake_dl = types.ModuleType("torch.utils.data.dataloader")
        fake_dl.default_collate = lambda x: x  # type: ignore[attr-defined]
        fake_torch.inference_mode = lambda: types.SimpleNamespace(  # type: ignore[attr-defined]
            __enter__=lambda s: None, __exit__=lambda s, *a: None
        )
        fake_torch.no_grad = fake_torch.inference_mode  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
        monkeypatch.setitem(sys.modules, "torch.utils", fake_utils)
        monkeypatch.setitem(sys.modules, "torch.utils.data", fake_data)
        monkeypatch.setitem(sys.modules, "torch.utils.data.dataloader", fake_dl)

    from nuplan.planning.simulation.planner.ml_planner.model_loader import ModelLoader
    from nuplan.planning.training.preprocessing.features.agents import Agents

    class _FakeFeatureBuilder:
        def __init__(self, name: str, feat: Any) -> None:
            self._name = name
            self._feat = feat

        def get_feature_unique_name(self) -> str:
            return self._name

        def get_features_from_simulation(self, current_input: Any, initialization: Any) -> Any:
            return self._feat

    class _FakeDevice:
        def __init__(self, dev_type: str) -> None:
            self.type = dev_type

    class _FakeAgents(Agents):
        def __init__(self) -> None:
            super().__init__(ego=[np.zeros((1, 3))], agents=[np.zeros((1, 2, 8))])
            self.to_device_calls = 0

        def to_feature_tensor(self) -> Any:
            return self

        def to_device(self, device: Any) -> Any:
            self.to_device_calls += 1
            return self

        @classmethod
        def collate(cls, batch: List[Any]) -> Any:
            raise AssertionError("collate should be skipped on fast path for stock batch_size==1 Agents")

    # Test CPU fast path skips redundant to_device(cpu) AND collate() for stock Agents
    fake_agents = _FakeAgents()
    # Patch _LIST_BATCHED_FEATURE_CLASSES or use exact Agents class
    real_agents = Agents(ego=[np.zeros((1, 3))], agents=[np.zeros((1, 2, 8))])
    to_dev_count = 0
    collate_count = 0

    orig_to_tensor = Agents.to_feature_tensor
    orig_to_dev = Agents.to_device
    orig_collate = Agents.collate

    def _mock_to_tensor(self: Any) -> Any:
        return self

    def _mock_to_dev(self: Any, device: Any) -> Any:
        nonlocal to_dev_count
        to_dev_count += 1
        return self

    @classmethod  # type: ignore[misc]
    def _mock_collate(cls: Any, batch: List[Any]) -> Any:
        nonlocal collate_count
        collate_count += 1
        return batch[0]

    monkeypatch.setattr(Agents, "to_feature_tensor", _mock_to_tensor)
    monkeypatch.setattr(Agents, "to_device", _mock_to_dev)
    monkeypatch.setattr(Agents, "collate", _mock_collate)

    loader = object.__new__(ModelLoader)
    fb_list = [_FakeFeatureBuilder("agents", real_agents)]
    loader._model = types.SimpleNamespace(get_list_of_required_feature=lambda: fb_list)
    loader.feature_builders = fb_list  # type: ignore[assignment]
    loader.device = _FakeDevice("cpu")  # type: ignore[assignment]
    loader._initialization = None
    loader._initialized = True

    monkeypatch.setenv("NUPLAN_FAST", "1")
    out_fast = loader.build_features(None, None)  # type: ignore[arg-type]
    assert out_fast["agents"] is real_agents
    assert to_dev_count == 0
    assert collate_count == 0

    # CUDA device still calls to_device(cuda) while skipping redundant collate([ft])
    loader.device = _FakeDevice("cuda")  # type: ignore[assignment]
    out_cuda = loader.build_features(None, None)  # type: ignore[arg-type]
    assert out_cuda["agents"] is real_agents
    assert to_dev_count == 1
    assert collate_count == 0

    # NUPLAN_FAST=0 invokes both to_device and collate as upstream
    monkeypatch.setenv("NUPLAN_FAST", "0")
    out_slow = loader.build_features(None, None)  # type: ignore[arg-type]
    assert out_slow["agents"] is real_agents
    assert to_dev_count == 2
    assert collate_count == 1

    # Custom GPU-built feature MUST still call to_device(cpu) even when NUPLAN_FAST=1 on CPU!
    class _CustomGpuFeature:
        def __init__(self) -> None:
            self.dev = "cuda:0"

        def to_feature_tensor(self) -> Any:
            return self

        def to_device(self, device: Any) -> Any:
            self.dev = getattr(device, "type", str(device))
            return self

        @classmethod
        def collate(cls, batch: List[Any]) -> Any:
            return batch[0]

    custom_gpu = _CustomGpuFeature()
    loader.feature_builders = [_FakeFeatureBuilder("custom_gpu", custom_gpu)]  # type: ignore[assignment]
    loader.device = _FakeDevice("cpu")  # type: ignore[assignment]
    monkeypatch.setenv("NUPLAN_FAST", "1")
    out_custom = loader.build_features(None, None)  # type: ignore[arg-type]
    assert out_custom["custom_gpu"].dev == "cpu"

    # Restore class methods cleanly (monkeypatch also restores on exit)
    assert orig_to_tensor is not None and orig_to_dev is not None and orig_collate is not None
    assert fake_agents is not None


# ---------------------------------------------------------------------------
# 8. Regression tests: concurrent NativeCityMapHandle, async finish_pool errors,
#    custom generate_planner_report, IDMAgents batched parity, and mixed short fallback
# ---------------------------------------------------------------------------
def test_native_city_map_handle_concurrent_ensure_fl_stress(tmp_path: pathlib.Path) -> None:
    import concurrent.futures

    cpp = get_fast_sim_cpp()
    if cpp is None or not hasattr(cpp, "NativeCityMapHandle"):
        pytest.skip("NativeCityMapHandle unavailable")

    gpkg, _map_root, _map_version, _map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    fresh = tmp_path / "concurrent_fresh.gpkg"
    fresh.write_bytes(gpkg.read_bytes())
    h = cpp.NativeCityMapHandle(str(fresh), 1)

    def _run_queries(tid: int) -> int:
        for _ in range(25):
            assert isinstance(h.proximal_fids(x0 + 20.0, y0, 30.0, [0, 1, 2]), list)
            _ = h.is_in_layer(x0 + 20.0, y0, 1)
            _ = h.nearest(x0 + 20.0, y0, 1)
            _ = h.all_fids_at(x0 + 20.0, y0, 0)
        return tid

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        res = [f.result() for f in [ex.submit(_run_queries, i) for i in range(8)]]
    assert res == list(range(8))


def test_batched_wave_async_finish_failure_custom_report_and_idm_parity(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nuplan._fast import external_eval as ee
    from nuplan.planning.simulation.observation.idm_agents import IDMAgents

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    _gpkg, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    db1 = tmp_path / "log_reg.db"
    toks = _create_synthetic_db(db1, "log_reg", map_name, map_version, x0, y0, [(12, 5.0, 2), (18, 15.0, 3)])
    db_specs = [(db1, "log_reg", toks, 1.2)]

    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "1")
    monkeypatch.setenv("NUPLAN_EXTERNAL_PIPELINE", "1")
    monkeypatch.setenv("NUPLAN_EXTERNAL_BATCH_SIZE", "4")

    # 1. Deferred finish_scenario failure in finish_pool with exit_on_failure=True must raise RuntimeError
    # (NOT AttributeError: 'NoneType' object has no attribute 'release_scenario')
    orig_cls = cpp.NativeExternalDbGroup

    class _FailFinishGroup:
        def __init__(self, *a: Any, **kw: Any) -> None:
            self._g = orig_cls(*a, **kw)
            self.ok = self._g.ok

        def __getattr__(self, name: str) -> Any:
            return getattr(self._g, name)

        def finish_scenario(self, idx: int, compute_metrics: bool = True) -> Any:
            if idx == 0:
                return (False, "injected_async_finish_error")
            return self._g.finish_scenario(idx, compute_metrics)

    class _ProxyCpp:
        NativeExternalDbGroup = _FailFinishGroup

        def __getattr__(self, k: str) -> Any:
            return getattr(cpp, k)

        def step_batch_groups_c(self, jobs: Any, n_th: int) -> Any:
            unwrapped = [(j[0]._g if isinstance(j[0], _FailFinishGroup) else j[0], *j[1:]) for j in jobs]
            return cpp.step_batch_groups_c(unwrapped, n_th)

    with monkeypatch.context() as mp:
        mp.setattr(ee, "get_fast_sim_cpp", lambda: _ProxyCpp())
        p_ff = _StandaloneNeuralPlanner(batched=True, use_init_batch=True)
        r_ff = _make_runners(db_specs, map_root, map_version, map_name, [p_ff, p_ff], tmp_path / "m_ff")
        with pytest.raises(RuntimeError, match="Simulation failed"):
            try_fast_execute_external_planner_runners(r_ff, worker=Sequential(), exit_on_failure=True)

        # exit_on_failure=False isolates the failed deferred finish while succeeding on slot 1
        p_ff2 = _StandaloneNeuralPlanner(batched=True, use_init_batch=True)
        r_ff2 = _make_runners(db_specs, map_root, map_version, map_name, [p_ff2, p_ff2], tmp_path / "m_ff2")
        reps_ff2 = try_fast_execute_external_planner_runners(r_ff2, worker=Sequential(), exit_on_failure=False)
        assert reps_ff2 is not None
        assert [r.succeeded for r in reps_ff2] == [False, True]

    # 2. Planner overriding generate_planner_report() still gets populated per-slot runtimes in batched mode
    class _CustomReportPlanner(_StandaloneNeuralPlanner):
        def generate_planner_report(self, clear_stats: bool = True) -> Any:
            return super().generate_planner_report(clear_stats=clear_stats)

    p_cr = _CustomReportPlanner(batched=True, use_init_batch=True)
    r_cr = _make_runners(db_specs, map_root, map_version, map_name, [p_cr, p_cr], tmp_path / "m_cr")
    reps_cr = try_fast_execute_external_planner_runners(r_cr, worker=Sequential(), exit_on_failure=True)
    assert reps_cr is not None and all(r.succeeded for r in reps_cr)
    assert all(r.planner_report is not None and len(r.planner_report.compute_trajectory_runtimes) >= 8 for r in reps_cr)

    # 3. Batched wave + IDMAgents (R-mode) parity vs stock Python
    def _make_idm_runners(planners: List[AbstractPlanner], mdir: pathlib.Path) -> List[SimulationRunner]:
        base = _make_runners(db_specs, map_root, map_version, map_name, planners, mdir)
        out: List[SimulationRunner] = []
        for runner in base:
            sc = runner.simulation.scenario
            obs = IDMAgents(
                target_velocity=10.0,
                min_gap_to_lead_agent=1.0,
                headway_time=1.5,
                accel_max=1.0,
                decel_max=2.0,
                open_loop_detections_types=["PEDESTRIAN", "BARRIER", "CZONE_SIGN", "TRAFFIC_CONE", "GENERIC_OBJECT"],
                scenario=sc,
                minimum_path_length=20.0,
                planned_trajectory_samples=None,
                planned_trajectory_sample_interval=None,
                radius=100.0,
            )
            setup = SimulationSetup(
                time_controller=StepSimulationTimeController(sc),
                observations=obs,
                ego_controller=runner.simulation._ego_controller,
                scenario=sc,
            )
            sim = Simulation(simulation_setup=setup, callback=runner.simulation._callback, simulation_history_buffer_duration=0.2)
            out.append(SimulationRunner(sim, runner.planner))
        return out

    import pickle

    ref_idm_dir = tmp_path / "m_idm_ref"
    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "0")
    p_ref_idm = _StandaloneNeuralPlanner(batched=False)
    ref_idm_reps = execute_runners(
        _make_idm_runners([p_ref_idm, p_ref_idm], ref_idm_dir), Sequential(), num_gpus=0, num_cpus=1, exit_on_failure=True
    )
    assert all(r.succeeded for r in ref_idm_reps)

    bat_idm_dir = tmp_path / "m_idm_bat"
    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "1")
    p_bat_idm = _StandaloneNeuralPlanner(batched=True, use_init_batch=True)
    with metric_file_handoff_context([bat_idm_dir]):
        bat_idm_reps = try_fast_execute_external_planner_runners(
            _make_idm_runners([p_bat_idm, p_bat_idm], bat_idm_dir), worker=Sequential(), exit_on_failure=True
        )
        assert bat_idm_reps is not None and all(r.succeeded for r in bat_idm_reps)
        assert p_bat_idm.max_batch_seen == 2
        bat_tables, _ = consume_pending_metric_handoff(bat_idm_dir)

    ref_scores: Dict[Tuple[str, str], Optional[float]] = {}
    for pfile in sorted(ref_idm_dir.glob("*.pickle.temp")):
        for rec in pickle.loads(pfile.read_bytes()):
            v = rec["metric_score"]
            ref_scores[(rec["scenario_name"], rec["metric_statistics_name"])] = None if v is None else float(v)
    bat_scores: Dict[Tuple[str, str], Optional[float]] = {}
    for mname, tbls in bat_tables.items():
        for tbl in tbls:
            for sn, sc_v in zip(tbl.column("scenario_name").to_pylist(), tbl.column("metric_score").to_pylist()):
                bat_scores[(sn, mname)] = None if sc_v is None else float(sc_v)
    assert set(bat_scores.keys()) == set(ref_scores.keys())
    for k, rv in ref_scores.items():
        bv = bat_scores[k]
        if rv is None:
            assert bv is None
        elif math.isnan(rv):
            assert bv is not None and math.isnan(bv)
        else:
            assert bv is not None and math.isclose(bv, rv, rel_tol=1e-9, abs_tol=1e-9)


def test_batched_wave_init_batch_isolation_and_live_cuda_model_loader_detection(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nuplan._fast.external_eval import _planners_hold_live_cuda_tensors

    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")

    _gpkg, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    db1 = tmp_path / "log_init_iso.db"
    toks = _create_synthetic_db(
        db1, "log_init_iso", map_name, map_version, x0, y0, [(14, 5.0, 2), (14, 20.0, 2), (14, 60.0, 2)]
    )
    db_specs = [(db1, "log_init_iso", toks, 1.0)]

    class _InitBatchFaultPlanner(_StandaloneNeuralPlanner):
        def __init__(self, fail_x_gt: float) -> None:
            super().__init__(batched=True, use_init_batch=True)
            self._fail_x_gt = fail_x_gt
            self.active_goals: List[float] = []

        def initialize_batch(self, initializations: List[PlannerInitialization]) -> None:
            goals = [float(pi.mission_goal.x) for pi in initializations]
            # Simulate partial state mutation before throwing on the bad scenario
            self.active_goals = list(goals)
            if any(g > self._fail_x_gt for g in goals):
                raise RuntimeError("Injected initialize_batch failure")
            super().initialize_batch(initializations)

    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "1")
    monkeypatch.setenv("NUPLAN_EXTERNAL_BATCH_SIZE", "4")

    # Mission goals are at x0 + dx_off + 0.8*(n_frames-1): ~x0+15.4, ~x0+30.4, ~x0+70.4
    p_ib = _InitBatchFaultPlanner(fail_x_gt=x0 + 50.0)
    runners = _make_runners(db_specs, map_root, map_version, map_name, [p_ib] * 3, tmp_path / "m_ib")
    reps = try_fast_execute_external_planner_runners(runners, worker=Sequential(), exit_on_failure=False)
    assert reps is not None
    assert [r.succeeded for r in reps] == [True, True, False]
    assert reps[2].error_message and "Injected initialize_batch failure" in reps[2].error_message

    # _planners_hold_live_cuda_tensors must inspect MLPlanner._model_loader._model params & buffers
    class _MockTensor:
        def __init__(self, is_cuda: bool) -> None:
            self.is_cuda = is_cuda

    class _MockMod:
        def __init__(self, params: List[_MockTensor], buffers: List[_MockTensor]) -> None:
            self._p = params
            self._b = buffers

        def parameters(self) -> List[_MockTensor]:
            return self._p

        def buffers(self) -> List[_MockTensor]:
            return self._b

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _MockTensor  # type: ignore[attr-defined]
    fake_torch.nn = types.SimpleNamespace(Module=_MockMod)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    p_cpu = types.SimpleNamespace(_model_loader=types.SimpleNamespace(_model=_MockMod([_MockTensor(False)], [_MockTensor(False)])))
    p_cuda_param = types.SimpleNamespace(_model_loader=types.SimpleNamespace(_model=_MockMod([_MockTensor(True)], [])))
    p_cuda_buf = types.SimpleNamespace(_model_loader=types.SimpleNamespace(_model=_MockMod([_MockTensor(False)], [_MockTensor(True)])))
    assert _planners_hold_live_cuda_tensors([p_cpu]) is False
    assert _planners_hold_live_cuda_tensors([p_cuda_param]) is True
    assert _planners_hold_live_cuda_tensors([p_cuda_buf]) is True


def test_cuda_ordinal_nested_live_cuda_and_unpicklable_spawn_guards(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nuplan._fast import external_eval as ee
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor

    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")

    # 1. Explicit non-zero CUDA ordinal detection (string & torch.device-like, direct & nested)
    assert ee._device_spec_has_explicit_nonzero_cuda_index("cuda:1") is True
    assert ee._device_spec_has_explicit_nonzero_cuda_index("cuda:2") is True
    assert ee._device_spec_has_explicit_nonzero_cuda_index("cuda:0") is False
    assert ee._device_spec_has_explicit_nonzero_cuda_index("cuda") is False
    assert ee._device_spec_has_explicit_nonzero_cuda_index("cpu") is False
    assert ee._device_spec_has_explicit_nonzero_cuda_index(None) is False
    assert ee._device_spec_has_explicit_nonzero_cuda_index(types.SimpleNamespace(type="cuda", index=1)) is True
    assert ee._device_spec_has_explicit_nonzero_cuda_index(types.SimpleNamespace(type="cuda", index=0)) is False
    assert ee._device_spec_has_explicit_nonzero_cuda_index(types.SimpleNamespace(type="cuda", index=None)) is False

    p_c0 = types.SimpleNamespace(_device="cuda:0")
    p_c1 = types.SimpleNamespace(_device="cuda:1")
    p_nested_c1 = types.SimpleNamespace(_predictor=types.SimpleNamespace(_device_spec="cuda:1"))
    assert ee._planners_target_explicit_nonzero_cuda_ordinal([p_c0]) is False
    assert ee._planners_target_explicit_nonzero_cuda_ordinal([p_c1]) is True
    assert ee._planners_target_explicit_nonzero_cuda_ordinal([p_nested_c1]) is True

    # 2. Nested helper, container (list/dict), and __slots__ live CUDA tensor/module detection
    class _MockTensor:
        def __init__(self, is_cuda: bool) -> None:
            self.is_cuda = is_cuda

    class _MockMod:
        def __init__(self, params: List[_MockTensor], buffers: List[_MockTensor]) -> None:
            self._p = params
            self._b = buffers

        def parameters(self) -> List[_MockTensor]:
            return self._p

        def buffers(self) -> List[_MockTensor]:
            return self._b

    class _SlottedCudaPlanner:
        __slots__ = ("_helper",)

        def __init__(self, helper: Any) -> None:
            self._helper = helper

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _MockTensor  # type: ignore[attr-defined]
    fake_torch.nn = types.SimpleNamespace(Module=_MockMod)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    cuda_mod = _MockMod([_MockTensor(True)], [])
    cpu_mod = _MockMod([_MockTensor(False)], [_MockTensor(False)])
    p_nested_helper = types.SimpleNamespace(_predictor=types.SimpleNamespace(net=cuda_mod))
    p_list_mod = types.SimpleNamespace(models=[cpu_mod, cuda_mod])
    p_dict_tensor = types.SimpleNamespace(_state={"buf": _MockTensor(True)})
    p_slotted = _SlottedCudaPlanner(types.SimpleNamespace(net=cuda_mod))
    p_all_cpu = types.SimpleNamespace(_predictor=types.SimpleNamespace(net=cpu_mod), models=[cpu_mod])
    assert ee._planners_hold_live_cuda_tensors([p_nested_helper]) is True
    assert ee._planners_hold_live_cuda_tensors([p_list_mod]) is True
    assert ee._planners_hold_live_cuda_tensors([p_dict_tensor]) is True
    assert ee._planners_hold_live_cuda_tensors([p_slotted]) is True
    assert ee._planners_hold_live_cuda_tensors([p_all_cpu]) is False
    assert ee._planner_uses_cuda(p_nested_helper) is True

    # 3. Explicit cuda:1 and unpicklable GPU planners MUST bypass 1-GPU-pinned ProcessPoolExecutor(spawn)
    #    and execute cleanly in-process without ever invoking spawn!
    _gpkg, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    db1 = tmp_path / "log_c1_guard.db"
    toks = _create_synthetic_db(db1, "log_c1_guard", map_name, map_version, x0, y0, [(12, 5.0, 2), (12, 20.0, 2)])
    db_specs = [(db1, "log_c1_guard", toks, 1.0)]

    class _ForbidSpawnPool:
        def __init__(self, *a: Any, **kw: Any) -> None:
            raise AssertionError("ProcessPoolExecutor(spawn) must not be launched for cuda:1 or unpicklable planners")

    class _Cuda1SimulatedPlanner(_StandaloneNeuralPlanner):
        def __init__(self) -> None:
            super().__init__(batched=False)
            self._device = "cuda:1"

    class _UnpicklableCudaPlanner(_StandaloneNeuralPlanner):
        def __init__(self) -> None:
            super().__init__(batched=False)
            self._device = "cuda:0"
            self._unpicklable_hook = lambda x: x

    monkeypatch.setattr(ee, "_probe_visible_gpus_without_cuda_init", lambda: [("GPU-A", 20.0), ("GPU-B", 20.0)])
    monkeypatch.setattr(ee.concurrent.futures, "ProcessPoolExecutor", _ForbidSpawnPool)
    monkeypatch.setenv("NUPLAN_FAST_NATIVE_EXTERNAL", "1")
    w_proc = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)

    p_cuda1 = _Cuda1SimulatedPlanner()
    reps_c1 = try_fast_execute_external_planner_runners(
        _make_runners(db_specs, map_root, map_version, map_name, [p_cuda1, p_cuda1], tmp_path / "m_c1"),
        worker=w_proc,
        exit_on_failure=True,
    )
    assert reps_c1 is not None and len(reps_c1) == 2 and all(r.succeeded for r in reps_c1)

    p_unpick = _UnpicklableCudaPlanner()
    assert ee._planners_picklable_for_spawn([p_unpick]) is False
    reps_up = try_fast_execute_external_planner_runners(
        _make_runners(db_specs, map_root, map_version, map_name, [p_unpick, p_unpick], tmp_path / "m_up"),
        worker=w_proc,
        exit_on_failure=True,
    )
    assert reps_up is not None and len(reps_up) == 2 and all(r.succeeded for r in reps_up)

    # 4. _is_main_module_spawn_safe rejects <stdin> and __main__ planners under python -c,
    #    while allowing importable planners under python -c
    orig_main = sys.modules["__main__"]
    try:
        sys.modules["__main__"] = types.SimpleNamespace(__spec__=None, __file__="<stdin>")  # type: ignore[assignment]
        assert ee._is_main_module_spawn_safe([p_c0]) is False
        sys.modules["__main__"] = types.SimpleNamespace(__spec__=None, __file__=None)  # type: ignore[assignment]
        assert ee._is_main_module_spawn_safe([p_c0]) is True
        MainCls = type("MainPlanner", (), {"__module__": "__main__"})
        assert ee._is_main_module_spawn_safe([MainCls()]) is False
    finally:
        sys.modules["__main__"] = orig_main
