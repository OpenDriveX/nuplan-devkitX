"""Unit and integration tests for C++20 external-planner evaluation, hybrid metrics, and worker routing."""

from __future__ import annotations

import pathlib
import subprocess
import sys
import types
from collections import deque
from typing import Any, List
from unittest.mock import MagicMock

import numpy as np
import pytest
from omegaconf import OmegaConf

from nuplan._fast.external_eval import (
    _build_city_db_batches,
    _is_cuda_initialized_in_parent,
    _merge_raw_metric_dicts,
    _NativeDetectionsTracks,
    _NativeHistoryBuffer,
    _resolve_external_fork_workers,
    _step_external_trajectory,
    try_fast_execute_external_planner_runners,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.hardware import HardwareProfile, WorkerPlan
from nuplan._fast.native_eval import (
    _extract_metric_callback,
    _is_noop_callback,
    _is_ray_worker,
    _resolve_native_threads,
    _validate_and_split_metrics_config,
)
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.metrics.evaluation_metrics.base.metric_base import MetricBase
from nuplan.planning.metrics.evaluation_metrics.common.ego_expert_l2_error import EgoExpertL2ErrorStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_expert_l2_error_with_yaw import (
    EgoExpertL2ErrorWithYawStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import EgoLaneChangeStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_mean_speed import EgoMeanSpeedStatistics
from nuplan.planning.metrics.metric_engine import MetricsEngine
from nuplan.planning.metrics.metric_result import MetricStatistics
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import _LOCAL_WORKER_CLASS_NAMES
from nuplan.planning.script.builders.worker_pool_builder import build_worker
from nuplan.planning.simulation.callback.abstract_callback import AbstractCallback
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.history.simulation_history import SimulationHistory
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    _transform_predictions_to_arrays_fast,
    transform_predictions_to_states,
)
from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_sequential import Sequential


# ---------------------------------------------------------------------------
# 1. Batching & oversized-DB straggler splitting
# ---------------------------------------------------------------------------
def _make_batch_item(idx: int, log_file: str, gpkg: str) -> tuple[int, tuple[Any, ...], Any, Any, None, float]:
    spec = (log_file, f"log_{idx}", f"tok_{idx}", "type", gpkg)
    return (idx, spec, None, None, None, 0.1)


def test_build_city_db_batches_edge_cases() -> None:
    assert _build_city_db_batches([], 4) == []
    one = [_make_batch_item(0, "/a.db", "/c0.gpkg")]
    assert _build_city_db_batches(one, 4) == [one]
    assert _build_city_db_batches(one, 1) == [one]


def test_build_city_db_batches_splits_oversized_db_and_preserves_city() -> None:
    # 1 giant DB (60 scenarios) + 20 tiny DBs in city A, plus 20 tiny DBs in city B
    items = [_make_batch_item(i, "/cityA/giant.db", "/cityA.gpkg") for i in range(60)]
    items += [_make_batch_item(60 + i, f"/cityA/small_{i}.db", "/cityA.gpkg") for i in range(20)]
    items += [_make_batch_item(80 + i, f"/cityB/small_{i}.db", "/cityB.gpkg") for i in range(20)]

    # Single-city mode (Ray / spawn)
    batches_city = _build_city_db_batches(items, 16, group_by_city=True)
    assert len(batches_city) <= 16
    seen = []
    for b in batches_city:
        cities = {it[1][4] for it in b}
        assert len(cities) == 1, "Single-city batching must not mix cities"
        # Giant 60-scenario DB must be split so no single worker stalls on all 60 scenarios
        assert len(b) <= 12
        seen.extend(it[0] for it in b)
    assert sorted(seen) == list(range(len(items)))

    # Global CoW mode (pre-fork with all city maps shared)
    batches_global = _build_city_db_batches(items, 16, group_by_city=False)
    assert len(batches_global) == 16
    assert max(len(b) for b in batches_global) <= 8
    assert sorted(it[0] for b in batches_global for it in b) == list(range(len(items)))

    # Fewer target batches than cities
    batches_few = _build_city_db_batches(items, 1, group_by_city=True)
    assert len(batches_few) == 1 and len(batches_few[0]) == len(items)
    items_4cities = [_make_batch_item(i, f"/c{i % 4}/d{i}.db", f"/c{i % 4}.gpkg") for i in range(20)]
    batches_2 = _build_city_db_batches(items_4cities, 2, group_by_city=True)
    assert len(batches_2) == 2
    assert sorted(it[0] for b in batches_2 for it in b) == list(range(20))


# ---------------------------------------------------------------------------
# 2. Columnar metric dict merging
# ---------------------------------------------------------------------------
def test_merge_raw_metric_dicts() -> None:
    d1 = {
        "scores": np.array([1.0, 2.0], dtype=np.float64),
        "ts": (np.array([0, 2, 3], dtype=np.int32), np.array([10, 20, 30], dtype=np.int64), None),
        "nested": {
            "vals": (
                np.array([0, 1, 1], dtype=np.int32),
                np.array([0.5], dtype=np.float64),
                np.array([0, 1], dtype=np.uint8),
            ),
            "scalar": np.array([3.0, 4.0], dtype=np.float64),
            "meta": "unit",
        },
    }
    d2 = {
        "scores": np.array([5.0], dtype=np.float64),
        "ts": (np.array([0, 2], dtype=np.int32), np.array([40, 50], dtype=np.int64), None),
        "nested": {
            "vals": (np.array([0, 2], dtype=np.int32), np.array([0.7, 0.8], dtype=np.float64), None),
            "scalar": np.array([6.0], dtype=np.float64),
            "meta": "unit",
        },
    }
    assert _merge_raw_metric_dicts([d1]) is d1
    merged = _merge_raw_metric_dicts([d1, d2])
    np.testing.assert_array_equal(merged["scores"], np.array([1.0, 2.0, 5.0]))
    off, vals, mask = merged["ts"]
    np.testing.assert_array_equal(off, np.array([0, 2, 3, 5], dtype=np.int32))
    np.testing.assert_array_equal(vals, np.array([10, 20, 30, 40, 50], dtype=np.int64))
    assert mask is None
    noff, nvals, nmask = merged["nested"]["vals"]
    np.testing.assert_array_equal(noff, np.array([0, 1, 1, 3], dtype=np.int32))
    np.testing.assert_array_equal(nvals, np.array([0.5, 0.7, 0.8]))
    np.testing.assert_array_equal(nmask, np.array([0, 1, 0], dtype=np.uint8))
    np.testing.assert_array_equal(merged["nested"]["scalar"], np.array([3.0, 4.0, 6.0]))
    assert merged["nested"]["meta"] == "unit"


# ---------------------------------------------------------------------------
# 3. No-op callback detection & hybrid metrics validation
# ---------------------------------------------------------------------------
class _PureNoOpCallback(AbstractCallback):
    def on_initialization_start(self, setup: Any, planner: Any) -> None:
        pass

    def on_initialization_end(self, setup: Any, planner: Any) -> None:
        return None

    def on_step_start(self, setup: Any, planner: Any) -> None:
        pass

    def on_step_end(self, setup: Any, planner: Any, sample: Any) -> None:
        pass

    def on_planner_start(self, setup: Any, planner: Any) -> None:
        pass

    def on_planner_end(self, setup: Any, planner: Any, trajectory: Any) -> None:
        pass

    def on_simulation_start(self, setup: Any) -> None:
        pass

    def on_simulation_end(self, setup: Any, planner: Any, history: Any) -> None:
        pass


class _StatefulCallback(_PureNoOpCallback):
    def __init__(self) -> None:
        self.count = 0

    def on_step_end(self, setup: Any, planner: Any, sample: Any) -> None:
        self.count += 1


def test_noop_callback_detection(tmp_path: pathlib.Path) -> None:
    noop = _PureNoOpCallback()
    stateful = _StatefulCallback()
    assert _is_noop_callback(noop) is True
    assert _is_noop_callback(stateful) is False

    # Instance-level override must be rejected
    noop_overridden = _PureNoOpCallback()
    noop_overridden.on_step_end = lambda *a, **k: None  # type: ignore[method-assign]
    assert _is_noop_callback(noop_overridden) is False

    me = MetricsEngine(main_save_path=tmp_path, metrics=[])
    mc = MetricCallback(me)
    assert _extract_metric_callback(MultiCallback([mc, noop])) == (True, mc)
    assert _extract_metric_callback(MultiCallback([mc, stateful])) == (False, None)
    assert _extract_metric_callback(MultiCallback([noop])) == (True, None)


class _IndependentCustomMetric(MetricBase):
    def compute(self, history: SimulationHistory, scenario: Any) -> List[MetricStatistics]:
        return []


class _DependentCustomMetric(MetricBase):
    def __init__(self, dep: Any) -> None:
        super().__init__(name="dep_custom", category="Planning")
        self._deps = [dep]

    def compute(self, history: SimulationHistory, scenario: Any) -> List[MetricStatistics]:
        return []


def test_validate_and_split_metrics_config(tmp_path: pathlib.Path) -> None:
    lc = EgoLaneChangeStatistics("ego_lane_change", "Planning", max_fail_rate=0.3)
    ms = EgoMeanSpeedStatistics("ego_mean_speed", "Dynamics")
    l2 = EgoExpertL2ErrorStatistics("ego_expert_L2_error", "Planning", discount_factor=1.0)
    l2y = EgoExpertL2ErrorWithYawStatistics(
        "ego_expert_L2_error_with_yaw", "Planning", discount_factor=1.0, heading_diff_weight=2.5
    )
    indep = _IndependentCustomMetric("indep", "Efficiency")

    # Stock + 3 new common metrics -> all native
    mc_native = MetricCallback(MetricsEngine(main_save_path=tmp_path, metrics=[lc, ms, l2, l2y]))
    res = _validate_and_split_metrics_config(mc_native, allow_extra_metrics=False)
    assert res is not None
    mcfg, _, mbc, extra = res
    assert mcfg["compute_mean_speed"] is True
    assert mcfg["compute_l2_error"] is True
    assert mcfg["compute_l2_error_with_yaw"] is True
    assert extra == []
    assert len(mbc) == 4

    # discount_factor != 1.0 declines cleanly to preserve upstream behavior
    l2_bad = EgoExpertL2ErrorStatistics("ego_expert_L2_error", "Planning", discount_factor=0.9)
    mc_bad = MetricCallback(MetricsEngine(main_save_path=tmp_path, metrics=[l2_bad]))
    assert _validate_and_split_metrics_config(mc_bad, allow_extra_metrics=True) is None

    # Hybrid independent custom metric: declined when allow_extra_metrics=False, split when True
    mc_hybrid = MetricCallback(MetricsEngine(main_save_path=tmp_path, metrics=[lc, ms, indep]))
    assert _validate_and_split_metrics_config(mc_hybrid, allow_extra_metrics=False) is None
    res_h = _validate_and_split_metrics_config(mc_hybrid, allow_extra_metrics=True)
    assert res_h is not None
    assert res_h[3] == [indep]

    # Dependent custom metric referencing a native metric -> must decline safely
    dep = _DependentCustomMetric(lc)
    mc_dep = MetricCallback(MetricsEngine(main_save_path=tmp_path, metrics=[lc, dep]))
    assert _validate_and_split_metrics_config(mc_dep, allow_extra_metrics=True) is None


# ---------------------------------------------------------------------------
# 4. Lazy DetectionsTracks, HistoryBuffer O(1), and trajectory stepping
# ---------------------------------------------------------------------------
def _make_ego(t_us: int, x: float = 0.0, y: float = 0.0, h: float = 0.0, v: float = 5.0) -> EgoState:
    return EgoState.build_from_rear_axle(
        StateSE2(x, y, h),
        vehicle_parameters=get_pacifica_parameters(),
        rear_axle_velocity_2d=StateVector2D(v, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(t_us),
    )


def test_native_detections_tracks_lazy_and_cached() -> None:
    import copy
    import pickle

    fake_group = MagicMock()
    expected = TrackedObjects([])
    fake_group.materialize_tracked_objects.return_value = expected

    obs = _NativeDetectionsTracks(fake_group, 3, False, 7)
    # External planners such as ZhengYinan-AIR/Diffusion-Planner check exact type equality
    # (`type(obs) == DetectionsTracks`), not only `isinstance(obs, DetectionsTracks)`.
    assert type(obs) is DetectionsTracks
    assert type(obs) == DetectionsTracks  # noqa: E721
    assert isinstance(obs, DetectionsTracks)
    assert obs.detection_type() == "DetectionsTracks"
    assert obs._group is fake_group
    assert obs._materialized is None
    fake_group.materialize_tracked_objects.assert_not_called()

    first = obs.tracked_objects
    second = obs.tracked_objects
    assert first is expected
    assert second is expected
    assert obs == DetectionsTracks(expected)
    fake_group.materialize_tracked_objects.assert_called_once_with(3, False, 7)

    # deepcopy & pickle on an unmaterialized lazy DetectionsTracks produce authentic DetectionsTracks
    fake_group2 = MagicMock()
    fake_group2.materialize_tracked_objects.return_value = TrackedObjects([])
    obs2 = _NativeDetectionsTracks(fake_group2, 1, True, 2)
    assert type(copy.deepcopy(obs2)) is DetectionsTracks
    assert type(pickle.loads(pickle.dumps(obs2))) is DetectionsTracks
    fake_group2.materialize_tracked_objects.assert_called_once_with(1, True, 2)

    # Post-materialization reassignment must still detach _group
    replacement = TrackedObjects([])
    obs.tracked_objects = replacement
    assert obs._group is None
    assert obs.tracked_objects is replacement


def test_history_buffer_o1_current_state_and_size() -> None:
    e0 = _make_ego(0, 0.0, 0.0)
    e1 = _make_ego(100_000, 1.0, 0.0)
    e2 = _make_ego(200_000, 2.0, 0.0)
    o0, o1, o2 = DetectionsTracks(TrackedObjects([])), DetectionsTracks(TrackedObjects([])), DetectionsTracks(TrackedObjects([]))

    buf = _NativeHistoryBuffer(deque([e0], maxlen=2), deque([o0], maxlen=2), sample_interval=0.1)
    assert buf.size == 1
    assert buf.current_state == (e0, o0)

    buf._push_native(e1, o1)
    assert buf.size == 2
    assert buf.current_state == (e1, o1)

    # Maxlen=2 evicts e0
    buf._push_native(e2, o2)
    assert buf.size == 2
    assert buf.current_state == (e2, o2)
    assert buf.ego_states == [e1, e2]
    assert buf.observations == [o1, o2]

    # Empty buffer raises ValueError on init
    with pytest.raises(ValueError):
        SimulationHistoryBuffer(deque(maxlen=2), deque(maxlen=2), sample_interval=0.1)
    assert buf.ego_state_buffer[-1] is e2
    assert buf.observation_buffer[-1] is o2


class _CustomTrajectory(AbstractTrajectory):
    def __init__(self, states: List[EgoState]) -> None:
        self._states = states

    @property
    def start_time(self) -> TimePoint:
        return self._states[0].time_point

    @property
    def end_time(self) -> TimePoint:
        return self._states[-1].time_point

    def get_state_at_time(self, time_point: TimePoint) -> EgoState:
        return self._states[0]

    def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
        return [self._states[0] for _ in time_points]

    def get_sampled_trajectory(self) -> List[EgoState]:
        return list(self._states)


def test_step_external_trajectory_fast_and_generic() -> None:
    vp = get_pacifica_parameters()
    e0 = _make_ego(1_000_000, 0.0, 0.0, 0.1)
    e1 = _make_ego(1_500_000, 2.5, 0.2, 0.1)
    fake_group = MagicMock()
    fake_group.step_linear.return_value = (True, "", False, e1, [], None)
    fake_group.step_arrays.return_value = (True, "", False, e1, [], None)

    # InterpolatedTrajectory hits fast step_linear path
    traj_fast = InterpolatedTrajectory([e0, e1])
    _step_external_trajectory(fake_group, 0, traj_fast, vp, is_final_step=False)
    assert fake_group.step_linear.call_count == 1
    assert fake_group.step_arrays.call_count == 0

    # Custom AbstractTrajectory hits generic step_arrays path
    traj_custom = _CustomTrajectory([e0, e1])
    _step_external_trajectory(fake_group, 0, traj_custom, vp, is_final_step=False)
    assert fake_group.step_arrays.call_count == 1
    args = fake_group.step_arrays.call_args[0]
    np.testing.assert_array_equal(args[1], np.array([1_000_000, 1_500_000], dtype=np.int64))

    # Final step calls step_arrays with empty arrays
    _step_external_trajectory(fake_group, 0, traj_fast, vp, is_final_step=True)
    assert len(fake_group.step_arrays.call_args[0][1]) == 0


# ---------------------------------------------------------------------------
# 5. MLPlanner transform_utils fast vectorized path parity & lazy scipy
# ---------------------------------------------------------------------------
def test_transform_utils_fast_parity_and_lazy_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify transform_utils does not eagerly import scipy
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import nuplan.planning.simulation.planner.ml_planner.transform_utils; "
            "assert 'scipy' not in sys.modules and 'scipy.interpolate' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Unexpected eager scipy import: {proc.stderr}"

    # Verify numerical parity across wrapped heading (±pi) boundary
    ego_prev = _make_ego(900_000, x=122.8, y=-56.7, h=3.09, v=6.0)
    ego = _make_ego(1_000_000, x=123.4, y=-56.7, h=3.10, v=6.0)
    ego_hist = deque([ego_prev, ego])
    preds = np.array(
        [[k * 1.5, np.sin(k * 0.2) * 0.4, 0.08 * k] for k in range(1, 17)],
        dtype=np.float32,
    )

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_states = transform_predictions_to_states(
        preds, ego_hist, future_horizon=8.0, step_interval=0.5, include_ego_state=True
    )

    monkeypatch.setenv("NUPLAN_FAST", "1")
    fast_states = transform_predictions_to_states(
        preds, ego_hist, future_horizon=8.0, step_interval=0.5, include_ego_state=True
    )
    future_times_us, abs_poses, vel_out, acc_out = _transform_predictions_to_arrays_fast(
        preds, ego_hist, future_horizon=8.0, step_interval=0.5
    )

    assert len(ref_states) == len(fast_states) == len(future_times_us) + 1
    for rs, fs in zip(ref_states, fast_states):
        assert rs.time_point.time_us == fs.time_point.time_us
        assert abs(rs.rear_axle.x - fs.rear_axle.x) < 1e-11
        assert abs(rs.rear_axle.y - fs.rear_axle.y) < 1e-11
        assert abs(rs.rear_axle.heading - fs.rear_axle.heading) < 1e-11
    for i, rs in enumerate(ref_states[1:]):
        assert rs.time_point.time_us == int(future_times_us[i])
        assert abs(rs.rear_axle.x - float(abs_poses[i, 0])) < 1e-7
        assert abs(rs.rear_axle.y - float(abs_poses[i, 1])) < 1e-7
        # _transform_predictions_to_arrays_fast uses float64 trig (more accurate than upstream float32 as_matrix)
        expected_h = (ego.rear_axle.heading + float(preds[i, 2]) + np.pi) % (2.0 * np.pi) - np.pi
        assert abs(float(abs_poses[i, 2]) - expected_h) < 1e-14
        assert abs(rs.rear_axle.heading - float(abs_poses[i, 2])) < 1e-7
        assert abs(rs.dynamic_car_state.rear_axle_velocity_2d.x - float(vel_out[i, 0])) < 1e-6
        assert abs(rs.dynamic_car_state.rear_axle_velocity_2d.y - float(vel_out[i, 1])) < 1e-6
        assert abs(rs.dynamic_car_state.rear_axle_acceleration_2d.x - float(acc_out[i, 0])) < 1e-5
        assert abs(rs.dynamic_car_state.rear_axle_acceleration_2d.y - float(acc_out[i, 1])) < 1e-5


# ---------------------------------------------------------------------------
# 6. Hardware-adaptive worker sizing, Ray subclass MRO, and safety guards
# ---------------------------------------------------------------------------
def test_resolve_external_fork_workers_adaptive_and_manual() -> None:
    def _mk_worker(eff_phys: int, avail_gib: float, max_w: int, manual: bool) -> Any:
        prof = HardwareProfile(
            logical_cpus=eff_phys * 2,
            physical_cpus=eff_phys,
            cgroup_cpu_quota=None,
            effective_physical_cpus=float(eff_phys),
            host_total_ram_bytes=int(avail_gib * 1024**3),
            host_available_ram_bytes=int(avail_gib * 1024**3),
            cgroup_memory_limit_bytes=None,
            available_ram_bytes=int(avail_gib * 1024**3),
        )
        plan = WorkerPlan(
            max_workers=max_w,
            use_process_pool=True,
            mp_start_method="fork",
            single_thread_blas=True,
            city_grouped=True,
            cpu_ceiling=max_w,
            ram_ceiling=max_w,
            worker_env={},
            profile=prof,
            manual_max_workers=manual,
        )
        w = MagicMock()
        w._worker_plan = plan
        w.number_of_threads = max_w
        return w

    # 4-core / 8 GiB laptop stays conservative at worker.number_of_threads (3)
    w_laptop = _mk_worker(eff_phys=4, avail_gib=8.0, max_w=3, manual=False)
    assert _resolve_external_fork_workers(w_laptop, None, 100) == 3

    # 72-core / 384 GiB server scales smoothly with >= 15% CPU headroom (<= 61)
    w_server = _mk_worker(eff_phys=72, avail_gib=384.0, max_w=32, manual=False)
    n_srv = _resolve_external_fork_workers(w_server, None, 1000)
    assert 32 <= n_srv <= 61

    # Low-RAM container (64 cores, only 4 GiB available) respects RAM headroom
    w_lowram = _mk_worker(eff_phys=64, avail_gib=4.0, max_w=2, manual=False)
    assert _resolve_external_fork_workers(w_lowram, None, 100) <= 7

    # Explicit manual override ALWAYS wins
    w_manual = _mk_worker(eff_phys=72, avail_gib=384.0, max_w=12, manual=True)
    assert _resolve_external_fork_workers(w_manual, None, 1000) == 12
    assert _resolve_external_fork_workers(w_manual, 2, 1000) == 6


def test_build_worker_local_ray_default_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUPLAN_FORCE_RAY", raising=False)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    cfg = OmegaConf.create(
        {
            "output_dir": "/tmp/out",
            "number_of_gpus_allocated_per_simulation": 0,
            "worker": {
                "_target_": "nuplan.planning.utils.multithreading.worker_ray.RayDistributed",
                "threads_per_node": 4,
                "debug_mode": False,
                "use_distributed": False,
            },
        }
    )
    w = build_worker(cfg)
    assert isinstance(w, SingleMachineParallelExecutor)
    assert w.number_of_threads == 4

    # debug_mode=True routes to Sequential
    cfg.worker.debug_mode = True
    assert isinstance(build_worker(cfg), Sequential)


def test_ray_subclass_mro_recognition() -> None:
    class RayDistributed:
        pass

    class RayDistributedWithTempDir(RayDistributed):
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(number_of_nodes=1)
            self.number_of_threads = 16

    w_sub = RayDistributedWithTempDir()
    assert _is_ray_worker(w_sub) is True
    assert any(cls.__name__ in _LOCAL_WORKER_CLASS_NAMES for cls in type(w_sub).__mro__)
    assert _resolve_native_threads(w_sub, None, 100) == 16
    assert _resolve_native_threads(w_sub, 2, 100) == 8


def test_external_eval_guards_and_cuda_fork_check(monkeypatch: pytest.MonkeyPatch) -> None:
    # Empty runners -> None
    assert try_fast_execute_external_planner_runners([], worker=Sequential()) is None

    # Env disable switches -> None
    dummy = [MagicMock()]
    for var in ("NUPLAN_FAST", "NUPLAN_FAST_CPP", "NUPLAN_FAST_NATIVE_EVAL", "NUPLAN_FAST_NATIVE_EXTERNAL"):
        monkeypatch.setenv(var, "0")
        assert try_fast_execute_external_planner_runners(dummy, worker=Sequential()) is None
        monkeypatch.delenv(var, raising=False)

    # Unsupported worker -> None
    assert try_fast_execute_external_planner_runners(dummy, worker=object()) is None

    # CUDA init guard never imports torch and detects initialized CUDA safely
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert _is_cuda_initialized_in_parent() is True

    fake_torch_off = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch_off)
    assert _is_cuda_initialized_in_parent() is False


# ---------------------------------------------------------------------------
# 7. C++20 NativeExternalDbGroup & preload_native_city_maps_c boundary checks
# ---------------------------------------------------------------------------
def test_cpp_external_db_group_boundary_checks() -> None:
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension disabled or unavailable")
    assert hasattr(cpp, "NativeExternalDbGroup")
    assert hasattr(cpp, "preload_native_city_maps_c")

    # Empty preload list must be a safe no-op
    cpp.preload_native_city_maps_c([], 1)

    # Non-existent DB/GPKG must fail cleanly (ok=False, no crash)
    vp = get_pacifica_parameters()
    vp_t = (
        vp.width,
        vp.length,
        vp.height,
        vp.wheel_base,
        vp.rear_axle_to_center,
        vp.cog_position_from_rear_axle,
        vp.front_length,
        vp.rear_length,
    )
    ct_t = (10.0, 1.0, 1.0, 10.0, 0.0, 1.0, 0.1, 10, 1e-4, 1e-2, 1e-6, 0.5, 0.2, 1.047, 0.2, 0.05)
    bad_spec = (
        "/nonexistent_path/fake.db",
        "fake_log",
        "0000000000000000",
        "unknown",
        "/nonexistent_path/fake.gpkg",
        "TestPlanner",
        0,
        False,
        0.0,
        0.0,
        1.0,
        vp_t,
        (),
        ct_t,
        (False,),
        21,
    )
    grp = cpp.NativeExternalDbGroup([bad_spec], {"compute_metrics": False}, False, 1)
    assert grp.ok is False


def test_zero_copy_fork_batch_by_index_avoids_pickling(monkeypatch: pytest.MonkeyPatch) -> None:
    import concurrent.futures
    import multiprocessing

    import nuplan._fast.external_eval as ext_mod

    with pytest.raises(RuntimeError, match="Missing pre-fork"):
        ext_mod._run_native_external_fork_batch_by_index(0)

    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("fork start method not available")

    # Local class / lambda cannot be pickled by standard pickle, proving zero-copy fork inheritance.
    class _UnpicklablePlanner:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.fn = lambda x: x + 1

    seen_tags = []

    def _fake_worker_batch(batch, mcfg, math_exact, exit_on_failure, map_meta, extra):
        return ([(0, batch[0].tag)], [], {}, [])

    monkeypatch.setattr(ext_mod, "_run_native_external_worker_batch", _fake_worker_batch)
    ext_mod._FORK_BATCH_STATE = (
        [[_UnpicklablePlanner("p0")], [_UnpicklablePlanner("p1")]],
        {},
        False,
        True,
        {},
        (),
    )
    try:
        mp_ctx = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=mp_ctx) as pool:
            futs = [pool.submit(ext_mod._run_native_external_fork_batch_by_index, i) for i in range(2)]
            for f in futs:
                reps, _, _, _ = f.result()
                seen_tags.append(reps[0][1])
    finally:
        ext_mod._FORK_BATCH_STATE = None

    assert sorted(seen_tags) == ["p0", "p1"]
    assert ext_mod._FORK_BATCH_STATE is None


# ---------------------------------------------------------------------------
# 8. Regression tests for Bugs C1-C9 (trajectory resampling, GPU routing, Ray, callbacks, lazy pandas)
# ---------------------------------------------------------------------------
class _DebugInterpolatedTrajectory(InterpolatedTrajectory):
    """Subclass adding metadata without overriding interpolation (e.g. a debug trajectory wrapper)."""

    def __init__(self, states: List[EgoState], meta: dict[str, Any]) -> None:
        super().__init__(states)
        self.debug_meta = meta


class _NonlinearTrajectory(AbstractTrajectory):
    """Quadratic lateral curve y(t) = 2 * dt^2 between endpoints."""

    def __init__(self, t0_us: int, t1_us: int) -> None:
        self._t0 = t0_us
        self._t1 = t1_us

    @property
    def start_time(self) -> TimePoint:
        return TimePoint(self._t0)

    @property
    def end_time(self) -> TimePoint:
        return TimePoint(self._t1)

    def get_state_at_time(self, time_point: TimePoint) -> EgoState:
        dt = (time_point.time_us - self._t0) * 1e-6
        return _make_ego(time_point.time_us, x=5.0 * dt, y=2.0 * dt * dt, h=0.0)

    def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
        return [self.get_state_at_time(tp) for tp in time_points]

    def get_sampled_trajectory(self) -> List[EgoState]:
        return [self.get_state_at_time(self.start_time), self.get_state_at_time(self.end_time)]


def test_step_external_trajectory_nonlinear_resampling_and_subclass() -> None:
    vp = get_pacifica_parameters()
    e0 = _make_ego(1_000_000, 0.0, 0.0, 0.0)
    e1 = _make_ego(2_000_000, 5.0, 0.0, 0.0)
    fake_group = MagicMock()
    fake_group.step_linear.return_value = (True, "", False, e1, [], None)
    fake_group.step_arrays.return_value = (True, "", False, e1, [], None)

    # InterpolatedTrajectory subclass (no interpolation override) hits fast step_linear
    dbg_traj = _DebugInterpolatedTrajectory([e0, e1], {"score": 1.0})
    _step_external_trajectory(fake_group, 0, dbg_traj, vp, is_final_step=False)
    assert fake_group.step_linear.call_count == 1
    assert fake_group.step_arrays.call_count == 0

    # Non-linear AbstractTrajectory resamples at discretization_time grid + off-grid cur_time_us
    nl_traj = _NonlinearTrajectory(1_000_000, 2_000_000)
    _step_external_trajectory(
        fake_group,
        0,
        nl_traj,
        vp,
        is_final_step=False,
        discretization_time=0.2,
        cur_time_us=1_050_000,
    )
    assert fake_group.step_arrays.call_count == 1
    _, t_arr, _, y_arr, _, _ = fake_group.step_arrays.call_args[0]
    expected_t = np.array([1_000_000, 1_050_000, 1_200_000, 1_400_000, 1_600_000, 1_800_000, 2_000_000], dtype=np.int64)
    np.testing.assert_array_equal(t_arr, expected_t)
    dt_s = (expected_t - 1_000_000) * 1e-6
    np.testing.assert_allclose(y_arr, 2.0 * dt_s * dt_s, atol=1e-12)


def test_cuda_detection_and_gpu_worker_sizing() -> None:
    from nuplan._fast.external_eval import (
        _planner_may_use_auto_cuda,
        _planner_uses_cuda,
        _resolve_external_gpu_workers,
    )

    p_cpu = types.SimpleNamespace(_device="cpu")
    p_explicit = types.SimpleNamespace(_core=types.SimpleNamespace(_device="cuda:0"))
    p_ml_auto = types.SimpleNamespace(_model_loader=types.SimpleNamespace(_device_spec="auto"))
    p_ml_cpu = types.SimpleNamespace(_model_loader=types.SimpleNamespace(_device_spec="cpu"))
    p_ml_cuda = types.SimpleNamespace(_model_loader=types.SimpleNamespace(_device_spec="cuda"))

    assert _planner_uses_cuda(p_cpu, has_visible_gpus=True) is False
    assert _planner_uses_cuda(p_explicit, has_visible_gpus=False) is True
    assert _planner_uses_cuda(p_ml_cpu, has_visible_gpus=True) is False
    assert _planner_uses_cuda(p_ml_cuda, has_visible_gpus=False) is True
    assert _planner_may_use_auto_cuda(p_ml_auto) is True
    assert _planner_uses_cuda(p_ml_auto, has_visible_gpus=False) is False
    assert _planner_uses_cuda(p_ml_auto, has_visible_gpus=True) is True

    # VRAM-aware GPU worker sizing skips busy GPUs (<3.5 GiB) and balances round-robin
    prof = HardwareProfile(
        logical_cpus=64,
        physical_cpus=32,
        cgroup_cpu_quota=None,
        effective_physical_cpus=32.0,
        host_total_ram_bytes=128 * 1024**3,
        host_available_ram_bytes=100 * 1024**3,
        cgroup_memory_limit_bytes=None,
        available_ram_bytes=100 * 1024**3,
    )
    plan_auto = WorkerPlan(
        max_workers=16,
        use_process_pool=True,
        mp_start_method="fork",
        single_thread_blas=True,
        city_grouped=True,
        cpu_ceiling=16,
        ram_ceiling=16,
        worker_env={},
        profile=prof,
        manual_max_workers=False,
    )
    w_auto = MagicMock()
    w_auto._worker_plan = plan_auto
    w_auto.number_of_threads = 16

    # GPU 0 busy (1.0 GiB), GPU 1 & GPU 5 free (20.0 GiB each -> capped at 4 workers/GPU = 8 total)
    n_w, assigned = _resolve_external_gpu_workers(w_auto, None, 100, [("0", 1.0), ("1", 20.0), ("5", 20.0)])
    assert n_w == 8
    assert "0" not in assigned
    assert assigned.count("1") == 4 and assigned.count("5") == 4
    assert assigned[:4] == ["1", "5", "1", "5"]

    # Manual override respected
    plan_man = WorkerPlan(**{**plan_auto.__dict__, "max_workers": 3, "manual_max_workers": True})
    w_man = MagicMock()
    w_man._worker_plan = plan_man
    w_man.number_of_threads = 3
    n_w_m, assigned_m = _resolve_external_gpu_workers(w_man, None, 100, [("0", 1.0), ("1", 20.0), ("5", 20.0)])
    assert n_w_m == 3
    assert assigned_m == ["1", "5", "1"]

    # All GPUs low VRAM -> falls back to GPU with most free VRAM
    n_w_low, assigned_low = _resolve_external_gpu_workers(w_auto, None, 10, [("0", 0.5), ("2", 2.5)])
    assert n_w_low == 1
    assert assigned_low == ["2"]


def test_ray_map_items_omits_none_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    from nuplan.planning.utils.multithreading.worker_pool import Task

    captured_opts: list[dict[str, Any]] = []
    options_called = False

    class _FakeRemoteFn:
        def options(self, **kwargs: Any) -> Any:
            nonlocal options_called
            options_called = True
            captured_opts.append(kwargs)
            return self

        def remote(self, *args: Any) -> Any:
            return args

    fake_ray = types.SimpleNamespace(
        ObjectRef=object,
        remote=lambda fn: _FakeRemoteFn(),
        wait=lambda ids: ([ids[0]], ids[1:]),
        get=lambda ref: ref,
    )
    if "ray" not in sys.modules:
        monkeypatch.setitem(sys.modules, "ray", fake_ray)
        monkeypatch.setitem(sys.modules, "ray.exceptions", types.SimpleNamespace(RayTaskError=RuntimeError))
        monkeypatch.setitem(sys.modules, "ray.remote_function", types.SimpleNamespace(RemoteFunction=object))

    import nuplan.planning.utils.multithreading.ray_execution as re_mod

    monkeypatch.setattr(re_mod, "ray", fake_ray)

    # num_cpus=None, num_gpus=None must NOT call .options(num_cpus=None, num_gpus=None)
    re_mod._ray_map_items(Task(fn=lambda x: x, num_cpus=None, num_gpus=None), [1, 2])
    assert options_called is False
    assert captured_opts == []

    # Explicit num_cpus / num_gpus are forwarded cleanly
    re_mod._ray_map_items(Task(fn=lambda x: x, num_cpus=1, num_gpus=0.5), [1])
    assert options_called is True
    assert captured_opts == [{"num_gpus": 0.5, "num_cpus": 1}]


def test_metric_file_callback_concat_schema_mismatch() -> None:
    import pyarrow as pa

    from nuplan.planning.simulation.main_callback.metric_file_callback import _concat_pa_tables_safe

    t_native = pa.table({"scenario_name": ["s1"], "metric_score": pa.array([1], type=pa.int64())})
    t_fallback = pa.table(
        {
            "scenario_name": ["s2"],
            "metric_score": pa.array([0.5], type=pa.float64()),
            "collision_energy": pa.array([12.3], type=pa.float64()),
        }
    )
    merged, is_pa = _concat_pa_tables_safe([t_native, t_fallback])
    assert is_pa is True
    assert merged.num_rows == 2
    assert set(merged.column_names) == {"scenario_name", "metric_score", "collision_energy"}
    assert merged.column("metric_score").to_pylist() == [1.0, 0.5]
    assert merged.column("collision_energy").to_pylist() == [None, 12.3]


def test_metric_summary_callback_handles_nan_in_algo_exact(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib
    import matplotlib.pyplot as plt

    from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback

    matplotlib.use("Agg")
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "algo_exact")

    cb = MetricSummaryCallback(
        metric_save_path=str(tmp_path),
        metric_aggregator_save_path=str(tmp_path),
        summary_output_path=str(tmp_path),
        num_bins=10,
        pdf_file_name="test.pdf",
    )
    fig, ax = plt.subplots()
    try:
        cb._render_ax_bar_hist(
            ax,
            np.array([1.0, float("nan"), 0.0]),
            "score",
            "percent",
            ["0.0", "1.0"],
            "p1",
            "blue",
            "test_metric",
        )
    finally:
        plt.close(fig)


def test_lazy_pandas_import_in_script_utils_and_distributed_filter() -> None:
    import nuplan.common.utils.distributed_scenario_filter as dsf
    import nuplan.planning.script.utils as su

    assert "pd" not in vars(su) and "pandas" not in vars(su)
    assert "pd" not in vars(dsf) and "pandas" not in vars(dsf)


def test_build_city_db_batches_prevents_city_skew_starvation() -> None:
    # 29 scenarios in Las Vegas + 1 each in Boston, Pittsburgh, Singapore with 4 GPU workers:
    # must NOT assign 29 scenarios to 1 worker and 1 each to the other 3.
    items = [_make_batch_item(i, f"/lv/d{i // 4}.db", "/lv.gpkg") for i in range(29)]
    items.append(_make_batch_item(29, "/bos/d0.db", "/bos.gpkg"))
    items.append(_make_batch_item(30, "/pit/d0.db", "/pit.gpkg"))
    items.append(_make_batch_item(31, "/sg/d0.db", "/sg.gpkg"))

    batches = _build_city_db_batches(items, 4, group_by_city=True)
    assert len(batches) == 4
    assert max(len(b) for b in batches) <= 9
    assert min(len(b) for b in batches) >= 7
    assert sorted(it[0] for b in batches for it in b) == list(range(32))


# ---------------------------------------------------------------------------
# 9. Adaptive GPU spawn worker CPU threads (Objective 1)
# ---------------------------------------------------------------------------
def test_resolve_gpu_worker_cpu_threads_and_init_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    from nuplan._fast.external_eval import _init_gpu_spawn_worker, _resolve_gpu_worker_cpu_threads
    from nuplan._fast.hardware import apply_blas_threads_env, init_worker_process

    # Adaptive thread sizing: eff_phys // pool_workers, capped sensibly to avoid contention
    assert _resolve_gpu_worker_cpu_threads(72.0, 4) == 8
    assert _resolve_gpu_worker_cpu_threads(32.0, 4) == 8
    assert _resolve_gpu_worker_cpu_threads(16.0, 4) == 4
    assert _resolve_gpu_worker_cpu_threads(12.0, 4) == 3
    assert _resolve_gpu_worker_cpu_threads(8.0, 8) == 1
    assert _resolve_gpu_worker_cpu_threads(4.0, 8) == 1
    assert _resolve_gpu_worker_cpu_threads(64.0, 1, max_threads_per_worker=12) == 12
    assert _resolve_gpu_worker_cpu_threads(0.0, 0) == 1

    # apply_blas_threads_env sets all BLAS/OpenMP vars and respects explicit user overrides
    env_vars = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    )
    for k in env_vars:
        monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("OMP_NUM_THREADS", "6")
    apply_blas_threads_env(4, force=False)
    assert os.environ["OMP_NUM_THREADS"] == "6"
    assert os.environ["MKL_NUM_THREADS"] == "4"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "4"

    apply_blas_threads_env(2, force=True)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["MKL_NUM_THREADS"] == "2"

    # _init_gpu_spawn_worker assigns CUDA_VISIBLE_DEVICES + adaptive CPU threads + torch.set_num_threads
    for k in env_vars:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    torch_threads: list[int] = []
    fake_torch = types.SimpleNamespace(set_num_threads=lambda n: torch_threads.append(int(n)))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    _init_gpu_spawn_worker(True, "GPU-3", 6)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-3"
    assert os.environ["OMP_NUM_THREADS"] == "6"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "6"
    assert torch_threads == [6]

    # When single_thread_blas=False and cpu_threads=None, init_worker_process leaves BLAS env untouched
    for k in env_vars:
        monkeypatch.delenv(k, raising=False)
    torch_threads.clear()
    init_worker_process(single_thread_blas=False, cpu_threads=None)
    assert "OMP_NUM_THREADS" not in os.environ
    assert torch_threads == []


# ---------------------------------------------------------------------------
# 10. CPython class identity & slot layout guards (Objective 2)
# ---------------------------------------------------------------------------
def test_cpp_slot_guards_stock_and_dynamic_subclass_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import math

    import nuplan.common.actor_state.agent as agent_mod
    import nuplan.common.actor_state.ego_state as ego_mod
    import nuplan.common.actor_state.state_representation as sr_mod
    import nuplan.common.actor_state.static_object as static_mod

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension disabled or unavailable")
    assert hasattr(cpp, "_build_external_py_samples_for_test_c")

    vp = get_pacifica_parameters()

    # 1. Stock classes must all take the fast path with exact numeric/type fields.
    stock = cpp._build_external_py_samples_for_test_c(vp, False)
    assert all(stock["fast_flags"].values()), f"Expected all stock classes fast: {stock['fast_flags']}"
    assert type(stock["ego"]) is ego_mod.EgoState
    assert stock["ego"].time_us == 1_000_000
    assert math.isclose(stock["ego"].rear_axle.x, 10.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(stock["ego"].rear_axle.y, 20.0, rel_tol=0.0, abs_tol=1e-12)
    assert len(stock["tracked_objects"].tracked_objects) == 2
    assert type(stock["tracked_objects"].tracked_objects[0]) is agent_mod.Agent
    assert type(stock["tracked_objects"].tracked_objects[1]) is static_mod.StaticObject
    stock_ag_tok = stock["tracked_objects"].tracked_objects[0].track_token
    stock_st_tok = stock["tracked_objects"].tracked_objects[1].track_token
    assert stock["iteration"].index == 3

    # 2. Downstream subclass with extra __slots__ replacing EgoState, Agent, StaticObject
    #    must immediately fail the guard and construct safely via Python __init__ without misalignment.
    init_calls: list[str] = []

    class CustomEgoState(ego_mod.EgoState):
        __slots__ = ("custom_tag",)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            init_calls.append("EgoState")
            super().__init__(*args, **kwargs)
            self.custom_tag = "ego_ok"

    class CustomAgent(agent_mod.Agent):
        __slots__ = ("agent_extra",)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            init_calls.append("Agent")
            super().__init__(*args, **kwargs)
            self.agent_extra = 42

    class CustomStaticObject(static_mod.StaticObject):
        __slots__ = ("static_extra",)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            init_calls.append("StaticObject")
            super().__init__(*args, **kwargs)
            self.static_extra = "cone_ok"

    with monkeypatch.context() as mp:
        mp.setattr(ego_mod, "EgoState", CustomEgoState)
        mp.setattr(agent_mod, "Agent", CustomAgent)
        mp.setattr(static_mod, "StaticObject", CustomStaticObject)

        res = cpp._build_external_py_samples_for_test_c(vp, False)
        assert res["fast_flags"]["EgoState"] is False
        assert res["fast_flags"]["Agent"] is False
        assert res["fast_flags"]["StaticObject"] is False
        assert res["fast_flags"]["StateSE2"] is True

        assert isinstance(res["ego"], CustomEgoState)
        assert res["ego"].custom_tag == "ego_ok"
        assert math.isclose(res["ego"].rear_axle.x, 10.0, abs_tol=1e-12)

        ag, st = res["tracked_objects"].tracked_objects
        assert isinstance(ag, CustomAgent) and ag.agent_extra == 42
        assert ag.track_token == stock_ag_tok
        assert isinstance(st, CustomStaticObject) and st.static_extra == "cone_ok"
        assert st.track_token == stock_st_tok
        assert set(init_calls) == {"EgoState", "Agent", "StaticObject"}

    # 3. Direct-slot classes (StateSE2 / StateVector2D / TimePoint) with altered/reordered __slots__
    #    must NEVER write raw slot offsets; they must fall back cleanly to live_cls(...).
    class ReorderedStateSE2:
        __slots__ = ("heading", "y", "x", "extra")

        def __init__(self, x: float, y: float, heading: float) -> None:
            self.x = x
            self.y = y
            self.heading = heading
            self.extra = "safe_se2"

        @property
        def point(self) -> Any:
            return sr_mod.Point2D(self.x, self.y)

        def serialize(self) -> list[float]:
            return [self.x, self.y, self.heading]

    class ExtraSlotVec2(sr_mod.StateVector2D):
        __slots__ = ("extra_vec",)

        def __init__(self, x: float, y: float) -> None:
            super().__init__(x, y)
            self.extra_vec = "safe_vec"

    class ExtraSlotTimePoint(sr_mod.TimePoint):
        __slots__ = ("extra_tp",)

        def __init__(self, time_us: int) -> None:
            super().__init__(time_us)
            self.extra_tp = "safe_tp"

    with monkeypatch.context() as mp:
        mp.setattr(sr_mod, "StateSE2", ReorderedStateSE2)
        mp.setattr(sr_mod, "StateVector2D", ExtraSlotVec2)
        mp.setattr(sr_mod, "TimePoint", ExtraSlotTimePoint)

        res = cpp._build_external_py_samples_for_test_c(vp, False)
        assert res["fast_flags"]["StateSE2"] is False
        assert res["fast_flags"]["StateVector2D"] is False
        assert res["fast_flags"]["TimePoint"] is False

        assert isinstance(res["ego"].rear_axle, ReorderedStateSE2)
        assert res["ego"].rear_axle.extra == "safe_se2"
        assert math.isclose(res["ego"].rear_axle.x, 10.0, abs_tol=1e-12)
        assert math.isclose(res["ego"].rear_axle.y, 20.0, abs_tol=1e-12)
        assert math.isclose(res["ego"].rear_axle.heading, 0.25, abs_tol=1e-12)
        assert isinstance(res["ego"].time_point, ExtraSlotTimePoint)
        assert res["ego"].time_point.extra_tp == "safe_tp"
        assert isinstance(res["ego"].dynamic_car_state.rear_axle_velocity_2d, ExtraSlotVec2)
        assert res["ego"].dynamic_car_state.rear_axle_velocity_2d.extra_vec == "safe_vec"

    # 4. In-place mutation of stock EgoState.__init__ after cache warm-up must invalidate tp_version_tag.
    orig_ego_init = ego_mod.EgoState.__init__
    wrapped_calls = 0

    def _wrapped_ego_init(self: Any, *args: Any, **kwargs: Any) -> None:
        nonlocal wrapped_calls
        wrapped_calls += 1
        orig_ego_init(self, *args, **kwargs)

    try:
        ego_mod.EgoState.__init__ = _wrapped_ego_init  # type: ignore[method-assign]
        res_mut = cpp._build_external_py_samples_for_test_c(vp, False)
        assert res_mut["fast_flags"]["EgoState"] is False
        assert wrapped_calls == 1
    finally:
        ego_mod.EgoState.__init__ = orig_ego_init  # type: ignore[method-assign]

    # 5. Restoring stock classes must cleanly re-enable the fast path on the next call.
    restored = cpp._build_external_py_samples_for_test_c(vp, False)
    assert all(restored["fast_flags"].values()), f"Expected restored classes fast: {restored['fast_flags']}"


def test_cpp_slot_guards_reject_pre_init_subclass_in_subprocess() -> None:
    import json
    import subprocess

    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension disabled or unavailable")

    code = """
import json
import nuplan.common.actor_state.ego_state as ego_mod
import nuplan.common.actor_state.agent as agent_mod
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

class PreInitEgo(ego_mod.EgoState):
    __slots__ = ("pre_tag",)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pre_tag = "before_cache_init"

class PreInitAgent(agent_mod.Agent):
    __slots__ = ("pre_agent",)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pre_agent = 99

ego_mod.EgoState = PreInitEgo
agent_mod.Agent = PreInitAgent

from nuplan._fast.geometry_cpp import get_fast_sim_cpp
cpp = get_fast_sim_cpp()
res = cpp._build_external_py_samples_for_test_c(get_pacifica_parameters(), False)
print(json.dumps({
    "ego_fast": res["fast_flags"]["EgoState"],
    "agent_fast": res["fast_flags"]["Agent"],
    "se2_fast": res["fast_flags"]["StateSE2"],
    "ego_tag": getattr(res["ego"], "pre_tag", None),
    "agent_tag": getattr(res["tracked_objects"].tracked_objects[0], "pre_agent", None),
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["ego_fast"] is False
    assert out["agent_fast"] is False
    assert out["se2_fast"] is True
    assert out["ego_tag"] == "before_cache_init"
    assert out["agent_tag"] == 99


# ---------------------------------------------------------------------------
# 11. Zero-pandas Arrow builders & WeightedAverageMetricAggregator parity
# ---------------------------------------------------------------------------
def test_arrow_nopandas_builders_and_weighted_aggregator_exact_parity(tmp_path: pathlib.Path) -> None:
    import json

    # 1. Verify in an isolated subprocess that building Arrow tables + writing Parquet +
    #    running WeightedAverageMetricAggregator.aggregate_from_arrow_tables NEVER imports pandas.
    out_arrow = tmp_path / "agg_arrow.parquet"
    code = f"""
import json, sys, pathlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from nuplan._fast.arrow_nopandas import (
    pa_any_col_from_seq,
    pa_bool_from_seq,
    pa_const_str,
    pa_f64_from_numpy,
    pa_i64_from_numpy,
    pa_list_from_packed,
    pa_masked_str,
    pa_str_from_seq,
)
from nuplan._fast.metrics import _get_pandas_pyarrow_str_type
from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator

str_t = _get_pandas_pyarrow_str_type(pa)
tbl_m1 = pa.Table.from_arrays(
    [
        pa_const_str(pa, str_t, "drivable_area_compliance", 3),
        pa_str_from_seq(pa, ["s1", "s2", "s3"], str_t),
        pa_str_from_seq(pa, ["type_a", "type_a", "type_b"], str_t),
        pa_str_from_seq(pa, ["log1", "log1", "log2"], str_t),
        pa_str_from_seq(pa, ["P1", "P1", "P2"], str_t),
        pa_f64_from_numpy(pa, [1.0, 0.0, 1.0]),
    ],
    names=["metric_statistics_name", "scenario_name", "scenario_type", "log_name", "planner_name", "metric_score"],
)
tbl_m2 = pa.Table.from_arrays(
    [
        pa_const_str(pa, str_t, "ego_is_comfortable", 3),
        pa_str_from_seq(pa, ["s1", "s2", "s3"], str_t),
        pa_str_from_seq(pa, ["type_a", "type_a", "type_b"], str_t),
        pa_str_from_seq(pa, ["log1", "log1", "log2"], str_t),
        pa_str_from_seq(pa, ["P1", "P1", "P2"], str_t),
        pa_f64_from_numpy(pa, [0.5, np.nan, 0.75]),
    ],
    names=["metric_statistics_name", "scenario_name", "scenario_type", "log_name", "planner_name", "metric_score"],
)
# Exercise all other builders (bool, int64, masked_str, list_from_packed, any_col)
_extra = pa.Table.from_arrays(
    [
        pa_i64_from_numpy(pa, [1, 2, 3]),
        pa_bool_from_seq(pa, [True, False, True]),
        pa_masked_str(pa, str_t, "MAX", np.array([True, False, True])),
        pa_list_from_packed(pa, (np.array([0, 2, 2, 3], dtype=np.int32), np.array([10, 20, 30], dtype=np.int64), np.array([False, True, False]))),
        pa_any_col_from_seq(pa, [None, "err", None], str_t),
    ],
    names=["i", "b", "m", "l", "a"],
)
pq.write_table(_extra, "{tmp_path / 'extra.parquet'}")

agg = WeightedAverageMetricAggregator(
    name="test_agg",
    metric_weights={{"ego_is_comfortable": 2.0, "default": 1.0}},
    file_name="{out_arrow.name}",
    aggregator_save_path=pathlib.Path("{tmp_path}"),
    multiple_metrics=["drivable_area_compliance"],
)
agg.aggregate_from_arrow_tables({{"drivable_area_compliance": tbl_m1, "ego_is_comfortable": tbl_m2}})
print(json.dumps({{
    "pandas_imported": "pandas" in sys.modules,
    "final_score": agg.final_metric_score,
}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["pandas_imported"] is False, "Arrow no-pandas path unexpectedly imported pandas!"

    # 2. Compare the Arrow-written aggregator parquet bit-for-bit against stock pandas __call__
    import pandas as pd
    import pyarrow as pa

    from nuplan._fast.arrow_nopandas import pa_const_str, pa_f64_from_numpy, pa_str_from_seq
    from nuplan._fast.metrics import _get_pandas_pyarrow_str_type
    from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

    str_t = _get_pandas_pyarrow_str_type(pa)
    tbl_m1 = pa.Table.from_arrays(
        [
            pa_const_str(pa, str_t, "drivable_area_compliance", 3),
            pa_str_from_seq(pa, ["s1", "s2", "s3"], str_t),
            pa_str_from_seq(pa, ["type_a", "type_a", "type_b"], str_t),
            pa_str_from_seq(pa, ["log1", "log1", "log2"], str_t),
            pa_str_from_seq(pa, ["P1", "P1", "P2"], str_t),
            pa_f64_from_numpy(pa, [1.0, 0.0, 1.0]),
        ],
        names=["metric_statistics_name", "scenario_name", "scenario_type", "log_name", "planner_name", "metric_score"],
    )
    tbl_m2 = pa.Table.from_arrays(
        [
            pa_const_str(pa, str_t, "ego_is_comfortable", 3),
            pa_str_from_seq(pa, ["s1", "s2", "s3"], str_t),
            pa_str_from_seq(pa, ["type_a", "type_a", "type_b"], str_t),
            pa_str_from_seq(pa, ["log1", "log1", "log2"], str_t),
            pa_str_from_seq(pa, ["P1", "P1", "P2"], str_t),
            pa_f64_from_numpy(pa, [0.5, np.nan, 0.75]),
        ],
        names=["metric_statistics_name", "scenario_name", "scenario_type", "log_name", "planner_name", "metric_score"],
    )
    agg_pd = WeightedAverageMetricAggregator(
        name="test_agg",
        metric_weights={"ego_is_comfortable": 2.0, "default": 1.0},
        file_name="agg_pandas.parquet",
        aggregator_save_path=tmp_path,
        multiple_metrics=["drivable_area_compliance"],
    )
    agg_pd(
        {
            "drivable_area_compliance": MetricStatisticsDataFrame("drivable_area_compliance", tbl_m1.to_pandas()),
            "ego_is_comfortable": MetricStatisticsDataFrame("ego_is_comfortable", tbl_m2.to_pandas()),
        }
    )

    df_arrow = pd.read_parquet(out_arrow)
    df_pandas = pd.read_parquet(tmp_path / "agg_pandas.parquet")
    assert list(df_arrow.columns) == list(df_pandas.columns)
    assert dict(df_arrow.dtypes) == dict(df_pandas.dtypes)
    assert df_arrow.equals(df_pandas)


def test_gpu_spawn_worker_bounds_openblas_threads_from_import() -> None:
    """Spawned GPU worker bounds OpenBLAS threads from exec() byte 0 even if sitecustomize imports numpy."""
    import concurrent.futures
    import multiprocessing
    import os

    from nuplan._fast.external_eval import _init_gpu_spawn_worker
    from nuplan._fast.hardware import BLAS_SINGLE_THREAD_ENV, temporary_blas_threads_env

    assert _init_gpu_spawn_worker.__module__ == "nuplan._fast.hardware"

    orig_env = {k: os.environ.get(k) for k in BLAS_SINGLE_THREAD_ENV}
    try:
        for k in BLAS_SINGLE_THREAD_ENV:
            os.environ.pop(k, None)
        expr = (
            '(__import__("os").environ.get("OPENBLAS_NUM_THREADS"), '
            '(__import__("numpy").ones((128, 128)) @ __import__("numpy").ones((128, 128))).shape, '
            '(int([l.split()[1] for l in open("/proc/self/status") if l.startswith("Threads:")][0]) '
            'if __import__("os").path.exists("/proc/self/status") else None))'
        )
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=1,
            mp_context=ctx,
            initializer=_init_gpu_spawn_worker,
            initargs=(True, "", 2),
        ) as ex:
            with temporary_blas_threads_env(2):
                fut = ex.submit(eval, expr)
            ob_env, shape, n_os_threads = fut.result()
        assert "OPENBLAS_NUM_THREADS" not in os.environ
        assert ob_env == "2"
        assert shape == (128, 128)
        # Without pre-exec BLAS env + stdlib-only initializer, OpenBLAS spawns up to logical_cpus (64-192) threads!
        if n_os_threads is not None:
            assert n_os_threads <= 16, f"Expected bounded OpenBLAS OS threads, got {n_os_threads}"
    finally:
        for k, v in orig_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_cpp_slot_guards_catch_wraps_base_mro_setattr_and_reentrant_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GuardedPyType catches @functools.wraps cold-start, base-class __init__, __setattr__, and re-entrancy."""
    import json

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension disabled or unavailable")

    # 1. Cold-start @functools.wraps on EgoState.__init__ in fresh subprocess must NOT bypass guard.
    code = """
import functools, json
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters

orig_init = EgoState.__init__
calls = []

@functools.wraps(orig_init)
def wrapped_init(self, *args, **kwargs):
    calls.append(1)
    orig_init(self, *args, **kwargs)
    self._wrapped_marker = "caught"

EgoState.__init__ = wrapped_init

from nuplan._fast.geometry_cpp import get_fast_sim_cpp
res = get_fast_sim_cpp()._build_external_py_samples_for_test_c(get_pacifica_parameters(), False)
print(json.dumps({
    "fast": res["fast_flags"]["EgoState"],
    "calls": len(calls),
    "marker": getattr(res["ego"], "_wrapped_marker", None),
}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["fast"] is False
    assert out["calls"] == 1
    assert out["marker"] == "caught"

    # 2. In-place monkeypatch of MRO base class SceneObject.__init__ and OrientedBox.__init__
    import nuplan.common.actor_state.oriented_box as ob_mod
    import nuplan.common.actor_state.scene_object as so_mod

    vp = get_pacifica_parameters()
    # Warm up stock cache first
    warm = cpp._build_external_py_samples_for_test_c(vp, False)
    assert warm["fast_flags"]["Agent"] is True
    assert warm["fast_flags"]["StaticObject"] is True
    assert warm["fast_flags"]["CarFootprint"] is True

    orig_so_init = so_mod.SceneObject.__init__
    so_calls: list[int] = []

    def _patched_so_init(self: Any, *args: Any, **kwargs: Any) -> None:
        so_calls.append(1)
        orig_so_init(self, *args, **kwargs)
        self._so_patched = True

    orig_ob_init = ob_mod.OrientedBox.__init__
    ob_calls: list[int] = []

    def _patched_ob_init(self: Any, *args: Any, **kwargs: Any) -> None:
        ob_calls.append(1)
        orig_ob_init(self, *args, **kwargs)
        self._ob_patched = True

    orig_meta_setattr = so_mod.SceneObjectMetadata.__setattr__
    meta_calls: list[int] = []

    def _patched_meta_setattr(self: Any, name: str, value: Any) -> None:
        meta_calls.append(1)
        orig_meta_setattr(self, name, value)

    try:
        so_mod.SceneObject.__init__ = _patched_so_init  # type: ignore[method-assign]
        ob_mod.OrientedBox.__init__ = _patched_ob_init  # type: ignore[method-assign]
        so_mod.SceneObjectMetadata.__setattr__ = _patched_meta_setattr  # type: ignore[method-assign]

        res = cpp._build_external_py_samples_for_test_c(vp, False)
        assert res["fast_flags"]["Agent"] is False
        assert res["fast_flags"]["StaticObject"] is False
        assert res["fast_flags"]["CarFootprint"] is False
        assert res["fast_flags"]["OrientedBox"] is False
        assert res["fast_flags"]["SceneObjectMetadata"] is False
        assert len(so_calls) == 2
        assert len(ob_calls) >= 3
        ag0, st0 = res["tracked_objects"].tracked_objects
        assert getattr(ag0, "_so_patched", False) is True
        assert getattr(st0, "_so_patched", False) is True
        assert getattr(res["ego"].car_footprint, "_ob_patched", False) is True
        # Frozen dataclass __init__ uses object.__setattr__; mutating triggers patched __setattr__
        with pytest.raises(Exception):
            ag0.metadata.token = "mutated"  # type: ignore[misc]
        assert len(meta_calls) == 1
    finally:
        so_mod.SceneObject.__init__ = orig_so_init  # type: ignore[method-assign]
        ob_mod.OrientedBox.__init__ = orig_ob_init  # type: ignore[method-assign]
        so_mod.SceneObjectMetadata.__setattr__ = orig_meta_setattr  # type: ignore[method-assign]

    # Restored stock classes re-enable fast path cleanly
    restored = cpp._build_external_py_samples_for_test_c(vp, False)
    assert all(restored["fast_flags"].values())


def test_arrow_aggregator_nullable_int64_and_s3_lazy_exports(tmp_path: pathlib.Path) -> None:
    """Verify int64-with-nulls Arrow aggregation matches pandas and s3_utils lazy exports resolve real classes."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

    t_int_null = pa.table(
        {
            "metric_statistics_name": ["m1", "m1"],
            "scenario_name": ["s1", "s2"],
            "scenario_type": ["t1", "t1"],
            "log_name": ["l1", "l1"],
            "planner_name": ["p1", "p1"],
            "metric_score": pa.array([1, None], type=pa.int64()),
        }
    )
    pq_src = tmp_path / "m1.parquet"
    pq.write_table(t_int_null, str(pq_src))

    agg_pd = WeightedAverageMetricAggregator("a", {"m1": 1.0}, "pd.parquet", tmp_path, [])
    agg_pa = WeightedAverageMetricAggregator("a", {"m1": 1.0}, "pa.parquet", tmp_path, [])
    agg_pd({"m1": MetricStatisticsDataFrame.load_parquet(pq_src)})
    agg_pa.aggregate_from_arrow_tables({"m1": t_int_null})

    df_pd = pd.read_parquet(agg_pd.parquet_file)
    df_pa = pd.read_parquet(agg_pa.parquet_file)
    pd.testing.assert_frame_equal(df_pd, df_pa, check_dtype=True)

    # Verify s3_utils lazy exports do NOT eagerly import boto3 yet resolve real botocore classes on attribute access
    code = """
import json, sys
import nuplan.common.utils.s3_utils as s3u
before = ("boto3" in sys.modules) or ("botocore" in sys.modules)
ce = s3u.ClientError
bce = s3u.BotoCoreError
try:
    import botocore.errorfactory
    import botocore.exceptions
    has_botocore = True
    ce_real = (ce is botocore.errorfactory.ClientError)
    bce_real = (bce is botocore.exceptions.BotoCoreError)
except ImportError:
    has_botocore = False
    ce_real = (ce is s3u._UnavailableS3Error)
    bce_real = (bce is s3u._UnavailableS3Error)
print(json.dumps({"before": before, "has_botocore": has_botocore, "ce_real": ce_real, "bce_real": bce_real}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    import json

    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["before"] is False
    assert res["ce_real"] is True
    assert res["bce_real"] is True


def test_r2_direct_fork_cow_batches_work_stealing_and_error_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _execute_fork_cow_batches preserves deterministic order, work stealing, and clean error propagation."""
    import os
    import socket

    import nuplan._fast.external_eval as ext_mod

    if os.name != "posix" or not hasattr(os, "fork") or not hasattr(socket, "socketpair"):
        pytest.skip("POSIX os.fork/socketpair required")

    def _fake_worker(batch, shared_mcfg, math_exact, exit_on_failure, map_meta, extra_metrics):
        val = batch[0][0]
        if val < 0:
            raise RuntimeError(f"Simulation failed for synthetic batch {val}")
        return ([val * 10, os.getpid()], [], [], [])

    monkeypatch.setattr(ext_mod, "_run_native_external_worker_batch", _fake_worker)

    # 6 batches across 2 workers -> exercises dynamic work stealing + exact index ordering
    batches = [[(i, (), None, None, None, 0.05)] for i in range(6)]
    results = ext_mod._execute_fork_cow_batches(
        batches,
        {},
        False,
        True,
        {},
        None,
        pool_workers=2,
        single_thread_blas=True,
    )
    assert [r[0][0] for r in results] == [0, 10, 20, 30, 40, 50]
    assert all(r[0][1] != os.getpid() for r in results)

    # Error propagation with exit_on_failure=True preserves RuntimeError("Simulation failed ...")
    bad_batches = [[(0, (), None, None, None, 0.05)], [(-7, (), None, None, None, 0.05)]]
    with pytest.raises(RuntimeError, match="Simulation failed for synthetic batch -7"):
        ext_mod._execute_fork_cow_batches(
            bad_batches,
            {},
            False,
            True,
            {},
            None,
            pool_workers=2,
            single_thread_blas=True,
        )


def test_r3_fork_cow_preserves_parent_atexit_tmpdir_and_handles_sigkill_and_large_payload(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Forked CoW children must NEVER run parent atexit handlers / destroy TemporaryDirectory,
    and must cleanly handle >512 KiB payloads and child SIGKILL."""
    import atexit
    import os
    import signal
    import socket
    import tempfile

    import nuplan._fast.external_eval as ext_mod
    from nuplan.common.actor_state.tracked_objects import TrackedObjects

    if os.name != "posix" or not hasattr(os, "fork") or not hasattr(socket, "socketpair"):
        pytest.skip("POSIX os.fork/socketpair required")

    marker = tmp_path / "parent_atexit_marker.txt"
    marker.write_text("must_survive", encoding="utf-8")
    atexit_called_in_child = tmp_path / "child_ran_atexit.flag"

    def _parent_hook() -> None:
        if os.getpid() != parent_pid:
            atexit_called_in_child.write_text("BUG", encoding="utf-8")
        if marker.exists():
            marker.unlink()

    parent_pid = os.getpid()
    atexit.register(_parent_hook)
    td = tempfile.TemporaryDirectory(dir=str(tmp_path))
    td_path = pathlib.Path(td.name)
    (td_path / "keep.txt").write_text("alive", encoding="utf-8")
    try:
        big_payload = b"Z" * (600 * 1024)
        monkeypatch.setattr(
            ext_mod,
            "_run_native_external_worker_batch",
            lambda batch, *a: ([(batch[0][0], big_payload)], [], [], []),
        )
        batches = [[(i, (), None, None, None, 0.05)] for i in range(4)]
        out = ext_mod._execute_fork_cow_batches(batches, {}, False, False, {}, None, pool_workers=4, single_thread_blas=True)
        assert len(out) == 4 and all(len(r[0][0][1]) == len(big_payload) for r in out)
        assert marker.exists(), "Forked child illegally executed parent atexit handler!"
        assert not atexit_called_in_child.exists()
        assert td_path.exists() and (td_path / "keep.txt").exists(), "Forked child destroyed parent TemporaryDirectory!"

        # Child SIGKILL must raise cleanly without hanging
        def _sigkill_worker(batch, *a):
            if batch[0][0] == 1:
                os.kill(os.getpid(), signal.SIGKILL)
            return ([batch[0][0]], [], [], [])

        monkeypatch.setattr(ext_mod, "_run_native_external_worker_batch", _sigkill_worker)
        with pytest.raises(RuntimeError, match="exited unexpectedly|killed by signal"):
            ext_mod._execute_fork_cow_batches(batches, {}, False, False, {}, None, pool_workers=2, single_thread_blas=True)
    finally:
        atexit.unregister(_parent_hook)
        td.cleanup()

    # _NativeDetectionsTracks setter must detach _group so mutated detections aren't bypassed
    sentinel_grp = object()
    ndt = ext_mod._NativeDetectionsTracks(sentinel_grp, 0, False, 0)
    assert ndt._group is sentinel_grp
    empty_to = TrackedObjects([])
    ndt.tracked_objects = empty_to
    assert ndt._group is None
    assert ndt.tracked_objects is empty_to
