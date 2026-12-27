"""C++20 Native External-Planner Closed-Loop Evaluation Engine.

Accelerates ANY custom Python ``AbstractPlanner`` (PaSFlow, VNextPlanner, MLPlanner,
SimplePlanner, user neural networks, etc.) running under stock ``NuPlanScenario`` +
``TwoStageController`` (``LQRTracker`` + ``KinematicBicycleModel``) +
``TracksObservation`` / ``IDMAgents`` + ``MetricsEngine`` by executing:
  - City-grouped / DB-grouped pread SQLite loading (each ``.db`` opened once)
  - Immutable read-only ``NativeCityMap`` (preloaded pre-fork via OS CoW on Linux)
  - Lazy, per-frame cached C-API ``EgoState`` / ``DetectionsTracks`` / ``TrafficLightStatusData``
  - GIL-free C++20 ``LQRTracker``, ``KinematicBicycleModel``, and ``IDMAgents`` (R mode)
  - GIL-free C++20 computation of all 18 stock metrics (+ hybrid Python execution for any
    independent user custom metrics)
  - Zero-copy columnar PyArrow handoff to ``MetricFileCallback`` / ``MetricAggregatorCallback``

Works transparently across ``Sequential``, ``SingleMachineParallelExecutor`` (process & thread
pools), and ``RayDistributed`` (including custom subclasses such as ``RayDistributedWithTempDir``).
"""

from __future__ import annotations

import concurrent.futures
import gc
import logging
import multiprocessing
import os
import pathlib
import pickle
import selectors
import socket
import struct
import subprocess
import sys
import time
import traceback
from collections import defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.hardware import init_gpu_spawn_worker, init_worker_process, temporary_blas_threads_env
from nuplan._fast.metric_handoff import (
    is_metric_file_handoff_active,
    submit_metric_file_records,
    submit_metric_file_tables,
)
from nuplan._fast.native_eval import (
    _TRACKED_OBJ_TYPE_TO_CODE,
    _build_all_metric_tables,
    _extract_metric_callback,
    _has_callable_instance_override,
    _is_ray_worker,
    _resolve_local_gpkg_path,
    _validate_and_split_metrics_config,
)
from nuplan._fast.native_map_api import get_native_backed_map_api
from nuplan._fast.trajectory import _sync_traj_mode
from nuplan.common.actor_state.state_representation import TimePoint
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.common.utils.io_utils import save_object_as_pickle
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.metrics.metric_engine import JSON_FILE_EXTENSION, construct_dataframe
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.tracker.tracker_utils import INITIAL_CURVATURE_PENALTY
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.idm_agents import IDMAgents
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.runner.runner_report import RunnerReport
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_pool import Task
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy DetectionsTracks & HistoryBuffer (100% API-compatible subclasses)
# ---------------------------------------------------------------------------
class _NativeDetectionsTracks(DetectionsTracks):
    """Drop-in ``DetectionsTracks`` that materializes ``TrackedObjects`` from C++ on first access."""

    __slots__ = ("_group", "_idx", "_is_past", "_frame_idx", "_materialized")

    def __init__(self, group: Any, idx: int, is_past: bool, frame_idx: int) -> None:
        self._group = group
        self._idx = idx
        self._is_past = is_past
        self._frame_idx = frame_idx
        self._materialized: Optional[TrackedObjects] = None

    @property
    def tracked_objects(self) -> TrackedObjects:
        tos = self._materialized
        if tos is None:
            tos = self._group.materialize_tracked_objects(self._idx, self._is_past, self._frame_idx)
            self._materialized = tos
        return tos

    @tracked_objects.setter
    def tracked_objects(self, value: TrackedObjects) -> None:
        self._materialized = value
        # Detach native C++ frame reference so C++ feature builders never read stale unmutated objects.
        self._group = None

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DetectionsTracks):
            return self.tracked_objects == other.tracked_objects
        return NotImplemented

    @classmethod
    def detection_type(cls) -> str:
        """Preserve exact ``DetectionsTracks.detection_type()`` contract for external planners."""
        return DetectionsTracks.detection_type()

    def __repr__(self) -> str:
        return f"DetectionsTracks(tracked_objects={self.tracked_objects!r})"


class _NativeHistoryBuffer(SimulationHistoryBuffer):
    """Lightweight ``SimulationHistoryBuffer`` subclass backed by native C-API states."""

    def _push_native(self, ego_state: Any, observation: Any) -> None:
        self._ego_state_buffer.append(ego_state)
        self._observations_buffer.append(observation)


# ---------------------------------------------------------------------------
# Trajectory extraction -> C++20 step dispatch
# ---------------------------------------------------------------------------
_INTERP_OVERRIDE_ATTRS = ("get_state_at_time", "get_state_at_times", "get_sampled_trajectory")


def _is_standard_interpolated_trajectory(trajectory: Any) -> bool:
    """Return True if ``trajectory`` uses stock ``InterpolatedTrajectory`` piecewise-linear semantics."""
    inst_dict = getattr(trajectory, "__dict__", None)
    if inst_dict and any(k in inst_dict for k in _INTERP_OVERRIDE_ATTRS):
        return False
    t_cls = type(trajectory)
    if t_cls is InterpolatedTrajectory:
        return True
    if not isinstance(trajectory, InterpolatedTrajectory):
        return False
    return (
        t_cls.get_state_at_time is InterpolatedTrajectory.get_state_at_time
        and t_cls.get_state_at_times is InterpolatedTrajectory.get_state_at_times
    )


def _step_external_trajectory(
    group: Any,
    local_idx: int,
    trajectory: Any,
    vp: Any,
    is_final_step: bool,
    *,
    cur_time_us: Optional[int] = None,
    discretization_time: float = 0.1,
) -> Tuple[bool, str, bool, Any, Any, Any]:
    """Advance one C++20 step from an external planner's returned ``AbstractTrajectory``."""
    if is_final_step:
        empty_i64 = np.empty(0, dtype=np.int64)
        empty_f64 = np.empty(0, dtype=np.float64)
        return group.step_arrays(local_idx, empty_i64, empty_f64, empty_f64, empty_f64, vp)

    if _is_standard_interpolated_trajectory(trajectory):
        if getattr(trajectory, "_fast_ego_enabled", False):
            _sync_traj_mode(trajectory)
            t_us = trajectory._fast_times_us
            lin = trajectory._fast_linear
            h_raw = trajectory._fast_heading_raw
            h_unw = trajectory._fast_heading_unwrapped
            if not (t_us.flags.c_contiguous and t_us.dtype == np.int64):
                t_us = np.ascontiguousarray(t_us, dtype=np.int64)
            if not (lin.flags.c_contiguous and lin.dtype == np.float64):
                lin = np.ascontiguousarray(lin, dtype=np.float64)
            if not (h_raw.flags.c_contiguous and h_raw.dtype == np.float64):
                h_raw = np.ascontiguousarray(h_raw, dtype=np.float64)
            if not (h_unw.flags.c_contiguous and h_unw.dtype == np.float64):
                h_unw = np.ascontiguousarray(h_unw, dtype=np.float64)
            return group.step_linear(local_idx, t_us, lin, h_raw, h_unw, vp)
        sampled = trajectory.get_sampled_trajectory()
    else:
        # Custom non-linear AbstractTrajectory: resample at LQRTracker's exact discretization grid
        # (and current simulation timestamp if off-grid) so non-linear get_state_at_time/get_state_at_times
        # trajectories match LQRTracker with zero interpolation bias.
        dt_us = int(discretization_time * 1e6)
        start_us = int(trajectory.start_time.time_us)
        end_us = int(trajectory.end_time.time_us)
        if dt_us > 0 and end_us > start_us:
            grid_us = np.arange(start_us, end_us, dt_us, dtype=np.int64)
            if len(grid_us) > 0 and int(grid_us[-1]) + dt_us <= end_us:
                grid_us = np.append(grid_us, int(grid_us[-1]) + dt_us)
            if (
                cur_time_us is not None
                and start_us <= cur_time_us <= end_us
                and (len(grid_us) == 0 or not bool(np.any(grid_us == cur_time_us)))
            ):
                grid_us = np.sort(np.append(grid_us, np.int64(cur_time_us)))
            if len(grid_us) >= 2:
                cand = trajectory.get_state_at_times([TimePoint(int(t)) for t in grid_us])
                if len(cand) >= 2 and all(
                    int(cand[i].time_point.time_us) > int(cand[i - 1].time_point.time_us)
                    for i in range(1, len(cand))
                ):
                    sampled = cand
                else:
                    sampled = trajectory.get_sampled_trajectory()
            else:
                sampled = trajectory.get_sampled_trajectory()
        else:
            sampled = trajectory.get_sampled_trajectory()

    k = len(sampled)
    t_us = np.empty(k, dtype=np.int64)
    rx = np.empty(k, dtype=np.float64)
    ry = np.empty(k, dtype=np.float64)
    rh = np.empty(k, dtype=np.float64)
    for i, st in enumerate(sampled):
        t_us[i] = int(st.time_point.time_us)
        ra = st.rear_axle
        rx[i] = float(ra.x)
        ry[i] = float(ra.y)
        rh[i] = float(ra.heading)
    return group.step_arrays(local_idx, t_us, rx, ry, rh, vp)


# ---------------------------------------------------------------------------
# Columnar NumPy metric dict concatenation across worker batches
# ---------------------------------------------------------------------------
def _concat_packed_list_cols(
    items: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Concatenate packed ``(int32 offsets, flat_vals, optional null_mask)`` list columns."""
    if len(items) == 1:
        return items[0]
    total_rows = sum(len(off) - 1 for off, _, _ in items)
    merged_off = np.empty(total_rows + 1, dtype=np.int32)
    merged_off[0] = 0
    row_cursor = 0
    val_cursor = 0
    val_parts: List[np.ndarray] = []
    any_mask = any(mask is not None for _, _, mask in items)
    mask_parts: List[np.ndarray] = []

    for off, vals, mask in items:
        n_rows = len(off) - 1
        merged_off[row_cursor + 1 : row_cursor + 1 + n_rows] = off[1:] + val_cursor
        row_cursor += n_rows
        val_cursor += len(vals)
        val_parts.append(vals)
        if any_mask:
            if mask is not None:
                mask_parts.append(mask)
            else:
                mask_parts.append(np.zeros(n_rows, dtype=np.uint8))

    merged_vals = np.concatenate(val_parts) if val_parts else np.empty(0, dtype=np.float64)
    merged_mask = np.concatenate(mask_parts) if any_mask else None
    return merged_off, merged_vals, merged_mask


def _merge_raw_metric_dicts(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge per-DB-group raw C++ metric dicts into one unified dict for ``_build_all_metric_tables``."""
    if len(dicts) == 1:
        return dicts[0]

    merged: Dict[str, Any] = {}
    first = dicts[0]
    for key, val in first.items():
        if isinstance(val, tuple) and len(val) == 3:
            merged[key] = _concat_packed_list_cols([d[key] for d in dicts])
        elif isinstance(val, dict):
            sub_merged: Dict[str, Any] = {}
            for sk, sv in val.items():
                if isinstance(sv, tuple) and len(sv) == 3:
                    sub_merged[sk] = _concat_packed_list_cols([d[key][sk] for d in dicts])
                elif isinstance(sv, np.ndarray):
                    sub_merged[sk] = np.concatenate([d[key][sk] for d in dicts])
                else:
                    sub_merged[sk] = sv
            merged[key] = sub_merged
        elif isinstance(val, np.ndarray):
            merged[key] = np.concatenate([d[key] for d in dicts])
        else:
            merged[key] = val
    return merged


# ---------------------------------------------------------------------------
# Worker-side batch executor (runs in Sequential, Forked Process, Thread, or Ray!)
# ---------------------------------------------------------------------------
def _run_native_external_worker_batch(
    batch_items: List[Tuple[int, Tuple[Any, ...], Any, Any, Optional[Any], float]],
    mcfg: Dict[str, Any],
    math_exact: bool,
    exit_on_failure: bool,
    map_meta_by_gpkg: Dict[str, Tuple[str, str, str]],
    extra_metrics_list: Optional[Sequence[Any]],
) -> Tuple[
    List[Tuple[int, RunnerReport]],
    List[Tuple[List[int], Dict[str, Any]]],
    List[Tuple[int, List[Dict[str, Any]]]],
    List[int],
]:
    """Execute a city-grouped batch of external-planner scenarios using C++20 ``NativeExternalDbGroup``.

    Returns:
        ``(reports_with_idx, packed_metrics_chunks, extra_metric_records_with_idx, fallback_orig_indices)``
    """
    cpp = get_fast_sim_cpp()
    db_group_cls = getattr(cpp, "NativeExternalDbGroup", None) if cpp is not None else None
    if db_group_cls is None:
        return [], [], [], [it[0] for it in batch_items]

    # Group items inside this batch by log_file so every .db is opened ONCE
    by_db: Dict[str, List[int]] = defaultdict(list)
    for bi, item in enumerate(batch_items):
        by_db[item[1][0]].append(bi)

    reports_out: List[Tuple[int, RunnerReport]] = []
    packed_chunks_out: List[Tuple[List[int], Dict[str, Any]]] = []
    extra_records_out: List[Tuple[int, List[Dict[str, Any]]]] = []
    fallback_indices: List[int] = []

    has_native_metrics = bool(mcfg.get("compute_metrics", False))
    has_extra_metrics = bool(extra_metrics_list)

    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    try:
        for _log_file, bi_list in by_db.items():
            group_specs = [batch_items[bi][1] for bi in bi_list]
            group = db_group_cls(group_specs, mcfg, math_exact, 1)
            if not group.ok:
                for bi in bi_list:
                    fallback_indices.append(batch_items[bi][0])
                del group
                continue

            succeeded_local: List[int] = []
            succeeded_orig: List[int] = []

            for local_idx, bi in enumerate(bi_list):
                orig_idx, spec_tuple, planner, vp, scen_for_extra, db_interval = batch_items[bi]
                # Release planner reference from batch_items immediately after binding locally
                batch_items[bi] = None  # type: ignore[call-overload]
                lname = spec_tuple[1]
                sname = spec_tuple[2]
                stype = spec_tuple[3]
                gpkg_path = spec_tuple[4]
                pname = spec_tuple[5]
                hist_buf_size = int(spec_tuple[15])

                t_start = time.perf_counter()
                try:
                    init_res = group.init_scenario(local_idx, vp)
                except Exception:
                    group.release_scenario(local_idx)
                    fallback_indices.append(orig_idx)
                    del planner
                    continue

                init_ok, _init_err, route_rbs, mission_goal, n_sim, past_egos, n_past, ego0, tl0, iter0 = init_res
                if not init_ok:
                    group.release_scenario(local_idx)
                    fallback_indices.append(orig_idx)
                    del planner
                    continue

                try:
                    map_root, map_version, map_name = map_meta_by_gpkg[gpkg_path]
                    map_api: Any = None
                    if (
                        hasattr(cpp, "native_map_proximal_fids_c")
                        and os.environ.get("NUPLAN_FAST_CPP", "1") != "0"
                        and os.environ.get("NUPLAN_FAST_NATIVE_MAP", "1") != "0"
                    ):
                        try:
                            map_api = get_native_backed_map_api(gpkg_path, map_root, map_version, map_name)
                        except RuntimeError:
                            map_api = None
                    if map_api is None:
                        map_api = get_maps_api(map_root, map_version, map_name)

                    ego_deque: deque = deque(past_egos, maxlen=hist_buf_size)
                    obs_deque: deque = deque(
                        (_NativeDetectionsTracks(group, local_idx, True, pi) for pi in range(int(n_past))),
                        maxlen=hist_buf_size,
                    )
                    obs0 = _NativeDetectionsTracks(group, local_idx, False, 0)
                    ego_deque.append(ego0)
                    obs_deque.append(obs0)
                    hist_buf = _NativeHistoryBuffer(
                        ego_state_buffer=ego_deque,
                        observations_buffer=obs_deque,
                        sample_interval=db_interval,
                    )

                    planner.initialize(
                        PlannerInitialization(
                            route_roadblock_ids=route_rbs,
                            mission_goal=mission_goal,
                            map_api=map_api,
                        )
                    )

                    py_samples: Optional[List[SimulationHistorySample]] = [] if has_extra_metrics else None
                    cur_iter = iter0
                    cur_tl = tl0
                    cur_ego = ego0
                    cur_obs = obs0
                    step = 0
                    n_sim_i = int(n_sim)
                    disc_dt = float(spec_tuple[13][6])

                    while step < n_sim_i:
                        planner_input = PlannerInput(
                            iteration=cur_iter,
                            history=hist_buf,
                            traffic_light_data=cur_tl,
                        )
                        trajectory = planner.compute_trajectory(planner_input)
                        if py_samples is not None:
                            py_samples.append(
                                SimulationHistorySample(cur_iter, cur_ego, trajectory, cur_obs, cur_tl)
                            )
                        is_final = (step + 1) >= n_sim_i
                        ok_s, err_s, done, next_ego, next_tl, next_iter = _step_external_trajectory(
                            group,
                            local_idx,
                            trajectory,
                            vp,
                            is_final,
                            cur_time_us=int(cur_iter.time_point.time_us),
                            discretization_time=disc_dt,
                        )
                        if not ok_s:
                            raise RuntimeError(err_s)
                        step += 1
                        if done:
                            break
                        next_obs = _NativeDetectionsTracks(group, local_idx, False, step)
                        hist_buf._push_native(next_ego, next_obs)
                        cur_ego = next_ego
                        cur_obs = next_obs
                        cur_tl = next_tl
                        cur_iter = next_iter

                    t_end = time.perf_counter()

                    # Run any independent extra custom Python metrics BEFORE finish_scenario frees DB/slot buffers
                    if has_extra_metrics and extra_metrics_list is not None and py_samples is not None:
                        sim_hist = SimulationHistory(map_api, mission_goal)
                        sim_hist.data = py_samples
                        scen_recs: List[Dict[str, Any]] = []
                        for em in extra_metrics_list:
                            mstats = em.compute(sim_hist, scenario=scen_for_extra)
                            for ms in mstats:
                                scen_recs.append(
                                    construct_dataframe(
                                        log_name=lname,
                                        scenario_name=sname,
                                        scenario_type=stype,
                                        planner_name=pname,
                                        metric_statistics=ms,
                                    )
                                )
                        if scen_recs:
                            extra_records_out.append((orig_idx, scen_recs))

                    met_ok, met_err = group.finish_scenario(local_idx, compute_metrics=has_native_metrics)
                    if not met_ok:
                        raise RuntimeError(met_err)

                    planner_report = planner.generate_planner_report()
                    reports_out.append(
                        (
                            orig_idx,
                            RunnerReport(
                                succeeded=True,
                                error_message=None,
                                start_time=t_start,
                                end_time=t_end,
                                planner_report=planner_report,
                                scenario_name=sname,
                                planner_name=pname,
                                log_name=lname,
                            ),
                        )
                    )
                    succeeded_local.append(local_idx)
                    succeeded_orig.append(orig_idx)
                except Exception as exc:
                    err_tb = traceback.format_exc()
                    logger.warning("----------- Simulation failed: with the following trace:")
                    traceback.print_exc()
                    logger.warning("Simulation failed with error:\n %s", exc)
                    logger.warning("\nFailed simulation [log,token]:\n [%s, %s]\n", lname, sname)
                    logger.warning("----------- Simulation failed!")
                    group.release_scenario(local_idx)
                    if exit_on_failure:
                        raise RuntimeError("Simulation failed") from exc
                    reports_out.append(
                        (
                            orig_idx,
                            RunnerReport(
                                succeeded=False,
                                error_message=err_tb,
                                start_time=t_start,
                                end_time=time.perf_counter(),
                                planner_report=None,
                                scenario_name=sname,
                                planner_name=pname,
                                log_name=lname,
                            ),
                        )
                    )
                finally:
                    del planner

            if has_native_metrics and succeeded_local:
                packed = group.pack_metrics(succeeded_local)
                if packed is not None:
                    packed_chunks_out.append((succeeded_orig, packed))
            del group
    finally:
        if gc_was_enabled:
            gc.enable()

    return reports_out, packed_chunks_out, extra_records_out, fallback_indices


_run_native_external_worker_batch._nuplan_prechunked = True  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# City-grouped & DB-grouped LPT batch builder
# ---------------------------------------------------------------------------
def _split_oversized_groups(groups: List[List[int]], max_unit: int) -> List[List[int]]:
    """Split any single oversized DB group into chunks <= ``max_unit`` to prevent straggler tail stalls."""
    cap = max(1, int(max_unit))
    out: List[List[int]] = []
    for grp in groups:
        if len(grp) <= cap:
            out.append(grp)
        else:
            for off in range(0, len(grp), cap):
                out.append(grp[off : off + cap])
    return out


def _build_city_db_batches(
    items: List[Tuple[int, Tuple[Any, ...], Any, Any, Optional[Any], float]],
    n_target_batches: int,
    *,
    group_by_city: bool = True,
) -> List[List[Tuple[int, Tuple[Any, ...], Any, Any, Optional[Any], float]]]:
    """Pack scenarios into balanced DB-grouped chunks (LPT scheduling) with oversized-DB splitting.

    When ``group_by_city=True`` (Ray / spawn / non-preloaded), batches stay single-city so each
    worker loads at most one city map; when ``group_by_city=False`` (pre-fork CoW with all city
    maps already shared in parent RAM), chunks balance globally across all cities for zero tail idle.
    """
    n_total = len(items)
    if n_total == 0:
        return []
    n_batches = max(1, min(n_target_batches, n_total))
    if n_batches == 1:
        return [items]

    if not group_by_city:
        # Order DB units by (city, log_file) so small dynamic batches preserve city/DB locality
        # while globally balancing scenario counts across every worker/GPU.
        by_city_db: Dict[Tuple[str, str], List[int]] = defaultdict(list)
        for i, it in enumerate(items):
            by_city_db[(it[1][4], it[1][0])].append(i)
        max_unit = max(1, (n_total + n_batches - 1) // n_batches)
        units = _split_oversized_groups(
            [by_city_db[k] for k in sorted(by_city_db.keys())], max_unit
        )
        units.sort(key=len, reverse=True)
        n_bins = min(n_batches, len(units))
        bins: List[List[int]] = [[] for _ in range(n_bins)]
        sizes = [0] * n_bins
        for u in units:
            k = min(range(n_bins), key=sizes.__getitem__)
            bins[k].extend(u)
            sizes[k] += len(u)
        batches_out = [[items[i] for i in b] for b in bins if b]
        batches_out.sort(key=len, reverse=True)
        return batches_out

    # Group by city (gpkg_path) -> log_file
    city_db_groups: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, it in enumerate(items):
        gpkg = it[1][4]
        lf = it[1][0]
        city_db_groups[gpkg][lf].append(i)

    # Allocate batch slots per city proportionally to scenario count (at least 1 per city)
    cities = sorted(city_db_groups.keys(), key=lambda c: sum(len(v) for v in city_db_groups[c].values()), reverse=True)
    n_cities = len(cities)
    if n_batches < n_cities:
        # Fewer target batches than cities: pack DB units greedily across n_batches
        max_unit = max(1, (n_total + n_batches - 1) // n_batches)
        db_units: List[List[int]] = []
        for c in cities:
            db_units.extend(_split_oversized_groups(list(city_db_groups[c].values()), max_unit))
        db_units.sort(key=len, reverse=True)
        bins = [[] for _ in range(n_batches)]
        sizes = [0] * n_batches
        for u in db_units:
            k = min(range(n_batches), key=sizes.__getitem__)
            bins[k].extend(u)
            sizes[k] += len(u)
        batches_out = [[items[i] for i in b] for b in bins if b]
        batches_out.sort(key=len, reverse=True)
        return batches_out

    city_counts = {c: sum(len(v) for v in city_db_groups[c].values()) for c in cities}
    city_slots = {c: 1 for c in cities}
    remaining = n_batches - n_cities
    if remaining > 0:
        # Largest-remainder allocation proportional to scenario counts
        exact_extra = {c: remaining * city_counts[c] / n_total for c in cities}
        for c in cities:
            add = int(exact_extra[c])
            add = min(add, max(0, city_counts[c] - city_slots[c]))
            city_slots[c] += add
            remaining -= add
        if remaining > 0:
            rem_order = sorted(cities, key=lambda c: (exact_extra[c] - int(exact_extra[c]), city_counts[c]), reverse=True)
            while remaining > 0:
                progressed = False
                for c in rem_order:
                    if remaining <= 0:
                        break
                    if city_slots[c] < city_counts[c]:
                        city_slots[c] += 1
                        remaining -= 1
                        progressed = True
                if not progressed:
                    break

    # Guard against severe city-skew starvation (e.g. 4 workers across 4 cities where 1 city
    # holds 90% of scenarios): if per-city floor=1 causes >1.5x batch imbalance, fall back to
    # DB-grouped balanced packing so workers/GPUs never sit idle behind one straggler city.
    ideal_batch = max(1, (n_total + n_batches - 1) // n_batches)
    max_city_batch = max((city_counts[c] + city_slots[c] - 1) // city_slots[c] for c in cities)
    if max_city_batch > max(ideal_batch + 1, int(ideal_batch * 1.5)):
        return _build_city_db_batches(items, n_batches, group_by_city=False)

    all_batches: List[List[Tuple[int, Tuple[Any, ...], Any, Any, Optional[Any], float]]] = []
    for c in cities:
        slots = city_slots[c]
        max_unit = max(1, (city_counts[c] + slots - 1) // slots)
        # Always split oversized DB groups (> max_unit) even when len(db_groups) >= slots!
        db_groups = _split_oversized_groups(list(city_db_groups[c].values()), max_unit)
        db_groups.sort(key=len, reverse=True)
        n_bins = min(slots, len(db_groups))
        bins = [[] for _ in range(n_bins)]
        sizes = [0] * n_bins
        for grp in db_groups:
            k = min(range(n_bins), key=sizes.__getitem__)
            bins[k].extend(grp)
            sizes[k] += len(grp)
        for b in bins:
            if b:
                all_batches.append([items[i] for i in b])

    # Dispatch largest batches first (LPT) to minimize tail latency
    all_batches.sort(key=len, reverse=True)
    return all_batches


def _is_cuda_initialized_in_parent() -> bool:
    """Check if PyTorch CUDA is initialized without importing torch."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda = getattr(torch_mod, "cuda", None)
    is_init = getattr(cuda, "is_initialized", None)
    if callable(is_init):
        try:
            return bool(is_init())
        except Exception:
            return False
    return False


def _device_spec_is_cuda(dev: Any) -> bool:
    if dev is None:
        return False
    dev_type = getattr(dev, "type", None)
    if isinstance(dev_type, str):
        return dev_type.lower().startswith("cuda")
    if isinstance(dev, str):
        return dev.strip().lower().startswith("cuda")
    return False


def _device_spec_is_auto(dev: Any) -> bool:
    if dev is None:
        return True
    if isinstance(dev, str):
        cleaned = dev.strip().lower()
        return cleaned == "" or cleaned == "auto"
    return False


def _planner_may_use_auto_cuda(planner: Any) -> bool:
    """Return True if a planner has an 'auto'/None device spec that resolves to CUDA when a GPU exists."""
    ml_loader = getattr(planner, "_model_loader", None)
    if ml_loader is not None:
        if hasattr(ml_loader, "_device_spec") and _device_spec_is_auto(getattr(ml_loader, "_device_spec", None)):
            return True
    for obj in (planner, getattr(planner, "_core", None)):
        if obj is None:
            continue
        for attr in ("_device_spec", "_device", "device"):
            if hasattr(obj, attr):
                val = getattr(obj, attr, None)
                if isinstance(val, str) and val.strip().lower() == "auto":
                    return True
    return False


def _planner_uses_cuda(planner: Any, *, has_visible_gpus: bool = False) -> bool:
    """Return True if a planner instance targets a CUDA device (eagerly, lazily, or via 'auto' on GPU host)."""
    for obj in (planner, getattr(planner, "_core", None), getattr(planner, "_model_loader", None)):
        if obj is None:
            continue
        for attr in ("_device_spec", "_device", "device"):
            if _device_spec_is_cuda(getattr(obj, attr, None)):
                return True
    if has_visible_gpus and _planner_may_use_auto_cuda(planner):
        return True
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        nn_mod = getattr(torch_mod, "nn", None)
        nn_module_cls = getattr(nn_mod, "Module", None)
        if nn_module_cls is not None:
            core = getattr(planner, "_core", None)
            ml_loader = getattr(planner, "_model_loader", None)
            for container in (planner, core, ml_loader):
                if container is None:
                    continue
                for attr in ("_model", "model", "_planner", "_torch_module_wrapper"):
                    obj = getattr(container, attr, None)
                    if isinstance(obj, nn_module_cls):
                        try:
                            p0 = next(obj.parameters(), None)
                            if p0 is not None and bool(getattr(p0, "is_cuda", False)):
                                return True
                        except Exception:
                            pass
    return False


def _planners_hold_live_cuda_tensors(planners: Sequence[Any]) -> bool:
    """Return True if any planner holds live CUDA tensors in parent memory (not safe to re-map across GPUs)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    nn_mod = getattr(torch_mod, "nn", None)
    nn_module_cls = getattr(nn_mod, "Module", None)
    tensor_cls = getattr(torch_mod, "Tensor", None)
    if nn_module_cls is None and tensor_cls is None:
        return False
    seen_ids: set[int] = set()
    for planner in planners:
        pid = id(planner)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        containers = [planner]
        core = getattr(planner, "_core", None)
        if core is not None:
            containers.append(core)
        for cont in containers:
            d = getattr(cont, "__dict__", None)
            if not d:
                continue
            for val in d.values():
                if tensor_cls is not None and isinstance(val, tensor_cls) and bool(getattr(val, "is_cuda", False)):
                    return True
                if nn_module_cls is not None and isinstance(val, nn_module_cls):
                    try:
                        for param in val.parameters():
                            if bool(getattr(param, "is_cuda", False)):
                                return True
                    except Exception:
                        pass
    return False


def _probe_visible_gpus_without_cuda_init() -> List[Tuple[str, float]]:
    """Return ``[(gpu_token, free_vram_gib), ...]`` for visible GPUs without initializing CUDA in parent."""
    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    explicit_tokens: Optional[List[str]] = None
    if raw_vis is not None:
        stripped = raw_vis.strip()
        if stripped in ("", "-1", "NoDevFiles"):
            return []
        explicit_tokens = [tok.strip() for tok in stripped.split(",") if tok.strip()]
        if not explicit_tokens:
            return []

    # Fast path when torch CUDA is already initialized in parent
    if _is_cuda_initialized_in_parent():
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            try:
                cnt = int(torch_mod.cuda.device_count())
                out: List[Tuple[str, float]] = []
                for idx in range(cnt):
                    tok = explicit_tokens[idx] if (explicit_tokens and idx < len(explicit_tokens)) else str(idx)
                    try:
                        free_b, _ = torch_mod.cuda.mem_get_info(idx)
                        free_gib = float(free_b) / (1024.0**3)
                    except Exception:
                        free_gib = 8.0
                    out.append((tok, free_gib))
                return out
            except Exception:
                pass

    # Query nvidia-smi without creating any CUDA context in the parent process
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.stdout.strip():
            by_idx: Dict[str, Tuple[float, float, float]] = {}
            by_uuid: Dict[str, Tuple[float, float, float]] = {}
            all_rows: List[Tuple[str, float, float, float]] = []
            for line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 5:
                    continue
                g_idx, g_uuid = parts[0], parts[1]
                try:
                    free_gib = float(parts[2]) / 1024.0
                    total_gib = max(1.0, float(parts[3]) / 1024.0)
                    util_pct = float(parts[4])
                except ValueError:
                    continue
                by_idx[g_idx] = (free_gib, total_gib, util_pct)
                by_uuid[g_uuid] = (free_gib, total_gib, util_pct)
                all_rows.append((g_idx, free_gib, total_gib, util_pct))
            if explicit_tokens is not None:
                matched: List[Tuple[str, float]] = []
                for tok in explicit_tokens:
                    if tok in by_idx:
                        matched.append((tok, by_idx[tok][0]))
                    elif tok in by_uuid:
                        matched.append((tok, by_uuid[tok][0]))
                    else:
                        matched.append((tok, 8.0))
                return matched
            if all_rows:
                # On shared multi-GPU hosts, avoid colliding with active tenant jobs
                # (util >= 50% or <35% free VRAM) whenever quieter GPUs exist.
                quiet = [
                    (g_idx, fg)
                    for g_idx, fg, tg, util in all_rows
                    if fg >= 4.0 and util < 50.0 and (fg / tg >= 0.35 or fg >= 8.0)
                ]
                if quiet:
                    return quiet
                return [(g_idx, fg) for g_idx, fg, _, _ in all_rows]
    except Exception:
        pass

    if explicit_tokens is not None:
        return [(tok, 8.0) for tok in explicit_tokens]
    return []


def _resolve_external_gpu_workers(
    worker: SingleMachineParallelExecutor,
    num_cpus: Optional[int],
    n_specs: int,
    gpu_info: Sequence[Tuple[str, float]],
) -> Tuple[int, List[str]]:
    """Resolve conservative VRAM-aware GPU worker count and round-robin GPU assignment list."""
    if not gpu_info:
        return 1, []
    plan = getattr(worker, "_worker_plan", None)
    # Only auto-select GPUs with >= 3.5 GiB free VRAM to avoid interfering with busy GPUs;
    # if all visible GPUs are below threshold, fall back to the GPU with the most free VRAM.
    eligible = [(tok, fg) for tok, fg in gpu_info if fg >= 3.5]
    if not eligible:
        eligible = [max(gpu_info, key=lambda pair: pair[1])]

    if plan is not None and not plan.manual_max_workers:
        eff_phys = max(1, int(plan.profile.effective_physical_cpus))
        cpu_cap = max(1, int(eff_phys * 0.85))
        # Reserve >= 3.0 GiB VRAM headroom per GPU; budget ~3.0 GiB/worker (max 4 workers/GPU auto)
        per_gpu_slots = [max(1, min(4, int(max(0.0, fg - 3.0) // 3.0) or 1)) for _, fg in eligible]
        vram_cap = sum(per_gpu_slots)
        n_w = min(cpu_cap, vram_cap, 32)
    else:
        n_w = max(1, int(worker.number_of_threads))
        per_gpu_slots = [max(1, (n_w + len(eligible) - 1) // len(eligible)) for _ in eligible]

    if num_cpus is not None and num_cpus > 0:
        n_w = max(1, n_w // max(1, int(num_cpus)))
    n_w = max(1, min(n_w, n_specs))

    # Build round-robin GPU assignment balanced across eligible GPUs
    assigned: List[str] = []
    remaining = list(per_gpu_slots)
    while len(assigned) < n_w:
        progressed = False
        for i, (tok, _) in enumerate(eligible):
            if len(assigned) >= n_w:
                break
            if remaining[i] > 0:
                assigned.append(tok)
                remaining[i] -= 1
                progressed = True
        if not progressed:
            for tok, _ in eligible:
                if len(assigned) >= n_w:
                    break
                assigned.append(tok)
    return n_w, assigned


def _resolve_gpu_worker_cpu_threads(
    eff_phys_cpus: float,
    pool_workers: int,
    *,
    max_threads_per_worker: int = 8,
) -> int:
    """Adaptively size CPU/BLAS/PyTorch threads per spawned GPU worker without oversubscription.

    Avoids hard-locking 1 CPU thread per GPU worker on many-core hosts (e.g. 4 GPU workers on a
    72-core host where PyTorch CPU feature packing benefits from multi-threading), while capping
    per-worker threads so OpenMP/BLAS spin-wait barriers and cross-socket contention stay bounded.
    """
    w = max(1, int(pool_workers))
    phys = max(1, int(eff_phys_cpus))
    cap = max(1, int(max_threads_per_worker))
    return max(1, min(cap, phys // w))


# Re-export stdlib-only initializer from hardware.py so spawned children configure
# OMP/OPENBLAS/MKL threads BEFORE importing numpy or torch.
_init_gpu_spawn_worker = init_gpu_spawn_worker


def _resolve_external_fork_workers(
    worker: SingleMachineParallelExecutor,
    num_cpus: Optional[int],
    n_specs: int,
) -> int:
    """Resolve optimal conservative worker count for lightweight CoW-native forked external evaluation."""
    plan = getattr(worker, "_worker_plan", None)
    if plan is not None and not plan.manual_max_workers:
        eff_phys = max(1, int(plan.profile.effective_physical_cpus))
        # Lightweight pre-fork CoW workers use ~250-300 MiB private RSS (maps shared CoW),
        # while always preserving >= max(2 GiB, 20% available RAM) and >= 15% CPU headroom.
        # Cap auto CoW fork pool at 48 workers to avoid Linux fork/exit_mmap TLB shootdown
        # regressions above ~48 processes on many-core hosts.
        avail_gib = float(plan.profile.available_ram_gib)
        ram_headroom = max(2.0, avail_gib * 0.20)
        usable_ram_gib = max(0.30, avail_gib - ram_headroom)
        ram_cap = max(1, int(usable_ram_gib / 0.30))
        if eff_phys <= 8:
            # Stay conservative on laptops / small machines
            n_w = max(1, int(worker.number_of_threads))
        else:
            cpu_cap = max(int(worker.number_of_threads), min(48, int(eff_phys * 0.85)))
            n_w = min(cpu_cap, ram_cap)
            if n_specs < 300:
                # Keep fork startup lean on small splits (e.g. Test14 261-272 scenarios)
                n_w = min(n_w, max(16, (n_specs + 5) // 6))
    else:
        n_w = max(1, int(worker.number_of_threads))
    if num_cpus is not None and num_cpus > 0:
        n_w = max(1, n_w // max(1, int(num_cpus)))
    return max(1, min(n_w, n_specs))


def _write_standalone_external_pickles(
    save_dir: pathlib.Path,
    tables_by_metric: Dict[str, Any],
    succeeded_orig_indices: List[int],
    scenario_names: List[str],
    extra_records_by_orig: Dict[int, List[Dict[str, Any]]],
) -> None:
    """Write standalone ``*.pickle.temp`` files when ``execute_runners`` runs outside handoff context."""
    save_dir.mkdir(parents=True, exist_ok=True)
    n = len(succeeded_orig_indices)
    per_scen: List[List[Dict[str, Any]]] = [[] for _ in range(n)]
    scalar_cols = {
        "log_name",
        "scenario_name",
        "scenario_type",
        "planner_name",
        "metric_computator",
        "metric_statistics_name",
        "metric_score",
        "metric_score_unit",
        "metric_category",
    }
    for tbl in tables_by_metric.values():
        col_names = tbl.column_names
        py_cols = [tbl.column(c).to_pylist() for c in col_names]
        # Pre-index *_stat_type column indices so column order never causes silent drops.
        stat_type_idx = {
            c[: -len("_stat_type")]: idx for idx, c in enumerate(col_names) if c.endswith("_stat_type")
        }
        for i in range(n):
            rec: Dict[str, Any] = {}
            for cname, cvals in zip(col_names, py_cols):
                v = cvals[i]
                if cname in scalar_cols or cname.endswith("_stat_type"):
                    if v is not None or cname in scalar_cols:
                        rec[cname] = v
                else:
                    if cname.endswith(("_stat_unit", "_stat_value")):
                        base = cname.rsplit("_stat_", 1)[0]
                        st_idx = stat_type_idx.get(base)
                        if st_idx is None or py_cols[st_idx][i] is None:
                            continue
                    rec[cname] = [v]
            per_scen[i].append(rec)

    for i, orig_idx in enumerate(succeeded_orig_indices):
        recs = per_scen[i]
        ext = extra_records_by_orig.get(orig_idx)
        if ext:
            recs = list(recs) + ext
        if recs:
            save_object_as_pickle(save_dir / (scenario_names[orig_idx] + JSON_FILE_EXTENSION), recs)


_FORK_BATCH_STATE: Optional[Tuple[Any, ...]] = None
_EXT_HDR = struct.Struct("<Q")
_EXT_I32 = struct.Struct("<i")


def _sock_send_all(sock: socket.socket, data: bytes) -> None:
    view = memoryview(data)
    total = 0
    n = len(view)
    while total < n:
        sent = sock.send(view[total:])
        if sent <= 0:
            raise OSError("short write on fork CoW socket")
        total += sent


def _sock_recv_exact(sock: socket.socket, n: int) -> Optional[bytes]:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _execute_fork_cow_batches(
    batches: List[List[Tuple[int, Tuple[Any, ...], Any, Any, Optional[Any], float]]],
    shared_mcfg: Dict[str, Any],
    math_exact: bool,
    exit_on_failure: bool,
    map_meta_by_gpkg: Dict[str, Tuple[str, str, str]],
    extra_metrics_arg: Optional[Tuple[Any, ...]],
    pool_workers: int,
    single_thread_blas: bool,
) -> List[Tuple[Any, ...]]:
    """Direct POSIX ``os.fork()`` + ``AF_UNIX`` work-stealing CoW pool.

    Starts worker #0 on batch #0 immediately (~4 ms) while remaining workers fork in parallel,
    eliminating Python ``ProcessPoolExecutor`` startup stalls (~1.0 s on 40 workers) and C++
    static-map teardown TLB shootdowns on child exit.
    """
    n_batches = len(batches)
    if n_batches == 0:
        return []
    n_w = max(1, min(int(pool_workers), n_batches))
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass

    pending: deque[int] = deque(range(n_w, n_batches))
    sel = selectors.DefaultSelector()
    pids: Dict[int, int] = {}
    sockets_by_fd: Dict[int, socket.socket] = {}
    inflight_by_fd: Dict[int, Optional[int]] = {}
    recv_buf_by_fd: Dict[int, bytearray] = {}
    results_by_bi: Dict[int, Tuple[Any, ...]] = {}
    worker_errors: List[Tuple[str, str]] = []
    stop_dispatch = False

    try:
        for w_idx in range(n_w):
            p_sock, c_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
            pid = os.fork()
            if pid == 0:
                try:
                    sel.close()
                except Exception:
                    pass
                try:
                    p_sock.close()
                except OSError:
                    pass
                for s_other in sockets_by_fd.values():
                    try:
                        s_other.close()
                    except OSError:
                        pass
                try:
                    init_worker_process(single_thread_blas)
                    bi = w_idx
                    while bi >= 0:
                        res = _run_native_external_worker_batch(
                            batches[bi],
                            shared_mcfg,
                            math_exact,
                            exit_on_failure,
                            map_meta_by_gpkg,
                            extra_metrics_arg,
                        )
                        payload = pickle.dumps(("ok", bi, res), protocol=pickle.HIGHEST_PROTOCOL)
                        _sock_send_all(c_sock, _EXT_HDR.pack(len(payload)) + payload)
                        hdr = _sock_recv_exact(c_sock, _EXT_I32.size)
                        if hdr is None:
                            break
                        (bi,) = _EXT_I32.unpack(hdr)
                except BaseException as exc:
                    try:
                        err_payload = pickle.dumps(
                            ("err", str(exc), traceback.format_exc()),
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                        _sock_send_all(c_sock, _EXT_HDR.pack(len(err_payload)) + err_payload)
                    except Exception:
                        pass
                finally:
                    try:
                        c_sock.close()
                    except OSError:
                        pass
                    try:
                        sys.stdout.flush()
                        sys.stderr.flush()
                    except Exception:
                        pass
                    # Never call atexit._run_exitfuncs() in a forked child: parent atexit handlers
                    # (TemporaryDirectory, weakref.finalize, background clients) belong to the parent!
                    os._exit(0)

            c_sock.close()
            p_fd = p_sock.fileno()
            pids[p_fd] = pid
            sockets_by_fd[p_fd] = p_sock
            inflight_by_fd[p_fd] = w_idx
            recv_buf_by_fd[p_fd] = bytearray()
            p_sock.setblocking(False)
            sel.register(p_sock, selectors.EVENT_READ)

        while sel.get_map():
            for key, _mask in sel.select():
                p_sock = key.fileobj  # type: ignore[assignment]
                p_fd = p_sock.fileno()
                buf = recv_buf_by_fd[p_fd]
                try:
                    chunk = p_sock.recv(1 << 20)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    worker_errors.append((str(exc), f"Fork CoW socket read error: {exc}"))
                    stop_dispatch = True
                    sel.unregister(p_sock)
                    p_sock.close()
                    sockets_by_fd.pop(p_fd, None)
                    continue

                if not chunk:
                    if inflight_by_fd.get(p_fd) is not None:
                        worker_errors.append(
                            (
                                "Fork CoW worker exited unexpectedly",
                                "Fork CoW worker exited unexpectedly before returning batch result",
                            )
                        )
                        stop_dispatch = True
                    sel.unregister(p_sock)
                    p_sock.close()
                    sockets_by_fd.pop(p_fd, None)
                    continue

                buf.extend(chunk)
                while len(buf) >= _EXT_HDR.size:
                    (sz,) = _EXT_HDR.unpack_from(buf, 0)
                    if len(buf) < _EXT_HDR.size + sz:
                        break
                    frame = bytes(buf[_EXT_HDR.size : _EXT_HDR.size + sz])
                    del buf[: _EXT_HDR.size + sz]
                    msg = pickle.loads(frame)
                    if msg[0] == "ok":
                        _, done_bi, res = msg
                        results_by_bi[done_bi] = res
                        inflight_by_fd[p_fd] = None
                        if pending and not stop_dispatch:
                            nxt = pending.popleft()
                            inflight_by_fd[p_fd] = nxt
                            p_sock.setblocking(True)
                            try:
                                _sock_send_all(p_sock, _EXT_I32.pack(nxt))
                            except OSError:
                                pass
                            p_sock.setblocking(False)
                        else:
                            p_sock.setblocking(True)
                            try:
                                _sock_send_all(p_sock, _EXT_I32.pack(-1))
                            except OSError:
                                pass
                            sel.unregister(p_sock)
                            p_sock.close()
                            sockets_by_fd.pop(p_fd, None)
                            break
                    else:
                        _, err_msg, err_tb = msg
                        worker_errors.append((str(err_msg), str(err_tb)))
                        inflight_by_fd[p_fd] = None
                        stop_dispatch = True
                        sel.unregister(p_sock)
                        p_sock.close()
                        sockets_by_fd.pop(p_fd, None)
                        break
    finally:
        sel.close()
        for p_sock in list(sockets_by_fd.values()):
            try:
                p_sock.setblocking(True)
                _sock_send_all(p_sock, _EXT_I32.pack(-1))
            except OSError:
                pass
            try:
                p_sock.close()
            except OSError:
                pass
        for pid in pids.values():
            try:
                _, wstatus = os.waitpid(pid, 0)
                if wstatus != 0 and not worker_errors:
                    if os.WIFSIGNALED(wstatus):
                        worker_errors.append(
                            (
                                f"Fork CoW worker pid={pid} killed by signal {os.WTERMSIG(wstatus)}",
                                f"Fork CoW worker pid={pid} killed by signal {os.WTERMSIG(wstatus)}",
                            )
                        )
                    elif os.WIFEXITED(wstatus):
                        worker_errors.append(
                            (
                                f"Fork CoW worker pid={pid} exited with status {os.WEXITSTATUS(wstatus)}",
                                f"Fork CoW worker pid={pid} exited with status {os.WEXITSTATUS(wstatus)}",
                            )
                        )
            except ChildProcessError:
                pass

    if worker_errors:
        err_msg, err_tb = worker_errors[0]
        if exit_on_failure and "Simulation failed" in err_msg:
            raise RuntimeError(err_msg)
        raise RuntimeError(f"Fork CoW native external worker failed:\n{err_tb}")

    return [results_by_bi[bi] for bi in range(n_batches)]


def _run_native_external_fork_batch_by_index(batch_idx: int) -> Tuple[Any, ...]:
    """Run one pre-fork CoW batch by integer index without pickling planners or PyTorch tensors."""
    state = _FORK_BATCH_STATE
    if state is None:
        raise RuntimeError("Missing pre-fork native external batch state")
    batches, shared_mcfg, math_exact, exit_on_failure, map_meta_by_gpkg, extra_metrics_arg = state
    return _run_native_external_worker_batch(
        batches[batch_idx],
        shared_mcfg,
        math_exact,
        exit_on_failure,
        map_meta_by_gpkg,
        extra_metrics_arg,
    )


# ---------------------------------------------------------------------------
# Main entrypoint called from Simulation._try_fast_execute_runners
# ---------------------------------------------------------------------------
def try_fast_execute_external_planner_runners(
    runners: Sequence[Any],
    *,
    worker: Any,
    num_gpus: Optional[Any] = None,
    num_cpus: Optional[int] = None,
    exit_on_failure: bool = False,
    verbose: bool = False,
) -> Optional[List[RunnerReport]]:
    """Execute ANY custom ``AbstractPlanner`` batch via C++20 ``NativeExternalDbGroup``.

    Returns ``None`` on any unsupported simulation/controller/observation/callback/metric or
    when ``NUPLAN_FAST=0`` / ``NUPLAN_FAST_CPP=0`` / ``NUPLAN_FAST_NATIVE_EVAL=0`` /
    ``NUPLAN_FAST_NATIVE_EXTERNAL=0`` so ``execute_runners`` falls back transparently.
    """
    if (
        not is_fast_enabled()
        or os.environ.get("NUPLAN_FAST_CPP", "1") == "0"
        or os.environ.get("NUPLAN_FAST_NATIVE_EVAL", "1") == "0"
        or os.environ.get("NUPLAN_FAST_NATIVE_EXTERNAL", "1") == "0"
    ):
        return None
    if not runners:
        return None

    cpp = get_fast_sim_cpp()
    if cpp is None or getattr(cpp, "NativeExternalDbGroup", None) is None:
        return None

    wtype = type(worker)
    is_seq = wtype is Sequential
    is_par = wtype is SingleMachineParallelExecutor
    is_ray = _is_ray_worker(worker)
    if not (is_seq or is_par or is_ray):
        return None

    from nuplan.planning.simulation.simulation import Simulation

    n_specs = len(runners)
    items: List[Tuple[int, Tuple[Any, ...], Any, Any, Optional[Any], float]] = []
    log_names: List[str] = []
    scenario_names: List[str] = []
    scenario_types: List[str] = []
    planner_names: List[str] = []
    map_meta_by_gpkg: Dict[str, Tuple[str, str, str]] = {}

    shared_mcfg: Optional[Dict[str, Any]] = None
    shared_save_dir: Optional[pathlib.Path] = None
    shared_metrics_by_cls: Optional[Dict[type, Any]] = None
    shared_extra_metrics: Optional[List[Any]] = None
    shared_msig: Optional[Tuple[Any, ...]] = None

    valid_log_files: set[str] = set()
    gpkg_cache: Dict[Tuple[str, str, str], Optional[str]] = {}
    realpath_cache: Dict[str, str] = {}
    mc_cache: Dict[Tuple[int, str], Tuple[Any, ...]] = {}
    vp_cache: Dict[int, Tuple[float, ...]] = {}

    for orig_idx, runner in enumerate(runners):
        if type(runner) is not SimulationRunner or _has_callable_instance_override(runner):
            return None
        sim = runner.simulation
        planner = runner.planner
        if type(sim) is not Simulation or _has_callable_instance_override(sim):
            return None
        if not sim._is_simulation_running or len(sim._history.data) != 0 or sim._history_buffer is not None:
            return None
        setup = sim.setup
        if type(setup) is not SimulationSetup or _has_callable_instance_override(setup):
            return None
        try:
            obs_req = planner.observation_type()
        except Exception:
            return None
        if obs_req is not DetectionsTracks:
            return None

        scenario = setup.scenario
        if type(scenario) is not NuPlanScenario or _has_callable_instance_override(scenario):
            return None
        log_file = getattr(scenario, "_log_file", None)
        if not isinstance(log_file, str):
            return None
        if log_file not in valid_log_files:
            if is_s3_path(log_file) or not os.path.isfile(log_file):
                return None
            valid_log_files.add(log_file)
        gpkg_key = (scenario._map_root, scenario._map_version, scenario._map_name)
        gpkg_path = gpkg_cache.get(gpkg_key)
        if gpkg_path is None:
            if gpkg_key in gpkg_cache:
                return None
            gpkg_path = _resolve_local_gpkg_path(*gpkg_key)
            gpkg_cache[gpkg_key] = gpkg_path
            if gpkg_path is None:
                return None

        time_ctrl = setup.time_controller
        if type(time_ctrl) is not StepSimulationTimeController or _has_callable_instance_override(time_ctrl):
            return None
        if time_ctrl.current_iteration_index != 0:
            return None

        ego_ctrl = setup.ego_controller
        if type(ego_ctrl) is not TwoStageController or _has_callable_instance_override(ego_ctrl):
            return None
        tracker = ego_ctrl._tracker
        motion_model = ego_ctrl._motion_model
        if type(tracker) is not LQRTracker or _has_callable_instance_override(tracker):
            return None
        if type(motion_model) is not KinematicBicycleModel or _has_callable_instance_override(motion_model):
            return None

        vp = scenario.ego_vehicle_parameters
        if motion_model._vehicle != vp or float(tracker._wheel_base) != float(vp.wheel_base):
            return None
        q_lat = tracker._q_lateral
        q_lon = tracker._q_longitudinal
        r_lon = tracker._r_longitudinal
        r_lat = tracker._r_lateral
        if not isinstance(q_lat, np.ndarray) or q_lat.dtype != np.float64:
            q_lat = np.asarray(q_lat, dtype=np.float64)
        if not isinstance(q_lon, np.ndarray) or q_lon.dtype != np.float64:
            q_lon = np.asarray(q_lon, dtype=np.float64)
        if not isinstance(r_lon, np.ndarray) or r_lon.dtype != np.float64:
            r_lon = np.asarray(r_lon, dtype=np.float64)
        if not isinstance(r_lat, np.ndarray) or r_lat.dtype != np.float64:
            r_lat = np.asarray(r_lat, dtype=np.float64)
        if q_lat.shape != (3, 3) or q_lon.shape != (1, 1) or r_lon.shape != (1, 1) or r_lat.shape != (1, 1):
            return None
        if (
            q_lat[0, 1] != 0.0
            or q_lat[0, 2] != 0.0
            or q_lat[1, 0] != 0.0
            or q_lat[1, 2] != 0.0
            or q_lat[2, 0] != 0.0
            or q_lat[2, 1] != 0.0
        ):
            return None

        obs = setup.observations
        obs_type = type(obs)
        if obs_type is TracksObservation:
            if _has_callable_instance_override(obs):
                return None
            ia_tuple: Tuple[Any, ...] = (False,)
        elif obs_type is IDMAgents:
            if _has_callable_instance_override(obs):
                return None
            if (
                obs.current_iteration != 0
                or obs._planned_trajectory_samples is not None
                or obs._planned_trajectory_sample_interval is not None
            ):
                return None
            ol_codes: List[int] = []
            for ot in obs._open_loop_detections_types:
                code = _TRACKED_OBJ_TYPE_TO_CODE.get(ot)
                if code is None:
                    return None
                ol_codes.append(code)
            ia_tuple = (
                True,
                float(obs._target_velocity),
                float(obs._min_gap_to_lead_agent),
                float(obs._headway_time),
                float(obs._accel_max),
                float(obs._decel_max),
                float(obs._minimum_path_length),
                float(obs._radius),
                ol_codes,
            )
        else:
            return None

        cb_ok, mc = _extract_metric_callback(sim.callback)
        if not cb_ok:
            return None
        if mc is not None:
            mc_dir_str = str(getattr(mc, "_directory", ""))
            mc_key = (id(getattr(mc, "_metric_engine", None)), mc_dir_str)
            cached_mc = mc_cache.get(mc_key)
        else:
            mc_key = (0, "")
            cached_mc = mc_cache.get(mc_key)
        if cached_mc is None:
            mres = _validate_and_split_metrics_config(mc, allow_extra_metrics=True)
            if mres is None:
                return None
            mcfg, save_dir, metrics_by_cls, extra_metrics = mres
            if save_dir is not None:
                sdir_s = str(save_dir)
                rpath = realpath_cache.get(sdir_s)
                if rpath is None:
                    rpath = os.path.realpath(sdir_s)
                    realpath_cache[sdir_s] = rpath
            else:
                rpath = None
            msig = (
                rpath,
                tuple(sorted(mcfg.items())),
                tuple((cls, m.name, m.category, m.metric_score_unit) for cls, m in metrics_by_cls.items()),
                tuple((type(m), m.name, m.category) for m in extra_metrics),
            )
            cached_mc = (mcfg, save_dir, metrics_by_cls, extra_metrics, msig)
            mc_cache[mc_key] = cached_mc
        else:
            mcfg, save_dir, metrics_by_cls, extra_metrics, msig = cached_mc

        if shared_msig is None:
            shared_msig = msig
            shared_mcfg = mcfg
            shared_save_dir = save_dir
            shared_metrics_by_cls = metrics_by_cls
            shared_extra_metrics = extra_metrics
        elif msig != shared_msig:
            return None

        ext_info = scenario._scenario_extraction_info
        has_ext = ext_info is not None
        dur_s = float(ext_info.scenario_duration) if ext_info is not None else 0.0
        off_s = float(ext_info.extraction_offset) if ext_info is not None else 0.0
        sub_r = float(ext_info.subsample_ratio) if ext_info is not None else 1.0
        if has_ext and (sub_r <= 0.0 or dur_s < 0.0):
            return None

        hist_buf_size = int(sim._history_buffer_size)
        if hist_buf_size <= 0:
            return None

        vp_id = id(vp)
        vp_tuple = vp_cache.get(vp_id)
        if vp_tuple is None:
            vp_tuple = (
                float(vp.width),
                float(vp.length),
                float(vp.height),
                float(vp.wheel_base),
                float(vp.rear_axle_to_center),
                float(vp.cog_position_from_rear_axle),
                float(vp.front_length),
                float(vp.rear_length),
            )
            vp_cache[vp_id] = vp_tuple
        ct_tuple = (
            float(q_lon[0, 0]),
            float(r_lon[0, 0]),
            float(q_lat[0, 0]),
            float(q_lat[1, 1]),
            float(q_lat[2, 2]),
            float(r_lat[0, 0]),
            float(tracker._discretization_time),
            int(tracker._tracking_horizon),
            float(tracker._jerk_penalty),
            float(tracker._curvature_rate_penalty),
            float(INITIAL_CURVATURE_PENALTY),
            float(tracker._stopping_proportional_gain),
            float(tracker._stopping_velocity),
            float(motion_model._max_steering_angle),
            float(motion_model._accel_time_constant),
            float(motion_model._steering_angle_time_constant),
        )

        lname = scenario.log_name
        sname = scenario.scenario_name
        stype = scenario.scenario_type
        pname = planner.name()
        log_names.append(lname)
        scenario_names.append(sname)
        scenario_types.append(stype)
        planner_names.append(pname)
        if gpkg_path not in map_meta_by_gpkg:
            map_meta_by_gpkg[gpkg_path] = (scenario._map_root, scenario._map_version, scenario._map_name)

        spec_tuple = (
            log_file,
            lname,
            scenario.token,
            stype,
            gpkg_path,
            pname,
            int(scenario._initial_lidar_timestamp),
            has_ext,
            dur_s,
            off_s,
            sub_r,
            vp_tuple,
            (),  # unused built-in IDMPlanner config
            ct_tuple,
            ia_tuple,
            hist_buf_size,
        )
        scen_for_extra = scenario if extra_metrics else None
        items.append((orig_idx, spec_tuple, planner, vp, scen_for_extra, float(scenario.database_interval)))

    assert shared_mcfg is not None
    assert shared_metrics_by_cls is not None
    assert shared_extra_metrics is not None

    math_exact = is_exact_math_mode()
    unique_gpkgs = list(map_meta_by_gpkg.keys())
    preload_fn = getattr(cpp, "preload_native_city_maps_c", None)

    _pf_override = os.environ.get("NUPLAN_PRELOAD_MAP_FEATURES", "").strip().lower()
    if _pf_override in ("0", "false", "no", "off"):
        preload_map_features = False
    elif _pf_override in ("1", "true", "yes", "on"):
        preload_map_features = True
    else:
        _map_usage_names = frozenset(
            {
                "map_api",
                "_map_api",
                "get_proximal_map_objects",
                "get_map_object",
                "get_all_map_objects",
                "get_one_map_object",
                "is_in_layer",
                "get_distance_to_nearest_map_object",
                "feature_builders",
                "_feature_builders",
                "get_features_from_simulation",
                "_model_loader",
            }
        )
        preload_map_features = False
        _seen_pcls: set = set()

        def _cls_uses_map(cls: type) -> bool:
            if cls in _seen_pcls:
                return False
            _seen_pcls.add(cls)
            for base in cls.__mro__:
                if base is object or base.__name__ == "AbstractPlanner":
                    break
                for attr in base.__dict__.values():
                    code = getattr(attr, "__code__", None)
                    if code is not None and _map_usage_names.intersection(code.co_names):
                        return True
            return False

        for it in items:
            p = it[2]
            if hasattr(p, "_model_loader") or hasattr(p, "_feature_builders") or hasattr(p, "feature_builders"):
                preload_map_features = True
                break
            if _cls_uses_map(type(p)):
                preload_map_features = True
                break
            # Inspect 1-level-deep custom helper objects (e.g., self._helper.plan(init.map_api))
            pdict = getattr(p, "__dict__", None)
            if isinstance(pdict, dict):
                for val in pdict.values():
                    vcls = type(val)
                    vmod = getattr(vcls, "__module__", "")
                    if vmod and vmod != "builtins" and not vmod.startswith(("numpy", "torch", "scipy")):
                        if _cls_uses_map(vcls):
                            preload_map_features = True
                            break
            if preload_map_features:
                break

    # Pass a tuple (never a list) through WorkerPool.map so align_size_of_arguments
    # broadcasts it as a scalar instead of trying to zip it against `batches`.
    extra_metrics_arg: Optional[Tuple[Any, ...]] = tuple(shared_extra_metrics) if shared_extra_metrics else None

    batch_results: List[
        Tuple[
            List[Tuple[int, RunnerReport]],
            List[Tuple[List[int], Dict[str, Any]]],
            List[Tuple[int, List[Dict[str, Any]]]],
            List[int],
        ]
    ] = []

    if is_seq or n_specs == 1 or (is_ray and bool(getattr(worker, "_local_mode", False))):
        if preload_fn is not None and len(unique_gpkgs) >= 1:
            preload_fn(unique_gpkgs, min(len(unique_gpkgs), 4), preload_map_features)
        batch_results.append(
            _run_native_external_worker_batch(
                items,
                shared_mcfg,
                math_exact,
                exit_on_failure,
                map_meta_by_gpkg,
                extra_metrics_arg,
            )
        )
    elif is_par:
        if not worker.use_process_pool:
            # ThreadPoolExecutor: preload maps in parallel C++20, then run batches across threads
            n_thr = max(1, min(int(worker.number_of_threads), n_specs))
            if num_cpus is not None and num_cpus > 0:
                n_thr = max(1, min(n_thr // max(1, int(num_cpus)), n_specs))
            if preload_fn is not None:
                preload_fn(unique_gpkgs, max(1, min(n_thr, 16)), preload_map_features)
            n_target_thr = min(n_specs, n_thr * 2) if n_thr >= 2 else n_thr
            batches = _build_city_db_batches(items, n_target_thr, group_by_city=False)
            if len(batches) == 1:
                batch_results.append(
                    _run_native_external_worker_batch(
                        batches[0],
                        shared_mcfg,
                        math_exact,
                        exit_on_failure,
                        map_meta_by_gpkg,
                        extra_metrics_arg,
                    )
                )
            else:
                batch_results = worker.map(
                    Task(fn=_run_native_external_worker_batch, num_gpus=num_gpus, num_cpus=num_cpus),
                    batches,
                    shared_mcfg,
                    math_exact,
                    exit_on_failure,
                    map_meta_by_gpkg,
                    extra_metrics_arg,
                    verbose=verbose,
                )
        else:
            plan = worker._worker_plan
            start_method = plan.mp_start_method
            planners_list = [it[2] for it in items]
            probe_sample = planners_list[: min(8, len(planners_list))]
            cuda_in_parent = _is_cuda_initialized_in_parent()
            explicit_cuda = any(_planner_uses_cuda(p, has_visible_gpus=False) for p in probe_sample)
            auto_cuda = (not explicit_cuda) and any(_planner_may_use_auto_cuda(p) for p in probe_sample)
            gpu_info: List[Tuple[str, float]] = (
                _probe_visible_gpus_without_cuda_init() if (explicit_cuda or auto_cuda) else []
            )
            planners_need_cuda = explicit_cuda or (auto_cuda and bool(gpu_info))

            if planners_need_cuda or (start_method == "fork" and cuda_in_parent):
                # CUDA-safe multi-GPU spawn execution (never fork() onto GPU 0 and never
                # unnecessarily collapse picklable GPU planners like VNextPlanner / MLPlanner to 1 core).
                live_cuda = cuda_in_parent and _planners_hold_live_cuda_tensors(planners_list)
                if not live_cuda and n_specs >= 2:
                    if planners_need_cuda:
                        if gpu_info:
                            pool_workers, assigned_gpus = _resolve_external_gpu_workers(
                                worker, num_cpus, n_specs, gpu_info
                            )
                        else:
                            # Planner targets CUDA but GPU probe returned empty: stay in-process
                            # rather than spawning dozens of workers blindly onto GPU 0.
                            pool_workers, assigned_gpus = 1, []
                    else:
                        pool_workers = _resolve_external_fork_workers(worker, num_cpus, n_specs)
                        assigned_gpus = []
                    if pool_workers >= 2:
                        spawn_ctx = multiprocessing.get_context("spawn")
                        if assigned_gpus:
                            # Use small balanced dynamic batches (1-4 scenarios each) so multi-GPU
                            # workers achieve ~99% GPU utilization with zero straggler starvation
                            # while reusing each worker's cached model & C++ city maps across tasks.
                            n_gpu_batches = min(n_specs, max(pool_workers * 4, (n_specs + 3) // 4))
                            batches = _build_city_db_batches(items, n_gpu_batches, group_by_city=False)
                        else:
                            batches = _build_city_db_batches(
                                items, min(n_specs, pool_workers * 2), group_by_city=True
                            )
                        pool_workers = min(pool_workers, len(batches))
                        try:
                            if assigned_gpus:
                                # Spawn one single-worker executor per GPU slot with CUDA_VISIBLE_DEVICES
                                # and adaptive BLAS/OpenMP thread vars set synchronously around initial
                                # submit() so every child sees its pinned GPU and thread cap from exec()
                                # byte 0 (before OpenBLAS/MKL/PyTorch initialize), then feed remaining
                                # batches dynamically via FIRST_COMPLETED so no GPU ever idles.
                                orig_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
                                gpu_cpu_threads: Optional[int] = (
                                    _resolve_gpu_worker_cpu_threads(
                                        plan.profile.effective_physical_cpus,
                                        pool_workers,
                                    )
                                    if plan.single_thread_blas
                                    else None
                                )
                                gpu_pools: List[concurrent.futures.ProcessPoolExecutor] = []
                                pending_map: Dict[concurrent.futures.Future[Any], int] = {}
                                next_bi = 0
                                try:
                                    with temporary_blas_threads_env(gpu_cpu_threads):
                                        try:
                                            for w_idx, gtok in enumerate(assigned_gpus[:pool_workers]):
                                                os.environ["CUDA_VISIBLE_DEVICES"] = str(gtok)
                                                ex = concurrent.futures.ProcessPoolExecutor(
                                                    max_workers=1,
                                                    mp_context=spawn_ctx,
                                                    initializer=_init_gpu_spawn_worker,
                                                    initargs=(plan.single_thread_blas, str(gtok), gpu_cpu_threads),
                                                )
                                                gpu_pools.append(ex)
                                                fut = ex.submit(
                                                    _run_native_external_worker_batch,
                                                    batches[next_bi],
                                                    shared_mcfg,
                                                    math_exact,
                                                    exit_on_failure,
                                                    map_meta_by_gpkg,
                                                    extra_metrics_arg,
                                                )
                                                pending_map[fut] = w_idx
                                                next_bi += 1
                                        finally:
                                            if orig_cvd is None:
                                                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                                            else:
                                                os.environ["CUDA_VISIBLE_DEVICES"] = orig_cvd
                                    while pending_map:
                                        done_futs, _ = concurrent.futures.wait(
                                            pending_map.keys(),
                                            return_when=concurrent.futures.FIRST_COMPLETED,
                                        )
                                        for dfut in done_futs:
                                            w_idx = pending_map.pop(dfut)
                                            batch_results.append(dfut.result())
                                            if next_bi < len(batches):
                                                nfut = gpu_pools[w_idx].submit(
                                                    _run_native_external_worker_batch,
                                                    batches[next_bi],
                                                    shared_mcfg,
                                                    math_exact,
                                                    exit_on_failure,
                                                    map_meta_by_gpkg,
                                                    extra_metrics_arg,
                                                )
                                                pending_map[nfut] = w_idx
                                                next_bi += 1
                                finally:
                                    for ex in gpu_pools:
                                        ex.shutdown(wait=True)
                            else:
                                with concurrent.futures.ProcessPoolExecutor(
                                    max_workers=pool_workers,
                                    mp_context=spawn_ctx,
                                    initializer=init_worker_process,
                                    initargs=(plan.single_thread_blas,),
                                ) as pool:
                                    with temporary_blas_threads_env(1 if plan.single_thread_blas else None):
                                        futs = [
                                            pool.submit(
                                                _run_native_external_worker_batch,
                                                b,
                                                shared_mcfg,
                                                math_exact,
                                                exit_on_failure,
                                                map_meta_by_gpkg,
                                                extra_metrics_arg,
                                            )
                                            for b in batches
                                        ]
                                    batch_results = [f.result() for f in futs]
                        except Exception as spawn_exc:
                            if (
                                exit_on_failure
                                and isinstance(spawn_exc, RuntimeError)
                                and "Simulation failed" in str(spawn_exc)
                            ):
                                raise
                            logger.warning(
                                "CUDA-safe spawn pool unavailable (%s); falling back to in-process native execution.",
                                spawn_exc,
                            )
                            batch_results = []
                if not batch_results:
                    if preload_fn is not None:
                        preload_fn(unique_gpkgs, min(len(unique_gpkgs) * 4, 32), preload_map_features)
                    batch_results.append(
                        _run_native_external_worker_batch(
                            items,
                            shared_mcfg,
                            math_exact,
                            exit_on_failure,
                            map_meta_by_gpkg,
                            extra_metrics_arg,
                        )
                    )
            else:
                n_w = _resolve_external_fork_workers(worker, num_cpus, n_specs)
                # Shut down an idle pre-existing ProcessPoolExecutor on `worker` so parent is
                # single-threaded and can preload maps + share planners CoW without pickling.
                if start_method == "fork" and worker._executor_inst is not None:
                    try:
                        worker._executor_inst.shutdown(wait=True)
                    except Exception:
                        pass
                    worker._executor_inst = None

                # Preload immutable NativeCityMaps in parent BEFORE fork so every child inherits them CoW!
                # Note: CUDA safety (cuda_in_parent / planners_need_cuda) is already enforced above,
                # and any pre-existing worker._executor_inst was shut down above. Do NOT gate on
                # /proc/self/task > 1 because OpenBLAS/PyArrow/PyTorch maintain idle C++ pool threads
                # from process startup, and skipping CoW would regress to pickling planners over pipes.
                can_fork_cow = start_method == "fork" and worker._executor_inst is None
                preloaded_cow = False
                if can_fork_cow and preload_fn is not None:
                    preload_fn(unique_gpkgs, max(1, min(n_w, 32)), preload_map_features)
                    preloaded_cow = True

                # 3x oversubscription on direct os.fork() work-stealing eliminates tail stragglers
                # while preserving DB grouping (~1.02x DB opens).
                use_direct_fork = (
                    can_fork_cow
                    and os.name == "posix"
                    and hasattr(os, "fork")
                    and hasattr(socket, "socketpair")
                )
                oversub = 3 if use_direct_fork else 2
                n_target = min(n_specs, n_w * oversub) if n_w >= 2 else n_w
                batches = _build_city_db_batches(items, n_target, group_by_city=(not preloaded_cow))
                if len(batches) == 1:
                    if preload_fn is not None:
                        preload_fn(unique_gpkgs, min(len(unique_gpkgs) * 4, 16), preload_map_features)
                    batch_results.append(
                        _run_native_external_worker_batch(
                            batches[0],
                            shared_mcfg,
                            math_exact,
                            exit_on_failure,
                            map_meta_by_gpkg,
                            extra_metrics_arg,
                        )
                    )
                elif use_direct_fork:
                    pool_workers = min(n_w, len(batches))
                    batch_results = _execute_fork_cow_batches(
                        batches,
                        shared_mcfg,
                        math_exact,
                        exit_on_failure,
                        map_meta_by_gpkg,
                        extra_metrics_arg,
                        pool_workers,
                        plan.single_thread_blas,
                    )
                elif can_fork_cow:
                    # Zero-copy CoW pre-fork dispatch: keep planners (including large PyTorch models
                    # or per-scenario MLPlanners), maps, and extra metrics in parent memory before
                    # fork so children inherit them CoW with zero pickling and zero FD exhaustion.
                    global _FORK_BATCH_STATE
                    mp_ctx = multiprocessing.get_context("fork")
                    pool_workers = min(n_w, len(batches))
                    _FORK_BATCH_STATE = (
                        batches,
                        shared_mcfg,
                        math_exact,
                        exit_on_failure,
                        map_meta_by_gpkg,
                        extra_metrics_arg,
                    )
                    try:
                        with concurrent.futures.ProcessPoolExecutor(
                            max_workers=pool_workers,
                            mp_context=mp_ctx,
                            initializer=init_worker_process,
                            initargs=(plan.single_thread_blas,),
                        ) as pool:
                            futs = [
                                pool.submit(_run_native_external_fork_batch_by_index, bi)
                                for bi in range(len(batches))
                            ]
                            batch_results = [f.result() for f in futs]
                    finally:
                        _FORK_BATCH_STATE = None
                elif worker._executor_inst is None and n_w != worker.number_of_threads:
                    mp_ctx = multiprocessing.get_context(start_method) if start_method else None
                    pool_workers = min(n_w, len(batches))
                    with concurrent.futures.ProcessPoolExecutor(
                        max_workers=pool_workers,
                        mp_context=mp_ctx,
                        initializer=init_worker_process,
                        initargs=(plan.single_thread_blas,),
                    ) as pool:
                        futs = [
                            pool.submit(
                                _run_native_external_worker_batch,
                                b,
                                shared_mcfg,
                                math_exact,
                                exit_on_failure,
                                map_meta_by_gpkg,
                                extra_metrics_arg,
                            )
                            for b in batches
                        ]
                        batch_results = [f.result() for f in futs]
                else:
                    batch_results = worker.map(
                        Task(fn=_run_native_external_worker_batch, num_gpus=num_gpus, num_cpus=num_cpus),
                        batches,
                        shared_mcfg,
                        math_exact,
                        exit_on_failure,
                        map_meta_by_gpkg,
                        extra_metrics_arg,
                        verbose=verbose,
                    )
    else:
        # RayDistributed (and subclasses like RayDistributedWithTempDir):
        # Enforce num_cpus >= 1 when caller leaves num_cpus=None so Ray never spawns unbounded
        # worker processes, and use 1x city-partitioned balanced batches so each worker loads
        # at most ONE city's NativeCityMap instead of reloading all 4 cities across 4x tasks.
        eff_ray_cpus = 1 if num_cpus is None else num_cpus
        n_ray_cpus = max(1, int(getattr(worker, "number_of_threads", 1)))
        if eff_ray_cpus is not None and eff_ray_cpus > 0:
            n_ray_slots = max(1, n_ray_cpus // max(1, int(eff_ray_cpus)))
        else:
            n_ray_slots = n_ray_cpus
        if num_gpus is not None and float(num_gpus) > 0.0:
            n_gpus_total = max(1, int(getattr(worker.config, "number_of_gpus_per_node", 1) or 1))
            gpu_slots = max(1, int(n_gpus_total / float(num_gpus)))
            n_gpu_workers = min(n_ray_slots, gpu_slots)
            # For GPU Ray tasks (seconds per scenario), small dynamic balanced batches (1-4 scenarios)
            # keep every GPU saturated while Ray workers retain cached models & C++ city maps.
            n_target = min(n_specs, max(n_gpu_workers * 4, (n_specs + 3) // 4))
            ray_group_by_city = False
        else:
            n_target = min(n_specs, n_ray_slots)
            ray_group_by_city = True

        batches = _build_city_db_batches(items, n_target, group_by_city=ray_group_by_city)
        batch_results = worker.map(
            Task(fn=_run_native_external_worker_batch, num_gpus=num_gpus, num_cpus=eff_ray_cpus),
            batches,
            shared_mcfg,
            math_exact,
            exit_on_failure,
            map_meta_by_gpkg,
            extra_metrics_arg,
            verbose=verbose,
        )

    # Assemble per-scenario reports, columnar metrics, extra custom metric records, and any edge-case fallbacks
    reports_by_idx: Dict[int, RunnerReport] = {}
    packed_entries: List[Tuple[List[int], Dict[str, Any]]] = []
    extra_records_by_orig: Dict[int, List[Dict[str, Any]]] = {}
    all_fallbacks: List[int] = []

    for reps, pchunks, erecs, fbs in batch_results:
        for oi, rep in reps:
            reports_by_idx[oi] = rep
        packed_entries.extend(pchunks)
        for oi, recs in erecs:
            extra_records_by_orig[oi] = recs
        all_fallbacks.extend(fbs)

    # Run transparent Python SimulationRunner fallback for any individual edge-case scenario
    if all_fallbacks:
        from nuplan.planning.simulation.runner.executor import run_simulation

        for oi in sorted(all_fallbacks):
            reports_by_idx[oi] = run_simulation(runners[oi], exit_on_failure=exit_on_failure)

    # Submit native metrics (and any extra custom metric records) to MetricFileCallback handoff or disk
    has_native = bool(shared_mcfg.get("compute_metrics", False)) and len(packed_entries) > 0
    has_extra = len(extra_records_by_orig) > 0
    if shared_save_dir is not None and (has_native or has_extra):
        handoff_active = is_metric_file_handoff_active(shared_save_dir)
        tables: Dict[str, Any] = {}
        flat_orig_indices: List[int] = []
        if has_native:
            # Sort chunks deterministically by minimum original index for reproducible parquet row order
            packed_entries.sort(key=lambda pair: pair[0][0])
            raw_dicts: List[Dict[str, Any]] = []
            for ois, rdict in packed_entries:
                flat_orig_indices.extend(ois)
                raw_dicts.append(rdict)
            merged_raw = _merge_raw_metric_dicts(raw_dicts)
            tables = _build_all_metric_tables(
                merged_raw,
                shared_metrics_by_cls,
                [log_names[i] for i in flat_orig_indices],
                [scenario_names[i] for i in flat_orig_indices],
                [scenario_types[i] for i in flat_orig_indices],
                [planner_names[i] for i in flat_orig_indices],
            )
        if handoff_active:
            if tables:
                submit_metric_file_tables(shared_save_dir, tables)
            if has_extra:
                ordered_extra = [extra_records_by_orig[oi] for oi in sorted(extra_records_by_orig)]
                submit_metric_file_records(shared_save_dir, ordered_extra)
        else:
            if tables:
                _write_standalone_external_pickles(
                    shared_save_dir,
                    tables,
                    flat_orig_indices,
                    scenario_names,
                    extra_records_by_orig,
                )
            elif has_extra:
                shared_save_dir.mkdir(parents=True, exist_ok=True)
                for oi in sorted(extra_records_by_orig):
                    save_object_as_pickle(
                        shared_save_dir / (scenario_names[oi] + JSON_FILE_EXTENSION),
                        extra_records_by_orig[oi],
                    )

    return [reports_by_idx[i] for i in range(n_specs)]
