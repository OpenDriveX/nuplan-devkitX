"""GIL-free C++20 closed-loop evaluation batch engine and zero-copy PyArrow handoff.

Accelerates stock ``NuPlanScenario`` + ``IDMPlanner`` + ``TwoStageController``
(``LQRTracker`` + ``KinematicBicycleModel``) + ``TracksObservation`` / ``IDMAgents``
closed-loop runs with optional stock ``MetricCallback`` / ``MetricsEngine`` by executing
map loading, DB reading, closed-loop simulation, and all 15 closed-loop metrics in a
single native C++20 multi-threaded pass without multiprocessing fork/pickle overhead.

Strict eligibility guards ensure any custom planner/controller/observation/callback/metric
subclass, instance method override, S3 asset, ``NUPLAN_FAST=0``, or ``NUPLAN_FAST_CPP=0``
falls back transparently to the Python worker pool.
"""

from __future__ import annotations

import dis
import json
import logging
import os
import pathlib
import sys
import threading
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from nuplan._fast.arrow_nopandas import (
    pa_bool_from_seq,
    pa_const_str,
    pa_f64_from_numpy,
    pa_i64_from_numpy,
    pa_list_from_packed,
    pa_masked_str,
    pa_str_from_seq,
)
from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.metric_handoff import is_metric_file_handoff_active, submit_metric_file_tables
from nuplan._fast.metrics import _get_pandas_pyarrow_str_type
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.utils.io_utils import save_object_as_pickle
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.metrics.evaluation_metrics.common.drivable_area_compliance import DrivableAreaComplianceStatistics
from nuplan.planning.metrics.evaluation_metrics.common.driving_direction_compliance import (
    DrivingDirectionComplianceStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_expert_l2_error import EgoExpertL2ErrorStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_expert_l2_error_with_yaw import (
    EgoExpertL2ErrorWithYawStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_is_comfortable import EgoIsComfortableStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_is_making_progress import EgoIsMakingProgressStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_jerk import EgoJerkStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_lane_change import EgoLaneChangeStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_lat_acceleration import EgoLatAccelerationStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_lon_acceleration import EgoLonAccelerationStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_lon_jerk import EgoLonJerkStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_mean_speed import EgoMeanSpeedStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_progress_along_expert_route import (
    EgoProgressAlongExpertRouteStatistics,
)
from nuplan.planning.metrics.evaluation_metrics.common.ego_yaw_acceleration import EgoYawAccelerationStatistics
from nuplan.planning.metrics.evaluation_metrics.common.ego_yaw_rate import EgoYawRateStatistics
from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import EgoAtFaultCollisionStatistics
from nuplan.planning.metrics.evaluation_metrics.common.speed_limit_compliance import SpeedLimitComplianceStatistics
from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import TimeToCollisionStatistics
from nuplan.planning.metrics.metric_engine import JSON_FILE_EXTENSION, MetricsEngine
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.simulation.callback.metric_callback import MetricCallback
from nuplan.planning.simulation.callback.multi_callback import MultiCallback
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
from nuplan.planning.simulation.controller.tracker.tracker_utils import INITIAL_CURVATURE_PENALTY
from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
from nuplan.planning.simulation.observation.idm_agents import IDMAgents
from nuplan.planning.simulation.observation.tracks_observation import TracksObservation
from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
from nuplan.planning.simulation.planner.planner_report import PlannerReport
from nuplan.planning.simulation.runner.runner_report import RunnerReport
from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
from nuplan.planning.simulation.simulation_setup import SimulationSetup
from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import (
    StepSimulationTimeController,
)
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_sequential import Sequential

logger = logging.getLogger(__name__)

# Maps nuPlan TrackedObjectType -> NativeObjType integer code in csrc/native_eval.hpp
_TRACKED_OBJ_TYPE_TO_CODE: Dict[TrackedObjectType, int] = {
    TrackedObjectType.VEHICLE: 0,
    TrackedObjectType.PEDESTRIAN: 1,
    TrackedObjectType.BICYCLE: 2,
    TrackedObjectType.TRAFFIC_CONE: 3,
    TrackedObjectType.BARRIER: 4,
    TrackedObjectType.CZONE_SIGN: 5,
    TrackedObjectType.GENERIC_OBJECT: 6,
}

_SUPPORTED_METRIC_CLASSES = (
    EgoMeanSpeedStatistics,
    EgoExpertL2ErrorStatistics,
    EgoExpertL2ErrorWithYawStatistics,
    EgoLaneChangeStatistics,
    EgoJerkStatistics,
    EgoLatAccelerationStatistics,
    EgoLonAccelerationStatistics,
    EgoLonJerkStatistics,
    EgoYawAccelerationStatistics,
    EgoYawRateStatistics,
    EgoProgressAlongExpertRouteStatistics,
    DrivableAreaComplianceStatistics,
    EgoAtFaultCollisionStatistics,
    TimeToCollisionStatistics,
    SpeedLimitComplianceStatistics,
    EgoIsComfortableStatistics,
    EgoIsMakingProgressStatistics,
    DrivingDirectionComplianceStatistics,
)

_CALLBACK_HOOK_NAMES = (
    "on_initialization_start",
    "on_initialization_end",
    "on_step_start",
    "on_step_end",
    "on_planner_start",
    "on_planner_end",
    "on_simulation_start",
    "on_simulation_end",
)


@lru_cache(maxsize=256)
def _is_noop_function(fn: Any) -> bool:
    """Return True if a Python function unconditionally returns None with zero side effects."""
    code = getattr(fn, "__code__", None)
    if code is None or code.co_names or code.co_freevars or code.co_cellvars:
        return False
    for ins in dis.get_instructions(code):
        op = ins.opname
        if op in ("RESUME", "NOP", "RETURN_VALUE"):
            continue
        if op in ("LOAD_CONST", "RETURN_CONST") and ins.argval is None:
            continue
        return False
    return True


def _is_noop_callback(cb: Any) -> bool:
    """Return True if an AbstractCallback instance has zero side effects across all 8 lifecycle hooks."""
    if _has_callable_instance_override(cb):
        return False
    cb_cls = type(cb)
    for hook in _CALLBACK_HOOK_NAMES:
        fn = getattr(cb_cls, hook, None)
        if fn is None or not _is_noop_function(fn):
            return False
    # Also ensure the callback has no pending futures (e.g. a real SimulationLogCallback subclass)
    futs = getattr(cb, "futures", None)
    if futs:
        return False
    return True


def _is_ray_worker(worker: Any) -> bool:
    """Return True if `worker` is RayDistributed or any subclass, without eagerly importing ray."""
    return any(cls.__name__ == "RayDistributed" for cls in type(worker).__mro__)


def _has_callable_instance_override(obj: Any) -> bool:
    """Return True if an object overrides any method/callable directly in ``__dict__``."""
    d = getattr(obj, "__dict__", None)
    if not d:
        return False
    for v in d.values():
        if callable(v):
            return True
    return False


@lru_cache(maxsize=16)
def _load_local_map_version_meta(map_root: str, map_version: str) -> Optional[Dict[str, Any]]:
    """Read local ``<map_root>/<map_version>.json`` metadata without opening GPKG/geopandas."""
    if not map_root or is_s3_path(map_root):
        return None
    meta_path = os.path.join(map_root, f"{map_version}.json")
    if not os.path.isfile(meta_path):
        return None
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _resolve_local_gpkg_path(map_root: str, map_version: str, map_name: str) -> Optional[str]:
    """Resolve local ``<map_root>/<location>/<version>/map.gpkg`` matching GPKGMapsDB."""
    meta = _load_local_map_version_meta(map_root, map_version)
    if meta is None:
        return None
    loc = map_name.replace(".gpkg", "")
    entry = meta.get(loc)
    if not isinstance(entry, dict):
        return None
    loc_ver = entry.get("version")
    if not loc_ver:
        return None
    gpkg_path = os.path.join(map_root, loc, str(loc_ver), "map.gpkg")
    if not os.path.isfile(gpkg_path):
        return None
    return gpkg_path


def _extract_metric_callback(callback: Any) -> Tuple[bool, Optional[MetricCallback]]:
    """Return ``(eligible, metric_callback_or_none)`` for a Simulation's callback."""
    cb_type = type(callback)
    if cb_type is MultiCallback:
        if _has_callable_instance_override(callback):
            return False, None
        inner = list(callback.callbacks)
        mc: Optional[MetricCallback] = None
        for cb in inner:
            if type(cb) is MetricCallback:
                if mc is not None or _has_callable_instance_override(cb):
                    return False, None
                mc = cb
            elif _is_noop_callback(cb):
                continue
            else:
                return False, None
        return True, mc
    if cb_type is MetricCallback:
        if _has_callable_instance_override(callback):
            return False, None
        return True, callback
    if _is_noop_callback(callback):
        return True, None
    return False, None


def _extra_metric_references_native(extra_metric: Any, native_ids: set[int]) -> bool:
    """Return True if a custom metric holds a reference to any native metric object (unsafe to split)."""
    d = getattr(extra_metric, "__dict__", None)
    if not d:
        return False
    for val in d.values():
        if id(val) in native_ids:
            return True
        if isinstance(val, (list, tuple, set, frozenset)):
            if any(id(item) in native_ids for item in val):
                return True
        elif isinstance(val, dict):
            if any(id(item) in native_ids for item in val.values()):
                return True
    return False


def _validate_and_split_metrics_config(
    mc: Optional[MetricCallback],
    *,
    allow_extra_metrics: bool = False,
) -> Optional[Tuple[Dict[str, Any], Optional[pathlib.Path], Dict[type, Any], List[Any]]]:
    """Validate MetricCallback + MetricsEngine and return ``(mcfg_dict, save_dir, native_by_cls, extra_metrics)``."""
    if mc is None:
        return ({"compute_metrics": False}, None, {}, [])

    engine = mc.metric_engine
    if type(engine) is not MetricsEngine or _has_callable_instance_override(engine):
        return None
    save_dir = engine._main_save_path
    if is_s3_path(save_dir):
        return None

    metrics_list = list(engine.metrics)
    metrics_by_cls: Dict[type, Any] = {}
    pos_by_cls: Dict[type, int] = {}
    extra_metrics: List[Any] = []
    for idx, m in enumerate(metrics_list):
        mcls = type(m)
        if mcls in _SUPPORTED_METRIC_CLASSES and mcls not in metrics_by_cls and not _has_callable_instance_override(m):
            metrics_by_cls[mcls] = m
            pos_by_cls[mcls] = idx
        elif allow_extra_metrics:
            extra_metrics.append(m)
        else:
            return None

    if extra_metrics:
        native_ids = {id(m) for m in metrics_by_cls.values()}
        for em in extra_metrics:
            if _extra_metric_references_native(em, native_ids):
                return None

    # Verify dependency wiring and ordering matches standard MetricsEngine execution
    lc_m = metrics_by_cls.get(EgoLaneChangeStatistics)
    prog_m = metrics_by_cls.get(EgoProgressAlongExpertRouteStatistics)
    coll_m = metrics_by_cls.get(EgoAtFaultCollisionStatistics)

    for dep_cls, attr_name in (
        (DrivableAreaComplianceStatistics, "_lane_change_metric"),
        (EgoAtFaultCollisionStatistics, "_ego_lane_change_metric"),
        (TimeToCollisionStatistics, "_ego_lane_change_metric"),
        (SpeedLimitComplianceStatistics, "_lane_change_metric"),
        (DrivingDirectionComplianceStatistics, "_lane_change_metric"),
    ):
        dm = metrics_by_cls.get(dep_cls)
        if dm is not None:
            if lc_m is None or getattr(dm, attr_name, None) is not lc_m:
                return None
            if pos_by_cls[EgoLaneChangeStatistics] > pos_by_cls[dep_cls]:
                return None

    ttc_m = metrics_by_cls.get(TimeToCollisionStatistics)
    if ttc_m is not None:
        if coll_m is None or getattr(ttc_m, "_no_ego_at_fault_collisions_metric", None) is not coll_m:
            return None
        if pos_by_cls[EgoAtFaultCollisionStatistics] > pos_by_cls[TimeToCollisionStatistics]:
            return None

    mp_m = metrics_by_cls.get(EgoIsMakingProgressStatistics)
    if mp_m is not None:
        if prog_m is None or getattr(mp_m, "_ego_progress_along_expert_route_metric", None) is not prog_m:
            return None
        if pos_by_cls[EgoProgressAlongExpertRouteStatistics] > pos_by_cls[EgoIsMakingProgressStatistics]:
            return None

    comf_m = metrics_by_cls.get(EgoIsComfortableStatistics)
    if comf_m is not None:
        req_comf = (
            EgoJerkStatistics,
            EgoLatAccelerationStatistics,
            EgoLonAccelerationStatistics,
            EgoLonJerkStatistics,
            EgoYawAccelerationStatistics,
            EgoYawRateStatistics,
        )
        c_list = list(getattr(comf_m, "_comfortability_metrics", ()))
        if len(c_list) != 6:
            return None
        for rcls, cm in zip(req_comf, c_list):
            if metrics_by_cls.get(rcls) is not cm or pos_by_cls[rcls] > pos_by_cls[EgoIsComfortableStatistics]:
                return None

    # Populate NativeMetricsConfig thresholds from instantiated metrics (or stock defaults if omitted)
    ms_m = metrics_by_cls.get(EgoMeanSpeedStatistics)
    l2_m = metrics_by_cls.get(EgoExpertL2ErrorStatistics)
    l2y_m = metrics_by_cls.get(EgoExpertL2ErrorWithYawStatistics)
    if l2_m is not None and float(l2_m._discount_factor) != 1.0:
        return None
    if l2y_m is not None and float(l2y_m._discount_factor) != 1.0:
        return None
    jerk_m = metrics_by_cls.get(EgoJerkStatistics)
    lat_m = metrics_by_cls.get(EgoLatAccelerationStatistics)
    lon_m = metrics_by_cls.get(EgoLonAccelerationStatistics)
    ljerk_m = metrics_by_cls.get(EgoLonJerkStatistics)
    yacc_m = metrics_by_cls.get(EgoYawAccelerationStatistics)
    yrate_m = metrics_by_cls.get(EgoYawRateStatistics)
    driv_m = metrics_by_cls.get(DrivableAreaComplianceStatistics)
    spd_m = metrics_by_cls.get(SpeedLimitComplianceStatistics)
    dd_m = metrics_by_cls.get(DrivingDirectionComplianceStatistics)

    mcfg: Dict[str, Any] = {
        "compute_metrics": len(metrics_by_cls) > 0,
        "max_abs_mag_jerk": float(jerk_m._max_abs_mag_jerk) if jerk_m is not None else 8.37,
        "max_abs_lat_accel": float(lat_m._max_abs_lat_accel) if lat_m is not None else 4.89,
        "min_lon_accel": float(lon_m._min_lon_accel) if lon_m is not None else -4.05,
        "max_lon_accel": float(lon_m._max_lon_accel) if lon_m is not None else 2.40,
        "max_abs_lon_jerk": float(ljerk_m._max_abs_lon_jerk) if ljerk_m is not None else 4.13,
        "max_abs_yaw_accel": float(yacc_m._max_abs_yaw_accel) if yacc_m is not None else 1.93,
        "max_abs_yaw_rate": float(yrate_m._max_abs_yaw_rate) if yrate_m is not None else 0.95,
        "lane_change_max_fail_rate": float(lc_m._max_fail_rate) if lc_m is not None else 0.3,
        "progress_score_threshold": float(prog_m._score_progress_threshold) if prog_m is not None else 2.0,
        "min_progress_threshold": float(mp_m._min_progress_threshold) if mp_m is not None else 0.2,
        "drivable_max_violation_threshold": float(driv_m._max_violation_threshold) if driv_m is not None else 0.3,
        "coll_max_vru": int(coll_m._max_violation_threshold_vru) if coll_m is not None else 0,
        "coll_max_vehicle": int(coll_m._max_violation_threshold_vehicle) if coll_m is not None else 0,
        "coll_max_object": int(coll_m._max_violation_threshold_object) if coll_m is not None else 1,
        "ttc_time_step_size": float(ttc_m._time_step_size) if ttc_m is not None else 0.1,
        "ttc_time_horizon": float(ttc_m._time_horizon) if ttc_m is not None else 1.0,
        "ttc_least_min_ttc": float(ttc_m._least_min_ttc) if ttc_m is not None else 0.95,
        "speed_max_violation_threshold": int(spd_m._max_violation_threshold) if spd_m is not None else 0,
        "speed_max_overspeed_threshold": float(spd_m._max_overspeed_value_threshold) if spd_m is not None else 2.23,
        "dd_compliance_threshold": (
            float(dd_m._driving_direction_compliance_threshold) if dd_m is not None else 2.0
        ),
        "dd_violation_threshold": float(dd_m._driving_direction_violation_threshold) if dd_m is not None else 6.0,
        "dd_time_horizon": float(dd_m._time_horizon) if dd_m is not None else 1.0,
        "compute_mean_speed": ms_m is not None,
        "compute_l2_error": l2_m is not None,
        "l2_discount_factor": float(l2_m._discount_factor) if l2_m is not None else 1.0,
        "compute_l2_error_with_yaw": l2y_m is not None,
        "l2_yaw_discount_factor": float(l2y_m._discount_factor) if l2y_m is not None else 1.0,
        "l2_yaw_heading_weight": float(l2y_m._heading_diff_weight) if l2y_m is not None else 2.5,
    }
    return mcfg, pathlib.Path(save_dir), metrics_by_cls, extra_metrics


def _validate_and_extract_metrics_config(
    mc: Optional[MetricCallback],
) -> Optional[Tuple[Dict[str, Any], Optional[pathlib.Path], Dict[type, Any]]]:
    """Validate MetricCallback + MetricsEngine and return ``(mcfg_dict, save_dir, metrics_by_cls)``."""
    res = _validate_and_split_metrics_config(mc, allow_extra_metrics=False)
    if res is None:
        return None
    return res[0], res[1], res[2]


def _metric_schema_signature(
    mcfg: Dict[str, Any], save_dir: Optional[pathlib.Path], metrics_by_cls: Dict[type, Any]
) -> Tuple[Any, ...]:
    """Return a hashable signature confirming all runners share identical metric setup."""
    meta = tuple(
        (cls, m.name, m.category, m.metric_score_unit)
        for cls, m in metrics_by_cls.items()
    )
    return (
        os.path.realpath(str(save_dir)) if save_dir is not None else None,
        tuple(sorted(mcfg.items())),
        meta,
    )


def _resolve_native_threads(worker: Any, num_cpus: Optional[int], n_specs: int) -> Optional[int]:
    """Resolve thread count honoring explicit manual overrides and hardware-adaptive ``auto``."""
    wtype = type(worker)
    if wtype is Sequential:
        return 1
    if wtype is SingleMachineParallelExecutor:
        plan = getattr(worker, "_worker_plan", None)
        if plan is not None and not plan.manual_max_workers:
            # Auto mode: C++20 threads share one NativeCityMap (~2 MB/thread, zero fork overhead),
            # so scale smoothly up to effective physical cores (respecting affinity & cgroup quota).
            eff_cores = max(1, int(plan.profile.effective_physical_cpus))
            n_thr = max(worker.number_of_threads, eff_cores)
        else:
            n_thr = max(1, int(worker.number_of_threads))
        if num_cpus is not None and num_cpus > 0:
            n_thr = max(1, n_thr // max(1, int(num_cpus)))
        return max(1, min(n_thr, n_specs))
    if _is_ray_worker(worker) and getattr(getattr(worker, "config", None), "number_of_nodes", 0) == 1:
        n_thr = max(1, int(getattr(worker, "number_of_threads", 1)))
        if num_cpus is not None and num_cpus > 0:
            n_thr = max(1, n_thr // max(1, int(num_cpus)))
        return max(1, min(n_thr, n_specs))
    # Custom or multi-node distributed worker pools: defer to Layer A.
    return None


def _build_all_metric_tables(
    raw_metrics: Dict[str, Any],
    metrics_by_cls: Dict[type, Any],
    log_names: List[str],
    scenario_names: List[str],
    scenario_types: List[str],
    planner_names: List[str],
) -> Dict[str, Any]:
    """Build exact PyArrow Tables matching ``MetricFileFastAggregator`` for every active metric."""
    import pyarrow as pa

    n = len(scenario_names)
    str_t = _get_pandas_pyarrow_str_type(pa)
    pa_log = pa_str_from_seq(pa, log_names, str_t)
    pa_scen = pa_str_from_seq(pa, scenario_names, str_t)
    pa_stype = pa_str_from_seq(pa, scenario_types, str_t)
    pa_plan = pa_str_from_seq(pa, planner_names, str_t)
    pa_null = pa.nulls(n, type=pa.null())
    pa_shared_ts = pa_list_from_packed(pa, raw_metrics["timestamps_ts"])

    def _cstr(val: Optional[str]) -> Any:
        return pa_const_str(pa, str_t, val, n)

    def _mstr(val: str, present: np.ndarray) -> Any:
        return pa_masked_str(pa, str_t, val, present)

    pa_bool_type = _cstr("BOOLEAN")
    pa_bool_unit = _cstr("boolean")
    pa_cnt_type = _cstr("COUNT")
    pa_cnt_unit = _cstr("count")
    tables: Dict[str, Any] = {}

    def _base_cols(
        computator: str, stat_name: str, category: str, score_arr: Any, score_unit_arr: Any
    ) -> Tuple[List[str], List[Any]]:
        return (
            [
                "log_name",
                "scenario_name",
                "scenario_type",
                "planner_name",
                "metric_computator",
                "metric_statistics_name",
                "metric_score",
                "metric_score_unit",
                "metric_category",
            ],
            [
                pa_log,
                pa_scen,
                pa_stype,
                pa_plan,
                _cstr(computator),
                _cstr(stat_name),
                score_arr,
                score_unit_arr,
                _cstr(category),
            ],
        )

    def _append_stat(names: List[str], arrays: List[Any], sname: str, stype: Any, sunit: Any, sval: Any) -> None:
        names.extend((f"{sname}_stat_type", f"{sname}_stat_unit", f"{sname}_stat_value"))
        arrays.extend((stype, sunit, sval))

    def _append_ts_none(names: List[str], arrays: List[Any]) -> None:
        names.extend((
            "time_series_unit",
            "time_series_timestamps",
            "time_series_values",
            "time_series_selected_frames",
        ))
        arrays.extend((pa_null, pa_null, pa_null, pa_null))

    def _append_ts(names: List[str], arrays: List[Any], unit_arr: Any, ts_arr: Any, vals_arr: Any) -> None:
        names.extend((
            "time_series_unit",
            "time_series_timestamps",
            "time_series_values",
            "time_series_selected_frames",
        ))
        arrays.extend((unit_arr, ts_arr, vals_arr, pa_null))

    # 1. ego_lane_change
    lc_m = metrics_by_cls.get(EgoLaneChangeStatistics)
    if lc_m is not None:
        d = raw_metrics["ego_lane_change"]
        mname = lc_m.name
        names, arrays = _base_cols(mname, mname, lc_m.category, pa_null, pa_null)
        has_lc = d["has_lc"].astype(bool)
        _append_stat(
            names,
            arrays,
            f"number_of_{mname}",
            pa_cnt_type,
            pa_cnt_unit,
            pa_i64_from_numpy(pa, d["count"]),
        )
        if bool(np.any(has_lc)):
            for prefix, st, unit, key in (
                (f"max_{mname}_duration", "MAX", "seconds", "max_dur"),
                (f"avg_{mname}_duration", "MEAN", "seconds", "avg_dur"),
                (f"ratio_of_failed_{mname}", "RATIO", "ratio", "fail_ratio"),
            ):
                _append_stat(
                    names,
                    arrays,
                    prefix,
                    _mstr(st, has_lc),
                    _mstr(unit, has_lc),
                    pa_f64_from_numpy(pa, d[key]),
                )
        _append_stat(
            names,
            arrays,
            f"{mname}_fail_rate_below_threshold",
            pa_bool_type,
            pa_bool_unit,
            pa_bool_from_seq(pa, d["below_thresh"]),
        )
        _append_ts_none(names, arrays)
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 2..7. 6 comfort WithinBoundMetricBase metrics
    for cls, key, unit in (
        (EgoJerkStatistics, "ego_jerk", "meters_per_second_cubed"),
        (EgoLatAccelerationStatistics, "ego_lat_acceleration", "meters_per_second_squared"),
        (EgoLonAccelerationStatistics, "ego_lon_acceleration", "meters_per_second_squared"),
        (EgoLonJerkStatistics, "ego_lon_jerk", "meters_per_second_cubed"),
        (EgoYawAccelerationStatistics, "ego_yaw_acceleration", "radians_per_second_squared"),
        (EgoYawRateStatistics, "ego_yaw_rate", "radians_per_second"),
    ):
        cm = metrics_by_cls.get(cls)
        if cm is None:
            continue
        d = raw_metrics[key]
        mname = cm.name
        names, arrays = _base_cols(mname, mname, cm.category, pa_null, pa_null)
        pa_unit = _cstr(unit)
        for prefix, st, dkey in (
            ("max", "MAX", "max"),
            ("min", "MIN", "min"),
            ("avg", "MEAN", "mean"),
            ("p90", "P90", "p90"),
        ):
            _append_stat(
                names,
                arrays,
                f"{prefix}_{mname}",
                _cstr(st),
                pa_unit,
                pa_f64_from_numpy(pa, d[dkey]),
            )
        _append_stat(
            names,
            arrays,
            f"abs_{mname}_within_bounds",
            pa_bool_type,
            pa_bool_unit,
            pa_bool_from_seq(pa, d["wb"]),
        )
        _append_ts(names, arrays, pa_unit, pa_shared_ts, pa_list_from_packed(pa, d["ts"]))
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 8. ego_progress_along_expert_route
    prog_m = metrics_by_cls.get(EgoProgressAlongExpertRouteStatistics)
    if prog_m is not None:
        d = raw_metrics["ego_progress_along_expert_route"]
        mname = prog_m.name
        has_r = d["has_route"].astype(bool)
        any_r = bool(np.any(has_r))
        su_arr = pa_null if (prog_m.metric_score_unit is None or not any_r) else _mstr(prog_m.metric_score_unit, has_r)
        names, arrays = _base_cols(mname, mname, prog_m.category, pa_f64_from_numpy(pa, d["ratio"]), su_arr)
        _append_stat(
            names,
            arrays,
            "expert_total_progress_along_route",
            _cstr("VALUE"),
            _cstr("meters"),
            pa_f64_from_numpy(pa, d["expert_total"]),
        )
        if any_r:
            _append_stat(
                names,
                arrays,
                "ego_total_progress_along_route",
                _mstr("VALUE", has_r),
                _mstr("meters", has_r),
                pa_f64_from_numpy(pa, d["ego_total"]),
            )
        _append_stat(
            names,
            arrays,
            "ego_expert_progress_along_route_ratio",
            _cstr("RATIO"),
            _cstr("ratio"),
            pa_f64_from_numpy(pa, d["ratio"]),
        )
        if any_r:
            _append_ts(
                names,
                arrays,
                _mstr("meters", has_r),
                pa_list_from_packed(pa, d["timestamps_ts"]),
                pa_list_from_packed(pa, d["ts"]),
            )
        else:
            _append_ts_none(names, arrays)
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 9. drivable_area_compliance + corners_in_drivable_area
    driv_m = metrics_by_cls.get(DrivableAreaComplianceStatistics)
    if driv_m is not None:
        d = raw_metrics["drivable_area_compliance"]
        mname = driv_m.name
        names, arrays = _base_cols(
            mname,
            mname,
            driv_m.category,
            pa_f64_from_numpy(pa, d["score"]),
            _cstr(driv_m.metric_score_unit),
        )
        _append_stat(names, arrays, mname, pa_bool_type, pa_bool_unit, pa_f64_from_numpy(pa, d["score"]))
        _append_ts_none(names, arrays)
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

        cnames, carrays = _base_cols(mname, "corners_in_drivable_area", driv_m.category, pa_null, pa_null)
        _append_stat(
            cnames,
            carrays,
            "corners_in_drivable_area",
            pa_bool_type,
            pa_bool_unit,
            pa_f64_from_numpy(pa, d["corners_all"]),
        )
        _append_ts(cnames, carrays, pa_bool_unit, pa_shared_ts, pa_list_from_packed(pa, d["corners_ts"]))
        tables["corners_in_drivable_area"] = pa.Table.from_arrays(carrays, names=cnames)

    # 10. no_ego_at_fault_collisions
    coll_m = metrics_by_cls.get(EgoAtFaultCollisionStatistics)
    if coll_m is not None:
        d = raw_metrics["no_ego_at_fault_collisions"]
        mname = coll_m.name
        no_af = d["no_at_fault"].astype(bool)
        score_arr = (
            pa_i64_from_numpy(pa, np.ones(n, dtype=np.int64))
            if bool(np.all(no_af))
            else pa_f64_from_numpy(pa, d["score"])
        )
        names, arrays = _base_cols(mname, mname, coll_m.category, score_arr, _cstr(coll_m.metric_score_unit))
        _append_stat(names, arrays, mname, pa_bool_type, pa_bool_unit, pa_bool_from_seq(pa, no_af))
        _append_stat(
            names,
            arrays,
            "number_of_all_at_fault_collisions",
            pa_cnt_type,
            pa_cnt_unit,
            pa_i64_from_numpy(pa, d["total"]),
        )
        for label, key in (("VRUs", "vru"), ("vehicles", "veh"), ("objects", "obj")):
            _append_stat(
                names,
                arrays,
                f"number_of_at_fault_collisions_with_{label}",
                pa_cnt_type,
                pa_cnt_unit,
                pa_i64_from_numpy(pa, d[key]),
            )
        for label, key in (("VRUs", "vru"), ("vehicles", "veh"), ("objects", "obj")):
            present = d[key] > 0
            if bool(np.any(present)):
                for st_p, st in (("max", "MAX"), ("min", "MIN"), ("mean", "MEAN")):
                    _append_stat(
                        names,
                        arrays,
                        f"{st_p}_collision_energy_with_{label}",
                        _mstr(st, present),
                        _mstr("meters_per_second", present),
                        pa_f64_from_numpy(pa, d[f"{key}_{st_p}"]),
                    )
        _append_ts_none(names, arrays)
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 11. time_to_collision_within_bound
    ttc_m = metrics_by_cls.get(TimeToCollisionStatistics)
    if ttc_m is not None:
        d = raw_metrics["time_to_collision_within_bound"]
        mname = ttc_m.name
        names, arrays = _base_cols(
            mname,
            mname,
            ttc_m.category,
            pa_f64_from_numpy(pa, d["score"]),
            _cstr(ttc_m.metric_score_unit),
        )
        _append_stat(
            names,
            arrays,
            "min_time_to_collision",
            _cstr("MIN"),
            _cstr("seconds"),
            pa_f64_from_numpy(pa, d["min"]),
        )
        _append_stat(names, arrays, mname, pa_bool_type, pa_bool_unit, pa_bool_from_seq(pa, d["wb"]))
        _append_ts(
            names,
            arrays,
            _cstr(f"time_to_collision_under_{ttc_m._time_horizon}_seconds [s]"),
            pa_shared_ts,
            pa_list_from_packed(pa, d["ts"]),
        )
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 12. speed_limit_compliance
    spd_m = metrics_by_cls.get(SpeedLimitComplianceStatistics)
    if spd_m is not None:
        d = raw_metrics["speed_limit_compliance"]
        mname = spd_m.name
        n_viol = d["n_viol"]
        has_v = n_viol > 0
        any_v = bool(np.any(has_v))
        names, arrays = _base_cols(
            mname,
            mname,
            spd_m.category,
            pa_f64_from_numpy(pa, d["score"]),
            _cstr(spd_m.metric_score_unit),
        )
        if any_v:
            nv_arr = (
                pa_i64_from_numpy(pa, n_viol)
                if bool(np.all(has_v))
                else pa_f64_from_numpy(pa, np.where(has_v, n_viol.astype(np.float64), np.nan))
            )
            _append_stat(
                names,
                arrays,
                f"number_of_violations_of_{mname}",
                _mstr("COUNT", has_v),
                _mstr("count", has_v),
                nv_arr,
            )
            for st_p, st, k in (
                ("max", "MAX", "max_viol"),
                ("min", "MIN", "min_viol"),
                ("mean", "MEAN", "mean_viol"),
            ):
                _append_stat(
                    names,
                    arrays,
                    f"{st_p}_violation_of_{mname}",
                    _mstr(st, has_v),
                    _mstr("meters_per_second", has_v),
                    pa_f64_from_numpy(pa, d[k]),
                )
        _append_stat(names, arrays, mname, pa_bool_type, pa_bool_unit, pa_bool_from_seq(pa, d["compliant"]))
        spd_off, spd_vals, spd_mask = d["ts"]
        spd_ts_packed = (
            (spd_off, np.zeros(len(spd_vals), dtype=np.int64), spd_mask)
            if (not any_v and len(spd_vals) > 0 and bool(np.all(spd_vals == 0.0)))
            else d["ts"]
        )
        _append_ts(
            names,
            arrays,
            _cstr("over_speeding[meters_per_second]"),
            pa_shared_ts,
            pa_list_from_packed(pa, spd_ts_packed),
        )
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 13 & 14. ego_is_comfortable, ego_is_making_progress
    for cls, key in (
        (EgoIsComfortableStatistics, "ego_is_comfortable"),
        (EgoIsMakingProgressStatistics, "ego_is_making_progress"),
    ):
        bm = metrics_by_cls.get(cls)
        if bm is not None:
            d = raw_metrics[key]
            mname = bm.name
            names, arrays = _base_cols(
                mname,
                mname,
                bm.category,
                pa_f64_from_numpy(pa, d["score"]),
                _cstr(bm.metric_score_unit),
            )
            _append_stat(names, arrays, key, pa_bool_type, pa_bool_unit, pa_bool_from_seq(pa, d["val"]))
            _append_ts_none(names, arrays)
            tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 15. driving_direction_compliance
    dd_m = metrics_by_cls.get(DrivingDirectionComplianceStatistics)
    if dd_m is not None:
        d = raw_metrics["driving_direction_compliance"]
        mname = dd_m.name
        names, arrays = _base_cols(
            mname,
            mname,
            dd_m.category,
            pa_f64_from_numpy(pa, d["score"]),
            _cstr(dd_m.metric_score_unit),
        )
        _append_stat(
            names,
            arrays,
            f"{mname}_score",
            _cstr("VALUE"),
            _cstr("value"),
            pa_f64_from_numpy(pa, d["score"]),
        )
        _append_stat(
            names,
            arrays,
            f"min_progress_along_driving_direction_in_{dd_m._time_horizon}_second_interval",
            _cstr("MIN"),
            _cstr("meters"),
            pa_f64_from_numpy(pa, d["min_progress"]),
        )
        _append_ts(
            names,
            arrays,
            _cstr(f"progress_along_driving_direction_in_last_{dd_m._time_horizon}_seconds_[m]"),
            pa_shared_ts,
            pa_list_from_packed(pa, d["ts"]),
        )
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 16. ego_mean_speed
    ms_m = metrics_by_cls.get(EgoMeanSpeedStatistics)
    if ms_m is not None and "ego_mean_speed" in raw_metrics:
        d = raw_metrics["ego_mean_speed"]
        mname = ms_m.name
        names, arrays = _base_cols(mname, mname, ms_m.category, pa_null, pa_null)
        _append_stat(
            names,
            arrays,
            "ego_mean_speed_value",
            _cstr("VALUE"),
            _cstr("meters_per_second"),
            pa_f64_from_numpy(pa, d["val"]),
        )
        _append_ts_none(names, arrays)
        tables[mname] = pa.Table.from_arrays(arrays, names=names)

    # 17 & 18. ego_expert_L2_error, ego_expert_L2_error_with_yaw
    for cls, key, unit in (
        (EgoExpertL2ErrorStatistics, "ego_expert_L2_error", "meters"),
        (EgoExpertL2ErrorWithYawStatistics, "ego_expert_L2_error_with_yaw", "None"),
    ):
        lm = metrics_by_cls.get(cls)
        if lm is not None and key in raw_metrics:
            d = raw_metrics[key]
            mname = lm.name
            names, arrays = _base_cols(mname, mname, lm.category, pa_null, pa_null)
            pa_unit = _cstr(unit)
            for prefix, st, dkey in (("max", "MAX", "max"), ("avg", "MEAN", "mean"), ("p90", "P90", "p90")):
                _append_stat(
                    names,
                    arrays,
                    f"{prefix}_{mname}",
                    _cstr(st),
                    pa_unit,
                    pa_f64_from_numpy(pa, d[dkey]),
                )
            _append_ts(names, arrays, pa_unit, pa_shared_ts, pa_list_from_packed(pa, d["ts"]))
            tables[mname] = pa.Table.from_arrays(arrays, names=names)

    return tables


def _write_standalone_pickle_temp_files(
    save_dir: pathlib.Path,
    tables_by_metric: Dict[str, Any],
    scenario_names: List[str],
) -> None:
    """Write per-scenario ``*.pickle.temp`` files when ``execute_runners`` runs outside handoff context."""
    save_dir.mkdir(parents=True, exist_ok=True)
    # Convert each PyArrow Table into per-row record dicts matching MetricsEngine.write_to_files
    n = len(scenario_names)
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
        for i in range(n):
            rec: Dict[str, Any] = {}
            for cname, cvals in zip(col_names, py_cols):
                v = cvals[i]
                if cname in scalar_cols or cname.endswith("_stat_type"):
                    if v is not None or cname in scalar_cols:
                        rec[cname] = v
                else:
                    if cname.endswith(("_stat_unit", "_stat_value")):
                        # Omit absent optional stat columns on this scenario row
                        base = cname.rsplit("_stat_", 1)[0]
                        if f"{base}_stat_type" not in rec:
                            continue
                    rec[cname] = [v]
            per_scen[i].append(rec)

    for scen_name, recs in zip(scenario_names, per_scen):
        if recs:
            save_object_as_pickle(save_dir / (scen_name + JSON_FILE_EXTENSION), recs)


def try_fast_execute_nuplan_runners(
    runners: Sequence[Any],
    *,
    worker: Any,
    num_gpus: Optional[Any] = None,
    num_cpus: Optional[int] = None,
    exit_on_failure: bool = False,
    verbose: bool = False,
) -> Optional[List[RunnerReport]]:
    """Attempt GIL-free C++20 native batch execution for stock nuPlan closed-loop runners.

    Returns ``None`` on any unsupported runner/planner/controller/callback/metric or
    when ``NUPLAN_FAST=0`` / ``NUPLAN_FAST_CPP=0`` so ``execute_runners`` falls back cleanly.
    """
    del num_gpus, exit_on_failure, verbose
    if (
        not is_fast_enabled()
        or os.environ.get("NUPLAN_FAST_CPP", "1") == "0"
        or os.environ.get("NUPLAN_FAST_NATIVE_EVAL", "1") == "0"
    ):
        return None
    if not runners:
        return None

    cpp = get_fast_sim_cpp()
    run_batch_c = getattr(cpp, "run_native_eval_batch_c", None) if cpp is not None else None
    if run_batch_c is None:
        return None

    n_specs = len(runners)
    n_threads = _resolve_native_threads(worker, num_cpus, n_specs)
    if n_threads is None:
        return None

    # Validate every runner with strict exact-type & zero-override checks
    from nuplan.planning.simulation.simulation import Simulation

    specs_list: List[Tuple[Any, ...]] = []
    log_names: List[str] = []
    scenario_names: List[str] = []
    scenario_types: List[str] = []
    planner_names: List[str] = []

    shared_mcfg: Optional[Dict[str, Any]] = None
    shared_save_dir: Optional[pathlib.Path] = None
    shared_metrics_by_cls: Optional[Dict[type, Any]] = None
    shared_msig: Optional[Tuple[Any, ...]] = None

    for runner in runners:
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
        if type(planner) is not IDMPlanner or _has_callable_instance_override(planner):
            return None
        policy = getattr(planner, "_policy", None)
        if type(policy) is not IDMPolicy or _has_callable_instance_override(policy):
            return None
        if planner._initialized or planner._ego_token != "ego_token" or planner._red_light_token != "red_light":
            return None

        scenario = setup.scenario
        if type(scenario) is not NuPlanScenario or _has_callable_instance_override(scenario):
            return None
        log_file = getattr(scenario, "_log_file", None)
        if not isinstance(log_file, str) or is_s3_path(log_file) or not os.path.isfile(log_file):
            return None
        gpkg_path = _resolve_local_gpkg_path(scenario._map_root, scenario._map_version, scenario._map_name)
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
        q_lat = np.asarray(tracker._q_lateral, dtype=np.float64)
        q_lon = np.asarray(tracker._q_longitudinal, dtype=np.float64)
        r_lon = np.asarray(tracker._r_longitudinal, dtype=np.float64)
        r_lat = np.asarray(tracker._r_lateral, dtype=np.float64)
        if q_lat.shape != (3, 3) or q_lon.shape != (1, 1) or r_lon.shape != (1, 1) or r_lat.shape != (1, 1):
            return None
        if not np.all(q_lat - np.diag(np.diag(q_lat)) == 0.0):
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
        mres = _validate_and_extract_metrics_config(mc)
        if mres is None:
            return None
        mcfg, save_dir, metrics_by_cls = mres
        msig = _metric_schema_signature(mcfg, save_dir, metrics_by_cls)
        if shared_msig is None:
            shared_msig = msig
            shared_mcfg = mcfg
            shared_save_dir = save_dir
            shared_metrics_by_cls = metrics_by_cls
        elif msig != shared_msig:
            return None

        ext_info = scenario._scenario_extraction_info
        has_ext = ext_info is not None
        dur_s = float(ext_info.scenario_duration) if ext_info is not None else 0.0
        off_s = float(ext_info.extraction_offset) if ext_info is not None else 0.0
        sub_r = float(ext_info.subsample_ratio) if ext_info is not None else 1.0
        if has_ext and (sub_r <= 0.0 or dur_s < 0.0):
            return None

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
        pl_tuple = (
            float(policy._target_velocity),
            float(policy._min_gap_to_lead_agent),
            float(policy._headway_time),
            float(policy._accel_max),
            float(policy._decel_max),
            int(planner._planned_trajectory_samples),
            float(planner._planned_trajectory_sample_interval),
            float(planner._occupancy_map_radius),
        )
        ct_tuple = (
            float(tracker._q_longitudinal[0, 0]),
            float(tracker._r_longitudinal[0, 0]),
            float(q_lat[0, 0]),
            float(q_lat[1, 1]),
            float(q_lat[2, 2]),
            float(tracker._r_lateral[0, 0]),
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
        specs_list.append(
            (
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
                pl_tuple,
                ct_tuple,
                ia_tuple,
            )
        )

    assert shared_mcfg is not None
    assert shared_metrics_by_cls is not None

    math_exact = is_exact_math_mode()
    # Overlap one-time PyArrow import (~160ms) with the GIL-free C++ evaluation pass.
    pa_warmup_thr: Optional[threading.Thread] = None
    if shared_mcfg["compute_metrics"] and "pyarrow.parquet" not in sys.modules:

        def _warmup_pyarrow() -> None:
            try:
                import pyarrow  # noqa: F401
                import pyarrow.parquet  # noqa: F401
            except Exception:
                pass

        pa_warmup_thr = threading.Thread(target=_warmup_pyarrow, daemon=True)
        pa_warmup_thr.start()
    try:
        res = run_batch_c(specs_list, shared_mcfg, math_exact, n_threads)
    finally:
        if pa_warmup_thr is not None:
            pa_warmup_thr.join()
    if not res or not res.get("ok", False):
        logger.debug("Native C++ eval batch declined (%s); falling back to Python worker pool.", res.get("error"))
        return None

    if not res.get("all_succeeded", False):
        # Defer any failure (even with exit_on_failure=True) to Layer A so edge cases either
        # recover in Python or emit exact upstream tracebacks and surviving partial metrics.
        return None

    raw_metrics = res.get("metrics")
    if shared_mcfg["compute_metrics"] and shared_save_dir is not None and raw_metrics is not None:
        tables = _build_all_metric_tables(
            raw_metrics,
            shared_metrics_by_cls,
            log_names,
            scenario_names,
            scenario_types,
            planner_names,
        )
        if is_metric_file_handoff_active(shared_save_dir):
            submit_metric_file_tables(shared_save_dir, tables)
        else:
            _write_standalone_pickle_temp_files(shared_save_dir, tables, scenario_names)

    reports: List[RunnerReport] = []
    for i, rep_tuple in enumerate(res["reports"]):
        ok_flag, err_msg, t_start, t_end = rep_tuple
        elapsed = max(0.0, float(t_end) - float(t_start))
        reports.append(
            RunnerReport(
                succeeded=bool(ok_flag),
                error_message=None if ok_flag else str(err_msg),
                start_time=float(t_start),
                end_time=float(t_end),
                planner_report=PlannerReport(compute_trajectory_runtimes=[elapsed]),
                scenario_name=scenario_names[i],
                planner_name=planner_names[i],
                log_name=log_names[i],
            )
        )
    return reports
