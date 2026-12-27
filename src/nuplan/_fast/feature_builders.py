"""C++20 GIL-free fast paths for stock nuPlan ML feature builders.

Accelerates custom model evaluation (``MLPlanner`` and any custom planner using
``VectorSetMapFeatureBuilder``, ``VectorMapFeatureBuilder``, ``AgentsFeatureBuilder``,
``GenericAgentsFeatureBuilder``, or ``RasterFeatureBuilder``):
  - VectorSetMap & VectorMap: queries preloaded CoW C++20 ``NativeCityMap`` directly
    with zero GeoPandas/Shapely/PyTorch list-of-tensor churn.
  - Agents & GenericAgents: reads C++20 ``NativeExternalDbGroup`` (or ``interPlanX``
    ``NativeSimSession``) frame buffers directly without materializing Python ``Agent``
    objects, AND performs ego-relative UTM subtraction in ``float64`` before casting to
    ``float32`` (eliminating up to 0.25 m of upstream float32 UTM quantization error).
  - Raster: queries C++20 ``NativeCityMap`` + zero-copy agent boxes in ``float64``
    (zero ``deepcopy``, zero ``Rotation.from_euler`` float32 error, cached ``ego_raster``).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw
from nuplan._fast.native_map_api import LAYER_TO_CODE, resolve_native_gpkg_path
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.planning.scenario_builder.scenario_utils import sample_indices_with_time_horizon
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

_OBJ_TYPE_TO_CODE: Dict[TrackedObjectType, int] = {
    TrackedObjectType.VEHICLE: 0,
    TrackedObjectType.PEDESTRIAN: 1,
    TrackedObjectType.BICYCLE: 2,
    TrackedObjectType.TRAFFIC_CONE: 3,
    TrackedObjectType.BARRIER: 4,
    TrackedObjectType.CZONE_SIGN: 5,
    TrackedObjectType.GENERIC_OBJECT: 6,
    TrackedObjectType.EGO: 7,
}


def _cpp_features_enabled() -> Optional[Any]:
    if not is_fast_enabled() or os.environ.get("NUPLAN_FAST_CPP", "1") == "0":
        return None
    cpp = get_fast_sim_cpp_raw()
    if cpp is None or not hasattr(cpp, "extract_vector_set_map_c"):
        return None
    return cpp


def _parse_int_fids(raw_ids: Optional[Sequence[Any]]) -> Optional[List[int]]:
    if not raw_ids:
        return []
    out: List[int] = []
    try:
        for item in raw_ids:
            out.append(int(item))
    except (TypeError, ValueError):
        return None
    return out


_SUPPORTED_VSM_FEATURES = frozenset(
    {"LANE", "LEFT_BOUNDARY", "RIGHT_BOUNDARY", "STOP_LINE", "CROSSWALK", "ROUTE_LANES"}
)


def _parse_tl_data(tl_data: Sequence[Any]) -> Optional[Tuple[List[int], List[int]]]:
    if not isinstance(tl_data, (list, tuple)):
        return None
    if not tl_data:
        return [], []
    fids: List[int] = []
    statuses: List[int] = []
    try:
        for item in tl_data:
            fids.append(int(item.lane_connector_id))
            st = item.status
            statuses.append(int(st.value) if hasattr(st, "value") else int(st))
    except (AttributeError, TypeError, ValueError):
        return None
    return fids, statuses


def _pack_ego_states_f64(ego_states: Sequence[EgoState], cpp: Optional[Any] = None) -> Tuple[np.ndarray, np.ndarray]:
    if cpp is not None:
        pack_fn = getattr(cpp, "pack_ego_states_f64_c", None)
        if pack_fn is not None:
            res = pack_fn(ego_states, is_exact_math_mode())
            if res is not None:
                return res
    n = len(ego_states)
    ego_f64 = np.empty((n, 7), dtype=np.float64)
    ts_i64 = np.empty(n, dtype=np.int64)
    for i, st in enumerate(ego_states):
        ra = st.rear_axle
        dcs = st.dynamic_car_state
        vel = dcs.rear_axle_velocity_2d
        acc = dcs.rear_axle_acceleration_2d
        ego_f64[i, 0] = ra.x
        ego_f64[i, 1] = ra.y
        ego_f64[i, 2] = ra.heading
        ego_f64[i, 3] = vel.x
        ego_f64[i, 4] = vel.y
        ego_f64[i, 5] = acc.x
        ego_f64[i, 6] = acc.y
        ts_i64[i] = st.time_point.time_us
    return ego_f64, ts_i64


# ---------------------------------------------------------------------------
# 1. VectorSetMapFeatureBuilder C++20 fast path
# ---------------------------------------------------------------------------
def fast_build_vector_set_map(
    builder: Any,
    anchor_state: StateSE2,
    map_api: Any,
    route_roadblock_ids: Optional[Sequence[Any]],
    traffic_light_data: Sequence[Any],
) -> Optional[Any]:
    cpp = _cpp_features_enabled()
    if cpp is None:
        return None
    interp = str(builder.interpolation_method)
    if interp not in ("linear", "area"):
        return None
    feats = list(builder.map_features)
    if any(fn not in _SUPPORTED_VSM_FEATURES for fn in feats):
        return None
    gpkg_path = resolve_native_gpkg_path(map_api)
    if gpkg_path is None:
        return None
    route_fids = _parse_int_fids(route_roadblock_ids)
    if route_fids is None:
        return None
    parsed_tl = _parse_tl_data(traffic_light_data)
    if parsed_tl is None:
        return None
    tl_fids, tl_statuses = parsed_tl

    res = cpp.extract_vector_set_map_c(
        gpkg_path,
        float(anchor_state.x),
        float(anchor_state.y),
        float(anchor_state.heading),
        float(builder.radius),
        feats,
        builder.max_elements,
        builder.max_points,
        interp,
        route_fids,
        tl_fids,
        tl_statuses,
        1,
    )
    if res is None:
        return None
    coords_d, tl_d, avails_d = res
    from nuplan.planning.training.preprocessing.features.vector_set_map import VectorSetMap

    if feats and all(builder.max_elements[fn] > 0 and builder.max_points[fn] > 0 for fn in feats):
        obj = object.__new__(VectorSetMap)
        obj.coords = coords_d
        obj.traffic_light_data = tl_d
        obj.availabilities = avails_d
        return obj
    return VectorSetMap(coords=coords_d, traffic_light_data=tl_d, availabilities=avails_d)


# ---------------------------------------------------------------------------
# 2. VectorMapFeatureBuilder C++20 fast path
# ---------------------------------------------------------------------------
def fast_build_vector_map(
    builder: Any,
    anchor_state: StateSE2,
    map_api: Any,
    route_roadblock_ids: Optional[Sequence[Any]],
    traffic_light_data: Sequence[Any],
) -> Optional[Any]:
    cpp = _cpp_features_enabled()
    if cpp is None or not hasattr(cpp, "extract_vector_map_c"):
        return None
    raw_scales = builder._connection_scales
    if raw_scales is not None:
        scales = list(raw_scales)
        if not scales:
            return None
    else:
        scales = []
    gpkg_path = resolve_native_gpkg_path(map_api)
    if gpkg_path is None:
        return None
    route_fids = _parse_int_fids(route_roadblock_ids)
    if route_fids is None:
        return None
    parsed_tl = _parse_tl_data(traffic_light_data)
    if parsed_tl is None:
        return None
    tl_fids, tl_statuses = parsed_tl

    res = cpp.extract_vector_map_c(
        gpkg_path,
        float(anchor_state.x),
        float(anchor_state.y),
        float(anchor_state.heading),
        float(builder._radius),
        route_fids,
        tl_fids,
        tl_statuses,
        scales,
        1,
    )
    if res is None:
        return None
    coords, groupings, ms_conns, on_route, tl_arr = res
    from nuplan.planning.training.preprocessing.features.vector_map import VectorMap

    obj = object.__new__(VectorMap)
    obj.coords = [coords]
    obj.lane_groupings = [groupings]
    obj.multi_scale_connections = [ms_conns]
    obj.on_route_status = [on_route]
    obj.traffic_light_data = [tl_arr]
    return obj


# ---------------------------------------------------------------------------
# 3. AgentsFeatureBuilder & GenericAgentsFeatureBuilder C++20 fast path
# ---------------------------------------------------------------------------
def _extract_agents_core_from_obs_list(
    cpp: Any,
    sampled_ego_states: Sequence[EgoState],
    timestamps_i64: np.ndarray,
    sampled_obs: Sequence[Any],
    want_type_enums: Sequence[TrackedObjectType],
    *,
    generic_mode: bool,
) -> Optional[Tuple[np.ndarray, List[np.ndarray]]]:
    n_frames = len(sampled_ego_states)
    if n_frames < 3 or len(sampled_obs) != n_frames:
        return None

    want_codes: List[int] = []
    for ot in want_type_enums:
        code = _OBJ_TYPE_TO_CODE.get(ot)
        if code is None:
            return None
        want_codes.append(code)

    ego_f64, ego_ts = _pack_ego_states_f64(sampled_ego_states, cpp)
    ts_use = timestamps_i64 if timestamps_i64 is not None else ego_ts
    math_exact = is_exact_math_mode()

    # Fast Path A: nuplan-devkitX _NativeDetectionsTracks (ZERO Python TrackedObjects materialization!)
    obs0 = sampled_obs[0]
    grp0 = getattr(obs0, "_group", None)
    if grp0 is not None and hasattr(grp0, "extract_agents_features"):
        idx0 = getattr(obs0, "_idx", None)
        if idx0 is not None and all(
            getattr(o, "_group", None) is grp0
            and getattr(o, "_idx", None) == idx0
            and getattr(o, "_materialized", None) is None
            for o in sampled_obs
        ):
            is_past_flags = [1 if o._is_past else 0 for o in sampled_obs]
            frame_indices = [int(o._frame_idx) for o in sampled_obs]
            return grp0.extract_agents_features(
                int(idx0),
                ego_f64,
                ts_use,
                is_past_flags,
                frame_indices,
                want_codes,
                generic_mode,
                math_exact,
            )

    # Fast Path B: interPlanX _LazyDetectionsTracks / _WorkerLazyDetectionsTracks (ZERO Python Agent materialization!)
    icpp0 = getattr(obs0, "_cpp", None)
    icap0 = getattr(obs0, "_cap", None)
    if (
        icpp0 is not None
        and icap0 is not None
        and hasattr(icpp0, "session_export_obs_frames_raw")
        and all(getattr(o, "_cpp", None) is icpp0 and getattr(o, "_cap", None) is icap0 for o in sampled_obs)
    ):
        frame_specs = [(int(o._frame_kind), int(o._frame_idx)) for o in sampled_obs]
        total_m, b_off, b_ot, b_tlo, b_thi, b_box = icpp0.session_export_obs_frames_raw(icap0, frame_specs)
        offsets_arr = np.frombuffer(b_off, dtype=np.int32)
        otypes_arr = np.frombuffer(b_ot, dtype=np.uint8)
        tlo_arr = np.frombuffer(b_tlo, dtype=np.uint64)
        thi_arr = np.frombuffer(b_thi, dtype=np.uint64)
        boxes_arr = (
            np.frombuffer(b_box, dtype=np.float64).reshape(int(total_m), 7)
            if total_m > 0
            else np.empty((0, 7), dtype=np.float64)
        )
        return cpp.extract_agents_features_raw_c(
            ego_f64,
            ts_use,
            offsets_arr,
            otypes_arr,
            tlo_arr,
            thi_arr,
            boxes_arr,
            want_codes,
            generic_mode,
            math_exact,
        )

    # Fast Path C: General DetectionsTracks / TrackedObjects -> flat C++20 float64 path
    # (Avoids PyTorch tensor-list churn AND eliminates upstream float32 UTM truncation!)
    tok_to_id: Dict[str, int] = {}
    offsets_list: List[int] = [0]
    otypes_list: List[int] = []
    tlo_list: List[int] = []
    boxes_rows: List[Tuple[float, float, float, float, float, float, float]] = []

    for obs in sampled_obs:
        tos = obs.tracked_objects if isinstance(obs, DetectionsTracks) else obs
        for ot, code in zip(want_type_enums, want_codes):
            for ag in tos.get_tracked_objects_of_type(ot):
                tok = ag.track_token
                tid = tok_to_id.get(tok)
                if tid is None:
                    tid = len(tok_to_id)
                    tok_to_id[tok] = tid
                otypes_list.append(code)
                tlo_list.append(tid)
                c = ag.center
                v = ag.velocity
                b = ag.box
                boxes_rows.append((c.x, c.y, c.heading, v.x, v.y, b.width, b.length))
        offsets_list.append(len(otypes_list))

    m = len(otypes_list)
    offsets_arr = np.asarray(offsets_list, dtype=np.int32)
    otypes_arr = np.asarray(otypes_list, dtype=np.uint8)
    tlo_arr = np.asarray(tlo_list, dtype=np.uint64)
    thi_arr = np.zeros(m, dtype=np.uint64)
    boxes_arr = np.asarray(boxes_rows, dtype=np.float64).reshape(m, 7) if m > 0 else np.empty((0, 7), dtype=np.float64)

    return cpp.extract_agents_features_raw_c(
        ego_f64,
        ts_use,
        offsets_arr,
        otypes_arr,
        tlo_arr,
        thi_arr,
        boxes_arr,
        want_codes,
        generic_mode,
        math_exact,
    )


def fast_build_agents_from_simulation(
    builder: Any,
    current_input: Any,
    *,
    generic_mode: bool = False,
) -> Optional[Any]:
    cpp = _cpp_features_enabled()
    if cpp is None:
        return None

    history = current_input.history
    obs_buf = getattr(history, "_observations_buffer", None)
    ego_buf = getattr(history, "_ego_state_buffer", None)
    if obs_buf is None or ego_buf is None:
        obs_buf = history.observations
        ego_buf = history.ego_states
    if not obs_buf or not isinstance(obs_buf[0], DetectionsTracks):
        return None
    sample_interval = history.sample_interval
    if not sample_interval:
        return None

    present_ego_state = ego_buf[-1]
    present_observation = obs_buf[-1]
    n_past = len(obs_buf) - 1
    si_key = (builder.num_past_poses, builder.past_time_horizon, sample_interval)
    si_cache = getattr(builder, "_fast_sample_indices_cache", None)
    if si_cache is not None and si_cache[0] == si_key:
        pos_indices = si_cache[1]
    else:
        indices = sample_indices_with_time_horizon(
            builder.num_past_poses, builder.past_time_horizon, sample_interval
        )
        pos_indices = tuple(reversed(indices))
        builder._fast_sample_indices_cache = (si_key, pos_indices)
    if n_past <= 0 or (pos_indices and max(pos_indices) > n_past):
        return None
    sampled_obs = [obs_buf[n_past - idx] for idx in pos_indices]
    sampled_ego = [ego_buf[n_past - idx] for idx in pos_indices]
    sampled_obs.append(present_observation)
    sampled_ego.append(present_ego_state)

    if generic_mode:
        want_enums = [TrackedObjectType[name] for name in builder.agent_features]
    else:
        want_enums = [builder.object_type]

    res = _extract_agents_core_from_obs_list(
        cpp, sampled_ego, None, sampled_obs, want_enums, generic_mode=generic_mode  # type: ignore[arg-type]
    )
    if res is None:
        return None
    ego_arr, agents_list = res
    if generic_mode:
        from nuplan.planning.training.preprocessing.features.generic_agents import GenericAgents

        agents_dict = {name: [arr] for name, arr in zip(builder.agent_features, agents_list)}
        if "EGO" not in agents_dict:
            obj = object.__new__(GenericAgents)
            obj.ego = [ego_arr]
            obj.agents = agents_dict
            return obj
        return GenericAgents(ego=[ego_arr], agents=agents_dict)
    from nuplan.planning.training.preprocessing.features.agents import Agents

    obj_a = object.__new__(Agents)
    obj_a.ego = [ego_arr]
    obj_a.agents = [agents_list[0]]
    return obj_a


def fast_build_agents_from_scenario(
    builder: Any,
    scenario: Any,
    *,
    generic_mode: bool = False,
) -> Optional[Any]:
    cpp = _cpp_features_enabled()
    if cpp is None:
        return None

    anchor_ego = scenario.initial_ego_state
    past_ego = list(
        scenario.get_ego_past_trajectory(
            iteration=0, num_samples=builder.num_past_poses, time_horizon=builder.past_time_horizon
        )
    )
    sampled_ego = past_ego + [anchor_ego]
    past_ts = list(
        scenario.get_past_timestamps(
            iteration=0, num_samples=builder.num_past_poses, time_horizon=builder.past_time_horizon
        )
    ) + [scenario.start_time]
    ts_i64 = np.asarray([t.time_us for t in past_ts], dtype=np.int64)

    present_obs = scenario.initial_tracked_objects
    past_obs = list(
        scenario.get_past_tracked_objects(
            iteration=0, time_horizon=builder.past_time_horizon, num_samples=builder.num_past_poses
        )
    )
    sampled_obs = past_obs + [present_obs]
    if len(sampled_ego) != len(sampled_obs) or len(sampled_obs) <= 2:
        return None

    if generic_mode:
        want_enums = [TrackedObjectType[name] for name in builder.agent_features]
    else:
        want_enums = [builder.object_type]

    res = _extract_agents_core_from_obs_list(
        cpp, sampled_ego, ts_i64, sampled_obs, want_enums, generic_mode=generic_mode
    )
    if res is None:
        return None
    ego_arr, agents_list = res
    if generic_mode:
        from nuplan.planning.training.preprocessing.features.generic_agents import GenericAgents

        agents_dict = {name: [arr] for name, arr in zip(builder.agent_features, agents_list)}
        return GenericAgents(ego=[ego_arr], agents=agents_dict)
    from nuplan.planning.training.preprocessing.features.agents import Agents

    return Agents(ego=[ego_arr], agents=[agents_list[0]])


# ---------------------------------------------------------------------------
# 4. RasterFeatureBuilder C++20 fast path
# ---------------------------------------------------------------------------
def fast_build_raster(
    builder: Any,
    ego_state: EgoState,
    detections: DetectionsTracks,
    map_api: Any,
) -> Optional[Any]:
    cpp = _cpp_features_enabled()
    if cpp is None or not hasattr(cpp, "extract_raster_map_primitives_c"):
        return None
    gpkg_path = resolve_native_gpkg_path(map_api)
    if gpkg_path is None:
        return None

    x_range = builder.x_range
    y_range = builder.y_range
    if (x_range[1] - x_range[0]) != (y_range[1] - y_range[0]):
        return None

    mf_items = tuple(builder.map_features.items())
    lc_cache = getattr(builder, "_fast_raster_layers_cache", None)
    if lc_cache is not None and lc_cache[0] == mf_items:
        layer_codes, layer_colors = lc_cache[1], lc_cache[2]
    else:
        layer_codes = []
        layer_colors = []
        try:
            for fname, fcolor in mf_items:
                code = LAYER_TO_CODE.get(SemanticMapLayer[fname])
                if code is None:
                    return None
                layer_codes.append(code)
                layer_colors.append(float(fcolor))
        except KeyError:
            return None
        builder._fast_raster_layers_cache = (mf_items, layer_codes, layer_colors)

    width, height = builder.raster_shape
    if 4 != builder.num_input_channels:
        raise RuntimeError(
            f"Invalid raster numpy array. Expected {builder.num_input_channels} channels, got 4 "
            f"Shape is ({width}, {height}, 4)"
        )

    resolution = float(builder.target_pixel_size)
    center = ego_state.center
    ra = ego_state.rear_axle
    xmin, xmax = float(x_range[0]), float(x_range[1])
    ymin, ymax = float(y_range[0]), float(y_range[1])
    thickness = int(builder.baseline_path_thickness)

    from nuplan.planning.training.preprocessing.features.raster import Raster

    # Direct single-call GIL-free C++20 4-channel rasterizer (eliminates OpenCV ThickLine 4000-seg loop!)
    if os.environ.get("NUPLAN_FAST_RASTER_CV2", "0") != "1" and hasattr(cpp, "render_raster_raw_c"):
        grp = getattr(detections, "_group", None)
        icpp = getattr(detections, "_cpp", None)
        icap = getattr(detections, "_cap", None)
        if (
            grp is not None
            and getattr(detections, "_materialized", None) is None
            and hasattr(grp, "render_raster")
        ):
            collated = grp.render_raster(
                int(detections._idx),
                bool(detections._is_past),
                int(detections._frame_idx),
                gpkg_path,
                float(center.x),
                float(center.y),
                float(center.heading),
                float(ra.x),
                float(ra.y),
                float(ra.heading),
                layer_codes,
                layer_colors,
                xmin,
                xmax,
                ymin,
                ymax,
                int(width),
                int(height),
                resolution,
                thickness,
                float(builder.ego_longitudinal_offset),
                int(builder.ego_width_pixels),
                int(builder.ego_front_length_pixels),
                int(builder.ego_rear_length_pixels),
            )
            if collated is not None:
                r_obj = object.__new__(Raster)
                r_obj.data = cast(Any, collated)
                r_obj.num_map_channels = 2
                r_obj.ego_agent_sep_channel_num = 1
                return r_obj
        else:
            if icpp is not None and icap is not None and hasattr(icpp, "session_export_single_obs_boxes_raw"):
                n_ob, b_box = icpp.session_export_single_obs_boxes_raw(
                    icap, int(detections._frame_kind), int(detections._frame_idx)
                )
                boxes_f64 = (
                    np.frombuffer(b_box, dtype=np.float64).reshape(int(n_ob), 5)
                    if n_ob > 0
                    else np.empty((0, 5), dtype=np.float64)
                )
            else:
                objs = detections.tracked_objects.tracked_objects
                n_ob = len(objs)
                if n_ob > 0:
                    boxes_f64 = np.empty((n_ob, 5), dtype=np.float64)
                    for i, ob in enumerate(objs):
                        c = ob.center
                        b = ob.box
                        boxes_f64[i, 0] = c.x
                        boxes_f64[i, 1] = c.y
                        boxes_f64[i, 2] = c.heading
                        boxes_f64[i, 3] = b.width
                        boxes_f64[i, 4] = b.length
                else:
                    boxes_f64 = np.empty((0, 5), dtype=np.float64)
            collated = cpp.render_raster_raw_c(
                gpkg_path,
                float(center.x),
                float(center.y),
                float(center.heading),
                float(ra.x),
                float(ra.y),
                float(ra.heading),
                layer_codes,
                layer_colors,
                xmin,
                xmax,
                ymin,
                ymax,
                int(width),
                int(height),
                resolution,
                thickness,
                float(builder.ego_longitudinal_offset),
                int(builder.ego_width_pixels),
                int(builder.ego_front_length_pixels),
                int(builder.ego_rear_length_pixels),
                boxes_f64,
                1,
            )
            if collated is not None:
                r_obj = object.__new__(Raster)
                r_obj.data = cast(Any, collated)
                r_obj.num_map_channels = 2
                r_obj.ego_agent_sep_channel_num = 1
                return r_obj

    import cv2

    radius = (x_range[1] - x_range[0]) * 0.5

    # 1. Single GIL-free C++20 call for ALL roadmap polygons AND baseline paths (float64 transforms!)
    prims = cpp.extract_raster_map_primitives_c(
        gpkg_path,
        float(center.x),
        float(center.y),
        float(center.heading),
        layer_codes,
        float(radius),
        resolution,
        12,
        13,
        True,
        1,
    )
    if prims is None:
        return None
    poly_layers, bl_lanes_pack, bl_lcs_pack = prims

    # 2. Draw roadmap_raster
    roadmap_raster = np.zeros((width, height), dtype=np.float32)
    for (coords_i32, offsets_i32), color in zip(poly_layers, layer_colors):
        n_polys = len(offsets_i32) - 1
        if n_polys <= 0:
            continue
        offs = offsets_i32.tolist()
        for i in range(n_polys):
            a = offs[i]
            b = offs[i + 1]
            if b > a:
                cv2.fillPoly(roadmap_raster, [coords_i32[a:b]], color=color, shift=12, lineType=cv2.LINE_AA)

    # 3. Draw baseline_paths_raster
    baseline_raster = np.zeros((width, height), dtype=np.float32)
    thickness = int(builder.baseline_path_thickness)
    for bl_pack in (bl_lanes_pack, bl_lcs_pack):
        if bl_pack is None:
            continue
        (coords_i32, offsets_i32), _fids = bl_pack
        n_lines = len(offsets_i32) - 1
        if n_lines <= 0:
            continue
        offs = offsets_i32.tolist()
        for i in range(n_lines):
            a = offs[i]
            b = offs[i + 1]
            if b > a:
                cv2.polylines(
                    baseline_raster,
                    [coords_i32[a:b]],
                    isClosed=False,
                    color=1,
                    thickness=thickness,
                    shift=13,
                    lineType=cv2.LINE_AA,
                )

    # 4. Draw agents_raster (ZERO deepcopy! Zero-copy C++20 quads when backed by NativeExternalDbGroup / interPlanX!)
    ra = ego_state.rear_axle
    xmin, xmax = float(x_range[0]), float(x_range[1])
    ymin, ymax = float(y_range[0]), float(y_range[1])

    grp = getattr(detections, "_group", None)
    icpp = getattr(detections, "_cpp", None)
    icap = getattr(detections, "_cap", None)
    if (
        grp is not None
        and getattr(detections, "_materialized", None) is None
        and hasattr(grp, "extract_raster_agents_quads")
    ):
        quads = grp.extract_raster_agents_quads(
            int(detections._idx),
            bool(detections._is_past),
            int(detections._frame_idx),
            float(ra.x),
            float(ra.y),
            float(ra.heading),
            xmin,
            xmax,
            ymin,
            ymax,
            int(width),
            int(height),
            9,
        )
    elif icpp is not None and icap is not None and hasattr(icpp, "session_export_single_obs_boxes_raw"):
        n_ob, b_box = icpp.session_export_single_obs_boxes_raw(
            icap, int(detections._frame_kind), int(detections._frame_idx)
        )
        if n_ob > 0:
            boxes_f64 = np.frombuffer(b_box, dtype=np.float64).reshape(int(n_ob), 5)
            quads = cpp.extract_raster_agents_quads_raw_c(
                float(ra.x),
                float(ra.y),
                float(ra.heading),
                xmin,
                xmax,
                ymin,
                ymax,
                int(width),
                int(height),
                9,
                boxes_f64,
            )
        else:
            quads = np.empty((0, 4, 2), dtype=np.int32)
    else:
        objs = detections.tracked_objects.tracked_objects
        n_ob = len(objs)
        if n_ob > 0:
            boxes_f64 = np.empty((n_ob, 5), dtype=np.float64)
            for i, ob in enumerate(objs):
                c = ob.center
                b = ob.box
                boxes_f64[i, 0] = c.x
                boxes_f64[i, 1] = c.y
                boxes_f64[i, 2] = c.heading
                boxes_f64[i, 3] = b.width
                boxes_f64[i, 4] = b.length
            quads = cpp.extract_raster_agents_quads_raw_c(
                float(ra.x),
                float(ra.y),
                float(ra.heading),
                xmin,
                xmax,
                ymin,
                ymax,
                int(width),
                int(height),
                9,
                boxes_f64,
            )
        else:
            quads = np.empty((0, 4, 2), dtype=np.int32)

    agents_raster = np.zeros((width, height), dtype=np.float32)
    n_quads = len(quads)
    for i in range(n_quads):
        cv2.fillPoly(agents_raster, quads[i : i + 1], color=1.0, shift=9, lineType=cv2.LINE_AA)

    # 5. Cached constant ego_raster
    ego_cache_key = (
        builder.raster_shape,
        builder.ego_longitudinal_offset,
        builder.ego_width_pixels,
        builder.ego_front_length_pixels,
        builder.ego_rear_length_pixels,
    )
    ego_cached = getattr(builder, "_fast_ego_raster_cache", None)
    if ego_cached is not None and ego_cached[0] == ego_cache_key:
        ego_raster = ego_cached[1]
    else:
        ego_raster = np.zeros((width, height), dtype=np.float32)
        map_x_center = int(height * 0.5)
        map_y_center = int(width * (0.5 + builder.ego_longitudinal_offset))
        ego_top_left = (map_x_center - builder.ego_width_pixels // 2, map_y_center - builder.ego_front_length_pixels)
        ego_bottom_right = (map_x_center + builder.ego_width_pixels // 2, map_y_center + builder.ego_rear_length_pixels)
        cv2.rectangle(ego_raster, ego_top_left, ego_bottom_right, 1, -1)
        builder._fast_ego_raster_cache = (ego_cache_key, ego_raster)

    if 4 != builder.num_input_channels:
        raise RuntimeError(
            f"Invalid raster numpy array. Expected {builder.num_input_channels} channels, got 4 "
            f"Shape is ({width}, {height}, 4)"
        )

    collated = np.empty((width, height, 4), dtype=np.float32)
    collated[:, :, 0] = ego_raster
    collated[:, :, 1] = agents_raster[::-1]
    collated[:, :, 2] = roadmap_raster[::-1]
    collated[:, :, 3] = baseline_raster[::-1]
    return Raster(data=cast(Any, collated))
