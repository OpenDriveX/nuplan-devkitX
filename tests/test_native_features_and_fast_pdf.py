"""Comprehensive unit, parity, precision, and edge-case tests for Wave A–C custom-model acceleration.

Covers:
  1. C++20 CityUtmProjector + _NativeBackedNuPlanMap parity vs stock NuPlanMap on authentic EPSG:4326 GPKG.
  2. C++20 Agents / GenericAgents feature extractor: float64 UTM precision (proving <1e-5 m error vs
     upstream's ~0.1–0.25 m float32 truncation), exact column layout (length=6, width=7), 0-agent edge
     case, reverse padding for missing agents, yaw unwrapping across +/-pi, math_exact vs default yaw rate,
     and non-monotonic timestamp error handling.
  3. C++20 VectorSetMap (linear + area), VectorMap (multi-scale [1, 2, 4]), and direct 4-channel Raster
     renderer (ego/agents/roadmap/baseline, 0 agents, painter's order, fused flip).
  4. Analytical 5-tap Savitzky-Golay in MLPlanner _transform_predictions_to_arrays_fast vs SciPy reference.
  5. MetricSummaryCallback lazy import (zero eager matplotlib/pandas), compressed vector PDF 1.4 validity,
     edge cases (NaN, all-NaN, booleans, counts, empty dir, multi-page >16 metrics), and NUPLAN_FAST_PDF=0
     / NUPLAN_FAST=0 Matplotlib fallback.
  6. Torch-guarded end-to-end feature builder parity + Raster no-torchvision to_feature_tensor() & collate().
"""

from __future__ import annotations

import json
import math
import sqlite3
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Any, List, Tuple

import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shapely.geometry import LineString, Polygon

from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw
from nuplan._fast.native_map_api import (
    clear_native_backed_map_api_cache,
    get_native_backed_map_api,
)
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, StopLineType
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    _transform_predictions_to_arrays_fast,
    transform_predictions_to_states,
)


def _write_epsg4326_gpkg(root: Path) -> Tuple[Path, Path, str, str, float, float]:
    """Create an authentic EPSG:4326 GeoPackage with EPSG:32611 (Las Vegas UTM 11N) projection."""
    map_name = "synth-vegas-4326"
    map_version = "1.0"
    map_root = root / "maps"
    map_dir = map_root / map_name / map_version
    map_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = map_dir / "map.gpkg"

    x0, y0 = 664000.0, 3997200.0
    lane_w = 3.7
    rb_len = 50.0
    conn_len = 16.0
    n_rbs = 2
    n_lanes = 2

    lane_rows, bl_rows, bnd_rows, rb_rows = [], [], [], []
    lc_rows, lc_poly_rows, rbc_rows, inter_rows, stop_rows = [], [], [], [], []
    road_seg_rows, cw_rows, wk_rows, cp_rows = [], [], [], []

    bl_id = 10000
    bnd_id = 20000
    cur_x = x0
    for rbi in range(n_rbs):
        rb_fid = 5000 + rbi
        xs = np.linspace(cur_x, cur_x + rb_len, 16)
        for li in range(n_lanes):
            lfid = 1000 + rbi * 10 + li
            yc = y0 + (n_lanes - 1 - li) * lane_w
            ys = np.full_like(xs, yc)
            ls = LineString(np.column_stack([xs, ys]))
            poly = LineString([(cur_x - 0.05, yc), (cur_x + rb_len + 0.05, yc)]).buffer(lane_w * 0.5, cap_style=2)
            lb, rb = bnd_id, bnd_id + 1
            bnd_id += 2
            bnd_rows.append(
                {"fid": lb, "boundary_fid": lb, "geometry": LineString(np.column_stack([xs, ys + lane_w * 0.5]))}
            )
            bnd_rows.append(
                {"fid": rb, "boundary_fid": rb, "geometry": LineString(np.column_stack([xs, ys - lane_w * 0.5]))}
            )
            lane_rows.append(
                {
                    "fid": lfid,
                    "lane_fid": lfid,
                    "lane_group_fid": rb_fid,
                    "lane_index": li + 1,
                    "left_boundary_fid": lb,
                    "right_boundary_fid": rb,
                    "speed_limit_mps": 13.4,
                    "geometry": poly,
                }
            )
            bl_rows.append({"fid": bl_id, "lane_fid": float(lfid), "lane_connector_fid": np.nan, "geometry": ls})
            bl_id += 1
        rb_poly = LineString([(cur_x - 0.05, y0 + 0.5 * lane_w), (cur_x + rb_len + 0.05, y0 + 0.5 * lane_w)]).buffer(
            n_lanes * lane_w * 0.5 + 1.0, cap_style=2
        )
        rb_rows.append({"fid": rb_fid, "geometry": rb_poly})
        road_seg_rows.append({"fid": 7000 + rbi, "geometry": rb_poly})

        if rbi < n_rbs - 1:
            rbc_fid = 6000 + rbi
            cx0, cx1 = cur_x + rb_len, cur_x + rb_len + conn_len
            cxs = np.linspace(cx0, cx1, 8)
            c_poly = LineString([(cx0, y0 + 0.5 * lane_w), (cx1, y0 + 0.5 * lane_w)]).buffer(
                n_lanes * lane_w * 0.5 + 1.0, cap_style=2
            )
            inter_rows.append({"fid": 9000 + rbi, "geometry": c_poly})
            rbc_rows.append(
                {
                    "fid": rbc_fid,
                    "from_lane_group_fid": rb_fid,
                    "to_lane_group_fid": 5000 + rbi + 1,
                    "intersection_fid": 9000 + rbi,
                    "geometry": c_poly,
                }
            )
            sfid = 8000 + rbi
            stop_rows.append(
                {
                    "fid": sfid,
                    "stop_polygon_type_fid": int(StopLineType.TRAFFIC_LIGHT.value),
                    "geometry": Polygon(
                        [
                            (cx0 - 1.0, y0 - lane_w),
                            (cx0 + 0.5, y0 - lane_w),
                            (cx0 + 0.5, y0 + 2 * lane_w),
                            (cx0 - 1.0, y0 + 2 * lane_w),
                        ]
                    ),
                }
            )
            cw_rows.append(
                {
                    "fid": 9500 + rbi,
                    "geometry": Polygon(
                        [
                            (cx0 + 1.0, y0 - lane_w),
                            (cx0 + 4.0, y0 - lane_w),
                            (cx0 + 4.0, y0 + 2 * lane_w),
                            (cx0 + 1.0, y0 + 2 * lane_w),
                        ]
                    ),
                }
            )
            wk_rows.append(
                {
                    "fid": 9600 + rbi,
                    "geometry": Polygon(
                        [
                            (cx0 - 10.0, y0 + 2.5 * lane_w),
                            (cx0 + 10.0, y0 + 2.5 * lane_w),
                            (cx0 + 10.0, y0 + 3.5 * lane_w),
                            (cx0 - 10.0, y0 + 3.5 * lane_w),
                        ]
                    ),
                }
            )
            cp_rows.append(
                {
                    "fid": 9700 + rbi,
                    "geometry": Polygon(
                        [
                            (cx0 - 10.0, y0 - 4.0 * lane_w),
                            (cx0 + 10.0, y0 - 4.0 * lane_w),
                            (cx0 + 10.0, y0 - 2.0 * lane_w),
                            (cx0 - 10.0, y0 - 2.0 * lane_w),
                        ]
                    ),
                }
            )
            for li in range(n_lanes):
                lcfid = 3000 + rbi * 10 + li
                yc = y0 + (n_lanes - 1 - li) * lane_w
                cys = np.full_like(cxs, yc)
                cls = LineString(np.column_stack([cxs, cys]))
                lcb, rcb = bnd_id, bnd_id + 1
                bnd_id += 2
                bnd_rows.append(
                    {"fid": lcb, "boundary_fid": lcb, "geometry": LineString(np.column_stack([cxs, cys + lane_w * 0.5]))}
                )
                bnd_rows.append(
                    {"fid": rcb, "boundary_fid": rcb, "geometry": LineString(np.column_stack([cxs, cys - lane_w * 0.5]))}
                )
                lc_rows.append(
                    {
                        "fid": lcfid,
                        "lane_connector_fid": lcfid,
                        "entry_lane_fid": 1000 + (rbi + 1) * 10 + li,
                        "exit_lane_fid": 1000 + rbi * 10 + li,
                        "lane_group_connector_fid": rbc_fid,
                        "intersection_fid": 9000 + rbi,
                        "traffic_light_stop_line_fids": str(sfid),
                        "speed_limit_mps": 13.4,
                        "geometry": cls,
                    }
                )
                lc_poly_rows.append(
                    {
                        "fid": lcfid,
                        "lane_connector_fid": lcfid,
                        "left_boundary_fid": lcb,
                        "right_boundary_fid": rcb,
                        "geometry": cls.buffer(lane_w * 0.5, cap_style=2),
                    }
                )
                bl_rows.append({"fid": bl_id, "lane_fid": np.nan, "lane_connector_fid": float(lcfid), "geometry": cls})
                bl_id += 1
            cur_x = cx1

    utm_crs = "EPSG:32611"
    empty_gdf = gpd.GeoDataFrame(
        {"fid": [1], "geometry": [Polygon([(x0, y0), (x0, y0 + 1), (x0 + 1, y0 + 1), (x0 + 1, y0)])]},
        crs=utm_crs,
    )
    layer_gdfs = {
        "lanes_polygons": gpd.GeoDataFrame(lane_rows, crs=utm_crs),
        "lane_connectors": gpd.GeoDataFrame(lc_rows, crs=utm_crs),
        "gen_lane_connectors_scaled_width_polygons": gpd.GeoDataFrame(lc_poly_rows, crs=utm_crs),
        "lane_groups_polygons": gpd.GeoDataFrame(rb_rows, crs=utm_crs),
        "lane_group_connectors": gpd.GeoDataFrame(rbc_rows, crs=utm_crs),
        "baseline_paths": gpd.GeoDataFrame(bl_rows, crs=utm_crs),
        "boundaries": gpd.GeoDataFrame(bnd_rows, crs=utm_crs),
        "stop_polygons": gpd.GeoDataFrame(stop_rows, crs=utm_crs),
        "intersections": gpd.GeoDataFrame(inter_rows, crs=utm_crs),
        "road_segments": gpd.GeoDataFrame(road_seg_rows, crs=utm_crs),
        "carpark_areas": gpd.GeoDataFrame(cp_rows, crs=utm_crs),
        "generic_drivable_areas": empty_gdf.iloc[0:0].copy(),
        "crosswalks": gpd.GeoDataFrame(cw_rows, crs=utm_crs),
        "walkways": gpd.GeoDataFrame(wk_rows, crs=utm_crs),
    }
    for lname, gdf in layer_gdfs.items():
        gdf.to_crs("EPSG:4326").to_file(gpkg_path, layer=lname, driver="GPKG")

    con = sqlite3.connect(str(gpkg_path))
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT OR REPLACE INTO meta VALUES ('projectedCoordSystem', 'epsg:32611')")
    con.commit()
    con.close()

    manifest = {map_name: {"layers": {}, "version": map_version}}
    (map_root / f"{map_version}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return gpkg_path, map_root, map_version, map_name, x0, y0


def test_native_backed_map_api_parity_and_utm_precision(tmp_path: Path) -> None:
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    gpkg_path, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    clear_native_backed_map_api_cache()

    assert cpp.preload_native_city_maps_c([str(gpkg_path)], 2, True)
    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), map_version, map_name)
    smap = get_maps_api(str(map_root), map_version, map_name)

    pt_lane = Point2D(x0 + 20.0, y0 + 3.7)
    pt_inter = Point2D(x0 + 55.0, y0 + 1.85)
    pt_outside = Point2D(x0 + 500.0, y0 + 500.0)

    # 1. is_in_layer parity
    for pt in (pt_lane, pt_inter, pt_outside):
        for layer in (
            SemanticMapLayer.LANE,
            SemanticMapLayer.LANE_CONNECTOR,
            SemanticMapLayer.ROADBLOCK,
            SemanticMapLayer.ROADBLOCK_CONNECTOR,
            SemanticMapLayer.INTERSECTION,
            SemanticMapLayer.STOP_LINE,
            SemanticMapLayer.CROSSWALK,
            SemanticMapLayer.DRIVABLE_AREA,
        ):
            assert nmap.is_in_layer(pt, layer) == smap.is_in_layer(pt, layer), f"mismatch at {pt} {layer}"

    # 2. get_proximal_map_objects parity
    layers_check = [
        SemanticMapLayer.LANE,
        SemanticMapLayer.LANE_CONNECTOR,
        SemanticMapLayer.ROADBLOCK,
        SemanticMapLayer.ROADBLOCK_CONNECTOR,
        SemanticMapLayer.STOP_LINE,
        SemanticMapLayer.CROSSWALK,
        SemanticMapLayer.INTERSECTION,
        SemanticMapLayer.WALKWAYS,
        SemanticMapLayer.CARPARK_AREA,
    ]
    prox_n = nmap.get_proximal_map_objects(pt_inter, 45.0, layers_check)
    prox_s = smap.get_proximal_map_objects(pt_inter, 45.0, layers_check)
    for layer in layers_check:
        ids_n = [o.id for o in prox_n[layer]]
        ids_s = [o.id for o in prox_s[layer]]
        assert ids_n == ids_s, f"proximal IDs differ for {layer}: {ids_n} vs {ids_s}"

    # 3. Lane graph, boundaries, baseline_path & UTM projection precision (< 1e-6 m vs pyproj/GeoPandas!)
    n_lane = nmap.get_map_object("1000", SemanticMapLayer.LANE)
    s_lane = smap.get_map_object("1000", SemanticMapLayer.LANE)
    assert n_lane is not None and s_lane is not None
    assert [e.id for e in n_lane.outgoing_edges] == [e.id for e in s_lane.outgoing_edges]
    assert [e.id for e in n_lane.incoming_edges] == [e.id for e in s_lane.incoming_edges]
    assert (n_lane.adjacent_edges[0].id if n_lane.adjacent_edges[0] else None) == (
        s_lane.adjacent_edges[0].id if s_lane.adjacent_edges[0] else None
    )
    assert (n_lane.adjacent_edges[1].id if n_lane.adjacent_edges[1] else None) == (
        s_lane.adjacent_edges[1].id if s_lane.adjacent_edges[1] else None
    )
    assert abs(n_lane.baseline_path.length - s_lane.baseline_path.length) < 1e-6
    np.testing.assert_allclose(
        np.array([(p.x, p.y) for p in n_lane.baseline_path.discrete_path]),
        np.array([(p.x, p.y) for p in s_lane.baseline_path.discrete_path]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.array([(p.x, p.y) for p in n_lane.left_boundary.discrete_path]),
        np.array([(p.x, p.y) for p in s_lane.left_boundary.discrete_path]),
        atol=1e-6,
    )

    # 4. LaneConnector stop_lines + Roadblock interior_edges + nearest distance
    n_lc = nmap.get_map_object("3000", SemanticMapLayer.LANE_CONNECTOR)
    s_lc = smap.get_map_object("3000", SemanticMapLayer.LANE_CONNECTOR)
    assert n_lc is not None and s_lc is not None
    assert [sl.id for sl in n_lc.stop_lines] == [sl.id for sl in s_lc.stop_lines]
    assert n_lc.has_traffic_lights() == s_lc.has_traffic_lights()

    nid, ndist = nmap.get_distance_to_nearest_map_object(pt_outside, SemanticMapLayer.LANE)
    sid, sdist = smap.get_distance_to_nearest_map_object(pt_outside, SemanticMapLayer.LANE)
    assert nid == sid
    assert ndist is not None and sdist is not None and abs(ndist - sdist) < 1e-5
    assert nmap.get_map_object("99999999", SemanticMapLayer.LANE) is None

    # 5. DRIVABLE_AREA nearest must return real GPKG FID (never hardcoded '0'), NaN must fast-exit, empty points -> None
    dn_id, dn_dist = nmap.get_distance_to_nearest_map_object(pt_lane, SemanticMapLayer.DRIVABLE_AREA)
    ds_id, ds_dist = smap.get_distance_to_nearest_map_object(pt_lane, SemanticMapLayer.DRIVABLE_AREA)
    assert dn_id == ds_id and dn_id != "0"
    assert dn_dist is not None and ds_dist is not None and abs(dn_dist - ds_dist) < 1e-5
    assert nmap.get_distance_to_nearest_map_object(Point2D(float("nan"), float("nan")), SemanticMapLayer.DRIVABLE_AREA) == (None, None)
    assert nmap.get_distance_to_nearest_map_object(Point2D(float("nan"), float("nan")), SemanticMapLayer.LANE) == (None, None)
    empty_dm = nmap.get_distances_matrix_to_nearest_map_object([], SemanticMapLayer.LANE)
    assert empty_dm is not None and empty_dm.size == 0


def test_extract_agents_features_raw_c_precision_layout_and_edge_cases() -> None:
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    # Las Vegas UTM coordinates where float32 ULP is 0.25 m!
    base_x, base_y, ego_h = 664123.456789, 3997654.321098, 0.37
    ch, sh = math.cos(ego_h), math.sin(ego_h)
    ts_us = np.array([1_000_000, 1_500_000, 2_000_000, 2_500_000, 3_000_000], dtype=np.int64)
    ego_f64 = np.zeros((5, 7), dtype=np.float64)
    for t in range(5):
        ego_f64[t] = [base_x + t * 2.0, base_y + t * 0.5, ego_h, 4.0, 0.2, 0.5, -0.1]

    # Agent 1 present in all 5 frames (yaw wraps across +pi -> -pi), Agent 2 only in last 2 frames (tests reverse padding)
    true_rel_x1, true_rel_y1 = 12.3456, -3.2109
    true_len1, true_wid1 = 9.585, 2.802
    true_len2, true_wid2 = 4.61, 1.92
    yaws1 = [3.05, 3.10, -3.12, -3.07, -3.02]

    offsets = [0]
    otypes, tlo, thi, boxes = [], [], [], []
    for t in range(5):
        # Agent 1 (VEHICLE=0)
        ax1 = ego_f64[-1, 0] + ch * true_rel_x1 - sh * true_rel_y1
        ay1 = ego_f64[-1, 1] + sh * true_rel_x1 + ch * true_rel_y1
        otypes.append(0)
        tlo.append(101)
        thi.append(0)
        boxes.append((ax1, ay1, yaws1[t], 5.0, 1.0, true_wid1, true_len1))
        if t >= 3:
            # Agent 2 (VEHICLE=0) appears only at t=3, 4; frames t=0..2 must reverse-pad with t=3!
            ax2 = ego_f64[-1, 0] + 5.0 * t
            ay2 = ego_f64[-1, 1] - 4.0
            otypes.append(0)
            tlo.append(202)
            thi.append(0)
            boxes.append((ax2, ay2, 0.1, 2.0, 0.0, true_wid2, true_len2))
        # Pedestrian (PEDESTRIAN=1)
        otypes.append(1)
        tlo.append(303)
        thi.append(0)
        boxes.append((ego_f64[-1, 0] + 3.0, ego_f64[-1, 1] + 2.0, 0.0, 1.0, 0.0, 0.6, 0.8))
        offsets.append(len(otypes))

    ego_out, ag_list = cpp.extract_agents_features_raw_c(
        ego_f64,
        ts_us,
        np.asarray(offsets, dtype=np.int32),
        np.asarray(otypes, dtype=np.uint8),
        np.asarray(tlo, dtype=np.uint64),
        np.asarray(thi, dtype=np.uint64),
        np.asarray(boxes, dtype=np.float64),
        [0],
        False,
        False,
    )
    assert ego_out.shape == (5, 3) and ego_out.dtype == np.float32
    ag = ag_list[0]
    assert ag.shape == (5, 2, 8) and ag.dtype == np.float32

    # 1. Exact float64 UTM subtraction precision (< 1e-5 m vs naive float32 error ~0.1–0.25 m!)
    assert abs(float(ag[-1, 0, 0]) - true_rel_x1) < 1e-5
    assert abs(float(ag[-1, 0, 1]) - true_rel_y1) < 1e-5
    # Prove naive float32 UTM subtraction would have much larger error at y~4e6:
    naive_dy_f32 = float(np.float32(boxes[-3][1]) - np.float32(ego_f64[-1, 1]))
    true_dy = float(boxes[-3][1] - ego_f64[-1, 1])
    assert abs(naive_dy_f32 - true_dy) > 0.01

    # 2. Exact column layout: col 6 == length, col 7 == width!
    assert abs(float(ag[-1, 0, 6]) - true_len1) < 1e-5
    assert abs(float(ag[-1, 0, 7]) - true_wid1) < 1e-5
    assert abs(float(ag[-1, 1, 6]) - true_len2) < 1e-5
    assert abs(float(ag[-1, 1, 7]) - true_wid2) < 1e-5

    # 3. Reverse padding: Agent 2 frames 0, 1, 2 must equal frame 3 position/size
    np.testing.assert_allclose(ag[0, 1, :5], ag[3, 1, :5], atol=1e-6)
    np.testing.assert_allclose(ag[2, 1, :5], ag[3, 1, :5], atol=1e-6)

    # 4. Unwrapped yaw rate across +pi -> -pi (smooth ~0.05 rad / 0.5 s = 0.1 rad/s, NOT +/-12 rad/s jump!)
    assert abs(float(ag[2, 0, 5])) < 0.25

    # 5. Generic mode (7-dim ego, multi-type [VEHICLE, PEDESTRIAN]) + math_exact edge yaw-rate
    ego_gen, gen_list = cpp.extract_agents_features_raw_c(
        ego_f64,
        ts_us,
        np.asarray(offsets, dtype=np.int32),
        np.asarray(otypes, dtype=np.uint8),
        np.asarray(tlo, dtype=np.uint64),
        np.asarray(thi, dtype=np.uint64),
        np.asarray(boxes, dtype=np.float64),
        [0, 1],
        True,
        True,
    )
    assert ego_gen.shape == (5, 7)
    assert len(gen_list) == 2
    assert gen_list[0].shape == (5, 2, 8)
    assert gen_list[1].shape == (5, 1, 8)
    # In math_exact mode, edge yaw_rate divides by dt=0.5s (2x default non-divided edge formula!)
    assert abs(float(gen_list[0][0, 0, 5]) - 2.0 * float(ag[0, 0, 5])) < 1e-5

    # 6. Empty detections edge case -> (5, 0, 8)
    ego_e, ag_e = cpp.extract_agents_features_raw_c(
        ego_f64,
        ts_us,
        np.zeros(6, dtype=np.int32),
        np.empty(0, dtype=np.uint8),
        np.empty(0, dtype=np.uint64),
        np.empty(0, dtype=np.uint64),
        np.empty((0, 7), dtype=np.float64),
        [0],
        False,
        False,
    )
    assert ego_e.shape == (5, 3) and ag_e[0].shape == (5, 0, 8)

    # 7. Non-monotonic timestamps must raise RuntimeError
    bad_ts = np.array([1_000_000, 1_500_000, 1_500_000, 2_000_000, 2_500_000], dtype=np.int64)
    with pytest.raises(RuntimeError):
        cpp.extract_agents_features_raw_c(
            ego_f64,
            bad_ts,
            np.zeros(6, dtype=np.int32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            np.empty((0, 7), dtype=np.float64),
            [0],
            False,
            False,
        )


def test_vector_set_map_vector_map_and_raster_c_synthetic(tmp_path: Path) -> None:
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    gpkg_path, _mr, _mv, _mn, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    g = str(gpkg_path)
    cx, cy, ch = x0 + 52.0, y0 + 1.85, 0.0

    # VectorSetMap in both linear and area modes (with route + traffic lights)
    for interp in ("linear", "area"):
        coords_d, tl_d, avails_d = cpp.extract_vector_set_map_c(
            g,
            cx,
            cy,
            ch,
            60.0,
            ["LANE", "LEFT_BOUNDARY", "RIGHT_BOUNDARY", "STOP_LINE", "CROSSWALK", "ROUTE_LANES"],
            {"LANE": 10, "LEFT_BOUNDARY": 10, "RIGHT_BOUNDARY": 10, "STOP_LINE": 5, "CROSSWALK": 5, "ROUTE_LANES": 10},
            {"LANE": 12, "LEFT_BOUNDARY": 12, "RIGHT_BOUNDARY": 12, "STOP_LINE": 12, "CROSSWALK": 12, "ROUTE_LANES": 12},
            interp,
            [5000, 6000, 5001],
            [3000],
            [0],  # GREEN
            1,
        )
        assert coords_d["LANE"][0].shape == (10, 12, 2)
        assert avails_d["LANE"][0].any()
        assert avails_d["STOP_LINE"][0].any()
        assert avails_d["CROSSWALK"][0].any()
        assert avails_d["ROUTE_LANES"][0].any()
        assert tl_d["LANE"][0].shape == (10, 12, 4)

    # VectorMap with multi-scale connections [1, 2, 4]
    coords, groupings, ms_conns, on_route, tl_arr = cpp.extract_vector_map_c(
        g, cx, cy, ch, 60.0, [5000, 6000, 5001], [3000], [2], [1, 2, 4], 1
    )
    assert coords.ndim == 3 and coords.shape[0] > 0 and coords.shape[1:] == (2, 2)
    assert len(groupings) > 0
    assert set(ms_conns.keys()) == {1, 2, 4}
    assert on_route.shape == (coords.shape[0], 2)
    assert tl_arr.shape == (coords.shape[0], 4)

    # Direct C++20 4-channel Raster renderer (0 agents & populated agents)
    boxes_pop = np.array([[cx + 10.0, cy, 0.0, 2.0, 4.8]], dtype=np.float64)
    r_pop = cpp.render_raster_raw_c(
        g, cx, cy, ch, cx, cy, ch, [0, 6, 4, 5], [1.0, 1.0, 0.5, 0.5],
        -56.0, 56.0, -56.0, 56.0, 224, 224, 0.5, 2, 0.25, 4, 8, 2, boxes_pop, 1,
    )
    assert r_pop.shape == (224, 224, 4) and r_pop.dtype == np.float32
    for ch_i in range(4):
        assert np.any(r_pop[:, :, ch_i] > 0), f"channel {ch_i} should be non-empty"

    r_empty = cpp.render_raster_raw_c(
        g, cx, cy, ch, cx, cy, ch, [0, 6, 4, 5], [1.0, 1.0, 0.5, 0.5],
        -56.0, 56.0, -56.0, 56.0, 224, 224, 0.5, 2, 0.25, 4, 8, 2, np.empty((0, 5), dtype=np.float64), 1,
    )
    assert not np.any(r_empty[:, :, 1] > 0)
    np.testing.assert_array_equal(r_empty[:, :, 0], r_pop[:, :, 0])
    np.testing.assert_array_equal(r_empty[:, :, 2], r_pop[:, :, 2])
    np.testing.assert_array_equal(r_empty[:, :, 3], r_pop[:, :, 3])


def test_transform_predictions_analytical_savgol_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    vp = get_pacifica_parameters()
    hist: deque[EgoState] = deque(
        [
            EgoState.build_from_rear_axle(
                StateSE2(100.0 + 0.5 * i + 0.01 * i * i, 20.0 + 0.05 * i, 0.12 + 0.002 * i),
                StateVector2D(5.0, 0.1),
                StateVector2D(0.2, 0.0),
                0.0,
                TimePoint(1_000_000 + i * 100_000),
                vp,
            )
            for i in range(21)
        ]
    )
    preds = np.column_stack(
        [
            np.arange(1, 17, dtype=np.float32) * 2.2,
            0.03 * (np.arange(1, 17, dtype=np.float32) ** 2),
            np.linspace(0.01, 0.25, 16, dtype=np.float32),
        ]
    )

    monkeypatch.setenv("NUPLAN_FAST", "1")
    t_us, abs_poses, vel_fast, acc_fast = _transform_predictions_to_arrays_fast(preds, hist, 8.0, 0.5)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_states = transform_predictions_to_states(preds, hist, 8.0, 0.5, include_ego_state=False)
    ref_t = np.array([s.time_point.time_us for s in ref_states], dtype=np.int64)
    ref_poses = np.array([[s.rear_axle.x, s.rear_axle.y, s.rear_axle.heading] for s in ref_states], dtype=np.float64)
    ref_vel = np.array(
        [[s.dynamic_car_state.rear_axle_velocity_2d.x, s.dynamic_car_state.rear_axle_velocity_2d.y] for s in ref_states],
        dtype=np.float64,
    )
    ref_acc = np.array(
        [
            [s.dynamic_car_state.rear_axle_acceleration_2d.x, s.dynamic_car_state.rear_axle_acceleration_2d.y]
            for s in ref_states
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(t_us, ref_t)
    np.testing.assert_allclose(abs_poses, ref_poses, atol=1e-11)
    np.testing.assert_allclose(vel_fast, ref_vel, atol=1e-10)
    np.testing.assert_allclose(acc_fast, ref_acc, atol=1e-9)


def test_metric_summary_callback_lazy_imports_and_fast_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Importing MetricSummaryCallback in a clean subprocess MUST NOT eagerly import matplotlib or pandas!
    probe = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback; "
                "print('matplotlib' in sys.modules, 'pandas' in sys.modules, 'bokeh' in sys.modules)"
            ),
        ],
        text=True,
    ).strip()
    assert probe == "False False False", f"Unexpected eager import: {probe}"

    # 2. Build 18 synthetic metric parquet files (>16 -> multi-page PDF) covering float, bool, count, NaN, all-NaN, 2 planners
    m_dir = tmp_path / "metrics"
    m_dir.mkdir()
    n_rows = 20
    planners = ["PlannerA"] * 10 + ["PlannerB"] * 10
    stypes = ["starting_left_turn"] * 5 + ["near_multiple_vehicles"] * 5 + ["starting_left_turn"] * 5 + ["near_multiple_vehicles"] * 5
    for mi in range(18):
        mname = f"metric_{mi:02d}"
        if mi == 0:
            vals: List[Any] = [True, False] * 10
            stype_col = ["BOOLEAN"] * n_rows
            unit_col = ["boolean"] * n_rows
            scores: List[Any] = [1.0 if v else 0.0 for v in vals]
        elif mi == 1:
            vals = [float("nan")] * n_rows
            stype_col = ["MAX"] * n_rows
            unit_col = ["meters"] * n_rows
            scores = [float("nan")] * n_rows
        elif mi == 2:
            vals = [i % 4 if i % 5 != 0 else float("nan") for i in range(n_rows)]
            stype_col = ["COUNT"] * n_rows
            unit_col = ["count"] * n_rows
            scores = [1.0 - 0.1 * (i % 4) for i in range(n_rows)]
        else:
            vals = [0.5 + 0.05 * i + 0.1 * mi for i in range(n_rows)]
            stype_col = ["MAX"] * n_rows
            unit_col = ["meters_per_second"] * n_rows
            scores = [min(1.0, 0.2 + 0.03 * i) for i in range(n_rows)]

        tbl = pa.table(
            {
                "log_name": [f"log_{i}" for i in range(n_rows)],
                "scenario_name": [f"scen_{i}" for i in range(n_rows)],
                "scenario_type": stypes,
                "planner_name": planners,
                "metric_computator": [mname] * n_rows,
                "metric_statistics_name": [mname] * n_rows,
                "metric_score": scores,
                "metric_score_unit": ["score"] * n_rows,
                "metric_category": ["Planning"] * n_rows,
                "stat0_stat_type": stype_col,
                "stat0_stat_unit": unit_col,
                "stat0_stat_value": vals,
            }
        )
        pq.write_table(tbl, m_dir / f"{mname}.parquet")

    # Fast vector PDF 1.4 path
    out_fast = tmp_path / "summary_fast"
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_PDF", "1")
    cb_fast = MetricSummaryCallback(
        metric_save_path=str(m_dir),
        metric_aggregator_save_path=str(tmp_path / "agg"),
        summary_output_path=str(out_fast),
        num_bins=10,
        pdf_file_name="summary.pdf",
    )
    cb_fast.on_run_simulation_end()
    pdf_fast = out_fast / "summary.pdf"
    assert pdf_fast.is_file()
    raw = pdf_fast.read_bytes()
    assert raw.startswith(b"%PDF-1.4")
    assert b"%%EOF" in raw[-64:]
    assert raw.count(b"/Type /Page\n") >= 2 or raw.count(b"/Type /Page ") >= 2 or raw.count(b"/Type /Page") >= 3
    assert b"/FlateDecode" in raw
    assert len(raw) > 2000

    # Empty metric directory edge case (should not crash)
    empty_dir = tmp_path / "empty_metrics"
    empty_dir.mkdir()
    out_empty = tmp_path / "summary_empty"
    MetricSummaryCallback(
        metric_save_path=str(empty_dir),
        metric_aggregator_save_path=str(tmp_path / "agg"),
        summary_output_path=str(out_empty),
        num_bins=10,
        pdf_file_name="empty.pdf",
    ).on_run_simulation_end()

    # Fallback path when NUPLAN_FAST_PDF=0 (uses stock Matplotlib PdfPages)
    out_mpl = tmp_path / "summary_mpl"
    monkeypatch.setenv("NUPLAN_FAST_PDF", "0")
    cb_mpl = MetricSummaryCallback(
        metric_save_path=str(m_dir),
        metric_aggregator_save_path=str(tmp_path / "agg"),
        summary_output_path=str(out_mpl),
        num_bins=10,
        pdf_file_name="summary_mpl.pdf",
    )
    cb_mpl.on_run_simulation_end()
    assert (out_mpl / "summary_mpl.pdf").is_file()
    assert (out_mpl / "summary_mpl.pdf").read_bytes().startswith(b"%PDF-")


def test_raster_to_feature_tensor_no_torchvision_and_collate_parity() -> None:
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.features.raster import Raster

    # Subprocess check: importing Raster + calling to_feature_tensor MUST NOT import torchvision!
    probe = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import sys, numpy as np; "
                "from nuplan.planning.training.preprocessing.features.raster import Raster; "
                "r = Raster(data=np.zeros((16, 16, 4), dtype=np.float32)); "
                "rt = r.to_feature_tensor(); rc = rt.collate([rt]); "
                "print('torchvision' in sys.modules, tuple(rt.data.shape), tuple(rc.data.shape))"
            ),
        ],
        text=True,
    ).strip()
    assert probe == "False (4, 16, 16) (1, 4, 16, 16)", f"Unexpected raster probe: {probe}"

    # float32 & uint8 parity
    arr_f = np.arange(8 * 8 * 4, dtype=np.float32).reshape(8, 8, 4)
    r_f = Raster(data=arr_f).to_feature_tensor()
    assert r_f.data.shape == (4, 8, 8) and r_f.data.dtype == torch.float32
    np.testing.assert_allclose(r_f.data.numpy(), arr_f.transpose(2, 0, 1))

    arr_u8 = np.array([[[0, 255, 128]]], dtype=np.uint8)
    r_u8 = Raster(data=arr_u8).to_feature_tensor()
    assert r_u8.data.dtype == torch.float32
    np.testing.assert_allclose(r_u8.data.numpy().ravel(), [0.0, 1.0, 128.0 / 255.0], atol=1e-6)

    # Single-element zero-copy collate and multi-element collate
    c1 = Raster.collate([r_f])
    assert c1.data.shape == (1, 4, 8, 8)
    c2 = Raster.collate([r_f, r_f])
    assert c2.data.shape == (2, 4, 8, 8)

    # ModelLoader._torch_cuda_is_available short-circuits real cuInit(0) when CUDA_VISIBLE_DEVICES=""
    import os

    from nuplan.planning.simulation.planner.ml_planner.model_loader import (
        _resolve_torch_device,
        _torch_cuda_is_available,
    )

    prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        assert _torch_cuda_is_available() is False
        assert _resolve_torch_device("auto") == torch.device("cpu")
    finally:
        if prev_cvd is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd


def test_feature_builders_end_to_end_and_fallbacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.preprocessing.feature_builders.agents_feature_builder import AgentsFeatureBuilder
    from nuplan.planning.training.preprocessing.feature_builders.generic_agents_feature_builder import (
        GenericAgentsFeatureBuilder,
    )
    from nuplan.planning.training.preprocessing.feature_builders.raster_feature_builder import RasterFeatureBuilder
    from nuplan.planning.training.preprocessing.feature_builders.vector_map_feature_builder import (
        VectorMapFeatureBuilder,
    )
    from nuplan.planning.training.preprocessing.feature_builders.vector_set_map_feature_builder import (
        VectorSetMapFeatureBuilder,
    )

    gpkg_path, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    clear_native_backed_map_api_cache()
    cpp.preload_native_city_maps_c([str(gpkg_path)], 2, True)
    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), map_version, map_name)
    smap = get_maps_api(str(map_root), map_version, map_name)

    vp = get_pacifica_parameters()
    ego_dq = deque(
        [
            EgoState.build_from_rear_axle(
                StateSE2(x0 + 48.0 + 0.5 * i, y0 + 1.35, 0.0),
                StateVector2D(5.0, 0.0),
                StateVector2D(0.0, 0.0),
                0.0,
                TimePoint(1_000_000 + i * 100_000),
                vp,
            )
            for i in range(20)
        ],
        maxlen=22,
    )
    obs_dq = deque([DetectionsTracks(TrackedObjects([])) for _ in range(20)], maxlen=22)
    hbuf = SimulationHistoryBuffer(ego_dq, obs_dq, sample_interval=0.1)
    p_in = PlannerInput(
        iteration=SimulationIteration(ego_dq[-1].time_point, 0),
        history=hbuf,
        traffic_light_data=[],
    )
    p_init_n = PlannerInitialization(route_roadblock_ids=["5000", "6000", "5001"], mission_goal=StateSE2(x0 + 90, y0, 0.0), map_api=nmap)
    p_init_s = PlannerInitialization(route_roadblock_ids=["5000", "6000", "5001"], mission_goal=StateSE2(x0 + 90, y0, 0.0), map_api=smap)

    past = TrajectorySampling(num_poses=4, time_horizon=1.5)
    ag_fb = AgentsFeatureBuilder(trajectory_sampling=past)
    gag_fb = GenericAgentsFeatureBuilder(agent_features=["VEHICLE", "PEDESTRIAN"], trajectory_sampling=past)
    vsm_fb = VectorSetMapFeatureBuilder(
        map_features=["LANE", "LEFT_BOUNDARY", "RIGHT_BOUNDARY", "STOP_LINE", "CROSSWALK", "ROUTE_LANES"],
        max_elements={"LANE": 10, "LEFT_BOUNDARY": 10, "RIGHT_BOUNDARY": 10, "STOP_LINE": 5, "CROSSWALK": 5, "ROUTE_LANES": 10},
        max_points={"LANE": 10, "LEFT_BOUNDARY": 10, "RIGHT_BOUNDARY": 10, "STOP_LINE": 10, "CROSSWALK": 10, "ROUTE_LANES": 10},
        radius=60.0,
        interpolation_method="linear",
    )
    vm_fb = VectorMapFeatureBuilder(radius=60.0, connection_scales=[1, 2])
    r_fb = RasterFeatureBuilder(
        map_features={"LANE": 1, "INTERSECTION": 1.0, "STOP_LINE": 0.5, "CROSSWALK": 0.5},
        num_input_channels=4,
        target_width=112,
        target_height=112,
        target_pixel_size=1.0,
        ego_width=2.297,
        ego_front_length=4.049,
        ego_rear_length=1.127,
        ego_longitudinal_offset=0.25,
        baseline_path_thickness=2,
    )

    monkeypatch.setenv("NUPLAN_FAST", "1")
    f_ag_fast = ag_fb.get_features_from_simulation(p_in, p_init_n)
    f_gag_fast = gag_fb.get_features_from_simulation(p_in, p_init_n)
    f_vsm_fast = vsm_fb.get_features_from_simulation(p_in, p_init_n)
    f_vm_fast = vm_fb.get_features_from_simulation(p_in, p_init_n)
    f_r_fast = r_fb.get_features_from_simulation(p_in, p_init_n)

    monkeypatch.setenv("NUPLAN_FAST_RASTER_CV2", "1")
    f_r_cv2 = r_fb.get_features_from_simulation(p_in, p_init_n)
    monkeypatch.delenv("NUPLAN_FAST_RASTER_CV2", raising=False)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    f_ag_stock = ag_fb.get_features_from_simulation(p_in, p_init_s)
    f_gag_stock = gag_fb.get_features_from_simulation(p_in, p_init_s)
    f_vsm_stock = vsm_fb.get_features_from_simulation(p_in, p_init_s)
    f_vm_stock = vm_fb.get_features_from_simulation(p_in, p_init_s)
    f_r_stock = r_fb.get_features_from_simulation(p_in, p_init_s)

    assert f_ag_fast.ego[0].shape == f_ag_stock.ego[0].shape == (5, 3)
    assert f_ag_fast.agents[0].shape == f_ag_stock.agents[0].shape == (5, 0, 8)
    assert f_gag_fast.ego[0].shape == f_gag_stock.ego[0].shape == (5, 7)
    for k in f_vsm_fast.coords:
        np.testing.assert_allclose(f_vsm_fast.coords[k][0], f_vsm_stock.coords[k][0], atol=1e-4)
        np.testing.assert_array_equal(f_vsm_fast.availabilities[k][0], f_vsm_stock.availabilities[k][0])
    np.testing.assert_allclose(f_vm_fast.coords[0], f_vm_stock.coords[0], atol=1e-4)
    np.testing.assert_array_equal(f_r_cv2.data, f_r_stock.data)
    assert f_r_fast.data.shape == f_r_stock.data.shape == (112, 112, 4)
    np.testing.assert_array_equal(f_r_fast.data[:, :, 0], f_r_stock.data[:, :, 0])
    np.testing.assert_array_equal(f_r_fast.data[:, :, 2], f_r_stock.data[:, :, 2])
    # Exact OpenCV LINE_8 ThickLine parity for baseline_path_thickness=2
    bl_fast = f_r_fast.data[:, :, 3] > 0
    bl_stock = f_r_stock.data[:, :, 3] > 0
    assert bl_fast.any()
    bl_iou = float(np.count_nonzero(bl_fast & bl_stock)) / float(np.count_nonzero(bl_fast | bl_stock))
    assert bl_iou >= 0.99, f"baseline IoU regression: {bl_iou:.5f}"


def test_curved_boundary_curvature_inmemory_mutation_and_generator_safety(tmp_path: Path) -> None:
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    import pandas as pd

    from nuplan._fast.feature_builders import fast_build_vector_map, fast_build_vector_set_map
    from nuplan._fast.native_map_api import resolve_native_gpkg_path
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatusType

    # 1. Curved boundary curvature parity (circular arc of radius R=40 m -> |kappa| ~= 0.025)
    map_name = "synth-curved-4326"
    map_version = "1.0"
    map_root = tmp_path / "maps_curved"
    map_dir = map_root / map_name / map_version
    map_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = map_dir / "map.gpkg"
    x0, y0, rad = 664000.0, 3997200.0, 40.0
    th = np.linspace(0.0, 0.8, 32)
    c_line = LineString(np.column_stack([x0 + rad * np.cos(th), y0 + rad * np.sin(th)]))
    l_line = LineString(np.column_stack([x0 + (rad - 1.85) * np.cos(th), y0 + (rad - 1.85) * np.sin(th)]))
    r_line = LineString(np.column_stack([x0 + (rad + 1.85) * np.cos(th), y0 + (rad + 1.85) * np.sin(th)]))
    l_poly = c_line.buffer(1.85, cap_style=2)
    utm_crs = "EPSG:32611"
    empty_gdf = gpd.GeoDataFrame(
        {"fid": [1], "geometry": [Polygon([(x0, y0), (x0, y0 + 1), (x0 + 1, y0 + 1), (x0 + 1, y0)])]},
        crs=utm_crs,
    )
    layers = {
        "lanes_polygons": gpd.GeoDataFrame(
            [{"fid": 1000, "lane_fid": 1000, "lane_group_fid": 5000, "lane_index": 1, "left_boundary_fid": 20000, "right_boundary_fid": 20001, "speed_limit_mps": 10.0, "geometry": l_poly}],
            crs=utm_crs,
        ),
        "lane_connectors": gpd.GeoDataFrame(
            {
                "fid": pd.Series([], dtype="int64"),
                "lane_connector_fid": pd.Series([], dtype="int64"),
                "entry_lane_fid": pd.Series([], dtype="int64"),
                "exit_lane_fid": pd.Series([], dtype="int64"),
                "lane_group_connector_fid": pd.Series([], dtype="int64"),
                "intersection_fid": pd.Series([], dtype="int64"),
                "traffic_light_stop_line_fids": pd.Series([], dtype="object"),
                "speed_limit_mps": pd.Series([], dtype="float64"),
                "geometry": gpd.GeoSeries([], crs=utm_crs),
            },
            crs=utm_crs,
        ),
        "gen_lane_connectors_scaled_width_polygons": gpd.GeoDataFrame(
            {
                "fid": pd.Series([], dtype="int64"),
                "lane_connector_fid": pd.Series([], dtype="int64"),
                "left_boundary_fid": pd.Series([], dtype="int64"),
                "right_boundary_fid": pd.Series([], dtype="int64"),
                "geometry": gpd.GeoSeries([], crs=utm_crs),
            },
            crs=utm_crs,
        ),
        "lane_groups_polygons": gpd.GeoDataFrame([{"fid": 5000, "geometry": l_poly}], crs=utm_crs),
        "lane_group_connectors": gpd.GeoDataFrame(
            {
                "fid": pd.Series([], dtype="int64"),
                "from_lane_group_fid": pd.Series([], dtype="int64"),
                "to_lane_group_fid": pd.Series([], dtype="int64"),
                "intersection_fid": pd.Series([], dtype="int64"),
                "geometry": gpd.GeoSeries([], crs=utm_crs),
            },
            crs=utm_crs,
        ),
        "baseline_paths": gpd.GeoDataFrame([{"fid": 10000, "lane_fid": 1000.0, "lane_connector_fid": np.nan, "geometry": c_line}], crs=utm_crs),
        "boundaries": gpd.GeoDataFrame(
            [{"fid": 20000, "boundary_fid": 20000, "geometry": l_line}, {"fid": 20001, "boundary_fid": 20001, "geometry": r_line}],
            crs=utm_crs,
        ),
        "stop_polygons": gpd.GeoDataFrame(
            {
                "fid": pd.Series([], dtype="int64"),
                "stop_polygon_type_fid": pd.Series([], dtype="int64"),
                "geometry": gpd.GeoSeries([], crs=utm_crs),
            },
            crs=utm_crs,
        ),
        "intersections": empty_gdf.iloc[0:0].copy(),
        "road_segments": gpd.GeoDataFrame([{"fid": 7000, "geometry": l_poly}], crs=utm_crs),
        "carpark_areas": empty_gdf.iloc[0:0].copy(),
        "generic_drivable_areas": empty_gdf.iloc[0:0].copy(),
        "crosswalks": empty_gdf.iloc[0:0].copy(),
        "walkways": empty_gdf.iloc[0:0].copy(),
    }
    for lname, gdf in layers.items():
        gdf.to_crs("EPSG:4326").to_file(gpkg_path, layer=lname, driver="GPKG")
    con = sqlite3.connect(str(gpkg_path))
    con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    con.execute("INSERT OR REPLACE INTO meta VALUES ('projectedCoordSystem', 'epsg:32611')")
    con.commit()
    con.close()
    (map_root / f"{map_version}.json").write_text(json.dumps({map_name: {"layers": {}, "version": map_version}}), encoding="utf-8")

    clear_native_backed_map_api_cache()
    assert cpp.preload_native_city_maps_c([str(gpkg_path)], 1, True)
    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), map_version, map_name)
    smap = get_maps_api(str(map_root), map_version, map_name)

    n_lane = nmap.get_map_object("1000", SemanticMapLayer.LANE)
    s_lane = smap.get_map_object("1000", SemanticMapLayer.LANE)
    assert n_lane is not None and s_lane is not None
    for nb_p, sb_p in [(n_lane.left_boundary, s_lane.left_boundary), (n_lane.right_boundary, s_lane.right_boundary)]:
        s_mid = 0.5 * nb_p.length
        cn = nb_p.get_curvature_at_arc_length(s_mid)
        cs = sb_p.get_curvature_at_arc_length(s_mid)
        assert abs(cs) > 0.015, f"expected non-zero curvature, got {cs}"
        assert abs(cn - cs) < 1e-6, f"boundary curvature mismatch: {cn} vs {cs}"

    # 2. resolve_native_gpkg_path must return None after in-memory _vector_map mutation
    assert resolve_native_gpkg_path(smap) is not None
    _ = smap._load_vector_map_layer("lanes_polygons")
    smap._vector_map["lanes_polygons"] = smap._vector_map["lanes_polygons"].iloc[0:0].copy()
    assert resolve_native_gpkg_path(smap) is None

    # 3. fast_build_vector_set_map & fast_build_vector_map must NOT consume generator traffic_light_data on fallback
    from types import SimpleNamespace

    anchor = StateSE2(x0 + rad, y0, 0.0)
    tl_items = [TrafficLightStatusData(TrafficLightStatusType.GREEN, lane_connector_id=i, timestamp=0) for i in range(3)]

    gen1 = (x for x in tl_items)
    b1 = SimpleNamespace(
        interpolation_method="cubic", map_features=["LANE"], max_elements={"LANE": 5}, max_points={"LANE": 5}, radius=50.0
    )
    assert fast_build_vector_set_map(b1, anchor, nmap, ["5000"], gen1) is None
    assert len(list(gen1)) == 3

    gen2 = (x for x in tl_items)
    b2 = SimpleNamespace(
        interpolation_method="linear",
        map_features=["UNKNOWN_LAYER"],
        max_elements={"UNKNOWN_LAYER": 5},
        max_points={"UNKNOWN_LAYER": 5},
        radius=50.0,
    )
    assert fast_build_vector_set_map(b2, anchor, nmap, ["5000"], gen2) is None
    assert len(list(gen2)) == 3

    gen3 = (x for x in tl_items)
    b3 = SimpleNamespace(_connection_scales=[], _radius=50.0)
    assert fast_build_vector_map(b3, anchor, nmap, ["5000"], gen3) is None
    assert len(list(gen3)) == 3


def test_raster_rotated_headings_and_thicknesses_parity(tmp_path: Path) -> None:
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.training.preprocessing.features.raster_utils import (
        get_agents_raster,
        get_baseline_paths_raster,
        get_ego_raster,
        get_roadmap_raster,
    )

    gpkg_path, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    smap = get_maps_api(str(map_root), map_version, map_name)
    vp = get_pacifica_parameters()
    map_features = {"LANE": 1.0, "INTERSECTION": 1.0, "STOP_LINE": 0.5, "CROSSWALK": 0.5}
    layer_codes = [0, 6, 4, 5]
    layer_colors = [1.0, 1.0, 0.5, 0.5]
    cx, cy = x0 + 52.0, y0 + 1.85
    x_range = (-28.0, 28.0)
    y_range = (-28.0, 28.0)
    ego_long = 0.25

    for heading in (0.0, 0.65, -2.10):
        ego = EgoState.build_from_rear_axle(
            StateSE2(cx, cy, heading), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
        )
        raw_boxes = [
            (cx + 8.0, cy + 2.0, 0.3, 2.0, 4.8),
            (cx - 6.0, cy - 4.0, -1.1, 1.9, 4.5),
            (cx + 15.0, cy + 6.0, 0.9, 2.2, 5.5),
        ]
        objs = [
            Agent(
                tracked_object_type=TrackedObjectType.VEHICLE,
                oriented_box=OrientedBox(StateSE2(bx, by, yaw), length=bl, width=bw, height=1.5),
                velocity=StateVector2D(0.0, 0.0),
                metadata=SceneObjectMetadata(timestamp_us=0, token=f"t{k}", track_id=k, track_token=f"t{k}"),
            )
            for k, (bx, by, yaw, bw, bl) in enumerate(raw_boxes)
        ]
        det = DetectionsTracks(TrackedObjects(objs))
        boxes_np = np.asarray(raw_boxes, dtype=np.float64)

        ego_w_px = int(vp.width / 0.5)
        ego_f_px = int(vp.front_length / 0.5)
        ego_r_px = int(vp.rear_length / 0.5)
        ego_r = get_ego_raster((112, 112), ego_long, ego_w_px, ego_f_px, ego_r_px)
        ag_r = get_agents_raster(ego, det, x_range, y_range, (112, 112))
        rm_r = get_roadmap_raster(ego.agent, smap, map_features, x_range, y_range, (112, 112), 0.5)

        for th in (1, 2, 3):
            bl_r = get_baseline_paths_raster(ego.agent, smap, x_range, y_range, (112, 112), 0.5, th)
            ref = np.stack([ego_r, ag_r, rm_r, bl_r], axis=-1)
            out = cpp.render_raster_raw_c(
                str(gpkg_path),
                ego.center.x,
                ego.center.y,
                ego.center.heading,
                ego.rear_axle.x,
                ego.rear_axle.y,
                ego.rear_axle.heading,
                layer_codes,
                layer_colors,
                x_range[0],
                x_range[1],
                y_range[0],
                y_range[1],
                112,
                112,
                0.5,
                th,
                ego_long,
                ego_w_px,
                ego_f_px,
                ego_r_px,
                boxes_np,
                1,
            )
            np.testing.assert_array_equal(out[:, :, 0], ref[:, :, 0])
            for c_idx, cname in [(1, "agents"), (2, "roadmap"), (3, "baseline")]:
                rm = ref[:, :, c_idx] > 0
                om = out[:, :, c_idx] > 0
                uni = int(np.count_nonzero(rm | om))
                iou = float(np.count_nonzero(rm & om)) / float(uni) if uni else 1.0
                min_iou = 0.999 if (c_idx == 3 and th == 1) else 0.98
                assert iou >= min_iou, f"h={heading} th={th} {cname} IoU={iou:.5f} < {min_iou}"


def test_fast_pdf_string_booleans_sharded_parquets_and_corrupt_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from nuplan._fast.fast_pdf import render_metric_summary_fast_pdf

    # 1. String booleans + sharded parquets for the same metric must merge into 1 page without crashing
    m_dir = tmp_path / "metrics_sharded"
    m_dir.mkdir()
    for part in (0, 1):
        tbl = pa.table(
            {
                "log_name": [f"log_{part}_{i}" for i in range(4)],
                "scenario_name": [f"scen_{part}_{i}" for i in range(4)],
                "scenario_type": ["starting_left_turn"] * 4,
                "planner_name": ["PlannerA"] * 4,
                "metric_computator": ["shared_bool_metric"] * 4,
                "metric_statistics_name": ["shared_bool_metric"] * 4,
                "metric_score": [1.0, 0.0, 1.0, float("nan")],
                "metric_score_unit": ["score"] * 4,
                "metric_category": ["Planning"] * 4,
                "stat0_stat_type": ["BOOLEAN"] * 4,
                "stat0_stat_unit": ["boolean"] * 4,
                "stat0_stat_value": ["True", "False", "true", "nan"],
            }
        )
        pq.write_table(tbl, m_dir / f"shared_bool_metric_part{part}.parquet")

    pdf_out = tmp_path / "merged.pdf"
    ok = render_metric_summary_fast_pdf(m_dir, tmp_path / "agg_sharded", pdf_out, num_bins=10)
    assert ok is True and pdf_out.is_file()
    raw = pdf_out.read_bytes()
    assert b"/Count 1" in raw, "Sharded parquets for one metric should merge onto 1 page"

    # 2. Unparseable string stat_value must return False cleanly (never raise ValueError) and fall back in callback
    bad_dir = tmp_path / "metrics_bad"
    bad_dir.mkdir()
    bad_tbl = pa.table(
        {
            "log_name": ["l0", "l1"],
            "scenario_name": ["s0", "s1"],
            "scenario_type": ["starting_left_turn", "starting_left_turn"],
            "planner_name": ["PlannerA", "PlannerA"],
            "metric_computator": ["weird_metric", "weird_metric"],
            "metric_statistics_name": ["weird_metric", "weird_metric"],
            "metric_score": [0.5, 0.7],
            "metric_score_unit": ["score", "score"],
            "metric_category": ["Planning", "Planning"],
            "stat0_stat_type": ["MAX", "MAX"],
            "stat0_stat_unit": ["meters", "meters"],
            "stat0_stat_value": ["not_a_number", "also_bad"],
        }
    )
    pq.write_table(bad_tbl, bad_dir / "weird_metric.parquet")
    assert render_metric_summary_fast_pdf(bad_dir, tmp_path / "agg_bad", tmp_path / "bad.pdf", num_bins=10) is False

    # MetricSummaryCallback must catch fast-PDF False cleanly when a normal float parquet is present
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_PDF", "1")
    out_cb = tmp_path / "cb_out"
    MetricSummaryCallback(
        metric_save_path=str(m_dir),
        metric_aggregator_save_path=str(tmp_path / "agg"),
        summary_output_path=str(out_cb),
        num_bins=10,
        pdf_file_name="merged_cb.pdf",
    ).on_run_simulation_end()
    assert (out_cb / "merged_cb.pdf").is_file()


def test_r2_planar_raster_zero_copy_and_unclipped_border_exactness(tmp_path: Path) -> None:
    """Verify planar CHW->HWC zero-copy view, to_feature_tensor() zero-copy, and 0-diff unclipped roadmap."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")
    torch = pytest.importorskip("torch")
    import cv2

    from nuplan.planning.training.preprocessing.features.raster import Raster

    gpkg_path, _mroot, _mver, _mname, x0, y0 = _write_epsg4326_gpkg(tmp_path)
    cx, cy, h = x0 + 52.0, y0 + 1.85, 0.65
    out = cpp.render_raster_raw_c(
        str(gpkg_path),
        cx,
        cy,
        h,
        cx,
        cy,
        h,
        [0, 6, 4, 5],
        [1.0, 1.0, 0.5, 0.5],
        -28.0,
        28.0,
        -28.0,
        28.0,
        112,
        112,
        0.5,
        2,
        0.25,
        4,
        8,
        2,
        np.empty((0, 5), dtype=np.float64),
        1,
    )
    assert out.shape == (112, 112, 4) and out.dtype == np.float32
    # Transposing HWC -> CHW must ALREADY be C-contiguous & writeable (zero-copy torch.from_numpy!)
    chw_view = out.transpose((2, 0, 1))
    assert chw_view.flags.c_contiguous is True and chw_view.flags.writeable is True

    r_feat = Raster(data=out)
    r_ten = r_feat.to_feature_tensor()
    assert isinstance(r_ten.data, torch.Tensor)
    assert r_ten.data.shape == (4, 112, 112)
    assert r_ten.data.data_ptr() == out.ctypes.data, "Expected zero-copy Raster.to_feature_tensor()"
    r_col = Raster.collate([r_ten])
    assert r_col.data.shape == (1, 4, 112, 112)
    assert r_col.data.data_ptr() == out.ctypes.data

    # Verify roadmap channel matches exact unclipped expanded canvas with 0 pixel diffs!
    prims = cpp.extract_raster_map_primitives_c(str(gpkg_path), cx, cy, h, [0, 6, 4, 5], 28.0, 0.5, 12, 13, True, 1)
    big_rm = np.zeros((512, 512), dtype=np.float32)
    for (coords_i32, offs_i32), col in zip(prims[0], [1.0, 1.0, 0.5, 0.5]):
        for i in range(len(offs_i32) - 1):
            pts = coords_i32[offs_i32[i] : offs_i32[i + 1]] + (200 << 12)
            cv2.fillPoly(big_rm, [pts], col, cv2.LINE_AA, shift=12)
    rm_unclipped = big_rm[200:312, 200:312][::-1]
    np.testing.assert_array_equal(out[:, :, 2], rm_unclipped)


def test_r2_fused_ml_trajectory_and_pack_ego_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fused build_ml_trajectory_arrays_c & pack_ego_states_f64_c match Python reference bit-for-bit."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    from collections import deque

    from nuplan._fast.trajectory import build_ml_trajectory_fast
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _transform_predictions_to_arrays_fast
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    vp = get_pacifica_parameters()
    hist_list = [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(664000.0 + i * 0.5, 3997200.0 + i * 0.1, 0.2 + 0.01 * i),
            rear_axle_velocity_2d=StateVector2D(5.0 + 0.05 * i, 0.02 * i),
            rear_axle_acceleration_2d=StateVector2D(0.5, -0.05),
            tire_steering_angle=0.03,
            time_point=TimePoint(1_000_000 + i * 100_000),
            vehicle_parameters=vp,
        )
        for i in range(10)
    ]
    pred_f32 = np.column_stack(
        [
            np.arange(1, 17, dtype=np.float32) * 2.5,
            np.sin(np.arange(1, 17, dtype=np.float32) * 0.1) * 0.4,
            np.linspace(0.0, 0.35, 16, dtype=np.float32),
        ]
    )

    for math_mode in ("algo_exact", "math_exact"):
        monkeypatch.setenv("NUPLAN_MATH_MODE", math_mode)
        ego_f64, ts_i64 = cpp.pack_ego_states_f64_c(hist_list, math_mode == "math_exact")
        assert ego_f64.shape == (10, 7) and ts_i64.shape == (10,)
        for i, st in enumerate(hist_list):
            assert int(ts_i64[i]) == st.time_point.time_us
            assert ego_f64[i, 0] == st.rear_axle.x and ego_f64[i, 1] == st.rear_axle.y

        # Compare fused C++20 path (passing a deque directly!) vs reference from_ego_arrays
        traj_fast = build_ml_trajectory_fast(InterpolatedTrajectory, pred_f32, deque(hist_list), 8.0, 0.5)
        assert traj_fast is not None
        ft, ap, vb, ab = _transform_predictions_to_arrays_fast(pred_f32, hist_list, 8.0, 0.5)
        traj_ref = InterpolatedTrajectory.from_ego_arrays(hist_list[-1], ft, ap, vb, ab)

        np.testing.assert_array_equal(traj_fast._fast_times_us, traj_ref._fast_times_us)
        assert traj_fast._fast_times_list == traj_ref._fast_times_list
        np.testing.assert_allclose(traj_fast._fast_linear, traj_ref._fast_linear, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(traj_fast._fast_heading_raw, traj_ref._fast_heading_raw, rtol=0.0, atol=1e-13)
        np.testing.assert_allclose(
            traj_fast._fast_heading_unwrapped, traj_ref._fast_heading_unwrapped, rtol=0.0, atol=1e-13
        )
        # Verify lazy materialization produces identical EgoStates
        s_fast = traj_fast.get_sampled_trajectory()
        s_ref = traj_ref.get_sampled_trajectory()
        assert len(s_fast) == len(s_ref) == 17
        for a, b in zip(s_fast, s_ref):
            assert a.time_us == b.time_us
            assert abs(a.rear_axle.x - b.rear_axle.x) < 1e-12
            assert abs(a.rear_axle.y - b.rear_axle.y) < 1e-12
            assert abs(a.rear_axle.heading - b.rear_axle.heading) < 1e-12

    # Edge case: short history (< 2) returns None cleanly
    assert build_ml_trajectory_fast(InterpolatedTrajectory, pred_f32, hist_list[:1], 8.0, 0.5) is None


def test_r2_fast_feature_tensor_collate_and_planner_report_stats() -> None:
    """Verify fast to_feature_tensor/collate preserve shapes/isolation and PlannerReport stats match."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.simulation.planner.planner_report import MLPlannerReport
    from nuplan.planning.training.preprocessing.features.agents import Agents
    from nuplan.planning.training.preprocessing.features.generic_agents import GenericAgents
    from nuplan.planning.training.preprocessing.features.vector_map import VectorMap
    from nuplan.planning.training.preprocessing.features.vector_set_map import VectorSetMap

    vsm = VectorSetMap(
        coords={"LANE": [np.ones((4, 5, 2), dtype=np.float32)]},
        traffic_light_data={"LANE": [np.ones((4, 5, 4), dtype=np.float32)]},
        availabilities={"LANE": [np.ones((4, 5), dtype=bool)]},
    )
    vsm_c = VectorSetMap.collate([vsm.to_feature_tensor()])
    assert isinstance(vsm_c.coords["LANE"][0], torch.Tensor)
    assert vsm_c.coords["LANE"][0].shape == (4, 5, 2) and vsm_c.coords["LANE"][0].is_contiguous()
    # Mutating outer list must not mutate input
    vsm_t = vsm.to_feature_tensor()
    vsm_c2 = VectorSetMap.collate([vsm_t])
    vsm_c2.coords["LANE"].append(vsm_c2.coords["LANE"][0])
    assert len(vsm_t.coords["LANE"]) == 1

    gag = GenericAgents(
        ego=[np.zeros((5, 7), dtype=np.float32)],
        agents={"VEHICLE": [np.zeros((5, 2, 8), dtype=np.float32)]},
    )
    gag_c = GenericAgents.collate([gag.to_feature_tensor()])
    assert gag_c.ego[0].shape == (5, 7) and gag_c.agents["VEHICLE"][0].shape == (5, 2, 8)

    ag = Agents(ego=[np.zeros((5, 3), dtype=np.float32)], agents=[np.zeros((5, 2, 8), dtype=np.float32)])
    ag_c = Agents.collate([ag.to_feature_tensor()])
    assert ag_c.ego[0].shape == (5, 3) and ag_c.agents[0].shape == (5, 2, 8)

    vm = VectorMap(
        coords=[np.zeros((3, 2, 2), dtype=np.float32)],
        lane_groupings=[[np.array([0, 1, 2], dtype=np.int64)]],
        multi_scale_connections=[{1: np.array([[0, 1], [1, 2]], dtype=np.int64)}],
        on_route_status=[np.zeros((3, 2), dtype=np.float32)],
        traffic_light_data=[np.zeros((3, 4), dtype=np.float32)],
    )
    vm_c = VectorMap.collate([vm.to_feature_tensor()])
    assert vm_c.coords[0].shape == (3, 2, 2) and vm_c.multi_scale_connections[0][1].shape == (2, 2)

    rep = MLPlannerReport(
        compute_trajectory_runtimes=[0.01, 0.02, 0.03],
        feature_building_runtimes=[0.005, 0.006, 0.007],
        inference_runtimes=[0.002, 0.003, 0.004],
    )
    stats = rep.compute_summary_statistics()
    assert abs(float(stats["compute_trajectory_runtimes_mean"]) - 0.02) < 1e-12
    assert abs(float(stats["feature_building_runtimes_median"]) - 0.006) < 1e-12
    assert abs(float(stats["inference_runtimes_std"]) - float(np.std([0.002, 0.003, 0.004]))) < 1e-12


def test_r3_ml_trajectory_non_binary_step_subclass_degenerate_and_checkpoint_step_order(tmp_path: Path) -> None:
    """Regression tests for np.arange 0.1s/0.2s parity, EgoState subclass fallback, bounded n_grid, NaN fallback, and step ordering."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    from nuplan._fast.trajectory import build_ml_trajectory_fast
    from nuplan.planning.script.builders.utils.utils_checkpoint import find_last_checkpoint_in_dir
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import _get_fixed_timesteps
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    vp = get_pacifica_parameters()
    hist = [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(664000.0 + i * 0.5, 3997200.0 + i * 0.1, 0.2 + 0.01 * i),
            rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.2, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(1_624_365_213_000_000 + i * 100_000),
            vehicle_parameters=vp,
        )
        for i in range(6)
    ]

    # 1. Exact 0-us parity for non-binary step intervals including 10Hz 8.0s (80 poses!)
    for horizon, step in [(1.4, 0.1), (3.0, 0.1), (6.0, 0.2), (8.0, 0.1), (8.0, 0.5)]:
        ts_py = _get_fixed_timesteps(hist[-1], horizon, step)
        n_pred = len(ts_py)
        pred = np.column_stack(
            [
                np.arange(1, n_pred + 1, dtype=np.float32) * 0.5,
                np.zeros(n_pred, dtype=np.float32),
                np.zeros(n_pred, dtype=np.float32),
            ]
        )
        traj = build_ml_trajectory_fast(InterpolatedTrajectory, pred, hist, horizon, step)
        assert traj is not None, f"build_ml_trajectory_fast returned None for horizon={horizon}, step={step}"
        py_us = np.array([int(t * 1e6) for t in ts_py], dtype=np.int64)
        np.testing.assert_array_equal(traj._fast_times_us[1:], py_us)

    # 2. Subclassed EgoState overriding rear_axle must fall back cleanly (return None, never wrong coords)
    class CustomEgo(EgoState):
        @property
        def rear_axle(self) -> StateSE2:
            return StateSE2(123.0, 456.0, 0.5)

    ce = CustomEgo(hist[-1].car_footprint, hist[-1].dynamic_car_state, 0.0, True, hist[-1].time_point)
    assert cpp.pack_ego_states_f64_c([ce], False) is None
    pred16 = np.column_stack([np.arange(1, 17, dtype=np.float32) * 2.0, np.zeros(16, dtype=np.float32), np.zeros(16, dtype=np.float32)])
    assert build_ml_trajectory_fast(InterpolatedTrajectory, pred16, hist[:-1] + [ce], 8.0, 0.5) is None

    # 3. Tiny dt (1us) must hit bounded n_grid guard and return None immediately instead of OOM
    hist_tiny = [
        EgoState.build_from_rear_axle(StateSE2(0, 0, 0), StateVector2D(5, 0), StateVector2D(0, 0), 0, TimePoint(1_000_000), vp),
        EgoState.build_from_rear_axle(StateSE2(0.01, 0, 0), StateVector2D(5, 0), StateVector2D(0, 0), 0, TimePoint(1_000_001), vp),
    ]
    assert build_ml_trajectory_fast(InterpolatedTrajectory, pred16, hist_tiny, 8.0, 0.5) is None

    # 4. Non-finite predictions return None cleanly for Python fallback parity
    pred_nan = pred16.copy()
    pred_nan[2, 2] = np.nan
    assert build_ml_trajectory_fast(InterpolatedTrajectory, pred_nan, hist, 8.0, 0.5) is None
    pred_inf = pred16.copy()
    pred_inf[2, 0] = np.inf
    assert build_ml_trajectory_fast(InterpolatedTrajectory, pred_inf, hist, 8.0, 0.5) is None

    # 5. find_last_checkpoint_in_dir picks highest integer step within same epoch, while preferring plain epoch=K
    ckpt_dir = tmp_path / "exp_steps" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    for name in ("epoch=1-step=5.safetensors", "epoch=1-step=10.safetensors", "epoch=1-step=20.safetensors"):
        (ckpt_dir / name).write_bytes(b"x")
    assert find_last_checkpoint_in_dir(tmp_path, Path("exp_steps")) == ckpt_dir / "epoch=1-step=20.safetensors"
    (ckpt_dir / "epoch=1.safetensors").write_bytes(b"x")
    assert find_last_checkpoint_in_dir(tmp_path, Path("exp_steps")) == ckpt_dir / "epoch=1.safetensors"
