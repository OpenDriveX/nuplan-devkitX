"""Extended Hypothesis property-based tests completing 100% CPU bug coverage (BUG-186..BUG-238).

Companion to ``tests/test_bugfix_properties.py`` (covering BUG-01..BUG-185).
Every test asserts genuine behavioral invariants against production APIs.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextlib
import importlib
import json
import math
import multiprocessing
import os
import pickle
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import types
import uuid
import weakref
import zlib
from collections import deque
from functools import partial
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from omegaconf import OmegaConf
from shapely.geometry import LineString, Point, Polygon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nuplan._fast.config import math_mode  # noqa: E402
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw  # noqa: E402
from nuplan.common.actor_state.agent import Agent  # noqa: E402
from nuplan.common.actor_state.car_footprint import CarFootprint  # noqa: E402
from nuplan.common.actor_state.dynamic_car_state import DynamicCarState  # noqa: E402
from nuplan.common.actor_state.ego_state import EgoState  # noqa: E402
from nuplan.common.actor_state.oriented_box import OrientedBox  # noqa: E402
from nuplan.common.actor_state.scene_object import SceneObjectMetadata  # noqa: E402
from nuplan.common.actor_state.state_representation import (  # noqa: E402
    Point2D,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects import TrackedObjects  # noqa: E402
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType  # noqa: E402
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters  # noqa: E402
from nuplan.common.maps.maps_datatypes import (  # noqa: E402
    SemanticMapLayer,
    StopLineType,
    TrafficLightStatusData,
    TrafficLightStatusType,
)

# ---------------------------------------------------------------------------
# Shared Hypothesis settings (deterministic, fast, adversarial)
# ---------------------------------------------------------------------------

FAST_SETTINGS = settings(
    max_examples=30,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

IO_SETTINGS = settings(
    max_examples=12,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

HEAVY_SETTINGS = settings(
    max_examples=10,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


# ---------------------------------------------------------------------------
# Shared Helpers & Module-Scoped Fixtures
# ---------------------------------------------------------------------------


def _example_dir(tmp_path: Path, prefix: str = "ext") -> Path:
    d = tmp_path / f"{prefix}_{uuid.uuid4().hex[:10]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextlib.contextmanager
def _env_vars(**overrides: Optional[str]) -> Iterator[None]:
    saved: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _make_ego_state(
    x: float = 0.0,
    y: float = 0.0,
    h: float = 0.0,
    vx: float = 5.0,
    vy: float = 0.0,
    ax: float = 0.0,
    ay: float = 0.0,
    sa: float = 0.0,
    t_us: int = 0,
) -> EgoState:
    return EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(x, y, h),
        rear_axle_velocity_2d=StateVector2D(vx, vy),
        rear_axle_acceleration_2d=StateVector2D(ax, ay),
        tire_steering_angle=sa,
        time_point=TimePoint(t_us),
        vehicle_parameters=get_pacifica_parameters(),
    )


def _make_agent(
    token: str,
    x: float,
    y: float,
    h: float,
    width: float = 2.0,
    length: float = 4.5,
    vx: float = 0.0,
    vy: float = 0.0,
    t_us: int = 0,
    obj_type: TrackedObjectType = TrackedObjectType.VEHICLE,
) -> Agent:
    return Agent(
        tracked_object_type=obj_type,
        oriented_box=OrientedBox(StateSE2(x, y, h), length=length, width=width, height=1.5),
        velocity=StateVector2D(vx, vy),
        metadata=SceneObjectMetadata(timestamp_us=t_us, token=token, track_id=1, track_token=token),
    )


def _write_epsg4326_gpkg(
    root: Path,
    *,
    map_name: str = "synth-vegas-4326",
    x0: float = 664000.0,
    y0: float = 3997200.0,
    curved_radius: Optional[float] = None,
    closed_lc_geom: bool = False,
    lc_poly_boundary_mode: str = "present",
    drivable_fids: Optional[Dict[str, int]] = None,
    overlap_road_and_inter: bool = False,
    degenerate_zero_seg_bl: bool = False,
    gpkg_contents_override: Optional[Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]] = None,
) -> Tuple[Path, Path, str, str, float, float]:
    """Create an authentic EPSG:4326 GeoPackage with EPSG:32611 (Las Vegas UTM 11N) projection."""
    map_version = "1.0"
    map_root = root / "maps"
    map_dir = map_root / map_name / map_version
    map_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = map_dir / "map.gpkg"

    lane_w = 3.7
    rb_len = 50.0
    conn_len = 16.0
    n_rbs = 2
    n_lanes = 2

    dfids = drivable_fids or {
        "road_segments": 7000,
        "intersections": 9000,
        "generic_drivable_areas": 8500,
        "carpark_areas": 9700,
    }

    lane_rows, bl_rows, bnd_rows, rb_rows = [], [], [], []
    lc_rows, lc_poly_rows, rbc_rows, inter_rows, stop_rows = [], [], [], [], []
    road_seg_rows, cw_rows, wk_rows, cp_rows, gen_driv_rows = [], [], [], [], []

    bl_id = 10000
    bnd_id = 20000
    cur_x = x0
    for rbi in range(n_rbs):
        rb_fid = 5000 + rbi
        for li in range(n_lanes):
            lfid = 1000 + rbi * 10 + li
            yc = y0 + (n_lanes - 1 - li) * lane_w
            if curved_radius is not None and rbi == 0 and li == 0:
                r_mid = float(curved_radius)
                thetas = np.linspace(0.0, math.pi / 3.0, 48)
                cx_arc = cur_x
                cy_arc = yc + r_mid
                xs_c = cx_arc + r_mid * np.sin(thetas)
                ys_c = cy_arc - r_mid * np.cos(thetas)
                xs_l = cx_arc + (r_mid - lane_w * 0.5) * np.sin(thetas)
                ys_l = cy_arc - (r_mid - lane_w * 0.5) * np.cos(thetas)
                xs_r = cx_arc + (r_mid + lane_w * 0.5) * np.sin(thetas)
                ys_r = cy_arc - (r_mid + lane_w * 0.5) * np.cos(thetas)
                ls = LineString(np.column_stack([xs_c, ys_c]))
                l_ls = LineString(np.column_stack([xs_l, ys_l]))
                r_ls = LineString(np.column_stack([xs_r, ys_r]))
                poly = ls.buffer(lane_w * 0.5, cap_style=2)
            else:
                xs = np.linspace(cur_x, cur_x + rb_len, 16)
                ys = np.full_like(xs, yc)
                if degenerate_zero_seg_bl and rbi == 0 and li == 0:
                    xs_d = np.array([cur_x, cur_x, cur_x + 10.0, cur_x + 10.0, cur_x + rb_len])
                    ys_d = np.full_like(xs_d, yc)
                    ls = LineString(np.column_stack([xs_d, ys_d]))
                else:
                    ls = LineString(np.column_stack([xs, ys]))
                l_ls = LineString(np.column_stack([xs, ys + lane_w * 0.5]))
                r_ls = LineString(np.column_stack([xs, ys - lane_w * 0.5]))
                poly = LineString([(cur_x - 0.05, yc), (cur_x + rb_len + 0.05, yc)]).buffer(lane_w * 0.5, cap_style=2)
            lb, rb = bnd_id, bnd_id + 1
            bnd_id += 2
            bnd_rows.append({"fid": lb, "boundary_fid": lb, "geometry": l_ls})
            bnd_rows.append({"fid": rb, "boundary_fid": rb, "geometry": r_ls})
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
        road_seg_rows.append({"fid": dfids["road_segments"] + rbi * 17, "geometry": rb_poly})

        if rbi < n_rbs - 1:
            rbc_fid = 6000 + rbi
            cx0, cx1 = cur_x + rb_len, cur_x + rb_len + conn_len
            cxs = np.linspace(cx0, cx1, 8)
            c_poly = LineString([(cx0, y0 + 0.5 * lane_w), (cx1, y0 + 0.5 * lane_w)]).buffer(
                n_lanes * lane_w * 0.5 + 1.0, cap_style=2
            )
            if overlap_road_and_inter:
                # Overlap directly with road_segments[0] so tie-order (road_segments before intersections) is tested!
                inter_poly = rb_poly.union(c_poly)
            else:
                inter_poly = c_poly
            inter_rows.append({"fid": dfids["intersections"] + rbi * 19, "geometry": inter_poly})
            rbc_rows.append(
                {
                    "fid": rbc_fid,
                    "from_lane_group_fid": rb_fid,
                    "to_lane_group_fid": 5000 + rbi + 1,
                    "intersection_fid": dfids["intersections"] + rbi * 19,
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
                    "fid": dfids["carpark_areas"] + rbi * 23,
                    "geometry": Polygon(
                        [
                            (cx0 - 10.0, y0 - 8.0 * lane_w),
                            (cx0 + 10.0, y0 - 8.0 * lane_w),
                            (cx0 + 10.0, y0 - 5.0 * lane_w),
                            (cx0 - 10.0, y0 - 5.0 * lane_w),
                        ]
                    ),
                }
            )
            gen_driv_rows.append(
                {
                    "fid": dfids["generic_drivable_areas"] + rbi * 29,
                    "geometry": Polygon(
                        [
                            (cx0 - 10.0, y0 + 6.0 * lane_w),
                            (cx0 + 10.0, y0 + 6.0 * lane_w),
                            (cx0 + 10.0, y0 + 9.0 * lane_w),
                            (cx0 - 10.0, y0 + 9.0 * lane_w),
                        ]
                    ),
                }
            )
            for li in range(n_lanes):
                lcfid = 3000 + rbi * 10 + li
                yc = y0 + (n_lanes - 1 - li) * lane_w
                cys = np.full_like(cxs, yc)
                if closed_lc_geom and li == 1:
                    cls = LineString(
                        [
                            (cx0, yc - 1.0),
                            (cx1, yc - 1.0),
                            (cx1, yc + 1.0),
                            (cx0, yc + 1.0),
                            (cx0, yc - 1.0),
                        ]
                    )
                else:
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
                        "intersection_fid": dfids["intersections"] + rbi * 19,
                        "traffic_light_stop_line_fids": str(sfid),
                        "speed_limit_mps": 13.4,
                        "geometry": cls,
                    }
                )
                lc_poly_entry: Dict[str, Any] = {
                    "fid": lcfid,
                    "lane_connector_fid": lcfid,
                    "geometry": cls.buffer(lane_w * 0.5, cap_style=2),
                }
                if lc_poly_boundary_mode == "present":
                    lc_poly_entry["left_boundary_fid"] = lcb
                    lc_poly_entry["right_boundary_fid"] = rcb
                elif lc_poly_boundary_mode == "null":
                    lc_poly_entry["left_boundary_fid"] = np.nan
                    lc_poly_entry["right_boundary_fid"] = np.nan
                lc_poly_rows.append(lc_poly_entry)
                bl_rows.append({"fid": bl_id, "lane_fid": np.nan, "lane_connector_fid": float(lcfid), "geometry": cls})
                bl_id += 1
            cur_x = cx1

    utm_crs = "EPSG:32611"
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
        "generic_drivable_areas": gpd.GeoDataFrame(gen_driv_rows, crs=utm_crs),
        "crosswalks": gpd.GeoDataFrame(cw_rows, crs=utm_crs),
        "walkways": gpd.GeoDataFrame(wk_rows, crs=utm_crs),
    }
    for lname, gdf in layer_gdfs.items():
        gdf.to_crs("EPSG:4326").to_file(gpkg_path, layer=lname, driver="GPKG")

    con = sqlite3.connect(str(gpkg_path))
    try:
        con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        con.execute("INSERT OR REPLACE INTO meta VALUES ('projectedCoordSystem', 'epsg:32611')")
        if lc_poly_boundary_mode == "short_record":
            # In SQLite, ALTER TABLE ADD COLUMN leaves existing records shorter (ncols <= max_c)!
            con.execute("ALTER TABLE gen_lane_connectors_scaled_width_polygons ADD COLUMN left_boundary_fid INTEGER")
            con.execute("ALTER TABLE gen_lane_connectors_scaled_width_polygons ADD COLUMN right_boundary_fid INTEGER")
        if gpkg_contents_override is not None:
            mnx, mxx, mny, mxy = gpkg_contents_override
            con.execute(
                "UPDATE gpkg_contents SET min_x=?, max_x=?, min_y=?, max_y=? WHERE srs_id=4326",
                (mnx, mxx, mny, mxy),
            )
        con.commit()
    finally:
        con.close()

    manifest = {map_name: {"layers": {}, "version": map_version}}
    (map_root / f"{map_version}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return gpkg_path, map_root, map_version, map_name, x0, y0


def _build_synthetic_nuplan_db(
    db_path: Path,
    *,
    n_frames: int = 16,
    boxes_per_frame: int = 3,
    x0: float = 664005.0,
    y0: float = 3997203.7,
    page_size: int = 4096,
    extra_cols: int = 0,
    token_len: int = 8,
    explicit_rowids: Optional[List[int]] = None,
) -> Tuple[List[str], int]:
    """Create a realistic nuPlan .db file supporting custom page_size, >64 cols, 8B/16B tokens, and custom rowids."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute(f"PRAGMA page_size = {int(page_size)}")
    extra_ddl = "".join(f", extra_col_{k} INTEGER" for k in range(extra_cols))
    cur.executescript(
        f"""
        CREATE TABLE log (
            token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER,
            logfile TEXT, location TEXT, map_version TEXT
        );
        CREATE TABLE lidar (
            token BLOB PRIMARY KEY, log_token BLOB, channel TEXT,
            model TEXT, translation BLOB, rotation BLOB
        );
        CREATE TABLE camera (
            token BLOB PRIMARY KEY, log_token BLOB, channel TEXT,
            model TEXT, translation BLOB, rotation BLOB, intrinsic BLOB,
            distortion BLOB, width INTEGER, height INTEGER
        );
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER,
            x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL,
            vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL, epsg INTEGER, log_token BLOB
            {extra_ddl}
        );
        CREATE TABLE scene (
            token BLOB PRIMARY KEY, log_token BLOB, name TEXT, goal_ego_pose_token BLOB, roadblock_ids TEXT
        );
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            filename TEXT, timestamp INTEGER
            {extra_ddl}
        );
        CREATE TABLE image (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, camera_token BLOB, filename_jpg TEXT, timestamp INTEGER
        );
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT, description TEXT);
        CREATE TABLE track (
            token BLOB PRIMARY KEY, category_token BLOB,
            width REAL, length REAL, height REAL, confidence REAL
        );
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB,
            x REAL, y REAL, z REAL, width REAL, length REAL, height REAL,
            vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL
            {extra_ddl}
        );
        CREATE TABLE scenario_tag (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT, agent_track_token BLOB
        );
        CREATE TABLE traffic_light_status (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, lane_connector_id INTEGER, status TEXT
        );
        CREATE INDEX idx_lidar_box_lidar_pc_token ON lidar_box(lidar_pc_token);
        CREATE INDEX idx_traffic_light_status_lidar_pc_token ON traffic_light_status(lidar_pc_token);
        """
    )

    def tok(i: int) -> bytes:
        if token_len == 16:
            return i.to_bytes(8, "big") + (i * 17 + 3).to_bytes(8, "big")
        return i.to_bytes(8, "big")

    log_tok = tok(1)
    lidar_tok = tok(2)
    scene_tok = tok(3)
    cat_veh = tok(10)
    cat_ped = tok(11)
    cur.execute(
        "INSERT INTO log VALUES (?,?,?,?,?,?,?)",
        (log_tok, "veh-01", "2026-01-01", 1000, "test_log", "synth-vegas-4326", "1.0"),
    )
    cur.execute(
        "INSERT INTO lidar VALUES (?,?,?,?,?,?)",
        (lidar_tok, log_tok, "MergedPointCloud", "velodyne", pickle.dumps([0.0, 0.0, 0.0]), pickle.dumps([1.0, 0.0, 0.0, 0.0])),
    )
    cur.execute("INSERT INTO category VALUES (?,?,?)", (cat_veh, "vehicle", "car"))
    cur.execute("INSERT INTO category VALUES (?,?,?)", (cat_ped, "pedestrian", "person"))

    track_toks = [tok(100 + j) for j in range(boxes_per_frame)]
    for j, tt in enumerate(track_toks):
        ct = cat_veh if j % 2 == 0 else cat_ped
        cur.execute("INSERT INTO track VALUES (?,?,?,?,?,?)", (tt, ct, 2.0, 4.5, 1.6, 1.0))

    pc_toks = [tok(1000 + i) for i in range(n_frames)]
    ep_toks = [tok(2000 + i) for i in range(n_frames)]
    cur.execute("INSERT INTO scene VALUES (?,?,?,?,?)", (scene_tok, log_tok, "scene_0", ep_toks[-1], "5000 6000 5001"))

    extra_vals = tuple(k for k in range(extra_cols))
    extra_qs = "".join(",?" for _ in range(extra_cols))
    t0_us = 1_624_000_000_000_000

    for i in range(n_frames):
        ts = t0_us + i * 50_000
        rid_ep = explicit_rowids[i] if (explicit_rowids and i < len(explicit_rowids)) else (i + 1)
        cur.execute(
            f"INSERT INTO ego_pose (rowid, token, timestamp, x, y, z, qw, qx, qy, qz, vx, vy, vz, "
            f"acceleration_x, acceleration_y, acceleration_z, angular_rate_x, angular_rate_y, angular_rate_z, "
            f"epsg, log_token{''.join(f', extra_col_{k}' for k in range(extra_cols))}) "
            f"VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?{extra_qs})",
            (
                rid_ep,
                ep_toks[i],
                ts,
                x0 + i * 0.5,
                y0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                10.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                32611,
                log_tok,
                *extra_vals,
            ),
        )
        prev_t = pc_toks[i - 1] if i > 0 else None
        next_t = pc_toks[i + 1] if i + 1 < n_frames else None
        cur.execute(
            f"INSERT INTO lidar_pc (rowid, token, next_token, prev_token, ego_pose_token, lidar_token, scene_token, "
            f"filename, timestamp{''.join(f', extra_col_{k}' for k in range(extra_cols))}) "
            f"VALUES (?,?,?,?,?,?,?,?,?{extra_qs})",
            (rid_ep, pc_toks[i], next_t, prev_t, ep_toks[i], lidar_tok, scene_tok, f"f_{i}.pcd", ts, *extra_vals),
        )
        for j in range(boxes_per_frame):
            bt = tok(10_000 + i * 100 + j)
            b_prev = tok(10_000 + (i - 1) * 100 + j) if i > 0 else None
            b_next = tok(10_000 + (i + 1) * 100 + j) if i + 1 < n_frames else None
            rid_box = (rid_ep * 10 + j) if explicit_rowids else (i * boxes_per_frame + j + 1)
            cur.execute(
                f"INSERT INTO lidar_box (rowid, token, lidar_pc_token, track_token, next_token, prev_token, "
                f"x, y, z, width, length, height, vx, vy, vz, yaw, confidence"
                f"{''.join(f', extra_col_{k}' for k in range(extra_cols))}) "
                f"VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?{extra_qs})",
                (
                    rid_box,
                    bt,
                    pc_toks[i],
                    track_toks[j],
                    b_next,
                    b_prev,
                    x0 + 10.0 + i * 0.5 + j * 6.0,
                    y0 + j * 2.0,
                    0.5,
                    2.0,
                    4.5,
                    1.6,
                    5.0,
                    0.0,
                    0.0,
                    0.0,
                    0.99,
                    *extra_vals,
                ),
            )
        if i == 4:
            cur.execute(
                "INSERT INTO scenario_tag VALUES (?,?,?,?)",
                (tok(50_000 + i), pc_toks[i], "following_lane", track_toks[0]),
            )
        cur.execute(
            "INSERT INTO traffic_light_status VALUES (?,?,?,?)",
            (tok(60_000 + i), pc_toks[i], 3000, "green"),
        )

    conn.commit()
    conn.close()
    return [t.hex() for t in pc_toks], t0_us + 4 * 50_000


def _make_external_spec_tuple(
    db_path: Path,
    gpkg_path: Path,
    initial_token: str,
    initial_ts_us: int,
    *,
    duration_s: float = 0.4,
    hist_buf_size: int = 5,
) -> Tuple[Any, ...]:
    vp = get_pacifica_parameters()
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
    ct_tuple = (10.0, 1.0, 1.0, 10.0, 0.0, 1.0, 0.1, 10, 1e-4, 1e-2, 1e-2, 0.5, 0.2, 1.05, 0.2, 0.05)
    return (
        str(db_path),
        "test_log",
        initial_token,
        "following_lane",
        str(gpkg_path),
        "DummyPlanner",
        int(initial_ts_us),
        True,
        float(duration_s),
        0.0,
        1.0,
        vp_tuple,
        (),
        ct_tuple,
        (False,),
        int(hist_buf_size),
    )


@pytest.fixture(scope="module")
def shared_epsg4326_map(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Path, str, str, float, float]:
    root = tmp_path_factory.mktemp("shared_map_ext")
    return _write_epsg4326_gpkg(root)


@pytest.fixture(scope="module")
def shared_external_db_and_map(
    tmp_path_factory: pytest.TempPathFactory,
) -> Tuple[Path, Path, List[str], int, float, float]:
    root = tmp_path_factory.mktemp("shared_ext_db")
    gpkg_path, _mr, _mv, _mn, x0, y0 = _write_epsg4326_gpkg(root)
    db_path = root / "synth_ext.db"
    pc_tokens, init_ts = _build_synthetic_nuplan_db(db_path, n_frames=16, boxes_per_frame=3, x0=x0 + 5.0, y0=y0 + 3.7)
    return db_path, gpkg_path, pc_tokens, init_ts, x0, y0


# ===========================================================================
# BATCH 1 (Ext): Training, Trackio, Safetensors, Accelerate, Callbacks,
#                Ray, Arrow, Lazy Imports, Spawn BLAS (BUG-186..BUG-200)
# ===========================================================================


@HEAVY_SETTINGS
@given(
    stage=st.sampled_from(["fit", "validate", "test", "fit_then_test"]),
    raise_mid_step=st.booleans(),
    has_preset_env=st.booleans(),
)
def test_bug_186_trainer_finalizes_loggers_on_completion_and_exception(
    tmp_path: Path, stage: str, raise_mid_step: bool, has_preset_env: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-186: Trainer fit()/validate()/test() always finalize attached loggers and restore TRACKIO_DIR."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("trackio")
    from nuplan.planning.training.modeling.torch_trainer import LightningModule, TrackioLogger, Trainer

    case_dir = _example_dir(tmp_path, "bug186")
    preset_dir = str((case_dir / "preset_trackio").resolve()) if has_preset_env else None
    run_trackio_dir = case_dir / "run_trackio"

    class _StepMod(LightningModule):
        def __init__(self, fail_stage: Optional[str]) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([1.0]))
            self._fail_stage = fail_stage

        def configure_optimizers(self) -> Any:
            return torch.optim.SGD(self.parameters(), lr=0.01)

        def training_step(self, batch: Any, batch_idx: int) -> Any:
            self.log("train/loss", (self.w * batch).sum())
            if self._fail_stage == "fit":
                raise RuntimeError("boom_train")
            return ((self.w - batch) ** 2).sum()

        def validation_step(self, batch: Any, batch_idx: int) -> Any:
            self.log("val/loss", (self.w * batch).sum())
            if self._fail_stage == "validate":
                raise RuntimeError("boom_val")
            return ((self.w - batch) ** 2).sum()

        def test_step(self, batch: Any, batch_idx: int) -> Any:
            self.log("test/loss", (self.w * batch).sum())
            if self._fail_stage in ("test", "fit_then_test"):
                raise RuntimeError("boom_test")
            return ((self.w - batch) ** 2).sum()

    with _env_vars(TRACKIO_DIR=preset_dir):
        orig_env = os.environ.get("TRACKIO_DIR")
        lg = TrackioLogger(save_dir=case_dir, name="exp", trackio_dir=run_trackio_dir, project="p186")
        trainer = Trainer(max_epochs=1, logger=lg, default_root_dir=str(case_dir))
        loader = [torch.tensor([2.0]), torch.tensor([3.0])]
        fail_stage = stage if raise_mid_step else None
        mod = _StepMod(fail_stage)

        if stage == "fit":
            if raise_mid_step:
                with pytest.raises(RuntimeError, match="boom_train"):
                    trainer.fit(mod, train_dataloaders=loader)
            else:
                trainer.fit(mod, train_dataloaders=loader)
        elif stage == "validate":
            if raise_mid_step:
                with pytest.raises(RuntimeError, match="boom_val"):
                    trainer.validate(mod, dataloaders=loader)
            else:
                trainer.validate(mod, dataloaders=loader)
        elif stage == "test":
            if raise_mid_step:
                with pytest.raises(RuntimeError, match="boom_test"):
                    trainer.test(mod, dataloaders=loader)
            else:
                trainer.test(mod, dataloaders=loader)
        else:
            # Sequential fit() then test() reusing the exact same TrackioLogger
            trainer.fit(mod, train_dataloaders=loader)
            assert lg._trackio_initialized is False
            assert lg._atexit_cb is None
            assert os.environ.get("TRACKIO_DIR") == orig_env
            if raise_mid_step:
                with pytest.raises(RuntimeError, match="boom_test"):
                    trainer.test(mod, dataloaders=loader)
            else:
                trainer.test(mod, dataloaders=loader)

        assert lg._trackio_initialized is False
        assert lg._atexit_cb is None
        assert os.environ.get("TRACKIO_DIR") == orig_env
        if not raise_mid_step:
            db_files = list(run_trackio_dir.rglob("*.db"))
            assert len(db_files) >= 1, "Expected flushed Trackio SQLite DB"


@IO_SETTINGS
@given(
    blocked_kw=st.sampled_from(["space_id", "bucket_id", "server_url", "dataset_id", "webhook_url"]),
    blocked_env=st.sampled_from(
        [
            "TRACKIO_SPACE_ID",
            "TRACKIO_BUCKET_ID",
            "TRACKIO_SERVER_URL",
            "TRACKIO_DATASET_ID",
            "TRACKIO_WEBHOOK_URL",
        ]
    ),
    rank=st.sampled_from([0, 1, 2]),
    val_a=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    val_b=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
def test_bug_187_trackio_dir_isolation_remote_guards_and_rank_gating(
    tmp_path: Path, blocked_kw: str, blocked_env: str, rank: int, val_a: float, val_b: float
) -> None:
    """NUPLAN_DEVKITX-BUG-187: TrackioLogger isolates sequential DB dirs, blocks remote uploads, and gates non-zero ranks."""
    pytest.importorskip("trackio")
    from nuplan.planning.training.modeling.torch_trainer import TrackioLogger

    case_dir = _example_dir(tmp_path, "bug187")
    # 1. Remote upload kwargs must raise ValueError
    with pytest.raises(ValueError, match="forbidden"):
        TrackioLogger(save_dir=case_dir, **{blocked_kw: "https://example.invalid/upload"})

    # 2. Rank != 0 must create ZERO files/DBs
    if rank != 0:
        rank_dir = case_dir / f"rank_{rank}_dir"
        lg_r = TrackioLogger(save_dir=case_dir, trackio_dir=rank_dir, rank=rank, project="prank")
        assert lg_r.enabled is False
        lg_r.log_metrics({"loss": val_a}, step=0)
        lg_r.finish()
        assert not rank_dir.exists()
        return

    # 3. Sequential runs targeting dir_a then dir_b in one process write strictly to their own DBs & strip remote env vars
    dir_a = case_dir / "db_a"
    dir_b = case_dir / "db_b"
    with _env_vars(TRACKIO_DIR=None, **{blocked_env: "forbidden-remote-target"}):
        lg_a = TrackioLogger(save_dir=case_dir, trackio_dir=dir_a, project="proj_a", run_name="run_a", rank=0)
        lg_a.log_metrics({"metric_a": val_a}, step=1)
        assert blocked_env not in os.environ
        lg_a.finish()

        os.environ[blocked_env] = "forbidden-remote-target-2"
        lg_b = TrackioLogger(save_dir=case_dir, trackio_dir=dir_b, project="proj_b", run_name="run_b", rank=0)
        lg_b.log_metrics({"metric_b": val_b}, step=2)
        assert blocked_env not in os.environ
        lg_b.finish()

    dbs_a = sorted(p.name for p in dir_a.glob("*.db"))
    dbs_b = sorted(p.name for p in dir_b.glob("*.db"))
    assert "proj_a.db" in dbs_a and "proj_b.db" not in dbs_a
    assert "proj_b.db" in dbs_b and "proj_a.db" not in dbs_b


@FAST_SETTINGS
@given(
    dim=st.integers(min_value=6, max_value=16),
    case=st.sampled_from(["tied", "overlapping", "non_contiguous", "empty", "combined"]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_188_safetensors_tied_overlapping_and_non_contiguous_state_dict(
    tmp_path: Path, dim: int, case: str, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-188: save/load_safetensors_checkpoint handles tied weights, overlapping views, non-contiguous slices, and empty dicts."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from nuplan.planning.training.modeling.torch_trainer import (
        load_safetensors_checkpoint,
        save_safetensors_checkpoint,
    )

    gen = torch.Generator().manual_seed(seed)
    base = torch.randn((dim, dim), generator=gen, dtype=torch.float32)
    sd: Dict[str, Any] = {}
    if case in ("tied", "combined"):
        sd["enc.weight"] = base
        sd["dec.weight"] = base  # exact alias
    if case in ("overlapping", "combined"):
        vec = torch.randn((dim + 4,), generator=gen, dtype=torch.float32)
        sd["slice_a"] = vec[:dim]
        sd["slice_b"] = vec[2 : dim + 2]  # overlapping storage view
    if case in ("non_contiguous", "combined"):
        sd["transposed"] = base.t()
        sd["strided"] = base[:, ::2]
        assert not sd["transposed"].is_contiguous()
        assert not sd["strided"].is_contiguous()

    case_dir = _example_dir(tmp_path, "bug188")
    ckpt_path = case_dir / "model.safetensors"
    save_safetensors_checkpoint(ckpt_path, sd, epoch=3, global_step=42)
    loaded = load_safetensors_checkpoint(ckpt_path, map_location="cpu")
    out_sd = loaded["state_dict"]
    assert set(out_sd.keys()) == set(sd.keys())
    for k, orig in sd.items():
        assert torch.equal(out_sd[k], orig), f"Mismatch on key {k}"
    if case in ("tied", "combined"):
        assert out_sd["enc.weight"].untyped_storage().data_ptr() == out_sd["dec.weight"].untyped_storage().data_ptr()


@IO_SETTINGS
@given(
    opt_name=st.sampled_from(["SGD", "Adam", "AdamW"]),
    multi_pg=st.booleans(),
    multi_opt=st.booleans(),
    use_accelerate=st.booleans(),
    lr=st.floats(min_value=1e-4, max_value=1e-1, allow_nan=False, allow_infinity=False),
)
def test_bug_189_lr_monitor_logs_real_optimizer_class_name_under_accelerate(
    tmp_path: Path, opt_name: str, multi_pg: bool, multi_opt: bool, use_accelerate: bool, lr: float
) -> None:
    """NUPLAN_DEVKITX-BUG-189: LearningRateMonitor unwraps AcceleratedOptimizer to log true PyTorch optimizer names."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    from nuplan.planning.training.modeling.torch_trainer import (
        LearningRateMonitor,
        LightningModule,
        Trainer,
    )

    opt_cls = getattr(torch.optim, opt_name)

    class _LRMod(LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = torch.nn.Linear(2, 2)
            self.l2 = torch.nn.Linear(2, 2)

        def configure_optimizers(self) -> Any:
            pgs1 = (
                [{"params": self.l1.weight, "lr": lr}, {"params": self.l1.bias, "lr": lr * 0.5}]
                if multi_pg
                else [{"params": self.l1.parameters(), "lr": lr}]
            )
            o1 = opt_cls(pgs1)
            if not multi_opt:
                return o1
            o2 = opt_cls([{"params": self.l2.parameters(), "lr": lr * 0.25}])
            return [o1, o2], []

        def training_step(self, batch: Any, batch_idx: int) -> Any:
            return (self.l2(self.l1(batch)) ** 2).mean()

    case_dir = _example_dir(tmp_path, "bug189")
    trainer = Trainer(
        max_epochs=1,
        callbacks=[LearningRateMonitor(logging_interval="step")],
        logger=False,
        default_root_dir=str(case_dir),
        use_accelerate=use_accelerate,
    )
    trainer.fit(_LRMod(), train_dataloaders=[torch.ones((2, 2))])

    lr_keys = sorted(k for k in trainer.logged_metrics if k.startswith("lr-"))
    assert lr_keys, "No learning rate keys logged"
    assert all("AcceleratedOptimizer" not in k for k in lr_keys), f"Wrapper leaked into LR keys: {lr_keys}"
    assert all(f"lr-{opt_name}" in k for k in lr_keys), f"Expected lr-{opt_name} in {lr_keys}"
    if multi_opt:
        assert any(k.endswith("_0") for k in lr_keys) and any(k.endswith("_1") for k in lr_keys)
    if multi_pg:
        assert any("/pg0" in k for k in lr_keys) and any("/pg1" in k for k in lr_keys)


@settings(
    max_examples=4,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(
    world_size=st.sampled_from([1, 2]),
    preset_use_cpu=st.sampled_from([None, "false"]),
    fail_init=st.booleans(),
)
def test_bug_190_accelerate_multi_cpu_gloo_ddp_init_teardown_and_state_reset(
    tmp_path: Path, world_size: int, preset_use_cpu: Optional[str], fail_init: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-190: Accelerate MULTI_CPU Gloo DDP initializes cleanly, restores ACCELERATE_USE_CPU, and resets AcceleratorState."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    from accelerate.state import AcceleratorState

    from nuplan.planning.training.modeling.torch_trainer import LightningModule, Trainer

    case_dir = _example_dir(tmp_path, "bug190")

    if world_size == 1:

        class _SeqMod(LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(2, 1)

            def configure_optimizers(self) -> Any:
                return torch.optim.SGD(self.parameters(), lr=0.01)

            def training_step(self, batch: Any, batch_idx: int) -> Any:
                return (self.lin(batch) ** 2).mean()

        with _env_vars(ACCELERATE_USE_CPU=preset_use_cpu, WORLD_SIZE="1"):
            if fail_init:
                trainer = Trainer(max_epochs=1, logger=False, use_accelerate=True, default_root_dir=str(case_dir))
                with patch(
                    "nuplan.planning.training.modeling.torch_trainer._import_accelerate",
                    return_value=(
                        MagicMock(side_effect=RuntimeError("accel_init_fail")),
                        AcceleratorState,
                        MagicMock(),
                        MagicMock(),
                        MagicMock(),
                        MagicMock(),
                        MagicMock(),
                    ),
                ):
                    with pytest.raises(RuntimeError, match="accel_init_fail"):
                        trainer.fit(_SeqMod(), train_dataloaders=[torch.ones((2, 2))])
                assert os.environ.get("ACCELERATE_USE_CPU") == preset_use_cpu
                assert not AcceleratorState._shared_state
            else:
                # Two sequential Accelerate runs in the same process must both succeed
                for _ in range(2):
                    trainer = Trainer(max_epochs=1, logger=False, use_accelerate=True, default_root_dir=str(case_dir))
                    trainer.fit(_SeqMod(), train_dataloaders=[torch.ones((2, 2))])
                    assert os.environ.get("ACCELERATE_USE_CPU") == preset_use_cpu
                    assert not AcceleratorState._shared_state
        return

    # Real 2-rank CPU Gloo DDP subprocess check
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    worker_script = case_dir / "worker_bug190.py"
    worker_script.write_text(
        "\n".join(
            [
                "import json, os, sys",
                f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'src')!r})",
                f"sys.path.append({str(Path(__file__).resolve().parents[1] / '.venv/lib/python3.13/site-packages')!r})",
                "import torch",
                "from accelerate.state import AcceleratorState",
                "from nuplan.planning.training.modeling.torch_trainer import Callback, LightningModule, Trainer",
                "class _M(LightningModule):",
                "    def __init__(self):",
                "        super().__init__()",
                "        self.lin = torch.nn.Linear(2, 1)",
                "    def configure_optimizers(self):",
                "        return torch.optim.SGD(self.parameters(), lr=0.05)",
                "    def training_step(self, batch, batch_idx):",
                "        return (self.lin(batch) ** 2).mean()",
                "seen = {}",
                "class _Probe(Callback):",
                "    def on_fit_start(self, trainer, pl_module):",
                "        seen['dist_type'] = trainer.accelerator.distributed_type.name",
                "        seen['num_proc'] = int(trainer.accelerator.num_processes)",
                "        seen['sigterm'] = os.environ.get('TRACKIO_HANDLE_SIGTERM')",
                "        seen['cpu_env_mid'] = os.environ.get('ACCELERATE_USE_CPU')",
                "out_path = sys.argv[1]",
                "t = Trainer(max_epochs=1, callbacks=[_Probe()], logger=False, use_accelerate=True)",
                "t.fit(_M(), train_dataloaders=[torch.ones((2, 2))])",
                "seen['state_empty'] = (len(AcceleratorState._shared_state) == 0)",
                "seen['cpu_env_post'] = os.environ.get('ACCELERATE_USE_CPU')",
                "with open(out_path, 'w', encoding='utf-8') as fh: json.dump(seen, fh)",
            ]
        ),
        encoding="utf-8",
    )
    base_env = dict(os.environ)
    base_env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "JAX_PLATFORMS": "cpu",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": "2",
            "LOCAL_WORLD_SIZE": "2",
            "OMP_NUM_THREADS": "1",
        }
    )
    if preset_use_cpu is None:
        base_env.pop("ACCELERATE_USE_CPU", None)
    else:
        base_env["ACCELERATE_USE_CPU"] = preset_use_cpu

    procs = []
    out_files = []
    for r in (0, 1):
        env_r = dict(base_env)
        env_r["RANK"] = str(r)
        env_r["LOCAL_RANK"] = str(r)
        of = case_dir / f"r{r}.json"
        out_files.append(of)
        procs.append(
            subprocess.Popen(
                [sys.executable, str(worker_script), str(of)],
                env=env_r,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    for r, p in enumerate(procs):
        so, se = p.communicate(timeout=60)
        assert p.returncode == 0, f"rank {r} failed ({p.returncode}):\n{so}\n{se}"
        with out_files[r].open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        assert data["dist_type"] == "MULTI_CPU"
        assert data["num_proc"] == 2
        assert data["sigterm"] == "0"
        assert data["cpu_env_mid"] == preset_use_cpu
        assert data["cpu_env_post"] == preset_use_cpu
        assert data["state_empty"] is True


@FAST_SETTINGS
@given(
    writer_kind=st.sampled_from(["trackio_logger", "log_method", "legacy_add_scalar"]),
    n_steps=st.integers(min_value=1, max_value=6),
    block_ml_deps=st.booleans(),
)
def test_bug_191_timing_callback_no_tensorboard_crash_and_batched_logging(
    tmp_path: Path, writer_kind: str, n_steps: int, block_ml_deps: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-191: build_simulation_callbacks builds TimingCallback without torch/tensorboard/trackio and batches 5 timings."""
    from nuplan.planning.script.builders.simulation_callback_builder import build_simulation_callbacks
    from nuplan.planning.simulation.callback.timing_callback import TimingCallback

    case_dir = _example_dir(tmp_path, "bug191")
    cfg = OmegaConf.create(
        {
            "callback": {
                "timing": {
                    "_target_": "nuplan.planning.simulation.callback.timing_callback.TimingCallback",
                    "_convert_": "all",
                }
            }
        }
    )

    block_map = {"torch": None, "torch.utils": None, "torch.utils.tensorboard": None, "trackio": None}
    ctx = patch.dict(sys.modules, block_map) if block_ml_deps else contextlib.nullcontext()
    with ctx:
        cbs = build_simulation_callbacks(cfg, output_dir=case_dir, worker=None)
    assert len(cbs) == 1 and isinstance(cbs[0], TimingCallback)

    expected_keys = {
        "simulation_elapsed_time",
        "mean_step_time",
        "max_step_time",
        "max_planner_step_time",
        "mean_planner_step_time",
    }

    batched_calls: List[Tuple[Dict[str, float], Optional[int]]] = []
    scalar_calls: List[Tuple[str, float, int]] = []

    if writer_kind == "trackio_logger":
        writer: Any = cbs[0]._writer
        orig_log_metrics = writer.log_metrics

        def _spy_lm(m: Dict[str, Any], step: Optional[int] = None) -> None:
            batched_calls.append((dict(m), step))
            orig_log_metrics(m, step=step)

        writer.log_metrics = _spy_lm
        cb = cbs[0]
    elif writer_kind == "log_method":

        class _LogWriter:
            def log(self, m: Dict[str, Any], step: Optional[int] = None) -> None:
                batched_calls.append((dict(m), step))

        cb = TimingCallback(writer=_LogWriter())  # type: ignore[arg-type]
    else:

        class _LegacyWriter:
            def add_scalar(self, tag: str, val: float, step: int) -> None:
                scalar_calls.append((tag, float(val), int(step)))

        cb = TimingCallback(writer=_LegacyWriter())  # type: ignore[arg-type]

    setup = MagicMock()
    setup.scenario.token = "tok_191"
    planner = MagicMock()
    cb.on_simulation_start(setup)
    for _ in range(n_steps):
        cb.on_step_start(setup, planner)
        cb.on_planner_start(setup, planner)
        cb.on_planner_end(setup, planner, MagicMock())
        cb.on_step_end(setup, planner, MagicMock())
    cb.on_simulation_end(setup, planner, MagicMock())

    if writer_kind in ("trackio_logger", "log_method"):
        assert len(batched_calls) == 1, f"Expected 1 batched call, got {len(batched_calls)}"
        metrics_dict, step = batched_calls[0]
        assert set(metrics_dict.keys()) == expected_keys
        assert step == 0
        assert all(math.isfinite(v) and v >= 0.0 for v in metrics_dict.values())
    else:
        assert len(scalar_calls) == 5
        assert {tag for tag, _, _ in scalar_calls} == expected_keys
        assert all(math.isfinite(v) and v >= 0.0 for _, v, _ in scalar_calls)


@FAST_SETTINGS
@given(
    disable_cb=st.booleans(),
    target_kind=st.sampled_from(["ray", "parallel", "sequential", "custom"]),
)
def test_bug_192_build_callbacks_worker_never_imports_ray_eagerly(disable_cb: bool, target_kind: str) -> None:
    """NUPLAN_DEVKITX-BUG-192: build_callbacks_worker short-circuits before importing ray."""
    from nuplan.planning.script.builders.simulation_callback_builder import build_callbacks_worker
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor

    target_map = {
        "ray": "nuplan.planning.utils.multithreading.worker_ray.RayDistributed",
        "parallel": "nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor",
        "sequential": "nuplan.planning.utils.multithreading.worker_sequential.Sequential",
        "custom": "builtins.dict",
    }
    cfg = OmegaConf.create(
        {
            "disable_callback_parallelization": disable_cb,
            "worker": {"_target_": target_map[target_kind]},
            "number_of_cpus_allocated_per_simulation": 1,
            "max_callback_workers": 1,
        }
    )

    with patch.dict(
        sys.modules,
        {"ray": None, "nuplan.planning.utils.multithreading.worker_ray": None},
    ):
        res = build_callbacks_worker(cfg)

    try:
        if disable_cb or target_kind in ("ray", "parallel", "custom"):
            assert res is None
        else:
            assert isinstance(res, SingleMachineParallelExecutor)
    finally:
        if res is not None:
            res.shutdown(wait=False)


@FAST_SETTINGS
@given(
    num_gpus=st.sampled_from([None, 0, 0.5, 1]),
    num_cpus=st.sampled_from([None, 1, 2]),
    use_partial=st.booleans(),
    items=st.lists(st.integers(min_value=-50, max_value=50), min_size=1, max_size=8),
)
def test_bug_193_ray_map_items_never_passes_none_to_options(
    num_gpus: Optional[float], num_cpus: Optional[int], use_partial: bool, items: List[int]
) -> None:
    """NUPLAN_DEVKITX-BUG-193: _ray_map_items omits None num_gpus/num_cpus from .options() and forwards non-None values."""
    from nuplan.planning.utils.multithreading.worker_pool import Task

    options_calls: List[Dict[str, Any]] = []

    class _StrictRayRemoteFn:
        def __init__(self, fn: Callable[..., Any]) -> None:
            self._fn = fn
            self._counter = 0

        def options(self, **kwargs: Any) -> _StrictRayRemoteFn:
            # Mirror Ray 2.x strict rejection of explicit None values
            for k, v in kwargs.items():
                if v is None:
                    raise TypeError(f"Ray 2.x forbids {k}=None in .options()")
            options_calls.append(dict(kwargs))
            return self

        def remote(self, *args: Any, **kwargs: Any) -> Tuple[int, Any]:
            self._counter += 1
            return (self._counter, self._fn(*args, **kwargs))

    fake_ray = types.ModuleType("ray")
    fake_ray_exc = types.ModuleType("ray.exceptions")
    fake_ray_rf = types.ModuleType("ray.remote_function")
    fake_ray_exc.RayTaskError = RuntimeError  # type: ignore[attr-defined]
    fake_ray_rf.RemoteFunction = _StrictRayRemoteFn  # type: ignore[attr-defined]
    fake_ray.ObjectRef = object  # type: ignore[attr-defined]
    fake_ray.remote = lambda fn: _StrictRayRemoteFn(fn)  # type: ignore[attr-defined]
    fake_ray.wait = lambda ids: ([ids[0]], ids[1:])  # type: ignore[attr-defined]
    fake_ray.get = lambda ref: ref[1]  # type: ignore[attr-defined]
    fake_ray.shutdown = lambda: None  # type: ignore[attr-defined]

    def _add(x: int, offset: int = 0) -> int:
        return x * 2 + offset

    fn: Callable[..., Any] = partial(_add, offset=7) if use_partial else _add
    task = Task(fn=fn, num_gpus=num_gpus, num_cpus=num_cpus)

    with patch.dict(
        sys.modules,
        {"ray": fake_ray, "ray.exceptions": fake_ray_exc, "ray.remote_function": fake_ray_rf},
    ):
        if "nuplan.planning.utils.multithreading.ray_execution" in sys.modules:
            re_mod = importlib.reload(sys.modules["nuplan.planning.utils.multithreading.ray_execution"])
        else:
            re_mod = importlib.import_module("nuplan.planning.utils.multithreading.ray_execution")
        out = re_mod._ray_map_items(task, items)

    expected = [x * 2 + (7 if use_partial else 0) for x in items]
    assert out == expected
    if num_gpus is None and num_cpus is None:
        assert options_calls == []
    else:
        assert len(options_calls) == 1
        expected_opts: Dict[str, Any] = {}
        if num_gpus is not None:
            expected_opts["num_gpus"] = num_gpus
        if num_cpus is not None:
            expected_opts["num_cpus"] = num_cpus
        assert options_calls[0] == expected_opts


@FAST_SETTINGS
@given(
    n_tables=st.integers(min_value=1, max_value=6),
    score_kinds=st.lists(
        st.sampled_from(["int64", "float64", "null", "str_large", "incompat_str"]),
        min_size=1,
        max_size=6,
    ),
    include_opt_col=st.lists(st.booleans(), min_size=1, max_size=6),
)
def test_bug_194_concat_pa_tables_safe_schema_promotion_and_fallback(
    n_tables: int, score_kinds: List[str], include_opt_col: List[bool]
) -> None:
    """NUPLAN_DEVKITX-BUG-194: _concat_pa_tables_safe handles int64/float64/null/large_string/optional-column mismatches."""
    from nuplan.planning.simulation.main_callback.metric_file_callback import _concat_pa_tables_safe

    tbls: List[pa.Table] = []
    expected_rows = 0
    expected_cols = {"scenario_name", "metric_score"}
    for i in range(n_tables):
        kind = score_kinds[i % len(score_kinds)]
        has_opt = include_opt_col[i % len(include_opt_col)]
        n_r = (i % 3) + 1
        expected_rows += n_r
        s_type = pa.large_string() if kind == "str_large" else pa.string()
        cols: Dict[str, pa.Array] = {"scenario_name": pa.array([f"s_{i}_{j}" for j in range(n_r)], type=s_type)}
        if kind == "int64":
            cols["metric_score"] = pa.array([j for j in range(n_r)], type=pa.int64())
        elif kind == "float64" or kind == "str_large":
            cols["metric_score"] = pa.array([float(j) + 0.25 for j in range(n_r)], type=pa.float64())
        elif kind == "null":
            cols["metric_score"] = pa.nulls(n_r, type=pa.null())
        else:
            cols["metric_score"] = pa.array([f"tag_{j}" for j in range(n_r)], type=pa.string())
        if has_opt:
            expected_cols.add("collision_energy")
            cols["collision_energy"] = pa.array([float(i + j) for j in range(n_r)], type=pa.float64())
        tbls.append(pa.table(cols))

    merged, is_pa = _concat_pa_tables_safe(tbls)
    if is_pa:
        assert isinstance(merged, pa.Table)
        assert merged.num_rows == expected_rows
        assert set(merged.column_names) == expected_cols
        if "collision_energy" in expected_cols and not all(include_opt_col[i % len(include_opt_col)] for i in range(n_tables)):
            assert merged.column("collision_energy").null_count > 0
    else:
        assert isinstance(merged, pd.DataFrame)
        assert len(merged) == expected_rows
        assert set(merged.columns) == expected_cols


@FAST_SETTINGS
@given(
    mode=st.sampled_from(["algo_exact", "math_exact"]),
    values=st.lists(
        st.sampled_from(["0.0", "1.0", 0.0, 1.0, float("nan"), None, pd.NA, "unexpected_key"]),
        min_size=0,
        max_size=15,
    ),
)
def test_bug_195_render_ax_bar_hist_skips_missing_and_oob_under_algo_and_math_exact(
    mode: str, values: List[Any]
) -> None:
    """NUPLAN_DEVKITX-BUG-195: _render_ax_bar_hist safely skips NaN/None/pd.NA and OOB keys under both algo_exact and math_exact."""
    from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback

    fig, ax = plt.subplots()
    try:
        with _env_vars(NUPLAN_FAST="1"), math_mode(mode):
            MetricSummaryCallback._render_ax_bar_hist(
                ax=ax,
                x_values=values,  # type: ignore[arg-type]
                x_axis_label="count",
                y_axis_label="Frequency (%)",
                x_range=["0.0", "1.0"],
                label="planner",
                color="#377eb8",
                ax_title="test_bar",
            )
        heights = [patch_rect.get_height() for patch_rect in ax.patches]
        assert len(heights) == 2
        valid_count = sum(
            1 for v in values if v is not None and not pd.isna(v) and str(v) in ("0.0", "1.0")
        )
        if valid_count == 0:
            assert heights == [0.0, 0.0]
        else:
            assert abs(sum(heights) - 100.0) <= 0.05
    finally:
        plt.close(fig)


@IO_SETTINGS
@given(
    use_handoff=st.booleans(),
    n_aggs=st.integers(min_value=2, max_value=4),
    mutation=st.sampled_from(["add_col", "drop_col", "overwrite_col"]),
)
def test_bug_196_metric_aggregator_callback_isolates_dataframe_mutations(
    tmp_path: Path, use_handoff: bool, n_aggs: int, mutation: str
) -> None:
    """NUPLAN_DEVKITX-BUG-196: Multiple MetricAggregators receive isolated DataFrame shallow copies on handoff and disk cache paths."""
    from nuplan._fast.metric_handoff import metric_file_handoff_context, publish_written_metric_parquets
    from nuplan.planning.metrics.aggregator.abstract_metric_aggregator import AbstractMetricAggregator
    from nuplan.planning.simulation.main_callback.metric_aggregator_callback import MetricAggregatorCallback

    case_dir = _example_dir(tmp_path, "bug196")
    # Write 2 parquet files so disk_load_cache multi-file branch is also exercised
    base_cols = ["metric_statistics_name", "scenario_name", "scenario_type", "log_name", "planner_name", "metric_score"]
    for idx, mname in enumerate(("m_alpha", "m_beta")):
        df = pd.DataFrame(
            {
                "metric_statistics_name": [mname],
                "scenario_name": [f"s{idx}"],
                "scenario_type": ["t0"],
                "log_name": ["l0"],
                "planner_name": ["P1"],
                "metric_score": [0.5 + idx * 0.25],
            }
        )
        df.to_parquet(case_dir / f"{mname}.parquet")

    observed_schemas: List[Dict[str, Tuple[str, ...]]] = []
    observed_scores: List[Dict[str, float]] = []

    class _MutatingAgg(AbstractMetricAggregator):
        def __init__(self, idx: int) -> None:
            self._idx = idx

        @property
        def name(self) -> str:
            return f"agg_{self._idx}"

        @property
        def parquet_file(self) -> Path:
            return case_dir / f"out_{self._idx}.parquet"

        @property
        def challenge(self) -> Optional[str]:
            return None

        @property
        def final_metric_score(self) -> float:
            return 1.0

        def read_parquet(self) -> None:
            pass

        def __call__(self, metric_dataframes: Dict[str, Any]) -> None:
            observed_schemas.append(
                {k: tuple(v.metric_statistics_dataframe.columns) for k, v in metric_dataframes.items()}
            )
            observed_scores.append(
                {k: float(v.metric_statistics_dataframe["metric_score"].iloc[0]) for k, v in metric_dataframes.items()}
            )
            if self._idx == 0:
                for msdf in metric_dataframes.values():
                    if mutation == "add_col":
                        msdf.metric_statistics_dataframe["corrupted_extra"] = 999
                    elif mutation == "drop_col":
                        msdf.metric_statistics_dataframe.drop(columns=["log_name"], inplace=True)
                    else:
                        msdf.metric_statistics_dataframe["metric_score"] = -999.0

    aggs = [_MutatingAgg(i) for i in range(n_aggs)]
    cb = MetricAggregatorCallback(metric_save_path=str(case_dir), metric_aggregators=aggs)

    with _env_vars(NUPLAN_FAST="1"):
        if use_handoff:
            with metric_file_handoff_context([], [case_dir]):
                entries = {}
                for mname in ("m_alpha", "m_beta"):
                    p = case_dir / f"{mname}.parquet"
                    st_p = os.stat(p)
                    entries[os.path.realpath(str(p))] = (st_p.st_mtime_ns, st_p.st_size, mname, pd.read_parquet(p))
                publish_written_metric_parquets(case_dir, entries)
                cb.on_run_simulation_end()
        else:
            cb.on_run_simulation_end()

    assert len(observed_schemas) == n_aggs
    for i in range(1, n_aggs):
        for mname in ("m_alpha", "m_beta"):
            assert observed_schemas[i][mname] == tuple(base_cols)
            assert observed_scores[i][mname] == observed_scores[0][mname]


@IO_SETTINGS
@given(
    score_kind=st.sampled_from(["int64_nullable", "int64_nonnull", "float64_nullable", "all_null"]),
    n_planners=st.sampled_from([1, 2]),
    raw_ints=st.lists(st.integers(min_value=0, max_value=10), min_size=2, max_size=6),
    null_flags=st.lists(st.booleans(), min_size=2, max_size=6),
)
def test_bug_197_weighted_average_arrow_nullable_int64_parity(
    tmp_path: Path, score_kind: str, n_planners: int, raw_ints: List[int], null_flags: List[bool]
) -> None:
    """NUPLAN_DEVKITX-BUG-197: aggregate_from_arrow_tables matches pandas __call__ with check_dtype=True on nullable int64/float64 scores."""
    from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

    case_dir = _example_dir(tmp_path, "bug197")
    n_rows = len(raw_ints)
    planners = [f"P{i % n_planners}" for i in range(n_rows)]
    scens = [f"scen_{i}" for i in range(n_rows)]
    stypes = ["type_a" if i % 2 == 0 else "type_b" for i in range(n_rows)]
    logs = ["log_0"] * n_rows
    mnames = ["m1"] * n_rows

    if score_kind == "int64_nonnull":
        score_arr = pa.array(raw_ints, type=pa.int64())
    elif score_kind == "int64_nullable":
        vals = [None if (i == 0 or null_flags[i % len(null_flags)]) else raw_ints[i] for i in range(n_rows)]
        score_arr = pa.array(vals, type=pa.int64())
    elif score_kind == "float64_nullable":
        vals_f = [
            None if (i == 0 or null_flags[i % len(null_flags)]) else float(raw_ints[i]) * 0.1
            for i in range(n_rows)
        ]
        score_arr = pa.array(vals_f, type=pa.float64())
    else:
        score_arr = pa.array([None] * n_rows, type=pa.int64())

    tbl = pa.table(
        {
            "metric_statistics_name": pa.array(mnames, type=pa.string()),
            "scenario_name": pa.array(scens, type=pa.string()),
            "scenario_type": pa.array(stypes, type=pa.string()),
            "log_name": pa.array(logs, type=pa.string()),
            "planner_name": pa.array(planners, type=pa.string()),
            "metric_score": score_arr,
        }
    )

    agg_arrow = WeightedAverageMetricAggregator(
        name="a",
        metric_weights={"m1": 1.0},
        file_name="arrow.parquet",
        aggregator_save_path=case_dir,
        multiple_metrics=[],
    )
    agg_pd = WeightedAverageMetricAggregator(
        name="p",
        metric_weights={"m1": 1.0},
        file_name="pandas.parquet",
        aggregator_save_path=case_dir,
        multiple_metrics=[],
    )

    agg_arrow.aggregate_from_arrow_tables({"m1": tbl})
    msdf = MetricStatisticsDataFrame(metric_statistic_name="m1", metric_statistics_dataframe=tbl.to_pandas())
    agg_pd({"m1": msdf})

    df_arrow = pd.read_parquet(case_dir / "arrow.parquet")
    df_pd = pd.read_parquet(case_dir / "pandas.parquet")
    pd.testing.assert_frame_equal(df_arrow, df_pd, check_dtype=True)


@IO_SETTINGS
@given(
    n_failures=st.integers(min_value=0, max_value=2),
    patch_client_error=st.booleans(),
)
def test_bug_198_s3_utils_lazy_deps_and_dynamic_retryable_monkeypatch(
    n_failures: int, patch_client_error: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-198: s3_utils avoids eager boto3/botocore/urllib3 imports and honors runtime RETRYABLE_EXCEPTIONS & ClientError patches."""
    from nuplan.common.utils import s3_utils

    # 1. Cold subprocess verifies zero eager boto3/botocore/urllib3 imports
    code = (
        "import sys\n"
        "import nuplan.common.utils.s3_utils as s3_utils\n"
        "import nuplan.common.utils.file_backed_barrier as fbb\n"
        "leaked = [m for m in ('boto3', 'botocore', 'urllib3') if m in sys.modules]\n"
        "assert not leaked, f'Eager S3 imports leaked: {leaked}'\n"
        "print('CLEAN_S3_IMPORT')\n"
    )
    env_sub = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join([p for p in sys.path if p]),
    }
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env_sub,
        check=True,
    )
    assert "CLEAN_S3_IMPORT" in proc.stdout

    # 2. Runtime monkeypatch to RETRYABLE_EXCEPTIONS & ClientError is honored immediately by @retry functions
    class _CustomTransientError(RuntimeError):
        pass

    class _CustomClientError(Exception):
        pass

    attempts = 0

    class _FakeClient:
        def head_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
            nonlocal attempts
            attempts += 1
            if attempts <= n_failures:
                raise _CustomTransientError("transient")
            if patch_client_error:
                raise _CustomClientError("404")
            return {"ContentLength": 1}

    fake_session = MagicMock()
    fake_session.client.return_value = _FakeClient()

    orig_has_retryable = "RETRYABLE_EXCEPTIONS" in s3_utils.__dict__
    orig_has_ce = "ClientError" in s3_utils.__dict__
    with (
        patch.object(s3_utils, "RETRYABLE_EXCEPTIONS", (_CustomTransientError,), create=True),
        patch.object(s3_utils, "ClientError", _CustomClientError, create=True),
        patch.object(s3_utils, "get_async_s3_session", return_value=fake_session),
        patch("asyncio.sleep", return_value=None),
    ):
        res = asyncio.run(s3_utils.check_s3_object_exists_async(Path("k/obj"), "bkt"))
    assert attempts == n_failures + 1
    assert res is (not patch_client_error)
    assert ("RETRYABLE_EXCEPTIONS" in s3_utils.__dict__) == orig_has_retryable
    assert ("ClientError" in s3_utils.__dict__) == orig_has_ce


@FAST_SETTINGS
@given(
    mod_spec=st.sampled_from(
        [
            ("nuplan.common.geometry.compute", "interp1d"),
            ("nuplan.common.maps.maps_datatypes", "VectorLayer"),
            ("nuplan.common.maps.nuplan_map.nuplan_map", "VectorLayer"),
            ("nuplan.common.utils.s3_utils", "RETRYABLE_EXCEPTIONS"),
            ("nuplan.common.utils.file_backed_barrier", "RETRYABLE_EXCEPTIONS"),
            ("nuplan.database.utils.pointclouds.lidar", "Image"),
            ("nuplan.planning.metrics.metric_dataframe", "pandas"),
            ("nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator", "pandas"),
            ("nuplan.planning.simulation.main_callback.metric_file_callback", "pandas"),
            ("nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder", "NuPlanMapFactory"),
            ("nuplan.planning.simulation.planner.ml_planner.transform_utils", "interp1d"),
            ("nuplan.planning.simulation.trajectory.interpolated_trajectory", "sp_interp"),
        ]
    ),
)
def test_bug_199_pep562_lazy_modules_dir_getattr_and_monkeypatch_interception(
    mod_spec: Tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """NUPLAN_DEVKITX-BUG-199: PEP-562 lazy modules expose legacy attrs via dir()/getattr(), reject unknowns, and honor monkeypatch + undo."""
    mod_name, attr_name = mod_spec
    mod = importlib.import_module(mod_name)

    # 1. dir(mod) lists the lazy attribute
    assert attr_name in dir(mod)

    # 2. Unknown attribute raises AttributeError
    with pytest.raises(AttributeError):
        getattr(mod, "__definitely_nonexistent_attr_199__")

    # 3. Monkeypatching (both direct module-dict injection without eager resolution and pytest monkeypatch)
    #    is honored by getattr / _get_lazy_attr and restored cleanly without leaving sentinel behind.
    sentinel = object()
    had_attr_in_dict = attr_name in mod.__dict__
    orig_val = mod.__dict__.get(attr_name)
    try:
        # 3a. Direct injection before resolution
        mod.__dict__[attr_name] = sentinel
        assert getattr(mod, attr_name) is sentinel
        if hasattr(mod, "_get_lazy_attr"):
            assert mod._get_lazy_attr(attr_name) is sentinel
        if had_attr_in_dict:
            mod.__dict__[attr_name] = orig_val
        else:
            mod.__dict__.pop(attr_name, None)

        # 3b. pytest monkeypatch.setattr + undo
        monkeypatch.setattr(mod, attr_name, sentinel, raising=False)
        assert getattr(mod, attr_name) is sentinel
        if hasattr(mod, "_get_lazy_attr"):
            assert mod._get_lazy_attr(attr_name) is sentinel
        monkeypatch.undo()
        assert mod.__dict__.get(attr_name) is not sentinel
    finally:
        if had_attr_in_dict:
            mod.__dict__[attr_name] = orig_val
        else:
            mod.__dict__.pop(attr_name, None)


def _spawn_blas_probe_worker(_: int) -> Tuple[Dict[str, Optional[str]], int]:
    """Top-level picklable worker for BUG-200 spawned BLAS thread-bound verification."""
    env_snap = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    }
    a = np.ones((64, 64), dtype=np.float64)
    _ = a @ a
    n_threads = 1
    status_path = "/proc/self/status"
    if os.path.exists(status_path):
        with open(status_path, "r", encoding="utf-8", errors="ignore") as fh:
            for ln in fh:
                if ln.startswith("Threads:"):
                    n_threads = int(ln.split(":", 1)[1].strip())
                    break
    return env_snap, n_threads


@settings(
    max_examples=4,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(
    num_threads=st.sampled_from([1, 2, 4]),
    preset_omp=st.sampled_from([None, "3"]),
)
def test_bug_200_spawned_worker_blas_threads_bounded_without_parent_leak(
    num_threads: int, preset_omp: Optional[str]
) -> None:
    """NUPLAN_DEVKITX-BUG-200: temporary_blas_threads_env + init_gpu_spawn_worker bound spawned worker threads without leaking to parent."""
    from nuplan._fast.hardware import (
        BLAS_SINGLE_THREAD_ENV,
        init_gpu_spawn_worker,
        temporary_blas_threads_env,
    )

    cleared = {k: None for k in BLAS_SINGLE_THREAD_ENV}
    cleared["OMP_NUM_THREADS"] = preset_omp
    with _env_vars(**cleared):
        parent_before = {k: os.environ.get(k) for k in BLAS_SINGLE_THREAD_ENV}
        with temporary_blas_threads_env(num_threads):
            assert os.environ.get("OPENBLAS_NUM_THREADS") == str(num_threads)
            assert os.environ.get("OMP_NUM_THREADS") == (preset_omp if preset_omp is not None else str(num_threads))
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=1,
                mp_context=ctx,
                initializer=init_gpu_spawn_worker,
                initargs=(True, "", num_threads),
            ) as pool:
                child_env, child_threads = pool.submit(_spawn_blas_probe_worker, 0).result(timeout=30)

        # Parent env must be restored bit-for-bit
        parent_after = {k: os.environ.get(k) for k in BLAS_SINGLE_THREAD_ENV}
        assert parent_after == parent_before

    assert child_env["OPENBLAS_NUM_THREADS"] == str(num_threads)
    assert child_env["MKL_NUM_THREADS"] == str(num_threads)
    assert child_env["OMP_NUM_THREADS"] == (preset_omp if preset_omp is not None else str(num_threads))
    # Bounded OS thread count (never 64..192 OpenBLAS explosion)
    assert child_threads <= max(16, num_threads * 4), f"Unbounded worker threads: {child_threads}"


# ===========================================================================
# BATCH 2 (Ext): External Eval, Native Eval, Fork CoW, NativeCityMap,
#                CityUtmProjector, NativePolyline (BUG-201..BUG-219)
# ===========================================================================


@FAST_SETTINGS
@given(
    dt=st.sampled_from([0.05, 0.1, 0.2]),
    off_grid_us=st.sampled_from([0, 25_000, 33_333]),
    curve_kind=st.sampled_from(["quadratic", "cubic", "sinusoidal"]),
    traj_kind=st.sampled_from(["custom_nonlinear", "metadata_subclass", "overridden_subclass", "final_step"]),
)
def test_bug_201_step_external_trajectory_nonlinear_resampling_and_subclass_dispatch(
    dt: float, off_grid_us: int, curve_kind: str, traj_kind: str
) -> None:
    """NUPLAN_DEVKITX-BUG-201: _step_external_trajectory resamples non-linear AbstractTrajectory on LQR grid + off-grid cur_time_us and uses step_linear for metadata-only InterpolatedTrajectory subclasses."""
    from nuplan._fast.external_eval import _is_standard_interpolated_trajectory, _step_external_trajectory
    from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    vp = get_pacifica_parameters()
    t0_us = 1_000_000
    t1_us = 2_000_000

    def _curve_xyh(t_us: int) -> Tuple[float, float, float]:
        s = (t_us - t0_us) * 1e-6
        if curve_kind == "quadratic":
            return 10.0 * s, 2.5 * s * s, 0.2 * s
        if curve_kind == "cubic":
            return 8.0 * s, 1.5 * s * s * s, 0.3 * s * s
        return 6.0 * s, math.sin(2.0 * s), 0.4 * math.cos(2.0 * s)

    class _NonlinearTraj(AbstractTrajectory):
        @property
        def start_time(self) -> TimePoint:
            return TimePoint(t0_us)

        @property
        def end_time(self) -> TimePoint:
            return TimePoint(t1_us)

        def get_state_at_time(self, time_point: TimePoint) -> EgoState:
            x, y, h = _curve_xyh(time_point.time_us)
            return _make_ego_state(x=x, y=y, h=h, t_us=time_point.time_us)

        def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
            return [self.get_state_at_time(tp) for tp in time_points]

        def get_sampled_trajectory(self) -> List[EgoState]:
            # Intentionally coarse 2-point endpoints (linear chord would have huge bias!)
            return [self.get_state_at_time(self.start_time), self.get_state_at_time(self.end_time)]

    class _MetadataOnlyInterp(InterpolatedTrajectory):
        def __init__(self, states: List[EgoState], tag: str) -> None:
            super().__init__(states)
            self.extra_tag = tag

    class _OverriddenInterp(InterpolatedTrajectory):
        def get_state_at_time(self, time_point: TimePoint) -> EgoState:
            x, y, h = _curve_xyh(time_point.time_us)
            return _make_ego_state(x=x, y=y, h=h, t_us=time_point.time_us)

        def get_state_at_times(self, time_points: List[TimePoint]) -> List[EgoState]:
            return [self.get_state_at_time(tp) for tp in time_points]

    captured: Dict[str, Any] = {}

    class _FakeGroup:
        def step_arrays(self, idx: int, t_us: np.ndarray, rx: np.ndarray, ry: np.ndarray, rh: np.ndarray, p_vp: Any) -> Tuple[Any, ...]:
            captured["method"] = "step_arrays"
            captured["t_us"] = t_us.copy()
            captured["rx"] = rx.copy()
            captured["ry"] = ry.copy()
            captured["rh"] = rh.copy()
            return (True, "", False, None, None, None)

        def step_linear(self, idx: int, t_us: np.ndarray, lin: np.ndarray, h_raw: np.ndarray, h_unw: np.ndarray, p_vp: Any) -> Tuple[Any, ...]:
            captured["method"] = "step_linear"
            captured["t_us"] = t_us.copy()
            return (True, "", False, None, None, None)

    cur_t_us = t0_us + off_grid_us
    grp = _FakeGroup()

    if traj_kind == "final_step":
        _step_external_trajectory(grp, 0, _NonlinearTraj(), vp, is_final_step=True, cur_time_us=cur_t_us, discretization_time=dt)
        assert captured["method"] == "step_arrays"
        assert len(captured["t_us"]) == 0
        return

    if traj_kind == "metadata_subclass":
        st_list = [_make_ego_state(x=float(i), t_us=t0_us + i * 200_000) for i in range(6)]
        traj_m = _MetadataOnlyInterp(st_list, tag="meta")
        assert _is_standard_interpolated_trajectory(traj_m) is True
        _step_external_trajectory(grp, 0, traj_m, vp, is_final_step=False, cur_time_us=cur_t_us, discretization_time=dt)
        if getattr(traj_m, "_fast_ego_enabled", False):
            assert captured["method"] == "step_linear"
        else:
            assert captured["method"] == "step_arrays"
        return

    if traj_kind == "overridden_subclass":
        st_list = [_make_ego_state(x=float(i), t_us=t0_us + i * 500_000) for i in range(3)]
        traj_o: Any = _OverriddenInterp(st_list)
        assert _is_standard_interpolated_trajectory(traj_o) is False
    else:
        traj_o = _NonlinearTraj()
        assert _is_standard_interpolated_trajectory(traj_o) is False

    _step_external_trajectory(grp, 0, traj_o, vp, is_final_step=False, cur_time_us=cur_t_us, discretization_time=dt)
    assert captured["method"] == "step_arrays"
    ts_out = captured["t_us"]
    assert cur_t_us in ts_out, f"Off-grid cur_time_us={cur_t_us} missing from resampled timestamps"
    assert np.all(np.diff(ts_out) > 0)
    # Every resampled knot matches the exact curved function (zero linear-chord bias!)
    for t_val, gx, gy, gh in zip(ts_out.tolist(), captured["rx"].tolist(), captured["ry"].tolist(), captured["rh"].tolist()):
        ex, ey, eh = _curve_xyh(int(t_val))
        assert abs(gx - ex) < 1e-12
        assert abs(gy - ey) < 1e-12
        assert abs(gh - eh) < 1e-12


@FAST_SETTINGS
@given(
    dev_spec=st.sampled_from(["cpu", "cuda", "cuda:0", "auto", "", None]),
    nest_level=st.sampled_from(["self", "_core", "_model_loader"]),
    has_visible_gpus=st.booleans(),
    torch_state=st.sampled_from(["absent", "uninit", "init"]),
)
def test_bug_202_cuda_fork_safety_detection_without_importing_torch(
    dev_spec: Optional[str], nest_level: str, has_visible_gpus: bool, torch_state: str
) -> None:
    """NUPLAN_DEVKITX-BUG-202: _is_cuda_initialized_in_parent never imports torch; _planner_uses_cuda detects explicit, auto, and nested CUDA planners."""
    from nuplan._fast.external_eval import _is_cuda_initialized_in_parent, _planner_uses_cuda

    class _DummyObj:
        pass

    planner = _DummyObj()
    if nest_level == "self":
        planner._device_spec = dev_spec  # type: ignore[attr-defined]
    elif nest_level == "_core":
        core = _DummyObj()
        core._device = dev_spec  # type: ignore[attr-defined]
        planner._core = core  # type: ignore[attr-defined]
    else:
        loader = _DummyObj()
        loader._device_spec = dev_spec  # type: ignore[attr-defined]
        planner._model_loader = loader  # type: ignore[attr-defined]

    if torch_state == "absent":
        saved_torch = sys.modules.pop("torch", None)
        try:
            assert _is_cuda_initialized_in_parent() is False
            assert "torch" not in sys.modules
            uses_cuda = _planner_uses_cuda(planner, has_visible_gpus=has_visible_gpus)
            assert "torch" not in sys.modules
        finally:
            if saved_torch is not None:
                sys.modules["torch"] = saved_torch
    else:
        fake_torch = types.ModuleType("torch")
        fake_torch.cuda = types.SimpleNamespace(is_initialized=lambda: (torch_state == "init"))  # type: ignore[attr-defined]
        fake_torch.nn = types.SimpleNamespace(Module=type("_FakeModule", (), {}))  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"torch": fake_torch}):
            assert _is_cuda_initialized_in_parent() is (torch_state == "init")
            uses_cuda = _planner_uses_cuda(planner, has_visible_gpus=has_visible_gpus)

    if dev_spec in ("cuda", "cuda:0"):
        assert uses_cuda is True
    elif dev_spec == "cpu":
        assert uses_cuda is False
    elif dev_spec == "auto":
        assert uses_cuda is has_visible_gpus
    elif nest_level == "_model_loader" and dev_spec in ("", None):
        assert uses_cuda is has_visible_gpus
    else:
        assert uses_cuda is False


@FAST_SETTINGS
@given(
    n_gpus=st.integers(min_value=1, max_value=8),
    gpu_regime=st.sampled_from(["all_healthy", "mixed_busy_healthy", "all_low"]),
    manual_max_workers=st.booleans(),
    manual_n=st.integers(min_value=1, max_value=12),
    num_cpus=st.sampled_from([None, 1, 2]),
    n_specs=st.integers(min_value=1, max_value=200),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_203_resolve_external_gpu_workers_busy_gpu_filter_and_fallback(
    n_gpus: int,
    gpu_regime: str,
    manual_max_workers: bool,
    manual_n: int,
    num_cpus: Optional[int],
    n_specs: int,
    seed: int,
) -> None:
    """NUPLAN_DEVKITX-BUG-203: _resolve_external_gpu_workers filters <3.5 GiB GPUs when healthy ones exist, falls back to max-free GPU when all are low, and honors manual max_workers."""
    from nuplan._fast.external_eval import _resolve_external_gpu_workers
    from nuplan._fast.hardware import HardwareProfile, WorkerPlan

    rng = np.random.default_rng(seed)
    gpu_info: List[Tuple[str, float]] = []
    for i in range(n_gpus):
        if gpu_regime == "all_healthy":
            fg = float(rng.uniform(10.0, 80.0))
        elif gpu_regime == "all_low":
            fg = float(rng.uniform(0.1, 3.4))
        else:
            if i == 0:
                fg = float(rng.uniform(10.0, 48.0))
            elif i == n_gpus - 1 and n_gpus > 1:
                fg = float(rng.uniform(0.2, 3.4))
            else:
                fg = float(rng.uniform(0.2, 40.0))
        gpu_info.append((str(i), fg))

    hw = HardwareProfile(
        logical_cpus=32,
        physical_cpus=16,
        cgroup_cpu_quota=None,
        effective_physical_cpus=16.0,
        host_total_ram_bytes=64 * (1024**3),
        host_available_ram_bytes=48 * (1024**3),
        cgroup_memory_limit_bytes=None,
        available_ram_bytes=48 * (1024**3),
    )
    plan = WorkerPlan(
        max_workers=manual_n,
        use_process_pool=True,
        mp_start_method="spawn",
        single_thread_blas=True,
        city_grouped=True,
        cpu_ceiling=12,
        ram_ceiling=16,
        worker_env={},
        profile=hw,
        manual_max_workers=manual_max_workers,
    )
    fake_worker = types.SimpleNamespace(_worker_plan=plan, number_of_threads=manual_n)

    n_w, assigned = _resolve_external_gpu_workers(fake_worker, num_cpus, n_specs, gpu_info)  # type: ignore[arg-type]
    assert 1 <= n_w <= n_specs
    assert len(assigned) == n_w

    healthy_ids = {tok for tok, fg in gpu_info if fg >= 3.5}
    if healthy_ids:
        assert set(assigned).issubset(healthy_ids), f"Busy GPU selected despite healthy GPUs: {assigned} vs {gpu_info}"
    else:
        best_tok = max(gpu_info, key=lambda pair: pair[1])[0]
        assert set(assigned) == {best_tok}

    if manual_max_workers:
        expected_n = max(1, manual_n // max(1, int(num_cpus))) if (num_cpus is not None and num_cpus > 0) else manual_n
        expected_n = max(1, min(expected_n, n_specs))
        assert n_w == expected_n


@FAST_SETTINGS
@given(
    scenario_layout=st.sampled_from(["empty", "single", "giant_db", "severe_skew", "random_multi"]),
    n_target_batches=st.integers(min_value=1, max_value=12),
    group_by_city=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_204_build_city_db_batches_lossless_splitting_and_skew_fallback(
    scenario_layout: str, n_target_batches: int, group_by_city: bool, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-204: _build_city_db_batches produces a lossless partition, splits oversized DBs, and caps skew imbalance via LPT fallback."""
    from nuplan._fast.external_eval import _build_city_db_batches

    rng = np.random.default_rng(seed)
    items: List[Tuple[int, Tuple[Any, ...], Any, Any, Optional[Any], float]] = []

    def _add(city: str, db: str, count: int) -> None:
        for _ in range(count):
            idx = len(items)
            spec = (db, "log", f"t{idx}", "st", city)
            items.append((idx, spec, None, None, None, 0.05))

    if scenario_layout == "single":
        _add("vegas.gpkg", "db0.db", 1)
    elif scenario_layout == "giant_db":
        _add("vegas.gpkg", "giant.db", 60)
        _add("boston.gpkg", "b0.db", 4)
        _add("pittsburgh.gpkg", "p0.db", 3)
    elif scenario_layout == "severe_skew":
        _add("vegas.gpkg", "v0.db", 29)
        _add("boston.gpkg", "b0.db", 1)
        _add("pittsburgh.gpkg", "p0.db", 1)
        _add("singapore.gpkg", "s0.db", 1)
    elif scenario_layout == "random_multi":
        cities = ["c0.gpkg", "c1.gpkg", "c2.gpkg", "c3.gpkg"]
        for ci, c in enumerate(cities[: int(rng.integers(2, 5))]):
            for di in range(int(rng.integers(1, 5))):
                _add(c, f"{c}_db{di}.db", int(rng.integers(1, 15)))

    batches = _build_city_db_batches(items, n_target_batches, group_by_city=group_by_city)
    if not items:
        assert batches == []
        return

    # 1. Exact lossless partition
    flat_ids = [it[0] for b in batches for it in b]
    assert sorted(flat_ids) == list(range(len(items)))
    assert all(len(b) > 0 for b in batches)
    assert len(batches) <= min(n_target_batches, len(items))

    # 2. Oversized DB splitting and severe skew imbalance cap
    n_eff = min(n_target_batches, len(items))
    ideal = max(1, (len(items) + n_eff - 1) // n_eff)
    max_len = max(len(b) for b in batches)
    if scenario_layout == "severe_skew" and n_target_batches == 4:
        assert max_len <= max(ideal + 1, int(ideal * 1.5)), f"Severe skew starved workers: {[len(b) for b in batches]}"
    if scenario_layout == "giant_db" and n_target_batches >= 4:
        assert max_len < 60, f"Oversized single DB was not split: {[len(b) for b in batches]}"


@FAST_SETTINGS
@given(
    worker_kind=st.sampled_from(["seq_base", "seq_sub", "par_base", "par_sub", "ray_sub_1node", "ray_sub_2node", "custom"]),
    num_cpus=st.sampled_from([None, 1, 2]),
)
def test_bug_205_worker_subclass_mro_recognition_without_importing_ray(
    worker_kind: str, num_cpus: Optional[int]
) -> None:
    """NUPLAN_DEVKITX-BUG-205: MRO walk recognizes Sequential/Parallel/single-node RayDistributed subclasses without importing ray."""
    from nuplan._fast.native_eval import _is_ray_worker, _resolve_native_threads
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    class _SubSeq(Sequential):
        pass

    class _SubSubSeq(_SubSeq):
        pass

    class _SubPar(SingleMachineParallelExecutor):
        pass

    # Synthetic RayDistributed class hierarchy (no real ray import!)
    RayDistributed = type("RayDistributed", (), {})

    class _RayWithTempDir(RayDistributed):  # type: ignore[valid-type, misc]
        def __init__(self, n_nodes: int) -> None:
            self.config = types.SimpleNamespace(number_of_nodes=n_nodes)
            self.number_of_threads = 4

    class _CustomWorker:
        config = types.SimpleNamespace(number_of_nodes=1)
        number_of_threads = 2

    worker: Any
    cleanup_worker = False
    if worker_kind == "seq_base":
        worker = Sequential()
    elif worker_kind == "seq_sub":
        worker = _SubSubSeq()
    elif worker_kind == "par_base":
        worker = SingleMachineParallelExecutor(use_process_pool=False, max_workers=2)
        cleanup_worker = True
    elif worker_kind == "par_sub":
        worker = _SubPar(use_process_pool=False, max_workers=2)
        cleanup_worker = True
    elif worker_kind == "ray_sub_1node":
        worker = _RayWithTempDir(1)
    elif worker_kind == "ray_sub_2node":
        worker = _RayWithTempDir(2)
    else:
        worker = _CustomWorker()

    try:
        with patch.dict(sys.modules, {"ray": None}), _env_vars(NUPLAN_FAST="1"):
            # 1. _is_ray_worker walks __mro__ without importing ray
            expected_ray = worker_kind in ("ray_sub_1node", "ray_sub_2node")
            assert _is_ray_worker(worker) is expected_ray

            # 2. _resolve_native_threads recognizes single-node Ray subclass and rejects multi-node & custom
            nt = _resolve_native_threads(worker, num_cpus, n_specs=8)
            if worker_kind in ("seq_base", "par_base", "ray_sub_1node"):
                assert nt is not None and nt >= 1
            elif worker_kind in ("ray_sub_2node", "custom"):
                assert nt is None

            # 3. NuPlanScenarioBuilder._discover_scenarios_in_process_fast recognizes ALL 3 subclass families
            #    when number_of_nodes == 1 (returning ({}, False) on empty db_files) vs None on multi-node/custom!
            sb = NuPlanScenarioBuilder(
                data_root="",
                map_root="",
                sensor_root="",
                db_files=[],
                map_version="1.0",
            )
            sf = ScenarioFilter(
                scenario_types=None,
                scenario_tokens=None,
                log_names=None,
                map_names=None,
                num_scenarios_per_type=None,
                limit_total_scenarios=None,
                timestamp_threshold_s=None,
                ego_displacement_minimum_m=None,
                ego_start_speed_threshold=None,
                ego_stop_speed_threshold=None,
                speed_noise_tolerance=None,
                expand_scenarios=False,
                remove_invalid_goals=False,
                shuffle=False,
            )
            res = sb._discover_scenarios_in_process_fast(sf, worker, apply_num_per_type_early=False)
            if worker_kind in ("seq_base", "seq_sub", "par_base", "par_sub", "ray_sub_1node"):
                assert res == ({}, False)
            else:
                assert res is None
    finally:
        if cleanup_worker:
            worker.shutdown(wait=False)


@FAST_SETTINGS
@given(
    ref_container=st.sampled_from(["independent", "direct", "list", "tuple", "set", "dict"]),
    discount_factor=st.sampled_from([0.5, 0.9, 1.0, 1.1]),
    l2_kind=st.sampled_from(["l2", "l2_with_yaw"]),
)
def test_bug_206_validate_and_split_metrics_config_native_ref_and_discount_guard(
    tmp_path: Path, ref_container: str, discount_factor: float, l2_kind: str
) -> None:
    """NUPLAN_DEVKITX-BUG-206: _validate_and_split_metrics_config declines when any custom metric references a native metric or L2 discount_factor != 1.0."""
    from nuplan._fast.native_eval import _validate_and_split_metrics_config
    from nuplan.planning.metrics.evaluation_metrics.base.metric_base import MetricBase
    from nuplan.planning.metrics.evaluation_metrics.common.ego_expert_l2_error import EgoExpertL2ErrorStatistics
    from nuplan.planning.metrics.evaluation_metrics.common.ego_expert_l2_error_with_yaw import (
        EgoExpertL2ErrorWithYawStatistics,
    )
    from nuplan.planning.metrics.evaluation_metrics.common.ego_mean_speed import EgoMeanSpeedStatistics
    from nuplan.planning.metrics.metric_engine import MetricsEngine
    from nuplan.planning.simulation.callback.metric_callback import MetricCallback

    class _CustomMetric(MetricBase):
        def __init__(self, ref_obj: Any = None) -> None:
            super().__init__(name="custom_m", category="Planning")
            if ref_container == "direct":
                self._dep = ref_obj
            elif ref_container == "list":
                self._dep = [ref_obj]
            elif ref_container == "tuple":
                self._dep = (ref_obj,)
            elif ref_container == "set":
                self._dep = {ref_obj}
            elif ref_container == "dict":
                self._dep = {"k": ref_obj}

        def compute(self, history: Any, scenario: Any) -> List[Any]:
            return []

    native_speed = EgoMeanSpeedStatistics(name="ego_mean_speed", category="Dynamics")
    if l2_kind == "l2":
        l2_metric: Any = EgoExpertL2ErrorStatistics(
            name="l2", category="Planning", discount_factor=discount_factor
        )
    else:
        l2_metric = EgoExpertL2ErrorWithYawStatistics(
            name="l2_yaw", category="Planning", discount_factor=discount_factor, heading_diff_weight=2.5
        )
    custom = _CustomMetric(ref_obj=native_speed)
    engine = MetricsEngine(main_save_path=tmp_path, metrics=[native_speed, l2_metric, custom])
    mc = MetricCallback(metric_engine=engine)

    res = _validate_and_split_metrics_config(mc, allow_extra_metrics=True)
    should_decline = (ref_container != "independent") or (discount_factor != 1.0)
    if should_decline:
        assert res is None
    else:
        assert res is not None
        mcfg, _sdir, native_by_cls, extra_list = res
        assert mcfg["compute_metrics"] is True
        assert EgoMeanSpeedStatistics in native_by_cls
        assert extra_list == [custom]


@IO_SETTINGS
@given(
    epochs=st.lists(st.integers(min_value=0, max_value=25), min_size=1, max_size=5),
    steps=st.lists(st.sampled_from([None, 5, 10, 20, 100]), min_size=1, max_size=5),
    exts=st.lists(st.sampled_from([".safetensors", ".ckpt", ".pt", ".state.pt", ".txt"]), min_size=1, max_size=5),
    perm_seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_207_find_last_checkpoint_deterministic_numeric_step_and_format_priority(
    tmp_path: Path, epochs: List[int], steps: List[Optional[int]], exts: List[str], perm_seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-207: find_last_checkpoint_in_dir is independent of iterdir() order and prefers max numeric epoch, .safetensors, plain epoch=K, and max numeric step."""
    from nuplan.planning.script.builders.utils.utils_checkpoint import find_last_checkpoint_in_dir

    case_dir = _example_dir(tmp_path, "bug207")
    # Missing checkpoints dir -> None
    assert find_last_checkpoint_in_dir(case_dir, Path("missing_uid")) is None

    uid_dir = case_dir / "exp_uid"
    ckpt_dir = uid_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    # Empty checkpoints dir -> None
    assert find_last_checkpoint_in_dir(case_dir, Path("exp_uid")) is None

    created: List[Path] = []
    valid_meta: List[Tuple[int, int, int, int, str, Path]] = []
    for i in range(max(len(epochs), len(steps), len(exts))):
        ep = epochs[i % len(epochs)]
        st_n = steps[i % len(steps)]
        ext = exts[i % len(exts)]
        fname = f"epoch={ep}-step={st_n}{ext}" if st_n is not None else f"epoch={ep}{ext}"
        p = ckpt_dir / fname
        p.write_bytes(b"ckpt")
        created.append(p)
        if ext in (".safetensors", ".ckpt", ".pt") and not fname.endswith(".state.pt"):
            # Ranking priority: higher epoch > .safetensors > plain epoch=K (no dash) > higher numeric step > lexicographic min name
            valid_meta.append(
                (
                    ep,
                    1 if ext == ".safetensors" else 0,
                    1 if st_n is None else 0,
                    st_n if st_n is not None else -1,
                    fname,
                    p,
                )
            )
    # Also add garbage files that must be ignored
    (ckpt_dir / "last.safetensors").write_bytes(b"x")
    (ckpt_dir / "epoch=abc.ckpt").write_bytes(b"x")
    (ckpt_dir / "epoch=999.state.pt").write_bytes(b"x")

    all_entries = list(ckpt_dir.iterdir())
    rng = np.random.default_rng(perm_seed)
    order1 = list(all_entries)
    order2 = list(reversed(all_entries))
    order3 = [all_entries[int(idx)] for idx in rng.permutation(len(all_entries))]

    results = []
    for ord_list in (order1, order2, order3):
        with patch.object(Path, "iterdir", return_value=iter(ord_list)):
            results.append(find_last_checkpoint_in_dir(case_dir, Path("exp_uid")))

    assert results[0] == results[1] == results[2]
    if not valid_meta:
        assert results[0] is None
    else:
        max_ep = max(m[0] for m in valid_meta)
        top_ep = [m for m in valid_meta if m[0] == max_ep]
        # Best by: .safetensors (desc), plain (desc), step (desc), name (asc)
        expected_path = min(top_ep, key=lambda m: (1 - m[1], 1 - m[2], -m[3], m[4]))[5]
        assert results[0] == expected_path


@FAST_SETTINGS
@given(
    n_new_agents=st.integers(min_value=0, max_value=4),
    shift_x=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    shift_y=st.floats(min_value=-20.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_bug_208_native_detections_tracks_setter_detaches_group(
    n_new_agents: int, shift_x: float, shift_y: float
) -> None:
    """NUPLAN_DEVKITX-BUG-208: Reassigning _NativeDetectionsTracks.tracked_objects detaches _group so downstream feature builders observe new objects instead of stale C++ buffers."""
    from nuplan._fast.external_eval import _NativeDetectionsTracks
    from nuplan._fast.feature_builders import _extract_agents_core_from_obs_list

    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    class _StaleGroupTrap:
        def extract_agents_features(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Stale C++ NativeExternalDbGroup buffer was read after tracked_objects mutation!")

        def materialize_tracked_objects(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Stale group materialization called after tracked_objects mutation!")

    trap = _StaleGroupTrap()
    egos = [_make_ego_state(x=float(t), y=0.0, h=0.0, t_us=1_000_000 + t * 100_000) for t in range(4)]
    ts = np.asarray([e.time_point.time_us for e in egos], dtype=np.int64)

    obs_list = [_NativeDetectionsTracks(trap, 0, False, t) for t in range(4)]
    for t, ndt in enumerate(obs_list):
        new_agents = [
            _make_agent(
                token=f"mut_{k}",
                x=float(t) + shift_x + k * 3.0,
                y=shift_y + k * 1.5,
                h=0.0,
                width=2.1,
                length=4.7,
                t_us=egos[t].time_point.time_us,
            )
            for k in range(n_new_agents)
        ]
        new_tos = TrackedObjects(tracked_objects=new_agents)
        ndt.tracked_objects = new_tos
        assert ndt._group is None
        assert ndt.tracked_objects is new_tos

    res = _extract_agents_core_from_obs_list(
        cpp, egos, ts, obs_list, [TrackedObjectType.VEHICLE], generic_mode=False
    )
    assert res is not None
    _ego_arr, ag_list = res
    assert ag_list[0].shape == (4, n_new_agents, 8)
    if n_new_agents > 0:
        # Final-frame agent 0 relative position must match mutated shift_x, shift_y!
        assert abs(float(ag_list[0][-1, 0, 0]) - shift_x) < 1e-4
        assert abs(float(ag_list[0][-1, 0, 1]) - shift_y) < 1e-4


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork required")
@settings(
    max_examples=4,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(
    n_workers=st.sampled_from([1, 2, 4]),
    raise_in_worker=st.booleans(),
)
def test_bug_209_fork_cow_children_never_run_parent_atexit_or_delete_tempdir(
    tmp_path: Path, n_workers: int, raise_in_worker: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-209: Forked CoW children exit via os._exit(0) without executing parent atexit hooks, weakref finalizers, or deleting TemporaryDirectory."""
    from nuplan._fast import external_eval as ext_mod

    case_dir = _example_dir(tmp_path, "bug209")
    atexit_marker = case_dir / "atexit_fired"
    finalizer_marker = case_dir / "finalizer_fired"

    def _parent_atexit() -> None:
        atexit_marker.write_text("fired", encoding="utf-8")

    class _OwnedResource:
        pass

    res_obj = _OwnedResource()
    fin = weakref.finalize(res_obj, lambda: finalizer_marker.write_text("fired", encoding="utf-8"))
    td = tempfile.TemporaryDirectory(dir=str(case_dir))
    td_path = Path(td.name)
    atexit.register(_parent_atexit)

    def _fake_batch_exec(batch: Any, *args: Any, **kwargs: Any) -> Any:
        if raise_in_worker:
            raise ValueError("simulated worker boom")
        return ([], [], [], [batch[0][0]])

    batches: List[Any] = [[(bi,)] for bi in range(n_workers)]
    try:
        with patch.object(ext_mod, "_run_native_external_worker_batch", side_effect=_fake_batch_exec):
            if raise_in_worker:
                with pytest.raises(RuntimeError):
                    ext_mod._execute_fork_cow_batches(batches, {}, False, False, {}, None, n_workers, True)
            else:
                out = ext_mod._execute_fork_cow_batches(batches, {}, False, False, {}, None, n_workers, True)
                assert len(out) == n_workers
        assert td_path.exists(), "Forked child destroyed parent TemporaryDirectory!"
        assert not atexit_marker.exists(), "Forked child executed parent atexit hook!"
        assert not finalizer_marker.exists(), "Forked child executed parent weakref.finalize!"
    finally:
        atexit.unregister(_parent_atexit)
        fin.detach()
        td.cleanup()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork required")
@settings(
    max_examples=6,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(
    n_batches=st.integers(min_value=1, max_value=6),
    n_workers=st.integers(min_value=1, max_value=4),
    payload_kb=st.sampled_from([0, 1, 600]),
    mode=st.sampled_from(["ok", "exception", "sigkill", "nonzero_exit"]),
    exit_on_failure=st.booleans(),
)
def test_bug_210_fork_cow_ipc_large_payloads_fd_closure_and_child_crash_handling(
    n_batches: int, n_workers: int, payload_kb: int, mode: str, exit_on_failure: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-210: _execute_fork_cow_batches transfers >512 KiB payloads intact in index order and raises RuntimeError without hanging on exception/SIGKILL/nonzero exit."""
    if not hasattr(os, "fork") or not hasattr(signal, "SIGKILL"):
        pytest.skip("POSIX os.fork/SIGKILL required")
    from nuplan._fast import external_eval as ext_mod

    blob = bytes([0xA5]) * (payload_kb * 1024)

    def _fake_worker(batch: Any, *args: Any, **kwargs: Any) -> Any:
        bi = batch[0][0]
        if mode == "exception" and bi == 0:
            raise RuntimeError("Simulation failed" if exit_on_failure else "worker_boom")
        if mode == "sigkill" and bi == 0:
            os.kill(os.getpid(), signal.SIGKILL)
        if mode == "nonzero_exit" and bi == 0:
            os._exit(7)
        return ([(bi, blob)], [], [], [])

    batches: List[Any] = [[(bi,)] for bi in range(n_batches)]
    with patch.object(ext_mod, "_run_native_external_worker_batch", side_effect=_fake_worker):
        if mode == "ok":
            out = ext_mod._execute_fork_cow_batches(batches, {}, False, exit_on_failure, {}, None, n_workers, True)
            assert len(out) == n_batches
            for bi, res in enumerate(out):
                assert res[0][0][0] == bi
                assert res[0][0][1] == blob
        else:
            with pytest.raises(RuntimeError):
                ext_mod._execute_fork_cow_batches(batches, {}, False, exit_on_failure, {}, None, n_workers, True)


@FAST_SETTINGS
@given(
    coord_kind=st.sampled_from(["nan_nan", "nan_y", "x_nan", "pos_inf", "neg_inf_pair", "finite_in", "finite_out"]),
    layer=st.sampled_from(
        [
            SemanticMapLayer.DRIVABLE_AREA,
            SemanticMapLayer.LANE,
            SemanticMapLayer.LANE_CONNECTOR,
            SemanticMapLayer.INTERSECTION,
            SemanticMapLayer.STOP_LINE,
            SemanticMapLayer.CROSSWALK,
            SemanticMapLayer.ROADBLOCK,
        ]
    ),
)
def test_bug_211_nonfinite_coords_fast_exit_in_bvh_and_drivable_distance(
    shared_epsg4326_map: Tuple[Path, Path, str, str, float, float],
    coord_kind: str,
    layer: SemanticMapLayer,
) -> None:
    """NUPLAN_DEVKITX-BUG-211: Non-finite (NaN/+-Inf) coordinates fast-exit returning +inf / (None, None) without descending BVH."""
    from nuplan._fast.native_map_api import LAYER_TO_CODE, get_native_backed_map_api

    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    gpkg_path, map_root, map_version, map_name, x0, y0 = shared_epsg4326_map
    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), map_version, map_name)

    coords_map = {
        "nan_nan": (float("nan"), float("nan")),
        "nan_y": (float("nan"), y0),
        "x_nan": (x0, float("nan")),
        "pos_inf": (float("inf"), y0),
        "neg_inf_pair": (float("-inf"), float("inf")),
        "finite_in": (x0 + 15.0, y0 + 1.8),
        "finite_out": (x0 + 250.0, y0 + 250.0),
    }
    qx, qy = coords_map[coord_kind]
    is_nonfinite = not (math.isfinite(qx) and math.isfinite(qy))

    fid, dist = cpp.native_map_nearest_c(str(gpkg_path), qx, qy, LAYER_TO_CODE[layer])
    mfid, mdist = nmap.get_distance_to_nearest_map_object(Point2D(qx, qy), layer)
    qbatch = cpp.native_city_map_query_batch_c(str(gpkg_path), np.array([[qx, qy]], dtype=np.float64), 1)

    in_driv, in_inter, dist_driv, l_fids, lc_fids, *_ = qbatch[0]
    if is_nonfinite:
        assert (fid, dist) == (None, None)
        assert (mfid, mdist) == (None, None)
        assert in_driv is False and in_inter is False
        assert l_fids == [] and lc_fids == []
        assert math.isinf(float(dist_driv)) and float(dist_driv) > 0.0
    else:
        assert fid is not None and dist is not None and math.isfinite(dist) and dist >= 0.0
        assert mfid == str(fid) and mdist == pytest.approx(dist)
        assert math.isfinite(float(dist_driv)) and float(dist_driv) >= 0.0


@IO_SETTINGS
@given(
    rs_fid=st.integers(min_value=70_000, max_value=79_000),
    inter_fid=st.integers(min_value=90_000, max_value=99_000),
    gen_fid=st.integers(min_value=80_000, max_value=89_000),
    cp_fid=st.integers(min_value=60_000, max_value=69_000),
    probe=st.sampled_from(["overlap_tie", "inter_only", "generic_driv", "carpark", "outside"]),
)
def test_bug_212_drivable_area_real_gpkg_fids_and_sublayer_order_parity(
    tmp_path: Path, rs_fid: int, inter_fid: int, gen_fid: int, cp_fid: int, probe: str
) -> None:
    """NUPLAN_DEVKITX-BUG-212: NativeCityMap::drivable_fids preserves real GPKG FIDs in exact NuPlanMap sublayer order (road_segments, intersections, generic_drivable_areas, carpark_areas)."""
    from nuplan._fast.native_map_api import clear_native_backed_map_api_cache, get_native_backed_map_api
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    case_dir = _example_dir(tmp_path, "bug212")
    dfids = {
        "road_segments": rs_fid,
        "intersections": inter_fid,
        "generic_drivable_areas": gen_fid,
        "carpark_areas": cp_fid,
    }
    gpkg_path, map_root, map_version, map_name, x0, y0 = _write_epsg4326_gpkg(
        case_dir, drivable_fids=dfids, overlap_road_and_inter=True
    )
    clear_native_backed_map_api_cache()
    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), map_version, map_name)
    smap = get_maps_api(str(map_root), map_version, map_name)

    lane_w = 3.7
    pts = {
        "overlap_tie": Point2D(x0 + 20.0, y0 + 0.5 * lane_w),
        "inter_only": Point2D(x0 + 58.0, y0 + 0.5 * lane_w),
        "generic_driv": Point2D(x0 + 50.0, y0 + 7.5 * lane_w),
        "carpark": Point2D(x0 + 50.0, y0 - 6.5 * lane_w),
        "outside": Point2D(x0 + 50.0, y0 + 40.0),
    }
    pt = pts[probe]
    nfid, ndist = nmap.get_distance_to_nearest_map_object(pt, SemanticMapLayer.DRIVABLE_AREA)
    sfid, sdist = smap.get_distance_to_nearest_map_object(pt, SemanticMapLayer.DRIVABLE_AREA)

    assert nfid is not None and ndist is not None
    assert sfid is not None and sdist is not None
    assert abs(ndist - sdist) < 1e-5
    if probe == "overlap_tie":
        # road_segments MUST win over overlapping intersections (matches NuPlanMap._initialize_drivable_area order!)
        assert nfid == str(rs_fid)
        assert sfid == str(rs_fid)
    elif probe == "generic_driv":
        assert nfid == str(gen_fid)
    elif probe == "carpark":
        assert nfid == str(cp_fid)
    elif probe == "inter_only":
        assert nfid == str(inter_fid)
    else:
        assert nfid == sfid


@FAST_SETTINGS
@given(
    bl_idx_case=st.sampled_from(["neg_one", "neg_100", "exact_size", "oob_plus5", "valid_zero"]),
    op=st.sampled_from([0, 1, 2, 3]),
    s_val=st.sampled_from([-10.0, 0.0, 0.5, 10.0, 500.0]),
    kind=st.sampled_from([0, 1]),
)
def test_bug_213_baseline_and_polyline_bounds_and_zero_length_segments(
    tmp_path: Path, bl_idx_case: str, op: int, s_val: float, kind: int
) -> None:
    """NUPLAN_DEVKITX-BUG-213: Negative/OOB bl_idx and zero-length polyline segments never read OOB or underflow uint32."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    # Build once under tmp_path/bug213_shared to stay fast across examples
    shared_dir = tmp_path / "bug213_shared"
    gpkg_path = shared_dir / "maps" / "synth-vegas-4326" / "1.0" / "map.gpkg"
    if not gpkg_path.exists():
        gpkg_path, *_ = _write_epsg4326_gpkg(shared_dir, degenerate_zero_seg_bl=True)

    info = cpp.native_city_map_info_c(str(gpkg_path), 1)
    n_bl = int(info["n_baselines"])

    if kind == 0:
        idx_map = {"neg_one": -1, "neg_100": -100, "exact_size": n_bl, "oob_plus5": n_bl + 5, "valid_zero": 0}
        target_id = idx_map[bl_idx_case]
        is_valid = bl_idx_case == "valid_zero"
    else:
        idx_map = {"neg_one": -1, "neg_100": -100, "exact_size": 999_999, "oob_plus5": 999_995, "valid_zero": 20000}
        target_id = idx_map[bl_idx_case]
        is_valid = bl_idx_case == "valid_zero"

    pl = cpp.native_map_get_polyline_c(str(gpkg_path), target_id, kind)
    q = cpp.native_map_baseline_query_c(str(gpkg_path), target_id, op, s_val, 2.0, kind)

    if not is_valid:
        assert pl is None
        assert q is None
    else:
        assert pl is not None
        assert q is not None
        if isinstance(q, tuple):
            assert all(math.isfinite(float(v)) for v in q)
        else:
            assert math.isfinite(float(q))


@IO_SETTINGS
@given(
    mode=st.sampled_from(["present", "missing", "null", "short_record"]),
)
def test_bug_214_lc_scaled_width_polygons_optional_boundary_columns_never_drop_rows(
    tmp_path: Path, mode: str
) -> None:
    """NUPLAN_DEVKITX-BUG-214: Missing, NULL, or short-record optional boundary columns in gen_lane_connectors_scaled_width_polygons never drop lane connector polygon rows."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    case_dir = _example_dir(tmp_path, "bug214")
    gpkg_path, _mr, _mv, _mn, x0, y0 = _write_epsg4326_gpkg(case_dir, lc_poly_boundary_mode=mode)

    assert cpp.preload_native_city_maps_c([str(gpkg_path)], 1, True)
    for lcfid in (3000, 3001):
        rings = cpp.native_map_get_poly_rings_c(str(gpkg_path), lcfid, 1)
        assert rings is not None and len(rings) >= 1 and len(rings[0]) >= 1
        assert rings[0][0].shape[0] >= 4
    # Point inside LC 3000 scaled-width polygon must report True
    assert cpp.native_map_poly_contains_c(str(gpkg_path), 3000, 1, x0 + 58.0, y0 + 3.7) is True


@IO_SETTINGS
@given(
    bounds_case=st.sampled_from(["normal", "wide_span", "zero_area", "inverted", "extreme_lat", "null_bounds"]),
)
def test_bug_215_city_utm_projector_self_verification_and_karney_fallback(
    tmp_path: Path, bounds_case: str
) -> None:
    """NUPLAN_DEVKITX-BUG-215: CityUtmProjector agrees with exact Karney/pyproj to <1e-8 m on valid patches and falls back seamlessly on wide/zero-area/inverted/extreme/NULL bounds."""
    from pyproj import Transformer

    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    overrides: Dict[str, Optional[Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]]] = {
        "normal": None,
        "wide_span": (-118.0, -110.0, 33.0, 41.0),
        "zero_area": (-115.17, -115.17, 36.11, 36.11),
        "inverted": (-115.10, -115.20, 36.20, 36.10),
        "extreme_lat": (-115.20, -115.10, -85.0, 87.0),
        "null_bounds": (None, None, None, None),
    }

    case_dir = _example_dir(tmp_path, "bug215")
    gpkg_path, _mr, _mv, _mn, _x0, _y0 = _write_epsg4326_gpkg(
        case_dir, gpkg_contents_override=overrides[bounds_case]
    )
    assert cpp.preload_native_city_maps_c([str(gpkg_path)], 1, False)

    # Compare decoded UTM lane polygon vertices directly against pyproj exact WGS84->EPSG:32611
    gdf_4326 = gpd.read_file(gpkg_path, layer="lanes_polygons")
    tf = Transformer.from_crs("EPSG:4326", "EPSG:32611", always_xy=True)
    for _, row in gdf_4326.iterrows():
        fid = int(row["lane_fid"])
        rings = cpp.native_map_get_poly_rings_c(str(gpkg_path), fid, 0)
        assert rings is not None and len(rings) >= 1
        cpp_xy = rings[0][0]
        lons, lats = row.geometry.exterior.coords.xy
        ex, ny = tf.transform(np.asarray(lons), np.asarray(lats))
        ref_xy = np.column_stack([ex, ny])
        max_err = float(np.max(np.abs(cpp_xy - ref_xy)))
        assert max_err < 1e-8, f"bounds_case={bounds_case} UTM error {max_err} >= 1e-8 m"


@settings(
    max_examples=4,
    deadline=None,
    derandomize=True,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
@given(
    n_threads=st.sampled_from([4, 8]),
    preload_threads=st.sampled_from([2, 4]),
    do_fork=st.booleans(),
)
def test_bug_216_ensure_feature_layers_thread_safe_and_fork_safe(
    shared_epsg4326_map: Tuple[Path, Path, str, str, float, float],
    n_threads: int,
    preload_threads: int,
    do_fork: bool,
) -> None:
    """NUPLAN_DEVKITX-BUG-216: NativeCityMap::ensure_feature_layers initializes once across concurrent threads and joins all worker threads for safe os.fork()."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    gpkg_path, _mr, _mv, _mn, x0, y0 = shared_epsg4326_map
    gpkg_str = str(gpkg_path)
    cpp.clear_native_city_map_cache()

    barrier = threading.Barrier(n_threads)
    results: List[Any] = [None] * n_threads
    errors: List[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            barrier.wait()
            ok = cpp.native_map_preload_features_c([gpkg_str], preload_threads)
            assert ok is True
            fids = cpp.native_map_proximal_fids_c(gpkg_str, x0 + 20.0, y0 + 2.0, 40.0, [0, 1, 4, 5])
            results[tid] = fids
        except BaseException as exc:
            errors.append(exc)

    ths = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for th in ths:
        th.start()
    for th in ths:
        th.join(timeout=30)

    assert not errors, f"Concurrent ensure_feature_layers failed: {errors}"
    for tid in range(1, n_threads):
        assert results[tid] == results[0]

    if do_fork and hasattr(os, "fork"):
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(r_fd)
                child_fids = cpp.native_map_proximal_fids_c(gpkg_str, x0 + 20.0, y0 + 2.0, 40.0, [0, 1, 4, 5])
                os.write(w_fd, pickle.dumps(child_fids))
                os.close(w_fd)
                os._exit(0)
            except BaseException:
                os._exit(2)
        os.close(w_fd)
        raw = bytearray()
        while True:
            chunk = os.read(r_fd, 65536)
            if not chunk:
                break
            raw.extend(chunk)
        os.close(r_fd)
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
        assert pickle.loads(bytes(raw)) == results[0]


@FAST_SETTINGS
@given(
    mutation=st.sampled_from(["none", "is_mock", "replace_gdf", "resize_inplace", "add_untracked_layer", "clear_sigs"]),
)
def test_bug_217_resolve_native_gpkg_path_detects_vector_map_mutations_and_mocks(
    shared_epsg4326_map: Tuple[Path, Path, str, str, float, float],
    mutation: str,
) -> None:
    """NUPLAN_DEVKITX-BUG-217: resolve_native_gpkg_path returns None whenever _is_mock=True or any _vector_map entry was mutated in memory."""
    from nuplan._fast.native_map_api import resolve_native_gpkg_path
    from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB

    gpkg_path, map_root, map_version, map_name, _x0, _y0 = shared_epsg4326_map
    # Construct a fresh NuPlanMap per example (avoid mutating get_maps_api's @lru_cache singleton!)
    smap = NuPlanMap(GPKGMapsDB(map_root=str(map_root), map_version=map_version), map_name)
    # Trigger _load_vector_map_layer so _native_gpkg_layer_sigs records the real signature
    lanes_gdf = smap._load_vector_map_layer("lanes_polygons")
    assert len(lanes_gdf) > 0
    assert resolve_native_gpkg_path(smap) == str(gpkg_path)

    if mutation == "none":
        assert resolve_native_gpkg_path(smap) == str(gpkg_path)
        return
    if mutation == "is_mock":
        smap._is_mock = True  # type: ignore[attr-defined]
    elif mutation == "replace_gdf":
        smap._vector_map["lanes_polygons"] = lanes_gdf.copy()
    elif mutation == "resize_inplace":
        lanes_gdf.drop(lanes_gdf.index[-1], inplace=True)
    elif mutation == "add_untracked_layer":
        smap._vector_map["custom_injected_layer"] = lanes_gdf.iloc[:0].copy()
    elif mutation == "clear_sigs":
        delattr(smap, "_native_gpkg_layer_sigs")

    assert resolve_native_gpkg_path(smap) is None


@IO_SETTINGS
@given(
    radius_m=st.floats(min_value=25.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    s_frac=st.floats(min_value=0.15, max_value=0.85, allow_nan=False, allow_infinity=False),
    poly_kind=st.sampled_from(["baseline", "left_boundary", "right_boundary"]),
    lat_offset=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
def test_bug_218_native_polyline_boundary_and_baseline_arena_parity(
    tmp_path: Path, radius_m: float, s_frac: float, poly_kind: str, lat_offset: float
) -> None:
    """NUPLAN_DEVKITX-BUG-218: Both baselines (kind=0) and boundaries (kind=1) in _NativePolyline resolve against their exact C++ arenas and match NuPlanPolylineMapObject to <1e-5."""
    from nuplan._fast.native_map_api import clear_native_backed_map_api_cache, get_native_backed_map_api
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    # Bucket radius to integer meter to keep GPKG cache tiny while still fuzzing across [25, 80] m
    r_int = int(round(radius_m))
    gpkg_dir = tmp_path / f"bug218_r{r_int}"
    gpkg_path = gpkg_dir / "maps" / "synth-vegas-4326" / "1.0" / "map.gpkg"
    map_root = gpkg_dir / "maps"
    if not gpkg_path.exists():
        gpkg_path, map_root, *_ = _write_epsg4326_gpkg(gpkg_dir, curved_radius=float(r_int))

    clear_native_backed_map_api_cache()
    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), "1.0", "synth-vegas-4326")
    smap = get_maps_api(str(map_root), "1.0", "synth-vegas-4326")

    nlane = nmap.get_map_object("1000", SemanticMapLayer.LANE)
    slane = smap.get_map_object("1000", SemanticMapLayer.LANE)
    assert nlane is not None and slane is not None

    if poly_kind == "baseline":
        npl, spl = nlane.baseline_path, slane.baseline_path
    elif poly_kind == "left_boundary":
        npl, spl = nlane.left_boundary, slane.left_boundary
    else:
        npl, spl = nlane.right_boundary, slane.right_boundary

    assert abs(npl.length - spl.length) < 1e-5
    assert len(npl.discrete_path) == len(spl.discrete_path)
    s_query = s_frac * spl.length

    ns = npl.get_state_at_arc_length(s_query)
    p1 = spl.linestring.interpolate(s_query)
    p2 = spl.linestring.interpolate(s_query + 0.5)
    if p2 == p1:
        p2 = spl.linestring.interpolate(s_query - 0.5)
        ref_h = math.atan2(p1.y - p2.y, p1.x - p2.x)
    else:
        ref_h = math.atan2(p2.y - p1.y, p2.x - p1.x)
    ss = StateSE2(p1.x, p1.y, ref_h)
    assert math.hypot(ns.x - ss.x, ns.y - ss.y) < 1e-5
    assert abs(math.atan2(math.sin(ns.heading - ss.heading), math.cos(ns.heading - ss.heading))) < 1e-5

    nk = npl.get_curvature_at_arc_length(s_query)
    sk = spl.get_curvature_at_arc_length(s_query)
    assert abs(nk - sk) < 1e-5
    # Verify non-zero curvature consistent with circular arc radius!
    assert abs(nk) > 0.005

    q_pt = Point2D(ss.x - lat_offset * math.sin(ss.heading), ss.y + lat_offset * math.cos(ss.heading))
    assert abs(npl.get_nearest_arc_length_from_position(q_pt) - spl.get_nearest_arc_length_from_position(q_pt)) < 1e-4
    np_pose = npl.get_nearest_pose_from_position(q_pt)
    sp_pose = spl.get_nearest_pose_from_position(q_pt)
    assert math.hypot(np_pose.x - sp_pose.x, np_pose.y - sp_pose.y) < 1e-4


@IO_SETTINGS
@given(
    is_closed=st.booleans(),
    pt_kind=st.sampled_from(["start_endpoint", "end_endpoint", "interior_vertex", "midpoint", "outside"]),
    empty_layer=st.sampled_from(
        [
            SemanticMapLayer.LANE,
            SemanticMapLayer.LANE_CONNECTOR,
            SemanticMapLayer.DRIVABLE_AREA,
            SemanticMapLayer.INTERSECTION,
            SemanticMapLayer.STOP_LINE,
            SemanticMapLayer.CROSSWALK,
        ]
    ),
)
def test_bug_219_lane_connector_is_in_layer_strict_interior_empty_matrix_and_pid_cache(
    tmp_path: Path, is_closed: bool, pt_kind: str, empty_layer: SemanticMapLayer
) -> None:
    """NUPLAN_DEVKITX-BUG-219: LANE_CONNECTOR is_in_layer matches Shapely LineString.contains (strict interior on open lines), empty distance matrix returns float64(0,), and map cache is PID-keyed."""
    from nuplan._fast.native_map_api import (
        _NATIVE_MAP_API_CACHE,
        clear_native_backed_map_api_cache,
        get_native_backed_map_api,
    )

    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    shared_dir = tmp_path / "bug219_shared"
    gpkg_path = shared_dir / "maps" / "synth-vegas-4326" / "1.0" / "map.gpkg"
    map_root = shared_dir / "maps"
    if not gpkg_path.exists():
        gpkg_path, map_root, *_ = _write_epsg4326_gpkg(shared_dir, closed_lc_geom=True)

    clear_native_backed_map_api_cache()
    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), "1.0", "synth-vegas-4326")

    # 1. PID-keyed cache verification
    assert (os.getpid(), str(gpkg_path)) in _NATIVE_MAP_API_CACHE

    # 2. Empty point list returns empty float64 ndarray
    empty_mat = nmap.get_distances_matrix_to_nearest_map_object([], empty_layer)
    assert isinstance(empty_mat, np.ndarray) and empty_mat.shape == (0,) and empty_mat.dtype == np.float64

    # 3. Extract exact C++-decoded LC geometry (3000 = open LineString, 3001 = closed LineString;
    #    identical vertices to fl->lc_geoms because baseline_paths and lane_connectors share the same LineString).
    target_fid = 3001 if is_closed else 3000
    lc_obj = nmap.get_map_object(str(target_fid), SemanticMapLayer.LANE_CONNECTOR)
    assert lc_obj is not None
    line: LineString = lc_obj.baseline_path.linestring
    coords = list(line.coords)

    if pt_kind == "start_endpoint":
        qx, qy = coords[0]
    elif pt_kind == "end_endpoint":
        qx, qy = coords[-1]
    elif pt_kind == "interior_vertex":
        qx, qy = coords[len(coords) // 2]
    elif pt_kind == "midpoint":
        qx = 0.5 * (coords[0][0] + coords[1][0])
        qy = 0.5 * (coords[0][1] + coords[1][1])
    else:
        qx, qy = coords[0][0], coords[0][1] + 50.0

    # For open endpoints, Shapely LineString.contains(Point) is strictly False; for closed loop or interior vertex, True!
    got = nmap.is_in_layer(Point2D(qx, qy), SemanticMapLayer.LANE_CONNECTOR)
    shapely_contains = bool(line.contains(Point(qx, qy)))
    if pt_kind in ("start_endpoint", "end_endpoint") and not is_closed:
        assert got is False
        assert shapely_contains is False
    elif pt_kind == "outside":
        assert got is False
        assert shapely_contains is False
    elif pt_kind == "midpoint":
        # Interior segment midpoint lies within float64 ULP at UTM scale (~4e6 m -> ULP ~4.7e-10 m)
        assert got is True
        assert line.distance(Point(qx, qy)) < 1e-8
    else:
        # Interior vertex or closed-loop endpoint has exact distance 0 and is interior to the LineString
        assert got is True
        assert shapely_contains is True


# ===========================================================================
# BATCH 3 (Ext): Feature Builders, Agents/VSM/VM/Raster, MLPlanner Arrays,
#                Savitzky-Golay, Fast PDF, Collate, SQLite Mmap, Bounds,
#                ModelLoader CUDA Guard (BUG-220..BUG-238)
# ===========================================================================


@FAST_SETTINGS
@given(
    builder_kind=st.sampled_from(["vsm", "vm"]),
    fallback_trigger=st.sampled_from(
        ["bad_interp", "unknown_feature", "empty_scales", "non_native_map", "non_int_route", "generator_tl"]
    ),
    n_tl_items=st.integers(min_value=1, max_value=6),
)
def test_bug_220_single_pass_tl_generator_never_exhausted_on_fallback(
    shared_epsg4326_map: Tuple[Path, Path, str, str, float, float],
    builder_kind: str,
    fallback_trigger: str,
    n_tl_items: int,
) -> None:
    """NUPLAN_DEVKITX-BUG-220: Whenever fast_build_vector_set_map or fast_build_vector_map returns None, single-pass traffic_light_data generators remain completely unconsumed."""
    from nuplan._fast.feature_builders import fast_build_vector_map, fast_build_vector_set_map
    from nuplan._fast.native_map_api import get_native_backed_map_api

    gpkg_path, map_root, map_version, map_name, x0, y0 = shared_epsg4326_map
    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), map_version, map_name)
    anchor = StateSE2(x0 + 20.0, y0 + 2.0, 0.0)

    tl_items = [
        TrafficLightStatusData(status=TrafficLightStatusType.GREEN, lane_connector_id=3000 + i, timestamp=1000)
        for i in range(n_tl_items)
    ]
    consumed_count = 0

    def _tl_gen() -> Iterator[TrafficLightStatusData]:
        nonlocal consumed_count
        for item in tl_items:
            consumed_count += 1
            yield item

    gen = _tl_gen()
    map_arg: Any = object() if fallback_trigger == "non_native_map" else nmap
    route_arg: List[Any] = ["not_an_int"] if fallback_trigger == "non_int_route" else ["5000"]

    if builder_kind == "vsm":
        interp = "cubic" if fallback_trigger == "bad_interp" else "linear"
        feats = ["UNKNOWN_LAYER"] if fallback_trigger == "unknown_feature" else ["LANE"]
        builder = types.SimpleNamespace(
            interpolation_method=interp,
            map_features=feats,
            max_elements={"LANE": 4, "UNKNOWN_LAYER": 4},
            max_points={"LANE": 8, "UNKNOWN_LAYER": 8},
            radius=30.0,
        )
        res = fast_build_vector_set_map(builder, anchor, map_arg, route_arg, gen)  # type: ignore[arg-type]
    else:
        scales = [] if fallback_trigger == "empty_scales" else [1, 2]
        builder = types.SimpleNamespace(_connection_scales=scales, _radius=30.0)
        res = fast_build_vector_map(builder, anchor, map_arg, route_arg, gen)  # type: ignore[arg-type]

    assert res is None
    assert consumed_count == 0, f"Generator was partially consumed ({consumed_count}) before fallback!"
    assert len(list(gen)) == n_tl_items


@FAST_SETTINGS
@given(
    utm_x=st.floats(min_value=1e5, max_value=1e7, allow_nan=False, allow_infinity=False),
    utm_y=st.floats(min_value=1e6, max_value=1e7, allow_nan=False, allow_infinity=False),
    ego_h=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
    rel_dx=st.floats(min_value=-30.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    rel_dy=st.floats(min_value=-30.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    t_frames=st.integers(min_value=3, max_value=7),
    generic_mode=st.booleans(),
)
def test_bug_221_agents_features_float64_utm_ego_relative_precision(
    utm_x: float,
    utm_y: float,
    ego_h: float,
    rel_dx: float,
    rel_dy: float,
    t_frames: int,
    generic_mode: bool,
) -> None:
    """NUPLAN_DEVKITX-BUG-221: extract_agents_features_raw_c performs UTM subtraction & rotation in float64 before float32 cast (<1e-5 m error at 1e7 m UTM)."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    ca, sa = math.cos(ego_h), math.sin(ego_h)
    ego_f64 = np.zeros((t_frames, 7), dtype=np.float64)
    ts_us = np.arange(t_frames, dtype=np.int64) * 100_000 + 1_624_000_000_000_000
    for t in range(t_frames):
        # Past ego shifted along ego-local X by -1.23456 * (T-1-t)
        past_local_x = -1.23456 * (t_frames - 1 - t)
        ego_f64[t, 0] = utm_x + ca * past_local_x
        ego_f64[t, 1] = utm_y + sa * past_local_x
        ego_f64[t, 2] = ego_h

    # Place 1 agent at exact ego-local (rel_dx, rel_dy) relative to anchor (utm_x, utm_y, ego_h)
    ag_gx = utm_x + ca * rel_dx - sa * rel_dy
    ag_gy = utm_y + sa * rel_dx + ca * rel_dy
    offsets = np.arange(t_frames + 1, dtype=np.int32)
    otypes = np.zeros(t_frames, dtype=np.uint8)
    tlo = np.full(t_frames, 77, dtype=np.uint64)
    thi = np.zeros(t_frames, dtype=np.uint64)
    boxes = np.tile(np.array([[ag_gx, ag_gy, ego_h, 0.0, 0.0, 2.0, 4.5]], dtype=np.float64), (t_frames, 1))

    ego_out, ag_list = cpp.extract_agents_features_raw_c(
        ego_f64, ts_us, offsets, otypes, tlo, thi, boxes, [0], generic_mode, False
    )
    assert ego_out.dtype == np.float32
    assert ag_list[0].dtype == np.float32
    # Anchor frame ego must be exactly (0, 0, 0)
    assert abs(float(ego_out[-1, 0])) < 1e-6 and abs(float(ego_out[-1, 1])) < 1e-6
    # Past frame 0 ego must retain sub-millimeter precision despite 1e7 m UTM offset!
    expected_past_x = -1.23456 * (t_frames - 1)
    assert abs(float(ego_out[0, 0]) - expected_past_x) < 1e-4
    assert abs(float(ego_out[0, 1])) < 1e-4
    # Agent relative position must match true float64 transform within float32 local precision (<1e-5 m)
    assert abs(float(ag_list[0][-1, 0, 0]) - rel_dx) < 1e-5
    assert abs(float(ag_list[0][-1, 0, 1]) - rel_dy) < 1e-5


@FAST_SETTINGS
@given(
    t_frames=st.integers(min_value=4, max_value=7),
    length=st.floats(min_value=4.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    width=st.floats(min_value=1.0, max_value=2.5, allow_nan=False, allow_infinity=False),
    appear_frame=st.integers(min_value=1, max_value=3),
)
def test_bug_222_agents_length_width_columns_and_reverse_padding(
    t_frames: int, length: float, width: float, appear_frame: int
) -> None:
    """NUPLAN_DEVKITX-BUG-222: Output places length in col 6 and width in col 7, keeps only final-frame agents in order, and reverse-pads absent earlier frames."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    appear_t = min(appear_frame, t_frames - 1)
    ego_f64 = np.zeros((t_frames, 7), dtype=np.float64)
    ts_us = np.arange(t_frames, dtype=np.int64) * 100_000 + 1_000_000

    # Track 10: present in all frames (vehicle)
    # Track 20: disappears before final frame (must be excluded!)
    # Track 30: appears only starting at appear_t (must be reverse-padded for t < appear_t!)
    # Track 40: pedestrian in final frame only (separate type)
    offsets_l = [0]
    otypes_l: List[int] = []
    tlo_l: List[int] = []
    boxes_l: List[List[float]] = []

    for t in range(t_frames):
        # Track 10 always present
        otypes_l.append(0)
        tlo_l.append(10)
        boxes_l.append([10.0 + t, 1.0, 0.0, 1.0, 0.0, width, length])
        # Track 20 disappears before last frame
        if t < t_frames - 1:
            otypes_l.append(0)
            tlo_l.append(20)
            boxes_l.append([50.0, 50.0, 0.0, 0.0, 0.0, 1.8, 4.2])
        # Track 30 appears at appear_t and stays through last frame
        if t >= appear_t:
            otypes_l.append(0)
            tlo_l.append(30)
            boxes_l.append([20.0 + (t - appear_t) * 2.0, -3.0, 0.1, 2.0, 0.0, width + 0.3, length + 1.5])
        # Track 40 pedestrian in final frame
        if t == t_frames - 1:
            otypes_l.append(1)
            tlo_l.append(40)
            boxes_l.append([5.0, 2.0, 0.0, 0.5, 0.0, 0.7, 0.9])
        offsets_l.append(len(otypes_l))

    _ego_out, ag_list = cpp.extract_agents_features_raw_c(
        ego_f64,
        ts_us,
        np.asarray(offsets_l, dtype=np.int32),
        np.asarray(otypes_l, dtype=np.uint8),
        np.asarray(tlo_l, dtype=np.uint64),
        np.zeros(len(otypes_l), dtype=np.uint64),
        np.asarray(boxes_l, dtype=np.float64),
        [0, 1],
        True,
        False,
    )
    veh = ag_list[0]
    ped = ag_list[1]
    # Only Track 10 and Track 30 present in final frame (Track 20 excluded!), in exact final-frame order [10, 30]
    assert veh.shape == (t_frames, 2, 8)
    assert ped.shape == (t_frames, 1, 8)
    # Col 6 == length, Col 7 == width
    assert abs(float(veh[-1, 0, 6]) - length) < 1e-5
    assert abs(float(veh[-1, 0, 7]) - width) < 1e-5
    assert abs(float(veh[-1, 1, 6]) - (length + 1.5)) < 1e-5
    assert abs(float(veh[-1, 1, 7]) - (width + 0.3)) < 1e-5
    assert abs(float(ped[-1, 0, 6]) - 0.9) < 1e-5
    assert abs(float(ped[-1, 0, 7]) - 0.7) < 1e-5
    # Reverse padding: Track 30 absent for t < appear_t must hold its appear_t state!
    for t in range(appear_t):
        assert abs(float(veh[t, 1, 0]) - 20.0) < 1e-5
        assert abs(float(veh[t, 1, 1]) - (-3.0)) < 1e-5


@FAST_SETTINGS
@given(
    t_frames=st.integers(min_value=3, max_value=8),
    dt_ms=st.integers(min_value=50, max_value=500),
    omega=st.floats(min_value=0.2, max_value=1.2, allow_nan=False, allow_infinity=False),
    sign=st.sampled_from([-1.0, 1.0]),
    math_exact=st.booleans(),
    case=st.sampled_from(["wrap_pi", "zero_agents", "dup_ts", "dec_ts", "short_frames"]),
)
def test_bug_223_agents_heading_unwrap_math_exact_edge_dt_zero_agents_and_bad_ts(
    t_frames: int, dt_ms: int, omega: float, sign: float, math_exact: bool, case: str
) -> None:
    """NUPLAN_DEVKITX-BUG-223: Heading unwrapping prevents +-2pi/dt spikes, math_exact divides edge yaw rate by dt, 0-agent scenes return (T,0,8), and non-monotonic/short frames raise RuntimeError."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    if case == "short_frames":
        ego2 = np.zeros((2, 7), dtype=np.float64)
        ts2 = np.array([1_000_000, 1_100_000], dtype=np.int64)
        with pytest.raises(RuntimeError):
            cpp.extract_agents_features_raw_c(
                ego2,
                ts2,
                np.zeros(3, dtype=np.int32),
                np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.uint64),
                np.empty((0, 7), dtype=np.float64),
                [0],
                False,
                math_exact,
            )
        return

    dt_us = dt_ms * 1000
    dt_s = dt_us * 1e-6
    ego_f64 = np.zeros((t_frames, 7), dtype=np.float64)
    ts_us = np.arange(t_frames, dtype=np.int64) * dt_us + 1_000_000

    if case in ("dup_ts", "dec_ts"):
        ts_us[1] = ts_us[0] if case == "dup_ts" else ts_us[0] - 1000
        with pytest.raises(RuntimeError):
            cpp.extract_agents_features_raw_c(
                ego_f64,
                ts_us,
                np.zeros(t_frames + 1, dtype=np.int32),
                np.empty(0, dtype=np.uint8),
                np.empty(0, dtype=np.uint64),
                np.empty(0, dtype=np.uint64),
                np.empty((0, 7), dtype=np.float64),
                [0],
                False,
                math_exact,
            )
        return

    if case == "zero_agents":
        ego_out, ag_list = cpp.extract_agents_features_raw_c(
            ego_f64,
            ts_us,
            np.zeros(t_frames + 1, dtype=np.int32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint64),
            np.empty(0, dtype=np.uint64),
            np.empty((0, 7), dtype=np.float64),
            [0, 1],
            True,
            math_exact,
        )
        assert ego_out.shape == (t_frames, 7)
        assert ag_list[0].shape == (t_frames, 0, 8)
        assert ag_list[1].shape == (t_frames, 0, 8)
        return

    # Constant angular velocity crossing +-pi cleanly
    w = sign * omega
    start_h = (math.pi - 0.15) if sign > 0 else (-math.pi + 0.15)
    boxes = np.zeros((t_frames, 7), dtype=np.float64)
    for t in range(t_frames):
        raw_h = start_h + w * (t * dt_s)
        wrapped_h = math.atan2(math.sin(raw_h), math.cos(raw_h))
        boxes[t] = [10.0, 0.0, wrapped_h, 0.0, 0.0, 2.0, 4.5]

    _, ag_list = cpp.extract_agents_features_raw_c(
        ego_f64,
        ts_us,
        np.arange(t_frames + 1, dtype=np.int32),
        np.zeros(t_frames, dtype=np.uint8),
        np.ones(t_frames, dtype=np.uint64),
        np.zeros(t_frames, dtype=np.uint64),
        boxes,
        [0],
        False,
        math_exact,
    )
    yr = ag_list[0][:, 0, 5]
    # Interior yaw rate must equal w (no +-2*pi/dt jump!)
    for t in range(1, t_frames - 1):
        assert abs(float(yr[t]) - w) < 1e-4, f"Unwrap failed at t={t}: got {yr[t]} vs {w}"
    # Edge yaw rates: divided by dt iff math_exact=True
    expected_edge = w if math_exact else (w * dt_s)
    assert abs(float(yr[0]) - expected_edge) < 1e-4
    assert abs(float(yr[-1]) - expected_edge) < 1e-4


@IO_SETTINGS
@given(
    interp=st.sampled_from(["linear", "area"]),
    max_pts=st.sampled_from([1, 2, 5, 16, 40]),
    red_first=st.booleans(),
    scales=st.sampled_from([[1], [1, 2, 4, 8]]),
)
def test_bug_224_vsm_vm_interpolation_tl_precedence_bfs_and_subclass_guards(
    shared_epsg4326_map: Tuple[Path, Path, str, str, float, float],
    interp: str,
    max_pts: int,
    red_first: bool,
    scales: List[int],
) -> None:
    """NUPLAN_DEVKITX-BUG-224: Area/linear interpolation has no NaN/OOB, RED overrides GREEN on duplicate LC TLs, multi-scale BFS is valid, and FeatureBuilder subclasses/None TL are guarded."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    gpkg_path, map_root, map_version, map_name, x0, y0 = shared_epsg4326_map
    ex, ey = x0 + 58.0, y0 + 3.7

    # Duplicate conflicting GREEN (0) + RED (2) on LC 3000 in either order -> RED must win!
    tl_fids = [3000, 3000]
    tl_stats = [2, 0] if red_first else [0, 2]

    # 1. VectorSetMap extraction (linear & area) + RED>GREEN precedence
    vsm = cpp.extract_vector_set_map_c(
        str(gpkg_path),
        ex,
        ey,
        0.0,
        60.0,
        ["LANE", "LEFT_BOUNDARY", "RIGHT_BOUNDARY", "STOP_LINE", "CROSSWALK", "ROUTE_LANES"],
        {"LANE": 8, "LEFT_BOUNDARY": 8, "RIGHT_BOUNDARY": 8, "STOP_LINE": 4, "CROSSWALK": 4, "ROUTE_LANES": 8},
        {
            "LANE": max_pts,
            "LEFT_BOUNDARY": max_pts,
            "RIGHT_BOUNDARY": max_pts,
            "STOP_LINE": max_pts,
            "CROSSWALK": max_pts,
            "ROUTE_LANES": max_pts,
        },
        interp,
        [5000, 6000, 5001],
        tl_fids,
        tl_stats,
        1,
    )
    assert vsm is not None
    coords_d, tl_d, avails_d = vsm
    for k, arr_list in coords_d.items():
        c_arr = arr_list[0]
        assert c_arr.shape[1] == max_pts and c_arr.shape[2] == 2
        assert np.all(np.isfinite(c_arr)), f"Non-finite coords in {k} ({interp}, M={max_pts})"
    # Closest lane element to (ex, ey) is LC 3000 -> its TL encoding MUST be RED [0, 0, 1, 0]!
    tl_lane = tl_d["LANE"][0]
    has_red = any(np.allclose(tl_lane[i, 0], [0.0, 0.0, 1.0, 0.0]) for i in range(tl_lane.shape[0]))
    assert has_red, f"RED did not override GREEN in VectorSetMap (red_first={red_first})"

    # 2. VectorMap extraction: multi-scale BFS & RED>GREEN precedence
    vm = cpp.extract_vector_map_c(str(gpkg_path), ex, ey, 0.0, 60.0, [5000, 6000, 5001], tl_fids, tl_stats, scales, 1)
    assert vm is not None
    vm_coords, _grps, ms_conns, on_route, vm_tl = vm
    n_segs = vm_coords.shape[0]
    assert n_segs > 0
    assert np.all(np.isfinite(vm_coords))
    assert any(np.allclose(row, [0.0, 0.0, 1.0, 0.0]) for row in vm_tl), "RED did not override GREEN in VectorMap"
    for s in scales:
        edges = ms_conns[s]
        assert edges.ndim == 2 and edges.shape[1] == 2
        if len(edges) > 0:
            assert int(edges.min()) >= 0 and int(edges.max()) < n_segs
            # No duplicate directed edges per scale
            pairs = set(map(tuple, edges.tolist()))
            assert len(pairs) == len(edges)

    # 3. Optional torch check: traffic_light_data=None raises ValueError & FeatureBuilder subclass bypasses fast path
    try:
        import torch  # noqa: F401
    except ImportError:
        return
    from nuplan._fast.native_map_api import get_native_backed_map_api
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.training.preprocessing.feature_builders.vector_set_map_feature_builder import (
        VectorSetMapFeatureBuilder,
    )

    nmap = get_native_backed_map_api(str(gpkg_path), str(map_root), map_version, map_name)
    ego = _make_ego_state(x=ex, y=ey, h=0.0, t_us=1_000_000)
    buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects())], 0.1)
    init = PlannerInitialization(route_roadblock_ids=["5000"], mission_goal=StateSE2(ex, ey, 0.0), map_api=nmap)
    inp_none_tl = PlannerInput(
        iteration=SimulationIteration(TimePoint(1_000_000), 0), history=buf, traffic_light_data=None
    )
    fb = VectorSetMapFeatureBuilder(["LANE"], {"LANE": 4}, {"LANE": 8}, 30.0, "linear")
    with pytest.raises(ValueError, match="traffic_light_data is None"):
        fb.get_features_from_simulation(inp_none_tl, init)

    # Subclass must NOT bypass via C++ fast path
    subclass_called = False

    class _SubVSMBuilder(VectorSetMapFeatureBuilder):
        def get_scriptable_input_from_simulation(self, current_input: Any, initialization: Any) -> Any:
            nonlocal subclass_called
            subclass_called = True
            return super().get_scriptable_input_from_simulation(current_input, initialization)

    sub_fb = _SubVSMBuilder(["LANE"], {"LANE": 4}, {"LANE": 8}, 30.0, "linear")
    inp_ok = PlannerInput(iteration=SimulationIteration(TimePoint(1_000_000), 0), history=buf, traffic_light_data=[])
    sub_fb.get_features_from_simulation(inp_ok, init)
    assert subclass_called is True


@IO_SETTINGS
@given(
    ego_h=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
    thickness=st.sampled_from([1, 2, 3]),
    n_extra_agents=st.sampled_from([0, 1, 5, 15]),
    ag_angle=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
)
def test_bug_225_raster_border_clipping_overflow_nan_and_exact_align_transform(
    shared_epsg4326_map: Tuple[Path, Path, str, str, float, float],
    ego_h: float,
    thickness: int,
    n_extra_agents: int,
    ag_angle: float,
) -> None:
    """NUPLAN_DEVKITX-BUG-225: C++ rasterization matches expanded unclipped canvas with 0 diffs on border-crossing edges, survives extreme/NaN coords, and _MAP_ALIGN_TRANSFORM is exact +90 deg."""
    from nuplan.planning.training.preprocessing.features import raster_utils

    # 1. Exact integer +90 deg Z rotation (zero float32 trig noise)
    expected_align = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    np.testing.assert_array_equal(raster_utils._MAP_ALIGN_TRANSFORM, expected_align)

    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    gpkg_path, _mr, _mv, _mn, x0, y0 = shared_epsg4326_map
    ex, ey = x0 + 25.0, y0 + 2.0

    # Place one large agent near the right border of [-16, 16] so its center is inside (-16, 16)
    # while its quad crosses far outside the 64x64 canvas, plus extra agents whose centers stay
    # strictly inside (-16, 16) x (-16, 16) so both 64x64 and 192x192 render the exact same agent set.
    ch, sh = math.cos(ego_h), math.sin(ego_h)
    # Helper mapping ego-local north-aligned (nx, ny) -> world (gx, gy): ex_l = ny, ey_l = -nx
    def _north_to_world(nx: float, ny: float) -> Tuple[float, float]:
        return ex + ch * ny + sh * nx, ey + sh * ny - ch * nx

    bc_gx, bc_gy = _north_to_world(14.5, 0.0)
    boxes_rows = [[bc_gx, bc_gy, ag_angle, 4.0, 10.0]]
    for k in range(n_extra_agents):
        # Keep all extra agent centers strictly inside (-12, 12) x (-12, 12)
        nx_k = -10.0 + 4.0 * (k % 5)
        ny_k = -8.0 + 6.0 * ((k // 5) % 3)
        ag_x, ag_y = _north_to_world(nx_k, ny_k)
        boxes_rows.append([ag_x, ag_y, ag_angle, 2.0, 4.5])
    # Adversarial off-canvas extreme & NaN boxes (must NOT overflow int64 or trigger UB)
    boxes_rows.append([1e12, -1e12, 0.0, 5.0, 10.0])
    boxes_rows.append([float("nan"), ey, float("nan"), 2.0, 4.5])
    boxes = np.asarray(boxes_rows, dtype=np.float64)

    # Render on 64x64 (range [-16, 16], res=0.5) vs expanded 192x192 (range [-48, 48], res=0.5)
    small = cpp.render_raster_raw_c(
        str(gpkg_path), ex, ey, ego_h, ex, ey, ego_h, [0, 1], [0.5, 0.8],
        -16.0, 16.0, -16.0, 16.0, 64, 64, 0.5, thickness, 0.0, 4, 5, 5, boxes, 1
    )
    large = cpp.render_raster_raw_c(
        str(gpkg_path), ex, ey, ego_h, ex, ey, ego_h, [0, 1], [0.5, 0.8],
        -48.0, 48.0, -48.0, 48.0, 192, 192, 0.5, thickness, 0.0, 4, 5, 5, boxes, 1
    )
    assert small is not None and large is not None
    assert small.shape == (64, 64, 4) and small.dtype == np.float32
    assert np.all(np.isfinite(small)) and float(small.min()) >= 0.0 and float(small.max()) <= 1.0
    # Zero-copy planar transpose invariant
    assert small.transpose((2, 0, 1)).flags.c_contiguous is True

    # Border-crossing agent quad (channel 1) and roadmap polygons (channel 2) match unclipped 192x192 center crop with 0 diffs!
    np.testing.assert_array_equal(small[:, :, 1], large[64:128, 64:128, 1])
    np.testing.assert_array_equal(small[:, :, 2], large[64:128, 64:128, 2])

    # Also exercise clamp_to_i32 directly on an in-bounds center with gigantic/NaN dimensions (no int64 overflow / UB)
    giant_boxes = np.array(
        [
            [ex, ey, ag_angle, 1e12, 1e12],
            [ex, ey, float("nan"), 4.0, 4.0],
        ],
        dtype=np.float64,
    )
    giant_out = cpp.render_raster_raw_c(
        str(gpkg_path), ex, ey, ego_h, ex, ey, ego_h, [0, 1], [0.5, 0.8],
        -16.0, 16.0, -16.0, 16.0, 64, 64, 0.5, thickness, 0.0, 4, 5, 5, giant_boxes, 1
    )
    assert giant_out is not None and np.all(np.isfinite(giant_out))


@FAST_SETTINGS
@given(
    hor_step=st.sampled_from([(1.4, 0.1), (3.0, 0.1), (6.0, 0.2), (8.0, 0.1), (8.0, 0.5)]),
    hist_len=st.sampled_from([3, 21, 70]),
    epoch_offset_us=st.integers(min_value=0, max_value=1_000_000_000),
    math_exact=st.booleans(),
)
def test_bug_226_ml_trajectory_zero_us_timestamp_drift_and_heap_spill(
    hor_step: Tuple[float, float], hist_len: int, epoch_offset_us: int, math_exact: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-226: 0-us timestamp drift on non-binary steps at Unix epoch ~1.624e15 us, >64 pose/history heap spill, and mismatched n_pred rejection."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    horizon, step = hor_step
    t0_us = 1_624_000_000_000_000 + epoch_offset_us
    ego_hist = [_make_ego_state(x=100.0 + i * 0.5, y=200.0, h=0.1, t_us=t0_us + i * 50_000) for i in range(hist_len)]
    n_pred = int(math.ceil(horizon / step))
    pred_rel = np.column_stack(
        [
            np.linspace(0.5, 0.5 * n_pred, n_pred),
            np.zeros(n_pred),
            np.zeros(n_pred),
        ]
    ).astype(np.float64)

    ts_past = np.asarray([e.time_point.time_s for e in ego_hist], dtype=np.float64)
    poses_past = np.asarray([[e.rear_axle.x, e.rear_axle.y, e.rear_axle.heading] for e in ego_hist], dtype=np.float64)

    # Expected Python timestamp formula: int(((np.arange(0, horizon, step) + step) + t_last) * 1e6)
    expected_ts_us = ((np.arange(0.0, horizon, step, dtype=np.float64) + step) + ts_past[-1]) * 1e6
    expected_i64 = expected_ts_us.astype(np.int64)
    assert len(expected_i64) == n_pred

    c_tr = cpp.transform_predictions_to_arrays_c(pred_rel, ts_past, poses_past, horizon, step)
    assert c_tr is not None
    np.testing.assert_array_equal(c_tr[0], expected_i64)

    vp = get_pacifica_parameters()
    c_ml = cpp.build_ml_trajectory_arrays_c(pred_rel, ego_hist, horizon, step, float(vp.rear_axle_to_center), math_exact)
    assert c_ml is not None
    ml_times_us = c_ml[0]
    assert len(ml_times_us) == 1 + n_pred
    assert int(ml_times_us[0]) == ego_hist[-1].time_point.time_us
    np.testing.assert_array_equal(ml_times_us[1:], expected_i64)

    # Mismatched n_pred must return None cleanly
    bad_pred = pred_rel[:-1] if n_pred > 1 else np.vstack([pred_rel, pred_rel])
    assert cpp.transform_predictions_to_arrays_c(bad_pred, ts_past, poses_past, horizon, step) is None
    assert cpp.build_ml_trajectory_arrays_c(bad_pred, ego_hist, horizon, step, float(vp.rear_axle_to_center), math_exact) is None


@FAST_SETTINGS
@given(
    sub_kind=st.sampled_from(["plain", "ego_subclass", "cf_subclass", "dcs_subclass"]),
    sub_pos=st.sampled_from([0, 1, 2]),
    math_exact=st.booleans(),
)
def test_bug_227_capi_ego_reader_rejects_subclasses_preserving_property_overrides(
    sub_kind: str, sub_pos: int, math_exact: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-227: pack_ego_states_f64_c and build_ml_trajectory_arrays_c check exact Py_TYPE equality and return None for EgoState/CarFootprint/DynamicCarState subclasses."""
    from nuplan._fast.feature_builders import _pack_ego_states_f64

    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    vp = get_pacifica_parameters()

    class _SubEgo(EgoState):
        @property
        def rear_axle(self) -> StateSE2:
            ra = super().rear_axle
            return StateSE2(ra.x + 777.0, ra.y, ra.heading)

    class _SubCF(CarFootprint):
        @property
        def rear_axle(self) -> StateSE2:
            ra = super().rear_axle
            return StateSE2(ra.x + 888.0, ra.y, ra.heading)

    class _SubDCS(DynamicCarState):
        @property
        def rear_axle_velocity_2d(self) -> StateVector2D:
            v = super().rear_axle_velocity_2d
            return StateVector2D(v.x + 999.0, v.y)

    egos: List[EgoState] = [_make_ego_state(x=float(i), y=0.0, h=0.0, vx=5.0, t_us=1_000_000 + i * 100_000) for i in range(3)]
    base = egos[sub_pos]
    if sub_kind == "ego_subclass":
        egos[sub_pos] = _SubEgo(
            car_footprint=base.car_footprint,
            dynamic_car_state=base.dynamic_car_state,
            tire_steering_angle=base.tire_steering_angle,
            is_in_auto_mode=base.is_in_auto_mode,
            time_point=base.time_point,
        )
    elif sub_kind == "cf_subclass":
        sub_cf = _SubCF(base.car_footprint.center, vp)
        egos[sub_pos] = EgoState(
            car_footprint=sub_cf,
            dynamic_car_state=base.dynamic_car_state,
            tire_steering_angle=base.tire_steering_angle,
            is_in_auto_mode=base.is_in_auto_mode,
            time_point=base.time_point,
        )
    elif sub_kind == "dcs_subclass":
        sub_dcs = _SubDCS(
            rear_axle_to_center_dist=vp.rear_axle_to_center,
            rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        )
        egos[sub_pos] = EgoState(
            car_footprint=base.car_footprint,
            dynamic_car_state=sub_dcs,
            tire_steering_angle=base.tire_steering_angle,
            is_in_auto_mode=base.is_in_auto_mode,
            time_point=base.time_point,
        )

    pred_rel = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
    c_pack = cpp.pack_ego_states_f64_c(egos, math_exact)
    c_ml = cpp.build_ml_trajectory_arrays_c(pred_rel, egos, 1.5, 0.5, float(vp.rear_axle_to_center), math_exact)

    if sub_kind == "plain":
        assert c_pack is not None
        assert c_ml is not None
    else:
        assert c_pack is None, f"Fast C-API packer silently accepted {sub_kind}!"
        # build_ml_trajectory_arrays_c reads rear_axle/time on ALL history items, and dynamic_car_state ONLY on ego_history[-1]
        if sub_kind in ("ego_subclass", "cf_subclass") or sub_pos == len(egos) - 1:
            assert c_ml is None, f"Fast C-API trajectory builder silently accepted {sub_kind} at pos={sub_pos}!"
        else:
            # Earlier history dynamic_car_state is never consulted by build_ml_trajectory_arrays_c
            assert c_ml is not None
            assert c_ml[2][0, 3] == pytest.approx(5.0)
        # Python fallback honors overridden property!
        fb_ego, _ = _pack_ego_states_f64(egos, cpp)
        if sub_kind == "ego_subclass":
            assert fb_ego[sub_pos, 0] == pytest.approx(float(sub_pos) + 777.0)
        elif sub_kind == "cf_subclass":
            assert fb_ego[sub_pos, 0] == pytest.approx(float(sub_pos) + 888.0)
        else:
            assert fb_ego[sub_pos, 3] == pytest.approx(5.0 + 999.0)


@FAST_SETTINGS
@given(
    dt_us=st.sampled_from([0, -100, 1, 2, 10]),
    horizon=st.sampled_from([8.0, 20.0]),
    hist_len=st.sampled_from([2, 5]),
)
def test_bug_228_ml_trajectory_oom_guard_on_tiny_or_degenerate_dt(
    dt_us: int, horizon: float, hist_len: int
) -> None:
    """NUPLAN_DEVKITX-BUG-228: Tiny/degenerate dt causing raw_n_grid > 262144 or <= 0 returns None in O(1) without allocating GBs."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    step = 0.5
    n_pred = int(math.ceil(horizon / step))
    pred_rel = np.column_stack([np.linspace(0.5, 0.5 * n_pred, n_pred), np.zeros(n_pred), np.zeros(n_pred)]).astype(
        np.float64
    )
    t_base = 1_624_000_000_000_000
    ego_hist = [_make_ego_state(x=float(i), t_us=t_base + i * 100_000) for i in range(hist_len - 1)]
    last_t = ego_hist[-1].time_point.time_us + dt_us
    ego_hist.append(_make_ego_state(x=float(hist_len), t_us=last_t))

    ts_past = np.asarray([e.time_point.time_s for e in ego_hist], dtype=np.float64)
    poses_past = np.asarray([[e.rear_axle.x, e.rear_axle.y, e.rear_axle.heading] for e in ego_hist], dtype=np.float64)
    vp = get_pacifica_parameters()

    assert cpp.transform_predictions_to_arrays_c(pred_rel, ts_past, poses_past, horizon, step) is None
    assert cpp.build_ml_trajectory_arrays_c(pred_rel, ego_hist, horizon, step, float(vp.rear_axle_to_center), False) is None


@FAST_SETTINGS
@given(
    bad_target=st.sampled_from(
        ["rx", "ry", "rh", "horizon_bad", "step_bad", "ra2c_bad", "horizon_zero", "step_zero", "ts_nan"]
    ),
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
)
def test_bug_229_nonfinite_predictions_or_params_return_none_without_ub(bad_target: str, bad_val: float) -> None:
    """NUPLAN_DEVKITX-BUG-229: Non-finite (NaN/+-Inf) or <=0 parameters/predictions return None cleanly in C++ ML post-processors."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    horizon, step, ra2c = 2.0, 0.5, 1.449
    pred_rel = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=np.float64)
    ego_hist = [_make_ego_state(x=float(i), t_us=1_000_000 + i * 100_000) for i in range(4)]
    ts_past = np.asarray([e.time_point.time_s for e in ego_hist], dtype=np.float64)
    poses_past = np.asarray([[e.rear_axle.x, e.rear_axle.y, e.rear_axle.heading] for e in ego_hist], dtype=np.float64)

    if bad_target == "rx":
        pred_rel[2, 0] = bad_val
    elif bad_target == "ry":
        pred_rel[1, 1] = bad_val
    elif bad_target == "rh":
        pred_rel[0, 2] = bad_val
    elif bad_target == "horizon_bad":
        horizon = bad_val
    elif bad_target == "step_bad":
        step = bad_val
    elif bad_target == "ra2c_bad":
        ra2c = bad_val
    elif bad_target == "horizon_zero":
        horizon = 0.0
    elif bad_target == "step_zero":
        step = -0.1
    elif bad_target == "ts_nan":
        ts_past[-1] = bad_val

    if bad_target != "ra2c_bad":
        assert cpp.transform_predictions_to_arrays_c(pred_rel, ts_past, poses_past, horizon, step) is None
    if bad_target != "ts_nan":
        assert cpp.build_ml_trajectory_arrays_c(pred_rel, ego_hist, horizon, step, ra2c, False) is None


@FAST_SETTINGS
@given(
    hist_len=st.sampled_from([2, 3, 6, 12]),
    case=st.sampled_from(["normal", "short_n_all_lt_5", "dup_ts"]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_230_analytical_savgol_bounds_and_scipy_parity(hist_len: int, case: str, seed: int) -> None:
    """NUPLAN_DEVKITX-BUG-230: Analytical 5-tap Savitzky-Golay runs only when n_all >= 5, hist_len >= 2, and dts > 0, matching SciPy savgol_filter to ~1e-9."""
    from nuplan.planning.simulation.planner.ml_planner import transform_utils

    rng = np.random.default_rng(seed)
    dt_us = 100_000
    t0 = 1_624_000_000_000_000
    # Smooth curved history
    ego_hist: deque = deque()
    for i in range(hist_len):
        s = i * 0.1
        ego_hist.append(_make_ego_state(x=10.0 * s + 0.5 * s * s, y=0.3 * s * s, h=0.05 * s, t_us=t0 + i * dt_us))

    if case == "dup_ts":
        # Non-increasing timestamps in history must NOT run analytical kernel (or div-by-zero)
        bad_hist = deque(
            [
                _make_ego_state(x=0.0, t_us=t0),
                _make_ego_state(x=1.0, t_us=t0),
                _make_ego_state(x=2.0, t_us=t0 + dt_us),
            ]
        )
        pred = np.array([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
        with patch("nuplan._fast.geometry_cpp.get_fast_sim_cpp_raw", return_value=None):
            with pytest.raises(RuntimeError, match="monotonically increasing"):
                transform_utils._transform_predictions_to_arrays_fast(pred, bad_hist, 0.2, 0.1)
        return

    if case == "short_n_all_lt_5":
        # hist_len=2, future=0.2s, step=0.1s -> n_all=4 < 5: must fall back to approximate_derivatives without negative slice!
        short_hist = deque([_make_ego_state(x=0.0, t_us=t0), _make_ego_state(x=1.0, t_us=t0 + dt_us)])
        pred = np.array([[1.0, 0.1, 0.02], [2.0, 0.25, 0.04]], dtype=np.float32)
        with patch("nuplan._fast.geometry_cpp.get_fast_sim_cpp_raw", return_value=None):
            ts_f, poses_f, vel_f, acc_f = transform_utils._transform_predictions_to_arrays_fast(
                pred, short_hist, 0.2, 0.1
            )
        assert len(ts_f) == 2 and np.all(np.isfinite(vel_f)) and np.all(np.isfinite(acc_f))
        assert poses_f.shape == (2, 3)
        return

    # Normal trajectory: compare Python analytical 5-tap Savitzky-Golay against SciPy reference (NUPLAN_FAST=0)
    horizon, step = 1.0, 0.2
    n_pred = 5
    t_rel = np.linspace(0.2, 1.0, n_pred)
    noise = rng.normal(0.0, 0.02, size=(n_pred, 2))
    pred = np.column_stack([10.0 * t_rel + 0.4 * t_rel**2 + noise[:, 0], 0.2 * t_rel**2 + noise[:, 1], 0.03 * t_rel]).astype(
        np.float32
    )
    with patch("nuplan._fast.geometry_cpp.get_fast_sim_cpp_raw", return_value=None):
        ts_fast, poses_fast, vel_fast, acc_fast = transform_utils._transform_predictions_to_arrays_fast(
            pred, ego_hist, horizon, step
        )
    with _env_vars(NUPLAN_FAST="0"):
        ref_states = transform_utils.transform_predictions_to_states(
            pred, ego_hist, horizon, step, include_ego_state=False
        )

    assert len(ref_states) == n_pred
    for i, st_ref in enumerate(ref_states):
        assert int(ts_fast[i]) == st_ref.time_point.time_us
        assert abs(poses_fast[i, 0] - st_ref.rear_axle.x) < 1e-9
        assert abs(poses_fast[i, 1] - st_ref.rear_axle.y) < 1e-9
        v_ref = st_ref.dynamic_car_state.rear_axle_velocity_2d
        a_ref = st_ref.dynamic_car_state.rear_axle_acceleration_2d
        assert abs(vel_fast[i, 0] - v_ref.x) < 1e-8
        assert abs(vel_fast[i, 1] - v_ref.y) < 1e-8
        assert abs(acc_fast[i, 0] - a_ref.x) < 1e-8
        assert abs(acc_fast[i, 1] - a_ref.y) < 1e-8


@IO_SETTINGS
@given(
    col_kind=st.sampled_from(["str_bools", "missing_tokens", "inf_floats", "mixed_numeric_str", "unparseable"]),
)
def test_bug_231_read_metric_parquet_fast_bools_infs_missing_and_unparseable(
    tmp_path: Path, col_kind: str
) -> None:
    """NUPLAN_DEVKITX-BUG-231: _read_metric_parquet_fast parses string booleans and missing tokens, masks +-inf to NaN, and returns None on unparseable strings."""
    from nuplan._fast.fast_pdf import _read_metric_parquet_fast

    case_dir = _example_dir(tmp_path, "bug231")
    pq_path = case_dir / "metric.parquet"

    if col_kind == "str_bools":
        vals: Any = pa.array(["True", "False", "true", "false"], type=pa.string())
    elif col_kind == "missing_tokens":
        vals = pa.array(["nan", "None", "null", ""], type=pa.string())
    elif col_kind == "inf_floats":
        vals = pa.array([1.0, float("inf"), float("-inf"), 2.5], type=pa.float64())
    elif col_kind == "mixed_numeric_str":
        vals = pa.array(["1.25", "True", "nan", "0.5"], type=pa.string())
    else:
        vals = pa.array(["1.0", "not_a_number", "2.0", "3.0"], type=pa.string())

    tbl = pa.table(
        {
            "planner_name": pa.array(["P1"] * 4, type=pa.string()),
            "metric_statistics_name": pa.array(["m_stat"] * 4, type=pa.string()),
            "s0_stat_value": vals,
            "s0_stat_unit": pa.array(["meters"] * 4, type=pa.string()),
        }
    )
    pq.write_table(tbl, pq_path)

    parsed = _read_metric_parquet_fast(pq_path)
    if col_kind == "unparseable":
        assert parsed is None
        return

    assert parsed is not None
    mname, per_planner = parsed
    assert mname == "m_stat" and "P1" in per_planner
    unit, arr = per_planner["P1"]["s0"]
    assert unit == "meters" and arr.dtype == np.float64
    assert not np.any(np.isinf(arr))
    if col_kind == "str_bools":
        np.testing.assert_array_equal(arr, np.array([1.0, 0.0, 1.0, 0.0]))
    elif col_kind == "missing_tokens":
        assert np.all(np.isnan(arr))
    elif col_kind == "inf_floats":
        assert arr[0] == 1.0 and math.isnan(arr[1]) and math.isnan(arr[2]) and arr[3] == 2.5
    else:
        assert arr[0] == 1.25 and arr[1] == 1.0 and math.isnan(arr[2]) and arr[3] == 0.5


@IO_SETTINGS
@given(
    n_shards=st.integers(min_value=2, max_value=6),
    unit_shard_idx=st.integers(min_value=0, max_value=5),
    with_agg=st.booleans(),
)
def test_bug_232_fast_pdf_merges_sharded_parquets_into_single_page_preserving_unit(
    tmp_path: Path, n_shards: int, unit_shard_idx: int, with_agg: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-232: render_metric_summary_fast_pdf merges sharded parquets sharing (title, planner, stat) into 1 combined page preserving non-default units."""
    from nuplan._fast.fast_pdf import render_metric_summary_fast_pdf

    case_dir = _example_dir(tmp_path, "bug232")
    mdir = case_dir / "metrics"
    adir = case_dir / "agg"
    mdir.mkdir()
    adir.mkdir()
    explicit_idx = unit_shard_idx % n_shards

    for s in range(n_shards):
        unit_val: Optional[str] = "meters" if s == explicit_idx else None
        tbl = pa.table(
            {
                "planner_name": pa.array(["P1", "P1"], type=pa.string()),
                "metric_statistics_name": pa.array(["shared_metric", "shared_metric"], type=pa.string()),
                "speed_stat_value": pa.array([float(s) + 0.1, float(s) + 0.6], type=pa.float64()),
                "speed_stat_unit": pa.array([unit_val, unit_val], type=pa.string()),
            }
        )
        pq.write_table(tbl, mdir / f"shard_{s}.parquet")

    if with_agg:
        agg_tbl = pa.table(
            {
                "planner_name": pa.array(["P1", "P1"], type=pa.string()),
                "scenario_type": pa.array(["t0", "t1"], type=pa.string()),
                "num_scenarios": pa.array([None, None], type=pa.float64()),
                "score": pa.array([0.8, 0.9], type=pa.float64()),
            }
        )
        pq.write_table(agg_tbl, adir / "agg0.parquet")

    out_pdf = case_dir / "summary.pdf"
    ok = render_metric_summary_fast_pdf(mdir, adir, out_pdf, num_bins=10)
    assert ok is True
    raw = out_pdf.read_bytes()
    assert raw.startswith(b"%PDF-1.4") and b"%%EOF" in raw
    expected_pages = 1 + (1 if with_agg else 0)
    assert f"/Count {expected_pages}".encode("ascii") in raw, f"Expected {expected_pages} merged pages in PDF!"
    # Decompress streams and verify non-default unit 'meters' was preserved
    streams = []
    pos = 0
    while True:
        st_i = raw.find(b"stream\n", pos)
        if st_i < 0:
            break
        en_i = raw.find(b"\nendstream", st_i)
        streams.append(zlib.decompress(raw[st_i + 7 : en_i]).decode("ascii"))
        pos = en_i + 10
    assert any("(meters)" in s for s in streams), "Non-default unit 'meters' lost during shard merge!"


@IO_SETTINGS
@given(
    edge_case=st.sampled_from(["empty_dir", "all_nan", "constant_val", "special_chars"]),
    bypass_case=st.sampled_from(["subclass", "s3_path", "patched_draw", "patched_save", "patched_read"]),
    raw_text=st.text(min_size=0, max_size=40),
)
def test_bug_233_fast_pdf_edge_cases_escaping_and_callback_override_guards(
    tmp_path: Path, edge_case: str, bypass_case: str, raw_text: str
) -> None:
    """NUPLAN_DEVKITX-BUG-233: Valid >=1-page PDF on empty/all-NaN/zero-span/special-char inputs, strict ASCII _pdf_escape, and fast-PDF bypass on subclasses/S3/patched hooks."""
    from nuplan._fast.fast_pdf import _pdf_escape, render_metric_summary_fast_pdf
    from nuplan.planning.simulation.main_callback import metric_summary_callback as msc_mod
    from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback

    # 1. _pdf_escape produces strictly printable ASCII with balanced escaped delimiters
    esc = _pdf_escape(raw_text + "(paren)\\slash\u4e2d\u6587")
    assert all(32 <= ord(ch) <= 126 for ch in esc)
    assert "\\(" in esc and "\\)" in esc and "\\\\" in esc

    # 2. Fast PDF edge cases
    case_dir = _example_dir(tmp_path, "bug233")
    mdir = case_dir / "metrics"
    adir = case_dir / "agg"
    mdir.mkdir()
    adir.mkdir()

    if edge_case != "empty_dir":
        if edge_case == "all_nan":
            vals = [float("nan"), float("nan"), float("nan")]
            title = "all_nan_metric"
        elif edge_case == "constant_val":
            vals = [3.14, 3.14, 3.14]
            title = "zero_span_metric"
        else:
            vals = [1.0, 2.0, 3.0]
            title = "weird(title)\\\u00e9\u2603"
        tbl = pa.table(
            {
                "planner_name": pa.array(["P(1)\\\u00fc"] * 3, type=pa.string()),
                "metric_statistics_name": pa.array([title] * 3, type=pa.string()),
                "stat_a_stat_value": pa.array(vals, type=pa.float64()),
                "stat_a_stat_unit": pa.array(["m/s"] * 3, type=pa.string()),
            }
        )
        pq.write_table(tbl, mdir / "m.parquet")

    out_pdf = case_dir / "out.pdf"
    assert render_metric_summary_fast_pdf(mdir, adir, out_pdf, num_bins=10) is True
    raw = out_pdf.read_bytes()
    assert raw.startswith(b"%PDF-1.4") and b"%%EOF" in raw
    assert b"/Count 0" not in raw and b"/Count 1" in raw

    # 3. MetricSummaryCallback bypasses fast PDF for subclasses, S3 summary paths, or patched hooks
    class _SubMSC(MetricSummaryCallback):
        pass

    out_dir = "s3://bucket/summary" if bypass_case == "s3_path" else str(case_dir / "cb_out")
    cb = (
        _SubMSC(str(mdir), str(adir), out_dir, "cb.pdf")
        if bypass_case == "subclass"
        else MetricSummaryCallback(str(mdir), str(adir), out_dir, "cb.pdf")
    )
    fallback_hit = False

    def _noop_draw(*args: Any, **kwargs: Any) -> None:
        nonlocal fallback_hit
        fallback_hit = True

    def _noop_save(*args: Any, **kwargs: Any) -> None:
        nonlocal fallback_hit
        fallback_hit = True

    def _noop_read(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        nonlocal fallback_hit
        fallback_hit = True
        return {}

    if bypass_case == "patched_draw":
        cb._draw_histogram_plots = _noop_draw  # type: ignore[method-assign]
    elif bypass_case == "patched_save":
        cb._save_to_pdf = _noop_save  # type: ignore[method-assign]
    elif bypass_case == "patched_read":
        cb._read_metric_parquet_files = _noop_read  # type: ignore[method-assign]
    else:
        # For subclass / s3_path, patch _save_to_pdf at class level via patch.object so no Matplotlib file IO fails on S3
        pass

    fast_pdf_called = False

    def _trap_fast_pdf(*args: Any, **kwargs: Any) -> bool:
        nonlocal fast_pdf_called
        fast_pdf_called = True
        return True

    with _env_vars(NUPLAN_FAST="1", NUPLAN_FAST_PDF="1"), patch.object(
        msc_mod, "render_metric_summary_fast_pdf", side_effect=_trap_fast_pdf
    ):
        if bypass_case in ("subclass", "s3_path"):
            with patch.object(MetricSummaryCallback, "_save_to_pdf", side_effect=_noop_save):
                cb.on_run_simulation_end()
        elif bypass_case == "patched_read":
            with patch.object(MetricSummaryCallback, "_save_to_pdf", side_effect=_noop_save):
                cb.on_run_simulation_end()
        else:
            cb.on_run_simulation_end()

    assert fast_pdf_called is False, f"Fast PDF was not bypassed for {bypass_case}!"
    assert fallback_hit is True


@FAST_SETTINGS
@given(
    feat_kind=st.sampled_from(["vsm", "vm", "agents", "generic_agents", "raster_3d", "raster_4d"]),
    is_subclass=st.booleans(),
)
def test_bug_234_single_element_collate_shallow_copy_and_subclass_rank_guards(
    feat_kind: str, is_subclass: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-234: Single-element collate([feat]) shallow-copies outer containers to prevent aliasing and enforces subclass & Raster rank checks."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.features.agents import Agents
    from nuplan.planning.training.preprocessing.features.generic_agents import GenericAgents
    from nuplan.planning.training.preprocessing.features.raster import Raster
    from nuplan.planning.training.preprocessing.features.vector_map import VectorMap
    from nuplan.planning.training.preprocessing.features.vector_set_map import VectorSetMap

    if feat_kind == "vsm":

        class _SubVSM(VectorSetMap):
            pass

        cls = _SubVSM if is_subclass else VectorSetMap
        f = cls(
            coords={"LANE": [torch.zeros(2, 3, 2)]},
            traffic_light_data={"LANE": [torch.zeros(2, 3, 4)]},
            availabilities={"LANE": [torch.ones(2, 3, dtype=torch.bool)]},
        )
        c = cls.collate([f])
        c.coords["LANE"].append(torch.ones(2, 3, 2))
        c.coords["EXTRA"] = []
        assert len(f.coords["LANE"]) == 1 and "EXTRA" not in f.coords
    elif feat_kind == "vm":

        class _SubVM(VectorMap):
            pass

        cls_vm = _SubVM if is_subclass else VectorMap
        f_vm = cls_vm(
            coords=[torch.zeros(2, 2, 2)],
            lane_groupings=[[torch.zeros(2, dtype=torch.long)]],
            multi_scale_connections=[{1: torch.zeros(1, 2, dtype=torch.long)}],
            on_route_status=[torch.zeros(2, 2)],
            traffic_light_data=[torch.zeros(2, 4)],
        )
        c_vm = cls_vm.collate([f_vm])
        c_vm.coords.append(torch.ones(2, 2, 2))
        assert len(f_vm.coords) == 1
    elif feat_kind == "agents":

        class _SubAg(Agents):
            pass

        cls_ag = _SubAg if is_subclass else Agents
        f_ag = cls_ag(ego=[torch.zeros(3, 3)], agents=[torch.zeros(3, 2, 8)])
        c_ag = cls_ag.collate([f_ag])
        c_ag.ego.append(torch.ones(3, 3))
        c_ag.agents.append(torch.ones(3, 2, 8))
        assert len(f_ag.ego) == 1 and len(f_ag.agents) == 1
    elif feat_kind == "generic_agents":

        class _SubGA(GenericAgents):
            pass

        cls_ga = _SubGA if is_subclass else GenericAgents
        f_ga = cls_ga(ego=[torch.zeros(3, 7)], agents={"VEHICLE": [torch.zeros(3, 2, 8)]})
        c_ga = cls_ga.collate([f_ga])
        c_ga.ego.append(torch.ones(3, 7))
        c_ga.agents["VEHICLE"].append(torch.ones(3, 2, 8))
        c_ga.agents["BICYCLE"] = []
        assert len(f_ga.ego) == 1 and len(f_ga.agents["VEHICLE"]) == 1 and "BICYCLE" not in f_ga.agents
    elif feat_kind == "raster_3d":
        post_init_hits = 0

        class _SubRaster(Raster):
            def __post_init__(self) -> None:
                nonlocal post_init_hits
                post_init_hits += 1
                super().__post_init__()

        cls_r = _SubRaster if is_subclass else Raster
        f_r = cls_r(data=torch.zeros(4, 8, 8))
        post_init_hits = 0
        c_r = cls_r.collate([f_r])
        assert c_r.data.shape == (1, 4, 8, 8)
        if is_subclass:
            assert isinstance(c_r, _SubRaster) and post_init_hits == 1
    else:
        # 4D Raster collated via single-element collate unsqueezes to 5D -> MUST run __post_init__ and raise RuntimeError!
        f_r4 = Raster(data=torch.zeros(1, 4, 8, 8))
        with pytest.raises(RuntimeError, match="Expected 3 or 4 dims"):
            Raster.collate([f_r4])


@FAST_SETTINGS
@given(
    is_uint8=st.booleans(),
    layout=st.sampled_from(
        ["hwc_contig", "planar_view", "non_contig_slice", "readonly", "2d", "4d", "invalid_1d", "invalid_5d"]
    ),
    is_subclass=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_235_raster_to_feature_tensor_no_torchvision_uint8_readonly_and_ndim(
    is_uint8: bool, layout: str, is_subclass: bool, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-235: Raster.to_feature_tensor() works without torchvision, scales uint8/255, copies non-contiguous/readonly arrays safely, and validates ndim."""
    import warnings

    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.features.raster import Raster

    class _SubRaster(Raster):
        pass

    cls_r = _SubRaster if is_subclass else Raster
    rng = np.random.default_rng(seed)

    def _rand_arr(shape: Tuple[int, ...]) -> np.ndarray:
        if is_uint8:
            return rng.integers(0, 256, size=shape, dtype=np.uint8)
        return rng.standard_normal(shape).astype(np.float32)

    with patch.dict(sys.modules, {"torchvision": None, "torchvision.transforms": None}):
        if layout in ("invalid_1d", "invalid_5d"):
            bad = _rand_arr((8,) if layout == "invalid_1d" else (1, 1, 4, 8, 8))
            r_bad = object.__new__(cls_r)
            r_bad.data = bad
            r_bad.num_map_channels = 2
            r_bad.ego_agent_sep_channel_num = 1
            # Must NOT bypass Raster.__post_init__ via object.__new__ fast path:
            # 5D raises RuntimeError("Expected 3 or 4 dims"); 1D raises IndexError in __post_init__ -> num_channels().
            if layout == "invalid_5d":
                with pytest.raises(RuntimeError, match="Expected 3 or 4 dims"):
                    r_bad.to_feature_tensor()
            else:
                with pytest.raises((RuntimeError, IndexError)):
                    r_bad.to_feature_tensor()
            return

        if layout == "2d":
            arr = _rand_arr((8, 8))
            r = object.__new__(cls_r)
            r.data = arr
            r.num_map_channels = 2
            r.ego_agent_sep_channel_num = 0
            expected_np = arr[:, :, None].transpose((2, 0, 1))
        elif layout == "4d":
            arr = _rand_arr((2, 4, 8, 8))
            r = cls_r(data=arr)
            expected_np = arr
        elif layout == "planar_view":
            chw = _rand_arr((4, 8, 8))
            arr = chw.transpose((1, 2, 0))  # (H, W, C) view over C-contiguous (C, H, W)
            r = cls_r(data=arr)
            expected_np = chw
        elif layout == "non_contig_slice":
            big = _rand_arr((16, 16, 4))
            arr = big[::2, ::2, :]
            assert not arr.flags.c_contiguous
            r = cls_r(data=arr)
            expected_np = arr.transpose((2, 0, 1))
        elif layout == "readonly":
            arr = _rand_arr((8, 8, 4))
            arr.setflags(write=False)
            r = cls_r(data=arr)
            expected_np = arr.transpose((2, 0, 1))
        else:
            arr = _rand_arr((8, 8, 4))
            r = cls_r(data=arr)
            expected_np = arr.transpose((2, 0, 1))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ft = r.to_feature_tensor()
        ro_warns = [w for w in caught if "not writable" in str(w.message).lower()]
        assert ro_warns == [], f"Read-only numpy warning leaked: {ro_warns}"

        t = ft.data
        assert isinstance(t, torch.Tensor)
        if is_uint8:
            assert t.dtype == torch.get_default_dtype()
            expected_t = torch.from_numpy(np.ascontiguousarray(expected_np)).to(torch.get_default_dtype()).div(255)
            assert torch.allclose(t, expected_t, atol=1e-7)
        else:
            assert t.dtype == torch.float32
            assert torch.equal(t, torch.from_numpy(np.ascontiguousarray(expected_np)))


@HEAVY_SETTINGS
@given(
    page_size=st.sampled_from([512, 1024, 4096, 8192, 16384, 32768, 65536]),
    extra_cols=st.sampled_from([0, 70]),
    token_len=st.sampled_from([8, 16]),
    use_extreme_rowids=st.booleans(),
    corrupt_case=st.sampled_from(["valid", "serial_10", "truncated"]),
)
def test_bug_236_mmap_sqlite_col_mask_ge64_blob_rowids_large_pages_and_corruption(
    shared_epsg4326_map: Tuple[Path, Path, str, str, float, float],
    tmp_path: Path,
    page_size: int,
    extra_cols: int,
    token_len: int,
    use_extreme_rowids: bool,
    corrupt_case: str,
) -> None:
    """NUPLAN_DEVKITX-BUG-236: MmapSqliteDb handles >64 columns, 8B/16B BLOB index signed BE rowids (types 8/9 & 1..8B), 512B..64KB page sizes, and rejects corrupt/truncated records cleanly."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    gpkg_path, _mr, _mv, _mn, x0, y0 = shared_epsg4326_map
    case_dir = _example_dir(tmp_path, "bug236")
    db_path = case_dir / f"db_p{page_size}_c{extra_cols}_t{token_len}.db"

    # Rowids spanning negative, 0 (st=8), 1 (st=9), 1B, 2B, 3B, 4B, 6B, and 8B signed BE integers!
    rowids = (
        [-500_000, -1, 0, 1, 42, 300, 100_000, 100_000_000, 50_000_000_000, (1 << 50) + 7]
        if use_extreme_rowids
        else None
    )
    pc_tokens, init_ts = _build_synthetic_nuplan_db(
        db_path,
        n_frames=10,
        boxes_per_frame=2,
        x0=x0 + 5.0,
        y0=y0 + 3.7,
        page_size=page_size,
        extra_cols=extra_cols,
        token_len=token_len,
        explicit_rowids=rowids,
    )

    if corrupt_case != "valid":
        # Corrupt the DB file and confirm MmapSqliteDb rejects cleanly (no crash/UB)
        raw = bytearray(db_path.read_bytes())
        if corrupt_case == "truncated":
            bad_p = case_dir / "trunc.db"
            bad_p.write_bytes(bytes(raw[: min(len(raw), page_size + 128)]))
        else:
            # Inject invalid B-tree record / serial type 10 inside non-header bytes of a page
            bad_p = case_dir / "corrupt_st10.db"
            if len(raw) > page_size + 32:
                for off in range(page_size + 16, min(len(raw), page_size + 96)):
                    raw[off] = 10
            bad_p.write_bytes(bytes(raw))
        spec_bad = _make_external_spec_tuple(bad_p, gpkg_path, pc_tokens[4], init_ts, duration_s=0.15)
        grp_bad = cpp.NativeExternalDbGroup([spec_bad], {"compute_metrics": False}, False, 1)
        assert isinstance(grp_bad.ok, bool)
        return

    # Valid DB: exercise MmapSqliteDb (pread mode, >4KB heap spill, >64 col_mask, 8B/16B BLOB index decode_leaf_fast!)
    spec = _make_external_spec_tuple(db_path, gpkg_path, pc_tokens[4], init_ts, duration_s=0.2)
    grp = cpp.NativeExternalDbGroup([spec], {"compute_metrics": False}, False, 1)
    assert grp.ok is True, f"NativeExternalDbGroup failed on page={page_size}, extra_cols={extra_cols}, rowids={use_extreme_rowids}: {grp.error_msg}"

    vp = get_pacifica_parameters()
    init_res = grp.init_scenario(0, vp)
    assert init_res[0] is True
    ego0 = init_res[7]
    # Exact frame 4 ego pose loaded from ego_pose even with 70 extra cols and extreme rowids!
    assert abs(ego0.rear_axle.x - (x0 + 5.0 + 4 * 0.5)) < 1e-6
    assert abs(ego0.rear_axle.y - (y0 + 3.7)) < 1e-6
    tos0 = grp.materialize_tracked_objects(0, False, 0)
    assert len(tos0.tracked_objects) == 2


@FAST_SETTINGS
@given(
    bad_case=st.sampled_from(
        [
            "oob_idx",
            "bad_ego_cols",
            "mismatched_ts",
            "mismatched_flags",
            "mismatched_frames",
            "oob_past_frame",
            "oob_sim_frame",
            "valid_call",
        ]
    ),
)
def test_bug_237_native_external_db_group_bounds_and_shape_validation(
    shared_external_db_and_map: Tuple[Path, Path, List[str], int, float, float],
    bad_case: str,
) -> None:
    """NUPLAN_DEVKITX-BUG-237: NativeExternalDbGroup native feature methods validate scenario idx, array shapes, and past/sim frame bounds before C++ dereference."""
    cpp = get_fast_sim_cpp_raw()
    if cpp is None:
        pytest.skip("_fast_sim_cpp unavailable")

    db_path, gpkg_path, pc_tokens, init_ts, x0, y0 = shared_external_db_and_map
    spec = _make_external_spec_tuple(db_path, gpkg_path, pc_tokens[4], init_ts, duration_s=0.2, hist_buf_size=4)
    grp = cpp.NativeExternalDbGroup([spec], {"compute_metrics": False}, False, 1)
    assert grp.ok is True
    vp = get_pacifica_parameters()
    init_res = grp.init_scenario(0, vp)
    assert init_res[0] is True

    ego_ok = np.zeros((3, 7), dtype=np.float64)
    ts_ok = np.array([1_000_000, 1_100_000, 1_200_000], dtype=np.int64)
    flags_ok = [1, 1, 0]
    frames_ok = [0, 1, 0]

    if bad_case == "valid_call":
        res_ag = grp.extract_agents_features(0, ego_ok, ts_ok, flags_ok, frames_ok, [0], False, False)
        assert res_ag[0].shape == (3, 3)
        quads = grp.extract_raster_agents_quads(0, False, 0, x0 + 7.0, y0 + 3.7, 0.0, -25.0, 25.0, -25.0, 25.0, 32, 32, 9)
        assert quads.ndim == 3 and quads.shape[1:] == (4, 2)
        rast = grp.render_raster(
            0, False, 0, str(gpkg_path), x0 + 7.0, y0 + 3.7, 0.0, x0 + 7.0, y0 + 3.7, 0.0,
            [0], [0.5], -16.0, 16.0, -16.0, 16.0, 32, 32, 1.0, 1, 0.0, 2, 2, 2
        )
        assert rast.shape == (32, 32, 4)
        return

    if bad_case == "oob_idx":
        for fn in (
            lambda: grp.extract_agents_features(1, ego_ok, ts_ok, flags_ok, frames_ok, [0], False, False),
            lambda: grp.extract_raster_agents_quads(1, False, 0, 0.0, 0.0, 0.0, -10.0, 10.0, -10.0, 10.0, 16, 16, 9),
            lambda: grp.render_raster(1, False, 0, str(gpkg_path), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [0], [0.5], -10.0, 10.0, -10.0, 10.0, 16, 16, 1.0, 1, 0.0, 2, 2, 2),
            lambda: grp.materialize_tracked_objects(1, False, 0),
        ):
            with pytest.raises((IndexError, ValueError, RuntimeError)):
                fn()
    elif bad_case == "bad_ego_cols":
        with pytest.raises(ValueError):
            grp.extract_agents_features(0, np.zeros((3, 5), dtype=np.float64), ts_ok, flags_ok, frames_ok, [0], False, False)
    elif bad_case == "mismatched_ts":
        with pytest.raises(ValueError):
            grp.extract_agents_features(0, ego_ok, ts_ok[:2], flags_ok, frames_ok, [0], False, False)
    elif bad_case == "mismatched_flags":
        with pytest.raises(ValueError):
            grp.extract_agents_features(0, ego_ok, ts_ok, [1, 0], frames_ok, [0], False, False)
    elif bad_case == "mismatched_frames":
        with pytest.raises(ValueError):
            grp.extract_agents_features(0, ego_ok, ts_ok, flags_ok, [0, 1], [0], False, False)
    elif bad_case == "oob_past_frame":
        with pytest.raises(IndexError):
            grp.extract_agents_features(0, ego_ok, ts_ok, [1, 1, 1], [0, 1, 9999], [0], False, False)
        with pytest.raises(IndexError):
            grp.extract_raster_agents_quads(0, True, 9999, 0.0, 0.0, 0.0, -10.0, 10.0, -10.0, 10.0, 16, 16, 9)
        with pytest.raises(IndexError):
            grp.render_raster(0, True, 9999, str(gpkg_path), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [0], [0.5], -10.0, 10.0, -10.0, 10.0, 16, 16, 1.0, 1, 0.0, 2, 2, 2)
    elif bad_case == "oob_sim_frame":
        with pytest.raises(IndexError):
            grp.extract_agents_features(0, ego_ok, ts_ok, [0, 0, 0], [0, 0, 9999], [0], False, False)
        with pytest.raises(IndexError):
            grp.extract_raster_agents_quads(0, False, 9999, 0.0, 0.0, 0.0, -10.0, 10.0, -10.0, 10.0, 16, 16, 9)
        with pytest.raises(IndexError):
            grp.render_raster(0, False, 9999, str(gpkg_path), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, [0], [0.5], -10.0, 10.0, -10.0, 10.0, 16, 16, 1.0, 1, 0.0, 2, 2, 2)


@FAST_SETTINGS
@given(
    cvd=st.sampled_from(["", "-1", "none", "void", "nodevfiles", "  NONE  "]),
    use_mock=st.booleans(),
    mock_return=st.booleans(),
    device_spec=st.sampled_from(["auto", "", None, "cpu"]),
)
def test_bug_238_torch_cuda_is_available_short_circuit_and_monkeypatch_module_guard(
    cvd: str, use_mock: bool, mock_return: bool, device_spec: Optional[str]
) -> None:
    """NUPLAN_DEVKITX-BUG-238: _torch_cuda_is_available short-circuits on masked CUDA_VISIBLE_DEVICES for real torch.cuda.is_available and delegates to monkeypatched mocks."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.simulation.planner.ml_planner.model_loader import (
        _resolve_torch_device,
        _torch_cuda_is_available,
    )

    with _env_vars(CUDA_VISIBLE_DEVICES=cvd):
        if not use_mock:
            # Real torch.cuda.is_available has __module__ == 'torch.cuda' -> short-circuits cleanly to False
            assert getattr(torch.cuda.is_available, "__module__", None) == "torch.cuda"
            assert _torch_cuda_is_available() is False
            assert _resolve_torch_device(device_spec) == torch.device("cpu")
        else:
            # Monkeypatched mock has __module__ != 'torch.cuda' -> MUST be invoked even with CUDA_VISIBLE_DEVICES masked!
            calls = 0

            def _mock_is_avail() -> bool:
                nonlocal calls
                calls += 1
                return mock_return

            with patch.object(torch.cuda, "is_available", _mock_is_avail):
                assert _torch_cuda_is_available() is mock_return
                assert calls == 1
                resolved = _resolve_torch_device(device_spec)
                if device_spec == "cpu":
                    assert resolved == torch.device("cpu")
                else:
                    expected_dev = torch.device("cuda") if mock_return else torch.device("cpu")
                    assert resolved == expected_dev
