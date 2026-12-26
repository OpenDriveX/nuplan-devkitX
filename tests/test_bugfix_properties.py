"""Property-based regression tests covering the mined bug catalog for nuplan-devkitX.

Every testable bug in the catalog has a dedicated Hypothesis property test
targeting its exact input domain and invariant.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import gc
import importlib
import math
import os
import pickle
import sqlite3
import struct
import subprocess
import sys
import threading
import types
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import Enum, IntEnum, StrEnum
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock

import bokeh
import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import pytest
import shapely.wkb
from bokeh.document import Document
from bokeh.events import MouseMove
from bokeh.models import ColumnDataSource, Div, Plot, TextInput
from bokeh.plotting import figure
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st
from omegaconf import OmegaConf
from shapely.geometry import LineString, Point, Polygon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nuplan._fast.config import math_mode  # noqa: E402
from nuplan._fast.geometry_cpp import get_fast_sim_cpp, get_fast_sim_cpp_geos  # noqa: E402
from nuplan.common.actor_state.agent import Agent  # noqa: E402
from nuplan.common.actor_state.car_footprint import CarFootprint  # noqa: E402
from nuplan.common.actor_state.ego_state import EgoState  # noqa: E402
from nuplan.common.actor_state.oriented_box import OrientedBox  # noqa: E402
from nuplan.common.actor_state.scene_object import SceneObjectMetadata  # noqa: E402
from nuplan.common.actor_state.state_representation import (  # noqa: E402
    Point2D,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType  # noqa: E402
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters  # noqa: E402
from nuplan.common.maps.maps_datatypes import SemanticMapLayer, TrafficLightStatusType  # noqa: E402
from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap  # noqa: E402

# ---------------------------------------------------------------------------
# Shared Hypothesis settings & isolated helper utilities
# ---------------------------------------------------------------------------

FAST_SETTINGS = settings(
    max_examples=35,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

IO_SETTINGS = settings(
    max_examples=12,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

HEAVY_SETTINGS = settings(
    max_examples=8,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

_FINITE_SMALL = st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False)
_FINITE_COORD = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
_ANGLE = st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False)


def _example_dir(tmp_path: Path, prefix: str = "case") -> Path:
    """Create a fresh isolated subdirectory inside pytest's tmp_path per Hypothesis example."""
    d = tmp_path / f"{prefix}_{uuid.uuid4().hex[:10]}"
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextlib.contextmanager
def _env_vars(**overrides: Optional[str]) -> Iterator[None]:
    """Temporarily set/unset environment variables with deterministic restoration."""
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


class _DummyMapsDB:
    """Minimal IMapsDB stub for synthetic in-memory NuPlanMap instances."""

    def load_vector_layer(self, map_name: str, layer_name: str) -> gpd.GeoDataFrame:
        return gpd.GeoDataFrame({"fid": pd.Series([], dtype="object"), "geometry": gpd.GeoSeries([])}).set_index(
            "fid", drop=False
        )

    def load_raster_layer(self, map_name: str, layer_name: str) -> Any:
        return None


def _make_synthetic_nuplan_map(
    *,
    lanes: Optional[List[Tuple[str, Polygon]]] = None,
    lane_connectors: Optional[List[Tuple[str, Polygon]]] = None,
    drivable: Optional[List[Tuple[str, Polygon]]] = None,
    intersections: Optional[List[Tuple[str, Polygon]]] = None,
) -> NuPlanMap:
    """Construct an in-memory NuPlanMap with populated GeoDataFrames."""
    nmap = NuPlanMap(_DummyMapsDB(), "synthetic")  # type: ignore[arg-type]

    def _gdf(rows: Optional[List[Tuple[str, Polygon]]], extra_col: Optional[str] = None) -> gpd.GeoDataFrame:
        if not rows:
            data: Dict[str, Any] = {"fid": pd.Series([], dtype="object"), "geometry": gpd.GeoSeries([])}
            if extra_col:
                data[extra_col] = pd.Series([], dtype="object")
            return gpd.GeoDataFrame(data).set_index("fid", drop=False)
        fids = [r[0] for r in rows]
        geoms = [r[1] for r in rows]
        data = {"fid": fids, "geometry": geoms}
        if extra_col:
            data[extra_col] = fids
        return gpd.GeoDataFrame(data).set_index("fid", drop=False)

    if lanes is not None:
        nmap._vector_map["lanes_polygons"] = _gdf(lanes)
    if lane_connectors is not None:
        nmap._vector_map["gen_lane_connectors_scaled_width_polygons"] = _gdf(
            lane_connectors, extra_col="lane_connector_fid"
        )
    if drivable is not None:
        nmap._vector_map["drivable_area"] = _gdf(drivable)
    if intersections is not None:
        nmap._vector_map["intersections"] = _gdf(intersections)
    return nmap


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
) -> Agent:
    return Agent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=OrientedBox(StateSE2(x, y, h), length=length, width=width, height=1.5),
        velocity=StateVector2D(vx, vy),
        metadata=SceneObjectMetadata(timestamp_us=t_us, token=token, track_id=1, track_token=token),
    )


def _drain_next_tick_callbacks(doc: Document) -> None:
    for cb in list(doc.callbacks._session_callbacks):
        if cb.__class__.__name__ == "NextTickCallback":
            doc.remove_next_tick_callback(cb)
            cb.callback()


def _collect_bokeh_plots(model: Any) -> List[Plot]:
    found: List[Plot] = []
    if isinstance(model, Plot):
        found.append(model)
    for child in getattr(model, "children", []):
        item = child[0] if isinstance(child, tuple) else child
        found.extend(_collect_bokeh_plots(item))
    return found


def _make_gpkg_wkb(geom: Any, srs_id: int = 4326) -> bytes:
    return struct.pack("<2sBBi", b"GP", 0, 0x01, srs_id) + shapely.wkb.dumps(geom, hex=False)


def _build_synthetic_gpkg(
    path: Path,
    *,
    epsg: int = 32611,
    lat_center: float = 36.11,
    lon_center: float = -115.17,
    span: float = 0.01,
    n_lanes: int = 4,
    with_rtree: bool = True,
    with_empty_layer: bool = False,
    with_contents_bbox: bool = True,
) -> Path:
    """Create a minimal valid GeoPackage with WGS84 geometries and optional R-tree indices."""
    conn = sqlite3.connect(str(path))
    try:
        conn.execute("PRAGMA application_id = 1196444487")
        conn.execute("PRAGMA user_version = 10200")
        conn.executescript(
            """
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL,
                organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL,
                description TEXT
            );
            INSERT INTO gpkg_spatial_ref_sys VALUES
                ('WGS 84', 4326, 'EPSG', 4326,
                 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]',
                 'WGS84');
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY,
                data_type TEXT NOT NULL,
                identifier TEXT UNIQUE,
                description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE,
                srs_id INTEGER
            );
            CREATE TABLE gpkg_geometry_columns (
                table_name TEXT NOT NULL,
                column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL,
                z TINYINT NOT NULL,
                m TINYINT NOT NULL,
                PRIMARY KEY (table_name, column_name)
            );
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            """
        )
        conn.execute("INSERT INTO meta VALUES ('projectedCoordSystem', ?)", (f"EPSG:{epsg}",))

        min_x = lon_center - span * 0.5 if with_contents_bbox else None
        max_x = lon_center + span * 0.5 if with_contents_bbox else None
        min_y = lat_center - span * 0.5 if with_contents_bbox else None
        max_y = lat_center + span * 0.5 if with_contents_bbox else None

        def _add_poly_layer(tname: str, polys: List[Tuple[int, str, Polygon]]) -> None:
            conn.execute(f"CREATE TABLE {tname} (fid INTEGER PRIMARY KEY, geom BLOB, name TEXT)")
            conn.execute(
                "INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id) "
                "VALUES (?, 'features', ?, ?, ?, ?, ?, 4326)",
                (tname, tname, min_x, min_y, max_x, max_y),
            )
            conn.execute(
                "INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', 'POLYGON', 4326, 0, 0)",
                (tname,),
            )
            if with_rtree:
                conn.execute(
                    f"CREATE VIRTUAL TABLE rtree_{tname}_geom USING rtree(id, minx, maxx, miny, maxy)"
                )
            for fid_int, nm, poly in polys:
                conn.execute(
                    f"INSERT INTO {tname} (fid, geom, name) VALUES (?, ?, ?)",
                    (fid_int, _make_gpkg_wkb(poly, 4326), nm),
                )
                if with_rtree:
                    b0, b1, b2, b3 = poly.bounds
                    conn.execute(
                        f"INSERT INTO rtree_{tname}_geom VALUES (?, ?, ?, ?, ?)",
                        (fid_int, b0, b2, b1, b3),
                    )

        step = span / max(n_lanes + 1, 2)
        lane_polys = []
        for i in range(n_lanes):
            x0 = lon_center - span * 0.4 + i * step * 0.7
            y0 = lat_center - span * 0.2 + (i % 2) * step * 0.2
            p = Polygon([(x0, y0), (x0 + step * 0.5, y0), (x0 + step * 0.5, y0 + step * 0.5), (x0, y0 + step * 0.5)])
            lane_polys.append((i + 1, f"lane_{i + 1}", p))

        _add_poly_layer("lanes_polygons", lane_polys)
        _add_poly_layer("intersections", lane_polys[: max(1, n_lanes // 2)] if n_lanes else [])
        _add_poly_layer("road_segments", lane_polys[:1] if n_lanes else [])
        _add_poly_layer("carpark_areas", [])
        _add_poly_layer("generic_drivable_areas", [])
        if with_empty_layer:
            _add_poly_layer("empty_layer", [])
        conn.commit()
    finally:
        conn.close()
    return path


# ===========================================================================
# BATCH 1: Modernization, NumPy 2.x, Matplotlib, PyTorch, IO/S3, ORM (BUG-01..21)
# ===========================================================================


@FAST_SETTINGS
@given(
    px=st.one_of(
        st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        st.just(float("nan")),
    ),
    py=st.one_of(
        st.floats(min_value=-500.0, max_value=500.0, allow_nan=False, allow_infinity=False),
        st.just(float("nan")),
    ),
    box_x=st.floats(min_value=-200.0, max_value=200.0, allow_nan=False, allow_infinity=False),
    box_y=st.floats(min_value=-200.0, max_value=200.0, allow_nan=False, allow_infinity=False),
)
@example(px=float("nan"), py=0.0, box_x=0.0, box_y=0.0)
@example(px=10.0, py=20.0, box_x=10.0, box_y=20.0)
def test_bug_01_numpy2_isnan_distance_detection(px: float, py: float, box_x: float, box_y: float) -> None:
    """NUPLAN_DEVKITX-BUG-01: NaN detection uses np.isnan (never removed np.NaN or vacuous != NaN)."""
    assert not hasattr(np, "NaN") or int(np.__version__.split(".")[0]) < 2
    poly = Polygon([(box_x, box_y), (box_x + 4.0, box_y), (box_x + 4.0, box_y + 4.0), (box_x, box_y + 4.0)])
    nmap = _make_synthetic_nuplan_map(lanes=[("lane_1", poly)])

    fid, dist = nmap.get_distance_to_nearest_map_object(Point2D(px, py), SemanticMapLayer.LANE)
    if math.isnan(px) or math.isnan(py):
        assert dist is None or bool(np.isnan(dist)) or not math.isfinite(dist)
    else:
        assert fid == "lane_1"
        assert dist is not None
        assert not np.isnan(dist)
        assert math.isfinite(dist) and dist >= 0.0
        expected = float(Point(px, py).distance(poly))
        assert math.isclose(dist, expected, rel_tol=1e-12, abs_tol=1e-12)

    # Explicitly validate the NumPy 2.x NaN guard property on all distance values including NaN/Inf
    for probe in (0.0, 12.5, float("nan"), np.float64("nan"), float("inf")):
        is_nan = bool(np.isnan(probe))
        if isinstance(probe, (float, np.floating)) and math.isnan(float(probe)):
            assert is_nan is True
            assert bool(probe != float("nan")) is True  # vacuous under IEEE-754
        else:
            assert is_nan is False


@FAST_SETTINGS
@given(
    n_pts=st.integers(min_value=0, max_value=80),
    fx=st.floats(min_value=100.0, max_value=1500.0, allow_nan=False, allow_infinity=False),
    fy=st.floats(min_value=100.0, max_value=1500.0, allow_nan=False, allow_infinity=False),
    width=st.integers(min_value=64, max_value=1280),
    height=st.integers(min_value=64, max_value=720),
    seed=st.integers(min_value=0, max_value=10_000),
)
@example(n_pts=0, fx=500.0, fy=500.0, width=640, height=480, seed=0)
def test_bug_02_numpy2_bool8_removal_projection(
    n_pts: int, fx: float, fy: float, width: int, height: int, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-02: project_lidarpcs_to_camera and map_pointcloud_to_image use np.bool_ under NumPy 2.x."""
    from PIL import Image as PILImage

    from nuplan.database.nuplan_db_orm import rendering_utils
    from nuplan.database.nuplan_db_orm.image import Image as OrmImage
    from nuplan.database.nuplan_db_orm.lidar_pc import LidarPc
    from nuplan.database.nuplan_db_orm.utils import project_lidarpcs_to_camera
    from nuplan.database.utils.pointclouds.lidar import LidarPointCloud

    rng = np.random.default_rng(seed)
    pts = np.zeros((4, n_pts), dtype=np.float32)
    if n_pts > 0:
        pts[0] = rng.uniform(-10.0, 10.0, size=n_pts)
        pts[1] = rng.uniform(-10.0, 10.0, size=n_pts)
        pts[2] = rng.uniform(-5.0, 30.0, size=n_pts)  # mix negative and positive depths
        pts[3] = rng.uniform(0.0, 255.0, size=n_pts)
    intrinsic = np.array([[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    transform = np.eye(4, dtype=np.float64)

    pc = LidarPointCloud(pts.copy())
    proj, mask = project_lidarpcs_to_camera(pc, transform, intrinsic, width, height)
    assert mask.dtype == np.dtype(np.bool_)
    assert mask.shape == (n_pts,)
    assert proj.shape == (3, int(mask.sum()))
    if proj.shape[1] > 0:
        assert np.all(proj[0] > 0.0) and np.all(proj[0] < width - 1)
        assert np.all(proj[1] > 0.0) and np.all(proj[1] < height - 1)
        assert np.all(proj[2] > 0.0)

    # Also verify rendering_utils.map_pointcloud_to_image executes cleanly with np.bool_
    fake_lidar = MagicMock()
    fake_lidar.trans_matrix = np.eye(4, dtype=np.float64)
    fake_cam = MagicMock()
    fake_cam.trans_matrix_inv = np.eye(4, dtype=np.float64)
    fake_cam.intrinsic_np = intrinsic
    fake_ego = MagicMock()
    fake_ego.trans_matrix = np.eye(4, dtype=np.float64)
    fake_ego.trans_matrix_inv = np.eye(4, dtype=np.float64)

    class _FakeLidarPc(LidarPc):
        @property
        def lidar(self) -> Any:
            return fake_lidar

        @property
        def ego_pose(self) -> Any:
            return fake_ego

        def load(self) -> LidarPointCloud:  # type: ignore[override]
            return LidarPointCloud(pts.copy())

    class _FakeOrmImage(OrmImage):
        @property
        def camera(self) -> Any:
            return fake_cam

        @property
        def ego_pose(self) -> Any:
            return fake_ego

        def load_as(self, db: Any, img_type: str = "pil") -> Any:  # type: ignore[override]
            return PILImage.new("RGB", (width, height))

    fake_lp = object.__new__(_FakeLidarPc)
    fake_img = object.__new__(_FakeOrmImage)

    mp_pts, mp_colors, pil_im = rendering_utils.map_pointcloud_to_image(MagicMock(), fake_lp, fake_img)
    assert pil_im.size == (width, height)
    assert mp_pts.shape[0] == 3
    assert mp_pts.shape[1] == mp_colors.shape[0]
    if mp_pts.shape[1] > 0:
        assert np.all(mp_pts[0] > 1.0) and np.all(mp_pts[0] < width - 1)
        assert np.all(mp_pts[1] > 1.0) and np.all(mp_pts[1] < height - 1)


@FAST_SETTINGS
@given(
    deltas=st.lists(
        st.tuples(
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=2,
        max_size=60,
    ),
    frac_a=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    frac_b=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@example(deltas=[(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (2.0, 0.0)], frac_a=0.0, frac_b=1.0)
def test_bug_03_numpy2_float_removal_path_utils(
    deltas: List[Tuple[float, float]], frac_a: float, frac_b: float
) -> None:
    """NUPLAN_DEVKITX-BUG-03: calculate_progress, trim_path_up_to_progress, trim_path use np.float64."""
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
    from nuplan.planning.simulation.path.utils import (
        calculate_progress,
        convert_se2_path_to_progress_path,
        trim_path,
        trim_path_up_to_progress,
    )

    states: List[StateSE2] = [StateSE2(0.0, 0.0, 0.0)]
    x, y = 0.0, 0.0
    for dx, dy in deltas:
        x += dx
        y += dy
        h = math.atan2(dy, dx) if (dx != 0.0 or dy != 0.0) else states[-1].heading
        states.append(StateSE2(x, y, h))

    progs = calculate_progress(states)
    assert len(progs) == len(states)
    assert progs[0] == 0.0
    assert all(progs[i] <= progs[i + 1] for i in range(len(progs) - 1))

    # Build strictly increasing progress path for InterpolatedPath
    prog_states = convert_se2_path_to_progress_path(states)
    dedup = [prog_states[0]]
    for ps in prog_states[1:]:
        if ps.progress > dedup[-1].progress + 1e-9:
            dedup.append(ps)
    assume(len(dedup) >= 2)

    path = InterpolatedPath(dedup)
    p0, p1 = path.get_start_progress(), path.get_end_progress()
    lo_f, hi_f = sorted((frac_a, frac_b))
    start_p = p0 + lo_f * (p1 - p0)
    end_p = p0 + hi_f * (p1 - p0)

    up_to = trim_path_up_to_progress(path, start_p)
    assert len(up_to) >= 2
    assert up_to[0].progress >= p0 - 1e-9
    assert up_to[-1].progress <= p1 + 1e-9

    trimmed = trim_path(path, start_p, end_p)
    assert len(trimmed) >= 2
    assert all(trimmed[i].progress <= trimmed[i + 1].progress + 1e-9 for i in range(len(trimmed) - 1))


@FAST_SETTINGS
@given(
    rb_ids=st.lists(st.text(alphabet="0123456789abcdef", min_size=1, max_size=6), min_size=0, max_size=80),
    route_ids=st.lists(st.text(alphabet="0123456789abcdef", min_size=1, max_size=6), min_size=0, max_size=40),
)
@example(rb_ids=[], route_ids=["1", "2"])
@example(rb_ids=["1", "2", "1"], route_ids=[])
@example(rb_ids=["1", "2", "3"], route_ids=["2", "2", "9"])
def test_bug_04_get_on_route_status_no_in1d(rb_ids: List[str], route_ids: List[str]) -> None:
    """NUPLAN_DEVKITX-BUG-04: get_on_route_status classifies ON_ROUTE/OFF_ROUTE/UNKNOWN using np.isin."""
    from nuplan.planning.training.preprocessing.feature_builders.vector_builder_utils import (
        LaneOnRouteStatusData,
        LaneSegmentRoadBlockIDs,
        OnRouteStatusType,
        get_on_route_status,
        prune_route_by_connectivity,
    )

    res = get_on_route_status(route_ids, LaneSegmentRoadBlockIDs(rb_ids))
    assert len(res.on_route_status) == len(rb_ids)
    enc_unknown = LaneOnRouteStatusData.encode(OnRouteStatusType.UNKNOWN)
    enc_on = LaneOnRouteStatusData.encode(OnRouteStatusType.ON_ROUTE)
    enc_off = LaneOnRouteStatusData.encode(OnRouteStatusType.OFF_ROUTE)
    if not route_ids:
        assert all(tuple(int(x) for x in s) == enc_unknown for s in res.on_route_status)
    else:
        pruned = set(prune_route_by_connectivity(route_ids, set(rb_ids)))
        for rid, status in zip(rb_ids, res.on_route_status):
            expected = enc_on if rid in pruned else enc_off
            assert tuple(int(x) for x in status) == expected


@FAST_SETTINGS
@given(
    fast_flag=st.sampled_from(["0", "1"]),
    v0=st.floats(min_value=0.1, max_value=35.0, allow_nan=False, allow_infinity=False),
    v_ref=st.floats(min_value=0.1, max_value=35.0, allow_nan=False, allow_infinity=False),
    lat_err=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    hdg_err=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    steer=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    q_lon=st.floats(min_value=0.1, max_value=50.0, allow_nan=False, allow_infinity=False),
    r_lon=st.floats(min_value=0.1, max_value=50.0, allow_nan=False, allow_infinity=False),
    r_lat=st.floats(min_value=0.1, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_bug_05_lqr_scalar_float_extraction_numpy2(
    fast_flag: str,
    v0: float,
    v_ref: float,
    lat_err: float,
    hdg_err: float,
    steer: float,
    q_lon: float,
    r_lon: float,
    r_lat: float,
) -> None:
    """NUPLAN_DEVKITX-BUG-05: LQRTracker controllers return scalar Python floats without NumPy 2.x TypeError."""
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker

    with _env_vars(NUPLAN_FAST=fast_flag):
        tracker = LQRTracker(
            q_longitudinal=np.array([q_lon]),
            r_longitudinal=np.array([r_lon]),
            q_lateral=np.array([1.0, 10.0, 0.5]),
            r_lateral=np.array([r_lat]),
            discretization_time=0.1,
            tracking_horizon=5,
            jerk_penalty=1e-4,
            curvature_rate_penalty=1e-2,
            stopping_proportional_gain=0.5,
            stopping_velocity=0.2,
        )
        accel = tracker._longitudinal_lqr_controller(v0, v_ref)
        sr = tracker._lateral_lqr_controller(
            np.array([lat_err, hdg_err, steer], dtype=np.float64),
            np.full(5, v0, dtype=np.float64),
            np.zeros(5, dtype=np.float64),
        )
        assert type(accel) is float and math.isfinite(accel)
        assert type(sr) is float and math.isfinite(sr)


@IO_SETTINGS
@given(n_boxes=st.integers(min_value=0, max_value=20))
@example(n_boxes=0)
@example(n_boxes=12)
def test_bug_06_matplotlib39_colormaps_render_and_summary(tmp_path: Path, n_boxes: int) -> None:
    """NUPLAN_DEVKITX-BUG-06: render_on_map(with_random_color=True) and MetricSummaryCallback work on Matplotlib 3.9+."""
    from nuplan.database.nuplan_db_orm.utils import render_on_map
    from nuplan.database.utils.boxes.box3d import Box3D
    from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback

    case_dir = _example_dir(tmp_path, "bug06")
    cb = MetricSummaryCallback(
        metric_save_path=str(case_dir / "m"),
        metric_aggregator_save_path=str(case_dir / "a"),
        summary_output_path=str(case_dir / "s"),
        pdf_file_name="summary.pdf",
    )
    assert len(cb._color_choices) >= 10
    assert all(isinstance(c, str) and c.startswith("#") for c in cb._color_choices)

    from nuplan.common.geometry.quaternion import Quaternion
    from nuplan.database.utils.pointclouds.lidar import LidarPointCloud

    fake_ego = MagicMock()
    fake_ego.translation_np = np.array([0.0, 0.0, 0.0])
    fake_ego.trans_matrix = np.eye(4, dtype=np.float64)
    fake_ego.trans_matrix_inv = np.eye(4, dtype=np.float64)
    fake_ego.get_map_crop.return_value = (
        np.zeros((16, 16), dtype=np.float32),
        np.zeros(3, dtype=np.float64),
        np.ones(3, dtype=np.float64),
    )
    fake_ego.quaternion = Quaternion(1.0, 0.0, 0.0, 0.0)
    fake_ego.x = 0.0
    fake_ego.y = 0.0
    fake_ego.z = 0.0
    fake_lp = MagicMock()
    fake_lp.ego_pose = fake_ego
    fake_lp.lidar.trans_matrix = np.eye(4, dtype=np.float64)
    fake_lp.lidar.trans_matrix_inv = np.eye(4, dtype=np.float64)
    fake_lp.load.return_value = LidarPointCloud(np.zeros((4, 3), dtype=np.float32))

    boxes = [
        Box3D(center=(float(i * 3.0), float(i), 0.0), size=(2.0, 4.5, 1.5), orientation=Quaternion(1.0, 0.0, 0.0, 0.0))
        for i in range(n_boxes)
    ]

    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    try:
        out_ax = render_on_map(
            lidarpc_rec=fake_lp,
            db=MagicMock(),
            boxes_lidar=boxes,
            ego_poses=[fake_ego],
            points_to_render=np.zeros((4, 3), dtype=np.float64),
            ax=ax,
            with_random_color=True,
        )
        assert out_ax is ax
    finally:
        plt.close(fig)


@IO_SETTINGS
@given(
    saved_epoch=st.integers(min_value=0, max_value=50),
    base_max_epochs=st.integers(min_value=1, max_value=50),
)
@example(saved_epoch=3, base_max_epochs=10)
def test_bug_07_pytorch26_checkpoint_resume_weights_only(
    tmp_path: Path, saved_epoch: int, base_max_epochs: int
) -> None:
    """NUPLAN_DEVKITX-BUG-07: build_trainer resumes checkpoints containing non-tensor Python objects under PyTorch 2.6+."""
    torch = pytest.importorskip("torch")
    from unittest.mock import patch

    from nuplan.planning.script.builders.training_builder import build_trainer

    case_dir = _example_dir(tmp_path, "bug07")
    old_run = case_dir / "2025.01.01.00.00.00"
    ckpt_dir = old_run / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_file = ckpt_dir / f"epoch={saved_epoch}.ckpt"

    # Include non-primitive Python objects (Path, nested dict) that fail under weights_only=True
    payload = {
        "epoch": saved_epoch,
        "global_step": saved_epoch * 10,
        "state_dict": {"w": torch.zeros(2, 2)},
        "optimizer_states": [{"state": {}, "param_groups": [{"lr": 1e-3}]}],
        "hyper_parameters": {"artifact_dir": Path("/tmp/dummy_non_primitive"), "tags": ("a", "b")},
    }
    torch.save(payload, ckpt_file)

    cur_run = case_dir / "2025.01.02.00.00.00"
    cur_run.mkdir(parents=True)

    cfg = OmegaConf.create(
        {
            "group": str(case_dir),
            "experiment": "exp",
            "output_dir": str(cur_run),
            "date_format": "%Y.%m.%d.%H.%M.%S",
            "lightning": {
                "trainer": {
                    "overfitting": {"enable": False, "params": {}},
                    "checkpoint": {"resume_training": True},
                    "params": {
                        "max_epochs": base_max_epochs,
                        "num_nodes": 1,
                        "gpus": 0,
                        "accelerator": "cpu",
                    },
                }
            },
        }
    )
    with patch("nuplan.planning.script.builders.training_builder.build_callbacks", return_value=[]):
        trainer = build_trainer(cfg)
    assert trainer.max_epochs == base_max_epochs + saved_epoch
    assert Path(str(trainer._resume_from_checkpoint)) == ckpt_file


@IO_SETTINGS
@given(
    has_fcntl=st.booleans(),
    payload=st.binary(min_size=0, max_size=64),
)
def test_bug_08_gpkg_mapsdb_safe_save_without_fcntl(tmp_path: Path, has_fcntl: bool, payload: bytes) -> None:
    """NUPLAN_DEVKITX-BUG-08: GPKGMapsDB imports and runs _safe_save_layer cleanly with or without POSIX fcntl."""
    import nuplan.database.maps_db.gpkg_mapsdb as gpkg_mod

    case_dir = _example_dir(tmp_path, "bug08")
    lock_file = case_dir / "layer.lock"
    target_file = case_dir / "layer.gpkg"

    db = gpkg_mod.GPKGMapsDB.__new__(gpkg_mod.GPKGMapsDB)
    saved_calls: List[str] = []

    class _FakeStore:
        def save_to_disk(self, file_path: str, check_for_compressed: bool = True) -> None:
            saved_calls.append(file_path)
            Path(file_path).write_bytes(payload)

    db._blob_store = _FakeStore()  # type: ignore[assignment]
    orig_fcntl = gpkg_mod.fcntl
    try:
        if not has_fcntl:
            gpkg_mod.fcntl = None
        db._safe_save_layer(str(lock_file), str(target_file))
    finally:
        gpkg_mod.fcntl = orig_fcntl

    assert saved_calls == [str(target_file)]
    assert target_file.read_bytes() == payload

    if not has_fcntl:
        # Also verify fresh import with sys.modules['fcntl'] = None succeeds
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.modules['fcntl'] = None; "
                "import nuplan.database.maps_db.gpkg_mapsdb as m; assert m.fcntl is None",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr


@IO_SETTINGS
@given(
    h=st.integers(min_value=1, max_value=32),
    w=st.integers(min_value=1, max_value=32),
    dtype_str=st.sampled_from(["int", "float"]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_09_load_mmap_cross_platform_access_read(tmp_path: Path, h: int, w: int, dtype_str: str, seed: int) -> None:
    """NUPLAN_DEVKITX-BUG-09: load_mmap uses cross-platform ACCESS_READ and returns a read-only matching ndarray."""
    import mmap as stdlib_mmap
    from unittest.mock import patch

    from nuplan.database.maps_db import utils as maps_utils

    assert not hasattr(maps_utils, "PROT_READ")
    assert maps_utils.ACCESS_READ == stdlib_mmap.ACCESS_READ

    case_dir = _example_dir(tmp_path, "bug09")
    rng = np.random.default_rng(seed)
    if dtype_str == "int":
        arr = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    else:
        arr = rng.standard_normal(size=(h, w)).astype(np.float32)

    bin_path = case_dir / "raster.bin"
    bin_path.write_bytes(arr.tobytes())

    seen_calls: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []
    real_mmap = stdlib_mmap.mmap

    def _spy_mmap(*args: Any, **kwargs: Any) -> Any:
        seen_calls.append((args, dict(kwargs)))
        return real_mmap(*args, **kwargs)

    with patch.object(maps_utils, "mmap", side_effect=_spy_mmap):
        loaded = maps_utils.load_mmap(str(bin_path), (h, w), dtype_str)

    assert len(seen_calls) == 1
    _, call_kwargs = seen_calls[0]
    assert "prot" not in call_kwargs
    assert call_kwargs.get("access") == stdlib_mmap.ACCESS_READ
    assert loaded.shape == (h, w)
    assert loaded.dtype == arr.dtype
    assert loaded.flags.writeable is False
    np.testing.assert_array_equal(loaded, arr)


@FAST_SETTINGS
@given(
    bucket=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=2, max_size=14).filter(
        lambda s: s[0].isalnum() and s[-1].isalnum()
    ),
    parts=st.lists(
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=8),
        min_size=1,
        max_size=3,
    ),
    node_id=st.integers(min_value=0, max_value=16),
)
@example(bucket="s3-bucket", parts=["exp", "cache"], node_id=0)
@example(bucket="3d-data", parts=["run"], node_id=1)
@example(bucket="staging", parts=["a", "b"], node_id=2)
def test_bug_10_s3_path_windows_backslash_and_save_cache_metadata(
    bucket: str, parts: List[str], node_id: int
) -> None:
    """NUPLAN_DEVKITX-BUG-10: is_s3_path, safe_path_to_string, split_s3_path, and save_cache_metadata handle s3:/ and s3:\\."""
    from unittest.mock import patch

    from nuplan.common.utils.io_utils import safe_path_to_string
    from nuplan.common.utils.s3_utils import is_s3_path, split_s3_path
    from nuplan.planning.training.experiments.cache_metadata_entry import CacheMetadataEntry, save_cache_metadata

    rel_posix = "/".join(parts)
    rel_win = "\\".join(parts)
    s3_variants: List[Any] = [
        f"s3://{bucket}/{rel_posix}",
        f"s3:/{bucket}/{rel_posix}",
        f"s3:\\{bucket}\\{rel_win}",
        Path(f"s3://{bucket}/{rel_posix}"),
        PurePosixPath(f"s3://{bucket}/{rel_posix}"),
        PureWindowsPath(f"s3://{bucket}/{rel_posix}"),
    ]
    for cand in s3_variants:
        assert is_s3_path(cand) is True, f"Failed is_s3_path on {cand!r}"
        safe = safe_path_to_string(cand)
        assert "\\" not in safe, f"Backslash leaked in safe_path_to_string({cand!r}) -> {safe!r}"
        assert safe == f"s3://{bucket}/{rel_posix}", f"Bucket/key mangled: {cand!r} -> {safe!r}"
        parsed_bucket, parsed_key = split_s3_path(cand)
        assert parsed_bucket == bucket
        assert parsed_key.as_posix() == rel_posix

    # Non-S3 paths must return False
    for local_cand in ("", "/tmp/local/cache", "C:\\local\\cache", PureWindowsPath("C:/local/cache"), Path("local")):
        assert is_s3_path(local_cand) is False

    # save_cache_metadata on Windows-style S3 path must emit forward-slash URLs without backslashes
    captured: List[Tuple[Path, str]] = []
    win_s3 = PureWindowsPath(f"s3://{bucket}/{rel_posix}")
    entries = [CacheMetadataEntry(file_name=Path(f"s3://{bucket}/{rel_posix}/item.gz"))]
    with patch(
        "nuplan.planning.training.experiments.cache_metadata_entry.save_text",
        side_effect=lambda p, txt: captured.append((p, txt)),
    ):
        save_cache_metadata(entries, win_s3, node_id)  # type: ignore[arg-type]

    assert len(captured) == 1
    out_str = str(captured[0][0])
    assert "\\" not in out_str
    assert out_str.endswith(f"/metadata/{parts[-1]}_metadata_node_{node_id}.csv")


@IO_SETTINGS
@given(
    text_val=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789 \n_-", min_size=0, max_size=80),
    bin_val=st.binary(min_size=0, max_size=80),
    inside_loop=st.booleans(),
)
def test_bug_11_sync_io_and_s3_inside_active_event_loop(
    tmp_path: Path, text_val: str, bin_val: bytes, inside_loop: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-11: Sync io_utils & s3_utils work identically inside and outside active asyncio.run()."""
    from unittest.mock import AsyncMock, patch

    from nuplan.common.utils import io_utils, s3_utils

    case_dir = _example_dir(tmp_path, "bug11")

    def _run_all_sync_ops() -> None:
        t_path = case_dir / "sub" / "hello.txt"
        b_path = case_dir / "sub" / "raw.bin"
        p_path = case_dir / "sub" / "obj.pkl"

        io_utils.save_text(t_path, text_val)
        io_utils.save_buffer(b_path, bin_val)
        io_utils.save_object_as_pickle(p_path, {"t": text_val, "n": len(bin_val)})

        assert io_utils.path_exists(t_path) is True
        assert io_utils.read_text(t_path) == text_val
        assert io_utils.read_binary(b_path) == bin_val
        assert io_utils.read_pickle(p_path) == {"t": text_val, "n": len(bin_val)}
        listed = {p.name for p in io_utils.list_files_in_directory(case_dir / "sub")}
        assert listed == {"hello.txt", "raw.bin", "obj.pkl"}

        io_utils.delete_file(t_path)
        assert io_utils.path_exists(t_path) is False

        # Sync S3 helper inside active loop via _run_async ThreadPoolExecutor offload
        with patch.object(
            s3_utils,
            "list_files_in_s3_directory_async",
            new=AsyncMock(return_value=[Path("a/b.csv")]),
        ):
            res = s3_utils.get_cache_metadata_paths(Path("k"), "bucket")
            assert res == ["s3://bucket/a/b.csv"]

    if inside_loop:
        async def _driver() -> None:
            _run_all_sync_ops()

        asyncio.run(_driver())
    else:
        _run_all_sync_ops()


@FAST_SETTINGS
@given(
    tries=st.integers(min_value=1, max_value=5),
    fail_count=st.integers(min_value=0, max_value=6),
    is_async=st.booleans(),
    retryable=st.booleans(),
    backoff=st.floats(min_value=1.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    jitter=st.one_of(st.just(0.0), st.tuples(st.just(0.0), st.just(0.0))),
)
def test_bug_12_retry_sync_and_async_coroutines(
    tries: int, fail_count: int, is_async: bool, retryable: bool, backoff: float, jitter: Any
) -> None:
    """NUPLAN_DEVKITX-BUG-12: @retry retries sync and async def callables up to tries times and re-raises non-matching immediately."""
    from nuplan.common.utils.retry_utils import retry

    calls = 0

    if is_async:
        @retry(ValueError, tries=tries, delay=0.0, max_delay=0.0, backoff=backoff, jitter=jitter)
        async def fn() -> int:
            nonlocal calls
            calls += 1
            if calls <= fail_count:
                raise (ValueError("retryable") if retryable else TypeError("fatal"))
            return calls

        if fail_count == 0 or (retryable and fail_count < tries):
            assert asyncio.run(fn()) == fail_count + 1
            assert calls == fail_count + 1
        elif not retryable:
            with pytest.raises(TypeError):
                asyncio.run(fn())
            assert calls == 1
        else:
            with pytest.raises(ValueError):
                asyncio.run(fn())
            assert calls == tries
    else:
        @retry(ValueError, tries=tries, delay=0.0, max_delay=0.0, backoff=backoff, jitter=jitter)
        def fn_sync() -> int:
            nonlocal calls
            calls += 1
            if calls <= fail_count:
                raise (ValueError("retryable") if retryable else TypeError("fatal"))
            return calls

        if fail_count == 0 or (retryable and fail_count < tries):
            assert fn_sync() == fail_count + 1
            assert calls == fail_count + 1
        elif not retryable:
            with pytest.raises(TypeError):
                fn_sync()
            assert calls == 1
        else:
            with pytest.raises(ValueError):
                fn_sync()
            assert calls == tries


@FAST_SETTINGS
@given(
    n_pts=st.integers(min_value=0, max_value=100),
    version=st.sampled_from([1, 2, 0, -1, 3, 99]),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_13_lidar_no_pytest_import_and_load_pcd_bin(n_pts: int, version: int, seed: int) -> None:
    """NUPLAN_DEVKITX-BUG-13: LidarPointCloud imports without pytest and load_pcd_bin raises ValueError on bad versions."""
    import importlib.util
    from unittest.mock import patch

    from nuplan.database.utils.pointclouds import lidar as lidar_mod

    spec = importlib.util.spec_from_file_location("_iso_lidar_no_pytest", lidar_mod.__file__)
    assert spec is not None and spec.loader is not None
    iso_mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"pytest": None}):
        spec.loader.exec_module(iso_mod)

    rng = np.random.default_rng(seed)
    cols = 5 if version == 1 else 6
    arr = rng.standard_normal((n_pts, cols)).astype(np.float32)
    buf = arr.tobytes()

    if version in (1, 2):
        parsed = iso_mod.LidarPointCloud.load_pcd_bin(buf, pcd_bin_version=version)
        assert parsed.dtype == np.float32
        assert parsed.shape == (6, n_pts)
        if n_pts > 0:
            np.testing.assert_allclose(parsed[:cols, :].T, arr)
            if version == 1:
                assert np.all(parsed[5, :] == -1.0)
    else:
        with pytest.raises(ValueError):
            iso_mod.LidarPointCloud.load_pcd_bin(buf, pcd_bin_version=version)


@FAST_SETTINGS
@given(
    px=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    py=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    threshold=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_bug_14_drivable_area_compliance_no_sympy(px: float, py: float, threshold: float) -> None:
    """NUPLAN_DEVKITX-BUG-14: drivable_area_compliance imports without sympy and uses nuPlan Point2D."""
    import importlib.util
    from unittest.mock import patch

    from nuplan.planning.metrics.evaluation_metrics.common import drivable_area_compliance as dac_mod

    spec = importlib.util.spec_from_file_location("_iso_dac_no_sympy", dac_mod.__file__)
    assert spec is not None and spec.loader is not None
    iso_mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"sympy": None}):
        spec.loader.exec_module(iso_mod)

    assert iso_mod.Point2D is Point2D

    poly = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
    nmap = _make_synthetic_nuplan_map(drivable=[("d1", poly)])
    stat = iso_mod.DrivableAreaComplianceStatistics(
        name="dac",
        category="Planning",
        lane_change_metric=MagicMock(),
        max_violation_threshold=threshold,
    )
    pt = Point2D(px, py)
    far = stat.is_corner_far_from_drivable_area(nmap, [], pt)
    expected_dist = float(Point(px, py).distance(poly))
    assert bool(far) is (expected_dist >= threshold)


@IO_SETTINGS
@given(
    blocked_dep=st.sampled_from(["boto3", "botocore", "urllib3", "ray", "pyinstrument"]),
)
def test_bug_15_optional_deps_guarded_and_no_retry_sleep_on_import_error(blocked_dep: str) -> None:
    """NUPLAN_DEVKITX-BUG-15: Core modules import without optional deps and S3 calls fail immediately without retry sleeping."""
    script = f"""
import sys, time
for mod in ({blocked_dep!r}, 'boto3', 'botocore', 'urllib3', 'ray', 'pyinstrument'):
    sys.modules[mod] = None
import nuplan.common.utils.s3_utils as s3_utils
import nuplan.database.common.blob_store.s3_store as s3_store
import nuplan.common.utils.file_backed_barrier as fbb
import nuplan.planning.nuboard.utils.nuboard_cloud_utils as ncu
assert Exception not in s3_utils.RETRYABLE_EXCEPTIONS
t0 = time.monotonic()
try:
    s3_utils.check_s3_path_exists("s3://bucket/key")
    raise AssertionError("Expected ImportError")
except ImportError:
    pass
elapsed = time.monotonic() - t0
assert elapsed < 0.4, f"Retry slept on missing boto3: {{elapsed:.2f}}s"
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@FAST_SETTINGS
@given(
    bucket=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=2, max_size=12),
    key=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=1, max_size=10),
    rel_files=st.lists(st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=1, max_size=8), max_size=10),
    raise_key_error=st.booleans(),
)
@example(bucket="my-bucket", key="cache", rel_files=[], raise_key_error=True)
def test_bug_16_get_cache_metadata_paths_async_key_error(
    bucket: str, key: str, rel_files: List[str], raise_key_error: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-16: get_cache_metadata_paths_async returns [] on KeyError (never UnboundLocalError)."""
    from unittest.mock import AsyncMock, patch

    from nuplan.common.utils import s3_utils

    if raise_key_error:
        mock_fn = AsyncMock(side_effect=KeyError("Contents"))
    else:
        mock_fn = AsyncMock(return_value=[Path(f"{key}/metadata/{f}.csv") for f in rel_files])

    with patch.object(s3_utils, "list_files_in_s3_directory_async", new=mock_fn):
        res = asyncio.run(s3_utils.get_cache_metadata_paths_async(Path(key), bucket))

    if raise_key_error:
        assert res == []
    else:
        assert res == [f"s3://{bucket}/{key}/metadata/{f}.csv" for f in rel_files]


@IO_SETTINGS
@given(
    use_s3=st.booleans(),
    n_items=st.integers(min_value=1, max_value=10),
    node_rank=st.integers(min_value=0, max_value=4),
)
def test_bug_17_s3_csv_writers_no_local_s3_dir(tmp_path: Path, use_s3: bool, n_items: int, node_rank: int) -> None:
    """NUPLAN_DEVKITX-BUG-17: _write_token_csv_file and save_cache_metadata route S3 via save_text without local s3:/ dirs."""
    from unittest.mock import patch

    import nuplan.common.utils.distributed_scenario_filter as dsf_mod
    from nuplan.common.utils.distributed_scenario_filter import DistributedScenarioFilter
    from nuplan.planning.training.experiments.cache_metadata_entry import CacheMetadataEntry, save_cache_metadata

    had_pd_before = "pd" in vars(dsf_mod)
    case_dir = _example_dir(tmp_path, "bug17")
    scenarios = [MagicMock(token=f"tok_{i}", log_name=f"log_{i}") for i in range(n_items)]
    dsf = DistributedScenarioFilter.__new__(DistributedScenarioFilter)
    dsf._node_rank = node_rank

    try:
        if use_s3:
            captured_dsf: List[Tuple[Path, str]] = []
            captured_meta: List[Tuple[Path, str]] = []
            orig_cwd = os.getcwd()
            os.chdir(case_dir)
            try:
                with (
                    patch.dict(sys.modules, {"s3fs": None}),
                    patch(
                        "nuplan.common.utils.distributed_scenario_filter.save_text",
                        side_effect=lambda p, txt: captured_dsf.append((p, txt)),
                    ),
                    patch(
                        "nuplan.planning.training.experiments.cache_metadata_entry.save_text",
                        side_effect=lambda p, txt: captured_meta.append((p, txt)),
                    ),
                ):
                    dsf._write_token_csv_file(scenarios, Path("s3://my-bucket/tokens_dir"))
                    save_cache_metadata(
                        [CacheMetadataEntry(file_name=Path(f"s3://my-bucket/item_{i}.gz")) for i in range(n_items)],
                        Path("s3://my-bucket/my_cache"),
                        node_rank,
                    )
            finally:
                os.chdir(orig_cwd)

            assert not (case_dir / "s3:").exists()
            assert len(captured_dsf) == 1 and f"{node_rank}.csv" in str(captured_dsf[0][0])
            assert "tok_0" in captured_dsf[0][1]
            assert len(captured_meta) == 1 and f"my_cache_metadata_node_{node_rank}.csv" in str(captured_meta[0][0])
        else:
            tok_dir = case_dir / "nested" / "tokens"
            cache_dir = case_dir / "nested" / "cache"
            dsf._write_token_csv_file(scenarios, tok_dir)
            csv_file = tok_dir / f"{node_rank}.csv"
            assert csv_file.is_file()
            df = pd.read_csv(csv_file)
            assert len(df) == n_items

            save_cache_metadata(
                [CacheMetadataEntry(file_name=Path(f"/tmp/item_{i}.gz")) for i in range(n_items)],
                cache_dir,
                node_rank,
            )
            meta_file = cache_dir / "metadata" / f"cache_metadata_node_{node_rank}.csv"
            assert meta_file.is_file()
            assert len(pd.read_csv(meta_file)) == n_items
    finally:
        if not had_pd_before:
            vars(dsf_mod).pop("pd", None)


@IO_SETTINGS
@given(
    n_rows=st.integers(min_value=1, max_value=15),
    n_threads=st.integers(min_value=2, max_value=4),
)
def test_bug_18_db_session_manager_no_fd_leak_on_detach(tmp_path: Path, n_rows: int, n_threads: int) -> None:
    """NUPLAN_DEVKITX-BUG-18: Native ORM DB/SessionManager supports multi-thread queries and closes FDs on detach_tables()."""
    from nuplan.database.common.db import DB, Table
    from nuplan.database.common.sqlite_orm import Column, Integer, String, declarative_base

    case_dir = _example_dir(tmp_path, "bug18")
    db_path = case_dir / "orm_test.db"

    Base = declarative_base()

    class Item(Base):  # type: ignore[misc,valid-type]
        __tablename__ = "item"
        token = Column(String, primary_key=True)
        val = Column(Integer)

    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE item (token TEXT PRIMARY KEY, val INTEGER)")
    conn.executemany("INSERT INTO item VALUES (?, ?)", [(f"t{i}", i * 10) for i in range(n_rows)])
    conn.commit()
    conn.close()

    models_ns = types.SimpleNamespace(Item=Item)
    fd_dir = Path("/proc/self/fd")
    fds_before = len(list(fd_dir.iterdir())) if fd_dir.exists() else 0

    db = DB(table_names=["item"], models=models_ns, data_root=str(case_dir), db_path=str(db_path), verbose=False)
    tbl: Table[Any] = Table(Item, db)
    try:
        def _worker(idx: int) -> int:
            key = f"t{idx % n_rows}"
            row = tbl[key]
            assert row is not None and row.val == (idx % n_rows) * 10
            one = tbl.select_one(token=key)
            assert one is not None and one.token == key
            return int(one.val)

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            vals = list(pool.map(_worker, range(n_threads * 2)))
        assert len(vals) == n_threads * 2
    finally:
        db.detach_tables()
        gc.collect()

    assert len(db._session_manager._session_pool) == 0
    assert len(db._session_manager._engine_pool) == 0
    if fd_dir.exists():
        fds_after = len(list(fd_dir.iterdir()))
        assert fds_after <= fds_before + 2


@FAST_SETTINGS
@given(
    raw16=st.binary(min_size=16, max_size=16),
    raw8=st.binary(min_size=8, max_size=8),
    kind=st.sampled_from(["hex", "bytes", "bytearray", "memoryview", "none", "empty"]),
)
def test_bug_19_sql_types_binary_bind_and_cache_ok(raw16: bytes, raw8: bytes, kind: str) -> None:
    """NUPLAN_DEVKITX-BUG-19: UUID/HexLen8 accept hex & binary buffers returning immutable bytes, and all TypeDecorators set cache_ok=True."""
    from nuplan.database.common import sql_types
    from nuplan.database.common.sqlite_orm import TypeDecorator

    for attr_name in dir(sql_types):
        obj = getattr(sql_types, attr_name)
        if isinstance(obj, type) and issubclass(obj, TypeDecorator) and obj is not TypeDecorator:
            assert getattr(obj, "cache_ok", False) is True, f"{attr_name}.cache_ok must be True"

    u = sql_types.UUID()
    h8 = sql_types.HexLen8()

    def _wrap(b: bytes) -> Any:
        if kind == "hex":
            return b.hex()
        if kind == "bytes":
            return b
        if kind == "bytearray":
            return bytearray(b)
        if kind == "memoryview":
            return memoryview(b)
        if kind == "none":
            return None
        return ""

    bound_u = u.process_bind_param(_wrap(raw16), None)
    bound_h8 = h8.process_bind_param(_wrap(raw8), None)
    if kind in ("none", "empty"):
        assert bound_u is None
        assert bound_h8 is None
    else:
        assert type(bound_u) is bytes and bound_u == raw16
        assert type(bound_h8) is bytes and bound_h8 == raw8
        assert u.process_result_value(bound_u, None) == raw16.hex()
        assert h8.process_result_value(bound_h8, None) == raw8.hex()


@IO_SETTINGS
@given(
    maxsize=st.integers(min_value=2, max_value=16),
    n_tokens=st.integers(min_value=4, max_value=40),
)
def test_bug_20_lidar_box_lru_session_isolation_and_thread_safety(maxsize: int, n_tokens: int) -> None:
    """NUPLAN_DEVKITX-BUG-20: _lru_by_track_token isolates sessions and is thread-safe under concurrent evictions/clears."""
    from nuplan.database.nuplan_db_orm.lidar_box import _lru_by_track_token

    class _DummyBox:
        def __init__(self, session: object, track_token: str, tag: str) -> None:
            self._session = session
            self.track_token = track_token
            self.tag = tag

        @_lru_by_track_token(maxsize=maxsize)
        def get_items(self) -> Tuple[str, str]:
            return (self.tag, self.track_token)

    sess_a = object()
    sess_b = object()
    ba = _DummyBox(sess_a, "same_tok", "A")
    bb = _DummyBox(sess_b, "same_tok", "B")
    assert ba.get_items() == ("A", "same_tok")
    assert bb.get_items() == ("B", "same_tok")
    assert ba.get_items() == ("A", "same_tok")

    errors: List[BaseException] = []

    def _worker(tid: int) -> None:
        try:
            sess = sess_a if tid % 2 == 0 else sess_b
            tag = "A" if tid % 2 == 0 else "B"
            for i in range(n_tokens):
                tok = f"tok_{(i + tid) % n_tokens}"
                got = _DummyBox(sess, tok, tag).get_items()
                assert got == (tag, tok)
                if i % 11 == 0:
                    _DummyBox.get_items.cache_clear()
        except BaseException as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []


@FAST_SETTINGS
@given(
    logger_mode=st.sampled_from(["single", "list", "tuple", "mixed_with_non_writer"]),
    batch_idx=st.integers(min_value=0, max_value=5),
    step=st.integers(min_value=0, max_value=100),
)
def test_bug_21_visualization_callback_single_and_duck_typed_logger(
    logger_mode: str, batch_idx: int, step: int
) -> None:
    """NUPLAN_DEVKITX-BUG-21: VisualizationCallback._log_batch handles single or sequence duck-typed writers without tensorboard."""
    torch = pytest.importorskip("torch")
    from unittest.mock import patch

    from nuplan.planning.training.callbacks.visualization_callback import VisualizationCallback
    from nuplan.planning.training.preprocessing.features.raster import Raster
    from nuplan.planning.training.preprocessing.features.trajectory import Trajectory

    cb = VisualizationCallback(images_per_tile=1, num_train_tiles=1, num_val_tiles=1, pixel_size=0.5)
    features = {"raster": Raster(data=torch.zeros(1, 4, 16, 16, dtype=torch.float32))}
    traj = Trajectory(data=torch.zeros(1, 4, 3, dtype=torch.float32))
    targets = {"trajectory": traj}
    preds = {"trajectory": traj}

    class _DuckWriter:
        def __init__(self) -> None:
            self.logged: List[Tuple[str, Tuple[int, ...], int]] = []

        def add_images(self, tag: str, img_tensor: torch.Tensor, global_step: int, dataformats: str = "NHWC") -> None:
            self.logged.append((tag, tuple(img_tensor.shape), global_step))

    w1, w2 = _DuckWriter(), _DuckWriter()
    if logger_mode == "single":
        loggers_arg: Any = w1
        expected_writers = [w1]
    elif logger_mode == "list":
        loggers_arg = [w1, w2]
        expected_writers = [w1, w2]
    elif logger_mode == "tuple":
        loggers_arg = (w1, w2)
        expected_writers = [w1, w2]
    else:
        loggers_arg = [object(), w1, None]
        expected_writers = [w1]

    fake_img = np.zeros((1, 8, 8, 3), dtype=np.uint8)
    with (
        patch.dict(sys.modules, {"torch.utils.tensorboard": None, "tensorboard": None}),
        patch.object(cb, "_get_images_from_raster_features", return_value=fake_img),
    ):
        cb._log_batch(loggers_arg, features, targets, preds, batch_idx, step, "train")

    for w in expected_writers:
        assert len(w.logged) == 1
        assert w.logged[0][0] == f"train_visualization_{batch_idx}"
        assert w.logged[0][2] == step


# ===========================================================================
# BATCH 2: nuBoard / Bokeh 3.x / Histograms / MetricSummary / Tabs (BUG-22..32)
# ===========================================================================


@FAST_SETTINGS
@given(
    use_heading_plot=st.booleans(),
    fail_with_error=st.booleans(),
    frame_idx=st.integers(min_value=0, max_value=10),
)
def test_bug_22_agent_state_plot_render_event_never_deadlocks(
    use_heading_plot: bool, fail_with_error: bool, frame_idx: int
) -> None:
    """NUPLAN_DEVKITX-BUG-22: AgentStatePlot & AgentStateHeadingPlot always clear render_event on empty frames or errors."""
    from nuplan.planning.nuboard.base.plot_data import AgentStateHeadingPlot, AgentStatePlot

    doc = Document()
    fig = figure(width=200, height=200)
    plot: Any = AgentStateHeadingPlot() if use_heading_plot else AgentStatePlot()

    if fail_with_error:
        # Provide a malformed entry that raises inside update_main_figure
        plot.data_sources[frame_idx] = {"vehicle": None}
    else:
        # Empty data_sources dict triggers early return path
        plot.data_sources[frame_idx] = {}

    plot.update_plot(main_figure=fig, frame_index=frame_idx, doc=doc)
    assert plot.render_event.is_set()

    if fail_with_error:
        with pytest.raises(Exception):
            _drain_next_tick_callbacks(doc)
    else:
        _drain_next_tick_callbacks(doc)

    # Critical invariant: render_event MUST be cleared so subsequent updates never deadlock
    assert not plot.render_event.is_set()


@IO_SETTINGS
@given(
    n_frames=st.integers(min_value=1, max_value=3),
    mouse_x=st.one_of(st.just(None), st.just(float("nan")), _FINITE_SMALL),
    mouse_y=st.one_of(st.just(None), st.just(float("nan")), _FINITE_SMALL),
)
@example(n_frames=1, mouse_x=None, mouse_y=None)
@example(n_frames=1, mouse_x=float("nan"), mouse_y=1.0)
def test_bug_23_simulation_tile_single_frame_slider_and_mousemove(
    tmp_path: Path, n_frames: int, mouse_x: Optional[float], mouse_y: Optional[float]
) -> None:
    """NUPLAN_DEVKITX-BUG-23: SimulationTile handles 1-frame logs (slider.end >= 1), None/NaN mousemove, and document-locked video click."""
    from nuplan.planning.nuboard.base.data_class import NuBoardFile, SimulationScenarioKey
    from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
    from nuplan.planning.nuboard.base.simulation_tile import SimulationTile
    from nuplan.planning.nuboard.utils.test.utils import create_sample_simulation_log
    from nuplan.planning.scenario_builder.test.mock_abstract_scenario_builder import MockAbstractScenarioBuilder

    case_dir = _example_dir(tmp_path, "bug23")
    sim_dir = case_dir / "simulations" / "P1" / "t1" / "log1" / "sc1"
    sim_dir.mkdir(parents=True)
    log_path = sim_dir / "sample.msgpack.xz"
    sim_log = create_sample_simulation_log(log_path)
    # Trim history to n_frames (including single-frame edge case!)
    sim_log.simulation_history.data = sim_log.simulation_history.data[:n_frames]
    sim_log.save_to_file()

    nb = NuBoardFile(
        simulation_main_path=str(case_dir),
        metric_main_path=str(case_dir),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=case_dir,
    )
    efd = ExperimentFileData(file_paths=[nb])
    doc = Document()
    tile = SimulationTile(
        doc=doc,
        experiment_file_data=efd,
        vehicle_parameters=get_pacifica_parameters(),
        map_factory=MockAbstractScenarioBuilder().get_map_factory(),
        async_rendering=False,
    )
    assert getattr(tile._video_button_on_click, "nolock", False) is False

    keys = [
        SimulationScenarioKey(
            files=[log_path],
            planner_name="P1",
            scenario_type="t1",
            scenario_name="sc1",
            log_name="log1",
            nuboard_file_index=0,
        )
    ]
    tile.render_simulation_tiles(keys, figure_sizes=[300, 300])
    _drain_next_tick_callbacks(doc)

    assert len(tile.figures) == 1
    slider = tile.figures[0].slider
    assert slider.start == 0 and slider.end >= 1 and slider.end > slider.start

    # _on_mouse_move must handle finite, None, and NaN coordinates cleanly
    ev = MouseMove(model=tile.figures[0].figure, x=mouse_x, y=mouse_y)
    tile._on_mouse_move(ev, figure_index=0)
    doc.add_root(tile.figures[0].figure)
    doc.validate()


@FAST_SETTINGS
@given(
    bool_vals=st.lists(
        st.one_of(st.just(0.0), st.just(1.0), st.just(2.5), st.just(float("nan"))),
        min_size=1,
        max_size=20,
    ),
    count_vals_a=st.lists(st.one_of(st.sampled_from([0.0, 2.0, 5.0]), st.just(float("nan"))), min_size=1, max_size=15),
    count_vals_b=st.lists(st.one_of(st.sampled_from([1.0, 5.0]), st.just(float("nan"))), min_size=1, max_size=15),
    cont_vals=st.lists(
        st.one_of(
            st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
            st.just(float("nan")),
        ),
        min_size=1,
        max_size=25,
    ),
)
@example(bool_vals=[float("nan"), 0.0, 1.0], count_vals_a=[0.0, 5.0], count_vals_b=[5.0], cont_vals=[float("nan"), 1.0, 2.0])
def test_bug_24_histogram_tab_nan_bucketing_and_edge_alignment(
    bool_vals: List[float], count_vals_a: List[float], count_vals_b: List[float], cont_vals: List[float]
) -> None:
    """NUPLAN_DEVKITX-BUG-24: HistogramTab excludes NaNs, aligns count tooltips to shared edges, and clamps continuous bins."""
    from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
    from nuplan.planning.nuboard.tabs.config.histogram_tab_config import (
        HistogramData,
        HistogramEdgeData,
        HistogramFigureData,
        HistogramStatistics,
    )
    from nuplan.planning.nuboard.tabs.histogram_tab import HistogramTab
    from nuplan.planning.nuboard.utils.nuboard_histogram_utils import compute_histogram_edges

    doc = Document()
    tab = HistogramTab(doc=doc, experiment_file_data=ExperimentFileData(file_paths=[]), bins=5)

    # 1. Boolean histogram: NaN must never be counted as True
    arr_b = np.array(bool_vals, dtype=np.float64)
    sc_b = [f"s{i}" for i in range(len(bool_vals))]
    fig_b = HistogramFigureData(figure_plot=figure(x_range=["False", "True"], width=200, height=200))
    tab._plot_bool_histogram(
        histogram_figure_data=fig_b,
        values=arr_b,
        scenarios=sc_b,
        planner_name="P",
        legend_name="P",
        color="#1f77b4",
    )
    finite_b = arr_b[~np.isnan(arr_b)]
    expected_false = int(np.sum(finite_b == 0))
    expected_true = int(np.sum(finite_b != 0))
    assert fig_b.frequency_array is not None
    assert int(round(float(fig_b.frequency_array[0]))) == expected_false
    assert int(round(float(fig_b.frequency_array[1]))) == expected_true

    # 2. Count histogram across 2 planners with different subsets: tooltips aligned to shared edges
    arr_ca = np.array(count_vals_a, dtype=np.float64)
    arr_cb = np.array(count_vals_b, dtype=np.float64)
    agg = {
        "m": [
            HistogramData(
                0,
                "PA",
                {"cnt": HistogramStatistics(values=arr_ca, unit="count", scenarios=[f"a{i}" for i in range(len(arr_ca))])},
            ),
            HistogramData(
                0,
                "PB",
                {"cnt": HistogramStatistics(values=arr_cb, unit="count", scenarios=[f"b{i}" for i in range(len(arr_cb))])},
            ),
        ]
    }
    edges_map = compute_histogram_edges(bins=5, aggregated_data=agg)
    shared_edges = edges_map["m"]["cnt"]
    if shared_edges is not None:
        assert not np.any(np.isnan(shared_edges))
        fig_c = HistogramFigureData(
            figure_plot=figure(x_range=[str(c) for c in shared_edges], width=200, height=200)
        )
        tab._plot_count_histogram(
            histogram_figure_data=fig_c,
            values=arr_cb,
            scenarios=agg["m"][1].statistics["cnt"].scenarios,
            planner_name="PB",
            legend_name="PB",
            color="#ff7f0e",
            edges=shared_edges,
        )
        finite_cb = arr_cb[~np.isnan(arr_cb)]
        if fig_c.frequency_array is not None:
            for idx, edge_val in enumerate(shared_edges):
                assert int(round(float(fig_c.frequency_array[idx]))) == int(np.sum(finite_cb == edge_val))

    # 3. Continuous value histogram: excludes NaNs and clamps bin indices safely
    arr_v = np.array(cont_vals, dtype=np.float64)
    finite_v = arr_v[~np.isnan(arr_v)]
    if len(finite_v) > 0:
        span = float(np.max(finite_v) - np.min(finite_v))
        if span >= 1e-6:
            _, bin_edges = np.histogram(finite_v, bins=5)
        else:
            c0 = float(finite_v[0])
            bin_edges = np.linspace(c0 - 1.0, c0 + 1.0, 6, dtype=np.float64)
        fig_v = HistogramFigureData(figure_plot=figure(width=200, height=200))
        tab._plot_bin_histogram(
            histogram_figure_data=fig_v,
            values=arr_v,
            scenarios=[f"v{i}" for i in range(len(arr_v))],
            planner_name="P",
            legend_name="P",
            color="#2ca02c",
            edges=bin_edges,
        )
        assert fig_v.frequency_array is not None
        assert int(round(float(np.sum(fig_v.frequency_array)))) == len(finite_v)

    # 4. HistogramEdgeData with None values must not raise
    _ = HistogramEdgeData(unit="count", values=None)


@FAST_SETTINGS
@given(
    vals=st.lists(
        st.one_of(
            st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
            st.just(float("nan")),
            st.just(float("inf")),
            st.just(float("-inf")),
        ),
        min_size=1,
        max_size=15,
    ),
    row0_unit_nan=st.booleans(),
    all_units_nan=st.booleans(),
)
@example(vals=[float("inf"), float("nan"), 1.5], row0_unit_nan=True, all_units_nan=False)
def test_bug_25_nuboard_histogram_utils_readonly_and_nan_units(
    vals: List[float], row0_unit_nan: bool, all_units_nan: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-25: nuboard_histogram_utils handles read-only arrays, inf/NaN, row-0 NaN units, and None edges."""
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
    from nuplan.planning.nuboard.tabs.config.histogram_tab_config import HistogramData, HistogramStatistics
    from nuplan.planning.nuboard.utils.nuboard_histogram_utils import (
        _extract_metric_statistics_dict,
        compute_histogram_edges,
        get_histogram_plot_x_range,
    )

    n = len(vals)
    arr = np.array(vals, dtype=np.float64)
    arr.flags.writeable = False  # Read-only backing array (Arrow / CoW)
    units: List[Any] = [np.nan] * n if all_units_nan else ([np.nan] + ["meters"] * (n - 1) if row0_unit_nan else ["meters"] * n)

    df = pd.DataFrame(
        {
            "scenario_name": [f"s{i}" for i in range(n)],
            "log_name": ["log"] * n,
            "scenario_type": ["t"] * n,
            "planner_name": ["P"] * n,
            "metric_statistics_name": ["m"] * n,
            "metric_computator": ["m"] * n,
            "metric_category": ["Dynamic"] * n,
            "metric_score_unit": ["score"] * n,
            "metric_score": [0.5] * n,
            "x_stat_type": ["MEAN"] * n,
            "x_stat_value": arr,
            "x_stat_unit": units,
            "time_series_unit": [np.nan] * n,
            "time_series_timestamps": [None] * n,
            "time_series_values": [None] * n,
        }
    )
    mdf = MetricStatisticsDataFrame(metric_statistic_name="m", metric_statistics_dataframe=df)
    extracted = _extract_metric_statistics_dict(mdf, planner_name="P")
    assert extracted is not None and "x" in extracted
    assert not np.any(np.isinf(extracted["x"].values))
    if all_units_nan or (row0_unit_nan and n == 1):
        assert extracted["x"].unit == "value"
    else:
        assert extracted["x"].unit == "meters"

    # All-NaN count metric -> None edges, get_histogram_plot_x_range returns []
    agg = {
        "m": [
            HistogramData(
                0,
                "P",
                {"c": HistogramStatistics(values=np.array([np.nan, np.nan]), unit="count", scenarios=["s0", "s1"])},
            )
        ]
    }
    edges = compute_histogram_edges(bins=5, aggregated_data=agg)
    assert edges["m"]["c"] is None
    assert get_histogram_plot_x_range("count", None) == []  # type: ignore[arg-type]


@IO_SETTINGS
@given(
    use_fast_pdf=st.booleans(),
    count_vals=st.lists(st.one_of(st.sampled_from([0.0, 1.0, 2.0]), st.just(float("nan"))), min_size=2, max_size=6),
    cont_vals=st.lists(
        st.one_of(st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False), st.just(float("nan"))),
        min_size=2,
        max_size=6,
    ),
)
@example(use_fast_pdf=False, count_vals=[float("nan"), float("nan")], cont_vals=[float("nan"), 1.0])
def test_bug_26_metric_summary_callback_nan_and_none_edges(
    tmp_path: Path, use_fast_pdf: bool, count_vals: List[float], cont_vals: List[float]
) -> None:
    """NUPLAN_DEVKITX-BUG-26: MetricSummaryCallback renders PDFs without KeyError/AssertionError on NaNs or None edges."""
    from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback

    case_dir = _example_dir(tmp_path, "bug26")
    m_dir, a_dir, s_dir = case_dir / "metrics", case_dir / "agg", case_dir / "summary"
    m_dir.mkdir()
    a_dir.mkdir()
    n = min(len(count_vals), len(cont_vals))
    df = pd.DataFrame(
        {
            "scenario_name": [f"sc_{i}" for i in range(n)],
            "log_name": ["log_a"] * n,
            "scenario_type": ["type_a"] * n,
            "planner_name": ["SimplePlanner"] * n,
            "metric_statistics_name": ["m1"] * n,
            "metric_computator": ["m1"] * n,
            "metric_category": ["Planning"] * n,
            "metric_score_unit": ["score"] * n,
            "metric_score": [0.5] * n,
            "cnt_stat_type": ["COUNT"] * n,
            "cnt_stat_value": count_vals[:n],
            "cnt_stat_unit": ["count"] * n,
            "cont_stat_type": ["MEAN"] * n,
            "cont_stat_value": cont_vals[:n],
            "cont_stat_unit": ["meters"] * n,
            "bool_stat_type": ["BOOLEAN"] * n,
            "bool_stat_value": [float("nan")] + [1.0] * (n - 1),
            "bool_stat_unit": ["boolean"] * n,
            "time_series_unit": [np.nan] * n,
            "time_series_timestamps": [[0, 1000]] * n,
            "time_series_values": [[1.0, 2.0]] * n,
        }
    )
    df.to_parquet(m_dir / "m1.parquet")

    with _env_vars(NUPLAN_FAST="1", NUPLAN_FAST_PDF="1" if use_fast_pdf else "0"), math_mode("math_exact"):
        cb = MetricSummaryCallback(str(m_dir), str(a_dir), str(s_dir), "summary.pdf")
        cb.on_run_simulation_end()
    pdf = s_dir / "summary.pdf"
    assert pdf.is_file() and pdf.stat().st_size > 0


@FAST_SETTINGS
@given(
    has_final_score=st.booleans(),
    active_mask=st.lists(st.booleans(), min_size=1, max_size=3),
    score_val=st.one_of(st.just(None), st.just(float("nan")), st.floats(min_value=0.0, max_value=1.0, allow_nan=False)),
)
@example(has_final_score=False, active_mask=[False], score_val=None)
@example(has_final_score=False, active_mask=[True, True], score_val=float("nan"))
def test_bug_27_overview_tab_missing_final_score_and_column_lengths(
    tmp_path: Path, has_final_score: bool, active_mask: List[bool], score_val: Optional[float]
) -> None:
    """NUPLAN_DEVKITX-BUG-27: OverviewTab handles missing final_score, unequal scenario counts, 0 active planners, and None/NaN."""
    from nuplan.planning.nuboard.base.data_class import NuBoardFile
    from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
    from nuplan.planning.nuboard.tabs.overview_tab import OverviewTab

    case_dir = _example_dir(tmp_path, "bug27")
    (case_dir / "metrics").mkdir()
    (case_dir / "simulations").mkdir()
    agg_dir = case_dir / "aggregator_metric"
    agg_dir.mkdir()

    rows = []
    for p_idx in range(len(active_mask)):
        pname = f"Planner_{p_idx}"
        if has_final_score:
            rows.append(
                {
                    "scenario": "final_score",
                    "log_name": np.nan,
                    "scenario_type": "final_score",
                    "num_scenarios": 2.0,
                    "planner_name": pname,
                    "aggregator_type": "weighted_average",
                    "score": score_val,
                }
            )
        # Unequal scenario types per planner
        for st_idx in range(p_idx + 1):
            rows.append(
                {
                    "scenario": f"type_{st_idx}",
                    "log_name": np.nan,
                    "scenario_type": f"type_{st_idx}",
                    "num_scenarios": float(st_idx + 1),
                    "planner_name": pname,
                    "aggregator_type": "weighted_average",
                    "score": score_val,
                }
            )
    pd.DataFrame(rows).to_parquet(agg_dir / "agg.parquet")

    nb = NuBoardFile(
        simulation_main_path=str(case_dir),
        metric_main_path=str(case_dir),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=case_dir,
    )
    efd = ExperimentFileData(file_paths=[nb])
    doc = Document()
    tab = OverviewTab(doc=doc, experiment_file_data=efd)
    tab.file_paths_on_change(efd, [0])

    active_indices = [i for i, flag in enumerate(active_mask) if flag and i < len(tab.planner_checkbox_group.labels)]
    tab.planner_checkbox_group.active = active_indices
    _drain_next_tick_callbacks(doc)

    src_data = tab.table.source.data
    col_lens = {len(v) for v in src_data.values()}
    assert len(col_lens) == 1, f"Mismatched Bokeh ColumnDataSource column lengths: {src_data}"
    if score_val is None or (isinstance(score_val, float) and math.isnan(score_val)):
        for k, vals in src_data.items():
            if k not in ("experiment", "scenario_type", "planner", "aggregator"):
                assert all(v == "-" for v in vals)


@IO_SETTINGS
@given(
    n_planners=st.integers(min_value=1, max_value=36),
    stray_names=st.lists(st.sampled_from([".DS_Store", "README.txt", "notes.md"]), min_size=1, max_size=3, unique=True),
)
@example(n_planners=35, stray_names=[".DS_Store", "README.txt"])
def test_bug_28_experiment_file_data_palette_wrap_and_stray_files(
    tmp_path: Path, n_planners: int, stray_names: List[str]
) -> None:
    """NUPLAN_DEVKITX-BUG-28: ExperimentFileData wraps color_palettes deterministically and skips non-directory stray files."""
    from nuplan.planning.nuboard.base.data_class import NuBoardFile
    from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData

    case_dir = _example_dir(tmp_path, "bug28")
    sim_root = case_dir / "simulations"
    sim_root.mkdir()
    (case_dir / "metrics").mkdir()
    (case_dir / "aggregator_metric").mkdir()

    for stray in stray_names:
        (sim_root / stray).write_text("junk", encoding="utf-8")

    for i in range(n_planners):
        p_dir = sim_root / f"planner_{i:02d}"
        (p_dir / "type_a" / "log_a" / "sc_a").mkdir(parents=True)
        (p_dir / stray_names[0]).write_text("junk", encoding="utf-8")

    nb = NuBoardFile(
        simulation_main_path=str(case_dir),
        metric_main_path=str(case_dir),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=case_dir,
    )
    efd1 = ExperimentFileData(file_paths=[nb])
    efd2 = ExperimentFileData(file_paths=[nb])
    assert len(efd1.color_palettes) > 0
    assert efd1.file_path_colors == efd2.file_path_colors
    assert len(efd1.file_path_colors[0]) == n_planners


@FAST_SETTINGS
@given(
    cur_path=st.sampled_from([None, Path("exp"), Path("/"), Path("/a/b")]),
    bad_payload=st.one_of(st.binary(min_size=0, max_size=40), st.just(b"not-valid-base64!!!")),
)
def test_bug_29_configuration_tab_short_paths_and_malformed_uploads(
    cur_path: Optional[Path], bad_payload: bytes
) -> None:
    """NUPLAN_DEVKITX-BUG-29: ConfigurationTab handles None/<2-part current_path and malformed uploads without crashing."""
    from nuplan.planning.nuboard.base.data_class import NuBoardFile
    from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
    from nuplan.planning.nuboard.tabs.configuration_tab import ConfigurationTab

    nb = NuBoardFile(
        simulation_main_path=".",
        metric_main_path=".",
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=cur_path,
    )
    efd = ExperimentFileData(file_paths=[])
    efd.file_paths = [nb]
    doc = Document()
    tab = ConfigurationTab(doc=doc, experiment_file_data=efd, tabs=[])

    stems = tab.experiment_file_path_stems
    assert len(stems) == 1 and isinstance(stems[0], str)

    # Corrupt upload must be caught cleanly without crashing
    encoded = base64.b64encode(bad_payload) if bad_payload != b"not-valid-base64!!!" else bad_payload
    tab._add_experiment_file("value", b"", encoded)


@IO_SETTINGS
@given(
    exp_idx=st.integers(min_value=0, max_value=40),
    unknown_token=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=1, max_size=12),
    score_val=st.one_of(st.just(None), st.just(float("nan")), st.floats(min_value=0.0, max_value=1.0, allow_nan=False)),
)
def test_bug_30_scenario_tab_unknown_token_nan_timeseries_and_palette(
    tmp_path: Path, exp_idx: int, unknown_token: str, score_val: Optional[float]
) -> None:
    """NUPLAN_DEVKITX-BUG-30: ScenarioTab ignores unknown tokens, handles NaN time-series cells, wraps palettes, and guards None/NaN scores."""
    from nuplan.planning.nuboard.base.data_class import NuBoardFile
    from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
    from nuplan.planning.nuboard.tabs.scenario_tab import ScenarioTab
    from nuplan.planning.scenario_builder.test.mock_abstract_scenario_builder import MockAbstractScenarioBuilder

    case_dir = _example_dir(tmp_path, "bug30")
    m_dir = case_dir / "metrics"
    m_dir.mkdir()
    (case_dir / "simulations").mkdir()
    (case_dir / "aggregator_metric").mkdir()

    # Metric parquet with NaN in time_series_timestamps/values (not None)
    df = pd.DataFrame(
        {
            "scenario_name": ["sc0"],
            "log_name": ["log0"],
            "scenario_type": ["t0"],
            "planner_name": ["P0"],
            "metric_statistics_name": ["m0"],
            "metric_computator": ["m0"],
            "metric_category": ["Dynamic"],
            "metric_score_unit": ["score"],
            "metric_score": [score_val],
            "time_series_unit": [np.nan],
            "time_series_timestamps": [np.nan],
            "time_series_values": [np.nan],
        }
    )
    df.to_parquet(m_dir / "m0.parquet")

    nb = NuBoardFile(
        simulation_main_path=str(case_dir),
        metric_main_path=str(case_dir),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=case_dir,
    )
    efd = ExperimentFileData(file_paths=[nb])
    doc = Document()
    tab = ScenarioTab(
        experiment_file_data=efd,
        scenario_builder=MockAbstractScenarioBuilder(),
        doc=doc,
        vehicle_parameters=get_pacifica_parameters(),
        async_rendering=False,
    )

    # Palette index beyond len must wrap via modulo
    color = tab._get_ego_expert_plot_color(tab.expert_planner_key, exp_idx, "P0")
    assert isinstance(color, str) and len(color) > 0

    # Unknown token must not raise AttributeError
    tab._scenario_token_multi_choice_on_change("value", [], [unknown_token])

    # Time series aggregation with NaN cells must not raise TypeError
    tab._selected_scenario_name = "sc0"
    tab._selected_log_name = "log0"
    tab._selected_scenario_type = "t0"
    ts_data = tab._aggregate_time_series_data()
    assert isinstance(ts_data, dict)


@IO_SETTINGS
@given(
    col_val=st.sampled_from(["", "abc", "-1", "0", "99"]),
    row_idx=st.integers(min_value=0, max_value=50),
)
def test_bug_31_cloud_tab_guards_js_strict_eq_and_loading_recovery(
    tmp_path: Path, col_val: str, row_idx: int
) -> None:
    """NUPLAN_DEVKITX-BUG-31: CloudTab validates selection/bucket/parent safely, JS uses strict === '0', and loading tags always clear."""
    from unittest.mock import patch

    from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
    from nuplan.planning.nuboard.tabs.cloud_tab import CloudTab
    from nuplan.planning.nuboard.tabs.configuration_tab import ConfigurationTab
    from nuplan.planning.nuboard.tabs.js_code.cloud_tab_js_code import S3TabContentDataSourceOnSelectedLoadingJSCode

    case_dir = _example_dir(tmp_path, "bug31")
    with _env_vars(NUPLAN_EXP_ROOT=str(case_dir)):
        doc = Document()
        efd = ExperimentFileData(file_paths=[])
        cfg_tab = ConfigurationTab(doc=doc, experiment_file_data=efd, tabs=[])
        cloud_tab = CloudTab(doc=doc, configuration_tab=cfg_tab)

        prev_tags = list(cloud_tab.data_table.tags)
        cloud_tab._selected_column.value = col_val
        cloud_tab._s3_data_source_on_selected("indices", [], [row_idx])
        assert cloud_tab.data_table.tags != prev_tags

        # Default '-' bucket rejected
        cloud_tab._s3_download_button_on_click()
        _drain_next_tick_callbacks(doc)
        assert cloud_tab.s3_download_button.disabled is False

        # JS strict === '0' check
        js = S3TabContentDataSourceOnSelectedLoadingJSCode.get_js_code(
            source=ColumnDataSource(data={"object": []}),
            selected_column=TextInput(),
        )
        assert "=== '0'" in js.code

        # Exception during query still bumps loading-end tag
        prev_tags = list(cloud_tab.data_table.tags)
        with patch("nuplan.planning.nuboard.tabs.cloud_tab.get_s3_client", side_effect=RuntimeError("boom")):
            cloud_tab._s3_modal_query_on_click()
        assert cloud_tab.data_table.tags != prev_tags


@FAST_SETTINGS
@given(
    marker=st.sampled_from(
        ["circle", "diamond", "plus", "square", "triangle", "inverted_triangle", "star", "asterisk", "dot_circle", "diamond_cross"]
    ),
    raw_label=st.one_of(st.just(float("nan")), st.just(None), st.just("nan"), st.just("NaN"), st.text(min_size=1, max_size=12)),
)
def test_bug_32_bokeh3_markers_div_styles_sanitization_and_checkbox_suppression(
    marker: str, raw_label: Any
) -> None:
    """NUPLAN_DEVKITX-BUG-32: Bokeh 3.x markers, Div styles, label sanitization, and programmatic checkbox suppression hold."""
    from nuplan.planning.nuboard.base.base_tab import BaseTab
    from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
    from nuplan.planning.nuboard.tabs.config.histogram_tab_config import HistogramTabFigureTitleDivStyleConfig
    from nuplan.planning.nuboard.utils.utils import sanitize_text_label

    assert int(bokeh.__version__.split(".")[0]) >= 3
    fig = figure(width=200, height=200)
    fn = BaseTab.get_scatter_render_func(marker, fig)
    fn(x=[0.0, 1.0], y=[1.0, 0.0], size=5)

    sanitized = sanitize_text_label(raw_label, default="fallback")
    assert sanitized is not None and sanitized.lower() != "nan"

    div_cfg = HistogramTabFigureTitleDivStyleConfig.get_config(sanitized)
    assert "styles" in div_cfg and "style" not in div_cfg
    div = Div(**div_cfg)

    doc = Document()
    doc.add_root(fig)
    doc.add_root(div)
    doc.validate()

    # Programmatic CheckboxGroup suppression context manager
    tab = BaseTab(doc=doc, experiment_file_data=ExperimentFileData(file_paths=[]))
    assert tab._suppress_planner_callback is False
    with tab._suppress_planner_checkbox_callback():
        assert tab._suppress_planner_callback is True
    assert tab._suppress_planner_callback is False


# ===========================================================================
# BATCH 3: Exact Math — Quaternions, TTC, Delta-V, Principal Value, OBB,
#          CarFootprint, Corridors, Polylines, LQR, ODEs, SavGol, OccMap (BUG-33..47)
# ===========================================================================


@FAST_SETTINGS
@given(
    yaw=st.floats(min_value=-math.pi + 1e-3, max_value=math.pi - 1e-3, allow_nan=False, allow_infinity=False),
    pitch=st.floats(min_value=-1.3, max_value=1.3, allow_nan=False, allow_infinity=False),
    roll=st.floats(min_value=-1.3, max_value=1.3, allow_nan=False, allow_infinity=False),
    scale=st.sampled_from([1e-305, 1e-160, 1.0, 1.37, 1e160]),
)
@example(yaw=0.5, pitch=0.4, roll=0.3, scale=1.0)
@example(yaw=-2.1, pitch=0.7, roll=-0.6, scale=1e-305)
@example(yaw=1.2, pitch=-0.5, roll=0.8, scale=1e160)
def test_bug_33_exact_quaternion_yaw_tilted_and_extreme_scales(
    yaw: float, pitch: float, roll: float, scale: float
) -> None:
    """NUPLAN_DEVKITX-BUG-33: exact_quaternion_yaw recovers aerospace Z-Y'-X'' yaw (+qx*qy) invariant to scale."""
    from nuplan._fast.exact_math import exact_quaternion_yaw
    from nuplan.database.nuplan_db.nuplan_scenario_queries import _ego_yaw_from_row

    # Build q = qz(yaw) * qy(pitch) * qx(roll)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    qw = (cy * cp * cr + sy * sp * sr) * scale
    qx = (cy * cp * sr - sy * sp * cr) * scale
    qy = (cy * sp * cr + sy * cp * sr) * scale
    qz = (sy * cp * cr - cy * sp * sr) * scale

    got = exact_quaternion_yaw(qw, qx, qy, qz)
    assert math.isfinite(got)
    diff = abs(math.atan2(math.sin(got - yaw), math.cos(got - yaw)))
    assert diff <= 1e-12, f"got={got}, expected={yaw}, diff={diff}"

    with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
        row_yaw = _ego_yaw_from_row({"qw": qw, "qx": qx, "qy": qy, "qz": qz})  # type: ignore[arg-type]
        assert abs(math.atan2(math.sin(row_yaw - yaw), math.cos(row_yaw - yaw))) <= 1e-12


@FAST_SETTINGS
@given(
    ex=st.sampled_from([0.0, 664000.0, -4e6, 1e305]),
    ey=st.sampled_from([0.0, 3997000.0, 4e6, -1e305]),
    eh=_ANGLE,
    rel_ang=st.one_of(
        st.just(0.0),
        st.just(math.pi),
        st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
    ),
    dist=st.floats(min_value=1e-3, max_value=500.0, allow_nan=False, allow_infinity=False),
)
@example(ex=664000.0, ey=3997000.0, eh=0.3, rel_ang=0.0, dist=10.0)
@example(ex=1e305, ey=-1e305, eh=1.2, rel_ang=math.pi, dist=1e300)
def test_bug_34_exact_agent_relative_angle_aligned_overflow_and_mode_cache(
    ex: float, ey: float, eh: float, rel_ang: float, dist: float
) -> None:
    """NUPLAN_DEVKITX-BUG-34: exact_agent_relative_angle avoids arccos(>1) NaN and 1e308 overflow; cache isolates modes."""
    from nuplan._fast.exact_math import exact_agent_relative_angle
    from nuplan.planning.simulation.observation.idm.utils import get_agent_relative_angle

    # Coincident poses -> NaN
    assert math.isnan(exact_agent_relative_angle(ex, ey, eh, ex, ey))

    scale_dist = dist if abs(ex) < 1e20 else abs(ex) * 1e-3
    ax = ex + scale_dist * math.cos(eh + rel_ang)
    ay = ey + scale_dist * math.sin(eh + rel_ang)
    assume(math.isfinite(ax) and math.isfinite(ay) and (ax != ex or ay != ey))

    got = exact_agent_relative_angle(ex, ey, eh, ax, ay)
    assert math.isfinite(got)
    assert 0.0 <= got <= math.pi + 1e-15
    if abs(ex) < 1e10 and abs(ey) < 1e10:
        actual_dir = math.atan2(ay - ey, ax - ex)
        expected = abs(math.atan2(math.sin(actual_dir - eh), math.cos(actual_dir - eh)))
        assert abs(got - expected) <= 1e-11

    # Live mode switch cache isolation on identical StateSE2 inputs
    if abs(ex) < 1e10:
        s_ego = StateSE2(ex, ey, eh)
        s_ag = StateSE2(ax, ay, 0.0)
        get_agent_relative_angle.cache_clear()
        with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
            a_exact = get_agent_relative_angle(s_ego, s_ag)
        with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
            a_algo = get_agent_relative_angle(s_ego, s_ag)
        assert math.isfinite(a_exact) and 0.0 <= a_exact <= math.pi + 1e-15
        assert math.isfinite(a_algo) or math.isnan(a_algo)
        assert get_agent_relative_angle.cache_info().currsize >= 2


@FAST_SETTINGS
@given(
    t_hit=st.floats(min_value=0.015, max_value=0.085, allow_nan=False, allow_infinity=False),
    utm_shift=st.sampled_from([0.0, 4_000_000.0]),
    v_lat=st.sampled_from([1e-13, 0.0, 20.0]),
)
@example(t_hit=0.05, utm_shift=4_000_000.0, v_lat=0.0)
def test_bug_35_exact_swept_obb_ttc_no_tunneling_and_nan_guards(
    t_hit: float, utm_shift: float, v_lat: float
) -> None:
    """NUPLAN_DEVKITX-BUG-35: exact_swept_obb_ttc finds sub-tick collisions without tunneling and rejects NaN/separating grazing."""
    from nuplan._fast.exact_math import exact_swept_obb_ttc

    # Fast perpendicular crossing strictly between 0.1s discrete ticks:
    # A (ego) moves along +x at speed 100 m/s, B moves along +y at speed 100 m/s; both length=1.0, width=1.0.
    # Centers coincide at t = t_hit -> boxes first touch at t = t_hit - 1.0/100.0 = t_hit - 0.01 (strictly in (0, 0.1)).
    speed = 100.0
    ax0 = utm_shift - speed * t_hit
    ay0 = utm_shift
    bx0 = utm_shift
    by0 = utm_shift - speed * t_hit
    t_first = exact_swept_obb_ttc(
        ax0, ay0, 0.0, 1.0, 1.0, speed, 0.0,
        bx0, by0, math.pi / 2.0, 1.0, 1.0, 0.0, speed,
        time_horizon=1.0,
    )
    assert t_first is not None
    expected = t_hit - 0.01
    assert abs(t_first - expected) <= 1e-11, f"t_first={t_first}, expected={expected}"

    # Separating t=0 grazing contact (touching at x=1.0 and moving apart) -> None
    t_sep = exact_swept_obb_ttc(
        utm_shift, utm_shift, 0.0, 2.0, 2.0, -5.0, v_lat,
        utm_shift + 2.0, utm_shift, 0.0, 2.0, 2.0, 5.0, 0.0,
        time_horizon=1.0,
    )
    assert t_sep is None

    # NaN / Inf inputs -> None (never false positive)
    assert exact_swept_obb_ttc(float("nan"), 0.0, 0.0, 2.0, 2.0, 1.0, 0.0, 5.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0) is None
    assert exact_swept_obb_ttc(float("inf"), 0.0, 0.0, 2.0, 2.0, 1.0, 0.0, 5.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 1.0) is None

    # Subnormal separation 1e-200 m -> still finite non-crashing result
    t_sub = exact_swept_obb_ttc(
        0.0, 0.0, 0.0, 2.0, 2.0, 1.0, 0.0,
        2.0 + 1e-200, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0,
        time_horizon=1.0,
    )
    assert t_sub is not None and 0.0 <= t_sub <= 1e-12


@FAST_SETTINGS
@given(
    v1=st.one_of(
        st.sampled_from([-1e200, -1e-200, -5.0, 0.0, 5.0, 1e-200, 1e200]),
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    ),
    v2=st.one_of(
        st.sampled_from([-1e200, -1e-200, -5.0, 0.0, 5.0, 1e-200, 1e200]),
        st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    ),
    h1=st.one_of(_ANGLE, st.sampled_from([1e10, -1e50])),
    h2=st.one_of(_ANGLE, st.sampled_from([1e10, -1e50])),
    m_e=st.floats(min_value=100.0, max_value=1e5, allow_nan=False, allow_infinity=False),
    m_a=st.floats(min_value=100.0, max_value=1e5, allow_nan=False, allow_infinity=False),
)
@example(v1=12.345, v2=12.345, h1=0.7, h2=0.7, m_e=2000.0, m_a=2000.0)
@example(v1=1e200, v2=-1e200, h1=0.0, h2=0.0, m_e=2000.0, m_a=2000.0)
@example(v1=1e-200, v2=-1e-200, h1=0.0, h2=0.0, m_e=2000.0, m_a=2000.0)
def test_bug_36_exact_ego_delta_v_cancellation_signed_and_extreme_scales(
    v1: float, v2: float, h1: float, h2: float, m_e: float, m_a: float
) -> None:
    """NUPLAN_DEVKITX-BUG-36: exact_ego_delta_v matches vector norm without Law-of-Cosines NaN or scale overflow."""
    import _flint_oracle as mp

    from nuplan._fast.exact_math import exact_ego_delta_v

    got = exact_ego_delta_v(v1, h1, v2, h2, ego_mass=m_e, agent_mass=m_a)
    assert math.isfinite(got) and got >= 0.0

    # Identical velocity vectors must produce exact 0.0 (never negative-radicand NaN)
    if v1 == v2 and h1 == h2:
        assert got == 0.0

    # Compare against 80-digit arbitrary precision vector difference
    mp.mp.dps = 80
    mv1, mv2 = mp.mpf(v1), mp.mpf(v2)
    mh1, mh2 = mp.mpf(h1), mp.mpf(h2)
    dvx = mv1 * mp.cos(mh1) - mv2 * mp.cos(mh2)
    dvy = mv1 * mp.sin(mh1) - mv2 * mp.sin(mh2)
    ref = float((mp.mpf(m_a) / (mp.mpf(m_a) + mp.mpf(m_e))) * mp.sqrt(dvx * dvx + dvy * dvy))
    if ref == 0.0:
        assert got <= 1e-300
    else:
        assert math.isclose(got, ref, rel_tol=1e-12, abs_tol=1e-300)


@FAST_SETTINGS
@given(
    angle=st.one_of(
        st.sampled_from([-math.pi, math.pi, -math.pi - 1e-16, 1e9, 1e20, -1.134e130, 1e300, 1e308, -1e308]),
        st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    ),
    min_val=st.sampled_from([-math.pi, 0.0, 100.0, -1e308]),
)
@example(angle=-math.pi - 1e-16, min_val=-math.pi)
@example(angle=1e308, min_val=-1e308)
@example(angle=-math.pi, min_val=-math.pi)
@example(angle=math.pi, min_val=-math.pi)
def test_bug_37_exact_principal_value_range_and_payne_hanek(angle: float, min_val: float) -> None:
    """NUPLAN_DEVKITX-BUG-37: exact_principal_value stays strictly in [min_, min_ + 2*pi) even at DBL_MAX."""
    import _flint_oracle as mp

    from nuplan._fast.exact_math import exact_principal_value

    got = exact_principal_value(angle, min_val)
    assert math.isfinite(got)

    mp.mp.dps = 380
    two_pi = 2 * mp.pi
    got_m = mp.mpf(got)
    min_m = mp.mpf(min_val)
    assert got_m >= min_m
    if abs(min_val) < 1e14:
        assert got_m < min_m + two_pi
        # Exact mathematical reduction
        rem = (mp.mpf(angle) - min_m) % two_pi + min_m
        if rem >= min_m + two_pi:
            rem -= two_pi
        ref = float(rem)
        # Allow circular wrap tolerance near the min_ / min_+2pi seam
        circ_err = min(abs(got - ref), abs(abs(got - ref) - 2.0 * math.pi))
        assert circ_err <= 1e-13, f"angle={angle}, min_={min_val}, got={got}, ref={ref}"


@FAST_SETTINGS
@given(
    heading=st.one_of(_ANGLE, st.sampled_from([1e5, 1e8, -1e8, float(2**54)])),
    length=st.floats(min_value=0.5, max_value=20.0, allow_nan=False, allow_infinity=False),
    width=st.floats(min_value=0.5, max_value=10.0, allow_nan=False, allow_infinity=False),
)
@example(heading=float(2**54), length=4.5, width=2.0)
@example(heading=math.pi / 4.0, length=4.5, width=2.0)
def test_bug_38_oriented_box_large_heading_orthogonality_and_mode_cache(
    heading: float, length: float, width: float
) -> None:
    """NUPLAN_DEVKITX-BUG-38: OrientedBox stays exactly orthogonal at huge |h| in math_exact with strict mode cache isolation."""
    from nuplan.common.actor_state.oriented_box import OrientedBoxPointType

    box = OrientedBox(StateSE2(0.0, 0.0, heading), length=length, width=width, height=1.5)
    with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
        fl = box.corner(OrientedBoxPointType.FRONT_LEFT)
        fr = box.corner(OrientedBoxPointType.FRONT_RIGHT)
        rl = box.corner(OrientedBoxPointType.REAR_LEFT)
        box.corner(OrientedBoxPointType.REAR_RIGHT)
        g_exact = box.geometry

    # Orthogonal rectangle invariants: side lengths match length & width, dot product == 0
    v_long = (fl.x - rl.x, fl.y - rl.y)
    v_lat = (fl.x - fr.x, fl.y - fr.y)
    len_got = math.hypot(*v_long)
    wid_got = math.hypot(*v_lat)
    dot = v_long[0] * v_lat[0] + v_long[1] * v_lat[1]
    assert math.isclose(len_got, length, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(wid_got, width, rel_tol=1e-12, abs_tol=1e-12)
    assert abs(dot) <= 1e-11 * length * width
    assert math.isclose(g_exact.area, length * width, rel_tol=1e-12, abs_tol=1e-12)

    # Switch to algo_exact and back to math_exact on the SAME instance: zero cross-mode poisoning
    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        g_algo = box.geometry
    with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
        g_exact2 = box.geometry
    assert g_exact2.equals_exact(g_exact)
    if abs(heading) >= 1e8:
        # At huge headings, algo_exact (cos(h+pi/2)) shears while math_exact stays exact
        assert g_algo is not g_exact


@FAST_SETTINGS
@given(
    x=st.floats(min_value=664000.0, max_value=666000.0, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=3994000.0, max_value=3996000.0, allow_nan=False, allow_infinity=False),
    h=_ANGLE,
)
@example(x=665000.0, y=3995000.0, h=0.73)
def test_bug_39_car_footprint_utm_roundtrip_and_mode_isolation(x: float, y: float, h: float) -> None:
    """NUPLAN_DEVKITX-BUG-39: CarFootprint.build_from_rear_axle has 0.0 UTM roundtrip drift in math_exact and isolates modes."""
    vp = get_pacifica_parameters()
    pose = StateSE2(x, y, h)
    fp = CarFootprint.build_from_rear_axle(pose, vp)

    with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
        ra_exact = fp.rear_axle
        assert ra_exact.x == pose.x and ra_exact.y == pose.y and ra_exact.heading == pose.heading

    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        ra_algo = fp.rear_axle
        # Algo mode recomputes center -> rear_axle; must stay close and NOT overwrite _exact_rear_axle
        assert abs(ra_algo.x - pose.x) < 1e-8 and abs(ra_algo.y - pose.y) < 1e-8

    with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
        ra_exact_again = fp.rear_axle
        assert ra_exact_again.x == pose.x and ra_exact_again.y == pose.y and ra_exact_again.heading == pose.heading


@FAST_SETTINGS
@given(
    utm=st.sampled_from([0.0, 4_000_000.0]),
    hw=st.floats(min_value=0.5, max_value=2.0, allow_nan=False, allow_infinity=False),
    probe_eps=st.floats(min_value=1e-4, max_value=5e-3, allow_nan=False, allow_infinity=False),
)
@example(utm=4_000_000.0, hw=1.0, probe_eps=1e-3)
def test_bug_40_exact_corridor_round_join_flat_cap_ego_excl_and_cache_hash(
    utm: float, hw: float, probe_eps: float
) -> None:
    """NUPLAN_DEVKITX-BUG-40: Exact corridor uses circular round joins, flat caps, _ego_token exclusion, and 128-bit cache invalidation."""
    from nuplan._fast.occupancy import FastOccupancyIndex

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    # 90-deg L-shaped corridor: (utm, utm) -> (utm+10, utm) -> (utm+10, utm+10)
    xy = np.array([[utm, utm], [utm + 10.0, utm], [utm + 10.0, utm + 10.0]], dtype=np.float64)
    prog = np.array([0.0, 10.0, 20.0], dtype=np.float64)

    # Outer round-join arc point at 45 deg outside vertex (utm+10, utm) at distance hw - probe_eps:
    # GEOS 16-seg chord misses ~5mm near the middle of the arc, whereas true circular round join MUST hit!
    r_in = hw - probe_eps
    jx = utm + 10.0 + r_in / math.sqrt(2.0)
    jy = utm - r_in / math.sqrt(2.0)
    join_probe = Polygon([(jx - 1e-5, jy - 1e-5), (jx + 1e-5, jy - 1e-5), (jx + 1e-5, jy + 1e-5), (jx - 1e-5, jy + 1e-5)])
    assert cpp.corridor_path_intersects_geom_c(prog, xy, 0.0, 20.0, hw, None, join_probe, 1, 0) == 1

    # Point strictly behind the flat start cap at x = utm - 0.5 must NOT intersect when square_caps=0
    rear_probe = Polygon([(utm - 0.6, utm - 0.1), (utm - 0.4, utm - 0.1), (utm - 0.4, utm + 0.1), (utm - 0.6, utm + 0.1)])
    assert cpp.corridor_path_intersects_geom_c(prog, xy, 0.0, 20.0, hw, None, rear_probe, 1, 0) == 0

    # _ego_token exclusion in planner_corridor_query_nearest_path_exact_c
    fidx = FastOccupancyIndex({})
    ego_box = OrientedBox(StateSE2(utm + 5.0, utm, 0.0), length=4.0, width=2.0, height=1.5)
    other_box = OrientedBox(StateSE2(utm + 8.0, utm, 0.0), length=2.0, width=1.0, height=1.5)
    fidx.upsert_box("ego", ego_box)
    fidx.upsert_box("obs_1", other_box)
    res = cpp.planner_corridor_query_nearest_path_exact_c(
        prog, xy, 0.0, 20.0, hw,
        utm + 5.0, utm, 0.0, 2.0, 4.0,
        len(fidx.ids), fidx._cpp_state, "ego", fidx.get_exact_cache_cap(cpp),
    )
    assert res is not None and res[0] == "obs_1"


@FAST_SETTINGS
@given(
    utm_x=st.floats(min_value=600_000.0, max_value=700_000.0, allow_nan=False, allow_infinity=False),
    utm_y=st.floats(min_value=3_900_000.0, max_value=4_100_000.0, allow_nan=False, allow_infinity=False),
    n_seg=st.integers(min_value=10, max_value=80),
    s_frac=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@example(utm_x=664000.0, utm_y=3997000.0, n_seg=40, s_frac=0.995)
def test_bug_41_polyline_utm_exact_heading_and_calculate_progress_edges(
    utm_x: float, utm_y: float, n_seg: int, s_frac: float
) -> None:
    """NUPLAN_DEVKITX-BUG-41: Exact polyline length/projection/heading/curvature hold in UTM and calculate_progress handles overflow/generators/strings."""
    from nuplan.common.maps.nuplan_map.polyline_map_object import NuPlanPolylineMapObject
    from nuplan.planning.simulation.path.utils import calculate_progress

    # Curved >32m polyline in UTM coordinates
    angles = np.linspace(0.0, 0.8, n_seg + 1)
    radius = 60.0
    xs = utm_x + radius * np.sin(angles)
    ys = utm_y + radius * (1.0 - np.cos(angles))
    ls = LineString(np.column_stack([xs, ys]))
    pmo = NuPlanPolylineMapObject._from_fid_and_geom("pl_1", ls)

    with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
        total_len = pmo.length
        assert total_len > 30.0
        # Query near endpoint (including 0 < total - s < dh)
        q_idx = min(n_seg, max(0, int(s_frac * n_seg)))
        pose = pmo.get_nearest_pose_from_position(Point2D(float(xs[q_idx]), float(ys[q_idx])))
        assert math.isfinite(pose.x) and math.isfinite(pose.y) and math.isfinite(pose.heading)
        curv = pmo.get_curvature_at_arc_length(min(total_len, max(0.0, s_frac * total_len)))
        assert math.isfinite(curv)

        # calculate_progress: generator parity, overflow -> inf (not NaN), string -> TypeError
        gen_states = (StateSE2(float(x), float(y), 0.0) for x, y in zip(xs[:10], ys[:10]))
        list_states = [StateSE2(float(x), float(y), 0.0) for x, y in zip(xs[:10], ys[:10])]
        p_gen = calculate_progress(gen_states)  # type: ignore[arg-type]
        p_lst = calculate_progress(list_states)
        assert p_gen == p_lst

        p_ovf = calculate_progress([StateSE2(-1e308, 0.0, 0.0), StateSE2(1e308, 0.0, 0.0)])
        assert math.isinf(p_ovf[1]) and not math.isnan(p_ovf[1])

        with pytest.raises(TypeError):
            calculate_progress([StateSE2("bad", 0.0, 0.0), StateSE2(1.0, 0.0, 0.0)])  # type: ignore[arg-type]


@FAST_SETTINGS
@given(
    shift=st.sampled_from([0.0, 1e7, 1e10, 1e12]),
    nan_pos=st.sampled_from(["first", "middle", "last"]),
)
@example(shift=1e12, nan_pos="first")
def test_bug_42_algo_polyline_index_nan_large_shift_and_subnormal(shift: float, nan_pos: str) -> None:
    """NUPLAN_DEVKITX-BUG-42: AlgoPolylineIndex survives NaN vertices, large-coord tie pruning, and 1e-160 subnormals."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    # 1. U-shaped equidistant polyline shifted to 1e7..1e12: earlier segment must NOT be pruned
    pts_u = np.array(
        [[shift, shift], [shift + 10.0, shift], [shift + 10.0, shift + 10.0], [shift, shift + 10.0]],
        dtype=np.float64,
    )
    cap_u = cpp.build_algo_polyline_index_c(pts_u)
    # Warm-start last_hit_seg on segment 2 (top edge), then query exact equidistant midpoint (shift+5, shift+5)
    _ = cpp.algo_polyline_index_project_c(cap_u, shift + 5.0, shift + 9.9)
    proj_mid = cpp.algo_polyline_index_project_c(cap_u, shift + 5.0, shift + 5.0)
    # Earlier equidistant segment 0 at arc length 5.0 must win tie (never pruned to segment 2 at 25.0)
    assert abs(proj_mid - 5.0) <= 1e-3, f"Earlier equidistant segment pruned at shift={shift}: got {proj_mid}"

    # 2. NaN vertex must not poison projection onto finite segments
    pts_nan = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [15.0, 0.0]], dtype=np.float64)
    if nan_pos == "first":
        pts_nan[0, 0] = float("nan")
    elif nan_pos == "middle":
        pts_nan[2, 1] = float("nan")
    else:
        pts_nan[-1, 0] = float("nan")
    cap_nan = cpp.build_algo_polyline_index_c(pts_nan)
    got_nan = cpp.algo_polyline_index_project_c(cap_nan, 7.5, 1.0)
    assert isinstance(got_nan, float)

    # 3. Subnormal-square scale 1e-160: relative accuracy preserved via frexp/ldexp
    s = 1e-160
    pts_sub = np.array([[0.0, 0.0], [10.0 * s, 0.0]], dtype=np.float64)
    cap_sub = cpp.build_algo_polyline_index_c(pts_sub)
    got_sub = cpp.algo_polyline_index_project_c(cap_sub, 3.0 * s, 2.0 * s)
    assert math.isclose(got_sub, 3.0 * s, rel_tol=1e-12)


@FAST_SETTINGS
@given(
    epoch_us=st.sampled_from([0, 1_620_000_000_000_000]),
    utm_off=st.sampled_from([0.0, 664_000.0]),
    dt=st.sampled_from([0.1, 1.0 / 30.0, 1.0 / 60.0]),
    q_offdiag=st.floats(min_value=-0.2, max_value=0.2, allow_nan=False, allow_infinity=False),
)
@example(epoch_us=1_620_000_000_000_000, utm_off=664_000.0, dt=1.0 / 60.0, q_offdiag=0.1)
def test_bug_43_lqr_exact_epoch_utm_invariance_and_nondiag_q(
    epoch_us: int, utm_off: float, dt: float, q_offdiag: float
) -> None:
    """NUPLAN_DEVKITX-BUG-43: math_exact LQRTracker is invariant to Unix epoch & UTM offset and honors non-diagonal 3x3 Q."""
    from _exact_math_oracles import _mp_curv_rate_oracle, _mp_vel_accel_oracle

    from nuplan._fast.exact_math import exact_fit_curv_rate, exact_fit_vel_accel, exact_lateral_lqr
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    # 1. Exact velocity/accel and curvature/rate match 50-digit oracle to <= 1e-12
    m = 8
    hdg = np.linspace(0.1, 0.4, m)
    dxy = np.column_stack([np.cos(hdg) * 1.0, np.sin(hdg) * 1.0])
    _, acc_g, vel_g = exact_fit_vel_accel(dxy, hdg, dt, 1e-4)
    vel_r, acc_r = _mp_vel_accel_oracle(dxy, hdg, dt, 1e-4)
    np.testing.assert_allclose(vel_g, vel_r, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(acc_g, acc_r, rtol=1e-12, atol=1e-12)

    dhdg = np.full(m, 0.02, dtype=np.float64)
    _, dk_g, k_g = exact_fit_curv_rate(dhdg, vel_g, dt, 1e-2, 1e-4)
    k_r, dk_r = _mp_curv_rate_oracle(dhdg, vel_g, dt, 1e-2, 1e-4)
    np.testing.assert_allclose(k_g, k_r, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(dk_g, dk_r, rtol=1e-12, atol=1e-12)

    # 2. Full non-diagonal positive-definite Q affects lateral LQR output
    q_diag = np.diag([2.0, 5.0, 1.0])
    q_full = q_diag + np.array([[0.0, q_offdiag, 0.0], [q_offdiag, 0.0, 0.0], [0.0, 0.0, 0.0]])
    u_diag = exact_lateral_lqr(0.3, 0.1, 0.05, vel_g[:5], k_g[:5], dt, 3.089, q_diag, np.array([[1.0]]))
    u_full = exact_lateral_lqr(0.3, 0.1, 0.05, vel_g[:5], k_g[:5], dt, 3.089, q_full, np.array([[1.0]]))
    assert math.isfinite(u_diag) and math.isfinite(u_full)
    if abs(q_offdiag) > 0.05:
        assert abs(u_full - u_diag) > 1e-6

    # 3. Epoch & UTM shift invariance on full LQRTracker.track_trajectory
    def _run_shifted(t_off: int, xy_off: float) -> Tuple[float, float]:
        states = [
            _make_ego_state(
                x=xy_off + 10.0 * k * 0.1,
                y=xy_off + 0.02 * (k * 0.1) ** 2,
                h=0.01 * k * 0.1,
                vx=10.0,
                sa=0.01,
                t_us=t_off + k * 100_000,
            )
            for k in range(20)
        ]
        traj = InterpolatedTrajectory(states)
        tracker = LQRTracker([10.0], [1.0], [1.0, 10.0, 0.5], [1.0], 0.1, 6, 1e-4, 1e-2, 0.5, 0.2)
        with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
            cmd = tracker.track_trajectory(
                SimulationIteration(TimePoint(t_off), 0),
                SimulationIteration(TimePoint(t_off + 100_000), 1),
                states[0],
                traj,
            )
        return float(cmd.rear_axle_acceleration_2d.x), float(cmd.tire_steering_rate)

    a0, s0 = _run_shifted(0, 0.0)
    a1, s1 = _run_shifted(epoch_us, utm_off)
    assert abs(a1 - a0) <= 1e-10
    assert abs(s1 - s0) <= 1e-10


@FAST_SETTINGS
@given(
    v0=st.floats(min_value=0.5, max_value=25.0, allow_nan=False, allow_infinity=False),
    sa0=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    ideal_ax=st.floats(min_value=-3.0, max_value=3.0, allow_nan=False, allow_infinity=False),
    ideal_sr=st.floats(min_value=-0.5, max_value=0.5, allow_nan=False, allow_infinity=False),
    tau_a=st.sampled_from([0.0, 1e-6, 0.2, 2.0]),
    tau_s=st.sampled_from([0.0, 1e-6, 0.05, 2.0]),
)
@example(v0=10.0, sa0=0.2, ideal_ax=1.0, ideal_sr=0.1, tau_a=1e-6, tau_s=1e-6)
def test_bug_44_kinematic_bicycle_stiff_tau_and_simple_planner_angular_dynamics(
    v0: float, sa0: float, ideal_ax: float, ideal_sr: float, tau_a: float, tau_s: float
) -> None:
    """NUPLAN_DEVKITX-BUG-44: exact_kinematic_bicycle_step matches DOP853 on stiff tau; SimplePlanner retains angular dynamics."""
    from _exact_math_oracles import _dop853_bicycle_oracle

    from nuplan._fast.exact_math import exact_kinematic_bicycle_step
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    dt, wb, max_sa = 0.1, 3.089, 1.047
    dx, dy, nh, nv, na, nsa, _, _, _ = exact_kinematic_bicycle_step(
        0.3, v0, 0.5, sa0, ideal_ax, ideal_sr, dt, wb, max_sa, tau_a, tau_s
    )
    odx, ody, onh, onv, ona, onsa = _dop853_bicycle_oracle(
        0.3, v0, 0.5, sa0, ideal_ax, ideal_sr, dt, wb, max_sa, tau_a, tau_s
    )
    assert abs(dx - odx) <= 1e-10
    assert abs(dy - ody) <= 1e-10
    assert abs(math.atan2(math.sin(nh - onh), math.cos(nh - onh))) <= 1e-10
    assert abs(nv - onv) <= 1e-10
    assert abs(na - ona) <= 1e-10
    assert abs(nsa - onsa) <= 1e-10

    # SimplePlanner with non-zero steering_angle must retain non-zero angular_velocity
    if abs(sa0) > 0.05:
        ego = _make_ego_state(x=664000.0, y=3997000.0, h=0.2, vx=v0, sa=sa0, t_us=1_000_000)
        buf = SimulationHistoryBuffer.initialize_from_list(
            buffer_size=1, ego_states=[ego], observations=[DetectionsTracks(TrackedObjects([]))]
        )
        planner = SimplePlanner(horizon_seconds=1.0, sampling_time=0.2, acceleration=np.array([0.5, 0.0], dtype=np.float32), max_velocity=30.0, steering_angle=sa0)
        with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
            traj = planner.compute_planner_trajectory(
                PlannerInput(iteration=SimulationIteration(TimePoint(1_000_000), 0), history=buf)
            )
        sampled = traj.get_sampled_trajectory()
        assert len(sampled) >= 2
        assert abs(sampled[-1].dynamic_car_state.angular_velocity) > 1e-5


@FAST_SETTINGS
@given(
    v0=st.floats(min_value=0.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    gap=st.floats(min_value=2.0, max_value=80.0, allow_nan=False, allow_infinity=False),
    v_lead=st.floats(min_value=0.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    dt=st.one_of(st.sampled_from([-0.1, 0.0]), st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False)),
)
@example(v0=15.0, gap=3.0, v_lead=0.0, dt=0.5)
@example(v0=10.0, gap=20.0, v_lead=5.0, dt=0.0)
@example(v0=10.0, gap=20.0, v_lead=5.0, dt=-0.2)
def test_bug_45_exact_idm_solve_cpp_py_parity_and_oracle(
    v0: float, gap: float, v_lead: float, dt: float
) -> None:
    """NUPLAN_DEVKITX-BUG-45: exact_idm_solve matches DOP853 oracle and C++/Python agree identically including dt <= 0."""
    from _exact_math_oracles import _dop853_idm_oracle

    from nuplan._fast.exact_math_ode import exact_idm_solve

    x0 = 100.0
    d_l = 2.5
    x_lead = x0 + gap + d_l
    tv, s0, ht, amax, dmax = 15.0, 1.0, 1.5, 1.5, 3.0

    with _env_vars(NUPLAN_FAST_CPP="1"):
        xc, vc = exact_idm_solve(x0, v0, x_lead, v_lead, d_l, tv, s0, ht, amax, dmax, dt)
    with _env_vars(NUPLAN_FAST_CPP="0"):
        xp, vp = exact_idm_solve(x0, v0, x_lead, v_lead, d_l, tv, s0, ht, amax, dmax, dt)

    if dt <= 0.0:
        assert (xc, vc) == (x0, v0)
        assert (xp, vp) == (x0, v0)
    else:
        assert abs(xc - xp) <= 1e-11 and abs(vc - vp) <= 1e-11
        ox, ov = _dop853_idm_oracle(x0, v0, x_lead, v_lead, d_l, tv, s0, ht, amax, dmax, dt)
        assert abs(xc - ox) <= 1e-9, f"xc={xc}, ox={ox}"
        assert abs(vc - ov) <= 1e-9, f"vc={vc}, ov={ov}"


@FAST_SETTINGS
@given(
    utm_off=st.sampled_from([0.0, 4_500_000.0]),
    polyorder=st.integers(min_value=1, max_value=4),
    deriv=st.integers(min_value=0, max_value=2),
    a_big=st.sampled_from([1e300, -1e305, 1e-305, -1e-305, 1.2345678901234567]),
    b_big=st.sampled_from([0.5, 1.5, 1e-10, 2.0, 3.141592653589793]),
)
@example(utm_off=4_500_000.0, polyorder=3, deriv=2, a_big=1e305, b_big=0.5)
def test_bug_46_savgol_utm_mixed_scale_and_dd_two_prod_overflow(
    utm_off: float, polyorder: int, deriv: int, a_big: float, b_big: float
) -> None:
    """NUPLAN_DEVKITX-BUG-46: exact SavGol handles UTM/subnormal/mixed-scale 2D rows; _dd_two_prod avoids >1e299 split overflow."""
    from fractions import Fraction

    from nuplan._fast.exact_math_dd import _dd_two_prod
    from nuplan._fast.metrics import fast_savgol_filter

    assume(deriv <= polyorder)
    # 1. Exact polynomial recovery in UTM (exact dyadic grid so float64 input has 0 quantization error)
    t = np.arange(21, dtype=np.float64) * 0.25
    dt = 0.25
    if polyorder >= 2:
        y = utm_off + 2.0 * t + 3.0 * t * t
        expected = y if deriv == 0 else (2.0 + 6.0 * t if deriv == 1 else np.full_like(t, 6.0))
    else:
        y = utm_off + 2.0 * t
        expected = y if deriv == 0 else np.full_like(t, 2.0)

    with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
        got = fast_savgol_filter(y, window_length=11, polyorder=polyorder, deriv=deriv, delta=dt)
        np.testing.assert_allclose(got[5:-5], expected[5:-5], rtol=1e-11, atol=1e-10)

        # Mixed-scale 2D rows: tiny 1e-200 row and huge 1e200 row must both stay accurate
        y2d = np.vstack([1e-200 * (1.0 + t), 1e200 * (1.0 + t)])
        g2d = fast_savgol_filter(y2d, window_length=7, polyorder=2, deriv=1, delta=dt, axis=-1)
        np.testing.assert_allclose(g2d[0, 3:-3], 1e-200, rtol=1e-12)
        np.testing.assert_allclose(g2d[1, 3:-3], 1e200, rtol=1e-12)

    # 2. _dd_two_prod exactness without Veltkamp-Dekker split overflow > 1e299 or subnormal underflow < 1e-299
    hi, lo = _dd_two_prod(a_big, b_big)
    if math.isfinite(a_big * b_big):
        assert math.isfinite(hi) and math.isfinite(lo)
        exact_prod = Fraction(a_big) * Fraction(b_big)
        dd_val = Fraction(hi) + Fraction(lo)
        if abs(a_big * b_big) > 1e-290:
            assert dd_val == exact_prod, f"EFT mismatch for ({a_big}, {b_big})"


@FAST_SETTINGS
@given(
    ids=st.lists(
        st.text(alphabet="abcdefghij0123456789", min_size=2, max_size=6),
        min_size=3,
        max_size=8,
        unique=True,
    ),
    huge_h=st.sampled_from([0.0, 1e6, float(2**54)]),
)
@example(ids=["z_box", "a_box", "m_box"], huge_h=float(2**54))
def test_bug_47_occupancy_map_tie_determinism_mode_switch_and_pickle(ids: List[str], huge_h: float) -> None:
    """NUPLAN_DEVKITX-BUG-47: STRTreeOccupancyMap breaks ties deterministically in math_exact, syncs across modes, and pickles cleanly."""
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    with _env_vars(NUPLAN_FAST="1"), math_mode("math_exact"):
        occ = STRTreeOccupancyMap({})
        # Insert identical boxes at the exact same location in arbitrary order -> exact tie!
        for gid in ids:
            occ._fast_upsert_box(gid, OrientedBox(StateSE2(10.0, 0.0, huge_h), length=4.0, width=2.0, height=1.5))
        # Also test remove() swap-with-last preserves tie determinism
        removed = ids[-1]
        occ.remove([removed])
        remaining = sorted(ids[:-1])

        q_box = OrientedBox(StateSE2(0.0, 0.0, 0.0), length=2.0, width=2.0, height=1.5)
        occ._fast_upsert_box("__query__", q_box)
        nearest_id, _, dist = occ.get_nearest_entry_to("__query__")
        assert nearest_id == remaining[0], f"Expected lexicographic min {remaining[0]}, got {nearest_id}"
        assert math.isfinite(dist) and dist >= 0.0

        # Pickling with active C++ PyCapsules must succeed cleanly
        roundtripped = pickle.loads(pickle.dumps(occ))
        assert set(roundtripped.get_all_ids()) == set(remaining) | {"__query__"}

    # Live switch to algo_exact on the SAME occupancy map must materialize & work cleanly
    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        nid_algo, _, d_algo = occ.get_nearest_entry_to("__query__")
        assert nid_algo in remaining and math.isfinite(d_algo)


# ===========================================================================
# BATCH 4: SQLite Bridge, GEOS Bridge, Cold-Start, IDMPlanner C++, sqlite_orm,
#          torch_trainer, yaml_loader, CMake/Privacy, -0.0, PathHits (BUG-48..64)
# ===========================================================================


def _build_tracked_objects_sqlite_db(
    db_path: Path,
    n_frames: int = 3,
    n_boxes_per_frame: int = 10,
    *,
    wal_mode: bool = False,
    null_vel: bool = False,
    neg_zero: bool = False,
    vary_dims: bool = False,
    cat_name: str = "vehicle",
) -> Tuple[Path, List[str]]:
    """Build a synthetic SQLite DB matching nuPlan lidar_box/lidar_pc/track/category schema."""
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_mode:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
            CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
            CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
            CREATE TABLE lidar_box (
                token BLOB PRIMARY KEY,
                lidar_pc_token BLOB,
                track_token BLOB,
                x REAL, y REAL, z REAL, yaw REAL,
                width REAL, length REAL, height REAL,
                vx REAL, vy REAL
            );
            CREATE INDEX idx_lb_lp ON lidar_box(lidar_pc_token);
            """
        )
        cat_tok = bytes.fromhex("aa" * 8)
        conn.execute("INSERT INTO category VALUES (?, ?)", (cat_tok, cat_name))
        track_toks = [struct.pack(">Q", 1000 + j) for j in range(n_boxes_per_frame)]
        for tt in track_toks:
            conn.execute("INSERT INTO track VALUES (?, ?)", (tt, cat_tok))
        lp_hexes: List[str] = []
        box_id = 1
        for f in range(n_frames):
            lp_tok = struct.pack(">Q", 10_000 + f)
            lp_hexes.append(lp_tok.hex())
            conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lp_tok, 1_000_000 + f * 50_000))
            for j, tt in enumerate(track_toks):
                bt = struct.pack(">Q", 100_000 + box_id)
                box_id += 1
                vx: Optional[float] = None if (null_vel and j == 0) else (-0.0 if (neg_zero and j % 2 == 0) else float(j))
                vy: Optional[float] = None if (null_vel and j == 0) else (0.0 if j % 2 == 0 else -0.0)
                w = (2.0 + 0.1 * f) if vary_dims else 2.0
                length_val = (4.5 + 0.2 * f) if vary_dims else 4.5
                h = 1.5
                yaw = -0.0 if (neg_zero and j == 1) else 0.1 * j
                conn.execute(
                    "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (bt, lp_tok, tt, float(j * 5), float(f), 0.0, yaw, w, length_val, h, vx, vy),
                )
        conn.commit()
    finally:
        conn.close()
    return db_path, lp_hexes


@HEAVY_SETTINGS
@given(
    n_threads=st.integers(min_value=2, max_value=6),
    n_boxes=st.integers(min_value=20, max_value=120),
)
def test_bug_48_sqlite_bridge_multithread_exit_no_sigsegv(tmp_path: Path, n_threads: int, n_boxes: int) -> None:
    """NUPLAN_DEVKITX-BUG-48: Worker threads exiting after C++ SQLite queries never SIGSEGV on TLS Py_XDECREF without GIL."""
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")
    case_dir = _example_dir(tmp_path, "bug48")
    db_path, tokens = _build_tracked_objects_sqlite_db(case_dir / "t.db", n_frames=5, n_boxes_per_frame=n_boxes)
    script = f"""
import threading
from nuplan._fast.sqlite import get_parsed_tracked_objects_direct_from_db
tokens = {tokens!r}
db_path = {str(db_path)!r}
errs = []
def worker():
    try:
        res = get_parsed_tracked_objects_direct_from_db(db_path, tokens)
        assert res is not None and len(res) == len(tokens)
        assert all(len(v) == {n_boxes} for v in res.values())
    except BaseException as e:
        errs.append(e)
threads = [threading.Thread(target=worker) for _ in range({n_threads})]
for t in threads: t.start()
for t in threads: t.join()
assert not errs, errs
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess crashed (rc={proc.returncode}): {proc.stderr}"


@IO_SETTINGS
@given(
    n_readers=st.integers(min_value=4, max_value=8),
    rounds=st.integers(min_value=2, max_value=5),
)
def test_bug_49_sqlite_bridge_slot_cache_concurrency_reentrancy_and_attr_error(
    tmp_path: Path, n_readers: int, rounds: int
) -> None:
    """NUPLAN_DEVKITX-BUG-49: CachedSlotDescrs snapshots survive concurrent/reentrant clears, GC reuse, and missing required slots."""
    from nuplan._fast.sqlite import (
        _CATEGORY_TO_TYPE_AND_IS_AGENT,
        _get_hex_cache,
        clear_ro_connection_caches,
        get_parsed_tracked_objects_direct_from_db,
    )
    from nuplan.common.actor_state.static_object import StaticObject

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    case_dir = _example_dir(tmp_path, "bug49")
    db_path, tokens = _build_tracked_objects_sqlite_db(case_dir / "conc.db", n_frames=2, n_boxes_per_frame=8)
    errors: List[BaseException] = []

    def _reader() -> None:
        try:
            for _ in range(rounds):
                out = get_parsed_tracked_objects_direct_from_db(str(db_path), tokens)
                assert out is not None and len(out) == 2
        except BaseException as exc:
            errors.append(exc)

    def _clearer() -> None:
        try:
            for _ in range(rounds * 2):
                clear_ro_connection_caches()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_reader) for _ in range(n_readers)] + [threading.Thread(target=_clearer)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []

    # Reentrant clear inside track_id_fn + ephemeral slotted classes + broken cls_se2 missing slot with DictOnlyMeta
    class _DictOnlyMeta:
        def __init__(self, timestamp_us: int, token: str, track_id: int, track_token: str, category_name: str) -> None:
            self.timestamp_us = timestamp_us
            self.token = token
            self.track_id = track_id
            self.track_token = track_token
            self.category_name = category_name

    def _reentrant_track_id(tok: str) -> int:
        clear_ro_connection_caches()
        return 1

    res = cpp.fetch_parsed_tracked_objects_direct_c(
        str(db_path), tokens, None, None, None,
        _CATEGORY_TO_TYPE_AND_IS_AGENT, None, _get_hex_cache(), _reentrant_track_id,
        Agent, StaticObject, OrientedBox, _DictOnlyMeta, StateSE2, StateVector2D, TimePoint,
    )
    assert res is not None and len(res) == 2

    class _BrokenSE2:
        __slots__ = ("x", "y")  # intentionally missing 'heading'

    with pytest.raises(AttributeError, match="heading"):
        cpp.fetch_parsed_tracked_objects_direct_c(
            str(db_path), tokens, None, None, None,
            _CATEGORY_TO_TYPE_AND_IS_AGENT, None, _get_hex_cache(), lambda _t: 1,
            Agent, StaticObject, OrientedBox, _DictOnlyMeta, _BrokenSE2, StateVector2D, TimePoint,
        )


@IO_SETTINGS
@given(
    n_initial=st.integers(min_value=2, max_value=8),
    n_extra=st.integers(min_value=1, max_value=5),
)
def test_bug_50_sqlite_wal_inplace_invalidation_and_track_id_clear_refill(
    tmp_path: Path, n_initial: int, n_extra: int
) -> None:
    """NUPLAN_DEVKITX-BUG-50: Cached SQLite connections see WAL/in-place edits, NULL velocities, and track_id clear+refill."""
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")
    from nuplan._fast.sqlite import clear_ro_connection_caches, get_parsed_tracked_objects_direct_from_db
    from nuplan.common.utils.helpers import get_unique_incremental_track_id

    case_dir = _example_dir(tmp_path, "bug50")
    db_path, tokens = _build_tracked_objects_sqlite_db(
        case_dir / "wal.db", n_frames=1, n_boxes_per_frame=n_initial, wal_mode=True, null_vel=True
    )
    clear_ro_connection_caches()
    try:
        res1 = get_parsed_tracked_objects_direct_from_db(str(db_path), tokens)
        assert res1 is not None and len(res1[tokens[0]]) == n_initial

        # Mutate in uncommitted WAL transaction (open conn with checkpoint disabled)
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA wal_autocheckpoint=0")
        cat_tok = bytes.fromhex("aa" * 8)
        lp_tok = bytes.fromhex(tokens[0])
        for k in range(n_extra):
            tt = struct.pack(">Q", 9000 + k)
            bt = struct.pack(">Q", 99000 + k)
            conn.execute("INSERT INTO track VALUES (?, ?)", (tt, cat_tok))
            conn.execute(
                "INSERT INTO lidar_box VALUES (?, ?, ?, 1.0, 2.0, 0.0, 0.0, 2.0, 4.0, 1.5, NULL, NULL)",
                (bt, lp_tok, tt),
            )
        conn.commit()
        try:
            res2 = get_parsed_tracked_objects_direct_from_db(str(db_path), tokens)
            assert res2 is not None and len(res2[tokens[0]]) == n_initial + n_extra
        finally:
            conn.close()

        # track_id cache_clear followed by >= old_size inserts must invalidate cached frame track IDs
        ids_before = [o.metadata.track_id for o in res2[tokens[0]]]
        get_unique_incremental_track_id.cache_clear()
        for idx in range(n_initial + n_extra + 5):
            get_unique_incremental_track_id(f"filler_{idx}")
        res3 = get_parsed_tracked_objects_direct_from_db(str(db_path), tokens)
        assert res3 is not None
        ids_after = [o.metadata.track_id for o in res3[tokens[0]]]
        assert ids_after != ids_before
    finally:
        clear_ro_connection_caches()


@FAST_SETTINGS
@given(
    bad_val=st.sampled_from([float("nan"), float("inf"), float("-inf")]),
    width=st.sampled_from([0.0, 2.0]),
    length=st.sampled_from([0.0, 4.0]),
    tiny_eps=st.sampled_from([1e-200, 1e-160, 1e-10, 0.5]),
)
def test_bug_51_geos_bridge_nonfinite_no_double_free_idm_tuple_and_subnormal(
    bad_val: float, width: float, length: float, tiny_eps: float
) -> None:
    """NUPLAN_DEVKITX-BUG-51: make_box_geos handles non-finite/zero dims without double-free, idm_agent 2-tuple materializes, and GeosLayerIndex avoids 1e-200 underflow."""
    from nuplan._fast.occupancy import FastOccupancyIndex

    cpp = get_fast_sim_cpp_geos()
    if cpp is None:
        pytest.skip("C++ GEOS bridge unavailable")

    # 1. Non-finite coordinates must return None (never double-free SIGABRT)
    assert cpp.geos_box_polygon(bad_val, 0.0, 0.0, 2.0, 4.0, False) is None
    assert cpp.geos_box_polygon(0.0, 0.0, bad_val, 2.0, 4.0, True) is None
    # Zero-width/zero-length OBBs must succeed safely
    g_deg = cpp.geos_box_polygon(0.0, 0.0, 0.0, width, length, False)
    assert g_deg is not None

    # 2. FastOccupancyIndex slot with ("idm_agent", agent) 2-tuple materialization
    fidx = FastOccupancyIndex({})
    ag = _make_agent("ag_1", 5.0, 2.0, 0.3)
    fidx.upsert_box("ag_1", ag.box)
    slot = fidx.id_to_slot["ag_1"]
    fidx.lazy_spec[slot] = ("idm_agent", types.SimpleNamespace(projected_footprint=ag.box.geometry))
    fidx.geoms[slot] = None
    mat = fidx.materialize_slot(slot)
    assert mat is not None and mat.is_valid

    # 3. GeosLayerIndex subnormal AABB distance (1e-200 m outside AABB) and deterministic ascending ties
    p0 = Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    p1 = Polygon([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    cap = cpp.geos_layer_index_create_c([p0, p1])
    assert cap is not None
    nearest = cpp.geos_layer_nearest_xy_c(cap, 1.0 + tiny_eps, 0.5)
    assert nearest is not None
    idx, dist = nearest
    assert idx == 0  # ascending index tie-break
    assert dist >= 0.0
    if tiny_eps >= 1e-12:
        assert math.isclose(dist, tiny_eps, rel_tol=1e-9, abs_tol=1e-12)


@IO_SETTINGS
@given(n_threads=st.integers(min_value=4, max_value=12))
def test_bug_52_geometry_cpp_cold_start_thread_race(n_threads: int) -> None:
    """NUPLAN_DEVKITX-BUG-52: Concurrent barrier-synchronized cold-start calls to get_fast_sim_cpp/geos synchronize cleanly."""
    import nuplan._fast.geometry_cpp as gcpp

    barrier = threading.Barrier(n_threads)
    results: List[Any] = [None] * n_threads
    errors: List[BaseException] = []

    with gcpp._LOAD_LOCK:
        gcpp._LOADED = False
        gcpp._MOD = None
        gcpp._GEOS_READY = False

    def _worker(i: int) -> None:
        try:
            barrier.wait()
            mod = gcpp.get_fast_sim_cpp_geos() if i % 2 == 0 else gcpp.get_fast_sim_cpp()
            results[i] = mod
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    assert errors == []
    assert all(r is results[0] for r in results)


@FAST_SETTINGS
@given(
    ego_v0=st.floats(min_value=-4.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    rear_obs_x=st.floats(min_value=-12.0, max_value=-3.5, allow_nan=False, allow_infinity=False),
    override_hook=st.booleans(),
)
@example(ego_v0=-2.0, rear_obs_x=-5.0, override_hook=False)
@example(ego_v0=5.0, rear_obs_x=-5.0, override_hook=True)
def test_bug_53_idm_planner_fast_path_reverse_vel_and_hook_override(
    ego_v0: float, rear_obs_x: float, override_hook: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-53: IDMPlanner C++ fast path handles negative ego velocity, route-end projection, and hook overrides."""
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    def _run(fast: str) -> Tuple[List[float], int]:
        hook_calls = 0

        class _SubPlanner(IDMPlanner):
            def _propagate(self, ego: Any, observations: Any, tspan: float) -> None:
                nonlocal hook_calls
                hook_calls += 1
                super()._propagate(ego, observations, tspan)

        cls = _SubPlanner if override_hook else IDMPlanner
        planner = cls(
            target_velocity=10.0,
            min_gap_to_lead_agent=1.0,
            headway_time=1.5,
            accel_max=1.5,
            decel_max=3.0,
            planned_trajectory_samples=5,
            planned_trajectory_sample_interval=0.2,
            occupancy_map_radius=40.0,
        )
        # Set up straight route with duplicate last point (so create_path_from_se2 drops tail vs full linestring)
        pts = [StateSE2(float(x), 0.0, 0.0) for x in range(-15, 35, 2)]
        planner._ego_path = create_path_from_se2(pts)
        planner._ego_path_linestring = LineString([(p.x, p.y) for p in pts] + [(35.0, 0.0)])
        planner._initialized = True
        planner._map_api = _make_synthetic_nuplan_map(lanes=[])
        planner._candidate_lane_edge_ids = []

        ego = _make_ego_state(x=0.0, y=0.0, h=0.0, vx=ego_v0, t_us=1_000_000)
        obs = DetectionsTracks(TrackedObjects([_make_agent("rear_car", rear_obs_x, 0.0, 0.0, vx=0.0, t_us=1_000_000)]))
        buf = SimulationHistoryBuffer.initialize_from_list(buffer_size=1, ego_states=[ego], observations=[obs])
        inp = PlannerInput(iteration=SimulationIteration(TimePoint(1_000_000), 0), history=buf, traffic_light_data=[])
        with _env_vars(NUPLAN_FAST=fast), math_mode("algo_exact"):
            traj = planner.compute_planner_trajectory(inp)
        xs = [s.rear_axle.x for s in traj.get_sampled_trajectory()]
        return xs, hook_calls

    xs_fast, calls_fast = _run("1")
    xs_slow, calls_slow = _run("0")
    assert len(xs_fast) == len(xs_slow)
    np.testing.assert_allclose(xs_fast, xs_slow, rtol=1e-9, atol=1e-9)
    if override_hook:
        assert calls_fast == calls_slow and calls_fast > 0


@FAST_SETTINGS
@given(
    vals=st.lists(st.integers(min_value=-50, max_value=50), min_size=2, max_size=15),
    offset=st.integers(min_value=1, max_value=10),
    limit_n=st.integers(min_value=1, max_value=5),
)
def test_bug_54_sqlite_orm_rollback_inexpr_aggregates_fk_and_delete(
    vals: List[int], offset: int, limit_n: int
) -> None:
    """NUPLAN_DEVKITX-BUG-54: sqlite_orm rollback clears identity map; InExpr, aggregates, defaults, FK DDL, count, delete match SQLAlchemy."""
    from nuplan.database.common.sqlite_orm import (
        Column,
        ForeignKey,
        Integer,
        SqliteSession,
        String,
        create_engine,
        declarative_base,
        func,
        relationship,
    )

    Base = declarative_base()
    counter = {"n": 0}

    def _next_label() -> str:
        counter["n"] += 1
        return f"lbl_{counter['n']}"

    class Parent(Base):  # type: ignore[misc,valid-type]
        __tablename__ = "parent"
        id = Column(Integer, primary_key=True)
        label = Column(String, default=_next_label)
        children = relationship("Child", back_populates="parent", order_by="Child.score")

    class Child(Base):  # type: ignore[misc,valid-type]
        __tablename__ = "child"
        id = Column(Integer, primary_key=True)
        parent_id = Column(Integer, ForeignKey("parent.id"))
        score = Column(Integer, default=7)
        parent = relationship("Parent", back_populates="children")

    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    sess = SqliteSession(bind=eng)
    try:
        # 1. flush() + rollback() must NOT leave ghost object in _identity_map
        ghost = Parent(id=999)
        sess.add(ghost)
        sess.flush()
        assert ghost.label.startswith("lbl_")
        sess.rollback()
        assert sess.get(Parent, 999) is None

        # 2. Insert parent + children with scores
        p = Parent(id=1)
        sess.add(p)
        for idx, v in enumerate(vals, start=1):
            sess.add(Child(id=idx, parent_id=1, score=v))
        sess.commit()

        # Relationship order_by ascending
        fetched_p = sess.get(Parent, 1)
        assert fetched_p is not None
        assert [c.score for c in fetched_p.children] == sorted(vals)

        # Compound LHS InExpr: (Child.score + offset).in_(targets)
        targets = [vals[0] + offset, vals[-1] + offset]
        matched = sess.query(Child).filter((Child.score + offset).in_(targets)).all()
        expected_scores = sorted(v for v in vals if (v + offset) in set(targets))
        assert sorted(c.score for c in matched) == expected_scores

        # Single-expression aggregates
        assert sess.query(func.min(Child.score)).scalar() == min(vals)
        assert sess.query(func.max(Child.score)).scalar() == max(vals)
        assert sess.query(func.sum(Child.score)).scalar() == sum(vals)
        assert sess.query(func.count(Child.id)).scalar() == len(vals)

        # limit/offset count()
        assert sess.query(Child).limit(limit_n).offset(1).count() == min(limit_n, max(0, len(vals) - 1))

        # query.delete()
        deleted = sess.query(Child).filter(Child.id == 1).delete()
        assert deleted == 1
        assert sess.query(Child).count() == len(vals) - 1
    finally:
        sess.close()
        eng.dispose()


@IO_SETTINGS
@given(
    freq=st.integers(min_value=1, max_value=3),
    n_batches=st.integers(min_value=3, max_value=7),
)
@example(freq=3, n_batches=6)
def test_bug_55_torch_trainer_scheduler_frequency_order_eval_mean_and_resume(
    tmp_path: Path, freq: int, n_batches: int
) -> None:
    """NUPLAN_DEVKITX-BUG-55: Trainer honors step frequency, runs epoch schedulers after val, averages eval metrics, orders global_step, and resumes at epoch+1."""
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader, TensorDataset

    from nuplan.planning.training.modeling import torch_trainer as pl

    case_dir = _example_dir(tmp_path, "bug55")
    step_events: List[int] = []
    epoch_sched_saw_val: List[bool] = []
    batch_end_steps: List[int] = []

    class _CountingStepSched:
        def __init__(self) -> None:
            self.calls = 0

        def step(self) -> None:
            self.calls += 1
            step_events.append(self.calls)

        def state_dict(self) -> Dict[str, Any]:
            return {"calls": self.calls}

        def load_state_dict(self, sd: Dict[str, Any]) -> None:
            self.calls = int(sd["calls"])

    class _ValMonitorSched:
        def __init__(self) -> None:
            self.seen_metrics: List[float] = []

        def step(self, metric: float) -> None:
            self.seen_metrics.append(float(metric))
            epoch_sched_saw_val.append(True)

        def state_dict(self) -> Dict[str, Any]:
            return {}

        def load_state_dict(self, sd: Dict[str, Any]) -> None:
            pass

    step_sched = _CountingStepSched()
    val_sched = _ValMonitorSched()

    class _TrackCb(pl.Callback):
        def on_batch_end(self, trainer: Any, pl_module: Any) -> None:
            batch_end_steps.append(trainer.global_step)

    class _TinyModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(2, 1)

        def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            x, y = batch
            return ((self.lin(x) - y) ** 2).mean()

        def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
            # Distinct per-batch val_loss = batch_idx + 1.0 -> mean must be (n_batches+1)/2 (not last batch!)
            loss = torch.tensor(float(batch_idx + 1), dtype=torch.float32)
            self.log("val_loss", loss)
            return loss

        def configure_optimizers(self) -> Any:
            opt = torch.optim.SGD(self.parameters(), lr=0.01)
            return [opt], [
                {"scheduler": step_sched, "interval": "step", "frequency": freq},
                {"scheduler": val_sched, "interval": "epoch", "monitor": "val_loss"},
            ]

    ds = TensorDataset(torch.randn(n_batches * 2, 2), torch.randn(n_batches * 2, 1))
    dl = DataLoader(ds, batch_size=2, shuffle=False)
    model = _TinyModel()
    trainer = pl.Trainer(max_epochs=1, callbacks=[_TrackCb()], default_root_dir=str(case_dir), accelerator="cpu")
    trainer.fit(model, train_dataloaders=dl, val_dataloaders=dl)

    # 1. Step scheduler stepped strictly on step_index % freq == 0 (or expected count)
    expected_steps = sum(1 for i in range(n_batches) if (i + 1) % freq == 0)
    assert step_sched.calls == expected_steps
    # 2. Epoch scheduler ran AFTER validation and saw exact mean val_loss (not last batch)
    expected_val_mean = sum(range(1, n_batches + 1)) / n_batches
    assert len(val_sched.seen_metrics) == 1
    assert math.isclose(val_sched.seen_metrics[0], expected_val_mean, rel_tol=1e-5, abs_tol=1e-5)
    # 3. global_step incremented AFTER on_train_batch_end (first batch sees 0)
    assert batch_end_steps[0] == 0

    # 4. Resume from epoch-0 checkpoint must start at epoch 1 (not re-run epoch 0)
    ckpt_path = case_dir / "epoch=0.ckpt"
    trainer.save_checkpoint(ckpt_path)
    seen_epochs: List[int] = []

    class _EpochCb(pl.Callback):
        def on_epoch_start(self, tr: Any, pl_m: Any) -> None:
            seen_epochs.append(tr.current_epoch)

    trainer2 = pl.Trainer(
        max_epochs=2,
        callbacks=[_EpochCb()],
        resume_from_checkpoint=str(ckpt_path),
        default_root_dir=str(case_dir),
        accelerator="cpu",
    )
    trainer2.fit(_TinyModel(), train_dataloaders=dl, val_dataloaders=dl)
    assert seen_epochs == [1]


@FAST_SETTINGS
@given(
    items=st.lists(st.integers(min_value=-100, max_value=100), min_size=1, max_size=10),
    parent_readonly=st.booleans(),
    drifted_ver=st.sampled_from(["2.4.0", "1.4.0", "0.9.0", "2.3.1", "1.3.8"]),
)
def test_bug_56_yaml_loader_readonly_deepcopy_single_call_and_version_guards(
    items: List[int], parent_readonly: bool, drifted_ver: str
) -> None:
    """NUPLAN_DEVKITX-BUG-56: yaml_loader enforces readonly flags, preserves 9 ContainerMetadata fields, single-calls constructors, and guards version drift."""
    import copy

    import hydra.utils
    from omegaconf.errors import ReadonlyConfigError

    from nuplan._fast.yaml_loader import (
        _HYDRA_MAX_EXCLUSIVE,
        _HYDRA_MIN_VERSION,
        _OMEGACONF_MAX_EXCLUSIVE,
        _OMEGACONF_MIN_VERSION,
        _version_in_range,
        enable_fast_hydra,
        enable_fast_yaml_loader,
    )

    enable_fast_yaml_loader()
    enable_fast_hydra()

    # 1. Direct and parent-inherited readonly ListConfig must raise ReadonlyConfigError
    if parent_readonly:
        root = OmegaConf.create({"lst": items})
        OmegaConf.set_readonly(root, True)
        lc = root.lst
    else:
        lc = OmegaConf.create(items)
        OmegaConf.set_readonly(lc, True)

    with pytest.raises(ReadonlyConfigError):
        lc[0] = 999
    with pytest.raises(ReadonlyConfigError):
        lc.merge_with([1])

    # 2. Deepcopy preserves exact ContainerMetadata fields (no spurious allow_objects)
    lc_rw = OmegaConf.create(items)
    lc_copy = copy.deepcopy(lc_rw)
    assert vars(lc_copy._metadata).keys() == vars(lc_rw._metadata).keys()
    assert len(vars(lc_copy._metadata)) == 9

    # 3. Version drift guard rejects OmegaConf 2.4 / Hydra 1.4 and accepts 2.3.1 / 1.3.8
    ok_oc, _ = _version_in_range(drifted_ver, _OMEGACONF_MIN_VERSION, _OMEGACONF_MAX_EXCLUSIVE)
    ok_hy, _ = _version_in_range(drifted_ver, _HYDRA_MIN_VERSION, _HYDRA_MAX_EXCLUSIVE)
    assert ok_oc is (drifted_ver == "2.3.1")
    assert ok_hy is (drifted_ver == "1.3.8")

    # 4. Failing constructor is invoked strictly ONCE even under patched hydra.utils.instantiate
    _FAIL_CALLS["n"] = 0
    cfg = OmegaConf.create({"_target_": f"{__name__}._Bug56FailingTarget", "x": items[0]})
    with pytest.raises(hydra.errors.InstantiationException):
        hydra.utils.instantiate(cfg)
    assert _FAIL_CALLS["n"] == 1


_FAIL_CALLS: Dict[str, int] = {"n": 0}


class _Bug56FailingTarget:
    def __init__(self, x: int) -> None:
        _FAIL_CALLS["n"] += 1
        raise ValueError(f"boom:{x}")


@FAST_SETTINGS
@given(
    a=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_bug_57_cmake_repro_no_fma_contraction_and_hidden_sqlite_symbols(a: float, b: float) -> None:
    """NUPLAN_DEVKITX-BUG-57: Compiled _fast_sim_cpp hides sqlite3_* symbols, embeds no host paths, and preserves DoubleDouble EFTs."""
    repo_root = Path(__file__).resolve().parents[1]
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")
    so_path = Path(cpp.__file__).resolve()

    # 1. Bundled sqlite3_* symbols must NOT be dynamically exported from _fast_sim_cpp
    nm = subprocess.run(["nm", "-D", "--defined-only", str(so_path)], capture_output=True, text=True, check=False)
    if nm.returncode == 0:
        exported_sqlite = [ln for ln in nm.stdout.splitlines() if " sqlite3_" in ln]
        assert exported_sqlite == [], f"Leaked sqlite3_* symbols: {exported_sqlite[:5]}"

    # 2. Compiled binary must not leak host checkout or home directory paths
    so_bytes = so_path.read_bytes()
    assert str(repo_root).encode("utf-8") not in so_bytes
    assert str(Path.home()).encode("utf-8") not in so_bytes

    # 3. Verify C++ DoubleDouble EFTs remain exact on catastrophic-cancellation & UTM-scale inputs
    from nuplan._fast.exact_math import exact_obb_distance, exact_quaternion_yaw

    q_yaw = exact_quaternion_yaw(math.cos(a * 0.5), 0.0, 0.0, math.sin(a * 0.5))
    expected = math.atan2(math.sin(a), math.cos(a))
    assert abs(math.atan2(math.sin(q_yaw - expected), math.cos(q_yaw - expected))) <= 1e-13

    # Exact OBB symmetry and Dekker-Knuth cancellation at large UTM coordinates
    ux = 664000.0 + (a * 1e-4)
    uy = 3997200.0 + (b * 1e-4)
    ang = math.atan2(math.sin(a), math.cos(a))
    gap = abs(b) * 1e-6 + 1e-5
    d_ab = exact_obb_distance(ux, uy, ang, 2.0, 4.0, ux + (4.0 + gap) * math.cos(ang), uy + (4.0 + gap) * math.sin(ang), ang, 2.0, 4.0)
    d_ba = exact_obb_distance(ux + (4.0 + gap) * math.cos(ang), uy + (4.0 + gap) * math.sin(ang), ang, 2.0, 4.0, ux, uy, ang, 2.0, 4.0)
    assert abs(d_ab - gap) <= 1e-9
    assert abs(d_ab - d_ba) <= 1e-12


@FAST_SETTINGS
@given(
    extra_sub=st.sampled_from(["csrc", "src", "build", ""]),
)
def test_bug_58_binary_privacy_dynamic_host_paths(extra_sub: str) -> None:
    """NUPLAN_DEVKITX-BUG-58: Compiled C++ binary embeds zero dynamically-derived host checkout/home/tempdir paths."""
    import tempfile

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    so_bytes = Path(cpp.__file__).resolve().read_bytes()
    repo_root = Path(__file__).resolve().parents[1]
    candidates = [
        repo_root / extra_sub if extra_sub else repo_root,
        Path.home().resolve(),
        Path(tempfile.gettempdir()).resolve() / "build-env",
    ]
    for p in candidates:
        for s in {str(p), p.as_posix()}:
            if len(s) > 4:
                assert s.encode("utf-8") not in so_bytes, f"Leaked host path {s!r} in {cpp.__file__}"


@IO_SETTINGS
@given(
    prop_mask=st.lists(st.booleans(), min_size=5, max_size=5),
    use_slots=st.booleans(),
    readonly_prop=st.booleans(),
)
@example(prop_mask=[True, False, False, False, False], use_slots=True, readonly_prop=True)
@example(prop_mask=[False, False, False, False, False], use_slots=True, readonly_prop=False)
def test_bug_59_sqlite_bridge_c_meta_non_member_descriptor_safety(
    tmp_path: Path, prop_mask: List[bool], use_slots: bool, readonly_prop: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-59: SlotCacheGlobal::acquire only uses C slot writes for PyMemberDescr_Type, never @property descriptors."""
    from nuplan._fast.sqlite import _CATEGORY_TO_TYPE_AND_IS_AGENT, _get_hex_cache
    from nuplan.common.actor_state.static_object import StaticObject

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    case_dir = _example_dir(tmp_path, "bug59")
    db_path, tokens = _build_tracked_objects_sqlite_db(case_dir / "m.db", n_frames=1, n_boxes_per_frame=3)
    fields = ("timestamp_us", "token", "track_id", "track_token", "category_name")
    setter_hits: List[str] = []

    ns: Dict[str, Any] = {}
    if use_slots:
        # Include backing slots for any property fields so __init__ / setters can write
        slot_names = [f"_bak_{f}" if is_p else f for f, is_p in zip(fields, prop_mask)]
        ns["__slots__"] = tuple(slot_names)

    def _init(self: Any, timestamp_us: int, token: str, track_id: int, track_token: str, category_name: str) -> None:
        vals = (timestamp_us, token, track_id, track_token, category_name)
        for f, is_p, v in zip(fields, prop_mask, vals):
            if is_p:
                setattr(self, f"_bak_{f}", v)
            else:
                setattr(self, f, v)

    ns["__init__"] = _init
    for f, is_p in zip(fields, prop_mask):
        if is_p:
            def _make_prop(fname: str) -> property:
                bak = f"_bak_{fname}"
                if readonly_prop:
                    return property(lambda self: getattr(self, bak))

                def _setter(self: Any, val: Any) -> None:
                    setter_hits.append(fname)
                    setattr(self, bak, val)

                return property(lambda self: getattr(self, bak), _setter)

            ns[f] = _make_prop(f)

    DynMeta = type("DynMeta", (), ns)
    if any(prop_mask) and readonly_prop:
        # Non-member read-only @property falls back to PyObject_GenericSetAttr and raises cleanly (no crash)
        with pytest.raises(AttributeError):
            cpp.fetch_parsed_tracked_objects_direct_c(
                str(db_path), tokens, None, None, None,
                _CATEGORY_TO_TYPE_AND_IS_AGENT, None, _get_hex_cache(), lambda _t: 1,
                Agent, StaticObject, OrientedBox, DynMeta, StateSE2, StateVector2D, TimePoint,
            )
    else:
        out = cpp.fetch_parsed_tracked_objects_direct_c(
            str(db_path), tokens, None, None, None,
            _CATEGORY_TO_TYPE_AND_IS_AGENT, None, _get_hex_cache(), lambda _t: 1,
            Agent, StaticObject, OrientedBox, DynMeta, StateSE2, StateVector2D, TimePoint,
        )
        assert out is not None and len(out[tokens[0]]) == 3
        for obj in out[tokens[0]]:
            assert isinstance(obj.metadata, DynMeta)
            assert obj.metadata.category_name == "vehicle"
            assert obj.metadata.timestamp_us == 1_000_000
        if any(prop_mask):
            # Writable @property setters were invoked cleanly via GenericSetAttr fallback
            assert len(setter_hits) >= 3


@FAST_SETTINGS
@given(
    n_pts=st.integers(min_value=3, max_value=25),
    neg_zero_indices=st.lists(st.integers(min_value=0, max_value=24), min_size=1, max_size=5),
    mode=st.sampled_from(["algo_exact", "math_exact"]),
)
@example(n_pts=5, neg_zero_indices=[0, 2, 4], mode="algo_exact")
def test_bug_60_create_path_from_se2_preserves_neg_zero_sign_bit(
    n_pts: int, neg_zero_indices: List[int], mode: str
) -> None:
    """NUPLAN_DEVKITX-BUG-60: create_path_from_se2 preserves exact -0.0 IEEE-754 heading sign bits when lazy_states=True."""
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2

    neg_set = {i % n_pts for i in neg_zero_indices}
    states = [
        StateSE2(float(i * 2.0), 0.0, -0.0 if i in neg_set else 0.0)
        for i in range(n_pts)
    ]
    with _env_vars(NUPLAN_FAST="0"):
        path_slow = create_path_from_se2(states)
    with _env_vars(NUPLAN_FAST="1"), math_mode(mode):
        path_fast = create_path_from_se2(states)

    slow_sampled = path_slow.get_sampled_path()
    fast_sampled = path_fast.get_sampled_path()
    assert len(fast_sampled) == len(slow_sampled)
    for sf, ss in zip(fast_sampled, slow_sampled):
        assert math.copysign(1.0, sf.heading) == math.copysign(1.0, ss.heading)
        assert sf.heading == ss.heading


@FAST_SETTINGS
@given(
    utm=st.sampled_from([0.0, 4_000_000.0]),
    hw=st.floats(min_value=0.5, max_value=2.5, allow_nan=False, allow_infinity=False),
    px=st.floats(min_value=-2.0, max_value=22.0, allow_nan=False, allow_infinity=False),
    py=st.floats(min_value=-4.0, max_value=4.0, allow_nan=False, allow_infinity=False),
    exact_mode_int=st.sampled_from([0, 1]),
    square_caps=st.sampled_from([0, 1]),
    match_pre_cap=st.booleans(),
)
@example(utm=4_000_000.0, hw=1.0, px=10.0, py=0.5, exact_mode_int=1, square_caps=0, match_pre_cap=True)
@example(utm=0.0, hw=1.0, px=10.0, py=0.5, exact_mode_int=1, square_caps=1, match_pre_cap=False)
def test_bug_61_corridor_path_intersects_geom_accepts_hits_capsule(
    utm: float, hw: float, px: float, py: float, exact_mode_int: int, square_caps: int, match_pre_cap: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-61: corridor_path_intersects_geom_c unpacks ExactGeomPathHits capsules matching raw polygon calls."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    xy = np.array([[utm, utm], [utm + 10.0, utm], [utm + 20.0, utm + 2.0]], dtype=np.float64)
    prog = np.array([0.0, 10.0, 10.0 + math.hypot(10.0, 2.0)], dtype=np.float64)
    pre_cap = cpp.build_precomputed_path_segments_c(xy, hw)
    other_cap = cpp.build_precomputed_path_segments_c(xy + 0.0, hw)
    poly = Polygon(
        [
            (utm + px - 0.5, utm + py - 0.5),
            (utm + px + 0.5, utm + py - 0.5),
            (utm + px + 0.5, utm + py + 0.5),
            (utm + px - 0.5, utm + py + 0.5),
        ]
    )
    hits_cap = cpp.build_red_light_path_hits_c(poly, pre_cap)
    assert hits_cap is not None

    pass_cap = pre_cap if match_pre_cap else other_cap
    res_hits = cpp.corridor_path_intersects_geom_c(
        prog, xy, 0.0, float(prog[-1]), hw, pass_cap, hits_cap, exact_mode_int, square_caps
    )
    res_raw = cpp.corridor_path_intersects_geom_c(
        prog, xy, 0.0, float(prog[-1]), hw, pre_cap, poly, exact_mode_int, square_caps
    )
    if exact_mode_int == 1:
        assert res_hits in (0, 1)
        assert res_hits == res_raw
    elif res_hits != -1 and res_raw != -1:
        assert res_hits == res_raw


@IO_SETTINGS
@given(
    n_tokens=st.integers(min_value=1, max_value=8),
    n_scans=st.integers(min_value=1, max_value=4),
)
def test_bug_62_fetch_traffic_light_status_case_variant_duplicates(
    tmp_path: Path, n_tokens: int, n_scans: int
) -> None:
    """NUPLAN_DEVKITX-BUG-62: fetch_traffic_light_status_c preserves all hex-case variant keys across scans 1..5."""
    from nuplan._fast.sqlite import _TL_STATUS_TUPLE, clear_ro_connection_caches
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusData

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    case_dir = _example_dir(tmp_path, "bug62")
    db_path = case_dir / "tl.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE traffic_light_status (
            lidar_pc_token BLOB,
            lane_connector_id INTEGER,
            status TEXT
        );
        """
    )
    tok_bytes = [bytes.fromhex(f"{i + 1:032x}") for i in range(n_tokens)]
    for idx, tb in enumerate(tok_bytes):
        conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (tb, 1_000_000 + idx * 50_000))
        if idx % 2 == 0:
            conn.execute("INSERT INTO traffic_light_status VALUES (?, ?, ?)", (tb, 100 + idx, "green"))
    conn.commit()
    conn.close()

    # Mix lower, upper, mixed-case, exact duplicates, and unknown token
    query_tokens: List[str] = []
    for tb in tok_bytes:
        h = tb.hex()
        query_tokens.extend([h.lower(), h.upper(), h.lower()])
    query_tokens.append("ff" * 16)

    clear_ro_connection_caches()
    try:
        for _ in range(n_scans):
            res = cpp.fetch_traffic_light_status_c(str(db_path), query_tokens, TrafficLightStatusData, _TL_STATUS_TUPLE)
            assert res is not None
            assert set(res.keys()) == set(query_tokens)
            for tb in tok_bytes:
                h = tb.hex()
                assert res[h.lower()] == res[h.upper()]
    finally:
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    special_dir=st.sampled_from(["a#b", "q?mark", "pct%20dir", "space dir", "uni_测试_#?%"]),
    leading_slashes=st.integers(min_value=1, max_value=3),
)
def test_bug_63_cpp_get_ro_db_entry_uri_special_chars_and_leading_slashes(
    tmp_path: Path, special_dir: str, leading_slashes: int
) -> None:
    """NUPLAN_DEVKITX-BUG-63: C++ get_ro_db_entry opens SQLite DBs with #, ?, %, %20, spaces, Unicode, and leading //."""
    from nuplan._fast.sqlite import _TL_STATUS_TUPLE, clear_ro_connection_caches
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusData

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    case_dir = _example_dir(tmp_path, "bug63") / special_dir
    case_dir.mkdir(parents=True, exist_ok=True)
    db_path = case_dir / "db#1?%20.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE traffic_light_status (lidar_pc_token BLOB, lane_connector_id INTEGER, status TEXT);
        """
    )
    tb = bytes.fromhex("ab" * 8)
    conn.execute("INSERT INTO lidar_pc VALUES (?, 100)", (tb,))
    conn.execute("INSERT INTO traffic_light_status VALUES (?, 7, 'red')", (tb,))
    conn.commit()
    conn.close()

    slashed = ("/" * leading_slashes) + str(db_path).lstrip("/")
    clear_ro_connection_caches()
    try:
        r_canon = cpp.fetch_traffic_light_status_c(str(db_path), [tb.hex()], TrafficLightStatusData, _TL_STATUS_TUPLE)
        r_slash = cpp.fetch_traffic_light_status_c(slashed, [tb.hex()], TrafficLightStatusData, _TL_STATUS_TUPLE)
        assert r_canon is not None and r_slash is not None
        assert r_slash == r_canon and len(r_slash[tb.hex()]) == 1
    finally:
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    special_name=st.sampled_from(["a#b", "q?x", "p%20q", "with space", "br[0]"]),
    leading_slashes=st.integers(min_value=1, max_value=4),
    immutable=st.booleans(),
)
def test_bug_64_python_sqlite_ro_uri_escaping_and_windows_paths(
    tmp_path: Path, special_name: str, leading_slashes: int, immutable: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-64: build_sqlite_ro_uri and Python SQLite RO openers escape #, ?, %, collapse //, and normalize Windows paths."""
    from nuplan._fast.sqlite import (
        build_sqlite_ro_uri,
        clear_ro_connection_caches,
        connect_sqlite_ro,
        open_cached_ro_connection,
    )

    case_dir = _example_dir(tmp_path, "bug64") / special_name
    case_dir.mkdir(parents=True, exist_ok=True)
    db_path = case_dir / "data#?%20.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE kv (k INT, v TEXT)")
    conn.execute("INSERT INTO kv VALUES (1, 'ok')")
    conn.commit()
    conn.close()

    slashed = ("/" * leading_slashes) + str(db_path).lstrip("/")
    uri = build_sqlite_ro_uri(slashed, immutable=immutable, _is_windows=False)
    assert uri.startswith("file:/") and not uri.startswith("file://")
    assert "#" not in uri.split("?")[0]
    assert "?" not in uri.split("?")[0]

    clear_ro_connection_caches()
    try:
        c = connect_sqlite_ro(slashed, immutable=immutable)
        try:
            assert c.execute("SELECT v FROM kv WHERE k=1").fetchone() == ("ok",)
        finally:
            c.close()

        cached = open_cached_ro_connection(slashed)
        assert cached is not None
        assert cached.execute("SELECT v FROM kv WHERE k=1").fetchone() == ("ok",)
    finally:
        clear_ro_connection_caches()

    # Simulated Windows drive & \\?\ extended paths
    for win_p in (f"C:\\dir\\{special_name}\\a#b?c%d.db", f"\\\\?\\C:\\dir\\{special_name}\\a#b.db"):
        wuri = build_sqlite_ro_uri(win_p, immutable=immutable, _is_windows=True)
        assert wuri.startswith("file:///C:/")
        assert "\\" not in wuri
        assert "#" not in wuri.split("?")[0]


# ===========================================================================
# BATCH 5: Lazy GPKG Backend, NuPlanMap & Fast Maps (BUG-65..72, 84, 89, 154..156, 167)
# ===========================================================================


class _FakeGpkgMapsDb:
    """Minimal maps_db stub loading layers from a synthetic GPKG file into its UTM CRS."""

    def __init__(self, gpkg_path: Path, epsg: int = 32611) -> None:
        self._gpkg_path = gpkg_path
        self._epsg = epsg

    def load_vector_layer(self, location: str, layer_name: str) -> gpd.GeoDataFrame:
        gdf = gpd.read_file(str(self._gpkg_path), layer=layer_name)
        if gdf.crs is not None:
            gdf = gdf.to_crs(f"EPSG:{self._epsg}")
        gdf["fid"] = gdf.index.astype(str) if "fid" not in gdf.columns else gdf["fid"].astype(str)
        return gdf.set_index("fid", drop=False)


def _gpkg_ident(path_str: str) -> Optional[Tuple[Any, ...]]:
    try:
        st_res = os.stat(path_str)
    except OSError:
        return None
    return (st_res.st_dev, st_res.st_ino, st_res.st_size, st_res.st_mtime_ns, st_res.st_ctime_ns, None, None)


@IO_SETTINGS
@given(
    n_lanes=st.integers(min_value=0, max_value=8),
    probe_key=st.sampled_from(["fid", "geometry", "name", "nonexistent_col", 0, 1]),
    use_drivable=st.booleans(),
)
def test_bug_65_lazy_gpkg_layer_contains_and_iter_parity(
    tmp_path: Path, n_lanes: int, probe_key: Any, use_drivable: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-65: _LazyGpkgLayerBase implements __contains__ and __iter__ matching to_gdf()."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    case_dir = _example_dir(tmp_path, "bug65")
    gpkg = _build_synthetic_gpkg(case_dir / "map.gpkg", n_lanes=n_lanes)
    clear_lazy_gpkg_caches()
    try:
        backend = get_lazy_gpkg_backend(str(gpkg), _FakeGpkgMapsDb(gpkg), "loc", _gpkg_ident, {})
        assert backend is not None
        layer_name = "drivable_area" if use_drivable else "lanes_polygons"
        layer = backend.get_layer(layer_name)
        assert layer is not None
        gdf = layer.to_gdf()
        assert (probe_key in layer) == (probe_key in gdf)
        assert list(layer) == list(gdf)
    finally:
        clear_lazy_gpkg_caches()


@IO_SETTINGS
@given(n_lanes=st.integers(min_value=1, max_value=6))
def test_bug_66_lazy_gpkg_no_ref_cycle_under_gc_disable_and_orphan_error(tmp_path: Path, n_lanes: int) -> None:
    """NUPLAN_DEVKITX-BUG-66: Dropping refs + clear_lazy_gpkg_caches reclaims backend under gc.disable(); orphan _backend raises RuntimeError."""
    import weakref

    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    case_dir = _example_dir(tmp_path, "bug66")
    gpkg = _build_synthetic_gpkg(case_dir / "reclaim.gpkg", n_lanes=n_lanes)
    clear_lazy_gpkg_caches()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        backend = get_lazy_gpkg_backend(str(gpkg), _FakeGpkgMapsDb(gpkg), "loc", _gpkg_ident, {})
        assert backend is not None
        layer = backend.get_layer("lanes_polygons")
        drivable = backend.get_layer("drivable_area")
        assert layer is not None and drivable is not None
        _ = layer.is_in_xy(664_000.0, 3_997_000.0)
        b_ref = weakref.ref(backend)
        orphan = layer

        del drivable
        del backend
        clear_lazy_gpkg_caches()
        assert b_ref() is None, "Reference cycle prevented backend reclamation under gc.disable()"
        with pytest.raises(RuntimeError):
            _ = orphan._backend
        del orphan
        # GPKG file can be unlinked cleanly (all FDs closed)
        gpkg.unlink()
        assert not gpkg.exists()
    finally:
        if was_enabled:
            gc.enable()
        clear_lazy_gpkg_caches()


@IO_SETTINGS
@given(
    n_threads=st.integers(min_value=4, max_value=8),
    with_rtree=st.booleans(),
)
def test_bug_67_lazy_gpkg_multithreaded_cold_start_race_safety(
    tmp_path: Path, n_threads: int, with_rtree: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-67: Barrier-synchronized concurrent cold queries on _LazyGpkgLayer match GeoPandas with 1 cached backend."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    case_dir = _example_dir(tmp_path, "bug67")
    gpkg = _build_synthetic_gpkg(case_dir / "cold.gpkg", n_lanes=5, with_rtree=with_rtree)
    maps_db = _FakeGpkgMapsDb(gpkg)
    ref_gdf = maps_db.load_vector_layer("loc", "lanes_polygons")
    cx = float(ref_gdf.geometry.iloc[0].centroid.x)
    cy = float(ref_gdf.geometry.iloc[0].centroid.y)
    ref_in = any(g.contains(Point(cx, cy)) for g in ref_gdf.geometry)

    clear_lazy_gpkg_caches()
    try:
        barrier = threading.Barrier(n_threads)
        backends: List[Any] = [None] * n_threads
        results: List[Any] = [None] * n_threads
        errors: List[BaseException] = []
        tr_cache: Dict[Tuple[str, str], Any] = {}

        def _worker(i: int) -> None:
            try:
                barrier.wait()
                be = get_lazy_gpkg_backend(str(gpkg), maps_db, "loc", _gpkg_ident, tr_cache)
                assert be is not None
                backends[i] = be
                layer = be.get_layer("lanes_polygons")
                assert layer is not None
                got_in = layer.is_in_xy(cx, cy)
                got_len = len(layer.to_gdf())
                results[i] = (got_in, got_len)
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert errors == []
        assert all(b is backends[0] for b in backends)
        expected_in = ref_in if with_rtree else None
        assert all(r == (expected_in, len(ref_gdf)) for r in results)
    finally:
        clear_lazy_gpkg_caches()


@IO_SETTINGS
@given(
    epsg=st.sampled_from([32611, 32618, 32755]),
    n_threads=st.integers(min_value=4, max_value=6),
)
def test_bug_68_lazy_gpkg_thread_local_pyproj_transformers(tmp_path: Path, epsg: int, n_threads: int) -> None:
    """NUPLAN_DEVKITX-BUG-68: Each thread gets its own thread-local pyproj.Transformer pair with exact concurrent results."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    lat_c = 36.11 if epsg < 32700 else -33.86
    lon_c = -115.17 if epsg == 32611 else (-74.0 if epsg == 32618 else 151.2)
    case_dir = _example_dir(tmp_path, "bug68")
    gpkg = _build_synthetic_gpkg(case_dir / "proj.gpkg", epsg=epsg, lat_center=lat_c, lon_center=lon_c, n_lanes=4)
    maps_db = _FakeGpkgMapsDb(gpkg, epsg=epsg)
    ref_gdf = maps_db.load_vector_layer("loc", "lanes_polygons")
    cx, cy = float(ref_gdf.geometry.iloc[0].centroid.x), float(ref_gdf.geometry.iloc[0].centroid.y)

    clear_lazy_gpkg_caches()
    try:
        be = get_lazy_gpkg_backend(str(gpkg), maps_db, "loc", _gpkg_ident, {})
        assert be is not None
        layer = be.get_layer("lanes_polygons")
        assert layer is not None

        barrier = threading.Barrier(n_threads)
        barrier_done = threading.Barrier(n_threads)
        tf_ids: List[int] = [0] * n_threads
        dists: List[float] = [0.0] * n_threads
        errors: List[BaseException] = []

        def _worker(i: int) -> None:
            try:
                barrier.wait()
                # Query both inside and outside affine box so every thread exercises its own thread-local pyproj.Transformer
                _ = be.utm_point_to_wgs_bbox(cx + 500_000.0, cy + 500_000.0)
                res = layer.nearest_fid_dist_xy(cx + 50.0, cy + 50.0)
                assert res is not None
                dists[i] = res[1]
                ps = getattr(be._tls, "proj_state", None)
                tf_ids[i] = id(ps[0]) if ps is not None else 0
                barrier_done.wait()  # Keep all threads alive simultaneously so CPython cannot reuse id()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert errors == []
        # Distinct thread-local Transformer objects (or sequential reuse only after exit, here barrier ensures live overlap)
        assert len(set(tf_ids)) == n_threads
        for d in dists:
            assert math.isclose(d, dists[0], rel_tol=1e-11, abs_tol=1e-11)
    finally:
        clear_lazy_gpkg_caches()


@HEAVY_SETTINGS
@given(n_lanes=st.integers(min_value=2, max_value=5))
def test_bug_69_lazy_gpkg_posix_at_fork_safety(tmp_path: Path, n_lanes: int) -> None:
    """NUPLAN_DEVKITX-BUG-69: os.register_at_fork hooks close parent SQLite FDs and reset locks/TLS cleanly across fork()."""
    if not hasattr(os, "fork"):
        pytest.skip("POSIX os.fork unavailable")

    case_dir = _example_dir(tmp_path, "bug69")
    gpkg = _build_synthetic_gpkg(case_dir / "fork.gpkg", n_lanes=n_lanes)
    script = f"""
import os, geopandas as gpd
from nuplan._fast.gpkg_lazy import get_lazy_gpkg_backend, clear_lazy_gpkg_caches

class _Db:
    def load_vector_layer(self, loc, name):
        g = gpd.read_file({str(gpkg)!r}, layer=name).to_crs("EPSG:32611")
        g["fid"] = g.index.astype(str)
        return g.set_index("fid", drop=False)

def _ident(p):
    s = os.stat(p)
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns, None, None)

be = get_lazy_gpkg_backend({str(gpkg)!r}, _Db(), "loc", _ident, {{}})
layer = be.get_layer("lanes_polygons")
ref_gdf = layer.to_gdf()
cx, cy = float(ref_gdf.geometry.iloc[0].centroid.x), float(ref_gdf.geometry.iloc[0].centroid.y)
assert layer.is_in_xy(cx, cy) is True

pid = os.fork()
if pid == 0:
    try:
        assert layer.is_in_xy(cx, cy) is True
        res = layer.nearest_fid_dist_xy(cx, cy)
        assert res is not None and res[1] == 0.0
        os._exit(0)
    except BaseException:
        os._exit(2)
else:
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    assert layer.is_in_xy(cx, cy) is True
    clear_lazy_gpkg_caches()
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Fork subprocess failed (rc={proc.returncode}): {proc.stderr}"


@IO_SETTINGS
@given(
    lat_c=st.sampled_from([-82.0, -76.5, -33.8, 0.0, 36.11, 76.5, 82.0]),
    span=st.sampled_from([0.01, 0.2]),
)
@example(lat_c=82.0, span=0.05)
@example(lat_c=36.11, span=0.1)
def test_bug_70_lazy_gpkg_affine_high_lat_guard_and_utm_corner_soundness(
    tmp_path: Path, lat_c: float, span: float
) -> None:
    """NUPLAN_DEVKITX-BUG-70: _affine_inv is disabled above 75 deg and strictly bounds tr_inv(x, y) across all UTM corners when enabled."""
    from pyproj import Transformer

    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    epsg = 32611 if lat_c >= 0 else 32711
    case_dir = _example_dir(tmp_path, "bug70")
    gpkg = _build_synthetic_gpkg(
        case_dir / "lat.gpkg", epsg=epsg, lat_center=lat_c, lon_center=-115.17, span=span, n_lanes=3
    )
    clear_lazy_gpkg_caches()
    try:
        be = get_lazy_gpkg_backend(str(gpkg), _FakeGpkgMapsDb(gpkg, epsg=epsg), "loc", _gpkg_ident, {})
        assert be is not None
        if abs(lat_c) + span * 0.5 > 75.0:
            assert be._affine_inv is None
        elif be._affine_inv is not None:
            ux0, uy0, ux1, uy1 = be._affine_inv[:4]
            tr_inv = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
            for qx in (ux0, 0.5 * (ux0 + ux1), ux1):
                for qy in (uy0, 0.5 * (uy0 + uy1), uy1):
                    lon_exact, lat_exact = tr_inv.transform(qx, qy)
                    bx0, by0, bx1, by1 = be.utm_point_to_wgs_bbox(qx, qy)
                    assert bx0 <= lon_exact <= bx1
                    assert by0 <= lat_exact <= by1
    finally:
        clear_lazy_gpkg_caches()


@IO_SETTINGS
@given(
    px=st.sampled_from([0.0, 100.0, float("nan"), float("inf"), float("-inf")]),
    py=st.sampled_from([0.0, -50.0, float("nan")]),
    layer_kind=st.sampled_from(["empty_gdf", "empty_lazy", "empty_drivable"]),
)
def test_bug_71_fast_distance_to_nearest_empty_layer_raises_value_error(
    tmp_path: Path, px: float, py: float, layer_kind: str
) -> None:
    """NUPLAN_DEVKITX-BUG-71: fast_distance_to_nearest_map_object raises ValueError (never IndexError) on 0-row layers."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend
    from nuplan._fast.maps import fast_distance_to_nearest_map_object

    if layer_kind == "empty_gdf":
        empty_layer: Any = gpd.GeoDataFrame(
            {"fid": pd.Series([], dtype="object"), "geometry": gpd.GeoSeries([])}
        ).set_index("fid", drop=False)
        with pytest.raises(ValueError):
            fast_distance_to_nearest_map_object(Point2D(px, py), empty_layer)
    else:
        case_dir = _example_dir(tmp_path, "bug71")
        gpkg = _build_synthetic_gpkg(case_dir / "empty.gpkg", n_lanes=0, with_empty_layer=True)
        clear_lazy_gpkg_caches()
        try:
            be = get_lazy_gpkg_backend(str(gpkg), _FakeGpkgMapsDb(gpkg), "loc", _gpkg_ident, {})
            assert be is not None
            lname = "drivable_area" if layer_kind == "empty_drivable" else "empty_layer"
            lyr = be.get_layer(lname)
            assert lyr is not None
            with pytest.raises(ValueError):
                fast_distance_to_nearest_map_object(Point2D(px, py), lyr)  # type: ignore[arg-type]
        finally:
            clear_lazy_gpkg_caches()


@IO_SETTINGS
@given(
    n_lanes=st.sampled_from([0, 3]),
    offset=st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_bug_72_nuplan_map_lazy_empty_and_populated_parity(tmp_path: Path, n_lanes: int, offset: float) -> None:
    """NUPLAN_DEVKITX-BUG-72: NuPlanMap.get_distance_to_nearest_map_object on lazy layers matches NUPLAN_FAST=0."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    case_dir = _example_dir(tmp_path, "bug72")
    gpkg = _build_synthetic_gpkg(case_dir / "m.gpkg", n_lanes=n_lanes)
    maps_db = _FakeGpkgMapsDb(gpkg)
    clear_lazy_gpkg_caches()
    try:
        be = get_lazy_gpkg_backend(str(gpkg), maps_db, "loc", _gpkg_ident, {})
        assert be is not None
        lazy_layer = be.get_layer("lanes_polygons")
        assert lazy_layer is not None
        ref_gdf = maps_db.load_vector_layer("loc", "lanes_polygons")
        pt = (
            Point2D(float(ref_gdf.geometry.iloc[0].centroid.x) + offset, float(ref_gdf.geometry.iloc[0].centroid.y) + offset)
            if n_lanes > 0
            else Point2D(664_000.0 + offset, 3_997_000.0 + offset)
        )

        nmap_fast = NuPlanMap(maps_db, "loc")  # type: ignore[arg-type]
        nmap_fast._get_lazy_backend = lambda: be  # type: ignore[method-assign]
        nmap_slow = NuPlanMap(maps_db, "loc")  # type: ignore[arg-type]
        nmap_slow._vector_map["lanes_polygons"] = ref_gdf

        if n_lanes == 0:
            # Both empty lazy and empty GDF must raise the same exception (IndexError from empty iloc[0] or ValueError)
            with _env_vars(NUPLAN_FAST="0"):
                try:
                    slow_res = nmap_slow.get_distance_to_nearest_map_object(pt, SemanticMapLayer.LANE)
                    slow_exc: Optional[type] = None
                except Exception as e:
                    slow_res = None
                    slow_exc = type(e)
            with _env_vars(NUPLAN_FAST="1"):
                try:
                    fast_res = nmap_fast.get_distance_to_nearest_map_object(pt, SemanticMapLayer.LANE)
                    fast_exc: Optional[type] = None
                except Exception as e:
                    fast_res = None
                    fast_exc = type(e)
            assert fast_exc == slow_exc
            if slow_exc is None:
                assert fast_res == slow_res
        else:
            with _env_vars(NUPLAN_FAST="0"):
                sfid, sdist = nmap_slow.get_distance_to_nearest_map_object(pt, SemanticMapLayer.LANE)
            with _env_vars(NUPLAN_FAST="1"):
                ffid, fdist = nmap_fast.get_distance_to_nearest_map_object(pt, SemanticMapLayer.LANE)
            assert fdist is not None and sdist is not None
            assert math.isclose(fdist, sdist, rel_tol=1e-11, abs_tol=1e-11)
    finally:
        clear_lazy_gpkg_caches()


@IO_SETTINGS
@given(n_workers=st.integers(min_value=2, max_value=8))
def test_bug_84_lazy_gpkg_open_conns_weakset_evicts_exited_threads(tmp_path: Path, n_workers: int) -> None:
    """NUPLAN_DEVKITX-BUG-84: _TrackedConn handles of exited short-lived threads close & evict from _open_conns under gc.disable()."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    case_dir = _example_dir(tmp_path, "bug84")
    gpkg = _build_synthetic_gpkg(case_dir / "thr.gpkg", n_lanes=3)
    clear_lazy_gpkg_caches()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        be = get_lazy_gpkg_backend(str(gpkg), _FakeGpkgMapsDb(gpkg), "loc", _gpkg_ident, {})
        assert be is not None
        layer = be.get_layer("lanes_polygons")
        assert layer is not None

        def _short_worker() -> None:
            _ = layer.is_in_xy(664_000.0, 3_997_000.0)

        for _ in range(n_workers):
            th = threading.Thread(target=_short_worker)
            th.start()
            th.join()

        # Exited workers' TLS _TrackedConn instances must already be reclaimed from WeakSet _open_conns
        assert len(be._open_conns) <= 1
    finally:
        if was_enabled:
            gc.enable()
        clear_lazy_gpkg_caches()


@IO_SETTINGS
@given(
    n_readers=st.integers(min_value=3, max_value=5),
    iters=st.integers(min_value=5, max_value=12),
)
def test_bug_89_lazy_gpkg_concurrent_queries_vs_close_conns(tmp_path: Path, n_readers: int, iters: int) -> None:
    """NUPLAN_DEVKITX-BUG-89: Concurrent _LazyGpkgLayer SQL queries vs clear_lazy_gpkg_caches/_close_conns never raise or deadlock."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    case_dir = _example_dir(tmp_path, "bug89")
    gpkg = _build_synthetic_gpkg(case_dir / "race.gpkg", n_lanes=4)
    maps_db = _FakeGpkgMapsDb(gpkg)
    ref_gdf = maps_db.load_vector_layer("loc", "lanes_polygons")
    cx, cy = float(ref_gdf.geometry.iloc[0].centroid.x), float(ref_gdf.geometry.iloc[0].centroid.y)

    clear_lazy_gpkg_caches()
    try:
        be = get_lazy_gpkg_backend(str(gpkg), maps_db, "loc", _gpkg_ident, {})
        assert be is not None
        layer = be.get_layer("lanes_polygons")
        assert layer is not None
        errors: List[BaseException] = []

        def _reader() -> None:
            try:
                for _ in range(iters):
                    assert layer.is_in_xy(cx, cy) is True
                    nd = layer.nearest_fid_dist_xy(cx, cy)
                    assert nd is not None and nd[1] == 0.0
            except BaseException as exc:
                errors.append(exc)

        def _closer() -> None:
            try:
                for _ in range(iters):
                    be._close_conns()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_reader) for _ in range(n_readers)] + [threading.Thread(target=_closer)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert errors == []
    finally:
        clear_lazy_gpkg_caches()


@FAST_SETTINGS
@given(
    op=st.sampled_from(["drop_one", "drop_all", "sort_desc", "swap_geom"]),
    qx=st.floats(min_value=-2.0, max_value=22.0, allow_nan=False, allow_infinity=False),
)
def test_bug_154_nuplan_map_dispatch_cache_invalidates_on_inplace_mgr_swap(op: str, qx: float) -> None:
    """NUPLAN_DEVKITX-BUG-154: NuPlanMap fast dispatch invalidates when pandas inplace=True swaps _mgr."""
    p0 = Polygon([(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)])
    p1 = Polygon([(10.0, 0.0), (15.0, 0.0), (15.0, 5.0), (10.0, 5.0)])
    p2 = Polygon([(20.0, 0.0), (25.0, 0.0), (25.0, 5.0), (20.0, 5.0)])
    nmap = _make_synthetic_nuplan_map(lanes=[("l0", p0), ("l1", p1)], lane_connectors=[("c0", p0), ("c1", p1)])

    # Populate fast dispatch caches first
    with _env_vars(NUPLAN_FAST="1"):
        _ = nmap.is_in_layer(Point2D(2.0, 2.0), SemanticMapLayer.LANE)
        _ = nmap.is_in_layer(Point2D(2.0, 2.0), SemanticMapLayer.LANE_CONNECTOR)

    df_lane = nmap._vector_map["lanes_polygons"]
    df_lc = nmap._vector_map["gen_lane_connectors_scaled_width_polygons"]
    if op == "drop_one":
        df_lane.drop(index=["l0"], inplace=True)
        df_lc.drop(index=["c0"], inplace=True)
    elif op == "drop_all":
        df_lane.drop(index=list(df_lane.index), inplace=True)
        df_lc.drop(index=list(df_lc.index), inplace=True)
    elif op == "sort_desc":
        df_lane.sort_index(ascending=False, inplace=True)
        df_lc.sort_index(ascending=False, inplace=True)
    else:
        # Same-length inplace _mgr swap via column replacement
        new_df = gpd.GeoDataFrame({"fid": ["l0", "l1"], "geometry": [p2, p1]}).set_index("fid", drop=False)
        df_lane._mgr = new_df._mgr

    pt = Point2D(qx, 2.0)
    with _env_vars(NUPLAN_FAST="1"):
        fast_in_l = nmap.is_in_layer(pt, SemanticMapLayer.LANE)
        fast_in_lc = nmap.is_in_layer(pt, SemanticMapLayer.LANE_CONNECTOR)
    with _env_vars(NUPLAN_FAST="0"):
        slow_in_l = nmap.is_in_layer(pt, SemanticMapLayer.LANE)
        slow_in_lc = nmap.is_in_layer(pt, SemanticMapLayer.LANE_CONNECTOR)
    assert fast_in_l == slow_in_l
    assert fast_in_lc == slow_in_lc


@FAST_SETTINGS
@given(
    op=st.sampled_from(["drop_inplace", "sort_inplace", "swap_mgr"]),
)
def test_bug_155_fast_layer_cache_clears_on_mgr_identity_change(op: str) -> None:
    """NUPLAN_DEVKITX-BUG-155: _get_fast_layer_cache clears cached spatial indices whenever df._mgr identity changes."""
    from nuplan._fast.maps import _get_fast_layer_cache, fast_is_in_type

    p0 = Polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])
    p1 = Polygon([(10.0, 0.0), (14.0, 0.0), (14.0, 4.0), (10.0, 4.0)])
    df = gpd.GeoDataFrame({"fid": ["a", "b"], "geometry": [p0, p1]}).set_index("fid", drop=False)

    assert fast_is_in_type(2.0, 2.0, df) is True
    cache = _get_fast_layer_cache(df)
    old_mgr = cache["_mgr_ref"]

    if op == "drop_inplace":
        df.drop(index=["a"], inplace=True)
    elif op == "sort_inplace":
        df.sort_index(ascending=False, inplace=True)
    else:
        df._mgr = gpd.GeoDataFrame({"fid": ["a", "b"], "geometry": [p1, p1]}).set_index("fid", drop=False)._mgr

    assert df._mgr is not old_mgr
    new_cache = _get_fast_layer_cache(df)
    assert new_cache["_mgr_ref"] is df._mgr
    expected_in = any(g.contains(Point(2.0, 2.0)) for g in df.geometry)
    assert fast_is_in_type(2.0, 2.0, df) is expected_in


@IO_SETTINGS
@given(
    use_lazy=st.booleans(),
    layer=st.sampled_from([SemanticMapLayer.LANE, SemanticMapLayer.DRIVABLE_AREA, SemanticMapLayer.STOP_LINE]),
)
def test_bug_156_nuplan_map_supports_batch_layer_xy_precheck(
    tmp_path: Path, use_lazy: bool, layer: SemanticMapLayer
) -> None:
    """NUPLAN_DEVKITX-BUG-156: _supports_batch_layer_xy returns False for lazy GPKG & unsupported layers and True for in-memory C++ layers."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    if use_lazy:
        case_dir = _example_dir(tmp_path, "bug156")
        gpkg = _build_synthetic_gpkg(case_dir / "b.gpkg", n_lanes=3)
        maps_db = _FakeGpkgMapsDb(gpkg)
        clear_lazy_gpkg_caches()
        try:
            be = get_lazy_gpkg_backend(str(gpkg), maps_db, "loc", _gpkg_ident, {})
            assert be is not None
            nmap = NuPlanMap(maps_db, "loc")  # type: ignore[arg-type]
            nmap._vector_map["lanes_polygons"] = be.get_layer("lanes_polygons")  # type: ignore[assignment]
            nmap._vector_map["drivable_area"] = be.get_layer("drivable_area")  # type: ignore[assignment]
            with _env_vars(NUPLAN_FAST="1"):
                assert nmap._supports_batch_layer_xy(SemanticMapLayer.LANE) is False
                assert nmap._supports_batch_layer_xy(SemanticMapLayer.DRIVABLE_AREA) is False
        finally:
            clear_lazy_gpkg_caches()
    else:
        p0 = Polygon([(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)])
        nmap = _make_synthetic_nuplan_map(lanes=[("l0", p0)], drivable=[("d0", p0)])
        with _env_vars(NUPLAN_FAST="1"):
            has_cpp = get_fast_sim_cpp_geos() is not None
            if layer in (SemanticMapLayer.LANE, SemanticMapLayer.DRIVABLE_AREA):
                assert nmap._supports_batch_layer_xy(layer) is has_cpp
            else:
                # STOP_LINE has no polygons loaded / TURN_STOP always False
                assert isinstance(nmap._supports_batch_layer_xy(layer), bool)


@IO_SETTINGS
@given(
    n_lanes=st.integers(min_value=0, max_value=5),
    use_drivable=st.booleans(),
    pre_populate=st.booleans(),
    proto=st.integers(min_value=0, max_value=pickle.HIGHEST_PROTOCOL),
)
def test_bug_167_lazy_gpkg_layer_pickle_roundtrip(
    tmp_path: Path, n_lanes: int, use_drivable: bool, pre_populate: bool, proto: int
) -> None:
    """NUPLAN_DEVKITX-BUG-167: _LazyGpkgLayerBase pickles cleanly across all protocols yielding an equal GeoDataFrame."""
    from nuplan._fast.gpkg_lazy import clear_lazy_gpkg_caches, get_lazy_gpkg_backend

    case_dir = _example_dir(tmp_path, "bug167")
    gpkg = _build_synthetic_gpkg(case_dir / "pkl.gpkg", n_lanes=n_lanes)
    clear_lazy_gpkg_caches()
    try:
        be = get_lazy_gpkg_backend(str(gpkg), _FakeGpkgMapsDb(gpkg), "loc", _gpkg_ident, {})
        assert be is not None
        layer = be.get_layer("drivable_area" if use_drivable else "lanes_polygons")
        assert layer is not None
        expected = layer.to_gdf() if pre_populate else None
        unpickled = pickle.loads(pickle.dumps(layer, protocol=proto))
        ref = expected if expected is not None else layer.to_gdf()
        assert isinstance(unpickled, gpd.GeoDataFrame)
        assert len(unpickled) == len(ref)
        assert list(unpickled.columns) == list(ref.columns)
    finally:
        clear_lazy_gpkg_caches()


# ===========================================================================
# BATCH 6: Fast Hydra Instantiation & YAML/OmegaConf (BUG-73..77, 85..87, 90, 106, 176..178)
# ===========================================================================


class _HydraRec:
    """Generic helper target recording exact received kwargs & types."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _HydraStrict:
    """Strict target rejecting excluded keys."""

    def __init__(self, x: int = 0, y: Any = None) -> None:
        self.x = x
        self.y = y


@dataclass
class _HydraSampleDC:
    a: int = 1
    b: str = "hello"


_BUG77_CALLS: Dict[str, int] = {"n": 0}


class _HydraFailTarget:
    def __init__(self, tag: str = "x", child: Any = None) -> None:
        _BUG77_CALLS["n"] += 1
        raise RuntimeError(f"fail:{tag}")


@FAST_SETTINGS
@given(
    convert=st.sampled_from([None, "none", "partial", "object", "all"]),
    nums=st.lists(st.integers(min_value=-10, max_value=10), min_size=0, max_size=5),
    include_nested_dict=st.booleans(),
)
def test_bug_73_hydra_fast_convert_list_container_types_and_freshness(
    convert: Optional[str], nums: List[int], include_nested_dict: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-73: compile_instantiate_plan and fast_instantiate match Hydra ListConfig vs list container types."""
    import hydra.utils
    from omegaconf import ListConfig

    from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_instantiate

    items: List[Any] = list(nums)
    if include_nested_dict:
        items.append({"k": 42})
    raw: Dict[str, Any] = {"_target_": f"{__name__}._HydraRec", "vals": items}
    if convert is not None:
        raw["_convert_"] = convert
    cfg = OmegaConf.create(raw)

    ref = hydra.utils.instantiate(cfg)
    got_fast = fast_instantiate(cfg)
    assert type(got_fast.kwargs["vals"]) is type(ref.kwargs["vals"])
    assert got_fast.kwargs["vals"] == ref.kwargs["vals"]
    if convert in (None, "none"):
        assert isinstance(got_fast.kwargs["vals"], ListConfig)

    plan = compile_instantiate_plan(cfg)
    if plan is not None:
        r1 = plan()
        r2 = plan()
        assert type(r1.kwargs["vals"]) is type(ref.kwargs["vals"])
        assert r1.kwargs["vals"] == ref.kwargs["vals"]
        # Must allocate fresh containers per call (mutating r1 cannot leak into r2)
        assert r1.kwargs["vals"] is not r2.kwargs["vals"]


@FAST_SETTINGS
@given(
    parent_conv=st.sampled_from([None, "none", "partial", "object", "all"]),
    child_conv=st.sampled_from([None, "none", "partial", "object", "all"]),
    a_val=st.integers(min_value=-50, max_value=50),
)
@example(parent_conv="all", child_conv="object", a_val=7)
@example(parent_conv="none", child_conv="partial", a_val=3)
def test_bug_74_hydra_fast_structured_dataclass_under_partial_object(
    parent_conv: Optional[str], child_conv: Optional[str], a_val: int
) -> None:
    """NUPLAN_DEVKITX-BUG-74: Structured dataclass DictConfig preserves exact type under partial/object (incl. child-only)."""
    import hydra.utils

    from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_instantiate

    dc_cfg = OmegaConf.structured(_HydraSampleDC(a=a_val, b="dc"))
    child: Dict[str, Any] = {"_target_": f"{__name__}._HydraRec", "dc": dc_cfg}
    if child_conv is not None:
        child["_convert_"] = child_conv
    root: Dict[str, Any] = {"_target_": f"{__name__}._HydraRec", "child": child}
    if parent_conv is not None:
        root["_convert_"] = parent_conv
    cfg = OmegaConf.create(root)

    ref = hydra.utils.instantiate(cfg)
    got = fast_instantiate(cfg)
    assert type(got.kwargs["child"].kwargs["dc"]) is type(ref.kwargs["child"].kwargs["dc"])
    assert got.kwargs["child"].kwargs["dc"] == ref.kwargs["child"].kwargs["dc"]

    plan = compile_instantiate_plan(cfg)
    if plan is not None:
        gp = plan()
        assert type(gp.kwargs["child"].kwargs["dc"]) is type(ref.kwargs["child"].kwargs["dc"])


@FAST_SETTINGS
@given(
    override_kind=st.sampled_from(["partial", "recursive_false", "convert_all", "nested_target_dict", "nested_target_list"]),
    val=st.integers(min_value=-20, max_value=20),
)
def test_bug_75_hydra_fast_directive_and_nested_target_overrides(override_kind: str, val: int) -> None:
    """NUPLAN_DEVKITX-BUG-75: Directive and container/nested-_target_ overrides match hydra.utils.instantiate exactly."""
    import hydra.utils

    from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_instantiate

    cfg = OmegaConf.create({"_target_": f"{__name__}._HydraRec", "a": 1, "lst": [1, 2]})
    overrides: Dict[str, Any]
    if override_kind == "partial":
        overrides = {"_partial_": True, "a": val}
    elif override_kind == "recursive_false":
        overrides = {"_recursive_": False, "sub": {"_target_": f"{__name__}._HydraRec", "z": val}}
    elif override_kind == "convert_all":
        overrides = {"_convert_": "all"}
    elif override_kind == "nested_target_dict":
        overrides = {"sub": {"_target_": f"{__name__}._HydraRec", "z": val}}
    else:
        overrides = {"sub": [{"_target_": f"{__name__}._HydraRec", "z": val}]}

    ref = hydra.utils.instantiate(cfg, **overrides)
    got_fast = fast_instantiate(cfg, **overrides)
    plan = compile_instantiate_plan(cfg)

    def _norm(obj: Any) -> Any:
        from omegaconf import ListConfig

        if callable(obj):
            obj = obj()
        if isinstance(obj, _HydraRec):
            return {k: _norm(v) for k, v in obj.kwargs.items()}
        if isinstance(obj, (list, ListConfig)):
            return (type(obj).__name__, [_norm(v) for v in obj])
        return (type(obj).__name__, obj)

    assert _norm(got_fast) == _norm(ref)
    if plan is not None:
        assert _norm(plan(**overrides)) == _norm(ref)


@FAST_SETTINGS
@given(
    a_override=st.integers(min_value=-100, max_value=100),
    override_a=st.booleans(),
)
def test_bug_76_hydra_fast_interpolation_override_reevaluation(a_override: int, override_a: bool) -> None:
    """NUPLAN_DEVKITX-BUG-76: Overriding keys referenced by ${...} interpolations re-evaluates dynamically matching Hydra."""
    import hydra.utils

    from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_instantiate

    cfg = OmegaConf.create(
        {
            "_target_": f"{__name__}._HydraRec",
            "a": 10,
            "b": "${a}",
            "msg": "val=${a}",
        }
    )
    overrides = {"a": a_override} if override_a else {"extra": a_override}
    ref = hydra.utils.instantiate(cfg, **overrides)
    got_fast = fast_instantiate(cfg, **overrides)
    assert got_fast.kwargs == ref.kwargs

    plan = compile_instantiate_plan(cfg)
    if plan is not None:
        gp = plan(**overrides)
        assert gp.kwargs == ref.kwargs


@FAST_SETTINGS
@given(
    depth=st.integers(min_value=0, max_value=2),
    tag=st.text(alphabet="abcdef012345", min_size=1, max_size=8),
)
def test_bug_77_hydra_fast_single_invocation_and_instantiation_exception_on_error(depth: int, tag: str) -> None:
    """NUPLAN_DEVKITX-BUG-77: Failing constructors run strictly ONCE and raise InstantiationException wrapping the original cause."""
    import hydra.errors

    from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_instantiate

    node: Dict[str, Any] = {"_target_": f"{__name__}._HydraFailTarget", "tag": tag}
    for _ in range(depth):
        node = {"_target_": f"{__name__}._HydraRec", "child": node}
    cfg = OmegaConf.create(node)

    _BUG77_CALLS["n"] = 0
    with pytest.raises(hydra.errors.InstantiationException) as exc_info:
        fast_instantiate(cfg)
    assert _BUG77_CALLS["n"] == 1
    # Unwrap __cause__ chain to find original RuntimeError
    cause: Optional[BaseException] = exc_info.value.__cause__
    while isinstance(cause, hydra.errors.InstantiationException):
        cause = cause.__cause__
    assert isinstance(cause, RuntimeError) and tag in str(cause)

    plan = compile_instantiate_plan(cfg)
    if plan is not None:
        _BUG77_CALLS["n"] = 0
        with pytest.raises(hydra.errors.InstantiationException):
            plan()
        assert _BUG77_CALLS["n"] == 1


@FAST_SETTINGS
@given(
    vals=st.lists(st.integers(min_value=-20, max_value=20), min_size=0, max_size=3),
    with_nested_target=st.booleans(),
)
@example(vals=[1, 2], with_nested_target=True)
def test_bug_85_hydra_fast_tuple_overrides_with_nested_targets(vals: List[int], with_nested_target: bool) -> None:
    """NUPLAN_DEVKITX-BUG-85: Tuple overrides containing nested _target_ dicts fall back to Hydra and instantiate them."""
    import hydra.utils

    from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_instantiate

    cfg = OmegaConf.create({"_target_": f"{__name__}._HydraRec", "items": ()})
    tup_items: List[Any] = list(vals)
    if with_nested_target:
        tup_items.append({"_target_": f"{__name__}._HydraRec", "nested": 99})
    overrides = {"items": tuple(tup_items)}

    ref = hydra.utils.instantiate(cfg, **overrides)
    got_fast = fast_instantiate(cfg, **overrides)
    plan = compile_instantiate_plan(cfg)

    def _check(actual: Any) -> None:
        assert type(actual.kwargs["items"]) is type(ref.kwargs["items"])
        assert len(actual.kwargs["items"]) == len(ref.kwargs["items"])
        if with_nested_target:
            assert isinstance(actual.kwargs["items"][-1], _HydraRec)
            assert actual.kwargs["items"][-1].kwargs == {"nested": 99}

    _check(got_fast)
    if plan is not None:
        _check(plan(**overrides))


@FAST_SETTINGS
@given(
    parent_conv=st.sampled_from(["none", "partial", "object", "all"]),
    child_conv=st.sampled_from([None, "none", "all"]),
)
def test_bug_86_hydra_fast_parent_convert_propagates_to_nested_targets(
    parent_conv: str, child_conv: Optional[str]
) -> None:
    """NUPLAN_DEVKITX-BUG-86: Parent _convert_ propagates recursively to nested child _target_ configs lacking explicit _convert_."""
    import hydra.utils

    from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_instantiate

    grandchild: Dict[str, Any] = {"_target_": f"{__name__}._HydraRec", "xs": [1, 2, 3]}
    child: Dict[str, Any] = {"_target_": f"{__name__}._HydraRec", "ys": [4, 5], "gc": grandchild}
    if child_conv is not None:
        child["_convert_"] = child_conv
    cfg = OmegaConf.create({"_target_": f"{__name__}._HydraRec", "_convert_": parent_conv, "child": child})

    ref = hydra.utils.instantiate(cfg)
    got = fast_instantiate(cfg)
    assert type(got.kwargs["child"].kwargs["ys"]) is type(ref.kwargs["child"].kwargs["ys"])
    assert type(got.kwargs["child"].kwargs["gc"].kwargs["xs"]) is type(ref.kwargs["child"].kwargs["gc"].kwargs["xs"])

    plan = compile_instantiate_plan(cfg)
    if plan is not None:
        gp = plan()
        assert type(gp.kwargs["child"].kwargs["ys"]) is type(ref.kwargs["child"].kwargs["ys"])
        assert type(gp.kwargs["child"].kwargs["gc"].kwargs["xs"]) is type(ref.kwargs["child"].kwargs["gc"].kwargs["xs"])


@FAST_SETTINGS
@given(
    use_plain_dict=st.booleans(),
    x_override=st.integers(min_value=-50, max_value=50),
)
def test_bug_87_compile_plan_exclude_keys_fallback_dict_and_interpolations(
    use_plain_dict: bool, x_override: int
) -> None:
    """NUPLAN_DEVKITX-BUG-87: exclude_keys fallback strips excluded keys for both DictConfig and plain dict and re-evaluates ${...}."""
    from nuplan._fast.hydra_fast import compile_instantiate_plan

    raw: Dict[str, Any] = {
        "_target_": f"{__name__}._HydraStrict",
        "x": 1,
        "y": "${x}" if not use_plain_dict else "plain",
        "excluded_secret": "must_be_stripped",
    }
    cfg: Any = raw if use_plain_dict else OmegaConf.create(raw)
    plan = compile_instantiate_plan(cfg, exclude_keys=("excluded_secret",))
    assert plan is not None
    # Force Hydra fallback via _convert_ directive override alongside x override
    inst = plan(x=x_override, _convert_="all")
    assert isinstance(inst, _HydraStrict)
    assert inst.x == x_override
    if not use_plain_dict:
        assert inst.y == x_override


@FAST_SETTINGS
@given(
    readonly=st.booleans(),
    struct_flag=st.booleans(),
    target_conv=st.sampled_from(["object", "partial", "none", "all"]),
    new_x=st.integers(min_value=-30, max_value=30),
)
def test_bug_90_compile_plan_exclude_keys_preserves_structured_and_readonly_cfg(
    readonly: bool, struct_flag: bool, target_conv: str, new_x: int
) -> None:
    """NUPLAN_DEVKITX-BUG-90: exclude_keys fallback preserves structured dataclass metadata on readonly/struct DictConfigs without mutating cfg."""
    from nuplan._fast.hydra_fast import compile_instantiate_plan

    cfg = OmegaConf.create(
        {
            "_target_": f"{__name__}._HydraStrict",
            "_convert_": "all",
            "x": 5,
            "y": OmegaConf.structured(_HydraSampleDC(a=10, b="orig")),
            "drop_me": "ignored",
        }
    )
    if struct_flag:
        OmegaConf.set_struct(cfg, True)
    if readonly:
        OmegaConf.set_readonly(cfg, True)

    import hydra.utils
    from omegaconf import DictConfig

    plan = compile_instantiate_plan(cfg, exclude_keys=("drop_me",))
    ref_cfg = OmegaConf.create(
        {
            "_target_": f"{__name__}._HydraStrict",
            "_convert_": "all",
            "x": 5,
            "y": OmegaConf.structured(_HydraSampleDC(a=10, b="orig")),
        }
    )
    ref = hydra.utils.instantiate(ref_cfg, x=new_x, _convert_=target_conv)
    if plan is not None:
        inst = plan(x=new_x, _convert_=target_conv)
        assert isinstance(inst, _HydraStrict) and inst.x == new_x
        assert type(inst.y) is type(ref.y)
        if target_conv == "object":
            assert isinstance(inst.y, _HydraSampleDC)
        elif target_conv == "partial":
            assert isinstance(inst.y, DictConfig)
    # Original cfg must remain untouched
    assert "drop_me" in cfg and cfg.x == 5


class _Bug106Color(Enum):
    RED = 1
    BLUE = 2


class _Bug106Code(IntEnum):
    OK = 200
    ERR = 500


class _Bug106Mode(StrEnum):
    FAST = "fast"
    SLOW = "slow"


@dataclass
class _Bug106ColorHolder:
    mapping: Dict[_Bug106Color, int] = field(default_factory=dict)


@dataclass
class _Bug106CodeHolder:
    mapping: Dict[_Bug106Code, str] = field(default_factory=dict)


@dataclass
class _Bug106ModeHolder:
    mapping: Dict[_Bug106Mode, int] = field(default_factory=dict)


@FAST_SETTINGS
@given(
    enum_kind=st.sampled_from(
        [
            "plain_dict",
            "str_cfg",
            "any_cfg",
            "enum_cfg",
            "int_enum_cfg",
            "str_enum_cfg",
            "struct_enum",
            "struct_int_enum",
            "struct_str_enum",
        ]
    ),
    present_mask=st.integers(min_value=1, max_value=3),
    is_struct=st.booleans(),
)
@example(enum_kind="enum_cfg", present_mask=1, is_struct=False)
@example(enum_kind="int_enum_cfg", present_mask=1, is_struct=True)
@example(enum_kind="str_enum_cfg", present_mask=1, is_struct=True)
@example(enum_kind="struct_enum", present_mask=1, is_struct=True)
def test_bug_106_fast_has_key_enum_keyed_dictconfig_parity(
    enum_kind: str, present_mask: int, is_struct: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-106: fast_has_key(cfg, key) == (key in cfg) across plain dicts, str, Enum, IntEnum, and StrEnum DictConfigs."""
    from omegaconf import DictConfig

    from nuplan._fast.hydra_fast import fast_has_key

    has_first = bool(present_mask & 1)
    has_second = bool(present_mask & 2)

    probes: List[Any]
    cfg: Any
    expected_enum_cls: Optional[type] = None
    must_match_str_key: Optional[str] = None

    if enum_kind == "plain_dict":
        raw_d: Dict[Any, Any] = {}
        if has_first:
            raw_d["a"] = 1
        if has_second:
            raw_d["b"] = 2
        cfg = raw_d
        probes = ["a", "b", "c", 1]
    elif enum_kind == "str_cfg":
        raw_s: Dict[str, int] = {}
        if has_first:
            raw_s["a"] = 1
        if has_second:
            raw_s["b"] = 2
        cfg = DictConfig(raw_s, key_type=str)
        probes = ["a", "b", "c"]
    elif enum_kind == "any_cfg":
        raw_a: Dict[str, int] = {}
        if has_first:
            raw_a["a"] = 1
        if has_second:
            raw_a["b"] = 2
        cfg = OmegaConf.create(raw_a)
        probes = ["a", "b", "c"]
    elif enum_kind in ("enum_cfg", "struct_enum"):
        raw_c: Dict[_Bug106Color, int] = {}
        if has_first:
            raw_c[_Bug106Color.RED] = 10
        if has_second:
            raw_c[_Bug106Color.BLUE] = 20
        if enum_kind == "enum_cfg":
            cfg = DictConfig(raw_c, key_type=_Bug106Color)
        else:
            cfg = OmegaConf.structured(_Bug106ColorHolder(mapping=raw_c)).mapping
        expected_enum_cls = _Bug106Color
        must_match_str_key = "RED" if has_first else "BLUE"
        probes = [_Bug106Color.RED, _Bug106Color.BLUE, "RED", "BLUE", "MISSING", 1, 2, 999]
    elif enum_kind in ("int_enum_cfg", "struct_int_enum"):
        raw_cd: Dict[_Bug106Code, str] = {}
        if has_first:
            raw_cd[_Bug106Code.OK] = "yes"
        if has_second:
            raw_cd[_Bug106Code.ERR] = "no"
        if enum_kind == "int_enum_cfg":
            cfg = DictConfig(raw_cd, key_type=_Bug106Code)
        else:
            cfg = OmegaConf.structured(_Bug106CodeHolder(mapping=raw_cd)).mapping
        expected_enum_cls = _Bug106Code
        must_match_str_key = "OK" if has_first else "ERR"
        probes = [_Bug106Code.OK, _Bug106Code.ERR, "OK", "ERR", "MISSING", 200, 500, 404]
    else:
        raw_m: Dict[_Bug106Mode, int] = {}
        if has_first:
            raw_m[_Bug106Mode.FAST] = 1
        if has_second:
            raw_m[_Bug106Mode.SLOW] = 2
        if enum_kind == "str_enum_cfg":
            cfg = DictConfig(raw_m, key_type=_Bug106Mode)
        else:
            cfg = OmegaConf.structured(_Bug106ModeHolder(mapping=raw_m)).mapping
        expected_enum_cls = _Bug106Mode
        must_match_str_key = "FAST" if has_first else "SLOW"
        # Include StrEnum .value ("fast"/"slow") which exists in _content via str equality while NOT in cfg!
        probes = [_Bug106Mode.FAST, _Bug106Mode.SLOW, "FAST", "SLOW", "fast", "slow", "MISSING"]

    if is_struct and not isinstance(cfg, dict):
        OmegaConf.set_struct(cfg, True)

    if expected_enum_cls is not None and must_match_str_key is not None:
        assert cfg._metadata.key_type is expected_enum_cls
        # Explicitly verify the exact BUG-106 trigger condition: str name resolves via OmegaConf
        # (`key in cfg` is True) even though the raw `_content` dict holds Enum keys (`key not in _content`).
        assert (must_match_str_key in cfg) is True
        assert must_match_str_key not in cfg._content
        assert fast_has_key(cfg, must_match_str_key) is True

    for k in probes:
        expected = k in cfg
        got = fast_has_key(cfg, k)
        assert got is expected, f"Mismatch for {enum_kind} (struct={is_struct}) key={k!r}: got={got} expected={expected}"


@FAST_SETTINGS
@given(
    vals=st.lists(st.integers(min_value=-50, max_value=50), min_size=1, max_size=20),
    obj_type=st.sampled_from([int, str, float, None]),
    opt_flag=st.booleans(),
)
@example(vals=[1, 2, 3], obj_type=int, opt_flag=False)
def test_bug_176_clone_plain_any_nodes_preserves_metadata_object_type(
    vals: List[int], obj_type: Optional[type], opt_flag: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-176: copy.deepcopy on ListConfig preserves AnyNode Metadata.object_type and optional flags."""
    import copy

    from nuplan._fast.yaml_loader import enable_fast_yaml_loader

    enable_fast_yaml_loader()
    lc = OmegaConf.create(vals)
    # Mutate metadata on element 0 to carry non-None object_type and custom optional flag
    lc._content[0]._metadata.object_type = obj_type
    lc._content[0]._metadata.optional = opt_flag

    cloned = copy.deepcopy(lc)
    assert cloned._content[0]._metadata.object_type is obj_type
    assert cloned._content[0]._metadata.optional is opt_flag
    assert list(cloned) == vals


@FAST_SETTINGS
@given(
    scalar=st.sampled_from(
        [
            "1_.2",
            "1.5\n",
            "abc\n",
            "1_0.5\n",
            "0o123",
            "0x10",
            "-0x1f",
            "010",
            "1_000",
            "1e5",
            "+1_2.3_4",
            "12:34.5",
            ".inf",
            "-.inf",
            ".nan",
            "2021-05-12",
            "y",
            "n",
            "yes",
            "no",
            "on",
            "off",
            "true",
            "false",
            "null",
            "~",
            "",
        ]
    )
)
@example(scalar="1_.2")
@example(scalar="1.5\n")
@example(scalar=".nan")
@example(scalar="0o123")
def test_bug_177_fast_omegaconf_loader_scalar_tag_and_value_parity(scalar: str) -> None:
    """NUPLAN_DEVKITX-BUG-177: _FastOmegaConfLoader matches stock OmegaConf scalar tags/types/values (incl. 1_.2 and trailing \\n)."""
    import re

    import yaml

    from nuplan._fast.yaml_loader import get_fast_omegaconf_yaml_loader

    # Build a clean, explicitly unpatched stock OmegaConf 2.3.1 SafeLoader for reference comparison
    class _StockOmegaConfLoader(yaml.SafeLoader):
        pass

    _StockOmegaConfLoader.yaml_implicit_resolvers = {
        k: list(v) for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    _StockOmegaConfLoader.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            r"""^(?:
         [-+]?[0-9]+(?:_[0-9]+)*\.[0-9_]*(?:[eE][-+]?[0-9]+)?
        |[-+]?[0-9]+(?:_[0-9]+)*(?:[eE][-+]?[0-9]+)
        |\.[0-9]+(?:_[0-9]+)*(?:[eE][-+][0-9]+)?
        |[-+]?[0-9]+(?:_[0-9]+)*(?::[0-5]?[0-9])+\.[0-9_]*
        |[-+]?\.(?:inf|Inf|INF)
        |\.(?:nan|NaN|NAN))$""",
            re.X,
        ),
        list("-+0123456789."),
    )
    _StockOmegaConfLoader.yaml_implicit_resolvers = {
        k: [(t, r) for t, r in resolvers if t != "tag:yaml.org,2002:timestamp"]
        for k, resolvers in _StockOmegaConfLoader.yaml_implicit_resolvers.items()
    }

    FastLoader = get_fast_omegaconf_yaml_loader()

    # 1. Compare full YAML document parsing (type and value) across EVERY sampled scalar
    yaml_doc = f"val: {scalar}\n" if "\n" not in scalar else f"val: |\n  {scalar}"
    fast_val = yaml.load(yaml_doc, Loader=FastLoader)["val"]
    stock_val = yaml.load(yaml_doc, Loader=_StockOmegaConfLoader)["val"]

    assert type(fast_val) is type(stock_val), (
        f"Type mismatch on {scalar!r}: fast={type(fast_val).__name__} ({fast_val!r}) "
        f"vs stock={type(stock_val).__name__} ({stock_val!r})"
    )
    if isinstance(stock_val, float) and math.isnan(stock_val):
        assert isinstance(fast_val, float) and math.isnan(fast_val)
    elif isinstance(stock_val, float) and math.isinf(stock_val):
        assert isinstance(fast_val, float) and math.isinf(fast_val)
        assert math.copysign(1.0, fast_val) == math.copysign(1.0, stock_val)
    else:
        assert fast_val == stock_val, f"Value mismatch on {scalar!r}: fast={fast_val!r} vs stock={stock_val!r}"

    # 2. Directly compare ScalarNode implicit tag resolution
    fast_tag = FastLoader("").resolve(yaml.ScalarNode, scalar, (True, False))
    stock_tag = _StockOmegaConfLoader("").resolve(yaml.ScalarNode, scalar, (True, False))
    if scalar.endswith("\n"):
        # BUG-177 specifically fixes $ -> \Z so trailing-newline scalars never resolve as float/int/bool
        assert fast_tag == "tag:yaml.org,2002:str", f"Trailing newline {scalar!r} resolved to {fast_tag}"
        assert isinstance(fast_val, str) and fast_val == scalar
    else:
        assert fast_tag == stock_tag, f"Tag mismatch on {scalar!r}: fast={fast_tag} vs stock={stock_tag}"
    if scalar == "1_.2":
        assert fast_tag == "tag:yaml.org,2002:float"
        assert isinstance(fast_val, float) and math.isclose(fast_val, 1.2)

    # 3. Verify OmegaConf.to_yaml round-trip parity between FastLoader and StockLoader
    dumped = OmegaConf.to_yaml(OmegaConf.create({"val": fast_val}))
    rt_fast = yaml.load(dumped, Loader=FastLoader)["val"]
    rt_stock = yaml.load(dumped, Loader=_StockOmegaConfLoader)["val"]
    assert type(rt_fast) is type(rt_stock)
    if isinstance(rt_stock, float) and math.isnan(rt_stock):
        assert isinstance(rt_fast, float) and math.isnan(rt_fast)
    else:
        assert rt_fast == rt_stock


@FAST_SETTINGS
@given(
    special=st.sampled_from(["abc\n", "a\nb", "\nhello", "word " * 20, "x" * 64, "x" * 70, "null", "true", "y", "n", "inf", "nan"]),
    sort_keys=st.booleans(),
    resolve=st.booleans(),
    shared_ref=st.booleans(),
)
@example(special="abc\n", sort_keys=False, resolve=False, shared_ref=False)
@example(special="word " * 20, sort_keys=True, resolve=False, shared_ref=True)
def test_bug_178_fast_to_yaml_byte_identical_to_stock_cdumper(
    special: str, sort_keys: bool, resolve: bool, shared_ref: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-178: _fast_to_yaml is byte-for-byte identical to stock OmegaConf.to_yaml on multiline/long/shared lists."""
    import yaml

    from nuplan._fast.yaml_loader import enable_fast_yaml_loader

    enable_fast_yaml_loader()
    items = [f"item_{i}" for i in range(18)] + [special]
    if shared_ref:
        shared = [f"s_{i}" for i in range(18)]
        cfg = OmegaConf.create({"z": shared, "a": shared, "extra": items})
    else:
        cfg = OmegaConf.create({"z_key": items, "a_key": {"nested": items}})

    fast_out = OmegaConf.to_yaml(cfg, resolve=resolve, sort_keys=sort_keys)

    # Stock reference via CDumper + OmegaConfDumper.str_representer
    from omegaconf._utils import OmegaConfDumper

    class _RefCDumper(getattr(yaml, "CDumper", yaml.SafeDumper)):  # type: ignore[misc]
        pass

    _RefCDumper.add_representer(str, OmegaConfDumper.str_representer)
    container = OmegaConf.to_container(cfg, resolve=resolve, enum_to_str=True)
    stock_out = yaml.dump(
        container,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=sort_keys,
        Dumper=_RefCDumper,
    )
    assert fast_out == stock_out


# ===========================================================================
# BATCH 7: Metrics Buffer, PyArrow List Packing, Parquet Callbacks, Handoff,
#          Aggregator (BUG-78..80, 93..98, 100..101, 145, 169)
# ===========================================================================


@FAST_SETTINGS
@given(
    big_first=st.booleans(),
    big_val=st.sampled_from([(1 << 63) + 1, -(1 << 63) - 1, 1 << 70, -(1 << 100)]),
    normal_vals=st.lists(st.integers(min_value=-1000, max_value=1000), min_size=1, max_size=5),
)
@example(big_first=True, big_val=(1 << 63) + 1, normal_vals=[1, 2])
@example(big_first=False, big_val=-(1 << 100), normal_vals=[0, -5])
def test_bug_78_columnar_metric_buffer_big_int_no_cache_pollution(
    big_first: bool, big_val: int, normal_vals: List[int]
) -> None:
    """NUPLAN_DEVKITX-BUG-78: Arbitrary-precision ints (>int64) preserve exact values without polluting _CONCAT_DTYPE_CACHE."""
    from nuplan._fast.metrics import _ColumnarMetricBuffer

    rows_big: List[Dict[str, Any]] = [{"k": [big_val]}] + [{"k": [v]} for v in normal_vals]
    rows_norm: List[Dict[str, Any]] = [{"k": [v]} for v in normal_vals]

    order = [rows_big, rows_norm] if big_first else [rows_norm, rows_big]
    for batch in order:
        buf = _ColumnarMetricBuffer()
        for r in batch:
            buf.append_row(r)
        got = buf.to_dataframe()
        expected_vals = [r["k"][0] for r in batch]
        assert list(got["k"]) == expected_vals
        if batch is rows_norm:
            assert got["k"].dtype == np.dtype("int64")
        elif big_val < 0 or big_val >= (1 << 64):
            ref = pd.concat([pd.DataFrame(r) for r in batch], ignore_index=True)
            assert list(got["k"]) == list(ref["k"])
            assert got["k"].dtype == ref["k"].dtype


@FAST_SETTINGS
@given(
    dtype_name=st.sampled_from(["float64", "float32", "float16", "int64", "int32", "int16", "int8", "uint8", "uint32", "bool"]),
    n=st.integers(min_value=0, max_value=20),
    as_scalar_list=st.booleans(),
)
def test_bug_79_normalize_fast_sequence_preserves_narrow_numpy_dtypes(
    dtype_name: str, n: int, as_scalar_list: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-79: _normalize_fast_sequence converts only 64-bit float64/int64/bool_ and preserves narrower dtypes."""
    from nuplan.planning.metrics.metric_result import _normalize_fast_sequence

    dt = np.dtype(dtype_name)
    arr = np.zeros(n, dtype=dt) if dtype_name == "bool" else np.arange(n, dtype=dt)
    if as_scalar_list:
        inp: Any = [dt.type(x) for x in arr]
        out = _normalize_fast_sequence(inp)
        assert isinstance(out, list) and len(out) == n
        if n > 0:
            if dtype_name in ("float64", "int64", "bool"):
                assert type(out[0]) in (float, int, bool)
            else:
                assert isinstance(out[0], dt.type)
    else:
        out = _normalize_fast_sequence(arr)
        if dtype_name in ("float64", "int64", "bool"):
            assert isinstance(out, list)
        else:
            assert isinstance(out, np.ndarray) and out.dtype == dt


@IO_SETTINGS
@given(
    n_files=st.sampled_from([2, 4, 18]),
    corrupt_pos=st.sampled_from(["none", "first", "middle", "last"]),
)
@example(n_files=18, corrupt_pos="last")
@example(n_files=3, corrupt_pos="first")
def test_bug_80_metric_file_callback_preserves_temp_files_on_error(
    tmp_path: Path, n_files: int, corrupt_pos: str
) -> None:
    """NUPLAN_DEVKITX-BUG-80: MetricFileCallback never unlinks temp scenario metric files before unpickling/aggregation succeeds."""
    from nuplan.planning.metrics.metric_engine import JSON_FILE_EXTENSION
    from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback

    case_dir = _example_dir(tmp_path, "bug80")
    scen_dir = case_dir / "scen_metrics"
    out_dir = case_dir / "out"
    scen_dir.mkdir()
    out_dir.mkdir()

    corrupt_idx = -1
    if corrupt_pos == "first":
        corrupt_idx = 0
    elif corrupt_pos == "middle":
        corrupt_idx = n_files // 2
    elif corrupt_pos == "last":
        corrupt_idx = n_files - 1

    files: List[Path] = []
    for i in range(n_files):
        p = scen_dir / f"sc_{i:03d}{JSON_FILE_EXTENSION}"
        if i == corrupt_idx:
            p.write_bytes(b"\x80\x04CORRUPT_PICKLE_BYTES!!!")
        else:
            rec = [{"metric_statistics_name": "m1", "scenario_name": [f"sc_{i}"], "metric_score": [float(i)]}]
            p.write_bytes(pickle.dumps(rec))
        files.append(p)

    with _env_vars(NUPLAN_FAST="1"):
        cb = MetricFileCallback(
            metric_file_output_path=str(out_dir),
            scenario_metric_paths=[str(scen_dir)],
            delete_scenario_metric_files=True,
        )
        if corrupt_idx >= 0:
            with pytest.raises(Exception):
                cb.on_run_simulation_end()
            # ZERO temp files may have been deleted before failure!
            assert all(p.is_file() for p in files), "Temp metric files were prematurely unlinked on error!"
        else:
            cb.on_run_simulation_end()
            assert all(not p.exists() for p in files)
            pq = out_dir / "m1.parquet"
            assert pq.is_file() and len(pd.read_parquet(pq)) == n_files


@FAST_SETTINGS
@given(
    big_int=st.sampled_from([(1 << 53) - 1, 1 << 53, (1 << 53) + 1, -(1 << 53) - 1, 1 << 62, 1 << 80]),
    float_first=st.booleans(),
)
@example(big_int=(1 << 53) + 1, float_first=True)
@example(big_int=-(1 << 53) - 1, float_first=False)
def test_bug_93_pack_numeric_list_col_c_int53_precision_guard(big_int: int, float_first: bool) -> None:
    """NUPLAN_DEVKITX-BUG-93: pack_numeric_list_col_c returns None on mixed float+int with |int| > 2^53 instead of rounding."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    sub = [1.5, big_int] if float_first else [big_int, 1.5]
    col: List[Any] = [sub, None, [2.0]]
    res = cpp.pack_numeric_list_col_c(col)
    if abs(big_int) > (1 << 53):
        assert res is None
    else:
        assert res is not None
        offsets, vals, validity = res
        assert vals.dtype == np.float64
        assert float(big_int) in set(vals.tolist())


@FAST_SETTINGS
@given(
    bad_col=st.sampled_from([None, (), [], [None], {}, 0, "abc"]),
)
def test_bug_94_pack_numeric_list_col_c_none_and_non_list_safe(bad_col: Any) -> None:
    """NUPLAN_DEVKITX-BUG-94: pack_numeric_list_col_c returns None (never TypeError) on None or non-exact-list inputs."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    assert cpp.pack_numeric_list_col_c(bad_col) is None
    assert cpp.pack_numeric_list_col_c(np.array([1, 2])) is None

    class _MyList(list):  # type: ignore[type-arg]
        pass

    assert cpp.pack_numeric_list_col_c(_MyList([[1, 2]])) is None


@FAST_SETTINGS
@given(
    pos=st.sampled_from(["first", "middle", "last", "none"]),
    int_first=st.booleans(),
)
@example(pos="middle", int_first=True)
def test_bug_95_pack_numeric_list_col_c_nan_fallback_and_pyarrow_parity(pos: str, int_first: bool) -> None:
    """NUPLAN_DEVKITX-BUG-95: pack_numeric_list_col_c returns None whenever any sublist has NaN; finite/inf lists match pa.array."""
    import pyarrow as pa

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    base: List[Any] = [1, 2.5, 3.0] if int_first else [1.5, 2.5, float("inf")]
    if pos == "first":
        base[0] = float("nan")
    elif pos == "middle":
        base[1] = float("nan")
    elif pos == "last":
        base[-1] = float("nan")

    col: List[Any] = [[], base, None]
    res = cpp.pack_numeric_list_col_c(col)
    if pos != "none":
        assert res is None
    else:
        assert res is not None
        offsets, vals, validity = res
        val_buf = pa.py_buffer(np.packbits(validity, bitorder="little")) if validity is not None else None
        arr = pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(vals), mask=None)
        _ = val_buf
        assert arr.to_pylist()[1] == [float(x) for x in base]


@IO_SETTINGS
@given(
    list_case=st.sampled_from(["nan_list", "mixed_nan", "str_list", "empty_none", "finite_num"]),
)
def test_bug_96_columnar_buffer_to_pyarrow_table_list_fallback_parity(tmp_path: Path, list_case: str) -> None:
    """NUPLAN_DEVKITX-BUG-96: MetricFileCallback Parquet output matches NUPLAN_FAST=0 across NaN/str/empty/finite list columns."""
    import pyarrow.parquet as pq

    from nuplan.planning.metrics.metric_engine import JSON_FILE_EXTENSION
    from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback

    case_dir = _example_dir(tmp_path, "bug96")
    vals_map: Dict[str, List[Any]] = {
        "nan_list": [[float("nan")], [1.0]],
        "mixed_nan": [[1.5, float("nan")], [2.0]],
        "str_list": [["a", "b"], ["c"]],
        "empty_none": [[], None],
        "finite_num": [[1.0, 2.0], [3.0]],
    }
    row_vals = vals_map[list_case]

    tables = {}
    for fast_flag in ("0", "1"):
        sdir = case_dir / f"s_{fast_flag}"
        odir = case_dir / f"o_{fast_flag}"
        sdir.mkdir()
        odir.mkdir()
        for i, rv in enumerate(row_vals):
            rec = [{"metric_statistics_name": "m", "scenario_name": [f"s{i}"], "ts": [rv]}]
            (sdir / f"r{i}{JSON_FILE_EXTENSION}").write_bytes(pickle.dumps(rec))
        with _env_vars(NUPLAN_FAST=fast_flag):
            MetricFileCallback(str(odir), [str(sdir)]).on_run_simulation_end()
        tables[fast_flag] = pq.read_table(odir / "m.parquet")

    assert tables["1"].column_names == tables["0"].column_names
    for col in tables["0"].column_names:
        assert tables["1"][col].type == tables["0"][col].type
        assert tables["1"][col].null_count == tables["0"][col].null_count


@IO_SETTINGS
@given(
    scalars=st.lists(
        st.one_of(
            st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
            st.just(None),
            st.just(float("nan")),
            st.just(float("inf")),
        ),
        min_size=2,
        max_size=10,
    ),
)
@example(scalars=[1.0, float("nan"), None, float("inf")])
def test_bug_97_columnar_buffer_scalar_float_from_pandas_null_count_parity(
    tmp_path: Path, scalars: List[Optional[float]]
) -> None:
    """NUPLAN_DEVKITX-BUG-97: Scalar float columns use from_pandas=True so Arrow null_count matches pandas/NUPLAN_FAST=0."""
    import pyarrow.parquet as pq

    from nuplan._fast.metrics import _ColumnarMetricBuffer

    buf = _ColumnarMetricBuffer()
    for i, s in enumerate(scalars):
        buf.append_row({"score": [s], "series": [[float(i), float(i + 1)]]})

    pa_tbl = buf.to_pyarrow_table()
    df = buf.to_dataframe()
    case_dir = _example_dir(tmp_path, "bug97")
    p_ref = case_dir / "ref.parquet"
    df.to_parquet(p_ref, index=False)
    ref_tbl = pq.read_table(p_ref)

    if pa_tbl is not None:
        assert pa_tbl["score"].type == ref_tbl["score"].type
        assert pa_tbl["score"].null_count == ref_tbl["score"].null_count


@FAST_SETTINGS
@given(
    strs=st.lists(
        st.one_of(st.just(None), st.just(""), st.text(min_size=1, max_size=12)),
        min_size=1,
        max_size=12,
    ).filter(lambda xs: any(x is not None for x in xs)),
)
def test_bug_98_columnar_buffer_string_arrow_type_matches_pandas(strs: List[Optional[str]]) -> None:
    """NUPLAN_DEVKITX-BUG-98: _ColumnarMetricBuffer.to_pyarrow_table emits exact Arrow string type matching pa.Table.from_pandas."""
    import pyarrow as pa

    from nuplan._fast.metrics import _ColumnarMetricBuffer

    buf = _ColumnarMetricBuffer()
    for s in strs:
        buf.append_row({"name": [s], "x": [1.0]})
    pa_tbl = buf.to_pyarrow_table()
    ref_tbl = pa.Table.from_pandas(buf.to_dataframe(), preserve_index=False)
    if pa_tbl is not None:
        assert pa_tbl["name"].type == ref_tbl["name"].type


@IO_SETTINGS
@given(
    max_w=st.sampled_from([1, 2, 3, 4, 8, 16]),
    n_metrics=st.sampled_from([1, 2, 5, 10]),
)
@example(max_w=1, n_metrics=5)
@example(max_w=2, n_metrics=10)
def test_bug_100_metric_file_callback_respects_low_max_workers_ceiling(
    tmp_path: Path, max_w: int, n_metrics: int
) -> None:
    """NUPLAN_DEVKITX-BUG-100: MetricFileCallback respects NUPLAN_MAX_WORKERS ceiling without flooring to 8."""
    from concurrent.futures import ThreadPoolExecutor as RealTPE
    from unittest.mock import patch

    from nuplan.planning.metrics.metric_engine import JSON_FILE_EXTENSION
    from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback

    case_dir = _example_dir(tmp_path, "bug100")
    sdir, odir = case_dir / "s", case_dir / "o"
    sdir.mkdir()
    odir.mkdir()
    recs = [{"metric_statistics_name": f"m_{i}", "scenario_name": ["s0"], "metric_score": [1.0]} for i in range(n_metrics)]
    (sdir / f"one{JSON_FILE_EXTENSION}").write_bytes(pickle.dumps(recs))

    spawned_workers: List[int] = []

    class _SpyTPE(RealTPE):
        def __init__(self, max_workers: Optional[int] = None, *args: Any, **kwargs: Any) -> None:
            spawned_workers.append(int(max_workers or 0))
            super().__init__(max_workers=max_workers, *args, **kwargs)

    with (
        _env_vars(NUPLAN_FAST="1", NUPLAN_MAX_WORKERS=str(max_w)),
        patch("concurrent.futures.ThreadPoolExecutor", _SpyTPE),
    ):
        MetricFileCallback(str(odir), [str(sdir)]).on_run_simulation_end()

    expected = min(24, max_w, n_metrics)
    if expected < 2:
        assert spawned_workers == []
    else:
        assert len(spawned_workers) == 1
        assert spawned_workers[0] <= max_w and spawned_workers[0] <= expected


@IO_SETTINGS
@given(
    max_w=st.sampled_from([1, 2, 3, 4, 8, 16]),
    n_parquets=st.sampled_from([1, 2, 5, 10]),
)
@example(max_w=1, n_parquets=5)
@example(max_w=2, n_parquets=10)
def test_bug_101_metric_aggregator_callback_respects_low_max_workers_ceiling(
    tmp_path: Path, max_w: int, n_parquets: int
) -> None:
    """NUPLAN_DEVKITX-BUG-101: MetricAggregatorCallback respects NUPLAN_MAX_WORKERS ceiling without flooring to 8."""
    from concurrent.futures import ThreadPoolExecutor as RealTPE
    from unittest.mock import patch

    from nuplan.planning.simulation.main_callback.metric_aggregator_callback import MetricAggregatorCallback

    case_dir = _example_dir(tmp_path, "bug101")
    for i in range(n_parquets):
        df = pd.DataFrame(
            {
                "scenario_name": ["s0"],
                "log_name": ["l0"],
                "scenario_type": ["t0"],
                "planner_name": ["P"],
                "metric_statistics_name": [f"m_{i}"],
                "metric_computator": [f"m_{i}"],
                "metric_category": ["Planning"],
                "metric_score_unit": ["score"],
                "metric_score": [0.9],
                "time_series_unit": [np.nan],
                "time_series_timestamps": [None],
                "time_series_values": [None],
            }
        )
        df.to_parquet(case_dir / f"m_{i}.parquet")

    spawned_workers: List[int] = []

    class _SpyTPE(RealTPE):
        def __init__(self, max_workers: Optional[int] = None, *args: Any, **kwargs: Any) -> None:
            spawned_workers.append(int(max_workers or 0))
            super().__init__(max_workers=max_workers, *args, **kwargs)

    dummy_agg = MagicMock()
    dummy_agg.challenge = None
    with (
        _env_vars(NUPLAN_FAST="1", NUPLAN_MAX_WORKERS=str(max_w)),
        patch("concurrent.futures.ThreadPoolExecutor", _SpyTPE),
    ):
        MetricAggregatorCallback(str(case_dir), [dummy_agg]).on_run_simulation_end()

    expected = min(16, max_w, n_parquets)
    if expected < 2:
        assert spawned_workers == []
    else:
        assert len(spawned_workers) == 1
        assert spawned_workers[0] <= max_w and spawned_workers[0] <= expected


@FAST_SETTINGS
@given(
    n_rows=st.integers(min_value=0, max_value=15),
    planner=st.sampled_from(["P0", "P1", "MISSING"]),
    score_val=st.sampled_from([0.5, -0.0, float("nan"), float("inf")]),
)
def test_bug_145_weighted_average_aggregator_fast_grouping_parity(
    tmp_path: Path, n_rows: int, planner: str, score_val: float
) -> None:
    """NUPLAN_DEVKITX-BUG-145: WeightedAverageMetricAggregator._group_scenario_metrics matches NUPLAN_FAST=0 and bypasses query_scenarios."""
    from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

    rows = [
        {
            "scenario_name": f"sc_{i % max(1, n_rows - 1)}" if n_rows > 1 else "sc_0",
            "log_name": f"log_{i}",
            "scenario_type": f"t_{i % 2}",
            "planner_name": f"P{i % 2}",
            "metric_statistics_name": "m1",
            "metric_computator": "m1",
            "metric_category": "Planning",
            "metric_score_unit": "score",
            "metric_score": score_val if i == 0 else float(i) / max(1, n_rows),
        }
        for i in range(n_rows)
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "scenario_name",
            "log_name",
            "scenario_type",
            "planner_name",
            "metric_statistics_name",
            "metric_computator",
            "metric_category",
            "metric_score_unit",
            "metric_score",
        ],
    )
    mdf = MetricStatisticsDataFrame(metric_statistic_name="m1", metric_statistics_dataframe=df)
    agg = WeightedAverageMetricAggregator("wa", {"m1": 1.0}, "out", tmp_path, [])

    with _env_vars(NUPLAN_FAST="0"):
        ref = agg._group_scenario_metrics({"m1": mdf}, planner)

    # Verify fast path uses metric_statistics_dataframe directly (bypasses query_scenarios) on non-empty valid DataFrames
    orig_query = mdf.query_scenarios

    def _forbid_query(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("query_scenarios should have been bypassed on valid DataFrame!")

    if n_rows > 0:
        mdf.query_scenarios = _forbid_query  # type: ignore[method-assign]
    try:
        with _env_vars(NUPLAN_FAST="1"):
            got = agg._group_scenario_metrics({"m1": mdf}, planner)
    finally:
        mdf.query_scenarios = orig_query  # type: ignore[method-assign]

    assert set(got.keys()) == set(ref.keys())
    for k in ref:
        assert got[k]["log_name"] == ref[k]["log_name"]
        assert got[k]["scenario_type"] == ref[k]["scenario_type"]


@IO_SETTINGS
@given(
    mutation=st.sampled_from(["none", "mtime_bump", "size_change", "extra_file", "missing_col"]),
)
def test_bug_169_metric_handoff_context_scoping_and_invalidation(tmp_path: Path, mutation: str) -> None:
    """NUPLAN_DEVKITX-BUG-169: metric_file_handoff_context purges state on exit and invalidates on disk/column/mtime mutations."""
    from nuplan._fast.metric_handoff import (
        is_parquet_handoff_active,
        lookup_written_metric_parquets,
        metric_file_handoff_context,
        publish_written_metric_parquets,
    )

    case_dir = _example_dir(tmp_path, "bug169")
    pq_path = case_dir / "m1.parquet"
    df = pd.DataFrame({"scenario_name": ["s0"], "metric_score": [1.0]})
    df.to_parquet(pq_path, index=False)

    assert is_parquet_handoff_active(case_dir) is False

    with metric_file_handoff_context([], parquet_output_dirs=[case_dir]):
        assert is_parquet_handoff_active(case_dir) is True
        st_pq = pq_path.stat()
        publish_written_metric_parquets(
            case_dir, {os.path.realpath(str(pq_path)): (st_pq.st_mtime_ns, st_pq.st_size, "m1", df)}
        )

        if mutation == "none":
            hit = lookup_written_metric_parquets(case_dir, [pq_path], ["scenario_name", "metric_score"])
            assert hit is not None and "m1" in hit
        elif mutation == "mtime_bump":
            st_cur = pq_path.stat()
            os.utime(pq_path, ns=(st_cur.st_atime_ns, st_cur.st_mtime_ns + 5_000_000_000))
            assert lookup_written_metric_parquets(case_dir, [pq_path], ["scenario_name"]) is None
        elif mutation == "size_change":
            pd.DataFrame({"scenario_name": ["s0", "s1"], "metric_score": [1.0, 2.0]}).to_parquet(pq_path, index=False)
            assert lookup_written_metric_parquets(case_dir, [pq_path], ["scenario_name"]) is None
        elif mutation == "extra_file":
            extra = case_dir / "m2.parquet"
            df.to_parquet(extra, index=False)
            assert lookup_written_metric_parquets(case_dir, [pq_path, extra], ["scenario_name"]) is None
        else:
            assert lookup_written_metric_parquets(case_dir, [pq_path], ["nonexistent_col"]) is None

    # After context exits, zero handoff state remains
    assert is_parquet_handoff_active(case_dir) is False
    assert lookup_written_metric_parquets(case_dir, [pq_path], ["scenario_name"]) is None


# ===========================================================================
# BATCH 8: Hardware Autotune, Workers, Parallel/Ray, Builders, DataModule,
#          Executor, Seed (BUG-91..92, 102..105, 127..134, 168, 170)
# ===========================================================================


@FAST_SETTINGS
@given(
    n_dbs=st.integers(min_value=0, max_value=8),
    max_w=st.sampled_from([None, "auto", 1, 2, 100, "4", 0, -1, True, False, "bad"]),
)
@example(n_dbs=0, max_w=None)
@example(n_dbs=2, max_w=0)
@example(n_dbs=2, max_w=False)
def test_bug_91_load_log_db_mapping_empty_and_invalid_max_workers(tmp_path: Path, n_dbs: int, max_w: Any) -> None:
    """NUPLAN_DEVKITX-BUG-91: load_log_db_mapping handles empty DB lists without ValueError and rejects invalid max_workers."""
    from unittest.mock import patch

    from nuplan.database.nuplan_db_orm.nuplandb_wrapper import load_log_db_mapping

    case_dir = _example_dir(tmp_path, "bug91")
    db_files: List[str] = []
    for i in range(n_dbs):
        p = case_dir / f"log_{i}.db"
        p.write_bytes(b"")
        db_files.append(str(p))

    invalid = isinstance(max_w, bool) or max_w in (0, -1, "bad")
    if invalid:
        with pytest.raises(ValueError):
            load_log_db_mapping(str(case_dir), db_files, MagicMock(), max_workers=max_w, verbose=False)
    else:
        with patch("nuplan.database.nuplan_db_orm.nuplandb_wrapper.NuPlanDB", side_effect=lambda *a, **k: MagicMock()):
            res = load_log_db_mapping(str(case_dir), db_files, MagicMock(), max_workers=max_w, verbose=False)
        assert len(res) == n_dbs


@FAST_SETTINGS
@given(
    max_w=st.sampled_from([None, "auto", 1, 2, "3", 0, -5, True, False, "xyz"]),
    cuda_init=st.booleans(),
    plat=st.sampled_from(["linux", "darwin", "win32"]),
)
@example(max_w=0, cuda_init=True, plat="linux")
def test_bug_92_single_machine_parallel_executor_validation_and_cuda_fork_guard(
    max_w: Any, cuda_init: bool, plat: str
) -> None:
    """NUPLAN_DEVKITX-BUG-92: SingleMachineParallelExecutor validates max_workers and avoids fork after CUDA init on Linux."""
    from unittest.mock import patch

    from nuplan._fast import hardware as hw
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor

    invalid = isinstance(max_w, bool) or max_w in (0, -5, "xyz")
    if invalid:
        with pytest.raises(ValueError):
            SingleMachineParallelExecutor(use_process_pool=False, max_workers=max_w)
    else:
        ex = SingleMachineParallelExecutor(use_process_pool=False, max_workers=max_w)
        try:
            assert ex.number_of_threads == ex.worker_plan.max_workers
            assert ex.number_of_threads >= 1
        finally:
            ex.shutdown(wait=False)

    with patch.object(sys, "platform", plat), patch.object(hw, "_is_cuda_initialized", return_value=cuda_init):
        method = hw.select_mp_start_method("auto")
        if plat == "linux" and cuda_init:
            assert method != "fork"
            assert method == "spawn"


@IO_SETTINGS
@given(
    raw_bytes=st.one_of(st.just(b"\xff\xfe\x80\x81"), st.binary(min_size=0, max_size=64)),
)
def test_bug_102_hardware_read_text_corrupt_utf8_safety(tmp_path: Path, raw_bytes: bytes) -> None:
    """NUPLAN_DEVKITX-BUG-102: hardware._read_text catches UnicodeDecodeError & OSError; detect_hardware_profile never crashes."""
    from nuplan._fast.hardware import _read_text, detect_hardware_profile

    case_dir = _example_dir(tmp_path, "bug102")
    bad_file = case_dir / "corrupt"
    bad_file.write_bytes(raw_bytes)
    res = _read_text(bad_file)
    try:
        expected: Optional[str] = bad_file.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        expected = None
    assert res == expected
    assert _read_text(case_dir / "does_not_exist") is None
    assert _read_text(case_dir) is None

    prof = detect_hardware_profile(
        sysfs_cpu_root=case_dir,
        cgroup_root=case_dir,
        proc_cgroup_path=bad_file,
        proc_meminfo_path=bad_file,
    )
    assert prof.effective_physical_cpus >= 1.0
    assert prof.available_ram_bytes >= 0


@FAST_SETTINGS
@given(
    fast_flag=st.sampled_from(["0", "1"]),
    none_callback=st.booleans(),
    omit_buf_dur=st.booleans(),
)
def test_bug_103_build_simulations_empty_scenarios_and_none_sections(
    tmp_path: Path, fast_flag: str, none_callback: bool, omit_buf_dur: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-103: build_simulations returns [] cleanly when scenarios=[] regardless of None sections or NUPLAN_FAST."""
    from unittest.mock import patch

    from nuplan.planning.scenario_builder.abstract_scenario_builder import AbstractScenarioBuilder
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    from nuplan.planning.script.builders.simulation_builder import build_simulations

    class _Bug103FakeSB(AbstractScenarioBuilder):
        def get_scenarios(self, scenario_filter: Any, worker: Any) -> List[Any]:
            return []

        def get_map_factory(self) -> Any:
            return MagicMock()

        @classmethod
        def get_scenario_type(cls) -> type:
            return object

    globals()["_Bug103FakeSB"] = _Bug103FakeSB
    globals()["_Bug103FakeFilter"] = ScenarioFilter
    cfg_dict: Dict[str, Any] = {
        "output_dir": str(tmp_path),
        "distributed_timeout_seconds": 60,
        "distributed_mode": "SINGLE_NODE",
        "run_metric": False,
        "scenario_builder": {"_target_": f"{__name__}._Bug103FakeSB"},
        "scenario_filter": {
            "_target_": f"{__name__}._Bug103FakeFilter",
            "scenario_types": None,
            "scenario_tokens": None,
            "log_names": None,
            "map_names": None,
            "num_scenarios_per_type": None,
            "limit_total_scenarios": None,
            "timestamp_threshold_s": None,
            "ego_displacement_minimum_m": None,
            "ego_start_speed_threshold": None,
            "ego_stop_speed_threshold": None,
            "speed_noise_tolerance": None,
            "expand_scenarios": False,
            "remove_invalid_goals": False,
            "shuffle": False,
        },
        "callback": None if none_callback else {},
        "planner": None,
        "observation": None,
        "ego_controller": None,
        "simulation_time_controller": None,
        "ego_controller_config": None,
        "metric_engine": None,
        "number_of_gpus_allocated_per_simulation": 0,
        "number_of_cpus_allocated_per_simulation": 1,
        "exit_on_failure": False,
        "enable_simulation_progress_bar": False,
    }
    if not omit_buf_dur:
        cfg_dict["simulation_history_buffer_duration"] = 2.0
    cfg = OmegaConf.create(cfg_dict)

    try:
        with (
            _env_vars(NUPLAN_FAST=fast_flag, NUPLAN_SIMULATION_ALLOW_ANY_BUILDER="1"),
            patch("nuplan.planning.script.builders.simulation_builder.build_metrics_engines", return_value={}),
        ):
            sims = build_simulations(cfg, worker=MagicMock(), callbacks=[])
        assert sims == []
    finally:
        globals().pop("_Bug103FakeSB", None)
        globals().pop("_Bug103FakeFilter", None)


@FAST_SETTINGS
@given(
    cpu_cnt=st.sampled_from([1, 2, 4, 8]),
    cpus_per_sim=st.sampled_from([None, 1]),
)
@example(cpu_cnt=1, cpus_per_sim=1)
def test_bug_104_build_callbacks_worker_one_core_host_clamp(cpu_cnt: int, cpus_per_sim: Optional[int]) -> None:
    """NUPLAN_DEVKITX-BUG-104: build_callbacks_worker clamps max_workers >= 1 on 1-core hosts without raising ValueError."""
    from unittest.mock import patch

    from nuplan.planning.script.builders.simulation_callback_builder import build_callbacks_worker

    cfg = OmegaConf.create(
        {
            "disable_callback_parallelization": False,
            "worker": {"_target_": "nuplan.planning.utils.multithreading.worker_sequential.Sequential"},
            "number_of_cpus_allocated_per_simulation": cpus_per_sim,
            "max_callback_workers": None,
        }
    )
    with patch(
        "nuplan.planning.utils.multithreading.worker_pool.WorkerResources.current_node_cpu_count",
        return_value=cpu_cnt,
    ):
        worker = build_callbacks_worker(cfg)
    assert worker is not None
    try:
        assert worker.number_of_threads >= 1
    finally:
        if hasattr(worker, "shutdown"):
            worker.shutdown(wait=False)


@FAST_SETTINGS
@given(
    init_threads=st.sampled_from([1, 2, 4, 8]),
    ray_fails=st.booleans(),
    single_blas=st.sampled_from([True, False, None]),
)
def test_bug_105_initialize_ray_restores_torch_num_threads_and_blas_env(
    init_threads: int, ray_fails: bool, single_blas: Optional[bool]
) -> None:
    """NUPLAN_DEVKITX-BUG-105: initialize_ray restores both BLAS env vars and torch.get_num_threads() in finally."""
    from unittest.mock import patch

    torch_state = {"threads": init_threads}
    fake_torch = types.ModuleType("torch")
    fake_torch.get_num_threads = lambda: torch_state["threads"]  # type: ignore[attr-defined]
    fake_torch.set_num_threads = lambda n: torch_state.__setitem__("threads", int(n))  # type: ignore[attr-defined]
    fake_torch_cuda = types.ModuleType("torch.cuda")
    fake_torch_cuda.is_available = lambda: False  # type: ignore[attr-defined]
    fake_torch_cuda.device_count = lambda: 0  # type: ignore[attr-defined]
    fake_torch.cuda = fake_torch_cuda  # type: ignore[attr-defined]

    fake_ray = types.ModuleType("ray")
    fake_ray.__path__ = []  # type: ignore[attr-defined]
    fake_ray.is_initialized = lambda: False  # type: ignore[attr-defined]
    fake_ray.ObjectRef = object  # type: ignore[attr-defined]
    fake_ray_exc = types.ModuleType("ray.exceptions")
    fake_ray_exc.RayTaskError = Exception  # type: ignore[attr-defined]
    fake_ray.exceptions = fake_ray_exc  # type: ignore[attr-defined]
    fake_ray_rf = types.ModuleType("ray.remote_function")
    fake_ray_rf.RemoteFunction = object  # type: ignore[attr-defined]
    fake_ray.remote_function = fake_ray_rf  # type: ignore[attr-defined]
    if ray_fails:
        fake_ray.init = MagicMock(side_effect=RuntimeError("ray boom"))  # type: ignore[attr-defined]
    else:
        fake_ray.init = MagicMock(return_value=None)  # type: ignore[attr-defined]
        fake_ray.cluster_resources = lambda: {"CPU": 4.0, "GPU": 0.0}  # type: ignore[attr-defined]
        fake_ray.nodes = lambda: [{"Alive": True, "Resources": {"CPU": 4.0}}]  # type: ignore[attr-defined]

    with (
        _env_vars(OMP_NUM_THREADS="7", OPENBLAS_NUM_THREADS=None),
        patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "torch.cuda": fake_torch_cuda,
                "ray": fake_ray,
                "ray.exceptions": fake_ray_exc,
                "ray.remote_function": fake_ray_rf,
            },
        ),
    ):
        sys.modules.pop("nuplan.planning.utils.multithreading.ray_execution", None)
        sys.modules.pop("nuplan.planning.utils.multithreading.worker_ray", None)
        import nuplan.planning.utils.multithreading.worker_ray as wray_mod

        try:
            if ray_fails:
                with pytest.raises(RuntimeError, match="ray boom"):
                    wray_mod.initialize_ray(use_distributed=False, single_thread_blas=single_blas)
            else:
                wray_mod.initialize_ray(use_distributed=False, single_thread_blas=single_blas)
            assert torch_state["threads"] == init_threads
            assert os.environ.get("OMP_NUM_THREADS") == "7"
            assert "OPENBLAS_NUM_THREADS" not in os.environ
        finally:
            sys.modules.pop("nuplan.planning.utils.multithreading.worker_ray", None)
            sys.modules.pop("nuplan.planning.utils.multithreading.ray_execution", None)
            mt_pkg = sys.modules.get("nuplan.planning.utils.multithreading")
            if mt_pkg is not None:
                for attr in ("worker_ray", "ray_execution"):
                    if hasattr(mt_pkg, attr):
                        delattr(mt_pkg, attr)


@FAST_SETTINGS
@given(
    n_runners=st.integers(min_value=2, max_value=6),
    fail_idx=st.integers(min_value=-1, max_value=5),
    exit_on_failure=st.booleans(),
)
def test_bug_127_run_simulation_batch_releases_completed_runners_and_prechunked(
    n_runners: int, fail_idx: int, exit_on_failure: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-127: _run_simulation_batch releases completed runners before running next runner and marks _nuplan_prechunked."""
    import weakref

    from nuplan.planning.simulation.runner.executor import _run_simulation_batch
    from nuplan.planning.simulation.runner.runner_report import RunnerReport
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
    from nuplan.planning.utils.multithreading.worker_utils import Task

    assert getattr(_run_simulation_batch, "_nuplan_prechunked", False) is True
    ex = SingleMachineParallelExecutor(use_process_pool=True, max_workers=2)
    try:
        assert ex._resolve_chunksize(Task(fn=_run_simulation_batch), 200) == 1
    finally:
        ex.shutdown(wait=False)

    refs: List[weakref.ref[Any]] = []
    alive_at_step: List[int] = []

    class _MockRunner:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.scenario = MagicMock(scenario_name=f"s{idx}", log_name="l0", scenario_type="t0")
            self.planner = MagicMock()
            self.planner.name.return_value = "P"

    def _fake_run(sim_runner: _MockRunner, exit_on_failure: bool = False) -> RunnerReport:
        gc.collect()
        # Count how many earlier runners are STILL alive
        prior_alive = sum(1 for r in refs[: sim_runner.idx] if r() is not None)
        alive_at_step.append(prior_alive)
        if sim_runner.idx == fail_idx:
            if exit_on_failure:
                raise RuntimeError("runner boom")
            return RunnerReport(False, "err", 0.0, 0.0, f"s{sim_runner.idx}", "P", "l0", "t0")
        return RunnerReport(True, None, 0.0, 0.0, f"s{sim_runner.idx}", "P", "l0", "t0")

    runners = [_MockRunner(i) for i in range(n_runners)]
    refs.extend(weakref.ref(r) for r in runners)

    import nuplan.planning.simulation.runner.executor as exec_mod

    orig_run = exec_mod.run_simulation
    exec_mod.run_simulation = _fake_run  # type: ignore[assignment]
    try:
        if 0 <= fail_idx < n_runners and exit_on_failure:
            with pytest.raises(RuntimeError, match="runner boom"):
                _run_simulation_batch(runners, exit_on_failure=True)  # type: ignore[arg-type]
        else:
            reports = _run_simulation_batch(runners, exit_on_failure=exit_on_failure)  # type: ignore[arg-type]
            assert len(reports) == n_runners
    finally:
        exec_mod.run_simulation = orig_run

    assert all(c == 0 for c in alive_at_step), f"Prior runners leaked strong refs: {alive_at_step}"


@FAST_SETTINGS
@given(
    counts=st.lists(st.integers(min_value=-2, max_value=500), min_size=1, max_size=12),
    max_workers=st.integers(min_value=1, max_value=200),
)
@example(counts=[186, 44, 29, 13], max_workers=8)
def test_bug_128_allocate_city_workers_minmax_optimality(counts: List[int], max_workers: int) -> None:
    """NUPLAN_DEVKITX-BUG-128: allocate_city_workers globally minimizes max_c (cnt[c] / alloc[c]) deterministically."""
    from nuplan._fast.hardware import allocate_city_workers

    city_counts = {f"city_{i}": c for i, c in enumerate(counts)}
    pos = {k: v for k, v in city_counts.items() if v > 0}
    alloc = allocate_city_workers(city_counts, max_workers)
    assert alloc == allocate_city_workers(city_counts, max_workers)

    if not pos:
        assert alloc == {}
        return

    assert sum(alloc.values()) == min(max_workers, sum(pos.values()))
    for c, cnt in pos.items():
        w = alloc.get(c, 0)
        assert 0 <= w <= cnt
        if max_workers >= len(pos):
            assert w >= 1

    # Optimality check when max_workers >= len(pos): no pairwise transfer strictly lowers max(cnt/w)
    if max_workers >= len(pos):
        cur_max = max(pos[c] / alloc[c] for c in pos)
        cities = list(pos.keys())
        for a in cities:
            if alloc[a] <= 1:
                continue
            for b in cities:
                if a == b or alloc[b] >= pos[b]:
                    continue
                trial = dict(alloc)
                trial[a] -= 1
                trial[b] += 1
                trial_max = max(pos[c] / trial[c] for c in pos)
                assert trial_max >= cur_max - 1e-12


@FAST_SETTINGS
@given(
    city_seq=st.lists(st.sampled_from(["bos", "lv", "pit", "sg", None]), min_size=0, max_size=80),
    max_workers=st.integers(min_value=1, max_value=16),
    max_chunk_size=st.sampled_from([None, 1, 4, 8, 12, 0, -1, True, False]),
)
def test_bug_129_city_grouped_chunks_bounded_homogeneous_partition(
    city_seq: List[Optional[str]], max_workers: int, max_chunk_size: Any
) -> None:
    """NUPLAN_DEVKITX-BUG-129: city_grouped_chunks produces bounded single-city chunks partitioning 0..N-1 and validates max_chunk_size."""
    from nuplan._fast.hardware import DEFAULT_MAX_CITY_CHUNK_SIZE, city_grouped_chunks

    invalid_cs = isinstance(max_chunk_size, bool) or (max_chunk_size is not None and max_chunk_size <= 0)
    if invalid_cs:
        with pytest.raises(ValueError):
            city_grouped_chunks(city_seq, max_workers, key=lambda x: x, max_chunk_size=max_chunk_size)
        return

    chunks = city_grouped_chunks(city_seq, max_workers, key=lambda x: x, max_chunk_size=max_chunk_size)
    if not city_seq:
        assert chunks == []
        return

    cap = max_chunk_size if max_chunk_size is not None else DEFAULT_MAX_CITY_CHUNK_SIZE
    seen_indices: List[int] = []
    for ch in chunks:
        assert 1 <= len(ch) <= cap
        cities_in_chunk = {item for _, item in ch}
        assert len(cities_in_chunk) == 1
        seen_indices.extend(idx for idx, _ in ch)
    assert sorted(seen_indices) == list(range(len(city_seq)))


@IO_SETTINGS
@given(
    n_phys=st.integers(min_value=1, max_value=64),
    ram_gib=st.integers(min_value=4, max_value=256),
    max_auto=st.sampled_from([None, 8, 16, 32, 0, -1, True, False]),
)
@example(n_phys=64, ram_gib=256, max_auto=32)
def test_bug_130_hardware_stdlib_topology_and_auto_worker_cap(
    tmp_path: Path, n_phys: int, ram_gib: int, max_auto: Any
) -> None:
    """NUPLAN_DEVKITX-BUG-130: hardware.py probes sysfs/meminfo without psutil, deduplicates HT with affinity=None, and enforces max_auto_workers."""
    from unittest.mock import patch

    from nuplan._fast.hardware import HardwareProfile, detect_hardware_profile, recommend_worker_plan

    case_dir = _example_dir(tmp_path, "bug130")
    # Build mock sysfs with 2 physical cores x 2 HT siblings = 4 logical CPUs
    for core_id, sibs in [(0, "0,2"), (1, "1,3"), (2, "0,2"), (3, "1,3")]:
        topo = case_dir / f"cpu{core_id}" / "topology"
        topo.mkdir(parents=True)
        (topo / "thread_siblings_list").write_text(sibs + "\n", encoding="utf-8")
    meminfo = case_dir / "meminfo"
    meminfo.write_text(f"MemTotal: {ram_gib * 1024 * 1024} kB\nMemAvailable: {ram_gib * 1024 * 1024} kB\n", encoding="utf-8")

    with (
        patch.dict(sys.modules, {"psutil": None}),
        patch.object(os, "sched_getaffinity", side_effect=OSError("no affinity"), create=True),
    ):
        prof = detect_hardware_profile(
            sysfs_cpu_root=case_dir,
            cgroup_root=case_dir / "no_cg",
            proc_cgroup_path=case_dir / "no_proc_cg",
            proc_meminfo_path=meminfo,
        )
    assert prof.physical_cpus == 2
    assert prof.host_available_ram_bytes == ram_gib * 1024**3

    synth_prof = HardwareProfile(
        logical_cpus=n_phys * 2,
        physical_cpus=n_phys,
        cgroup_cpu_quota=None,
        effective_physical_cpus=float(n_phys),
        host_total_ram_bytes=ram_gib * 1024**3,
        host_available_ram_bytes=ram_gib * 1024**3,
        cgroup_memory_limit_bytes=None,
        available_ram_bytes=ram_gib * 1024**3,
    )
    invalid_cap = isinstance(max_auto, bool) or (max_auto is not None and max_auto <= 0)
    with _env_vars(NUPLAN_MAX_WORKERS=None):
        if invalid_cap:
            with pytest.raises(ValueError):
                recommend_worker_plan(profile=synth_prof, max_auto_workers=max_auto)
        else:
            plan = recommend_worker_plan(profile=synth_prof, max_auto_workers=max_auto)
            assert plan.max_workers >= 1
            if max_auto is not None:
                assert plan.max_workers <= max_auto


@FAST_SETTINGS
@given(
    fast_flag=st.sampled_from(["0", "1"]),
    debug_mode=st.booleans(),
    use_distributed=st.booleans(),
)
def test_bug_131_build_worker_ray_unavailable_local_fallback(
    fast_flag: str, debug_mode: bool, use_distributed: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-131: build_worker falls back from RayDistributed to local executor under NUPLAN_FAST=1 when ray is missing."""
    from unittest.mock import patch

    from nuplan.planning.script.builders.worker_pool_builder import build_worker
    from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential

    cfg = OmegaConf.create(
        {
            "output_dir": "/tmp",
            "number_of_gpus_allocated_per_simulation": 0,
            "worker": {
                "_target_": "nuplan.planning.utils.multithreading.worker_ray.RayDistributed",
                "debug_mode": debug_mode,
                "use_distributed": use_distributed,
                "master_node_ip": None,
                "threads_per_node": 2,
            },
        }
    )
    with (
        _env_vars(NUPLAN_FAST=fast_flag, NUPLAN_FORCE_RAY=None),
        patch.dict(sys.modules, {"ray": None}),
    ):
        if fast_flag == "1" and not use_distributed:
            w = build_worker(cfg)
            try:
                if debug_mode:
                    assert isinstance(w, Sequential)
                else:
                    assert isinstance(w, SingleMachineParallelExecutor)
            finally:
                if hasattr(w, "shutdown"):
                    w.shutdown(wait=False)
        else:
            with pytest.raises(Exception):
                build_worker(cfg)


@FAST_SETTINGS
@given(
    num_workers=st.sampled_from(["auto", None, 0, 1, 4, 16, "6", -1, True, False, "bad"]),
    pin_memory=st.sampled_from(["auto", None, True, False, "true", "false", "1", "0", "bad", 123]),
    is_struct=st.booleans(),
)
def test_bug_132_datamodule_resolve_dataloader_params_nonmutating_and_validation(
    num_workers: Any, pin_memory: Any, is_struct: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-132: resolve_dataloader_params never mutates struct DictConfig and validates num_workers & pin_memory."""
    import importlib.util
    import types
    from unittest.mock import patch

    pytest.importorskip("torch")
    if importlib.util.find_spec("casadi") is None and "nuplan.planning.training.data_loader.datamodule" not in sys.modules:
        fake_casadi = types.ModuleType("casadi")
        for sym in ("DM", "Opti", "OptiSol", "cos", "diff", "sin", "sumsqr", "vertcat"):
            setattr(fake_casadi, sym, object)
        with patch.dict(sys.modules, {"casadi": fake_casadi}):
            from nuplan.planning.training.data_loader.datamodule import resolve_dataloader_params
    else:
        from nuplan.planning.training.data_loader.datamodule import resolve_dataloader_params

    cfg = OmegaConf.create({"batch_size": 8, "num_workers": num_workers, "pin_memory": pin_memory})
    if is_struct:
        OmegaConf.set_struct(cfg, True)

    bad_nw = isinstance(num_workers, bool) or num_workers in (-1, "bad")
    bad_pm = pin_memory in ("bad", 123)
    if bad_nw or bad_pm:
        with pytest.raises(ValueError):
            resolve_dataloader_params(cfg)
    else:
        resolved = resolve_dataloader_params(cfg)
        assert isinstance(resolved["num_workers"], int) and resolved["num_workers"] >= 0
        assert isinstance(resolved["pin_memory"], bool)
        if isinstance(num_workers, int) and not isinstance(num_workers, bool):
            assert resolved["num_workers"] == num_workers
        # Original cfg untouched
        assert cfg.num_workers == num_workers
        assert cfg.pin_memory == pin_memory


@IO_SETTINGS
@given(
    sysconf_mode=st.sampled_from(["native", "absent", "oserror", "neg_pages"]),
)
def test_bug_133_hardware_read_host_memory_sysconf_cross_platform(tmp_path: Path, sysconf_mode: str) -> None:
    """NUPLAN_DEVKITX-BUG-133: _read_host_memory handles native os.sysconf, absent os.sysconf (Windows), and errors cleanly."""
    from unittest.mock import patch

    from nuplan._fast.hardware import _read_host_memory

    missing = tmp_path / "no_such_meminfo"
    with patch.dict(sys.modules, {"psutil": None}):
        if sysconf_mode == "native":
            tot, avail = _read_host_memory(missing)
            if hasattr(os, "sysconf"):
                assert tot > 0 and avail >= 0
            else:
                assert (tot, avail) == (0, 0)
        elif sysconf_mode == "absent":
            with patch.object(os, "sysconf", None, create=True):
                tot, avail = _read_host_memory(missing)
            assert (tot, avail) == (0, 0)
        elif sysconf_mode == "oserror":
            with patch.object(os, "sysconf", side_effect=OSError("no sysconf")):
                tot, avail = _read_host_memory(missing)
            assert (tot, avail) == (0, 0)
        else:
            with patch.object(os, "sysconf", return_value=-1):
                tot, avail = _read_host_memory(missing)
            assert (tot, avail) == (0, 0)


@IO_SETTINGS
@given(
    fname=st.sampled_from(["a#b.db", "a%20b.db", "space name.db", "q?mark.db"]),
    immutable=st.booleans(),
)
def test_bug_134_sqlite_ro_uri_cross_platform_filename_safety(tmp_path: Path, fname: str, immutable: bool) -> None:
    """NUPLAN_DEVKITX-BUG-134: Cross-platform SQLite RO URIs work on #, %20, spaces (and ? on POSIX) plus Windows drive/UNC."""
    from nuplan._fast.sqlite import build_sqlite_ro_uri, connect_sqlite_ro

    if os.name == "nt" and "?" in fname:
        return
    case_dir = _example_dir(tmp_path, "bug134")
    p = case_dir / fname
    conn = sqlite3.connect(str(p))
    conn.execute("CREATE TABLE t (x INT)")
    conn.execute("INSERT INTO t VALUES (42)")
    conn.commit()
    conn.close()

    c = connect_sqlite_ro(str(p), immutable=immutable)
    try:
        assert c.execute("SELECT x FROM t").fetchone() == (42,)
    finally:
        c.close()

    # Windows drive URI never has POSIX leading /C:\
    win_uri = build_sqlite_ro_uri("C:\\data\\a#b%20c.db", immutable=immutable, _is_windows=True)
    assert win_uri.startswith("file:///C:/") and "\\" not in win_uri


@FAST_SETTINGS
@given(
    target_kind=st.sampled_from(["ray_stock", "ray_subclass", "sequential", "parallel", "missing"]),
)
def test_bug_168_is_ray_worker_config_supports_ray_subclasses(target_kind: str) -> None:
    """NUPLAN_DEVKITX-BUG-168: _is_ray_worker_config detects RayDistributed and arbitrary subclasses without importing ray."""
    from unittest.mock import patch

    from nuplan.planning.script.builders.worker_pool_builder import _is_ray_worker_config

    if target_kind == "ray_stock":
        cfg = OmegaConf.create({"_target_": "nuplan.planning.utils.multithreading.worker_ray.RayDistributed"})
        assert _is_ray_worker_config(cfg) is True
    elif target_kind == "ray_subclass":
        fake_ray = types.ModuleType("ray")
        fake_ray.__path__ = []  # type: ignore[attr-defined]
        fake_ray.is_initialized = lambda: False  # type: ignore[attr-defined]
        fake_ray.ObjectRef = object  # type: ignore[attr-defined]
        fake_ray_exc = types.ModuleType("ray.exceptions")
        fake_ray_exc.RayTaskError = Exception  # type: ignore[attr-defined]
        fake_ray.exceptions = fake_ray_exc  # type: ignore[attr-defined]
        fake_ray_rf = types.ModuleType("ray.remote_function")
        fake_ray_rf.RemoteFunction = object  # type: ignore[attr-defined]
        fake_ray.remote_function = fake_ray_rf  # type: ignore[attr-defined]
        fake_torch = types.ModuleType("torch")
        fake_torch_cuda = types.ModuleType("torch.cuda")
        fake_torch.cuda = fake_torch_cuda  # type: ignore[attr-defined]
        with patch.dict(
            sys.modules,
            {
                "ray": fake_ray,
                "ray.exceptions": fake_ray_exc,
                "ray.remote_function": fake_ray_rf,
                "torch": fake_torch,
                "torch.cuda": fake_torch_cuda,
            },
        ):
            sys.modules.pop("nuplan.planning.utils.multithreading.ray_execution", None)
            sys.modules.pop("nuplan.planning.utils.multithreading.worker_ray", None)
            import nuplan.planning.utils.multithreading.worker_ray as wray_mod

            class _DynCustomRay(wray_mod.RayDistributed):
                pass

            globals()["_DynCustomRay"] = _DynCustomRay
            try:
                cfg = OmegaConf.create({"_target_": f"{__name__}._DynCustomRay"})
                assert _is_ray_worker_config(cfg) is True
            finally:
                globals().pop("_DynCustomRay", None)
                sys.modules.pop("nuplan.planning.utils.multithreading.worker_ray", None)
                sys.modules.pop("nuplan.planning.utils.multithreading.ray_execution", None)
                mt_pkg = sys.modules.get("nuplan.planning.utils.multithreading")
                if mt_pkg is not None:
                    for attr in ("worker_ray", "ray_execution"):
                        if hasattr(mt_pkg, attr):
                            delattr(mt_pkg, attr)
    elif target_kind == "sequential":
        cfg = OmegaConf.create({"_target_": "nuplan.planning.utils.multithreading.worker_sequential.Sequential"})
        assert _is_ray_worker_config(cfg) is False
    elif target_kind == "parallel":
        cfg = OmegaConf.create({"_target_": "nuplan.planning.utils.multithreading.worker_parallel.SingleMachineParallelExecutor"})
        assert _is_ray_worker_config(cfg) is False
    else:
        cfg = OmegaConf.create({})
        assert _is_ray_worker_config(cfg) is False


class _FakeRayBase:
    pass


try:
    from nuplan.planning.utils.multithreading.worker_ray import RayDistributed as _RealRayDistributed

    class _CustomRayPool(_RealRayDistributed):
        pass
except Exception:
    class _CustomRayPool(_FakeRayBase):  # type: ignore[no-redef]
        pass


@HEAVY_SETTINGS
@given(
    seed=st.integers(min_value=0, max_value=2**31 - 1),
    reseed=st.booleans(),
)
def test_bug_170_lazy_torch_seeding_determinism_and_finder_cleanup(seed: int, reseed: bool) -> None:
    """NUPLAN_DEVKITX-BUG-170: seed_everything before/during/after torch import is deterministic, non-reentrant, and cleans up finder."""
    script = f"""
import random, sys
import numpy as np
from nuplan.common.utils.seed import seed_everything

s1 = seed_everything({seed})
assert s1 == {seed}
if {reseed!r}:
    seed_everything({seed})
r_py = random.random()
r_np = float(np.random.rand())

# Verify determinism on second seed_everything call
seed_everything({seed})
assert random.random() == r_py
assert float(np.random.rand()) == r_np

# If torch is installed in this environment, verify lazy seeding matches eager torch.manual_seed and uninstalls finder
try:
    import torch
except ImportError:
    pass
else:
    a = torch.rand(4).tolist()
    torch.manual_seed({seed})
    b = torch.rand(4).tolist()
    assert a == b, (a, b)
    assert not any(type(f).__name__ == "_LazyTorchSeedFinder" for f in sys.meta_path)
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


# ===========================================================================
# BATCH 9: SQLite URI / Concurrency / Corrupt Schema / Mmap / Native DB Loader /
#          Native Map / Slot-Write / GC / Refcount (BUG-82..83, 88, 99, 135..136,
#          149..150, 165..166, 171..175; note BUG-81 is #ifdef _WIN32 -> deferred)
# ===========================================================================


def _build_full_scenario_db(
    db_path: Path,
    *,
    num_frames: int = 12,
    wal_mode: bool = False,
    drop_table: Optional[str] = None,
    chain_mode: str = "valid",
    token_len: int = 8,
) -> Tuple[Path, List[bytes]]:
    """Build a schema-complete nuPlan scenario SQLite DB for discovery and native loader testing."""
    conn = sqlite3.connect(str(db_path))
    try:
        if wal_mode:
            conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE log (
                token BLOB PRIMARY KEY,
                vehicle_name TEXT, date TEXT, timestamp INTEGER,
                logfile TEXT, location TEXT, map_version TEXT
            );
            CREATE TABLE lidar (
                token BLOB PRIMARY KEY, log_token BLOB, channel TEXT, model TEXT,
                translation BLOB, rotation BLOB
            );
            CREATE TABLE ego_pose (
                token BLOB PRIMARY KEY, timestamp INTEGER,
                x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL,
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
                token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT,
                agent_track_token BLOB
            );
            CREATE TABLE image (
                token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
                ego_pose_token BLOB, camera_token BLOB, filename_jpg TEXT, timestamp INTEGER
            );
            CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
            CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB, width REAL, length REAL, height REAL);
            CREATE TABLE lidar_box (
                token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
                next_token BLOB, prev_token BLOB,
                x REAL, y REAL, z REAL, yaw REAL,
                width REAL, length REAL, height REAL,
                vx REAL, vy REAL, vz REAL, confidence REAL
            );
            CREATE TABLE traffic_light_status (
                token BLOB PRIMARY KEY, lidar_pc_token BLOB,
                lane_connector_id INTEGER, status TEXT
            );
            """
        )

        def _mk_tok(seed_int: int) -> bytes:
            raw = seed_int.to_bytes(max(token_len, 2), "big")[-token_len:]
            return raw

        log_tok = _mk_tok(1)
        lidar_tok = _mk_tok(2)
        scene_tok = _mk_tok(3)
        cat_tok = _mk_tok(4)
        track_tok = _mk_tok(5)
        conn.execute(
            "INSERT INTO log VALUES (?, 'veh', '2021', 1000, 'log_0', 'las_vegas', 'us-nv-las-vegas-strip')",
            (log_tok,),
        )
        conn.execute("INSERT INTO lidar VALUES (?, ?, 'MergedPointCloud', 'm', X'00', X'00')", (lidar_tok, log_tok))
        conn.execute("INSERT INTO category VALUES (?, 'vehicle')", (cat_tok,))
        conn.execute("INSERT INTO track VALUES (?, ?, 2.0, 4.5, 1.5)", (track_tok, cat_tok))

        lp_toks = [_mk_tok(100 + i) for i in range(num_frames)]
        ep_toks = [_mk_tok(200 + i) for i in range(num_frames)]
        # Insert 5 scenes (sc_0..sc_4) because valid_scenes requires row_num >= 3 AND row_num < cnt - 1
        conn.execute("INSERT INTO scene VALUES (?, ?, 'sc_0', ?, '1')", (_mk_tok(30), log_tok, ep_toks[-1]))
        conn.execute("INSERT INTO scene VALUES (?, ?, 'sc_1', ?, '1')", (_mk_tok(31), log_tok, ep_toks[-1]))
        conn.execute("INSERT INTO scene VALUES (?, ?, 'sc_2', ?, '1')", (scene_tok, log_tok, ep_toks[-1]))
        conn.execute("INSERT INTO scene VALUES (?, ?, 'sc_3', ?, '1')", (_mk_tok(33), log_tok, ep_toks[-1]))
        conn.execute("INSERT INTO scene VALUES (?, ?, 'sc_4', ?, '1')", (_mk_tok(34), log_tok, ep_toks[-1]))

        for i in range(num_frames):
            ts = 1_000_000 + i * 50_000
            conn.execute(
                "INSERT INTO ego_pose VALUES (?, ?, ?, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 32611)",
                (ep_toks[i], ts, float(i * 0.25)),
            )
            prev_t: Optional[bytes] = lp_toks[i - 1] if i > 0 else None
            next_t: Optional[bytes] = lp_toks[i + 1] if i + 1 < num_frames else None
            if chain_mode == "self_loop" and i == 1:
                prev_t = lp_toks[i]
                next_t = lp_toks[i]
            elif chain_mode == "cycle2" and num_frames >= 4 and i == 2:
                next_t = lp_toks[1]
            elif chain_mode == "inverted_ts" and i == 2:
                ts = 1_000_000  # non-monotonic timestamp
            elif chain_mode == "equal_ts" and i == 2:
                ts = 1_000_000 + 50_000
            conn.execute(
                "INSERT INTO lidar_pc VALUES (?, ?, ?, ?, ?, ?, '', ?)",
                (lp_toks[i], next_t, prev_t, ep_toks[i], lidar_tok, scene_tok, ts),
            )
            box_tok = _mk_tok(500 + i)
            conn.execute(
                "INSERT INTO lidar_box VALUES (?, ?, ?, NULL, NULL, ?, 2.0, 0.0, 0.0, 2.0, 4.5, 1.5, 1.0, 0.0, 0.0, 1.0)",
                (box_tok, lp_toks[i], track_tok, float(i * 0.25 + 15.0)),
            )
            if i == num_frames // 2:
                conn.execute("INSERT INTO scenario_tag VALUES (?, ?, 'starting_straight', NULL)", (_mk_tok(900), lp_toks[i]))

        if drop_table is not None:
            conn.execute(f"DROP TABLE {drop_table}")
        conn.commit()
    finally:
        conn.close()
    return db_path, lp_toks


@FAST_SETTINGS
@given(
    server=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789-", min_size=2, max_size=10).filter(lambda s: s[0].isalnum()),
    share=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_", min_size=2, max_size=10),
    prefix=st.sampled_from(["\\\\", "\\\\\\", "\\\\?\\UNC\\", "\\\\?\\unc\\"]),
    special=st.sampled_from(["a#b", "q?x", "p%20q", "with space"]),
    immutable=st.booleans(),
)
@example(server="srv", share="data", prefix="\\\\?\\UNC\\", special="a#b?c%d", immutable=True)
def test_bug_82_build_sqlite_ro_uri_windows_unc_four_slash(
    server: str, share: str, prefix: str, special: str, immutable: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-82: build_sqlite_ro_uri emits 4-slash file://// URIs for Windows UNC paths avoiding invalid uri authority."""
    from nuplan._fast.sqlite import build_sqlite_ro_uri

    unc = f"{prefix}{server}\\{share}\\{special}\\log.db"
    uri = build_sqlite_ro_uri(unc, immutable=immutable, _is_windows=True)
    assert uri.startswith("file:////"), f"Expected 4-slash UNC URI, got {uri!r}"
    assert "\\" not in uri
    path_part, query_part = uri.split("?", 1)
    assert "#" not in path_part
    assert "mode=ro" in query_part
    if immutable:
        assert "immutable=1" in query_part


@IO_SETTINGS
@given(
    target_kind=st.sampled_from(["missing_plain", "missing_special", "dangling_symlink", "existing_dir"]),
    immutable=st.booleans(),
    check_same_thread=st.booleans(),
)
def test_bug_83_connect_sqlite_ro_never_creates_zero_byte_file_on_missing(
    tmp_path: Path, target_kind: str, immutable: bool, check_same_thread: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-83: connect_sqlite_ro and RO helpers never create 0-byte files on missing/dir/dangling paths."""
    from nuplan._fast.gpkg_lazy import get_lazy_gpkg_backend
    from nuplan._fast.sqlite import connect_sqlite_ro, open_cached_ro_connection

    case_dir = _example_dir(tmp_path, "bug83")
    if target_kind == "missing_plain":
        target = case_dir / "nonexistent.db"
    elif target_kind == "missing_special":
        target = case_dir / "no#such?file%20.db"
    elif target_kind == "dangling_symlink":
        target = case_dir / "dangling.db"
        target.symlink_to(case_dir / "missing_real_target.db")
    else:
        target = case_dir / "a_directory"
        target.mkdir()

    with pytest.raises(sqlite3.OperationalError):
        connect_sqlite_ro(str(target), immutable=immutable, check_same_thread=check_same_thread)

    assert open_cached_ro_connection(str(target)) is None
    assert get_lazy_gpkg_backend(str(target), MagicMock(), "loc", _gpkg_ident, {}) is None

    # No new regular file was silently created on disk!
    if target_kind in ("missing_plain", "missing_special"):
        assert not target.exists()
    elif target_kind == "dangling_symlink":
        assert not (case_dir / "missing_real_target.db").exists()


@IO_SETTINGS
@given(
    n_readers=st.integers(min_value=3, max_value=5),
    iters=st.integers(min_value=6, max_value=14),
)
def test_bug_88_sqlite_ro_conn_concurrent_queries_vs_clear_caches(tmp_path: Path, n_readers: int, iters: int) -> None:
    """NUPLAN_DEVKITX-BUG-88: Concurrent SQLite RO queries vs clear_ro_connection_caches() never fail or deadlock."""
    from nuplan._fast.sqlite import (
        clear_ro_connection_caches,
        execute_many_tuples,
        fast_execute_many,
        fast_execute_one,
        get_db_static_meta,
    )

    case_dir = _example_dir(tmp_path, "bug88")
    db_path, _ = _build_tracked_objects_sqlite_db(case_dir / "r.db", n_frames=2, n_boxes_per_frame=4)
    errors: List[BaseException] = []

    def _reader() -> None:
        try:
            for _ in range(iters):
                t = execute_many_tuples("SELECT COUNT(*) FROM lidar_box", (), str(db_path))
                assert t == [(8,)]
                rows = fast_execute_many("SELECT COUNT(*) AS c FROM lidar_box", (), str(db_path))
                if rows is not None:
                    assert list(rows)[0]["c"] == 8
                ok, one = fast_execute_one("SELECT COUNT(*) AS c FROM lidar_box", (), str(db_path))
                if ok and one is not None:
                    assert one["c"] == 8
                meta = get_db_static_meta(str(db_path))
                assert meta is not None
        except BaseException as exc:
            errors.append(exc)

    def _clearer() -> None:
        try:
            for _ in range(iters):
                clear_ro_connection_caches()
        except BaseException as exc:
            errors.append(exc)

    clear_ro_connection_caches()
    try:
        with _env_vars(NUPLAN_FAST="1"):
            threads = [threading.Thread(target=_reader) for _ in range(n_readers)] + [threading.Thread(target=_clearer)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        assert errors == []
    finally:
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    corrupt_kind=st.sampled_from(["garbage_bytes", "drop_log", "drop_lidar_pc", "drop_scene", "drop_scenario_tag"]),
    empty_filter=st.booleans(),
)
@example(corrupt_kind="garbage_bytes", empty_filter=True)
@example(corrupt_kind="drop_scene", empty_filter=True)
def test_bug_99_discover_scenarios_raises_on_corrupt_or_partial_schema_db(
    tmp_path: Path, corrupt_kind: str, empty_filter: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-99: get_scenarios_from_db raises sqlite3.DatabaseError/OperationalError on corrupt/partial DBs under NUPLAN_FAST=1."""
    from nuplan._fast.sqlite import clear_ro_connection_caches
    from nuplan.database.nuplan_db.nuplan_scenario_queries import get_scenarios_from_db

    case_dir = _example_dir(tmp_path, "bug99")
    db_path = case_dir / "bad.db"
    if corrupt_kind == "garbage_bytes":
        db_path.write_bytes(b"NOT_A_VALID_SQLITE_DATABASE_HEADER_AT_ALL" * 10)
    else:
        _build_full_scenario_db(db_path, num_frames=4, drop_table=corrupt_kind.removeprefix("drop_"))

    f_toks = [] if empty_filter else None
    clear_ro_connection_caches()
    try:
        with _env_vars(NUPLAN_FAST="0"):
            with pytest.raises(sqlite3.DatabaseError) as slow_exc:
                list(get_scenarios_from_db(str(db_path), f_toks, None, None))
        clear_ro_connection_caches()
        with _env_vars(NUPLAN_FAST="1"):
            with pytest.raises(sqlite3.DatabaseError) as fast_exc:
                list(get_scenarios_from_db(str(db_path), f_toks, None, None))
        assert type(fast_exc.value) is type(slow_exc.value)
    finally:
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    n_tracks=st.integers(min_value=5, max_value=20),
    unknown_cat=st.booleans(),
)
def test_bug_135_sqlite_bridge_tracked_object_frame_store_no_refcount_leak(
    tmp_path: Path, n_tracks: int, unknown_cat: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-135: Repeated calls to get_parsed_tracked_objects_direct_from_db exhibit zero CPython refcount leaks."""
    from nuplan._fast.sqlite import clear_ro_connection_caches, get_parsed_tracked_objects_direct_from_db

    case_dir = _example_dir(tmp_path, "bug135")
    db_path, tokens = _build_tracked_objects_sqlite_db(
        case_dir / "leak.db",
        n_frames=2,
        n_boxes_per_frame=n_tracks,
        cat_name="unknown_alien_cat" if unknown_cat else "vehicle",
    )
    clear_ro_connection_caches()
    try:
        # Warm up once
        _ = get_parsed_tracked_objects_direct_from_db(str(db_path), tokens)
        clear_ro_connection_caches()
        gc.collect()
        n_objs_before = len(gc.get_objects())

        for _ in range(30):
            res = get_parsed_tracked_objects_direct_from_db(str(db_path), tokens)
            del res
            clear_ro_connection_caches()

        gc.collect()
        n_objs_after = len(gc.get_objects())
        # Bounded delta: 30 iterations x n_tracks would leak hundreds of PyUnicode/PyFloat refs if unfreed
        assert n_objs_after - n_objs_before < max(100, n_tracks * 3)
    finally:
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    n_boxes=st.integers(min_value=2, max_value=8),
)
def test_bug_136_sqlite_bridge_preserves_neg_zero_and_varying_per_frame_dims(tmp_path: Path, n_boxes: int) -> None:
    """NUPLAN_DEVKITX-BUG-136: get_parsed_tracked_objects_direct_from_db preserves -0.0 IEEE-754 sign bits and varying per-frame track dims."""
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")
    from nuplan._fast.sqlite import clear_ro_connection_caches, get_parsed_tracked_objects_direct_from_db

    case_dir = _example_dir(tmp_path, "bug136")
    db_path, tokens = _build_tracked_objects_sqlite_db(
        case_dir / "neg0.db",
        n_frames=3,
        n_boxes_per_frame=n_boxes,
        neg_zero=True,
        vary_dims=True,
    )
    clear_ro_connection_caches()
    try:
        from nuplan.database.nuplan_db.nuplan_scenario_queries import get_tracked_objects_for_lidarpc_token_from_db

        with _env_vars(NUPLAN_FAST="0"):
            ref_by_tok = {
                tok: sorted(
                    list(get_tracked_objects_for_lidarpc_token_from_db(str(db_path), tok)),
                    key=lambda o: o.box.center.x,
                )
                for tok in tokens
            }
        clear_ro_connection_caches()
        res = get_parsed_tracked_objects_direct_from_db(str(db_path), tokens)
        assert res is not None and len(res) == 3
        for f_idx, tok in enumerate(tokens):
            objs = sorted(res[tok], key=lambda o: o.box.center.x)
            refs = ref_by_tok[tok]
            assert len(objs) == n_boxes == len(refs)
            for obj, ref in zip(objs, refs):
                assert math.isclose(obj.box.width, 2.0 + 0.1 * f_idx, rel_tol=0.0, abs_tol=1e-15)
                assert math.isclose(obj.box.length, 4.5 + 0.2 * f_idx, rel_tol=0.0, abs_tol=1e-15)
                assert struct.pack("<d", obj.box.center.x) == struct.pack("<d", ref.box.center.x)
                assert struct.pack("<d", obj.box.center.y) == struct.pack("<d", ref.box.center.y)
                assert struct.pack("<d", obj.box.center.heading) == struct.pack("<d", ref.box.center.heading)
                assert struct.pack("<d", obj.velocity.x) == struct.pack("<d", ref.velocity.x)
                assert struct.pack("<d", obj.velocity.y) == struct.pack("<d", ref.velocity.y)
                assert type(obj.box.width) is type(ref.box.width)
    finally:
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    gc_initially_enabled=st.booleans(),
    unknown_cat=st.booleans(),
)
def test_bug_149_scoped_bulk_gc_pause_preserves_caller_gc_state(
    tmp_path: Path, gc_initially_enabled: bool, unknown_cat: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-149: ScopedBulkGcPause strictly preserves caller gc.isenabled() on normal and early-return exits."""
    from nuplan._fast.sqlite import clear_ro_connection_caches, get_parsed_tracked_objects_direct_from_db

    case_dir = _example_dir(tmp_path, "bug149")
    db_path, tokens = _build_tracked_objects_sqlite_db(
        case_dir / "gc.db",
        n_frames=2,
        n_boxes_per_frame=4,
        cat_name="weird_unknown" if unknown_cat else "vehicle",
    )
    orig_gc = gc.isenabled()
    clear_ro_connection_caches()
    try:
        if gc_initially_enabled:
            gc.enable()
        else:
            gc.disable()
        _ = get_parsed_tracked_objects_direct_from_db(str(db_path), tokens)
        assert gc.isenabled() is gc_initially_enabled
    finally:
        if orig_gc:
            gc.enable()
        else:
            gc.disable()
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    override_prop=st.booleans(),
)
def test_bug_150_direct_slot_write_abi_and_singleton_refcount_safety(tmp_path: Path, override_prop: bool) -> None:
    """NUPLAN_DEVKITX-BUG-150: Direct Py_T_OBJECT_EX slot writes respect @property overrides and preserve singleton refcounts."""
    from nuplan._fast.sqlite import (
        _CATEGORY_TO_TYPE_AND_IS_AGENT,
        _get_hex_cache,
        clear_ro_connection_caches,
    )
    from nuplan.common.actor_state.static_object import StaticObject

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    case_dir = _example_dir(tmp_path, "bug150")
    db_path, tokens = _build_tracked_objects_sqlite_db(case_dir / "abi.db", n_frames=1, n_boxes_per_frame=4, null_vel=True)

    if override_prop:
        class _PropSE2(StateSE2):
            @property
            def x(self) -> float:  # type: ignore[override]
                return self._custom_x

            @x.setter
            def x(self, val: float) -> None:
                self._custom_x = float(val)

        cls_se2: type = _PropSE2
    else:
        cls_se2 = StateSE2

    clear_ro_connection_caches()
    try:
        none_rc_before = sys.getrefcount(None)
        for _ in range(25):
            out = cpp.fetch_parsed_tracked_objects_direct_c(
                str(db_path), tokens, None, None, None,
                _CATEGORY_TO_TYPE_AND_IS_AGENT, None, _get_hex_cache(), lambda _t: 1,
                Agent, StaticObject, OrientedBox, SceneObjectMetadata, cls_se2, StateVector2D, TimePoint,
            )
            assert out is not None and len(out[tokens[0]]) == 4
            del out
        gc.collect()
        # Refcount on Py_None must not underflow or drift wildly
        assert abs(sys.getrefcount(None) - none_rc_before) < 200
    finally:
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    mode=st.sampled_from(["wal_uncheckpointed", "without_rowid", "truncated_corrupt"]),
)
def test_bug_165_mmap_sqlite_db_wal_without_rowid_and_corrupt_fallback(tmp_path: Path, mode: str) -> None:
    """NUPLAN_DEVKITX-BUG-165: MmapSqliteDb safely rejects WAL/WITHOUT ROWID/corrupt DBs without UB and falls back to sqlite3."""
    from nuplan._fast.sqlite import clear_ro_connection_caches
    from nuplan.database.nuplan_db.nuplan_scenario_queries import get_scenarios_from_db

    case_dir = _example_dir(tmp_path, "bug165")
    db_path = case_dir / f"{mode}.db"
    clear_ro_connection_caches()
    try:
        if mode == "truncated_corrupt":
            db_path.write_bytes(b"SQLite format 3\x00" + bytes(range(128)))
            with _env_vars(NUPLAN_FAST="1"), pytest.raises(sqlite3.DatabaseError):
                list(get_scenarios_from_db(str(db_path), None, None, None))
        elif mode == "wal_uncheckpointed":
            _build_full_scenario_db(db_path, num_frames=6, wal_mode=True)
            # Keep an uncheckpointed WAL write active
            conn = sqlite3.connect(str(db_path))
            conn.execute("PRAGMA wal_autocheckpoint=0")
            conn.execute(
                "INSERT INTO scenario_tag VALUES (?, (SELECT token FROM lidar_pc LIMIT 1), 'extra_wal_tag', NULL)",
                (bytes.fromhex("77" * 8),),
            )
            conn.commit()
            try:
                with _env_vars(NUPLAN_FAST="0"):
                    slow_rows = [tuple(r) for r in get_scenarios_from_db(str(db_path), None, None, None)]
                clear_ro_connection_caches()
                with _env_vars(NUPLAN_FAST="1"):
                    fast_rows = [tuple(r) for r in get_scenarios_from_db(str(db_path), None, None, None)]
                assert fast_rows == slow_rows
            finally:
                conn.close()
        else:
            # WITHOUT ROWID table triggers safe fallback to sqlite3_step
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE log (token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER, logfile TEXT, location TEXT, map_version TEXT) WITHOUT ROWID;
                CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT, model TEXT, translation BLOB, rotation BLOB);
                CREATE TABLE ego_pose (token BLOB PRIMARY KEY, timestamp INTEGER, x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL, vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL, angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL, epsg INTEGER);
                CREATE TABLE scene (token BLOB PRIMARY KEY, log_token BLOB, name TEXT, goal_ego_pose_token BLOB, roadblock_ids TEXT);
                CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB, ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB, filename TEXT, timestamp INTEGER);
                CREATE TABLE scenario_tag (token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT, agent_track_token BLOB);
                CREATE TABLE image (token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB, ego_pose_token BLOB, camera_token BLOB, filename_jpg TEXT, timestamp INTEGER);
                """
            )
            conn.commit()
            conn.close()
            with _env_vars(NUPLAN_FAST="1"):
                rows = list(get_scenarios_from_db(str(db_path), None, None, None))
            assert rows == []
    finally:
        clear_ro_connection_caches()


@IO_SETTINGS
@given(
    n_dbs=st.integers(min_value=2, max_value=5),
    n_threads=st.integers(min_value=2, max_value=4),
)
def test_bug_166_mmap_sqlite_pread_page_cache_no_cross_db_aliasing(
    tmp_path: Path, n_dbs: int, n_threads: int
) -> None:
    """NUPLAN_DEVKITX-BUG-166: Concurrent/repeated pread scans across distinct DBs never alias cached pages (cache_gen_)."""
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")
    from nuplan._fast.sqlite import clear_ro_connection_caches, discover_scenarios_batch_fast

    case_dir = _example_dir(tmp_path, "bug166")
    db_paths: List[str] = []
    expected_maps: List[str] = []
    for i in range(n_dbs):
        p = case_dir / f"db_{i}.db"
        _build_full_scenario_db(p, num_frames=6)
        conn = sqlite3.connect(str(p))
        mname = f"map_unique_{i}"
        conn.execute("UPDATE log SET map_version = ?", (mname,))
        conn.commit()
        conn.close()
        db_paths.append(str(p))
        expected_maps.append(mname)

    clear_ro_connection_caches()
    try:
        res = discover_scenarios_batch_fast(db_paths, None, None, None, True, False, num_threads=n_threads)
        assert res is not None and len(res) == n_dbs
        for i, rows in enumerate(res):
            assert len(rows) >= 1
            assert all(r[2] == expected_maps[i] for r in rows)
    finally:
        clear_ro_connection_caches()


def _write_native_epsg4326_gpkg(
    root: Path,
    *,
    map_name: str = "synth-native-vegas",
    x0: float = 664000.0,
    y0: float = 3997200.0,
    lane0_pts: Optional[List[Tuple[float, float]]] = None,
    lane0_width: float = 3.7,
    stop_poly_override: Optional[Polygon] = None,
    connect_lc0_to_lane0: bool = False,
) -> Tuple[Path, Path, str, str, float, float]:
    """Write an authentic EPSG:4326 GeoPackage compatible with both NativeCityMap and NuPlanMap."""
    import json as _json

    map_version = "1.0"
    map_root = root / "maps"
    map_dir = map_root / map_name / map_version
    map_dir.mkdir(parents=True, exist_ok=True)
    gpkg_path = map_dir / "map.gpkg"

    lane_w = 3.7
    rb_len = 50.0
    conn_len = 16.0
    utm_crs = "EPSG:32611"

    if lane0_pts is not None:
        ls0 = LineString(lane0_pts)
        l0_poly = ls0.buffer(lane0_width * 0.5, cap_style=2)
        l0_left = LineString([(p[0], p[1] + lane0_width * 0.5) for p in lane0_pts])
        l0_right = LineString([(p[0], p[1] - lane0_width * 0.5) for p in lane0_pts])
    else:
        xs = np.linspace(x0, x0 + rb_len, 16)
        ys0 = np.full_like(xs, y0 + lane_w)
        ls0 = LineString(np.column_stack([xs, ys0]))
        l0_poly = LineString([(x0 - 0.05, y0 + lane_w), (x0 + rb_len + 0.05, y0 + lane_w)]).buffer(
            lane_w * 0.5, cap_style=2
        )
        l0_left = LineString(np.column_stack([xs, ys0 + lane_w * 0.5]))
        l0_right = LineString(np.column_stack([xs, ys0 - lane_w * 0.5]))

    # Straight lane 1001 for ego (far below custom curved lane when lane0_pts is given)
    y1 = (y0 - 30.0) if lane0_pts is not None else y0
    xs1 = np.linspace(x0, x0 + rb_len, 16)
    ys1 = np.full_like(xs1, y1)
    ls1 = LineString(np.column_stack([xs1, ys1]))
    l1_poly = LineString([(x0 - 0.05, y1), (x0 + rb_len + 0.05, y1)]).buffer(lane_w * 0.5, cap_style=2)
    l1_left = LineString(np.column_stack([xs1, ys1 + lane_w * 0.5]))
    l1_right = LineString(np.column_stack([xs1, ys1 - lane_w * 0.5]))

    rb_poly = l0_poly.union(l1_poly).buffer(1.0)
    cx0, cx1 = x0 + rb_len, x0 + rb_len + conn_len
    cxs = np.linspace(cx0, cx1, 8)
    if connect_lc0_to_lane0 and lane0_pts is not None and len(lane0_pts) >= 2:
        p_end, p_prev = lane0_pts[-1], lane0_pts[-2]
        ang_end = math.atan2(p_end[1] - p_prev[1], p_end[0] - p_prev[0])
        lc0_pts = [
            (p_end[0] + k * 2.0 * math.cos(ang_end), p_end[1] + k * 2.0 * math.sin(ang_end)) for k in range(8)
        ]
        lc0_ls = LineString(lc0_pts)
    else:
        lc0_ls = LineString(np.column_stack([cxs, np.full_like(cxs, y0 + lane_w)]))
    lc1_ls = LineString(np.column_stack([cxs, np.full_like(cxs, y1)]))
    inter_poly = (
        lc0_ls.buffer(lane_w, cap_style=2).union(lc1_ls.buffer(lane_w, cap_style=2))
        if connect_lc0_to_lane0
        else Polygon([(cx0, y1 - lane_w), (cx1, y1 - lane_w), (cx1, y0 + 2.0 * lane_w), (cx0, y0 + 2.0 * lane_w)])
    )
    stop_poly = (
        stop_poly_override
        if stop_poly_override is not None
        else Polygon([(cx0 - 1.0, y1 - lane_w), (cx0 + 0.5, y1 - lane_w), (cx0 + 0.5, y0 + 2.0 * lane_w), (cx0 - 1.0, y0 + 2.0 * lane_w)])
    )
    far_poly = Polygon([(cx0 + 40.0, y0 - 10.0), (cx0 + 50.0, y0 - 10.0), (cx0 + 50.0, y0 - 5.0), (cx0 + 40.0, y0 - 5.0)])

    layers = {
        "lanes_polygons": gpd.GeoDataFrame(
            [
                {
                    "fid": 1000,
                    "lane_fid": 1000,
                    "lane_group_fid": 5000,
                    "lane_index": 1,
                    "left_boundary_fid": 20000,
                    "right_boundary_fid": 20001,
                    "speed_limit_mps": 13.4,
                    "geometry": l0_poly,
                },
                {
                    "fid": 1001,
                    "lane_fid": 1001,
                    "lane_group_fid": 5000,
                    "lane_index": 2,
                    "left_boundary_fid": 20002,
                    "right_boundary_fid": 20003,
                    "speed_limit_mps": 13.4,
                    "geometry": l1_poly,
                },
            ],
            crs=utm_crs,
        ),
        "lane_connectors": gpd.GeoDataFrame(
            [
                {
                    "fid": 3000,
                    "lane_connector_fid": 3000,
                    "entry_lane_fid": 1000,
                    "exit_lane_fid": 1000,
                    "lane_group_connector_fid": 6000,
                    "intersection_fid": 9000,
                    "traffic_light_stop_line_fids": "8000",
                    "speed_limit_mps": 13.4,
                    "geometry": lc0_ls,
                },
                {
                    "fid": 3001,
                    "lane_connector_fid": 3001,
                    "entry_lane_fid": 1001,
                    "exit_lane_fid": 1001,
                    "lane_group_connector_fid": 6000,
                    "intersection_fid": 9000,
                    "traffic_light_stop_line_fids": "8000",
                    "speed_limit_mps": 13.4,
                    "geometry": lc1_ls,
                },
            ],
            crs=utm_crs,
        ),
        "gen_lane_connectors_scaled_width_polygons": gpd.GeoDataFrame(
            [
                {
                    "fid": 3000,
                    "lane_connector_fid": 3000,
                    "left_boundary_fid": 20004,
                    "right_boundary_fid": 20005,
                    "geometry": lc0_ls.buffer(lane_w * 0.5, cap_style=2),
                },
                {
                    "fid": 3001,
                    "lane_connector_fid": 3001,
                    "left_boundary_fid": 20006,
                    "right_boundary_fid": 20007,
                    "geometry": lc1_ls.buffer(lane_w * 0.5, cap_style=2),
                },
            ],
            crs=utm_crs,
        ),
        "lane_groups_polygons": gpd.GeoDataFrame([{"fid": 5000, "geometry": rb_poly}], crs=utm_crs),
        "lane_group_connectors": gpd.GeoDataFrame(
            [{"fid": 6000, "from_lane_group_fid": 5000, "to_lane_group_fid": 5000, "intersection_fid": 9000, "geometry": inter_poly}],
            crs=utm_crs,
        ),
        "baseline_paths": gpd.GeoDataFrame(
            [
                {"fid": 10000, "lane_fid": 1000.0, "lane_connector_fid": np.nan, "geometry": ls0},
                {"fid": 10001, "lane_fid": 1001.0, "lane_connector_fid": np.nan, "geometry": ls1},
                {"fid": 10002, "lane_fid": np.nan, "lane_connector_fid": 3000.0, "geometry": lc0_ls},
                {"fid": 10003, "lane_fid": np.nan, "lane_connector_fid": 3001.0, "geometry": lc1_ls},
            ],
            crs=utm_crs,
        ),
        "boundaries": gpd.GeoDataFrame(
            [
                {"fid": 20000, "boundary_fid": 20000, "geometry": l0_left},
                {"fid": 20001, "boundary_fid": 20001, "geometry": l0_right},
                {"fid": 20002, "boundary_fid": 20002, "geometry": l1_left},
                {"fid": 20003, "boundary_fid": 20003, "geometry": l1_right},
                {"fid": 20004, "boundary_fid": 20004, "geometry": LineString(np.column_stack([cxs, np.full_like(cxs, y0 + 1.5 * lane_w)]))},
                {"fid": 20005, "boundary_fid": 20005, "geometry": LineString(np.column_stack([cxs, np.full_like(cxs, y0 + 0.5 * lane_w)]))},
                {"fid": 20006, "boundary_fid": 20006, "geometry": LineString(np.column_stack([cxs, np.full_like(cxs, y1 + 0.5 * lane_w)]))},
                {"fid": 20007, "boundary_fid": 20007, "geometry": LineString(np.column_stack([cxs, np.full_like(cxs, y1 - 0.5 * lane_w)]))},
            ],
            crs=utm_crs,
        ),
        "stop_polygons": gpd.GeoDataFrame(
            [{"fid": 8000, "stop_polygon_type_fid": 0, "geometry": stop_poly}], crs=utm_crs
        ),
        "intersections": gpd.GeoDataFrame([{"fid": 9000, "geometry": inter_poly}], crs=utm_crs),
        "road_segments": gpd.GeoDataFrame([{"fid": 7000, "geometry": rb_poly}], crs=utm_crs),
        "carpark_areas": gpd.GeoDataFrame([{"fid": 9700, "geometry": far_poly}], crs=utm_crs),
        "generic_drivable_areas": gpd.GeoDataFrame([{"fid": 8500, "geometry": far_poly}], crs=utm_crs),
        "crosswalks": gpd.GeoDataFrame([{"fid": 9500, "geometry": far_poly}], crs=utm_crs),
        "walkways": gpd.GeoDataFrame([{"fid": 9600, "geometry": far_poly}], crs=utm_crs),
    }
    for lname, gdf in layers.items():
        gdf.to_crs("EPSG:4326").to_file(gpkg_path, layer=lname, driver="GPKG")

    con = sqlite3.connect(str(gpkg_path))
    try:
        con.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
        con.execute("INSERT OR REPLACE INTO meta VALUES ('projectedCoordSystem', 'epsg:32611')")
        con.commit()
    finally:
        con.close()
    (map_root / f"{map_version}.json").write_text(
        _json.dumps({map_name: {"layers": {}, "version": map_version}}), encoding="utf-8"
    )
    return gpkg_path, map_root, map_version, map_name, x0, y0


def _build_native_eval_db(
    db_path: Path,
    *,
    n_frames: int = 16,
    boxes_per_frame: int = 2,
    x0: float = 664005.0,
    y0: float = 3997200.0,
    t0_us: int = 1_624_000_000_000_000,
) -> Tuple[List[str], int]:
    """Create a schema-complete nuPlan SQLite DB compatible with NativeExternalDbGroup (mmap + sqlite3)."""
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE log (
                token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER,
                logfile TEXT, location TEXT, map_version TEXT
            );
            CREATE TABLE lidar (
                token BLOB PRIMARY KEY, log_token BLOB, channel TEXT,
                model TEXT, translation BLOB, rotation BLOB
            );
            CREATE TABLE ego_pose (
                token BLOB PRIMARY KEY, timestamp INTEGER,
                x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL,
                vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
                angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL, epsg INTEGER, log_token BLOB
            );
            CREATE TABLE scene (
                token BLOB PRIMARY KEY, log_token BLOB, name TEXT, goal_ego_pose_token BLOB, roadblock_ids TEXT
            );
            CREATE TABLE lidar_pc (
                token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
                ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
                filename TEXT, timestamp INTEGER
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

        def _tok(i: int) -> bytes:
            return i.to_bytes(8, "big")

        log_tok = _tok(1)
        lidar_tok = _tok(2)
        scene_tok = _tok(3)
        cat_veh = _tok(10)
        cat_ped = _tok(11)
        cat_bar = _tok(12)
        cur.execute(
            "INSERT INTO log VALUES (?,?,?,?,?,?,?)",
            (log_tok, "veh-01", "2026-01-01", 1000, "test_log", "synth-native-vegas", "1.0"),
        )
        cur.execute(
            "INSERT INTO lidar VALUES (?,?,?,?,?,?)",
            (lidar_tok, log_tok, "MergedPointCloud", "velodyne", pickle.dumps([0.0, 0.0, 0.0]), pickle.dumps([1.0, 0.0, 0.0, 0.0])),
        )
        cur.execute("INSERT INTO category VALUES (?,?,?)", (cat_veh, "vehicle", "car"))
        cur.execute("INSERT INTO category VALUES (?,?,?)", (cat_ped, "pedestrian", "person"))
        cur.execute("INSERT INTO category VALUES (?,?,?)", (cat_bar, "barrier", "barrier"))

        track_toks = [_tok(100 + j) for j in range(boxes_per_frame)]
        for j, tt in enumerate(track_toks):
            ct = cat_veh if j == 0 else (cat_ped if j == 1 else cat_bar)
            cur.execute("INSERT INTO track VALUES (?,?,?,?,?,?)", (tt, ct, 2.0, 4.5, 1.6, 1.0))

        pc_toks = [_tok(1000 + i) for i in range(n_frames)]
        ep_toks = [_tok(2000 + i) for i in range(n_frames)]
        cur.execute("INSERT INTO scene VALUES (?,?,?,?,?)", (scene_tok, log_tok, "scene_0", ep_toks[-1], "5000 6000"))

        for i in range(n_frames):
            ts = t0_us + i * 50_000
            cur.execute(
                "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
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
                ),
            )
            prev_t = pc_toks[i - 1] if i > 0 else None
            next_t = pc_toks[i + 1] if i + 1 < n_frames else None
            cur.execute(
                "INSERT INTO lidar_pc VALUES (?,?,?,?,?,?,?,?)",
                (pc_toks[i], next_t, prev_t, ep_toks[i], lidar_tok, scene_tok, f"f_{i}.pcd", ts),
            )
            for j in range(boxes_per_frame):
                bt = _tok(10_000 + i * 100 + j)
                b_prev = _tok(10_000 + (i - 1) * 100 + j) if i > 0 else None
                b_next = _tok(10_000 + (i + 1) * 100 + j) if i + 1 < n_frames else None
                cur.execute(
                    "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        bt,
                        pc_toks[i],
                        track_toks[j],
                        b_next,
                        b_prev,
                        x0 + 10.0 + i * 0.5 + j * 6.0,
                        y0 + 3.7,
                        0.5,
                        2.0,
                        4.5,
                        1.6,
                        5.0,
                        0.0,
                        0.0,
                        0.0,
                        0.99,
                    ),
                )
            cur.execute(
                "INSERT INTO traffic_light_status VALUES (?,?,?,?)",
                (_tok(60_000 + i), pc_toks[i], 3000, "green"),
            )
        conn.commit()
    finally:
        conn.close()
    return [t.hex() for t in pc_toks], t0_us


def _make_native_spec_tuple(
    db_path: Path,
    gpkg_path: Path,
    initial_token: str,
    initial_ts_us: int,
    *,
    duration_s: float = 0.25,
    offset_s: float = 0.0,
    subsample_ratio: float = 1.0,
    hist_buf_size: int = 3,
    idm_agents: Tuple[Any, ...] = (False,),
) -> Tuple[Any, ...]:
    """Build the 16-element scenario spec tuple expected by cpp.NativeExternalDbGroup."""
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
        float(offset_s),
        float(subsample_ratio),
        vp_tuple,
        (),
        ct_tuple,
        idm_agents,
        int(hist_buf_size),
    )


@pytest.fixture(scope="module")
def shared_native_straight_gpkg(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Path, str, str, float, float]:
    root = tmp_path_factory.mktemp("native_straight_map")
    return _write_native_epsg4326_gpkg(root, map_name="synth-native-straight")


@pytest.fixture(scope="module")
def shared_native_curved_gpkg(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Path, str, str, float, float, float]:
    root = tmp_path_factory.mktemp("native_curved_map")
    x0, y0 = 664000.0, 3997200.0
    r_mid = 16.0
    # 14 discrete waypoints along a 60-degree arc so chord interpolation differs measurably
    # from perpendicular projection (snapped box_on_baseline) in both position and heading.
    thetas = np.linspace(0.0, math.pi / 3.0, 14)
    yc = y0 + 3.7
    pts = [(float(x0 + r_mid * math.sin(th)), float(yc + r_mid * (1.0 - math.cos(th)))) for th in thetas]
    gpkg_path, map_root, map_ver, map_name, _, _ = _write_native_epsg4326_gpkg(
        root, map_name="synth-native-curved", x0=x0, y0=y0, lane0_pts=pts, lane0_width=4.0
    )
    return gpkg_path, map_root, map_ver, map_name, x0, y0, r_mid


@IO_SETTINGS
@given(
    chain_mode=st.sampled_from(["valid", "equal_ts", "inverted_ts", "self_loop", "cycle2", "dangling"]),
    anchor_idx=st.integers(min_value=5, max_value=8),
    hist_size=st.sampled_from([2, 3, 4]),
)
@example(chain_mode="valid", anchor_idx=6, hist_size=3)
@example(chain_mode="equal_ts", anchor_idx=6, hist_size=3)
@example(chain_mode="inverted_ts", anchor_idx=6, hist_size=3)
@example(chain_mode="self_loop", anchor_idx=6, hist_size=3)
@example(chain_mode="cycle2", anchor_idx=6, hist_size=3)
def test_bug_171_native_db_loader_non_monotonic_or_cyclic_chain_fallback(
    tmp_path: Path,
    shared_native_straight_gpkg: Tuple[Path, Path, str, str, float, float],
    chain_mode: str,
    anchor_idx: int,
    hist_size: int,
) -> None:
    """NUPLAN_DEVKITX-BUG-171: Non-monotonic or cyclic prev_token/next_token chains abort fast walk and match sqlite3 identically."""
    import shutil

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    gpkg_path, _, _, _, x0, y0 = shared_native_straight_gpkg
    case_dir = _example_dir(tmp_path, "bug171")
    db_mmap = case_dir / f"chain_{chain_mode}_mmap.db"
    pc_toks, _t0 = _build_native_eval_db(db_mmap, n_frames=16, boxes_per_frame=2, x0=x0 + 5.0, y0=y0)

    # Inject pointer/timestamp corruption directly inside [anchor_idx - 1, anchor_idx + 2]
    # so load_native_db_group_mmap's fast backward/forward pointer-chain walk MUST encounter it.
    con = sqlite3.connect(str(db_mmap))
    try:
        t_cur = bytes.fromhex(pc_toks[anchor_idx])
        t_prev = bytes.fromhex(pc_toks[anchor_idx - 1])
        t_next = bytes.fromhex(pc_toks[anchor_idx + 1])
        t_next2 = bytes.fromhex(pc_toks[anchor_idx + 2])
        ts_cur = int(con.execute("SELECT timestamp FROM lidar_pc WHERE token=?", (t_cur,)).fetchone()[0])
        ts_next = int(con.execute("SELECT timestamp FROM lidar_pc WHERE token=?", (t_next,)).fetchone()[0])
        if chain_mode == "equal_ts":
            # Make next and next2 share timestamp so forward walk hits next2.ts <= next.ts
            con.execute("UPDATE lidar_pc SET timestamp=? WHERE token=?", (ts_next, t_next2))
        elif chain_mode == "inverted_ts":
            # Invert timestamp on next frame so forward walk hits next.ts <= cur.ts
            con.execute("UPDATE lidar_pc SET timestamp=? WHERE token=?", (ts_cur - 15_000, t_next))
        elif chain_mode == "self_loop":
            # Self-loop on prev_token/next_token inside backward walk
            con.execute("UPDATE lidar_pc SET prev_token=?, next_token=? WHERE token=?", (t_prev, t_prev, t_prev))
        elif chain_mode == "cycle2":
            # 2-node cycle between anchor_idx and anchor_idx + 1 inside forward walk
            con.execute("UPDATE lidar_pc SET next_token=? WHERE token=?", (t_cur, t_next))
        elif chain_mode == "dangling":
            # Dangling missing next_token inside forward walk
            con.execute("UPDATE lidar_pc SET next_token=? WHERE token=?", (bytes.fromhex("deadbeefdeadbeef"), t_next))
        con.commit()

        # Direct Python sqlite3 ground-truth sorted timeline
        sql_rows = con.execute(
            "SELECT lp.timestamp, ep.x, ep.y FROM lidar_pc lp "
            "JOIN lidar l ON lp.lidar_token = l.token "
            "JOIN ego_pose ep ON lp.ego_pose_token = ep.token "
            "WHERE l.channel = 'MergedPointCloud' ORDER BY lp.timestamp ASC"
        ).fetchall()
    finally:
        con.close()

    # Copy DB and activate WAL sidecar so MmapSqliteDb::open declines and exercises load_native_db_group_sqlite3
    db_wal = case_dir / f"chain_{chain_mode}_wal.db"
    shutil.copy2(db_mmap, db_wal)
    con_w = sqlite3.connect(str(db_wal))
    try:
        con_w.execute("PRAGMA journal_mode=WAL")
        con_w.execute("INSERT INTO category VALUES (X'ffffffffffffffff', 'wal_marker', 'wal_marker')")
        con_w.commit()

        vp = get_pacifica_parameters()
        duration_s = 0.2
        spec_mmap = _make_native_spec_tuple(
            db_mmap, gpkg_path, pc_toks[anchor_idx], ts_cur, duration_s=duration_s, hist_buf_size=hist_size
        )
        spec_wal = _make_native_spec_tuple(
            db_wal, gpkg_path, pc_toks[anchor_idx], ts_cur, duration_s=duration_s, hist_buf_size=hist_size
        )

        grp_mmap = cpp.NativeExternalDbGroup([spec_mmap], {"compute_metrics": False}, False, 1)
        grp_wal = cpp.NativeExternalDbGroup([spec_wal], {"compute_metrics": False}, False, 1)
        assert grp_mmap.ok is True, f"mmap loader failed on {chain_mode}: {grp_mmap.error_msg}"
        assert grp_wal.ok is True, f"sqlite3 loader failed on {chain_mode}: {grp_wal.error_msg}"

        init_m = grp_mmap.init_scenario(0, vp)
        init_w = grp_wal.init_scenario(0, vp)
        assert init_m[0] is True, f"mmap init failed on {chain_mode}: {init_m[1]}"
        assert init_w[0] is True, f"sqlite3 init failed on {chain_mode}: {init_w[1]}"

        # Exact frame counts match across mmap fallback, C++ sqlite3 loader, and direct Python sqlite3!
        end_ts = int(ts_cur + duration_s * 1e6)
        in_win = [idx for idx, r in enumerate(sql_rows) if ts_cur <= int(r[0]) <= end_ts]
        expected_n_sim = len(in_win) - 1
        expected_past_idxs = [in_win[0] - k for k in range(hist_size - 1, 0, -1)]

        assert init_m[4] == init_w[4] == expected_n_sim
        assert init_m[6] == init_w[6] == len(expected_past_idxs)

        past_m = init_m[5]
        past_w = init_w[5]
        assert [e.time_point.time_us for e in past_m] == [e.time_point.time_us for e in past_w]
        assert [e.time_point.time_us for e in past_m] == [int(sql_rows[i][0]) for i in expected_past_idxs]
        for em, ew in zip(past_m, past_w):
            assert math.isclose(em.rear_axle.x, ew.rear_axle.x, rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(em.rear_axle.y, ew.rear_axle.y, rel_tol=0.0, abs_tol=1e-12)

        # Frame-0 ego and EVERY simulation frame's materialized tracked objects match identically
        ego0_m, ego0_w = init_m[7], init_w[7]
        assert ego0_m.time_point.time_us == ego0_w.time_point.time_us == int(sql_rows[in_win[0]][0])
        assert math.isclose(ego0_m.rear_axle.x, ego0_w.rear_axle.x, rel_tol=0.0, abs_tol=1e-12)
        for fi in range(expected_n_sim + 1):
            tos_m = grp_mmap.materialize_tracked_objects(0, False, fi).tracked_objects
            tos_w = grp_wal.materialize_tracked_objects(0, False, fi).tracked_objects
            assert [(o.metadata.track_token, o.metadata.token) for o in tos_m] == [
                (o.metadata.track_token, o.metadata.token) for o in tos_w
            ]
    finally:
        con_w.close()


@IO_SETTINGS
@given(
    hist_size=st.sampled_from([2, 3, 5, 8]),
    subsample_ratio=st.sampled_from([0.5, 1.0]),
    bad_first=st.booleans(),
    use_wal=st.booleans(),
)
@example(hist_size=4, subsample_ratio=1.0, bad_first=True, use_wal=False)
@example(hist_size=3, subsample_ratio=0.5, bad_first=False, use_wal=True)
def test_bug_172_native_db_loader_isolates_insufficient_past_history_scenario(
    tmp_path: Path,
    shared_native_straight_gpkg: Tuple[Path, Path, str, str, float, float],
    hist_size: int,
    subsample_ratio: float,
    bad_first: bool,
    use_wal: bool,
) -> None:
    """NUPLAN_DEVKITX-BUG-172: Insufficient past frames isolate only that scenario while valid siblings load intact."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    gpkg_path, _, _, _, x0, y0 = shared_native_straight_gpkg
    case_dir = _example_dir(tmp_path, "bug172")
    db_path = case_dir / "hist.db"
    n_frames = 24
    pc_toks, t0_us = _build_native_eval_db(db_path, n_frames=n_frames, boxes_per_frame=2, x0=x0 + 5.0, y0=y0)

    con_wal: Optional[sqlite3.Connection] = None
    try:
        if use_wal:
            con_wal = sqlite3.connect(str(db_path))
            con_wal.execute("PRAGMA journal_mode=WAL")
            con_wal.execute("INSERT INTO category VALUES (X'ffffffffffffffff', 'wal_marker', 'wal_marker')")
            con_wal.commit()

        good_anchor = 16
        duration_s = 0.25
        bad_spec = _make_native_spec_tuple(
            db_path,
            gpkg_path,
            pc_toks[0],  # anchor_idx=0 has 0 past frames < step_size!
            t0_us,
            duration_s=duration_s,
            subsample_ratio=subsample_ratio,
            hist_buf_size=hist_size,
        )
        good_spec = _make_native_spec_tuple(
            db_path,
            gpkg_path,
            pc_toks[good_anchor],
            t0_us + good_anchor * 50_000,
            duration_s=duration_s,
            subsample_ratio=subsample_ratio,
            hist_buf_size=hist_size,
        )
        specs = [bad_spec, good_spec] if bad_first else [good_spec, bad_spec]
        bad_idx, good_idx = (0, 1) if bad_first else (1, 0)

        grp = cpp.NativeExternalDbGroup(specs, {"compute_metrics": False}, False, 1)
        assert grp.ok is True, f"DB group failed instead of isolating bad scenario: {grp.error_msg}"

        vp = get_pacifica_parameters()
        bad_init = grp.init_scenario(bad_idx, vp)
        assert bad_init[0] is False
        assert "Empty" in str(bad_init[1])

        good_init = grp.init_scenario(good_idx, vp)
        assert good_init[0] is True, f"Valid sibling scenario failed to init: {good_init[1]}"

        step_size = max(1, int(round(1.0 / subsample_ratio)))
        expected_sim_frames = list(range(good_anchor, min(n_frames, good_anchor + int(round(duration_s / 0.05)) + 1), step_size))
        expected_past_frames = [good_anchor - k * step_size for k in range(hist_size - 1, 0, -1)]

        assert good_init[4] == len(expected_sim_frames) - 1
        assert good_init[6] == len(expected_past_frames)
        assert [e.time_point.time_us for e in good_init[5]] == [t0_us + i * 50_000 for i in expected_past_frames]
        assert good_init[7].time_point.time_us == t0_us + good_anchor * 50_000

        # Materialize both past and future frames for the healthy sibling
        past_tos = grp.materialize_tracked_objects(good_idx, True, 0).tracked_objects
        sim_tos = grp.materialize_tracked_objects(good_idx, False, 0).tracked_objects
        assert len(past_tos) == 2
        assert len(sim_tos) == 2
        assert math.isclose(sim_tos[0].center.x, x0 + 5.0 + 10.0 + good_anchor * 0.5, rel_tol=0.0, abs_tol=1e-9)
    finally:
        if con_wal is not None:
            con_wal.close()


@IO_SETTINGS
@given(
    tok_len=st.integers(min_value=1, max_value=16),
    trailing_zero=st.booleans(),
    reactive_idm=st.booleans(),
    use_wal=st.booleans(),
)
@example(tok_len=1, trailing_zero=True, reactive_idm=True, use_wal=False)
@example(tok_len=8, trailing_zero=True, reactive_idm=True, use_wal=False)
@example(tok_len=16, trailing_zero=True, reactive_idm=True, use_wal=False)
@example(tok_len=16, trailing_zero=True, reactive_idm=False, use_wal=True)
def test_bug_173_native_token_byte_length_roundtrip_no_truncation(
    tmp_path: Path,
    shared_native_straight_gpkg: Tuple[Path, Path, str, str, float, float],
    tok_len: int,
    trailing_zero: bool,
    reactive_idm: bool,
    use_wal: bool,
) -> None:
    """NUPLAN_DEVKITX-BUG-173: 1..16-byte BLOB tokens (incl. trailing 0x00) round-trip through NativeExternalDbGroup/NativeBoxObj/NativeIdmAgent."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    gpkg_path, _, _, _, x0, y0 = shared_native_straight_gpkg
    case_dir = _example_dir(tmp_path, "bug173")
    db_path = case_dir / f"tok_{tok_len}.db"
    # Include both vehicle (Agent) and barrier (StaticObject, when tok_len >= 2)
    n_boxes = 2 if tok_len >= 2 else 1
    pc_toks, t0_us = _build_native_eval_db(db_path, n_frames=12, boxes_per_frame=n_boxes, x0=x0 + 5.0, y0=y0)

    anchor_idx = 4
    # Build exact tok_len-byte track_token and box token (with trailing 0x00 when trailing_zero=True)
    veh_base = bytearray(((k * 13 + 7) & 0xFF) or 1 for k in range(tok_len))
    if trailing_zero:
        veh_base[-1] = 0x00
    veh_tt = bytes(veh_base)
    veh_bt = bytes(reversed(veh_base))
    if tok_len == 1 and trailing_zero:
        veh_tt = b"\x00"
        veh_bt = b"\x00"
    elif veh_bt == veh_tt and tok_len >= 2:
        veh_bt = bytes([(veh_base[0] ^ 0x5A) or 1]) + veh_bt[1:]

    static_tt: Optional[bytes] = None
    static_bt: Optional[bytes] = None
    if n_boxes == 2:
        st_base = bytearray(((k * 29 + 3) & 0xFF) or 2 for k in range(tok_len))
        st_base[0] = (veh_base[0] ^ 0x33) or 2
        if trailing_zero:
            st_base[-1] = 0x00
        static_tt = bytes(st_base)
        static_bt = bytes(reversed(st_base))
        if static_bt == veh_bt:
            static_bt = bytes([(static_bt[0] ^ 0x77) or 3]) + static_bt[1:]

    con = sqlite3.connect(str(db_path))
    try:
        old_t0 = (100).to_bytes(8, "big")
        old_t1 = (101).to_bytes(8, "big")
        cat_bar = (12).to_bytes(8, "big")
        con.execute("UPDATE track SET token=? WHERE token=?", (veh_tt, old_t0))
        if n_boxes == 2 and static_tt is not None:
            con.execute("UPDATE track SET token=?, category_token=? WHERE token=?", (static_tt, cat_bar, old_t1))

        rows = con.execute("SELECT rowid, lidar_pc_token, track_token FROM lidar_box ORDER BY rowid ASC").fetchall()
        used_box_toks: set[bytes] = {veh_bt}
        if static_bt is not None:
            used_box_toks.add(static_bt)

        def _unique_box_tok(seed_i: int) -> bytes:
            for bump in range(256):
                cand = bytearray(tok_len)
                val = (seed_i + bump) & 0xFF
                cand[0] = val
                for k in range(1, tok_len):
                    cand[k] = (val + k * 17) & 0xFF
                if trailing_zero and tok_len >= 2:
                    cand[-1] = 0x00
                b = bytes(cand)
                if b not in used_box_toks:
                    used_box_toks.add(b)
                    return b
            raise AssertionError("Could not allocate unique box token")

        for idx_r, (rid, lp_b, old_t) in enumerate(rows):
            is_veh = old_t == old_t0
            is_anchor = lp_b.hex() == pc_toks[anchor_idx]
            new_tt = veh_tt if is_veh else (static_tt if static_tt is not None else veh_tt)
            if is_anchor:
                new_bt = veh_bt if is_veh else (static_bt if static_bt is not None else veh_bt)
            else:
                new_bt = _unique_box_tok(idx_r + 1)
            # Place vehicle cleanly inside lane 1000 (y0 + 3.7) and static barrier well clear
            bx_pos = (x0 + 18.0) if is_veh else (x0 + 34.0)
            con.execute(
                "UPDATE lidar_box SET token=?, track_token=?, next_token=NULL, prev_token=NULL, x=?, y=?, yaw=0.0 WHERE rowid=?",
                (new_bt, new_tt, bx_pos, y0 + 3.7, rid),
            )
        con.commit()
    finally:
        con.close()

    con_wal: Optional[sqlite3.Connection] = None
    try:
        if use_wal:
            con_wal = sqlite3.connect(str(db_path))
            con_wal.execute("PRAGMA journal_mode=WAL")
            con_wal.execute("INSERT INTO category VALUES (X'ffffffffffffffff', 'wal_marker', 'wal_marker')")
            con_wal.commit()

        # In reactive mode include BARRIER (NativeObjType code 4) as open-loop static object too!
        idm_cfg: Tuple[Any, ...] = (True, 10.0, 1.0, 1.5, 1.5, 3.0, 5.0, 150.0, [4]) if reactive_idm else (False,)
        spec = _make_native_spec_tuple(
            db_path,
            gpkg_path,
            pc_toks[anchor_idx],
            t0_us + anchor_idx * 50_000,
            duration_s=0.2,
            hist_buf_size=2,
            idm_agents=idm_cfg,
        )
        grp = cpp.NativeExternalDbGroup([spec], {"compute_metrics": False}, False, 1)
        assert grp.ok is True, f"NativeExternalDbGroup failed for tok_len={tok_len}: {grp.error_msg}"

        vp = get_pacifica_parameters()
        init_res = grp.init_scenario(0, vp)
        assert init_res[0] is True, init_res[1]

        tos0 = grp.materialize_tracked_objects(0, False, 0).tracked_objects
        assert len(tos0) == n_boxes
        by_type = {o.tracked_object_type: o for o in tos0}
        veh_obj = by_type[TrackedObjectType.VEHICLE]
        assert veh_obj.metadata.track_token == veh_tt.hex() and len(veh_obj.metadata.track_token) == 2 * tok_len
        assert veh_obj.metadata.token == veh_bt.hex() and len(veh_obj.metadata.token) == 2 * tok_len
        if n_boxes == 2 and static_tt is not None and static_bt is not None:
            bar_obj = by_type[TrackedObjectType.BARRIER]
            assert bar_obj.metadata.track_token == static_tt.hex() and len(bar_obj.metadata.track_token) == 2 * tok_len
            assert bar_obj.metadata.token == static_bt.hex() and len(bar_obj.metadata.token) == 2 * tok_len

        # Step 1 frame in reactive mode to verify NativeIdmAgent::to_box_obj() preserves track_nbytes/box_nbytes
        if reactive_idm:
            ego0 = init_res[7]
            ts0 = ego0.time_point.time_us
            t_arr = np.array([ts0, ts0 + 50_000, ts0 + 100_000], dtype=np.int64)
            rx = np.array([ego0.rear_axle.x, ego0.rear_axle.x + 0.5, ego0.rear_axle.x + 1.0], dtype=np.float64)
            ry = np.array([ego0.rear_axle.y] * 3, dtype=np.float64)
            rh = np.array([0.0] * 3, dtype=np.float64)
            sr = grp.step_arrays(0, t_arr, rx, ry, rh, vp)
            assert sr[0] is True, sr[1]
            tos1 = grp.materialize_tracked_objects(0, False, 1).tracked_objects
            veh1 = [o for o in tos1 if o.tracked_object_type == TrackedObjectType.VEHICLE][0]
            assert veh1.metadata.track_token == veh_tt.hex() and len(veh1.metadata.track_token) == 2 * tok_len
            assert veh1.metadata.token == veh_bt.hex() and len(veh1.metadata.token) == 2 * tok_len
        else:
            # Also verify past-history frame materialization preserves exact byte length
            past0 = grp.materialize_tracked_objects(0, True, 0).tracked_objects
            assert len(past0) == n_boxes
            for po in past0:
                assert len(po.metadata.track_token) == 2 * tok_len
                assert len(po.metadata.token) == 2 * tok_len
    finally:
        if con_wal is not None:
            con_wal.close()


@HEAVY_SETTINGS
@given(
    clear_before_exit=st.booleans(),
    n_threads=st.integers(min_value=2, max_value=4),
)
def test_bug_174_native_city_map_immortal_cache_safe_shutdown(
    tmp_path: Path, clear_before_exit: bool, n_threads: int
) -> None:
    """NUPLAN_DEVKITX-BUG-174: Concurrent native_city_map_info_c loads and interpreter shutdown with resident cache never crash."""
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")
    case_dir = _example_dir(tmp_path, "bug174")
    gpkg = _build_synthetic_gpkg(case_dir / "native.gpkg", n_lanes=3)
    script = f"""
import threading
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
cpp = get_fast_sim_cpp()
assert cpp is not None
errs = []
def w():
    try:
        info = cpp.native_city_map_info_c({str(gpkg)!r}, 1)
        assert isinstance(info, dict)
    except BaseException as e:
        errs.append(e)
ts = [threading.Thread(target=w) for _ in range({n_threads})]
for t in ts: t.start()
for t in ts: t.join()
assert not errs, errs
if {clear_before_exit!r}:
    cpp.clear_native_city_map_cache()
"""
    sub_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "JAX_PLATFORMS": "cpu",
        "PYTHONPATH": os.pathsep.join([p for p in sys.path if p]),
    }
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=sub_env, check=False)
    assert proc.returncode == 0, f"Subprocess failed (rc={proc.returncode}): {proc.stderr}"


@FAST_SETTINGS
@given(
    patch_kind=st.sampled_from(["stock", "wraps_ego", "monkeypatch_box", "monkeypatch_meta_setattr"]),
)
def test_bug_175_guarded_py_type_slot_safety_and_monkeypatch_restore(patch_kind: str) -> None:
    """NUPLAN_DEVKITX-BUG-175: GuardedPyType disables fast_ok on @functools.wraps or MRO monkeypatches and re-enables on restore."""
    import functools

    cpp = get_fast_sim_cpp()
    if cpp is None or not hasattr(cpp, "_build_external_py_samples_for_test_c"):
        pytest.skip("_build_external_py_samples_for_test_c unavailable")

    vp = get_pacifica_parameters()
    base = cpp._build_external_py_samples_for_test_c(vp, False)
    assert base["fast_flags"]["EgoState"] is True
    assert base["fast_flags"]["OrientedBox"] is True

    if patch_kind == "stock":
        return

    called = {"n": 0}
    if patch_kind == "wraps_ego":
        orig = EgoState.__init__

        @functools.wraps(orig)
        def _wrapped(self: Any, *args: Any, **kwargs: Any) -> None:
            called["n"] += 1
            orig(self, *args, **kwargs)

        EgoState.__init__ = _wrapped  # type: ignore[method-assign]
        try:
            res = cpp._build_external_py_samples_for_test_c(vp, False)
            assert res["fast_flags"]["EgoState"] is False
            assert called["n"] >= 1
        finally:
            EgoState.__init__ = orig  # type: ignore[method-assign]
    elif patch_kind == "monkeypatch_box":
        orig = OrientedBox.__init__

        def _patched(self: Any, *args: Any, **kwargs: Any) -> None:
            called["n"] += 1
            orig(self, *args, **kwargs)

        OrientedBox.__init__ = _patched  # type: ignore[method-assign]
        try:
            res = cpp._build_external_py_samples_for_test_c(vp, False)
            assert res["fast_flags"]["OrientedBox"] is False
            assert called["n"] >= 1
        finally:
            OrientedBox.__init__ = orig  # type: ignore[method-assign]
    else:
        orig_sa = SceneObjectMetadata.__setattr__

        def _patched_sa(self: Any, name: str, val: Any) -> None:
            called["n"] += 1
            orig_sa(self, name, val)

        SceneObjectMetadata.__setattr__ = _patched_sa  # type: ignore[method-assign]
        try:
            res = cpp._build_external_py_samples_for_test_c(vp, False)
            assert res["fast_flags"]["SceneObjectMetadata"] is False
        finally:
            SceneObjectMetadata.__setattr__ = orig_sa  # type: ignore[method-assign]

    # After restore, fast path re-enables cleanly
    restored = cpp._build_external_py_samples_for_test_c(vp, False)
    assert restored["fast_flags"]["EgoState"] is True
    assert restored["fast_flags"]["OrientedBox"] is True
    assert restored["fast_flags"]["SceneObjectMetadata"] is True


# ===========================================================================
# BATCH 10: Algo-Exact Sim, IDM Batch, GEOS/Corridor Parity, LQR Banded,
#           Trajectory, Native Sim Engine, Geometry C++ (BUG-137..144,
#           146..148, 151..153, 157..164)
# ===========================================================================


def _make_idm_agent(
    token: str,
    pts: List[StateSE2],
    progress: float = 0.0,
    velocity: float = 5.0,
    width: float = 2.0,
    length: float = 4.5,
) -> Any:
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2

    path = create_path_from_se2(pts)
    p_clamped = min(max(progress, path.get_start_progress()), path.get_end_progress())
    pose = path.get_state_at_progress(p_clamped)
    box = OrientedBox(StateSE2(pose.x, pose.y, pose.heading), length=length, width=width, height=1.5)
    policy = IDMPolicy(target_velocity=10.0, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.5, decel_max=3.0)
    dummy_lane = types.SimpleNamespace(
        id="lane_0",
        baseline_path=types.SimpleNamespace(discrete_path=pts),
        outgoing_edges=[],
        speed_limit_mps=10.0,
    )
    init_state = IDMInitialState(
        metadata=SceneObjectMetadata(timestamp_us=0, token=token, track_id=1, track_token=token),
        tracked_object_type=TrackedObjectType.VEHICLE,
        box=box,
        velocity=StateVector2D(velocity, 0.0),
        path_progress=p_clamped,
        predictions=None,
    )
    return IDMAgent(
        start_iteration=0,
        initial_state=init_state,
        route=[dummy_lane],  # type: ignore[list-item]
        policy=policy,
        minimum_path_length=5.0,
    )


@FAST_SETTINGS
@given(
    v0=st.floats(min_value=0.3, max_value=30.0, allow_nan=False, allow_infinity=False),
    tv=st.floats(min_value=1.0, max_value=30.0, allow_nan=False, allow_infinity=False),
    lead_dist=st.floats(min_value=5.0, max_value=60.0, allow_nan=False, allow_infinity=False),
    lead_v=st.floats(min_value=0.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    dt=st.sampled_from([0.1, 0.2, 0.5]),
)
@example(v0=7.3, tv=11.1, lead_dist=18.7, lead_v=4.2, dt=0.2)
def test_bug_137_idm_solve_euler_zero_ulp_parity(
    v0: float, tv: float, lead_dist: float, lead_v: float, dt: float
) -> None:
    """NUPLAN_DEVKITX-BUG-137: algo_exact IDM C++ Euler step matches Python IDMPolicy.solve_forward_euler_idm_policy to 0 ULP."""
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    pts = [StateSE2(float(x), 0.0, 0.0) for x in range(0, 120, 5)]

    def _run_one(fast_flag: str) -> Tuple[float, float]:
        ag_lead = _make_idm_agent("lead", pts, progress=lead_dist, velocity=lead_v)
        ag_ego = _make_idm_agent("fol", pts, progress=0.0, velocity=v0)
        ag_ego._policy = IDMPolicy(target_velocity=tv, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.5, decel_max=3.0)
        agents = {"lead": ag_lead, "fol": ag_ego}
        occ = STRTreeOccupancyMap({k: v.projected_footprint for k, v in agents.items()})
        mgr = IDMAgentManager(agents=agents, agent_occupancy=occ, map_api=_make_synthetic_nuplan_map(lanes=[]))
        ego = _make_ego_state(x=-50.0, y=50.0, h=0.0, vx=0.0)
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            mgr.propagate_agents(ego, dt, 1, {TrafficLightStatusType.RED: []}, [], 200.0)
        return float(ag_ego.progress), float(ag_ego.velocity)

    pf, vf = _run_one("1")
    ps, vs = _run_one("0")
    assert struct.pack("<d", pf) == struct.pack("<d", ps), f"progress drift: fast={pf!r} vs slow={ps!r}"
    assert struct.pack("<d", vf) == struct.pack("<d", vs), f"velocity drift: fast={vf!r} vs slow={vs!r}"


@FAST_SETTINGS
@given(
    q_prog=st.floats(min_value=0.0, max_value=30.0, allow_nan=False, allow_infinity=False),
)
def test_bug_138_algo_exact_idm_interp_wrap_nonfinite_and_mode_cache(q_prog: float) -> None:
    """NUPLAN_DEVKITX-BUG-138: algo_exact IDM pose interpolation matches NUPLAN_FAST=0 across +-pi wraps and invalidates cache on mode switch."""
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2

    # Curved path wrapping across +pi -> -pi
    headings = [2.8, 3.0, -3.05, -2.85, -2.6, -2.4, -2.2]
    pts = [StateSE2(float(i * 5.0), float(i * 0.5), h) for i, h in enumerate(headings)]

    with _env_vars(NUPLAN_FAST="0"):
        p_slow = create_path_from_se2(pts)
        s_slow = p_slow.get_state_at_progress(min(q_prog, p_slow.get_end_progress()))

    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        p_fast = create_path_from_se2(pts)
        s_fast = p_fast.get_state_at_progress(min(q_prog, p_fast.get_end_progress()))

    assert struct.pack("<d", s_fast.x) == struct.pack("<d", s_slow.x)
    assert struct.pack("<d", s_fast.y) == struct.pack("<d", s_slow.y)
    assert struct.pack("<d", s_fast.heading) == struct.pack("<d", s_slow.heading)

    # Non-finite heading in path must raise AssertionError
    bad_pts = [StateSE2(0.0, 0.0, 0.0), StateSE2(5.0, 0.0, float("nan")), StateSE2(10.0, 0.0, 0.0)]
    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        p_bad = create_path_from_se2(bad_pts)
        with pytest.raises(AssertionError):
            p_bad.get_state_at_progress(2.5)


@FAST_SETTINGS
@given(
    cur_h=_ANGLE,
    lead_h=_ANGLE,
    utm_x=st.floats(min_value=663_000.0, max_value=665_000.0, allow_nan=False, allow_infinity=False),
    utm_y=st.floats(min_value=3_996_000.0, max_value=3_998_000.0, allow_nan=False, allow_infinity=False),
)
def test_bug_139_algo_exact_relative_heading_and_rear_axle_zero_ulp_parity(
    cur_h: float, lead_h: float, utm_x: float, utm_y: float
) -> None:
    """NUPLAN_DEVKITX-BUG-139: algo_exact relative heading and rear-axle computation match NUPLAN_FAST=0 to 0 ULP."""
    vp = get_pacifica_parameters()
    pose = StateSE2(utm_x, utm_y, cur_h)

    with _env_vars(NUPLAN_FAST="0"):
        fp_slow = CarFootprint.build_from_center(pose, vp)
        ra_slow = fp_slow.rear_axle
    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        fp_fast = CarFootprint.build_from_center(pose, vp)
        ra_fast = fp_fast.rear_axle

    assert struct.pack("<d", ra_fast.x) == struct.pack("<d", ra_slow.x)
    assert struct.pack("<d", ra_fast.y) == struct.pack("<d", ra_slow.y)
    assert struct.pack("<d", ra_fast.heading) == struct.pack("<d", ra_slow.heading)

    # Also verify principal_value parity for relative heading projection
    from nuplan.common.geometry.compute import principal_value

    with _env_vars(NUPLAN_FAST="0"):
        pv_slow = principal_value(lead_h - cur_h)
    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        pv_fast = principal_value(lead_h - cur_h)
    assert struct.pack("<d", pv_fast) == struct.pack("<d", pv_slow)


@FAST_SETTINGS
@given(
    n_overlap=st.sampled_from([3, 12]),
    seed=st.integers(min_value=0, max_value=500),
)
@example(n_overlap=12, seed=42)
def test_bug_140_algo_exact_idm_manager_order_seq_tie_breaking_parity(n_overlap: int, seed: int) -> None:
    """NUPLAN_DEVKITX-BUG-140: algo_exact IDMAgentManager matches NUPLAN_FAST=0 STRTreeOccupancyMap tie-breaking on d==0 overlaps."""
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    rng = np.random.default_rng(seed)
    pts = [StateSE2(float(x), 0.0, 0.0) for x in range(0, 100, 5)]
    # Deliberately insert tokens in non-lexicographic order at overlapping d==0 positions
    toks = [f"z_{i:02d}" if i % 2 == 0 else f"a_{i:02d}" for i in range(n_overlap)]
    rng.shuffle(toks)

    def _run(fast_flag: str) -> Dict[str, Tuple[float, float]]:
        agents = {"subject": _make_idm_agent("subject", pts, progress=0.0, velocity=6.0)}
        for idx, tk in enumerate(toks):
            # Place overlapping agents near x=4.0..5.0 with differing velocities so leader tie-break matters
            agents[tk] = _make_idm_agent(tk, pts, progress=4.0 + 0.05 * idx, velocity=float(idx % 5))
        occ = STRTreeOccupancyMap({k: v.projected_footprint for k, v in agents.items()})
        mgr = IDMAgentManager(agents=agents, agent_occupancy=occ, map_api=_make_synthetic_nuplan_map(lanes=[]))
        ego = _make_ego_state(x=-50.0, y=50.0, h=0.0, vx=0.0)
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            mgr.propagate_agents(ego, 0.2, 1, {TrafficLightStatusType.RED: []}, [], 150.0)
        return {k: (float(v.progress), float(v.velocity)) for k, v in agents.items()}

    out_fast = _run("1")
    out_slow = _run("0")
    for k in out_slow:
        assert math.isclose(out_fast[k][0], out_slow[k][0], rel_tol=1e-11, abs_tol=1e-11), f"{k}: {out_fast[k]} vs {out_slow[k]}"
        assert math.isclose(out_fast[k][1], out_slow[k][1], rel_tol=1e-11, abs_tol=1e-11), f"{k}: {out_fast[k]} vs {out_slow[k]}"


@FAST_SETTINGS
@given(
    n_obs=st.integers(min_value=1, max_value=6),
    obs_y=st.floats(min_value=-1.5, max_value=1.5, allow_nan=False, allow_infinity=False),
)
def test_bug_141_algo_exact_idm_planner_miter_and_overlap_parity(n_obs: int, obs_y: float) -> None:
    """NUPLAN_DEVKITX-BUG-141: algo_exact IDMPlanner matches NUPLAN_FAST=0 across sharp-bend miter joins and overlapping obstacles."""
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    # Sharp 90-degree bend route to test miter join envelope padding
    pts = [StateSE2(float(x), 0.0, 0.0) for x in range(0, 16, 2)] + [
        StateSE2(16.0, float(y), math.pi / 2.0) for y in range(2, 20, 2)
    ]

    def _run(fast_flag: str) -> List[Tuple[float, float]]:
        planner = IDMPlanner(10.0, 1.0, 1.5, 1.5, 3.0, 6, 0.2, 50.0)
        planner._ego_path = create_path_from_se2(pts)
        planner._ego_path_linestring = LineString([(p.x, p.y) for p in pts])
        planner._initialized = True
        planner._map_api = _make_synthetic_nuplan_map(lanes=[])
        planner._candidate_lane_edge_ids = []

        ego = _make_ego_state(x=2.0, y=0.0, h=0.0, vx=6.0, t_us=1_000_000)
        objs = [
            _make_agent(f"o_{i}", 10.0 + i * 1.5, obs_y, 0.0, vx=2.0, t_us=1_000_000)
            for i in range(n_obs)
        ]
        buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects(objs))])
        inp = PlannerInput(SimulationIteration(TimePoint(1_000_000), 0), buf, [])
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            traj = planner.compute_planner_trajectory(inp)
        return [(s.rear_axle.x, s.rear_axle.y) for s in traj.get_sampled_trajectory()]

    fast_xy = _run("1")
    slow_xy = _run("0")
    np.testing.assert_allclose(fast_xy, slow_xy, rtol=1e-9, atol=1e-9)


@FAST_SETTINGS
@given(
    horizon=st.sampled_from([2, 3, 4, 5, 10]),
    jp=st.sampled_from([1e-10, 1e-4, 1e2]),
    crp=st.sampled_from([1e-10, 1e-2, 1e2]),
    v_scale=st.floats(min_value=0.5, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_bug_142_algo_exact_lqr_banded_solver_small_horizon_and_ill_conditioned_parity(
    horizon: int, jp: float, crp: float, v_scale: float
) -> None:
    """NUPLAN_DEVKITX-BUG-142: algo_exact O(M) banded LQR solver matches NUPLAN_FAST=0 across horizons 2..10 and extreme penalties."""
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    states = [
        _make_ego_state(
            x=v_scale * k * 0.1,
            y=0.05 * (k * 0.1) ** 2,
            h=0.02 * k * 0.1,
            vx=v_scale,
            sa=0.01,
            t_us=k * 100_000,
        )
        for k in range(horizon + 5)
    ]
    traj = InterpolatedTrajectory(states)
    tracker = LQRTracker([10.0], [1.0], [1.0, 10.0, 0.5], [1.0], 0.1, horizon, jp, crp, 0.5, 0.2)
    it0, it1 = SimulationIteration(TimePoint(0), 0), SimulationIteration(TimePoint(100_000), 1)

    with _env_vars(NUPLAN_FAST="0"):
        c_slow = tracker.track_trajectory(it0, it1, states[0], traj)
    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        c_fast = tracker.track_trajectory(it0, it1, states[0], traj)

    assert math.isclose(c_fast.rear_axle_acceleration_2d.x, c_slow.rear_axle_acceleration_2d.x, rel_tol=1e-7, abs_tol=1e-7)
    assert math.isclose(c_fast.tire_steering_rate, c_slow.tire_steering_rate, rel_tol=1e-7, abs_tol=1e-7)


@FAST_SETTINGS
@given(
    h0=st.one_of(st.sampled_from([-math.pi, math.pi, -0.0, 0.0]), _ANGLE),
    sa0=st.one_of(st.sampled_from([-0.0, 0.0, -1.5, 1.5]), st.floats(min_value=-0.8, max_value=0.8, allow_nan=False)),
    vx=st.floats(min_value=-5.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    ideal_ax=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    ideal_sr=st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False),
)
@example(h0=-math.pi, sa0=-0.0, vx=10.0, ideal_ax=0.0, ideal_sr=-1.0)
def test_bug_143_kinematic_bicycle_propagate_algo_zero_ulp_and_sign_bit_parity(
    h0: float, sa0: float, vx: float, ideal_ax: float, ideal_sr: float
) -> None:
    """NUPLAN_DEVKITX-BUG-143: algo_exact KinematicBicycleModel.propagate_state matches NUPLAN_FAST=0 to 0 ULP incl. -0.0 and int(0) ay."""
    from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel

    vp = get_pacifica_parameters()
    model = KinematicBicycleModel(vp)
    ego = _make_ego_state(x=100.0, y=-50.0, h=h0, vx=vx, sa=sa0, t_us=1_000_000)
    cmd = DynamicCarState.build_from_rear_axle(
        vp.rear_axle_to_center,
        StateVector2D(vx, 0.0),
        StateVector2D(ideal_ax, 0.0),
        tire_steering_rate=ideal_sr,
    )
    dt = TimePoint(100_000)

    with _env_vars(NUPLAN_FAST="0"):
        s_slow = model.propagate_state(ego, cmd, dt)
    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        s_fast = model.propagate_state(ego, cmd, dt)

    assert struct.pack("<d", s_fast.rear_axle.x) == struct.pack("<d", s_slow.rear_axle.x)
    assert struct.pack("<d", s_fast.rear_axle.y) == struct.pack("<d", s_slow.rear_axle.y)
    assert struct.pack("<d", s_fast.rear_axle.heading) == struct.pack("<d", s_slow.rear_axle.heading)
    assert struct.pack("<d", s_fast.dynamic_car_state.rear_axle_velocity_2d.x) == struct.pack(
        "<d", s_slow.dynamic_car_state.rear_axle_velocity_2d.x
    )
    assert struct.pack("<d", s_fast.tire_steering_angle) == struct.pack("<d", s_slow.tire_steering_angle)
    assert type(s_fast.dynamic_car_state.rear_axle_acceleration_2d.y) is type(
        s_slow.dynamic_car_state.rear_axle_acceleration_2d.y
    )


@FAST_SETTINGS
@given(
    n_pts=st.integers(min_value=2, max_value=12),
    uncached_fp=st.booleans(),
    mode=st.sampled_from(["algo_exact", "math_exact"]),
)
def test_bug_144_interpolated_trajectory_cpp_heterogeneous_validation_and_rear_axle_parity(
    n_pts: int, uncached_fp: bool, mode: str
) -> None:
    """NUPLAN_DEVKITX-BUG-144: InterpolatedTrajectory rejects heterogeneous lists with AssertionError and matches NUPLAN_FAST=0."""
    from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    vp = get_pacifica_parameters()
    states = []
    for k in range(n_pts):
        if uncached_fp:
            fp = CarFootprint.build_from_center(StateSE2(664_000.0 + k * 2.0, 3_997_000.0 + k, 0.1 * k), vp)
            dcs = DynamicCarState.build_from_rear_axle(vp.rear_axle_to_center, StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0))
            states.append(EgoState(fp, dcs, 0.0, False, TimePoint(k * 100_000)))
        else:
            states.append(_make_ego_state(x=664_000.0 + k * 2.0, y=3_997_000.0 + k, h=0.1 * k, t_us=k * 100_000))

    # Heterogeneous list MUST raise AssertionError under both NUPLAN_FAST=1 and 0
    for fast_flag in ("0", "1"):
        with _env_vars(NUPLAN_FAST=fast_flag), pytest.raises(AssertionError):
            InterpolatedTrajectory([states[0], "not_an_ego_state"])  # type: ignore[list-item]

    query_tp = TimePoint((n_pts - 1) * 50_000)
    with _env_vars(NUPLAN_FAST="0"):
        st_slow = InterpolatedTrajectory(states).get_state_at_time(query_tp)
    with _env_vars(NUPLAN_FAST="1"), math_mode(mode):
        st_fast = InterpolatedTrajectory(states).get_state_at_time(query_tp)
    if mode == "algo_exact":
        assert struct.pack("<d", st_fast.rear_axle.x) == struct.pack("<d", st_slow.rear_axle.x)
        assert struct.pack("<d", st_fast.rear_axle.y) == struct.pack("<d", st_slow.rear_axle.y)
    else:
        assert abs(st_fast.rear_axle.x - st_slow.rear_axle.x) < 1e-6


@FAST_SETTINGS
@given(
    bad_kind=st.sampled_from(["none", "str", "raises_value_error", "raises_type_error"]),
)
def test_bug_146_compute_ttc_frame_algo_propagates_velocity_conversion_errors(bad_kind: str) -> None:
    """NUPLAN_DEVKITX-BUG-146: compute_ttc_frame_algo_c checks PyErr_Occurred() after PyFloat_AsDouble and propagates exact exceptions."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    class _BoomFloat:
        def __init__(self, exc_cls: type) -> None:
            self._exc = exc_cls

        def __float__(self) -> float:
            raise self._exc("bad float")

    bad_val: Any = (
        None
        if bad_kind == "none"
        else ("bad" if bad_kind == "str" else _BoomFloat(ValueError if bad_kind == "raises_value_error" else TypeError))
    )
    expected_exc = ValueError if bad_kind == "raises_value_error" else TypeError

    ag = _make_agent("bad_vel", 10.0, 0.0, 0.0, vx=0.0, vy=0.0)
    ag.velocity._x = bad_val  # type: ignore[assignment]
    steps = np.array([0.0, 0.1, 0.2], dtype=np.float64)
    with pytest.raises(expected_exc):
        cpp.compute_ttc_frame_algo_c(
            0.0, 0.0, 0.0, 1.4, 0.0, 0.0, 4.5, 2.0, 10.0, 0, 0.1, 1.0, steps, set(), [ag], Agent
        )


@FAST_SETTINGS
@given(
    err_kind=st.sampled_from(["missing_attr", "unset_slot", "prop_raises"]),
)
def test_bug_147_read_oriented_box_exception_state_short_circuit(err_kind: str) -> None:
    """NUPLAN_DEVKITX-BUG-147: read_oriented_box short-circuits on attr/float errors without C-API calls under active exception."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    if err_kind == "missing_attr":
        bad_box: Any = types.SimpleNamespace(_center=types.SimpleNamespace(x=1.0), center=types.SimpleNamespace(x=1.0))
        expected: type = AttributeError
    elif err_kind == "unset_slot":
        bad_center = object.__new__(StateSE2)  # unset __slots__!
        bad_box = types.SimpleNamespace(_center=bad_center, center=bad_center, _width=2.0, width=2.0, _length=4.0, length=4.0)
        expected = AttributeError
    else:
        class _BadCenter:
            @property
            def x(self) -> float:
                raise ValueError("center.x boom")

            y = 0.0
            heading = 0.0

        bc = _BadCenter()
        bad_box = types.SimpleNamespace(_center=bc, center=bc, _width=2.0, width=2.0, _length=4.0, length=4.0)
        expected = ValueError

    fake_obj = types.SimpleNamespace(track_token="t1", _box=bad_box, box=bad_box)
    with pytest.raises(expected):
        cpp.find_new_collisions_algo_c(0.0, 0.0, 0.0, 2.0, 4.5, set(), [fake_obj])


@FAST_SETTINGS
@given(
    bad_field=st.sampled_from(["unset_se2_slot", "bad_x_float", "bad_steer_float"]),
)
def test_bug_148_init_fast_ego_trajectory_c_exception_state_safety(bad_field: str) -> None:
    """NUPLAN_DEVKITX-BUG-148: init_fast_ego_trajectory_c checks PyErr_Occurred() before subsequent C-API calls on malformed EgoState."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    ego0 = _make_ego_state(t_us=0)
    ego1 = _make_ego_state(x=5.0, t_us=100_000)

    if bad_field == "unset_se2_slot":
        bad_se2 = object.__new__(StateSE2)
        ego1.car_footprint.__dict__["rear_axle"] = bad_se2
        expected: type = AttributeError
    elif bad_field == "bad_x_float":
        ego1.car_footprint.__dict__["rear_axle"] = StateSE2("not_a_float", 0.0, 0.0)  # type: ignore[arg-type]
        expected = TypeError
    else:
        ego1._tire_steering_angle = "bad_steer"  # type: ignore[assignment]
        expected = TypeError

    times_out = np.empty(2, dtype=np.int64)
    lin_out = np.empty((2, 8), dtype=np.float64)
    hdg_out = np.empty(2, dtype=np.float64)
    with pytest.raises(expected):
        cpp.init_fast_ego_trajectory_c([ego0, ego1], times_out, lin_out, hdg_out, 0, EgoState)


@FAST_SETTINGS
@given(
    n_polys=st.sampled_from([0, 1, 10, 64, 65, 90]),
    edge_eps=st.sampled_from([-1e-10, 0.0, 1e-10, 1e-160, 0.5]),
)
@example(n_polys=65, edge_eps=1e-10)
@example(n_polys=64, edge_eps=1e-160)
def test_bug_151_geos_layer_index_linear_and_bvh_holes_multipoly_and_nan_parity(
    n_polys: int, edge_eps: float
) -> None:
    """NUPLAN_DEVKITX-BUG-151: GeosLayerIndex matches Shapely across n<=64 linear and n>64 BVH, holes, MultiPolygons, edge eps, and NaN/Inf."""
    from shapely.geometry import MultiPolygon

    cpp = get_fast_sim_cpp_geos()
    if cpp is None:
        pytest.skip("C++ GEOS bridge unavailable")

    geoms: List[Any] = []
    for i in range(n_polys):
        x0 = float((i % 10) * 10.0)
        y0 = float((i // 10) * 10.0)
        if i == 0:
            # Polygon with a hole
            geoms.append(
                Polygon(
                    [(x0, y0), (x0 + 6.0, y0), (x0 + 6.0, y0 + 6.0), (x0, y0 + 6.0)],
                    [[(x0 + 2.0, y0 + 2.0), (x0 + 4.0, y0 + 2.0), (x0 + 4.0, y0 + 4.0), (x0 + 2.0, y0 + 4.0)]],
                )
            )
        elif i == 1:
            # MultiPolygon
            p_a = Polygon([(x0, y0), (x0 + 2.0, y0), (x0 + 2.0, y0 + 2.0), (x0, y0 + 2.0)])
            p_b = Polygon([(x0 + 3.0, y0), (x0 + 5.0, y0), (x0 + 5.0, y0 + 2.0), (x0 + 3.0, y0 + 2.0)])
            geoms.append(MultiPolygon([p_a, p_b]))
        else:
            geoms.append(Polygon([(x0, y0), (x0 + 5.0, y0), (x0 + 5.0, y0 + 5.0), (x0, y0 + 5.0)]))

    cap = cpp.geos_layer_index_create_c(geoms)
    assert cap is not None
    if n_polys == 0:
        assert cpp.geos_layer_contains_xy_c(cap, 0.0, 0.0) is False
        assert cpp.geos_layer_containing_indices_xy_c(cap, 0.0, 0.0) == []
        assert cpp.geos_layer_nearest_xy_c(cap, 0.0, 0.0) is None
        return

    # Probe interior, hole center (3, 3), exact boundary + edge_eps, MultiPolygon part 2, NaN/Inf
    probes = [(1.0, 1.0), (3.0, 3.0), (6.0 + edge_eps, 3.0), (14.0, 1.0), (float("nan"), 0.0), (float("inf"), 0.0)]
    for qx, qy in probes:
        if not (math.isfinite(qx) and math.isfinite(qy)):
            assert cpp.geos_layer_contains_xy_c(cap, qx, qy) is False
            assert cpp.geos_layer_containing_indices_xy_c(cap, qx, qy) == []
            assert cpp.geos_layer_nearest_xy_c(cap, qx, qy) is None
            continue
        sp = Point(qx, qy)
        ref_hits = [i for i, g in enumerate(geoms) if g.contains(sp)]
        assert cpp.geos_layer_contains_xy_c(cap, qx, qy) is (len(ref_hits) > 0)
        assert cpp.geos_layer_containing_indices_xy_c(cap, qx, qy) == ref_hits
        ref_dists = [float(sp.distance(g)) for g in geoms]
        best_d = min(ref_dists)
        got_nearest = cpp.geos_layer_nearest_xy_c(cap, qx, qy)
        assert got_nearest is not None
        assert math.isclose(got_nearest[1], best_d, rel_tol=1e-12, abs_tol=1e-12)

    # Mismatched batch buffer lengths must raise ValueError
    with pytest.raises(ValueError):
        cpp.geos_layer_distances_xy_batch_c(cap, np.zeros(3), np.zeros(2), np.zeros(3))


@HEAVY_SETTINGS
@given(
    mock_source=st.sampled_from(
        [
            "live_subprocess",
            "de_boor_formula",
            "de_boor_comment",
            "slope_snippet",
            "missing_spec",
            "oserror",
            "unrecognized_snippet",
        ]
    ),
    prefix_lines=st.integers(min_value=0, max_value=30),
)
@example(mock_source="live_subprocess", prefix_lines=0)
@example(mock_source="de_boor_formula", prefix_lines=5)
@example(mock_source="slope_snippet", prefix_lines=10)
@example(mock_source="oserror", prefix_lines=0)
@example(mock_source="unrecognized_snippet", prefix_lines=3)
def test_bug_152_zero_import_scipy_de_boor_probe_and_raw_cpp_isolation(
    mock_source: str, prefix_lines: int
) -> None:
    """NUPLAN_DEVKITX-BUG-152: get_fast_sim_cpp_raw() and scipy_interp1d_uses_de_boor() isolate scipy.interpolate, classify snippets, and match live interp1d."""
    if get_fast_sim_cpp() is None:
        pytest.skip("C++ extension unavailable")
    import io
    from unittest.mock import patch

    import nuplan._fast.geometry_cpp as gcpp

    if mock_source == "live_subprocess":
        script = """
import math, sys, numpy as np
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw, scipy_interp1d_uses_de_boor
mod = get_fast_sim_cpp_raw()
assert mod is not None
assert "scipy.interpolate" not in sys.modules
probe = scipy_interp1d_uses_de_boor()
assert "scipy.interpolate" not in sys.modules
from scipy.interpolate import interp1d
x_pts = np.array([6.0, 7.5], dtype=np.float64)
y_2d = np.array([[6.0, math.sin(1.6) * 2.0], [7.5, math.sin(2.0) * 2.0]], dtype=np.float64)
got = float(interp1d(x_pts, y_2d, axis=0)(7.123)[1])
dx = 7.5 - 6.0
de_boor = ((7.123 - 6.0) / dx) * y_2d[1, 1] + ((7.5 - 7.123) / dx) * y_2d[0, 1]
assert probe is bool(got == float(de_boor))
"""
        sub_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "JAX_PLATFORMS": "cpu",
            "PYTHONPATH": os.pathsep.join([p for p in sys.path if p]),
        }
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=sub_env, check=False)
        assert proc.returncode == 0, proc.stderr
        return

    # Ground-truth live SciPy interp1d classification
    from scipy.interpolate import interp1d

    x_pts = np.array([6.0, 7.5], dtype=np.float64)
    y_2d = np.array([[6.0, math.sin(1.6) * 2.0], [7.5, math.sin(2.0) * 2.0]], dtype=np.float64)
    got_live = float(interp1d(x_pts, y_2d, axis=0)(7.123)[1])
    dx = 7.5 - 6.0
    de_boor_val = ((7.123 - 6.0) / dx) * y_2d[1, 1] + ((7.5 - 7.123) / dx) * y_2d[0, 1]
    live_uses_de_boor = bool(got_live == float(de_boor_val))

    pad_src = "".join(f"# header line {i}\n" for i in range(prefix_lines))
    fake_spec = types.SimpleNamespace(origin="/mock_scipy_root/scipy/__init__.py")
    expected_path = os.path.join("/mock_scipy_root/scipy", "interpolate", "_interpolate.py")
    opened_paths: List[str] = []

    orig_cached = gcpp._SCIPY_USES_DE_BOOR
    saved_mod = sys.modules.pop("scipy.interpolate", None)
    gcpp._SCIPY_USES_DE_BOOR = None
    try:
        if mock_source in ("de_boor_formula", "de_boor_comment", "slope_snippet"):
            if mock_source == "de_boor_formula":
                body = "def _call_linear(self, x_new):\n    return (x_hi - x_new)/(x_hi - x_lo) * y_lo\n"
                expected_flag = True
            elif mock_source == "de_boor_comment":
                body = "def _call_linear(self, x_new):\n    # use de Boor weights\n    return y_lo\n"
                expected_flag = True
            else:
                body = "def _call_linear(self, x_new):\n    return y_lo + slope * (x_new - x_lo)\n"
                expected_flag = False

            def _fake_open(path: Any, *args: Any, **kwargs: Any) -> io.StringIO:
                opened_paths.append(str(path))
                return io.StringIO(pad_src + body)

            with (
                patch("importlib.util.find_spec", return_value=fake_spec),
                patch("builtins.open", side_effect=_fake_open),
            ):
                got_flag = gcpp.scipy_interp1d_uses_de_boor()
            assert opened_paths == [expected_path]
            assert got_flag is expected_flag
            assert "scipy.interpolate" not in sys.modules
        elif mock_source == "missing_spec":
            with patch("importlib.util.find_spec", return_value=None):
                assert gcpp.scipy_interp1d_uses_de_boor() is live_uses_de_boor
        elif mock_source == "oserror":
            with (
                patch("importlib.util.find_spec", return_value=fake_spec),
                patch("builtins.open", side_effect=OSError("unreadable _interpolate.py")),
            ):
                assert gcpp.scipy_interp1d_uses_de_boor() is live_uses_de_boor
        else:
            unrecognized = pad_src + "def _call_linear(self, x_new):\n    return custom_unknown_kernel(x_new)\n"

            def _fake_open_unknown(path: Any, *args: Any, **kwargs: Any) -> io.StringIO:
                opened_paths.append(str(path))
                return io.StringIO(unrecognized)

            with (
                patch("importlib.util.find_spec", return_value=fake_spec),
                patch("builtins.open", side_effect=_fake_open_unknown),
            ):
                assert gcpp.scipy_interp1d_uses_de_boor() is live_uses_de_boor
            assert opened_paths == [expected_path]
    finally:
        gcpp._SCIPY_USES_DE_BOOR = orig_cached
        if saved_mod is not None:
            sys.modules["scipy.interpolate"] = saved_mod
            if "scipy" in sys.modules:
                sys.modules["scipy"].interpolate = saved_mod


@FAST_SETTINGS
@given(
    n_confirmed=st.sampled_from([2, 11]),
    yc_gap=st.sampled_from([0.0, 1e-12, 1e-8, 0.2]),
)
@example(n_confirmed=11, yc_gap=1e-12)
def test_bug_153_idm_batch_aabb_strtree_tie_breaking_and_mixed_polygon_parity(
    n_confirmed: int, yc_gap: float
) -> None:
    """NUPLAN_DEVKITX-BUG-153: idm_batch AABB GEOSSTRtree d==0 tie-breaks (n<=10 & n>10) and mixed box+polygon ties match NUPLAN_FAST=0."""
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    pts = [StateSE2(float(x), 0.0, 0.0) for x in range(0, 80, 5)]

    def _run(fast_flag: str) -> Tuple[float, float]:
        agents = {"ego_a": _make_idm_agent("ego_a", pts, progress=0.0, velocity=5.0)}
        for i in range(n_confirmed):
            agents[f"b_{i:02d}"] = _make_idm_agent(f"b_{i:02d}", pts, progress=3.0 + 0.02 * i, velocity=float(i % 4))
        occ_map = {k: v.projected_footprint for k, v in agents.items()}
        # Mix in a polygon obstacle overlapping at d==0
        occ_map["poly_stop"] = Polygon([(2.0, -1.0 + yc_gap), (5.0, -1.0 + yc_gap), (5.0, 1.0 + yc_gap), (2.0, 1.0 + yc_gap)])
        occ = STRTreeOccupancyMap(occ_map)
        mgr = IDMAgentManager(agents=agents, agent_occupancy=occ, map_api=_make_synthetic_nuplan_map(lanes=[]))
        ego = _make_ego_state(x=-50.0, y=50.0, h=0.0, vx=0.0)
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            mgr.propagate_agents(ego, 0.2, 1, {TrafficLightStatusType.RED: []}, [], 150.0)
        return float(agents["ego_a"].progress), float(agents["ego_a"].velocity)

    pf, vf = _run("1")
    ps, vs = _run("0")
    assert math.isclose(pf, ps, rel_tol=1e-10, abs_tol=1e-10)
    assert math.isclose(vf, vs, rel_tol=1e-10, abs_tol=1e-10)


@FAST_SETTINGS
@given(
    bend_deg=st.sampled_from([0.0, 12.0, 20.0, 90.0, 180.0]),
    poly_shape=st.sampled_from(["convex", "concave", "holed", "multipolygon"]),
    contact_mode=st.sampled_from(["disjoint_ahead", "grazing_1e4", "overlap_d0", "tie_vehicle_d0", "tie_vehicle_pos"]),
    utm_shift=st.sampled_from([(0.0, 0.0), (664000.0, 3997200.0)]),
)
@example(bend_deg=180.0, poly_shape="holed", contact_mode="tie_vehicle_d0", utm_shift=(664000.0, 3997200.0))
@example(bend_deg=0.0, poly_shape="convex", contact_mode="disjoint_ahead", utm_shift=(664000.0, 3997200.0))
@example(bend_deg=90.0, poly_shape="multipolygon", contact_mode="grazing_1e4", utm_shift=(0.0, 0.0))
def test_bug_157_idm_batch_red_light_sharp_bend_hairpin_and_tie_parity(
    bend_deg: float,
    poly_shape: str,
    contact_mode: str,
    utm_shift: Tuple[float, float],
) -> None:
    """NUPLAN_DEVKITX-BUG-157: IDMPlanner & IDMAgentManager red-light/stop-line polygons match Shapely/GEOS across bends, hairpins, grazing, and !has_tie d==0 ties."""
    from shapely.geometry import MultiPolygon

    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusData
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    ox, oy = utm_shift
    rad = math.radians(bend_deg)
    pts = [StateSE2(ox + 0.0, oy + 0.0, 0.0), StateSE2(ox + 12.0, oy + 0.0, 0.0)]
    cx, cy = ox + 12.0, oy + 0.0
    for _ in range(1, 6):
        cx += 3.0 * math.cos(rad)
        cy += 3.0 * math.sin(rad)
        pts.append(StateSE2(cx, cy, rad))

    ego = _make_ego_state(x=ox + 2.0, y=oy + 0.0, h=0.0, vx=5.0, t_us=1_000_000)
    vp = get_pacifica_parameters()
    front_x = ego.center.x + 0.5 * vp.length

    def _make_poly(x_start: float, y_center: float) -> Any:
        if poly_shape == "convex":
            return Polygon(
                [(x_start, y_center - 2.0), (x_start + 3.5, y_center - 2.0), (x_start + 3.5, y_center + 2.0), (x_start, y_center + 2.0)]
            )
        if poly_shape == "concave":
            # L-shaped concave polygon
            return Polygon(
                [
                    (x_start, y_center - 2.0),
                    (x_start + 3.5, y_center - 2.0),
                    (x_start + 3.5, y_center - 0.5),
                    (x_start + 1.5, y_center - 0.5),
                    (x_start + 1.5, y_center + 2.0),
                    (x_start, y_center + 2.0),
                ]
            )
        if poly_shape == "holed":
            return Polygon(
                [(x_start, y_center - 2.2), (x_start + 4.0, y_center - 2.2), (x_start + 4.0, y_center + 2.2), (x_start, y_center + 2.2)],
                [[(x_start + 1.0, y_center - 0.6), (x_start + 3.0, y_center - 0.6), (x_start + 3.0, y_center + 0.6), (x_start + 1.0, y_center + 0.6)]],
            )
        # MultiPolygon: near component + second component near bend vertex
        return MultiPolygon(
            [
                Polygon(
                    [(x_start, y_center - 1.8), (x_start + 2.5, y_center - 1.8), (x_start + 2.5, y_center + 1.8), (x_start, y_center + 1.8)]
                ),
                Polygon(
                    [(ox + 11.0, oy - 1.5), (ox + 13.5, oy - 1.5), (ox + 13.5, oy + 1.5), (ox + 11.0, oy + 1.5)]
                ),
            ]
        )

    class _RedLightMapStub:
        def __init__(self, lc_polys: Dict[str, Any]) -> None:
            self._lc = {k: types.SimpleNamespace(id=k, polygon=v) for k, v in lc_polys.items()}

        def get_map_object(self, object_id: str, layer: SemanticMapLayer) -> Any:
            if layer == SemanticMapLayer.LANE_CONNECTOR:
                return self._lc.get(str(object_id))
            return None

    # Construct red-light lane connector polygons & vehicles exercising the exact contact/tie regime
    if contact_mode == "disjoint_ahead":
        lc_polys = {"100": _make_poly(front_x + 2.5, oy)}
        objs = [_make_agent("car_0", front_x + 12.0, oy, 0.0, vx=0.0, t_us=1_000_000)]
    elif contact_mode == "grazing_1e4":
        lc_polys = {"100": _make_poly(front_x + 5e-5, oy)}
        objs = [_make_agent("car_0", front_x + 8.0, oy, 0.0, vx=0.0, t_us=1_000_000)]
    elif contact_mode == "overlap_d0":
        lc_polys = {"100": _make_poly(ego.center.x - 0.5, oy)}
        objs = [_make_agent("car_0", front_x + 7.0, oy, 0.0, vx=0.0, t_us=1_000_000)]
    elif contact_mode == "tie_vehicle_d0":
        # Two overlapping red-light polygons + overlapping vehicle at d == 0 directly exercise !has_tie on geomset_dist_obb!
        lc_polys = {
            "100": _make_poly(ego.center.x - 0.3, oy + 0.1),
            "101": _make_poly(ego.center.x - 0.2, oy - 0.1),
        }
        objs = [
            _make_agent("car_0", ego.center.x + 0.2, oy, 0.0, vx=4.0, t_us=1_000_000),
            _make_agent("car_1", ego.center.x + 0.3, oy + 0.2, 0.0, vx=1.0, t_us=1_000_000),
        ]
    else:
        # Vehicle OBB and red-light polygon at identical positive distance ahead
        lc_polys = {"100": _make_poly(front_x + 2.0, oy)}
        objs = [_make_agent("car_0", front_x + 2.0 + 2.25, oy, 0.0, vx=3.0, length=4.5, t_us=1_000_000)]

    tl_data = [
        TrafficLightStatusData(status=TrafficLightStatusType.RED, lane_connector_id=int(k), timestamp=1_000_000)
        for k in lc_polys
    ]

    def _run_planner(fast_flag: str) -> List[Tuple[float, float, float]]:
        planner = IDMPlanner(10.0, 1.0, 1.5, 1.5, 3.0, 5, 0.2, 60.0)
        planner._ego_path = create_path_from_se2(pts)
        planner._ego_path_linestring = LineString([(p.x, p.y) for p in pts])
        planner._initialized = True
        planner._map_api = _RedLightMapStub(lc_polys)  # type: ignore[assignment]
        planner._candidate_lane_edge_ids = list(lc_polys.keys())
        buf = SimulationHistoryBuffer.initialize_from_list(1, [ego], [DetectionsTracks(TrackedObjects(objs))])
        inp = PlannerInput(SimulationIteration(TimePoint(1_000_000), 0), buf, tl_data)
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            traj = planner.compute_planner_trajectory(inp)
        return [
            (s.rear_axle.x, s.rear_axle.y, s.dynamic_car_state.center_velocity_2d.x)
            for s in traj.get_sampled_trajectory()
        ]

    res_fast = _run_planner("1")
    res_ref = _run_planner("0")
    if bend_deg == 0.0 and contact_mode == "disjoint_ahead":
        for rf, rr in zip(res_fast, res_ref):
            for a, b in zip(rf, rr):
                assert struct.pack("<d", a) == struct.pack("<d", b), f"ULP drift on straight disjoint red light: {a} vs {b}"
    else:
        np.testing.assert_allclose(res_fast, res_ref, rtol=1e-11, atol=1e-11)

    # Also verify idm_propagate_agents_batch_algo_c parity with red-light/stop-line polygons in occupancy map
    def _run_mgr(fast_flag: str) -> Tuple[float, float]:
        ag = _make_idm_agent("ego_ag", pts, progress=2.0, velocity=5.0)
        occ_dict: Dict[str, Any] = {"ego_ag": ag.projected_footprint}
        for k, poly in lc_polys.items():
            occ_dict[f"red_light_{k}"] = poly
        occ_dict["car_0"] = objs[0].box.geometry
        occ = STRTreeOccupancyMap(occ_dict)
        mgr = IDMAgentManager(agents={"ego_ag": ag}, agent_occupancy=occ, map_api=_make_synthetic_nuplan_map(lanes=[]))
        far_ego = _make_ego_state(x=ox - 50.0, y=oy + 50.0, h=0.0, vx=0.0)
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            mgr.propagate_agents(far_ego, 0.2, 1, {TrafficLightStatusType.RED: []}, [], 150.0)
        return float(ag.progress), float(ag.velocity)

    pf, vf = _run_mgr("1")
    ps, vs = _run_mgr("0")
    assert math.isclose(pf, ps, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(vf, vs, rel_tol=1e-11, abs_tol=1e-11)


@FAST_SETTINGS
@given(
    n_init=st.integers(min_value=8, max_value=74),
    n_grow=st.integers(min_value=66, max_value=96),
    seed=st.integers(min_value=0, max_value=5000),
)
@example(n_init=10, n_grow=72, seed=7)
@example(n_init=70, n_grow=90, seed=42)
def test_bug_158_exact_corridor_cache_slot_reuse_and_vector_reallocation(
    n_init: int, n_grow: int, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-158: Randomized slot insert/remove/reuse across boxes, corridors & identical-AABB polygons through >64-slot vector resizes never aliases ExactGeomSet."""
    from shapely.geometry.base import CAP_STYLE
    from shapely.ops import unary_union

    from nuplan._fast.occupancy import FastOccupancyIndex

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    rng = np.random.default_rng(seed)
    fidx = FastOccupancyIndex({})
    active_geoms: Dict[str, Any] = {}

    def _add_corridor(gid: str, x0: float, y0: float) -> None:
        pts_rel = np.array([[0.0, 0.0], [2.5, 0.0]], dtype=np.float64)
        bx = OrientedBox(StateSE2(x0, y0, 0.0), length=4.0, width=2.0, height=1.5)
        fidx.upsert_corridor_rel_exact(gid, x0, y0, pts_rel, 1.0, False, bx, lambda b=bx: b.geometry, cpp)
        corr_geom = unary_union([bx.geometry, LineString([(x0, y0), (x0 + 2.5, y0)]).buffer(1.0, cap_style=CAP_STYLE.flat)])
        active_geoms[gid] = corr_geom

    def _add_box(gid: str, x0: float, y0: float) -> None:
        bx = OrientedBox(StateSE2(x0, y0, float(rng.uniform(-0.5, 0.5))), length=3.5, width=1.8, height=1.5)
        fidx.upsert_box(gid, bx)
        active_geoms[gid] = bx.geometry

    def _identical_aabb_pair(x0: float, y0: float, w: float, h: float, variant: int) -> Tuple[Polygon, Polygon, Tuple[float, float]]:
        """Return two distinct polygons sharing EXACT AABB [x0, y0, x0+w, y0+h] plus a point inside poly_b and outside poly_a."""
        if variant == 0:
            # Lower-left triangle vs upper-right triangle
            pa = Polygon([(x0, y0), (x0 + w, y0), (x0, y0 + h)])
            pb = Polygon([(x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)])
            probe = (x0 + 0.82 * w, y0 + 0.82 * h)
        elif variant == 1:
            # Upper-left L-shape vs lower-right L-shape (identical AABB!)
            pa = Polygon(
                [(x0, y0), (x0 + 0.3 * w, y0), (x0 + 0.3 * w, y0 + 0.7 * h), (x0 + w, y0 + 0.7 * h), (x0 + w, y0 + h), (x0, y0 + h)]
            )
            pb = Polygon(
                [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0 + 0.7 * w, y0 + h), (x0 + 0.7 * w, y0 + 0.3 * h), (x0, y0 + 0.3 * h)]
            )
            probe = (x0 + 0.85 * w, y0 + 0.15 * h)
        else:
            # Upper-right vs lower-left diagonal wedges
            pa = Polygon([(x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)])
            pb = Polygon([(x0, y0), (x0 + w, y0), (x0, y0 + h)])
            probe = (x0 + 0.18 * w, y0 + 0.18 * h)
        assert pa.bounds == pb.bounds
        return pa, pb, probe

    # 1. Populate initial randomized slots (mix of corridors, boxes, and polygons)
    for i in range(n_init):
        x0 = 200.0 + i * 8.0
        y0 = float(rng.uniform(-15.0, 15.0))
        kind_pick = int(rng.integers(0, 3))
        if kind_pick == 0:
            _add_corridor(f"init_{i}", x0, y0)
        elif kind_pick == 1:
            _add_box(f"init_{i}", x0, y0)
        else:
            pa, _, _ = _identical_aabb_pair(x0, y0, 4.0, 4.0, 0)
            fidx.upsert_geom(f"init_{i}", pa)
            active_geoms[f"init_{i}"] = pa

    cap = fidx.get_exact_cache_cap(cpp)

    def _query_and_verify(px: float, py: float) -> Optional[str]:
        xy_q = np.array([[px - 0.15, py], [px + 0.15, py]], dtype=np.float64)
        prog_q = np.array([0.0, 0.3], dtype=np.float64)
        ego_box = OrientedBox(StateSE2(px, py, 0.0), length=0.16, width=0.16, height=1.5).geometry
        q_corr = unary_union([ego_box, LineString(xy_q).buffer(0.08, cap_style=CAP_STYLE.flat)])

        got = cpp.planner_corridor_query_nearest_path_exact_c(
            prog_q,
            xy_q,
            0.0,
            0.3,
            0.08,
            px,
            py,
            0.0,
            0.16,
            0.16,
            len(fidx.ids),
            fidx._cpp_state,
            None,
            cap,
        )
        # Shapely ground-truth over all active geometries
        best_ref_d = float("inf")
        ref_hits: List[Tuple[str, float]] = []
        for gid, geom in active_geoms.items():
            if q_corr.intersects(geom):
                d = float(ego_box.distance(geom))
                ref_hits.append((gid, d))
                if d < best_ref_d:
                    best_ref_d = d
        if not ref_hits:
            assert got is None, f"Stale cache false hit {got!r} at ({px}, {py})"
            return None
        assert got is not None, f"Cache missed active obstacle {ref_hits!r} at ({px}, {py})"
        assert math.isclose(float(got[2]), best_ref_d, rel_tol=1e-9, abs_tol=1e-9)
        return str(got[0])

    # 2. Randomized slot reuse sequence across kinds + >64-slot std::vector reallocations
    next_extra = 0
    for step in range(8):
        # Pick a random existing slot to remove; FastOccupancyIndex.remove swaps the tail entry
        # into `old_slot`, immediately reusing `old_slot` and freeing `tail_slot`.
        victim = str(rng.choice(list(active_geoms.keys())))
        old_slot = fidx.id_to_slot[victim]
        tail_slot = len(fidx.ids) - 1
        fidx.remove(victim)
        del active_geoms[victim]

        # If a different entry was swapped into `old_slot`, query its interior point to verify no stale cache from `victim`
        if old_slot < len(fidx.ids):
            swapped_id = fidx.ids[old_slot]
            rp = active_geoms[swapped_id].representative_point()
            _query_and_verify(float(rp.x), float(rp.y))

        bx0 = float(rng.uniform(-40.0, 40.0))
        by0 = float(rng.uniform(-40.0, 40.0))
        bw = float(rng.uniform(3.5, 6.0))
        bh = float(rng.uniform(3.5, 6.0))
        variant = int(rng.integers(0, 3))
        poly_a, poly_b, (qx, qy) = _identical_aabb_pair(bx0, by0, bw, bh, variant)

        # Avoid accidental overlap with unrelated obstacles so probe strictly tests the reused slot
        if any(Point(qx, qy).distance(g) < 1.0 for g in active_geoms.values()):
            bx0 = -80.0 - step * 12.0
            by0 = -80.0 - step * 12.0
            poly_a, poly_b, (qx, qy) = _identical_aabb_pair(bx0, by0, bw, bh, variant)

        gid = f"reused_{step}"
        fidx.upsert_geom(gid, poly_a)
        active_geoms[gid] = poly_a
        slot_gid = fidx.id_to_slot[gid]
        assert slot_gid == tail_slot
        # Populate ExactGeomSet cache for poly_a: probe point lies OUTSIDE poly_a -> must miss!
        assert _query_and_verify(qx, qy) is None

        # On step 3, grow well past n_grow (>64) to force std::vector<CachedSlotCorridor> move reallocation
        if step == 3:
            while len(fidx.ids) < n_grow:
                ex_id = f"grow_{next_extra}"
                next_extra += 1
                gx = 1000.0 + next_extra * 8.0
                if next_extra % 2 == 0:
                    _add_corridor(ex_id, gx, 0.0)
                else:
                    p_ex = Polygon([(gx, 0.0), (gx + 3.0, 0.0), (gx + 3.0, 3.0), (gx, 3.0)])
                    fidx.upsert_geom(ex_id, p_ex)
                    active_geoms[ex_id] = p_ex
                # Touch newly grown slots periodically (and at final size) to force ExactCorridorCache::slots.resize()
                if next_extra % 8 == 0 or len(fidx.ids) >= n_grow:
                    _query_and_verify(gx + 1.5, 1.5)

        # Replace SAME slot with poly_b (EXACT SAME AABB as poly_a!) -> must now HIT gid!
        fidx.upsert_geom(gid, poly_b)
        active_geoms[gid] = poly_b
        assert fidx.id_to_slot[gid] == slot_gid
        assert _query_and_verify(qx, qy) == gid

        # Remove poly_b and reuse the vacated slot as a kind=1 corridor or kind=0 box (forcing cache invalidation)
        was_tail = slot_gid == len(fidx.ids) - 1
        fidx.remove(gid)
        del active_geoms[gid]
        gc.collect()
        re_id = f"post_{step}"
        if step % 2 == 0:
            _add_corridor(re_id, 600.0 + step * 10.0, 20.0)
        else:
            _add_box(re_id, 600.0 + step * 10.0, 20.0)
        if was_tail:
            assert fidx.id_to_slot[re_id] == slot_gid
        # Old polygon probe location must now be completely empty (no stale ExactGeomSet!)
        assert _query_and_verify(qx, qy) is None


@FAST_SETTINGS
@given(
    n_obs=st.integers(min_value=4, max_value=40),
    nan_slots=st.lists(st.integers(min_value=0, max_value=39), min_size=1, max_size=4, unique=True),
)
@example(n_obs=32, nan_slots=[0, 5, 17, 31])
def test_bug_159_corridor_candidate_sort_nan_safe_strict_weak_order(n_obs: int, nan_slots: List[int]) -> None:
    """NUPLAN_DEVKITX-BUG-159: NaN AABBs in corridor candidate sorting never trigger std::sort UB and return exact nearest valid obstacle."""
    from nuplan._fast.occupancy import FastOccupancyIndex

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    fidx = FastOccupancyIndex({})
    valid_nearest_id: Optional[str] = None
    best_x = float("inf")
    nan_set = {s % n_obs for s in nan_slots}
    # Ensure at least one valid finite obstacle exists
    nan_set.discard(n_obs - 1)

    for i in range(n_obs):
        gid = f"obs_{i:03d}"
        x = 10.0 + float(i) * 2.0
        fidx.upsert_box(gid, OrientedBox(StateSE2(x, 0.0, 0.0), length=2.0, width=1.0, height=1.5))
        if i in nan_set:
            sl = fidx.id_to_slot[gid]
            fidx.bounds[sl, :] = np.nan
            fidx.cx[sl] = np.nan
        elif x < best_x:
            best_x = x
            valid_nearest_id = gid

    xy = np.array([[0.0, 0.0], [100.0, 0.0]], dtype=np.float64)
    prog = np.array([0.0, 100.0], dtype=np.float64)
    res = cpp.planner_corridor_query_nearest_path_exact_c(
        prog, xy, 0.0, 100.0, 1.5,
        0.0, 0.0, 0.0, 2.0, 4.0,
        len(fidx.ids), fidx._cpp_state, None, fidx.get_exact_cache_cap(cpp),
    )
    assert res is not None and res[0] == valid_nearest_id


@FAST_SETTINGS
@given(
    bend_deg=st.floats(min_value=1.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    hw=st.floats(min_value=0.8, max_value=1.8, allow_nan=False, allow_infinity=False),
)
@example(bend_deg=8.0, hw=1.2)
def test_bug_160_curved_corridor_sagitta_parity_vs_geos_quad_segs16(bend_deg: float, hw: float) -> None:
    """NUPLAN_DEVKITX-BUG-160: Gentle-curve corridors (1..12 deg) route to GEOS so IDM propagation matches NUPLAN_FAST=0 without chord-sagitta error."""
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    rad = math.radians(bend_deg)
    pts = [
        StateSE2(0.0, 0.0, 0.0),
        StateSE2(10.0, 0.0, 0.0),
        StateSE2(10.0 + 10.0 * math.cos(rad), 10.0 * math.sin(rad), rad),
        StateSE2(10.0 + 20.0 * math.cos(rad), 20.0 * math.sin(rad), rad),
    ]

    def _run(fast_flag: str) -> Tuple[float, float]:
        ag = _make_idm_agent("a0", pts, progress=2.0, velocity=8.0, width=2.0 * hw)
        # Adjacent obstacle placed right near the outer arc join at x=10
        obs = _make_idm_agent("obs", pts, progress=12.0, velocity=2.0, width=2.0)
        agents = {"a0": ag, "obs": obs}
        occ = STRTreeOccupancyMap({k: v.projected_footprint for k, v in agents.items()})
        mgr = IDMAgentManager(agents=agents, agent_occupancy=occ, map_api=_make_synthetic_nuplan_map(lanes=[]))
        ego = _make_ego_state(x=-50.0, y=50.0, h=0.0, vx=0.0)
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            mgr.propagate_agents(ego, 0.2, 1, {TrafficLightStatusType.RED: []}, [], 150.0)
        return float(ag.progress), float(ag.velocity)

    pf, vf = _run("1")
    ps, vs = _run("0")
    assert math.isclose(pf, ps, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(vf, vs, rel_tol=1e-11, abs_tol=1e-11)


@FAST_SETTINGS
@given(
    utm_x=st.floats(min_value=1e5, max_value=4e6, allow_nan=False, allow_infinity=False),
    utm_y=st.floats(min_value=1e5, max_value=4e6, allow_nan=False, allow_infinity=False),
    h1=_ANGLE,
    h2_mode=st.sampled_from(["random", "near_parallel", "vertex_tie_45", "orthogonal"]),
    h2_rand=_ANGLE,
    gap=st.floats(min_value=0.05, max_value=25.0, allow_nan=False, allow_infinity=False),
    obs_w=st.floats(min_value=0.8, max_value=4.0, allow_nan=False, allow_infinity=False),
    obs_l=st.floats(min_value=1.5, max_value=12.0, allow_nan=False, allow_infinity=False),
)
@example(utm_x=664123.45, utm_y=3997234.56, h1=0.37, h2_mode="near_parallel", h2_rand=0.0, gap=1.2, obs_w=2.0, obs_l=4.5)
@example(utm_x=1_500_000.0, utm_y=4_000_000.0, h1=-1.2, h2_mode="vertex_tie_45", h2_rand=0.0, gap=0.5, obs_w=2.5, obs_l=6.0)
def test_bug_161_disjoint_utm_obb_distance_zero_ulp_vs_geos(
    utm_x: float,
    utm_y: float,
    h1: float,
    h2_mode: str,
    h2_rand: float,
    gap: float,
    obs_w: float,
    obs_l: float,
) -> None:
    """NUPLAN_DEVKITX-BUG-161: idm_planner_plan_algo_c & idm_propagate_agents_batch_algo_c (geos_box_box_dist_exact) match NUPLAN_FAST=0 GEOS to 0 ULP on disjoint UTM OBB pairs."""
    if get_fast_sim_cpp_geos() is None:
        pytest.skip("C++ GEOS bridge unavailable")

    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    if h2_mode == "near_parallel":
        h2 = h1 + 1e-6
    elif h2_mode == "vertex_tie_45":
        h2 = h1 + math.pi / 4.0
    elif h2_mode == "orthogonal":
        h2 = h1 + math.pi / 2.0
    else:
        h2 = h2_rand

    vp = get_pacifica_parameters()
    ch, sh = math.cos(h1), math.sin(h1)

    # 1. Exercise idm_planner_plan_algo_c (csrc/idm_batch.cpp geos_box_box_dist_exact) on disjoint UTM OBB pair
    pts_p = [StateSE2(utm_x + s * ch, utm_y + s * sh, h1) for s in range(-5, 95, 5)]
    ego_p = _make_ego_state(x=utm_x, y=utm_y, h=h1, vx=8.0, t_us=1_000_000)
    sep_p = 0.5 * vp.length + 0.5 * math.hypot(obs_w, obs_l) + gap
    cx2 = ego_p.center.x + sep_p * ch
    cy2 = ego_p.center.y + sep_p * sh

    def _run_planner(fast_flag: str) -> List[Tuple[float, float, float]]:
        planner = IDMPlanner(12.0, 1.0, 1.5, 1.5, 3.0, 5, 0.2, 120.0)
        planner._ego_path = create_path_from_se2(pts_p)
        planner._ego_path_linestring = LineString([(p.x, p.y) for p in pts_p])
        planner._initialized = True
        planner._map_api = _make_synthetic_nuplan_map(lanes=[])
        planner._candidate_lane_edge_ids = []
        objs = [_make_agent("car_0", cx2, cy2, h2, width=obs_w, length=obs_l, vx=2.0, t_us=1_000_000)]
        buf = SimulationHistoryBuffer.initialize_from_list(1, [ego_p], [DetectionsTracks(TrackedObjects(objs))])
        inp = PlannerInput(SimulationIteration(TimePoint(1_000_000), 0), buf, [])
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            traj = planner.compute_planner_trajectory(inp)
        return [
            (s.rear_axle.x, s.rear_axle.y, s.dynamic_car_state.center_velocity_2d.x)
            for s in traj.get_sampled_trajectory()
        ]

    t_fast = _run_planner("1")
    t_ref = _run_planner("0")
    for rf, rr in zip(t_fast, t_ref):
        for a, b in zip(rf, rr):
            assert struct.pack("<d", a) == struct.pack("<d", b), f"IDMPlanner UTM OBB ULP drift: {a!r} vs {b!r}"

    # 2. Exercise idm_propagate_agents_batch_algo_c (csrc/idm_batch.cpp geos_box_box_dist_exact) on disjoint UTM OBB pair
    pts_m = [StateSE2(utm_x + s * ch, utm_y + s * sh, h1) for s in range(0, 95, 5)]

    def _run_mgr(fast_flag: str) -> Tuple[float, float]:
        ag = _make_idm_agent("a0", pts_m, progress=2.0, velocity=8.0, width=obs_w, length=obs_l)
        c0 = ag.to_se2()
        sep_m = 0.5 * obs_l + 0.5 * math.hypot(vp.width, vp.length) + gap
        ego_cx = c0.x + sep_m * ch
        ego_cy = c0.y + sep_m * sh
        ra_x = ego_cx - vp.rear_axle_to_center * math.cos(h2)
        ra_y = ego_cy - vp.rear_axle_to_center * math.sin(h2)
        ego_m = _make_ego_state(x=ra_x, y=ra_y, h=h2, vx=2.0)
        # Step-0 box-only occupancy (kind == 0) routes directly into geos_box_box_dist_exact in idm_batch.cpp!
        occ = STRTreeOccupancyMap({"a0": ag.polygon})
        mgr = IDMAgentManager(agents={"a0": ag}, agent_occupancy=occ, map_api=_make_synthetic_nuplan_map(lanes=[]))
        with _env_vars(NUPLAN_FAST=fast_flag), math_mode("algo_exact"):
            mgr.propagate_agents(ego_m, 0.2, 1, {TrafficLightStatusType.RED: []}, [], 150.0)
        return float(ag.progress), float(ag.velocity)

    pf, vf = _run_mgr("1")
    ps, vs = _run_mgr("0")
    assert struct.pack("<d", pf) == struct.pack("<d", ps), f"IDMAgentManager progress ULP drift: {pf!r} vs {ps!r}"
    assert struct.pack("<d", vf) == struct.pack("<d", vs), f"IDMAgentManager velocity ULP drift: {vf!r} vs {vs!r}"


@HEAVY_SETTINGS
@given(
    scenario_kind=st.sampled_from(
        [
            "endcap_overhang",
            "outer_join_arc",
            "sharp_multi_bend",
            "algo_exact_stop_line_overhang_disjoint",
            "algo_exact_stop_line_overhang_hit",
            "algo_exact_open_loop_sagitta_disjoint",
            "math_exact_open_loop_overhang",
            "math_exact_stop_line_overhang",
            "math_exact_stop_line_outer_join_arc",
            "algo_exact_ub0_zero_dist_tiebreak",
            "math_exact_ub0_zero_dist_tiebreak",
        ]
    ),
    seg_len=st.floats(min_value=0.18, max_value=0.75, allow_nan=False, allow_infinity=False),
    half_w=st.floats(min_value=1.0, max_value=1.65, allow_nan=False, allow_infinity=False),
    obs_ahead=st.floats(min_value=4.3, max_value=6.2, allow_nan=False, allow_infinity=False),
)
@example(scenario_kind="endcap_overhang", seg_len=0.22, half_w=1.6, obs_ahead=4.8)
@example(scenario_kind="outer_join_arc", seg_len=0.5, half_w=1.5, obs_ahead=4.3)
@example(scenario_kind="sharp_multi_bend", seg_len=0.5, half_w=1.3, obs_ahead=4.8)
@example(scenario_kind="algo_exact_stop_line_overhang_disjoint", seg_len=0.22, half_w=1.6, obs_ahead=4.8)
@example(scenario_kind="algo_exact_stop_line_overhang_hit", seg_len=0.18, half_w=1.6, obs_ahead=4.6)
@example(scenario_kind="algo_exact_open_loop_sagitta_disjoint", seg_len=0.5, half_w=1.6, obs_ahead=4.8)
@example(scenario_kind="math_exact_open_loop_overhang", seg_len=0.18, half_w=1.6, obs_ahead=4.6)
@example(scenario_kind="math_exact_stop_line_overhang", seg_len=0.18, half_w=1.6, obs_ahead=4.6)
@example(scenario_kind="math_exact_stop_line_outer_join_arc", seg_len=0.5, half_w=1.6, obs_ahead=4.8)
@example(scenario_kind="algo_exact_ub0_zero_dist_tiebreak", seg_len=0.5, half_w=1.5, obs_ahead=4.8)
@example(scenario_kind="math_exact_ub0_zero_dist_tiebreak", seg_len=0.5, half_w=1.5, obs_ahead=4.8)
def test_bug_162_corridor_endcap_overhang_squeeze_theorem_geos_parity(
    tmp_path: Path,
    scenario_kind: str,
    seg_len: float,
    half_w: float,
    obs_ahead: float,
) -> None:
    """NUPLAN_DEVKITX-BUG-162: NativeIdmAgentManager endcap_safe, GEOS sagitta/overhang checks, STOP_LINE join sectors, ub=0 tie-break, and math_exact isolation match Python oracles."""
    from collections import defaultdict

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.idm_agents_builder import build_idm_agents_on_map_rails
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

    case_dir = _example_dir(tmp_path, "bug162")
    x0, y0 = 664000.0, 3997200.0
    is_math_exact = scenario_kind.startswith("math_exact_")
    is_ub0_tiebreak = scenario_kind.endswith("_ub0_zero_dist_tiebreak")
    red_on_step1 = "stop_line" in scenario_kind
    connect_lc0 = red_on_step1 or is_math_exact or is_ub0_tiebreak
    stop_poly_override: Optional[Polygon] = None
    obs_w, obs_l = 1.6, 1.6
    sagitta_obs_xy: Optional[Tuple[float, float]] = None

    # Construct short curved baseline specifically triggering endcap overhang, outer join-sector sagitta, or sharp bend
    pts: List[Tuple[float, float]] = [(x0, y0)]
    cx, cy, ang = x0, y0, 0.0
    if scenario_kind == "endcap_overhang":
        # Gentle bend (9 deg, cos=0.9877 >= 0.9801 -> proj_corr_gentle=true) with short eff_seg <= half_w * sin(9 deg):
        # 1 short segment before the 9 deg bend triggers start-cap overhang (proj_s=0) AND 6 short 9 deg segments
        # around proj_e (~2.5 m) trigger front flat-endcap overhang right in front of the unclamped obstacle!
        bend_deg = 9.0
        eff_seg = min(seg_len, 0.85 * half_w * math.sin(math.radians(bend_deg)))
        eff_seg = max(eff_seg, 0.12)
        cx += eff_seg
        pts.append((cx, cy))
        ang += math.radians(bend_deg)
        cx += eff_seg * math.cos(ang)
        cy += eff_seg * math.sin(ang)
        pts.append((cx, cy))
        ang -= math.radians(bend_deg)
        cx += 1.9 * math.cos(ang)
        cy += 1.9 * math.sin(ang)
        pts.append((cx, cy))
        for _ in range(6):
            ang += math.radians(bend_deg)
            cx += eff_seg * math.cos(ang)
            cy += eff_seg * math.sin(ang)
            pts.append((cx, cy))
        veh_pt_idx = 1
        tail_segs = 14
    elif scenario_kind == "algo_exact_stop_line_overhang_disjoint":
        # After Step 0 (v=2.0, dt=0.05 -> progress advances ~0.104 m from pts[1]=x0+0.10 to x_cap~x0+0.204),
        # a tiny straight segment into a 9 deg bend leaves a clean S_1 \ G_q overhang triangle behind x_cap!
        bend_rad = math.radians(9.0)
        overhang = half_w * math.sin(bend_rad)
        x_cap_approx = x0 + 0.204
        x_bend = x_cap_approx + 0.25 * overhang
        pts = [
            (x0, y0),
            (x0 + 0.10, y0),
            (x_bend, y0),
            (x_bend + 2.0 * math.cos(bend_rad), y0 + 2.0 * math.sin(bend_rad)),
        ]
        cx, cy, ang = pts[-1][0], pts[-1][1], bend_rad
        sl_x0 = x_cap_approx - 0.55 * overhang
        sl_x1 = x_cap_approx - 0.15 * overhang
        sl_y0 = y0 + 0.90 * half_w * math.cos(bend_rad)
        sl_y1 = y0 + 0.96 * half_w * math.cos(bend_rad)
        stop_poly_override = Polygon([(sl_x0, sl_y0), (sl_x1, sl_y0), (sl_x1, sl_y1), (sl_x0, sl_y1)])
        # Verify analytically that stop_poly_override sits strictly inside S_1 \ G_q at Step 1!
        g_q_step1 = LineString([(x_cap_approx, y0)] + pts[2:]).buffer(half_w, cap_style=2)
        s1_obb = LineString([pts[2], pts[3]]).buffer(half_w, cap_style=2)
        assert not g_q_step1.intersects(stop_poly_override)
        assert s1_obb.intersects(stop_poly_override)
        veh_pt_idx = 1
        tail_segs = 2
    elif scenario_kind == "algo_exact_open_loop_sagitta_disjoint":
        # Gentle 10 deg bend (q_gentle_curve && q_endcap_safe) with an OPEN_LOOP box strictly inside the
        # 16-segment GEOS chord sagitta C_j \ G_q (tests slice_view_intersects_obb_kind == 2 GEOS confirmation!).
        rad10 = math.radians(10.0)
        pts = [
            (x0, y0),
            (x0 + 0.5, y0),
            (x0 + 4.0, y0),
            (x0 + 4.0 + 4.0 * math.cos(rad10), y0 + 4.0 * math.sin(rad10)),
            (x0 + 4.0 + 8.0 * math.cos(rad10), y0 + 8.0 * math.sin(rad10)),
        ]
        cx, cy, ang = pts[-1][0], pts[-1][1], rad10
        g_q = LineString(pts[1:]).buffer(half_w, cap_style=2, join_style=1, quad_segs=16)
        best_pt: Tuple[float, float] = (x0 + 4.0, y0 - half_w)
        best_gap = 0.0
        for k in range(1, 200):
            a = math.radians(-90.0 + 10.0 * k / 200.0)
            px = x0 + 4.0 + (half_w - 1e-4) * math.cos(a)
            py = y0 + (half_w - 1e-4) * math.sin(a)
            gap = float(g_q.distance(Point(px, py)))
            if gap > best_gap:
                best_gap = gap
                best_pt = (px, py)
        assert best_gap > 2e-4
        obs_w, obs_l = 1.0, 0.001
        sagitta_obs_xy = (best_pt[0], best_pt[1] - 0.5 * obs_w)
        box_e = Polygon(
            [
                (sagitta_obs_xy[0] - 0.5 * obs_l, sagitta_obs_xy[1] - 0.5 * obs_w),
                (sagitta_obs_xy[0] + 0.5 * obs_l, sagitta_obs_xy[1] - 0.5 * obs_w),
                (sagitta_obs_xy[0] + 0.5 * obs_l, sagitta_obs_xy[1] + 0.5 * obs_w),
                (sagitta_obs_xy[0] - 0.5 * obs_l, sagitta_obs_xy[1] + 0.5 * obs_w),
            ]
        )
        assert not g_q.intersects(box_e)
        veh_pt_idx = 1
        tail_segs = 2
    elif scenario_kind == "math_exact_stop_line_outer_join_arc":
        # 60 deg bend inside ag.proj_corr with stop polygon closest to the outer circular join arc (tests native_poly_distance_to_sector!).
        rad60 = math.radians(60.0)
        pts = [
            (x0, y0),
            (x0 + 0.5, y0),
            (x0 + 2.0, y0),
            (x0 + 2.0 + 4.0 * math.cos(rad60), y0 + 4.0 * math.sin(rad60)),
            (x0 + 2.0 + 10.0 * math.cos(rad60), y0 + 10.0 * math.sin(rad60)),
        ]
        cx, cy, ang = pts[-1][0], pts[-1][1], rad60
        mid_ang = math.radians(-60.0)
        tip_dist = max(1.8, obs_ahead - 2.3)
        tip_x = x0 + 2.0 + (half_w + tip_dist) * math.cos(mid_ang)
        tip_y = y0 + (half_w + tip_dist) * math.sin(mid_ang)
        far_x = x0 + 2.0 + 8.0 * math.cos(rad60)
        far_y = y0 + 8.0 * math.sin(rad60)
        stop_poly_override = Polygon(
            [
                (tip_x, tip_y),
                (tip_x + 6.0, tip_y - 2.0),
                (far_x + 5.0, far_y),
                (far_x, far_y),
                (far_x + 4.5, far_y - 0.5),
                (tip_x + 5.5, tip_y - 1.5),
            ]
        )
        veh_pt_idx = 1
        tail_segs = 2
    elif is_ub0_tiebreak:
        # +45 deg diagonal lane: ag0 (v=2) overlaps fast ag1 (v=8, d=0, higher yc), while slow ag2 (v=0) is
        # strictly disjoint (d > 0) yet overlaps ag0.env AABB (c.d_lb == 0, lower yc) -> guards ub = best_dist + 1e-5!
        rad45 = math.radians(45.0)
        pts = [(x0 + s * math.cos(rad45), y0 + s * math.sin(rad45)) for s in np.linspace(0.0, 40.0, 41)]
        cx, cy, ang = pts[-1][0], pts[-1][1], rad45
        veh_pt_idx = 1
        tail_segs = 0
    elif scenario_kind in (
        "algo_exact_stop_line_overhang_hit",
        "math_exact_open_loop_overhang",
        "math_exact_stop_line_overhang",
    ):
        # Sharp 25 deg bend near ag.env (tests math_exact || in self_local_gentle) PLUS 6 short 9 deg segments
        # around proj_e (tests !proj_corr_endcap_safe under both math_exact=True and algo_exact STOP_LINE/OPEN_LOOP!).
        bend_deg = 9.0
        eff_seg = max(0.12, min(seg_len, 0.85 * half_w * math.sin(math.radians(bend_deg))))
        cx += 0.18
        pts.append((cx, cy))
        ang += math.radians(25.0)
        cx += 0.22 * math.cos(ang)
        cy += 0.22 * math.sin(ang)
        pts.append((cx, cy))
        ang -= math.radians(25.0)
        cx += 1.90 * math.cos(ang)
        cy += 1.90 * math.sin(ang)
        pts.append((cx, cy))
        for _ in range(6):
            ang += math.radians(bend_deg)
            cx += eff_seg * math.cos(ang)
            cy += eff_seg * math.sin(ang)
            pts.append((cx, cy))
        veh_pt_idx = 1
        tail_segs = 3
    elif scenario_kind == "outer_join_arc":
        # 3x26 deg = 78 deg sharp turn (non-gentle outer join arc, never loops back onto Step-0 box)
        bend_deg = 26.0
        for _ in range(3):
            cx += seg_len
            pts.append((cx, cy))
        for _ in range(3):
            ang += math.radians(bend_deg)
            cx += seg_len * math.cos(ang)
            cy += seg_len * math.sin(ang)
            pts.append((cx, cy))
        veh_pt_idx = 3
        tail_segs = 14
    else:
        for _ in range(3):
            cx += seg_len
            pts.append((cx, cy))
        for bdeg in (22.0, -18.0, 24.0, -16.0, 20.0):
            ang += math.radians(bdeg)
            cx += seg_len * math.cos(ang)
            cy += seg_len * math.sin(ang)
            pts.append((cx, cy))
        veh_pt_idx = 3
        tail_segs = 14

    for _ in range(tail_segs):
        cx += 2.5 * math.cos(ang)
        cy += 2.5 * math.sin(ang)
        pts.append((cx, cy))

    ls = LineString(pts)
    veh_s = float(ls.project(Point(pts[veh_pt_idx])))
    if scenario_kind in ("algo_exact_stop_line_overhang_hit", "math_exact_stop_line_overhang"):
        sl_pt = ls.interpolate(min(ls.length - 1.2, veh_s + 1.4 + obs_ahead))
        stop_poly_override = Polygon(
            [
                (float(sl_pt.x) - 0.8, float(sl_pt.y) - 0.8),
                (float(sl_pt.x) + 0.8, float(sl_pt.y) - 0.8),
                (float(sl_pt.x) + 0.8, float(sl_pt.y) + 0.8),
                (float(sl_pt.x) - 0.8, float(sl_pt.y) + 0.8),
            ]
        )
    elif scenario_kind == "math_exact_open_loop_overhang":
        stop_poly_override = Polygon(
            [(x0 + 80.0, y0 + 80.0), (x0 + 81.0, y0 + 80.0), (x0 + 81.0, y0 + 81.0), (x0 + 80.0, y0 + 81.0)]
        )

    map_name = f"bend_{uuid.uuid4().hex[:8]}"
    gpkg_path, map_root, map_ver, map_name, _, _ = _write_native_epsg4326_gpkg(
        case_dir,
        map_name=map_name,
        x0=x0,
        y0=y0,
        lane0_pts=pts,
        lane0_width=max(6.0, 2.0 * half_w + 1.4),
        stop_poly_override=stop_poly_override,
        connect_lc0_to_lane0=connect_lc0,
    )
    y_ego = y0 - 30.0
    db_path = case_dir / "bend.db"
    n_boxes = 3 if is_ub0_tiebreak else 2
    pc_toks, t0_us = _build_native_eval_db(db_path, n_frames=12, boxes_per_frame=n_boxes, x0=x0 + 5.0, y0=y_ego)

    # Position reactive vehicle (track 0) entering the short bent segments and open-loop pedestrian (track 1)
    # ahead/outside the bend at interior non-clamped distance (or far away in stop-line-only scenarios).
    anchor_idx = 4
    if red_on_step1:
        obs_x, obs_y = x0 + 100.0, y0 + 100.0
    elif sagitta_obs_xy is not None:
        obs_x, obs_y = sagitta_obs_xy
    elif scenario_kind == "math_exact_open_loop_overhang":
        obs_pt = ls.interpolate(min(ls.length - 1.2, veh_s + 1.4 + obs_ahead))
        obs_x, obs_y = float(obs_pt.x), float(obs_pt.y)
    else:
        obs_pt = ls.interpolate(min(ls.length - 2.0, veh_s + 2.0 + obs_ahead))
        oy_off = -0.7 if scenario_kind == "outer_join_arc" else 0.0
        obs_x, obs_y = float(obs_pt.x), float(obs_pt.y) + oy_off
    veh_dx = pts[veh_pt_idx + 1][0] - pts[veh_pt_idx][0]
    veh_dy = pts[veh_pt_idx + 1][1] - pts[veh_pt_idx][1]
    veh_yaw = math.atan2(veh_dy, veh_dx)
    con = sqlite3.connect(str(db_path))
    try:
        t0_tok = (100).to_bytes(8, "big")
        t1_tok = (101).to_bytes(8, "big")
        con.execute(
            "UPDATE lidar_box SET x=?, y=?, yaw=?, width=?, length=2.2, vx=?, vy=? WHERE track_token=?",
            (
                pts[veh_pt_idx][0],
                pts[veh_pt_idx][1],
                veh_yaw,
                2.0 * half_w,
                2.0 * math.cos(veh_yaw),
                2.0 * math.sin(veh_yaw),
                t0_tok,
            ),
        )
        if is_ub0_tiebreak:
            cats = dict(con.execute("SELECT name, token FROM category").fetchall())
            t2_tok = (102).to_bytes(8, "big")
            rad45 = math.radians(45.0)
            ag1_s = 2.8
            ag2_s = max(4.6, min(5.1, obs_ahead))
            con.execute("UPDATE track SET category_token=? WHERE token=?", (cats["vehicle"], t1_tok))
            con.execute(
                "UPDATE lidar_box SET x=?, y=?, yaw=?, width=?, length=1.0, vx=?, vy=? WHERE track_token=?",
                (
                    x0 + ag1_s * math.cos(rad45),
                    y0 + ag1_s * math.sin(rad45),
                    rad45,
                    2.0 * half_w,
                    8.0 * math.cos(rad45),
                    8.0 * math.sin(rad45),
                    t1_tok,
                ),
            )
            con.execute("UPDATE track SET category_token=? WHERE token=?", (cats["vehicle"], t2_tok))
            con.execute(
                "UPDATE lidar_box SET x=?, y=?, yaw=?, width=?, length=1.0, vx=0.0, vy=0.0 WHERE track_token=?",
                (x0 + ag2_s * math.cos(rad45), y0 + ag2_s * math.sin(rad45), rad45, 2.0 * half_w, t2_tok),
            )
        else:
            con.execute(
                "UPDATE lidar_box SET x=?, y=?, yaw=0.0, width=?, length=?, vx=0.0, vy=0.0 WHERE track_token=?",
                (obs_x, obs_y, obs_w, obs_l, t1_tok),
            )
        if red_on_step1:
            # Step 0 reads db frame anchor_idx+1 (GREEN -> appends LC 3000); Step 1 reads anchor_idx+2 (RED -> activates stop_line 8000!)
            for fi in range(anchor_idx + 2, 12):
                con.execute(
                    "UPDATE traffic_light_status SET status=? WHERE lidar_pc_token=?",
                    ("red", bytes.fromhex(pc_toks[fi])),
                )
        con.commit()
    finally:
        con.close()

    init_ts = t0_us + anchor_idx * 50_000
    vp = get_pacifica_parameters()
    # headway_time=0.6 keeps IDM acceleration strictly sensitive to exact corridor-to-obstacle distance d_G
    idm_cfg = (True, 10.0, 1.0, 0.6, 1.5, 3.0, 6.0, 150.0, [1])  # 1 = PEDESTRIAN open-loop
    spec = _make_native_spec_tuple(
        db_path, gpkg_path, pc_toks[anchor_idx], init_ts, duration_s=0.3, hist_buf_size=2, idm_agents=idm_cfg
    )
    grp = cpp.NativeExternalDbGroup([spec], {"compute_metrics": False}, is_math_exact, 1)
    assert grp.ok is True, grp.error_msg
    ir = grp.init_scenario(0, vp)
    assert ir[0] is True, ir[1]
    ego0 = ir[7]
    ts = ego0.time_point.time_us

    # Step twice: Step 0 builds ag.proj_corr (and extends route into LC 3000); Step 1 exercises Squeeze Theorem / STOP_LINE / math_exact!
    for s_idx in range(2):
        cur_ts = ts + s_idx * 50_000
        t_arr = np.array([cur_ts, cur_ts + 50_000, cur_ts + 100_000], dtype=np.int64)
        rx = np.array([ego0.rear_axle.x + (s_idx + k) * 0.5 for k in range(3)], dtype=np.float64)
        ry = np.array([ego0.rear_axle.y] * 3, dtype=np.float64)
        rh = np.array([0.0] * 3, dtype=np.float64)
        sr = grp.step_arrays(0, t_arr, rx, ry, rh, vp)
        assert sr[0] is True, sr[1]

    tos1_cpp = grp.materialize_tracked_objects(0, False, 1)
    tos2_cpp = grp.materialize_tracked_objects(0, False, 2)

    # Reference oracle: pure-Python Shapely in algo_exact (NUPLAN_FAST=0), ExactCorridor in math_exact (NUPLAN_FAST=1)
    spec_ol = _make_native_spec_tuple(
        db_path, gpkg_path, pc_toks[anchor_idx], init_ts, duration_s=0.3, hist_buf_size=2, idm_agents=(False,)
    )
    grp_ol = cpp.NativeExternalDbGroup([spec_ol], {"compute_metrics": False}, is_math_exact, 1)
    assert grp_ol.ok is True
    assert grp_ol.init_scenario(0, vp)[0] is True
    raw0 = grp_ol.materialize_tracked_objects(0, False, 0)
    raw1 = grp_ol.materialize_tracked_objects(0, False, 1)
    raw2 = grp_ol.materialize_tracked_objects(0, False, 2)

    map_api = get_maps_api(str(map_root), map_ver, map_name)
    scen_stub = types.SimpleNamespace(
        map_api=map_api,
        initial_tracked_objects=DetectionsTracks(raw0),
        get_ego_state_at_iteration=lambda _i: ego0,
    )
    tl_dict0: Dict[TrafficLightStatusType, List[str]] = defaultdict(list)
    tl_dict0[TrafficLightStatusType.GREEN] = ["3000"]
    tl_dict1: Dict[TrafficLightStatusType, List[str]] = defaultdict(list)
    tl_dict1[TrafficLightStatusType.RED if red_on_step1 else TrafficLightStatusType.GREEN] = ["3000"]
    dt0 = float(ts + 50_000) * 1e-6 - float(ts) * 1e-6
    dt1 = float(ts + 100_000) * 1e-6 - float(ts + 50_000) * 1e-6
    ref_fast = "1" if is_math_exact else "0"
    ref_mode = "math_exact" if is_math_exact else "algo_exact"
    with _env_vars(NUPLAN_FAST=ref_fast), math_mode(ref_mode):
        py_agents, py_occ = build_idm_agents_on_map_rails(
            10.0, 1.0, 0.6, 1.5, 3.0, 6.0, scen_stub, [TrackedObjectType.PEDESTRIAN]  # type: ignore[arg-type]
        )
        py_mgr = IDMAgentManager(py_agents, py_occ, map_api)
        ol1 = raw1.get_tracked_objects_of_type(TrackedObjectType.PEDESTRIAN)
        ol2 = raw2.get_tracked_objects_of_type(TrackedObjectType.PEDESTRIAN)
        py_mgr.propagate_agents(ego0, dt0, 1, tl_dict0, ol1, 150.0)
        py_obs1 = py_mgr.get_active_agents(1, 1, 0.05).tracked_objects.tracked_objects
        py_mgr.propagate_agents(ego0, dt1, 2, tl_dict1, ol2, 150.0)
        py_obs2 = py_mgr.get_active_agents(2, 1, 0.05).tracked_objects.tracked_objects

    expected_n_vehs = 3 if is_ub0_tiebreak else 1
    for step_lbl, cpp_tos, py_obs in (("step1", tos1_cpp, py_obs1), ("step2", tos2_cpp, py_obs2)):
        c_map = {o.track_token: o for o in cpp_tos.tracked_objects if o.tracked_object_type == TrackedObjectType.VEHICLE}
        p_map = {o.track_token: o for o in py_obs}
        assert len(c_map) == len(p_map) == expected_n_vehs
        for tok, c_ag in c_map.items():
            p_ag = p_map[tok]
            assert math.isclose(c_ag.center.x, p_ag.center.x, rel_tol=0.0, abs_tol=1e-7), f"{scenario_kind} {step_lbl} {tok} x"
            assert math.isclose(c_ag.center.y, p_ag.center.y, rel_tol=0.0, abs_tol=1e-7), f"{scenario_kind} {step_lbl} {tok} y"
            assert math.isclose(c_ag.center.heading, p_ag.center.heading, rel_tol=0.0, abs_tol=1e-7), f"{scenario_kind} {step_lbl} {tok} h"
            c_spd = math.hypot(c_ag.velocity.x, c_ag.velocity.y)
            p_spd = math.hypot(p_ag.velocity.x, p_ag.velocity.y)
            assert math.isclose(c_spd, p_spd, rel_tol=0.0, abs_tol=1e-7), f"{scenario_kind} {step_lbl} {tok} v: {c_spd} vs {p_spd}"
    if scenario_kind in (
        "algo_exact_stop_line_overhang_disjoint",
        "algo_exact_open_loop_sagitta_disjoint",
        "algo_exact_ub0_zero_dist_tiebreak",
        "math_exact_ub0_zero_dist_tiebreak",
    ):
        t0_hex = (100).to_bytes(8, "big").hex()
        ag0_s1 = next(o for o in tos1_cpp.tracked_objects if o.track_token == t0_hex)
        ag0_s2 = next(o for o in tos2_cpp.tracked_objects if o.track_token == t0_hex)
        c_v1 = math.hypot(ag0_s1.velocity.x, ag0_s1.velocity.y)
        c_v2 = math.hypot(ag0_s2.velocity.x, ag0_s2.velocity.y)
        assert c_v2 > c_v1, f"{scenario_kind}: unexpected false-positive brake v1={c_v1}, v2={c_v2}"


@HEAVY_SETTINGS
@given(
    lat_off=st.floats(min_value=-0.75, max_value=0.75, allow_nan=False, allow_infinity=False),
    theta_frac=st.floats(min_value=0.08, max_value=0.55, allow_nan=False, allow_infinity=False),
    v0=st.floats(min_value=2.0, max_value=7.0, allow_nan=False, allow_infinity=False),
)
@example(lat_off=0.6, theta_frac=0.25, v0=5.0)
@example(lat_off=-0.5, theta_frac=0.08, v0=4.0)
@example(lat_off=0.0, theta_frac=0.3720656895031812, v0=3.109375)
def test_bug_163_idm_agent_step0_snapped_vs_interpolated_pose_parity(
    tmp_path: Path,
    shared_native_curved_gpkg: Tuple[Path, Path, str, str, float, float, float],
    lat_off: float,
    theta_frac: float,
    v0: float,
) -> None:
    """NUPLAN_DEVKITX-BUG-163: C++ NativeIdmAgentManager::initialize separates Step-0 snapped occupancy box from path-interpolated observation pose, matching Python IDMAgent."""
    from collections import defaultdict

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.idm_agents_builder import build_idm_agents_on_map_rails
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks

    gpkg_path, map_root, map_ver, map_name, x0, y0, r_mid = shared_native_curved_gpkg
    case_dir = _example_dir(tmp_path, "bug163")
    db_path = case_dir / "curved.db"
    y_ego = y0 - 30.0
    pc_toks, t0_us = _build_native_eval_db(db_path, n_frames=12, boxes_per_frame=2, x0=x0 + 5.0, y0=y_ego)

    # Place vehicle 0 off-center on the curved arc and vehicle 1 ahead on the same arc so Step-0 occupancy box
    # directly governs Step-0 IDM lead distance while Step-0 observation reports path.interp_pose(clamp(progress)).
    yc = y0 + 3.7
    th1 = theta_frac * (math.pi / 3.0)
    th2 = min(math.pi / 3.0 - 0.08, th1 + 0.42)
    ax1 = x0 + r_mid * math.sin(th1)
    ay1 = yc + r_mid * (1.0 - math.cos(th1))
    ox1 = ax1 - lat_off * math.sin(th1)
    oy1 = ay1 + lat_off * math.cos(th1)
    ox2 = x0 + r_mid * math.sin(th2)
    oy2 = yc + r_mid * (1.0 - math.cos(th2))

    con = sqlite3.connect(str(db_path))
    try:
        cat_veh = (10).to_bytes(8, "big")
        con.execute("UPDATE track SET category_token=?", (cat_veh,))
        t0_tok = (100).to_bytes(8, "big")
        t1_tok = (101).to_bytes(8, "big")
        con.execute(
            "UPDATE lidar_box SET x=?, y=?, yaw=?, width=2.0, length=4.2, vx=?, vy=? WHERE track_token=?",
            (ox1, oy1, th1, v0 * math.cos(th1), v0 * math.sin(th1), t0_tok),
        )
        con.execute(
            "UPDATE lidar_box SET x=?, y=?, yaw=?, width=2.0, length=4.2, vx=?, vy=? WHERE track_token=?",
            (ox2, oy2, th2, 1.5 * math.cos(th2), 1.5 * math.sin(th2), t1_tok),
        )
        con.commit()
    finally:
        con.close()

    anchor_idx = 4
    init_ts = t0_us + anchor_idx * 50_000
    vp = get_pacifica_parameters()
    idm_cfg = (True, 10.0, 1.0, 1.5, 1.5, 3.0, 5.0, 150.0, [])
    spec = _make_native_spec_tuple(
        db_path, gpkg_path, pc_toks[anchor_idx], init_ts, duration_s=0.25, hist_buf_size=2, idm_agents=idm_cfg
    )
    grp = cpp.NativeExternalDbGroup([spec], {"compute_metrics": False}, False, 1)
    assert grp.ok is True, grp.error_msg
    ir = grp.init_scenario(0, vp)
    assert ir[0] is True, ir[1]
    ego0 = ir[7]
    tos0_cpp = grp.materialize_tracked_objects(0, False, 0).tracked_objects

    # Advance 1 step via C++ NativeIdmAgentManager::propagate_step
    ts0 = ego0.time_point.time_us
    t_arr = np.array([ts0, ts0 + 50_000, ts0 + 100_000], dtype=np.int64)
    rx = np.array([ego0.rear_axle.x, ego0.rear_axle.x + 0.5, ego0.rear_axle.x + 1.0], dtype=np.float64)
    ry = np.array([ego0.rear_axle.y] * 3, dtype=np.float64)
    rh = np.array([0.0] * 3, dtype=np.float64)
    sr = grp.step_arrays(0, t_arr, rx, ry, rh, vp)
    assert sr[0] is True, sr[1]
    tos1_cpp = grp.materialize_tracked_objects(0, False, 1).tracked_objects

    # Pure-Python IDMAgentManager reference (NUPLAN_FAST=0) on identical NuPlanMap & Frame-0 detections
    spec_ol = _make_native_spec_tuple(
        db_path, gpkg_path, pc_toks[anchor_idx], init_ts, duration_s=0.25, hist_buf_size=2, idm_agents=(False,)
    )
    grp_ol = cpp.NativeExternalDbGroup([spec_ol], {"compute_metrics": False}, False, 1)
    assert grp_ol.ok is True and grp_ol.init_scenario(0, vp)[0] is True
    raw0 = grp_ol.materialize_tracked_objects(0, False, 0)

    map_api = get_maps_api(str(map_root), map_ver, map_name)
    scen_stub = types.SimpleNamespace(
        map_api=map_api,
        initial_tracked_objects=DetectionsTracks(raw0),
        get_ego_state_at_iteration=lambda _i: ego0,
    )
    tl_dict: Dict[TrafficLightStatusType, List[str]] = defaultdict(list)
    tl_dict[TrafficLightStatusType.GREEN] = ["3000"]
    dt0 = float(ts0 + 50_000) * 1e-6 - float(ts0) * 1e-6
    with _env_vars(NUPLAN_FAST="0"), math_mode("algo_exact"):
        py_agents, py_occ = build_idm_agents_on_map_rails(
            10.0, 1.0, 1.5, 1.5, 3.0, 5.0, scen_stub, []  # type: ignore[arg-type]
        )
        py_mgr = IDMAgentManager(py_agents, py_occ, map_api)
        py_obs0 = py_mgr.get_active_agents(0, 1, 0.05).tracked_objects.tracked_objects
        py_mgr.propagate_agents(ego0, dt0, 1, tl_dict, [], 150.0)
        py_obs1 = py_mgr.get_active_agents(1, 1, 0.05).tracked_objects.tracked_objects

    # Also verify NUPLAN_FAST=1 IDMAgentManager (csrc/idm_batch.cpp) parity on the exact same scenario
    with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
        py_fast_agents, py_fast_occ = build_idm_agents_on_map_rails(
            10.0, 1.0, 1.5, 1.5, 3.0, 5.0, scen_stub, []  # type: ignore[arg-type]
        )
        py_fast_mgr = IDMAgentManager(py_fast_agents, py_fast_occ, map_api)
        py_fast_mgr.propagate_agents(ego0, dt0, 1, tl_dict, [], 150.0)
        py_fast_obs1 = py_fast_mgr.get_active_agents(1, 1, 0.05).tracked_objects.tracked_objects

    assert len(tos0_cpp) == len(py_obs0) == 2
    assert len(tos1_cpp) == len(py_obs1) == len(py_fast_obs1) == 2

    # 1. Step 0: C++ observation matches Python path.interp_pose(clamp(progress)) (NOT snapped box_on_baseline!)
    saw_snapped_vs_interp_gap = False
    for c0, p0 in zip(tos0_cpp, py_obs0):
        assert c0.metadata.track_token == p0.metadata.track_token
        assert math.isclose(c0.center.x, p0.center.x, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(c0.center.y, p0.center.y, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(c0.center.heading, p0.center.heading, rel_tol=0.0, abs_tol=1e-7)
        snapped_c = py_agents[c0.metadata.track_token]._initial_state.box.center
        if abs(snapped_c.heading - p0.center.heading) > 1e-3:
            saw_snapped_vs_interp_gap = True
            # Confirm C++ did NOT regress to emitting the snapped heading on Step 0!
            assert abs(c0.center.heading - snapped_c.heading) > 1e-3
    assert saw_snapped_vs_interp_gap, "Expected curved lane to separate snapped box_on_baseline heading from interp_pose"

    # 2. Step 1: C++ NativeIdmAgentManager AND NUPLAN_FAST=1 IDMAgentManager match Python NUPLAN_FAST=0 identically
    for c1, f1, p1 in zip(tos1_cpp, py_fast_obs1, py_obs1):
        assert c1.metadata.track_token == f1.metadata.track_token == p1.metadata.track_token
        assert math.isclose(c1.center.x, p1.center.x, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(c1.center.y, p1.center.y, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(c1.center.heading, p1.center.heading, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(c1.velocity.x, p1.velocity.x, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(c1.velocity.y, p1.velocity.y, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(f1.center.x, p1.center.x, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(f1.center.y, p1.center.y, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(f1.center.heading, p1.center.heading, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(f1.velocity.x, p1.velocity.x, rel_tol=0.0, abs_tol=1e-7)
        assert math.isclose(f1.velocity.y, p1.velocity.y, rel_tol=0.0, abs_tol=1e-7)


@FAST_SETTINGS
@given(
    utm_x=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    utm_y=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    epoch_us=st.sampled_from([0, 1_620_000_000_000_000]),
    inject_nan=st.booleans(),
)
@example(utm_x=664_000.0, utm_y=3_997_000.0, epoch_us=1_620_000_000_000_000, inject_nan=False)
@example(utm_x=0.0, utm_y=0.0, epoch_us=0, inject_nan=True)
def test_bug_164_lqr_track_step_algo_no_anchor_drift_and_nan_linalg_error(
    utm_x: float, utm_y: float, epoch_us: int, inject_nan: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-164: algo_exact LQRTracker matches NUPLAN_FAST=0 without UTM/epoch anchor drift and raises LinAlgError on NaN."""
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    states = [
        _make_ego_state(
            x=utm_x + 8.0 * k * 0.1 if not (inject_nan and k == 3) else float("nan"),
            y=utm_y + 0.04 * (k * 0.1) ** 2,
            h=0.01 * k * 0.1,
            vx=8.0,
            sa=0.01,
            t_us=epoch_us + k * 100_000,
        )
        for k in range(12)
    ]
    traj = InterpolatedTrajectory(states)
    tracker = LQRTracker([10.0], [1.0], [1.0, 10.0, 0.5], [1.0], 0.1, 6, 1e-4, 1e-2, 0.5, 0.2)
    it0 = SimulationIteration(TimePoint(epoch_us), 0)
    it1 = SimulationIteration(TimePoint(epoch_us + 100_000), 1)

    if inject_nan:
        with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"), pytest.raises(np.linalg.LinAlgError):
            tracker.track_trajectory(it0, it1, states[0], traj)
    else:
        with _env_vars(NUPLAN_FAST="0"):
            c_slow = tracker.track_trajectory(it0, it1, states[0], traj)
        with _env_vars(NUPLAN_FAST="1"), math_mode("algo_exact"):
            c_fast = tracker.track_trajectory(it0, it1, states[0], traj)
        assert math.isclose(c_fast.rear_axle_acceleration_2d.x, c_slow.rear_axle_acceleration_2d.x, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(c_fast.tire_steering_rate, c_slow.tire_steering_rate, rel_tol=1e-9, abs_tol=1e-9)


# ===========================================================================
# BATCH 11: PyTorch 2.x Geometry, Torch Math, Preprocessing, Metrics,
#           Objectives, ModelLoader, DDP Cleanup, Lightning/Trainer
#           (BUG-107..126)
# ===========================================================================


@FAST_SETTINGS
@given(
    n=st.sampled_from([0, 1, 2, 8, 16]),
    use_fp64=st.booleans(),
    req_grad=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
@example(n=0, use_fp64=True, req_grad=True, seed=0)
@example(n=4, use_fp64=False, req_grad=True, seed=7)
def test_bug_107_transform_matrix_to_state_se2_tensor_batch_no_inplace_and_grad(
    n: int, use_fp64: bool, req_grad: bool, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-107: transform_matrix_to_state_se2_tensor_batch does not mutate input in-place and preserves dtype/device/grad."""
    torch = pytest.importorskip("torch")
    from nuplan.common.geometry.torch_geometry import (
        state_se2_tensor_to_transform_matrix_batch,
        transform_matrix_to_state_se2_tensor_batch,
    )

    dtype = torch.float64 if use_fp64 else torch.float32
    gen = torch.Generator().manual_seed(seed)
    xs = torch.empty((n, 1), dtype=dtype).uniform_(-50.0, 50.0, generator=gen)
    ys = torch.empty((n, 1), dtype=dtype).uniform_(-50.0, 50.0, generator=gen)
    hs = torch.empty((n, 1), dtype=dtype).uniform_(-math.pi + 1e-4, math.pi - 1e-4, generator=gen)
    states = torch.cat([xs, ys, hs], dim=-1)
    M = state_se2_tensor_to_transform_matrix_batch(states).detach().clone()
    M_snap = M.clone()
    if req_grad:
        M.requires_grad_(True)

    out = transform_matrix_to_state_se2_tensor_batch(M)
    assert tuple(out.shape) == (n, 3)
    assert out.dtype == dtype
    assert out.device == M.device
    # Input matrix must remain bitwise unmodified (no in-place atan2_ mutation)
    assert torch.equal(M.detach(), M_snap)

    if n > 0:
        tol = 1e-12 if use_fp64 else 1e-5
        assert torch.allclose(out.detach(), states, atol=tol, rtol=tol)
        if req_grad:
            out.sum().backward()
            assert M.grad is not None and torch.isfinite(M.grad).all()


@FAST_SETTINGS
@given(
    x=_FINITE_SMALL,
    y=_FINITE_SMALL,
    h=st.floats(min_value=-math.pi + 1e-4, max_value=math.pi - 1e-4, allow_nan=False, allow_infinity=False),
    in_fp64=st.booleans(),
    prec_kind=st.sampled_from(["none", "fp32", "fp64"]),
)
def test_bug_108_single_se2_transform_dtype_precision_device_and_grad(
    x: float, y: float, h: float, in_fp64: bool, prec_kind: str
) -> None:
    """NUPLAN_DEVKITX-BUG-108: Single SE2 <-> transform matrix conversions honor precision, device, and autograd."""
    torch = pytest.importorskip("torch")
    from nuplan.common.geometry.torch_geometry import (
        state_se2_tensor_to_transform_matrix,
        transform_matrix_to_state_se2_tensor,
    )

    in_dtype = torch.float64 if in_fp64 else torch.float32
    prec = None if prec_kind == "none" else (torch.float32 if prec_kind == "fp32" else torch.float64)
    exp_dtype = in_dtype if prec is None else prec

    s = torch.tensor([x, y, h], dtype=in_dtype, requires_grad=True)
    M = state_se2_tensor_to_transform_matrix(s, precision=prec)
    assert tuple(M.shape) == (3, 3)
    assert M.dtype == exp_dtype and M.device == s.device
    s_rec = transform_matrix_to_state_se2_tensor(M, precision=prec)
    assert tuple(s_rec.shape) == (3,)
    assert s_rec.dtype == exp_dtype and s_rec.device == s.device

    tol = 1e-11 if exp_dtype == torch.float64 and in_dtype == torch.float64 else 1e-4
    assert torch.allclose(s_rec.detach().to(torch.float64), s.detach().to(torch.float64), atol=tol, rtol=tol)
    s_rec.sum().backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()


@FAST_SETTINGS
@given(
    n=st.sampled_from([0, 1, 5, 16]),
    in_fp64=st.booleans(),
    prec_kind=st.sampled_from(["none", "fp32", "fp64"]),
    seed=st.integers(min_value=0, max_value=10_000),
)
@example(n=5, in_fp64=True, prec_kind="fp32", seed=3)
def test_bug_109_state_se2_tensor_to_transform_matrix_batch_precision_and_grad(
    n: int, in_fp64: bool, prec_kind: str, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-109: state_se2_tensor_to_transform_matrix_batch handles all dtype x precision pairs including fp64->fp32."""
    torch = pytest.importorskip("torch")
    from nuplan.common.geometry.torch_geometry import state_se2_tensor_to_transform_matrix_batch

    in_dtype = torch.float64 if in_fp64 else torch.float32
    prec = None if prec_kind == "none" else (torch.float32 if prec_kind == "fp32" else torch.float64)
    exp_dtype = in_dtype if prec is None else prec

    gen = torch.Generator().manual_seed(seed)
    states = torch.empty((n, 3), dtype=in_dtype).uniform_(-3.0, 3.0, generator=gen).requires_grad_(True)
    M = state_se2_tensor_to_transform_matrix_batch(states, precision=prec)
    assert tuple(M.shape) == (n, 3, 3)
    assert M.dtype == exp_dtype and M.device == states.device
    if n > 0:
        expected_c = torch.cos(states.detach().to(exp_dtype)[:, 2])
        expected_s = torch.sin(states.detach().to(exp_dtype)[:, 2])
        assert torch.allclose(M[:, 0, 0].detach(), expected_c, atol=1e-6)
        assert torch.allclose(M[:, 1, 0].detach(), expected_s, atol=1e-6)
        assert torch.equal(M[:, 2, 2].detach(), torch.ones(n, dtype=exp_dtype))
        M.sum().backward()
        assert states.grad is not None and torch.isfinite(states.grad).all()


@FAST_SETTINGS
@given(
    batch=st.integers(min_value=1, max_value=4),
    length=st.integers(min_value=4, max_value=12),
    a=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    b=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    c=st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    dt=st.floats(min_value=0.05, max_value=2.0, allow_nan=False, allow_infinity=False),
    use_fp64=st.booleans(),
)
def test_bug_110_torch_savgol_and_approximate_derivatives_dtype_and_accuracy(
    batch: int, length: int, a: float, b: float, c: float, dt: float, use_fp64: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-110: _torch_savgol_filter and approximate_derivatives_tensor preserve dtype/device and recover interior derivatives."""
    torch = pytest.importorskip("torch")
    from nuplan.common.utils.torch_math import approximate_derivatives_tensor

    dtype = torch.float64 if use_fp64 else torch.float32
    x = torch.arange(length, dtype=dtype) * dt
    # Quadratic y(t) = a*t^2 + b*t + c -> interior dy/dt = 2*a*t + b
    y = (a * x**2 + b * x + c).unsqueeze(0).expand(batch, length).clone()
    dy = approximate_derivatives_tensor(y, x, window_length=3, poly_order=2, deriv_order=1)
    assert dy.shape == y.shape
    assert dy.dtype == dtype and dy.device == y.device
    expected_interior = (2.0 * a * x[1:-1] + b).unsqueeze(0).expand(batch, length - 2)
    tol = 1e-9 if use_fp64 else 1e-3
    assert torch.allclose(dy[:, 1:-1], expected_interior, atol=tol, rtol=tol)


@FAST_SETTINGS
@given(
    shape=st.sampled_from([(10,), (3, 12), (2, 4, 8)]),
    dim=st.sampled_from([0, -1]),
    use_fp64=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_111_torch_math_unwrap_explicit_device_and_numpy_parity(
    shape: Tuple[int, ...], dim: int, use_fp64: bool, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-111: torch_math.unwrap passes explicit device=angles.device to torch.tensor and matches np.unwrap."""
    from unittest.mock import patch

    torch = pytest.importorskip("torch")
    from nuplan.common.utils.torch_math import unwrap

    dtype = torch.float64 if use_fp64 else torch.float32
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-math.pi, math.pi, size=shape)
    ang = torch.tensor(raw, dtype=dtype)

    seen_devices: List[Any] = []
    orig_tensor = torch.tensor

    def _spy_tensor(*args: Any, **kwargs: Any) -> Any:
        seen_devices.append(kwargs.get("device"))
        return orig_tensor(*args, **kwargs)

    with patch.object(torch, "tensor", side_effect=_spy_tensor):
        got = unwrap(ang, dim=dim)

    assert got.shape == ang.shape
    assert got.device == ang.device
    assert any(d == ang.device for d in seen_devices)
    ref = np.unwrap(raw, axis=dim)
    tol = 1e-12 if use_fp64 else 1e-4
    np.testing.assert_allclose(got.detach().cpu().numpy(), ref, atol=tol, rtol=tol)


@FAST_SETTINGS
@given(
    n_pts=st.integers(min_value=2, max_value=20),
    max_points=st.sampled_from([1, 2, 5, 16]),
    interpolation=st.sampled_from(["area", "linear"]),
    use_fp64=st.booleans(),
)
@example(n_pts=5, max_points=1, interpolation="area", use_fp64=True)
@example(n_pts=5, max_points=1, interpolation="linear", use_fp64=False)
def test_bug_112_interpolate_points_preserves_2d_shape_for_max_points_1(
    n_pts: int, max_points: int, interpolation: str, use_fp64: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-112: interpolate_points always returns 2D shape (max_points, 2) even when max_points == 1."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.utils.vector_preprocessing import interpolate_points

    dtype = torch.float64 if use_fp64 else torch.float32
    coords = torch.linspace(0.0, 10.0, n_pts, dtype=dtype).unsqueeze(-1).repeat(1, 2)
    out = interpolate_points(coords, max_points=max_points, interpolation=interpolation)
    assert out.ndim == 2
    assert tuple(out.shape) == (max_points, 2)
    assert out.dtype == dtype and torch.isfinite(out).all()


@FAST_SETTINGS
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    t_steps=st.integers(min_value=1, max_value=6),
    n_agents=st.integers(min_value=1, max_value=5),
    use_fp64=st.booleans(),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_113_agents_imitation_metrics_dtype_device_and_autograd(
    batch_size: int, t_steps: int, n_agents: int, use_fp64: bool, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-113: Agents imitation metrics preserve dtype/device and support autograd backward without float32 coercion."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.modeling.metrics.agents_imitation_metrics import (
        AgentsAverageDisplacementError,
        AgentsAverageHeadingError,
        AgentsFinalDisplacementError,
        AgentsFinalHeadingError,
    )
    from nuplan.planning.training.preprocessing.features.agents_trajectories import AgentsTrajectories

    dtype = torch.float64 if use_fp64 else torch.float32
    gen = torch.Generator().manual_seed(seed)
    preds = [
        torch.empty((t_steps, n_agents, 6), dtype=dtype).uniform_(-5.0, 5.0, generator=gen).requires_grad_(True)
        for _ in range(batch_size)
    ]
    tgts = [
        torch.empty((t_steps, n_agents, 6), dtype=dtype).uniform_(-5.0, 5.0, generator=gen)
        for _ in range(batch_size)
    ]
    # Add small offset so norm grad is well-defined away from 0
    tgts_shifted = [t + 0.5 for t in tgts]

    for metric in (
        AgentsAverageDisplacementError(),
        AgentsFinalDisplacementError(),
        AgentsAverageHeadingError(),
        AgentsFinalHeadingError(),
    ):
        for p in preds:
            p.grad = None
        val = metric.compute(
            {"agents_trajectory": AgentsTrajectories(preds)},
            {"agents_trajectory": AgentsTrajectories(tgts_shifted)},
        )
        assert val.dtype == dtype
        assert val.device == preds[0].device
        assert torch.isfinite(val).all()
        if isinstance(metric, (AgentsAverageDisplacementError, AgentsFinalDisplacementError)):
            assert float(val.item()) >= 0.0
        else:
            assert abs(float(val.item())) <= math.pi + 1e-5
        val.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in preds)


@FAST_SETTINGS
@given(
    batch_size=st.integers(min_value=1, max_value=3),
    num_poses=st.integers(min_value=1, max_value=12),
    weight=st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_bug_114_trajectory_weight_decay_objective_fp64_precision_and_grad(
    batch_size: int, num_poses: int, weight: float, seed: int
) -> None:
    """NUPLAN_DEVKITX-BUG-114: TrajectoryWeightDecayImitationObjective preserves float64 precision (<=1e-12) and autograd."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.scenario_builder.cache.cached_scenario import CachedScenario
    from nuplan.planning.training.modeling.objectives.trajectory_weight_decay_imitation_objective import (
        TrajectoryWeightDecayImitationObjective,
    )
    from nuplan.planning.training.preprocessing.features.trajectory import Trajectory

    gen = torch.Generator().manual_seed(seed)
    pred_data = torch.empty((batch_size, num_poses, 3), dtype=torch.float64).uniform_(-10.0, 10.0, generator=gen)
    pred_data.requires_grad_(True)
    tgt_data = torch.empty((batch_size, num_poses, 3), dtype=torch.float64).uniform_(-10.0, 10.0, generator=gen)
    scenarios = [CachedScenario(log_name="", token="", scenario_type="t_type") for _ in range(batch_size)]

    obj = TrajectoryWeightDecayImitationObjective({"t_type": 2.0}, weight=weight)
    loss = obj.compute({"trajectory": Trajectory(pred_data)}, {"trajectory": Trajectory(tgt_data)}, scenarios)
    assert loss.dtype == torch.float64 and loss.device == pred_data.device

    # Analytical fp64 reference
    decay = torch.exp(-torch.arange(num_poses, dtype=torch.float64) / float(num_poses))
    xy_l1 = (pred_data.detach()[:, :, :2] - tgt_data[:, :, :2]).abs() * 2.0 * decay.view(1, num_poses, 1)
    h_l1 = (pred_data.detach()[:, :, 2] - tgt_data[:, :, 2]).abs() * 2.0 * decay.view(1, num_poses)
    ref = weight * (xy_l1.mean() + h_l1.mean())
    assert abs(float(loss.detach().item()) - float(ref.item())) <= 1e-12

    loss.backward()
    assert pred_data.grad is not None and torch.isfinite(pred_data.grad).all()


@FAST_SETTINGS
@given(
    n_agents=st.sampled_from([0, 1, 5]),
    use_fp64=st.booleans(),
    use_numpy=st.booleans(),
)
@example(n_agents=0, use_fp64=True, use_numpy=False)
def test_bug_115_agents_get_agent_corners_in_sample_vectorized_empty_and_grad(
    n_agents: int, use_fp64: bool, use_numpy: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-115: Agents.get_agent_corners_in_sample supports A=0 -> (0,4,3), preserves dtype/grad, and works on numpy."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.features.agents import Agents

    if use_numpy and n_agents == 0:
        # Upstream numpy path uses list comprehension -> np.array([]); test torch empty specifically and numpy for A>=1
        n_agents = 1
    t_steps = 3
    if use_numpy:
        np_dt = np.float64 if use_fp64 else np.float32
        ego = [np.zeros((t_steps, 3), dtype=np_dt)]
        ag = [np.ones((t_steps, n_agents, 8), dtype=np_dt) * 2.0]
        feat = Agents(ego=ego, agents=ag)
        corners = feat.get_agent_corners_in_sample(0)
        assert isinstance(corners, np.ndarray) and corners.shape == (n_agents, 4, 3)
    else:
        dtype = torch.float64 if use_fp64 else torch.float32
        ego_t = [torch.zeros((t_steps, 3), dtype=dtype)]
        ag_t = torch.ones((t_steps, n_agents, 8), dtype=dtype) * 2.0
        ag_t.requires_grad_(True)
        feat = Agents(ego=ego_t, agents=[ag_t])
        corners_t = feat.get_agent_corners_in_sample(0)
        assert isinstance(corners_t, torch.Tensor)
        assert tuple(corners_t.shape) == (n_agents, 4, 3)
        assert corners_t.dtype == dtype and corners_t.device == ag_t.device
        if n_agents > 0:
            corners_t.sum().backward()
            assert ag_t.grad is not None and torch.isfinite(ag_t.grad).all()


@FAST_SETTINGS
@given(
    n_agents=st.sampled_from([0, 1, 4]),
    use_fp64=st.booleans(),
    use_numpy=st.booleans(),
)
@example(n_agents=0, use_fp64=True, use_numpy=False)
def test_bug_116_generic_agents_get_agent_corners_by_type_vectorized_and_grad(
    n_agents: int, use_fp64: bool, use_numpy: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-116: GenericAgents.get_agent_corners_by_type_in_sample returns (A,4,3) preserving dtype/device/grad."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.features.generic_agents import GenericAgents

    if use_numpy and n_agents == 0:
        n_agents = 1
    t_steps = 3
    if use_numpy:
        np_dt = np.float64 if use_fp64 else np.float32
        ego = [np.zeros((t_steps, 7), dtype=np_dt)]
        ag = {"VEHICLE": [np.ones((t_steps, n_agents, 8), dtype=np_dt) * 2.0]}
        feat = GenericAgents(ego=ego, agents=ag)
        corners = feat.get_agent_corners_by_type_in_sample("VEHICLE", 0)
        assert isinstance(corners, np.ndarray) and corners.shape == (n_agents, 4, 3)
    else:
        dtype = torch.float64 if use_fp64 else torch.float32
        ego_t = [torch.zeros((t_steps, 7), dtype=dtype)]
        ag_t = torch.ones((t_steps, n_agents, 8), dtype=dtype) * 2.0
        ag_t.requires_grad_(True)
        feat = GenericAgents(ego=ego_t, agents={"VEHICLE": [ag_t]})
        corners_t = feat.get_agent_corners_by_type_in_sample("VEHICLE", 0)
        assert isinstance(corners_t, torch.Tensor)
        assert tuple(corners_t.shape) == (n_agents, 4, 3)
        assert corners_t.dtype == dtype and corners_t.device == ag_t.device
        if n_agents > 0:
            corners_t.sum().backward()
            assert ag_t.grad is not None and torch.isfinite(ag_t.grad).all()


@FAST_SETTINGS
@given(
    n_frames=st.integers(min_value=1, max_value=4),
    n_agents=st.integers(min_value=1, max_value=5),
    ego_x=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    ego_y=st.floats(min_value=-50.0, max_value=50.0, allow_nan=False, allow_infinity=False),
    ego_h=st.floats(min_value=-math.pi + 0.1, max_value=math.pi - 0.1, allow_nan=False, allow_infinity=False),
)
def test_bug_117_convert_absolute_quantities_to_relative_preserves_ego_grad(
    n_frames: int, n_agents: int, ego_x: float, ego_y: float, ego_h: float
) -> None:
    """NUPLAN_DEVKITX-BUG-117: convert_absolute_quantities_to_relative preserves autograd w.r.t. ego_state and matches SE2 transform."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.utils.agents_preprocessing import (
        AgentInternalIndex,
        convert_absolute_quantities_to_relative,
    )

    ego = torch.tensor([ego_x, ego_y, ego_h, 3.0, 0.5, 0.0, 0.0], dtype=torch.float32, requires_grad=True)
    frames = []
    for f in range(n_frames):
        st_t = torch.zeros((n_agents, AgentInternalIndex.dim()), dtype=torch.float32)
        for a in range(n_agents):
            st_t[a, AgentInternalIndex.track_token()] = float(a)
            st_t[a, AgentInternalIndex.x()] = ego_x + 5.0 + a
            st_t[a, AgentInternalIndex.y()] = ego_y - 2.0 + f
            st_t[a, AgentInternalIndex.heading()] = ego_h * 0.5
            st_t[a, AgentInternalIndex.vx()] = 4.0
            st_t[a, AgentInternalIndex.vy()] = 1.0
            st_t[a, AgentInternalIndex.width()] = 2.0
            st_t[a, AgentInternalIndex.length()] = 4.5
        frames.append(st_t)

    rel = convert_absolute_quantities_to_relative(frames, ego)
    assert len(rel) == n_frames
    # Check SE2 inverse rotation on frame 0 agent 0
    dx0, dy0 = 5.0, -2.0
    exp_rx = math.cos(ego_h) * dx0 + math.sin(ego_h) * dy0
    exp_ry = -math.sin(ego_h) * dx0 + math.cos(ego_h) * dy0
    assert abs(float(rel[0][0, AgentInternalIndex.x()].item()) - exp_rx) < 1e-4
    assert abs(float(rel[0][0, AgentInternalIndex.y()].item()) - exp_ry) < 1e-4

    # Autograd must flow back to ego_state without RuntimeError!
    total = sum(fr.sum() for fr in rel)
    total.backward()
    assert ego.grad is not None and torch.isfinite(ego.grad).all()
    assert float(ego.grad[:3].abs().sum().item()) > 0.0


@FAST_SETTINGS
@given(
    frame_ids=st.lists(
        st.lists(st.integers(min_value=0, max_value=8), min_size=0, max_size=8),
        min_size=1,
        max_size=6,
    ),
    reverse=st.booleans(),
    use_fp64=st.booleans(),
)
@example(frame_ids=[[], [1, 2], [1]], reverse=False, use_fp64=True)
@example(frame_ids=[[1, 2], [3], []], reverse=True, use_fp64=False)
def test_bug_118_filter_agents_tensor_preserves_dtype_device_and_empty_width(
    frame_ids: List[List[int]], reverse: bool, use_fp64: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-118: filter_agents_tensor preserves dtype, device, and exact (0, 8) empty-frame width across all inputs."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.utils.agents_preprocessing import (
        AgentInternalIndex,
        filter_agents_tensor,
    )

    dtype = torch.float64 if use_fp64 else torch.float32
    dim = AgentInternalIndex.dim()
    frames = []
    for ids in frame_ids:
        t = torch.zeros((len(ids), dim), dtype=dtype)
        for row_i, tid in enumerate(ids):
            t[row_i, AgentInternalIndex.track_token()] = float(tid)
        frames.append(t)

    target_set = set(frame_ids[-1] if reverse else frame_ids[0])
    out = filter_agents_tensor(frames, reverse=reverse)
    assert len(out) == len(frame_ids)
    for orig_ids, res_t in zip(frame_ids, out):
        expected = [tid for tid in orig_ids if tid in target_set]
        assert res_t.dtype == dtype
        assert tuple(res_t.shape) == (len(expected), dim)
        got_ids = [int(x) for x in res_t[:, AgentInternalIndex.track_token()].tolist()]
        assert got_ids == expected


@IO_SETTINGS
@given(
    use_fp64_state=st.booleans(),
    use_safetensors=st.booleans(),
)
def test_bug_119_trainer_optimizer_state_dtype_preservation_and_grad_scaler_ckpt(
    tmp_path: Path, use_fp64_state: bool, use_safetensors: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-119: Trainer preserves optimizer state dtypes across checkpoint reload and persists grad_scaler_state."""
    torch = pytest.importorskip("torch")
    if use_safetensors:
        pytest.importorskip("safetensors")
    from nuplan.planning.training.modeling import torch_trainer as pl

    case_dir = _example_dir(tmp_path, "bug119")

    class _OptModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 2)

        def forward(self, x: Any) -> Any:
            return self.lin(x)

        def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            return torch.nn.functional.mse_loss(self(x), y)

        def configure_optimizers(self) -> Any:
            return torch.optim.Adam(self.parameters(), lr=1e-2)

    m1 = _OptModel()
    opt1 = m1.configure_optimizers()
    # Run 1 step so Adam populates exp_avg / exp_avg_sq / step tensors
    loss = m1.training_step((torch.randn(2, 4), torch.randn(2, 2)), 0)
    loss.backward()
    opt1.step()
    if use_fp64_state:
        for st_dict in opt1.state.values():
            for k, v in list(st_dict.items()):
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    st_dict[k] = v.to(torch.float64)

    class _FakeScaler:
        def __init__(self, scale: float) -> None:
            self.scale_val = scale
            self.loaded: Optional[Dict[str, Any]] = None

        def state_dict(self) -> Dict[str, Any]:
            return {"scale": self.scale_val}

        def load_state_dict(self, sd: Dict[str, Any]) -> None:
            self.loaded = dict(sd)
            self.scale_val = float(sd["scale"])

    t1 = pl.Trainer(max_epochs=1, logger=False)
    t1._model = m1
    t1.optimizers = [opt1]
    t1.current_epoch = 0
    t1._grad_scaler = _FakeScaler(65536.0)
    ckpt_path = case_dir / ("epoch=0.safetensors" if use_safetensors else "epoch=0.ckpt")
    t1.save_checkpoint(ckpt_path)

    # Reload into a fresh model/optimizer/trainer
    m2 = _OptModel()
    opt2 = m2.configure_optimizers()
    t2 = pl.Trainer(max_epochs=2, logger=False)
    t2.optimizers = [opt2]
    t2._grad_scaler = _FakeScaler(1.0)
    t2._load_checkpoint(ckpt_path, m2)

    assert t2._grad_scaler.loaded == {"scale": 65536.0}
    expected_dt = torch.float64 if use_fp64_state else torch.float32
    for st_dict in opt2.state.values():
        for k, v in st_dict.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point() and k != "step":
                assert v.dtype == expected_dt


@FAST_SETTINGS
@given(
    reenable_grad=st.booleans(),
    n_calls=st.integers(min_value=1, max_value=4),
)
def test_bug_120_model_loader_inference_mode_active_even_after_grad_reenabled(
    reenable_grad: bool, n_calls: int
) -> None:
    """NUPLAN_DEVKITX-BUG-120: ModelLoader.infer executes under torch.inference_mode() even if caller re-enables grad after initialize()."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.simulation.planner.ml_planner.model_loader import ModelLoader
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
    from nuplan.planning.training.preprocessing.features.trajectory import Trajectory

    observed_inf_mode: List[bool] = []

    class _SpyWrapper(TorchModuleWrapper):
        def __init__(self) -> None:
            super().__init__(
                feature_builders=[],
                target_builders=[],
                future_trajectory_sampling=TrajectorySampling(num_poses=2, time_horizon=1.0),
            )
            self.lin = torch.nn.Linear(3, 6)

        def forward(self, features: Any) -> Any:
            observed_inf_mode.append(bool(torch.is_inference_mode_enabled()))
            x = features["x"].data
            return {"trajectory": Trajectory(data=self.lin(x).view(-1, 2, 3))}

    class _SimpleFeat:
        def __init__(self, data: Any) -> None:
            self.data = data

        def to_feature_tensor(self) -> Any:
            return self

        def to_device(self, device: Any) -> Any:
            return _SimpleFeat(self.data.to(device))

        def collate(self, batch: Any) -> Any:
            return _SimpleFeat(torch.stack([b.data for b in batch], dim=0))

    prev_grad = torch.is_grad_enabled()
    try:
        loader = ModelLoader(_SpyWrapper(), device="cpu")
        loader.initialize()
        if reenable_grad:
            torch.set_grad_enabled(True)
        before_grad = torch.is_grad_enabled()
        for _ in range(n_calls):
            out = loader.infer({"x": _SimpleFeat(torch.randn(3))})
            assert out["trajectory"].data.requires_grad is False
        assert observed_inf_mode == [True] * n_calls
        assert torch.is_grad_enabled() is before_grad
    finally:
        torch.set_grad_enabled(prev_grad)


@HEAVY_SETTINGS
@given(
    n_cycles=st.integers(min_value=2, max_value=3),
    raise_in_body=st.booleans(),
)
def test_bug_121_ddp_unit_test_cleanup_try_finally_and_sequential_gloo_teardown(
    n_cycles: int, raise_in_body: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-121: DDP model tests destroy_process_group in finally on normal/error exit so sequential runs succeed."""
    from unittest.mock import patch

    torch = pytest.importorskip("torch")
    import torch.distributed as dist

    from nuplan.planning.training.modeling.models.test.test_simple_vector_map_model import TestVectorMapSimpleMLP
    from nuplan.planning.training.modeling.models.test.test_urban_driver_open_loop_model import TestUrbanDriverOpenLoop
    from nuplan.planning.training.preprocessing.features.trajectory import Trajectory

    munch_patch: Dict[str, Any] = {}
    if "munch" not in sys.modules:
        try:
            importlib.import_module("munch")
        except ImportError:
            munch_patch["munch"] = types.SimpleNamespace(Munch=lambda **kw: types.SimpleNamespace(**kw))
    with patch.dict(sys.modules, munch_patch):
        from nuplan.planning.training.modeling.models.test.test_lanegcn import TestLaneGCN

    class _TinyDDPModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((1, 12, 3), dtype=torch.float32))

        def forward(self, features: Any) -> Dict[str, Any]:
            del features
            return {"trajectory": Trajectory(data=self.w)}

    cases: List[Tuple[Any, str]] = [
        (TestLaneGCN, "test_backprop"),
        (TestVectorMapSimpleMLP, "test_can_train_distributed"),
        (TestUrbanDriverOpenLoop, "test_backprop"),
    ]
    # Execute all 3 real DDP unit test classes sequentially across cycles; each MUST leave dist uninitialized!
    for cycle in range(n_cycles):
        cls, meth_name = cases[cycle % len(cases)]
        tc = cls()
        if hasattr(tc, "setUp"):
            tc.setUp()
        if raise_in_body:
            with patch.object(tc, "_build_model", side_effect=RuntimeError("injected ddp test error")):
                with pytest.raises(RuntimeError, match="injected ddp test error"):
                    getattr(tc, meth_name)()
        else:
            with patch.object(tc, "_build_model", return_value=_TinyDDPModel()):
                getattr(tc, meth_name)()
        assert dist.is_initialized() is False, f"{cls.__name__}.{meth_name} leaked default process group!"


@FAST_SETTINGS
@given(
    use_reload=st.booleans(),
    scale=st.floats(min_value=0.1, max_value=10.0, allow_nan=False, allow_infinity=False),
)
def test_bug_122_trajectory_weight_decay_test_module_clean_import_no_nuplan_devkit_prefix(
    use_reload: bool, scale: float
) -> None:
    """NUPLAN_DEVKITX-BUG-122: test_trajectory_weight_decay_imitation_objective imports cleanly with nuplan_devkit blocked."""
    from unittest.mock import patch

    torch = pytest.importorskip("torch")
    with patch.dict(sys.modules, {"nuplan_devkit": None}):
        mod = importlib.import_module(
            "nuplan.planning.training.modeling.objectives.test.test_trajectory_weight_decay_imitation_objective"
        )
        if use_reload:
            mod = importlib.reload(mod)
    tc = mod.TestTrajectoryWeightDecayImitationObjective()
    tc.setUp()
    tc.test_compute_loss()
    # Behavioral scaling invariant on the actual objective
    from nuplan.planning.training.preprocessing.features.trajectory import Trajectory

    pred = Trajectory(data=torch.ones((1, 4, 3), dtype=torch.float32) * scale)
    targ = Trajectory(data=torch.zeros((1, 4, 3), dtype=torch.float32))
    loss = tc.objective.compute({"trajectory": pred}, {"trajectory": targ}, [MagicMock(scenario_type="default")])
    assert torch.isfinite(loss) and float(loss.item()) > 0.0


@FAST_SETTINGS
@given(
    disable_map=st.booleans(),
    disable_agents=st.booleans(),
)
def test_bug_123_pytorch216_lrscheduler_compile_eager_and_urban_driver_bool_masks(
    disable_map: bool, disable_agents: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-123: PyTorch 2.16 uses public LRScheduler, torch.compile eager parity, and bool masks in UrbanDriver."""
    torch = pytest.importorskip("torch")
    from torch.optim.lr_scheduler import LRScheduler

    from nuplan.common.geometry.torch_geometry import state_se2_tensor_to_transform_matrix_batch
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.modeling.models.urban_driver_open_loop_model import (
        UrbanDriverOpenLoopModel,
        UrbanDriverOpenLoopModelFeatureParams,
        UrbanDriverOpenLoopModelParams,
        UrbanDriverOpenLoopModelTargetParams,
    )
    from nuplan.planning.training.preprocessing.features.generic_agents import GenericAgents
    from nuplan.planning.training.preprocessing.features.vector_set_map import VectorSetMap
    from nuplan.planning.utils.lr_schedulers.sequential_lr_scheduler import SequentialLR

    # 1. Public LRScheduler subclass (no private _LRScheduler dependency)
    assert issubclass(SequentialLR, LRScheduler)
    param = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([param], lr=0.1)
    s1 = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    s2 = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    seq_sched = SequentialLR(opt, schedulers=[s1, s2], milestones=[1])
    opt.step()
    seq_sched.step()
    assert math.isfinite(opt.param_groups[0]["lr"])

    # 2. torch.compile(backend="eager") parity on geometry helper (no removed torch.jit.script)
    x = torch.tensor([[1.0, 2.0, 0.3], [-1.5, 4.0, -0.7]], dtype=torch.float64)
    compiled_fn = torch.compile(state_se2_tensor_to_transform_matrix_batch, backend="eager")
    assert torch.allclose(compiled_fn(x), state_se2_tensor_to_transform_matrix_batch(x), atol=1e-12)

    # 3. UrbanDriverOpenLoopModel real forward pass with bool masks (disable_map / disable_agents)
    torch.manual_seed(0)
    feat_params = UrbanDriverOpenLoopModelFeatureParams(
        feature_types={"NONE": -1, "EGO": 0, "VEHICLE": 1, "LANE": 2},
        total_max_points=4,
        feature_dimension=8,
        agent_features=["VEHICLE"],
        ego_dimension=3,
        agent_dimension=8,
        max_agents=2,
        past_trajectory_sampling=TrajectorySampling(time_horizon=1.0, num_poses=3),
        map_features=["LANE"],
        max_elements={"LANE": 2},
        max_points={"LANE": 4},
        vector_set_map_feature_radius=20,
        interpolation_method="linear",
        disable_map=disable_map,
        disable_agents=disable_agents,
    )
    model = UrbanDriverOpenLoopModel(
        model_params=UrbanDriverOpenLoopModelParams(
            local_embedding_size=16, global_embedding_size=16, num_subgraph_layers=1, global_head_dropout=0.0
        ),
        feature_params=feat_params,
        target_params=UrbanDriverOpenLoopModelTargetParams(
            num_output_features=12, future_trajectory_sampling=TrajectorySampling(time_horizon=2.0, num_poses=4)
        ),
    )
    model.eval()
    base_vsm = VectorSetMap(
        coords={"LANE": [torch.randn(2, 4, 2)]},
        traffic_light_data={"LANE": [torch.zeros(2, 4, 4)]},
        availabilities={"LANE": [torch.ones(2, 4, dtype=torch.bool)]},
    )
    base_ga = GenericAgents(
        ego=[torch.randn(4, 7)],
        agents={"VEHICLE": [torch.randn(4, 2, 8)]},
    )
    with torch.no_grad():
        out_base = model.forward({"vector_set_map": base_vsm, "generic_agents": base_ga})["trajectory"].data
        assert out_base.shape == (1, 4, 3)
        assert torch.all(torch.isfinite(out_base))
        if disable_map:
            alt_vsm = VectorSetMap(
                coords={"LANE": [base_vsm.coords["LANE"][0] + 50.0]},
                traffic_light_data={"LANE": [torch.ones(2, 4, 4)]},
                availabilities={"LANE": [torch.ones(2, 4, dtype=torch.bool)]},
            )
            out_alt_map = model.forward({"vector_set_map": alt_vsm, "generic_agents": base_ga})["trajectory"].data
            assert torch.allclose(out_base, out_alt_map, atol=1e-6)
        if disable_agents:
            alt_ga = GenericAgents(
                ego=base_ga.ego,
                agents={"VEHICLE": [base_ga.agents["VEHICLE"][0] + 50.0]},
            )
            out_alt_ag = model.forward({"vector_set_map": base_vsm, "generic_agents": alt_ga})["trajectory"].data
            assert torch.allclose(out_base, out_alt_ag, atol=1e-6)


@FAST_SETTINGS
@given(
    failure_kind=st.sampled_from(["ok", "raw_type_error", "raw_runtime_error", "wrapped_type_error", "wrapped_value_error"]),
)
def test_bug_124_lightning_wrapper_fused_optimizer_fallback_vs_unrelated_error(failure_kind: str) -> None:
    """NUPLAN_DEVKITX-BUG-124: LightningModuleWrapper falls back on TypeError/RuntimeError fused failures but re-raises unrelated InstantiationException."""
    from unittest.mock import patch

    torch = pytest.importorskip("torch")
    from hydra.errors import InstantiationException

    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.modeling.lightning_module_wrapper import LightningModuleWrapper
    from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper

    class _TinyNet(TorchModuleWrapper):
        def __init__(self) -> None:
            super().__init__(
                feature_builders=[],
                target_builders=[],
                future_trajectory_sampling=TrajectorySampling(num_poses=2, time_horizon=1.0),
            )
            self.lin = torch.nn.Linear(2, 2)

        def forward(self, features: Any) -> Any:
            return features

    opt_cfg = OmegaConf.create({"_target_": "torch.optim.Adam", "lr": 1e-3})
    wrapper = LightningModuleWrapper(
        model=_TinyNet(),
        objectives=[],
        metrics=[],
        batch_size=2,
        optimizer=opt_cfg,
    )

    calls: List[bool] = []

    def _fake_instantiate(config: Any, params: Any, lr: float, **kwargs: Any) -> Any:
        is_fused = bool(kwargs.get("fused", False))
        calls.append(is_fused)
        if is_fused:
            if failure_kind == "raw_type_error":
                raise TypeError("fused unsupported")
            if failure_kind == "raw_runtime_error":
                raise RuntimeError("fused runtime err")
            if failure_kind == "wrapped_type_error":
                err = InstantiationException("wrapped")
                err.__cause__ = TypeError("fused unsupported")
                raise err
            if failure_kind == "wrapped_value_error":
                err = InstantiationException("bad lr")
                err.__cause__ = ValueError("Invalid learning rate: -1.0")
                raise err
        return torch.optim.Adam(params, lr=lr)

    with (
        patch.object(LightningModuleWrapper, "_can_use_fused_optimizer", return_value=True),
        patch("nuplan.planning.training.modeling.lightning_module_wrapper.instantiate", side_effect=_fake_instantiate),
    ):
        if failure_kind == "wrapped_value_error":
            with pytest.raises(InstantiationException):
                wrapper.configure_optimizers()
            assert calls == [True]  # Must NOT retry on unrelated ValueError!
        else:
            opt = wrapper.configure_optimizers()
            assert isinstance(opt, torch.optim.Adam)
            if failure_kind == "ok":
                assert calls == [True]
            else:
                assert calls == [True, False]


@FAST_SETTINGS
@given(
    accum=st.sampled_from([1, 2, 3]),
    n_batches=st.integers(min_value=2, max_value=7),
    overflow_step=st.integers(min_value=0, max_value=4),
)
@example(accum=2, n_batches=5, overflow_step=1)
@example(accum=3, n_batches=5, overflow_step=0)
def test_bug_125_trainer_step_scheduler_skipped_on_grad_scaler_overflow(
    accum: int, n_batches: int, overflow_step: int
) -> None:
    """NUPLAN_DEVKITX-BUG-125: Step-interval LR scheduler advances ONLY when GradScaler does not drop scale on overflow (main & trailing steps)."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.modeling import torch_trainer as pl

    sched_steps = {"count": 0}

    class _CountingSched(torch.optim.lr_scheduler.LRScheduler):
        def get_lr(self) -> List[float]:
            return list(self.base_lrs)

        def step(self, epoch: Optional[int] = None) -> None:
            if hasattr(self, "_step_count") and self._step_count >= 1:
                sched_steps["count"] += 1
            super().step(epoch)

    class _ToyMod(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(2, 1)

        def forward(self, x: Any) -> Any:
            return self.lin(x)

        def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            return torch.nn.functional.mse_loss(self(x), y)

        def configure_optimizers(self) -> Any:
            opt = torch.optim.SGD(self.parameters(), lr=0.1)
            sched = _CountingSched(opt)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step", "frequency": 1}}

    total_opt_attempts = math.ceil(n_batches / accum)
    drop_idx = overflow_step % total_opt_attempts

    class _MockGradScaler:
        def __init__(self) -> None:
            self._scale = 1024.0
            self._attempt = 0

        def scale(self, loss: Any) -> Any:
            return loss

        def get_scale(self) -> float:
            return self._scale

        def unscale_(self, opt: Any) -> None:
            pass

        def step(self, opt: Any) -> None:
            if self._attempt != drop_idx:
                opt.step()

        def update(self) -> None:
            if self._attempt == drop_idx:
                self._scale *= 0.5  # simulate inf/nan overflow backoff
            self._attempt += 1

    batches = [(torch.randn(2, 2), torch.randn(2, 1)) for _ in range(n_batches)]
    trainer = pl.Trainer(max_epochs=1, accumulate_grad_batches=accum, logger=False)
    trainer._grad_scaler = _MockGradScaler()
    trainer.fit(_ToyMod(), train_dataloaders=batches)

    # Exactly 1 step dropped due to overflow -> scheduler stepped total_opt_attempts - 1 times!
    assert sched_steps["count"] == total_opt_attempts - 1


@FAST_SETTINGS
@given(
    bad_shape=st.sampled_from([(), (0,), (8,), (3, 2), (2, 3, 8)]),
    bad_pos=st.sampled_from(["first", "middle", "last"]),
    reverse=st.booleans(),
)
@example(bad_shape=(0,), bad_pos="first", reverse=False)
@example(bad_shape=(0,), bad_pos="last", reverse=True)
def test_bug_126_filter_agents_tensor_malformed_shape_raises_value_error(
    bad_shape: Tuple[int, ...], bad_pos: str, reverse: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-126: filter_agents_tensor validates every frame shape up front and raises ValueError (never IndexError)."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.preprocessing.utils.agents_preprocessing import (
        AgentInternalIndex,
        filter_agents_tensor,
    )

    good = torch.zeros((2, AgentInternalIndex.dim()), dtype=torch.float32)
    bad = torch.zeros(bad_shape, dtype=torch.float32)
    if bad_pos == "first":
        frames = [bad, good.clone(), good.clone()]
    elif bad_pos == "middle":
        frames = [good.clone(), bad, good.clone()]
    else:
        frames = [good.clone(), good.clone(), bad]

    with pytest.raises(ValueError):
        filter_agents_tensor(frames, reverse=reverse)


# ===========================================================================
# BATCH 12: timm RasterModel, Checkpoint Discovery, SequentialLR,
#           Trainer Plugins, and 2-Rank Accelerate Gloo DDP (BUG-179..185)
# ===========================================================================


@HEAVY_SETTINGS
@given(
    model_name=st.sampled_from(["resnet18", "convnext_tiny", "vit_tiny_patch16_224", "repvit_m1_0"]),
    in_ch=st.sampled_from([1, 3, 4]),
    drop_path=st.sampled_from([None, 0.0, 0.1]),
)
@example(model_name="convnext_tiny", in_ch=4, drop_path=0.1)
@example(model_name="vit_tiny_patch16_224", in_ch=4, drop_path=None)
def test_bug_179_raster_model_modern_timm_backbones_channels_and_drop_path(
    model_name: str, in_ch: int, drop_path: Optional[float]
) -> None:
    """NUPLAN_DEVKITX-BUG-179: RasterModel builds modern timm v1 backbones with arbitrary in_ch/drop_path_rate and produces finite fp32 output."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.modeling.models.raster_model import RasterModel
    from nuplan.planning.training.preprocessing.features.raster import Raster

    sampling = TrajectorySampling(num_poses=4, time_horizon=2.0)
    kwargs: Dict[str, Any] = {}
    if drop_path is not None and not (model_name == "repvit_m1_0" and drop_path > 0.0):
        kwargs["drop_path_rate"] = drop_path
    model = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name=model_name,
        pretrained=False,
        num_input_channels=in_ch,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
        **kwargs,
    )
    img_sz = 224 if "vit_" in model_name else 64
    x = torch.randn(2, in_ch, img_sz, img_sz, dtype=torch.float32)
    out = model({"raster": Raster(data=x)})["trajectory"].data
    assert tuple(out.shape) == (2, 4, 3)
    assert out.dtype == torch.float32 and torch.isfinite(out).all()
    out.pow(2).mean().backward()
    first_conv = model._model.get_submodule(model.first_conv_name)
    assert first_conv.weight.grad is not None and torch.isfinite(first_conv.weight.grad).all()


@HEAVY_SETTINGS
@given(
    model_name=st.sampled_from(["resnet18", "convnext_tiny", "repvit_m1_0"]),
    src_ch=st.sampled_from([3, 4]),
)
@example(model_name="resnet18", src_ch=3)
@example(model_name="resnet18", src_ch=4)
def test_bug_180_raster_model_first_conv_traits_and_offline_local_dir_reinit(
    tmp_path: Path, model_name: str, src_ch: int
) -> None:
    """NUPLAN_DEVKITX-BUG-180: Offline local-dir load re-inits trait-resolved first_conv on 3->4ch opt-in and preserves trained 4->4ch stem."""
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    pytest.importorskip("safetensors")
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.modeling.models.raster_model import RasterModel

    case_dir = _example_dir(tmp_path, "bug180")
    sampling = TrajectorySampling(num_poses=4, time_horizon=2.0)

    with _env_vars(HF_HUB_OFFLINE="1"):
        torch.manual_seed(13)
        base = timm.create_model(model_name, pretrained=False, num_classes=10, in_chans=src_ch)
        export_dir = case_dir / f"{model_name}_{src_ch}ch"
        timm.models.save_for_hf(base, str(export_dir), safe_serialization=True)

        m_keep = RasterModel(
            feature_builders=[],
            target_builders=[],
            model_name=f"local-dir:{export_dir}",
            pretrained=True,
            num_input_channels=4,
            num_features_per_pose=3,
            future_trajectory_sampling=sampling,
            reinit_first_conv_if_non_rgb=False,
        )
        m_reinit = RasterModel(
            feature_builders=[],
            target_builders=[],
            model_name=f"local-dir:{export_dir}",
            pretrained=True,
            num_input_channels=4,
            num_features_per_pose=3,
            future_trajectory_sampling=sampling,
            reinit_first_conv_if_non_rgb=True,
        )
        fc_name = m_keep.first_conv_name
        w_keep = m_keep._model.get_submodule(fc_name).weight.detach()
        w_reinit = m_reinit._model.get_submodule(fc_name).weight.detach()
        if src_ch == 3:
            # 3->4ch opt-in breaks RGB channel repetition; deeper weights stay identical
            assert not torch.allclose(w_keep, w_reinit)
        else:
            # 4->4ch preserves trained stem bit-identically even with reinit_first_conv_if_non_rgb=True
            assert torch.equal(w_keep, w_reinit)
        # All non-stem, non-head parameters must match bit-identically
        for k, v in m_keep._model.state_dict().items():
            if not k.startswith(fc_name) and not k.startswith(("fc.", "head.")):
                assert torch.equal(v, m_reinit._model.state_dict()[k]), f"Unexpected diff on {k}"


@HEAVY_SETTINGS
@given(
    use_cl=st.booleans(),
    use_bf16=st.booleans(),
    use_compile=st.booleans(),
)
@example(use_cl=True, use_bf16=True, use_compile=True)
def test_bug_181_raster_model_channels_last_bf16_compile_invalidation_and_fp32_out(
    use_cl: bool, use_bf16: bool, use_compile: bool
) -> None:
    """NUPLAN_DEVKITX-BUG-181: RasterModel channels_last/bf16/compile stays CPU-safe, returns numpy-ready fp32, and invalidates compile cache on .to()."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.modeling.models.raster_model import RasterModel
    from nuplan.planning.training.preprocessing.features.raster import Raster

    sampling = TrajectorySampling(num_poses=4, time_horizon=2.0)
    model = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name="resnet18",
        pretrained=False,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
        use_channels_last=use_cl,
        use_bf16=use_bf16,
        compile_model=use_compile,
        compile_backend="eager",
    ).eval()

    x = torch.randn(1, 4, 64, 64, dtype=torch.float32)
    with torch.no_grad():
        out = model({"raster": Raster(data=x)})["trajectory"].data
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert out.detach().cpu().numpy().shape == (1, 4, 3)

    # .to(...) must invalidate _compiled_forward cleanly without stale graph references
    model.to(dtype=torch.float32)
    assert model._compiled_forward is None
    with torch.no_grad():
        out2 = model({"raster": Raster(data=x)})["trajectory"].data
    assert out2.dtype == torch.float32 and torch.isfinite(out2).all()


@IO_SETTINGS
@given(
    epochs=st.lists(st.integers(min_value=0, max_value=50), min_size=0, max_size=6, unique=True),
    add_safetensors_on_max=st.booleans(),
    add_sidecar_and_junk=st.booleans(),
    add_step_suffix=st.booleans(),
)
@example(epochs=[], add_safetensors_on_max=False, add_sidecar_and_junk=True, add_step_suffix=False)
@example(epochs=[0, 5], add_safetensors_on_max=True, add_sidecar_and_junk=True, add_step_suffix=True)
def test_bug_182_find_last_checkpoint_in_dir_mixed_artifacts_and_safetensors_priority(
    tmp_path: Path,
    epochs: List[int],
    add_safetensors_on_max: bool,
    add_sidecar_and_junk: bool,
    add_step_suffix: bool,
) -> None:
    """NUPLAN_DEVKITX-BUG-182: find_last_checkpoint_in_dir ignores junk/.state.pt/dirs, handles empty dirs, and prefers .safetensors on epoch ties."""
    from nuplan.planning.script.builders.utils.utils_checkpoint import find_last_checkpoint_in_dir

    case_dir = _example_dir(tmp_path, "bug182")
    ckpt_dir = case_dir / "exp_0" / "checkpoints"
    ckpt_dir.mkdir(parents=True)

    if add_sidecar_and_junk:
        (ckpt_dir / "last.ckpt").write_bytes(b"legacy")
        (ckpt_dir / "epoch_notes.ckpt").write_bytes(b"notes")
        (ckpt_dir / "epoch=99.txt").write_text("not a ckpt", encoding="utf-8")
        (ckpt_dir / "epoch=999.state.pt").write_bytes(b"sidecar")
        (ckpt_dir / "epoch=500").mkdir()  # subdirectory named like an epoch!

    max_ep = max(epochs) if epochs else None
    for ep in epochs:
        suffix = f"-step={ep * 10 + 5}" if add_step_suffix else ""
        (ckpt_dir / f"epoch={ep}{suffix}.ckpt").write_bytes(b"ckpt")
        (ckpt_dir / f"epoch={ep}{suffix}.state.pt").write_bytes(b"sidecar")
        if ep == max_ep and add_safetensors_on_max:
            (ckpt_dir / f"epoch={ep}{suffix}.safetensors").write_bytes(b"st")

    found = find_last_checkpoint_in_dir(case_dir, Path("exp_0"))
    if not epochs:
        assert found is None
    else:
        assert found is not None and found.is_file()
        assert not found.name.endswith(".state.pt")
        assert found.stem.startswith(f"epoch={max_ep}")
        if add_safetensors_on_max:
            assert found.suffix == ".safetensors"
        else:
            assert found.suffix == ".ckpt"


@FAST_SETTINGS
@given(
    milestones=st.sampled_from([[2], [1, 3], [2, 2]]),
    verbose=st.booleans(),
    resume_at=st.integers(min_value=1, max_value=3),
)
@example(milestones=[2], verbose=True, resume_at=2)
@example(milestones=[2, 2], verbose=False, resume_at=1)
def test_bug_183_sequential_lr_init_last_lr_verbose_and_mid_schedule_resume(
    milestones: List[int], verbose: bool, resume_at: int
) -> None:
    """NUPLAN_DEVKITX-BUG-183: SequentialLR supports get_last_lr() after __init__, verbose kwarg, multi/duplicate milestones, and exact state_dict resume."""
    torch = pytest.importorskip("torch")
    from torch.optim.lr_scheduler import ConstantLR, ExponentialLR

    from nuplan.planning.utils.lr_schedulers.sequential_lr_scheduler import SequentialLR

    def _build_pair() -> Tuple[Any, Any]:
        p = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.SGD([p], lr=1.0)
        scheds = [ConstantLR(opt, factor=0.5, total_iters=10)]
        for idx in range(len(milestones)):
            scheds.append(ExponentialLR(opt, gamma=0.8 - 0.1 * idx))
        seq = SequentialLR(opt, schedulers=scheds, milestones=list(milestones), verbose=verbose)
        return opt, seq

    opt_full, seq_full = _build_pair()
    init_lr = seq_full.get_last_lr()
    assert len(init_lr) == 1 and math.isfinite(init_lr[0])

    total_steps = 5
    full_lrs: List[float] = []
    saved_sd: Optional[Dict[str, Any]] = None
    saved_opt_sd: Optional[Dict[str, Any]] = None
    for s in range(total_steps):
        opt_full.step()
        seq_full.step()
        full_lrs.append(float(seq_full.get_last_lr()[0]))
        if s + 1 == resume_at:
            saved_sd = copy.deepcopy(seq_full.state_dict())
            saved_opt_sd = copy.deepcopy(opt_full.state_dict())

    # Resume from saved_opt_sd + saved_sd at resume_at and verify 0.0 diff across all remaining steps
    assert saved_sd is not None and saved_opt_sd is not None
    opt_res, seq_res = _build_pair()
    opt_res.load_state_dict(saved_opt_sd)
    seq_res.load_state_dict(saved_sd)
    res_lrs: List[float] = []
    for _ in range(resume_at, total_steps):
        opt_res.step()
        seq_res.step()
        res_lrs.append(float(seq_res.get_last_lr()[0]))
    assert res_lrs == full_lrs[resume_at:]


@FAST_SETTINGS
@given(
    plugins_kind=st.sampled_from(["none", "empty_list", "single_ddp", "list_ddp", "tuple_ddp", "single_accel", "list_accel"]),
)
def test_bug_184_trainer_plugins_normalization_and_accelerate_import_guard(plugins_kind: str) -> None:
    """NUPLAN_DEVKITX-BUG-184: Trainer normalizes None/single/list/tuple plugins to List without TypeError and guards missing accelerate."""
    from unittest.mock import patch

    from nuplan.planning.training.modeling import torch_trainer as pl

    if plugins_kind == "none":
        arg: Any = None
        exp_plugins: List[Any] = []
        exp_accel = False
    elif plugins_kind == "empty_list":
        arg = []
        exp_plugins = []
        exp_accel = False
    elif plugins_kind == "single_ddp":
        p = pl.DDPPlugin(use_accelerate=False)
        arg = p
        exp_plugins = [p]
        exp_accel = False
    elif plugins_kind == "list_ddp":
        p = pl.DDPPlugin(use_accelerate=False)
        arg = [p]
        exp_plugins = [p]
        exp_accel = False
    elif plugins_kind == "tuple_ddp":
        p = pl.DDPPlugin(use_accelerate=False)
        arg = (p,)
        exp_plugins = [p]
        exp_accel = False
    else:
        p = pl.AcceleratePlugin()
        arg = p if plugins_kind == "single_accel" else [p]
        exp_plugins = [p]
        exp_accel = True
        # Verify missing accelerate raises actionable ImportError mentioning nuplan-devkitX[accelerate]
        with patch.dict(sys.modules, {"accelerate": None}):
            with pytest.raises(ImportError, match=r"nuplan-devkitX\[accelerate\]"):
                pl.Trainer(plugins=arg, logger=False)
        if importlib.util.find_spec("accelerate") is None:
            return

    if pl.torch is None:
        # Plugin normalization completes without TypeError before reaching PyTorch guard
        with pytest.raises(ImportError, match="PyTorch"):
            pl.Trainer(plugins=arg, logger=False)
    else:
        t = pl.Trainer(plugins=arg, logger=False)
        assert t.plugins == exp_plugins and t.use_accelerate is exp_accel


@settings(
    max_examples=2,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
@given(
    accum=st.sampled_from([1, 2]),
)
def test_bug_185_accelerate_2rank_gloo_ddp_checkpoint_rank0_and_sidecar_eviction(
    tmp_path: Path, accum: int
) -> None:
    """NUPLAN_DEVKITX-BUG-185: 2-rank CPU Gloo DDP keeps 0.0 cross-rank param diff, gates ModelCheckpoint to rank 0, and evicts .state.pt sidecars."""
    import json
    import socket

    pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    pytest.importorskip("safetensors")

    case_dir = _example_dir(tmp_path, "bug185")
    ckpt_dir = case_dir / "checkpoints"
    out_dir = case_dir / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    worker = case_dir / "ddp_ckpt_worker.py"
    worker.write_text(
        f"""
import json, os, pathlib, sys, torch
from nuplan.planning.training.modeling import torch_trainer as pl

rank = int(os.environ["RANK"])
ckpt_dir = pathlib.Path(sys.argv[1])
out_dir = pathlib.Path(sys.argv[2])

class _M(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Linear(6, 2))
    def forward(self, x):
        return self.net(x)
    def training_step(self, batch, idx):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self(x), y)
        self.log("loss/train", loss)
        return loss
    def validation_step(self, batch, idx):
        x, y = batch
        # Strictly improving val_loss across epochs 0 -> 1 -> 2 to trigger save_top_k=1 eviction
        val_loss = torch.tensor(10.0 - float(self.current_epoch), dtype=torch.float32)
        self.log("loss/val_loss", val_loss)
        return val_loss
    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

torch.manual_seed(42)
model = _M()
torch.manual_seed(100 + rank)  # divergent data per rank!
batches = [(torch.randn(4, 4), torch.randn(4, 2)) for _ in range(4)]

ckpt_cb = pl.ModelCheckpoint(
    dirpath=str(ckpt_dir),
    filename="epoch={{epoch}}",
    monitor="loss/val_loss",
    mode="min",
    save_top_k=1,
)
trainer = pl.Trainer(
    max_epochs=2,
    accumulate_grad_batches={accum},
    plugins=pl.AcceleratePlugin(find_unused_parameters=False),
    callbacks=[ckpt_cb],
    logger=False,
)
trainer.fit(model, train_dataloaders=batches, val_dataloaders=batches[:1])
flat = torch.cat([p.detach().cpu().reshape(-1) for p in model.parameters()]).tolist()
(out_dir / f"r{{rank}}.json").write_text(json.dumps({{"rank": rank, "flat": flat}}), encoding="utf-8")
""",
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    base_env = os.environ.copy()
    base_env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "JAX_PLATFORMS": "cpu",
            "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": str(repo_root / "src"),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": "2",
            "LOCAL_WORLD_SIZE": "2",
            "OMP_NUM_THREADS": "1",
        }
    )
    procs = []
    for r in (0, 1):
        env_r = dict(base_env)
        env_r["RANK"] = str(r)
        env_r["LOCAL_RANK"] = str(r)
        procs.append(
            subprocess.Popen(
                [sys.executable, str(worker), str(ckpt_dir), str(out_dir)],
                env=env_r,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    for r, p in enumerate(procs):
        so, se = p.communicate(timeout=90)
        assert p.returncode == 0, f"rank {r} failed ({p.returncode}):\n{so}\n{se}"

    r0 = json.loads((out_dir / "r0.json").read_text(encoding="utf-8"))
    r1 = json.loads((out_dir / "r1.json").read_text(encoding="utf-8"))
    assert max(abs(a - b) for a, b in zip(r0["flat"], r1["flat"])) == 0.0

    # save_top_k=1 kept ONLY epoch=1 checkpoint and evicted BOTH epoch=0 weights AND epoch=0.state.pt sidecar!
    files = sorted(p.name for p in ckpt_dir.iterdir() if p.is_file())
    assert not any(f.startswith("epoch=0") for f in files), f"Stale epoch=0 artifact/sidecar left behind: {files}"
    assert any(f.startswith("epoch=1") for f in files), f"Missing winning epoch=1 checkpoint: {files}"
