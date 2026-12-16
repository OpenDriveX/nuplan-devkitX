"""Regression tests for end-to-end performance optimizations across metrics, maps, Hydra, and C++20 kernels."""

from __future__ import annotations

import concurrent.futures
import gc
import io
import math
import os
import pathlib
import pickle
import sqlite3
import struct
import threading
import weakref
from typing import Any, Dict, List

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import shapely.geometry as geom
import shapely.wkb
from hydra.errors import InstantiationException
from hydra.utils import instantiate
from omegaconf import ListConfig, OmegaConf

from nuplan._fast.config import math_mode
from nuplan._fast.exact_math_geom import (
    algo_polyline_index_interpolate_xy,
    algo_polyline_index_nearest_pose,
    build_algo_polyline_index,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.gpkg_lazy import (
    _LazyDrivableAreaLayer,
    _LazyGpkgLayer,
    clear_lazy_gpkg_caches,
    get_lazy_gpkg_backend,
)
from nuplan._fast.hydra_fast import compile_instantiate_plan, fast_instantiate
from nuplan._fast.maps import fast_distance_to_nearest_map_object, fast_read_gpkg_projection
from nuplan._fast.metrics import _ColumnarMetricBuffer, _resolve_concat_column_dtype
from nuplan._fast.sqlite import (
    build_sqlite_ro_uri,
    clear_ro_connection_caches,
    open_cached_ro_connection,
)
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatusType
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.metrics.metric_engine import construct_dataframe
from nuplan.planning.metrics.metric_result import (
    MetricStatistics,
    MetricStatisticsType,
    Statistic,
    TimeSeries,
    _normalize_fast_sequence,
)
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

# ---------------------------------------------------------------------------
# Helpers for synthetic GeoPackage and Hydra instantiation targets
# ---------------------------------------------------------------------------


def _make_gpkg_wkb(g: geom.base.BaseGeometry, srs_id: int = 4326) -> bytes:
    """Wrap standard WKB in a GeoPackage binary header (little-endian, no envelope)."""
    wkb = shapely.wkb.dumps(g, hex=False)
    header = struct.pack("<2sBBi", b"GP", 0, 0x01, srs_id)
    return header + wkb


def _build_synthetic_gpkg(path: pathlib.Path) -> pathlib.Path:
    """Create a real GeoPackage with WGS84 polygons, baseline_paths, and R-tree tables."""
    # Coordinates inside UTM zone 11N (EPSG:32611) around lon=-115.17, lat=36.11
    lon0, lat0 = -115.1700, 36.1100
    d = 0.0005

    lanes = [
        (1, "101", 10, geom.box(lon0, lat0, lon0 + d, lat0 + d)),
        (2, "102", 10, geom.box(lon0 + 2 * d, lat0, lon0 + 3 * d, lat0 + d)),
        (3, "103", 20, geom.box(lon0, lat0 + 2 * d, lon0 + d, lat0 + 3 * d)),
    ]
    intersections = [
        (1, "201", geom.box(lon0 + d, lat0, lon0 + 2 * d, lat0 + d)),
    ]
    carparks = [
        (1, "301", geom.box(lon0 + 4 * d, lat0, lon0 + 5 * d, lat0 + d)),
    ]
    generic_drivable = [
        (1, "401", geom.box(lon0, lat0 + 4 * d, lon0 + d, lat0 + 5 * d)),
    ]
    baselines = [
        (1, "501", 101, geom.LineString([(lon0, lat0 + 0.5 * d), (lon0 + d, lat0 + 0.5 * d)])),
        (2, "502", 102, geom.LineString([(lon0 + 2 * d, lat0 + 0.5 * d), (lon0 + 3 * d, lat0 + 0.5 * d)])),
    ]

    conn = sqlite3.connect(str(path))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA application_id = 1196444487")  # 'GPKG'
        cur.execute("PRAGMA user_version = 10200")
        cur.executescript(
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
                ('WGS 84', 4326, 'EPSG', 4326, 'GEOGCS["WGS 84"]', NULL);
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY,
                data_type TEXT NOT NULL DEFAULT 'features',
                identifier TEXT UNIQUE,
                description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE,
                srs_id INTEGER
            );
            CREATE TABLE gpkg_geometry_columns (
                table_name TEXT NOT NULL PRIMARY KEY,
                column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL,
                z TINYINT NOT NULL,
                m TINYINT NOT NULL
            );
            """
        )

        def _add_layer(
            table: str,
            geom_type: str,
            cols_sql: str,
            insert_sql: str,
            rows: List[tuple[Any, ...]],
        ) -> None:
            cur.execute(f"CREATE TABLE {table} (fid INTEGER PRIMARY KEY, {cols_sql}, geom BLOB)")
            cur.execute(
                "INSERT INTO gpkg_contents (table_name, data_type, identifier, srs_id) VALUES (?, 'features', ?, 4326)",
                (table, table),
            )
            cur.execute(
                "INSERT INTO gpkg_geometry_columns VALUES (?, 'geom', ?, 4326, 0, 0)",
                (table, geom_type),
            )
            cur.execute(
                f"CREATE VIRTUAL TABLE rtree_{table}_geom USING rtree(id, minx, maxx, miny, maxy)"
            )
            for row in rows:
                g = row[-1]
                blob = _make_gpkg_wkb(g)
                cur.execute(insert_sql, (*row[:-1], blob))
                minx, miny, maxx, maxy = g.bounds
                cur.execute(
                    f"INSERT INTO rtree_{table}_geom VALUES (?, ?, ?, ?, ?)",
                    (row[0], minx, maxx, miny, maxy),
                )

        _add_layer(
            "lanes_polygons",
            "POLYGON",
            "lane_fid TEXT, lane_group_fid INTEGER",
            "INSERT INTO lanes_polygons (fid, lane_fid, lane_group_fid, geom) VALUES (?, ?, ?, ?)",
            lanes,
        )
        _add_layer(
            "road_segments",
            "POLYGON",
            "road_segment_fid TEXT",
            "INSERT INTO road_segments (fid, road_segment_fid, geom) VALUES (?, ?, ?)",
            [(1, "10", geom.box(lon0, lat0, lon0 + d, lat0 + d))],
        )
        _add_layer(
            "intersections",
            "POLYGON",
            "intersection_fid TEXT",
            "INSERT INTO intersections (fid, intersection_fid, geom) VALUES (?, ?, ?)",
            intersections,
        )
        _add_layer(
            "carpark_areas",
            "POLYGON",
            "carpark_fid TEXT",
            "INSERT INTO carpark_areas (fid, carpark_fid, geom) VALUES (?, ?, ?)",
            carparks,
        )
        _add_layer(
            "generic_drivable_areas",
            "POLYGON",
            "drivable_fid TEXT",
            "INSERT INTO generic_drivable_areas (fid, drivable_fid, geom) VALUES (?, ?, ?)",
            generic_drivable,
        )
        _add_layer(
            "baseline_paths",
            "LINESTRING",
            "path_fid TEXT, lane_fid INTEGER",
            "INSERT INTO baseline_paths (fid, path_fid, lane_fid, geom) VALUES (?, ?, ?, ?)",
            baselines,
        )
        cur.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        cur.execute("INSERT INTO meta VALUES ('projectedCoordSystem', 'EPSG:32611')")
        conn.commit()
    finally:
        conn.close()
    return path


class _DummyLeaf:
    def __init__(self, x: Any, y: Any = 1, items: Any = None) -> None:
        self.x = x
        self.y = y
        self.items = items


class _DummyParent:
    def __init__(self, child: Any, flag: bool = False, extra: Any = None) -> None:
        self.child = child
        self.flag = flag
        self.extra = extra


class _InterpTarget:
    def __init__(self, a: Any, b: Any, extra: Any = None) -> None:
        self.a = a
        self.b = b
        self.extra = extra


_EXPLODE_CALLS: List[int] = []


class _ExplodingTarget:
    def __init__(self, msg: str = "boom", child: Any = None) -> None:
        _EXPLODE_CALLS.append(1)
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# Track 1: MetricFileCallback parallel I/O & columnar buffer
# ---------------------------------------------------------------------------


def test_metric_file_callback_parallel_matches_sequential(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _write_temp_files(src_dir: pathlib.Path) -> None:
        src_dir.mkdir(parents=True, exist_ok=True)
        for s_idx in range(20):
            records: List[Dict[str, Any]] = []
            for m_idx, m_name in enumerate(("metric_alpha", "metric_beta")):
                stat = MetricStatistics(
                    metric_computator=m_name,
                    name=m_name,
                    statistics=[
                        Statistic(
                            name=f"{m_name}_max",
                            unit="meters",
                            value=float(s_idx + 0.25 * m_idx),
                            type=MetricStatisticsType.MAX,
                        ),
                        Statistic(
                            name=f"{m_name}_flag",
                            unit="boolean",
                            value=(s_idx % 2 == 0),
                            type=MetricStatisticsType.BOOLEAN,
                        ),
                    ],
                    time_series=TimeSeries(
                        unit="meters",
                        time_stamps=[0, 100000, 200000],
                        values=[0.0, float(s_idx), float(s_idx + 1)],
                    ),
                    metric_category="Planning",
                    metric_score=0.5 + 0.02 * s_idx,
                )
                records.append(
                    construct_dataframe(
                        log_name=f"log_{s_idx % 2}",
                        scenario_name=f"scen_{s_idx}",
                        scenario_type="starting_straight_traffic_light_intersection_traversal",
                        planner_name="idm_planner",
                        metric_statistics=stat,
                    )
                )
            with (src_dir / f"scen_{s_idx}.pickle.temp").open("wb") as fp:
                pickle.dump(records, fp)

    seq_src = tmp_path / "seq_in"
    seq_out = tmp_path / "seq_out"
    par_src = tmp_path / "par_in"
    par_out = tmp_path / "par_out"
    _write_temp_files(seq_src)
    _write_temp_files(par_src)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    MetricFileCallback(str(seq_out), [str(seq_src)], delete_scenario_metric_files=True).on_run_simulation_end()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    MetricFileCallback(str(par_out), [str(par_src)], delete_scenario_metric_files=True).on_run_simulation_end()

    assert list(seq_src.glob("*.pickle.temp")) == []
    assert list(par_src.glob("*.pickle.temp")) == []

    seq_parquets = sorted(p.name for p in seq_out.glob("*.parquet"))
    par_parquets = sorted(p.name for p in par_out.glob("*.parquet"))
    assert seq_parquets == par_parquets == ["metric_alpha.parquet", "metric_beta.parquet"]

    for fname in seq_parquets:
        df_seq = MetricStatisticsDataFrame.load_parquet(seq_out / fname).metric_statistics_dataframe
        df_par = MetricStatisticsDataFrame.load_parquet(par_out / fname).metric_statistics_dataframe
        df_seq = df_seq.sort_values(["scenario_name", "metric_statistics_name"]).reset_index(drop=True)
        df_par = df_par.sort_values(["scenario_name", "metric_statistics_name"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(df_seq, df_par, check_like=True)


def test_columnar_metric_buffer_mixed_dtypes() -> None:
    buf = _ColumnarMetricBuffer()
    rows = [
        {"a": [1], "b": [1.5], "c": [True], "d": ["x"]},
        {"a": [2], "b": [np.nan], "c": [False], "d": [None]},
        {"a": [3], "b": [2.5], "c": [True], "d": ["y"]},
    ]
    for r in rows:
        buf.append_row(r)
    out = buf.to_dataframe()
    ref = pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)
    pd.testing.assert_frame_equal(out, ref)

    assert _resolve_concat_column_dtype({int: 1, float: 1.5}, False) == np.dtype("float64")
    assert _resolve_concat_column_dtype({bool: True, str: "x"}, False) == np.dtype("object")
    assert _resolve_concat_column_dtype({int: 1}, True) == np.dtype("float64")


# ---------------------------------------------------------------------------
# Track 2: Lazy SQLite + in-memory R-tree GPKG map loader
# ---------------------------------------------------------------------------


def test_lazy_gpkg_backend_parity_and_nearest_expansion(tmp_path: pathlib.Path) -> None:
    clear_lazy_gpkg_caches()
    gpkg = _build_synthetic_gpkg(tmp_path / "synthetic_map.gpkg")
    utm_crs = "EPSG:32611"

    def _load_full_gdf(layer_name: str) -> gpd.GeoDataFrame:
        if layer_name == "drivable_area":
            parts = [
                gpd.read_file(str(gpkg), layer=ln).to_crs(utm_crs)
                for ln in ("road_segments", "intersections", "generic_drivable_areas", "carpark_areas")
            ]
            return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=utm_crs)
        return gpd.read_file(str(gpkg), layer=layer_name).to_crs(utm_crs)

    class _FakeMapsDb:
        def load_vector_layer(self, location: str, layer_name: str) -> gpd.GeoDataFrame:
            return _load_full_gdf(layer_name)

    def _file_ident(path_str: str) -> tuple[Any, ...]:
        st = pathlib.Path(path_str).stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, None, None)

    backend = get_lazy_gpkg_backend(str(gpkg), _FakeMapsDb(), "synthetic", _file_ident, {})
    assert backend is not None

    lanes_lazy = backend.get_layer("lanes_polygons")
    assert isinstance(lanes_lazy, _LazyGpkgLayer)
    lanes_ref = _load_full_gdf("lanes_polygons")
    assert len(lanes_lazy) == len(lanes_ref) == 3

    # Exact geometry parity (0-ULP or sub-nanometer match with geopandas reprojection)
    for pos, row in lanes_ref.iterrows():
        lazy_g = lanes_lazy.get_geom_by_pos(int(pos))
        assert lazy_g.equals_exact(row.geometry, tolerance=1e-11)

    # Point containment inside lane 101 and outside all lanes
    c0 = lanes_ref.geometry.iloc[0].centroid
    assert lanes_lazy.is_in_xy(c0.x, c0.y) is True
    assert lanes_lazy.containing_fids_xy(c0.x, c0.y) == ["1"]
    assert lanes_lazy.containing_col_strs_xy(c0.x, c0.y, "lane_fid") == ["101"]
    assert lanes_lazy.is_in_xy(c0.x + 5000.0, c0.y + 5000.0) is False

    # Nearest query including far-away point (tests expanding R-tree window!)
    for test_pt in (
        geom.Point(c0.x, c0.y),
        geom.Point(c0.x + 80.0, c0.y + 10.0),
        geom.Point(c0.x + 2500.0, c0.y - 1800.0),
    ):
        fid_got, dist_got = lanes_lazy.nearest_fid_dist_xy(test_pt.x, test_pt.y)
        dists_ref = [float(g.distance(test_pt)) for g in lanes_ref.geometry]
        min_idx = int(np.argmin(dists_ref))
        assert fid_got == str(min_idx + 1)
        assert math.isclose(dist_got, dists_ref[min_idx], rel_tol=1e-12, abs_tol=1e-11)

    # Drivable area union layer across all 4 sublayers
    driv_lazy = backend.get_layer("drivable_area")
    assert isinstance(driv_lazy, _LazyDrivableAreaLayer)
    driv_ref = _load_full_gdf("drivable_area")
    assert len(driv_lazy) == len(driv_ref) == 4
    pts_batch = [g.centroid for g in driv_ref.geometry] + [geom.Point(c0.x + 900.0, c0.y + 900.0)]
    got_batch = driv_lazy.distances_batch_xy(pts_batch)
    ref_batch = np.array([min(float(g.distance(p)) for g in driv_ref.geometry) for p in pts_batch])
    np.testing.assert_allclose(got_batch, ref_batch, rtol=1e-12, atol=1e-11)

    # Polyline lookup & .to_gdf() fallback
    bl_lazy = backend.get_layer("baseline_paths")
    assert isinstance(bl_lazy, _LazyGpkgLayer)
    res = bl_lazy.get_polyline_fid_geom("lane_fid", 102)
    assert res is not None
    assert str(res[0]) == "2"
    assert len(bl_lazy.to_gdf()) == 2
    clear_lazy_gpkg_caches()


# ---------------------------------------------------------------------------
# Track 3: Fast Hydra instantiation plans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("convert_mode", ["none", "partial", "object", "all"])
def test_hydra_fast_instantiate_parity(convert_mode: str) -> None:
    leaf_target = f"{__name__}._DummyLeaf"
    parent_target = f"{__name__}._DummyParent"
    cfg = OmegaConf.create(
        {
            "_target_": parent_target,
            "_convert_": convert_mode,
            "flag": True,
            "child": {
                "_target_": leaf_target,
                "_convert_": convert_mode,
                "x": 42,
                "items": [1, 2, {"k": "v"}] if convert_mode == "all" else [1, 2, 3],
            },
        }
    )

    ref = instantiate(cfg, extra="hello")
    plan = compile_instantiate_plan(cfg)
    assert plan is not None
    got_plan = plan(extra="hello")
    got_direct = fast_instantiate(cfg, extra="hello")

    for got in (got_plan, got_direct):
        assert type(got) is type(ref)
        assert got.flag == ref.flag
        assert got.extra == ref.extra
        assert type(got.child) is type(ref.child)
        assert got.child.x == ref.child.x
        assert type(got.child.items) is type(ref.child.items)
        if convert_mode == "none":
            assert isinstance(got.child.items, ListConfig)
        else:
            assert type(got.child.items) is list
        assert list(got.child.items) == list(ref.child.items)
        assert got.child is not ref.child

    # Ensure each compiled plan invocation allocates fresh nested instances
    got_plan2 = plan(extra="world")
    assert got_plan2 is not got_plan
    assert got_plan2.child is not got_plan.child
    assert got_plan2.extra == "world"

    # Non-target nested dict under _convert_='none' must fall back cleanly to preserve DictConfig
    cfg_nested_dict = OmegaConf.create(
        {
            "_target_": leaf_target,
            "_convert_": "none",
            "x": {"nested": 1},
        }
    )
    assert compile_instantiate_plan(cfg_nested_dict) is None
    got_fallback = fast_instantiate(cfg_nested_dict)
    ref_fallback = instantiate(cfg_nested_dict)
    assert type(got_fallback.x) is type(ref_fallback.x)
    assert got_fallback.x == ref_fallback.x


# ---------------------------------------------------------------------------
# Track 4 & 4b: C++20 kernels (red-light hits, polyline ops, pre_segs_cap, lazy_states)
# ---------------------------------------------------------------------------


def test_cpp_red_light_hits_and_corridor_intersects() -> None:
    cpp = get_fast_sim_cpp()
    assert cpp is not None

    # Curved UTM path with 80 segments
    t = np.linspace(0.0, 40.0, 81, dtype=np.float64)
    ox, oy = 664000.0, 3997000.0
    xs = ox + t
    ys = oy + 3.0 * np.sin(0.15 * t)
    xy = np.ascontiguousarray(np.column_stack([xs, ys]), dtype=np.float64)
    ds = np.hypot(np.diff(xs), np.diff(ys))
    prog = np.ascontiguousarray(np.concatenate([[0.0], np.cumsum(ds)]), dtype=np.float64)
    hw = 1.15

    pre_cap = cpp.build_precomputed_path_segments_c(xy, hw)
    assert pre_cap is not None

    # 3 test polygons: clearly hitting mid-path, far disjoint, and tail-only hit
    poly_mid = geom.box(ox + 15.0, oy - 0.5, ox + 17.0, oy + 4.5)
    poly_far = geom.box(ox + 15.0, oy + 20.0, ox + 17.0, oy + 22.0)
    poly_tail = geom.box(ox + 34.0, oy - 4.0, ox + 36.0, oy + 4.0)

    for poly in (poly_mid, poly_far, poly_tail):
        hits_cap = cpp.build_red_light_path_hits_c(poly, pre_cap)
        assert hits_cap is not None
        for bp in (0.0, 10.0, 20.0, 30.0):
            # Reference via Shapely
            sub_pts = []
            for k in range(len(prog)):
                if prog[k] >= bp:
                    sub_pts.append((float(xs[k]), float(ys[k])))
            if len(sub_pts) < 2:
                continue
            ref_hit = geom.LineString(sub_pts).buffer(hw, cap_style=2).intersects(poly)

            for em in (0, 1):
                rc_direct = cpp.corridor_path_intersects_geom_c(
                    prog, xy, bp, float(prog[-1]), hw, pre_cap, poly, em, 0
                )
                rc_hits = cpp.corridor_path_intersects_geom_c(
                    prog, xy, bp, float(prog[-1]), hw, pre_cap, hits_cap, em, 0
                )
                assert rc_direct in (0, 1), f"Unexpected inconclusive direct result for em={em}, bp={bp}"
                assert rc_hits in (0, 1), f"ExactGeomPathHits capsule was not evaluated (rc_hits={rc_hits})"
                assert rc_direct == int(ref_hit)
                assert rc_hits == int(ref_hit)


def test_cpp_algo_polyline_interpolate_and_nearest_pose() -> None:
    ox, oy = 664100.0, 3997200.0
    pts = [(ox, oy), (ox + 10.0, oy), (ox + 10.0, oy + 12.0), (ox + 25.0, oy + 12.0)]
    ls = geom.LineString(pts)
    idx = build_algo_polyline_index(np.asarray(pts, dtype=np.float64))
    assert idx is not None

    # Test positive, zero, beyond-end, and negative arc_length (GEOS measures from end)
    for d in (-5.0, -0.2, 0.0, 3.7, 10.0, 15.5, ls.length, ls.length + 10.0):
        ref_pt = ls.interpolate(d)
        got_xy = algo_polyline_index_interpolate_xy(idx, d)
        assert got_xy is not None
        assert math.isclose(got_xy[0], ref_pt.x, rel_tol=0.0, abs_tol=1e-11)
        assert math.isclose(got_xy[1], ref_pt.y, rel_tol=0.0, abs_tol=1e-11)

    for qx, qy in ((ox + 4.0, oy + 2.0), (ox + 11.5, oy + 6.0), (ox + 20.0, oy + 10.0)):
        got_pose = algo_polyline_index_nearest_pose(idx, qx, qy)
        assert got_pose is not None
        d_ref = ls.project(geom.Point(qx, qy))
        pt_ref = ls.interpolate(d_ref)
        assert math.isclose(got_pose[0], pt_ref.x, rel_tol=0.0, abs_tol=1e-11)
        assert math.isclose(got_pose[1], pt_ref.y, rel_tol=0.0, abs_tol=1e-11)


def test_cpp_corridor_nearest_with_pre_segs_cap_and_lazy_states(monkeypatch: pytest.MonkeyPatch) -> None:
    cpp = get_fast_sim_cpp()
    assert cpp is not None

    # Long curved path (>64 segments) to exercise multi-block AABB pruning in C++
    ox, oy = 664000.0, 3997000.0
    n_pts = 120
    s = np.linspace(0.0, 60.0, n_pts, dtype=np.float64)
    se2_list = [
        StateSE2(ox + float(v), oy + 4.0 * math.sin(0.08 * float(v)), math.atan(0.32 * math.cos(0.08 * float(v))))
        for v in s
    ]

    # Verify fast lazy_states path matches vanilla eager path
    monkeypatch.setenv("NUPLAN_FAST", "0")
    p_eager = create_path_from_se2(se2_list)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    p_lazy = create_path_from_se2(se2_list)
    assert math.isclose(p_eager.get_end_progress(), p_lazy.get_end_progress(), rel_tol=0.0, abs_tol=1e-13)
    for q in (0.0, 12.3, 35.7, p_eager.get_end_progress()):
        st_e = p_eager.get_state_at_progress(q)
        st_l = p_lazy.get_state_at_progress(q)
        assert math.isclose(st_e.x, st_l.x, rel_tol=0.0, abs_tol=1e-13)
        assert math.isclose(st_e.y, st_l.y, rel_tol=0.0, abs_tol=1e-13)
        assert math.isclose(st_e.heading, st_l.heading, rel_tol=0.0, abs_tol=1e-13)
    assert len(p_lazy.get_sampled_path()) == len(p_eager.get_sampled_path())

    # Verify corridor_query_nearest_path_exact_c bit-exact parity with & without pre_segs_cap
    with math_mode("math_exact"):
        occ = STRTreeOccupancyMap({})
        self_box = OrientedBox(se2_list[0], length=4.5, width=2.0, height=1.5)
        lead_box = OrientedBox(se2_list[70], length=4.5, width=2.0, height=1.5)
        far_box = OrientedBox(StateSE2(ox + 10.0, oy + 30.0, 0.0), length=4.5, width=2.0, height=1.5)
        occ._fast_upsert_box("self_agent", self_box)
        occ._fast_upsert_box("lead_agent", lead_box)
        occ._fast_upsert_box("far_agent", far_box)

        fidx = occ._fast_index
        assert fidx is not None
        fidx._sync_mode(2)
        hw = 1.0
        pre_cap = cpp.build_precomputed_path_segments_c(p_lazy._xy_arr, hw)
        res_no_pre = cpp.corridor_query_nearest_path_exact_c(
            p_lazy._progress_arr,
            p_lazy._xy_arr,
            0.0,
            hw,
            len(fidx.ids),
            fidx.id_to_slot["self_agent"],
            fidx._cpp_state,
            fidx.get_exact_cache_cap(cpp),
        )
        res_with_pre = cpp.corridor_query_nearest_path_exact_c(
            p_lazy._progress_arr,
            p_lazy._xy_arr,
            0.0,
            hw,
            len(fidx.ids),
            fidx.id_to_slot["self_agent"],
            fidx._cpp_state,
            fidx.get_exact_cache_cap(cpp),
            pre_cap,
        )
        assert res_no_pre is not None and res_with_pre is not None
        assert res_no_pre[0] == res_with_pre[0] == "lead_agent"
        assert res_no_pre[2] == res_with_pre[2]


# ---------------------------------------------------------------------------
# Round-2 Audit Regression Tests (Majors 1-4 & Minors M1-M8)
# ---------------------------------------------------------------------------


def test_sqlite_uri_cross_platform_special_chars_and_double_slash(tmp_path: pathlib.Path) -> None:
    # Unit checks for POSIX & simulated Windows paths (drive, extended \\?\, UNC)
    assert build_sqlite_ro_uri("//tmp/a#b?c%20d.db", immutable=True, _is_windows=False) == (
        "file:/tmp/a%23b%3Fc%2520d.db?mode=ro&immutable=1"
    )
    assert build_sqlite_ro_uri(r"C:\dir\a#b?c%20d.db", immutable=False, _is_windows=True) == (
        "file:///C:/dir/a%23b%3Fc%2520d.db?mode=ro"
    )
    assert build_sqlite_ro_uri(r"\\?\C:\dir\map.gpkg", immutable=True, _is_windows=True) == (
        "file:///C:/dir/map.gpkg?mode=ro&immutable=1"
    )
    assert build_sqlite_ro_uri(r"\\?\UNC\srv\share\a#b.gpkg", immutable=False, _is_windows=True) == (
        "file://srv/share/a%23b.gpkg?mode=ro"
    )
    assert build_sqlite_ro_uri(r"\\srv\share\sub\a?b.gpkg", immutable=True, _is_windows=True) == (
        "file://srv/share/sub/a%3Fb.gpkg?mode=ro&immutable=1"
    )

    # Real filesystem check with #, ?, %20 in path + POSIX leading double-slash
    special_dir = tmp_path / "dir#1?q=2%20space"
    special_dir.mkdir(parents=True)
    gpkg = _build_synthetic_gpkg(special_dir / "map#v1?ok%20.gpkg")
    clear_lazy_gpkg_caches()
    clear_ro_connection_caches()

    assert fast_read_gpkg_projection(str(gpkg)) == "EPSG:32611"
    assert fast_read_gpkg_projection("/" + str(gpkg)) == "EPSG:32611"

    conn_special = open_cached_ro_connection(str(gpkg))
    assert conn_special is not None
    assert conn_special.execute("SELECT COUNT(*) FROM lanes_polygons").fetchone()[0] == 3
    conn_dbl = open_cached_ro_connection("/" + str(gpkg))
    assert conn_dbl is not None
    assert conn_dbl.execute("SELECT COUNT(*) FROM lanes_polygons").fetchone()[0] == 3

    def _file_ident(path_str: str) -> tuple[Any, ...]:
        st = pathlib.Path(path_str).stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, None, None)

    backend = get_lazy_gpkg_backend(str(gpkg), None, "special", _file_ident, {})
    assert backend is not None
    lanes = backend.get_layer("lanes_polygons")
    assert isinstance(lanes, _LazyGpkgLayer)
    assert len(lanes) == 3

    clear_ro_connection_caches()
    clear_lazy_gpkg_caches()


def test_lazy_gpkg_no_ref_cycle_and_closes_handles_under_gc_disable(tmp_path: pathlib.Path) -> None:
    clear_lazy_gpkg_caches()
    gpkg = _build_synthetic_gpkg(tmp_path / "cycle_test.gpkg")

    def _file_ident(path_str: str) -> tuple[Any, ...]:
        st = pathlib.Path(path_str).stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, None, None)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        backend = get_lazy_gpkg_backend(str(gpkg), None, "cycle", _file_ident, {})
        assert backend is not None
        lanes = backend.get_layer("lanes_polygons")
        assert isinstance(lanes, _LazyGpkgLayer)
        g0 = lanes.get_geom_by_pos(0)
        assert lanes.is_in_xy(g0.centroid.x, g0.centroid.y) is True
        assert len(backend._open_conns) >= 1

        ref_backend = weakref.ref(backend)
        ref_lanes = weakref.ref(lanes)
        del lanes
        del backend
        clear_lazy_gpkg_caches()
        # With no reference cycle, CPython refcounting reclaims both immediately even with gc disabled.
        assert ref_lanes() is None
        assert ref_backend() is None
        gpkg.unlink()
        assert not gpkg.exists()
    finally:
        if was_enabled:
            gc.enable()


def test_lazy_gpkg_multithreaded_rtree_and_fork_safety(tmp_path: pathlib.Path) -> None:
    clear_lazy_gpkg_caches()
    gpkg = _build_synthetic_gpkg(tmp_path / "mt_test.gpkg")
    utm_crs = "EPSG:32611"
    lanes_ref = gpd.read_file(str(gpkg), layer="lanes_polygons").to_crs(utm_crs)
    c0 = lanes_ref.geometry.iloc[0].centroid

    def _file_ident(path_str: str) -> tuple[Any, ...]:
        st = pathlib.Path(path_str).stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, None, None)

    backend = get_lazy_gpkg_backend(str(gpkg), None, "mt", _file_ident, {})
    assert backend is not None
    lanes = backend.get_layer("lanes_polygons")
    assert isinstance(lanes, _LazyGpkgLayer)

    # 8 threads simultaneously trigger first-time _ensure_rtree(), pyproj, and shapely.prepare()
    barrier = threading.Barrier(8)

    def _worker(_idx: int) -> tuple[Any, Any]:
        barrier.wait()
        hit = lanes.is_in_xy(c0.x, c0.y)
        fids = lanes.containing_fids_xy(c0.x, c0.y)
        return hit, fids

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_worker, range(8)))
    for hit, fids in results:
        assert hit is True
        assert fids == ["1"]

    # M3: __contains__ and __iter__ on _LazyGpkgLayerBase
    class _FakeMapsDb:
        def load_vector_layer(self, location: str, layer_name: str) -> gpd.GeoDataFrame:
            return gpd.read_file(str(gpkg), layer=layer_name).to_crs(utm_crs)

    backend._maps_db = _FakeMapsDb()
    assert "lane_fid" in lanes
    assert list(lanes) == list(lanes_ref)

    # POSIX fork() safety: parent has open SQLite connection before fork; child must work cleanly
    if hasattr(os, "fork"):
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(r_fd)
                ok = lanes.is_in_xy(c0.x, c0.y) is True
                os.write(w_fd, b"1" if ok else b"0")
            finally:
                os.close(w_fd)
                os._exit(0)
        else:
            os.close(w_fd)
            out = os.read(r_fd, 4)
            os.close(r_fd)
            _, status = os.waitpid(pid, 0)
            assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
            assert out == b"1"
            # Parent also reopens seamlessly after pre-fork close
            assert lanes.is_in_xy(c0.x, c0.y) is True

    clear_lazy_gpkg_caches()


def test_lazy_gpkg_high_latitude_and_empty_layer_exception(tmp_path: pathlib.Path) -> None:
    clear_lazy_gpkg_caches()
    # Build a synthetic GPKG at 80°N (EPSG:32633) with a 1-row polygon layer AND a 0-row empty layer
    path = tmp_path / "high_lat_empty.gpkg"
    lon0, lat0 = 15.0, 80.0
    poly = geom.box(lon0, lat0, lon0 + 0.05, lat0 + 0.02)
    conn = sqlite3.connect(str(path))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA application_id = 1196444487")
        cur.execute("PRAGMA user_version = 10200")
        cur.executescript(
            """
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL, description TEXT
            );
            INSERT INTO gpkg_spatial_ref_sys VALUES ('WGS 84', 4326, 'EPSG', 4326, 'GEOGCS["WGS 84"]', NULL);
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL DEFAULT 'features',
                identifier TEXT UNIQUE, description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER
            );
            CREATE TABLE gpkg_geometry_columns (
                table_name TEXT NOT NULL PRIMARY KEY, column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL
            );
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            INSERT INTO meta VALUES ('projectedCoordSystem', 'EPSG:32633');
            CREATE TABLE lanes_polygons (fid INTEGER PRIMARY KEY, lane_fid TEXT, geom BLOB);
            INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id)
                VALUES ('lanes_polygons', 'features', 'lanes_polygons', 15.0, 80.0, 15.05, 80.02, 4326);
            INSERT INTO gpkg_geometry_columns VALUES ('lanes_polygons', 'geom', 'POLYGON', 4326, 0, 0);
            CREATE VIRTUAL TABLE rtree_lanes_polygons_geom USING rtree(id, minx, maxx, miny, maxy);
            CREATE TABLE empty_layer (fid INTEGER PRIMARY KEY, geom BLOB);
            INSERT INTO gpkg_contents (table_name, data_type, identifier, srs_id)
                VALUES ('empty_layer', 'features', 'empty_layer', 4326);
            INSERT INTO gpkg_geometry_columns VALUES ('empty_layer', 'geom', 'POLYGON', 4326, 0, 0);
            CREATE VIRTUAL TABLE rtree_empty_layer_geom USING rtree(id, minx, maxx, miny, maxy);
            """
        )
        cur.execute("INSERT INTO lanes_polygons VALUES (1, '101', ?)", (_make_gpkg_wkb(poly),))
        minx, miny, maxx, maxy = poly.bounds
        cur.execute("INSERT INTO rtree_lanes_polygons_geom VALUES (1, ?, ?, ?, ?)", (minx, maxx, miny, maxy))
        conn.commit()
    finally:
        conn.close()

    utm_crs = "EPSG:32633"

    class _FakeMapsDb:
        def load_vector_layer(self, location: str, layer_name: str) -> gpd.GeoDataFrame:
            gdf = gpd.read_file(str(path), layer=layer_name).to_crs(utm_crs)
            gdf["fid"] = gdf.index.astype(str)
            return gdf

    def _file_ident(path_str: str) -> tuple[Any, ...]:
        st = pathlib.Path(path_str).stat()
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, None, None)

    backend = get_lazy_gpkg_backend(str(path), _FakeMapsDb(), "high_lat", _file_ident, {})
    assert backend is not None
    # M4: at 80°N, unsafe linear affine must be disabled so exact pyproj inverse is used
    assert backend._affine_inv is None
    lanes = backend.get_layer("lanes_polygons")
    assert isinstance(lanes, _LazyGpkgLayer)
    ref_gdf = _FakeMapsDb().load_vector_layer("high_lat", "lanes_polygons")
    c = ref_gdf.geometry.iloc[0].centroid
    assert lanes.is_in_xy(c.x, c.y) is True

    # M5: 0-row empty layer must raise ValueError (not IndexError)
    empty_lazy = backend.get_layer("empty_layer")
    assert isinstance(empty_lazy, _LazyGpkgLayer)
    with pytest.raises(ValueError):
        fast_distance_to_nearest_map_object(Point2D(c.x, c.y), empty_lazy)
    clear_lazy_gpkg_caches()


def test_hydra_fast_edge_cases_overrides_interpolations_and_single_call_on_error() -> None:
    leaf_target = f"{__name__}._DummyLeaf"
    parent_target = f"{__name__}._DummyParent"
    interp_target = f"{__name__}._InterpTarget"
    explode_target = f"{__name__}._ExplodingTarget"

    # (a) Default (omitted _convert_) preserves ListConfig
    cfg_default = OmegaConf.create({"_target_": leaf_target, "x": 1, "items": [10, 20]})
    ref_def = instantiate(cfg_default)
    plan_def = compile_instantiate_plan(cfg_default)
    assert plan_def is not None
    for got in (plan_def(), fast_instantiate(cfg_default)):
        assert type(got.items) is type(ref_def.items) is ListConfig
        assert list(got.items) == [10, 20]

    # (b) Overrides with Hydra directives (_partial_, _recursive_, _convert_, _target_) & nested _target_
    cfg_base = OmegaConf.create({"_target_": parent_target, "child": {"_target_": leaf_target, "x": 1}})
    plan_base = compile_instantiate_plan(cfg_base)
    assert plan_base is not None

    partial_fn = fast_instantiate(cfg_base, _partial_=True)
    assert callable(partial_fn)
    assert isinstance(partial_fn(), _DummyParent)
    partial_plan = plan_base(_partial_=True)
    assert callable(partial_plan)
    assert isinstance(partial_plan(), _DummyParent)

    non_rec = fast_instantiate(cfg_base, _recursive_=False)
    assert not isinstance(non_rec.child, _DummyLeaf)
    nested_ov = plan_base(child={"_target_": leaf_target, "x": 77})
    assert isinstance(nested_ov.child, _DummyLeaf) and nested_ov.child.x == 77
    cfg_retarget = OmegaConf.create({"_target_": parent_target, "x": 5})
    retarget = fast_instantiate(cfg_retarget, _target_=leaf_target)
    assert isinstance(retarget, _DummyLeaf) and retarget.x == 5

    # (c) Interpolation referencing overridden key must re-evaluate to new value
    cfg_interp = OmegaConf.create({"_target_": interp_target, "a": 1, "b": "${a}"})
    plan_interp = compile_instantiate_plan(cfg_interp)
    assert plan_interp is not None
    assert plan_interp().b == 1
    assert plan_interp(a=999).b == 999
    assert fast_instantiate(cfg_interp, a=999).b == 999
    # Unrelated override (not referenced by ${a}) stays fast and exact
    assert plan_interp(extra="ok").b == 1

    # (d) Constructor raising exception must be called strictly ONCE (no fallback double-invocation)
    cfg_exp = OmegaConf.create({"_target_": explode_target, "msg": "top_fail"})
    _EXPLODE_CALLS.clear()
    with pytest.raises(InstantiationException) as exc_info:
        fast_instantiate(cfg_exp)
    assert len(_EXPLODE_CALLS) == 1
    assert isinstance(exc_info.value.__cause__, ValueError)

    cfg_nested_exp = OmegaConf.create(
        {"_target_": parent_target, "child": {"_target_": explode_target, "msg": "nested_fail"}}
    )
    _EXPLODE_CALLS.clear()
    with pytest.raises(InstantiationException) as exc_nested:
        fast_instantiate(cfg_nested_exp)
    assert len(_EXPLODE_CALLS) == 1
    assert isinstance(exc_nested.value.__cause__, ValueError)


def test_columnar_buffer_bigint_no_cache_pollution_and_float32_sequence_preserved(tmp_path: pathlib.Path) -> None:
    # M1: big int + missing must NOT pollute int cache or lose precision in mixed int + big int + missing
    big = 1 << 70
    b_big = _ColumnarMetricBuffer()
    b_big.append_row({"x": [big]})
    b_big.append_row({"y": [1]})  # makes x missing on row 1
    df_big = b_big.to_dataframe()
    assert df_big["x"].dtype == np.dtype(object)
    assert df_big["x"].iloc[0] == big

    b_norm = _ColumnarMetricBuffer()
    b_norm.append_row({"x": [1]})
    b_norm.append_row({"y": [2]})
    df_norm = b_norm.to_dataframe()
    assert df_norm["x"].dtype == np.dtype("float64")

    b_mix = _ColumnarMetricBuffer()
    b_mix.append_row({"x": [1]})
    b_mix.append_row({"x": [big]})
    b_mix.append_row({"y": [3]})
    df_mix = b_mix.to_dataframe()
    assert df_mix["x"].dtype == np.dtype(object)
    assert df_mix["x"].iloc[1] == big

    # M8: float32 numpy arrays must keep float32 Parquet element type
    arr32 = np.array([1.25, 2.5], dtype=np.float32)
    norm32 = _normalize_fast_sequence(arr32)
    assert isinstance(norm32, np.ndarray) and norm32.dtype == np.float32
    buf = io.BytesIO()
    pd.DataFrame({"ts": [norm32]}).to_parquet(buf)
    buf.seek(0)
    schema = pq.read_schema(buf)
    assert "float" in str(schema.field("ts").type) and "double" not in str(schema.field("ts").type)

    # M2: MetricFileCallback must not delete temp files when a file fails to unpickle
    bad_dir = tmp_path / "corrupt_in"
    out_dir = tmp_path / "corrupt_out"
    bad_dir.mkdir()
    for i in range(18):
        p = bad_dir / f"f_{i}.pickle.temp"
        if i == 10:
            p.write_bytes(b"not-a-valid-pickle")
        else:
            p.write_bytes(pickle.dumps([]))
    with pytest.raises(Exception):
        MetricFileCallback(str(out_dir), [str(bad_dir)], delete_scenario_metric_files=True).on_run_simulation_end()
    assert len(list(bad_dir.glob("*.pickle.temp"))) == 18


def test_cpp_tl_direct_scan_case_variants_and_neg_zero_heading_preserved(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cpp = get_fast_sim_cpp()
    assert cpp is not None

    # M6: case-variant hex tokens [tok.lower(), tok.upper()] must match across scans 1, 2, and 3
    db_path = tmp_path / "tl_case.db"
    tok_bytes = bytes.fromhex("a1b2c3d4e5f60123456789abcdef0123")
    tok_lo = tok_bytes.hex().lower()
    tok_hi = tok_bytes.hex().upper()
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
            CREATE TABLE traffic_light_status (
                token BLOB PRIMARY KEY, lidar_pc_token BLOB, lane_connector_id INTEGER, status TEXT
            );
            """
        )
        conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (tok_bytes, 123456))
        conn.execute("INSERT INTO traffic_light_status VALUES (?, ?, ?, ?)", (b"\x01" * 16, tok_bytes, 99, "red"))
        conn.commit()
    finally:
        conn.close()

    status_tup = (
        TrafficLightStatusType.GREEN,
        TrafficLightStatusType.YELLOW,
        TrafficLightStatusType.RED,
        TrafficLightStatusType.UNKNOWN,
    )
    for _scan in range(3):
        res = cpp.fetch_traffic_light_status_c(
            str(db_path), [tok_lo, tok_hi], TrafficLightStatusData, status_tup
        )
        assert res is not None
        assert set(res.keys()) == {tok_lo, tok_hi}
        assert len(res[tok_lo]) == 1 and len(res[tok_hi]) == 1
        assert res[tok_lo][0].lane_connector_id == 99
        assert res[tok_hi][0].lane_connector_id == 99

    # M7: create_path_from_se2(lazy_states=True) preserves -0.0 sign bit in raw states while unwrapping to +0.0
    se2_neg0 = [StateSE2(0.0, 0.0, 0.0), StateSE2(1.0, 0.0, -0.0), StateSE2(2.0, 0.0, -0.0)]
    monkeypatch.setenv("NUPLAN_FAST", "0")
    p_eager = create_path_from_se2(se2_neg0)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    p_lazy = create_path_from_se2(se2_neg0)
    assert math.copysign(1.0, p_lazy.get_sampled_path()[1].heading) == math.copysign(
        1.0, p_eager.get_sampled_path()[1].heading
    ) == -1.0
    assert math.copysign(1.0, p_lazy._unwrapped_heading_list[1]) == 1.0
