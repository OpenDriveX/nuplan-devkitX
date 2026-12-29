"""Regression tests for formal implicit-invariant counterexamples fixed in nuplan-devkitX."""

from __future__ import annotations

import copy
import importlib.util
import math
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import DictConfig, ListConfig, OmegaConf
from omegaconf.nodes import AnyNode
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.geometry.base import CAP_STYLE

from nuplan._fast import _fast_sim_cpp as cpp
from nuplan._fast.arrow_nopandas import pa_any_col_from_seq, pa_const_str
from nuplan._fast.exact_math import exact_idm_solve
from nuplan._fast.external_eval import (
    _execute_fork_cow_batches,
    _write_standalone_external_pickles,
)
from nuplan._fast.fast_pdf import (
    _hex_to_rgb01,
    _read_aggregator_parquet_fast,
    _read_metric_parquet_fast_multi,
    render_metric_summary_fast_pdf,
)
from nuplan._fast.hydra_fast import _overrides_need_hydra, compile_instantiate_plan
from nuplan._fast.maps import fast_is_in_type, gdf_live_signature
from nuplan._fast.metric_handoff import (
    _ACTIVE_HANDOFF_DIRS,
    _PENDING_PA_TABLES,
    consume_pending_metric_handoff,
    is_metric_file_handoff_active,
    metric_file_handoff_context,
    submit_metric_file_tables,
)
from nuplan._fast.native_map_api import (
    _NativePolyMixin,
    clear_native_backed_map_api_cache,
    get_native_backed_map_api,
)
from nuplan._fast.occupancy_index import FastOccupancyIndex
from nuplan._fast.yaml_loader import enable_fast_yaml_loader
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.database.nuplan_db.nuplan_scenario_queries import (
    SensorDataSource,
    get_sensor_data_token_timestamp_from_db,
)
from nuplan.planning.script.builders.utils.utils_checkpoint import extract_last_checkpoint_from_experiment
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

_LIDAR_SOURCE = SensorDataSource("lidar_pc", "lidar", "lidar_token", "")


def _make_minimal_epsg4326_gpkg(base_dir: Path) -> tuple[Path, Path]:
    """Create a valid minimal EPSG:4326 NuPlan GeoPackage accepted by NativeCityMap."""
    helper_path = Path(__file__).resolve().parent / "test_bugfix_properties_ext.py"
    spec = importlib.util.spec_from_file_location("_test_bugfix_ext_helper", helper_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    gpkg_path, map_root, *_ = mod._write_epsg4326_gpkg(base_dir, closed_lc_geom=True)
    return gpkg_path, map_root


# ---------------------------------------------------------------------------
# 1. Corridor GEOS SIMPLIFY_FACTOR = 0.01 & quad_segs=16 chord-clipping
# ---------------------------------------------------------------------------
def test_corridor_prefilter_obb_defers_tiny_segment_geos_simplify() -> None:
    """Short segment <= 0.011*hw triggers GEOS SIMPLIFY_FACTOR=0.01; FastOccupancyIndex must match Shapely 100%."""
    hw = 1.15
    q_pts = np.array([[0.0, 0.0], [0.008, 0.0], [0.008, 0.008], [10.0, 0.008]], dtype=np.float64)
    geos_poly = LineString(q_pts).buffer(hw, cap_style=CAP_STYLE.flat)
    self_box = OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5)

    ext = np.asarray(geos_poly.exterior.coords, dtype=np.float64)
    # Test boundary probes all around the GEOS buffer exterior: never false-skip!
    for idx in range(0, len(ext), max(1, len(ext) // 16)):
        px, py = float(ext[idx, 0]), float(ext[idx, 1])
        probe_box = OrientedBox(StateSE2(px, py, 0.0), 0.04, 0.04, 1.0)
        occ = FastOccupancyIndex({"self": self_box.geometry, "probe": probe_box.geometry})
        occ.upsert_box("self", self_box)
        occ.upsert_box("probe", probe_box)
        expected_hit = geos_poly.intersects(probe_box.geometry)
        res = occ.corridor_query_nearest("self", q_pts, hw, lambda: geos_poly, cpp, STRTreeOccupancyMap)
        assert (res is not None) == expected_hit


# ---------------------------------------------------------------------------
# 2. Exact ODE inflection roots (dt=100 double sign change) & C-API bounds
# ---------------------------------------------------------------------------
def test_exact_ode_const_accel_quartic_double_sign_change() -> None:
    """exact_idm_solve must track non-monotonic saturated acceleration accurately at large dt=100s."""
    # Setup where gap clamps and cubic sat_deriv crosses zero inside advance_const_accel
    x0, v0 = 0.0, 1.0
    x_lead, v_lead, l_r = 2.0, 10.0, 0.0
    tv, s0, ht, amax, dmax = 20.0, 2.0, 1.5, 1.5, 3.0
    dt = 100.0
    p_one, v_one = exact_idm_solve(x0, v0, x_lead, v_lead, l_r, tv, s0, ht, amax, dmax, dt)

    # Reference via fine exact subdivision (in nuPlan's IDM ODE, x_lead is held fixed over the step)
    p, v = x0, v0
    sub = 2000
    h = dt / sub
    for _ in range(sub):
        p, v = exact_idm_solve(p, v, x_lead, v_lead, l_r, tv, s0, ht, amax, dmax, h)
    assert abs(p_one - p) < 1e-6, f"drift={abs(p_one - p)}"
    assert abs(v_one - v) < 1e-6


def test_simple_planner_and_lqr_cpp_bounds_validation() -> None:
    """Negative n_steps/horizon, bad buffer shapes/itemsizes, and extreme dt must fail cleanly without UB."""
    with pytest.raises((ValueError, TypeError)):
        cpp.simple_planner_rollout_exact_c(0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, -1, 1.4, 3.0, 0.1)

    t_bad = np.array([0, 100000], dtype=np.int32)  # wrong itemsize
    t_ok = np.array([0, 100000], dtype=np.int64)
    lin = np.zeros((2, 8), dtype=np.float64)
    hdg = np.zeros(2, dtype=np.float64)
    for fn in (cpp.lqr_track_step_exact_c, cpp.lqr_track_step_algo_c):
        with pytest.raises(ValueError):
            fn(0, 0.0, 0.0, 0.0, 5.0, 0.0, t_bad, lin, hdg, 0.1, 2, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0)
        with pytest.raises(ValueError):
            fn(0, 0.0, 0.0, 0.0, 5.0, 0.0, t_ok, lin, hdg, 0.1, -1, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0)
        with pytest.raises(ValueError):
            fn(0, 0.0, 0.0, 0.0, 5.0, 0.0, t_ok, np.zeros((2, 4), dtype=np.float64), hdg, 0.1, 2, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0)
        # Huge dt > 9e12 must be rejected cleanly (no int64 overflow)
        with pytest.raises((ValueError, AssertionError)):
            fn(0, 0.0, 0.0, 0.0, 5.0, 0.0, t_ok, lin, hdg, 1e14, 2, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0)


def test_obb_exact_intersects_extreme_magnitude_no_overflow() -> None:
    """Disjoint OBBs at ~1.7e308 must return False, not overflow to NaN/True."""
    assert cpp.obb_exact_intersects_c(1.7e308, 0.0, 0.0, 2.0, 4.0, -1.7e308, 0.0, 0.0, 2.0, 4.0) is False
    assert cpp.obb_exact_intersects_c(1.7e308, 0.0, 0.0, 2.0, 4.0, 1.7e308, 0.0, 0.0, 2.0, 4.0) is True


# ---------------------------------------------------------------------------
# 3. SQLite mmap/pread parser, negative rowid, ALTER TABLE, quoted columns, 1035-page pread
# ---------------------------------------------------------------------------
def test_sqlite_fast_negative_rowid_and_alter_table_and_quoted_cols(tmp_path: Path) -> None:
    """Zero-copy SQLite reader handles negative rowid, ALTER TABLE ADD COLUMN, table-level PK, quoted 'check', and UNIQUE preceding PK."""
    db_path = tmp_path / "edge.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        '''CREATE TABLE lidar_pc (
            "check" TEXT UNIQUE,
            token BLOB,
            prev_token BLOB,
            next_token BLOB,
            ego_pose_token BLOB,
            lidar_token BLOB,
            scene_token BLOB,
            timestamp INTEGER,
            PRIMARY KEY (token)
        )'''
    )
    tok = bytes.fromhex("00112233445566778899aabbccddeeff")
    ep_tok = bytes.fromhex("ffeeddccbbaa99887766554433221100")
    conn.execute(
        'INSERT INTO lidar_pc(rowid, "check", token, prev_token, next_token, ego_pose_token, lidar_token, scene_token, timestamp) '
        'VALUES (?, ?, ?, NULL, NULL, ?, ?, ?, ?)',
        (-42, "ok", tok, ep_tok, tok, tok, 123456789),
    )
    conn.execute("ALTER TABLE lidar_pc ADD COLUMN extra_nullable TEXT")
    conn.commit()
    conn.close()

    ts = get_sensor_data_token_timestamp_from_db(str(db_path), _LIDAR_SOURCE, tok.hex())
    assert ts == 123456789


def test_sqlite_fast_overflow_index_1035_pages_pread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Large pread SQLite DB (>1035 pages) must not clobber index cache slot during lookup."""
    monkeypatch.setenv("NUPLAN_SQLITE_NO_MMAP", "1")
    db_path = tmp_path / "big_pread.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA page_size=4096;")
    conn.execute(
        """CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY,
            prev_token BLOB,
            next_token BLOB,
            ego_pose_token BLOB,
            lidar_token BLOB,
            scene_token BLOB,
            timestamp INTEGER,
            pad BLOB
        )"""
    )
    pad = b"X" * 3500
    rows = []
    target_tok = None
    for i in range(1150):
        t = i.to_bytes(16, "big")
        if i == 1100:
            target_tok = t
        rows.append((t, None, None, t, t, t, 1000000 + i, pad))
    conn.executemany("INSERT INTO lidar_pc VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()

    assert target_tok is not None
    ts = get_sensor_data_token_timestamp_from_db(str(db_path), _LIDAR_SOURCE, target_tok.hex())
    assert ts == 1001100


# ---------------------------------------------------------------------------
# 4. Maps, NativeMapAPI, Feature Builders, Metrics
# ---------------------------------------------------------------------------
def test_gdf_live_signature_catches_inplace_geometry_reassignment() -> None:
    """Under pandas 3.x CoW, gdf['geometry'] = ... keeps _mgr identity; gdf_live_signature must change."""
    p0 = Polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])
    p1 = Polygon([(20.0, 0.0), (24.0, 0.0), (24.0, 4.0), (20.0, 4.0)])
    df = gpd.GeoDataFrame({"fid": ["a"], "geometry": [p0]}).set_index("fid", drop=False)
    sig0 = gdf_live_signature(df)
    assert fast_is_in_type(2.0, 2.0, df) is True
    assert fast_is_in_type(22.0, 2.0, df) is False

    df["geometry"] = [p1]
    sig1 = gdf_live_signature(df)
    assert sig1 != sig0
    assert fast_is_in_type(2.0, 2.0, df) is False
    assert fast_is_in_type(22.0, 2.0, df) is True


def test_native_poly_mixin_multipolygon_has_no_exterior_xy() -> None:
    """MultiPolygon must not expose _native_exterior_xy (matches Shapely MultiPolygon raising AttributeError)."""
    mp = MultiPolygon(
        [
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(5, 5), (6, 5), (6, 6), (5, 6)]),
        ]
    )

    class _DummyPoly(_NativePolyMixin):
        def __init__(self) -> None:
            self._polygon_cache = mp
            self._cpp = SimpleNamespace(
                native_map_get_poly_rings_c=lambda _p, _f, _l: [
                    (np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=np.float64), []),
                    (np.array([[5, 5], [6, 5], [6, 6], [5, 6], [5, 5]], dtype=np.float64), []),
                ]
            )
            self._gpkg_path = "dummy"
            self._layer_code = 0
            self._fid_int = 1

    d = _DummyPoly()
    assert d._native_exterior_xy() is None


def test_native_map_api_cache_invalidates_on_file_stat_change(tmp_path: Path) -> None:
    """Replacing a valid GPKG file at the same path must invalidate get_native_backed_map_api cache."""
    gpkg, map_root = _make_minimal_epsg4326_gpkg(tmp_path / "m1")
    clear_native_backed_map_api_cache()
    m1 = get_native_backed_map_api(str(gpkg), str(map_root), "1.0", "synth-vegas-4326")
    m2 = get_native_backed_map_api(str(gpkg), str(map_root), "1.0", "synth-vegas-4326")
    assert m1 is m2

    # Bump mtime_ns on disk to simulate in-place file replacement
    st = os.stat(gpkg)
    os.utime(gpkg, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    m3 = get_native_backed_map_api(str(gpkg), str(map_root), "1.0", "synth-vegas-4326")
    assert m3 is not m1


def test_preload_native_city_maps_returns_false_on_invalid_file(tmp_path: Path) -> None:
    """preload_native_city_maps_c must return False (not True) when feature layer loading fails."""
    bad = tmp_path / "bad.gpkg"
    bad.write_bytes(b"not a sqlite file")
    assert cpp.preload_native_city_maps_c([str(bad)], 1, True) is False


def test_render_raster_raw_non_square_no_axis_swap(tmp_path: Path) -> None:
    """render_raster_raw_c on non-square (40, 80) raster must scale X by cols and Y by rows."""
    gpkg, _ = _make_minimal_epsg4326_gpkg(tmp_path / "raster_gpkg")
    # Ego at (0, 0, heading=0); 40 rows (ny in [-10, 10]) x 80 cols (nx in [-20, 20]).
    # Agent at world (4.0, -10.0) -> ego-local ex=4.0 (ny=4.0), ey=-10.0 (nx=+10.0).
    # With correct scale_px_x = cols/(xmax-xmin) = 80/40 = 2.0, nx=+10 maps to col (10 - (-20))*2 = 60 (> 50).
    # With the old swapped bug (40/40 = 1.0), it mapped to col 30 (< 40).
    boxes = np.array([[4.0, -10.0, 0.0, 2.0, 4.0]], dtype=np.float64)
    out = cpp.render_raster_raw_c(
        str(gpkg),
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        [],
        [],
        -20.0,
        20.0,
        -10.0,
        10.0,
        40,
        80,
        0.5,
        1,
        0.0,
        4,
        5,
        3,
        boxes,
        1,
    )
    assert out is not None
    # out is (40, 80, 4) float32; channel 1 is agents
    assert out.shape == (40, 80, 4)
    ys, xs = np.nonzero(out[:, :, 1] > 0)
    assert len(xs) > 0
    # Ego X (+10 in [-20, 20]) maps around col 60 (strictly > 40), NOT swapped to rows!
    assert np.mean(xs) > 50.0, f"Unexpected agent col mean={np.mean(xs)}"


def test_extract_vector_set_map_negative_max_elements_raises(tmp_path: Path) -> None:
    """Negative max_elements or max_points in extract_vector_set_map_c must raise ValueError cleanly."""
    gpkg, _ = _make_minimal_epsg4326_gpkg(tmp_path / "vsm_gpkg")
    with pytest.raises(ValueError):
        cpp.extract_vector_set_map_c(
            str(gpkg),
            0.0,
            0.0,
            0.0,
            50.0,
            ["LANE"],
            {"LANE": -1},
            {"LANE": 10},
            "linear",
            [],
            [],
            [],
            1,
        )


# ---------------------------------------------------------------------------
# 5. External Eval, Metric Handoff, OmegaConf/YAML/Hydra, Fast PDF, Arrow, Checkpoint
# ---------------------------------------------------------------------------
def test_external_eval_empty_batches_and_reversed_columns(tmp_path: Path) -> None:
    """_execute_fork_cow_batches([]) returns [] and _write_standalone_external_pickles ignores column order."""
    assert _execute_fork_cow_batches([], {}, False, False, {}, None, 2, True) == []

    # Reversed columns dict (still valid MetricStatisticsDataFrame schema)
    cols = {
        "time_series_values": [None],
        "time_series_timestamps": [None],
        "time_series_unit": [None],
        "metric_score_unit": ["boolean"],
        "metric_score": [1.0],
        "metric_category": ["Dynamics"],
        "metric_statistics_name": ["test_m"],
        "scenario_type": ["t0"],
        "scenario_name": ["s0"],
        "planner_name": ["p0"],
        "log_name": ["l0"],
        "s0_stat_value": [1.0],
        "s0_stat_unit": ["boolean"],
        "s0_stat_type": ["BOOLEAN"],
    }
    _write_standalone_external_pickles(tmp_path, {"test_m": pa.table(cols)}, [0], ["s0"], {})
    pkls = list(tmp_path.glob("*.pickle.temp"))
    assert len(pkls) == 1
    import pickle

    recs = pickle.loads(pkls[0].read_bytes())
    assert len(recs) == 1
    assert recs[0]["metric_statistics_name"] == "test_m"
    assert recs[0]["s0_stat_value"] == [1.0]
    assert recs[0]["s0_stat_unit"] == ["boolean"]
    assert recs[0]["s0_stat_type"] == "BOOLEAN"


def test_metric_handoff_pid_isolated_dict_keys(tmp_path: Path) -> None:
    """Handoff state is keyed by (os.getpid(), dir) so forked children never clobber parent state."""
    with metric_file_handoff_context([tmp_path]):
        key = (os.getpid(), os.path.realpath(str(tmp_path)))
        assert key in _ACTIVE_HANDOFF_DIRS
        assert is_metric_file_handoff_active(tmp_path) is True
        tbl = pa.table({"a": [1]})
        assert submit_metric_file_tables(tmp_path, {"m": tbl}) is True
        assert key in _PENDING_PA_TABLES
        pa_tabs, _recs = consume_pending_metric_handoff(tmp_path)
        assert "m" in pa_tabs


def test_yaml_loader_flags_cache_and_list_deepcopy_memo() -> None:
    """Fast DictConfig._set_item_impl invalidates _flags_cache and fast ListConfig.__deepcopy__ preserves memo sharing."""
    enable_fast_yaml_loader()
    cfg = OmegaConf.create({"a": 1})
    OmegaConf.set_readonly(cfg, True)
    _ = cfg._get_flag("readonly")  # populate _flags_cache
    OmegaConf.set_readonly(cfg, False)
    cfg["a"] = 2
    assert cfg["a"] == 2

    lst = OmegaConf.create([10, 20])
    node0 = lst._get_node(0)
    lst._content[1] = node0
    cloned = copy.deepcopy(lst)
    assert cloned._content[0] is cloned._content[1]
    assert cloned._content[0] is not node0


def test_hydra_fast_interpolation_and_missing_overrides_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """_overrides_need_hydra detects '${' and '???', and compile_instantiate_plan does not freeze ${oc.env:...}."""
    assert _overrides_need_hydra({"a": "${b}"}) is True
    assert _overrides_need_hydra({"a": "???"}) is True
    assert _overrides_need_hydra({"a": "123"}) is False

    monkeypatch.setenv("NUPLAN_TEST_DYNAMIC_ENV", "first")
    cfg = OmegaConf.create({"_target_": "builtins.dict", "v": "${oc.env:NUPLAN_TEST_DYNAMIC_ENV}"})
    assert compile_instantiate_plan(cfg) is None


def test_oc_re_parent_box_atomic_on_error_and_cycle() -> None:
    """oc_re_parent_box_c must not partially mutate on invalid child and must handle cyclic containers."""
    root = OmegaConf.create({"a": {"x": 1}, "b": 2})
    child_a = root._content["a"]
    sentinel_parent = OmegaConf.create({"sentinel": 0})
    child_a._set_parent(sentinel_parent)
    # Inject invalid non-Node value into root._content -> must return False with ZERO partial mutation!
    root._content["bad"] = object()
    ok = cpp.oc_re_parent_box_c(root, DictConfig, ListConfig, AnyNode)
    assert ok is False
    assert child_a._get_parent() is sentinel_parent

    # Remove bad entry, inject self-cycle -> must reject cycle cleanly without stack overflow or partial mutation!
    del root._content["bad"]
    root._content["self_loop"] = root
    ok2 = cpp.oc_re_parent_box_c(root, DictConfig, ListConfig, AnyNode)
    assert ok2 is False
    assert child_a._get_parent() is sentinel_parent

    # Removing cycle restores valid tree -> atomic re-parent succeeds!
    del root._content["self_loop"]
    ok3 = cpp.oc_re_parent_box_c(root, DictConfig, ListConfig, AnyNode)
    assert ok3 is True
    assert child_a._get_parent() is root


def test_fast_pdf_edge_cases_colors_neg_zero_multi_metric_and_guards(tmp_path: Path) -> None:
    """fast_pdf handles matplotlib named colors, -0.0, multi-metric parquet, non-finite/str scores, and zero args."""
    r, g, b = _hex_to_rgb01("orange")
    assert r > 0.9 and 0.5 < g < 0.8 and b < 0.1
    assert _hex_to_rgb01("#ZZZZZZ") == (0.216, 0.494, 0.722)

    mdir = tmp_path / "metrics"
    adir = tmp_path / "agg"
    mdir.mkdir()
    adir.mkdir()
    mpq = mdir / "multi.parquet"
    pq.write_table(
        pa.table(
            {
                "planner_name": ["P1", "P1"],
                "metric_statistics_name": ["metric_a", "metric_b"],
                "s_stat_value": [-0.0, 1.0],
                "s_stat_unit": ["meters", "meters"],
            }
        ),
        mpq,
    )
    entries = _read_metric_parquet_fast_multi(mpq)
    assert entries is not None
    names = {m for m, _ in entries}
    assert names == {"metric_a", "metric_b"}
    for m, pp in entries:
        if m == "metric_a":
            v0 = float(pp["P1"]["s"][1][0])
            assert v0 == 0.0 and not math.copysign(1.0, v0) < 0.0

    apq = adir / "agg.parquet"
    pq.write_table(
        pa.table(
            {
                "planner_name": ["P1", "P1"],
                "scenario_type": ["st1", "st1"],
                "num_scenarios": [None, None],
                "score": ["0.75", "inf"],
            }
        ),
        apq,
    )
    agg = _read_aggregator_parquet_fast(apq)
    assert agg is not None
    arr = agg[1]["P1"]["all"][1]
    assert arr[0] == pytest.approx(0.75)
    assert math.isnan(float(arr[1]))

    pdf_out = tmp_path / "out.pdf"
    assert render_metric_summary_fast_pdf(mdir, adir, pdf_out, num_bins=0) is False
    assert render_metric_summary_fast_pdf(mdir, adir, pdf_out, n_cols=0) is False
    assert render_metric_summary_fast_pdf(mdir, adir, pdf_out, color_choices=[]) is True
    assert pdf_out.is_file() and pdf_out.stat().st_size > 100


def test_arrow_nopandas_preserves_int64_precision_and_null_const_str() -> None:
    """pa_any_col_from_seq preserves int64 (2**53+1 with None and np.int64); pa_const_str(None) has string type."""
    big = (1 << 53) + 1
    str_t = pa.string()
    arr1 = pa_any_col_from_seq(pa, [big, None, -big], str_t)
    assert pa.types.is_int64(arr1.type)
    assert arr1.to_pylist() == [big, None, -big]

    arr2 = pa_any_col_from_seq(pa, [np.int64(big), np.int64(7)], str_t)
    assert pa.types.is_int64(arr2.type)
    assert arr2.to_pylist() == [big, 7]

    sarr = pa_const_str(pa, str_t, None, 3)
    assert pa.types.is_string(sarr.type) or pa.types.is_large_string(sarr.type)
    assert sarr.to_pylist() == [None, None, None]


def test_utils_checkpoint_ignores_unicode_superscript_digits(tmp_path: Path) -> None:
    """extract_last_checkpoint_from_experiment must ignore non-ASCII unicode digits like '²'."""
    exp_root = tmp_path / "exp"
    prev_dir = exp_root / "2025.01.01.00.00.00"
    cur_dir = exp_root / "2025.01.02.00.00.00"
    ckpt_dir = prev_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    cur_dir.mkdir(parents=True)
    (ckpt_dir / "epoch=².ckpt").write_bytes(b"bad")
    (ckpt_dir / "epoch=12.ckpt").write_bytes(b"good")
    best = extract_last_checkpoint_from_experiment(cur_dir, "%Y.%m.%d.%H.%M.%S")
    assert best is not None and best.name == "epoch=12.ckpt"


def test_corridor_prefilter_obb_endcap_safe_no_false_positives() -> None:
    """Short curved end-segments clipped by GEOS flat-cap must never get status=2 (skip GEOS)."""
    rng = np.random.default_rng(777)
    fp = fn = 0
    for _ in range(300):
        m = int(rng.integers(2, 7))
        hw = float(rng.uniform(0.3, 3.5))
        pts = np.zeros((m, 2), dtype=np.float64)
        for k in range(1, m):
            step = float(10.0 ** rng.uniform(-3.0, 1.3))
            ang = float(rng.uniform(-math.pi, math.pi))
            pts[k] = pts[k - 1] + [step * math.cos(ang), step * math.sin(ang)]
        q_poly = LineString(pts).buffer(hw, cap_style=CAP_STYLE.flat)
        minx, miny, maxx, maxy = q_poly.bounds if not q_poly.is_empty else (0.0, 0.0, 1.0, 1.0)
        n_cands = 12
        aabbs = np.empty((n_cands, 4), dtype=np.float64)
        kinds = np.zeros(n_cands, dtype=np.uint8)
        cx = np.zeros(n_cands)
        cy = np.zeros(n_cands)
        hx = np.zeros(n_cands)
        hy = np.zeros(n_cands)
        ux = np.zeros(n_cands)
        uy = np.zeros(n_cands)
        polylines: list[object] = [None] * n_cands
        ehw = np.zeros(n_cands, dtype=np.float64)
        geoms = []
        for i in range(n_cands):
            x0 = float(rng.uniform(minx - 2.0, maxx + 2.0))
            y0 = float(rng.uniform(miny - 2.0, maxy + 2.0))
            if i < 8:
                kinds[i] = 0
                h = float(rng.uniform(-math.pi, math.pi))
                length = float(rng.uniform(0.05, 4.0))
                width = float(rng.uniform(0.05, 2.5))
                g = OrientedBox(StateSE2(x0, y0, h), length, width, 1.5).geometry
                cx[i], cy[i] = x0, y0
                hx[i], hy[i] = 0.5 * length, 0.5 * width
                ux[i], uy[i] = math.cos(h), math.sin(h)
            else:
                kinds[i] = 1
                km = int(rng.integers(2, 6))
                p2 = np.zeros((km, 2), dtype=np.float64)
                p2[0] = [x0, y0]
                for j in range(1, km):
                    st = float(10.0 ** rng.uniform(-3.0, 1.1))
                    ag = float(rng.uniform(-math.pi, math.pi))
                    p2[j] = p2[j - 1] + [st * math.cos(ag), st * math.sin(ag)]
                chw = float(rng.uniform(0.2, 2.5))
                g = LineString(p2).buffer(chw, cap_style=CAP_STYLE.flat)
                polylines[i] = p2
                ehw[i] = chw
            aabbs[i] = g.bounds if not g.is_empty else (x0, y0, x0, y0)
            geoms.append(g)
        res = cpp.corridor_prefilter_obb(
            pts, hw, n_cands, aabbs, kinds, cx, cy, hx, hy, ux, uy, polylines, ehw, -1, 0.005
        )
        status = {int(i): int(s) for i, _d, s in res}
        for i in range(n_cands):
            st = status.get(i, 0)
            hit = bool(q_poly.intersects(geoms[i]))
            if st == 0 and hit:
                fn += 1
            elif st == 2 and not hit:
                fp += 1
    assert fn == 0 and fp == 0


def test_exact_ode_unclamped_double_sign_change_bernstein() -> None:
    """exact_idm_solve must isolate degree-8 unclamped saturation roots without step drift."""
    for args in (
        (0.0, 250.0, 15676.0, 100.0, 0.0, 20.0, 1.0, 17.67766952966369, 1.0, 2.0, 125.0),
        (0.0, 250.0, 15676.0, 60.0, 0.0, 20.0, 10.0, 17.67766952966369, 1.0, 2.0, 125.0),
    ):
        x1, v1 = exact_idm_solve(*args)
        x, v = args[0], args[1]
        h = args[-1] / 2000.0
        for _ in range(2000):
            x, v = exact_idm_solve(x, v, *args[2:-1], h)
        assert abs(x1 - x) < 1e-8
        assert abs(v1 - v) < 1e-8


def test_pandas_cow_scalar_mutations_invalidate_map_and_dispatch_caches() -> None:
    """Under pandas 3.x CoW, .at/.loc/.iloc scalar writes must invalidate both maps and NuPlanMap dispatch caches."""
    import gc
    import weakref

    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap

    p0 = Polygon([(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)])
    p1 = Polygon([(20.0, 0.0), (24.0, 0.0), (24.0, 4.0), (20.0, 4.0)])
    p2 = Polygon([(40.0, 0.0), (44.0, 0.0), (44.0, 4.0), (40.0, 4.0)])

    for mode in ("at", "loc", "iloc"):
        df = gpd.GeoDataFrame({"fid": ["a"], "geometry": [p0]}).set_index("fid", drop=False)
        assert fast_is_in_type(2.0, 2.0, df) is True
        if mode == "at":
            df.at["a", "geometry"] = p1
        elif mode == "loc":
            df.loc["a", "geometry"] = p1
        else:
            df.iloc[0, 1] = p1
        assert fast_is_in_type(2.0, 2.0, df) is False
        assert fast_is_in_type(22.0, 2.0, df) is True
        df.at["a", "geometry"] = p2
        assert fast_is_in_type(22.0, 2.0, df) is False
        assert fast_is_in_type(42.0, 2.0, df) is True
        wr = weakref.ref(df)
        del df
        gc.collect()
        assert wr() is None

    nm = NuPlanMap(SimpleNamespace(), "dummy")  # type: ignore[arg-type]
    nm._vector_map["lanes_polygons"] = gpd.GeoDataFrame({"fid": ["l0"], "geometry": [p0]}).set_index("fid", drop=False)
    assert nm.is_in_layer(Point2D(2.0, 2.0), SemanticMapLayer.LANE) is True
    nm._vector_map["lanes_polygons"].at["l0", "geometry"] = p1
    assert nm.is_in_layer(Point2D(2.0, 2.0), SemanticMapLayer.LANE) is False
    assert nm.is_in_layer(Point2D(22.0, 2.0), SemanticMapLayer.LANE) is True


def test_sqlite_integer_unsigned_and_sized_pk_not_rowid_alias(tmp_path: Path) -> None:
    """INTEGER UNSIGNED PRIMARY KEY and INTEGER(8) PRIMARY KEY are NOT SQLite rowid aliases."""
    tok = bytes.fromhex("0123456789abcdef0123456789abcdef")
    for idx, ddl in enumerate(("INTEGER UNSIGNED PRIMARY KEY", "INTEGER(8) PRIMARY KEY")):
        db = tmp_path / f"pk_{idx}.db"
        conn = sqlite3.connect(str(db))
        conn.execute(
            f"""CREATE TABLE lidar_pc (
                timestamp {ddl},
                token BLOB UNIQUE,
                prev_token BLOB,
                next_token BLOB,
                ego_pose_token BLOB,
                lidar_token BLOB,
                scene_token BLOB
            )"""
        )
        conn.execute(
            "INSERT INTO lidar_pc(rowid, timestamp, token, prev_token, next_token, ego_pose_token, lidar_token, scene_token) "
            "VALUES (1, 777777, ?, NULL, NULL, ?, ?, ?)",
            (tok, tok, tok, tok),
        )
        conn.commit()
        conn.close()
        ts = get_sensor_data_token_timestamp_from_db(str(db), _LIDAR_SOURCE, tok.hex())
        assert ts == 777777


def test_non_square_agents_raster_matches_cpp_quads() -> None:
    """get_agents_raster on non-square (40, 80) matches C++ extract_raster_agents_quads_raw_c(cols=80, rows=40)."""
    import cv2

    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.training.preprocessing.features.raster_utils import get_agents_raster

    ego = EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(0.0, 0.0, 0.0),
        vehicle_parameters=get_pacifica_parameters(),
        rear_axle_velocity_2d=StateVector2D(0.0, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(0),
    )
    ag = Agent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=OrientedBox(StateSE2(4.0, -10.0, 0.0), 4.0, 2.0, 1.5),
        velocity=StateVector2D(0.0, 0.0),
        metadata=SceneObjectMetadata(0, "t1", 0, "t1"),
    )
    ag_py = get_agents_raster(ego, DetectionsTracks(TrackedObjects([ag])), (-20.0, 20.0), (-10.0, 10.0), (40, 80))
    boxes = np.array([[4.0, -10.0, 0.0, 2.0, 4.0]], dtype=np.float64)
    quads = cpp.extract_raster_agents_quads_raw_c(0.0, 0.0, 0.0, -20.0, 20.0, -10.0, 10.0, 80, 40, 9, boxes)
    ag_cv2 = np.zeros((40, 80), dtype=np.float32)
    cv2.fillPoly(ag_cv2, quads[0:1], color=1.0, shift=9, lineType=cv2.LINE_AA)
    ag_cv2 = ag_cv2[::-1]
    assert np.array_equal(ag_py, ag_cv2)


def test_feature_dataclasses_enforce_post_init() -> None:
    """Agents/GenericAgents/VectorMap/VectorSetMap must run __post_init__ in to_feature_tensor/to_device/collate."""
    torch = pytest.importorskip("torch")

    from nuplan.planning.training.preprocessing.features.agents import Agents
    from nuplan.planning.training.preprocessing.features.generic_agents import GenericAgents
    from nuplan.planning.training.preprocessing.features.vector_map import VectorMap
    from nuplan.planning.training.preprocessing.features.vector_set_map import VectorSetMap

    ag = Agents(ego=[np.zeros((3, 3), dtype=np.float32)], agents=[np.zeros((3, 2, 8), dtype=np.float32)])
    ag.ego = []
    with pytest.raises(AssertionError):
        ag.to_feature_tensor()
    with pytest.raises(AssertionError):
        ag.to_device(torch.device("cpu"))

    ga = GenericAgents(ego=[np.zeros((3, 7), dtype=np.float32)], agents={"VEHICLE": [np.zeros((3, 2, 8), dtype=np.float32)]})
    ga.ego = []
    with pytest.raises(AssertionError):
        ga.to_feature_tensor()

    vm = VectorMap(
        coords=[np.zeros((2, 2, 2), dtype=np.float32)],
        lane_groupings=[[np.zeros((2,), dtype=np.int64)]],
        multi_scale_connections=[{1: np.zeros((1, 2), dtype=np.int64)}],
        on_route_status=[np.zeros((2, 2), dtype=np.float32)],
        traffic_light_data=[np.zeros((2, 4), dtype=np.float32)],
    )
    vm.coords = []
    with pytest.raises(RuntimeError):
        vm.to_feature_tensor()

    vsm = VectorSetMap(
        coords={"LANE": [np.zeros((2, 3, 2), dtype=np.float32)]},
        traffic_light_data={"LANE": [np.zeros((2, 3, 4), dtype=np.float32)]},
        availabilities={"LANE": [np.ones((2, 3), dtype=bool)]},
    )
    vsm.coords = {}
    with pytest.raises(RuntimeError):
        vsm.to_feature_tensor()
