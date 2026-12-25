"""Tests for lazy heavy imports, fast Hydra key/interpolation helpers, and C++ mission goal prefetch."""

from __future__ import annotations

import io
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from omegaconf import OmegaConf

from nuplan._fast.config import math_mode
from nuplan._fast.hydra_fast import _scan_interpolations, compile_instantiate_plan, fast_has_key, fast_instantiate
from nuplan._fast.sqlite import prefetch_mission_goals_for_scenarios
from nuplan.common.actor_state.state_representation import ProgressStateSE2, StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.geometry.compute import AngularInterpolator
from nuplan.database.utils.geometry import minimum_bounding_rectangle
from nuplan.database.utils.image import Image
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioExtractionInfo
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath


def test_cold_run_simulation_import_defers_heavy_modules() -> None:
    """Importing run_simulation must not eagerly import scipy, rasterio, pyogrio, httpx, cv2, or PIL."""
    code = (
        "import sys, nuplan.planning.script.run_simulation; "
        "bad = [m for m in ('scipy', 'scipy.interpolate', 'scipy.spatial', 'rasterio', 'pyogrio', 'httpx', 'cv2', 'PIL') "
        "if m in sys.modules]; "
        "print(','.join(bad))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True).strip().splitlines()
    loaded = out[-1] if out else ""
    assert loaded == "", f"Unexpected heavy modules loaded during run_simulation import: {loaded}"


def test_lazy_imported_helpers_still_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lazy-imported scipy, PIL, and cv2 paths remain fully functional when invoked."""
    # AngularInterpolator & minimum_bounding_rectangle (scipy.interpolate / scipy.spatial)
    ai = AngularInterpolator(np.array([0.0, 1.0]), np.array([[0.0], [0.5]]))
    val = ai.interpolate(0.5)
    assert np.isclose(float(val[0]), 0.25, atol=1e-12)

    pts = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    rect = minimum_bounding_rectangle(pts)
    assert rect.shape == (4, 2)

    # InterpolatedPath slow path (NUPLAN_FAST=0 -> lazy scipy.interpolate)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    path = InterpolatedPath(
        [ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0), ProgressStateSE2(progress=2.0, x=2.0, y=0.0, heading=0.0)]
    )
    mid = path.get_state_at_progress(1.0)
    assert np.isclose(mid.x, 1.0, atol=1e-12)

    # Image.from_buffer & as_cv2_nocache (lazy PIL & cv2)
    import PIL.Image as PilImage

    buf = io.BytesIO()
    PilImage.fromarray(np.full((4, 4, 3), [10, 20, 30], dtype=np.uint8)).save(buf, format="PNG")
    buf.seek(0)
    img = Image.from_buffer(buf)
    bgr = img.as_cv2_nocache()
    assert bgr.shape == (4, 4, 3)
    assert tuple(int(c) for c in bgr[0, 0]) == (30, 20, 10)


def test_fast_has_key_and_scan_interpolations_parity() -> None:
    """fast_has_key and direct OmegaConf interpolation scan match OmegaConf semantics."""
    cfg = OmegaConf.create(
        {
            "_target_": "nuplan.common.actor_state.state_representation.StateSE2",
            "x": 1.0,
            "y": "${x}",
            "heading": 0.25,
            "missing_val": "???",
            "null_val": None,
        }
    )
    OmegaConf.set_struct(cfg, True)

    for k in ("_target_", "x", "y", "heading", "missing_val", "null_val", "model_config", "checkpoint_path"):
        assert fast_has_key(cfg, k) == (k in cfg), f"Mismatch for key={k!r}"

    roots, has_complex = _scan_interpolations(cfg)
    assert roots == {"x"}
    assert has_complex is False

    # Override on interpolated key must fall back cleanly and re-evaluate ${x}
    cfg_interp = OmegaConf.create(
        {
            "_target_": "nuplan.common.actor_state.state_representation.StateSE2",
            "x": 1.0,
            "y": "${x}",
            "heading": 0.25,
        }
    )
    OmegaConf.set_struct(cfg_interp, True)
    plan = compile_instantiate_plan(cfg_interp)
    assert plan is not None
    st = plan(x=5.0)
    assert isinstance(st, StateSE2)
    assert st.x == 5.0 and st.y == 5.0

    # Plain fast_instantiate works identically with struct config
    cfg2 = OmegaConf.create(
        {
            "_target_": "nuplan.common.actor_state.state_representation.StateSE2",
            "x": 3.0,
            "y": 4.0,
            "heading": 0.5,
        }
    )
    OmegaConf.set_struct(cfg2, True)
    st2 = fast_instantiate(cfg2, x=9.0)
    assert st2.x == 9.0 and st2.y == 4.0 and st2.heading == 0.5


def test_prefetch_mission_goals_parity_both_math_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C++20 bulk mission goal prefetch matches SQL query with 0.0 diff in algo_exact and math_exact."""
    db_path = tmp_path / "goal_test.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER,
            x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL,
            vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL
        );
        CREATE TABLE scene (token BLOB PRIMARY KEY, name TEXT, goal_ego_pose_token BLOB);
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            filename TEXT, timestamp INTEGER
        );
        """
    )
    # 3 scenes: valid non-trivial quaternion goal, NULL goal, dangling goal
    q_cases = [
        (1, 101.25, -42.5, 0.8660254, 0.01, -0.02, 0.4995),
        (2, 205.75, 88.125, -0.35, 0.05, 0.03, 0.9349),
    ]
    tokens_hex = []
    for idx, x, y, qw, qx, qy, qz in q_cases:
        ep = idx.to_bytes(16, "big")
        sc = (100 + idx).to_bytes(16, "big")
        lp = (200 + idx).to_bytes(16, "big")
        conn.execute(
            "INSERT INTO ego_pose VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, 0,0,0, 0,0,0)",
            (ep, 1000 * idx, x, y, qw, qx, qy, qz),
        )
        conn.execute("INSERT INTO scene VALUES (?, ?, ?)", (sc, f"s{idx}", ep))
        conn.execute("INSERT INTO lidar_pc VALUES (?, NULL, NULL, ?, ?, ?, '', ?)", (lp, ep, ep, sc, 1000 * idx))
        tokens_hex.append(lp.hex())

    # NULL goal scene
    sc_null = (103).to_bytes(16, "big")
    lp_null = (203).to_bytes(16, "big")
    conn.execute("INSERT INTO scene VALUES (?, 's3', NULL)", (sc_null,))
    conn.execute("INSERT INTO lidar_pc VALUES (?, NULL, NULL, NULL, NULL, ?, '', 3000)", (lp_null, sc_null))
    tokens_hex.append(lp_null.hex())

    # Dangling goal scene
    sc_dang = (104).to_bytes(16, "big")
    lp_dang = (204).to_bytes(16, "big")
    conn.execute("INSERT INTO scene VALUES (?, 's4', ?)", (sc_dang, (9999).to_bytes(16, "big")))
    conn.execute("INSERT INTO lidar_pc VALUES (?, NULL, NULL, NULL, NULL, ?, '', 4000)", (lp_dang, sc_dang))
    tokens_hex.append(lp_dang.hex())
    conn.commit()
    conn.close()

    vp = get_pacifica_parameters()
    ext = ScenarioExtractionInfo("test", 15.0, -2.0, 0.5)
    scenarios = [
        NuPlanScenario(
            data_root=str(tmp_path),
            log_file_load_path=str(db_path),
            initial_lidar_token=tok,
            initial_lidar_timestamp=1000 * (i + 1),
            scenario_type="test",
            map_root=str(tmp_path),
            map_version="v1",
            map_name="us-nv-las-vegas-strip",
            scenario_extraction_info=ext,
            ego_vehicle_parameters=vp,
        )
        for i, tok in enumerate(tokens_hex)
    ]

    for mode_name in ("algo_exact", "math_exact"):
        with math_mode(mode_name):
            # Reference: direct SQL query via get_mission_goal() without prefetch
            monkeypatch.setenv("NUPLAN_FAST", "1")
            for s in scenarios:
                s._fast_mission_goal_loaded = False
                s._fast_mission_goal_cache = None
                s._fast_mission_goal_mode = None
            ref_goals = [s.get_mission_goal() for s in scenarios]

            # Prefetched path via C++20 bulk fetch
            for s in scenarios:
                s._fast_mission_goal_loaded = False
                s._fast_mission_goal_cache = None
                s._fast_mission_goal_mode = None

            populated = prefetch_mission_goals_for_scenarios(scenarios, num_threads=2)
            assert populated == len(scenarios)
            fast_goals = [s.get_mission_goal() for s in scenarios]

            for r, f in zip(ref_goals, fast_goals):
                if r is None:
                    assert f is None
                else:
                    assert f is not None
                    assert r.x == f.x
                    assert r.y == f.y
                    assert r.heading == f.heading
            assert fast_goals[2] is None and fast_goals[3] is None

    # Switching math mode after prefetch invalidates cache cleanly
    with math_mode("algo_exact"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        for s in scenarios:
            s._fast_mission_goal_loaded = False
        prefetch_mission_goals_for_scenarios(scenarios, num_threads=2)
        assert scenarios[0]._fast_mission_goal_mode is False
    with math_mode("math_exact"):
        g_math = scenarios[0].get_mission_goal()
        assert scenarios[0]._fast_mission_goal_mode is True
        scenarios[0]._fast_mission_goal_loaded = False
        g_ref = scenarios[0].get_mission_goal()
        assert g_math is not None and g_ref is not None and g_math.heading == g_ref.heading

    # Monkeypatching get_mission_goal_for_sensor_data_token_from_db skips prefetch cleanly
    monkeypatch.setenv("NUPLAN_FAST", "1")
    for s in scenarios:
        s._fast_mission_goal_loaded = False
    with mock.patch(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_mission_goal_for_sensor_data_token_from_db",
        return_value=StateSE2(7.0, 8.0, 0.0),
    ):
        assert prefetch_mission_goals_for_scenarios(scenarios, num_threads=2) == 0
        g = scenarios[0].get_mission_goal()
        assert g is not None and g.x == 7.0 and g.y == 8.0


def test_lazy_imports_cold_start_and_fresh_monkeypatch_in_subprocess() -> None:
    """Cold imports stay lazy while dir(), monkeypatch, mock.patch, and s3_utils work before first resolution."""
    script = """
import asyncio
import importlib
import sys
import types
from pathlib import Path
from unittest import mock
import pytest

import nuplan.planning.script.run_simulation
import nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario as ns
import nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder as nsb
import nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_filter_utils as nsfu
import nuplan.planning.metrics.aggregator.abstract_metric_aggregator as ama
import nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator as wama
import nuplan.planning.metrics.metric_dataframe as mdf
import nuplan.planning.metrics.utils.state_extractors as se
import nuplan.planning.simulation.main_callback.metric_file_callback as mfc
import nuplan.common.geometry.compute as compute_mod
import nuplan.common.utils.distributed_scenario_filter as dsf
import nuplan.common.utils.file_backed_barrier as fbb
import nuplan.common.utils.s3_utils as s3u
import nuplan.common.maps.maps_datatypes as mdt
import nuplan.database.common.blob_store.creator as bs_creator
import nuplan.database.utils.geometry as db_geom
import nuplan.database.utils.image as db_img
import nuplan.database.utils.pointclouds.lidar as db_lidar
import nuplan.planning.simulation.observation.idm.idm_policy as idm_policy
import nuplan.planning.simulation.path.interpolated_path as ipath
import nuplan.planning.simulation.planner.ml_planner.transform_utils as tu
import nuplan.planning.simulation.trajectory.interpolated_trajectory as itraj

heavy_all = (
    'scipy', 'geopandas', 'pyproj', 'pandas', 'pyarrow',
    'boto3', 'botocore', 'urllib3', 'ray', 'torch',
    'rasterio', 'pyogrio', 'httpx', 'cv2', 'PIL', 'matplotlib',
)
loaded_all = [m for m in heavy_all if m in sys.modules]
assert not loaded_all, f'Unexpected eager heavy imports: {loaded_all}'

# PEP 562 __dir__ must advertise lazy attributes without triggering any heavy import
dir_checks = (
    (ns, ('get_maps_api', 'get_roadblock_ids_from_trajectory')),
    (nsb, ('NuPlanMapFactory', 'get_maps_db')),
    (nsfu, ('get_neighbor_vector_map',)),
    (ama, ('pandas', 'pyarrow', 'pq')),
    (wama, ('pandas',)),
    (mdf, ('pandas',)),
    (se, ('savgol_filter',)),
    (mfc, ('pandas', 'MetricFileFastAggregator')),
    (compute_mod, ('interp1d',)),
    (dsf, ('pd', 'EmptyDataError')),
    (fbb, ('RETRYABLE_EXCEPTIONS',)),
    (s3u, ('RETRYABLE_EXCEPTIONS', 'boto3', 'Config', 'ClientError', 'BotoCoreError')),
    (mdt, ('gpd', 'VectorLayer')),
    (bs_creator, ('httpx', 'HttpStore', 'S3Store')),
    (db_geom, ('ConvexHull',)),
    (db_img, ('cv2', 'PilImage')),
    (db_lidar, ('axes', 'cm', 'Image', 'rainbow')),
    (idm_policy, ('odeint', 'solve_ivp')),
    (ipath, ('sp_interp',)),
    (tu, ('interp1d',)),
    (itraj, ('sp_interp',)),
)
for mod, expected_names in dir_checks:
    mod_dir = set(dir(mod))
    missing = [n for n in expected_names if n not in mod_dir]
    assert not missing, f'{mod.__name__} dir() missing {missing}'
loaded_after_dir = [m for m in heavy_all if m in sys.modules]
assert not loaded_after_dir, f'dir() triggered eager heavy imports: {loaded_after_dir}'

# Check s3_utils annotations reference boto3 (not a nonexistent alias)
assert 'boto3.client' in str(s3u.get_s3_client.__annotations__.get('return', ''))
assert 'boto3.client' in str(s3u.expand_s3_dir.__annotations__.get('client', ''))

import nuplan.database.utils.measure as measure
import nuplan.database.maps_db.gpkg_mapsdb as gpkg_mapsdb
import nuplan.database.maps_db.imapsdb as imapsdb
import nuplan.database.utils.boxes.box3d as db_box3d

assert {'gpd', 'pyogrio', 'rasterio'}.issubset(set(dir(gpkg_mapsdb)))
assert {'matplotlib', 'plt', 'rainbow'}.issubset(set(dir(db_box3d)))

heavy_with_mapsdb = (
    'scipy', 'geopandas', 'pyproj', 'boto3', 'botocore',
    'urllib3', 'ray', 'torch', 'rasterio', 'pyogrio', 'httpx', 'PIL', 'matplotlib',
)
loaded_mapsdb = [m for m in heavy_with_mapsdb if m in sys.modules]
assert not loaded_mapsdb, f'Unexpected eager heavy imports after gpkg_mapsdb/box3d: {loaded_mapsdb}'

# Direct setattr on a cold module must be respected without importing heavy deps
ns.get_maps_api = lambda root, ver, name: ('direct', root, ver, name)
scen = ns.NuPlanScenario.__new__(ns.NuPlanScenario)
scen._map_root = '/r'
scen._map_version = 'v1'
scen._map_name = 'm1'
assert scen.map_api == ('direct', '/r', 'v1', 'm1')
assert 'geopandas' not in sys.modules
del ns.get_maps_api

# mock.patch on an uncached PEP 562 attribute must intercept and cleanly restore on exit
with mock.patch('nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_maps_api', lambda *a: 'mocked'):
    assert scen.map_api == 'mocked'
from nuplan.common.maps.nuplan_map.map_factory import get_maps_api as real_get_maps_api
assert ns.get_maps_api is real_get_maps_api
del ns.get_maps_api
assert ns.get_maps_api is real_get_maps_api

# pytest MonkeyPatch on an uncached PEP 562 attribute must resolve, intercept, and cleanly undo
mp = pytest.MonkeyPatch()
mp.setattr(
    'nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder.get_maps_db',
    lambda r, v: ('db', r, v),
)
mp.setattr(
    'nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder.NuPlanMapFactory',
    lambda db: ('factory', db),
)
builder = nsb.NuPlanScenarioBuilder.__new__(nsb.NuPlanScenarioBuilder)
builder._map_root = '/mr'
builder._map_version = 'mv'
assert builder.get_map_factory() == ('factory', ('db', '/mr', 'mv'))
mp.undo()
from nuplan.common.maps.nuplan_map.map_factory import NuPlanMapFactory, get_maps_db
assert nsb.NuPlanMapFactory is NuPlanMapFactory
assert nsb.get_maps_db is get_maps_db

# Cold s3_utils regression: check_s3_object_exists_async must catch real ClientError even when
# RETRYABLE_EXCEPTIONS was assigned directly before _ensure_s3_deps() ever ran, and live
# boto3/Config/BotoCoreError patches + reload() after MonkeyPatch must all work cleanly.
fake_boto3 = types.ModuleType('boto3')
fake_botocore = types.ModuleType('botocore')
fake_cfg_mod = types.ModuleType('botocore.config')
fake_ef_mod = types.ModuleType('botocore.errorfactory')
fake_exc_mod = types.ModuleType('botocore.exceptions')
fake_u3 = types.ModuleType('urllib3')
fake_u3_exc = types.ModuleType('urllib3.exceptions')

class _RealClientErr(Exception): pass
class _RealBotoErr(Exception): pass
class _RealTimeoutErr(Exception): pass
class _RealNoCredsErr(Exception): pass
class _RealProtoErr(Exception): pass
class _RealSSLErr(Exception): pass
class _RealConfig:
    def __init__(self, **kw): self.kw = kw

fake_cfg_mod.Config = _RealConfig
fake_ef_mod.ClientError = _RealClientErr
fake_exc_mod.BotoCoreError = _RealBotoErr
fake_exc_mod.ConnectTimeoutError = _RealTimeoutErr
fake_exc_mod.NoCredentialsError = _RealNoCredsErr
fake_u3_exc.ProtocolError = _RealProtoErr
fake_u3_exc.SSLError = _RealSSLErr
fake_u3.exceptions = fake_u3_exc

with mock.patch.dict(sys.modules, {
    'boto3': fake_boto3,
    'botocore': fake_botocore,
    'botocore.config': fake_cfg_mod,
    'botocore.errorfactory': fake_ef_mod,
    'botocore.exceptions': fake_exc_mod,
    'urllib3': fake_u3,
    'urllib3.exceptions': fake_u3_exc,
}):
    importlib.reload(s3u)
    s3u.RETRYABLE_EXCEPTIONS = (ValueError,)
    class _FakeHeadClient:
        def head_object(self, **kw): raise _RealClientErr('404')
    class _FakeHeadSession:
        def client(self, svc): return _FakeHeadClient()
    orig_get_async = s3u.get_async_s3_session
    s3u.get_async_s3_session = lambda *a, **kw: _FakeHeadSession()
    try:
        assert asyncio.run(s3u.check_s3_object_exists_async(Path('k'), 'b')) is False
    finally:
        s3u.get_async_s3_session = orig_get_async
        del s3u.RETRYABLE_EXCEPTIONS

    # Live boto3, Config, BotoCoreError, ClientError monkeypatch interception
    class _PatchedBotoErr(Exception): pass
    class _PatchedClientErr(Exception): pass
    class _PatchedConfig:
        def __init__(self, **kw): self.kw = kw
    created_sessions = []
    class _PatchedSession:
        def __init__(self, **kw):
            created_sessions.append(kw)
            if kw.get('profile_name') == 'bad':
                raise _PatchedBotoErr('bad profile')
        def client(self, svc, config=None):
            return ('s3_client', svc, config)
    class _PatchedBoto3:
        Session = _PatchedSession

    mp_s3 = pytest.MonkeyPatch()
    mp_s3.setattr(s3u, 'G_SYNC_SESSION', None)
    mp_s3.setattr(s3u, 'G_ASYNC_SESSION', None)
    mp_s3.setattr(s3u, 'boto3', _PatchedBoto3)
    mp_s3.setattr(s3u, 'Config', _PatchedConfig)
    mp_s3.setattr(s3u, 'BotoCoreError', _PatchedBotoErr)
    mp_s3.setattr(s3u, 'ClientError', _PatchedClientErr)
    cli = s3u.get_s3_client(profile_name='bad', max_attempts=3)
    assert cli[0] == 's3_client' and isinstance(cli[2], _PatchedConfig) and cli[2].kw == {'retries': {'max_attempts': 3}}
    assert created_sessions == [{'profile_name': 'bad'}, {}]
    mp_s3.setattr(s3u, 'get_async_s3_session', lambda *a, **kw: type('S', (), {'client': lambda self, s: type('C', (), {'head_object': lambda self, **k: (_ for _ in ()).throw(_PatchedClientErr('missing'))})()})())
    assert asyncio.run(s3u.check_s3_object_exists_async(Path('x'), 'b')) is False
    mp_s3.setattr(s3u, 'RETRYABLE_EXCEPTIONS', (RuntimeError,))
    mp_s3.setattr(fbb, 'RETRYABLE_EXCEPTIONS', (RuntimeError,))
    mp_s3.undo()

# Reloading s3_utils & file_backed_barrier with urllib3/boto3 blocked must not leak stale RETRYABLE_EXCEPTIONS
with mock.patch.dict(sys.modules, {'urllib3': None, 'urllib3.exceptions': None, 'boto3': None, 'botocore': None}):
    importlib.reload(s3u)
    importlib.reload(fbb)
    assert _RealProtoErr not in s3u.RETRYABLE_EXCEPTIONS
    assert _RealProtoErr not in fbb.RETRYABLE_EXCEPTIONS

# Unknown attributes still raise AttributeError across lazy modules
for mod in (
    ns, nsb, nsfu, ama, wama, mdf, se, mfc, compute_mod, dsf, fbb, s3u,
    measure, gpkg_mapsdb, imapsdb, mdt, bs_creator, db_geom, db_img,
    db_box3d, db_lidar, idm_policy, ipath, tu, itraj,
):
    try:
        getattr(mod, '__definitely_missing_attr_xyz__')
    except AttributeError:
        pass
    else:
        raise AssertionError(f'{mod.__name__} did not raise AttributeError for unknown attribute')

print('COLD_LAZY_COMPAT_OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "COLD_LAZY_COMPAT_OK" in proc.stdout


def test_lazy_module_exports_and_monkeypatch_interception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All modules converted to lazy imports export legacy attributes and honor monkeypatch at call sites."""
    import importlib

    import cv2
    import geopandas as gpd
    import httpx
    import matplotlib
    import matplotlib.pyplot as plt
    import pandas as pd
    import PIL.Image as PilImage
    import pyarrow as pa
    import pyarrow.parquet as pq
    import pyogrio
    import rasterio
    import scipy.interpolate as sp_interp
    from matplotlib import axes as mpl_axes
    from matplotlib import cm as mpl_cm
    from scipy.integrate import odeint, solve_ivp
    from scipy.interpolate import interp1d
    from scipy.optimize import linear_sum_assignment
    from scipy.signal import savgol_filter
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import cdist
    from scipy.spatial.transform import Rotation

    from nuplan._fast import maps as fast_maps
    from nuplan._fast import metrics as fast_metrics
    from nuplan._fast.metrics import MetricFileFastAggregator
    from nuplan.common.maps.maps_datatypes import VectorLayer
    from nuplan.common.maps.nuplan_map.map_factory import NuPlanMapFactory, get_maps_api, get_maps_db
    from nuplan.common.maps.nuplan_map.utils import get_roadblock_ids_from_trajectory
    from nuplan.common.utils import distributed_scenario_filter as dsf
    from nuplan.common.utils import file_backed_barrier as fbb
    from nuplan.common.utils import s3_utils as s3u
    from nuplan.database.common.blob_store import creator as bs_creator
    from nuplan.database.common.blob_store.http_store import HttpStore
    from nuplan.database.common.blob_store.s3_store import S3Store
    from nuplan.database.maps_db import gpkg_mapsdb
    from nuplan.database.utils import measure
    from nuplan.database.utils.plot import rainbow
    from nuplan.planning.metrics import metric_dataframe as mdf
    from nuplan.planning.metrics.aggregator import abstract_metric_aggregator as ama
    from nuplan.planning.metrics.aggregator import weighted_average_metric_aggregator as wama
    from nuplan.planning.metrics.utils import state_extractors
    from nuplan.planning.scenario_builder.nuplan_db import nuplan_scenario as ns
    from nuplan.planning.scenario_builder.nuplan_db import nuplan_scenario_builder as nsb
    from nuplan.planning.scenario_builder.nuplan_db import nuplan_scenario_filter_utils as nsfu
    from nuplan.planning.script import utils as script_utils
    from nuplan.planning.simulation.main_callback import metric_file_callback as mfc
    from nuplan.planning.simulation.observation.idm import idm_agent_manager as iam
    from nuplan.planning.simulation.observation.idm import idm_policy as ipol
    from nuplan.planning.simulation.observation.idm import utils as idm_utils
    from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState, IDMLeadAgentState
    from nuplan.planning.simulation.planner.ml_planner import transform_utils as tu
    from nuplan.planning.training.preprocessing.feature_builders.vector_builder_utils import get_neighbor_vector_map

    # 1. Verify canonical attribute exports & __dir__ on every lazy-import module
    expected_exports = [
        ("nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario", "get_maps_api", get_maps_api),
        (
            "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario",
            "get_roadblock_ids_from_trajectory",
            get_roadblock_ids_from_trajectory,
        ),
        ("nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder", "NuPlanMapFactory", NuPlanMapFactory),
        ("nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder", "get_maps_db", get_maps_db),
        (
            "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_filter_utils",
            "get_neighbor_vector_map",
            get_neighbor_vector_map,
        ),
        ("nuplan.planning.script.utils", "pd", pd),
        ("nuplan.common.geometry.compute", "interp1d", interp1d),
        ("nuplan.common.utils.distributed_scenario_filter", "pd", pd),
        ("nuplan.common.utils.distributed_scenario_filter", "EmptyDataError", pd.errors.EmptyDataError),
        ("nuplan.planning.metrics.aggregator.abstract_metric_aggregator", "pandas", pd),
        ("nuplan.planning.metrics.aggregator.abstract_metric_aggregator", "pyarrow", pa),
        ("nuplan.planning.metrics.aggregator.abstract_metric_aggregator", "pq", pq),
        ("nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator", "pandas", pd),
        ("nuplan.planning.metrics.metric_dataframe", "pandas", pd),
        ("nuplan.planning.metrics.utils.state_extractors", "savgol_filter", savgol_filter),
        ("nuplan.planning.simulation.main_callback.metric_file_callback", "pandas", pd),
        (
            "nuplan.planning.simulation.main_callback.metric_file_callback",
            "MetricFileFastAggregator",
            MetricFileFastAggregator,
        ),
        ("nuplan.planning.simulation.observation.idm.idm_agent_manager", "cdist", cdist),
        ("nuplan.planning.simulation.observation.idm.idm_policy", "odeint", odeint),
        ("nuplan.planning.simulation.observation.idm.idm_policy", "solve_ivp", solve_ivp),
        ("nuplan.planning.simulation.observation.idm.utils", "R", Rotation),
        ("nuplan.planning.simulation.path.interpolated_path", "sp_interp", sp_interp),
        ("nuplan.planning.simulation.planner.ml_planner.transform_utils", "interp1d", interp1d),
        ("nuplan.planning.simulation.trajectory.interpolated_trajectory", "sp_interp", sp_interp),
        ("nuplan.database.common.blob_store.creator", "httpx", httpx),
        ("nuplan.database.common.blob_store.creator", "HttpStore", HttpStore),
        ("nuplan.database.common.blob_store.creator", "S3Store", S3Store),
        ("nuplan.database.utils.boxes.box3d", "matplotlib", matplotlib),
        ("nuplan.database.utils.boxes.box3d", "plt", plt),
        ("nuplan.database.utils.boxes.box3d", "rainbow", rainbow),
        ("nuplan.database.utils.geometry", "ConvexHull", ConvexHull),
        ("nuplan.database.utils.image", "cv2", cv2),
        ("nuplan.database.utils.image", "PilImage", PilImage),
        ("nuplan.database.utils.measure", "linear_sum_assignment", linear_sum_assignment),
        ("nuplan.database.utils.pointclouds.lidar", "axes", mpl_axes),
        ("nuplan.database.utils.pointclouds.lidar", "cm", mpl_cm),
        ("nuplan.database.utils.pointclouds.lidar", "Image", PilImage),
        ("nuplan.database.utils.pointclouds.lidar", "rainbow", rainbow),
        ("nuplan.database.maps_db.gpkg_mapsdb", "gpd", gpd),
        ("nuplan.database.maps_db.gpkg_mapsdb", "pyogrio", pyogrio),
        ("nuplan.database.maps_db.gpkg_mapsdb", "rasterio", rasterio),
        ("nuplan.database.maps_db.imapsdb", "gpd", gpd),
        ("nuplan.common.maps.maps_datatypes", "gpd", gpd),
        ("nuplan.common.maps.maps_datatypes", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.nuplan_map", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.nuplan_map", "geopandas", gpd),
        ("nuplan.common.maps.nuplan_map.utils", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.utils", "gpd", gpd),
        ("nuplan.common.maps.nuplan_map.intersection", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.lane", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.lane_connector", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.polygon_map_object", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.roadblock", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.roadblock_connector", "VectorLayer", VectorLayer),
        ("nuplan.common.maps.nuplan_map.stop_line", "VectorLayer", VectorLayer),
        ("nuplan._fast.gpkg_lazy", "gpd", gpd),
        ("nuplan._fast.maps", "gpd", gpd),
        ("nuplan._fast.maps", "VectorLayer", VectorLayer),
        ("nuplan._fast.metrics", "pd", pd),
    ]
    for mod_name, attr_name, expected in expected_exports:
        mod = importlib.import_module(mod_name)
        assert attr_name in dir(mod), f"{mod_name}.__dir__() missing {attr_name}"
        assert getattr(mod, attr_name) is expected, f"{mod_name}.{attr_name} mismatch"
        with pytest.raises(AttributeError):
            getattr(mod, "__missing_attr_for_test__")

    # 2. Verify monkeypatch interception inside methods/functions
    # NuPlanScenario.map_api & _route_roadblock_ids
    sentinel_map = object()
    monkeypatch.setattr(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_maps_api",
        lambda root, ver, name: sentinel_map,
    )
    monkeypatch.setattr(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario.get_roadblock_ids_from_trajectory",
        lambda map_api, traj: ["rb_patched"] if map_api is sentinel_map else [],
    )
    scen = ns.NuPlanScenario.__new__(ns.NuPlanScenario)
    scen._map_root = "/tmp/m"
    scen._map_version = "v1"
    scen._map_name = "m"
    monkeypatch.setattr(scen, "_extract_expert_trajectory", lambda: iter(()))
    assert scen.map_api is sentinel_map
    assert scen._route_roadblock_ids == ["rb_patched"]

    # NuPlanScenarioBuilder.get_map_factory
    monkeypatch.setattr(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder.get_maps_db",
        lambda root, ver: ("maps_db", root, ver),
    )
    monkeypatch.setattr(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder.NuPlanMapFactory",
        lambda db: ("map_factory", db),
    )
    sb = nsb.NuPlanScenarioBuilder.__new__(nsb.NuPlanScenarioBuilder)
    sb._map_root = "/mr"
    sb._map_version = "mv"
    assert sb.get_map_factory() == ("map_factory", ("maps_db", "/mr", "mv"))

    # IDM policy odeint / solve_ivp
    policy = ipol.IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0)
    monkeypatch.setattr(
        "nuplan.planning.simulation.observation.idm.idm_policy.odeint",
        lambda *a, **kw: np.array([[1.0, 2.0], [3.5, 4.5]]),
    )
    out_ode = policy.solve_odeint_idm_policy(IDMAgentState(0.0, 0.0), IDMLeadAgentState(10.0, 0.0, 2.0), 0.1)
    assert (out_ode.progress, out_ode.velocity) == (3.5, 4.5)

    class _FakeIvp:
        y = [[0.0, 7.25], [0.0, 8.75]]

    monkeypatch.setattr(
        "nuplan.planning.simulation.observation.idm.idm_policy.solve_ivp",
        lambda *a, **kw: _FakeIvp(),
    )
    out_ivp = policy.solve_ivp_idm_policy(IDMAgentState(0.0, 0.0), IDMLeadAgentState(10.0, 0.0, 2.0), 0.1)
    assert (out_ivp.progress, out_ivp.velocity) == (7.25, 8.75)

    # IDM utils R
    class _FakeRot:
        def apply(self, vec):
            return np.array([9.0, 8.0, 7.0])

        def inv(self):
            return self

    class _FakeR:
        @staticmethod
        def from_rotvec(vec):
            return _FakeRot()

    monkeypatch.setattr("nuplan.planning.simulation.observation.idm.utils.R", _FakeR)
    assert idm_utils.rotate_vector((1.0, 0.0, 0.0), 0.5) == [9.0, 8.0, 7.0]

    # IDM agent manager cdist (NUPLAN_FAST=0)
    cdist_called = []
    monkeypatch.setenv("NUPLAN_FAST", "0")
    monkeypatch.setattr(
        "nuplan.planning.simulation.observation.idm.idm_agent_manager.cdist",
        lambda a, b: (cdist_called.append(True) or np.zeros((1, len(b)))),
    )

    class _DummyPoint:
        array = np.array([0.0, 0.0])

    class _DummyPose:
        point = _DummyPoint()

    class _DummyAgent:
        def to_se2(self):
            return _DummyPose()

    class _DummyEgo:
        center = _DummyPose()

    class _DummyOcc:
        def remove(self, tokens):
            pass

    mgr = iam.IDMAgentManager.__new__(iam.IDMAgentManager)
    mgr.agents = {"a": _DummyAgent()}
    mgr.agent_occupancy = _DummyOcc()
    mgr._filter_agents_out_of_range(_DummyEgo(), radius=50.0)
    assert cdist_called == [True]

    # measure.linear_sum_assignment
    lsa_called = []
    monkeypatch.setattr(
        "nuplan.database.utils.measure.linear_sum_assignment",
        lambda cost: (lsa_called.append(cost.shape) or (np.array([0]), np.array([0]))),
    )
    assert measure.assign([(0.0, 0.0)], [(0.0, 0.0)], lambda a, b: 0.0, 1.0) == [(0, 0)]
    assert lsa_called == [(1, 1)]

    # ml_planner.transform_utils.interp1d
    sentinel_interp = object()
    monkeypatch.setattr("nuplan.planning.simulation.planner.ml_planner.transform_utils.interp1d", sentinel_interp)
    assert tu._get_interp1d() is sentinel_interp

    # NuPlanMap._empty_vector_layer & get_distance_matrix
    from nuplan.common.maps.nuplan_map import nuplan_map as nm_mod

    monkeypatch.setattr("nuplan.common.maps.nuplan_map.nuplan_map.VectorLayer", lambda: "empty_vl")
    assert nm_mod._empty_vector_layer() == "empty_vl"

    # MetricStatisticsDataFrame.load_parquet, WeightedAverageMetricAggregator.read_parquet, AbstractMetricAggregator._save_with_metadata
    fake_df = pd.DataFrame({"metric_statistics_name": ["patched_metric"]})

    class _FakePandas:
        DataFrame = pd.DataFrame

        @staticmethod
        def read_parquet(*args, **kwargs):
            return fake_df

    monkeypatch.setattr("nuplan.planning.metrics.metric_dataframe.pandas", _FakePandas)
    loaded_msdf = mdf.MetricStatisticsDataFrame.load_parquet(tmp_path / "dummy.parquet")
    assert loaded_msdf.metric_statistic_name == "patched_metric"

    monkeypatch.setattr("nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator.pandas", _FakePandas)
    agg = wama.WeightedAverageMetricAggregator("agg", {}, "out.parquet", tmp_path, [])
    agg.read_parquet()
    assert agg.aggregated_metric_dataframe is fake_df

    written_pq = []

    class _FakePq:
        @staticmethod
        def write_table(tbl, path):
            written_pq.append((tbl, path))

    monkeypatch.setattr("nuplan.planning.metrics.aggregator.abstract_metric_aggregator.pq", _FakePq)
    ama.AbstractMetricAggregator._save_with_metadata(fake_df, tmp_path / "meta.parquet", {b"k": b"v"})
    assert len(written_pq) == 1 and written_pq[0][1] == str(tmp_path / "meta.parquet")

    # script.utils.pd & distributed_scenario_filter.pd / EmptyDataError & metric_file_callback.MetricFileFastAggregator
    df_calls = []

    class _FakeSaveDf:
        def __init__(self, rows):
            df_calls.append(rows)
            self._data = {"start_time": 0.0, "end_time": 1.0}

        def __getitem__(self, k):
            return self._data[k]

        def __setitem__(self, k, v):
            self._data[k] = v

        def to_parquet(self, path):
            df_calls.append(path)

    class _FakePdForUtils:
        DataFrame = _FakeSaveDf

    class _FakeReport:
        def __init__(self):
            self.planner_report = None
            self.start_time = 0.0
            self.end_time = 1.0

    monkeypatch.setenv("NUPLAN_FAST", "0")
    monkeypatch.setattr("nuplan.planning.script.utils.pd", _FakePdForUtils)
    script_utils.save_runner_reports([_FakeReport()], tmp_path, "r.parquet")
    assert len(df_calls) == 2

    class _CustomEmpty(Exception):
        pass

    class _FakeDsfPd:
        @staticmethod
        def read_csv(*args, **kwargs):
            raise _CustomEmpty("empty")

    monkeypatch.setattr("nuplan.common.utils.distributed_scenario_filter.pd", _FakeDsfPd)
    monkeypatch.setattr("nuplan.common.utils.distributed_scenario_filter.EmptyDataError", _CustomEmpty)
    csv_dir = tmp_path / "csvs"
    csv_dir.mkdir()
    (csv_dir / "0.csv").write_text("")
    filt = dsf.DistributedScenarioFilter.__new__(dsf.DistributedScenarioFilter)
    filt.synchronization_path = str(tmp_path)
    with pytest.raises(AssertionError, match="No scenarios found"):
        filt._get_all_generated_csv(csv_dir)

    mfc_used = []

    class _FakeAgg:
        def add_records(self, recs):
            mfc_used.append(("add", recs))

        def prepare_parquet_payloads(self):
            mfc_used.append(("prepare", None))
            return []

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setattr("nuplan.planning.simulation.main_callback.metric_file_callback.MetricFileFastAggregator", _FakeAgg)
    m_in = tmp_path / "m_in"
    m_out = tmp_path / "m_out"
    m_in.mkdir()
    import pickle

    (m_in / "s.pickle.temp").write_bytes(pickle.dumps([{"metric_statistics_name": "m1"}]))
    mfc.MetricFileCallback(str(m_out), [str(m_in)]).on_run_simulation_end()
    assert mfc_used[0][0] == "add" and mfc_used[1][0] == "prepare"

    # s3_utils & file_backed_barrier RETRYABLE_EXCEPTIONS monkeypatch
    class _CustomRetryErr(Exception):
        pass

    monkeypatch.setattr("nuplan.common.utils.s3_utils.RETRYABLE_EXCEPTIONS", (_CustomRetryErr,))
    assert s3u._get_retryable_exceptions() == (_CustomRetryErr,)
    monkeypatch.setattr("nuplan.common.utils.file_backed_barrier.RETRYABLE_EXCEPTIONS", (_CustomRetryErr,))
    assert fbb._get_retryable_exceptions() == (_CustomRetryErr,)

    # gpkg_mapsdb: gpd.read_file, pyogrio.list_layers / read_dataframe, rasterio.open live interception
    gpkg_calls = []

    class _FakeGpkgGpd:
        @staticmethod
        def read_file(path, **kwargs):
            gpkg_calls.append(("gpd.read_file", path, kwargs))
            return pd.DataFrame({"key": ["projectedCoordSystem"], "value": ["EPSG:32611"]})

    class _FakePyogrio:
        @staticmethod
        def read_dataframe(path, **kwargs):
            gpkg_calls.append(("pyogrio.read_dataframe", path, kwargs))
            return gpd.GeoDataFrame(geometry=[], crs="EPSG:4326")

        @staticmethod
        def list_layers(path):
            gpkg_calls.append(("pyogrio.list_layers", path))
            return [("lanes_polygons", "Polygon")]

    class _FakeRasterio:
        @staticmethod
        def open(path):
            gpkg_calls.append(("rasterio.open", path))
            return ("opened_raster", path)

    class _NoopBlobStore:
        def save_to_disk(self, rel_path):
            pass

    monkeypatch.setenv("NUPLAN_FAST", "0")
    monkeypatch.setattr("nuplan.database.maps_db.gpkg_mapsdb.gpd", _FakeGpkgGpd)
    monkeypatch.setattr("nuplan.database.maps_db.gpkg_mapsdb.pyogrio", _FakePyogrio)
    monkeypatch.setattr("nuplan.database.maps_db.gpkg_mapsdb.rasterio", _FakeRasterio)
    db = gpkg_mapsdb.GPKGMapsDB.__new__(gpkg_mapsdb.GPKGMapsDB)
    db._map_root = str(tmp_path)
    db._map_version = "v1"
    db._blob_store = _NoopBlobStore()
    db.get_version = lambda loc: "v1"
    db._wait_for_expected_filesize = lambda path, loc: None
    dummy_gpkg = tmp_path / db._get_gpkg_file_path("loc")
    dummy_gpkg.parent.mkdir(parents=True, exist_ok=True)
    dummy_gpkg.write_bytes(b"")
    db.load_vector_layer("loc", "lanes_polygons")
    assert db.vector_layer_names("loc") == [("lanes_polygons", "Polygon")]
    assert db._get_map_dataset("loc")[0] == "opened_raster"
    assert [c[0] for c in gpkg_calls] == [
        "gpd.read_file",
        "pyogrio.read_dataframe",
        "pyogrio.list_layers",
        "rasterio.open",
    ]

    # nuplan_map.geopandas.GeoSeries live interception (NUPLAN_FAST=0)
    from shapely.geometry import Polygon as ShapelyPolygon

    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    geoseries_calls = []

    class _FakeNuplanMapGpd:
        @staticmethod
        def GeoSeries(pts):
            geoseries_calls.append(len(pts))
            return gpd.GeoSeries(pts)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    monkeypatch.setattr("nuplan.common.maps.nuplan_map.nuplan_map.geopandas", _FakeNuplanMapGpd)
    nm = nm_mod.NuPlanMap.__new__(nm_mod.NuPlanMap)
    surf_gdf = gpd.GeoDataFrame(geometry=[ShapelyPolygon([(0, 0), (1, 0), (1, 1), (0, 1)])])
    nm._get_vector_map_layer = lambda layer: surf_gdf
    dists = nm.get_distances_matrix_to_nearest_map_object([Point2D(2.0, 0.5)], SemanticMapLayer.LANE)
    assert geoseries_calls == [1] and dists is not None and np.isclose(float(dists[0]), 1.0)

    # _fast.maps.gpd and _fast.metrics.pd live interception
    fast_gpd_calls = []

    class _FakeFastGpdArray:
        @staticmethod
        def from_shapely(geoms, crs=None):
            fast_gpd_calls.append((len(geoms), crs))
            return gpd.array.from_shapely(geoms, crs=crs)

    class _FakeFastGpd:
        array = _FakeFastGpdArray

    monkeypatch.setattr("nuplan._fast.maps.gpd", _FakeFastGpd)
    src_gdf = gpd.GeoDataFrame(geometry=[ShapelyPolygon([(0, 0), (1, 0), (1, 1), (0, 1)])], crs="EPSG:4326")
    reproj = fast_maps.fast_reproject_gdf(src_gdf, "EPSG:3857")
    assert len(reproj) == 1 and fast_gpd_calls == [(1, "EPSG:3857")]

    fast_pd_calls = []

    class _FakeFastPd:
        DataFrame = pd.DataFrame
        Series = pd.Series

        @staticmethod
        def concat(dfs, ignore_index=False):
            fast_pd_calls.append(len(dfs))
            return pd.concat(dfs, ignore_index=ignore_index)

    monkeypatch.setattr("nuplan._fast.metrics.pd", _FakeFastPd)
    mfa = fast_metrics.MetricFileFastAggregator()
    mfa.metrics["m"] = [pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [2]})]
    assert len(mfa.finalize()["m"]) == 2 and fast_pd_calls == [2]

    # Newly fixed legacy lazy-import modules: compute, image, geometry, creator, state_extractors, nsfu, ipath, itraj
    with mock.patch("nuplan.common.geometry.compute.interp1d", autospec=True) as mock_c_interp:
        mock_c_interp.return_value = mock.Mock(return_value=0.25)
        ai = AngularInterpolator(np.array([0.0, 1.0]), np.array([[0.0], [0.5]]))
        assert ai.interpolator is mock_c_interp.return_value
        assert np.isclose(float(ai.interpolate(0.5)), 0.25)

    with mock.patch("nuplan.database.utils.image.cv2.cvtColor", autospec=True) as mock_cvt:
        mock_cvt.return_value = np.zeros((2, 2, 3), dtype=np.uint8)
        img_obj = Image(PilImage.new("RGB", (2, 2)))
        assert img_obj.as_cv2_nocache().shape == (2, 2, 3)
        mock_cvt.assert_called_once()

    hull_calls = []

    class _FakeHull:
        def __init__(self, pts):
            hull_calls.append(pts.shape)
            self.vertices = np.array([0, 1, 2, 3])

    monkeypatch.setattr("nuplan.database.utils.geometry.ConvexHull", _FakeHull)
    assert minimum_bounding_rectangle(np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])).shape == (4, 2)
    assert hull_calls == [(4, 2)]

    http_calls = []
    store_calls = []

    class _FakeHttpx:
        @staticmethod
        def get(url, timeout=2.0):
            http_calls.append(url)

    monkeypatch.setattr("nuplan.database.common.blob_store.creator.NUPLAN_DATA_STORE", "http")
    monkeypatch.setattr("nuplan.database.common.blob_store.creator.httpx", _FakeHttpx)
    monkeypatch.setattr(
        "nuplan.database.common.blob_store.creator.HttpStore",
        lambda url: (store_calls.append(("http", url)) or ("http_store", url)),
    )
    bs_creator.BlobStoreCreator.create(str(tmp_path), bs_creator.RemoteConfig("http://example.invalid", ""))
    assert http_calls == ["http://example.invalid"] and store_calls == [("http", "http://example.invalid")]

    monkeypatch.setattr("nuplan.database.common.blob_store.creator.NUPLAN_DATA_STORE", "s3")
    monkeypatch.setattr("nuplan.database.common.blob_store.creator.NUPLAN_CACHE_FROM_S3", False)
    monkeypatch.setattr(
        "nuplan.database.common.blob_store.creator.S3Store",
        lambda url, show_progress=False: ("s3_store", url, show_progress),
    )
    assert bs_creator.BlobStoreCreator.create(str(tmp_path), bs_creator.RemoteConfig("", "s3://bucket")) == (
        "s3_store",
        "s3://bucket",
        False,
    )

    savgol_calls = []
    monkeypatch.setenv("NUPLAN_FAST", "0")
    monkeypatch.setattr(
        "nuplan.planning.metrics.utils.state_extractors.savgol_filter",
        lambda y, **kw: (savgol_calls.append(kw) or np.zeros_like(y)),
    )
    out_sg = state_extractors.approximate_derivatives(np.arange(5, dtype=np.float64), np.arange(5, dtype=np.float64))
    assert np.all(out_sg == 0.0) and len(savgol_calls) == 1

    with mock.patch(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_filter_utils.get_neighbor_vector_map"
    ) as mock_gnvm:
        mock_gnvm.return_value = (None, None, None, None, type("RB", (), {"roadblock_ids": ["rb1"]})())
        dummy_scen = mock.Mock()
        dummy_scen.initial_ego_state.rear_axle.x = 0.0
        dummy_scen.initial_ego_state.rear_axle.y = 0.0
        dummy_scen.get_route_roadblock_ids.return_value = ["rb1"]
        assert nsfu._ego_has_route(dummy_scen, 10.0) is True
        mock_gnvm.assert_called_once()

    monkeypatch.setenv("NUPLAN_FAST", "0")
    with mock.patch("nuplan.planning.simulation.path.interpolated_path.sp_interp.interp1d", autospec=True) as mock_p_i1d:
        mock_p_i1d.return_value = lambda x: np.array([x, 0.0, 0.0])
        InterpolatedPath(
            [ProgressStateSE2(0.0, 0.0, 0.0, 0.0), ProgressStateSE2(1.0, 1.0, 0.0, 0.0)]
        )
        mock_p_i1d.assert_called_once()

    from nuplan.common.utils.interpolatable_state import InterpolatableState
    from nuplan.common.utils.split_state import SplitState
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    class _DummyInterpState(InterpolatableState):
        def __init__(self, t_us: int) -> None:
            self._t = t_us

        @property
        def time_us(self) -> int:
            return self._t

        @property
        def time_point(self):
            return self._t

        def to_split_state(self) -> SplitState:
            return SplitState([float(self._t)], [0.0], [])

        @staticmethod
        def from_split_state(split_state: SplitState):
            return _DummyInterpState(int(split_state.linear_states[0]))

    with mock.patch(
        "nuplan.planning.simulation.trajectory.interpolated_trajectory.sp_interp.interp1d", autospec=True
    ) as mock_t_i1d:
        mock_t_i1d.return_value = lambda x: np.array([x])
        InterpolatedTrajectory([_DummyInterpState(0), _DummyInterpState(1000)])
        mock_t_i1d.assert_called_once()

    from nuplan.common.geometry.quaternion import Quaternion
    from nuplan.database.utils.boxes.box3d import Box3D

    rainbow_calls = []
    monkeypatch.setattr(
        "nuplan.database.utils.boxes.box3d.rainbow",
        lambda n: (rainbow_calls.append(n) or [(1, 2, 3) for _ in range(n)]),
    )
    box = Box3D(center=(0.0, 0.0, 0.0), size=(1.0, 1.0, 1.0), orientation=Quaternion(), label=5)
    assert box.color == (1, 2, 3, 255) and len(rainbow_calls) == 1

    from nuplan.database.utils.pointclouds.lidar import LidarPointCloud

    lidar_rainbow_calls = []
    monkeypatch.setattr(
        "nuplan.database.utils.pointclouds.lidar.rainbow",
        lambda n, normalized=True: (lidar_rainbow_calls.append(n) or [(0.1, 0.2, 0.3, 1.0) for _ in range(n)]),
    )
    lpc = LidarPointCloud(np.array([[1.0, 2.0], [1.0, 2.0], [0.0, 0.0], [1.0, 2.0], [0.0, 1.0]], dtype=np.float64))
    lpc._render_helper = lambda *a, **kw: None
    lpc.render_label(ax=mock.Mock())
    assert lidar_rainbow_calls == [2]
