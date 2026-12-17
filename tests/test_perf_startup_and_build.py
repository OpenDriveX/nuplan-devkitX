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
