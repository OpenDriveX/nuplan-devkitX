"""Differential parity and edge-case tests for C++20 parallel SQLite scenario discovery."""

from __future__ import annotations

import pickle
import random
import sqlite3
from pathlib import Path
from typing import List, Optional, Tuple
from unittest import mock

import pytest

from nuplan._fast.sqlite import _ScenarioRow, discover_scenarios_batch_fast, discover_scenarios_grouped_fast
from nuplan.database.nuplan_db.nuplan_scenario_queries import get_scenarios_from_db
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.utils.multithreading.worker_sequential import Sequential


def _tok(n: int) -> bytes:
    return n.to_bytes(16, "big")


def _create_test_db(
    path: Path,
    *,
    num_scenes: int = 8,
    map_version: str = "us-nv-las-vegas-strip",
    db_seed: int = 1,
    wal_mode: bool = False,
) -> Tuple[List[str], List[str]]:
    """Create a minimal schema-accurate nuPlan SQLite DB with edge cases.

    Includes:
    - scene 3: valid goal_ego_pose_token
    - scene 4: NULL goal_ego_pose_token
    - scene 5: dangling goal_ego_pose_token (not in ego_pose)
    - tied timestamps on consecutive lidar_pc rows
    - multi-tag rows (testing MAX(st.type)), untagged rows, and partial camera images
    """
    conn = sqlite3.connect(str(path))
    if wal_mode:
        conn.execute("PRAGMA journal_mode=WAL;")
    conn.executescript(
        """
        CREATE TABLE log (token BLOB PRIMARY KEY, map_version TEXT);
        CREATE TABLE lidar (token BLOB PRIMARY KEY, log_token BLOB, channel TEXT);
        CREATE TABLE scene (token BLOB PRIMARY KEY, name TEXT, goal_ego_pose_token BLOB);
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER,
            x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL,
            vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL
        );
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            filename TEXT, timestamp INTEGER
        );
        CREATE TABLE scenario_tag (token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT);
        CREATE TABLE image (token BLOB PRIMARY KEY, ego_pose_token BLOB, camera_token BLOB, timestamp INTEGER);
        """
    )

    base = db_seed * 100_000
    log_tok = _tok(base + 1)
    lidar_tok = _tok(base + 2)
    conn.execute("INSERT INTO log VALUES (?, ?)", (log_tok, map_version))
    conn.execute("INSERT INTO lidar VALUES (?, ?, ?)", (lidar_tok, log_tok, "MergedPointCloud"))

    all_lp_hex: List[str] = []
    types_pool = ["alpha_type", "beta_type", "gamma_type", "zeta_type"]
    tag_id = base + 50_000

    for sc_idx in range(num_scenes):
        sc_tok = _tok(base + 100 + sc_idx)
        sc_name = f"scene-{sc_idx:04d}"
        goal_ep_tok = _tok(base + 2000 + sc_idx)
        if sc_idx == 4:
            # NULL mission goal
            conn.execute("INSERT INTO scene VALUES (?, ?, ?)", (sc_tok, sc_name, None))
        elif sc_idx == 5:
            # Dangling mission goal (not present in ego_pose)
            conn.execute("INSERT INTO scene VALUES (?, ?, ?)", (sc_tok, sc_name, goal_ep_tok))
        else:
            conn.execute(
                "INSERT INTO ego_pose VALUES (?, ?, 1,2,0, 1,0,0,0, 0,0,0, 0,0,0)",
                (goal_ep_tok, 1_000_000 + sc_idx * 1000),
            )
            conn.execute("INSERT INTO scene VALUES (?, ?, ?)", (sc_tok, sc_name, goal_ep_tok))

        for lp_i in range(6):
            lp_tok = _tok(base + 10_000 + sc_idx * 100 + lp_i)
            ep_tok = _tok(base + 20_000 + sc_idx * 100 + lp_i)
            # Create an intentional timestamp tie for lp_i in (2, 3)
            ts = (db_seed * 10_000_000) + sc_idx * 1000 + (20 if lp_i in (2, 3) else lp_i * 10)
            conn.execute(
                "INSERT INTO ego_pose VALUES (?, ?, 0,0,0, 1,0,0,0, 0,0,0, 0,0,0)",
                (ep_tok, ts),
            )
            conn.execute(
                "INSERT INTO lidar_pc VALUES (?, NULL, NULL, ?, ?, ?, '', ?)",
                (lp_tok, ep_tok, lidar_tok, sc_tok, ts),
            )
            all_lp_hex.append(lp_tok.hex())

            # Attach camera image on even lidar_pc frames
            if lp_i % 2 == 0:
                img_tok = _tok(base + 30_000 + sc_idx * 100 + lp_i)
                conn.execute("INSERT INTO image VALUES (?, ?, ?, ?)", (img_tok, ep_tok, _tok(base + 99), ts))

            # Attach tags: lp_i==0 untagged, lp_i==1 single tag, lp_i==2 multi-tag, others rotating
            if lp_i == 1:
                tag_id += 1
                conn.execute("INSERT INTO scenario_tag VALUES (?, ?, ?)", (_tok(tag_id), lp_tok, types_pool[0]))
            elif lp_i == 2:
                # Two tags on the same lidar_pc -> SQL MAX(st.type) must pick "zeta_type" when unfiltered,
                # or "beta_type" when filter_types=["alpha_type", "beta_type"].
                tag_id += 1
                conn.execute("INSERT INTO scenario_tag VALUES (?, ?, ?)", (_tok(tag_id), lp_tok, "alpha_type"))
                tag_id += 1
                conn.execute("INSERT INTO scenario_tag VALUES (?, ?, ?)", (_tok(tag_id), lp_tok, "beta_type"))
                tag_id += 1
                conn.execute("INSERT INTO scenario_tag VALUES (?, ?, ?)", (_tok(tag_id), lp_tok, "zeta_type"))
            elif lp_i >= 3:
                tag_id += 1
                t_name = types_pool[(sc_idx + lp_i) % len(types_pool)]
                conn.execute("INSERT INTO scenario_tag VALUES (?, ?, ?)", (_tok(tag_id), lp_tok, t_name))

    conn.commit()
    if wal_mode:
        # Leave an active WAL sidecar with an additional row written after checkpoint
        conn.execute(
            "INSERT INTO scenario_tag VALUES (?, ?, ?)",
            (_tok(tag_id + 1), bytes.fromhex(all_lp_hex[2 * 6 + 3]), "zzz_wal_tag"),
        )
        conn.commit()
    conn.close()
    return all_lp_hex, types_pool


def _rows_sig(rows: list) -> List[Tuple[bytes, Optional[int], Optional[str], Optional[str]]]:
    return [(bytes(r["token"]), r["timestamp"], r["map_name"], r["scenario_type"]) for r in rows]


def test_get_scenarios_from_db_full_filter_matrix_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every combination of filter flags produces identical rows & ordering in C++ fast vs SQL."""
    db_path = tmp_path / "log_matrix.db"
    all_toks, _ = _create_test_db(db_path, num_scenes=8, map_version="us-nv-las-vegas-strip", db_seed=1)

    token_choices = [None, [], [all_toks[12], all_toks[14], all_toks[20], _tok(9999999).hex()]]
    type_choices = [None, [], ["alpha_type", "beta_type"], ["nonexistent_type"]]
    map_choices = [None, [], ["us-nv-las-vegas-strip"], ["us-ma-boston"]]

    checked = 0
    for f_toks in token_choices:
        for f_types in type_choices:
            for f_maps in map_choices:
                for inc_inv in (True, False):
                    for inc_cam in (True, False):
                        monkeypatch.setenv("NUPLAN_FAST", "0")
                        ref = list(get_scenarios_from_db(str(db_path), f_toks, f_types, f_maps, inc_inv, inc_cam))
                        monkeypatch.setenv("NUPLAN_FAST", "1")
                        fast = list(get_scenarios_from_db(str(db_path), f_toks, f_types, f_maps, inc_inv, inc_cam))
                        assert _rows_sig(fast) == _rows_sig(ref), (
                            f"Mismatch for tokens={f_toks}, types={f_types}, maps={f_maps}, "
                            f"inc_inv={inc_inv}, inc_cam={inc_cam}"
                        )
                        if fast:
                            row = fast[0]
                            assert isinstance(row, _ScenarioRow)
                            assert row.keys() == ["token", "timestamp", "map_name", "scenario_type"]
                            assert row["TOKEN"] == row[0]
                            assert len(row) == 4
                            assert tuple(row) == tuple(ref[0])
                            assert dict(row) == dict(ref[0])
                        checked += 1
    assert checked == 3 * 4 * 4 * 2 * 2


def test_get_scenarios_from_db_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify <=4 scenes, 5 scenes, WAL sidecar, and invalid hex ValueError parity."""
    db_4 = tmp_path / "small4.db"
    _create_test_db(db_4, num_scenes=4, db_seed=2)
    db_5 = tmp_path / "small5.db"
    _create_test_db(db_5, num_scenes=5, db_seed=3)
    db_wal = tmp_path / "wal.db"
    _create_test_db(db_wal, num_scenes=7, db_seed=4, wal_mode=True)

    for p in (db_4, db_5, db_wal):
        for inc_inv in (True, False):
            monkeypatch.setenv("NUPLAN_FAST", "0")
            ref = list(get_scenarios_from_db(str(p), None, None, None, inc_inv, False))
            monkeypatch.setenv("NUPLAN_FAST", "1")
            fast = list(get_scenarios_from_db(str(p), None, None, None, inc_inv, False))
            assert _rows_sig(fast) == _rows_sig(ref)
            if p == db_4:
                assert fast == []
            if p == db_wal:
                assert any(r["scenario_type"] == "zzz_wal_tag" for r in fast)

    # Invalid hex token raises ValueError identically in both modes
    for mode in ("0", "1"):
        monkeypatch.setenv("NUPLAN_FAST", mode)
        with pytest.raises(ValueError):
            list(get_scenarios_from_db(str(db_5), ["not_valid_hex!"], None, None, True, False))


def test_scenario_builder_batch_and_equisample_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify NuPlanScenarioBuilder.get_scenarios parity across workers, shuffle, equisampling, and pickling."""
    db_paths: List[str] = []
    all_tokens: List[str] = []
    maps = ["us-nv-las-vegas-strip", "us-ma-boston", "sg-one-north", "us-pa-pittsburgh-hazelwood"]
    for i in range(6):
        p = tmp_path / f"2021.07.16.00.00.{i:02d}_veh-01_0000{i}_0001{i}.db"
        toks, _ = _create_test_db(p, num_scenes=8, map_version=maps[i % len(maps)], db_seed=10 + i)
        db_paths.append(str(p))
        all_tokens.extend(toks)

    sm = ScenarioMapping({"alpha_type": (15.0, -2.0), "beta_type": (15.0, -2.0)}, 0.5)
    builder = NuPlanScenarioBuilder(
        data_root=str(tmp_path),
        map_root=str(tmp_path),
        sensor_root="",
        db_files=db_paths,
        map_version="nuplan-maps-v1.0",
        include_cameras=False,
        verbose=False,
        scenario_mapping=sm,
    )

    def _sig(scens: list) -> list:
        return [
            (
                s.token,
                s.scenario_type,
                s._map_name,
                s.log_name,
                s._initial_lidar_timestamp,
                s._log_file,
                s._scenario_extraction_info,
            )
            for s in scens
        ]

    filters = [
        # Test14-random style (C++ equisampling)
        ScenarioFilter(
            scenario_types=["alpha_type", "beta_type", "gamma_type"],
            scenario_tokens=None,
            log_names=None,
            map_names=None,
            num_scenarios_per_type=5,
            limit_total_scenarios=None,
            timestamp_threshold_s=None,
            ego_displacement_minimum_m=None,
            ego_start_speed_threshold=None,
            ego_stop_speed_threshold=None,
            speed_noise_tolerance=None,
            expand_scenarios=False,
            remove_invalid_goals=True,
            shuffle=False,
        ),
        # Test14-random with shuffle=True (exact RNG draw parity!)
        ScenarioFilter(
            scenario_types=["alpha_type", "beta_type", "gamma_type"],
            scenario_tokens=None,
            log_names=None,
            map_names=None,
            num_scenarios_per_type=5,
            limit_total_scenarios=None,
            timestamp_threshold_s=None,
            ego_displacement_minimum_m=None,
            ego_start_speed_threshold=None,
            ego_stop_speed_threshold=None,
            speed_noise_tolerance=None,
            expand_scenarios=False,
            remove_invalid_goals=True,
            shuffle=True,
        ),
        # Test14-hard style (explicit tokens)
        ScenarioFilter(
            scenario_types=None,
            scenario_tokens=all_tokens[::7],
            log_names=None,
            map_names=["us-nv-las-vegas-strip", "sg-one-north"],
            num_scenarios_per_type=None,
            limit_total_scenarios=None,
            timestamp_threshold_s=None,
            ego_displacement_minimum_m=None,
            ego_start_speed_threshold=None,
            ego_stop_speed_threshold=None,
            speed_noise_tolerance=None,
            expand_scenarios=True,
            remove_invalid_goals=True,
            shuffle=False,
        ),
    ]

    workers = [
        Sequential(),
        SingleMachineParallelExecutor(use_process_pool=False, max_workers=4),
        SingleMachineParallelExecutor(use_process_pool=True, max_workers=4),
    ]

    for flt in filters:
        random.seed(777)
        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref = builder.get_scenarios(flt, Sequential())
        assert len(ref) > 0
        for worker in workers:
            random.seed(777)
            monkeypatch.setenv("NUPLAN_FAST", "1")
            fast = builder.get_scenarios(flt, worker)
            assert _sig(fast) == _sig(ref)

        # Verify __dict__ & pickle round-trip parity between _from_discovered and __init__
        assert sorted(fast[0].__dict__.keys()) == sorted(ref[0].__dict__.keys())
        unpickled = pickle.loads(pickle.dumps(fast[0]))
        assert isinstance(unpickled, NuPlanScenario)
        assert _sig([unpickled]) == _sig([ref[0]])

    # Invalid subsample_ratio must still raise ValueError even with early C++ equisampling
    bad_builder = NuPlanScenarioBuilder(
        data_root=str(tmp_path),
        map_root=str(tmp_path),
        sensor_root="",
        db_files=db_paths[:2],
        map_version="nuplan-maps-v1.0",
        include_cameras=False,
        verbose=False,
        scenario_mapping=ScenarioMapping({}, subsample_ratio_override=0.33),
    )
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with pytest.raises(ValueError, match="Subsample ratio is not valid"):
        bad_builder.get_scenarios(filters[0], Sequential())

    # Monkeypatching get_scenarios_from_db_file must still be respected (clean fallback)
    called = []

    def _patched_db_file(params):  # type: ignore[no-untyped-def]
        called.append(params.log_file_absolute_path)
        return {}

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with mock.patch(
        "nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_filter_utils.get_scenarios_from_db_file",
        _patched_db_file,
    ):
        assert builder.get_scenarios(filters[0], Sequential()) == []
        assert len(called) == len(db_paths)

    # Direct low-level batch & grouped helpers return non-None matching counts
    b_res = discover_scenarios_batch_fast(db_paths, None, ["alpha_type"], None, False, False, num_threads=2)
    g_res = discover_scenarios_grouped_fast(db_paths, None, ["alpha_type"], None, False, False, num_threads=2)
    assert b_res is not None and g_res is not None
    assert sum(len(x or []) for x in b_res) == sum(len(v) for v in g_res.values())
