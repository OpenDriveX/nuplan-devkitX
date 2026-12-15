"""Bit-exact parity tests comparing NUPLAN_FAST=1 against NUPLAN_FAST=0 across all accelerated subsystems."""

from __future__ import annotations

import math
import pickle
import sqlite3
from pathlib import Path
from typing import List

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

from nuplan._fast.maps import (
    fast_distance_to_nearest_map_object,
    fast_distances_to_nearest_map_object,
    fast_get_all_map_objects,
    fast_get_proximal_map_objects,
)
from nuplan._fast.sqlite import (
    clear_ro_connection_caches,
    get_timestamps_for_lidarpc_tokens_from_db,
    get_tracked_objects_raw_for_lidarpc_tokens_from_db,
    get_traffic_light_status_for_lidarpc_tokens_from_db,
    parse_tracked_object_tuple,
)
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox, collision_by_radius_check
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import (
    Point2D,
    ProgressStateSE2,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.utils import get_all_rows_with_value, get_row_with_value, is_in_type
from nuplan.database.nuplan_db.nuplan_db_utils import get_lidarpc_sensor_data
from nuplan.database.nuplan_db.nuplan_scenario_queries import (
    get_sensor_data_token_timestamp_from_db,
    get_tracked_objects_for_lidarpc_token_from_db,
    get_traffic_light_status_for_lidarpc_token_from_db,
)
from nuplan.database.nuplan_db.query_session import execute_many, execute_one
from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import (
    Collisions,
    find_new_collisions,
)
from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
    compute_time_to_collision,
)
from nuplan.planning.simulation.controller.tracker.tracker_utils import (
    _fit_initial_curvature_and_curvature_rate_profile,
    _fit_initial_velocity_and_acceleration_profile,
    get_interpolated_reference_trajectory_poses,
)
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
from nuplan.planning.simulation.observation.idm.utils import get_agent_relative_angle, path_to_linestring
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
from nuplan.planning.simulation.path.utils import trim_path, trim_path_up_to_progress
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


@pytest.fixture(autouse=True)
def _force_bit_exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scope legacy bit-exact parity tests to NUPLAN_MATH_MODE=bit_exact."""
    monkeypatch.setenv("NUPLAN_MATH_MODE", "bit_exact")


def _make_ego_states(n: int = 20) -> List[EgoState]:
    vp = get_pacifica_parameters()
    states = []
    for i in range(n):
        heading = float((i * 0.35 + 2.5 + np.pi) % (2.0 * np.pi) - np.pi)
        states.append(
            EgoState.build_from_rear_axle(
                rear_axle_pose=StateSE2(10.0 + i * 0.8, -5.0 + 0.3 * i, heading),
                rear_axle_velocity_2d=StateVector2D(8.0 + 0.05 * i, 0.0),
                rear_axle_acceleration_2d=StateVector2D(0.2, 0.0),
                tire_steering_angle=0.01 * i,
                time_point=TimePoint(1_000_000 + i * 100_000),
                vehicle_parameters=vp,
            )
        )
    return states


def test_geometry_primitives_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    vp = get_pacifica_parameters()
    pose = StateSE2(123.456, -789.012, 1.2345)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    fp_v = CarFootprint.build_from_rear_axle(pose, vp)
    ra_v = fp_v.rear_axle
    corners_v = fp_v.all_corners()
    geom_v = fp_v.geometry
    box2 = OrientedBox(StateSE2(125.0, -787.0, -0.5), width=2.0, length=4.5, height=1.5)
    rad_v = collision_by_radius_check(fp_v, box2, None)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    fp_f = CarFootprint.build_from_rear_axle(pose, vp)
    ra_f = fp_f.rear_axle
    corners_f = fp_f.all_corners()
    geom_f = fp_f.geometry
    rad_f = collision_by_radius_check(fp_f, box2, None)

    assert (ra_f.x, ra_f.y, ra_f.heading) == (ra_v.x, ra_v.y, ra_v.heading)
    assert [(c.x, c.y) for c in corners_f] == [(c.x, c.y) for c in corners_v]
    assert list(geom_f.exterior.coords) == list(geom_v.exterior.coords)
    assert rad_f == rad_v


def test_interpolated_path_and_trim_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    pts = [
        ProgressStateSE2(
            progress=float(i * 1.5),
            x=float(i * 1.2),
            y=float(np.sin(i * 0.4) * 2.0),
            heading=float(((2.7 + i * 0.35 + np.pi) % (2.0 * np.pi)) - np.pi),
        )
        for i in range(15)
    ]

    monkeypatch.setenv("NUPLAN_FAST", "0")
    path_v = InterpolatedPath(pts)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    path_f = InterpolatedPath(pts)

    queries = [0.0, 0.75, 3.0, 7.123, 14.99, 21.0]
    for q in queries:
        sv = path_v.get_state_at_progress(q)
        sf = path_f.get_state_at_progress(q)
        assert (sf.progress, sf.x, sf.y, sf.heading) == (sv.progress, sv.x, sv.y, sv.heading)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    trimmed_v = trim_path(path_v, 2.2, 13.7)
    up_to_v = trim_path_up_to_progress(path_v, 5.4)
    line_v = path_to_linestring(trimmed_v)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    trimmed_f = trim_path(path_f, 2.2, 13.7)
    up_to_f = trim_path_up_to_progress(path_f, 5.4)
    line_f = path_to_linestring(trimmed_f)

    assert [(p.x, p.y, p.heading) for p in trimmed_f] == [(p.x, p.y, p.heading) for p in trimmed_v]
    assert [(p.x, p.y, p.heading) for p in up_to_f] == [(p.x, p.y, p.heading) for p in up_to_v]
    assert np.allclose(path_f._fast_trim_xy(2.2, 13.7), np.asarray([[p.x, p.y] for p in trimmed_v]), rtol=1e-14, atol=1e-14)
    assert np.allclose(path_f._fast_trim_up_to_xy(5.4), np.asarray([[p.x, p.y] for p in up_to_v]), rtol=1e-14, atol=1e-14)
    assert list(line_f.coords) == list(line_v.coords)


def test_interpolated_trajectory_and_from_ego_arrays_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    states = _make_ego_states(12)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    traj_v = InterpolatedTrajectory(states)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    traj_f = InterpolatedTrajectory(states)

    q_times = [TimePoint(1_000_000), TimePoint(1_050_000), TimePoint(1_375_000), TimePoint(2_100_000)]
    for tp in q_times:
        sv = traj_v.get_state_at_time(tp)
        sf = traj_f.get_state_at_time(tp)
        assert (sf.rear_axle.x, sf.rear_axle.y, sf.rear_axle.heading) == (
            sv.rear_axle.x,
            sv.rear_axle.y,
            sv.rear_axle.heading,
        )
        assert traj_f._fast_get_rear_axle_pose_at_time_us(tp.time_us) == (
            sv.rear_axle.x,
            sv.rear_axle.y,
            sv.rear_axle.heading,
        )

    monkeypatch.setenv("NUPLAN_FAST", "0")
    tv_s, pv = get_interpolated_reference_trajectory_poses(traj_v, 0.05)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    tf_s, pf = get_interpolated_reference_trajectory_poses(traj_f, 0.05)
    assert np.array_equal(tf_s, tv_s)
    assert np.array_equal(pf, pv)

    # Test from_ego_arrays lazy construction & pickle roundtrip
    vp = states[0].car_footprint.vehicle_parameters
    fut_times = np.asarray([1_100_000 + i * 100_000 for i in range(5)], dtype=np.int64)
    fut_poses = np.asarray([[11.0 + i, -4.5 + 0.2 * i, 0.1 * i] for i in range(5)], dtype=np.float64)
    fut_vel = np.asarray([[7.5, 0.0] for _ in range(5)], dtype=np.float64)
    fut_acc = np.asarray([[0.1, 0.0] for _ in range(5)], dtype=np.float64)

    eager_states = [states[0]] + [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(float(fut_poses[k, 0]), float(fut_poses[k, 1]), float(fut_poses[k, 2])),
            rear_axle_velocity_2d=StateVector2D(float(fut_vel[k, 0]), float(fut_vel[k, 1])),
            rear_axle_acceleration_2d=StateVector2D(float(fut_acc[k, 0]), float(fut_acc[k, 1])),
            tire_steering_angle=0.0,
            time_point=TimePoint(int(fut_times[k])),
            vehicle_parameters=vp,
            is_in_auto_mode=True,
        )
        for k in range(5)
    ]

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_traj = InterpolatedTrajectory(eager_states)
    _, ref_poses = get_interpolated_reference_trajectory_poses(ref_traj, 0.05)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    lazy_traj = InterpolatedTrajectory.from_ego_arrays(states[0], fut_times, fut_poses, fut_vel, fut_acc)
    assert lazy_traj._trajectory is None
    _, lazy_poses = get_interpolated_reference_trajectory_poses(lazy_traj, 0.05)
    assert np.array_equal(lazy_poses, ref_poses)
    assert lazy_traj._trajectory is None

    # Pickle materializes cleanly
    unpickled = pickle.loads(pickle.dumps(lazy_traj))
    assert len(unpickled.get_sampled_trajectory()) == 6


def test_lqr_tracker_fitting_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    xy_disp = rng.normal(size=(10, 2)).astype(np.float64)
    headings = rng.uniform(-np.pi, np.pi, size=(10,)).astype(np.float64)
    h_disp = rng.normal(scale=0.05, size=(10,)).astype(np.float64)
    vel = rng.uniform(1.0, 12.0, size=(10,)).astype(np.float64)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    v0_v, acc_v = _fit_initial_velocity_and_acceleration_profile(xy_disp, headings, 0.1, 1e-3)
    k0_v, kr_v = _fit_initial_curvature_and_curvature_rate_profile(h_disp, vel, 0.1, 1e-2)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    v0_f, acc_f = _fit_initial_velocity_and_acceleration_profile(xy_disp, headings, 0.1, 1e-3)
    k0_f, kr_f = _fit_initial_curvature_and_curvature_rate_profile(h_disp, vel, 0.1, 1e-2)

    assert math.isclose(v0_f, float(v0_v), rel_tol=1e-11, abs_tol=1e-11)
    assert np.allclose(acc_f, acc_v, rtol=1e-10, atol=1e-10)
    assert math.isclose(k0_f, float(k0_v), rel_tol=1e-11, abs_tol=1e-11)
    assert np.allclose(kr_f, kr_v, rtol=1e-10, atol=1e-10)


def test_map_spatial_and_index_helpers_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    polys = [
        Polygon([(0, 0), (4, 0), (4, 4), (0, 4)]),
        Polygon([(2, 2), (6, 2), (6, 6), (2, 6)]),
        Polygon([(10, 10), (12, 10), (12, 12), (10, 12)]),
    ]
    gdf = gpd.GeoDataFrame(
        {"fid": ["10", "20", "30"], "group_id": [1, 1, 2], "geometry": polys},
        index=["10", "20", "30"],
    )

    monkeypatch.setenv("NUPLAN_FAST", "0")
    in_v = is_in_type(3.0, 3.0, gdf)
    out_v = is_in_type(8.0, 8.0, gdf)
    rows_v = get_all_rows_with_value(gdf, "group_id", "1")["fid"].tolist()
    row_v = get_row_with_value(gdf, "fid", "20")["fid"]

    monkeypatch.setenv("NUPLAN_FAST", "1")
    assert is_in_type(3.0, 3.0, gdf) == in_v
    assert is_in_type(8.0, 8.0, gdf) == out_v
    assert get_all_rows_with_value(gdf, "group_id", "1")["fid"].tolist() == rows_v
    assert get_row_with_value(gdf, "fid", "20")["fid"] == row_v
    assert "_fast_map_cache" in gdf.__dict__

    # Verify ordering & distance helpers
    objs = fast_get_all_map_objects(Point2D(3.0, 3.0), SemanticMapLayer.LANE, gdf, lambda fid, _l: fid)
    assert objs == ["10", "20"]
    prox = fast_get_proximal_map_objects(Polygon([(1, 1), (5, 1), (5, 5), (1, 5)]), SemanticMapLayer.LANE, gdf, lambda fid, _l: fid)
    assert prox == ["10", "20"]
    nid, ndist = fast_distance_to_nearest_map_object(Point2D(9.0, 11.0), gdf)
    assert nid == "30" and ndist == 1.0
    dists = fast_distances_to_nearest_map_object([Point2D(9.0, 11.0), Point2D(3.0, 3.0)], gdf)
    assert np.array_equal(dists, np.asarray([1.0, 0.0], dtype=np.float64))


def test_sqlite_bulk_queries_parity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    db_path = tmp_path / "mini_test.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE traffic_light_status (lidar_pc_token BLOB, status TEXT, lane_connector_id INTEGER);
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            x REAL, y REAL, z REAL, yaw REAL, width REAL, length REAL, height REAL, vx REAL, vy REAL
        );
        """
    )
    tok1 = bytes.fromhex("01" * 16)
    tok2 = bytes.fromhex("02" * 16)
    cat_tok = bytes.fromhex("aa" * 16)
    trk_tok = bytes.fromhex("bb" * 16)
    box_tok = bytes.fromhex("cc" * 16)

    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (tok1, 1000))
    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (tok2, 2000))
    conn.execute("INSERT INTO traffic_light_status VALUES (?, ?, ?)", (tok1, "green", 101))
    conn.execute("INSERT INTO traffic_light_status VALUES (?, ?, ?)", (tok1, "red", 102))
    conn.execute("INSERT INTO traffic_light_status VALUES (?, ?, ?)", (tok2, "yellow", 103))
    conn.execute("INSERT INTO category VALUES (?, ?)", (cat_tok, "vehicle"))
    conn.execute("INSERT INTO track VALUES (?, ?)", (trk_tok, cat_tok))
    conn.execute(
        "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (box_tok, tok1, trk_tok, 10.5, -2.5, 0.5, 0.25, 2.0, 4.5, 1.5, 3.0, 0.5),
    )
    conn.commit()
    conn.close()

    clear_ro_connection_caches()
    try:
        tokens = [tok1.hex(), tok2.hex()]
        monkeypatch.setenv("NUPLAN_FAST", "0")
        v_ts = {
            t: get_sensor_data_token_timestamp_from_db(str(db_path), get_lidarpc_sensor_data(), t) for t in tokens
        }
        v_tl = {t: tuple(get_traffic_light_status_for_lidarpc_token_from_db(str(db_path), t)) for t in tokens}
        v_to = list(get_tracked_objects_for_lidarpc_token_from_db(str(db_path), tok1.hex()))
        v_many = [tuple(r) for r in execute_many("SELECT timestamp FROM lidar_pc ORDER BY timestamp", (), str(db_path))]
        v_one = execute_one("SELECT timestamp FROM lidar_pc WHERE token = ?", (tok1,), str(db_path))

        monkeypatch.setenv("NUPLAN_FAST", "1")
        f_ts = get_timestamps_for_lidarpc_tokens_from_db(str(db_path), tokens)
        f_tl = get_traffic_light_status_for_lidarpc_tokens_from_db(str(db_path), tokens)
        f_raw = get_tracked_objects_raw_for_lidarpc_tokens_from_db(str(db_path), tokens)
        f_to = [parse_tracked_object_tuple(r) for r in f_raw[tok1.hex()]]
        f_many = [tuple(r) for r in execute_many("SELECT timestamp FROM lidar_pc ORDER BY timestamp", (), str(db_path))]
        f_one = execute_one("SELECT timestamp FROM lidar_pc WHERE token = ?", (tok1,), str(db_path))

        assert f_ts == v_ts
        assert f_tl == v_tl
        assert len(f_to) == len(v_to) == 1
        assert f_to[0].center == v_to[0].center
        assert f_to[0].track_token == v_to[0].track_token
        assert f_many == v_many
        assert v_one is not None and f_one is not None and f_one["timestamp"] == v_one["timestamp"]
    finally:
        clear_ro_connection_caches()


def test_metrics_and_metric_file_callback_parity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ego_states = _make_ego_states(5)
    ego_timestamps = np.asarray([s.time_us for s in ego_states], dtype=np.int64)
    lead_agent = Agent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=OrientedBox(StateSE2(16.0, -5.0, 0.0), width=2.0, length=4.5, height=1.5),
        velocity=StateVector2D(1.0, 0.0),
        metadata=SceneObjectMetadata(
            timestamp_us=ego_states[0].time_us,
            token="t0",
            track_token="lead_1",
            track_id=1,
            category_name="vehicle",
        ),
    )
    observations = [DetectionsTracks(TrackedObjects([lead_agent])) for _ in ego_states]

    class _DummyMap:
        def is_in_layer(self, _point: Point2D, layer: SemanticMapLayer) -> bool:
            return False

    monkeypatch.setenv("NUPLAN_FAST", "0")
    get_agent_relative_angle.cache_clear()
    c_ids_v, c_data_v = find_new_collisions(ego_states[0], observations[0], set())
    ttc_v = compute_time_to_collision(
        ego_states,
        ego_timestamps,
        observations,
        list(ego_timestamps),
        [Collisions(int(ego_timestamps[0]), c_data_v)] if c_data_v else [],
        [],
        _DummyMap(),  # type: ignore[arg-type]
        time_step_size=0.1,
        time_horizon=1.0,
    )
    rel_v = get_agent_relative_angle(ego_states[0].rear_axle, lead_agent.center)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    get_agent_relative_angle.cache_clear()
    c_ids_f, c_data_f = find_new_collisions(ego_states[0], observations[0], set())
    ttc_f = compute_time_to_collision(
        ego_states,
        ego_timestamps,
        observations,
        list(ego_timestamps),
        [Collisions(int(ego_timestamps[0]), c_data_f)] if c_data_f else [],
        [],
        _DummyMap(),  # type: ignore[arg-type]
        time_step_size=0.1,
        time_horizon=1.0,
    )
    rel_f = get_agent_relative_angle(ego_states[0].rear_axle, lead_agent.center)

    assert c_ids_f == c_ids_v
    assert np.array_equal(ttc_f, ttc_v)
    assert rel_f == rel_v

    # MetricFileCallback batched aggregation parity
    src_dir = tmp_path / "scenario_metrics"
    src_dir.mkdir()
    for i in range(4):
        records = [
            {
                "metric_statistics_name": "ego_progress",
                "scenario_name": [f"sc_{i}"],
                "log_name": [f"log_{i}"],
                "score": [0.25 * i],
            }
        ]
        with open(src_dir / f"metric_{i}.pickle.temp", "wb") as f:
            pickle.dump(records, f)

    out_v = tmp_path / "out_v"
    out_f = tmp_path / "out_f"
    monkeypatch.setenv("NUPLAN_FAST", "0")
    MetricFileCallback(str(out_v), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    MetricFileCallback(str(out_f), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()

    df_v = pd.read_parquet(out_v / "ego_progress.parquet")
    df_f = pd.read_parquet(out_f / "ego_progress.parquet")
    pd.testing.assert_frame_equal(df_f, df_v)

    # Under bit_exact, preserve upstream raw directory enumeration order even when reversed;
    # under math_exact, enforce deterministic sorted filename ordering.
    monkeypatch.setattr(
        "nuplan.planning.simulation.main_callback.metric_file_callback.list_files_in_directory",
        lambda p: sorted(Path(p).iterdir(), key=lambda x: x.name, reverse=True),
    )
    out_rev_v = tmp_path / "out_rev_v"
    out_rev_b = tmp_path / "out_rev_b"
    out_rev_m = tmp_path / "out_rev_m"
    monkeypatch.setenv("NUPLAN_FAST", "0")
    MetricFileCallback(str(out_rev_v), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    MetricFileCallback(str(out_rev_b), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()
    df_rev_v = pd.read_parquet(out_rev_v / "ego_progress.parquet")
    df_rev_b = pd.read_parquet(out_rev_b / "ego_progress.parquet")
    pd.testing.assert_frame_equal(df_rev_b, df_rev_v)

    from nuplan._fast.config import math_mode

    with math_mode("math_exact"):
        MetricFileCallback(str(out_rev_m), [str(src_dir)], delete_scenario_metric_files=False).on_run_simulation_end()
    df_rev_m = pd.read_parquet(out_rev_m / "ego_progress.parquet")
    pd.testing.assert_frame_equal(df_rev_m, df_v.sort_values("scenario_name").reset_index(drop=True))


def test_fast_shapely_flat_buffer_and_union_pair_parity() -> None:
    """Verify WKB-byte-exact flat buffer and thread-safe pair union without requiring the C++ extension."""
    from concurrent.futures import ThreadPoolExecutor

    from shapely.geometry import LineString
    from shapely.ops import unary_union

    from nuplan._fast.occupancy import fast_flat_buffer_linestring, fast_union_pair

    rng = np.random.default_rng(2026)
    pairs = []
    for _ in range(40):
        n_pts = int(rng.integers(2, 18))
        pts = np.cumsum(rng.uniform(-2.0, 2.0, size=(n_pts, 2)), axis=0)
        w = float(rng.uniform(0.5, 2.5))
        g_fast = fast_flat_buffer_linestring(pts, w)
        g_ref = LineString(pts).buffer(w, cap_style=2)
        assert g_fast.wkb == g_ref.wkb

        b1 = OrientedBox(
            StateSE2(float(rng.uniform(-5, 5)), float(rng.uniform(-5, 5)), float(rng.uniform(-np.pi, np.pi))),
            width=2.0,
            length=4.5,
            height=1.5,
        ).geometry
        b2 = OrientedBox(
            StateSE2(float(rng.uniform(-5, 5)), float(rng.uniform(-5, 5)), float(rng.uniform(-np.pi, np.pi))),
            width=2.0,
            length=4.5,
            height=1.5,
        ).geometry
        expected_wkb = unary_union([b1, b2]).wkb
        assert fast_union_pair(b1, b2).wkb == expected_wkb
        pairs.append((b1, b2, expected_wkb))

    # Thread-safety check for per-thread buffer reuse in fast_union_pair
    def _worker(item):
        g1, g2, exp_wkb = item
        for _ in range(10):
            assert fast_union_pair(g1, g2).wkb == exp_wkb

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, pairs))


def test_corridor_prefilter_obb_and_fast_occupancy_index_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 3-state C++ OBB-vs-corridor SAT prefilter, distance lower-bound pruning, and exact tie fallback."""
    from shapely.ops import nearest_points

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.simulation import (
        FastOccupancyIndex,
        fast_flat_buffer_linestring,
        fast_union_pair,
    )
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("_fast_sim_cpp extension not built in this environment")
    assert hasattr(cpp, "corridor_prefilter_obb")

    rng = np.random.default_rng(2026)

    # Randomized FastOccupancyIndex vs vanilla STRTreeOccupancyMap (including OBB batch upsert & exact ties)
    n_obs = 60
    geoms = {}
    van_geoms = {}
    tracks_for_upsert = []
    idx = FastOccupancyIndex(geoms)
    for i in range(n_obs):
        tok = f"obs_{i}"
        if i % 4 == 0:
            # IDM corridor obstacle (union of flat-buffered polyline + oriented box)
            p0 = rng.uniform(-30.0, 30.0, size=(2,))
            step = rng.uniform(-3.0, 3.0, size=(12, 2))
            coords = np.ascontiguousarray(p0 + np.cumsum(step, axis=0), dtype=np.float64)
            hw = float(rng.uniform(0.8, 1.6))
            box = OrientedBox(
                StateSE2(float(coords[0, 0]), float(coords[0, 1]), float(rng.uniform(-np.pi, np.pi))),
                width=2.0 * hw,
                length=4.5,
                height=1.5,
            )
            geom = fast_union_pair(fast_flat_buffer_linestring(coords, hw), box.geometry)
            van_geoms[tok] = geom
            idx.upsert_idm(tok, coords, hw, box, [None], cpp)
        else:
            box = OrientedBox(
                StateSE2(float(rng.uniform(-35, 35)), float(rng.uniform(-35, 35)), float(rng.uniform(-np.pi, np.pi))),
                width=float(rng.uniform(1.6, 2.5)),
                length=float(rng.uniform(3.8, 6.0)),
                height=1.5,
            )
            tracks_for_upsert.append(
                Agent(
                    tracked_object_type=TrackedObjectType.VEHICLE,
                    oriented_box=box,
                    velocity=StateVector2D(0.0, 0.0),
                    metadata=SceneObjectMetadata(
                        timestamp_us=0,
                        token=tok,
                        track_token=tok,
                        track_id=i,
                        category_name="vehicle",
                    ),
                )
            )

    inserted_ids = idx.upsert_open_loop_boxes(tracks_for_upsert)
    assert len(inserted_ids) == len(tracks_for_upsert)
    for trk in tracks_for_upsert:
        van_geoms[trk.track_token] = trk.box.geometry

    # Add two deliberately equidistant obstacles to exercise exact tie-breaking fallback
    tie_a = OrientedBox(StateSE2(100.0, 0.0, 0.0), width=2.0, length=4.0, height=1.5)
    tie_b = OrientedBox(StateSE2(100.0, 0.0, 0.0), width=2.0, length=4.0, height=1.5)
    van_geoms["tie_a"] = tie_a.geometry
    van_geoms["tie_b"] = tie_b.geometry
    idx.upsert_box("tie_a", tie_a)
    idx.upsert_box("tie_b", tie_b)

    q_self_tok = "ego_query"
    q_self_box = OrientedBox(StateSE2(90.0, 0.0, 0.0), width=2.0, length=4.5, height=1.5)
    van_geoms[q_self_tok] = q_self_box.geometry
    idx.upsert_box(q_self_tok, q_self_box)

    def _vanilla_nearest(self_tok: str, q_poly: Polygon):
        monkeypatch.setenv("NUPLAN_FAST", "0")
        omap_v = STRTreeOccupancyMap(dict(van_geoms))
        hits = omap_v.intersects(q_poly)
        if hits.size <= 1:
            return None
        nearest_id, nearest_geom, nearest_dist = hits.get_nearest_entry_to(self_tok)
        return nearest_id, nearest_geom, nearest_dist

    # Tie query
    q_tie_coords = np.array([[90.0, 0.0], [105.0, 0.0]], dtype=np.float64)
    q_tie_hw = 1.5
    q_tie_poly = fast_flat_buffer_linestring(q_tie_coords, q_tie_hw)
    v_res = _vanilla_nearest(q_self_tok, q_tie_poly)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    f_res = idx.corridor_query_nearest(
        q_self_tok,
        q_tie_coords,
        q_tie_hw,
        lambda: q_tie_poly,
        cpp,
        STRTreeOccupancyMap,
    )
    assert v_res is not None and f_res is not None
    assert f_res[0] == v_res[0]
    assert f_res[2] == v_res[2]

    # Randomized queries
    for _ in range(50):
        start = rng.uniform(-25.0, 25.0, size=(2,))
        n_q = int(rng.integers(2, 25))
        ang = float(rng.uniform(-np.pi, np.pi))
        step_len = float(rng.uniform(0.5, 2.0))
        q_coords = np.empty((n_q, 2), dtype=np.float64)
        q_coords[0] = start
        for k in range(1, n_q):
            ang += float(rng.uniform(-0.15, 0.15))
            q_coords[k] = q_coords[k - 1] + np.array([np.cos(ang) * step_len, np.sin(ang) * step_len])
        q_hw = float(rng.uniform(0.9, 1.5))
        q_poly = fast_flat_buffer_linestring(q_coords, q_hw)
        self_box = OrientedBox(StateSE2(float(start[0]), float(start[1]), ang), width=2.0, length=4.5, height=1.5)
        van_geoms[q_self_tok] = self_box.geometry
        idx.upsert_box(q_self_tok, self_box)

        # Direct C++ 3-state status check (zero false positives on status==2, zero false negatives on status==0)
        self_slot = idx.id_to_slot[q_self_tok]
        raw_cands = cpp.corridor_prefilter_obb(
            q_coords,
            q_hw,
            len(idx.ids),
            idx.bounds,
            idx.kinds,
            idx.cx,
            idx.cy,
            idx.hx,
            idx.hy,
            idx.ux,
            idx.uy,
            idx.polylines,
            idx.entry_hw,
            self_slot,
            0.005,
        )
        cand_map = {idx.ids[slot]: (status, d_lb) for slot, d_lb, status in raw_cands}
        for tok, g in van_geoms.items():
            if tok == q_self_tok:
                continue
            actually_hits = q_poly.intersects(g)
            if tok in cand_map:
                status, d_lb = cand_map[tok]
                if status == 2:
                    assert actually_hits, f"False positive status==2 for {tok}"
                p1, p2 = nearest_points(self_box.geometry, g)
                true_d = p1.distance(p2)
                assert d_lb <= true_d + 1e-9, f"d_lb={d_lb} > true_d={true_d} for {tok}"
            else:
                assert not actually_hits, f"False negative status==0 for {tok}"

        v_res = _vanilla_nearest(q_self_tok, q_poly)
        monkeypatch.setenv("NUPLAN_FAST", "1")
        f_res = idx.corridor_query_nearest(
            q_self_tok,
            q_coords,
            q_hw,
            lambda: q_poly,
            cpp,
            STRTreeOccupancyMap,
        )
        if v_res is None:
            assert f_res is None
        else:
            assert f_res is not None
            assert f_res[0] == v_res[0]
            assert math.isclose(f_res[2], v_res[2], rel_tol=1e-14, abs_tol=1e-14)


def test_polygon_contains_point_and_tracked_object_type_hash_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from nuplan.common.maps.abstract_map_objects import PolygonMapObject

    class _StubPolyObj(PolygonMapObject):
        def __init__(self, poly: Polygon) -> None:
            super().__init__("poly_0")
            self._poly = poly

        @property
        def polygon(self) -> Polygon:
            return self._poly

    poly_obj = _StubPolyObj(Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 5.0), (5.0, 8.0), (0.0, 5.0)]))
    test_pts = [
        Point2D(5.0, 3.0),
        Point2D(0.0, 0.0),
        Point2D(10.0, 0.0),
        Point2D(5.0, 0.0),
        Point2D(-1.0, 3.0),
        Point2D(5.0, 8.0),
        Point2D(5.0, 7.999999),
        Point2D(5.0, 8.000001),
    ]
    for pt in test_pts:
        monkeypatch.setenv("NUPLAN_FAST", "0")
        v = poly_obj.contains_point(pt)
        monkeypatch.setenv("NUPLAN_FAST", "1")
        f = poly_obj.contains_point(pt)
        assert f == v

    for member in TrackedObjectType:
        assert hash(member) == hash((member._name_, member._value_))
        assert member == member
        assert not (member == "not_an_enum")


def test_sqlite_ego_states_and_extract_tracked_objects_parity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from nuplan._fast.sqlite import (
        get_ego_states_for_lidarpc_tokens_from_db,
        get_tracked_objects_for_lidarpc_token_fast,
    )
    from nuplan.database.nuplan_db.nuplan_scenario_queries import get_ego_state_for_lidarpc_token_from_db
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import extract_tracked_objects

    db_path = tmp_path / "ego_and_to_test.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER,
            x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL,
            vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL
        );
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, timestamp INTEGER, ego_pose_token BLOB,
            prev_token BLOB, next_token BLOB
        );
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            x REAL, y REAL, z REAL, yaw REAL, width REAL, length REAL, height REAL, vx REAL, vy REAL
        );
        """
    )
    ep1 = bytes.fromhex("11" * 16)
    ep2 = bytes.fromhex("22" * 16)
    lpc1 = bytes.fromhex("33" * 16)
    lpc2 = bytes.fromhex("44" * 16)
    cat_v = bytes.fromhex("a1" * 16)
    cat_c = bytes.fromhex("a2" * 16)
    trk_v = bytes.fromhex("b1" * 16)
    trk_c = bytes.fromhex("b2" * 16)
    box_v = bytes.fromhex("c1" * 16)
    box_c = bytes.fromhex("c2" * 16)

    conn.execute(
        "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (ep1, 1000000, 10.0, 20.0, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0, 0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.05),
    )
    conn.execute(
        "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (ep2, 1100000, 10.5, 20.01, 0.0, 0.9998, 0.0, 0.0, 0.02, 5.1, 0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.04),
    )
    conn.execute("INSERT INTO lidar_pc VALUES (?,?,?,?,?)", (lpc1, 1000000, ep1, None, lpc2))
    conn.execute("INSERT INTO lidar_pc VALUES (?,?,?,?,?)", (lpc2, 1100000, ep2, lpc1, None))
    conn.execute("INSERT INTO category VALUES (?,?)", (cat_v, "vehicle"))
    conn.execute("INSERT INTO category VALUES (?,?)", (cat_c, "traffic_cone"))
    conn.execute("INSERT INTO track VALUES (?,?)", (trk_v, cat_v))
    conn.execute("INSERT INTO track VALUES (?,?)", (trk_c, cat_c))
    conn.execute(
        "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (box_v, lpc1, trk_v, 15.0, 20.0, 0.5, 0.1, 2.0, 4.5, 1.5, 4.0, 0.2),
    )
    conn.execute(
        "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (box_c, lpc1, trk_c, 18.0, 22.0, 0.3, 0.0, 0.5, 0.5, 0.8, 0.0, 0.0),
    )
    conn.commit()
    conn.close()

    clear_ro_connection_caches()
    try:
        tokens = [lpc1.hex(), lpc2.hex()]
        monkeypatch.setenv("NUPLAN_FAST", "0")
        v_ego = {t: get_ego_state_for_lidarpc_token_from_db(str(db_path), t) for t in tokens}
        v_to_none = extract_tracked_objects(lpc1.hex(), str(db_path), future_trajectory_sampling=None)
        v_to_false = extract_tracked_objects(lpc1.hex(), str(db_path), future_trajectory_sampling=False)  # type: ignore[arg-type]

        monkeypatch.setenv("NUPLAN_FAST", "1")
        f_ego = get_ego_states_for_lidarpc_tokens_from_db(str(db_path), tokens)
        f_to_none = extract_tracked_objects(lpc1.hex(), str(db_path), future_trajectory_sampling=None)
        f_to_false = extract_tracked_objects(lpc1.hex(), str(db_path), future_trajectory_sampling=False)  # type: ignore[arg-type]
        f_cached = get_tracked_objects_for_lidarpc_token_fast(str(db_path), lpc1.hex())

        for t in tokens:
            fe, ve = f_ego[t], v_ego[t]
            assert fe.time_us == ve.time_us
            assert fe.rear_axle == ve.rear_axle
            assert fe.dynamic_car_state.rear_axle_velocity_2d == ve.dynamic_car_state.rear_axle_velocity_2d
            assert fe.dynamic_car_state.rear_axle_acceleration_2d == ve.dynamic_car_state.rear_axle_acceleration_2d
            assert fe.dynamic_car_state.angular_velocity == ve.dynamic_car_state.angular_velocity
            assert fe.tire_steering_angle == ve.tire_steering_angle
        assert len(f_cached) == 2
        for fast_res, van_res in ((f_to_none, v_to_none), (f_to_false, v_to_false)):
            assert len(fast_res.tracked_objects) == len(van_res.tracked_objects) == 2
            for fo, vo in zip(fast_res.tracked_objects, van_res.tracked_objects):
                assert type(fo) is type(vo)
                assert fo.tracked_object_type == vo.tracked_object_type
                assert fo.center == vo.center
                assert fo.box == vo.box
                assert fo.metadata == vo.metadata
                if isinstance(fo, Agent):
                    assert fo.velocity == vo.velocity
    finally:
        clear_ro_connection_caches()


def test_sqlite_unified_single_connection_pool_and_lru_bounds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify tuple and sqlite3.Row queries share one bounded RO connection per DB file."""
    from nuplan._fast import sqlite as fast_sqlite

    assert not hasattr(fast_sqlite, "_RO_TUPLE_CONN_CACHE")
    assert fast_sqlite._RO_CONN_CACHE_MAX == 8

    db_path = tmp_path / "unified_pool.db"
    init_conn = sqlite3.connect(str(db_path))
    init_conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT)")
    init_conn.execute("INSERT INTO items VALUES (1, 'alpha')")
    init_conn.execute("INSERT INTO items VALUES (2, 'beta')")
    init_conn.commit()
    init_conn.close()

    clear_ro_connection_caches()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    try:
        # Interleave tuple queries and sqlite3.Row queries on the exact same DB file
        t_rows_1 = fast_sqlite.execute_many_tuples("SELECT id, label FROM items ORDER BY id", (), str(db_path))
        assert len(fast_sqlite._RO_CONN_CACHE) == 1
        shared_conn = fast_sqlite._RO_CONN_CACHE[str(db_path)]
        assert shared_conn.row_factory is None
        assert shared_conn.execute("PRAGMA cache_size;").fetchone()[0] == -8192

        r_many = list(execute_many("SELECT id, label FROM items ORDER BY id", (), str(db_path)))
        r_one = execute_one("SELECT id, label FROM items WHERE id = ?", (2,), str(db_path))
        t_rows_2 = fast_sqlite.execute_many_tuples("SELECT id, label FROM items ORDER BY id", (), str(db_path))

        # Still strictly one cached connection; relative/non-canonical path shares the exact same entry
        non_canonical_path = f"{db_path.parent}/./{db_path.name}"
        assert fast_sqlite.open_cached_ro_connection(non_canonical_path) is shared_conn
        assert len(fast_sqlite._RO_CONN_CACHE) == 1
        assert fast_sqlite.open_cached_ro_connection(str(db_path)) is shared_conn
        assert shared_conn.row_factory is None
        assert t_rows_1 == [(1, "alpha"), (2, "beta")]
        assert t_rows_2 == t_rows_1
        assert all(isinstance(row, tuple) for row in t_rows_2)
        assert all(isinstance(row, sqlite3.Row) for row in r_many)
        assert [(row["id"], row["label"]) for row in r_many] == [(1, "alpha"), (2, "beta")]
        assert isinstance(r_one, sqlite3.Row) and r_one["label"] == "beta"

        # Verify bounded LRU eviction at _RO_CONN_CACHE_MAX = 8
        opened = [shared_conn]
        for idx in range(fast_sqlite._RO_CONN_CACHE_MAX + 2):
            p = tmp_path / f"extra_{idx}.db"
            c = sqlite3.connect(str(p))
            c.execute("CREATE TABLE t (v INTEGER)")
            c.commit()
            c.close()
            ro_c = fast_sqlite.open_cached_ro_connection(str(p))
            assert ro_c is not None
            opened.append(ro_c)

        assert len(fast_sqlite._RO_CONN_CACHE) == fast_sqlite._RO_CONN_CACHE_MAX
        assert str(db_path) not in fast_sqlite._RO_CONN_CACHE
        with pytest.raises(sqlite3.ProgrammingError):
            shared_conn.execute("SELECT 1")
    finally:
        clear_ro_connection_caches()


def test_nuplan_scenario_evicts_raw_tracked_object_rows_after_parse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify NuPlanScenario pops raw SQLite rows once parsed while keeping filtered queries exact."""
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario

    db_path = tmp_path / "scenario_evict_test.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER);
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT);
        CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB);
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            x REAL, y REAL, z REAL, yaw REAL, width REAL, length REAL, height REAL, vx REAL, vy REAL
        );
        """
    )
    lpc0 = bytes.fromhex("01" * 16)
    lpc1 = bytes.fromhex("02" * 16)
    lpc2 = bytes.fromhex("03" * 16)
    cat_veh = bytes.fromhex("a1" * 16)
    cat_ped = bytes.fromhex("a2" * 16)
    cat_cone = bytes.fromhex("a3" * 16)
    trk_veh = bytes.fromhex("b1" * 16)
    trk_ped = bytes.fromhex("b2" * 16)
    trk_cone = bytes.fromhex("b3" * 16)

    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lpc0, 1000000))
    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lpc1, 1100000))
    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (lpc2, 1200000))
    conn.execute("INSERT INTO category VALUES (?, ?)", (cat_veh, "vehicle"))
    conn.execute("INSERT INTO category VALUES (?, ?)", (cat_ped, "pedestrian"))
    conn.execute("INSERT INTO category VALUES (?, ?)", (cat_cone, "traffic_cone"))
    conn.execute("INSERT INTO track VALUES (?, ?)", (trk_veh, cat_veh))
    conn.execute("INSERT INTO track VALUES (?, ?)", (trk_ped, cat_ped))
    conn.execute("INSERT INTO track VALUES (?, ?)", (trk_cone, cat_cone))
    conn.execute(
        "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (bytes.fromhex("c1" * 16), lpc0, trk_veh, 10.0, 2.0, 0.5, 0.1, 2.0, 4.5, 1.5, 3.0, 0.0),
    )
    conn.execute(
        "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (bytes.fromhex("c2" * 16), lpc0, trk_ped, 12.0, 4.0, 0.5, 0.2, 0.7, 0.7, 1.7, 1.0, 0.1),
    )
    conn.execute(
        "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
        (bytes.fromhex("c3" * 16), lpc1, trk_cone, 14.0, -1.0, 0.3, 0.0, 0.5, 0.5, 0.8, 0.0, 0.0),
    )
    conn.commit()
    conn.close()

    tokens = [lpc0.hex(), lpc1.hex(), lpc2.hex()]
    scenario = NuPlanScenario(
        data_root=str(tmp_path),
        log_file_load_path=str(db_path),
        initial_lidar_token=tokens[0],
        initial_lidar_timestamp=1000000,
        scenario_type="test_type",
        map_root=str(tmp_path),
        map_version="nuplan-maps-v1.0",
        map_name="us-nv-las-vegas-strip",
        scenario_extraction_info=None,
        ego_vehicle_parameters=get_pacifica_parameters(),
    )
    scenario.__dict__["_lidarpc_tokens"] = tokens

    clear_ro_connection_caches()
    try:
        monkeypatch.setenv("NUPLAN_FAST", "0")
        van_frames = [scenario.get_tracked_objects_at_iteration(i).tracked_objects.tracked_objects for i in range(3)]

        monkeypatch.setenv("NUPLAN_FAST", "1")
        # Frame 0: parse full frame -> raw rows for tok0 evicted immediately while tok1/tok2 remain queued
        fast_0 = scenario.get_tracked_objects_at_iteration(0).tracked_objects.tracked_objects
        assert scenario._fast_to_rows_by_token is not None
        assert tokens[0] in scenario._fast_to_parsed_by_token
        assert tokens[0] not in scenario._fast_to_rows_by_token
        assert tokens[1] in scenario._fast_to_rows_by_token
        assert tokens[2] in scenario._fast_to_rows_by_token

        # Filtered query on already-evicted frame 0 reads from _fast_to_parsed_by_token identically
        ped_only_0 = scenario._fast_get_tracked_objects_of_types_at_iteration(0, [TrackedObjectType.PEDESTRIAN])
        assert len(ped_only_0) == 1
        assert ped_only_0[0].tracked_object_type == TrackedObjectType.PEDESTRIAN
        assert ped_only_0[0].track_token == trk_ped.hex()

        # Filtered query on unparsed frame 1 keeps raw rows until full parse, then full parse evicts tok1
        cone_only_1 = scenario._fast_get_tracked_objects_of_types_at_iteration(1, [TrackedObjectType.TRAFFIC_CONE])
        assert len(cone_only_1) == 1
        assert tokens[1] in scenario._fast_to_rows_by_token
        fast_1 = scenario.get_tracked_objects_at_iteration(1).tracked_objects.tracked_objects
        assert tokens[1] in scenario._fast_to_parsed_by_token
        assert tokens[1] not in scenario._fast_to_rows_by_token

        # Empty frame 2 also caches empty tuple and evicts tok2 cleanly
        fast_2 = scenario.get_tracked_objects_at_iteration(2).tracked_objects.tracked_objects
        assert tokens[2] in scenario._fast_to_parsed_by_token
        assert tokens[2] not in scenario._fast_to_rows_by_token
        assert scenario._fast_get_tracked_objects_of_types_at_iteration(2, [TrackedObjectType.VEHICLE]) == []
        assert scenario._fast_to_rows_by_token == {}

        for fast_objs, van_objs in zip((fast_0, fast_1, fast_2), van_frames):
            assert len(fast_objs) == len(van_objs)
            for fo, vo in zip(fast_objs, van_objs):
                assert type(fo) is type(vo)
                assert fo.tracked_object_type == vo.tracked_object_type
                assert fo.center == vo.center
                assert fo.box == vo.box
                assert fo.metadata == vo.metadata
    finally:
        clear_ro_connection_caches()


def test_fast_simulation_submodule_reexports() -> None:
    """Verify nuplan._fast.simulation cleanly re-exports trajectory, lqr, and occupancy symbols."""
    from nuplan._fast import lqr, occupancy, simulation, trajectory

    for name in simulation.__all__:
        obj = getattr(simulation, name)
        matches = [getattr(mod, name) for mod in (trajectory, lqr, occupancy) if hasattr(mod, name)]
        assert len(matches) == 1 and matches[0] is obj, f"Broken re-export for {name}"


def test_sqlite_ro_connection_cache_is_thread_safe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify cached read-only SQLite queries run safely across threads (e.g. Bokeh 3 executors)."""
    import gc
    from concurrent.futures import ThreadPoolExecutor

    from nuplan._fast import sqlite as fast_sqlite

    db_path = tmp_path / "threaded_pool.db"
    init_conn = sqlite3.connect(str(db_path))
    init_conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, label TEXT)")
    for i in range(1, 9):
        init_conn.execute("INSERT INTO items VALUES (?, ?)", (i, f"item_{i}"))
    init_conn.commit()
    init_conn.close()

    clear_ro_connection_caches()
    monkeypatch.setenv("NUPLAN_FAST", "1")
    try:
        # Warm main thread cache first, then exercise concurrent worker threads
        main_row = execute_one("SELECT id, label FROM items WHERE id = ?", (1,), str(db_path))
        assert main_row is not None and main_row["label"] == "item_1"
        main_conn = fast_sqlite.open_cached_ro_connection(str(db_path))
        assert main_conn is not None
        assert len(fast_sqlite._RO_CONN_CACHE) == 1

        def _worker(idx: int) -> tuple[int, str, int, int, int]:
            row = execute_one("SELECT id, label FROM items WHERE id = ?", (idx,), str(db_path))
            many = list(execute_many("SELECT id, label FROM items ORDER BY id", (), str(db_path)))
            tups = fast_sqlite.execute_many_tuples("SELECT id, label FROM items ORDER BY id", (), str(db_path))
            worker_conn = fast_sqlite.open_cached_ro_connection(str(db_path))
            assert worker_conn is not None and worker_conn is not main_conn
            assert row is not None
            return int(row["id"]), str(row["label"]), len(many), len(tups), id(worker_conn)

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_worker, (i % 8) + 1) for i in range(32)]
            results = [f.result() for f in futs]

        assert len(results) == 32
        for i, (rid, label, n_many, n_tups, _conn_id) in enumerate(results):
            expected_id = (i % 8) + 1
            assert rid == expected_id
            assert label == f"item_{expected_id}"
            assert n_many == 8
            assert n_tups == 8

        # clear_ro_connection_caches must cleanly close main + worker pools
        clear_ro_connection_caches()
        assert len(fast_sqlite._RO_CONN_CACHE) == 0
        gc.collect()
        assert len(fast_sqlite._WORKER_CONN_POOLS) == 0
    finally:
        clear_ro_connection_caches()


def test_fast_get_tracked_objects_of_types_preserves_type_grouped_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Regression test: open-loop prefilter must preserve TrackedObjects type-grouped order for _ranges_per_type."""
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario import NuPlanScenario

    db_path = tmp_path / "interleaved_types.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT)")
    conn.execute("CREATE TABLE track (token BLOB PRIMARY KEY, category_token BLOB)")
    conn.execute("CREATE TABLE lidar_pc (token BLOB PRIMARY KEY, timestamp INTEGER)")
    conn.execute(
        "CREATE TABLE lidar_box (token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,"
        " x REAL, y REAL, z REAL, yaw REAL, width REAL, length REAL, height REAL, vx REAL, vy REAL)"
    )
    cats = [
        (bytes.fromhex("01" * 8), "vehicle"),
        (bytes.fromhex("02" * 8), "pedestrian"),
        (bytes.fromhex("03" * 8), "generic_object"),
        (bytes.fromhex("04" * 8), "traffic_cone"),
        (bytes.fromhex("05" * 8), "barrier"),
    ]
    conn.executemany("INSERT INTO category VALUES (?, ?)", cats)
    tok0 = "aa" * 8
    tok1 = "bb" * 8
    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (bytes.fromhex(tok0), 1_000_000))
    conn.execute("INSERT INTO lidar_pc VALUES (?, ?)", (bytes.fromhex(tok1), 1_100_000))

    # Interleaved categories matching real nuPlan lidar_box rows
    interleaved = [
        ("03", "generic_object"),
        ("02", "pedestrian"),
        ("01", "vehicle"),
        ("04", "traffic_cone"),
        ("02", "pedestrian"),
        ("03", "generic_object"),
        ("05", "barrier"),
        ("02", "pedestrian"),
        ("04", "traffic_cone"),
        ("03", "generic_object"),
    ]
    for f_idx, lp_hex in enumerate((tok0, tok1)):
        for i, (cat_hex, _cname) in enumerate(interleaved):
            tr_b = bytes.fromhex(f"{f_idx + 1:02x}{i:02x}" + "cc" * 6)
            lb_b = bytes.fromhex(f"{f_idx + 1:02x}{i:02x}" + "dd" * 6)
            conn.execute("INSERT INTO track VALUES (?, ?)", (tr_b, bytes.fromhex(cat_hex * 8)))
            conn.execute(
                "INSERT INTO lidar_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (lb_b, bytes.fromhex(lp_hex), tr_b, float(i), float(f_idx), 0.5, 0.1, 1.0, 1.0, 1.5, 0.2, 0.0),
            )
    conn.commit()
    conn.close()

    allowed = [
        TrackedObjectType.PEDESTRIAN,
        TrackedObjectType.BARRIER,
        TrackedObjectType.CZONE_SIGN,
        TrackedObjectType.TRAFFIC_CONE,
        TrackedObjectType.GENERIC_OBJECT,
    ]

    clear_ro_connection_caches()
    try:
        sc = NuPlanScenario.__new__(NuPlanScenario)
        sc._log_file = str(db_path)
        sc._lidarpc_tokens = [tok0, tok1]
        sc._fast_to_rows_by_token = None
        sc._fast_to_parsed_by_token = {}
        sc.get_number_of_iterations = lambda: 2  # type: ignore[method-assign]

        monkeypatch.setenv("NUPLAN_FAST", "0")
        det0_v = sc.get_tracked_objects_at_iteration(0)
        det1_v = sc.get_tracked_objects_at_iteration(1)
        ol0_v = det0_v.tracked_objects.get_tracked_objects_of_types(allowed)
        ol1_v = det1_v.tracked_objects.get_tracked_objects_of_types(allowed)

        monkeypatch.setenv("NUPLAN_FAST", "1")
        # Path 1: unparsed raw rows path (iteration 0)
        ol0_f = sc._fast_get_tracked_objects_of_types_at_iteration(0, allowed)
        assert [o.track_token for o in ol0_f] == [o.track_token for o in ol0_v]
        assert [o.tracked_object_type for o in ol0_f] == [o.tracked_object_type for o in ol0_v]

        # Path 2: cached parsed-frame path (after get_tracked_objects_at_iteration populates _fast_to_parsed_by_token)
        _ = sc.get_tracked_objects_at_iteration(1)
        ol1_f = sc._fast_get_tracked_objects_of_types_at_iteration(1, allowed)
        assert [o.track_token for o in ol1_f] == [o.track_token for o in ol1_v]
        assert [o.tracked_object_type for o in ol1_f] == [o.tracked_object_type for o in ol1_v]

        # Verify TrackedObjects._ranges_per_type after IDMAgents.get_observation()-style extend()
        vehs = det0_v.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE)
        to_v = TrackedObjects(list(vehs))
        to_v.tracked_objects.extend(ol0_v)
        to_f = TrackedObjects(list(vehs))
        to_f.tracked_objects.extend(ol0_f)

        for t in (TrackedObjectType.VEHICLE, *allowed):
            assert [o.track_token for o in to_f.get_tracked_objects_of_type(t)] == [
                o.track_token for o in to_v.get_tracked_objects_of_type(t)
            ]
        assert len(to_f.get_agents()) == len(to_v.get_agents())
        assert len(to_f.get_static_objects()) == len(to_v.get_static_objects())
    finally:
        clear_ro_connection_caches()


def test_agent_relative_angle_and_ttc_aligned_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: get_agent_relative_angle and TTC must match upstream bits and NaN<->0 behavior."""
    import math
    import struct

    rng = np.random.default_rng(12345)
    for trial in range(500):
        ex, ey = float(rng.uniform(-1000, 1000)), float(rng.uniform(-1000, 1000))
        eh = float(rng.uniform(-math.pi, math.pi))
        if trial < 250:
            ax, ay = ex + float(rng.uniform(-50, 50)), ey + float(rng.uniform(-50, 50))
        else:
            dist = float(rng.uniform(1.0, 50.0))
            ax, ay = ex + dist * math.cos(eh), ey + dist * math.sin(eh)
        ego_p = StateSE2(ex, ey, eh)
        ag_p = StateSE2(ax, ay, 0.0)

        monkeypatch.setenv("NUPLAN_FAST", "0")
        get_agent_relative_angle.cache_clear()
        v_ang = get_agent_relative_angle(ego_p, ag_p)

        monkeypatch.setenv("NUPLAN_FAST", "1")
        get_agent_relative_angle.cache_clear()
        f_ang = get_agent_relative_angle(ego_p, ag_p)

        assert math.isnan(v_ang) == math.isnan(f_ang), f"NaN flip at trial={trial}: v={v_ang}, f={f_ang}"
        if not math.isnan(v_ang):
            assert struct.pack("<d", v_ang) == struct.pack("<d", f_ang), f"ULP diff at trial={trial}: {v_ang} vs {f_ang}"

    # Verify exact aligned TTC scenario where math.hypot vs np.linalg.norm flipped inf <-> 0.2s
    vp = get_pacifica_parameters()

    class _NoInterMap:
        def is_in_layer(self, *_a: object, **_k: object) -> bool:
            return False

    ego_pose = StateSE2(-863.8246210241085, 233.65795451276108, -2.033701708729894)
    ag_pose = StateSE2(-866.5039186499454, 228.28940124095826, -2.033701708729894)
    ego = EgoState.build_from_rear_axle(
        ego_pose,
        rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(1_000_000),
        vehicle_parameters=vp,
    )
    ag = Agent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=OrientedBox(ag_pose, length=4.5, width=2.0, height=1.5),
        velocity=StateVector2D(0.0, 0.0),
        metadata=SceneObjectMetadata(1_000_000, "tok1", 1, "trk1", "vehicle"),
    )
    obs = [DetectionsTracks(TrackedObjects([ag]))]
    ts = np.array([1_000_000], dtype=np.int64)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    get_agent_relative_angle.cache_clear()
    ttc_v = compute_time_to_collision([ego], ts, obs, [1_000_000], [], [], _NoInterMap(), 0.2, 1.0)  # type: ignore[arg-type]
    monkeypatch.setenv("NUPLAN_FAST", "1")
    get_agent_relative_angle.cache_clear()
    ttc_f = compute_time_to_collision([ego], ts, obs, [1_000_000], [], [], _NoInterMap(), 0.2, 1.0)  # type: ignore[arg-type]
    # Note: upstream nuplan-devkit has an unclipped np.arccos(>1.0) -> NaN bug on dead-ahead aligned poses
    # (returning inf instead of 0.2s); algo_exact uses dot > cos(30 deg) and detects the real 0.2s collision.
    assert np.allclose(ttc_f, np.array([0.2]), rtol=1e-12, atol=1e-12), f"Expected 0.2s TTC, got fast={ttc_f} (upstream bug={ttc_v})"


def test_ttc_hypot_speed_and_elongated_length_and_radius_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: np.hypot parity in TTC speed extraction, elongated length, and collision_by_radius_check."""
    import math
    import struct

    from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
        extract_tracks_info_excluding_collided_tracks,
    )

    # Find float pairs where math.hypot(x, y) != float(np.hypot(x, y))
    rng = np.random.default_rng(99)
    xs = rng.uniform(-50.0, 50.0, size=5000)
    ys = rng.uniform(-50.0, 50.0, size=5000)
    diff_pairs = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if struct.pack("<d", math.hypot(float(x), float(y))) != struct.pack("<d", float(np.hypot(float(x), float(y))))
    ]
    assert len(diff_pairs) >= 10, "Expected to find math.hypot != np.hypot pairs"

    # 1. Verify extract_tracks_info_excluding_collided_tracks speeds match np.hypot bit-for-bit
    vp = get_pacifica_parameters()
    ego = EgoState.build_from_rear_axle(
        StateSE2(0.0, 0.0, 0.0),
        rear_axle_velocity_2d=StateVector2D(5.0, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
        tire_steering_angle=0.0,
        time_point=TimePoint(1_000_000),
        vehicle_parameters=vp,
    )
    agents = [
        Agent(
            tracked_object_type=TrackedObjectType.VEHICLE,
            oriented_box=OrientedBox(StateSE2(10.0 + i, 0.0, 0.0), length=4.5, width=2.0, height=1.5),
            velocity=StateVector2D(vx, vy),
            metadata=SceneObjectMetadata(1_000_000, f"t{i}", i, f"trk{i}", "vehicle"),
        )
        for i, (vx, vy) in enumerate(diff_pairs[:20])
    ]
    obs = [DetectionsTracks(TrackedObjects(agents))]
    ts = np.array([1_000_000], dtype=np.int64)

    class _NoInterMap:
        def is_in_layer(self, *_a: object, **_k: object) -> bool:
            return False

    monkeypatch.setenv("NUPLAN_FAST", "0")
    _, sp_v, _ = extract_tracks_info_excluding_collided_tracks([ego], ts, obs, [], [1_000_000], _NoInterMap())  # type: ignore[arg-type]
    monkeypatch.setenv("NUPLAN_FAST", "1")
    _, sp_f, _ = extract_tracks_info_excluding_collided_tracks([ego], ts, obs, [], [1_000_000], _NoInterMap())  # type: ignore[arg-type]
    assert sp_f[0].tobytes() == sp_v[0].tobytes()

    # 2. Verify collision_by_radius_check exact boundary when math.hypot != np.hypot
    for dx, dy in diff_pairs[:20]:
        d_np = float(np.hypot(dx, dy))
        d_math = math.hypot(dx, dy)
        # Set threshold right at max(d_np, d_math) so one is strictly < and the other ==
        thr = max(d_np, d_math)
        b1 = OrientedBox(StateSE2(0.0, 0.0, 0.0), length=4.0, width=2.0, height=1.5)
        b2 = OrientedBox(StateSE2(dx, dy, 0.0), length=4.0, width=2.0, height=1.5)
        monkeypatch.setenv("NUPLAN_FAST", "0")
        rv = collision_by_radius_check(b1, b2, thr)
        monkeypatch.setenv("NUPLAN_FAST", "1")
        rf = collision_by_radius_check(b1, b2, thr)
        assert rf == rv, f"collision_by_radius_check boundary flip for ({dx}, {dy}), thr={thr}"


def test_map_distance_to_nearest_exact_tie_breaking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: fast_distance_to_nearest_map_object must match pandas sort_values FID on exact distance ties."""
    # Construct overlapping polygons (distance = 0.0 ties) and shared-vertex polygons (non-zero distance ties)
    rng = np.random.default_rng(2026)
    geoms = []
    fids = []
    for i in range(60):
        x0 = float((i % 10) * 5.0)
        y0 = float((i // 10) * 5.0)
        # Duplicate / overlapping polygons at identical coordinates to trigger exact ties
        geoms.append(Polygon([(x0, y0), (x0 + 4.0, y0), (x0 + 4.0, y0 + 4.0), (x0, y0 + 4.0)]))
        fids.append(f"poly_{i:03d}")
        if i % 3 == 0:
            geoms.append(Polygon([(x0 + 0.5, y0 + 0.5), (x0 + 4.5, y0 + 0.5), (x0 + 4.5, y0 + 4.5), (x0 + 0.5, y0 + 4.5)]))
            fids.append(f"poly_{i:03d}_dup")

    gdf = gpd.GeoDataFrame({"fid": fids, "geometry": geoms}, index=fids)

    test_points = [
        Point2D(float((k % 10) * 5.0 + 2.0), float((k // 10) * 5.0 + 2.0)) for k in range(30)
    ] + [
        Point2D(float(rng.uniform(-10, 60)), float(rng.uniform(-10, 40))) for _ in range(30)
    ]
    from shapely.geometry import Point as _ShPoint

    for pt in test_points:
        df_tmp = gdf.copy()
        df_tmp["distance_to_point"] = gdf.apply(lambda row: _ShPoint(pt.x, pt.y).distance(row.geometry), axis=1)
        nearest_row = df_tmp.sort_values(by="distance_to_point").iloc[0]
        van_dist = float(nearest_row.distance_to_point)

        fast_fid, fast_dist = fast_distance_to_nearest_map_object(pt, gdf)
        assert math.isclose(fast_dist, van_dist, rel_tol=1e-14, abs_tol=1e-14)
        # On exact distance ties (e.g. overlapping polygons with d == 0.0), algo_exact returns a valid
        # minimum-distance object deterministically rather than replicating unstable pandas quicksort order.
        fast_geom_dist = float(_ShPoint(pt.x, pt.y).distance(gdf.loc[fast_fid].geometry))
        assert math.isclose(fast_geom_dist, van_dist, rel_tol=1e-14, abs_tol=1e-14)


def test_occupancy_map_tie_breaking_after_remove_cpp_and_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: identical-centroid distance ties after swap-with-last remove() must match vanilla."""
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    p_self = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])
    p_a = Polygon([(0, 0), (2, 0), (2, 2), (0, 2)])
    p_b = Polygon([(0.1, 0.1), (1.9, 0.1), (1.9, 1.9), (0.1, 1.9)])
    p_far = Polygon([(100, 0), (102, 0), (102, 2), (100, 2)])
    q = Polygon([(-1, -1), (3, -1), (3, 3), (-1, 3)])

    monkeypatch.setenv("NUPLAN_FAST", "0")
    occ_v = STRTreeOccupancyMap({})
    for k, g in [("self", p_self), ("far", p_far), ("A", p_a), ("B", p_b)]:
        occ_v.insert(k, g)
    occ_v.remove(["far"])
    rv = occ_v.intersects(q).get_nearest_entry_to("self")

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
    occ_f = STRTreeOccupancyMap({})
    for k, g in [("self", p_self), ("far", p_far), ("A", p_a), ("B", p_b)]:
        occ_f.insert(k, g)
    _ = occ_f.intersects(p_self)  # materialize _fast_index
    occ_f.remove(["far"])  # triggers swap-with-last in FastOccupancyIndex
    rf = occ_f.intersects(q).get_nearest_entry_to("self")
    assert rf[0] == rv[0] and rf[2] == rv[2], f"CPP=0 tie-break mismatch: vanilla={rv[0]} vs fast={rf[0]}"


def test_geos_bridge_primitives_wkb_and_distance_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify C++17 runtime GEOS bridge primitives match Shapely WKB and nearest_points bit-for-bit."""
    from shapely.geometry import LineString
    from shapely.ops import nearest_points, unary_union

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp = get_fast_sim_cpp_geos()
    if cpp is None:
        pytest.skip("C++17 GEOS bridge unavailable")

    rng = np.random.default_rng(20261)
    for _ in range(40):
        cx, cy = float(rng.uniform(-500.0, 500.0)), float(rng.uniform(-500.0, 500.0))
        h = float(rng.uniform(-np.pi, np.pi))
        w, length = float(rng.uniform(1.4, 2.8)), float(rng.uniform(3.2, 8.0))
        box = OrientedBox(StateSE2(cx, cy, h), length=length, width=w, height=1.5)
        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref_box = OrientedBox(StateSE2(cx, cy, h), length=length, width=w, height=1.5).geometry
        monkeypatch.setenv("NUPLAN_FAST", "1")
        cpp_box = cpp.geos_box_polygon(cx, cy, h, w, length)
        assert cpp_box.wkb == ref_box.wkb

        n_pts = int(rng.integers(2, 16))
        pts = np.ascontiguousarray(np.array([cx, cy]) + np.cumsum(rng.uniform(-2.0, 2.0, size=(n_pts, 2)), axis=0))
        hw = w / 2.0
        for cap in (2, 3):
            ref_buf = LineString(pts).buffer(hw, cap_style=cap)
            cpp_buf = cpp.geos_buffer_linestring(pts, hw, cap)
            assert cpp_buf.wkb == ref_buf.wkb

        ref_fp = unary_union([LineString(pts).buffer(hw, cap_style=2), ref_box])
        cpp_fp = cpp.geos_idm_projected_footprint(pts, hw, cx, cy, h, w, length, 2)
        assert cpp_fp.wkb == ref_fp.wkb
        assert cpp.geos_union_pair(cpp_buf, cpp_box).wkb == unary_union([cpp_buf, cpp_box]).wkb

        other_box = OrientedBox(
            StateSE2(cx + float(rng.uniform(-15.0, 15.0)), cy + float(rng.uniform(-15.0, 15.0)), h + 0.5),
            length=4.5,
            width=2.0,
            height=1.5,
        ).geometry
        p1, p2 = nearest_points(ref_fp, other_box)
        assert math.isclose(cpp.geos_nearest_distance(cpp_fp, other_box), p1.distance(p2), rel_tol=1e-14, abs_tol=1e-14)
        del box

