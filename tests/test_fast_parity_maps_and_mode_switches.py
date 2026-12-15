"""Late-round (rounds 10-14, live mode-switch) bit-exact parity regression tests."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

from nuplan._fast.maps import (
    fast_distance_to_nearest_map_object,
    fast_distances_to_nearest_map_object,
)
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.car_footprint import CarFootprint
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import (
    Point2D,
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory


@pytest.fixture(autouse=True)
def _force_bit_exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scope legacy bit-exact parity tests to NUPLAN_MATH_MODE=bit_exact."""
    monkeypatch.setenv("NUPLAN_MATH_MODE", "bit_exact")



def test_round10_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent bit_exact regression tests for Round 10 findings.

    Covers:
    1. R10-B1: KinematicBicycleModel.propagate_state with heading = +inf / -inf / nan must raise
       AssertionError("angle is not finite") identically to upstream (never ValueError from math.cos/sin)
       in both CPP=1 and CPP=0, without poisoning the trig cache for subsequent finite calls.
    """
    from nuplan._fast.config import math_mode
    from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel

    vp = get_pacifica_parameters()
    cmd = DynamicCarState.build_from_rear_axle(
        vp.rear_axle_to_center, StateVector2D(0.0, 0.0), StateVector2D(1.0, 0.0), tire_steering_rate=0.05
    )

    with math_mode("bit_exact"):
        for fast_flag, cpp_flag in (("0", "0"), ("1", "1"), ("1", "0")):
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            kb = KinematicBicycleModel(vp)
            for h_bad in (float("inf"), float("-inf"), float("nan")):
                e_bad = EgoState.build_from_rear_axle(
                    StateSE2(664000.0, 3997000.0, h_bad),
                    StateVector2D(5.0, 0.0),
                    StateVector2D(0.0, 0.0),
                    0.1,
                    TimePoint(0),
                    vp,
                )
                with pytest.raises(AssertionError, match="angle is not finite"):
                    kb.propagate_state(e_bad, cmd, TimePoint(100_000))

        # Subsequent finite propagation after non-finite calls must remain bit-exact vs NUPLAN_FAST=0
        e_ok = EgoState.build_from_rear_axle(
            StateSE2(664000.0, 3997000.0, 0.35),
            StateVector2D(8.0, 0.0),
            StateVector2D(0.2, 0.0),
            0.04,
            TimePoint(0),
            vp,
        )
        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref_st = KinematicBicycleModel(vp).propagate_state(e_ok, cmd, TimePoint(100_000))
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            kb = KinematicBicycleModel(vp)
            for h_bad in (float("inf"), float("-inf"), float("nan")):
                e_bad = EgoState.build_from_rear_axle(
                    StateSE2(664000.0, 3997000.0, h_bad),
                    StateVector2D(5.0, 0.0),
                    StateVector2D(0.0, 0.0),
                    0.1,
                    TimePoint(0),
                    vp,
                )
                with pytest.raises(AssertionError):
                    kb.propagate_state(e_bad, cmd, TimePoint(100_000))
            got_st = kb.propagate_state(e_ok, cmd, TimePoint(100_000))
            assert got_st.rear_axle.x == ref_st.rear_axle.x
            assert got_st.rear_axle.y == ref_st.rear_axle.y
            assert got_st.rear_axle.heading == ref_st.rear_axle.heading
            assert got_st.center.x == ref_st.center.x
            assert got_st.center.y == ref_st.center.y


def test_round11_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent bit_exact regression tests for Round 11 findings.

    Covers:
    1. R11-B1: IDMAgent.projected_footprint cache hit must refresh _full_agent_state and clear
       _requires_state_update so stationary agents produce identical predictions to upstream.
    2. R11-B2: get_velocity_shifted & get_acceleration_shifted must match upstream bit-for-bit
       on np.float32 inputs and when StateVector2D.array is mutated in-place.
    3. R11-B3: SimplePlanner straight-line bit_exact rollout preserves int(0) type on
       rear_axle_acceleration_2d.y for k >= 1 identically to upstream.
    """
    import struct

    from nuplan._fast.config import math_mode
    from nuplan.common.actor_state.dynamic_car_state import get_acceleration_shifted, get_velocity_shifted
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.idm.idm_states import IDMLeadAgentState
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
    from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    def _hex(v: float) -> str:
        return struct.pack(">d", float(v)).hex()

    class _DummyBaseline:
        def __init__(self) -> None:
            self.discrete_path = [StateSE2(float(i), 0.0, 0.0) for i in range(21)]

    class _DummyLane:
        def __init__(self) -> None:
            self.id = "lane_r11"
            self.baseline_path = _DummyBaseline()
            self.speed_limit_mps = 10.0

    def _make_stationary_idm() -> IDMAgent:
        return IDMAgent(
            start_iteration=0,
            initial_state=IDMInitialState(
                metadata=SceneObjectMetadata(0, "tok_r11", 1, "trk_r11"),
                tracked_object_type=TrackedObjectType.VEHICLE,
                box=OrientedBox(StateSE2(5.0, 0.0, 0.0), 4.5, 2.0, 1.5),
                velocity=StateVector2D(0.0, 0.0),
                path_progress=5.0,
                predictions=None,
            ),
            route=[_DummyLane()],  # type: ignore[list-item]
            policy=IDMPolicy(10.0, 1.0, 1.5, 1.5, 3.0),
            minimum_path_length=5.0,
        )

    with math_mode("bit_exact"):
        # 1. R11-B1: IDMAgent.projected_footprint cache hit refreshes state
        results_b1 = []
        for fast_flag, cpp_flag in (("0", "0"), ("1", "1"), ("1", "0")):
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            ag = _make_stationary_idm()
            _ = ag.projected_footprint
            ag.propagate(IDMLeadAgentState(progress=0.5, velocity=0.0, length_rear=2.0), 0.1)
            _ = ag.projected_footprint
            req_upd = ag._requires_state_update
            planned = ag.get_agent_with_planned_trajectory(6, 0.5)
            results_b1.append((req_upd, len(planned.predictions)))
        assert results_b1[0] == (False, 0)
        assert results_b1[1] == results_b1[0]
        assert results_b1[2] == results_b1[0]

        # 2. R11-B2: get_velocity_shifted & get_acceleration_shifted float32 + mutated .array
        d32 = StateVector2D(np.float32(1.4), np.float32(-0.3))
        v32 = StateVector2D(np.float32(10.1), np.float32(0.2))
        a32 = StateVector2D(np.float32(1.1), np.float32(-0.2))
        w32 = np.float32(0.7)
        al32 = np.float32(0.3)

        def _eval_shifted() -> tuple[str, ...]:
            vs = get_velocity_shifted(d32, v32, w32)
            as_ = get_acceleration_shifted(d32, a32, w32, al32)
            dm = StateVector2D(1.5, 0.0)
            vm = StateVector2D(5.0, 0.0)
            am = StateVector2D(1.0, 0.0)
            dm.array[0] = 3.25
            vm.array[0] = 12.5
            am.array[1] = -2.5
            vsm = get_velocity_shifted(dm, vm, 0.4)
            asm = get_acceleration_shifted(dm, am, 0.4, 0.2)
            return (_hex(vs.x), _hex(vs.y), _hex(as_.x), _hex(as_.y), _hex(vsm.x), _hex(vsm.y), _hex(asm.x), _hex(asm.y))

        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref_sh = _eval_shifted()
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            assert _eval_shifted() == ref_sh

        # 3. R11-B3: SimplePlanner straight-line acceleration_2d.y int(0) type parity
        vp = get_pacifica_parameters()
        e0 = EgoState.build_from_rear_axle(
            StateSE2(664000.0, 3997000.0, 0.3),
            StateVector2D(8.0, 0.0),
            StateVector2D(0.0, 0.0),
            0.0,
            TimePoint(1_000_000),
            vp,
        )
        hb = SimulationHistoryBuffer.initialize_from_list(1, [e0], [DetectionsTracks(TrackedObjects([]))], 0.5)
        for fast_flag, cpp_flag in (("0", "0"), ("1", "1"), ("1", "0")):
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            sp = SimplePlanner(horizon_seconds=1.5, sampling_time=0.5, acceleration=[1.5, 0.0], max_velocity=12.0, steering_angle=0.0)
            sp.initialize(PlannerInitialization([], StateSE2(664100.0, 3997000.0, 0.0), None))
            traj = sp.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(1_000_000), 0), hb, []))
            sts = traj.get_sampled_trajectory()
            for st in sts[1:]:
                ay = st.dynamic_car_state.rear_axle_acceleration_2d.y
                assert type(ay) is int and ay == 0


def test_round12_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Permanent regression suite for all 16 Round 12 bit_exact parity defects."""
    import math
    import sqlite3
    import struct

    import geopandas as gpd
    from shapely.errors import GEOSException
    from shapely.geometry import Point, Polygon

    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.maps import fast_get_all_rows_with_value
    from nuplan._fast.metrics import (
        MetricFileFastAggregator,
        fast_extract_tracks_info_excluding_collided_tracks,
        fast_find_new_collisions,
        fast_get_relevant_tracks,
        fast_savgol_filter,
    )
    from nuplan._fast.occupancy import fast_nearest_distance
    from nuplan._fast.sqlite import clear_ro_connection_caches, open_cached_ro_connection
    from nuplan.common.actor_state.oriented_box import collision_by_radius_check
    from nuplan.common.geometry.compute import principal_value
    from nuplan.common.utils.helpers import get_unique_incremental_track_id
    from nuplan.planning.simulation.controller.tracker.tracker_utils import (
        _fit_initial_velocity_and_acceleration_profile,
    )
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.observation.idm_agents import IDMAgents
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    vp = get_pacifica_parameters()

    def _hex(v: float) -> str:
        return struct.pack(">d", float(v)).hex()

    class _DummyBaseline:
        def __init__(self, pts: list[StateSE2]) -> None:
            self.discrete_path = pts
            self.length = sum(
                math.hypot(pts[i + 1].x - pts[i].x, pts[i + 1].y - pts[i].y) for i in range(len(pts) - 1)
            )

    class _DummyLane:
        def __init__(self, pts: list[StateSE2]) -> None:
            self.baseline_path = _DummyBaseline(pts)
            self.outgoing_edges: list[object] = []
            self.id = "lane_0"

    with math_mode("bit_exact"):
        for fast_flag, cpp_flag in (("0", "0"), ("1", "1"), ("1", "0")):
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)

            # B1: StateVector2D eager array conversion for None and huge int
            assert (StateVector2D(None, 0.0) == StateVector2D(None, 0.0)) is False  # type: ignore[arg-type]
            with pytest.raises(OverflowError):
                StateVector2D(10**400, 0.0)

            # B2: principal_value(10**400) raises upstream TypeError
            with pytest.raises(TypeError):
                principal_value(10**400)

            # B4: CarFootprint.rear_axle preserves float64 precision under NEP-50 float32 center
            rx = CarFootprint(StateSE2(np.float32(1000.1), np.float32(2000.2), 0.3), vp).rear_axle.x
            assert _hex(rx) == _hex(998.704228975325)

            # B5: collision_by_radius_check float32 parity
            b3 = OrientedBox(StateSE2(np.float32(0.0), np.float32(0.0), 0.0), 4.0, 2.0, 1.5)
            b4 = OrientedBox(StateSE2(np.float32(3.0), np.float32(3.3), 0.0), 4.0, 2.0, 1.5)
            assert collision_by_radius_check(b3, b4, radius_threshold=4.4598206857855196) is False

            # B6: create_path_from_se2 float32 parity
            f32 = np.float32
            p_end = create_path_from_se2(
                [
                    StateSE2(f32(0), f32(0), f32(0)),
                    StateSE2(f32(1.1), f32(2.3), f32(0.1)),
                    StateSE2(f32(4.7), f32(5.9), f32(0.2)),
                ]
            ).get_end_progress()
            assert _hex(p_end) == _hex(2.5495097637176514)

            # B7: clamp_progress NaN -> lo and -0.0 -> +0.0
            lane = _DummyLane([StateSE2(0.0, 0.0, 0.0), StateSE2(5.0, 0.0, 0.0), StateSE2(10.0, 0.0, 0.0)])
            init_st = IDMInitialState(
                SceneObjectMetadata(0, "ag", 1, "ag"),
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5),
                StateVector2D(5.0, 0.0),
                0.0,
                None,
            )
            ag = IDMAgent(0, init_st, [lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 5.0)
            assert ag._clamp_progress(float("nan")) == 0.0
            assert math.copysign(1.0, ag._clamp_progress(-0.0)) == 1.0

            # B8: SimplePlanner infinite speed raises AssertionError
            ego_inf = EgoState.build_from_rear_axle(
                StateSE2(0.0, 0.0, 0.0),
                StateVector2D(float("inf"), 0.0),
                StateVector2D(0.0, 0.0),
                0.0,
                TimePoint(0),
                vp,
            )
            sp = SimplePlanner(1.0, 0.5, [1.0, 0.0], max_velocity=5.0)
            buf = SimulationHistoryBuffer.initialize_from_list(1, [ego_inf], [DetectionsTracks(TrackedObjects([]))])
            with pytest.raises(AssertionError):
                sp.compute_planner_trajectory(PlannerInput(SimulationIteration(TimePoint(0), 0), buf))

            # B9: LQR M=1 dt=1e200 matches upstream FAST=0 (never raises OverflowError)
            if fast_flag == "0":
                try:
                    _b9_ref_val: object = _fit_initial_velocity_and_acceleration_profile(
                        np.array([[0.0, 0.0]]), np.array([0.0]), 1e200, 1e-4
                    )
                    _b9_ref_exc: type[BaseException] | None = None
                except np.linalg.LinAlgError as _e:
                    _b9_ref_val = None
                    _b9_ref_exc = type(_e)
            else:
                if _b9_ref_exc is not None:
                    with pytest.raises(_b9_ref_exc):
                        _fit_initial_velocity_and_acceleration_profile(
                            np.array([[0.0, 0.0]]), np.array([0.0]), 1e200, 1e-4
                        )
                else:
                    _b9_got = _fit_initial_velocity_and_acceleration_profile(
                        np.array([[0.0, 0.0]]), np.array([0.0]), 1e200, 1e-4
                    )
                    assert isinstance(_b9_ref_val, tuple)
                    assert (math.isnan(float(_b9_got[0])) and math.isnan(float(_b9_ref_val[0]))) or (
                        _hex(_b9_got[0]) == _hex(_b9_ref_val[0])
                    )
                    assert len(_b9_got[1]) == len(_b9_ref_val[1])
                    for _gv, _rv in zip(_b9_got[1], _b9_ref_val[1]):
                        assert (math.isnan(float(_gv)) and math.isnan(float(_rv))) or (_hex(_gv) == _hex(_rv))

            # B10: negative width/length boxes in occupancy map and collision broadphase
            omap = STRTreeOccupancyMap({})
            neg_ag = Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(0.0, 0.0, 0.0), -10.0, -6.0, 1.5),
                StateVector2D(0.0, 0.0),
                SceneObjectMetadata(0, "neg", 1, "neg"),
            )
            omap._fast_upsert_open_loop_boxes([neg_ag], get_fast_sim_cpp())
            assert omap.intersects(OrientedBox(StateSE2(0.0, 0.0, 0.0), 1.0, 1.0, 1.5).geometry).get_all_ids() == ["neg"]
            ego0 = EgoState.build_from_rear_axle(
                StateSE2(0.0, 0.0, 0.0), StateVector2D(0.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
            )
            tneg = Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(0.5, 0.0, 0.0), -10.0, -10.0, 1.5),
                StateVector2D(0.0, 0.0),
                SceneObjectMetadata(0, "tneg", 1, "tneg"),
            )
            cids, _ = fast_find_new_collisions(
                ego0, DetectionsTracks(TrackedObjects([tneg])), set(), lambda e, o: 0.0, lambda e, o: "c", lambda a, b, c: (a, b, c)
            )
            assert "tneg" in cids

            # B11: |h| = 2**54 sheared box in upsert_idm (intersects & corridor query)
            b_sh = OrientedBox(StateSE2(0.0, 0.0, float(2**54)), 10.0, 6.0, 1.5)
            omap2 = STRTreeOccupancyMap({})
            omap2._fast_upsert_idm("sh", np.array([[0.0, 0.0], [1.0, 0.0]]), 1.0, b_sh, [None], get_fast_sim_cpp())
            q_box = OrientedBox(StateSE2(-3.531, 7.179, 0.0), 0.2, 0.2, 1.5).geometry
            assert omap2.intersects(q_box).get_all_ids() == ["sh"]

            # B12: h = inf raises GEOSException in both CPP=1 and CPP=0
            inf_ag = Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(0.0, 0.0, float("inf")), 4.0, 2.0, 1.5),
                StateVector2D(0.0, 0.0),
                SceneObjectMetadata(0, "infh", 1, "infh"),
            )
            with pytest.raises(GEOSException):
                STRTreeOccupancyMap({})._fast_upsert_open_loop_boxes([inf_ag], get_fast_sim_cpp())

            # B13: 1e200 TTC broadphase, nearest_distance, heading=inf, savgol float window_length
            eb_big = OrientedBox(StateSE2(0.0, 0.0, 0.0), 4e200, 2.0, 1.5)
            tb_big = OrientedBox(StateSE2(1e200, 0.0, 0.0), 4.0, 2.0, 1.5)
            rel = fast_get_relevant_tracks(
                eb_big, np.array([0.0, 0.0, 0.0]), 0.0, 0.0, np.array([tb_big], dtype=object),
                np.array([[1e200, 0.0, 0.0]]), np.array([[0.0, 0.0]]), 0.1, 1.0,
            )
            assert list(rel) == [0]
            from shapely.ops import nearest_points as _np_b13

            for _ga, _gb, _pred in (
                (Point(0.0, 0.0), Point(1e200, 1e200), math.isinf),
                (Polygon(), Point(0.0, 0.0), math.isnan),
            ):
                try:
                    _np_r1, _np_r2 = _np_b13(_ga, _gb)
                    _b13_nd_ref_exc: type[BaseException] | None = None
                    _b13_nd_ref = float(_np_r1.distance(_np_r2))
                except Exception as _exc:
                    _b13_nd_ref_exc = type(_exc)
                    _b13_nd_ref = float("nan")
                if _b13_nd_ref_exc is not None:
                    with pytest.raises(_b13_nd_ref_exc):
                        fast_nearest_distance(_ga, _gb)
                else:
                    assert _pred(_b13_nd_ref) and _pred(fast_nearest_distance(_ga, _gb))
            ego_infh = EgoState.build_from_rear_axle(
                StateSE2(0.0, 0.0, float("inf")), StateVector2D(1.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
            )
            ext = fast_extract_tracks_info_excluding_collided_tracks(
                [ego_infh], np.array([0]), [DetectionsTracks(TrackedObjects([]))], {}, [0], None  # type: ignore[arg-type]
            )
            assert len(ext[0]) == 1
            with pytest.raises(TypeError):
                fast_savgol_filter(np.arange(10.0), window_length=3.5, polyorder=2)  # type: ignore[arg-type]

            # B14: MetricFileFastAggregator int + bool dtype promotion matches upstream pd.concat
            agg = MetricFileFastAggregator()
            agg.add_records([{"metric_statistics_name": "m", "v": [1]}])
            agg.add_records([{"metric_statistics_name": "m", "v": [True]}])
            df_m = agg.finalize()["m"]
            df_up = pd.concat([pd.DataFrame({"metric_statistics_name": ["m"], "v": [1]}), pd.DataFrame({"metric_statistics_name": ["m"], "v": [True]})], ignore_index=True)
            pd.testing.assert_frame_equal(df_m, df_up)

            # B15a: map get_all_rows_with_value NaN-int cast & bad string ValueError
            # NaN->int64 is architecture-defined (INT64_MIN on x86-64, 0 on ARM64); match host NumPy astype(int).
            gdf_f = gpd.GeoDataFrame({"col": [1.0, np.nan], "geometry": [Point(0, 0), Point(1, 1)]})
            nan_int_str = str(int(np.array([np.nan], dtype=np.float64).astype(int)[0]))
            assert len(fast_get_all_rows_with_value(gdf_f, "col", nan_int_str)) == 1
            gdf_s = gpd.GeoDataFrame({"col": ["1", "bad"], "geometry": [Point(0, 0), Point(1, 1)]})
            with pytest.raises(ValueError):
                fast_get_all_rows_with_value(gdf_s, "col", "1")

        # B15b: IDMAgents._get_open_loop_track_objects invalidates when later token IDs shift
        class _FakeScenario:
            def get_tracked_objects_at_iteration(self, iteration: int) -> DetectionsTracks:
                objs = [
                    Agent(
                        TrackedObjectType.PEDESTRIAN,
                        OrientedBox(StateSE2(0.0, 0.0, 0.0), 1.0, 1.0, 1.5),
                        StateVector2D(0.0, 0.0),
                        SceneObjectMetadata(0, tok, get_unique_incremental_track_id(tok), tok),
                    )
                    for tok in ("tok_a", "tok_b", "tok_c")
                ]
                return DetectionsTracks(TrackedObjects(objs))

        monkeypatch.setenv("NUPLAN_FAST", "1")
        obs = IDMAgents(
            target_velocity=10.0, min_gap_to_lead_agent=1.0, headway_time=1.5, accel_max=1.0, decel_max=2.0,
            open_loop_detections_types=["PEDESTRIAN"], scenario=_FakeScenario(),  # type: ignore[arg-type]
            minimum_path_length=20.0, planned_trajectory_samples=10, planned_trajectory_sample_interval=0.1, radius=50.0,
        )
        get_unique_incremental_track_id.cache_clear()
        get_unique_incremental_track_id.id = 9  # type: ignore[attr-defined]
        assert [t.metadata.track_id for t in obs._get_open_loop_track_objects(0)] == [10, 11, 12]
        get_unique_incremental_track_id.cache_clear()
        get_unique_incremental_track_id.id = 9  # type: ignore[attr-defined]
        assert get_unique_incremental_track_id("tok_a") == 10
        assert get_unique_incremental_track_id("tok_extra") == 11
        assert [t.metadata.track_id for t in obs._get_open_loop_track_objects(0)] == [10, 12, 13]

        # B15c: SQLite WAL uncommitted checkpoint visibility
        dbp = str(tmp_path / "wal_parity.db")
        w = sqlite3.connect(dbp)
        try:
            w.execute("PRAGMA journal_mode=WAL;")
            w.execute("CREATE TABLE t (v INT);")
            w.execute("INSERT INTO t VALUES (100);")
            w.commit()
            clear_ro_connection_caches()
            c1 = open_cached_ro_connection(dbp)
            assert c1 is not None and c1.execute("SELECT v FROM t").fetchone()[0] == 100
            w.execute("UPDATE t SET v = 999;")
            w.commit()
            c2 = open_cached_ro_connection(dbp)
            assert c2 is not None and c2.execute("SELECT v FROM t").fetchone()[0] == 999
        finally:
            w.close()
            clear_ro_connection_caches()

    # B16: Cross-mode InterpolatedTrajectory cache isolation (math_exact -> bit_exact & reverse)
    x0 = 524287.50000000006
    with math_mode("math_exact"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        e0 = EgoState.build_from_rear_axle(
            StateSE2(x0, 0.0, 0.3), StateVector2D(1.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(1_000_000), vp
        )
        e1 = EgoState.build_from_rear_axle(
            StateSE2(x0 + 5.0, 0.0, 0.3), StateVector2D(1.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(2_000_000), vp
        )
        traj_m = InterpolatedTrajectory([e0, e1])
    with math_mode("bit_exact"):
        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref_x = InterpolatedTrajectory([e0, e1]).get_state_at_time(TimePoint(1_333_333)).rear_axle.x
        monkeypatch.setenv("NUPLAN_FAST", "1")
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            got_x = traj_m.get_state_at_time(TimePoint(1_333_333)).rear_axle.x
            assert _hex(got_x) == _hex(ref_x)


def test_round13_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Permanent regression tests for all 15 Round 13 bit_exact & NUPLAN_FAST=0 findings."""
    import math
    import sqlite3
    import struct

    import geopandas as gpd
    from shapely.geometry import LineString, Point

    from nuplan._fast import config as fast_cfg
    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.lqr import (
        _cached_curvature_q,
        _cached_jerk_reg,
        fit_initial_curvature_and_curvature_rate_fast,
        fit_initial_velocity_and_acceleration_fast,
    )
    from nuplan._fast.maps import get_col_membership_set
    from nuplan._fast.metrics import fast_extract_tracks_info_excluding_collided_tracks
    from nuplan._fast.sqlite import (
        clear_ro_connection_caches,
        open_cached_ro_connection,
        parse_tracked_object_tuples_batch,
    )
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.car_footprint import CarFootprint
    from nuplan.common.actor_state.dynamic_car_state import DynamicCarState, get_acceleration_shifted
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import ProgressStateSE2, StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import VehicleParameters, get_pacifica_parameters
    from nuplan.common.geometry.compute import principal_value
    from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatusType
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath
    from nuplan.planning.simulation.path.utils import trim_path, trim_path_up_to_progress
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    vp = get_pacifica_parameters()

    def _hex(v: float) -> str:
        return struct.pack(">d", float(v)).hex()

    # R13-B1: Windows str-key _ENV_DATA fallback
    monkeypatch.setattr(fast_cfg, "_ENV_DATA_IS_BYTES", False)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    assert fast_cfg.is_fast_enabled() is False
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "bit_exact")
    assert fast_cfg.is_fast_enabled() is True
    assert fast_cfg.is_exact_math_mode() is False
    monkeypatch.undo()

    # R13-B4: Lazy rollout cross-mode isolation & roundtrip restoration
    rx0 = 524285.0 + 2.0**-34
    ego_b4 = EgoState.build_from_rear_axle(
        StateSE2(rx0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
    )
    sp_b4 = SimplePlanner(1.0, 0.5, np.array([0.0, 0.0]), max_velocity=10.0)
    buf_b4 = SimulationHistoryBuffer.initialize_from_list(1, [ego_b4], [DetectionsTracks(TrackedObjects([]))])
    pin_b4 = PlannerInput(SimulationIteration(TimePoint(0), 0), buf_b4, [])
    with math_mode("math_exact"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        tr_b4 = sp_b4.compute_planner_trajectory(pin_b4)
        x_exact_before = tr_b4.get_state_at_time(TimePoint(500_000)).rear_axle.x
    with math_mode("bit_exact"):
        monkeypatch.setenv("NUPLAN_FAST", "1")
        x_bit_interp = tr_b4.get_state_at_time(TimePoint(500_000)).rear_axle.x
        x_bit_sampled = tr_b4.get_sampled_trajectory()[1].rear_axle.x
        assert _hex(x_bit_interp) == _hex(x_bit_sampled)
    with math_mode("math_exact"):
        x_exact_after = tr_b4.get_state_at_time(TimePoint(500_000)).rear_axle.x
        assert _hex(x_exact_after) == _hex(x_exact_before)

    with math_mode("bit_exact"):
        for fast_flag, cpp_flag in (("0", "0"), ("1", "1"), ("1", "0")):
            monkeypatch.setenv("NUPLAN_FAST", fast_flag)
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            cpp = get_fast_sim_cpp()

            # R13-B2: Free-road micro-segment corridor query returns None (no TypeError on TIE)
            om_b2 = STRTreeOccupancyMap(
                {
                    "ego": OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5).geometry,
                    "other": OrientedBox(StateSE2(0.0, 10.0, 0.0), 2.0, 2.0, 1.5).geometry,
                }
            )
            q_pts = np.array([[0.0, 0.0], [1e-13, 0.0], [10.0, 10.0]], dtype=np.float64)
            q_buf = LineString(q_pts).buffer(1.0, cap_style=2)
            assert om_b2.intersects(q_buf).size == 1
            if cpp is not None:
                assert om_b2._get_fast_index().corridor_query_nearest("ego", q_pts, 1.0, lambda: q_buf, cpp, STRTreeOccupancyMap) is None

            # R13-B3: SQL NULL velocity (None, None) equality does not crash
            null_row = (
                "vehicle", 0.0, 0.0, 0.0, 0.0, 2.0, 4.5, 1.5, None, None, b"\x01" * 16, b"\x02" * 16, 1_000_000
            )
            ag_null = parse_tracked_object_tuples_batch([null_row], return_tuple=False)[0]
            assert (ag_null.velocity == ag_null.velocity) is False

            # R13-B6: SimplePlanner C++ straight-line NaN max_sa & -dt tau_s raise like upstream
            sp_nan = SimplePlanner(1.0, 0.5, np.array([1.0, 0.0]), max_velocity=5.0)
            sp_nan.motion_model._max_steering_angle = float("nan")
            with pytest.raises(AssertionError):
                sp_nan.compute_planner_trajectory(pin_b4)
            sp_neg = SimplePlanner(1.0, 0.5, np.array([1.0, 0.0]), max_velocity=5.0)
            sp_neg.motion_model._steering_angle_time_constant = -0.5
            with pytest.raises(ZeroDivisionError):
                sp_neg.compute_planner_trajectory(pin_b4)

            # R13-B7: TTC float32 speed parity
            ag_f32 = Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(10.0, 0.0, 0.0), 4.0, 2.0, 1.5),
                StateVector2D(np.float32(3.1234567), np.float32(4.7654321)),
                SceneObjectMetadata(0, "f32", 1, "f32"),
            )
            ego_t = EgoState.build_from_rear_axle(
                StateSE2(0.0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
            )
            _, spds, _ = fast_extract_tracks_info_excluding_collided_tracks(
                [ego_t], np.array([0]), [DetectionsTracks(TrackedObjects([ag_f32]))], {}, [0], None  # type: ignore[arg-type]
            )
            assert _hex(float(spds[0][0])) == _hex(float(ag_f32.velocity.magnitude()))

            # R13-B8: trim_path & trim_path_up_to_progress duplicate-knot boundary raises AssertionError
            ip_dup_start = InterpolatedPath(
                [
                    ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
                    ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
                    ProgressStateSE2(progress=5.0, x=5.0, y=0.0, heading=0.0),
                ]
            )
            ip_dup_end = InterpolatedPath(
                [
                    ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
                    ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
                ]
            )
            with pytest.raises(AssertionError):
                trim_path(ip_dup_start, 0.0, 0.0)
            with pytest.raises(AssertionError):
                trim_path_up_to_progress(ip_dup_end, 0.0)

            # R13-B9: LQR signed-zero & negative-velocity curvature/velocity matrix parity
            if fast_flag == "1":
                _, a_v = fit_initial_velocity_and_acceleration_fast(
                    np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]), np.array([math.pi, math.pi, math.pi]), 0.1, 1.0
                )
                assert np.all(np.isfinite(a_v))
                _, dk_c = fit_initial_curvature_and_curvature_rate_fast(
                    np.array([0.01, 0.01, 0.01]), np.array([-5.0, -5.0, -5.0]), 0.1, 1.0, 1e-10
                )
                assert np.all(np.isfinite(dk_c))
                assert _cached_jerk_reg(4, 0.0, False) is not _cached_jerk_reg(4, -0.0, True)
                assert _cached_curvature_q(4, 0.0, False, 1e-10, False) is not _cached_curvature_q(
                    4, -0.0, True, 1e-10, False
                )

            # R13-B10: TrackedObjects generator fallback & ndarray under FAST=0
            gen_objs = (
                Agent(
                    TrackedObjectType.VEHICLE,
                    OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5),
                    StateVector2D(0.0, 0.0),
                    SceneObjectMetadata(0, f"g{i}", i, f"g{i}"),
                )
                for i in range(2)
            )
            assert len(TrackedObjects(gen_objs).tracked_objects) == 2  # type: ignore[arg-type]
            if fast_flag == "0":
                arr_objs = np.array([ag_f32], dtype=object)
                assert len(TrackedObjects(arr_objs).tracked_objects) == 1  # type: ignore[arg-type]

            # R13-B11: get_acceleration_shifted np.float64(1e200) -> inf, Python float(1e200) -> OverflowError
            acc_np = get_acceleration_shifted(StateVector2D(1.0, 0.0), StateVector2D(0.0, 0.0), np.float64(1e200), 0.0)
            assert math.isinf(acc_np.x)
            with pytest.raises(OverflowError):
                get_acceleration_shifted(StateVector2D(1.0, 0.0), StateVector2D(0.0, 0.0), 1e200, 0.0)

            # R13-B12: principal_value(np.longdouble("1e400")) finite
            if hasattr(np, "longdouble") and np.finfo(np.longdouble).max > 1e350:
                ld_res = principal_value(np.longdouble("1e400"))
                assert np.isfinite(ld_res)

            # R13-B13: KinematicBicycleModel subclass override & wheel_base=0 AssertionError
            class _SubKBM(KinematicBicycleModel):
                called = False

                def _update_commands(self, state, ideal_dynamic_state, sampling_time):  # type: ignore[override]
                    self.called = True
                    return super()._update_commands(state, ideal_dynamic_state, sampling_time)

            sub_kbm = _SubKBM(vp)
            cmd_kbm = DynamicCarState.build_from_rear_axle(
                vp.rear_axle_to_center, StateVector2D(5.0, 0.0), StateVector2D(1.0, 0.0), tire_steering_rate=0.0
            )
            sub_kbm.propagate_state(ego_t, cmd_kbm, TimePoint(100_000))
            assert sub_kbm.called is True
            vp_zero = VehicleParameters(
                width=vp.width,
                front_length=vp.front_length,
                rear_length=vp.rear_length,
                wheel_base=0.0,
                cog_position_from_rear_axle=vp.cog_position_from_rear_axle,
                height=vp.height,
                vehicle_name=vp.vehicle_name,
                vehicle_type=vp.vehicle_type,
            )
            with pytest.raises(AssertionError):
                KinematicBicycleModel(vp_zero).propagate_state(ego_t, cmd_kbm, TimePoint(100_000))

            # R13-B14: get_col_membership_set NaN & string non-coercion
            gdf_m = gpd.GeoDataFrame({"col": [1.0, np.nan, "123"], "geometry": [Point(0, 0), Point(1, 1), Point(2, 2)]})
            s_m = get_col_membership_set(gdf_m, "col", as_int=True)
            assert 123 not in s_m and "123" in s_m

        # R13-B14: dynamic FAST 1 -> 0 switch on existing InterpolatedPath / InterpolatedTrajectory / IDMAgent
        monkeypatch.setenv("NUPLAN_FAST", "1")
        ip_sw = InterpolatedPath(
            [
                ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
                ProgressStateSE2(progress=10.0, x=10.0, y=0.0, heading=0.0),
            ]
        )
        tr_sw = InterpolatedTrajectory(
            [
                ego_t,
                EgoState.build_from_rear_axle(
                    StateSE2(5.0, 0.0, 0.0), StateVector2D(5.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(1_000_000), vp
                ),
            ]
        )

        class _SimpleLane:
            def __init__(self) -> None:
                pts = [StateSE2(0.0, 0.0, 0.0), StateSE2(5.0, 0.0, 0.0), StateSE2(10.0, 0.0, 0.0)]
                self.baseline_path = type("_B", (), {"discrete_path": pts, "length": 10.0})()
                self.outgoing_edges: list[object] = []
                self.id = "l0"

        ag_sw = IDMAgent(
            0,
            IDMInitialState(
                SceneObjectMetadata(0, "sw", 1, "sw"),
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5),
                StateVector2D(5.0, 0.0),
                0.0,
                None,
            ),
            [_SimpleLane()],
            IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0),
            5.0,
        )
        monkeypatch.setenv("NUPLAN_FAST", "0")
        assert ip_sw.get_state_at_progress(5.0).x == 5.0
        assert tr_sw.get_state_at_time(TimePoint(500_000)).rear_axle.x == 2.5
        assert ag_sw.to_se2().x == 0.0

        # R13-B15: NUPLAN_FAST=0 API parity (deleters, lru_cache, eager _array, no slots)
        monkeypatch.setenv("NUPLAN_FAST", "0")
        cf = CarFootprint(StateSE2(1.0, 2.0, 0.0), vp)
        _ = cf.rear_axle
        del cf.rear_axle
        ob = OrientedBox(StateSE2(1.0, 2.0, 0.0), 4.0, 2.0, 1.5)
        ob.geometry = Point(0, 0)  # type: ignore[assignment]
        del ob.geometry
        assert hasattr(ob.corner, "cache_info") and hasattr(ob.corner, "cache_clear")
        sv_f0 = StateVector2D(1.0, 2.0)
        assert sv_f0._array is not None
        with pytest.raises(ValueError):
            sv_f0.x = "not_a_number"  # type: ignore[assignment]
        md = SceneObjectMetadata(0, "t", 1, "t")
        assert hasattr(md, "__dict__") and not hasattr(SceneObjectMetadata, "__slots__")
        tl = TrafficLightStatusData(TrafficLightStatusType.GREEN, 1, TimePoint(0))
        assert hasattr(tl, "__dict__") and not hasattr(TrafficLightStatusData, "__slots__")

        # R13-B14: rollback journal invalidation in sqlite_bridge
        db_j = str(tmp_path / "journal_test.db")
        wj = sqlite3.connect(db_j)
        try:
            wj.execute("PRAGMA journal_mode=DELETE;")
            wj.execute("CREATE TABLE t (v INT);")
            wj.execute("INSERT INTO t VALUES (1);")
            wj.commit()
            clear_ro_connection_caches()
            c1 = open_cached_ro_connection(db_j)
            assert c1 is not None and c1.execute("SELECT v FROM t").fetchone()[0] == 1
            wj.execute("UPDATE t SET v = 2;")
            wj.commit()
            c2 = open_cached_ro_connection(db_j)
            assert c2 is not None and c2.execute("SELECT v FROM t").fetchone()[0] == 2
        finally:
            wj.close()
            clear_ro_connection_caches()


def test_round14_bit_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 14 bit-exact regression coverage: SimplePlanner reverse signed zero & shifted scalar types."""
    import struct

    from nuplan.common.actor_state.dynamic_car_state import get_acceleration_shifted, get_velocity_shifted
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.simple_planner import SimplePlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration

    def _fhex(x: float) -> str:
        return struct.pack("!d", float(x)).hex()

    vp = get_pacifica_parameters()
    cases = [
        # (vx, ax, steer, max_vel) — pure reverse, braking across zero, -0.0 steering, accelerating from reverse
        (-2.0, -0.5, 0.0, 5.0),
        (0.5, -5.0, 0.0, 5.0),
        (-0.5, 5.0, 0.0, 5.0),
        (-2.0, -0.5, -0.0, 5.0),
    ]
    for vx0, ax0, steer0, max_v in cases:
        ego0 = EgoState.build_from_rear_axle(
            StateSE2(664123.45, 3997654.32, 0.35),
            StateVector2D(vx0, 0.0),
            StateVector2D(ax0, 0.0),
            steer0,
            TimePoint(1_600_000_000_000_000),
            vp,
        )
        hist = SimulationHistoryBuffer.initialize_from_list(1, [ego0], [DetectionsTracks(TrackedObjects())], 0.1)
        pinp = PlannerInput(SimulationIteration(ego0.time_point, 0), hist, None)

        monkeypatch.setenv("NUPLAN_FAST", "0")
        ref_traj = SimplePlanner(0.5, 0.1, np.array([ax0, 0.0]), max_velocity=max_v, steering_angle=steer0).compute_planner_trajectory(pinp)
        ref_states = ref_traj.get_sampled_trajectory()

        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST", "1")
            monkeypatch.setenv("NUPLAN_MATH_MODE", "bit_exact")
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            got_traj = SimplePlanner(0.5, 0.1, np.array([ax0, 0.0]), max_velocity=max_v, steering_angle=steer0).compute_planner_trajectory(pinp)
            got_states = got_traj.get_sampled_trajectory()
            assert len(got_states) == len(ref_states)
            for k, (gs, rs) in enumerate(zip(got_states, ref_states)):
                gd = gs.dynamic_car_state
                rd = rs.dynamic_car_state
                assert _fhex(gd.angular_velocity) == _fhex(rd.angular_velocity), (cases, cpp_flag, k)
                assert _fhex(gd.angular_acceleration) == _fhex(rd.angular_acceleration), (cases, cpp_flag, k)
                assert _fhex(gs.rear_axle.x) == _fhex(rs.rear_axle.x)
                assert _fhex(gs.rear_axle.y) == _fhex(rs.rear_axle.y)
                assert _fhex(gd.rear_axle_velocity_2d.x) == _fhex(rd.rear_axle_velocity_2d.x)

    # Shifted velocity/acceleration return np.float64 scalar type in bit_exact (matches upstream)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "bit_exact")
    vs = get_velocity_shifted(StateVector2D(1.5, 0.0), StateVector2D(5.0, 0.0), 0.1)
    acs = get_acceleration_shifted(StateVector2D(1.5, 0.0), StateVector2D(1.0, 0.0), 0.1, 0.2)
    assert type(vs.x) is np.float64 and type(vs.y) is np.float64
    assert type(acs.x) is np.float64 and type(acs.y) is np.float64


def test_map_nearest_distance_handles_numeric_string_point2d(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure fast nearest-map-object helpers match upstream on Point2D with numeric string coords."""
    polys = [
        Polygon([(365390.0, 143800.0), (365400.0, 143800.0), (365400.0, 143810.0), (365390.0, 143810.0)]),
        Polygon([(365410.0, 143800.0), (365420.0, 143800.0), (365420.0, 143810.0), (365410.0, 143810.0)]),
    ]
    gdf = gpd.GeoDataFrame({"fid": ["10", "20"]}, geometry=polys)
    gdf.index = gdf["fid"]
    pt_str = Point2D(x="365393.96", y=" 143805.68")  # type: ignore[arg-type]

    monkeypatch.setenv("NUPLAN_FAST", "1")
    fid, dist = fast_distance_to_nearest_map_object(pt_str, gdf)
    assert fid == "10" and dist == 0.0
    dists = fast_distances_to_nearest_map_object([pt_str], gdf)
    assert dists.shape == (1,) and float(dists[0]) == 0.0


def test_map_edge_identity_and_interior_edges_isolation_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression D-1/J-1: map edge getters & _get_all_lane_connectors match upstream fresh-instance semantics."""
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from nuplan._fast.config import math_mode
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap

    rb_gdf = gpd.GeoDataFrame(
        {"fid": ["100", "200"]},
        geometry=[
            Polygon([(0.0, -5.0), (20.0, -5.0), (20.0, 5.0), (0.0, 5.0)]),
            Polygon([(30.0, -5.0), (50.0, -5.0), (50.0, 5.0), (30.0, 5.0)]),
        ],
    )
    rb_gdf.index = rb_gdf["fid"]

    rbc_gdf = gpd.GeoDataFrame(
        {"fid": ["150"], "from_lane_group_fid": [100], "to_lane_group_fid": [200], "intersection_fid": [1]},
        geometry=[Polygon([(20.0, -5.0), (30.0, -5.0), (30.0, 5.0), (20.0, 5.0)])],
    )
    rbc_gdf.index = rbc_gdf["fid"]

    # Deliberately store roadblock 200's lanes out of lane_index order (3, 1, 2)
    lanes_gdf = gpd.GeoDataFrame(
        {
            "fid": ["101", "203", "201", "202"],
            "lane_fid": [101, 203, 201, 202],
            "lane_group_fid": [100, 200, 200, 200],
            "lane_index": [1, 3, 1, 2],
            "speed_limit_mps": [10.0, 10.0, 10.0, 10.0],
        },
        geometry=[
            Polygon([(0.0, -2.0), (20.0, -2.0), (20.0, 2.0), (0.0, 2.0)]),
            Polygon([(30.0, -5.0), (50.0, -5.0), (50.0, -2.0), (30.0, -2.0)]),
            Polygon([(30.0, 2.0), (50.0, 2.0), (50.0, 5.0), (30.0, 5.0)]),
            Polygon([(30.0, -2.0), (50.0, -2.0), (50.0, 2.0), (30.0, 2.0)]),
        ],
    )
    lanes_gdf.index = lanes_gdf["fid"]

    lc_gdf = gpd.GeoDataFrame(
        {
            "fid": ["151"],
            "lane_group_connector_fid": [150],
            "exit_lane_fid": [101],
            "entry_lane_fid": [201],
            "speed_limit_mps": [10.0],
            "traffic_light_stop_line_fids": [""],
        },
        geometry=[LineString([(20.0, 0.0), (30.0, 0.0)])],
    )
    lc_gdf.index = lc_gdf["fid"]

    lc_poly_gdf = gpd.GeoDataFrame(
        {"fid": ["900"], "lane_connector_fid": [151]},
        geometry=[Polygon([(20.0, -2.0), (30.0, -2.0), (30.0, 2.0), (20.0, 2.0)])],
    )
    lc_poly_gdf.index = lc_poly_gdf["fid"]

    bl_gdf = gpd.GeoDataFrame(
        {"fid": ["1"], "lane_fid": [101], "lane_connector_fid": [151]},
        geometry=[LineString([(0.0, 0.0), (20.0, 0.0)])],
    )
    bl_gdf.index = bl_gdf["fid"]
    empty_gdf = gpd.GeoDataFrame({"fid": pd.Series([], dtype=str)}, geometry=[])

    layers = {
        "lane_groups_polygons": rb_gdf,
        "lane_group_connectors": rbc_gdf,
        "lanes_polygons": lanes_gdf,
        "lane_connectors": lc_gdf,
        "gen_lane_connectors_scaled_width_polygons": lc_poly_gdf,
        "baseline_paths": bl_gdf,
        "boundaries": empty_gdf,
        "stop_polygons": empty_gdf,
        "intersections": empty_gdf,
    }

    def _build_map() -> NuPlanMap:
        maps_db = SimpleNamespace(load_vector_layer=lambda _m, name: layers[name].copy())
        return NuPlanMap(maps_db, "synthetic_map")  # type: ignore[arg-type]

    for fast_flag in ("0", "1"):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        with math_mode("bit_exact"):
            nmap = _build_map()
            # 1. _get_all_lane_connectors returns distinct fresh instances every call
            lcs_a = nmap.get_all_map_objects(Point2D(25.0, 0.0), SemanticMapLayer.LANE_CONNECTOR)
            lcs_b = nmap.get_all_map_objects(Point2D(25.0, 0.0), SemanticMapLayer.LANE_CONNECTOR)
            assert len(lcs_a) == 1 and len(lcs_b) == 1
            assert lcs_a[0].id == lcs_b[0].id == "151"
            assert lcs_a[0] is not lcs_b[0]
            assert (lcs_a[0] == lcs_b[0]) is False

            # 2. Mutating cached get_map_object(ROADBLOCK).interior_edges must NOT pollute rbc.outgoing_edges
            rb_cached = nmap.get_map_object("200", SemanticMapLayer.ROADBLOCK)
            assert rb_cached is not None
            assert [e.id for e in rb_cached.interior_edges] == ["203", "201", "202"]
            rb_cached.interior_edges.sort(key=lambda x: x.index)
            assert [e.id for e in rb_cached.interior_edges] == ["201", "202", "203"]

            rbc = nmap.get_map_object("150", SemanticMapLayer.ROADBLOCK_CONNECTOR)
            assert rbc is not None
            rb_from_edge = rbc.outgoing_edges[0]
            assert rb_from_edge is not rb_cached
            assert [e.id for e in rb_from_edge.interior_edges] == ["203", "201", "202"]

            # 3. Lane/LaneConnector incoming/outgoing/adjacent_edges return fresh instances
            lane_202 = nmap.get_map_object("202", SemanticMapLayer.LANE)
            lane_201 = nmap.get_map_object("201", SemanticMapLayer.LANE)
            assert lane_202 is not None and lane_201 is not None
            adj_l, adj_r = lane_202.adjacent_edges
            assert adj_l is not None and adj_r is not None
            assert adj_l.id == "201" and adj_l is not lane_201
            assert adj_r.id == "203"
            lc_151 = nmap.get_map_object("151", SemanticMapLayer.LANE_CONNECTOR)
            assert lc_151 is not None
            assert lc_151.outgoing_edges[0] is not lane_201
            lane_101 = nmap.get_map_object("101", SemanticMapLayer.LANE)
            assert lane_101 is not None
            assert lane_101.outgoing_edges[0] is not lc_151


def test_dx1_live_math_exact_to_bit_exact_corridor_materialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """DX-1 regression: switching live STRTreeOccupancyMap math_exact -> bit_exact materializes exact_* specs."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    import struct
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp, get_fast_sim_cpp_geos
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    ox, oy = 664100.0, 3997200.0
    ego_path = create_path_from_se2([StateSE2(ox + i * 2.0, oy, 0.0) for i in range(20)])
    ego_box = OrientedBox(StateSE2(ox + 2.0, oy, 0.0), length=4.5, width=2.0, height=1.5)
    lead_box = OrientedBox(StateSE2(ox + 18.0, oy, 0.0), length=4.5, width=2.0, height=1.5)
    rel_box = OrientedBox(StateSE2(ox + 12.0, oy, 0.0), length=4.0, width=2.0, height=1.5)
    huge_h_box = OrientedBox(StateSE2(ox + 14.0, oy + 0.5, 1e16), length=4.0, width=2.0, height=1.5)

    pts_rel = np.array([[0.0, 0.0], [4.0, 0.0]], dtype=np.float64)
    mat_rel_geom = LineString(pts_rel + np.array([ox + 12.0, oy])).buffer(1.0, cap_style=3).union(rel_box.geometry)
    mat_huge_geom = (
        LineString(pts_rel + np.array([ox + 14.0, oy + 0.5])).buffer(1.0, cap_style=3).union(huge_h_box.geometry)
    )
    lead_pts = ego_path._xy_arr[6:12]
    mat_lead_geom = LineString(lead_pts).buffer(1.0, cap_style=2).union(lead_box.geometry)
    mock_agent = SimpleNamespace(projected_footprint=mat_lead_geom)

    q_poly = LineString(ego_path._xy_arr[:15]).buffer(1.0, cap_style=2).union(ego_box.geometry)

    # Test every single lazy_spec branch individually so C++ materialize_slot_geos covers all tags
    cases = [
        ("lead_fn", mat_lead_geom),
        ("lead_ag", mat_lead_geom),
        ("lead_none", mat_lead_geom),
        ("rel_obs", mat_rel_geom),
        ("huge_obs", mat_huge_geom),
    ]
    for case_name, expected_geom in cases:
        # Reference in NUPLAN_FAST=0
        monkeypatch.setenv("NUPLAN_FAST", "0")
        with math_mode("bit_exact"):
            ref_occ = STRTreeOccupancyMap({"ego": ego_box.geometry, case_name: expected_geom})
            ref_inter = ref_occ.intersects(q_poly)
            ref_inter.set("ego", ego_box.geometry)
            ref_nearest_id, _, ref_dist = ref_inter.get_nearest_entry_to("ego")

        # Live instance populated in math_exact, then queried in bit_exact (CPP=1 and CPP=0)
        monkeypatch.setenv("NUPLAN_FAST", "1")
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            occ = STRTreeOccupancyMap({})
            with math_mode("math_exact"):
                cpp_ex = get_fast_sim_cpp()
                occ._fast_upsert_box("ego", ego_box)
                if case_name == "lead_fn":
                    occ._fast_upsert_idm_path_range_exact(
                        case_name,
                        ego_path._progress_arr,
                        ego_path._xy_arr,
                        12.0,
                        22.0,
                        1.0,
                        lead_box,
                        lambda: mat_lead_geom,
                        cpp_ex,
                        ego_path._progress_list,
                    )
                elif case_name == "lead_ag":
                    occ._fast_upsert_idm_path_range_exact(
                        case_name,
                        ego_path._progress_arr,
                        ego_path._xy_arr,
                        12.0,
                        22.0,
                        1.0,
                        lead_box,
                        ("idm_agent", mock_agent),
                        cpp_ex,
                        ego_path._progress_list,
                    )
                elif case_name == "lead_none":
                    occ._fast_upsert_idm_path_range_exact(
                        case_name,
                        ego_path._progress_arr,
                        ego_path._xy_arr,
                        12.0,
                        22.0,
                        1.0,
                        lead_box,
                        None,
                        cpp_ex,
                        ego_path._progress_list,
                    )
                elif case_name == "rel_obs":
                    occ._fast_upsert_corridor_rel_exact(
                        case_name, ox + 12.0, oy, pts_rel, 1.0, True, rel_box, lambda: mat_rel_geom, cpp_ex
                    )
                else:
                    occ._fast_upsert_corridor_rel_exact(
                        case_name, ox + 14.0, oy + 0.5, pts_rel, 1.0, True, huge_h_box, lambda: mat_huge_geom, cpp_ex
                    )

            with math_mode("bit_exact"):
                if cpp_flag == "1":
                    cpp_be = get_fast_sim_cpp_geos()
                    res = occ._fast_planner_corridor_query_nearest_path(
                        "ego", ego_path, 0.0, 28.0, 1.0, ego_box, cpp_be
                    )
                    assert res is not None, f"case={case_name} returned None"
                    assert res[0] == ref_nearest_id
                    assert struct.pack("<d", res[2]) == struct.pack("<d", ref_dist)
                inter = occ.intersects(q_poly)
                assert set(inter.get_all_ids()) == set(ref_inter.get_all_ids())
                inter.set("ego", ego_box.geometry)
                nid, _, ndist = inter.get_nearest_entry_to("ego")
                assert nid == ref_nearest_id
                assert struct.pack("<d", ndist) == struct.pack("<d", ref_dist)


def test_dx3_idm_planner_rollout_live_mode_switch_huge_heading(monkeypatch: pytest.MonkeyPatch) -> None:
    """DX-3 regression: bit_exact rollout must call fidx._sync_mode() on an occupancy map populated in math_exact."""
    import struct

    from nuplan._fast.config import math_mode
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    vp = get_pacifica_parameters()
    ego_state = EgoState.build_from_rear_axle(
        StateSE2(0.0, 0.0, 0.0),
        StateVector2D(5.0, 0.0),
        StateVector2D(0.0, 0.0),
        0.0,
        TimePoint(1_000_000),
        vp,
    )
    ego_path = create_path_from_se2([StateSE2(float(i) * 2.0, 0.0, 0.0) for i in range(40)])
    ego_path_ls = path_to_linestring(ego_path.get_sampled_path())
    # Huge heading causes distinct oriented-box geometry between math_exact (-sin(h)) and bit_exact (cos(h + pi/2))
    obs_box = OrientedBox(StateSE2(10.0, 2.0, 1e16), length=4.5, width=2.0, height=1.5)
    obs_agent = Agent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=obs_box,
        velocity=StateVector2D(0.0, 0.0),
        metadata=SceneObjectMetadata(1_000_000, "obs1", 1, "obs1"),
    )
    unique_obs = {"obs1": obs_agent}

    def _make_planner() -> IDMPlanner:
        p = IDMPlanner(10.0, 1.0, 1.5, 1.5, 4.0, 5, 0.1, 50.0)
        p._ego_path = ego_path
        p._ego_path_linestring = ego_path_ls
        return p

    # Vanilla FAST=0 reference (note: planner occupancy_map holds other obstacles, not ego)
    monkeypatch.setenv("NUPLAN_FAST", "0")
    with math_mode("bit_exact"):
        ref_occ = STRTreeOccupancyMap({"obs1": obs_box.geometry})
        ref_traj = _make_planner()._get_planned_trajectory(ego_state, ref_occ, unique_obs)
        ref_states = ref_traj.get_sampled_trajectory()

    # Live occupancy map populated in math_exact, then switched to bit_exact (CPP=1) for rollout
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    occ = STRTreeOccupancyMap({})
    with math_mode("math_exact"):
        occ._fast_upsert_box("obs1", obs_box)
    with math_mode("bit_exact"):
        fast_traj = _make_planner()._get_planned_trajectory(ego_state, occ, unique_obs)
        fast_states = fast_traj.get_sampled_trajectory()

    assert len(fast_states) == len(ref_states)
    for fs, rs in zip(fast_states, ref_states):
        assert struct.pack("<d", fs.rear_axle.x) == struct.pack("<d", rs.rear_axle.x)
        assert struct.pack("<d", fs.rear_axle.y) == struct.pack("<d", rs.rear_axle.y)
        assert struct.pack("<d", fs.rear_axle.heading) == struct.pack("<d", rs.rear_axle.heading)
        assert struct.pack("<d", fs.dynamic_car_state.rear_axle_velocity_2d.x) == struct.pack(
            "<d", rs.dynamic_car_state.rear_axle_velocity_2d.x
        )


def test_dx4_idm_planner_expanded_ego_path_override_respected(monkeypatch: pytest.MonkeyPatch) -> None:
    """DX-4 regression: subclass and instance overrides of _get_expanded_ego_path must run when NUPLAN_FAST=1."""
    from nuplan._fast.config import math_mode
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.observation.idm.idm_states import IDMAgentState
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner

    vp = get_pacifica_parameters()
    ego_state = EgoState.build_from_rear_axle(
        StateSE2(0.0, 0.0, 0.0),
        StateVector2D(5.0, 0.0),
        StateVector2D(0.0, 0.0),
        0.0,
        TimePoint(1_000_000),
        vp,
    )
    ego_path = create_path_from_se2([StateSE2(float(i) * 2.0, 0.0, 0.0) for i in range(30)])
    ego_path_ls = path_to_linestring(ego_path.get_sampled_path())
    obs_box = OrientedBox(StateSE2(15.0, 0.0, 0.0), length=4.5, width=2.0, height=1.5)
    obs_agent = Agent(
        tracked_object_type=TrackedObjectType.VEHICLE,
        oriented_box=obs_box,
        velocity=StateVector2D(2.0, 0.0),
        metadata=SceneObjectMetadata(1_000_000, "obs1", 1, "obs1"),
    )
    unique_obs = {"obs1": obs_agent}
    ego_idm = IDMAgentState(progress=0.0, velocity=5.0)

    class CustomExpandedIDMPlanner(IDMPlanner):
        def __init__(self) -> None:
            super().__init__(10.0, 1.0, 1.5, 1.5, 4.0, 3, 0.1, 50.0)
            self.calls = 0

        def _get_expanded_ego_path(self, ego_state_arg, ego_idm_state_arg):  # type: ignore[override]
            self.calls += 1
            return super()._get_expanded_ego_path(ego_state_arg, ego_idm_state_arg)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    for mode in ("bit_exact", "math_exact"):
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            with math_mode(mode):
                occ = STRTreeOccupancyMap({"obs1": obs_box.geometry})
                # 1. Subclass override
                sub = CustomExpandedIDMPlanner()
                sub._ego_path = ego_path
                sub._ego_path_linestring = ego_path_ls
                sub._get_leading_object(ego_idm, ego_state, occ, unique_obs)
                assert sub.calls == 1, f"subclass _get_expanded_ego_path skipped in _get_leading_object ({mode})"
                sub.calls = 0
                sub._get_planned_trajectory(ego_state, occ, unique_obs)
                assert sub.calls == 3, f"subclass _get_expanded_ego_path skipped in _get_planned_trajectory ({mode})"

                # 2. Instance attribute override
                inst = IDMPlanner(10.0, 1.0, 1.5, 1.5, 4.0, 2, 0.1, 50.0)
                inst._ego_path = ego_path
                inst._ego_path_linestring = ego_path_ls
                inst_calls = 0
                orig_fn = inst._get_expanded_ego_path

                def _wrapped(es, eidm):
                    nonlocal inst_calls
                    inst_calls += 1
                    return orig_fn(es, eidm)

                inst._get_expanded_ego_path = _wrapped  # type: ignore[method-assign]
                inst._get_leading_object(ego_idm, ego_state, occ, unique_obs)
                assert inst_calls == 1, f"instance _get_expanded_ego_path skipped in _get_leading_object ({mode})"
                inst_calls = 0
                inst._get_planned_trajectory(ego_state, occ, unique_obs)
                assert inst_calls == 2, f"instance _get_expanded_ego_path skipped in _get_planned_trajectory ({mode})"


def test_n2_live_mode_switch_huge_heading_corridor_rel_aabb(monkeypatch: pytest.MonkeyPatch) -> None:
    """N-2 regression: exact_corridor_rel with |h| > 1e6 (2**54) switched math_exact -> bit_exact must not miss."""
    import math

    from shapely.geometry import LineString
    from shapely.geometry import box as shp_box

    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    ox, oy = 330000.0, 4690000.0
    h = float(2**54)
    ch, sh = math.cos(h), math.sin(h)
    hl = 2.4
    hw = 1.0
    big_box = OrientedBox(StateSE2(ox, oy, h), length=2.0 * hl, width=2.0 * hw, height=1.5)
    # In math_exact, corridor runs from -hl*(ch,sh) to +hl*(ch,sh).
    # In bit_exact, h + pi == h (precision collapse!), so materialize_fn shifts back endpoint to +hl*(ch,sh) + offset.
    pts_rel = np.array([[-hl * ch, -hl * sh], [hl * ch, hl * sh]], dtype=np.float64)
    shifted_end_x = ox + 3.5 * ch + 2.5 * sh
    shifted_end_y = oy + 3.5 * sh - 2.5 * ch
    mat_geom_bit_exact = LineString([(ox, oy), (shifted_end_x, shifted_end_y)]).buffer(hw, cap_style=3).union(
        big_box.geometry
    )
    # Probe box sitting at the shifted tail (outside original exact AABB by >2.5m!)
    probe_tail = shp_box(shifted_end_x - 0.1, shifted_end_y - 0.1, shifted_end_x + 0.1, shifted_end_y + 0.1)
    # Probe box sitting at original math_exact rear endpoint (for round-trip bit_exact -> math_exact check)
    probe_orig = shp_box(ox - hl * ch - 0.1, oy - hl * sh - 0.1, ox - hl * ch + 0.1, oy - hl * sh + 0.1)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        occ = STRTreeOccupancyMap({})
        with math_mode("math_exact"):
            cpp_ex = get_fast_sim_cpp()
            occ._fast_upsert_corridor_rel_exact(
                "ego_exp", ox, oy, pts_rel, hw, True, big_box, lambda: mat_geom_bit_exact, cpp_ex
            )
            assert occ.intersects(probe_orig).get_all_ids() == ["ego_exp"]
        with math_mode("bit_exact"):
            hits = occ.intersects(probe_tail).get_all_ids()
            assert hits == ["ego_exp"], f"N-2 missed shifted bit_exact tail (cpp={cpp_flag}): hits={hits}"
        # Switching back to math_exact must still preserve original bounds coverage
        with math_mode("math_exact"):
            assert occ.intersects(probe_orig).get_all_ids() == ["ego_exp"]


def test_n3_exact_path_range_none_inner_slices_materialization(monkeypatch: pytest.MonkeyPatch) -> None:
    """N-3 regression: exact_path_range with inner_spec=None must slice xy_arr to [start_p, end_p] in C++ and Py."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    import struct

    from shapely.geometry import LineString
    from shapely.geometry import box as shp_box

    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp, get_fast_sim_cpp_geos
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    long_path = create_path_from_se2([StateSE2(float(i) * 2.0, 0.0, 0.0) for i in range(42)])  # 80 m path
    lead_box = OrientedBox(StateSE2(5.0, 0.0, 0.0), length=4.0, width=2.0, height=1.5)
    ego_box = OrientedBox(StateSE2(1.0, 0.0, 0.0), length=4.0, width=2.0, height=1.5)
    expected_sliced = LineString([(0.0, 0.0), (10.0, 0.0)]).buffer(1.0, cap_style=2).union(lead_box.geometry)
    far_probe = shp_box(50.0, -0.5, 60.0, 0.5)  # On the 80m path, far outside [0, 10]!

    monkeypatch.setenv("NUPLAN_FAST", "1")
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        occ = STRTreeOccupancyMap({})
        with math_mode("math_exact"):
            cpp_ex = get_fast_sim_cpp()
            occ._fast_upsert_box("ego", ego_box)
            occ._fast_upsert_idm_path_range_exact(
                "short_slice",
                long_path._progress_arr,
                long_path._xy_arr,
                0.0,
                10.0,
                1.0,
                lead_box,
                None,
                cpp_ex,
                long_path._progress_list,
            )
        with math_mode("bit_exact"):
            if cpp_flag == "1":
                cpp_be = get_fast_sim_cpp_geos()
                res = occ._fast_planner_corridor_query_nearest_path(
                    "ego", long_path, 0.0, 20.0, 1.0, ego_box, cpp_be
                )
                assert res is not None and res[0] == "short_slice"
            mat_geom = occ.get("short_slice")
            assert mat_geom.bounds[2] <= 10.5, f"N-3 materialized unsliced 80m path (cpp={cpp_flag}): {mat_geom.bounds}"
            assert not mat_geom.intersects(far_probe)
            assert struct.pack("<d", mat_geom.area) == struct.pack("<d", expected_sliced.area)


def test_n4_create_path_from_se2_generator_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """N-4 regression: create_path_from_se2 generator handling matches FAST=0 in bit_exact and CPP=1==CPP=0 in math_exact."""
    from nuplan._fast.config import math_mode
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2

    def _gen():
        for i in range(5):
            yield StateSE2(float(i) * 2.0, 0.0, 0.0)

    # 1. bit_exact: FAST=0, FAST=1 CPP=1, and FAST=1 CPP=0 all raise ValueError on single-use generator
    for fast_flag, cpp_flag in (("0", "0"), ("1", "1"), ("1", "0")):
        monkeypatch.setenv("NUPLAN_FAST", fast_flag)
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        with math_mode("bit_exact"):
            with pytest.raises(ValueError):
                create_path_from_se2(_gen())  # type: ignore[arg-type]

    # 2. math_exact: both CPP=1 and CPP=0 succeed identically on generator
    monkeypatch.setenv("NUPLAN_FAST", "1")
    paths = {}
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        with math_mode("math_exact"):
            p = create_path_from_se2(_gen())  # type: ignore[arg-type]
            paths[cpp_flag] = [(s.progress, s.x, s.y, s.heading) for s in p.get_sampled_path()]
    assert paths["1"] == paths["0"] and len(paths["1"]) == 4


def test_lazy_boundaries_zero_series_map_lookups_and_route_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify lazy boundaries loading, zero-Series map lookups, discrete polyline cache, and get_route cache."""
    import struct
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from nuplan._fast.config import math_mode
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer
    from nuplan.common.maps.nuplan_map.nuplan_map import NuPlanMap
    from nuplan.common.maps.nuplan_map.utils import extract_discrete_polyline
    from nuplan.planning.metrics.utils.route_extractor import _ROUTE_CACHE_MAX, get_route

    rb_gdf = gpd.GeoDataFrame(
        {"fid": ["100", "200"]},
        geometry=[
            Polygon([(0.0, -5.0), (20.0, -5.0), (20.0, 5.0), (0.0, 5.0)]),
            Polygon([(30.0, -5.0), (50.0, -5.0), (50.0, 5.0), (30.0, 5.0)]),
        ],
    )
    rb_gdf.index = rb_gdf["fid"]

    rbc_gdf = gpd.GeoDataFrame(
        {"fid": ["150"], "from_lane_group_fid": [100], "to_lane_group_fid": [200], "intersection_fid": [1]},
        geometry=[Polygon([(20.0, -5.0), (30.0, -5.0), (30.0, 5.0), (20.0, 5.0)])],
    )
    rbc_gdf.index = rbc_gdf["fid"]

    lanes_gdf = gpd.GeoDataFrame(
        {
            "fid": ["101", "201", "202"],
            "lane_fid": [101, 201, 202],
            "lane_group_fid": [100, 200, 200],
            "lane_index": [1, 1, 2],
            "speed_limit_mps": [12.5, 10.0, np.nan],
            "left_boundary_fid": [701, 702, 703],
            "right_boundary_fid": [702, 703, 704],
        },
        geometry=[
            Polygon([(0.0, -2.0), (20.0, -2.0), (20.0, 2.0), (0.0, 2.0)]),
            Polygon([(30.0, 0.0), (50.0, 0.0), (50.0, 4.0), (30.0, 4.0)]),
            Polygon([(30.0, -4.0), (50.0, -4.0), (50.0, 0.0), (30.0, 0.0)]),
        ],
    )
    lanes_gdf.index = lanes_gdf["fid"]

    lc_gdf = gpd.GeoDataFrame(
        {
            "fid": ["151"],
            "lane_group_connector_fid": [150],
            "exit_lane_fid": [101],
            "entry_lane_fid": [201],
            "speed_limit_mps": [8.0],
            "traffic_light_stop_line_fids": [""],
        },
        geometry=[LineString([(20.0, 0.0), (30.0, 2.0)])],
    )
    lc_gdf.index = lc_gdf["fid"]

    lc_poly_gdf = gpd.GeoDataFrame(
        {"fid": ["900"], "lane_connector_fid": [151]},
        geometry=[Polygon([(20.0, -2.0), (30.0, 0.0), (30.0, 4.0), (20.0, 2.0)])],
    )
    lc_poly_gdf.index = lc_poly_gdf["fid"]

    bl_gdf = gpd.GeoDataFrame(
        {
            "fid": ["501", "502", "503", "504"],
            "lane_fid": [101, 201, 202, np.nan],
            "lane_connector_fid": [np.nan, np.nan, np.nan, 151],
        },
        geometry=[
            LineString([(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)]),
            LineString([(30.0, 2.0), (40.0, 2.0), (50.0, 2.0)]),
            LineString([(30.0, -2.0), (40.0, -2.0), (50.0, -2.0)]),
            LineString([(20.0, 0.0), (25.0, 1.0), (30.0, 2.0)]),
        ],
    )
    bl_gdf.index = bl_gdf["fid"]

    boundaries_gdf = gpd.GeoDataFrame(
        {"fid": ["701", "702", "703", "704"]},
        geometry=[
            LineString([(0.0, 2.0), (20.0, 2.0)]),
            LineString([(0.0, -2.0), (20.0, -2.0)]),
            LineString([(30.0, 0.0), (50.0, 0.0)]),
            LineString([(30.0, -4.0), (50.0, -4.0)]),
        ],
    )
    boundaries_gdf.index = boundaries_gdf["fid"]

    stop_lines_gdf = gpd.GeoDataFrame(
        {"fid": pd.Series([], dtype=object), "stop_polygon_type_fid": pd.Series([], dtype=int)},
        geometry=[],
    )
    stop_lines_gdf.index = stop_lines_gdf["fid"]

    intersections_gdf = gpd.GeoDataFrame(
        {"fid": ["1"]},
        geometry=[Polygon([(20.0, -5.0), (30.0, -5.0), (30.0, 5.0), (20.0, 5.0)])],
    )
    intersections_gdf.index = intersections_gdf["fid"]

    layers = {
        "lane_groups_polygons": rb_gdf,
        "lane_group_connectors": rbc_gdf,
        "lanes_polygons": lanes_gdf,
        "lane_connectors": lc_gdf,
        "gen_lane_connectors_scaled_width_polygons": lc_poly_gdf,
        "baseline_paths": bl_gdf,
        "boundaries": boundaries_gdf,
        "stop_polygons": stop_lines_gdf,
        "intersections": intersections_gdf,
    }

    def _make_map() -> tuple[NuPlanMap, list[str]]:
        loaded_calls: list[str] = []

        def _load_vector_layer(map_name: str, layer_name: str) -> gpd.GeoDataFrame:
            loaded_calls.append(layer_name)
            return layers[layer_name]

        fake_db = SimpleNamespace(
            load_vector_layer=_load_vector_layer,
            get_map_meta=lambda map_name: {"meta": "v1"},
        )
        return NuPlanMap(fake_db, "test_map"), loaded_calls

    def _snapshot(m: NuPlanMap, load_boundaries: bool) -> dict[str, object]:
        l101 = m.get_map_object("101", SemanticMapLayer.LANE)
        l201 = m.get_map_object("201", SemanticMapLayer.LANE)
        l202 = m.get_map_object("202", SemanticMapLayer.LANE)
        lc151 = m.get_map_object("151", SemanticMapLayer.LANE_CONNECTOR)
        rb100 = m.get_map_object("100", SemanticMapLayer.ROADBLOCK)
        rbc150 = m.get_map_object("150", SemanticMapLayer.ROADBLOCK_CONNECTOR)
        assert l101 is not None and l201 is not None and l202 is not None
        assert lc151 is not None and rb100 is not None and rbc150 is not None
        poses = [Point2D(5.0, 0.0), Point2D(25.0, 1.0), Point2D(40.0, 2.0)]
        route = get_route(m, poses)
        snap: dict[str, object] = {
            "l101_poly": l101.polygon.wkt,
            "l101_bl": l101.baseline_path.linestring.wkt,
            "l101_proj": struct.pack("!d", l101.baseline_path.get_nearest_arc_length_from_position(Point2D(7.25, 1.5))),
            "l101_disc": [(s.x, s.y, s.heading) for s in l101.baseline_path.discrete_path],
            "l101_out": [e.id for e in l101.outgoing_edges],
            "l101_in": [e.id for e in l101.incoming_edges],
            "l101_speed": l101.speed_limit_mps,
            "l101_idx": l101.index,
            "l101_parent": l101.parent.id,
            "l201_adj": tuple(e.id if e is not None else None for e in l201.adjacent_edges),
            "l202_speed": l202.speed_limit_mps,
            "lc151_poly": lc151.polygon.wkt,
            "lc151_bl": lc151.baseline_path.linestring.wkt,
            "lc151_in": [e.id for e in lc151.incoming_edges],
            "lc151_out": [e.id for e in lc151.outgoing_edges],
            "lc151_speed": lc151.speed_limit_mps,
            "lc151_parent": lc151.parent.id,
            "lc151_tl": lc151.has_traffic_lights(),
            "rb100_poly": rb100.polygon.wkt,
            "rb100_int": [e.id for e in rb100.interior_edges],
            "rb100_out": [e.id for e in rb100.outgoing_edges],
            "rbc150_poly": rbc150.polygon.wkt,
            "rbc150_int": [e.id for e in rbc150.interior_edges],
            "rbc150_in": [e.id for e in rbc150.incoming_edges],
            "rbc150_out": [e.id for e in rbc150.outgoing_edges],
            "route": [[o.id for o in step] for step in route],
        }
        if load_boundaries:
            snap["l101_lb"] = l101.left_boundary.linestring.wkt
            snap["l101_rb"] = l101.right_boundary.linestring.wkt
            snap["l201_lb"] = l201.left_boundary.linestring.wkt
            snap["out_in_lb"] = l101.outgoing_edges[0].outgoing_edges[0].left_boundary.linestring.wkt
        return snap

    with math_mode("bit_exact"):
        monkeypatch.setenv("NUPLAN_FAST", "0")
        m_slow, loaded_slow = _make_map()
        snap_slow = _snapshot(m_slow, load_boundaries=True)
        assert "boundaries" in loaded_slow

        monkeypatch.setenv("NUPLAN_FAST", "1")
        m_fast, loaded_fast = _make_map()
        snap_fast_nob = _snapshot(m_fast, load_boundaries=False)
        # Key OPT-4 invariant: boundaries must NOT be loaded until explicitly requested
        assert "boundaries" not in loaded_fast
        snap_fast = _snapshot(m_fast, load_boundaries=True)
        assert "boundaries" in loaded_fast
        assert snap_fast == snap_slow
        for k, v in snap_fast_nob.items():
            assert snap_slow[k] == v

        # extract_discrete_polyline cache returns fresh mutable list & StateSE2 instances
        ls = LineString([(0.0, 0.0), (5.0, 0.0), (10.0, 5.0)])
        p1 = extract_discrete_polyline(ls)
        p1[0].x = -999.0
        p1.pop()
        p2 = extract_discrete_polyline(ls)
        assert len(p2) == 3 and p2[0].x == 0.0

        # get_route cache: hit avoids re-querying map_api, isolates mutation & math_mode, bounds size
        orig_get_one = m_fast.get_one_map_object
        call_count = 0

        def _counting_get_one(*args: object, **kwargs: object) -> object:
            nonlocal call_count
            call_count += 1
            return orig_get_one(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(m_fast, "get_one_map_object", _counting_get_one)
        poses = [Point2D(5.0, 0.0), Point2D(25.0, 1.0), Point2D(40.0, 2.0)]
        r1 = get_route(m_fast, poses)
        assert call_count == 0  # already cached from _snapshot above
        r1[0].clear()
        r1.clear()
        r2 = get_route(m_fast, poses)
        assert [[o.id for o in step] for step in r2] == [["101"], ["151"], ["201"]]

        # Mode isolation: math_exact must not reuse bit_exact entry
        with math_mode("math_exact"):
            r_exact = get_route(m_fast, poses)
            assert call_count > 0
            assert [[o.id for o in step] for step in r_exact] == [["101"], ["151"], ["201"]]

        # Bounded cache size
        for k in range(_ROUTE_CACHE_MAX + 5):
            get_route(m_fast, [Point2D(1.0 + 0.1 * k, 0.0)])
        assert len(m_fast.__dict__["_fast_route_cache"]) <= _ROUTE_CACHE_MAX








