"""Late-round (rounds 10-14, polyline & corridor) math_exact regression tests."""

from __future__ import annotations

import math

import _flint_oracle as mp
import numpy as np
import pytest
from _exact_math_oracles import (
    TOL,
)

from nuplan._fast.config import math_mode
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, TimePoint


@pytest.fixture(autouse=True)
def _default_exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NUPLAN_FAST", raising=False)
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")
    monkeypatch.delenv("NUPLAN_FAST_CPP", raising=False)



def test_round10_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent math_exact regression tests for Round 10 findings (both CPP=1 and CPP=0).

    Covers:
    1. R10-M1: shift_obb / _shift_obb & UTM AABB broadphase padding never miss grazing overlaps
       (1e-12..2.3e-10 m) at UTM y=4e6 in planner corridor queries, IDM corridor distance queries,
       and 50-angle grazing sweeps.
    2. R10-M2: compute_time_to_collision uses 106-bit DD polar velocities so near-identical ego &
       target speeds (dv down to 1e-8 m/s) stay <= 1e-12 relative error.
    3. R10-M3: 3D LineString (N, 3) coordinates are projected using (x, y) stride cleanly in
       get_distance_of_closest_baseline_point_to_its_start, exact_polyline_project_point, and C++ kernels.
    4. R10-M4: exact_obb_distance & exact_obb_intersects use 106-bit DD so huge OBBs (L up to 1e6 m)
       at UTM coordinates stay <= 1e-12 relative error.
    """
    import _flint_oracle as mp
    from shapely.geometry import LineString

    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import exact_obb_distance, exact_obb_intersects, exact_polyline_project_point
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import (
        ProgressStateSE2,
        StateSE2,
        StateVector2D,
        TimePoint,
    )
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
        compute_time_to_collision,
    )
    from nuplan.planning.metrics.utils.route_extractor import get_distance_of_closest_baseline_point_to_its_start
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath

    vp = get_pacifica_parameters()
    monkeypatch.setenv("NUPLAN_FAST", "1")

    class _DummyMap:
        def is_in_layer(self, *args: object, **kwargs: object) -> bool:
            return False

    class _DummyBL:
        def __init__(self, ls: LineString) -> None:
            self.linestring = ls

    with math_mode("math_exact"):
        # Precompute 80-digit references for R10-M2 (near-identical speeds TTC)
        ttc_cases = [
            (0.7, 20.0, 20.0 - 1e-4, 2e-4, 5.0),
            (0.7, 20.0, 20.0 - 1e-6, 2e-6, 5.0),
            (0.7, 20.0, 20.0 - 1e-8, 2e-8, 5.0),
            (1.234567, 30.0, 30.0 - 1e-7, 2.5e-7, 5.0),
        ]
        ttc_refs = []
        for eh, espd, tspd, gap, horizon in ttc_cases:
            ox, oy = 664020.0, 3997000.0
            sep = vp.half_length + 2.5 + gap
            ego_st = EgoState.build_from_center(
                center=StateSE2(ox, oy, eh),
                center_velocity_2d=StateVector2D(espd, 0.0),
                center_acceleration_2d=StateVector2D(0.0, 0.0),
                tire_steering_angle=0.0,
                time_point=TimePoint(1_000_000),
                vehicle_parameters=vp,
            )
            ag = Agent(
                tracked_object_type=TrackedObjectType.VEHICLE,
                oriented_box=OrientedBox(StateSE2(ox + sep * math.cos(eh), oy + sep * math.sin(eh), eh), 5.0, 2.0, 1.5),
                velocity=StateVector2D(tspd * math.cos(eh), tspd * math.sin(eh)),
                metadata=SceneObjectMetadata(1_000_000, "t1", 1, "trk1", "vehicle"),
            )
            with mp.workdps(80):
                u_x, u_y = mp.cos(mp.mpf(eh)), mp.sin(mp.mpf(eh))
                dx0 = mp.mpf(ag.center.x) - mp.mpf(ego_st.center.x)
                dy0 = mp.mpf(ag.center.y) - mp.mpf(ego_st.center.y)
                dv = mp.mpf(float(ag.velocity.magnitude())) - mp.mpf(float(ego_st.dynamic_car_state.speed))
                p0 = dx0 * u_x + dy0 * u_y
                r_sum = mp.mpf(vp.length) / 2 + mp.mpf("2.5")
                ref_t = float((r_sum - p0) / dv)
            ttc_refs.append((ego_st, ag, horizon, ref_t))

        # Precompute 80-digit references for R10-M4 (huge OBB distance)
        obb_cases = []
        for length in (5e4, 1e5, 1e6):
            for gap in (1e-11, 1e-8, 0.5):
                ox, oy, h = 500000.0, 4000000.0, 0.6
                ux, uy = math.cos(h), math.sin(h)
                cx2 = ox + (2.0 + gap) * (-uy)
                cy2 = oy + (2.0 + gap) * ux
                with mp.workdps(80):
                    u1x, u1y = mp.cos(mp.mpf(h)), mp.sin(mp.mpf(h))
                    dx_m, dy_m = mp.mpf(cx2) - mp.mpf(ox), mp.mpf(cy2) - mp.mpf(oy)
                    ly_m = -dx_m * u1y + dy_m * u1x
                    ref_d = float(max(mp.mpf(0), abs(ly_m) - mp.mpf(2)))
                obb_cases.append((ox, oy, h, 2.0, length, cx2, cy2, h, 2.0, length, ref_d))

        # Precompute 50-angle UTM grazing overlap cases for R10-M1
        y_utm = 4000000.0
        hw = vp.width / 2.0
        grazing_angles = []
        for k in range(50):
            h_obs = 0.005 + k * 0.015
            ey_o = abs(math.sin(h_obs)) * 2.0 + abs(math.cos(h_obs)) * 1.0
            cy_o = y_utm + (hw + ey_o)
            with mp.workdps(80):
                ey_m = abs(mp.sin(mp.mpf(h_obs))) * 2 + abs(mp.cos(mp.mpf(h_obs))) * 1
                overlap = (mp.mpf(hw) + ey_m) - (mp.mpf(cy_o) - mp.mpf(y_utm))
            if overlap > mp.mpf("1e-12"):
                grazing_angles.append((h_obs, cy_o))
        assert len(grazing_angles) >= 10

        path_utm = InterpolatedPath(
            [
                ProgressStateSE2(500000.0, y_utm, 0.0, 0.0),
                ProgressStateSE2(500020.0, y_utm, 0.0, 20.0),
            ]
        )
        ego_utm = OrientedBox(StateSE2(500001.0, y_utm, 0.0), vp.length, vp.width, vp.height)
        ls3d = LineString([(500000.0, 4000000.0, 10.0), (500010.0, 4000000.0, 20.0), (500010.0, 4000010.0, 30.0)])

        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            cpp = get_fast_sim_cpp()

            # 1. R10-M1: grazing UTM overlap detection & zero distance in planner + IDM corridor queries
            for h_obs, cy_o in grazing_angles:
                obs_b = OrientedBox(StateSE2(500010.0, cy_o, h_obs), 4.0, 2.0, 1.5)
                occ = STRTreeOccupancyMap({})
                occ._fast_upsert_box("obs", obs_b)
                res = occ._fast_planner_corridor_query_nearest_path("ego", path_utm, 1.0, 19.0, hw, ego_utm, cpp)
                assert res is not None and res[0] == "obs", f"R10-M1 missed grazing h={h_obs} cpp={cpp_flag}"

            # Also check IDM self_corr grazing distance == 0.0
            h_g = 0.0130
            ey_g = abs(math.sin(h_g)) * 2.0 + abs(math.cos(h_g)) * 1.0
            cy_g = y_utm + (hw + ey_g)
            obs_g = OrientedBox(StateSE2(500010.0, cy_g, h_g), 4.0, 2.0, 1.5)
            ego_g = OrientedBox(StateSE2(500000.0, y_utm, 0.0), vp.length, vp.width, vp.height)
            occ_g = STRTreeOccupancyMap({})
            pts_g = np.array([[500000.0, y_utm], [500020.0, y_utm]], dtype=np.float64)
            occ_g._fast_upsert_idm("ego", pts_g, hw, ego_g, [None], cpp)
            occ_g._fast_upsert_box("obs", obs_g)
            res_g = occ_g._get_fast_index().corridor_query_nearest(
                "ego", pts_g, 3.0, lambda: None, cpp, STRTreeOccupancyMap
            )
            assert res_g is not None and res_g[0] == "obs" and res_g[2] == 0.0

            # 2. R10-M2: compute_time_to_collision near-identical speeds
            for ego_st, ag, horizon, ref_t in ttc_refs:
                ttc_arr = compute_time_to_collision(
                    ego_states=[ego_st],
                    ego_timestamps=np.array([1_000_000], dtype=np.int64),
                    observations=[DetectionsTracks(TrackedObjects([ag]))],
                    timestamps_in_common_or_connected_route_objs=[1_000_000],
                    all_collisions=[],
                    timestamps_at_fault_collisions=[],
                    map_api=_DummyMap(),  # type: ignore[arg-type]
                    time_step_size=0.1,
                    time_horizon=horizon,
                )
                got_t = float(ttc_arr[0])
                err_t = abs(got_t - ref_t) / max(1.0, abs(ref_t))
                assert err_t <= TOL, f"R10-M2 cpp={cpp_flag} got={got_t} ref={ref_t} err={err_t:.3e}"

            # 3. R10-M3: 3D LineString projection + strided C++ kernels
            d3 = get_distance_of_closest_baseline_point_to_its_start(_DummyBL(ls3d), StateSE2(500010.0, 4000004.5, 0.0))  # type: ignore[arg-type]
            assert abs(d3 - 14.5) <= TOL
            pts3 = np.ascontiguousarray(ls3d.coords, dtype=np.float64)
            assert pts3.shape == (3, 3)
            assert abs(exact_polyline_project_point(pts3, 500010.0, 4000004.5) - 14.5) <= TOL
            if cpp is not None:
                assert abs(float(cpp.polyline_project_point_exact_c(pts3, 500010.0, 4000004.5)) - 14.5) <= TOL
                aabb3 = cpp.polyline_aabb(pts3, 1.0)
                assert aabb3 == (499999.0, 3999999.0, 500011.0, 4000011.0)
                with pytest.raises(ValueError):
                    cpp.polyline_project_point_exact_c(np.zeros((3, 1), dtype=np.float64), 0.0, 0.0)
                with pytest.raises(ValueError):
                    cpp.polyline_aabb(np.zeros((3, 1), dtype=np.float64), 1.0)

            # 4. R10-M4: exact_obb_distance & exact_obb_intersects on huge OBBs (L up to 1e6 m)
            for x1, y1, h1, w1, l1, x2, y2, h2, w2, l2, ref_d in obb_cases:
                assert exact_obb_intersects(x1, y1, h1, w1, l1, x2, y2, h2, w2, l2) == (ref_d == 0.0)
                got_d = exact_obb_distance(x1, y1, h1, w1, l1, x2, y2, h2, w2, l2)
                err_d = abs(got_d - ref_d) / max(1.0, abs(ref_d))
                assert err_d <= TOL, f"R10-M4 cpp={cpp_flag} L={l1:.0e} got={got_d} ref={ref_d} err={err_d:.3e}"
            # Overlapping huge OBBs
            assert exact_obb_intersects(500000.0, 4000000.0, 0.6, 2.0, 1e6, 500000.0, 4000000.0, 0.6, 2.0, 1e6)
            assert exact_obb_distance(500000.0, 4000000.0, 0.6, 2.0, 1e6, 500000.0, 4000000.0, 0.6, 2.0, 1e6) == 0.0
            # NaN safety
            assert not exact_obb_intersects(math.nan, 0.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 2.0, 4.0)
            assert math.isnan(exact_obb_distance(math.nan, 0.0, 0.0, 2.0, 4.0, 0.0, 0.0, 0.0, 2.0, 4.0))


def test_round11_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent math_exact regression tests for Round 11 findings (both CPP=1 and CPP=0).

    Covers:
    1. R11-M1: exact_polyline_project_point eliminates dot-product cancellation under huge
       perpendicular offsets (H up to 1e8 on rotated segments and H=100km on UTM 1m segments)
       and avoids overflow/underflow at extreme coordinate scales (1e160 and 1e-160).
    2. R11-M2: exact_ego_delta_v scales speeds by exact powers of 2 so extreme speeds
       (1e200 and 1e-200) never overflow or underflow.
    """
    import _flint_oracle as mp

    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import exact_ego_delta_v, exact_polyline_project_point

    def _mp_proj(pts: np.ndarray, px: float, py: float) -> float:
        with mp.workdps(80):
            cum = mp.mpf(0)
            best_d = mp.inf
            best_s = mp.mpf(0)
            for i in range(len(pts) - 1):
                ax, ay = mp.mpf(float(pts[i, 0])), mp.mpf(float(pts[i, 1]))
                bx, by = mp.mpf(float(pts[i + 1, 0])), mp.mpf(float(pts[i + 1, 1]))
                abx, aby = bx - ax, by - ay
                apx, apy = mp.mpf(px) - ax, mp.mpf(py) - ay
                l2 = abx * abx + aby * aby
                seg_l = mp.sqrt(l2)
                t = mp.mpf(0) if l2 == 0 else max(mp.mpf(0), min(mp.mpf(1), (apx * abx + apy * aby) / l2))
                dx, dy = apx - t * abx, apy - t * aby
                d = mp.hypot(dx, dy)
                if d < best_d:
                    best_d = d
                    best_s = cum + t * seg_l
                cum += seg_l
            return float(best_s)

    proj_cases = []
    # 1a. Rotated 10m segment with large perpendicular offsets H = 1e5..1e8
    th = 0.731
    ct, st = math.cos(th), math.sin(th)
    pts_rot = np.array([[0.0, 0.0], [10.0 * ct, 10.0 * st]], dtype=np.float64)
    for h_off in (1e5, 1e6, 1e7, 1e8):
        qx = 5.0 * ct - h_off * st
        qy = 5.0 * st + h_off * ct
        proj_cases.append((f"rot_H={h_off:.0e}", pts_rot, qx, qy, _mp_proj(pts_rot, qx, qy)))

    # 1b. UTM (664000, 3997000) 1m rotated segment with H = 100 km
    ox, oy = 664000.0, 3997000.0
    pts_utm = np.array([[ox, oy], [ox + ct, oy + st]], dtype=np.float64)
    qx_u = ox + 0.5 * ct - 1e5 * st
    qy_u = oy + 0.5 * st + 1e5 * ct
    proj_cases.append(("utm_H=1e5", pts_utm, qx_u, qy_u, _mp_proj(pts_utm, qx_u, qy_u)))

    # 1c. Extreme coordinate scales 1e160 (overflow guard) and 1e-160 (underflow guard)
    for scale in (1e160, 1e-160):
        pts_sc = np.array([[0.0, 0.0], [10.0 * scale, 0.0]], dtype=np.float64)
        qx_s, qy_s = 3.0 * scale, 4.0 * scale
        proj_cases.append((f"scale={scale:.0e}", pts_sc, qx_s, qy_s, _mp_proj(pts_sc, qx_s, qy_s)))

    # 2. exact_ego_delta_v extreme speed scales (1e200 and 1e-200)
    dv_cases = []
    for ve, he, vo, ho in (
        (1e200, 0.1, 1e200, 0.6),
        (1e200, 0.1, -1e200, 0.1 + math.pi - 1e-5),
        (1e-200, 0.2, 1e-200, 0.7),
        (1e-200, 0.2, -1e-200, 0.2 + math.pi - 1e-5),
    ):
        with mp.workdps(80):
            mve, mvo = mp.mpf(ve), mp.mpf(vo)
            dvx = mve * mp.cos(mp.mpf(he)) - mvo * mp.cos(mp.mpf(ho))
            dvy = mve * mp.sin(mp.mpf(he)) - mvo * mp.sin(mp.mpf(ho))
            ref_dv = float(mp.mpf("0.5") * mp.hypot(dvx, dvy))
        dv_cases.append((ve, he, vo, ho, ref_dv))

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            for label, pts, qx, qy, ref_s in proj_cases:
                got_s = exact_polyline_project_point(pts, qx, qy)
                assert math.isfinite(got_s), f"R11-M1 non-finite {label} cpp={cpp_flag}: {got_s}"
                rel_e = abs(got_s - ref_s) / abs(ref_s) if ref_s != 0.0 else abs(got_s)
                assert rel_e <= TOL, f"R11-M1 {label} cpp={cpp_flag}: got={got_s} ref={ref_s} rel_err={rel_e:.3e}"
            for ve, he, vo, ho, ref_dv in dv_cases:
                got_dv = exact_ego_delta_v(ve, he, vo, ho)
                assert math.isfinite(got_dv), f"R11-M2 non-finite ve={ve:.0e} cpp={cpp_flag}"
                rel_e = abs(got_dv - ref_dv) / abs(ref_dv)
                assert rel_e <= TOL, f"R11-M2 ve={ve:.0e} cpp={cpp_flag}: got={got_dv} ref={ref_dv} rel_err={rel_e:.3e}"


def test_round12_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent regression suite for all 11 Round 12 math_exact defects (CPP=1 and CPP=0)."""
    import _flint_oracle as mp

    from nuplan._fast.exact_math import (
        exact_agent_relative_angle,
        exact_ego_delta_v,
        exact_kinematic_bicycle_step,
        exact_polyline_project_point,
        exact_principal_value,
        exact_swept_obb_ttc,
        exact_within_radius,
    )
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.metrics import fast_savgol_filter
    from nuplan._fast.occupancy import fast_propagate_idm_agents_batch_exact
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2, path_to_linestring
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInput
    from nuplan.planning.simulation.planner.idm_planner import IDMPlanner
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    vp = get_pacifica_parameters()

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

    def _make_ego(x: float, y: float, h: float, vx: float = 0.0, t_us: int = 0) -> EgoState:
        return EgoState.build_from_rear_axle(
            StateSE2(x, y, h), StateVector2D(vx, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(t_us), vp
        )

    def _make_planner(path: object, samples: int = 10, dt: float = 0.1, rad: float = 40.0) -> IDMPlanner:
        p = IDMPlanner(15.0, 1.0, 1.5, 1.0, 2.0, samples, dt, rad)
        p._ego_path = path  # type: ignore[assignment]
        p._ego_path_linestring = path_to_linestring(path.get_sampled_path())  # type: ignore[attr-defined]
        p._initialized = True
        p._route_roadblocks = []
        p._candidate_lane_edge_ids = []
        p._map_api = object()  # type: ignore[assignment]
        return p

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with mp.workdps(65), math_mode("math_exact"):
        # M1: batch propagator clears polylines[slot]; C++ planner corridor query & rollout still resolve ExactCorridorCache
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        cpp = get_fast_sim_cpp()
        if cpp is not None:
            ego_path = create_path_from_se2([StateSE2(0.0, 0.0, 0.0), StateSE2(20.0, 0.0, 0.0), StateSE2(40.0, 0.0, 0.0)])
            ag_lane = _DummyLane(
                [StateSE2(15.0, -7.01, math.pi / 2), StateSE2(15.0, 0.0, math.pi / 2), StateSE2(15.0, 20.0, math.pi / 2)]
            )
            ag_init = IDMInitialState(
                SceneObjectMetadata(0, "ag1", 1, "ag1"),
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(15.0, -7.01, math.pi / 2), 4.0, 2.0, 1.5),
                StateVector2D(10.0, 0.0),
                0.0,
                None,
            )
            idm_ag = IDMAgent(0, ag_init, [ag_lane], IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0), 5.0)
            ag_path = idm_ag._path
            assert ag_path is not None
            om_m1 = STRTreeOccupancyMap({})
            pts0, hw0, box0, ph0 = idm_ag._fast_get_projected_footprint_spec(cpp)
            om_m1._fast_upsert_idm("ag1", pts0, hw0, box0, ph0, cpp)
            item = ("ag1", idm_ag, ag_path._progress_arr, ag_path._xy_arr, ag_path._h_raw_arr, None, ("idm_agent", idm_ag))
            fast_propagate_idm_agents_batch_exact([item], {"ag1": idm_ag}, 0.0, 0.0, 0.1, om_m1, cpp)
            fidx = om_m1._get_fast_index()
            assert fidx.polylines[0] is None
            ego_box = OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5)
            hit_c = fidx.planner_corridor_query_nearest_path("ego", ego_path, 0.0, 30.0, 1.0, ego_box, cpp, STRTreeOccupancyMap)
            hit_py = fidx.planner_corridor_query_nearest_path("ego", ego_path, 0.0, 30.0, 1.0, ego_box, None, STRTreeOccupancyMap)
            assert hit_c is not None and hit_py is not None
            assert hit_c[0] == hit_py[0] == "ag1" and abs(hit_c[2] - hit_py[2]) <= 1e-13
            pl_m1 = _make_planner(ego_path)
            uobs = {"ag1": idm_ag.agent}
            tr_c = pl_m1._get_planned_trajectory(_make_ego(0.0, 0.0, 0.0, 10.0), om_m1, uobs)
            monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
            tr_py = pl_m1._get_planned_trajectory(_make_ego(0.0, 0.0, 0.0, 10.0), om_m1, uobs)
            vc = tr_c.get_state_at_time(tr_c.end_time).dynamic_car_state.rear_axle_velocity_2d.x
            vpy = tr_py.get_state_at_time(tr_py.end_time).dynamic_car_state.rear_axle_velocity_2d.x
            assert abs(vc - vpy) <= 1e-13 and vc < 10.0

        # M2: idm_planner_rollout_exact_c excludes planner._ego_token
        p_long = create_path_from_se2([StateSE2(0.0, 0.0, 0.0), StateSE2(150.0, 0.0, 0.0), StateSE2(300.0, 0.0, 0.0)])
        pl_m2 = _make_planner(p_long)
        ego_m2 = _make_ego(0.0, 0.0, 0.0, 10.0)
        om_empty = STRTreeOccupancyMap({})
        om_self = STRTreeOccupancyMap({pl_m2._ego_token: ego_m2.car_footprint.geometry})
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            v_e = pl_m2._get_planned_trajectory(ego_m2, om_empty, {}).get_state_at_time(TimePoint(1_000_000)).dynamic_car_state.rear_axle_velocity_2d.x
            v_s = pl_m2._get_planned_trajectory(ego_m2, om_self, {}).get_state_at_time(TimePoint(1_000_000)).dynamic_car_state.rear_axle_velocity_2d.x
            assert abs(v_e - v_s) <= 1e-14 and v_s > 10.0

        # M3: exact 106-bit DD radius filter eliminates 40.0m 1-ULP CPP=1 vs CPP=0 divergence
        pl_m3 = _make_planner(p_long, samples=15, dt=0.2, rad=40.0)
        ego_m3 = EgoState.build_from_center(
            StateSE2(0.0, 0.0, 0.0), StateVector2D(10.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
        )
        obs_m3 = Agent(
            TrackedObjectType.VEHICLE,
            OrientedBox(StateSE2(39.999999998875, 0.0003, 0.0), length=25.0, width=2.0, height=1.5),
            StateVector2D(0.0, 0.0),
            SceneObjectMetadata(0, "obs_edge", 1, "obs_edge"),
        )
        buf_m3 = SimulationHistoryBuffer.initialize_from_list(1, [ego_m3], [DetectionsTracks(TrackedObjects([obs_m3]))])
        pin_m3 = PlannerInput(SimulationIteration(TimePoint(0), 0), buf_m3, [])
        res_m3 = {}
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            assert exact_within_radius(0.0, 0.0, 39.999999998875, 0.0003, 40.0) is True
            tr3 = pl_m3.compute_planner_trajectory(pin_m3)
            res_m3[cpp_flag] = tr3.get_state_at_time(tr3.end_time).dynamic_car_state.rear_axle_velocity_2d.x
        assert abs(res_m3["1"] - res_m3["0"]) <= 1e-13 and res_m3["1"] < 6.0

        # M4..M11 across both CPP=1 and CPP=0
        lqr_cmds: dict[str, float] = {}
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)

            # M4: |h| > 1e6 stays kind=0 OBB in math_exact (zero UTM polygon drift)
            ux0, uy0, h_big = 512345.678, 4123456.789, 2e6
            om_u = STRTreeOccupancyMap({})
            om_u._fast_upsert_box("b1", OrientedBox(StateSE2(ux0 + 15.0, uy0, h_big), 4.0, 2.0, 1.5))
            assert om_u._get_fast_index().kinds[0] == 0
            hit_u = om_u._get_fast_index().planner_corridor_query_nearest_path(
                "ego",
                create_path_from_se2([StateSE2(ux0, uy0, 0.0), StateSE2(ux0 + 10.0, uy0, 0.0), StateSE2(ux0 + 30.0, uy0, 0.0)]),
                0.0, 25.0, 1.0, OrientedBox(StateSE2(ux0, uy0, 0.0), 4.0, 2.0, 1.5), get_fast_sim_cpp(), STRTreeOccupancyMap,
            )
            om_l = STRTreeOccupancyMap({})
            om_l._fast_upsert_box("b1", OrientedBox(StateSE2(15.0, 0.0, h_big), 4.0, 2.0, 1.5))
            hit_l = om_l._get_fast_index().planner_corridor_query_nearest_path(
                "ego",
                create_path_from_se2([StateSE2(0.0, 0.0, 0.0), StateSE2(10.0, 0.0, 0.0), StateSE2(30.0, 0.0, 0.0)]),
                0.0, 25.0, 1.0, OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5), get_fast_sim_cpp(), STRTreeOccupancyMap,
            )
            assert hit_u is not None and hit_l is not None and abs(hit_u[2] - hit_l[2]) <= 1e-13

            # M5: KinematicBicycle eval_s near u=0.01 & const_steer large displacement
            dx1, _, *_ = exact_kinematic_bicycle_step(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 10.0, 3.0, 1.0, 1000.0, 0.0)
            u1 = mp.mpf("10.0") / mp.mpf("1000.0")
            ref_s1 = float(mp.mpf("10.0") * 100 * (mp.mpf("0.5") - (u1 - (1 - mp.exp(-u1))) / (u1 * u1)))
            assert abs(dx1 - ref_s1) <= TOL
            dx2, _, *_ = exact_kinematic_bicycle_step(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 1.0, 3.0, 1.0, 99.0, 0.0)
            u2 = mp.mpf("1.0") / mp.mpf("99.0")
            ref_s2 = float(mp.mpf("10.0") * (mp.mpf("0.5") - (u2 - (1 - mp.exp(-u2))) / (u2 * u2)))
            assert abs(dx2 - ref_s2) / abs(ref_s2) <= TOL
            dx3, dy3, *_ = exact_kinematic_bicycle_step(0.0, 1e4, 0.0, 0.5, 0.0, 0.0, 100.0, 3.0, 1.0, 0.0, 0.0)
            kap_mp = mp.tan(mp.mpf("0.5")) / mp.mpf("3.0")
            dth_mp = kap_mp * mp.mpf("1e6")
            assert abs(dx3 - float(mp.sin(dth_mp) / kap_mp)) <= TOL
            assert abs(dy3 - float((1 - mp.cos(dth_mp)) / kap_mp)) <= TOL

            # M6: exact_principal_value interval boundary exact DD check
            assert exact_principal_value(-1e16 + 6.0, -1e16) == -1e16 + 6.0
            assert exact_principal_value(1000006.2831853072, 1e6) == 1000006.2831853072

            # M7: 4-limb DD Cody-Waite at 4e15
            h4 = 4e15
            mp_pv4 = mp.fmod(mp.mpf(h4) + mp.pi, 2 * mp.pi) - mp.pi
            if mp_pv4 < -mp.pi:
                mp_pv4 += 2 * mp.pi
            dv_got = exact_ego_delta_v(1e6, h4, 1e6, float(mp_pv4), 1000.0, 1000.0)
            dv_ref = float(
                mp.mpf("0.5") * mp.mpf("1e6") * mp.hypot(
                    mp.cos(mp.mpf(h4)) - mp.cos(mp.mpf(float(mp_pv4))),
                    mp.sin(mp.mpf(h4)) - mp.sin(mp.mpf(float(mp_pv4))),
                )
            )
            assert abs(dv_got - dv_ref) <= 1e-15

            # M8: LQR lat_err cancellation elimination under 1e6 longitudinal offset
            th_r = 0.7
            ex_l = 1e6 * math.cos(th_r) - 1e-3 * math.sin(th_r)
            ey_l = 1e6 * math.sin(th_r) + 1e-3 * math.cos(th_r)
            tr_lqr = InterpolatedTrajectory(
                [_make_ego(0.0, 0.0, th_r, 10.0, 0), _make_ego(20.0 * math.cos(th_r), 20.0 * math.sin(th_r), th_r, 10.0, 2_000_000)]
            )
            tracker = LQRTracker([1.0], [1.0], [1.0, 1.0, 1.0], [1.0], 0.1, 10, 0.1, 0.1, 0.1, 0.1)
            cmd = tracker.track_trajectory(
                SimulationIteration(TimePoint(0), 0), SimulationIteration(TimePoint(100_000), 1), _make_ego(ex_l, ey_l, th_r, 10.0), tr_lqr
            )
            lqr_cmds[cpp_flag] = cmd.tire_steering_rate
            lat_mp = float(-mp.mpf(ex_l) * mp.sin(mp.mpf(th_r)) + mp.mpf(ey_l) * mp.cos(mp.mpf(th_r)))
            cmd_ref = tracker.track_trajectory(
                SimulationIteration(TimePoint(0), 0),
                SimulationIteration(TimePoint(100_000), 1),
                _make_ego(-lat_mp * math.sin(th_r), lat_mp * math.cos(th_r), th_r, 10.0),
                tr_lqr,
            )
            assert abs(cmd.tire_steering_rate - cmd_ref.tire_steering_rate) <= 1e-15

            # M9: Veltkamp-Dekker two_prod overflow & extreme-scale SavGol/TTC/delta_v
            ttc_tiny = exact_swept_obb_ttc(0, 0, 0, 4, 2, 10, 0, 10, 0, 0, 4, 2, 0, 1e-305, 5.0)
            assert ttc_tiny is not None and abs(ttc_tiny - 0.6) <= 1e-14
            assert abs(exact_ego_delta_v(10, 0, 5, 0, 1e301, 1e301) - 2.5) <= 1e-14
            sg_huge = fast_savgol_filter(np.full(10, 1e301), 5, 2)
            assert np.all(np.isfinite(sg_huge)) and np.max(np.abs(sg_huge - 1e301)) / 1e301 <= 1e-14

            # M10: polyline projection extreme scale, no OverflowError, NaN propagation
            assert abs(exact_polyline_project_point(np.array([[0.0, 0.0], [1e308, 0.0]]), 1e-6, 0.0) - 1e-6) / 1e-6 <= 1e-14
            assert abs(exact_polyline_project_point(np.array([[0.0, 0.0], [1e300, 0.0]]), 1e-30, 0.0) - 1e-30) / 1e-30 <= 1e-14
            assert abs(exact_polyline_project_point(np.array([[-1e308, 0.0], [1e308, 0.0]]), 0.0, 0.0) - 1e308) / 1e308 <= 1e-14
            assert math.isnan(exact_polyline_project_point(np.array([[0.0, 0.0], [10.0, 0.0]]), float("nan"), 0.0))

            # M11: exact_agent_relative_angle 1.5e308 scale invariance
            assert abs(exact_agent_relative_angle(0.0, 0.0, 0.5, 1.5e308, 1.5e308) - (math.pi / 4.0 - 0.5)) <= 1e-15

        assert abs(lqr_cmds["1"] - lqr_cmds["0"]) <= 1e-15


def test_round13_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Permanent regression tests for all 9 Round 13 math_exact findings across CPP=1 and CPP=0."""
    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import (
        _exact_interp_heading_f64,
        _exact_lerp_f64,
        exact_fit_curv_rate,
        exact_fit_vel_accel,
        exact_idm_solve,
        exact_kinematic_bicycle_step,
        exact_obb_distance,
        exact_obb_intersects,
    )
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos
    from nuplan._fast.metrics import fast_compute_ttc_exact, fast_savgol_filter
    from nuplan.common.actor_state.agent import Agent
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.scene_object import SceneObjectMetadata
    from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.tracked_objects import TrackedObjects
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.common.geometry.compute import AngularInterpolator, lateral_distance, longitudinal_distance
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.controller.tracker.tracker_utils import compute_steering_angle_feedback
    from nuplan.planning.simulation.observation.idm.idm_agent import IDMAgent, IDMInitialState
    from nuplan.planning.simulation.observation.idm.idm_agent_manager import IDMAgentManager
    from nuplan.planning.simulation.observation.idm.idm_policy import IDMPolicy
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap
    from nuplan.planning.simulation.path.utils import calculate_progress
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.abstract_trajectory import AbstractTrajectory
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    vp = get_pacifica_parameters()

    def _ego(x: float, y: float, h: float, v: float, t_us: int) -> EgoState:
        return EgoState.build_from_rear_axle(
            StateSE2(x, y, h), StateVector2D(v, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(t_us), vp
        )

    class _CustomWrapperTrajectory(AbstractTrajectory):
        def __init__(self, inner: InterpolatedTrajectory) -> None:
            self._inner = inner

        @property
        def start_time(self) -> TimePoint:
            return self._inner.start_time

        @property
        def end_time(self) -> TimePoint:
            return self._inner.end_time

        def get_state_at_time(self, time_point: TimePoint) -> EgoState:
            return self._inner.get_state_at_time(time_point)

        def get_state_at_times(self, time_points: list[TimePoint]) -> list[EgoState]:
            return self._inner.get_state_at_times(time_points)

        def get_sampled_trajectory(self) -> list[EgoState]:
            return self._inner.get_sampled_trajectory()

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with mp.workdps(80), math_mode("math_exact"):
        # Precompute mpmath references for M5
        # M5a: eval_s cancellation at (0, 1e4, -100, 0.5, 0, 0, 200, 3, 1, 100, 0)
        v0_m, a0_m, tau_m, dt_m = mp.mpf("1e4"), mp.mpf("-100"), mp.mpf("100"), mp.mpf("200")
        u_m = dt_m / tau_m
        s_m5a = v0_m * dt_m - (-a0_m) * tau_m * (dt_m - tau_m) - (-a0_m) * tau_m * tau_m * mp.exp(-u_m)
        kap_m5a = mp.tan(mp.mpf("0.5")) / mp.mpf("3")
        dth_m5a = kap_m5a * s_m5a
        ref_x5a = float(mp.sin(dth_m5a) / kap_m5a)
        ref_y5a = float((1 - mp.cos(dth_m5a)) / kap_m5a)

        ttc_border_res: dict[str, float] = {}
        ttc_tiny_res: dict[str, float] = {}
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)

            # R13-M1: 30 Hz and 60 Hz LQRTracker zero-acceleration straight trajectory (no microsecond truncation)
            tr_const = InterpolatedTrajectory([_ego(0.0, 0.0, 0.0, 10.0, 0), _ego(20.0, 0.0, 0.0, 10.0, 2_000_000)])
            for dt_hz in (1.0 / 30.0, 1.0 / 60.0):
                trk = LQRTracker([1.0], [1.0], [1.0, 1.0, 1.0], [1.0], dt_hz, 10, 0.1, 0.1, 0.1, 0.1)
                cmd = trk.track_trajectory(
                    SimulationIteration(TimePoint(0), 0),
                    SimulationIteration(TimePoint(int(round(dt_hz * 1e6))), 1),
                    _ego(0.0, 0.0, 0.0, 10.0, 0),
                    tr_const,
                )
                assert abs(cmd.rear_axle_acceleration_2d.x) <= TOL

            # R13-M2: Custom AbstractTrajectory wrapper at Unix epoch 1.6e15 us matches fast InterpolatedTrajectory <= 1e-12
            t0_ep = 1_600_000_000_000_000
            ep_states = [
                _ego(664000.0 + 10.0 * (i * 0.1) + 0.5 * 1.5 * (i * 0.1) ** 2, 3997000.0, 0.0, 10.0 + 1.5 * (i * 0.1), t0_ep + i * 100_000)
                for i in range(21)
            ]
            tr_ep_fast = InterpolatedTrajectory(ep_states)
            tr_ep_wrap = _CustomWrapperTrajectory(tr_ep_fast)
            trk_ep = LQRTracker([1.0], [1.0], [1.0, 1.0, 1.0], [1.0], 0.1, 10, 0.1, 0.1, 0.1, 0.1)
            it_q = SimulationIteration(TimePoint(t0_ep + 33_333), 0)
            it_n = SimulationIteration(TimePoint(t0_ep + 133_333), 1)
            st_q = tr_ep_fast.get_state_at_time(it_q.time_point)
            cmd_fast = trk_ep.track_trajectory(it_q, it_n, st_q, tr_ep_fast)
            cmd_wrap = trk_ep.track_trajectory(it_q, it_n, st_q, tr_ep_wrap)
            assert abs(cmd_wrap.rear_axle_acceleration_2d.x - cmd_fast.rear_axle_acceleration_2d.x) <= TOL

            # R13-M3: Stiff long-horizon IDM ODE solved via automatic Radau IIA handoff (not truncated at 46.6 m)
            x_stiff, v_stiff = exact_idm_solve(0.0, 0.99, 1e12, 0.0, 2.5, 1.0, 1.0, 1.5, 1e5, 1e5, 1e4)
            assert abs(x_stiff - 10000.0) / 10000.0 <= 1e-6 and abs(v_stiff - 1.0) <= 1e-12
            x_lead_stiff, v_lead_stiff = exact_idm_solve(0.0, 10.0, 50.0, 0.0, 2.5, 15.0, 2.0, 1.5, 1e4, 1e4, 100.0)
            assert abs(x_lead_stiff - 45.5) <= TOL and abs(v_lead_stiff) <= TOL

            # R13-M4: Ill-conditioned velocity & curvature fits via 106-bit DD Givens QR
            for m_ls, dt_ls, jp_ls in ((25, 1e-5, 1e6), (30, 1e-4, 1e6)):
                ks = np.arange(m_ls, dtype=np.float64)
                dxy = np.column_stack([(5.0 + 2.0 * ks * dt_ls) * dt_ls, np.zeros(m_ls)])
                _, acc_ls, _ = exact_fit_vel_accel(dxy, np.zeros(m_ls), dt_ls, jp_ls)
                assert float(np.max(np.abs(acc_ls - 2.0))) <= TOL
            with pytest.raises(ZeroDivisionError):
                exact_fit_curv_rate(np.zeros(4), np.zeros(4), 0.1, 1.0, 0.0)

            # R13-M5: KinematicBicycle DD eval_s & DD sa_target cancellation
            dx5a, dy5a, *_ = exact_kinematic_bicycle_step(0.0, 1e4, -100.0, 0.5, 0.0, 0.0, 200.0, 3.0, 1.0, 100.0, 0.0)
            assert abs(dx5a - ref_x5a) <= TOL and abs(dy5a - ref_y5a) <= TOL
            dx5b, dy5b, nh5b, *_ = exact_kinematic_bicycle_step(0.0, 30.0, 0.0, 0.5, 0.0, -5e-8, 1e7, 3.0, 1.0, 0.0, 0.05)
            # Target steer is exactly 0.5 + (-5e-8)*1e7 = 0.0; heading settles to exact constant, displacement straight!
            assert math.isfinite(dx5b) and math.isfinite(dy5b) and abs(nh5b) < 1.0
            # Verify CPP=1 vs CPP=0 match to <= 1e-12 on dy5b (no 0.328 m float64 sa_target drift)
            if cpp_flag == "1":
                dy5b_cpp = dy5b
            else:
                assert abs(dy5b - dy5b_cpp) <= TOL

            # R13-M6: SavGol extreme subnormal delta^-d (exact frexp scaling, no NaN)
            for scale_y, d_sg in ((1e-305, 1e-154), (1e-307, 1e-155)):
                y_sg = (np.arange(15, dtype=np.float64) ** 2) * scale_y
                out_sg = fast_savgol_filter(y_sg, window_length=5, polyorder=2, deriv=2, delta=d_sg)
                assert np.all(np.isfinite(out_sg))
                assert float(np.max(np.abs(out_sg - 2000.0))) / 2000.0 <= TOL

            # R13-M7: fast_compute_ttc_exact 30-deg UTM boundary & vr2 underflow CPP=1 == CPP=0 parity
            class _FakeMap:
                def is_in_layer(self, *_a: object, **_kw: object) -> bool:
                    return False

            h_b7 = 0.17640122439219388
            ego_b7 = _ego(400000.0, 4000000.0, h_b7, 10.0, 0)
            ang_t = h_b7 + math.radians(30.0)
            ag_b7 = Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(400000.0 + 15.0 * math.cos(ang_t), 4000000.0 + 15.0 * math.sin(ang_t), h_b7), 4.0, 2.0, 1.5),
                StateVector2D(0.0, 0.0),
                SceneObjectMetadata(0, "t7", 1, "t7"),
            )
            ttc_b7 = fast_compute_ttc_exact(
                [ego_b7], np.array([0]), np.array([10.0]), [DetectionsTracks(TrackedObjects([ag_b7]))], [], [], [0], _FakeMap(), 5.0, 0.005  # type: ignore[arg-type]
            )[0]
            ttc_border_res[cpp_flag] = float(ttc_b7)

            ego_tiny = _ego(0.0, 0.0, 0.0, 1e-170, 0)
            ag_tiny = Agent(
                TrackedObjectType.VEHICLE,
                OrientedBox(StateSE2(20.0, 0.0, 0.0), 4.0, 2.0, 1.5),
                StateVector2D(0.0, 0.0),
                SceneObjectMetadata(0, "tiny", 1, "tiny"),
            )
            ttc_t = fast_compute_ttc_exact(
                [ego_tiny], np.array([0]), np.array([1e-170]), [DetectionsTracks(TrackedObjects([ag_tiny]))], [], [], [0], _FakeMap(), 1e175, 0.0  # type: ignore[arg-type]
            )[0]
            ttc_tiny_res[cpp_flag] = float(ttc_t)
            assert math.isfinite(ttc_t) and ttc_t > 1e170

            # R13-M8: OBB inf distance, IDM amax=0 exception, lerp overflow, multi-wrap heading, GEOS exact_mode
            assert exact_obb_intersects(0.0, 0.0, 0.0, 2.0, math.inf, 10.0, 0.0, 0.0, 2.0, 4.0) is True
            assert exact_obb_distance(0.0, 0.0, 0.0, 2.0, math.inf, 10.0, 0.0, 0.0, 2.0, 4.0) == 0.0
            with pytest.raises((ValueError, ZeroDivisionError)):
                exact_idm_solve(0.0, 10.0, 100.0, 0.0, 2.0, 10.0, 1.0, 1.5, 0.0, 2.0, 1.0)
            assert _exact_lerp_f64(-1e308, 1e308, 0.0, 1.0, 1.5) == 1.25
            h_4pi = _exact_interp_heading_f64(0.0, 1.0, 0.5, 4.0 * math.pi - 1e-13, 4.0 * math.pi + 1e-13)
            assert abs(h_4pi) <= 1e-14

            # R13-M9: AngularInterpolator, lateral/longitudinal_distance, compute_steering_angle_feedback,
            #         calculate_progress, and IDMAgentManager._filter_agents_out_of_range
            st_ang = np.arange(2000, dtype=np.float64)
            ang_vals = np.linspace(0.0, 636.0 * 2.0 * math.pi, 2000)
            ai = AngularInterpolator(st_ang, ang_vals)
            got_ai = float(ai.interpolate(1998.5))
            ref_ai_raw = mp.mpf("1998.5") / mp.mpf("1999") * mp.mpf("636") * 2 * mp.pi
            ref_ai = float(mp.fmod(ref_ai_raw + mp.pi, 2 * mp.pi) - mp.pi)
            if ref_ai < -math.pi:
                ref_ai += 2.0 * math.pi
            assert abs(got_ai - ref_ai) <= TOL

            th_l = 0.7
            p_ref = StateSE2(500000.0, 4000000.0, th_l)
            qx = 500000.0 + 1e5 * math.cos(th_l) - 1e-3 * math.sin(th_l)
            qy = 4000000.0 + 1e5 * math.sin(th_l) + 1e-3 * math.cos(th_l)
            lat_ref_mp = float(
                -(mp.mpf(qx) - mp.mpf(500000.0)) * mp.sin(mp.mpf(th_l))
                + (mp.mpf(qy) - mp.mpf(4000000.0)) * mp.cos(mp.mpf(th_l))
            )
            lon_ref_mp = float(
                (mp.mpf(qx) - mp.mpf(500000.0)) * mp.cos(mp.mpf(th_l))
                + (mp.mpf(qy) - mp.mpf(4000000.0)) * mp.sin(mp.mpf(th_l))
            )
            assert abs(lateral_distance(p_ref, Point2D(qx, qy)) - lat_ref_mp) <= TOL
            assert abs(longitudinal_distance(p_ref, Point2D(qx, qy)) - lon_ref_mp) <= TOL
            fb_got = compute_steering_angle_feedback(np.array([p_ref.x, p_ref.y, th_l]), np.array([qx, qy, th_l]), 2.0, 0.5)
            assert abs(fb_got - (-0.5 * lat_ref_mp)) <= TOL

            pts_prog = [StateSE2(500000.0 + 0.1 * i, 4000000.0, 0.0) for i in range(2001)]
            progs = calculate_progress(pts_prog)
            assert abs(progs[-1] - 200.0) <= TOL

            # R13-M9: IDMAgentManager._filter_agents_out_of_range exact 106-bit DD boundary check
            class _TinyLane:
                def __init__(self, x_p: float, y_p: float) -> None:
                    pts = [StateSE2(x_p, y_p, 0.0), StateSE2(x_p + 5.0, y_p, 0.0), StateSE2(x_p + 10.0, y_p, 0.0)]
                    self.baseline_path = type("_B", (), {"discrete_path": pts, "length": 10.0})()
                    self.outgoing_edges: list[object] = []
                    self.id = "l0"

            ag_in = IDMAgent(
                0,
                IDMInitialState(
                    SceneObjectMetadata(0, "in_edge", 1, "in_edge"),
                    TrackedObjectType.VEHICLE,
                    OrientedBox(StateSE2(39.999999998875, 0.0003, 0.0), 4.0, 2.0, 1.5),
                    StateVector2D(0.0, 0.0),
                    0.0,
                    None,
                ),
                [_TinyLane(39.999999998875, 0.0003)],
                IDMPolicy(10.0, 1.0, 1.5, 1.0, 2.0),
                5.0,
            )
            mgr = IDMAgentManager({"in_edge": ag_in}, STRTreeOccupancyMap({"in_edge": ag_in.projected_footprint}), None)  # type: ignore[arg-type]
            ego_c0 = EgoState.build_from_center(
                StateSE2(0.0, 0.0, 0.0), StateVector2D(0.0, 0.0), StateVector2D(0.0, 0.0), 0.0, TimePoint(0), vp
            )
            mgr._filter_agents_out_of_range(ego_c0, radius=40.0)
            assert "in_edge" in mgr.agents

            # Corridor 20 km long segment OBB distance
            from nuplan.common.actor_state.state_representation import ProgressStateSE2
            from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath

            p20k = InterpolatedPath(
                [
                    ProgressStateSE2(progress=0.0, x=0.0, y=0.0, heading=0.0),
                    ProgressStateSE2(progress=20000.0, x=20000.0, y=0.0, heading=0.0),
                ]
            )
            om20 = STRTreeOccupancyMap({})
            om20._fast_upsert_box("far", OrientedBox(StateSE2(19999.0, 2.0 + 1e-11, 0.0), 1.0, 2.0, 1.5))
            hit20 = om20._get_fast_index().planner_corridor_query_nearest_path(
                "ego", p20k, 0.0, 20000.0, 1.0, OrientedBox(StateSE2(0.0, 0.0, 0.0), 4.0, 2.0, 1.5),
                get_fast_sim_cpp_geos() if cpp_flag == "1" else None, STRTreeOccupancyMap,
            )
            assert hit20 is None

        assert ttc_border_res["1"] == ttc_border_res["0"]
        assert abs(ttc_tiny_res["1"] - ttc_tiny_res["0"]) / ttc_tiny_res["0"] <= TOL

        # R13-M8: geos_idm_projected_footprint exact_mode=True eliminates h=1e7 UTM drift
        cpp_g = get_fast_sim_cpp_geos()
        if cpp_g is not None:
            fp_ex = cpp_g.geos_idm_projected_footprint(
                np.array([[500000.0, 4000000.0], [500010.0, 4000000.0]]), 1.0, 500000.0, 4000000.0, 1e7, 2.0, 4.0, 2
            )
            h_red = float(mp.fmod(mp.mpf(1e7) + mp.pi, 2 * mp.pi) - mp.pi)
            fp_ref = cpp_g.geos_idm_projected_footprint(
                np.array([[500000.0, 4000000.0], [500010.0, 4000000.0]]), 1.0, 500000.0, 4000000.0, h_red, 2.0, 4.0, 2
            )
            assert fp_ex.hausdorff_distance(fp_ref) <= 1e-10


def test_round14_math_exact_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Round 14 math_exact regression coverage: stiff Radau5 IDM <= 1e-12 & DD translate_longitudinally_and_laterally."""
    from nuplan._fast.exact_math import exact_idm_solve
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.common.geometry.transform import translate_longitudinally_and_laterally

    # High-precision reference via 35-digit mpmath implicit Gauss-Legendre 4 (verified against SciPy Radau/DOP853)
    def _gl4_ref(args: tuple[float, ...], n_steps: int) -> tuple[mp.mpf, mp.mpf]:
        with mp.workdps(40):
            x0, v0, xl, vl, lr, tv, s0, ht, amax, dmax, dt = [mp.mpf(a) for a in args]
            x_le = (xl - x0) - lr
            inv2s = mp.mpf(1) / (2 * mp.sqrt(amax * dmax))
            s3 = mp.sqrt(3)
            a11, a12 = mp.mpf(1) / 4, mp.mpf(1) / 4 - s3 / 6
            a21, a22 = mp.mpf(1) / 4 + s3 / 6, mp.mpf(1) / 4

            def _f(xv: mp.mpf, vv: mp.mpf) -> mp.mpf:
                s_star = s0 + vv * ht + vv * (vv - vl) * inv2s
                s_alpha = x_le - xv
                if s_alpha < s0:
                    s_alpha = s0
                a = amax * (1 - (vv / tv) ** 4 - (s_star / s_alpha) ** 2)
                if a > amax:
                    a = amax
                if a < -dmax:
                    a = -dmax
                return a

            h = dt / n_steps
            x = mp.mpf(0)
            v = v0
            for _ in range(n_steps):
                k1x = k2x = v
                k1v = k2v = _f(x, v)
                for _it in range(15):
                    x1 = x + h * (a11 * k1x + a12 * k2x)
                    x2 = x + h * (a21 * k1x + a22 * k2x)
                    v1 = v + h * (a11 * k1v + a12 * k2v)
                    v2 = v + h * (a21 * k1v + a22 * k2v)
                    nk1v, nk2v = _f(x1, v1), _f(x2, v2)
                    if abs(nk1v - k1v) + abs(nk2v - k2v) < mp.mpf("1e-34"):
                        k1x, k2x, k1v, k2v = v1, v2, nk1v, nk2v
                        break
                    k1x, k2x, k1v, k2v = v1, v2, nk1v, nk2v
                x += (h / 2) * (k1x + k2x)
                v += (h / 2) * (k1v + k2v)
            return x0 + x, v

    stiff_cases = [
        ((0.0, 8.0, 50.0, 8.0, 2.0, 8.0, 0.01, 0.02, 500.0, 1000.0, 5.0), 4000),
        ((0.0, 15.0, 250.0, 15.0, 2.0, 15.0, 0.02, 0.05, 500.0, 1000.0, 10.0), 2500),
    ]
    refs = [_gl4_ref(c, n) for c, n in stiff_cases]

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        for (args, _), (rx, rv) in zip(stiff_cases, refs):
            gx, gv = exact_idm_solve(*args)
            abs_x = float(abs(mp.mpf(gx) - rx))
            abs_v = float(abs(mp.mpf(gv) - rv))
            rel_x = abs_x / max(1.0, float(abs(rx)))
            rel_v = abs_v / max(1.0, float(abs(rv)))
            assert abs_x <= 1e-12 and rel_x <= 1e-12, f"stiff IDM x err cpp={cpp_flag}: abs={abs_x}, rel={rel_x}"
            assert abs_v <= 1e-12 and rel_v <= 1e-12, f"stiff IDM v err cpp={cpp_flag}: abs={abs_v}, rel={rel_v}"

        # Cancellation-free translate_longitudinally_and_laterally at lon=lat=1e6, h=pi/4
        h_q = math.pi / 4.0
        got_t = translate_longitudinally_and_laterally(StateSE2(0.0, 0.0, h_q), 1e6, 1e6)
        with mp.workdps(80):
            hm = mp.mpf(h_q)
            ref_dx = mp.mpf(1e6) * mp.cos(hm) - mp.mpf(1e6) * mp.sin(hm)
            ref_dy = mp.mpf(1e6) * mp.sin(hm) + mp.mpf(1e6) * mp.cos(hm)
        assert float(abs(mp.mpf(got_t.x) - ref_dx)) <= 1e-12
        assert float(abs(mp.mpf(got_t.y) - ref_dy)) / float(abs(ref_dy)) <= 1e-12


def test_exact_create_path_and_calculate_progress_cpp_py_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify create_path_from_se2 and calculate_progress use DoubleDouble precision in both CPP=1 and CPP=0."""
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.path.utils import calculate_progress

    # Long UTM path with small steps where naive float64 summation drifts vs DoubleDouble
    n = 1000
    x0, y0 = 664444.96, 3998088.68
    pts = [
        StateSE2(
            x0 + 0.13 * i + 1e-3 * math.sin(0.07 * i),
            y0 + 0.07 * i + 1e-3 * math.cos(0.05 * i),
            0.5,
        )
        for i in range(n)
    ]
    with mp.workdps(60):
        ref_prog = [mp.mpf(0)]
        acc = mp.mpf(0)
        for i in range(1, n):
            dx = mp.mpf(pts[i].x) - mp.mpf(pts[i - 1].x)
            dy = mp.mpf(pts[i].y) - mp.mpf(pts[i - 1].y)
            acc += mp.sqrt(dx * dx + dy * dy)
            ref_prog.append(acc)

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_MATH_MODE", "math_exact")
    results = {}
    for cpp_flag in ("1", "0"):
        monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
        prog = calculate_progress(pts)
        path = create_path_from_se2(pts)
        assert len(prog) == n
        max_err = max(float(abs(mp.mpf(p) - r)) for p, r in zip(prog, ref_prog))
        assert max_err <= 1e-12, f"calculate_progress cpp={cpp_flag} max_err={max_err}"
        path_progs = [s.progress for s in path.get_sampled_path()]
        max_path_err = max(float(abs(mp.mpf(p) - r)) for p, r in zip(path_progs, ref_prog[:-1]))
        assert max_path_err <= 1e-12, f"create_path_from_se2 cpp={cpp_flag} max_err={max_path_err}"
        results[cpp_flag] = (prog, path_progs)

    assert results["1"][0] == results["0"][0]
    assert results["1"][1] == results["0"][1]


def test_polyline_map_object_exact_utm_and_mode_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression D-2: NuPlanPolylineMapObject length/projection/pose/curvature <= 1e-12 in UTM + bit_exact 0-bit parity."""
    import struct

    import pandas as pd
    from shapely.geometry import LineString

    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.nuplan_map.polyline_map_object import NuPlanPolylineMapObject

    # Curved polyline at realistic UTM coordinates with a duplicate vertex
    ox, oy = 664444.96, 3998088.68
    raw_pts = []
    for i in range(40):
        ang = 0.02 * i
        raw_pts.append((ox + 50.0 * math.sin(ang), oy + 50.0 * (1.0 - math.cos(ang))))
        if i == 15:
            raw_pts.append(raw_pts[-1])  # duplicate vertex stress test
    ls = LineString(raw_pts)
    row = pd.Series({"fid": "poly_utm", "geometry": ls})

    # Compute 70-digit mpmath ground truth for length, projection, pose, heading
    with mp.workdps(70):
        mp_pts = [(mp.mpf(x), mp.mpf(y)) for x, y in raw_pts]
        mp_cum = [mp.mpf(0)]
        for i in range(len(mp_pts) - 1):
            dx = mp_pts[i + 1][0] - mp_pts[i][0]
            dy = mp_pts[i + 1][1] - mp_pts[i][1]
            mp_cum.append(mp_cum[-1] + mp.sqrt(dx * dx + dy * dy))
        ref_len = mp_cum[-1]

        def _mp_interp(s: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
            if s <= 0:
                return mp_pts[0]
            if s >= ref_len:
                return mp_pts[-1]
            for i in range(len(mp_pts) - 1):
                if mp_cum[i] <= s <= mp_cum[i + 1] and mp_cum[i + 1] > mp_cum[i]:
                    t = (s - mp_cum[i]) / (mp_cum[i + 1] - mp_cum[i])
                    return (
                        mp_pts[i][0] + t * (mp_pts[i + 1][0] - mp_pts[i][0]),
                        mp_pts[i][1] + t * (mp_pts[i + 1][1] - mp_pts[i][1]),
                    )
            return mp_pts[-1]

        def _mp_project_and_pose(qx: float, qy: float, dh: float = 0.5) -> tuple[mp.mpf, mp.mpf, mp.mpf, mp.mpf]:
            best_d = mp.inf
            best_s = mp.mpf(0)
            mqx, mqy = mp.mpf(qx), mp.mpf(qy)
            for i in range(len(mp_pts) - 1):
                ax, ay = mp_pts[i]
                bx, by = mp_pts[i + 1]
                abx, aby = bx - ax, by - ay
                l2 = abx * abx + aby * aby
                if l2 == 0:
                    d = mp.hypot(mqx - ax, mqy - ay)
                    s_cand = mp_cum[i]
                else:
                    t = max(mp.mpf(0), min(mp.mpf(1), ((mqx - ax) * abx + (mqy - ay) * aby) / l2))
                    px, py = ax + t * abx, ay + t * aby
                    d = mp.hypot(mqx - px, mqy - py)
                    s_cand = mp_cum[i] + t * mp.sqrt(l2)
                if d < best_d:
                    best_d = d
                    best_s = s_cand
            p1x, p1y = _mp_interp(best_s)
            p2x, p2y = _mp_interp(best_s + mp.mpf(dh))
            if p1x == p2x and p1y == p2y:
                p2x, p2y = _mp_interp(best_s - mp.mpf(dh))
                hdg = mp.atan2(p1y - p2y, p1x - p2x)
            else:
                hdg = mp.atan2(p2y - p1y, p2x - p1x)
            return best_s, p1x, p1y, hdg

        query_pts = [
            Point2D(raw_pts[0][0] - 1.0, raw_pts[0][1] - 0.5),  # start clamp
            Point2D(raw_pts[10][0] + 0.3, raw_pts[10][1] - 0.4),  # interior
            Point2D(raw_pts[25][0] - 0.2, raw_pts[25][1] + 0.7),  # interior after dup
            Point2D(raw_pts[-1][0] + 2.0, raw_pts[-1][1] + 1.0),  # end clamp (backward secant!)
        ]
        refs = [_mp_project_and_pose(pt.x, pt.y) for pt in query_pts]

    pmo = NuPlanPolylineMapObject(row)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        per_cpp = {}
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            assert float(abs(mp.mpf(pmo.length) - ref_len)) <= 1e-12
            got_list = []
            for pt, (rs, rx, ry, rh) in zip(query_pts, refs):
                s_got = pmo.get_nearest_arc_length_from_position(pt)
                pose_got = pmo.get_nearest_pose_from_position(pt)
                assert float(abs(mp.mpf(s_got) - rs)) <= 1e-12
                assert float(abs(mp.mpf(pose_got.x) - rx)) / max(1.0, float(abs(rx))) <= 1e-12
                assert float(abs(mp.mpf(pose_got.y) - ry)) / max(1.0, float(abs(ry))) <= 1e-12
                assert abs(pose_got.x - float(rx)) <= math.ulp(float(rx))
                assert abs(pose_got.y - float(ry)) <= math.ulp(float(ry))
                assert float(abs(mp.mpf(pose_got.heading) - rh)) <= 1e-12
                got_list.append((s_got, pose_got.x, pose_got.y, pose_got.heading))
            curv_got = pmo.get_curvature_at_arc_length(float(ref_len) * 0.5)
            # Circle of radius 50m has signed curvature +1/50 = 0.02 (within secant discretization ~1e-5 of 0.02)
            assert abs(curv_got - 0.02) < 1e-3
            per_cpp[cpp_flag] = got_list
        for a, b in zip(per_cpp["1"], per_cpp["0"]):
            for va, vb in zip(a, b):
                assert abs(va - vb) <= 1e-14

    # Cross-mode isolation: switching same instance to bit_exact must be 0-bit identical to NUPLAN_FAST=0
    def _pack(v: float) -> bytes:
        return struct.pack("!d", float(v))

    monkeypatch.setenv("NUPLAN_FAST", "0")
    ref_len_slow = pmo.length
    ref_poses_slow = [pmo.get_nearest_pose_from_position(pt) for pt in query_pts]
    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("bit_exact"):
        assert _pack(pmo.length) == _pack(ref_len_slow)
        for pt, rp in zip(query_pts, ref_poses_slow):
            gp = pmo.get_nearest_pose_from_position(pt)
            assert _pack(gp.x) == _pack(rp.x)
            assert _pack(gp.y) == _pack(rp.y)
            assert _pack(gp.heading) == _pack(rp.heading)


def test_calculate_progress_exact_overflow_and_edge_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression D-3: calculate_progress overflow -> inf (no NaN) and CPP=1/0 edge exception parity."""
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.path.utils import calculate_progress

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            # Overflowing difference [-1e308, 1e308] -> [0.0, inf]
            p_ov = calculate_progress([StateSE2(-1e308, 0.0, 0.0), StateSE2(1e308, 0.0, 0.0)])
            assert len(p_ov) == 2 and p_ov[0] == 0.0 and math.isinf(p_ov[1]) and p_ov[1] > 0.0

            # Infinite coordinate [0, inf] -> [0.0, inf]
            p_inf = calculate_progress([StateSE2(0.0, 0.0, 0.0), StateSE2(math.inf, 0.0, 0.0)])
            assert len(p_inf) == 2 and p_inf[0] == 0.0 and math.isinf(p_inf[1]) and p_inf[1] > 0.0

            # Empty path -> [0.0]
            assert calculate_progress([]) == [0.0]

            # Single None element raises AttributeError (matches FAST=0)
            with pytest.raises(AttributeError):
                calculate_progress([None])  # type: ignore[list-item]

            # String coordinates raise TypeError consistently across CPP=1 and CPP=0 (matches FAST=0)
            with pytest.raises(TypeError):
                calculate_progress([StateSE2("1.0", "2.0", 0.0), StateSE2("4.0", "6.0", 0.0)])  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                calculate_progress([StateSE2("1.0", "2.0", 0.0)])  # type: ignore[arg-type]


def test_exact_local_origin_corridor_upserts_utm_and_cpp_switching(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify generic upsert_idm_path_range_exact & upsert_corridor_rel_exact accuracy (<=1e-13m) and CPP=1<->0 switching."""
    from types import SimpleNamespace

    from shapely.geometry import LineString

    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.observation.idm.utils import create_path_from_se2
    from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap

    ox, oy = 664444.96, 3998088.68
    th = 0.5235987755982988
    ct, st = math.cos(th), math.sin(th)
    path_pts = [StateSE2(ox + i * 2.0 * ct, oy + i * 2.0 * st, th) for i in range(25)]

    monkeypatch.setenv("NUPLAN_FAST", "1")
    with math_mode("math_exact"):
        path = create_path_from_se2(path_pts)
        # 1. upsert_idm_path_range_exact: exact local-origin path range (zero UTM rounding)
        ag_box = OrientedBox(StateSE2(ox + 20.0 * ct, oy + 20.0 * st, th), length=4.5, width=2.0, height=1.5)
        self_box = OrientedBox(StateSE2(ox + 2.0 * ct, oy + 2.0 * st, th), length=4.5, width=2.0, height=1.5)
        self_agent = SimpleNamespace(
            _path=path,
            _state=SimpleNamespace(progress=2.0),
            _fast_path_start=path.get_start_progress(),
            _fast_path_end=path.get_end_progress(),
        )
        # Expected corner-to-edge distance between self_box front edge and corridor start edge at progress=15.0:
        # Compute 80-digit mpmath ground truth on the exact UTM vertices.
        start_p_lead = 15.0
        with mp.workdps(80):
            pl = path._progress_list
            xy_a = path._xy_arr
            for i in range(len(pl) - 1):
                if pl[i] <= start_p_lead <= pl[i + 1]:
                    dx_s = mp.mpf(float(xy_a[i + 1, 0])) - mp.mpf(float(xy_a[i, 0]))
                    dy_s = mp.mpf(float(xy_a[i + 1, 1])) - mp.mpf(float(xy_a[i, 1]))
                    l_s = mp.hypot(dx_s, dy_s)
                    ux_s, uy_s = dx_s / l_s, dy_s / l_s
                    t_m = (mp.mpf(start_p_lead) - mp.mpf(pl[i])) / (mp.mpf(pl[i + 1]) - mp.mpf(pl[i]))
                    cx_m = mp.mpf(float(xy_a[i, 0])) + t_m * dx_s
                    cy_m = mp.mpf(float(xy_a[i, 1])) + t_m * dy_s
                    break
            cu_m, su_m = mp.cos(mp.mpf(th)), mp.sin(mp.mpf(th))
            dmin_m = mp.inf
            for sgn in (-1, 1):
                fx_m = mp.mpf(self_box.center.x) + mp.mpf("2.25") * cu_m - sgn * mp.mpf("1.0") * su_m
                fy_m = mp.mpf(self_box.center.y) + mp.mpf("2.25") * su_m + sgn * mp.mpf("1.0") * cu_m
                d_perp = (cx_m - fx_m) * ux_s + (cy_m - fy_m) * uy_s
                if d_perp < dmin_m:
                    dmin_m = d_perp
            expected_d = float(dmin_m)
        dists_range = {}
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            cpp_mod = get_fast_sim_cpp()
            occ = STRTreeOccupancyMap({})
            occ._fast_upsert_box("self_ag", self_box)
            occ._fast_upsert_idm_path_range_exact(
                "lead_ag",
                path._progress_arr,
                path._xy_arr,
                start_p_lead,
                28.0,
                1.0,
                ag_box,
                lambda: ag_box.geometry,
                cpp_mod,
                path._progress_list,
            )
            res = occ._fast_corridor_query_nearest_path("self_ag", self_agent, 1.0, cpp_mod)
            assert res is not None and res[0] == "lead_ag"
            assert abs(res[2] - expected_d) <= 1e-13, f"cpp={cpp_flag} got={res[2]} ref={expected_d}"
            dists_range[cpp_flag] = res[2]
        assert abs(dists_range["1"] - dists_range["0"]) <= 1e-14

        # 2. upsert_corridor_rel_exact: bent L-corridor (exact circular join arc at corner, zero 16-seg 1.38mm error)
        # Corner at local (5.0, 0.0), turning +90 deg to (5.0, 10.0), hw=1.0 -> outer arc radius 1.0 centered at (ox+5, oy)
        pts_rel = np.array([[0.0, 0.0], [5.0, 0.0], [5.0, 10.0]], dtype=np.float64)
        # Negative box dims stress test (-4.8, -2.0) centered at (ox, oy)
        neg_box = OrientedBox(StateSE2(ox, oy, 0.0), length=-4.8, width=-2.0, height=1.5)
        # Query from 45-deg southeast of corner (ox + 5 + 3/sqrt2, oy - 3/sqrt2) heading NW toward corner
        q_dist_center = 3.0
        inv_s2 = 1.0 / math.sqrt(2.0)
        q_cx = ox + 5.0 + q_dist_center * inv_s2
        q_cy = oy - q_dist_center * inv_s2
        q_h = 3.0 * math.pi / 4.0
        q_path = create_path_from_se2([
            StateSE2(q_cx, q_cy, q_h),
            StateSE2(ox + 5.0, oy, q_h),
            StateSE2(ox + 5.0 - 2.0 * inv_s2, oy + 2.0 * inv_s2, q_h),
        ])
        q_box = OrientedBox(StateSE2(q_cx, q_cy, q_h), length=2.0, width=1.0, height=1.5)
        q_ag = SimpleNamespace(
            _path=q_path,
            _state=SimpleNamespace(progress=0.0),
            _fast_path_start=q_path.get_start_progress(),
            _fast_path_end=q_path.get_end_progress(),
        )
        # Exact distance from q_box front edge to outer circular join arc of radius 1.0 centered at (ox+5, oy)
        # (computed in 80-digit mpmath on the exact float64 q_cx/q_cy; 16-segment GEOS polygon deviates by ~1.38 mm!)
        with mp.workdps(80):
            dx_q = mp.mpf(q_cx) - (mp.mpf(ox) + mp.mpf(5))
            dy_q = mp.mpf(q_cy) - mp.mpf(oy)
            # Front edge of q_box (center=(q_cx,q_cy), hx=1.0, hy=0.5, heading=3pi/4) faces the corner along 45 deg
            cu_q, su_q = mp.cos(mp.mpf(q_h)), mp.sin(mp.mpf(q_h))
            # Perpendicular distance from corner (ox+5, oy) to front line of q_box minus arc radius 1.0
            d_front = -(dx_q * cu_q + dy_q * su_q) - mp.mpf(1)
            expected_arc_d = float(d_front - mp.mpf(1))
        dists_arc = {}
        occ_switch = STRTreeOccupancyMap({})
        occ_switch._fast_upsert_box("q_ag", q_box)
        for cpp_flag in ("1", "0"):
            monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)
            cpp_mod = get_fast_sim_cpp()
            occ_switch._fast_upsert_corridor_rel_exact(
                "bent",
                ox,
                oy,
                pts_rel,
                1.0,
                True,
                neg_box,
                lambda: LineString(pts_rel + np.array([ox, oy])).buffer(1.0, cap_style=3),
                cpp_mod,
            )
            res = occ_switch._fast_corridor_query_nearest_path("q_ag", q_ag, 0.5, cpp_mod)
            assert res is not None and res[0] == "bent"
            assert abs(res[2] - expected_arc_d) <= 1e-13, f"arc cpp={cpp_flag} got={res[2]} ref={expected_arc_d}"
            dists_arc[cpp_flag] = res[2]
        assert abs(dists_arc["1"] - dists_arc["0"]) <= 1e-14

        # Mid-instance CPP=0 -> CPP=1 switch without re-upsert must still resolve the exact corridor!
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        cpp_mod_1 = get_fast_sim_cpp()
        res_sw = occ_switch._fast_corridor_query_nearest_path("q_ag", q_ag, 0.5, cpp_mod_1)
        assert res_sw is not None and res_sw[0] == "bent" and abs(res_sw[2] - expected_arc_d) <= 1e-13


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_dx2_polyline_map_object_end_segment_heading_accuracy(
    monkeypatch: pytest.MonkeyPatch, cpp_flag: str
) -> None:
    """DX-2 regression: NuPlanPolylineMapObject heading accuracy <= 1e-12 rad near end (0 < total - s < dh) & long UTM lines."""
    import pandas as pd
    from shapely.geometry import LineString

    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.nuplan_map.polyline_map_object import NuPlanPolylineMapObject

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)

    ox, oy = 664444.96, 3998088.68
    th = 0.6123456789012345
    ct, st = math.cos(th), math.sin(th)

    with math_mode("math_exact"):
        for total_len in (50.0, 9999.0):
            coords = [(ox, oy), (ox + total_len * ct, oy + total_len * st)]
            line = LineString(coords)
            poly_obj = NuPlanPolylineMapObject(pd.Series({"fid": "test_line", "geometry": line}))
            with mp.workdps(80):
                dx_m = mp.mpf(coords[1][0]) - mp.mpf(coords[0][0])
                dy_m = mp.mpf(coords[1][1]) - mp.mpf(coords[0][1])
                true_heading = float(mp.atan2(dy_m, dx_m))
                true_len = float(mp.hypot(dx_m, dy_m))
            for delta in (0.49, 0.1, 1.5e-4, 1e-6, 0.0, true_len * 0.5):
                s = true_len - delta
                px = coords[0][0] + s * ct
                py = coords[0][1] + s * st
                pose = poly_obj.get_nearest_pose_from_position(Point2D(px, py))
                err = abs(pose.heading - true_heading)
                assert err <= TOL, f"len={total_len} delta={delta} cpp={cpp_flag} err={err:.3e}"


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_dx5_calculate_progress_generator_cpp_parity(
    monkeypatch: pytest.MonkeyPatch, cpp_flag: str
) -> None:
    """DX-5 regression: calculate_progress in math_exact must accept generators identically across CPP=1 and CPP=0."""
    from nuplan.common.actor_state.state_representation import StateSE2
    from nuplan.planning.simulation.path.utils import calculate_progress

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)

    with math_mode("math_exact"):
        gen = (StateSE2(float(i), 0.0, 0.0) for i in range(4))
        assert calculate_progress(gen) == [0.0, 1.0, 2.0, 3.0]  # type: ignore[arg-type]
        assert calculate_progress(x for x in ()) == [0.0]  # type: ignore[arg-type]
        assert calculate_progress(StateSE2(1.0, 2.0, 0.0) for _ in range(1)) == [0.0]  # type: ignore[arg-type]
        with pytest.raises(AttributeError):
            calculate_progress([None])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            calculate_progress([StateSE2("1.0", "2.0", 0.0), StateSE2("4.0", "6.0", 0.0)])  # type: ignore[arg-type]


@pytest.mark.parametrize("cpp_flag", ["1", "0"])
def test_n1_polyline_endpoint_heading_when_total_lo_positive(
    monkeypatch: pytest.MonkeyPatch, cpp_flag: str
) -> None:
    """N-1 regression: >32m bent polyline with total_lo > 0 must use backward dh secant at endpoint (<= 1e-12 rad)."""
    import pandas as pd
    from shapely.geometry import LineString

    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.nuplan_map.polyline_map_object import NuPlanPolylineMapObject

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", cpp_flag)

    # Construct a >32m bent polyline with a short sharply turned final segment whose cumulative total_lo > 0
    ox, oy = 330123.45, 4690987.65
    # Search a clean tiny perturbation on first segment length so total_lo > 0 is guaranteed
    chosen_coords = None
    for k in range(1, 50):
        c0 = (ox, oy)
        c1 = (ox + 40.0 + k * 0.13, oy + 7.0 + k * 0.17)
        c2 = (c1[0] + 0.25 * math.cos(1.1), c1[1] + 0.25 * math.sin(1.1))
        poly = NuPlanPolylineMapObject(pd.Series({"fid": "bent_end", "geometry": LineString([c0, c1, c2])}))
        data = poly._ensure_exact_data()
        if data[14][-1] > 0.0:
            chosen_coords = [c0, c1, c2]
            break
    assert chosen_coords is not None

    poly_obj = NuPlanPolylineMapObject(pd.Series({"fid": "bent_end", "geometry": LineString(chosen_coords)}))
    assert poly_obj._ensure_exact_data()[14][-1] > 0.0

    # Independent 80-digit mpmath ground truth at exact endpoint (backward secant from total - dh to total)
    with mp.workdps(80):
        mpts = [(mp.mpf(x), mp.mpf(y)) for x, y in chosen_coords]
        s01 = mp.hypot(mpts[1][0] - mpts[0][0], mpts[1][1] - mpts[0][1])
        s12 = mp.hypot(mpts[2][0] - mpts[1][0], mpts[2][1] - mpts[1][1])
        tot = s01 + s12
        dh = mp.mpf("0.5")
        s_back = tot - dh
        assert s_back < s01
        t = s_back / s01
        bx = mpts[0][0] + t * (mpts[1][0] - mpts[0][0])
        by = mpts[0][1] + t * (mpts[1][1] - mpts[0][1])
        ref_heading = float(mp.atan2(mpts[2][1] - by, mpts[2][0] - bx))

    with math_mode("math_exact"):
        # Query at endpoint and past endpoint
        for qx, qy in (chosen_coords[-1], (chosen_coords[-1][0] + 5.0, chosen_coords[-1][1] + 5.0)):
            pose = poly_obj.get_nearest_pose_from_position(Point2D(qx, qy))
            err = abs(pose.heading - ref_heading)
            assert err <= TOL, f"N-1 endpoint heading err={err:.3e} got={pose.heading} ref={ref_heading} cpp={cpp_flag}"







