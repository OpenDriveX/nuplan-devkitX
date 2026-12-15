"""Tests for the portable C++17 corridor prefilter and occupancy map parity."""

from __future__ import annotations

import numpy as np
import pytest
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.base import CAP_STYLE

from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.planning.simulation.occupancy_map.strtree_occupancy_map import STRTreeOccupancyMap


@pytest.fixture(autouse=True)
def _force_bit_exact_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scope legacy bit-exact parity tests to NUPLAN_MATH_MODE=bit_exact."""
    monkeypatch.setenv("NUPLAN_MATH_MODE", "bit_exact")


def test_cpp_polyline_aabb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp_mod = get_fast_sim_cpp()
    if cpp_mod is None:
        pytest.skip("_fast_sim_cpp extension not built in this environment")

    pts = np.asarray([[1.0, -2.5], [4.25, 3.0], [-0.5, 0.25]], dtype=np.float64)
    minx, miny, maxx, maxy = cpp_mod.polyline_aabb(pts, 1.25)
    assert (minx, miny, maxx, maxy) == (-0.5 - 1.25, -2.5 - 1.25, 4.25 + 1.25, 3.0 + 1.25)

    empty = np.empty((0, 2), dtype=np.float64)
    emin_x, emin_y, emax_x, emax_y = cpp_mod.polyline_aabb(empty, 1.0)
    assert np.isinf(emin_x) and emin_x > 0
    assert np.isinf(emax_x) and emax_x < 0
    assert np.isinf(emin_y) and np.isinf(emax_y)


def test_corridor_query_exact_parity_with_vanilla(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(42)

    # Create a mix of general polygons (stop lines), box entries, and IDM lazy entries.
    boxes = {}
    idm_specs = {}
    base_geoms = {}
    for i in range(12):
        tok = f"box_{i}"
        box = OrientedBox(
            StateSE2(float(rng.uniform(-15, 25)), float(rng.uniform(-10, 10)), float(rng.uniform(-np.pi, np.pi))),
            width=float(rng.uniform(1.6, 2.4)),
            length=float(rng.uniform(3.5, 5.5)),
            height=1.5,
        )
        boxes[tok] = box
        base_geoms[tok] = box.geometry

    for i in range(10):
        tok = f"idm_{i}"
        x0 = float(rng.uniform(-10, 20))
        y0 = float(rng.uniform(-8, 8))
        hdg = float(rng.uniform(-np.pi, np.pi))
        step = np.linspace(0.0, float(rng.uniform(2.0, 10.0)), 6)
        pts_xy = np.column_stack([x0 + step * np.cos(hdg), y0 + step * np.sin(hdg)]).astype(np.float64)
        half_w = 1.0
        box = OrientedBox(StateSE2(x0, y0, hdg), width=2.0, length=4.5, height=1.5)
        idm_specs[tok] = (pts_xy, half_w, box)
        base_geoms[tok] = shapely.unary_union(
            [shapely.linestrings(pts_xy).buffer(half_w, cap_style=CAP_STYLE.flat), box.geometry]
        )

    stop_line = Point(8.0, 0.5).buffer(0.4)
    base_geoms["stop_line_0"] = stop_line

    # Reference occupancy map under NUPLAN_FAST=0
    monkeypatch.setenv("NUPLAN_FAST", "0")
    vanilla_occ = STRTreeOccupancyMap(dict(base_geoms))

    # Fast occupancy map under NUPLAN_FAST=1 (+ C++ if compiled)
    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
    cpp_mod = get_fast_sim_cpp()

    fast_occ = STRTreeOccupancyMap({"stop_line_0": stop_line})
    for tok, box in boxes.items():
        fast_occ._fast_upsert_box(tok, box)
    for tok, (pts_xy, half_w, box) in idm_specs.items():
        if cpp_mod is not None:
            fast_occ._fast_upsert_idm(tok, pts_xy, half_w, box, [None], cpp_mod)
        else:
            fast_occ.insert(tok, base_geoms[tok])

    # Query corridors from each IDM agent and verify exact parity against vanilla STRtree.
    for tok, (pts_xy, half_w, _box) in idm_specs.items():
        q_buf = shapely.linestrings(pts_xy).buffer(half_w, cap_style=CAP_STYLE.flat)

        monkeypatch.setenv("NUPLAN_FAST", "0")
        v_hits = vanilla_occ.intersects(q_buf)
        v_nearest = v_hits.get_nearest_entry_to(tok) if v_hits.size > 1 else None

        monkeypatch.setenv("NUPLAN_FAST", "1")
        f_hits = fast_occ.intersects(q_buf)
        assert set(f_hits.get_all_ids()) == set(v_hits.get_all_ids())
        f_nearest_py = f_hits.get_nearest_entry_to(tok) if f_hits.size > 1 else None
        if v_nearest is None:
            assert f_nearest_py is None
        else:
            assert f_nearest_py is not None
            assert f_nearest_py[0] == v_nearest[0]
            assert f_nearest_py[2] == v_nearest[2]

        if cpp_mod is not None:
            f_nearest_cpp = fast_occ._fast_corridor_query_nearest(
                agent_token=tok,
                q_pts=pts_xy,
                q_half_w=half_w,
                q_buf_fn=lambda b=q_buf: b,
                cpp_mod=cpp_mod,
            )
            if v_nearest is None:
                assert f_nearest_cpp is None
            else:
                assert f_nearest_cpp is not None
                assert f_nearest_cpp[0] == v_nearest[0]
                assert f_nearest_cpp[2] == v_nearest[2]


def test_occupancy_map_exact_tie_and_substring_semantics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify exact tie-breaking fallback and upstream ``gid in agent_token`` filtering."""
    p_self = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    p_left = Polygon([(-3, 0), (-2, 0), (-2, 1), (-3, 1)])
    p_right = Polygon([(3, 0), (4, 0), (4, 1), (3, 1)])
    # Key "a" is a substring of "agent_a" (upstream checks `geom_id not in ignore_id`)
    p_sub = Polygon([(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)])
    geoms = {"agent_a": p_self, "left": p_left, "right": p_right, "a": p_sub}

    monkeypatch.setenv("NUPLAN_FAST", "0")
    v_res = STRTreeOccupancyMap(dict(geoms)).get_nearest_entry_to("agent_a")

    monkeypatch.setenv("NUPLAN_FAST", "1")
    f_res = STRTreeOccupancyMap(dict(geoms)).get_nearest_entry_to("agent_a")
    assert f_res[0] == v_res[0]
    assert f_res[2] == v_res[2]
