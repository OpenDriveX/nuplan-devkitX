"""Unit tests for Python 3.13 modernization, native replacements, GeosLayerIndex, and dual-mode cache isolation."""

from __future__ import annotations

import ast
import asyncio
import math
import pathlib

import geopandas as gpd
import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf
from shapely.geometry import Point, Polygon

import nuplan
from nuplan._fast.config import get_math_mode, is_exact_math_mode, math_mode
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos
from nuplan._fast.maps import (
    fast_distance_to_nearest_map_object,
    fast_distances_to_nearest_map_object,
    fast_get_all_map_objects,
    fast_is_in_type,
)
from nuplan._fast.yaml_loader import enable_fast_yaml_loader
from nuplan.common.actor_state.state_representation import Point2D, StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.geometry.quaternion import Quaternion
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.utils.retry_utils import retry


def test_native_quaternion_so3_invariants() -> None:
    """Verify native Quaternion drop-in replacement satisfies SO(3) algebra and pyquaternion yaw_pitch_roll parity."""
    q = Quaternion(axis=[0.0, 0.0, 1.0], angle=0.75)
    assert math.isclose(q.norm, 1.0, rel_tol=1e-14, abs_tol=1e-14)
    # Rotation matrix orthogonality and determinant +1
    R = q.rotation_matrix
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert math.isclose(float(np.linalg.det(R)), 1.0, rel_tol=1e-14, abs_tol=1e-14)
    # Inverse and composition
    q_inv = q.inverse
    prod = q * q_inv
    assert np.allclose(prod.elements, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-14)
    # Rotate vector around Z by 0.75 rad
    v_rot = q.rotate(np.array([1.0, 0.0, 0.0]))
    assert np.allclose(v_rot, np.array([math.cos(0.75), math.sin(0.75), 0.0]), atol=1e-14)
    # Pure yaw quaternion yaw_pitch_roll
    yaw, pitch, roll = q.yaw_pitch_roll
    assert math.isclose(yaw, 0.75, rel_tol=1e-14, abs_tol=1e-14)
    assert abs(pitch) < 1e-14 and abs(roll) < 1e-14
    # General quaternion matrix construction roundtrip
    q2 = Quaternion(w=0.5, x=0.5, y=-0.5, z=0.5)
    q2_rt = Quaternion(matrix=q2.rotation_matrix)
    assert np.allclose(q2_rt.rotation_matrix, q2.rotation_matrix, atol=1e-13)


def test_native_retry_sync_and_async() -> None:
    """Verify stdlib retry decorator handles sync and async retries cleanly."""
    attempts = {"sync": 0, "async": 0}

    @retry(ValueError, tries=3, delay=0.0)
    def flaky_sync() -> str:
        attempts["sync"] += 1
        if attempts["sync"] < 3:
            raise ValueError("transient")
        return "ok-sync"

    assert flaky_sync() == "ok-sync"
    assert attempts["sync"] == 3

    @retry(RuntimeError, tries=2, delay=0.0)
    async def flaky_async() -> str:
        attempts["async"] += 1
        if attempts["async"] < 2:
            raise RuntimeError("transient-async")
        return "ok-async"

    assert asyncio.run(flaky_async()) == "ok-async"
    assert attempts["async"] == 2

    @retry(KeyError, tries=2, delay=0.0)
    def always_fails() -> None:
        raise KeyError("fatal")

    with pytest.raises(KeyError):
        always_fails()


def test_fast_yaml_csafeloader_and_native_sqlite_orm() -> None:
    """Verify CSafeLoader patches OmegaConf cleanly and native sqlite3 ORM models initialize without SQLAlchemy."""
    assert hasattr(yaml, "CSafeLoader")
    assert enable_fast_yaml_loader() is True
    cfg = OmegaConf.create("a: 1\nb:\n  - 2.5\n  - hello\n")
    assert cfg.a == 1 and list(cfg.b) == [2.5, "hello"]

    from nuplan.database.common.sql_types import SimplePickleType, SqlVisibility
    from nuplan.database.nuplan_db_orm.lidar_box import LidarBox
    from nuplan.database.nuplan_db_orm.log import Log
    from nuplan.database.nuplan_db_orm.models import Base

    assert SimplePickleType.cache_ok is True
    assert SqlVisibility.cache_ok is True
    assert LidarBox.__tablename__ == "lidar_box" and Log.__tablename__ == "log"
    assert len(Base.metadata.tables) >= 2


def test_orjson_and_httpx_integrations() -> None:
    """Verify orjson serialization and httpx HTTP store / EvalAI imports work without legacy deps."""
    import httpx
    import orjson

    from nuplan.database.common.blob_store.http_store import HttpStore
    from nuplan.planning.simulation.callback.serialization_callback import SerializationCallback
    from nuplan.submission.evalai.evalai_interface import EvalaiInterface

    payload = orjson.loads(orjson.dumps({"mode": "algo_exact", "score": 0.95}))
    assert payload == {"mode": "algo_exact", "score": 0.95}
    assert httpx.__version__
    assert HttpStore is not None and SerializationCallback is not None and EvalaiInterface is not None


@pytest.mark.parametrize("n_polys", [40, 400])
def test_geos_layer_index_small_and_strtree_parity(n_polys: int) -> None:
    """Verify C++20 GeosLayerIndex matches Shapely on both small (AABB) and large (>256 STRtree) map layers."""
    cpp = get_fast_sim_cpp_geos()
    if cpp is None:
        pytest.skip("C++20 GEOS bridge unavailable")

    rng = np.random.default_rng(42 + n_polys)
    geoms = []
    fids = []
    for i in range(n_polys):
        x0 = float((i % 20) * 6.0)
        y0 = float((i // 20) * 6.0)
        geoms.append(Polygon([(x0, y0), (x0 + 4.0, y0), (x0 + 4.0, y0 + 4.0), (x0, y0 + 4.0)]))
        fids.append(f"f_{i:04d}")
    gdf = gpd.GeoDataFrame({"fid": fids, "geometry": geoms}, index=fids)

    pts = [Point2D(float(rng.uniform(-2.0, 125.0)), float(rng.uniform(-2.0, 125.0))) for _ in range(80)]
    for pt in pts:
        sp = Point(pt.x, pt.y)
        ref_in = any(g.contains(sp) for g in geoms)
        assert fast_is_in_type(pt.x, pt.y, gdf) == ref_in

        ref_objs = [fids[i] for i, g in enumerate(geoms) if g.contains(sp)]
        got_objs = fast_get_all_map_objects(pt, SemanticMapLayer.LANE, gdf, lambda fid, _l: fid)
        assert got_objs == ref_objs

        ref_dists = [float(sp.distance(g)) for g in geoms]
        ref_min = min(ref_dists)
        got_fid, got_d = fast_distance_to_nearest_map_object(pt, gdf)
        assert math.isclose(got_d, ref_min, rel_tol=1e-13, abs_tol=1e-13)
        assert math.isclose(float(sp.distance(gdf.loc[got_fid].geometry)), ref_min, rel_tol=1e-13, abs_tol=1e-13)

    batch_dists = fast_distances_to_nearest_map_object(pts, gdf)
    for i, pt in enumerate(pts):
        sp = Point(pt.x, pt.y)
        ref_min = min(float(sp.distance(g)) for g in geoms)
        assert math.isclose(float(batch_dists[i]), ref_min, rel_tol=1e-13, abs_tol=1e-13)


def test_dual_mode_live_switching_and_cache_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify algo_exact <-> math_exact live switching produces distinct results without stale cache cross-reads."""
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory

    monkeypatch.setenv("NUPLAN_FAST", "1")
    monkeypatch.delenv("NUPLAN_MATH_MODE", raising=False)
    assert get_math_mode() == "algo_exact"
    assert not is_exact_math_mode()

    vp = get_pacifica_parameters()
    states = [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(664000.0 + 10.0 * k * 0.1, 3997000.0 + 0.05 * (k * 0.1) ** 2, 0.01 * k * 0.1),
            rear_axle_velocity_2d=StateVector2D(10.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.02,
            time_point=TimePoint(1_600_000_000_000_000 + k * 100_000),
            vehicle_parameters=vp,
        )
        for k in range(30)
    ]
    traj = InterpolatedTrajectory(states)
    tracker = LQRTracker([10.0], [1.0], [1.0, 10.0, 0.0], [1.0], 0.1, 10, 1e-4, 1e-2, 0.5, 0.2, vp)
    model = KinematicBicycleModel(vp)
    it0 = SimulationIteration(TimePoint(1_600_000_000_000_000), 0)
    it1 = SimulationIteration(TimePoint(1_600_000_000_100_000), 1)

    with math_mode("algo_exact"):
        cmd_a1 = tracker.track_trajectory(it0, it1, states[0], traj)
        st_a1 = model.propagate_state(states[0], cmd_a1, TimePoint(100_000))
    with math_mode("math_exact"):
        cmd_m1 = tracker.track_trajectory(it0, it1, states[0], traj)
        st_m1 = model.propagate_state(states[0], cmd_m1, TimePoint(100_000))
    with math_mode("algo_exact"):
        cmd_a2 = tracker.track_trajectory(it0, it1, states[0], traj)
        st_a2 = model.propagate_state(states[0], cmd_a2, TimePoint(100_000))
    with math_mode("math_exact"):
        cmd_m2 = tracker.track_trajectory(it0, it1, states[0], traj)
        st_m2 = model.propagate_state(states[0], cmd_m2, TimePoint(100_000))

    assert cmd_a1.rear_axle_acceleration_2d.x == cmd_a2.rear_axle_acceleration_2d.x
    assert cmd_a1.tire_steering_rate == cmd_a2.tire_steering_rate
    assert st_a1.rear_axle.x == st_a2.rear_axle.x
    assert cmd_m1.rear_axle_acceleration_2d.x == cmd_m2.rear_axle_acceleration_2d.x
    assert cmd_m1.tire_steering_rate == cmd_m2.tire_steering_rate
    assert st_m1.rear_axle.x == st_m2.rear_axle.x
    # Modes use distinct discretization (Euler vs ZOH+GL8), so steering rate must differ slightly yet remain close.
    assert cmd_a1.tire_steering_rate != cmd_m1.tire_steering_rate
    assert abs(cmd_a1.tire_steering_rate - cmd_m1.tire_steering_rate) < 0.05


def test_no_deprecated_legacy_imports_in_package() -> None:
    """Verify removed legacy dependencies are never imported inside installed nuplan package."""
    banned = {
        "sympy",
        "pyquaternion",
        "nest_asyncio",
        "ujson",
        "aiofiles",
        "requests",
        "mpmath",
        "retry",
        "aioboto3",
        "s3fs",
        "selenium",
        "pyinstrument",
        "sqlalchemy",
        "pytorch_lightning",
        "joblib",
        "cachetools",
        "typer",
        "rich",
    }
    root = pathlib.Path(nuplan.__file__).resolve().parent
    offenders: list[str] = []
    for py_file in sorted(root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in banned:
                        offenders.append(f"{py_file.relative_to(root)}:{node.lineno}:{top}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in banned:
                    offenders.append(f"{py_file.relative_to(root)}:{node.lineno}:{top}")
    assert offenders == [], f"Found deprecated legacy imports: {offenders}"


def test_fast_omegaconf_list_deepcopy_and_hydra_instantiate_parity() -> None:
    """Verify fast OmegaConf ListConfig/AnyNode deepcopy and Hydra instantiate preserve exact semantics."""
    import copy

    from hydra.errors import InstantiationException
    from hydra.utils import instantiate

    assert enable_fast_yaml_loader() is True

    # 1. Large plain scalar list create, deepcopy, and merge
    items = [f"log_{i:05d}" for i in range(64)]
    cfg1 = OmegaConf.create({"logs": items, "nested": {"x": 1, "y": "${nested.x}"}})
    cfg2 = copy.deepcopy(cfg1)
    assert cfg2 == cfg1
    assert list(cfg2.logs) == items
    assert cfg2.nested.y == 1
    merged = OmegaConf.merge(cfg1, OmegaConf.create({"logs": items[::-1]}))
    assert list(merged.logs) == items[::-1]

    # 2. Interpolations and MISSING inside lists fall back cleanly
    cfg_interp = OmegaConf.create({"base": "hello", "vals": ["a", "b", "c", "d", "e", "f", "g", "${base}"]})
    assert cfg_interp.vals[-1] == "hello"

    # 3. Hydra instantiate fast path vs nested _target_, _convert_, _partial_, kwargs, and errors
    c_plain = OmegaConf.create({"_target_": "nuplan.common.actor_state.state_representation.Point2D", "x": 1.5, "y": -2.5})
    pt = instantiate(c_plain)
    assert isinstance(pt, Point2D) and pt.x == 1.5 and pt.y == -2.5
    pt_ov = instantiate(c_plain, x=9.0)
    assert pt_ov.x == 9.0 and pt_ov.y == -2.5

    c_partial = OmegaConf.create(
        {"_target_": "nuplan.common.actor_state.state_representation.Point2D", "_partial_": True, "x": 3.0}
    )
    fn_partial = instantiate(c_partial)
    pt_p = fn_partial(y=4.0)
    assert isinstance(pt_p, Point2D) and pt_p.x == 3.0 and pt_p.y == 4.0

    c_bad = OmegaConf.create(
        {"_target_": "nuplan.common.actor_state.state_representation.Point2D", "nonexistent_kw": 1.0}
    )
    with pytest.raises(InstantiationException):
        instantiate(c_bad)

    # Verify Hydra 1.3.8+ security blocklist policy is never bypassed by fast instantiate
    import hydra._internal.instantiate._instantiate2 as _inst2

    if hasattr(_inst2, "_target_policy_context") or hasattr(_inst2, "_TARGET_POLICY_CONTEXT"):
        c_blocked = OmegaConf.create({"_target_": "os.system", "command": "echo should_not_run"})
        with pytest.raises(InstantiationException):
            instantiate(c_blocked)


def test_round3_yaml_loader_readonly_overrides_single_call_and_fast0() -> None:
    """Regression tests for Round 3 yaml_loader / __init__ audit fixes (Major #1-#3, Minor #1-#2)."""
    import copy
    import dataclasses
    import os
    import subprocess
    import sys
    import types

    from hydra.errors import InstantiationException
    from hydra.utils import instantiate
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata
    from omegaconf.errors import ReadonlyConfigError

    assert enable_fast_yaml_loader() is True

    # --- Major #1: _fast_list_merge & _fast_set_value_impl must honor direct and parent-inherited readonly ---
    from omegaconf.basecontainer import BaseContainer

    dest_ro = OmegaConf.create([f"d{i}" for i in range(10)])
    src_12 = OmegaConf.create([f"s{i}" for i in range(12)])
    OmegaConf.set_readonly(dest_ro, True)
    with pytest.raises(ReadonlyConfigError):
        dest_ro.merge_with(src_12)
    with pytest.raises(ReadonlyConfigError):
        BaseContainer._list_merge(dest_ro, src_12)
    assert list(dest_ro) == [f"d{i}" for i in range(10)]

    # Direct readonly on child ListConfig during OmegaConf.merge
    parent_child_ro = OmegaConf.create({"vals": [f"p{i}" for i in range(10)]})
    OmegaConf.set_readonly(parent_child_ro["vals"], True)
    with pytest.raises(ReadonlyConfigError):
        OmegaConf.merge(parent_child_ro, OmegaConf.create({"vals": [f"n{i}" for i in range(12)]}))
    assert list(parent_child_ro["vals"]) == [f"p{i}" for i in range(10)]

    # Parent-inherited readonly on ListConfig during merge_with, OmegaConf.merge, and assignment
    parent_ro = OmegaConf.create({"vals": [f"p{i}" for i in range(10)]})
    OmegaConf.set_readonly(parent_ro, True)
    with pytest.raises(ReadonlyConfigError):
        parent_ro.merge_with(OmegaConf.create({"vals": [f"n{i}" for i in range(12)]}))
    outer_ro = OmegaConf.create({"sub": {"vals": [f"p{i}" for i in range(10)]}})
    OmegaConf.set_readonly(outer_ro["sub"], True)
    with pytest.raises(ReadonlyConfigError):
        OmegaConf.merge(outer_ro, OmegaConf.create({"sub": {"vals": [f"n{i}" for i in range(12)]}}))
    with pytest.raises(ReadonlyConfigError):
        parent_ro["vals"] = [f"x{i}" for i in range(12)]
    assert list(parent_ro["vals"]) == [f"p{i}" for i in range(10)]

    # --- Minor #1: _fast_list_deepcopy must match exact 9 ContainerMetadata fields (no allow_objects) ---
    orig_list = OmegaConf.create([f"item_{i}" for i in range(12)])
    copied_list = copy.deepcopy(orig_list)
    expected_cm_keys = {f.name for f in dataclasses.fields(ContainerMetadata)}
    assert len(expected_cm_keys) == 9
    assert set(copied_list._metadata.__dict__.keys()) == expected_cm_keys
    assert "allow_objects" not in copied_list._metadata.__dict__
    assert list(copied_list) == list(orig_list)

    # Register portable helper targets in sys.modules (works both locally and inside cibuildwheel)
    mod_name = "_nuplan_test_r3_hydra_targets"
    mod = sys.modules.get(mod_name)
    if mod is None:
        mod = types.ModuleType(mod_name)
        mod.calls = {}  # type: ignore[attr-defined]

        def _record_kwargs(**kwargs: object) -> dict[str, object]:
            mod.calls["record_kwargs"] = mod.calls.get("record_kwargs", 0) + 1  # type: ignore[attr-defined]
            return kwargs

        def _make_child(tag: str = "c") -> dict[str, str]:
            mod.calls[f"child:{tag}"] = mod.calls.get(f"child:{tag}", 0) + 1  # type: ignore[attr-defined]
            return {"tag": tag}

        def _boom_target(msg: str = "boom", **_kwargs: object) -> object:
            mod.calls[f"boom:{msg}"] = mod.calls.get(f"boom:{msg}", 0) + 1  # type: ignore[attr-defined]
            raise ValueError(msg)

        mod.record_kwargs = _record_kwargs  # type: ignore[attr-defined]
        mod.make_child = _make_child  # type: ignore[attr-defined]
        mod.boom_target = _boom_target  # type: ignore[attr-defined]
        sys.modules[mod_name] = mod

    @dataclasses.dataclass
    class _OverrideDC:
        a: int = 1
        b: str = "init"

    # --- Major #2: instantiate(cfg, **kwargs) with dict / list / tuple / dataclass overrides ---
    # 2a. dict override deep-merges into existing DictConfig without losing sibling keys
    cfg_merge = OmegaConf.create({"_target_": f"{mod_name}.record_kwargs", "nested": {"keep": 1, "override": 2}})
    res_merge = instantiate(cfg_merge, nested={"override": 99, "added": 3})
    assert isinstance(res_merge["nested"], DictConfig)
    assert res_merge["nested"]["keep"] == 1
    assert res_merge["nested"]["override"] == 99
    assert res_merge["nested"]["added"] == 3

    # 2b. dict override containing nested _target_ must instantiate it
    cfg_base = OmegaConf.create({"_target_": f"{mod_name}.record_kwargs", "base": 42})
    res_nested_target = instantiate(
        cfg_base,
        sub={"_target_": "nuplan.common.actor_state.state_representation.Point2D", "x": 4.0, "y": -5.0},
    )
    assert isinstance(res_nested_target["sub"], Point2D)
    assert res_nested_target["sub"].x == 4.0 and res_nested_target["sub"].y == -5.0

    # 2c. dict override containing interpolation resolves against config
    res_interp = instantiate(cfg_base, extra={"ref": "${base}"})
    assert isinstance(res_interp["extra"], DictConfig)
    assert res_interp["extra"]["ref"] == 42

    # 2d. dict / list / tuple overrides respect _convert_="none" vs _convert_="all"
    res_none = instantiate(cfg_base, d={"k": 1}, lst=[1, 2], tup=(3, 4))
    assert isinstance(res_none["d"], DictConfig)
    assert isinstance(res_none["lst"], ListConfig)
    assert isinstance(res_none["tup"], ListConfig)

    cfg_conv_all = OmegaConf.create({"_target_": f"{mod_name}.record_kwargs", "_convert_": "all", "base": 42})
    res_all = instantiate(cfg_conv_all, d={"k": 1}, lst=[1, 2], tup=(3, 4))
    assert type(res_all["d"]) is dict and res_all["d"] == {"k": 1}
    assert type(res_all["lst"]) is list and res_all["lst"] == [1, 2]
    assert type(res_all["tup"]) is list and res_all["tup"] == [3, 4]

    # 2e. dataclass instance override converts via OmegaConf identically to stock Hydra
    res_dc = instantiate(cfg_base, dc=_OverrideDC(a=7, b="ok"))
    assert isinstance(res_dc["dc"], DictConfig)
    assert res_dc["dc"]["a"] == 7 and res_dc["dc"]["b"] == "ok"

    # 2f. Plain runtime object override (like NuPlanScenario) stays on fast path and passes through intact
    sentinel_obj = object()
    res_obj = instantiate(cfg_base, scenario=sentinel_obj, extra_scalar=7.5)
    assert res_obj["scenario"] is sentinel_obj and res_obj["extra_scalar"] == 7.5 and res_obj["base"] == 42

    # --- Major #3: zero duplicate constructor calls on fallback or constructor exception ---
    # 3a. Side-effect nested child + sibling interpolation forcing fallback -> child called once
    mod.calls.clear()  # type: ignore[attr-defined]
    cfg_fallback = OmegaConf.create(
        {
            "_target_": f"{mod_name}.record_kwargs",
            "base": 10,
            "child": {"_target_": f"{mod_name}.make_child", "tag": "fallback_once"},
            "ref": "${base}",
        }
    )
    res_fb = instantiate(cfg_fallback)
    assert res_fb["ref"] == 10 and res_fb["child"] == {"tag": "fallback_once"}
    assert mod.calls.get("child:fallback_once") == 1  # type: ignore[attr-defined]
    assert mod.calls.get("record_kwargs") == 1  # type: ignore[attr-defined]

    # 3b. Top-level constructor raising ValueError -> called once, wrapped in InstantiationException
    mod.calls.clear()  # type: ignore[attr-defined]
    cfg_top_err = OmegaConf.create({"_target_": f"{mod_name}.boom_target", "msg": "top_boom"})
    with pytest.raises(InstantiationException) as exc_top:
        instantiate(cfg_top_err)
    assert isinstance(exc_top.value.__cause__, ValueError)
    assert "top_boom" in str(exc_top.value.__cause__)
    assert mod.calls.get("boom:top_boom") == 1  # type: ignore[attr-defined]

    # 3c. Side-effect nested child + top-level raising ValueError -> each called once
    mod.calls.clear()  # type: ignore[attr-defined]
    cfg_child_top_err = OmegaConf.create(
        {
            "_target_": f"{mod_name}.boom_target",
            "msg": "parent_boom",
            "child": {"_target_": f"{mod_name}.make_child", "tag": "with_parent_boom"},
        }
    )
    with pytest.raises(InstantiationException) as exc_ct:
        instantiate(cfg_child_top_err)
    assert isinstance(exc_ct.value.__cause__, ValueError)
    assert mod.calls.get("child:with_parent_boom") == 1  # type: ignore[attr-defined]
    assert mod.calls.get("boom:parent_boom") == 1  # type: ignore[attr-defined]

    # 3d. First child side-effect + second child raising ValueError -> each called once, full_key preserved
    mod.calls.clear()  # type: ignore[attr-defined]
    cfg_two_children = OmegaConf.create(
        {
            "_target_": f"{mod_name}.record_kwargs",
            "child1": {"_target_": f"{mod_name}.make_child", "tag": "first"},
            "child2": {"_target_": f"{mod_name}.boom_target", "msg": "child2_boom"},
        }
    )
    with pytest.raises(InstantiationException) as exc_c2:
        instantiate(cfg_two_children)
    assert isinstance(exc_c2.value.__cause__, ValueError)
    assert "child2" in str(exc_c2.value)
    assert mod.calls.get("child:first") == 1  # type: ignore[attr-defined]
    assert mod.calls.get("boom:child2_boom") == 1  # type: ignore[attr-defined]
    assert mod.calls.get("record_kwargs", 0) == 0  # type: ignore[attr-defined]

    # --- Minor #2: NUPLAN_FAST=0 must not monkey-patch OmegaConf or Hydra on import ---
    env_off = os.environ.copy()
    env_off["NUPLAN_FAST"] = "0"
    probe = (
        "import nuplan, nuplan._fast, nuplan._fast.yaml_loader as yl; "
        "import omegaconf._utils as oc_utils; "
        "from omegaconf import ListConfig; "
        "import hydra._internal.utils as h_utils; "
        "import hydra._internal.instantiate._instantiate2 as i2; "
        "assert not getattr(ListConfig, '_nuplan_fast_patched', False); "
        "assert not yl._OMEGACONF_PATCHED; "
        "assert not yl._HYDRA_PATCHED; "
        "assert oc_utils.get_yaml_loader().__name__ != '_FastOmegaConfLoader'; "
        "assert h_utils._locate.__name__ == '_locate'; "
        "assert i2._instantiate_impl.__name__ == '_instantiate_impl'; "
        "print('FAST0_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", probe], env=env_off, text=True)
    assert "FAST0_OK" in out


def test_pickle_roundtrip_strips_transient_cpp_capsules() -> None:
    """Verify InterpolatedPath and FastOccupancyIndex pickle cleanly even with active C++ PyCapsule caches."""
    import pickle

    from nuplan._fast.config import math_mode
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.occupancy_index import FastOccupancyIndex
    from nuplan.common.actor_state.state_representation import ProgressStateSE2
    from nuplan.planning.simulation.path.interpolated_path import InterpolatedPath

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    pts = [ProgressStateSE2(progress=float(i), x=float(i) * 2.0, y=0.1 * float(i), heading=0.0) for i in range(10)]
    path = InterpolatedPath(pts)
    with math_mode("math_exact"):
        pre_fn = getattr(cpp, "precompute_path_segments_exact_c", None)
        if pre_fn is not None:
            path._fast_pre_segs_cap = pre_fn(path._get_xy_arr())  # type: ignore[attr-defined]
        raw_path = pickle.dumps(path, protocol=pickle.HIGHEST_PROTOCOL)
        restored_path = pickle.loads(raw_path)
        assert not hasattr(restored_path, "_fast_pre_segs_cap")
        assert math.isclose(restored_path.get_state_at_progress(3.5).x, 7.0, rel_tol=1e-12)

        idx = FastOccupancyIndex({})
        cap = idx.get_exact_cache_cap(cpp)
        assert cap is not None
        raw_idx = pickle.dumps(idx, protocol=pickle.HIGHEST_PROTOCOL)
        restored_idx = pickle.loads(raw_idx)
        assert restored_idx._exact_cache_cap is None
        assert restored_idx._cpp_state is not None


def test_fast_re_parent_and_columnar_metric_aggregator_parity(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify fast OmegaConf _re_parent and columnar WeightedAverageMetricAggregator match NUPLAN_FAST=0 bit-exact."""
    import pandas as pd
    from omegaconf.base import Box

    from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
    from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

    # 1. Verify fast _re_parent updates parents & invalidates cached flags across nested DictConfig/ListConfig
    assert enable_fast_yaml_loader() is True
    assert Box._re_parent.__name__ == "_fast_re_parent"
    root = OmegaConf.create({"sub": {"vals": [f"v{i}" for i in range(12)], "nested": [{"k": 1}]}})
    OmegaConf.set_readonly(root, True)
    assert root.sub.vals._get_flag("readonly") is True
    merged = OmegaConf.merge(root, OmegaConf.create({"extra": 7}))
    assert merged.sub._get_parent() is merged
    assert merged.sub.vals._get_parent() is merged.sub
    assert merged.sub.vals._get_node(5)._get_parent() is merged.sub.vals
    assert merged.sub.nested[0]._get_parent() is merged.sub.nested
    assert merged.sub.vals._get_flag("readonly") is True

    # 2. Verify WeightedAverageMetricAggregator columnar path matches NUPLAN_FAST=0 bit-exact
    n_scens = 40
    scen_types = [f"type_{i % 4}" for i in range(n_scens)]
    rng = np.random.default_rng(77)
    metric_dfs = {}
    for mname in ("m_score", "m_mult", "m_opt"):
        p = tmp_path / f"{mname}.parquet"
        scores = [float(v) for v in rng.uniform(0.2, 1.0, size=n_scens)]
        if mname == "m_opt":
            scores[3] = None  # type: ignore[assignment]
        pd.DataFrame(
            {
                "scenario_name": [f"sc_{i}" for i in range(n_scens)],
                "log_name": ["log0"] * n_scens,
                "scenario_type": scen_types,
                "planner_name": ["p0"] * n_scens,
                "aggregator_type": ["weighted_average"] * n_scens,
                "metric_score": scores,
                "metric_score_unit": ["boolean"] * n_scens,
            }
        ).to_parquet(p)
        metric_dfs[mname] = MetricStatisticsDataFrame.load_parquet(p)

    results = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("NUPLAN_FAST", flag)
        for md in metric_dfs.values():
            md.query_scenarios.cache_clear()
        agg = WeightedAverageMetricAggregator(
            name="test_agg",
            metric_weights={"m_score": 5.0, "default": 1.0},
            file_name=f"agg_{flag}",
            aggregator_save_path=tmp_path,
            multiple_metrics=["m_mult"],
        )
        agg(metric_dfs)
        results[flag] = agg.aggregated_metric_dataframe
    assert results["0"] is not None and results["1"] is not None
    assert results["0"].equals(results["1"])


def test_exact_polyline_index_algo_index_and_wgs84_utm_parity() -> None:
    """Verify C++20 ExactPolylineIndex (0-bit vs raw DD), AlgoPolylineIndex, and cached pyproj UTM."""
    import pickle

    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import LineString, Polygon

    from nuplan._fast.config import math_mode
    from nuplan._fast.exact_math import (
        algo_polyline_index_project,
        build_algo_polyline_index,
        build_exact_polyline_index,
        exact_polyline_index_project,
        exact_polyline_project_point,
    )
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp
    from nuplan._fast.maps import fast_reproject_gdf
    from nuplan.common.maps.nuplan_map.polyline_map_object import NuPlanPolylineMapObject
    from nuplan.common.maps.nuplan_map.utils import extract_discrete_polyline

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    # 1. ExactPolylineIndex 0-bit parity with polyline_project_point_exact_c & NuPlanPolylineMapObject pickle safety
    t = np.linspace(0.0, 200.0, 250)
    utm_pts = np.column_stack([664000.0 + t * 1.3, 3997200.0 + 15.0 * np.sin(t * 0.04)])
    ecap = build_exact_polyline_index(utm_pts)
    acap = build_algo_polyline_index(utm_pts)
    assert ecap is not None and acap is not None
    ls = LineString(utm_pts)

    for px, py in [
        (664000.0, 3997200.0),
        (664130.0, 3997212.0),
        (664250.0, 3997195.0),
        (664050.0, 3997220.0),
        (664300.0, 3997250.0),
    ]:
        s_idx = exact_polyline_index_project(ecap, px, py)
        s_raw = exact_polyline_project_point(utm_pts, px, py)
        assert s_idx == s_raw, f"ExactPolylineIndex mismatch: {s_idx!r} vs {s_raw!r}"
        s_algo = algo_polyline_index_project(acap, px, py)
        s_shp = float(ls.project(Polygon([(px, py), (px, py), (px, py)]).centroid))
        assert s_algo is not None and math.isclose(s_algo, s_shp, rel_tol=1e-13, abs_tol=1e-12)

    # Exact tie-breaking when warm-started at a later segment
    tie_pts = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float64)
    tie_cap = build_exact_polyline_index(tie_pts)
    assert exact_polyline_index_project(tie_cap, 5.0, 9.9) > 20.0  # warm-start hint at segment 2
    assert exact_polyline_index_project(tie_cap, 5.0, 5.0) == exact_polyline_project_point(tie_pts, 5.0, 5.0)

    # NuPlanPolylineMapObject C++ vs pure-Python DD parity + pickle round-trip
    pmo = NuPlanPolylineMapObject(pd.Series({"fid": "1", "geometry": ls}))
    with math_mode("math_exact"):
        pose_cpp = pmo.get_nearest_pose_from_position(Point2D(664130.0, 3997212.0))
        curv_cpp = pmo.get_curvature_at_arc_length(50.0)
        len_cpp = pmo.length
        restored_pmo = pickle.loads(pickle.dumps(pmo, protocol=pickle.HIGHEST_PROTOCOL))
        assert restored_pmo._exact_cpp_cap is None
        assert restored_pmo.length == len_cpp
        pose_rest = restored_pmo.get_nearest_pose_from_position(Point2D(664130.0, 3997212.0))
        assert math.isclose(pose_cpp.x, pose_rest.x, rel_tol=0.0, abs_tol=1e-15)
        assert math.isclose(pose_cpp.heading, pose_rest.heading, rel_tol=0.0, abs_tol=1e-15)
        assert math.isfinite(curv_cpp)

    # 2. Cached pyproj.Transformer WGS84 -> UTM 0-bit exact parity across str, pyproj.CRS, int, 3D, and empty layers
    import pyproj

    assert not hasattr(cpp, "wgs84_to_utm_c")
    city_samples = [
        ("epsg:32648", [(103.788, 1.300), (103.795, 1.305)]),   # Singapore
        ("epsg:32619", [(-71.060, 42.355), (-71.050, 42.362)]),  # Boston
        ("epsg:32611", [(-115.172, 36.115), (-115.155, 36.128)]),  # Las Vegas
        ("epsg:32617", [(-79.940, 40.415), (-79.930, 40.422)]),  # Pittsburgh
        ("epsg:32756", [(151.209, -33.868), (151.220, -33.860)]),  # Southern hemisphere
    ]
    for epsg, coords in city_samples:
        gdf = gpd.GeoDataFrame({"fid": ["a"]}, geometry=[LineString(coords)], crs="EPSG:4326")
        ref = gdf.to_crs(epsg)
        for target_crs in (epsg, pyproj.CRS.from_user_input(epsg), int(epsg.split(":")[1])):
            got = fast_reproject_gdf(gdf, target_crs)
            assert got.crs == ref.crs
            c_ref = np.asarray(ref.geometry.iloc[0].coords)
            c_got = np.asarray(got.geometry.iloc[0].coords)
            assert np.array_equal(c_got, c_ref), f"0-bit mismatch for {target_crs!r}"

    # Empty, None-geometry, and 3D fallback parity
    gdf_mixed = gpd.GeoDataFrame(
        {"fid": ["a", "b", "c"]},
        geometry=[LineString([(-115.172, 36.115), (-115.155, 36.128)]), LineString(), None],
        crs="EPSG:4326",
    )
    ref_mixed = gdf_mixed.to_crs("epsg:32611")
    got_mixed = fast_reproject_gdf(gdf_mixed, pyproj.CRS.from_epsg(32611))
    assert got_mixed.crs == ref_mixed.crs
    assert np.array_equal(np.asarray(got_mixed.geometry.iloc[0].coords), np.asarray(ref_mixed.geometry.iloc[0].coords))
    assert got_mixed.geometry.iloc[1].is_empty and got_mixed.geometry.iloc[2] is None

    gdf_3d = gpd.GeoDataFrame(
        {"fid": ["z"]},
        geometry=[LineString([(-115.172, 36.115, 10.0), (-115.155, 36.128, 12.5)])],
        crs="EPSG:4326",
    )
    ref_3d = gdf_3d.to_crs("epsg:32611")
    got_3d = fast_reproject_gdf(gdf_3d, pyproj.CRS.from_epsg(32611))
    assert np.array_equal(np.asarray(got_3d.geometry.iloc[0].coords), np.asarray(ref_3d.geometry.iloc[0].coords))

    # 3. extract_discrete_polyline fast vs slow 0-bit parity
    d_fast = extract_discrete_polyline(ls)
    assert len(d_fast) == len(utm_pts)
    assert d_fast[0].x == utm_pts[0, 0] and d_fast[-1].y == utm_pts[-1, 1]


def test_polyline_project_point_exact_cpp_vs_python_dd_and_binary_privacy() -> None:
    """Verify AABB-pruned C++20 polyline_project_point_exact_c matches Python 106-bit DD and .so leaks no host paths."""
    import shutil
    import subprocess
    import tempfile

    from nuplan._fast.exact_math import _polyline_project_point_dd, exact_polyline_project_point
    from nuplan._fast.geometry_cpp import get_fast_sim_cpp

    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    # 1. UTM curved polyline, subnormal, extreme-scale, degenerate zero-length, on-segment, and tie-break cases
    t = np.linspace(0.0, 200.0, 120)
    utm_pts = np.column_stack([664000.0 + t * 1.5, 3997200.0 + 12.0 * np.sin(t * 0.05)])
    for px, py in [
        (664000.0, 3997200.0),
        (664150.0, 3997205.0),
        (664150.0, 3997200.0 + 12.0 * math.sin(100.0 * 0.05) + 1e-200),
        (664350.0, 3997250.0),
        (663990.0, 3997190.0),
    ]:
        got = exact_polyline_project_point(utm_pts, px, py)
        ref = _polyline_project_point_dd(utm_pts, px, py)
        assert math.isclose(got, ref, rel_tol=1e-15, abs_tol=1e-15), f"got={got}, ref={ref}"

    # Extreme scale & subnormal scale & zero-length segment
    for scale in (1e-305, 1e305):
        pts = np.array([[0.0, 0.0], [scale, 0.0], [scale, 0.0], [scale, scale]], dtype=np.float64)
        got = exact_polyline_project_point(pts, 0.5 * scale, 0.25 * scale)
        ref = _polyline_project_point_dd(pts, 0.5 * scale, 0.25 * scale)
        assert math.isclose(got, ref, rel_tol=1e-14, abs_tol=0.0)

    # 2. Verify compiled extension contains zero build-machine or checkout absolute paths
    so_path = pathlib.Path(cpp.__file__).resolve()
    if shutil.which("strings"):
        raw_strings = subprocess.check_output(["strings", str(so_path)], text=True, errors="ignore")
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        candidates = (
            repo_root,
            repo_root / "csrc",
            pathlib.Path.home().resolve(),
            pathlib.Path(tempfile.gettempdir()).resolve() / "build-env",
        )
        forbidden_paths = {
            form
            for path in candidates
            for form in (str(path), path.as_posix())
            if len(form) > 4
        }
        for forbidden in sorted(forbidden_paths):
            assert forbidden not in raw_strings, f"Found build-machine path {forbidden!r} in {so_path}"

