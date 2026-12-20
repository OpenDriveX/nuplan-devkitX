"""Unit and integration tests for hardware-adaptive conservative worker auto-tuning."""

from __future__ import annotations

import concurrent.futures
import gc
import importlib
import json
import math
import os
import subprocess
import sys
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest import mock

import hydra
import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf

import nuplan
import nuplan._fast as nuplan_fast
from nuplan._fast.config import math_mode
from nuplan._fast.hardware import (
    BLAS_SINGLE_THREAD_ENV,
    DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB,
    DEFAULT_MAX_AUTO_WORKERS,
    DEFAULT_MAX_CITY_CHUNK_SIZE,
    DEFAULT_MIN_RAM_HEADROOM_GIB,
    DEFAULT_PROCESS_RAM_PER_WORKER_GIB,
    HardwareProfile,
    allocate_city_workers,
    apply_single_thread_blas_env,
    city_grouped_chunks,
    compute_conservative_workers,
    detect_hardware_profile,
    extract_city_key,
    group_by_city,
    parse_cpu_list,
    recommend_dataloader_workers,
    recommend_worker_plan,
    select_mp_start_method,
)
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.database.nuplan_db_orm.nuplandb_wrapper import load_log_db_mapping
from nuplan.planning.script.builders.simulation_callback_builder import build_callbacks_worker
from nuplan.planning.script.builders.worker_pool_builder import build_worker
from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
from nuplan.planning.simulation.runner.abstract_runner import AbstractRunner
from nuplan.planning.simulation.runner.executor import _run_simulation_batch, execute_runners
from nuplan.planning.simulation.runner.runner_report import RunnerReport
from nuplan.planning.utils.multithreading.worker_parallel import (
    DEFAULT_MAX_PROCESS_CHUNKSIZE,
    SingleMachineParallelExecutor,
)
from nuplan.planning.utils.multithreading.worker_pool import Task, WorkerResources
from nuplan.planning.utils.multithreading.worker_sequential import Sequential
from nuplan.planning.utils.multithreading.worker_utils import chunk_list

_GIB = 1024**3


def _make_profile(
    *,
    logical_cpus: int,
    physical_cpus: int,
    available_ram_gib: float,
    host_total_ram_gib: float | None = None,
    cgroup_cpu_quota: float | None = None,
    cgroup_memory_limit_gib: float | None = None,
    affinity_cpus: Tuple[int, ...] | None = None,
) -> HardwareProfile:
    eff = min(float(physical_cpus), cgroup_cpu_quota) if cgroup_cpu_quota is not None else float(physical_cpus)
    total_gib = host_total_ram_gib if host_total_ram_gib is not None else max(available_ram_gib, 1.0)
    return HardwareProfile(
        logical_cpus=logical_cpus,
        physical_cpus=physical_cpus,
        cgroup_cpu_quota=cgroup_cpu_quota,
        effective_physical_cpus=eff,
        host_total_ram_bytes=int(total_gib * _GIB),
        host_available_ram_bytes=int(available_ram_gib * _GIB),
        cgroup_memory_limit_bytes=int(cgroup_memory_limit_gib * _GIB) if cgroup_memory_limit_gib is not None else None,
        available_ram_bytes=int(available_ram_gib * _GIB),
        affinity_cpus=affinity_cpus,
    )


def _create_mock_sysfs_topology(root: Path, sibling_groups: List[Tuple[int, ...]]) -> None:
    for group in sibling_groups:
        spec = ",".join(str(c) for c in group)
        for cpu_id in group:
            topo = root / f"cpu{cpu_id}" / "topology"
            topo.mkdir(parents=True, exist_ok=True)
            (topo / "thread_siblings_list").write_text(spec + "\n", encoding="utf-8")


def _write_mock_meminfo(path: Path, *, total_gib: float, available_gib: float) -> Path:
    total_kb = int(round(total_gib * _GIB / 1024))
    avail_kb = int(round(available_gib * _GIB / 1024))
    path.write_text(
        f"MemTotal:       {total_kb} kB\nMemFree:        {avail_kb // 2} kB\nMemAvailable:   {avail_kb} kB\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Picklable top-level helpers for ProcessPoolExecutor integration tests
# ---------------------------------------------------------------------------


def _worker_read_blas_env(_: int) -> Dict[str, str | None]:
    return {k: os.environ.get(k) for k in BLAS_SINGLE_THREAD_ENV}


def _worker_propagate_kinematic_sample(args: Tuple[str, int, float, float]) -> Tuple[float, float, float, float]:
    """Run real KinematicBicycleModel propagation under algo_exact or math_exact."""
    mode, seed, speed, steer = args
    vp = get_pacifica_parameters()
    model = KinematicBicycleModel(vp)
    ego = EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(10.0 + seed * 0.5, -4.0 + seed * 0.25, 0.1 * math.sin(seed)),
        rear_axle_velocity_2d=StateVector2D(speed, 0.0),
        rear_axle_acceleration_2d=StateVector2D(0.4, 0.0),
        tire_steering_angle=steer,
        time_point=TimePoint(0),
        vehicle_parameters=vp,
    )
    dt = TimePoint(100_000)  # 0.1 s
    with math_mode(mode):
        cur = ego
        for step in range(15):
            ctrl = cur.dynamic_car_state
            cur = model.propagate_state(cur, ctrl, dt)
            # Small deterministic steering update
            cur = EgoState.build_from_rear_axle(
                rear_axle_pose=cur.rear_axle,
                rear_axle_velocity_2d=cur.dynamic_car_state.rear_axle_velocity_2d,
                rear_axle_acceleration_2d=StateVector2D(0.25 * math.cos(0.2 * step + seed), 0.0),
                tire_steering_angle=steer * math.cos(0.15 * step),
                time_point=cur.time_point,
                vehicle_parameters=vp,
            )
    return (
        cur.rear_axle.x,
        cur.rear_axle.y,
        cur.rear_axle.heading,
        cur.dynamic_car_state.speed,
    )


@dataclass
class _DummyScenario:
    scenario_name: str
    log_name: str
    _map_name: str

    @property
    def map_api(self) -> Any:
        raise AssertionError("extract_city_key must not trigger lazy map_api loading")


class _DummyPlanner:
    def name(self) -> str:
        return "dummy_planner"


class _DummyCityRunner(AbstractRunner):
    """Picklable multi-city runner that records deterministic math output and worker city."""

    def __init__(self, idx: int, city: str, mode: str) -> None:
        self._idx = idx
        self._city = city
        self._mode = mode
        self._scenario = _DummyScenario(scenario_name=f"scen_{idx}", log_name=f"log_{city}", _map_name=city)
        self._planner = _DummyPlanner()

    @property
    def scenario(self) -> Any:
        return self._scenario

    @property
    def planner(self) -> Any:
        return self._planner

    def run(self) -> RunnerReport:
        x, y, h, v = _worker_propagate_kinematic_sample((self._mode, self._idx, 6.0 + 0.1 * self._idx, 0.05))
        return RunnerReport(
            succeeded=True,
            error_message=None,
            start_time=0.0,
            end_time=1.0,
            planner_report=None,
            scenario_name=f"{self._scenario.scenario_name}|{x:.17g}|{y:.17g}|{h:.17g}|{v:.17g}",
            planner_name=self._planner.name(),
            log_name=self._scenario.log_name,
        )


# ---------------------------------------------------------------------------
# 1. Parsing & Hardware Detection Tests
# ---------------------------------------------------------------------------


def test_top_level_and_fast_exports_preserved() -> None:
    assert hasattr(nuplan, "__file__")
    for name in (
        "BLAS_SINGLE_THREAD_ENV",
        "DEFAULT_MAX_AUTO_WORKERS",
        "DEFAULT_MAX_CITY_CHUNK_SIZE",
        "HardwareProfile",
        "WorkerPlan",
        "allocate_city_workers",
        "apply_single_thread_blas_env",
        "city_grouped_chunks",
        "compute_conservative_workers",
        "detect_hardware_profile",
        "extract_city_key",
        "group_by_city",
        "recommend_dataloader_workers",
        "recommend_worker_plan",
        "select_mp_start_method",
    ):
        assert hasattr(nuplan_fast, name), f"Missing export {name} in nuplan._fast"
    assert DEFAULT_MAX_AUTO_WORKERS == 32
    assert DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB == 1.0
    assert DEFAULT_PROCESS_RAM_PER_WORKER_GIB == 1.5
    assert DEFAULT_MIN_RAM_HEADROOM_GIB == 2.0
    assert 8 <= DEFAULT_MAX_CITY_CHUNK_SIZE <= 16


def test_parse_cpu_list_variants() -> None:
    assert parse_cpu_list("") == set()
    assert parse_cpu_list("0,72") == {0, 72}
    assert parse_cpu_list("0-3,8-10,15") == {0, 1, 2, 3, 8, 9, 10, 15}
    assert parse_cpu_list("3-1") == {1, 2, 3}


def test_detect_hardware_profile_real_host_sanity() -> None:
    hw = detect_hardware_profile()
    assert hw.logical_cpus >= 1
    assert 1 <= hw.physical_cpus <= hw.logical_cpus
    assert hw.effective_physical_cpus > 0
    assert hw.effective_physical_cpus <= float(hw.physical_cpus) + 1e-9
    assert hw.available_ram_bytes >= 0
    assert hw.available_ram_bytes <= hw.host_available_ram_bytes


def test_detect_taskset_affinity_and_ht_sibling_dedup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 8 physical cores with 2-way hyper-threading: (0,8), (1,9), ..., (7,15)
    sysfs_root = tmp_path / "sys_cpu"
    _create_mock_sysfs_topology(sysfs_root, [(i, i + 8) for i in range(8)])
    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/\n", encoding="utf-8")
    meminfo = _write_mock_meminfo(tmp_path / "meminfo", total_gib=64.0, available_gib=48.0)

    # Case A: taskset -c 0,8 (2 HT siblings of a single physical core)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 8}, raising=False)
    hw_one = detect_hardware_profile(
        sysfs_cpu_root=sysfs_root, cgroup_root=cg_root, proc_cgroup_path=proc_cg, proc_meminfo_path=meminfo
    )
    assert hw_one.logical_cpus == 2
    assert hw_one.physical_cpus == 1
    assert hw_one.affinity_cpus == (0, 8)
    assert compute_conservative_workers(profile=hw_one, respect_env_override=False) == 1

    # Case B: taskset -c 0-3,8-11 (4 physical cores x 2 HT = 8 logical CPUs)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3, 8, 9, 10, 11}, raising=False)
    hw_four = detect_hardware_profile(
        sysfs_cpu_root=sysfs_root, cgroup_root=cg_root, proc_cgroup_path=proc_cg, proc_meminfo_path=meminfo
    )
    assert hw_four.logical_cpus == 8
    assert hw_four.physical_cpus == 4
    assert compute_conservative_workers(profile=hw_four, respect_env_override=False) == 3

    # Case C: taskset -c 0-7 (8 distinct physical cores, 1 thread per core)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)), raising=False)
    hw_eight = detect_hardware_profile(
        sysfs_cpu_root=sysfs_root, cgroup_root=cg_root, proc_cgroup_path=proc_cg, proc_meminfo_path=meminfo
    )
    assert hw_eight.logical_cpus == 8
    assert hw_eight.physical_cpus == 8
    assert compute_conservative_workers(profile=hw_eight, respect_env_override=False) == 6


def test_detect_cgroup_v2_nested_cpu_and_memory_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sysfs_root = tmp_path / "sys_cpu"
    _create_mock_sysfs_topology(sysfs_root, [(i, i + 32) for i in range(32)])

    cg_root = tmp_path / "cgroup"
    parent_slice = cg_root / "kubepods" / "burstable"
    leaf_pod = parent_slice / "pod123"
    leaf_pod.mkdir(parents=True)

    # Parent enforces tighter CPU quota (4 CPUs) while leaf is "max"
    (parent_slice / "cpu.max").write_text("400000 100000\n", encoding="utf-8")
    (leaf_pod / "cpu.max").write_text("max 100000\n", encoding="utf-8")

    # Leaf enforces 8 GiB memory.max with 2 GiB current and 1 GiB inactive_file => 7 GiB effective avail
    (leaf_pod / "memory.max").write_text(f"{8 * _GIB}\n", encoding="utf-8")
    (leaf_pod / "memory.current").write_text(f"{2 * _GIB}\n", encoding="utf-8")
    (leaf_pod / "memory.stat").write_text(f"anon {1 * _GIB}\ninactive_file {1 * _GIB}\n", encoding="utf-8")

    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/kubepods/burstable/pod123\n", encoding="utf-8")
    meminfo = _write_mock_meminfo(tmp_path / "meminfo", total_gib=256.0, available_gib=200.0)

    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(64)), raising=False)

    hw = detect_hardware_profile(
        sysfs_cpu_root=sysfs_root, cgroup_root=cg_root, proc_cgroup_path=proc_cg, proc_meminfo_path=meminfo
    )
    assert hw.physical_cpus == 32
    assert hw.cgroup_cpu_quota == pytest.approx(4.0)
    assert hw.effective_physical_cpus == pytest.approx(4.0)
    assert hw.cgroup_memory_limit_bytes == 8 * _GIB
    assert hw.available_ram_bytes == 7 * _GIB

    plan_ungrouped = recommend_worker_plan(profile=hw, use_process_pool=True, respect_env_override=False)
    assert plan_ungrouped.cpu_ceiling == 3  # floor(4 * 0.75)
    assert plan_ungrouped.ram_ceiling == 3  # usable = 7 - 2.0 = 5.0 GiB; floor(5.0 / 1.5) = 3
    assert plan_ungrouped.max_workers == 3

    plan_city = recommend_worker_plan(
        profile=hw, use_process_pool=True, city_grouped=True, respect_env_override=False
    )
    assert plan_city.ram_ceiling == 5  # floor(5.0 / 1.0) = 5
    assert plan_city.max_workers == 3


def test_detect_cgroup_v1_cpu_and_memory_limits_and_sentinel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sysfs_root = tmp_path / "sys_cpu"
    _create_mock_sysfs_topology(sysfs_root, [(i,) for i in range(16)])

    cg_root = tmp_path / "cgroup"
    cpu_dir = cg_root / "cpu,cpuacct" / "slurm_job"
    mem_dir = cg_root / "memory" / "slurm_job"
    cpu_dir.mkdir(parents=True)
    mem_dir.mkdir(parents=True)

    (cpu_dir / "cpu.cfs_quota_us").write_text("600000\n", encoding="utf-8")
    (cpu_dir / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")

    # Root memory has kernel unlimited sentinel; job slice has 6 GiB limit and 1 GiB usage
    (cg_root / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n", encoding="utf-8")
    (mem_dir / "memory.limit_in_bytes").write_text(f"{6 * _GIB}\n", encoding="utf-8")
    (mem_dir / "memory.usage_in_bytes").write_text(f"{1 * _GIB}\n", encoding="utf-8")

    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("4:cpu,cpuacct:/slurm_job\n6:memory:/slurm_job\n", encoding="utf-8")
    meminfo = _write_mock_meminfo(tmp_path / "meminfo", total_gib=128.0, available_gib=100.0)

    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(16)), raising=False)

    hw = detect_hardware_profile(
        sysfs_cpu_root=sysfs_root, cgroup_root=cg_root, proc_cgroup_path=proc_cg, proc_meminfo_path=meminfo
    )
    assert hw.cgroup_cpu_quota == pytest.approx(6.0)
    assert hw.effective_physical_cpus == pytest.approx(6.0)
    assert hw.cgroup_memory_limit_bytes == 6 * _GIB
    assert hw.available_ram_bytes == 5 * _GIB

    plan = recommend_worker_plan(profile=hw, use_process_pool=True, respect_env_override=False)
    assert plan.cpu_ceiling == 4  # floor(6 * 0.75)
    assert plan.ram_ceiling == 2  # usable = 5 - 2.0 = 3.0 GiB; floor(3.0 / 1.5) = 2
    assert plan.max_workers == 2


# ---------------------------------------------------------------------------
# 2. Mocked Hardware Profiles & Low-RAM Clamping
# ---------------------------------------------------------------------------


def test_hardware_profiles_laptop_server_low_ram_and_fractional() -> None:
    # 1. Small 4-core / 8 GiB laptop (8 GiB avail and 6 GiB avail)
    laptop_8g = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=8.0, host_total_ram_gib=8.0)
    plan_laptop_8g = recommend_worker_plan(profile=laptop_8g, use_process_pool="auto", respect_env_override=False)
    assert plan_laptop_8g.cpu_ceiling == 3
    assert plan_laptop_8g.ram_ceiling == 4  # usable = 6.0 GiB -> floor(6.0 / 1.5) = 4
    assert plan_laptop_8g.max_workers == 3
    assert plan_laptop_8g.use_process_pool is True
    assert plan_laptop_8g.single_thread_blas is True

    laptop_6g = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=6.0, host_total_ram_gib=8.0)
    plan_laptop_6g = recommend_worker_plan(profile=laptop_6g, use_process_pool="auto", respect_env_override=False)
    assert plan_laptop_6g.cpu_ceiling == 3
    assert plan_laptop_6g.ram_ceiling == 2  # usable = 4.0 GiB -> floor(4.0 / 1.5) = 2
    assert plan_laptop_6g.max_workers == 2

    # 2. Large 64-core / 512 GiB server (128 logical CPUs) -> capped at empirical knee (32)
    server = _make_profile(logical_cpus=128, physical_cpus=64, available_ram_gib=480.0, host_total_ram_gib=512.0)
    plan_server = recommend_worker_plan(profile=server, use_process_pool="auto", respect_env_override=False)
    assert plan_server.cpu_ceiling == 48
    assert plan_server.ram_ceiling == 256
    assert plan_server.max_workers == DEFAULT_MAX_AUTO_WORKERS == 32
    assert plan_server.use_process_pool is True
    assert plan_server.city_grouped is True

    # 3. Low-RAM clamping: 32 cores with only 4 GiB available RAM -> clamped to 1 worker
    low_ram = _make_profile(logical_cpus=64, physical_cpus=32, available_ram_gib=4.0, host_total_ram_gib=8.0)
    plan_low_ram = recommend_worker_plan(profile=low_ram, use_process_pool="auto", respect_env_override=False)
    assert plan_low_ram.cpu_ceiling == 24
    assert plan_low_ram.ram_ceiling == 1  # usable = 2.0 GiB -> floor(2.0 / 1.5) = 1
    assert plan_low_ram.max_workers == 1
    assert plan_low_ram.use_process_pool is False  # auto avoids process pool overhead for 1 worker
    assert plan_low_ram.mp_start_method is None

    # 4. Extremely low RAM (1 GiB) and fractional cgroup CPU (0.5) never drop below 1
    tiny = _make_profile(logical_cpus=2, physical_cpus=1, available_ram_gib=1.0, cgroup_cpu_quota=0.5)
    plan_tiny = recommend_worker_plan(profile=tiny, use_process_pool="auto", respect_env_override=False)
    assert plan_tiny.max_workers == 1

    # 5. IO workload selects thread pool in auto mode and also caps at empirical knee (32)
    plan_io = recommend_worker_plan(profile=server, workload="io", use_process_pool="auto", respect_env_override=False)
    assert plan_io.use_process_pool is False
    assert plan_io.max_workers == DEFAULT_MAX_AUTO_WORKERS == 32
    assert plan_io.mp_start_method is None


# ---------------------------------------------------------------------------
# 3. Manual Override Precedence & Validation
# ---------------------------------------------------------------------------


def test_manual_override_always_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    laptop = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=6.0, host_total_ram_gib=8.0)

    # Manual int beats both hardware ceiling (2) and NUPLAN_MAX_WORKERS env var
    monkeypatch.setenv("NUPLAN_MAX_WORKERS", "5")
    assert compute_conservative_workers(12, profile=laptop) == 12
    assert compute_conservative_workers("12", profile=laptop) == 12

    # None respects NUPLAN_MAX_WORKERS env override
    assert compute_conservative_workers(None, profile=laptop) == 5

    # Explicit "auto" computes conservative ceiling directly (ignoring env pin)
    assert compute_conservative_workers("auto", profile=laptop) == 2

    # Unset or "auto" env falls back to conservative hardware ceiling
    monkeypatch.setenv("NUPLAN_MAX_WORKERS", "auto")
    assert compute_conservative_workers(None, profile=laptop) == 2
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)
    assert compute_conservative_workers(None, profile=laptop) == 2

    # Explicit use_process_pool=True wins even when max_workers=1
    plan_proc1 = recommend_worker_plan(max_workers=1, use_process_pool=True, profile=laptop)
    assert plan_proc1.max_workers == 1
    assert plan_proc1.use_process_pool is True
    assert plan_proc1.mp_start_method is not None

    # Explicit use_process_pool=False, mp_start_method, single_thread_blas, city_grouped always win
    plan_manual = recommend_worker_plan(
        max_workers=16,
        use_process_pool=True,
        mp_start_method="spawn",
        single_thread_blas=False,
        city_grouped=False,
        profile=laptop,
    )
    assert plan_manual.max_workers == 16
    assert plan_manual.use_process_pool is True
    assert plan_manual.mp_start_method == "spawn"
    assert plan_manual.single_thread_blas is False
    assert plan_manual.worker_env == {}
    assert plan_manual.city_grouped is False


def test_select_mp_start_method_respects_cuda_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    assert select_mp_start_method("spawn") == "spawn"
    if sys.platform.startswith("linux"):
        monkeypatch.setattr("nuplan._fast.hardware._is_cuda_initialized", lambda: False)
        assert select_mp_start_method("auto") == "fork"
        monkeypatch.setattr("nuplan._fast.hardware._is_cuda_initialized", lambda: True)
        assert select_mp_start_method("auto") == "spawn"
        # Manual override still wins if explicitly requested
        assert select_mp_start_method("fork") == "fork"


def test_invalid_arguments_raise_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in (0, -3, True, False, "bogus", "0", "-1", 2.5):
        with pytest.raises(ValueError):
            compute_conservative_workers(bad)  # type: ignore[arg-type]

    monkeypatch.setenv("NUPLAN_MAX_WORKERS", "0")
    with pytest.raises(ValueError):
        compute_conservative_workers(None)

    monkeypatch.setenv("NUPLAN_MAX_WORKERS", "not_a_number")
    with pytest.raises(ValueError):
        compute_conservative_workers(None)
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)

    with pytest.raises(ValueError):
        recommend_worker_plan(use_process_pool="invalid_backend")
    with pytest.raises(ValueError):
        recommend_worker_plan(workload="gpu")
    with pytest.raises(ValueError):
        select_mp_start_method("nonexistent_method")


def test_apply_single_thread_blas_env_respects_manual_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in BLAS_SINGLE_THREAD_ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")

    applied = apply_single_thread_blas_env(force=False)
    assert applied["OMP_NUM_THREADS"] == "4"
    assert os.environ["OMP_NUM_THREADS"] == "4"
    for k in BLAS_SINGLE_THREAD_ENV:
        if k != "OMP_NUM_THREADS":
            assert applied[k] == "1"
            assert os.environ[k] == "1"

    forced = apply_single_thread_blas_env(force=True)
    assert all(forced[k] == "1" for k in BLAS_SINGLE_THREAD_ENV)


# ---------------------------------------------------------------------------
# 4. City-Grouped Scheduling Helpers
# ---------------------------------------------------------------------------


def test_allocate_city_workers_and_city_grouped_chunks() -> None:
    counts = {
        "us-nv-las-vegas-strip": 500,
        "us-ma-boston": 300,
        "us-pa-pittsburgh-hazelwood": 200,
        "sg-one-north": 118,
    }
    alloc = allocate_city_workers(counts, max_workers=48)
    assert sum(alloc.values()) == 48
    assert all(1 <= alloc[c] <= counts[c] for c in counts)
    assert alloc["us-nv-las-vegas-strip"] > alloc["us-ma-boston"] > alloc["us-pa-pittsburgh-hazelwood"] > alloc["sg-one-north"]

    # Deterministic repeat
    assert allocate_city_workers(counts, max_workers=48) == alloc

    # Budget smaller than number of cities
    small_alloc = allocate_city_workers(counts, max_workers=2)
    assert sum(small_alloc.values()) == 2

    # Interleaved items across 4 cities -> every chunk contains a single city and reconstructs exact order
    cities = ["las_vegas", "boston", "pittsburgh", "singapore"]
    items = [SimpleNamespace(_map_name=cities[i % 4], idx=i) for i in range(40)]
    chunks = city_grouped_chunks(items, max_workers=8)
    assert len(chunks) == 8
    reconstructed: Dict[int, Any] = {}
    for ch in chunks:
        chunk_cities = {extract_city_key(item) for _, item in ch}
        assert len(chunk_cities) == 1
        for orig_idx, item in ch:
            reconstructed[orig_idx] = item
    assert [reconstructed[i].idx for i in range(40)] == list(range(40))

    # Budget < number of cities: still 1 homogeneous chunk per city, zero mixed chunks
    chunks_2 = city_grouped_chunks(items, max_workers=2)
    assert len(chunks_2) >= 4
    for ch in chunks_2:
        assert len({extract_city_key(item) for _, item in ch}) == 1

    # Lazy map_api is never touched by extract_city_key
    scen = _DummyScenario(scenario_name="s0", log_name="l0", _map_name="us-ma-boston")
    assert extract_city_key(scen) == "us-ma-boston"
    assert extract_city_key(SimpleNamespace(scenario=scen)) == "us-ma-boston"
    assert list(group_by_city([scen]).keys()) == ["us-ma-boston"]


# ---------------------------------------------------------------------------
# 5. Executor, Ray, Hydra, and DB Loader Integration Tests
# ---------------------------------------------------------------------------


def test_single_machine_parallel_executor_auto_manual_and_blas_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    laptop = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=8.0, host_total_ram_gib=8.0)
    monkeypatch.setattr("nuplan._fast.hardware.detect_hardware_profile", lambda: laptop)
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)

    # Default (use_process_pool=False, max_workers=None) -> conservative ceiling with ThreadPoolExecutor
    w_default = SingleMachineParallelExecutor()
    try:
        assert w_default.number_of_threads == 3
        assert w_default.use_process_pool is False
        assert isinstance(w_default._executor, concurrent.futures.ThreadPoolExecutor)
    finally:
        w_default.shutdown()

    # Manual override always wins (even above mocked 4-core laptop ceiling)
    w_manual = SingleMachineParallelExecutor(use_process_pool=False, max_workers=5)
    try:
        assert w_manual.number_of_threads == 5
        assert w_manual.use_process_pool is False
    finally:
        w_manual.shutdown()

    # Auto backend + auto workers -> ProcessPoolExecutor with BLAS single-thread guard in worker children
    for k in BLAS_SINGLE_THREAD_ENV:
        monkeypatch.delenv(k, raising=False)

    w_auto = SingleMachineParallelExecutor(use_process_pool="auto", max_workers="auto", mp_start_method="spawn")
    try:
        assert w_auto.number_of_threads == 3
        assert w_auto.use_process_pool is True
        assert w_auto.city_grouped is True
        assert isinstance(w_auto._executor, concurrent.futures.ProcessPoolExecutor)
        child_envs = w_auto.map(Task(fn=_worker_read_blas_env), [0, 1, 2])
        for env_dict in child_envs:
            for k in BLAS_SINGLE_THREAD_ENV:
                assert env_dict[k] == "1"
        # Parent env was NOT polluted
        for k in BLAS_SINGLE_THREAD_ENV:
            assert k not in os.environ
    finally:
        w_auto.shutdown()


def test_ray_worker_conservative_default_manual_override_and_blas_env(monkeypatch: pytest.MonkeyPatch) -> None:
    server = _make_profile(logical_cpus=128, physical_cpus=64, available_ram_gib=480.0, host_total_ram_gib=512.0)
    monkeypatch.setattr("nuplan._fast.hardware.detect_hardware_profile", lambda: server)
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)
    for k in BLAS_SINGLE_THREAD_ENV:
        monkeypatch.delenv(k, raising=False)

    init_calls: List[Tuple[Dict[str, Any], Dict[str, str | None]]] = []

    fake_ray = types.ModuleType("ray")
    fake_ray.ObjectRef = object  # type: ignore[attr-defined]
    fake_ray.is_initialized = lambda: False  # type: ignore[attr-defined]
    fake_ray.shutdown = lambda: None  # type: ignore[attr-defined]

    def _fake_ray_init(**kwargs: Any) -> None:
        env_snap = {k: os.environ.get(k) for k in BLAS_SINGLE_THREAD_ENV}
        init_calls.append((kwargs, env_snap))

    fake_ray.init = _fake_ray_init  # type: ignore[attr-defined]

    fake_ray_exc = types.ModuleType("ray.exceptions")
    fake_ray_exc.RayTaskError = RuntimeError  # type: ignore[attr-defined]
    fake_ray_rf = types.ModuleType("ray.remote_function")
    fake_ray_rf.RemoteFunction = object  # type: ignore[attr-defined]

    fake_torch = types.ModuleType("torch")
    fake_torch_cuda = types.ModuleType("torch.cuda")
    fake_torch_cuda.is_available = lambda: False  # type: ignore[attr-defined]
    fake_torch_cuda.device_count = lambda: 0  # type: ignore[attr-defined]
    fake_torch.cuda = fake_torch_cuda  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "ray", fake_ray)
    monkeypatch.setitem(sys.modules, "ray.exceptions", fake_ray_exc)
    monkeypatch.setitem(sys.modules, "ray.remote_function", fake_ray_rf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.cuda", fake_torch_cuda)
    sys.modules.pop("nuplan.planning.utils.multithreading.worker_ray", None)
    sys.modules.pop("nuplan.planning.utils.multithreading.ray_execution", None)

    worker_ray = importlib.import_module("nuplan.planning.utils.multithreading.worker_ray")
    try:
        # 1. Default None -> empirical conservative ceiling (32 on 64-core server) + BLAS guard during ray.init
        w_auto = worker_ray.RayDistributed(threads_per_node=None)
        assert w_auto.number_of_threads == 32
        assert init_calls[-1][0]["num_cpus"] == 32
        assert all(init_calls[-1][1][k] == "1" for k in BLAS_SINGLE_THREAD_ENV)
        # Parent env cleanly restored
        assert all(k not in os.environ for k in BLAS_SINGLE_THREAD_ENV)

        # 2. Explicit "auto" -> empirical conservative ceiling (32)
        w_auto_str = worker_ray.RayDistributed(threads_per_node="auto")
        assert w_auto_str.number_of_threads == 32
        assert init_calls[-1][0]["num_cpus"] == 32

        # 3. Manual override threads_per_node=96 + manual OMP_NUM_THREADS=3 ALWAYS win (bypassing cap=32)
        monkeypatch.setenv("OMP_NUM_THREADS", "3")
        w_manual = worker_ray.RayDistributed(threads_per_node=96)
        assert w_manual.number_of_threads == 96
        assert init_calls[-1][0]["num_cpus"] == 96
        assert init_calls[-1][1]["OMP_NUM_THREADS"] == "3"
        assert init_calls[-1][1]["OPENBLAS_NUM_THREADS"] == "1"
        assert os.environ["OMP_NUM_THREADS"] == "3"
        assert "OPENBLAS_NUM_THREADS" not in os.environ
    finally:
        sys.modules.pop("nuplan.planning.utils.multithreading.worker_ray", None)
        sys.modules.pop("nuplan.planning.utils.multithreading.ray_execution", None)
        import nuplan.planning.utils.multithreading as _mt_pkg

        for _attr in ("worker_ray", "ray_execution"):
            if hasattr(_mt_pkg, _attr):
                delattr(_mt_pkg, _attr)


def test_hydra_worker_configs_and_builders(monkeypatch: pytest.MonkeyPatch) -> None:
    laptop = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=8.0, host_total_ram_gib=8.0)
    monkeypatch.setattr("nuplan._fast.hardware.detect_hardware_profile", lambda: laptop)
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)

    with hydra.initialize_config_module(version_base=None, config_module="nuplan.planning.script.config.common"):
        # Default single_machine_thread_pool -> adaptive ProcessPool under NUPLAN_FAST=1, ThreadPool under NUPLAN_FAST=0
        cfg_default = hydra.compose(
            config_name="default_common",
            overrides=["worker=single_machine_thread_pool", "worker.mp_start_method=spawn"],
        )
        monkeypatch.setenv("NUPLAN_FAST", "1")
        w_def_fast = build_worker(cfg_default)
        try:
            assert isinstance(w_def_fast, SingleMachineParallelExecutor)
            assert w_def_fast.number_of_threads == 3
            assert w_def_fast.use_process_pool is True
            assert w_def_fast.city_grouped is True
        finally:
            w_def_fast.shutdown()

        monkeypatch.setenv("NUPLAN_FAST", "0")
        w_def_upstream = build_worker(cfg_default)
        try:
            assert isinstance(w_def_upstream, SingleMachineParallelExecutor)
            assert w_def_upstream.number_of_threads == 3
            assert w_def_upstream.use_process_pool is False
            assert w_def_upstream.city_grouped is False
        finally:
            w_def_upstream.shutdown()

        monkeypatch.setenv("NUPLAN_FAST", "1")
        # Explicit worker.use_process_pool=false always wins even under NUPLAN_FAST=1
        cfg_thread = hydra.compose(
            config_name="default_common",
            overrides=["worker=single_machine_thread_pool", "worker.use_process_pool=false"],
        )
        w_thread = build_worker(cfg_thread)
        try:
            assert isinstance(w_thread, SingleMachineParallelExecutor)
            assert w_thread.number_of_threads == 3
            assert w_thread.use_process_pool is False
        finally:
            w_thread.shutdown()

        # Full auto via Hydra CLI overrides
        cfg_auto = hydra.compose(
            config_name="default_common",
            overrides=[
                "worker=single_machine_thread_pool",
                "worker.use_process_pool=auto",
                "worker.max_workers=auto",
                "worker.mp_start_method=spawn",
            ],
        )
        w_auto = build_worker(cfg_auto)
        try:
            assert isinstance(w_auto, SingleMachineParallelExecutor)
            assert w_auto.number_of_threads == 3
            assert w_auto.use_process_pool is True
            assert w_auto.worker_plan.mp_start_method == "spawn"
        finally:
            w_auto.shutdown()

        # Manual override via Hydra CLI always wins
        cfg_manual = hydra.compose(
            config_name="default_common",
            overrides=[
                "worker=single_machine_thread_pool",
                "worker.use_process_pool=true",
                "worker.max_workers=2",
                "worker.city_grouped=false",
                "worker.mp_start_method=spawn",
            ],
        )
        w_man = build_worker(cfg_manual)
        try:
            assert w_man.number_of_threads == 2
            assert w_man.use_process_pool is True
            assert w_man.city_grouped is False
        finally:
            w_man.shutdown()

        # Ray YAML composes cleanly with null, auto, and integer overrides
        cfg_ray_auto = hydra.compose(
            config_name="default_common",
            overrides=["worker=ray_distributed", "worker.threads_per_node=auto"],
        )
        assert cfg_ray_auto.worker.threads_per_node == "auto"

        cfg_ray_manual = hydra.compose(
            config_name="default_common",
            overrides=["worker=ray_distributed", "worker.threads_per_node=16"],
        )
        assert cfg_ray_manual.worker.threads_per_node == 16

    # build_callbacks_worker supports both explicit int and "auto"
    cb_cfg_auto = DictConfig(
        {
            "worker": {"_target_": "nuplan.planning.utils.multithreading.worker_sequential.Sequential"},
            "number_of_cpus_allocated_per_simulation": 1,
            "max_callback_workers": "auto",
            "disable_callback_parallelization": False,
        }
    )
    with mock.patch.object(WorkerResources, "current_node_cpu_count", return_value=8):
        cb_worker = build_callbacks_worker(cb_cfg_auto)
        assert isinstance(cb_worker, SingleMachineParallelExecutor)
        try:
            assert cb_worker.number_of_threads == 3
        finally:
            cb_worker.shutdown()


def test_chunk_list_and_load_log_db_mapping_respect_hardware_and_manual(monkeypatch: pytest.MonkeyPatch) -> None:
    laptop = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=8.0, host_total_ram_gib=8.0)
    monkeypatch.setattr("nuplan._fast.hardware.detect_hardware_profile", lambda: laptop)
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)

    assert len(chunk_list(list(range(12)), None)) == 3
    assert len(chunk_list(list(range(12)), "auto")) == 3
    assert len(chunk_list(list(range(12)), 5)) == 5

    # Verify load_log_db_mapping uses conservative IO ceiling when max_workers is None/auto and respects manual int
    seen_max_workers: List[int] = []
    orig_tpe = concurrent.futures.ThreadPoolExecutor

    class _SpyTPE(orig_tpe):
        def __init__(self, max_workers: int | None = None, *args: Any, **kwargs: Any) -> None:
            if max_workers is not None:
                seen_max_workers.append(max_workers)
            super().__init__(max_workers=max_workers, *args, **kwargs)

    fake_dbs = [f"/fake/log_{i}.db" for i in range(20)]
    with (
        mock.patch("nuplan.database.nuplan_db_orm.nuplandb_wrapper.discover_log_dbs", return_value=fake_dbs),
        mock.patch("nuplan.database.nuplan_db_orm.nuplandb_wrapper.ThreadPoolExecutor", _SpyTPE),
        mock.patch(
            "nuplan.database.nuplan_db_orm.nuplandb_wrapper.NuPlanDB",
            side_effect=lambda _dr, path, _mdb, _v: SimpleNamespace(log_name=Path(path).stem),
        ),
    ):
        load_log_db_mapping("/fake", None, mock.MagicMock(), max_workers=None, verbose=False)
        load_log_db_mapping("/fake", None, mock.MagicMock(), max_workers="auto", verbose=False)
        load_log_db_mapping("/fake", None, mock.MagicMock(), max_workers=7, verbose=False)

    assert seen_max_workers == [3, 3, 7]


# ---------------------------------------------------------------------------
# 6. 0.0 Numerical Invariance across algo_exact and math_exact
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["algo_exact", "math_exact"])
def test_zero_diff_numerical_parity_across_backends_and_city_grouping(mode: str) -> None:
    """Sequential, ThreadPool, ProcessPool, and city-grouped execute_runners produce 0.0 diff."""
    cities = ["us-nv-las-vegas-strip", "us-ma-boston", "us-pa-pittsburgh-hazelwood", "sg-one-north"]
    items = [(mode, i, 5.0 + 0.3 * i, 0.04 * ((-1) ** i)) for i in range(16)]

    seq = Sequential()
    ref_vals = seq.map(Task(fn=_worker_propagate_kinematic_sample), items)

    tpool = SingleMachineParallelExecutor(use_process_pool=False, max_workers=2)
    ppool = SingleMachineParallelExecutor(
        use_process_pool=True, max_workers=2, mp_start_method="spawn", city_grouped=True
    )
    try:
        thread_vals = tpool.map(Task(fn=_worker_propagate_kinematic_sample), items)
        proc_vals = ppool.map(Task(fn=_worker_propagate_kinematic_sample), items)

        for r, t, p in zip(ref_vals, thread_vals, proc_vals):
            np.testing.assert_array_equal(np.asarray(t, dtype=np.float64), np.asarray(r, dtype=np.float64))
            np.testing.assert_array_equal(np.asarray(p, dtype=np.float64), np.asarray(r, dtype=np.float64))

        # Multi-city execute_runners: city-grouped process pool vs sequential => 0.0 diff & exact order
        runners = [_DummyCityRunner(i, cities[i % 4], mode) for i in range(12)]
        seq_reports = execute_runners(runners, seq, num_gpus=0, num_cpus=1, exit_on_failure=True)
        cg_reports = execute_runners(runners, ppool, num_gpus=0, num_cpus=1, exit_on_failure=True)

        assert [r.scenario_name for r in cg_reports] == [r.scenario_name for r in seq_reports]
        assert [r.log_name for r in cg_reports] == [r.log_name for r in seq_reports]
        assert all(r.succeeded for r in cg_reports)
    finally:
        tpool.shutdown()
        ppool.shutdown()


def test_execute_runners_city_grouped_batches_homogeneous_and_respects_disable() -> None:
    """Verify execute_runners submits single-city batches when city_grouped=True and skips when False."""
    cities = ["us-nv-las-vegas-strip", "us-ma-boston", "us-pa-pittsburgh-hazelwood", "sg-one-north"]
    runners = [_DummyCityRunner(i, cities[i % 4], "algo_exact") for i in range(8)]

    seen_batches: List[List[str]] = []

    ppool_on = SingleMachineParallelExecutor(
        use_process_pool=True, max_workers=4, mp_start_method="spawn", city_grouped=True
    )
    ppool_off = SingleMachineParallelExecutor(
        use_process_pool=True, max_workers=4, mp_start_method="spawn", city_grouped=False
    )
    try:
        orig_map_on = ppool_on.map

        def _spy_map_on(task: Task, *item_lists: Any, **kwargs: Any) -> List[Any]:
            for batch in item_lists[0]:
                if isinstance(batch, list):
                    seen_batches.append([extract_city_key(r) or "" for r in batch])
            return orig_map_on(task, *item_lists, **kwargs)

        with mock.patch.object(ppool_on, "map", side_effect=_spy_map_on):
            reports_on = execute_runners(runners, ppool_on, num_gpus=0, num_cpus=1, exit_on_failure=True)

        assert len(seen_batches) == 4
        assert all(len(set(batch_cities)) == 1 for batch_cities in seen_batches)
        assert [r.log_name for r in reports_on] == [f"log_{cities[i % 4]}" for i in range(8)]

        # When city_grouped=False (manual override), execute_runners runs unbatched per-runner tasks
        seen_off_types: List[type] = []
        orig_map_off = ppool_off.map

        def _spy_map_off(task: Task, *item_lists: Any, **kwargs: Any) -> List[Any]:
            seen_off_types.extend(type(x) for x in item_lists[0])
            return orig_map_off(task, *item_lists, **kwargs)

        with mock.patch.object(ppool_off, "map", side_effect=_spy_map_off):
            reports_off = execute_runners(runners, ppool_off, num_gpus=0, num_cpus=1, exit_on_failure=True)

        assert all(t is _DummyCityRunner for t in seen_off_types)
        assert [r.scenario_name for r in reports_off] == [r.scenario_name for r in reports_on]
    finally:
        ppool_on.shutdown()
        ppool_off.shutdown()


def test_detect_topology_fallbacks_when_sysfs_missing_or_uses_core_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_sysfs = tmp_path / "does_not_exist"
    missing_meminfo = tmp_path / "no_meminfo"
    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    proc_cg = tmp_path / "no_proc_cgroup"

    fake_vm = SimpleNamespace(total=32 * _GIB, available=24 * _GIB)
    monkeypatch.setattr("psutil.virtual_memory", lambda: fake_vm)
    monkeypatch.setattr("psutil.cpu_count", lambda logical=True: 16 if logical else 8)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(16)), raising=False)

    hw_fallback = detect_hardware_profile(
        sysfs_cpu_root=missing_sysfs,
        cgroup_root=cg_root,
        proc_cgroup_path=proc_cg,
        proc_meminfo_path=missing_meminfo,
    )
    assert hw_fallback.logical_cpus == 16
    assert hw_fallback.physical_cpus == 8
    assert hw_fallback.host_total_ram_bytes == 32 * _GIB
    assert hw_fallback.available_ram_bytes == 24 * _GIB
    assert compute_conservative_workers(profile=hw_fallback, respect_env_override=False) == 6

    # Fallback to (physical_package_id, core_id) when thread_siblings_list & core_cpus_list are absent
    sysfs_pkg = tmp_path / "sys_pkg"
    for cpu_id, (pkg, core) in enumerate([(0, 0), (0, 1), (0, 0), (0, 1)]):
        topo = sysfs_pkg / f"cpu{cpu_id}" / "topology"
        topo.mkdir(parents=True)
        (topo / "physical_package_id").write_text(f"{pkg}\n", encoding="utf-8")
        (topo / "core_id").write_text(f"{core}\n", encoding="utf-8")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3}, raising=False)
    hw_pkg = detect_hardware_profile(
        sysfs_cpu_root=sysfs_pkg,
        cgroup_root=cg_root,
        proc_cgroup_path=proc_cg,
        proc_meminfo_path=missing_meminfo,
    )
    assert hw_pkg.logical_cpus == 4
    assert hw_pkg.physical_cpus == 2
    assert compute_conservative_workers(profile=hw_pkg, respect_env_override=False) == 1


# ---------------------------------------------------------------------------
# 7. Empirical Calibration, Runner Release, Skewed Cities, Stdlib Probe,
#    DataLoader Auto, ModelLoader Device Override, and Dual-Mode Guards
# ---------------------------------------------------------------------------


def test_run_simulation_batch_releases_completed_runners_immediately() -> None:
    """_run_simulation_batch must drop each runner reference right after completion."""
    seen_prev_dead: List[bool] = []
    weak_refs: List[weakref.ReferenceType[Any]] = []

    class _TrackedRunner(AbstractRunner):
        def __init__(self, idx: int) -> None:
            self._idx = idx
            self._payload = bytearray(1024 * 64)
            self._scenario = _DummyScenario(scenario_name=f"s_{idx}", log_name="log_lv", _map_name="lv")
            self._planner = _DummyPlanner()

        @property
        def scenario(self) -> Any:
            return self._scenario

        @property
        def planner(self) -> Any:
            return self._planner

        def run(self) -> RunnerReport:
            if self._idx > 0:
                gc.collect()
                seen_prev_dead.append(weak_refs[self._idx - 1]() is None)
            return RunnerReport(
                succeeded=True,
                error_message=None,
                start_time=0.0,
                end_time=0.1,
                planner_report=None,
                scenario_name=self._scenario.scenario_name,
                planner_name=self._planner.name(),
                log_name=self._scenario.log_name,
            )

    batch: List[AbstractRunner] = [_TrackedRunner(i) for i in range(4)]
    weak_refs.extend(weakref.ref(r) for r in batch)

    reports = _run_simulation_batch(batch, exit_on_failure=True)
    gc.collect()

    assert [r.scenario_name for r in reports] == ["s_0", "s_1", "s_2", "s_3"]
    assert seen_prev_dead == [True, True, True], f"Previous runners were retained alive during batch: {seen_prev_dead}"
    assert all(ref() is None for ref in weak_refs)
    assert all(slot is None for slot in batch)


@pytest.mark.parametrize("workers", [4, 8, 16, 32])
def test_skewed_city_grouped_chunks_balanced_without_straggler(workers: int) -> None:
    """On Test14-hard skewed split [186, 44, 29, 13], no single chunk exceeds balanced bound."""
    city_counts = {
        "us-nv-las-vegas-strip": 186,
        "us-pa-pittsburgh-hazelwood": 44,
        "sg-one-north": 29,
        "us-ma-boston": 13,
    }
    items: List[Any] = []
    idx = 0
    for city, cnt in city_counts.items():
        for _ in range(cnt):
            items.append(SimpleNamespace(_map_name=city, idx=idx))
            idx += 1

    chunks = city_grouped_chunks(items, max_workers=workers)
    total = len(items)
    ideal_per_worker = math.ceil(total / workers)
    expected_bound = min(DEFAULT_MAX_CITY_CHUNK_SIZE, ideal_per_worker)

    # Every chunk is homogeneous single-city and bounded
    reconstructed: Dict[int, Any] = {}
    chunk_sizes: List[int] = []
    for ch in chunks:
        assert 1 <= len(ch) <= expected_bound, f"Chunk len {len(ch)} exceeds bound {expected_bound} at w={workers}"
        assert len({extract_city_key(item) for _, item in ch}) == 1
        chunk_sizes.append(len(ch))
        for orig_idx, item in ch:
            reconstructed[orig_idx] = item

    assert [reconstructed[i].idx for i in range(total)] == list(range(total))

    # Simulate greedy ProcessPoolExecutor pull scheduling -> makespan within 10% of ideal N/W
    loads = [0] * workers
    for size in chunk_sizes:
        loads[loads.index(min(loads))] += size
    assert max(loads) <= math.ceil((total / workers) * 1.10), (
        f"Skewed makespan {max(loads)} vs ideal {total / workers:.1f} at w={workers} (loads={loads})"
    )

    # Custom max_chunk_size override works and invalid values raise ValueError
    custom_chunks = city_grouped_chunks(items, max_workers=4, max_chunk_size=8)
    assert all(len(ch) <= 8 for ch in custom_chunks)
    with pytest.raises(ValueError):
        city_grouped_chunks(items, max_workers=4, max_chunk_size=0)
    with pytest.raises(ValueError):
        city_grouped_chunks(items, max_workers=4, max_chunk_size=True)  # type: ignore[arg-type]


def test_six_tier_machine_matrix_and_max_auto_workers_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify calibrated 6-tier hardware matrix and manual bypass of DEFAULT_MAX_AUTO_WORKERS=32."""
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)
    matrix = [
        # (name, logical, physical, avail_gib, total_gib, expected_proc, expected_city, expected_io, expected_dl)
        ("laptop_8c_16g", 16, 8, 12.0, 16.0, 6, 6, 6, 4),
        ("desktop_16c_32g", 32, 16, 26.0, 32.0, 12, 12, 12, 8),
        ("ws_16c_64g", 32, 16, 56.0, 64.0, 12, 12, 12, 8),
        ("server_36c_256g", 72, 36, 220.0, 256.0, 27, 27, 27, 8),
        ("server_72c_512g", 144, 72, 450.0, 512.0, 32, 32, 32, 8),
        ("server_128c_1t", 256, 128, 900.0, 1024.0, 32, 32, 32, 8),
    ]
    for name, logical, physical, avail_gib, total_gib, exp_proc, exp_city, exp_io, exp_dl in matrix:
        prof = _make_profile(
            logical_cpus=logical,
            physical_cpus=physical,
            available_ram_gib=avail_gib,
            host_total_ram_gib=total_gib,
        )
        p_proc = recommend_worker_plan(profile=prof, use_process_pool=True, respect_env_override=False)
        p_city = recommend_worker_plan(
            profile=prof, use_process_pool=True, city_grouped=True, respect_env_override=False
        )
        p_io = recommend_worker_plan(profile=prof, workload="io", use_process_pool="auto", respect_env_override=False)
        dl_w = recommend_dataloader_workers("auto", profile=prof)
        assert p_proc.max_workers == exp_proc, f"{name} proc: {p_proc.max_workers} != {exp_proc}"
        assert p_city.max_workers == exp_city, f"{name} city: {p_city.max_workers} != {exp_city}"
        assert p_io.max_workers == exp_io, f"{name} io: {p_io.max_workers} != {exp_io}"
        assert dl_w == exp_dl, f"{name} dl: {dl_w} != {exp_dl}"

    # Manual int, numeric string, NUPLAN_MAX_WORKERS, and max_auto_workers=None all bypass cap=32
    server_128c = _make_profile(logical_cpus=256, physical_cpus=128, available_ram_gib=900.0, host_total_ram_gib=1024.0)
    assert compute_conservative_workers(None, profile=server_128c, respect_env_override=False) == 32
    assert compute_conservative_workers(64, profile=server_128c) == 64
    assert compute_conservative_workers("48", profile=server_128c) == 48
    assert compute_conservative_workers(None, max_auto_workers=None, profile=server_128c, respect_env_override=False) == 96

    monkeypatch.setenv("NUPLAN_MAX_WORKERS", "52")
    assert compute_conservative_workers(None, profile=server_128c) == 52
    assert compute_conservative_workers("auto", profile=server_128c) == 32

    with pytest.raises(ValueError):
        recommend_worker_plan(max_auto_workers=0, profile=server_128c)
    with pytest.raises(ValueError):
        recommend_worker_plan(max_auto_workers=True, profile=server_128c)  # type: ignore[arg-type]


def test_stdlib_hardware_probing_without_psutil_or_heavy_imports(tmp_path: Path) -> None:
    """Importing nuplan._fast.hardware and probing on Linux needs zero psutil/torch/jax/carla."""
    sysfs_root = tmp_path / "sys_cpu"
    _create_mock_sysfs_topology(sysfs_root, [(i, i + 8) for i in range(8)])
    cg_root = tmp_path / "cgroup"
    cg_root.mkdir()
    proc_cg = tmp_path / "proc_cgroup"
    proc_cg.write_text("0::/\n", encoding="utf-8")
    meminfo = _write_mock_meminfo(tmp_path / "meminfo", total_gib=16.0, available_gib=12.0)

    code = f"""
import json, os, sys
for blocked in ("psutil", "torch", "jax", "carla"):
    sys.modules[blocked] = None

import importlib.util
from pathlib import Path

hw_path = Path({str(Path(nuplan_fast.__file__).resolve().parent / "hardware.py")!r})
spec = importlib.util.spec_from_file_location("nuplan_hw_isolated", hw_path)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

os.sched_getaffinity = lambda _pid: set(range(16))
hw = mod.detect_hardware_profile(
    sysfs_cpu_root={str(sysfs_root)!r},
    cgroup_root={str(cg_root)!r},
    proc_cgroup_path={str(proc_cg)!r},
    proc_meminfo_path={str(meminfo)!r},
)
plan = mod.recommend_worker_plan(profile=hw, use_process_pool="auto", respect_env_override=False)

# Also verify POSIX sysconf fallback when both /proc/meminfo and psutil are absent
hw_sysconf = mod.detect_hardware_profile(
    sysfs_cpu_root={str(sysfs_root)!r},
    cgroup_root={str(cg_root)!r},
    proc_cgroup_path={str(proc_cg)!r},
    proc_meminfo_path={str(tmp_path / "missing_meminfo")!r},
)
print(json.dumps({{
    "logical": hw.logical_cpus,
    "physical": hw.physical_cpus,
    "avail_gib": round(hw.available_ram_gib, 3),
    "workers": plan.max_workers,
    "sysconf_total_pos": hw_sysconf.host_total_ram_bytes > 0,
    "psutil_loaded": sys.modules.get("psutil") is not None,
    "torch_loaded": sys.modules.get("torch") is not None,
    "jax_loaded": sys.modules.get("jax") is not None,
    "carla_loaded": sys.modules.get("carla") is not None,
}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res == {
        "logical": 16,
        "physical": 8,
        "avail_gib": 12.0,
        "workers": 6,
        "sysconf_total_pos": hasattr(os, "sysconf"),
        "psutil_loaded": False,
        "torch_loaded": False,
        "jax_loaded": False,
        "carla_loaded": False,
    }


def test_worker_parallel_chunksize_auto_manual_prechunked_and_fast_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SingleMachineParallelExecutor chunksize resolution across auto, prechunked, manual, and NUPLAN_FAST=0."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    w_auto = SingleMachineParallelExecutor(use_process_pool=True, max_workers=4, mp_start_method="spawn")
    w_manual = SingleMachineParallelExecutor(use_process_pool=True, max_workers=4, mp_start_method="spawn", chunksize=3)
    w_thread = SingleMachineParallelExecutor(use_process_pool=False, max_workers=4)
    try:
        plain_task = Task(fn=_worker_read_blas_env)
        batch_task = Task(fn=_run_simulation_batch)

        assert w_auto._resolve_chunksize(plain_task, 10) == 1
        assert w_auto._resolve_chunksize(plain_task, 64) == 4
        assert w_auto._resolve_chunksize(plain_task, 1000) == DEFAULT_MAX_PROCESS_CHUNKSIZE
        assert w_auto._resolve_chunksize(batch_task, 1000) == 1
        assert w_manual._resolve_chunksize(plain_task, 10) == 3
        assert w_manual._resolve_chunksize(batch_task, 10) == 3
        assert w_thread._resolve_chunksize(plain_task, 1000) == 1

        monkeypatch.setenv("NUPLAN_FAST", "0")
        assert w_auto._resolve_chunksize(plain_task, 1000) == 1
        assert w_manual._resolve_chunksize(plain_task, 10) == 3
    finally:
        w_auto.shutdown()
        w_manual.shutdown()
        w_thread.shutdown()

    for bad in (0, -1, True, False, "bad"):
        with pytest.raises(ValueError):
            SingleMachineParallelExecutor(use_process_pool=False, max_workers=1, chunksize=bad)  # type: ignore[arg-type]


def test_build_worker_ray_missing_fallback_respects_nuplan_fast_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under NUPLAN_FAST=1 without ray installed, local RayDistributed falls back to SingleMachineParallelExecutor."""
    laptop = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=8.0, host_total_ram_gib=8.0)
    monkeypatch.setattr("nuplan._fast.hardware.detect_hardware_profile", lambda: laptop)
    monkeypatch.delenv("NUPLAN_MAX_WORKERS", raising=False)
    monkeypatch.setitem(sys.modules, "ray", None)

    cfg_local_ray = OmegaConf.create(
        {
            "output_dir": "/tmp/unused",
            "worker": {
                "_target_": "nuplan.planning.utils.multithreading.worker_ray.RayDistributed",
                "master_node_ip": None,
                "threads_per_node": None,
                "debug_mode": False,
                "use_distributed": False,
                "single_thread_blas": None,
            },
        }
    )

    monkeypatch.setenv("NUPLAN_FAST", "1")
    w = build_worker(cfg_local_ray)
    try:
        assert isinstance(w, SingleMachineParallelExecutor)
        assert w.use_process_pool is True
        assert w.number_of_threads == 3
    finally:
        w.shutdown()

    cfg_debug_ray = OmegaConf.merge(cfg_local_ray, {"worker": {"debug_mode": True}})
    w_seq = build_worker(cfg_debug_ray)
    assert isinstance(w_seq, Sequential)

    monkeypatch.setenv("NUPLAN_FAST", "0")
    with pytest.raises(Exception):
        build_worker(cfg_local_ray)


def test_dataloader_auto_num_workers_pin_memory_and_manual_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """recommend_dataloader_workers, default_data_loader.yaml, and DataModule resolve auto + manual overrides."""
    prof_4c = _make_profile(logical_cpus=8, physical_cpus=4, available_ram_gib=8.0, host_total_ram_gib=8.0)
    prof_8c = _make_profile(logical_cpus=16, physical_cpus=8, available_ram_gib=12.0, host_total_ram_gib=16.0)
    prof_36c = _make_profile(logical_cpus=72, physical_cpus=36, available_ram_gib=220.0, host_total_ram_gib=256.0)
    prof_low_ram = _make_profile(logical_cpus=32, physical_cpus=16, available_ram_gib=3.0, host_total_ram_gib=4.0)

    assert recommend_dataloader_workers("auto", profile=prof_4c) == 2
    assert recommend_dataloader_workers("auto", profile=prof_8c) == 4
    assert recommend_dataloader_workers("auto", profile=prof_36c) == 8
    assert recommend_dataloader_workers("auto", profile=prof_low_ram) == 2
    assert recommend_dataloader_workers(0, profile=prof_36c) == 0
    assert recommend_dataloader_workers(12, profile=prof_4c) == 12
    assert recommend_dataloader_workers("6", profile=prof_4c) == 6
    for bad in (-1, True, False, "invalid"):
        with pytest.raises(ValueError):
            recommend_dataloader_workers(bad, profile=prof_4c)  # type: ignore[arg-type]

    with hydra.initialize_config_module(
        version_base=None, config_module="nuplan.planning.script.config.training"
    ):
        cfg_dl = hydra.compose(config_name="data_loader/default_data_loader")
        assert cfg_dl.data_loader.params.num_workers == "auto"
        assert cfg_dl.data_loader.params.pin_memory == "auto"

    # Exercise real DataModule + resolve_dataloader_params (with real torch if installed, else isolated shim)
    if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("casadi") is not None:
        import torch

        from nuplan.planning.training.data_loader.datamodule import DataModule, resolve_dataloader_params

        monkeypatch.setattr("nuplan._fast.hardware.detect_hardware_profile", lambda: prof_8c)
        cfg_params = OmegaConf.create({"batch_size": 4, "num_workers": "auto", "pin_memory": "auto", "drop_last": False})
        OmegaConf.set_struct(cfg_params, True)

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert resolve_dataloader_params(cfg_params) == {
            "batch_size": 4,
            "num_workers": 4,
            "pin_memory": False,
            "drop_last": False,
        }
        assert cfg_params.num_workers == "auto" and cfg_params.pin_memory == "auto"

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert resolve_dataloader_params(cfg_params) == {
            "batch_size": 4,
            "num_workers": 4,
            "pin_memory": True,
            "drop_last": False,
        }

        explicit = resolve_dataloader_params({"batch_size": 2, "num_workers": 0, "pin_memory": False, "drop_last": True})
        assert explicit == {"batch_size": 2, "num_workers": 0, "pin_memory": False, "drop_last": True}

        dm = object.__new__(DataModule)
        dm._train_set = torch.utils.data.TensorDataset(torch.zeros(4, 2))
        dm._val_set = dm._train_set
        dm._test_set = dm._train_set
        dm._scenario_type_sampling_weights = SimpleNamespace(enable=False)
        dm._dataloader_params = cfg_params
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        dl = dm.train_dataloader()
        assert dl.num_workers == 4
        assert dl.pin_memory is False
    else:
        code = """
import contextlib, json, sys, types
from types import SimpleNamespace

# Minimal torch + casadi shims in an isolated subprocess to exercise real datamodule.py when [torch] extra is absent
torch_mod = types.ModuleType("torch")
torch_mod.__path__ = []
torch_mod.Tensor = type("Tensor", (), {})
torch_mod.float32 = "float32"
torch_mod.device = lambda s: SimpleNamespace(type=str(s).split(":")[0], spec=str(s))
torch_mod.cuda = types.ModuleType("torch.cuda")
_cuda_avail = [False]
torch_mod.cuda.is_available = lambda: _cuda_avail[0]
torch_mod.nn = types.ModuleType("torch.nn")
torch_mod.nn.Module = type("Module", (), {})
torch_mod.optim = types.ModuleType("torch.optim")
torch_mod.optim.Optimizer = type("Optimizer", (), {})
torch_mod.distributed = types.ModuleType("torch.distributed")
torch_mod.distributed.is_available = lambda: False
torch_mod.distributed.is_initialized = lambda: False
torch_mod.utils = types.ModuleType("torch.utils")
torch_mod.utils.__path__ = []
torch_mod.utils.data = types.ModuleType("torch.utils.data")
torch_mod.utils.data.__path__ = []
torch_mod.utils.data.Dataset = type("Dataset", (), {})
torch_mod.utils.data.DistributedSampler = type("DistributedSampler", (), {})
torch_mod.utils.data.Sampler = type("Sampler", (), {})
torch_mod.utils.data.sampler = types.ModuleType("torch.utils.data.sampler")
torch_mod.utils.data.sampler.WeightedRandomSampler = type("WeightedRandomSampler", (), {})
torch_mod.utils.data.sampler.Sampler = torch_mod.utils.data.Sampler
torch_mod.utils.data.distributed = types.ModuleType("torch.utils.data.distributed")
torch_mod.utils.data.distributed.DistributedSampler = torch_mod.utils.data.DistributedSampler
torch_mod.utils.data.dataloader = types.ModuleType("torch.utils.data.dataloader")
torch_mod.utils.data.dataloader.default_collate = lambda x: x

class _SpyDataLoader:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.num_workers = kwargs.get("num_workers", 0)
        self.pin_memory = kwargs.get("pin_memory", False)

torch_mod.utils.data.DataLoader = _SpyDataLoader
casadi_mod = types.ModuleType("casadi")
for _cname in ("DM", "Opti", "OptiSol", "cos", "diff", "sin", "sumsqr", "vertcat"):
    setattr(casadi_mod, _cname, object)
for name, mod in [
    ("torch", torch_mod),
    ("torch.cuda", torch_mod.cuda),
    ("torch.nn", torch_mod.nn),
    ("torch.optim", torch_mod.optim),
    ("torch.distributed", torch_mod.distributed),
    ("torch.utils", torch_mod.utils),
    ("torch.utils.data", torch_mod.utils.data),
    ("torch.utils.data.sampler", torch_mod.utils.data.sampler),
    ("torch.utils.data.distributed", torch_mod.utils.data.distributed),
    ("torch.utils.data.dataloader", torch_mod.utils.data.dataloader),
    ("casadi", casadi_mod),
]:
    sys.modules[name] = mod

from omegaconf import OmegaConf
import nuplan._fast.hardware as hw_mod
from nuplan.planning.training.data_loader.datamodule import DataModule, resolve_dataloader_params

_GIB = 1024**3
hw_mod.detect_hardware_profile = lambda: hw_mod.HardwareProfile(
    logical_cpus=16, physical_cpus=8, cgroup_cpu_quota=None, effective_physical_cpus=8.0,
    host_total_ram_bytes=16*_GIB, host_available_ram_bytes=12*_GIB,
    cgroup_memory_limit_bytes=None, available_ram_bytes=12*_GIB,
)
cfg_params = OmegaConf.create({"batch_size": 4, "num_workers": "auto", "pin_memory": "auto", "drop_last": False})
OmegaConf.set_struct(cfg_params, True)

_cuda_avail[0] = False
res_cpu = resolve_dataloader_params(cfg_params)
_cuda_avail[0] = True
res_gpu = resolve_dataloader_params(cfg_params)
res_explicit = resolve_dataloader_params({"batch_size": 2, "num_workers": 0, "pin_memory": False, "drop_last": True})

dm = object.__new__(DataModule)
dm._train_set = object()
dm._val_set = dm._train_set
dm._test_set = dm._train_set
dm._scenario_type_sampling_weights = SimpleNamespace(enable=False)
dm._dataloader_params = cfg_params
_cuda_avail[0] = False
dl = dm.train_dataloader()
print(json.dumps({
    "res_cpu": res_cpu,
    "res_gpu": res_gpu,
    "res_explicit": res_explicit,
    "cfg_still_auto": [cfg_params.num_workers, cfg_params.pin_memory],
    "dl": [dl.num_workers, dl.pin_memory],
}))
"""
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out["res_cpu"] == {"batch_size": 4, "num_workers": 4, "pin_memory": False, "drop_last": False}
        assert out["res_gpu"] == {"batch_size": 4, "num_workers": 4, "pin_memory": True, "drop_last": False}
        assert out["res_explicit"] == {"batch_size": 2, "num_workers": 0, "pin_memory": False, "drop_last": True}
        assert out["cfg_still_auto"] == ["auto", "auto"]
        assert out["dl"] == [4, False]


def test_model_loader_and_ml_planner_device_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """ModelLoader and MLPlanner keep 'auto' default and honor explicit manual device overrides."""
    if importlib.util.find_spec("torch") is not None:
        import torch

        from nuplan.planning.simulation.planner.ml_planner.ml_planner import MLPlanner
        from nuplan.planning.simulation.planner.ml_planner.model_loader import ModelLoader
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
        from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper

        class _TinyModel(TorchModuleWrapper):
            def __init__(self) -> None:
                super().__init__(TrajectorySampling(num_poses=2, time_horizon=1.0), [], [])
                self.lin = torch.nn.Linear(2, 2)

            def forward(self, features: Any) -> Any:
                return features

        prev_grad = torch.is_grad_enabled()
        try:
            monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
            loader_auto = ModelLoader(_TinyModel())
            loader_auto.initialize()
            assert loader_auto.device == torch.device("cpu")

            monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
            loader_cpu = ModelLoader(_TinyModel(), device="cpu")
            loader_cpu.initialize()
            assert loader_cpu.device == torch.device("cpu")

            loader_obj = ModelLoader(_TinyModel(), device=torch.device("cpu"))
            loader_obj.initialize()
            assert loader_obj.device == torch.device("cpu")

            planner = MLPlanner(_TinyModel(), device="cpu")
            assert planner._model_loader._device_spec == "cpu"

            with pytest.raises(ValueError):
                ModelLoader(_TinyModel(), device=123)  # type: ignore[arg-type]
        finally:
            torch.set_grad_enabled(prev_grad)
    else:
        code = """
import contextlib, json, sys, types

torch_mod = types.ModuleType("torch")
torch_mod.__path__ = []
class _FakeDevice:
    def __init__(self, spec):
        self.spec = str(spec)
    def __eq__(self, other):
        return isinstance(other, _FakeDevice) and self.spec == other.spec
torch_mod.device = _FakeDevice
torch_mod.Tensor = type("Tensor", (), {})
torch_mod.float32 = "float32"
torch_mod.cuda = types.ModuleType("torch.cuda")
_cuda_avail = [False]
torch_mod.cuda.is_available = lambda: _cuda_avail[0]
torch_mod.set_grad_enabled = lambda _flag: None
torch_mod.inference_mode = contextlib.nullcontext
torch_mod.nn = types.ModuleType("torch.nn")
class _FakeModule:
    def eval(self):
        return self
    def to(self, dev):
        self._moved_to = dev
        return self
torch_mod.nn.Module = _FakeModule
torch_mod.utils = types.ModuleType("torch.utils")
torch_mod.utils.__path__ = []
torch_mod.utils.data = types.ModuleType("torch.utils.data")
torch_mod.utils.data.__path__ = []
torch_mod.utils.data.dataloader = types.ModuleType("torch.utils.data.dataloader")
torch_mod.utils.data.dataloader.default_collate = lambda x: x
for name, mod in [
    ("torch", torch_mod),
    ("torch.cuda", torch_mod.cuda),
    ("torch.nn", torch_mod.nn),
    ("torch.utils", torch_mod.utils),
    ("torch.utils.data", torch_mod.utils.data),
    ("torch.utils.data.dataloader", torch_mod.utils.data.dataloader),
]:
    sys.modules[name] = mod

from nuplan.planning.simulation.planner.ml_planner.ml_planner import MLPlanner
from nuplan.planning.simulation.planner.ml_planner.model_loader import ModelLoader
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

class _TinyModel(_FakeModule):
    def __init__(self):
        self.future_trajectory_sampling = TrajectorySampling(num_poses=2, time_horizon=1.0)
    def get_list_of_required_feature(self):
        return []
    def forward(self, features):
        return features

_cuda_avail[0] = False
l_auto_cpu = ModelLoader(_TinyModel())
l_auto_cpu.initialize()

_cuda_avail[0] = True
l_auto_cuda = ModelLoader(_TinyModel())
l_auto_cuda.initialize()

l_manual_cpu = ModelLoader(_TinyModel(), device="cpu")
l_manual_cpu.initialize()

l_manual_obj = ModelLoader(_TinyModel(), device=_FakeDevice("cuda:1"))
l_manual_obj.initialize()

planner = MLPlanner(_TinyModel(), device="cpu")
bad_raised = False
try:
    ModelLoader(_TinyModel(), device=123)
except ValueError:
    bad_raised = True

print(json.dumps({
    "auto_cpu": l_auto_cpu.device.spec,
    "auto_cuda": l_auto_cuda.device.spec,
    "manual_cpu": l_manual_cpu.device.spec,
    "manual_obj": l_manual_obj.device.spec,
    "planner_spec": planner._model_loader._device_spec,
    "bad_raised": bad_raised,
}))
"""
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        assert out == {
            "auto_cpu": "cpu",
            "auto_cuda": "cuda",
            "manual_cpu": "cpu",
            "manual_obj": "cuda:1",
            "planner_spec": "cpu",
            "bad_raised": True,
        }

