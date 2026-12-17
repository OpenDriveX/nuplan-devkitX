"""Hardware-adaptive conservative ceiling configuration and scheduling helpers.

Automatically detects host and container resource limits:
  - Process CPU affinity (``os.sched_getaffinity(0)``)
  - Physical CPU cores (deduplicating hyper-thread siblings via sysfs topology or ``psutil``)
  - Linux cgroup v2 / v1 CPU quotas (``cpu.max``, ``cpu.cfs_quota_us``)
  - Available host and cgroup v2 / v1 RAM (``psutil.virtual_memory().available``,
    ``memory.max`` / ``memory.high`` / ``memory.limit_in_bytes``)

Computes a conservative optimal worker ceiling (default ~75% of effective physical
cores, further capped by a safe per-worker RAM budget for nuPlan GPKG maps while
reserving OS/service headroom, minimum 1) with full manual override precedence:
any explicitly supplied worker count, backend, start method, or environment setting
always wins.
"""

from __future__ import annotations

import math
import multiprocessing
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, TypeVar, Union

import psutil

_GIB = 1024**3
_UNLIMITED_MEMORY_SENTINEL = 1 << 58  # Filters out ~2^63 kernel "unlimited" sentinels in cgroup v1

DEFAULT_CPU_UTILIZATION: float = 0.75
DEFAULT_RAM_HEADROOM_FRACTION: float = 0.20
DEFAULT_MIN_RAM_HEADROOM_GIB: float = 1.5
DEFAULT_PROCESS_RAM_PER_WORKER_GIB: float = 2.0
DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB: float = 1.5
DEFAULT_THREAD_RAM_PER_WORKER_GIB: float = 0.5

BLAS_SINGLE_THREAD_ENV: Mapping[str, str] = MappingProxyType(
    {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
)

T = TypeVar("T")


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of effective CPU and RAM limits visible to the current process."""

    logical_cpus: int
    physical_cpus: int
    cgroup_cpu_quota: Optional[float]
    effective_physical_cpus: float
    host_total_ram_bytes: int
    host_available_ram_bytes: int
    cgroup_memory_limit_bytes: Optional[int]
    available_ram_bytes: int
    affinity_cpus: Optional[Tuple[int, ...]] = None

    @property
    def available_ram_gib(self) -> float:
        """Effective available RAM in GiB."""
        return self.available_ram_bytes / _GIB

    @property
    def host_total_ram_gib(self) -> float:
        """Host total RAM in GiB."""
        return self.host_total_ram_bytes / _GIB


@dataclass(frozen=True)
class WorkerPlan:
    """Resolved conservative worker configuration with manual overrides applied."""

    max_workers: int
    use_process_pool: bool
    mp_start_method: Optional[str]
    single_thread_blas: bool
    city_grouped: bool
    cpu_ceiling: int
    ram_ceiling: int
    worker_env: Dict[str, str]
    profile: HardwareProfile


def parse_cpu_list(spec: str) -> Set[int]:
    """Parse a Linux cpulist string such as ``'0,72'`` or ``'0-3,8-11'`` into CPU IDs."""
    cpus: Set[int] = set()
    cleaned = spec.strip()
    if not cleaned:
        return cpus
    for token in cleaned.split(","):
        part = token.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-", 1)
            lo, hi = int(bounds[0]), int(bounds[1])
            if hi < lo:
                lo, hi = hi, lo
            cpus.update(range(lo, hi + 1))
        else:
            cpus.add(int(part))
    return cpus


def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return None


def _get_process_affinity() -> Optional[Tuple[int, ...]]:
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is None:
        return None
    try:
        affinity = sched_getaffinity(0)
    except OSError:
        return None
    if not affinity:
        return None
    return tuple(sorted(affinity))


def _count_physical_cpus_from_sysfs(affinity_cpus: Sequence[int], sysfs_cpu_root: Path) -> Optional[int]:
    if not affinity_cpus or not sysfs_cpu_root.is_dir():
        return None

    core_keys: Set[Tuple[int, ...]] = set()
    for cpu_id in affinity_cpus:
        topo_dir = sysfs_cpu_root / f"cpu{cpu_id}" / "topology"
        siblings_text = _read_text(topo_dir / "thread_siblings_list")
        if siblings_text is None:
            siblings_text = _read_text(topo_dir / "core_cpus_list")
        if siblings_text is not None:
            try:
                siblings = parse_cpu_list(siblings_text)
            except ValueError:
                siblings = set()
            if siblings:
                core_keys.add((min(siblings),))
                continue

        pkg_text = _read_text(topo_dir / "physical_package_id")
        core_text = _read_text(topo_dir / "core_id")
        if pkg_text is not None and core_text is not None:
            try:
                core_keys.add((int(pkg_text), int(core_text)))
                continue
            except ValueError:
                pass

        return None

    return len(core_keys) if core_keys else None


def _parse_proc_cgroup(proc_cgroup_path: Path) -> Tuple[Optional[str], Dict[str, str]]:
    """Return ``(v2_rel_path, {v1_controller: rel_path})`` from ``/proc/self/cgroup``."""
    text = _read_text(proc_cgroup_path)
    if not text:
        return None, {}

    v2_path: Optional[str] = None
    v1_paths: Dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy_id, controllers, rel_path = parts
        rel_clean = rel_path.strip()
        if hierarchy_id == "0" and controllers == "":
            v2_path = rel_clean
        elif controllers:
            for ctrl in controllers.split(","):
                ctrl_name = ctrl.strip()
                if ctrl_name:
                    v1_paths[ctrl_name] = rel_clean
            v1_paths[controllers.strip()] = rel_clean
    return v2_path, v1_paths


def _walk_cgroup_dirs(root: Path, rel_path: Optional[str]) -> List[Path]:
    """Walk from leaf cgroup directory up to ``root`` inclusive, avoiding duplicates."""
    dirs: List[Path] = []
    seen: Set[Path] = set()

    if rel_path:
        parts = [p for p in rel_path.strip("/").split("/") if p and p not in (".", "..")]
        cur = root
        chain = [root]
        for part in parts:
            cur = cur / part
            chain.append(cur)
        for d in reversed(chain):
            if d not in seen:
                seen.add(d)
                dirs.append(d)
    if root not in seen:
        dirs.append(root)
    return dirs


def _read_cgroup_cpu_quota(cgroup_root: Path, proc_cgroup_path: Path) -> Optional[float]:
    v2_rel, v1_rels = _parse_proc_cgroup(proc_cgroup_path)
    quotas: List[float] = []

    # cgroup v2: cpu.max -> "<quota|max> <period>"
    for d in _walk_cgroup_dirs(cgroup_root, v2_rel):
        text = _read_text(d / "cpu.max")
        if not text:
            continue
        tokens = text.split()
        if len(tokens) >= 2 and tokens[0] != "max":
            try:
                quota = int(tokens[0])
                period = int(tokens[1])
            except ValueError:
                continue
            if quota > 0 and period > 0:
                quotas.append(quota / period)

    # cgroup v1: cpu.cfs_quota_us / cpu.cfs_period_us
    v1_candidates: List[Tuple[Path, Optional[str]]] = [
        (cgroup_root / "cpu", v1_rels.get("cpu")),
        (cgroup_root / "cpu,cpuacct", v1_rels.get("cpu,cpuacct") or v1_rels.get("cpu")),
        (cgroup_root / "cpuacct,cpu", v1_rels.get("cpuacct,cpu") or v1_rels.get("cpu")),
        (cgroup_root, None),
    ]
    checked_v1: Set[Path] = set()
    for base, rel in v1_candidates:
        for d in _walk_cgroup_dirs(base, rel):
            if d in checked_v1:
                continue
            checked_v1.add(d)
            q_text = _read_text(d / "cpu.cfs_quota_us")
            p_text = _read_text(d / "cpu.cfs_period_us")
            if q_text is None or p_text is None:
                continue
            try:
                quota = int(q_text)
                period = int(p_text)
            except ValueError:
                continue
            if quota > 0 and period > 0:
                quotas.append(quota / period)

    return min(quotas) if quotas else None


def _read_memory_stat_inactive_file(stat_path: Path) -> int:
    text = _read_text(stat_path)
    if not text:
        return 0
    inactive_file = 0
    total_inactive_file: Optional[int] = None
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) != 2:
            continue
        key, val = tokens
        if key == "total_inactive_file":
            try:
                total_inactive_file = int(val)
            except ValueError:
                pass
        elif key == "inactive_file":
            try:
                inactive_file = int(val)
            except ValueError:
                pass
    if total_inactive_file is not None:
        return max(0, total_inactive_file)
    return max(0, inactive_file)


def _read_cgroup_memory(
    cgroup_root: Path,
    proc_cgroup_path: Path,
    host_total_ram_bytes: int,
) -> Tuple[Optional[int], Optional[int]]:
    """Return ``(tightest_limit_bytes, tightest_available_bytes)`` across cgroup v2/v1."""
    v2_rel, v1_rels = _parse_proc_cgroup(proc_cgroup_path)
    limits: List[int] = []
    avails: List[int] = []

    def _parse_limit(raw: Optional[str]) -> Optional[int]:
        if not raw or raw == "max":
            return None
        try:
            val = int(raw)
        except ValueError:
            return None
        if val <= 0 or val >= _UNLIMITED_MEMORY_SENTINEL:
            return None
        if host_total_ram_bytes > 0 and val > host_total_ram_bytes:
            return None
        return val

    # cgroup v2: memory.max / memory.high + memory.current + memory.stat
    for d in _walk_cgroup_dirs(cgroup_root, v2_rel):
        lim_max = _parse_limit(_read_text(d / "memory.max"))
        lim_high = _parse_limit(_read_text(d / "memory.high"))
        if lim_max is None and lim_high is None:
            continue
        limit = min(v for v in (lim_max, lim_high) if v is not None)
        limits.append(limit)
        cur_text = _read_text(d / "memory.current")
        if cur_text is not None:
            try:
                current = max(0, int(cur_text))
            except ValueError:
                current = 0
            reclaimable = _read_memory_stat_inactive_file(d / "memory.stat")
            avails.append(min(limit, max(0, limit - current + reclaimable)))
        else:
            avails.append(limit)

    # cgroup v1: memory.limit_in_bytes + memory.usage_in_bytes + memory.stat
    v1_candidates: List[Tuple[Path, Optional[str]]] = [
        (cgroup_root / "memory", v1_rels.get("memory")),
        (cgroup_root, None),
    ]
    checked_v1: Set[Path] = set()
    for base, rel in v1_candidates:
        for d in _walk_cgroup_dirs(base, rel):
            if d in checked_v1:
                continue
            checked_v1.add(d)
            limit = _parse_limit(_read_text(d / "memory.limit_in_bytes"))
            if limit is None:
                continue
            limits.append(limit)
            usage_text = _read_text(d / "memory.usage_in_bytes")
            if usage_text is not None:
                try:
                    usage = max(0, int(usage_text))
                except ValueError:
                    usage = 0
                reclaimable = _read_memory_stat_inactive_file(d / "memory.stat")
                avails.append(min(limit, max(0, limit - usage + reclaimable)))
            else:
                avails.append(limit)

    tightest_limit = min(limits) if limits else None
    tightest_avail = min(avails) if avails else None
    return tightest_limit, tightest_avail


def detect_hardware_profile(
    *,
    sysfs_cpu_root: Union[str, os.PathLike[str]] = "/sys/devices/system/cpu",
    cgroup_root: Union[str, os.PathLike[str]] = "/sys/fs/cgroup",
    proc_cgroup_path: Union[str, os.PathLike[str]] = "/proc/self/cgroup",
) -> HardwareProfile:
    """Detect effective CPU affinity, physical cores, cgroup quotas, and available RAM."""
    sysfs_root = Path(sysfs_cpu_root)
    cg_root = Path(cgroup_root)
    proc_cg = Path(proc_cgroup_path)

    affinity = _get_process_affinity()
    host_logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    host_physical = psutil.cpu_count(logical=False)

    if affinity is not None:
        logical_cpus = len(affinity)
        physical_from_sysfs = _count_physical_cpus_from_sysfs(affinity, sysfs_root)
        if physical_from_sysfs is not None:
            physical_cpus = physical_from_sysfs
        elif host_physical is not None and host_physical > 0:
            physical_cpus = host_physical if logical_cpus == host_logical else min(host_physical, logical_cpus)
        else:
            physical_cpus = logical_cpus
    else:
        logical_cpus = max(1, int(host_logical))
        if host_physical is not None and host_physical > 0:
            physical_cpus = min(int(host_physical), logical_cpus)
        else:
            physical_cpus = logical_cpus

    logical_cpus = max(1, int(logical_cpus))
    physical_cpus = max(1, min(int(physical_cpus), logical_cpus))

    cgroup_cpu_quota = _read_cgroup_cpu_quota(cg_root, proc_cg)
    effective_physical = (
        min(float(physical_cpus), cgroup_cpu_quota) if cgroup_cpu_quota is not None else float(physical_cpus)
    )

    vm = psutil.virtual_memory()
    host_total_ram = max(0, int(vm.total))
    host_avail_ram = max(0, int(vm.available))
    cgroup_mem_limit, cgroup_mem_avail = _read_cgroup_memory(cg_root, proc_cg, host_total_ram)
    available_ram = min(host_avail_ram, cgroup_mem_avail) if cgroup_mem_avail is not None else host_avail_ram
    available_ram = max(0, int(available_ram))

    return HardwareProfile(
        logical_cpus=logical_cpus,
        physical_cpus=physical_cpus,
        cgroup_cpu_quota=cgroup_cpu_quota,
        effective_physical_cpus=effective_physical,
        host_total_ram_bytes=host_total_ram,
        host_available_ram_bytes=host_avail_ram,
        cgroup_memory_limit_bytes=cgroup_mem_limit,
        available_ram_bytes=available_ram,
        affinity_cpus=affinity,
    )


def _is_cuda_initialized() -> bool:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return False
    cuda = getattr(torch_mod, "cuda", None)
    is_init = getattr(cuda, "is_initialized", None)
    if callable(is_init):
        try:
            return bool(is_init())
        except Exception:
            return False
    return False


def select_mp_start_method(start_method: Optional[str] = "auto") -> str:
    """Resolve multiprocessing start method (manual override always wins).

    In ``'auto'`` mode, selects ``'fork'`` on Linux when CUDA is not initialized in
    the current process (fast CoW worker startup for CPU-bound sim/metrics), and
    falls back to ``'spawn'`` on macOS/Windows or when CUDA is active.
    """
    available = multiprocessing.get_all_start_methods()
    if start_method is not None and not isinstance(start_method, str):
        raise ValueError(f"mp_start_method must be a string or None, got {type(start_method).__name__}: {start_method!r}")

    if start_method is not None:
        normalized = start_method.strip().lower()
        if normalized and normalized != "auto":
            if normalized not in available:
                raise ValueError(
                    f"Unsupported mp_start_method={start_method!r}; available methods on this platform: {available}"
                )
            return normalized

    if sys.platform.startswith("linux") and "fork" in available and not _is_cuda_initialized():
        return "fork"
    if "spawn" in available:
        return "spawn"
    return multiprocessing.get_start_method()


def _parse_manual_workers(
    max_workers: Optional[Union[int, str]],
    *,
    respect_env_override: bool,
) -> Optional[int]:
    """Return explicit manual worker count, or ``None`` when hardware auto-tuning should run."""
    if isinstance(max_workers, bool):
        raise ValueError(f"max_workers must be a positive integer, 'auto', or None; got bool {max_workers!r}")
    if isinstance(max_workers, int):
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}")
        return max_workers
    if isinstance(max_workers, str):
        key = max_workers.strip().lower()
        if key == "auto":
            return None
        try:
            parsed = int(key)
        except ValueError as exc:
            raise ValueError(
                f"Invalid max_workers={max_workers!r}; expected positive integer, 'auto', or None."
            ) from exc
        if parsed < 1:
            raise ValueError(f"max_workers must be >= 1, got {parsed}")
        return parsed
    if max_workers is not None:
        raise ValueError(
            f"Invalid max_workers type {type(max_workers).__name__}: {max_workers!r}; expected int, 'auto', or None."
        )

    if respect_env_override:
        raw_env = os.environ.get("NUPLAN_MAX_WORKERS")
        if raw_env is not None:
            env_key = raw_env.strip().lower()
            if env_key and env_key != "auto":
                try:
                    parsed_env = int(env_key)
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid NUPLAN_MAX_WORKERS={raw_env!r}; expected positive integer or 'auto'."
                    ) from exc
                if parsed_env < 1:
                    raise ValueError(f"NUPLAN_MAX_WORKERS must be >= 1, got {parsed_env}")
                return parsed_env
    return None


def _parse_use_process_pool(use_process_pool: Union[bool, str]) -> Optional[bool]:
    """Return explicit bool override, or ``None`` for ``'auto'``."""
    if isinstance(use_process_pool, bool):
        return use_process_pool
    if isinstance(use_process_pool, str):
        key = use_process_pool.strip().lower()
        if key == "auto":
            return None
        if key in ("true", "1", "yes", "process", "processes", "fork"):
            return True
        if key in ("false", "0", "no", "thread", "threads"):
            return False
    raise ValueError(
        f"Invalid use_process_pool={use_process_pool!r}; expected bool or 'auto'/'process'/'thread'."
    )


def recommend_worker_plan(
    *,
    max_workers: Optional[Union[int, str]] = None,
    use_process_pool: Union[bool, str] = "auto",
    workload: str = "cpu",
    city_grouped: Optional[bool] = None,
    mp_start_method: Optional[str] = "auto",
    single_thread_blas: Optional[bool] = None,
    cpu_utilization: float = DEFAULT_CPU_UTILIZATION,
    ram_per_worker_gib: Optional[float] = None,
    ram_headroom_fraction: float = DEFAULT_RAM_HEADROOM_FRACTION,
    min_ram_headroom_gib: float = DEFAULT_MIN_RAM_HEADROOM_GIB,
    profile: Optional[HardwareProfile] = None,
    respect_env_override: bool = True,
) -> WorkerPlan:
    """Compute a conservative hardware-adaptive worker plan while honoring manual overrides.

    Precedence:
      1. Explicit ``max_workers`` integer (or numeric string) ALWAYS wins without clamping.
      2. Explicit ``max_workers='auto'`` computes the conservative hardware ceiling.
      3. ``max_workers=None`` checks ``NUPLAN_MAX_WORKERS`` (if ``respect_env_override``)
         and otherwise computes the conservative hardware ceiling.
      4. Explicit ``use_process_pool=True|False``, ``mp_start_method``, ``city_grouped``,
         and ``single_thread_blas`` ALWAYS win over auto defaults.
    """
    workload_key = workload.strip().lower()
    if workload_key not in ("cpu", "io"):
        raise ValueError(f"Invalid workload={workload!r}; expected 'cpu' or 'io'.")
    if not (0.0 < cpu_utilization <= 1.0):
        raise ValueError(f"cpu_utilization must be in (0, 1], got {cpu_utilization}")
    if not (0.0 <= ram_headroom_fraction < 1.0):
        raise ValueError(f"ram_headroom_fraction must be in [0, 1), got {ram_headroom_fraction}")
    if min_ram_headroom_gib < 0.0:
        raise ValueError(f"min_ram_headroom_gib must be >= 0, got {min_ram_headroom_gib}")
    if ram_per_worker_gib is not None and ram_per_worker_gib <= 0.0:
        raise ValueError(f"ram_per_worker_gib must be > 0, got {ram_per_worker_gib}")

    hw = profile if profile is not None else detect_hardware_profile()
    manual_workers = _parse_manual_workers(max_workers, respect_env_override=respect_env_override)
    explicit_process_pool = _parse_use_process_pool(use_process_pool)
    provisional_process_pool = (
        explicit_process_pool if explicit_process_pool is not None else (workload_key == "cpu")
    )

    cpu_ceiling = max(1, int(math.floor(hw.effective_physical_cpus * cpu_utilization)))

    if ram_per_worker_gib is not None:
        per_worker_gib = ram_per_worker_gib
    elif not provisional_process_pool:
        per_worker_gib = DEFAULT_THREAD_RAM_PER_WORKER_GIB
    elif city_grouped is True:
        per_worker_gib = DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB
    else:
        per_worker_gib = DEFAULT_PROCESS_RAM_PER_WORKER_GIB

    headroom_bytes = max(
        int(hw.available_ram_bytes * ram_headroom_fraction),
        int(min_ram_headroom_gib * _GIB),
    )
    usable_ram_bytes = max(0, hw.available_ram_bytes - headroom_bytes)
    per_worker_bytes = max(1, int(per_worker_gib * _GIB))
    ram_ceiling = max(1, int(usable_ram_bytes // per_worker_bytes))

    auto_workers = max(1, min(cpu_ceiling, ram_ceiling))
    final_workers = manual_workers if manual_workers is not None else auto_workers

    if explicit_process_pool is not None:
        final_process_pool = explicit_process_pool
    else:
        final_process_pool = (workload_key == "cpu") and (final_workers > 1)

    resolved_start_method = select_mp_start_method(mp_start_method) if final_process_pool else None
    resolved_blas = (final_workers > 1) if single_thread_blas is None else bool(single_thread_blas)
    resolved_city_grouped = (
        bool(city_grouped)
        if city_grouped is not None
        else (workload_key == "cpu" and final_process_pool and final_workers > 1)
    )
    worker_env = dict(BLAS_SINGLE_THREAD_ENV) if resolved_blas else {}

    return WorkerPlan(
        max_workers=final_workers,
        use_process_pool=final_process_pool,
        mp_start_method=resolved_start_method,
        single_thread_blas=resolved_blas,
        city_grouped=resolved_city_grouped,
        cpu_ceiling=cpu_ceiling,
        ram_ceiling=ram_ceiling,
        worker_env=worker_env,
        profile=hw,
    )


def compute_conservative_workers(
    max_workers: Optional[Union[int, str]] = None,
    *,
    use_process_pool: Union[bool, str] = "auto",
    workload: str = "cpu",
    city_grouped: Optional[bool] = None,
    cpu_utilization: float = DEFAULT_CPU_UTILIZATION,
    ram_per_worker_gib: Optional[float] = None,
    ram_headroom_fraction: float = DEFAULT_RAM_HEADROOM_FRACTION,
    min_ram_headroom_gib: float = DEFAULT_MIN_RAM_HEADROOM_GIB,
    profile: Optional[HardwareProfile] = None,
    respect_env_override: bool = True,
) -> int:
    """Return the resolved conservative worker count (manual override always wins)."""
    return recommend_worker_plan(
        max_workers=max_workers,
        use_process_pool=use_process_pool,
        workload=workload,
        city_grouped=city_grouped,
        cpu_utilization=cpu_utilization,
        ram_per_worker_gib=ram_per_worker_gib,
        ram_headroom_fraction=ram_headroom_fraction,
        min_ram_headroom_gib=min_ram_headroom_gib,
        profile=profile,
        respect_env_override=respect_env_override,
    ).max_workers


def apply_single_thread_blas_env(*, force: bool = False) -> Dict[str, str]:
    """Pin BLAS/OpenMP thread environment variables to 1 inside worker processes.

    When ``force=False`` (default), uses ``os.environ.setdefault`` so any user-provided
    manual environment override (e.g. ``OMP_NUM_THREADS=2``) is preserved.
    """
    applied: Dict[str, str] = {}
    for key, value in BLAS_SINGLE_THREAD_ENV.items():
        if force:
            os.environ[key] = value
            applied[key] = value
        else:
            applied[key] = os.environ.setdefault(key, value)

    if force or applied.get("OMP_NUM_THREADS") == "1":
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            set_num_threads = getattr(torch_mod, "set_num_threads", None)
            if callable(set_num_threads):
                try:
                    set_num_threads(1)
                except Exception:
                    pass
    return applied


def init_worker_process(single_thread_blas: bool = True) -> None:
    """Top-level picklable initializer for ``ProcessPoolExecutor`` workers."""
    if single_thread_blas:
        apply_single_thread_blas_env(force=False)


def extract_city_key(item: Any) -> Optional[str]:
    """Extract city/map name from a runner, scenario, or mapping without loading GPKG maps."""
    if item is None:
        return None
    if isinstance(item, Mapping):
        for field in ("map_name", "location", "city"):
            val = item.get(field)
            if isinstance(val, str) and val:
                return val

    # Inspect scenario without touching lazy .map_api property (which opens GPKG files).
    target = getattr(item, "scenario", None)
    if target is None:
        sim = getattr(item, "simulation", None)
        if sim is not None:
            target = getattr(sim, "scenario", None)
    if target is None:
        target = item

    for attr in ("_map_name", "map_name", "location"):
        val = getattr(target, attr, None)
        if isinstance(val, str) and val:
            return val
    return None


def allocate_city_workers(city_counts: Mapping[str, int], max_workers: int) -> Dict[str, int]:
    """Proportionally allocate ``max_workers`` across cities using largest-remainder rounding.

    Guarantees deterministic allocation, ``sum(alloc.values()) == min(max_workers, total)``,
    at most ``city_counts[city]`` workers per city, and at least 1 worker per non-empty city
    whenever ``max_workers >= len(non_empty_cities)``.
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be >= 1, got {max_workers}")

    positive = {city: int(cnt) for city, cnt in city_counts.items() if int(cnt) > 0}
    if not positive:
        return {}

    total_items = sum(positive.values())
    budget = min(int(max_workers), total_items)

    if budget >= len(positive):
        alloc = {city: 1 for city in positive}
        remaining = budget - len(positive)
        capacities = {city: cnt - 1 for city, cnt in positive.items()}
    else:
        alloc = {city: 0 for city in positive}
        remaining = budget
        capacities = dict(positive)

    total_cap = sum(capacities.values())
    if remaining > 0 and total_cap > 0:
        exact = {city: (remaining * cap) / total_cap for city, cap in capacities.items()}
        floors = {city: min(capacities[city], int(math.floor(val))) for city, val in exact.items()}
        for city, add in floors.items():
            alloc[city] += add
        leftover = remaining - sum(floors.values())

        if leftover > 0:
            order = sorted(
                positive.keys(),
                key=lambda c: (-(exact[c] - floors[c]), -positive[c], c),
            )
            for city in order:
                if leftover <= 0:
                    break
                if alloc[city] < positive[city]:
                    alloc[city] += 1
                    leftover -= 1

    return alloc


def group_by_city(
    items: Sequence[T],
    *,
    key: Optional[Callable[[T], Optional[str]]] = None,
    unknown_key: str = "__unknown__",
) -> Dict[str, List[Tuple[int, T]]]:
    """Group ``items`` by city/map key while preserving original indices and deterministic order."""
    extractor = key if key is not None else extract_city_key
    groups: Dict[str, List[Tuple[int, T]]] = defaultdict(list)
    for idx, item in enumerate(items):
        city = extractor(item) or unknown_key
        groups[city].append((idx, item))
    return dict(groups)


def city_grouped_chunks(
    items: Sequence[T],
    max_workers: int,
    *,
    key: Optional[Callable[[T], Optional[str]]] = None,
) -> List[List[Tuple[int, T]]]:
    """Partition ``items`` into homogeneous single-city chunks sized for ``max_workers``.

    Each returned chunk contains ``(original_index, item)`` pairs from a single city so
    multi-worker runs avoid loading redundant 4-city GPKG maps per worker while allowing
    exact input-order reconstruction (0.0 numerical diff).
    """
    if not items:
        return []
    groups = group_by_city(items, key=key)
    counts = {city: len(entries) for city, entries in groups.items()}
    alloc = allocate_city_workers(counts, max_workers=max(1, int(max_workers)))

    chunks: List[List[Tuple[int, T]]] = []
    for city, entries in groups.items():
        n = len(entries)
        n_chunks = max(1, min(n, alloc.get(city, 0) or 1))
        base, extra = divmod(n, n_chunks)
        pos = 0
        for i in range(n_chunks):
            size = base + (1 if i < extra else 0)
            chunks.append(entries[pos : pos + size])
            pos += size
    return chunks


__all__ = [
    "BLAS_SINGLE_THREAD_ENV",
    "DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB",
    "DEFAULT_CPU_UTILIZATION",
    "DEFAULT_MIN_RAM_HEADROOM_GIB",
    "DEFAULT_PROCESS_RAM_PER_WORKER_GIB",
    "DEFAULT_RAM_HEADROOM_FRACTION",
    "DEFAULT_THREAD_RAM_PER_WORKER_GIB",
    "HardwareProfile",
    "WorkerPlan",
    "allocate_city_workers",
    "apply_single_thread_blas_env",
    "city_grouped_chunks",
    "compute_conservative_workers",
    "detect_hardware_profile",
    "extract_city_key",
    "group_by_city",
    "init_worker_process",
    "parse_cpu_list",
    "recommend_worker_plan",
    "select_mp_start_method",
]
