"""Hardware-adaptive conservative ceiling configuration and scheduling helpers.

Automatically detects host and container resource limits using Python stdlib first
(with optional lazy ``psutil`` fallback on non-Linux platforms, and zero ``torch`` /
``jax`` / ``carla`` imports):
  - Process CPU affinity (``os.sched_getaffinity(0)``)
  - Physical CPU cores (deduplicating hyper-thread siblings via sysfs topology or optional ``psutil``)
  - Linux cgroup v2 / v1 CPU quotas (``cpu.max``, ``cpu.cfs_quota_us``)
  - Available host and cgroup v2 / v1 RAM (Linux ``/proc/meminfo``, optional ``psutil`` / ``os.sysconf``,
    ``memory.max`` / ``memory.high`` / ``memory.limit_in_bytes``)

Computes a conservative optimal worker ceiling (default ~75% of effective physical
cores capped at the empirical scaling knee of 32 auto workers, further capped by a
calibrated per-worker RAM budget with OS/service headroom, minimum 1) with full manual
override precedence: any explicitly supplied worker count, backend, start method, or
environment setting always wins without clamping.
"""

from __future__ import annotations

import heapq
import math
import multiprocessing
import os
import sys
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, TypeVar, Union

_GIB = 1024**3
_UNLIMITED_MEMORY_SENTINEL = 1 << 58  # Filters out ~2^63 kernel "unlimited" sentinels in cgroup v1

DEFAULT_CPU_UTILIZATION: float = 0.75
DEFAULT_MAX_AUTO_WORKERS: int = 32
DEFAULT_RAM_HEADROOM_FRACTION: float = 0.20
DEFAULT_MIN_RAM_HEADROOM_GIB: float = 2.0
DEFAULT_PROCESS_RAM_PER_WORKER_GIB: float = 1.5
DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB: float = 1.0
DEFAULT_THREAD_RAM_PER_WORKER_GIB: float = 0.5
DEFAULT_MAX_CITY_CHUNK_SIZE: int = 8
DEFAULT_MAX_DATALOADER_WORKERS: int = 8
DEFAULT_DATALOADER_CPU_FRACTION: float = 0.5
DEFAULT_DATALOADER_RAM_PER_WORKER_GIB: float = 0.5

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
    manual_max_workers: bool = False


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


def _read_int(path: Path) -> Optional[int]:
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _get_process_affinity() -> Optional[Tuple[int, ...]]:
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is None:
        return None
    try:
        affinity = sched_getaffinity(0)
    except OSError:
        return None
    return tuple(sorted(affinity)) if affinity else None


def _count_physical_cpus_from_sysfs(cpus: Sequence[int], sysfs_cpu_root: Path) -> Optional[int]:
    if not cpus or not sysfs_cpu_root.is_dir():
        return None

    core_keys: Set[Tuple[int, ...]] = set()
    seen_cpus: Set[int] = set()
    for cpu_id in cpus:
        if cpu_id in seen_cpus:
            continue
        topo = sysfs_cpu_root / f"cpu{cpu_id}" / "topology"
        sib_txt = _read_text(topo / "thread_siblings_list") or _read_text(topo / "core_cpus_list")
        if sib_txt is not None:
            try:
                siblings = parse_cpu_list(sib_txt)
            except ValueError:
                siblings = set()
            if siblings:
                core_keys.add((min(siblings),))
                seen_cpus.update(siblings)
                continue

        pkg_id = _read_int(topo / "physical_package_id")
        core_id = _read_int(topo / "core_id")
        if pkg_id is not None and core_id is not None:
            core_keys.add((pkg_id, core_id))
            continue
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
        hid, ctrls, rel_clean = parts[0], parts[1], parts[2].strip()
        if hid == "0" and ctrls == "":
            v2_path = rel_clean
        elif ctrls:
            for ctrl in ctrls.split(","):
                if name := ctrl.strip():
                    v1_paths[name] = rel_clean
            v1_paths[ctrls.strip()] = rel_clean
    return v2_path, v1_paths


def _walk_cgroup_dirs(root: Path, rel_path: Optional[str]) -> List[Path]:
    """Walk from leaf cgroup directory up to ``root`` inclusive, avoiding duplicates."""
    chain = [root]
    if rel_path:
        for part in rel_path.strip("/").split("/"):
            if part and part not in (".", ".."):
                chain.append(chain[-1] / part)
    return list(dict.fromkeys(reversed(chain)))


def _cgroup_dirs(
    cgroup_root: Path,
    v2_rel: Optional[str],
    v1_rels: Dict[str, str],
    v1_subsystems: Sequence[str],
) -> Tuple[List[Path], List[Path]]:
    v2_dirs = _walk_cgroup_dirs(cgroup_root, v2_rel)
    v1_dirs: List[Path] = []
    seen: Set[Path] = set()
    primary = v1_subsystems[0] if v1_subsystems else ""
    candidates: List[Tuple[Path, Optional[str]]] = [
        (cgroup_root / sub, v1_rels.get(sub) or v1_rels.get(primary)) for sub in v1_subsystems
    ]
    candidates.append((cgroup_root, None))
    for base, rel in candidates:
        for d in _walk_cgroup_dirs(base, rel):
            if d not in seen:
                seen.add(d)
                v1_dirs.append(d)
    return v2_dirs, v1_dirs


def _read_cgroup_cpu_quota(cgroup_root: Path, proc_cgroup_path: Path) -> Optional[float]:
    v2_rel, v1_rels = _parse_proc_cgroup(proc_cgroup_path)
    v2_dirs, v1_dirs = _cgroup_dirs(cgroup_root, v2_rel, v1_rels, ("cpu", "cpu,cpuacct", "cpuacct,cpu"))
    quotas: List[float] = []

    for d in v2_dirs:
        tokens = (_read_text(d / "cpu.max") or "").split()
        if len(tokens) >= 2 and tokens[0] != "max":
            try:
                q, p = int(tokens[0]), int(tokens[1])
                if q > 0 and p > 0:
                    quotas.append(q / p)
            except ValueError:
                pass

    for d in v1_dirs:
        q = _read_int(d / "cpu.cfs_quota_us")
        p = _read_int(d / "cpu.cfs_period_us")
        if q is not None and p is not None and q > 0 and p > 0:
            quotas.append(q / p)

    return min(quotas) if quotas else None


def _read_memory_stat_inactive_file(stat_path: Path) -> int:
    text = _read_text(stat_path)
    if not text:
        return 0
    stats: Dict[str, int] = {}
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) == 2 and tokens[0] in ("total_inactive_file", "inactive_file"):
            try:
                stats[tokens[0]] = max(0, int(tokens[1]))
            except ValueError:
                pass
    return stats.get("total_inactive_file", stats.get("inactive_file", 0))


def _read_cgroup_memory(
    cgroup_root: Path,
    proc_cgroup_path: Path,
    host_total_ram_bytes: int,
) -> Tuple[Optional[int], Optional[int]]:
    """Return ``(tightest_limit_bytes, tightest_available_bytes)`` across cgroup v2/v1."""
    v2_rel, v1_rels = _parse_proc_cgroup(proc_cgroup_path)
    v2_dirs, v1_dirs = _cgroup_dirs(cgroup_root, v2_rel, v1_rels, ("memory",))
    limits: List[int] = []
    avails: List[int] = []

    def _parse_limit(raw: Optional[str]) -> Optional[int]:
        if not raw or raw == "max":
            return None
        try:
            val = int(raw)
        except ValueError:
            return None
        if val <= 0 or val >= _UNLIMITED_MEMORY_SENTINEL or (host_total_ram_bytes > 0 and val > host_total_ram_bytes):
            return None
        return val

    def _record(limit: Optional[int], usage_path: Path, stat_path: Path) -> None:
        if limit is None:
            return
        limits.append(limit)
        usage = _read_int(usage_path)
        if usage is not None:
            avails.append(min(limit, max(0, limit - max(0, usage) + _read_memory_stat_inactive_file(stat_path))))
        else:
            avails.append(limit)

    for d in v2_dirs:
        v2_lims = [v for v in (_parse_limit(_read_text(d / "memory.max")), _parse_limit(_read_text(d / "memory.high"))) if v is not None]
        _record(min(v2_lims) if v2_lims else None, d / "memory.current", d / "memory.stat")

    for d in v1_dirs:
        _record(_parse_limit(_read_text(d / "memory.limit_in_bytes")), d / "memory.usage_in_bytes", d / "memory.stat")

    return (min(limits) if limits else None), (min(avails) if avails else None)


def _import_psutil() -> Any:
    """Lazily import optional ``psutil`` fallback if available."""
    try:
        import psutil  # type: ignore[import-not-found]
    except Exception:
        return None
    return psutil


_MEMINFO_UNITS: Mapping[str, int] = {"b": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3}


def _read_proc_meminfo(proc_meminfo_path: Path) -> Optional[Tuple[int, int]]:
    """Parse Linux ``/proc/meminfo`` into ``(total_bytes, available_bytes)`` without third-party deps."""
    text = _read_text(proc_meminfo_path)
    if not text:
        return None

    vals: Dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        tokens = rest.split()
        if not tokens:
            continue
        try:
            amount = int(tokens[0])
        except ValueError:
            continue
        mult = _MEMINFO_UNITS.get(tokens[1].lower(), 1024) if len(tokens) > 1 else 1024
        vals[key.strip()] = max(0, amount * mult)

    total = vals.get("MemTotal")
    if not total or total <= 0:
        return None
    avail = vals.get("MemAvailable")
    if avail is None:
        avail = sum(vals.get(k, 0) for k in ("MemFree", "Buffers", "Cached", "SReclaimable"))
    return total, max(0, min(total, avail))


def _read_posix_sysconf_memory() -> Optional[Tuple[int, int]]:
    """Fallback host RAM probe using POSIX ``os.sysconf`` when ``/proc/meminfo`` and ``psutil`` are absent."""
    sysconf = getattr(os, "sysconf", None)
    if not callable(sysconf):
        return None
    try:
        page_size, phys_pages = int(sysconf("SC_PAGE_SIZE")), int(sysconf("SC_PHYS_PAGES"))
    except (OSError, ValueError):
        return None
    if page_size <= 0 or phys_pages <= 0:
        return None
    total = page_size * phys_pages
    try:
        avail_pages = int(sysconf("SC_AVPHYS_PAGES"))
        avail = max(0, min(total, page_size * avail_pages)) if avail_pages >= 0 else total
    except (OSError, ValueError):
        avail = total
    return total, avail


def _read_host_memory(proc_meminfo_path: Path) -> Tuple[int, int]:
    """Read host ``(total_ram_bytes, available_ram_bytes)`` preferring Linux ``/proc/meminfo``."""
    meminfo = _read_proc_meminfo(proc_meminfo_path)
    if meminfo is not None:
        return meminfo
    psutil_mod = _import_psutil()
    if psutil_mod is not None:
        try:
            vm = psutil_mod.virtual_memory()
            return max(0, int(vm.total)), max(0, int(vm.available))
        except Exception:
            pass
    return _read_posix_sysconf_memory() or (0, 0)


def _list_sysfs_cpu_ids(sysfs_cpu_root: Path) -> List[int]:
    if not sysfs_cpu_root.is_dir():
        return []
    try:
        return sorted(int(e.name[3:]) for e in sysfs_cpu_root.iterdir() if e.name.startswith("cpu") and e.name[3:].isdigit())
    except OSError:
        return []


def detect_hardware_profile(
    *,
    sysfs_cpu_root: Union[str, os.PathLike[str]] = "/sys/devices/system/cpu",
    cgroup_root: Union[str, os.PathLike[str]] = "/sys/fs/cgroup",
    proc_cgroup_path: Union[str, os.PathLike[str]] = "/proc/self/cgroup",
    proc_meminfo_path: Union[str, os.PathLike[str]] = "/proc/meminfo",
) -> HardwareProfile:
    """Detect effective CPU affinity, physical cores, cgroup quotas, and available RAM."""
    sysfs_root = Path(sysfs_cpu_root)
    cg_root, proc_cg, proc_meminfo = Path(cgroup_root), Path(proc_cgroup_path), Path(proc_meminfo_path)

    affinity = _get_process_affinity()
    host_logical = os.cpu_count() or 1
    cpu_ids = affinity if affinity is not None else _list_sysfs_cpu_ids(sysfs_root)
    physical_from_sysfs = _count_physical_cpus_from_sysfs(cpu_ids, sysfs_root) if cpu_ids else None

    if affinity is not None:
        logical_cpus = len(affinity)
    else:
        logical_cpus = max(1, int(host_logical))

    if physical_from_sysfs is not None:
        physical_cpus = physical_from_sysfs if affinity is not None else min(physical_from_sysfs, logical_cpus)
    else:
        psutil_mod = _import_psutil()
        p_logical, p_physical = host_logical, None
        if psutil_mod is not None:
            try:
                p_logical = int(psutil_mod.cpu_count(logical=True) or host_logical)
                raw_phys = psutil_mod.cpu_count(logical=False)
                p_physical = int(raw_phys) if raw_phys is not None else None
            except Exception:
                pass
        if affinity is None:
            logical_cpus = max(1, p_logical)
        if p_physical is not None and p_physical > 0:
            physical_cpus = p_physical if (affinity is not None and logical_cpus == p_logical) else min(p_physical, logical_cpus)
        else:
            physical_cpus = logical_cpus

    logical_cpus = max(1, int(logical_cpus))
    physical_cpus = max(1, min(int(physical_cpus), logical_cpus))

    cgroup_cpu_quota = _read_cgroup_cpu_quota(cg_root, proc_cg)
    effective_physical = min(float(physical_cpus), cgroup_cpu_quota) if cgroup_cpu_quota is not None else float(physical_cpus)

    host_total_ram, host_avail_ram = _read_host_memory(proc_meminfo)
    cgroup_mem_limit, cgroup_mem_avail = _read_cgroup_memory(cg_root, proc_cg, host_total_ram)
    available_ram = max(0, int(min(host_avail_ram, cgroup_mem_avail) if cgroup_mem_avail is not None else host_avail_ram))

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


def _parse_int_or_auto(
    value: Optional[Union[int, str]],
    *,
    min_val: int,
    name: str,
    env_var: Optional[str] = None,
) -> Optional[int]:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {min_val}, 'auto', or None; got bool {value!r}")
    if isinstance(value, int):
        if value < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {value}")
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key == "auto":
            return None
        try:
            parsed = int(key)
        except ValueError as exc:
            raise ValueError(f"Invalid {name}={value!r}; expected integer >= {min_val}, 'auto', or None.") from exc
        if parsed < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {parsed}")
        return parsed
    if value is not None:
        raise ValueError(f"Invalid {name} type {type(value).__name__}: {value!r}; expected int, 'auto', or None.")
    if env_var:
        raw_env = os.environ.get(env_var)
        if raw_env is not None:
            env_key = raw_env.strip().lower()
            if env_key and env_key != "auto":
                try:
                    parsed_env = int(env_key)
                except ValueError as exc:
                    raise ValueError(f"Invalid {env_var}={raw_env!r}; expected integer >= {min_val} or 'auto'.") from exc
                if parsed_env < min_val:
                    raise ValueError(f"{env_var} must be >= {min_val}, got {parsed_env}")
                return parsed_env
    return None


def _parse_manual_workers(
    max_workers: Optional[Union[int, str]],
    *,
    respect_env_override: bool,
) -> Optional[int]:
    """Return explicit manual worker count, or ``None`` when hardware auto-tuning should run."""
    return _parse_int_or_auto(
        max_workers,
        min_val=1,
        name="max_workers",
        env_var="NUPLAN_MAX_WORKERS" if respect_env_override else None,
    )


def _compute_ram_ceiling(
    hw: HardwareProfile,
    per_worker_gib: float,
    ram_headroom_fraction: float,
    min_ram_headroom_gib: float,
) -> int:
    headroom_bytes = max(int(hw.available_ram_bytes * ram_headroom_fraction), int(min_ram_headroom_gib * _GIB))
    usable_ram_bytes = max(0, hw.available_ram_bytes - headroom_bytes)
    return max(1, int(usable_ram_bytes // max(1, int(per_worker_gib * _GIB))))


def _validate_ram_and_util(
    cpu_fraction: float,
    max_auto_workers: Optional[int],
    ram_headroom_fraction: float,
    min_ram_headroom_gib: float,
    ram_per_worker_gib: Optional[float],
    frac_name: str = "cpu_utilization",
) -> None:
    if not (0.0 < cpu_fraction <= 1.0):
        raise ValueError(f"{frac_name} must be in (0, 1], got {cpu_fraction}")
    if max_auto_workers is not None and (isinstance(max_auto_workers, bool) or not isinstance(max_auto_workers, int) or max_auto_workers < 1):
        raise ValueError(f"max_auto_workers must be a positive integer or None, got {max_auto_workers!r}")
    if not (0.0 <= ram_headroom_fraction < 1.0):
        raise ValueError(f"ram_headroom_fraction must be in [0, 1), got {ram_headroom_fraction}")
    if min_ram_headroom_gib < 0.0:
        raise ValueError(f"min_ram_headroom_gib must be >= 0, got {min_ram_headroom_gib}")
    if ram_per_worker_gib is not None and ram_per_worker_gib <= 0.0:
        raise ValueError(f"ram_per_worker_gib must be > 0, got {ram_per_worker_gib}")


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
    raise ValueError(f"Invalid use_process_pool={use_process_pool!r}; expected bool or 'auto'/'process'/'thread'.")


def recommend_worker_plan(
    *,
    max_workers: Optional[Union[int, str]] = None,
    use_process_pool: Union[bool, str] = "auto",
    workload: str = "cpu",
    city_grouped: Optional[bool] = None,
    mp_start_method: Optional[str] = "auto",
    single_thread_blas: Optional[bool] = None,
    cpu_utilization: float = DEFAULT_CPU_UTILIZATION,
    max_auto_workers: Optional[int] = DEFAULT_MAX_AUTO_WORKERS,
    ram_per_worker_gib: Optional[float] = None,
    ram_headroom_fraction: float = DEFAULT_RAM_HEADROOM_FRACTION,
    min_ram_headroom_gib: float = DEFAULT_MIN_RAM_HEADROOM_GIB,
    profile: Optional[HardwareProfile] = None,
    respect_env_override: bool = True,
) -> WorkerPlan:
    """Compute a conservative hardware-adaptive worker plan while honoring manual overrides."""
    workload_key = workload.strip().lower()
    if workload_key not in ("cpu", "io"):
        raise ValueError(f"Invalid workload={workload!r}; expected 'cpu' or 'io'.")
    _validate_ram_and_util(
        cpu_utilization, max_auto_workers, ram_headroom_fraction, min_ram_headroom_gib, ram_per_worker_gib
    )

    hw = profile if profile is not None else detect_hardware_profile()
    manual_workers = _parse_manual_workers(max_workers, respect_env_override=respect_env_override)
    explicit_process_pool = _parse_use_process_pool(use_process_pool)
    provisional_process_pool = explicit_process_pool if explicit_process_pool is not None else (workload_key == "cpu")

    cpu_ceiling = max(1, int(math.floor(hw.effective_physical_cpus * cpu_utilization)))
    if ram_per_worker_gib is not None:
        per_worker_gib = ram_per_worker_gib
    elif not provisional_process_pool:
        per_worker_gib = DEFAULT_THREAD_RAM_PER_WORKER_GIB
    else:
        per_worker_gib = DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB if city_grouped is True else DEFAULT_PROCESS_RAM_PER_WORKER_GIB

    ram_ceiling = _compute_ram_ceiling(hw, per_worker_gib, ram_headroom_fraction, min_ram_headroom_gib)
    auto_workers = max(1, min(cpu_ceiling, ram_ceiling))
    if max_auto_workers is not None:
        auto_workers = max(1, min(auto_workers, max_auto_workers))
    final_workers = manual_workers if manual_workers is not None else auto_workers

    final_process_pool = explicit_process_pool if explicit_process_pool is not None else ((workload_key == "cpu") and (final_workers > 1))
    resolved_start_method = select_mp_start_method(mp_start_method) if final_process_pool else None
    resolved_blas = (final_workers > 1) if single_thread_blas is None else bool(single_thread_blas)
    resolved_city_grouped = bool(city_grouped) if city_grouped is not None else (workload_key == "cpu" and final_process_pool and final_workers > 1)

    return WorkerPlan(
        max_workers=final_workers,
        use_process_pool=final_process_pool,
        mp_start_method=resolved_start_method,
        single_thread_blas=resolved_blas,
        city_grouped=resolved_city_grouped,
        cpu_ceiling=cpu_ceiling,
        ram_ceiling=ram_ceiling,
        worker_env=dict(BLAS_SINGLE_THREAD_ENV) if resolved_blas else {},
        profile=hw,
        manual_max_workers=(manual_workers is not None),
    )


def resolve_native_cpp_threads(worker: Any, num_tasks: int, *, max_auto_threads: int = 64) -> int:
    """Resolve thread count for GIL-free in-process C++20 thread pools."""
    n_tasks = max(1, int(num_tasks))
    worker_threads = max(1, int(getattr(worker, "number_of_threads", 1)))
    if type(worker).__name__ == "Sequential" or worker_threads <= 1:
        return 1
    plan = getattr(worker, "worker_plan", None)
    if plan is not None and not getattr(plan, "manual_max_workers", True) and getattr(plan, "profile", None) is not None:
        phys = max(1, int(math.floor(plan.profile.effective_physical_cpus)))
        return min(n_tasks, max_auto_threads, max(worker_threads, phys))
    return min(n_tasks, worker_threads)


def compute_conservative_workers(
    max_workers: Optional[Union[int, str]] = None,
    *,
    use_process_pool: Union[bool, str] = "auto",
    workload: str = "cpu",
    city_grouped: Optional[bool] = None,
    cpu_utilization: float = DEFAULT_CPU_UTILIZATION,
    max_auto_workers: Optional[int] = DEFAULT_MAX_AUTO_WORKERS,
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
        max_auto_workers=max_auto_workers,
        ram_per_worker_gib=ram_per_worker_gib,
        ram_headroom_fraction=ram_headroom_fraction,
        min_ram_headroom_gib=min_ram_headroom_gib,
        profile=profile,
        respect_env_override=respect_env_override,
    ).max_workers


def recommend_dataloader_workers(
    num_workers: Optional[Union[int, str]] = "auto",
    *,
    max_auto_workers: int = DEFAULT_MAX_DATALOADER_WORKERS,
    cpu_fraction: float = DEFAULT_DATALOADER_CPU_FRACTION,
    ram_per_worker_gib: float = DEFAULT_DATALOADER_RAM_PER_WORKER_GIB,
    ram_headroom_fraction: float = DEFAULT_RAM_HEADROOM_FRACTION,
    min_ram_headroom_gib: float = DEFAULT_MIN_RAM_HEADROOM_GIB,
    profile: Optional[HardwareProfile] = None,
) -> int:
    """Resolve PyTorch DataLoader ``num_workers`` with conservative CPU/RAM capping."""
    manual = _parse_int_or_auto(num_workers, min_val=0, name="num_workers")
    if manual is not None:
        return manual
    if max_auto_workers is None:
        raise ValueError("max_auto_workers must be a positive integer, got None")
    _validate_ram_and_util(
        cpu_fraction, max_auto_workers, ram_headroom_fraction, min_ram_headroom_gib, ram_per_worker_gib, frac_name="cpu_fraction"
    )
    hw = profile if profile is not None else detect_hardware_profile()
    cpu_cap = min(max_auto_workers, max(1, int(hw.effective_physical_cpus * cpu_fraction)))
    ram_cap = _compute_ram_ceiling(hw, ram_per_worker_gib, ram_headroom_fraction, min_ram_headroom_gib)
    return max(1, min(cpu_cap, ram_cap))


def apply_blas_threads_env(num_threads: int = 1, *, force: bool = False) -> Dict[str, str]:
    """Configure BLAS/OpenMP/PyTorch CPU thread counts inside worker processes.

    When ``force=False`` (default), uses ``os.environ.setdefault`` so any user-provided
    manual environment override (e.g. ``OMP_NUM_THREADS=2``) is preserved.
    """
    n_thr = max(1, int(num_threads))
    n_str = str(n_thr)
    applied: Dict[str, str] = {}
    for key in BLAS_SINGLE_THREAD_ENV:
        if force:
            os.environ[key] = n_str
            applied[key] = n_str
        else:
            applied[key] = os.environ.setdefault(key, n_str)

    if force or applied.get("OMP_NUM_THREADS") == n_str:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            set_num_threads = getattr(torch_mod, "set_num_threads", None)
            if callable(set_num_threads):
                try:
                    set_num_threads(n_thr)
                except Exception:
                    pass
    return applied


def apply_single_thread_blas_env(*, force: bool = False) -> Dict[str, str]:
    """Pin BLAS/OpenMP thread environment variables to 1 inside worker processes.

    When ``force=False`` (default), uses ``os.environ.setdefault`` so any user-provided
    manual environment override (e.g. ``OMP_NUM_THREADS=2``) is preserved.
    """
    return apply_blas_threads_env(1, force=force)


@contextmanager
def temporary_blas_threads_env(num_threads: Optional[int]) -> Iterator[None]:
    """Temporarily default BLAS/OpenMP env vars around process ``spawn``, preserving user overrides.

    Setting BLAS/OpenMP vars in the parent environment around ``spawn`` guarantees child
    processes inherit the thread budget from ``exec()`` byte 0 — even when ``sitecustomize.py``
    or a ``.pth`` hook imports ``numpy``/OpenBLAS before the pool initializer executes.
    """
    if num_threads is None:
        yield
        return
    thr_str = str(max(1, int(num_threads)))
    orig = {k: os.environ.get(k) for k in BLAS_SINGLE_THREAD_ENV}
    try:
        for k in BLAS_SINGLE_THREAD_ENV:
            os.environ.setdefault(k, thr_str)
        yield
    finally:
        for k, prev in orig.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def init_worker_process(single_thread_blas: bool = True, *, cpu_threads: Optional[int] = None) -> None:
    """Top-level picklable initializer for ``ProcessPoolExecutor`` workers."""
    if cpu_threads is not None:
        apply_blas_threads_env(int(cpu_threads), force=False)
    elif single_thread_blas:
        apply_single_thread_blas_env(force=False)


def init_gpu_spawn_worker(
    single_thread_blas: bool,
    gpu_tok: Optional[str],
    cpu_threads: Optional[int] = None,
) -> None:
    """Spawned GPU worker initializer defined in stdlib-only ``hardware.py``.

    Living in ``hardware.py`` (which imports neither ``numpy`` nor ``torch``) ensures
    ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` / ``MKL_NUM_THREADS`` and
    ``CUDA_VISIBLE_DEVICES`` are configured BEFORE any child task imports ``numpy``
    or ``torch``, preventing OpenBLAS from spawning an unbounded thread pool at import time.
    """
    if gpu_tok is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_tok)
    if cpu_threads is not None:
        init_worker_process(single_thread_blas=False, cpu_threads=max(1, int(cpu_threads)))
    else:
        init_worker_process(single_thread_blas)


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
    """Allocate ``max_workers`` across cities to minimize the maximum items-per-worker load.

    Uses exact min-max load apportionment (minimizing ``max_c (city_counts[c] / alloc[c])``)
    so dominant cities are never starved by small cities' fractional remainders.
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
    if budget >= total_items:
        return dict(positive)

    num_cities = len(positive)
    if budget >= num_cities:
        alloc = {city: 1 for city in positive}
        remaining = budget - num_cities
        # Closed-form strict lower-bound passes keep runtime O(K log K) even for huge budgets.
        while remaining > num_cities:
            uncapped = [city for city, cnt in positive.items() if alloc[city] < cnt]
            if not uncapped:
                break
            uncapped_total = sum(positive[city] for city in uncapped)
            avail_slots = sum(alloc[city] for city in uncapped) + remaining - len(uncapped)
            if avail_slots <= 0:
                break
            progressed = False
            for city in uncapped:
                lb = min(positive[city], max(1, (avail_slots * positive[city]) // uncapped_total - 1))
                if lb > alloc[city]:
                    delta = min(remaining, lb - alloc[city])
                    alloc[city] += delta
                    remaining -= delta
                    progressed = True
            if not progressed:
                break
    else:
        alloc = {city: 0 for city in positive}
        remaining = budget

    heap: List[Tuple[float, int, str]] = []
    for city, cnt in positive.items():
        if alloc[city] < cnt:
            prio = float("-inf") if alloc[city] == 0 else -(cnt / alloc[city])
            heapq.heappush(heap, (prio, -cnt, city))

    while remaining > 0 and heap:
        _, _, city = heapq.heappop(heap)
        alloc[city] += 1
        remaining -= 1
        cnt = positive[city]
        if alloc[city] < cnt:
            heapq.heappush(heap, (-(cnt / alloc[city]), -cnt, city))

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
    max_chunk_size: Optional[int] = None,
) -> List[List[Tuple[int, T]]]:
    """Partition ``items`` into bounded, homogeneous single-city chunks sized for ``max_workers``.

    Each returned chunk contains ``(original_index, item)`` pairs from a single city so
    multi-worker runs preserve single-city GPKG map locality while allowing exact input-order
    reconstruction (0.0 numerical diff).

    To prevent skewed-city stragglers (for example when one city holds >65% of scenarios at
    low worker counts), every city bucket is subdivided into wave-aligned city-local sub-chunks
    bounded by ``min(max_chunk_size, ceil(len(items) / max_workers))`` (default cap
    ``DEFAULT_MAX_CITY_CHUNK_SIZE = 12``) so workers that finish small cities immediately steal
    remaining sub-chunks from the dominant city.
    """
    if max_chunk_size is not None:
        if isinstance(max_chunk_size, bool) or not isinstance(max_chunk_size, int) or max_chunk_size < 1:
            raise ValueError(f"max_chunk_size must be a positive integer or None, got {max_chunk_size!r}")
    if not items:
        return []

    w = max(1, int(max_workers))
    cap = DEFAULT_MAX_CITY_CHUNK_SIZE if max_chunk_size is None else max_chunk_size
    groups = group_by_city(items, key=key)
    counts = {city: len(entries) for city, entries in groups.items()}
    total_items = len(items)

    ideal_per_worker = max(1, math.ceil(total_items / w))
    max_allowed = min(cap, ideal_per_worker)
    min_chunks_needed = sum(math.ceil(cnt / max_allowed) for cnt in counts.values())
    waves = max(1, math.ceil(min_chunks_needed / w))
    target_chunks = min(total_items, max(min_chunks_needed, waves * w))
    alloc = allocate_city_workers(counts, max_workers=target_chunks)

    chunks: List[List[Tuple[int, T]]] = []
    # Emit largest cities first (LPT) and round-robin stride entries across each city's chunks
    # so heavy scenario types never cluster onto a single straggler worker while preserving
    # single-city map locality and exact original-index reconstruction.
    for city, entries in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        n = len(entries)
        n_chunks = max(1, min(n, alloc.get(city, 0) or 1))
        if n_chunks == 1:
            chunks.append(list(entries))
        else:
            for i in range(n_chunks):
                chunks.append(entries[i::n_chunks])
    return chunks


__all__ = [
    "BLAS_SINGLE_THREAD_ENV",
    "DEFAULT_CITY_GROUPED_RAM_PER_WORKER_GIB",
    "DEFAULT_CPU_UTILIZATION",
    "DEFAULT_DATALOADER_CPU_FRACTION",
    "DEFAULT_DATALOADER_RAM_PER_WORKER_GIB",
    "DEFAULT_MAX_AUTO_WORKERS",
    "DEFAULT_MAX_CITY_CHUNK_SIZE",
    "DEFAULT_MAX_DATALOADER_WORKERS",
    "DEFAULT_MIN_RAM_HEADROOM_GIB",
    "DEFAULT_PROCESS_RAM_PER_WORKER_GIB",
    "DEFAULT_RAM_HEADROOM_FRACTION",
    "DEFAULT_THREAD_RAM_PER_WORKER_GIB",
    "HardwareProfile",
    "WorkerPlan",
    "allocate_city_workers",
    "apply_blas_threads_env",
    "apply_single_thread_blas_env",
    "city_grouped_chunks",
    "compute_conservative_workers",
    "detect_hardware_profile",
    "extract_city_key",
    "group_by_city",
    "init_gpu_spawn_worker",
    "init_worker_process",
    "parse_cpu_list",
    "recommend_dataloader_workers",
    "recommend_worker_plan",
    "resolve_native_cpp_threads",
    "select_mp_start_method",
    "temporary_blas_threads_env",
]
