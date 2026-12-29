"""Process-local, disk-validated in-memory handoff between fast simulation engines and main callbacks.

Provides two strictly scoped, zero-cross-run-caching handoff channels:

1. ``MetricFileCallback`` handoff (``metric_file_handoff_context``):
   Activated ONLY by ``run_runners`` when ``multi_main_callback`` includes a local
   ``MetricFileCallback(delete_scenario_metric_files=True)``. Fast executors can check
   ``is_metric_file_handoff_active(metric_dir)`` and submit columnar PyArrow tables or
   record lists via ``submit_metric_file_tables`` / ``submit_metric_file_records``, avoiding
   redundant ``*.pickle.temp`` disk writes that ``MetricFileCallback`` would immediately delete.
   Outside ``run_runners`` (e.g., standalone ``execute_runners`` unit tests or when
   ``delete_scenario_metric_files=False``), the context is inactive and callers write normal
   ``*.pickle.temp`` files to disk.

2. ``MetricAggregatorCallback`` handoff (``publish_written_metric_parquets``):
   After ``MetricFileCallback`` writes every exact ``<metric>.parquet`` file to disk, it records
   each written file's ``(resolved_path, st_mtime_ns, st_size)`` along with the lightweight
   projected DataFrame. ``MetricAggregatorCallback`` validates the exact on-disk file set and
   ``(mtime_ns, size)`` stamps before reusing any in-memory DataFrame; any disk mutation, extra
   file, or missing file transparently falls back to reading parquet files from disk.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

_LOCK = threading.Lock()
# Keyed by (pid, resolved_dir) so os.fork() child processes never inherit parent handoff state
# and silently drop metrics into private child memory instead of writing to disk.
_ACTIVE_HANDOFF_DIRS: Dict[Tuple[int, str], int] = {}
_ACTIVE_PARQUET_OUT_DIRS: Dict[Tuple[int, str], int] = {}
_PENDING_PA_TABLES: Dict[Tuple[int, str], Dict[str, List[Any]]] = {}
_PENDING_RECORDS: Dict[Tuple[int, str], List[List[Dict[str, Any]]]] = {}
# Map resolved_output_dir -> (pid, {resolved_file_path: (mtime_ns, size, metric_name, projected_df_or_pa_table)})
_WRITTEN_PARQUETS: Dict[str, Tuple[int, Dict[str, Tuple[int, int, str, Any]]]] = {}

PROJECTED_AGG_COLUMNS: Tuple[str, ...] = (
    "metric_statistics_name",
    "scenario_name",
    "scenario_type",
    "log_name",
    "planner_name",
    "metric_score",
)


def _norm_dir(path: Path | str) -> str:
    return os.path.realpath(os.fspath(path))


@contextmanager
def metric_file_handoff_context(
    metric_dirs: Iterable[Path | str],
    parquet_output_dirs: Iterable[Path | str] = (),
) -> Iterator[None]:
    """Enable scoped in-memory metric handoff for ``metric_dirs`` and ``parquet_output_dirs`` during one run."""
    normed = sorted({_norm_dir(d) for d in metric_dirs})
    normed_out = sorted({_norm_dir(d) for d in parquet_output_dirs})
    if not normed and not normed_out:
        yield
        return
    pid = os.getpid()
    with _LOCK:
        for d in normed:
            pk = (pid, d)
            _ACTIVE_HANDOFF_DIRS[pk] = _ACTIVE_HANDOFF_DIRS.get(pk, 0) + 1
        for d in normed_out:
            pk = (pid, d)
            _ACTIVE_PARQUET_OUT_DIRS[pk] = _ACTIVE_PARQUET_OUT_DIRS.get(pk, 0) + 1
    try:
        yield
    finally:
        with _LOCK:
            for d in normed:
                pk = (pid, d)
                cnt = _ACTIVE_HANDOFF_DIRS.get(pk, 0) - 1
                if cnt <= 0:
                    _ACTIVE_HANDOFF_DIRS.pop(pk, None)
                    _PENDING_PA_TABLES.pop(pk, None)
                    _PENDING_RECORDS.pop(pk, None)
                else:
                    _ACTIVE_HANDOFF_DIRS[pk] = cnt
            for d in normed_out:
                pk = (pid, d)
                cnt = _ACTIVE_PARQUET_OUT_DIRS.get(pk, 0) - 1
                if cnt <= 0:
                    _ACTIVE_PARQUET_OUT_DIRS.pop(pk, None)
                    _WRITTEN_PARQUETS.pop(d, None)
                else:
                    _ACTIVE_PARQUET_OUT_DIRS[pk] = cnt


def is_parquet_handoff_active(output_dir: Path | str) -> bool:
    """Return True if ``output_dir`` is covered by an active ``MetricAggregatorCallback`` handoff context."""
    pk = (os.getpid(), _norm_dir(output_dir))
    with _LOCK:
        return _ACTIVE_PARQUET_OUT_DIRS.get(pk, 0) > 0


def is_metric_file_handoff_active(metric_dir: Path | str) -> bool:
    """Return True if ``metric_dir`` is currently covered by an active ``MetricFileCallback`` handoff."""
    pk = (os.getpid(), _norm_dir(metric_dir))
    with _LOCK:
        return _ACTIVE_HANDOFF_DIRS.get(pk, 0) > 0


def submit_metric_file_tables(metric_dir: Path | str, tables_by_metric_name: Dict[str, Any]) -> bool:
    """Submit ready-to-write PyArrow ``Table`` objects for ``MetricFileCallback`` to persist to parquet."""
    pk = (os.getpid(), _norm_dir(metric_dir))
    with _LOCK:
        if _ACTIVE_HANDOFF_DIRS.get(pk, 0) <= 0:
            return False
        bucket = _PENDING_PA_TABLES.setdefault(pk, {})
        for name, tbl in tables_by_metric_name.items():
            bucket.setdefault(name, []).append(tbl)
        return True


def submit_metric_file_records(metric_dir: Path | str, records_batches: List[List[Dict[str, Any]]]) -> bool:
    """Submit per-scenario metric record lists for ``MetricFileCallback`` to aggregate and persist."""
    pk = (os.getpid(), _norm_dir(metric_dir))
    with _LOCK:
        if _ACTIVE_HANDOFF_DIRS.get(pk, 0) <= 0:
            return False
        _PENDING_RECORDS.setdefault(pk, []).extend(records_batches)
        return True


def consume_pending_metric_handoff(
    metric_dir: Path | str,
) -> Tuple[Dict[str, List[Any]], List[List[Dict[str, Any]]]]:
    """Pop all pending in-memory PyArrow tables and record batches submitted for ``metric_dir``."""
    pk = (os.getpid(), _norm_dir(metric_dir))
    with _LOCK:
        tables = _PENDING_PA_TABLES.pop(pk, {})
        records = _PENDING_RECORDS.pop(pk, [])
    return tables, records


def publish_written_metric_parquets(
    output_dir: Path | str,
    entries: Dict[str, Tuple[int, int, str, Any]],
) -> None:
    """Publish ``{resolved_parquet_path: (mtime_ns, size, metric_name, projected_df_or_pa_table)}`` if active."""
    key = _norm_dir(output_dir)
    pid = os.getpid()
    pk = (pid, key)
    with _LOCK:
        if _ACTIVE_PARQUET_OUT_DIRS.get(pk, 0) <= 0:
            return
        _WRITTEN_PARQUETS[key] = (pid, dict(entries))


def clear_written_metric_parquets(output_dir: Optional[Path | str] = None) -> None:
    """Clear published in-memory parquet projection entries."""
    with _LOCK:
        if output_dir is None:
            _WRITTEN_PARQUETS.clear()
        else:
            _WRITTEN_PARQUETS.pop(_norm_dir(output_dir), None)


def lookup_written_metric_parquets(
    metric_save_path: Path | str,
    challenge_files: Sequence[Path],
    projected_columns: Optional[Sequence[str]],
    *,
    as_arrow: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return validated projected DataFrames (or PyArrow Tables if ``as_arrow=True``) if stamps match 100%.

    Returns ``None`` on any cache miss, extra/untracked file, column mismatch, or file modification
    so ``MetricAggregatorCallback`` falls back cleanly to reading parquet files from disk.
    """
    if not challenge_files or projected_columns is None:
        return None
    req_cols: Set[str] = set(projected_columns)
    if not req_cols.issubset(PROJECTED_AGG_COLUMNS):
        return None

    key = _norm_dir(metric_save_path)
    pid = os.getpid()
    with _LOCK:
        rec = _WRITTEN_PARQUETS.get(key)
    if rec is None or rec[0] != pid:
        return None
    stamped_map = rec[1]
    if not stamped_map:
        return None

    result: Dict[str, Any] = {}
    for file_path in challenge_files:
        norm_file = os.path.realpath(os.fspath(file_path))
        entry = stamped_map.get(norm_file)
        if entry is None:
            return None
        exp_mtime, exp_size, metric_name, proj_obj = entry
        try:
            st = os.stat(norm_file)
        except OSError:
            return None
        if st.st_mtime_ns != exp_mtime or st.st_size != exp_size:
            return None
        is_pa = hasattr(proj_obj, "column_names") and not hasattr(proj_obj, "iloc")
        if is_pa:
            if not req_cols.issubset(proj_obj.column_names):
                return None
            result[metric_name] = proj_obj if as_arrow else proj_obj.to_pandas()
        else:
            if as_arrow:
                return None
            if not req_cols.issubset(proj_obj.columns):
                return None
            result[metric_name] = proj_obj
    return result


__all__ = [
    "PROJECTED_AGG_COLUMNS",
    "clear_written_metric_parquets",
    "consume_pending_metric_handoff",
    "is_metric_file_handoff_active",
    "is_parquet_handoff_active",
    "lookup_written_metric_parquets",
    "metric_file_handoff_context",
    "publish_written_metric_parquets",
    "submit_metric_file_records",
    "submit_metric_file_tables",
]
