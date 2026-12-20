"""Cached read-only SQLite connection pool and bulk scenario queries."""

from __future__ import annotations

import math
import os
import sqlite3
import threading
import weakref
from collections import OrderedDict
from typing import Any, Dict, FrozenSet, Generator, Iterable, List, Optional, Tuple
from urllib.parse import quote

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled, is_math_exact_mode
from nuplan._fast.exact_math import exact_quaternion_yaw
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw as get_fast_sim_cpp
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObject
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES, TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.geometry.quaternion import Quaternion
from nuplan.common.maps.maps_datatypes import TrafficLightStatusData, TrafficLightStatusType
from nuplan.common.utils.helpers import get_unique_incremental_track_id
from nuplan.database.utils.label.utils import local2agent_type, raw_mapping

_RO_CONN_CACHE_MAX = 8
# Main-thread connection pool (kept as module-level dict for backward compatibility).
_RO_CONN_CACHE: OrderedDict[str, sqlite3.Connection] = OrderedDict()
_FileIdent = Tuple[
    int,
    int,
    int,
    int,
    bytes,
    Optional[Tuple[int, int, int, bytes]],
    Optional[Tuple[int, int, int]],
    Optional[bytes],
]
_RO_CONN_IDENT_CACHE: Dict[str, _FileIdent] = {}
_RO_CONN_GUARDS: Dict[str, "_GuardedRoConn"] = {}
_RO_CACHE_LOCK = threading.Lock()
_META_CACHE_LOCK = threading.Lock()
_PARSED_FRAME_CACHE_MAX = 64
_PARSED_FRAME_CACHE: OrderedDict[Tuple[str, _FileIdent, str], Tuple[TrackedObject, ...]] = OrderedDict()
_PARSED_FRAME_CACHE_STATE: List[int] = [-1, -1, -1]  # [epoch, tid_size, tid_misses]
_DB_STATIC_META_CACHE_MAX = 32
_DB_STATIC_META_CACHE: OrderedDict[
    str, Tuple[_FileIdent, Tuple[Dict[bytes, str], Dict[bytes, int], Dict[str, bytes]]]
] = OrderedDict()


def _read_head(path: str, n: int) -> bytes:
    try:
        with open(path, "rb") as f:
            return f.read(n)
    except OSError:
        return b""


def _file_identity(path: str) -> Optional[_FileIdent]:
    """Return file identity including SQLite header change counter and active sidecars, or ``None``."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    hdr = _read_head(path, 100)
    hdr_fp = hdr[24:44] + hdr[92:96] if len(hdr) >= 96 else hdr
    try:
        wst = os.stat(path + "-wal")
        wal_id: Optional[Tuple[int, int, int, bytes]] = (
            wst.st_ino,
            wst.st_size,
            wst.st_mtime_ns,
            _read_head(path + "-wal", 32),
        )
    except OSError:
        wal_id = None
    try:
        jst = os.stat(path + "-journal")
        jrn_id: Optional[Tuple[int, int, int]] = (jst.st_ino, jst.st_size, jst.st_mtime_ns)
    except OSError:
        jrn_id = None
    shm_fp: Optional[bytes] = None
    if wal_id is not None:
        shm_bytes = _read_head(path + "-shm", 48)
        if shm_bytes:
            shm_fp = shm_bytes
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, hdr_fp, wal_id, jrn_id, shm_fp)


def build_sqlite_ro_uri(
    path_on_disk: str,
    *,
    immutable: bool = False,
    _is_windows: Optional[bool] = None,
) -> str:
    """Build a cross-platform SQLite ``file:`` URI for read-only opening.

    Safely percent-encodes ``%``, ``?``, ``#``, and other reserved characters, collapses POSIX
    leading ``//`` so SQLite never misinterprets the first directory as a URI authority, and
    handles Windows drive paths, ``\\\\?\\`` extended-length paths, and UNC shares.
    """
    is_win = (os.name == "nt") if _is_windows is None else _is_windows
    query = "mode=ro&immutable=1" if immutable else "mode=ro"
    if is_win:
        p = path_on_disk
        if p.startswith("\\\\?\\UNC\\") or p.startswith("\\\\?\\unc\\"):
            p = "\\\\" + p[8:]
        elif p.startswith("\\\\?\\"):
            p = p[4:]
        if _is_windows is None:
            p = os.path.abspath(p)
        p_slash = p.replace("\\", "/")
        if p_slash.startswith("//"):
            # Windows UNC share: //server/share/path -> file:////server/share/path
            # Standard SQLite (without SQLITE_ALLOW_URI_AUTHORITY) rejects non-empty authorities
            # like file://server/share/... with "invalid uri authority"; 4 slashes encode an empty
            # authority followed by the UNC path //server/share/... per sqlite3ParseUri.
            rest = p_slash.lstrip("/")
            return f"file:////{quote(rest, safe='/')}?{query}"
        if not p_slash.startswith("/"):
            p_slash = "/" + p_slash
        encoded = quote(p_slash, safe="/:")
        return f"file://{encoded}?{query}"

    p = path_on_disk if _is_windows is not None else os.path.abspath(path_on_disk)
    if p.startswith("//"):
        p = "/" + p.lstrip("/")
    encoded = quote(p, safe="/")
    return f"file:{encoded}?{query}"


def connect_sqlite_ro(
    path_on_disk: str,
    *,
    immutable: bool = False,
    check_same_thread: bool = True,
) -> sqlite3.Connection:
    """Open an existing SQLite database read-only with cross-platform URI encoding and safe fallbacks."""
    abs_path = os.path.abspath(path_on_disk)
    if not os.path.isfile(abs_path):
        raise sqlite3.OperationalError(f"Database file does not exist: {abs_path}")
    if immutable:
        try:
            return sqlite3.connect(
                build_sqlite_ro_uri(abs_path, immutable=True),
                uri=True,
                check_same_thread=check_same_thread,
            )
        except sqlite3.OperationalError:
            pass
    try:
        conn = sqlite3.connect(
            build_sqlite_ro_uri(abs_path, immutable=False),
            uri=True,
            check_same_thread=check_same_thread,
        )
        conn.execute("PRAGMA query_only=ON;")
        return conn
    except sqlite3.OperationalError:
        if not os.path.isfile(abs_path):
            raise
        conn = sqlite3.connect(abs_path, check_same_thread=check_same_thread)
        conn.execute("PRAGMA query_only=ON;")
        return conn


class _GuardedRoConn:
    """Per-connection lock serializing SQLite queries against cross-thread close()."""

    __slots__ = ("conn", "lock", "_closed")

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.lock = threading.Lock()
        self._closed = False

    def close(self) -> None:
        with self.lock:
            if not self._closed:
                self._closed = True
                try:
                    self.conn.close()
                except sqlite3.Error:
                    pass


class _ThreadConnPool:
    """Per-thread bounded LRU SQLite read-only connection pool that closes FDs on thread exit."""

    def __init__(self) -> None:
        self.cache: OrderedDict[str, sqlite3.Connection] = OrderedDict()
        self.ident_cache: Dict[str, _FileIdent] = {}
        self.guards: Dict[str, _GuardedRoConn] = {}
        self.lock = threading.Lock()

    def clear(self) -> None:
        to_close: List[_GuardedRoConn] = []
        raw_to_close: List[sqlite3.Connection] = []
        with self.lock:
            self.ident_cache.clear()
            while self.cache:
                path, conn = self.cache.popitem(last=False)
                guard = self.guards.pop(path, None)
                if guard is not None:
                    to_close.append(guard)
                else:
                    raw_to_close.append(conn)
            to_close.extend(self.guards.values())
            self.guards.clear()
        for guard in to_close:
            guard.close()
        for conn in raw_to_close:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def __del__(self) -> None:
        try:
            self.clear()
        except Exception:
            pass


_WORKER_TLS = threading.local()
_WORKER_CONN_POOLS: "weakref.WeakSet[_ThreadConnPool]" = weakref.WeakSet()
_HEX_CACHE_TLS = threading.local()

_CATEGORY_TO_TRACKED_TYPE: Dict[str, TrackedObjectType] = {
    cat: TrackedObjectType[local2agent_type[local_label]]
    for cat, local_label in raw_mapping["global2local"].items()
    if local_label in local2agent_type
}
_CATEGORY_TO_TYPE_AND_IS_AGENT: Dict[str, Tuple[TrackedObjectType, bool]] = {
    cat: (tot, tot in AGENT_TYPES) for cat, tot in _CATEGORY_TO_TRACKED_TYPE.items()
}
_ALLOWED_CATS_CACHE: Dict[Tuple[int, ...], FrozenSet[str]] = {}

_AGENT_NEW = Agent.__new__
_STATIC_NEW = StaticObject.__new__
_BOX_NEW = OrientedBox.__new__
_META_NEW = SceneObjectMetadata.__new__
_TL_NEW = TrafficLightStatusData.__new__
_TL_STATUS_MAP: Dict[str, TrafficLightStatusType] = {
    "green": TrafficLightStatusType.GREEN,
    "yellow": TrafficLightStatusType.YELLOW,
    "red": TrafficLightStatusType.RED,
}
_TL_STATUS_UNKNOWN = TrafficLightStatusType.UNKNOWN
_TL_STATUS_TUPLE = (
    TrafficLightStatusType.GREEN,
    TrafficLightStatusType.YELLOW,
    TrafficLightStatusType.RED,
    TrafficLightStatusType.UNKNOWN,
)
_OBJ_SETATTR = object.__setattr__
_SE2_CLS = StateSE2
_VEC2_CLS = StateVector2D
_TP_CLS = TimePoint
_NAN = math.nan


def _get_thread_ro_cache() -> Tuple[
    OrderedDict[str, sqlite3.Connection],
    Dict[str, _FileIdent],
    Dict[str, _GuardedRoConn],
    Optional[threading.Lock],
]:
    """Return the calling thread's isolated read-only SQLite connection cache, identity map, guards, and optional lock."""
    if threading.current_thread() is threading.main_thread():
        return _RO_CONN_CACHE, _RO_CONN_IDENT_CACHE, _RO_CONN_GUARDS, None
    pool: Optional[_ThreadConnPool] = getattr(_WORKER_TLS, "pool", None)
    if pool is None:
        pool = _ThreadConnPool()
        _WORKER_TLS.pool = pool
        with _RO_CACHE_LOCK:
            _WORKER_CONN_POOLS.add(pool)
    return pool.cache, pool.ident_cache, pool.guards, pool.lock


def _track_id_cache_state() -> Tuple[int, int, int]:
    """Return ``(epoch, currsize, misses)`` for ``get_unique_incremental_track_id``.

    Uses the monotonic ``_clear_epoch`` when available (jumps on every ``cache_clear()``),
    falling back to ``id - misses`` if replaced by a plain ``lru_cache``.
    """
    clear_epoch = getattr(get_unique_incremental_track_id, "_clear_epoch", None)
    ci = get_unique_incremental_track_id.cache_info()
    if clear_epoch is not None:
        return (int(clear_epoch), ci.currsize, ci.misses)
    tid_id = getattr(get_unique_incremental_track_id, "id", -1)
    return (int(tid_id) - ci.misses, ci.currsize, ci.misses)


def _get_hex_cache() -> Dict[bytes, str]:
    """Return thread-local immutable ``track_token_bytes -> hex_str`` cache (never caches mutable track_id)."""
    hex_cache: Optional[Dict[bytes, str]] = getattr(_HEX_CACHE_TLS, "cache", None)
    if hex_cache is None:
        hex_cache = {}
        _HEX_CACHE_TLS.cache = hex_cache
    elif len(hex_cache) > 65536:
        hex_cache.clear()
    return hex_cache


def clear_ro_connection_caches() -> None:
    """Close and clear all cached read-only SQLite connections and frame caches across threads."""
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        clear_c = getattr(cpp, "clear_sqlite_bridge_cache", None)
        if clear_c is not None:
            clear_c()
    with _META_CACHE_LOCK:
        _PARSED_FRAME_CACHE.clear()
        _PARSED_FRAME_CACHE_STATE[:] = [-1, -1, -1]
        _DB_STATIC_META_CACHE.clear()
    hex_cache = getattr(_HEX_CACHE_TLS, "cache", None)
    if hex_cache is not None:
        hex_cache.clear()
    main_guards: List[_GuardedRoConn] = []
    main_raw: List[sqlite3.Connection] = []
    with _RO_CACHE_LOCK:
        _RO_CONN_IDENT_CACHE.clear()
        while _RO_CONN_CACHE:
            path, conn = _RO_CONN_CACHE.popitem(last=False)
            guard = _RO_CONN_GUARDS.pop(path, None)
            if guard is not None:
                main_guards.append(guard)
            else:
                main_raw.append(conn)
        main_guards.extend(_RO_CONN_GUARDS.values())
        _RO_CONN_GUARDS.clear()
        worker_pools = list(_WORKER_CONN_POOLS)
    for guard in main_guards:
        guard.close()
    for conn in main_raw:
        try:
            conn.close()
        except sqlite3.Error:
            pass
    for pool in worker_pools:
        pool.clear()


def _open_cached_ro_guarded(db_file: str) -> Optional[_GuardedRoConn]:
    """Return a thread-local cached guarded read-only SQLite connection for an existing local DB file."""
    if not db_file or db_file == ":memory:" or db_file.startswith("file:") or not os.path.isfile(db_file):
        return None
    abs_path = os.path.abspath(db_file)
    ident = _file_identity(abs_path)
    if ident is None:
        return None
    cache, ident_cache, guards, pool_lock = _get_thread_ro_cache()
    lock = pool_lock if pool_lock is not None else _RO_CACHE_LOCK
    stale = False
    to_close: List[_GuardedRoConn] = []
    raw_to_close: List[sqlite3.Connection] = []
    with lock:
        conn = cache.get(abs_path)
        if conn is not None:
            if ident_cache.get(abs_path) == ident:
                guard = guards.get(abs_path)
                if guard is not None and not guard._closed:
                    cache.move_to_end(abs_path)
                    return guard
                if guard is None:
                    guard = _GuardedRoConn(conn)
                    guards[abs_path] = guard
                    cache.move_to_end(abs_path)
                    return guard
            # File on disk changed (in-place overwrite / replacement) or guard closed: replace stale handle.
            cache.pop(abs_path, None)
            ident_cache.pop(abs_path, None)
            old_guard = guards.pop(abs_path, None)
            stale = True
            if old_guard is not None:
                to_close.append(old_guard)
            else:
                raw_to_close.append(conn)
        has_sidecar = ident[5] is not None or ident[6] is not None
        # Each connection is strictly owned by a single thread's pool; check_same_thread=False
        # only allows cross-thread teardown in clear_ro_connection_caches() / GC without error,
        # serialized against concurrent queries via _GuardedRoConn.lock.
        # Use immutable=1 when no -wal/-journal sidecar exists (validated on every call via _file_identity)
        # to eliminate POSIX fcntl kernel lock contention across many concurrent read-only workers.
        conn = connect_sqlite_ro(abs_path, immutable=not has_sidecar, check_same_thread=False)
        conn.execute("PRAGMA cache_size=-8192;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        if not has_sidecar:
            conn.execute("PRAGMA mmap_size=268435456;")
        guard = _GuardedRoConn(conn)
        cache[abs_path] = conn
        ident_cache[abs_path] = ident
        guards[abs_path] = guard
        if len(cache) > _RO_CONN_CACHE_MAX:
            ev_path, evicted = cache.popitem(last=False)
            ident_cache.pop(ev_path, None)
            ev_guard = guards.pop(ev_path, None)
            if ev_guard is not None:
                to_close.append(ev_guard)
            else:
                raw_to_close.append(evicted)
    for g in to_close:
        g.close()
    for c in raw_to_close:
        try:
            c.close()
        except sqlite3.Error:
            pass
    if stale:
        with _META_CACHE_LOCK:
            _DB_STATIC_META_CACHE.pop(abs_path, None)
            for k in [k for k in _PARSED_FRAME_CACHE if k[0] == abs_path and k[1] != ident]:
                _PARSED_FRAME_CACHE.pop(k, None)
    return guard


def open_cached_ro_connection(db_file: str) -> Optional[sqlite3.Connection]:
    """Return a thread-local cached read-only immutable SQLite connection for an existing local DB file."""
    guard = _open_cached_ro_guarded(db_file)
    return guard.conn if guard is not None else None


def execute_many_tuples(query_text: str, query_parameters: Any, db_file: str) -> List[Tuple[Any, ...]]:
    """Read-only fetchall returning raw tuples using the cached connection when fast mode is active."""
    if is_fast_enabled():
        for _ in range(3):
            guard = _open_cached_ro_guarded(db_file)
            if guard is None:
                break
            with guard.lock:
                if guard._closed:
                    continue
                cursor = guard.conn.cursor()
                try:
                    cursor.execute(query_text, query_parameters)
                    return cursor.fetchall()
                finally:
                    cursor.close()
    connection = sqlite3.connect(db_file)
    cursor = connection.cursor()
    try:
        cursor.execute(query_text, query_parameters)
        return cursor.fetchall()
    finally:
        cursor.close()
        connection.close()


def fast_execute_many(
    query_text: str, query_parameters: Any, db_file: str
) -> Optional[Generator[sqlite3.Row, None, None]]:
    """Run ``execute_many`` via the cached read-only connection, or return ``None`` to fall back."""
    for _ in range(3):
        guard = _open_cached_ro_guarded(db_file)
        if guard is None:
            return None
        with guard.lock:
            if guard._closed:
                continue
            cursor = guard.conn.cursor()
            cursor.row_factory = sqlite3.Row
            try:
                cursor.execute(query_text, query_parameters)
                rows = cursor.fetchall()
            finally:
                cursor.close()
            return (row for row in rows)
    return None


def fast_execute_one(query_text: str, query_parameters: Any, db_file: str) -> Tuple[bool, Optional[sqlite3.Row]]:
    """Run ``execute_one`` via the cached read-only connection.

    Returns ``(handled, row)`` where ``handled=False`` signals the caller to fall back to vanilla connect.
    """
    for _ in range(3):
        guard = _open_cached_ro_guarded(db_file)
        if guard is None:
            return False, None
        with guard.lock:
            if guard._closed:
                continue
            cursor = guard.conn.cursor()
            cursor.row_factory = sqlite3.Row
            try:
                cursor.execute(query_text, query_parameters)
                result: Optional[sqlite3.Row] = cursor.fetchone()
                if result is not None and cursor.fetchone() is not None:
                    raise RuntimeError("execute_one query returned multiple rows.")
                return True, result
            finally:
                cursor.close()
    return False, None


def get_allowed_categories_for_types(allowed_types: Iterable[TrackedObjectType]) -> FrozenSet[str]:
    """Return all DB category names that map to any TrackedObjectType in ``allowed_types``."""
    key = tuple(sorted(int(t.value) for t in allowed_types))
    with _META_CACHE_LOCK:
        cached = _ALLOWED_CATS_CACHE.get(key)
        if cached is not None:
            return cached
        allowed_val_set = set(key)
        cats = frozenset(
            cat for cat, (tot, _is_ag) in _CATEGORY_TO_TYPE_AND_IS_AGENT.items() if int(tot.value) in allowed_val_set
        )
        _ALLOWED_CATS_CACHE[key] = cats
        return cats


def parse_tracked_object_tuple(row: Tuple[Any, ...]) -> TrackedObject:
    """Fast positional-tuple equivalent of ``_parse_tracked_object_row``."""
    category_name = row[0]
    info = _CATEGORY_TO_TYPE_AND_IS_AGENT.get(category_name)
    if info is None:
        with _META_CACHE_LOCK:
            info = _CATEGORY_TO_TYPE_AND_IS_AGENT.get(category_name)
            if info is None:
                label_local = raw_mapping["global2local"][category_name]
                tracked_object_type = TrackedObjectType[local2agent_type[label_local]]
                is_agent = tracked_object_type in AGENT_TYPES
                info = (tracked_object_type, is_agent)
                _CATEGORY_TO_TRACKED_TYPE[category_name] = tracked_object_type
                _CATEGORY_TO_TYPE_AND_IS_AGENT[category_name] = info
                _ALLOWED_CATS_CACHE.clear()
            else:
                tracked_object_type, is_agent = info
    else:
        tracked_object_type, is_agent = info

    pose = _SE2_CLS(row[1], row[2], row[4])
    box = _BOX_NEW(OrientedBox)
    box._center = pose
    box._width = row[5]
    box._length = row[6]
    box._height = row[7]

    ts = row[12]
    track_token_hex = row[11].hex()
    metadata = _META_NEW(SceneObjectMetadata)
    _OBJ_SETATTR(metadata, "timestamp_us", ts)
    _OBJ_SETATTR(metadata, "token", row[10].hex())
    _OBJ_SETATTR(metadata, "track_id", get_unique_incremental_track_id(track_token_hex))
    _OBJ_SETATTR(metadata, "track_token", track_token_hex)
    _OBJ_SETATTR(metadata, "category_name", category_name)

    if is_agent:
        obj = _AGENT_NEW(Agent)
        obj._initial_time_stamp = _TP_CLS(ts)
        obj._predictions = []
        obj._past_trajectory = None
        obj._metadata = metadata
        obj.instance_token = None
        obj._tracked_object_type = tracked_object_type
        obj._box = box
        obj._velocity = _VEC2_CLS(row[8], row[9])
        obj._angular_velocity = _NAN
        return obj

    sobj = _STATIC_NEW(StaticObject)
    sobj._metadata = metadata
    sobj.instance_token = None
    sobj._tracked_object_type = tracked_object_type
    sobj._box = box
    sobj.predictions = None
    sobj.past_trajectory = None
    sobj.velocity = _VEC2_CLS(0.0, 0.0)
    return sobj


def get_db_static_meta(
    log_file: str,
) -> Optional[Tuple[Dict[bytes, str], Dict[bytes, int], Dict[str, bytes]]]:
    """Return cached per-DB ``(track_token->category_name, lidarpc_token->timestamp, category_name->token)``."""
    if not is_fast_enabled():
        return None
    abs_path = os.path.abspath(log_file)
    ident = _file_identity(abs_path)
    if ident is None:
        return None
    with _META_CACHE_LOCK:
        cached = _DB_STATIC_META_CACHE.get(abs_path)
        if cached is not None and cached[0] == ident:
            _DB_STATIC_META_CACHE.move_to_end(abs_path)
            return cached[1]
    meta: Optional[Tuple[Dict[bytes, str], Dict[bytes, int], Dict[str, bytes]]] = None
    for _ in range(3):
        guard = _open_cached_ro_guarded(log_file)
        if guard is None:
            return None
        with guard.lock:
            if guard._closed:
                continue
            cur = guard.conn.cursor()
            try:
                cat_rows = cur.execute("SELECT name, token FROM category").fetchall()
                cat_name_to_tok: Dict[str, bytes] = {str(name): bytes(tok) for name, tok in cat_rows}
                track_rows = cur.execute(
                    "SELECT t.token, c.name FROM track AS t INNER JOIN category AS c ON c.token = t.category_token"
                ).fetchall()
                track_to_cat: Dict[bytes, str] = {bytes(t): str(n) for t, n in track_rows}
                lp_rows = cur.execute("SELECT token, timestamp FROM lidar_pc").fetchall()
                lp_to_ts: Dict[bytes, int] = {bytes(t): int(ts) for t, ts in lp_rows}
                meta = (track_to_cat, lp_to_ts, cat_name_to_tok)
            except sqlite3.Error:
                return None
            finally:
                cur.close()
            break
    if meta is None:
        return None
    with _META_CACHE_LOCK:
        _DB_STATIC_META_CACHE[abs_path] = (ident, meta)
        if len(_DB_STATIC_META_CACHE) > _DB_STATIC_META_CACHE_MAX:
            _DB_STATIC_META_CACHE.popitem(last=False)
    return meta


def parse_tracked_object_tuples_batch(
    raw_rows: Any,
    allowed_cats: Optional[FrozenSet[str]] = None,
    return_tuple: bool = True,
    track_to_cat: Optional[Dict[bytes, str]] = None,
    frame_ts: Optional[int] = None,
) -> Any:
    """Batch-parse SQLite tracked-object tuples using the C++20 C-API parser when available."""
    if not raw_rows:
        return () if return_tuple else []
    use_1tbl = track_to_cat is not None and frame_ts is not None
    cpp = get_fast_sim_cpp()
    if cpp is not None:
        batch_fn = getattr(cpp, "parse_tracked_objects_batch_c", None)
        if batch_fn is not None:
            hex_cache = _get_hex_cache()
            if use_1tbl:
                res = batch_fn(
                    raw_rows,
                    _CATEGORY_TO_TYPE_AND_IS_AGENT,
                    allowed_cats,
                    hex_cache,
                    get_unique_incremental_track_id,
                    Agent,
                    StaticObject,
                    OrientedBox,
                    SceneObjectMetadata,
                    _SE2_CLS,
                    _VEC2_CLS,
                    _TP_CLS,
                    return_tuple,
                    track_to_cat,
                    frame_ts,
                )
            else:
                res = batch_fn(
                    raw_rows,
                    _CATEGORY_TO_TYPE_AND_IS_AGENT,
                    allowed_cats,
                    hex_cache,
                    get_unique_incremental_track_id,
                    Agent,
                    StaticObject,
                    OrientedBox,
                    SceneObjectMetadata,
                    _SE2_CLS,
                    _VEC2_CLS,
                    _TP_CLS,
                    return_tuple,
                )
            if res is not None:
                return res
    if use_1tbl:
        assert track_to_cat is not None and frame_ts is not None
        out_1tbl: List[TrackedObject] = []
        hex_cache = _get_hex_cache()
        for r in raw_rows:
            tt_b = r[0]
            cat = track_to_cat.get(tt_b)
            if cat is None:
                continue
            if allowed_cats is not None and cat not in allowed_cats:
                tt_hex = hex_cache.get(tt_b)
                if tt_hex is None:
                    tt_hex = tt_b.hex()
                    hex_cache[tt_b] = tt_hex
                get_unique_incremental_track_id(tt_hex)
                continue
            out_1tbl.append(
                parse_tracked_object_tuple(
                    (cat, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], tt_b, frame_ts)
                )
            )
        return tuple(out_1tbl) if return_tuple else out_1tbl
    if allowed_cats is not None:
        out_list: List[TrackedObject] = []
        hex_cache = _get_hex_cache()
        for r in raw_rows:
            if r[0] in allowed_cats:
                out_list.append(parse_tracked_object_tuple(r))
            else:
                tt_b = r[11]
                tt_hex = hex_cache.get(tt_b)
                if tt_hex is None:
                    tt_hex = tt_b.hex()
                    hex_cache[tt_b] = tt_hex
                get_unique_incremental_track_id(tt_hex)
        return tuple(out_list) if return_tuple else out_list
    if return_tuple:
        return tuple(parse_tracked_object_tuple(r) for r in raw_rows)
    return [parse_tracked_object_tuple(r) for r in raw_rows]


_SINGLE_LIDARPC_TRACKED_OBJECTS_QUERY = """
    SELECT  c.name AS category_name,
            lb.x,
            lb.y,
            lb.z,
            lb.yaw,
            lb.width,
            lb.length,
            lb.height,
            lb.vx,
            lb.vy,
            lb.token,
            lb.track_token,
            lp.timestamp
    FROM lidar_box AS lb
    INNER JOIN track AS t
        ON t.token = lb.track_token
    INNER JOIN category AS c
        ON c.token = t.category_token
    INNER JOIN lidar_pc AS lp
        ON lp.token = lb.lidar_pc_token
    WHERE lp.token = ?
"""


def get_tracked_objects_for_lidarpc_token_fast(log_file: str, token: str) -> Tuple[TrackedObject, ...]:
    """Cached positional-tuple tracked-object fetch for a single lidar_pc token."""
    abs_path = os.path.abspath(log_file)
    ident = _file_identity(abs_path)
    if ident is None:
        rows = execute_many_tuples(_SINGLE_LIDARPC_TRACKED_OBJECTS_QUERY, (bytearray.fromhex(token),), log_file)
        return parse_tracked_object_tuples_batch(rows, return_tuple=True)
    cache_key = (abs_path, ident, token)
    epoch, cur_size, cur_misses = _track_id_cache_state()
    with _META_CACHE_LOCK:
        if (
            epoch != _PARSED_FRAME_CACHE_STATE[0]
            or cur_size < _PARSED_FRAME_CACHE_STATE[1]
            or cur_misses < _PARSED_FRAME_CACHE_STATE[2]
        ):
            _PARSED_FRAME_CACHE.clear()
            _PARSED_FRAME_CACHE_STATE[:] = [epoch, cur_size, cur_misses]
        cached = _PARSED_FRAME_CACHE.get(cache_key)
        if cached is not None:
            if getattr(get_unique_incremental_track_id, "_clear_epoch", None) is not None or all(
                t.metadata.track_id == get_unique_incremental_track_id(t.metadata.track_token) for t in cached
            ):
                _PARSED_FRAME_CACHE.move_to_end(cache_key)
                return cached
            _PARSED_FRAME_CACHE.clear()
    rows = execute_many_tuples(_SINGLE_LIDARPC_TRACKED_OBJECTS_QUERY, (bytearray.fromhex(token),), log_file)
    parsed = parse_tracked_object_tuples_batch(rows, return_tuple=True)
    e_after, s_after, m_after = _track_id_cache_state()
    with _META_CACHE_LOCK:
        if e_after != _PARSED_FRAME_CACHE_STATE[0]:
            _PARSED_FRAME_CACHE.clear()
        _PARSED_FRAME_CACHE_STATE[:] = [e_after, s_after, m_after]
        _PARSED_FRAME_CACHE[cache_key] = parsed
        if len(_PARSED_FRAME_CACHE) > _PARSED_FRAME_CACHE_MAX:
            _PARSED_FRAME_CACHE.popitem(last=False)
    return parsed


def _is_local_db_file(log_file: str) -> bool:
    return bool(log_file and log_file != ":memory:" and not log_file.startswith("file:") and os.path.isfile(log_file))


def get_ego_states_for_lidarpc_tokens_from_db(log_file: str, tokens: List[str]) -> Dict[str, EgoState]:
    """Bulk-fetch EgoState for all given lidar_pc tokens in a single SQLite scan."""
    if not tokens:
        return {}
    result: Dict[str, EgoState] = {}
    vp = get_pacifica_parameters()
    exact_mode = is_exact_math_mode()
    if is_fast_enabled() and _is_local_db_file(log_file):
        cpp = get_fast_sim_cpp()
        fetch_ego_c = getattr(cpp, "fetch_ego_states_rows_c", None) if cpp is not None else None
        if fetch_ego_c is not None:
            rows = fetch_ego_c(os.path.abspath(log_file), tokens)
            if rows is not None:
                for row in rows:
                    if exact_mode:
                        yaw = exact_quaternion_yaw(row[3], row[4], row[5], row[6])
                    else:
                        yaw = Quaternion(row[3], row[4], row[5], row[6]).yaw_pitch_roll[0]
                    result[row[0]] = EgoState.build_from_rear_axle(
                        StateSE2(row[1], row[2], yaw),
                        tire_steering_angle=0.0,
                        vehicle_parameters=vp,
                        time_point=TimePoint(row[7]),
                        rear_axle_velocity_2d=StateVector2D(row[8], y=row[9]),
                        rear_axle_acceleration_2d=StateVector2D(x=row[10], y=row[11]),
                    )
                return result
    unique_tokens = list(dict.fromkeys(tokens))
    chunk_size = 500
    for start in range(0, len(unique_tokens), chunk_size):
        chunk = unique_tokens[start : start + chunk_size]
        placeholders = ",".join("?" * len(chunk))
        query = f"""
            SELECT  lp.token,
                    ep.x,
                    ep.y,
                    ep.qw,
                    ep.qx,
                    ep.qy,
                    ep.qz,
                    lp.timestamp,
                    ep.vx,
                    ep.vy,
                    ep.acceleration_x,
                    ep.acceleration_y
            FROM ego_pose AS ep
            INNER JOIN lidar_pc AS lp
                ON lp.ego_pose_token = ep.token
            WHERE lp.token IN ({placeholders})
        """
        args = [bytes.fromhex(tok) for tok in chunk]
        bytes_to_hex = dict(zip(args, chunk))
        for row in execute_many_tuples(query, args, log_file):
            if exact_mode:
                yaw = exact_quaternion_yaw(row[3], row[4], row[5], row[6])
            else:
                yaw = Quaternion(row[3], row[4], row[5], row[6]).yaw_pitch_roll[0]
            tok_hex = bytes_to_hex.get(row[0])
            if tok_hex is None:
                tok_hex = row[0].hex()
            result[tok_hex] = EgoState.build_from_rear_axle(
                StateSE2(row[1], row[2], yaw),
                tire_steering_angle=0.0,
                vehicle_parameters=vp,
                time_point=TimePoint(row[7]),
                rear_axle_velocity_2d=StateVector2D(row[8], y=row[9]),
                rear_axle_acceleration_2d=StateVector2D(x=row[10], y=row[11]),
            )
    return result


def get_traffic_light_status_for_lidarpc_tokens_from_db(
    log_file: str, tokens: List[str]
) -> Dict[str, Tuple[TrafficLightStatusData, ...]]:
    """Bulk-fetch traffic light status for all given lidar_pc tokens in a single SQLite scan.

    Preserves exact table-scan row ordering per token.
    """
    if not tokens:
        return {}
    if is_fast_enabled() and _is_local_db_file(log_file):
        cpp = get_fast_sim_cpp()
        fetch_tl_c = getattr(cpp, "fetch_traffic_light_status_c", None) if cpp is not None else None
        if fetch_tl_c is not None:
            res_c = fetch_tl_c(os.path.abspath(log_file), tokens, TrafficLightStatusData, _TL_STATUS_TUPLE)
            if res_c is not None:
                return res_c  # type: ignore[no-any-return]
    grouped: Dict[str, List[TrafficLightStatusData]] = {tok: [] for tok in tokens}
    unique_tokens = list(grouped.keys())
    meta = get_db_static_meta(log_file)
    chunk_size = 500
    if meta is not None:
        _, lp_to_ts, _ = meta
        tl_new = _TL_NEW
        get_st = _TL_STATUS_MAP.get
        st_unk = _TL_STATUS_UNKNOWN
        for start in range(0, len(unique_tokens), chunk_size):
            chunk = unique_tokens[start : start + chunk_size]
            args = [bytes.fromhex(tok) for tok in chunk]
            by_bytes = {
                b: (grouped[tok], lp_to_ts[b])
                for b, tok in zip(args, chunk)
                if b in lp_to_ts
            }
            if not by_bytes:
                continue
            placeholders = ",".join("?" * len(args))
            query = f"""
                SELECT  tl.lidar_pc_token,
                        tl.status,
                        tl.lane_connector_id
                FROM traffic_light_status AS tl
                WHERE tl.lidar_pc_token IN ({placeholders})
            """
            get_entry = by_bytes.get
            for lp_b, st_str, lc_id in execute_many_tuples(query, args, log_file):
                entry = get_entry(lp_b)
                if entry is not None:
                    lst, ts = entry
                    d = tl_new(TrafficLightStatusData)
                    d.status = get_st(st_str, st_unk)
                    d.lane_connector_id = lc_id
                    d.timestamp = ts
                    lst.append(d)
        return {tok: tuple(items) for tok, items in grouped.items()}

    for start in range(0, len(unique_tokens), chunk_size):
        chunk = unique_tokens[start : start + chunk_size]
        placeholders = ",".join("?" * len(chunk))
        query = f"""
            SELECT  tl.lidar_pc_token,
                    CASE WHEN tl.status == "green" THEN 0
                         WHEN tl.status == "yellow" THEN 1
                         WHEN tl.status == "red" THEN 2
                         ELSE 3
                    END AS status,
                    tl.lane_connector_id,
                    lp.timestamp AS timestamp
            FROM traffic_light_status AS tl
            INNER JOIN lidar_pc AS lp
                ON lp.token = tl.lidar_pc_token
            WHERE tl.lidar_pc_token IN ({placeholders})
        """
        args = [bytearray.fromhex(tok) for tok in chunk]
        for row in execute_many_tuples(query, args, log_file):
            tok_hex = row[0].hex()
            if tok_hex in grouped:
                grouped[tok_hex].append(
                    TrafficLightStatusData(
                        status=TrafficLightStatusType(row[1]),
                        lane_connector_id=row[2],
                        timestamp=row[3],
                    )
                )
    return {tok: tuple(items) for tok, items in grouped.items()}


def get_timestamps_for_lidarpc_tokens_from_db(log_file: str, tokens: List[str]) -> Dict[str, int]:
    """Bulk-fetch timestamps for all given lidar_pc tokens."""
    if not tokens:
        return {}
    if is_fast_enabled() and _is_local_db_file(log_file):
        cpp = get_fast_sim_cpp()
        fetch_ts_c = getattr(cpp, "fetch_timestamps_c", None) if cpp is not None else None
        if fetch_ts_c is not None:
            res_c = fetch_ts_c(os.path.abspath(log_file), tokens)
            if res_c is not None:
                return res_c  # type: ignore[no-any-return]
    meta = get_db_static_meta(log_file)
    if meta is not None:
        _, lp_to_ts, _ = meta
        result_fast: Dict[str, int] = {}
        for tok in tokens:
            ts = lp_to_ts.get(bytes.fromhex(tok))
            if ts is not None:
                result_fast[tok] = ts
        return result_fast
    result: Dict[str, int] = {}
    unique_tokens = list(dict.fromkeys(tokens))
    chunk_size = 500
    for start in range(0, len(unique_tokens), chunk_size):
        chunk = unique_tokens[start : start + chunk_size]
        placeholders = ",".join("?" * len(chunk))
        query = f"SELECT token, timestamp FROM lidar_pc WHERE token IN ({placeholders})"
        args = [bytearray.fromhex(tok) for tok in chunk]
        for row in execute_many_tuples(query, args, log_file):
            result[row[0].hex()] = int(row[1])
    return result


def get_tracked_objects_1tbl_for_lidarpc_tokens_from_db(
    log_file: str,
    tokens: List[str],
    allowed_cats: Optional[FrozenSet[str]] = None,
) -> Optional[Tuple[Dict[str, List[Tuple[Any, ...]]], Dict[bytes, str], Dict[bytes, int]]]:
    """Fast 1-table ``lidar_box`` bulk fetch grouped by lidar_pc token hex (bit-exact row order).

    Returns ``(grouped_12tuples, track_to_cat, lp_to_ts)`` or ``None`` if static metadata cannot be loaded.
    When ``allowed_cats`` is a strict subset of DB categories, filters by ``t.category_token IN (...)``
    inside SQLite so unneeded rows (e.g. vehicles during reactive IDM stepping) never materialize tuples.
    """
    if not tokens:
        return {}, {}, {}
    meta = get_db_static_meta(log_file)
    if meta is None:
        return None
    track_to_cat, lp_to_ts, cat_name_to_tok = meta
    grouped: Dict[str, List[Tuple[Any, ...]]] = {tok: [] for tok in tokens}

    filter_cat_toks: Optional[List[bytes]] = None
    if allowed_cats is not None and cat_name_to_tok:
        cat_toks = [cat_name_to_tok[c] for c in allowed_cats if c in cat_name_to_tok]
        if not cat_toks:
            return grouped, track_to_cat, lp_to_ts
        if len(cat_toks) < len(cat_name_to_tok):
            filter_cat_toks = cat_toks

    unique_tokens = list(grouped.keys())
    chunk_size = 500
    for start in range(0, len(unique_tokens), chunk_size):
        chunk = unique_tokens[start : start + chunk_size]
        args = [bytes.fromhex(tok) for tok in chunk]
        by_bytes = {b: grouped[tok] for b, tok in zip(args, chunk) if b in lp_to_ts}
        if not by_bytes:
            continue
        placeholders = ",".join("?" * len(args))
        if filter_cat_toks is not None:
            cph = ",".join("?" * len(filter_cat_toks))
            query = f"""
                SELECT  lb.track_token,
                        lb.x,
                        lb.y,
                        lb.z,
                        lb.yaw,
                        lb.width,
                        lb.length,
                        lb.height,
                        lb.vx,
                        lb.vy,
                        lb.token,
                        lb.lidar_pc_token
                FROM lidar_box AS lb
                INNER JOIN track AS t
                    ON t.token = lb.track_token
                WHERE lb.lidar_pc_token IN ({placeholders})
                  AND t.category_token IN ({cph})
            """
            rows = execute_many_tuples(query, args + filter_cat_toks, log_file)
        else:
            query = f"""
                SELECT  lb.track_token,
                        lb.x,
                        lb.y,
                        lb.z,
                        lb.yaw,
                        lb.width,
                        lb.length,
                        lb.height,
                        lb.vx,
                        lb.vy,
                        lb.token,
                        lb.lidar_pc_token
                FROM lidar_box AS lb
                WHERE lb.lidar_pc_token IN ({placeholders})
            """
            rows = execute_many_tuples(query, args, log_file)
        get_lst = by_bytes.get
        for row in rows:
            lst = get_lst(row[11])
            if lst is not None:
                lst.append(row)
    return grouped, track_to_cat, lp_to_ts


def fetch_raw_tracked_objects_store_from_db(
    log_file: str,
    tokens: List[str],
) -> Optional[Tuple[Any, Optional[Dict[bytes, str]], Optional[Dict[bytes, int]]]]:
    """Bulk-fetch raw ``lidar_box`` rows into a C++20 PyCapsule store with ZERO ``track_id`` side effects.

    Returns ``(store_capsule, None, None)`` (with timestamps and categories embedded inside the C++20
    store via PK-indexed lookups) or ``None`` if the C++20 libsqlite3 bridge is unavailable.
    """
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    fetch_store_c = getattr(cpp, "fetch_raw_tracked_objects_store_c", None)
    if fetch_store_c is None:
        return None
    if not _is_local_db_file(log_file):
        return None
    cap = fetch_store_c(os.path.abspath(log_file), tokens)
    if cap is None:
        return None
    return (cap, None, None)


def materialize_tracked_objects_from_store(
    store_bundle: Tuple[Any, Optional[Dict[bytes, str]], Optional[Dict[bytes, int]]],
    token: str,
    allowed_cats: Optional[FrozenSet[str]] = None,
    return_tuple: bool = True,
) -> Optional[Any]:
    """On-demand single-frame materialization from a C++20 RawFrameStore preserving exact track_id order."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    mat_c = getattr(cpp, "materialize_tracked_objects_from_store_c", None)
    if mat_c is None:
        return None
    cap, track_to_cat, lp_to_ts = store_bundle
    return mat_c(
        cap,
        token,
        track_to_cat,
        lp_to_ts,
        _CATEGORY_TO_TYPE_AND_IS_AGENT,
        allowed_cats,
        _get_hex_cache(),
        get_unique_incremental_track_id,
        Agent,
        StaticObject,
        OrientedBox,
        SceneObjectMetadata,
        _SE2_CLS,
        _VEC2_CLS,
        _TP_CLS,
        return_tuple,
    )


def get_parsed_tracked_objects_direct_from_db(
    log_file: str,
    tokens: List[str],
    allowed_cats: Optional[FrozenSet[str]] = None,
) -> Optional[Dict[str, Tuple[TrackedObject, ...]]]:
    """Direct zero-tuple C++20 libsqlite3 bulk fetch returning ``dict[tok_hex, tuple[TrackedObject, ...]]``.

    Processes frames strictly in ``tokens`` order and registers every valid ``track_token`` with
    ``get_unique_incremental_track_id`` BEFORE category filtering.
    """
    if not tokens:
        return {}
    cpp = get_fast_sim_cpp()
    if cpp is None:
        return None
    fetch_c = getattr(cpp, "fetch_parsed_tracked_objects_direct_c", None)
    if fetch_c is None:
        return None
    if not _is_local_db_file(log_file):
        return None
    return fetch_c(
        os.path.abspath(log_file),
        tokens,
        None,
        None,
        None,
        _CATEGORY_TO_TYPE_AND_IS_AGENT,
        allowed_cats,
        _get_hex_cache(),
        get_unique_incremental_track_id,
        Agent,
        StaticObject,
        OrientedBox,
        SceneObjectMetadata,
        _SE2_CLS,
        _VEC2_CLS,
        _TP_CLS,
    )


def sample_lidarpc_tokens_in_window_fast(
    log_file: str, channel: str, start_ts: int, end_ts: int, subsample_interval: int
) -> Optional[List[str]]:
    """Fast C++20 binary-search equivalent of ``get_sampled_sensor_tokens_in_time_window_from_db`` for lidar_pc."""
    if not _is_local_db_file(log_file):
        return None
    cpp = get_fast_sim_cpp()
    fn = getattr(cpp, "sample_lidarpc_tokens_in_window_c", None) if cpp is not None else None
    if fn is None:
        return None
    return fn(os.path.abspath(log_file), channel, int(start_ts), int(end_ts), int(subsample_interval))


def sample_lidarpcs_rows_fast(
    log_file: str, initial_token: str, channel: str, sample_indexes: List[int], future: bool
) -> Optional[List[Tuple[Any, ...]]]:
    """Fast C++20 binary-search equivalent of ``get_sampled_lidarpcs_from_db``."""
    if not _is_local_db_file(log_file):
        return None
    cpp = get_fast_sim_cpp()
    fn = getattr(cpp, "sample_lidarpcs_rows_c", None) if cpp is not None else None
    if fn is None:
        return None
    return fn(os.path.abspath(log_file), initial_token, channel, sample_indexes, bool(future))


def sample_ego_states_rows_fast(
    log_file: str, initial_token: str, channel: str, sample_indexes: List[int], future: bool
) -> Optional[List[Tuple[Any, ...]]]:
    """Fast C++20 binary-search equivalent of ``get_sampled_ego_states_from_db``."""
    if not _is_local_db_file(log_file):
        return None
    cpp = get_fast_sim_cpp()
    fn = getattr(cpp, "sample_ego_states_rows_c", None) if cpp is not None else None
    if fn is None:
        return None
    return fn(os.path.abspath(log_file), initial_token, channel, sample_indexes, bool(future))


_SCENARIO_ROW_COLUMNS: Tuple[str, str, str, str] = ("token", "timestamp", "map_name", "scenario_type")
_SCENARIO_ROW_INDEX: Dict[str, int] = {
    "token": 0,
    "timestamp": 1,
    "map_name": 2,
    "scenario_type": 3,
}


class _ScenarioRow:
    """Lightweight ``sqlite3.Row``-compatible record for scenario discovery rows."""

    __slots__ = ("_values",)

    def __init__(self, values: Tuple[bytes, Optional[int], Optional[str], Optional[str]]) -> None:
        self._values = values

    def keys(self) -> List[str]:
        return list(_SCENARIO_ROW_COLUMNS)

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            idx = _SCENARIO_ROW_INDEX.get(key)
            if idx is None:
                idx = _SCENARIO_ROW_INDEX.get(key.lower())
                if idx is None:
                    raise IndexError(f"No item with that key: {key!r}")
            return self._values[idx]
        return self._values[key]

    def __len__(self) -> int:
        return 4

    def __iter__(self) -> Any:
        return iter(self._values)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, _ScenarioRow):
            return self._values == other._values
        if isinstance(other, sqlite3.Row):
            return list(other.keys()) == list(_SCENARIO_ROW_COLUMNS) and tuple(other) == self._values
        return NotImplemented

    def __repr__(self) -> str:
        return f"_ScenarioRow({self._values!r})"


def discover_scenarios_from_db_fast(
    log_file: str,
    filter_tokens: Optional[List[str]],
    filter_types: Optional[List[str]],
    filter_map_names: Optional[List[str]],
    include_invalid_mission_goals: bool = True,
    include_cameras: bool = False,
) -> Optional[List[_ScenarioRow]]:
    """Fast C++20 single-DB scenario discovery matching ``get_scenarios_from_db`` SQL semantics."""
    # Validate hex tokens before C++ dispatch so invalid hex raises ValueError identically to upstream SQL.
    token_bytes = [bytes.fromhex(t) for t in filter_tokens] if filter_tokens is not None else None
    if not _is_local_db_file(log_file):
        return None
    cpp = get_fast_sim_cpp()
    fn = getattr(cpp, "discover_scenarios_from_db_c", None) if cpp is not None else None
    if fn is None:
        return None
    raw_rows = fn(
        os.path.abspath(log_file),
        token_bytes,
        filter_types,
        filter_map_names,
        bool(include_invalid_mission_goals),
        bool(include_cameras),
    )
    if raw_rows is None:
        return None
    return [_ScenarioRow(r) for r in raw_rows]


def discover_scenarios_batch_fast(
    db_paths: List[str],
    filter_tokens: Optional[List[str]],
    filter_types: Optional[List[str]],
    filter_map_names: Optional[List[str]],
    include_invalid_mission_goals: bool = True,
    include_cameras: bool = False,
    num_threads: int = 1,
) -> Optional[List[Optional[List[Tuple[str, Optional[int], Optional[str], Optional[str]]]]]]:
    """GIL-free multi-threaded C++20 batch scenario discovery across local SQLite DB files.

    Returns a list aligned 1:1 with ``db_paths``; each element is either
    ``list[(token_hex, timestamp, map_name, scenario_type)]`` or ``None`` if that DB should fall back.
    """
    token_bytes = [bytes.fromhex(t) for t in filter_tokens] if filter_tokens is not None else None
    cpp = get_fast_sim_cpp()
    fn = getattr(cpp, "discover_scenarios_batch_c", None) if cpp is not None else None
    if fn is None:
        return None
    return fn(
        db_paths,
        token_bytes,
        filter_types,
        filter_map_names,
        bool(include_invalid_mission_goals),
        bool(include_cameras),
        max(1, int(num_threads)),
    )


def discover_scenarios_grouped_fast(
    db_paths: List[str],
    filter_tokens: Optional[List[str]],
    filter_types: Optional[List[str]],
    filter_map_names: Optional[List[str]],
    include_invalid_mission_goals: bool = True,
    include_cameras: bool = False,
    num_threads: int = 1,
    default_scenario_name: str = "unknown",
    equisample_per_type: int = 0,
) -> Optional[Dict[str, List[Tuple[int, str, Optional[int], Optional[str]]]]]:
    """GIL-free multi-threaded C++20 grouped scenario discovery with optional C++-side equisampling.

    Returns ``dict[scenario_type, list[(db_idx, token_hex, timestamp, map_name)]]`` preserving exact
    DB-file order and within-DB order, or ``None`` to fall back.
    """
    token_bytes = [bytes.fromhex(t) for t in filter_tokens] if filter_tokens is not None else None
    cpp = get_fast_sim_cpp()
    fn = getattr(cpp, "discover_scenarios_grouped_c", None) if cpp is not None else None
    if fn is None:
        return None
    return fn(
        db_paths,
        token_bytes,
        filter_types,
        filter_map_names,
        bool(include_invalid_mission_goals),
        bool(include_cameras),
        max(1, int(num_threads)),
        default_scenario_name,
        int(equisample_per_type),
    )


def prefetch_mission_goals_for_scenarios(scenarios: Iterable[Any], num_threads: int = 8) -> int:
    """Bulk-prefetch mission goals in C++20 for ``NuPlanScenario`` objects in ``scenarios``.

    Populates ``_fast_mission_goal_cache``, ``_fast_mission_goal_loaded``, and
    ``_fast_mission_goal_mode`` identically to ``NuPlanScenario.get_mission_goal()`` in both
    ``algo_exact`` and ``math_exact`` modes. Returns the number of scenarios populated.
    """
    if not is_fast_enabled():
        return 0
    cpp = get_fast_sim_cpp()
    fn = getattr(cpp, "fetch_mission_goals_batch_c", None) if cpp is not None else None
    if fn is None:
        return 0

    from nuplan.planning.scenario_builder.nuplan_db import nuplan_scenario as _ns_mod

    if _ns_mod.get_mission_goal_for_sensor_data_token_from_db is not _ns_mod._ORIG_GET_MISSION_GOAL_FN:
        return 0

    nuplan_scen_cls = _ns_mod.NuPlanScenario
    cur_mode = is_math_exact_mode()

    # Group scenarios needing prefetch by absolute DB file path, deduplicating tokens & path stats per DB.
    by_db: Dict[str, Tuple[List[bytes], Dict[str, int], List[Tuple[Any, int]]]] = {}
    path_resolve_cache: Dict[str, Optional[str]] = {}
    for sc in scenarios:
        if type(sc) is not nuplan_scen_cls:
            continue
        if sc._fast_mission_goal_loaded and sc._fast_mission_goal_mode == cur_mode:
            continue
        log_file = sc._log_file
        abs_path = path_resolve_cache.get(log_file)
        if abs_path is None:
            if log_file in path_resolve_cache:
                continue
            if not _is_local_db_file(log_file):
                path_resolve_cache[log_file] = None
                continue
            abs_path = os.path.abspath(log_file)
            path_resolve_cache[log_file] = abs_path
        tok_hex = sc._initial_lidar_token
        try:
            tok_b = bytes.fromhex(tok_hex)
        except ValueError:
            continue
        bucket = by_db.get(abs_path)
        if bucket is None:
            by_db[abs_path] = ([tok_b], {tok_hex: 0}, [(sc, 0)])
        else:
            tok_blobs, tok_idx_map, sc_refs = bucket
            t_idx = tok_idx_map.get(tok_hex)
            if t_idx is None:
                t_idx = len(tok_blobs)
                tok_idx_map[tok_hex] = t_idx
                tok_blobs.append(tok_b)
            sc_refs.append((sc, t_idx))

    if not by_db:
        return 0

    db_items = list(by_db.items())
    db_groups = [(abs_path, bucket[0]) for abs_path, bucket in db_items]
    n_threads = min(len(db_groups), max(1, int(num_threads)), 16)
    batch_res = fn(db_groups, n_threads)
    if batch_res is None:
        return 0

    populated = 0
    yaw_cache: Dict[Tuple[float, float, float, float], float] = {}
    for (_, (_, _, sc_refs)), goals_for_db in zip(db_items, batch_res):
        if goals_for_db is None:
            continue
        for sc, t_idx in sc_refs:
            raw = goals_for_db[t_idx]
            if raw is None:
                sc._fast_mission_goal_cache = None
            else:
                x, y, qw, qx, qy, qz = raw
                qkey = (qw, qx, qy, qz)
                yaw = yaw_cache.get(qkey)
                if yaw is None:
                    yaw = (
                        exact_quaternion_yaw(qw, qx, qy, qz)
                        if cur_mode
                        else Quaternion(qw, qx, qy, qz).yaw_pitch_roll[0]
                    )
                    yaw_cache[qkey] = yaw
                sc._fast_mission_goal_cache = _SE2_CLS(x, y, yaw)
            sc._fast_mission_goal_loaded = True
            sc._fast_mission_goal_mode = cur_mode
            populated += 1
    return populated


def get_tracked_objects_raw_for_lidarpc_tokens_from_db(
    log_file: str, tokens: List[str]
) -> Dict[str, List[Tuple[Any, ...]]]:
    """Bulk-fetch raw lidar_box tuples grouped by lidar_pc token hex."""
    if not tokens:
        return {}
    grouped: Dict[str, List[Tuple[Any, ...]]] = {tok: [] for tok in tokens}
    chunk_size = 500
    for start in range(0, len(tokens), chunk_size):
        chunk = tokens[start : start + chunk_size]
        placeholders = ",".join("?" * len(chunk))
        query = f"""
            SELECT  c.name AS category_name,
                    lb.x,
                    lb.y,
                    lb.z,
                    lb.yaw,
                    lb.width,
                    lb.length,
                    lb.height,
                    lb.vx,
                    lb.vy,
                    lb.token,
                    lb.track_token,
                    lp.timestamp,
                    lb.lidar_pc_token
            FROM lidar_box AS lb
            INNER JOIN track AS t
                ON t.token = lb.track_token
            INNER JOIN category AS c
                ON c.token = t.category_token
            INNER JOIN lidar_pc AS lp
                ON lp.token = lb.lidar_pc_token
            WHERE lb.lidar_pc_token IN ({placeholders})
        """
        args = [bytes.fromhex(tok) for tok in chunk]
        by_bytes = {b: grouped[tok] for b, tok in zip(args, chunk)}
        get_lst = by_bytes.get
        for row in execute_many_tuples(query, args, log_file):
            lst = get_lst(row[13])
            if lst is not None:
                lst.append(row)
    return grouped
