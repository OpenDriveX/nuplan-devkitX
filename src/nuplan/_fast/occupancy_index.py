"""O(1)-updatable occupancy map backend, WKB-exact Shapely helpers, and IDM corridor propagation."""

from __future__ import annotations

import math
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import shapely
from shapely.geometry import LineString
from shapely.geometry.base import CAP_STYLE
from shapely.ops import nearest_points, unary_union

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_corridor_py import (
    ExactCorridorPy,
    _utm_aabb_pad,
    build_corridor_from_path_range_py,
    build_corridor_from_path_tail_py,
    build_corridor_from_pts_py,
    corridor_query_nearest_exact_py,
    planner_corridor_query_nearest_exact_py,
)
from nuplan._fast.geometry_cpp import get_fast_sim_cpp_geos
from nuplan._fast.trajectory import _alloc_k2_f64
from nuplan._fast.trajectory import fast_path_trim_xy as _fast_path_trim_xy
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D

_CORRIDOR_EPS = 0.02
_IDM_CLS_TUPLE = (Agent, OrientedBox, StateSE2, StateVector2D, _alloc_k2_f64)
_IDM_EXACT_CLS_TUPLE = (Agent, OrientedBox, StateSE2, StateVector2D)

_HAS_SHAPELY_LIB = hasattr(shapely, "lib") and hasattr(shapely, "GeometryType")
if _HAS_SHAPELY_LIB:
    _SHAPELY_LS = shapely.lib.linestrings
    _SHAPELY_BUF = shapely.lib.buffer
    _SHAPELY_CC = shapely.lib.create_collection
    _SHAPELY_UUNI = getattr(shapely.lib, "unary_union_scalar", shapely.lib.unary_union)
    _SHAPELY_DIST = getattr(shapely.lib, "distance_scalar", shapely.lib.distance)
    _SHAPELY_INTERSECTS = getattr(shapely.lib, "intersects_scalar", shapely.lib.intersects)
    _SHAPELY_SHORTEST_LINE = getattr(shapely.lib, "shortest_line_scalar", None)
    _SHAPELY_LENGTH = getattr(shapely.lib, "length_scalar", None)
    _HAS_FAST_NEAREST_DIST = _SHAPELY_SHORTEST_LINE is not None and _SHAPELY_LENGTH is not None
    _GEOM_COLLECTION_TYPE = np.intc(shapely.GeometryType.GEOMETRYCOLLECTION)
    _UNION_PAIR_TLS = threading.local()
else:
    _HAS_FAST_NEAREST_DIST = False


def _cur_occ_mode() -> int:
    """Return active occupancy materialization mode: 2=math_exact, 1=bit_exact(fast), 0=slow."""
    if is_exact_math_mode():
        return 2
    return 1 if is_fast_enabled() else 0


def fast_nearest_distance(geom_a: Any, geom_b: Any) -> float:
    """Bit-exact equivalent of ``p1, p2 = nearest_points(geom_a, geom_b); p1.distance(p2)``."""
    cpp = get_fast_sim_cpp_geos()
    if cpp is not None:
        res = cpp.geos_nearest_distance(geom_a, geom_b)
        if res is not None:
            d = float(res)
            if math.isfinite(d):
                return d
    if _HAS_FAST_NEAREST_DIST:
        d = float(_SHAPELY_LENGTH(_SHAPELY_SHORTEST_LINE(geom_a, geom_b)))
        if math.isfinite(d):
            return d
    p1, p2 = nearest_points(geom_a, geom_b)
    return float(p1.distance(p2))


def fast_flat_buffer_linestring(pts_xy: np.ndarray, half_w: float) -> Any:
    """WKB-bit-exact ``shapely.linestrings(pts_xy).buffer(half_w, cap_style=CAP_STYLE.flat)``."""
    cpp = get_fast_sim_cpp_geos()
    if cpp is not None and pts_xy.shape[0] >= 2:
        return cpp.geos_buffer_linestring(pts_xy, half_w, 2)
    if _HAS_SHAPELY_LIB:
        return _SHAPELY_BUF(_SHAPELY_LS(pts_xy, 0), half_w, 16, 2, 1, 5.0, False)
    return shapely.linestrings(pts_xy).buffer(half_w, cap_style=CAP_STYLE.flat)


def fast_square_buffer_linestring(pts_xy: np.ndarray, half_w: float) -> Any:
    """WKB-bit-exact ``shapely.linestrings(pts_xy).buffer(half_w, cap_style=CAP_STYLE.square)``."""
    cpp = get_fast_sim_cpp_geos()
    if cpp is not None and pts_xy.shape[0] >= 2:
        return cpp.geos_buffer_linestring(pts_xy, half_w, 3)
    if _HAS_SHAPELY_LIB:
        return _SHAPELY_BUF(_SHAPELY_LS(pts_xy, 0), half_w, 16, 3, 1, 5.0, False)
    return shapely.linestrings(pts_xy).buffer(half_w, cap_style=CAP_STYLE.square)


def fast_union_pair(geom_a: Any, geom_b: Any) -> Any:
    """WKB-bit-exact ``unary_union([geom_a, geom_b])`` bypassing Python decorator overhead."""
    cpp = get_fast_sim_cpp_geos()
    if cpp is not None:
        res = cpp.geos_union_pair(geom_a, geom_b)
        if res is not None:
            return res
    if _HAS_SHAPELY_LIB:
        buf = getattr(_UNION_PAIR_TLS, "buf", None)
        if buf is None:
            buf = np.empty(2, dtype=object)
            _UNION_PAIR_TLS.buf = buf
        buf[0] = geom_a
        buf[1] = geom_b
        try:
            return _SHAPELY_UUNI(_SHAPELY_CC(buf, _GEOM_COLLECTION_TYPE))
        finally:
            buf[0] = None
            buf[1] = None
    return unary_union([geom_a, geom_b])


# ---------------------------------------------------------------------------
# FastOccupancyIndex (cohesive backend for STRTreeOccupancyMap)
# ---------------------------------------------------------------------------


class FastOccupancyIndex:
    """O(1)-updatable flat slot table and lazy corridor prefilter for ``STRTreeOccupancyMap``."""

    __slots__ = (
        "_geom_map",
        "id_to_slot",
        "ids",
        "geoms",
        "lazy_spec",
        "polylines",
        "bounds",
        "kinds",
        "cx",
        "cy",
        "hx",
        "hy",
        "ux",
        "uy",
        "r_box",
        "entry_hw",
        "order_seq",
        "_next_seq",
        "version",
        "lazy_count",
        "_cpp_state",
        "_cpp_upsert_state",
        "_exact_cache_cap",
        "_py_corr_cache",
        "_mat_mode",
    )

    def __init__(self, geom_map: Dict[str, Any]) -> None:
        self._geom_map = geom_map
        n = len(geom_map)
        cap = max(n + 32, 64)
        bounds = np.empty((cap, 4), dtype=np.float64)
        kinds = np.empty((cap,), dtype=np.uint8)
        cx = np.zeros((cap,), dtype=np.float64)
        cy = np.zeros((cap,), dtype=np.float64)
        hx = np.zeros((cap,), dtype=np.float64)
        hy = np.zeros((cap,), dtype=np.float64)
        ux = np.ones((cap,), dtype=np.float64)
        uy = np.zeros((cap,), dtype=np.float64)
        r_box = np.zeros((cap,), dtype=np.float64)
        entry_hw = np.zeros((cap,), dtype=np.float64)
        order_seq = np.zeros((cap,), dtype=np.int64)
        ids: List[str] = []
        geoms: List[Optional[Any]] = []
        lazy_specs: List[Optional[Tuple[Any, ...]]] = []
        polylines: List[Optional[np.ndarray]] = []
        id_to_slot: Dict[str, int] = {}
        for idx, (gid, geom) in enumerate(geom_map.items()):
            id_to_slot[gid] = idx
            order_seq[idx] = idx
            ids.append(gid)
            geoms.append(geom)
            lazy_specs.append(None)
            polylines.append(None)
            kinds[idx] = 2
            b = geom.bounds
            if b:
                bounds[idx, 0] = b[0]
                bounds[idx, 1] = b[1]
                bounds[idx, 2] = b[2]
                bounds[idx, 3] = b[3]
            else:
                bounds[idx] = (np.inf, np.inf, -np.inf, -np.inf)
        self.id_to_slot = id_to_slot
        self.ids = ids
        self.geoms = geoms
        self.lazy_spec = lazy_specs
        self.polylines = polylines
        self.bounds = bounds
        self.kinds = kinds
        self.cx = cx
        self.cy = cy
        self.hx = hx
        self.hy = hy
        self.ux = ux
        self.uy = uy
        self.r_box = r_box
        self.entry_hw = entry_hw
        self.order_seq = order_seq
        self._next_seq = n
        self.version = 0
        self.lazy_count = 0
        self._exact_cache_cap: Any = None
        self._py_corr_cache: Optional[Dict[int, Tuple[bytes, float, Any]]] = None
        self._mat_mode: int = -1
        self._refresh_cpp_state()

    def __getstate__(self) -> Dict[str, Any]:
        skip = {"_exact_cache_cap", "_cpp_state", "_cpp_upsert_state"}
        return {slot: getattr(self, slot) for slot in self.__slots__ if slot not in skip}

    def __setstate__(self, state: Dict[str, Any]) -> None:
        for slot, val in state.items():
            setattr(self, slot, val)
        self._exact_cache_cap = None
        self._refresh_cpp_state()

    def _sync_mode(self, mode: Optional[int] = None) -> None:
        """Invalidate materialized lazy geometries when switching between math_exact/bit_exact/slow modes."""
        cur = _cur_occ_mode() if mode is None else mode
        if self._mat_mode == cur:
            return
        if self._mat_mode == -1:
            self._mat_mode = cur
            return
        geoms = self.geoms
        lazy_spec = self.lazy_spec
        ids = self.ids
        geom_map = self._geom_map
        exact_now = cur == 2
        for slot in range(len(ids)):
            spec = lazy_spec[slot]
            if spec is not None:
                if geoms[slot] is not None:
                    geoms[slot] = None
                    geom_map[ids[slot]] = None
                    self.lazy_count += 1
                tag = spec[0]
                if tag in ("exact_path_range", "exact_corridor_rel", "idm_agent"):
                    self.kinds[slot] = 1 if (exact_now and math.isfinite(float(self.ux[slot]))) else 2
                    if not exact_now:
                        box_obj = (
                            spec[6]
                            if (tag != "idm_agent" and len(spec) >= 7)
                            else (getattr(getattr(spec[1], "agent", None), "_box", None) if len(spec) >= 2 else None)
                        )
                        if box_obj is not None:
                            h_b = box_obj._center.heading
                            if math.isfinite(h_b) and (
                                abs(h_b) > 1e6 or box_obj._length < 0.0 or box_obj._width < 0.0
                            ):
                                # Materialize in current (bit_exact) mode and union real geometry bounds into AABB
                                geom_mat = self._materialize_spec_inner(spec)
                                geoms[slot] = geom_mat
                                geom_map[ids[slot]] = geom_mat
                                self.lazy_count -= 1
                                b = geom_mat.bounds
                                if b:
                                    b0 = b[0] - _CORRIDOR_EPS
                                    b1 = b[1] - _CORRIDOR_EPS
                                    b2 = b[2] + _CORRIDOR_EPS
                                    b3 = b[3] + _CORRIDOR_EPS
                                    if b0 < self.bounds[slot, 0]:
                                        self.bounds[slot, 0] = b0
                                    if b1 < self.bounds[slot, 1]:
                                        self.bounds[slot, 1] = b1
                                    if b2 > self.bounds[slot, 2]:
                                        self.bounds[slot, 2] = b2
                                    if b3 > self.bounds[slot, 3]:
                                        self.bounds[slot, 3] = b3
                    continue
                if tag == "idm" and len(spec) >= 5:
                    spec[4][0] = None
                box_obj = spec[1] if tag == "box" else (spec[3] if tag == "idm" and len(spec) >= 4 else None)
                if box_obj is not None:
                    h_b = box_obj._center.heading
                    if math.isfinite(h_b) and abs(h_b) > 1e6:
                        x_b = box_obj._center.x
                        y_b = box_obj._center.y
                        ahx = abs(0.5 * box_obj._length)
                        ahy = abs(0.5 * box_obj._width)
                        ux_b = math.cos(h_b)
                        uy_b = math.sin(h_b)
                        ex = abs(ux_b) * ahx + abs(uy_b) * ahy
                        ey = abs(uy_b) * ahx + abs(ux_b) * ahy
                        if not exact_now:
                            hp = h_b + 0.5 * math.pi
                            ex_s = abs(ux_b) * ahx + abs(math.cos(hp)) * ahy
                            ey_s = abs(uy_b) * ahx + abs(math.sin(hp)) * ahy
                            if ex_s > ex:
                                ex = ex_s
                            if ey_s > ey:
                                ey = ey_s
                            self.kinds[slot] = 2
                        else:
                            self.kinds[slot] = 0 if tag == "box" else 1
                        b_minx = x_b - ex
                        b_miny = y_b - ey
                        b_maxx = x_b + ex
                        b_maxy = y_b + ey
                        if tag == "idm":
                            pts_xy = spec[1]
                            hw_s = spec[2]
                            xs = pts_xy[:, 0]
                            ys = pts_xy[:, 1]
                            pminx = float(xs.min()) - hw_s
                            pminy = float(ys.min()) - hw_s
                            pmaxx = float(xs.max()) + hw_s
                            pmaxy = float(ys.max()) + hw_s
                            self.bounds[slot, 0] = (pminx if pminx < b_minx else b_minx) - _CORRIDOR_EPS
                            self.bounds[slot, 1] = (pminy if pminy < b_miny else b_miny) - _CORRIDOR_EPS
                            self.bounds[slot, 2] = (pmaxx if pmaxx > b_maxx else b_maxx) + _CORRIDOR_EPS
                            self.bounds[slot, 3] = (pmaxy if pmaxy > b_maxy else b_maxy) + _CORRIDOR_EPS
                        else:
                            self.bounds[slot, 0] = b_minx - _CORRIDOR_EPS
                            self.bounds[slot, 1] = b_miny - _CORRIDOR_EPS
                            self.bounds[slot, 2] = b_maxx + _CORRIDOR_EPS
                            self.bounds[slot, 3] = b_maxy + _CORRIDOR_EPS
        self.version += 1
        self._exact_cache_cap = None
        if self._py_corr_cache is not None:
            self._py_corr_cache.clear()
        self._mat_mode = cur

    def get_exact_cache_cap(self, cpp_mod: Any) -> Any:
        cap = self._exact_cache_cap
        if cap is None:
            create_c = getattr(cpp_mod, "exact_corridor_cache_create_c", None)
            if create_c is not None:
                cap = create_c()
                self._exact_cache_cap = cap
        return cap

    def _refresh_cpp_state(self) -> None:
        self._cpp_state = (
            self.bounds,
            self.kinds,
            self.cx,
            self.cy,
            self.hx,
            self.hy,
            self.ux,
            self.uy,
            self.polylines,
            self.entry_hw,
            self.ids,
            self.geoms,
            self.lazy_spec,
            self._geom_map,
        )
        self._cpp_upsert_state = (
            self.id_to_slot,
            self.geoms,
            self.lazy_spec,
            self.polylines,
            self._geom_map,
            self.bounds,
            self.kinds,
            self.cx,
            self.cy,
            self.hx,
            self.hy,
            self.ux,
            self.uy,
            self.r_box,
            self.entry_hw,
        )

    def _ensure_capacity(self, needed: int) -> None:
        cap = self.bounds.shape[0]
        if needed <= cap:
            return
        new_cap = max(cap * 2, needed + 32)
        n = len(self.ids)
        new_bounds = np.empty((new_cap, 4), dtype=np.float64)
        new_bounds[:n] = self.bounds[:n]
        self.bounds = new_bounds

        new_kinds = np.empty((new_cap,), dtype=np.uint8)
        new_kinds[:n] = self.kinds[:n]
        self.kinds = new_kinds

        new_order_seq = np.zeros((new_cap,), dtype=np.int64)
        new_order_seq[:n] = self.order_seq[:n]
        self.order_seq = new_order_seq

        for attr in ("cx", "cy", "hx", "hy", "ux", "uy", "r_box", "entry_hw"):
            old_arr = getattr(self, attr)
            new_arr = np.zeros((new_cap,), dtype=np.float64)
            new_arr[:n] = old_arr[:n]
            setattr(self, attr, new_arr)
        self._refresh_cpp_state()

    def _alloc_or_get_slot(self, geometry_id: str) -> Tuple[int, bool]:
        slot = self.id_to_slot.get(geometry_id)
        if slot is None:
            slot = len(self.ids)
            self._ensure_capacity(slot + 1)
            self.id_to_slot[geometry_id] = slot
            self.order_seq[slot] = self._next_seq
            self._next_seq += 1
            self.ids.append(geometry_id)
            self.geoms.append(None)
            self.lazy_spec.append(None)
            self.polylines.append(None)
            return slot, True
        if self.geoms[slot] is None:
            self.lazy_count -= 1
        self.lazy_spec[slot] = None
        return slot, False

    def upsert_geom(self, geometry_id: str, geometry: Any, bounds: Optional[Tuple[float, ...]] = None) -> None:
        self.version += 1
        slot, _ = self._alloc_or_get_slot(geometry_id)
        self.geoms[slot] = geometry
        self.polylines[slot] = None
        self.kinds[slot] = 2
        if self._py_corr_cache is not None:
            self._py_corr_cache.pop(slot, None)
        b = geometry.bounds if bounds is None else bounds
        if b:
            self.bounds[slot, 0] = b[0]
            self.bounds[slot, 1] = b[1]
            self.bounds[slot, 2] = b[2]
            self.bounds[slot, 3] = b[3]
        else:
            self.bounds[slot] = (np.inf, np.inf, -np.inf, -np.inf)

    def upsert_box(self, geometry_id: str, box: OrientedBox) -> None:
        """Insert or update an ``OrientedBox`` lazily (kind=0) with zero Shapely construction."""
        self._sync_mode()
        c = box._center
        x = c.x
        y = c.y
        h = c.heading
        hx_v = 0.5 * box._length
        hy_v = 0.5 * box._width
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(h) and math.isfinite(hx_v) and math.isfinite(hy_v)):
            geom = box.geometry
            self.upsert_geom(geometry_id, geom)
            self._geom_map[geometry_id] = geom
            return
        self.version += 1
        slot, _ = self._alloc_or_get_slot(geometry_id)
        ahx = abs(hx_v)
        ahy = abs(hy_v)
        ux_v = math.cos(h)
        uy_v = math.sin(h)
        exact_mode = self._mat_mode == 2
        if not exact_mode and abs(h) > 1e6:
            hp = h + 0.5 * math.pi
            chp = math.cos(hp)
            shp = math.sin(hp)
            ex_orth = abs(ux_v) * ahx + abs(uy_v) * ahy
            ey_orth = abs(uy_v) * ahx + abs(ux_v) * ahy
            ex_shear = abs(ux_v) * ahx + abs(chp) * ahy
            ey_shear = abs(uy_v) * ahx + abs(shp) * ahy
            ex = (ex_orth if ex_orth > ex_shear else ex_shear) + _CORRIDOR_EPS
            ey = (ey_orth if ey_orth > ey_shear else ey_shear) + _CORRIDOR_EPS
            self.bounds[slot, 0] = x - ex
            self.bounds[slot, 1] = y - ey
            self.bounds[slot, 2] = x + ex
            self.bounds[slot, 3] = y + ey
            self.kinds[slot] = 2
        else:
            abs_ux = abs(ux_v)
            abs_uy = abs(uy_v)
            ex = abs_ux * ahx + abs_uy * ahy + _CORRIDOR_EPS
            ey = abs_uy * ahx + abs_ux * ahy + _CORRIDOR_EPS
            self.bounds[slot, 0] = x - ex
            self.bounds[slot, 1] = y - ey
            self.bounds[slot, 2] = x + ex
            self.bounds[slot, 3] = y + ey
            self.kinds[slot] = 0
        self.cx[slot] = x
        self.cy[slot] = y
        self.hx[slot] = ahx
        self.hy[slot] = ahy
        self.ux[slot] = ux_v
        self.uy[slot] = uy_v
        self.r_box[slot] = math.hypot(ahx, ahy)
        self.entry_hw[slot] = 0.0
        self.polylines[slot] = None
        self.geoms[slot] = None
        if self._py_corr_cache is not None:
            self._py_corr_cache.pop(slot, None)
        self.lazy_spec[slot] = ("box", box)
        self.lazy_count += 1
        self._geom_map[geometry_id] = None

    def upsert_open_loop_boxes(self, tracks: List[Any], cpp_mod: Optional[Any] = None) -> List[str]:
        """Batch-insert open-loop TrackedObjects as lazy OBBs and return their track tokens."""
        n_tracks = len(tracks)
        if n_tracks == 0:
            return []
        self._sync_mode()
        exact_mode = self._mat_mode == 2
        self.version += 1
        self._ensure_capacity(len(self.ids) + n_tracks)
        if cpp_mod is not None:
            upsert_c = getattr(cpp_mod, "upsert_open_loop_boxes_c", None)
            if upsert_c is not None:
                track_ids, next_seq, lazy_delta = upsert_c(
                    tracks,
                    self.id_to_slot,
                    self.ids,
                    self.geoms,
                    self.lazy_spec,
                    self.polylines,
                    self._geom_map,
                    self.bounds,
                    self.kinds,
                    self.cx,
                    self.cy,
                    self.hx,
                    self.hy,
                    self.ux,
                    self.uy,
                    self.r_box,
                    self.entry_hw,
                    self.order_seq,
                    self._next_seq,
                    _CORRIDOR_EPS,
                    1 if exact_mode else 0,
                )
                self._next_seq = next_seq
                self.lazy_count += lazy_delta
                return track_ids
        id_to_slot = self.id_to_slot
        ids = self.ids
        geoms = self.geoms
        lazy_spec = self.lazy_spec
        polylines = self.polylines
        bounds = self.bounds
        kinds = self.kinds
        cx_arr = self.cx
        cy_arr = self.cy
        hx_arr = self.hx
        hy_arr = self.hy
        ux_arr = self.ux
        uy_arr = self.uy
        r_box_arr = self.r_box
        entry_hw_arr = self.entry_hw
        order_seq_arr = self.order_seq
        next_seq = self._next_seq
        geom_map = self._geom_map
        cos_fn = math.cos
        sin_fn = math.sin
        hypot_fn = math.hypot
        isfinite_fn = math.isfinite
        eps = _CORRIDOR_EPS
        lazy_delta = 0
        track_ids: List[str] = []
        append_tid = track_ids.append

        for track in tracks:
            tok = track._metadata.track_token
            append_tid(tok)
            box = track._box
            c = box._center
            x = c.x
            y = c.y
            h = c.heading
            hx_v = 0.5 * box._length
            hy_v = 0.5 * box._width
            is_fin = isfinite_fn(x) and isfinite_fn(y) and isfinite_fn(h) and isfinite_fn(hx_v) and isfinite_fn(hy_v)
            eager_geom = box.geometry if not is_fin else None
            slot = id_to_slot.get(tok)
            if slot is None:
                slot = len(ids)
                id_to_slot[tok] = slot
                order_seq_arr[slot] = next_seq
                next_seq += 1
                ids.append(tok)
                geoms.append(None)
                lazy_spec.append(None)
                polylines.append(None)
            elif geoms[slot] is None:
                lazy_delta -= 1

            ahx = abs(hx_v)
            ahy = abs(hy_v)
            if not is_fin:
                ux_v = math.nan
                uy_v = math.nan
                bounds[slot, 0] = -math.inf
                bounds[slot, 1] = -math.inf
                bounds[slot, 2] = math.inf
                bounds[slot, 3] = math.inf
                kinds[slot] = 2
            else:
                ux_v = cos_fn(h)
                uy_v = sin_fn(h)
                if not exact_mode and abs(h) > 1e6:
                    hp = h + 0.5 * math.pi
                    chp = cos_fn(hp)
                    shp = sin_fn(hp)
                    ex_orth = abs(ux_v) * ahx + abs(uy_v) * ahy
                    ey_orth = abs(uy_v) * ahx + abs(ux_v) * ahy
                    ex_shear = abs(ux_v) * ahx + abs(chp) * ahy
                    ey_shear = abs(uy_v) * ahx + abs(shp) * ahy
                    ex = (ex_orth if ex_orth > ex_shear else ex_shear) + eps
                    ey = (ey_orth if ey_orth > ey_shear else ey_shear) + eps
                    bounds[slot, 0] = x - ex
                    bounds[slot, 1] = y - ey
                    bounds[slot, 2] = x + ex
                    bounds[slot, 3] = y + ey
                    kinds[slot] = 2
                else:
                    abs_ux = abs(ux_v)
                    abs_uy = abs(uy_v)
                    ex = abs_ux * ahx + abs_uy * ahy + eps
                    ey = abs_uy * ahx + abs_ux * ahy + eps
                    bounds[slot, 0] = x - ex
                    bounds[slot, 1] = y - ey
                    bounds[slot, 2] = x + ex
                    bounds[slot, 3] = y + ey
                    kinds[slot] = 0
            cx_arr[slot] = x
            cy_arr[slot] = y
            hx_arr[slot] = ahx
            hy_arr[slot] = ahy
            ux_arr[slot] = ux_v
            uy_arr[slot] = uy_v
            r_box_arr[slot] = hypot_fn(ahx, ahy)
            entry_hw_arr[slot] = 0.0
            polylines[slot] = None
            if eager_geom is not None:
                geoms[slot] = eager_geom
                lazy_spec[slot] = None
                geom_map[tok] = eager_geom
            else:
                geoms[slot] = None
                lazy_spec[slot] = ("box", box)
                lazy_delta += 1
                geom_map[tok] = None
        self._next_seq = next_seq
        self.lazy_count += lazy_delta
        return track_ids

    def upsert_idm(
        self,
        geometry_id: str,
        pts_xy: np.ndarray,
        half_w: float,
        box: OrientedBox,
        poly_holder: List[Optional[Any]],
        cpp_mod: Any,
    ) -> None:
        """Insert or update an IDMAgent projected footprint lazily (kind=1) with zero Shapely calls."""
        self._sync_mode()
        exact_mode = self._mat_mode == 2
        self.version += 1
        slot, _ = self._alloc_or_get_slot(geometry_id)
        upsert_c = getattr(cpp_mod, "upsert_idm_c", None)
        if upsert_c is not None:
            self.lazy_count += upsert_c(
                slot,
                geometry_id,
                pts_xy,
                half_w,
                box,
                poly_holder,
                self.geoms,
                self.lazy_spec,
                self.polylines,
                self._geom_map,
                self.bounds,
                self.kinds,
                self.cx,
                self.cy,
                self.hx,
                self.hy,
                self.ux,
                self.uy,
                self.r_box,
                self.entry_hw,
                _CORRIDOR_EPS,
                1 if exact_mode else 0,
            )
            return
        c = box._center
        x = c.x
        y = c.y
        h = c.heading
        hx_v = 0.5 * box._length
        hy_v = 0.5 * box._width
        ahx = abs(hx_v)
        ahy = abs(hy_v)
        is_fin = math.isfinite(x) and math.isfinite(y) and math.isfinite(h) and math.isfinite(hx_v) and math.isfinite(hy_v)
        if not is_fin:
            _ = box.geometry
            ux_v = math.nan
            uy_v = math.nan
            self.bounds[slot, 0] = -math.inf
            self.bounds[slot, 1] = -math.inf
            self.bounds[slot, 2] = math.inf
            self.bounds[slot, 3] = math.inf
            slot_kind = 2
        else:
            ux_v = math.cos(h)
            uy_v = math.sin(h)
            if not exact_mode and abs(h) > 1e6:
                hp = h + 0.5 * math.pi
                chp = math.cos(hp)
                shp = math.sin(hp)
                ex_orth = abs(ux_v) * ahx + abs(uy_v) * ahy
                ey_orth = abs(uy_v) * ahx + abs(ux_v) * ahy
                ex_shear = abs(ux_v) * ahx + abs(chp) * ahy
                ey_shear = abs(uy_v) * ahx + abs(shp) * ahy
                ex = ex_orth if ex_orth > ex_shear else ex_shear
                ey = ey_orth if ey_orth > ey_shear else ey_shear
                slot_kind = 2
            else:
                abs_ux = abs(ux_v)
                abs_uy = abs(uy_v)
                ex = abs_ux * ahx + abs_uy * ahy
                ey = abs_uy * ahx + abs_ux * ahy
                slot_kind = 1
            if cpp_mod is not None:
                pminx, pminy, pmaxx, pmaxy = cpp_mod.polyline_aabb(pts_xy, half_w)
            else:
                xs = pts_xy[:, 0]
                ys = pts_xy[:, 1]
                pminx = float(xs.min()) - half_w
                pminy = float(ys.min()) - half_w
                pmaxx = float(xs.max()) + half_w
                pmaxy = float(ys.max()) + half_w
            b_minx = x - ex
            b_miny = y - ey
            b_maxx = x + ex
            b_maxy = y + ey
            eps = _CORRIDOR_EPS
            self.bounds[slot, 0] = (pminx if pminx < b_minx else b_minx) - eps
            self.bounds[slot, 1] = (pminy if pminy < b_miny else b_miny) - eps
            self.bounds[slot, 2] = (pmaxx if pmaxx > b_maxx else b_maxx) + eps
            self.bounds[slot, 3] = (pmaxy if pmaxy > b_maxy else b_maxy) + eps
        self.kinds[slot] = slot_kind
        self.cx[slot] = x
        self.cy[slot] = y
        self.hx[slot] = ahx
        self.hy[slot] = ahy
        self.ux[slot] = ux_v
        self.uy[slot] = uy_v
        self.r_box[slot] = math.hypot(ahx, ahy)
        self.entry_hw[slot] = half_w
        self.polylines[slot] = pts_xy
        py_cache = getattr(self, "_py_corr_cache", None)
        if py_cache is not None:
            py_cache.pop(slot, None)
        self.lazy_spec[slot] = ("idm", pts_xy, half_w, box, poly_holder)
        cached_poly = poly_holder[0]
        if cached_poly is not None:
            self.geoms[slot] = cached_poly
            self._geom_map[geometry_id] = cached_poly
        else:
            self.geoms[slot] = None
            self.lazy_count += 1
            self._geom_map[geometry_id] = None

    def upsert_idm_path_range_exact(
        self,
        geometry_id: str,
        prog_arr: np.ndarray,
        xy_arr: np.ndarray,
        start_p: float,
        end_p: float,
        half_w: float,
        box: OrientedBox,
        inner_spec: Any,
        cpp_mod: Any,
        prog_list: Optional[Any] = None,
    ) -> None:
        """Insert or update an exact local-origin path-range corridor + box union (kind=1) without UTM rounding."""
        self._sync_mode(2)
        self.version += 1
        slot, _ = self._alloc_or_get_slot(geometry_id)
        hw = abs(float(half_w))
        sp = float(start_p)
        ep = float(end_p)
        corr_holder: List[Optional[Any]] = [None]
        lazy_spec_obj = ("exact_path_range", prog_arr, xy_arr, sp, ep, hw, box, inner_spec, prog_list, corr_holder)
        upsert_c = getattr(cpp_mod, "upsert_idm_path_range_exact_c", None) if cpp_mod is not None else None
        if upsert_c is not None:
            exact_cap = self.get_exact_cache_cap(cpp_mod)
            self.lazy_count += upsert_c(
                slot,
                geometry_id,
                prog_arr,
                xy_arr,
                sp,
                ep,
                hw,
                box,
                lazy_spec_obj,
                self.geoms,
                self.lazy_spec,
                self.polylines,
                self._geom_map,
                self.bounds,
                self.kinds,
                self.cx,
                self.cy,
                self.hx,
                self.hy,
                self.ux,
                self.uy,
                self.r_box,
                self.entry_hw,
                exact_cap,
            )
            if self._py_corr_cache is not None:
                self._py_corr_cache.pop(slot, None)
            return

        c = box._center
        x = float(c.x)
        y = float(c.y)
        h = float(c.heading)
        ahx = abs(0.5 * float(box._length))
        ahy = abs(0.5 * float(box._width))
        is_fin = math.isfinite(x) and math.isfinite(y) and math.isfinite(h) and math.isfinite(ahx) and math.isfinite(ahy) and math.isfinite(hw)
        if not is_fin:
            ux_v = math.nan
            uy_v = math.nan
            self.bounds[slot, 0] = -math.inf
            self.bounds[slot, 1] = -math.inf
            self.bounds[slot, 2] = math.inf
            self.bounds[slot, 3] = math.inf
            slot_kind = 2
        else:
            ux_v = math.cos(h)
            uy_v = math.sin(h)
            ex = abs(ux_v) * ahx + abs(uy_v) * ahy
            ey = abs(uy_v) * ahx + abs(ux_v) * ahy
            b_px = _utm_aabb_pad(x - ex, x + ex)
            b_py = _utm_aabb_pad(y - ey, y + ey)
            minx = x - ex - b_px
            miny = y - ey - b_py
            maxx = x + ex + b_px
            maxy = y + ey + b_py
            plist = prog_list if prog_list is not None else prog_arr.tolist()
            corr = build_corridor_from_path_range_py(plist, xy_arr, sp, ep, hw, False)
            corr_holder[0] = corr
            if corr.seg_obbs:
                if corr.minx < minx:
                    minx = corr.minx
                if corr.miny < miny:
                    miny = corr.miny
                if corr.maxx > maxx:
                    maxx = corr.maxx
                if corr.maxy > maxy:
                    maxy = corr.maxy
            self.bounds[slot, 0] = minx
            self.bounds[slot, 1] = miny
            self.bounds[slot, 2] = maxx
            self.bounds[slot, 3] = maxy
            slot_kind = 1
        self.kinds[slot] = slot_kind
        self.cx[slot] = x
        self.cy[slot] = y
        self.hx[slot] = ahx
        self.hy[slot] = ahy
        self.ux[slot] = ux_v
        self.uy[slot] = uy_v
        self.r_box[slot] = math.hypot(ahx, ahy)
        self.entry_hw[slot] = hw
        self.polylines[slot] = None
        if self._py_corr_cache is not None:
            self._py_corr_cache.pop(slot, None)
        self.lazy_spec[slot] = lazy_spec_obj
        self.geoms[slot] = None
        self.lazy_count += 1
        self._geom_map[geometry_id] = None

    def upsert_corridor_rel_exact(
        self,
        geometry_id: str,
        ox: float,
        oy: float,
        pts_rel: np.ndarray,
        half_w: float,
        square_caps: bool,
        box: OrientedBox,
        materialize_fn: Callable[[], Any],
        cpp_mod: Any,
    ) -> None:
        """Insert or update an exact local-origin corridor + box union (kind=1) supporting flat or square caps."""
        self._sync_mode(2)
        self.version += 1
        slot, _ = self._alloc_or_get_slot(geometry_id)
        ox_f = float(ox)
        oy_f = float(oy)
        hw = abs(float(half_w))
        sq = bool(square_caps)
        pts_arr = np.ascontiguousarray(pts_rel, dtype=np.float64)
        corr_holder: List[Optional[Any]] = [None]
        lazy_spec_obj = ("exact_corridor_rel", ox_f, oy_f, pts_arr, hw, sq, box, materialize_fn, corr_holder)
        upsert_c = getattr(cpp_mod, "upsert_corridor_rel_exact_c", None) if cpp_mod is not None else None
        if upsert_c is not None:
            exact_cap = self.get_exact_cache_cap(cpp_mod)
            self.lazy_count += upsert_c(
                slot,
                geometry_id,
                ox_f,
                oy_f,
                pts_arr,
                hw,
                1 if sq else 0,
                box,
                lazy_spec_obj,
                self.geoms,
                self.lazy_spec,
                self.polylines,
                self._geom_map,
                self.bounds,
                self.kinds,
                self.cx,
                self.cy,
                self.hx,
                self.hy,
                self.ux,
                self.uy,
                self.r_box,
                self.entry_hw,
                exact_cap,
            )
            if self._py_corr_cache is not None:
                self._py_corr_cache.pop(slot, None)
            return

        c = box._center
        x = float(c.x)
        y = float(c.y)
        h = float(c.heading)
        ahx = abs(0.5 * float(box._length))
        ahy = abs(0.5 * float(box._width))
        is_fin = (
            math.isfinite(ox_f)
            and math.isfinite(oy_f)
            and math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(h)
            and math.isfinite(ahx)
            and math.isfinite(ahy)
            and math.isfinite(hw)
            and bool(np.all(np.isfinite(pts_arr)))
        )
        if not is_fin:
            ux_v = math.nan
            uy_v = math.nan
            self.bounds[slot, 0] = -math.inf
            self.bounds[slot, 1] = -math.inf
            self.bounds[slot, 2] = math.inf
            self.bounds[slot, 3] = math.inf
            slot_kind = 2
        else:
            ux_v = math.cos(h)
            uy_v = math.sin(h)
            ex = abs(ux_v) * ahx + abs(uy_v) * ahy
            ey = abs(uy_v) * ahx + abs(ux_v) * ahy
            b_px = _utm_aabb_pad(x - ex, x + ex)
            b_py = _utm_aabb_pad(y - ey, y + ey)
            minx = x - ex - b_px
            miny = y - ey - b_py
            maxx = x + ex + b_px
            maxy = y + ey + b_py
            m = int(pts_arr.shape[0])
            pts_rel_list = [(float(pts_arr[i, 0]), float(pts_arr[i, 1])) for i in range(m)]
            corr = ExactCorridorPy(ox_f, oy_f, pts_rel_list, hw, sq)
            corr_holder[0] = corr
            if corr.seg_obbs:
                if corr.minx < minx:
                    minx = corr.minx
                if corr.miny < miny:
                    miny = corr.miny
                if corr.maxx > maxx:
                    maxx = corr.maxx
                if corr.maxy > maxy:
                    maxy = corr.maxy
            self.bounds[slot, 0] = minx
            self.bounds[slot, 1] = miny
            self.bounds[slot, 2] = maxx
            self.bounds[slot, 3] = maxy
            slot_kind = 1
        self.kinds[slot] = slot_kind
        self.cx[slot] = x
        self.cy[slot] = y
        self.hx[slot] = ahx
        self.hy[slot] = ahy
        self.ux[slot] = ux_v
        self.uy[slot] = uy_v
        self.r_box[slot] = math.hypot(ahx, ahy)
        self.entry_hw[slot] = hw
        self.polylines[slot] = None
        if self._py_corr_cache is not None:
            self._py_corr_cache.pop(slot, None)
        self.lazy_spec[slot] = lazy_spec_obj
        self.geoms[slot] = None
        self.lazy_count += 1
        self._geom_map[geometry_id] = None

    @staticmethod
    def _materialize_spec_inner(spec: Tuple[Any, ...]) -> Any:
        if spec[0] == "box":
            return spec[1].geometry
        if spec[0] == "idm_agent":
            return spec[1].projected_footprint
        if spec[0] == "exact_path_range":
            inner = spec[7]
            if isinstance(inner, tuple) and len(inner) >= 2 and inner[0] == "idm_agent":
                return inner[1].projected_footprint
            if callable(inner):
                return inner()
            _, prog_arr_s, xy_arr_s, sp_s, ep_s, hw_s, box_s, _, prog_list_s, _ = spec
            plist = prog_list_s if prog_list_s is not None else prog_arr_s.tolist()
            if len(plist) >= 2:
                p_lo = plist[0]
                p_hi = plist[-1]
                s0 = p_lo if not (sp_s > p_lo) else (p_hi if sp_s > p_hi else sp_s)
                e0 = p_lo if not (ep_s > p_lo) else (p_hi if ep_s > p_hi else ep_s)
                if e0 < s0:
                    e0 = s0
                pts_sliced = _fast_path_trim_xy(
                    plist,
                    xy_arr_s[:, 0].tolist(),
                    xy_arr_s[:, 1].tolist(),
                    xy_arr_s,
                    s0,
                    e0,
                    progress_arr=prog_arr_s,
                )
            else:
                pts_sliced = xy_arr_s
            return fast_union_pair(fast_flat_buffer_linestring(pts_sliced, hw_s), box_s.geometry)
        if spec[0] == "exact_corridor_rel":
            return spec[7]()
        _, pts_xy, half_w, box, poly_holder = spec
        geom = poly_holder[0]
        if geom is None:
            box_geom = box.geometry
            geom = fast_union_pair(fast_flat_buffer_linestring(pts_xy, half_w), box_geom)
            poly_holder[0] = geom
        return geom

    def materialize_slot(self, slot: int) -> Any:
        self._sync_mode()
        geom = self.geoms[slot]
        if geom is not None:
            return geom
        spec = self.lazy_spec[slot]
        assert spec is not None
        geom = self._materialize_spec_inner(spec)
        self.geoms[slot] = geom
        self.lazy_count -= 1
        self._geom_map[self.ids[slot]] = geom
        return geom

    def materialize_all(self) -> None:
        self._sync_mode()
        if self.lazy_count <= 0:
            return
        for slot in range(len(self.ids)):
            if self.geoms[slot] is None:
                self.materialize_slot(slot)

    def remove(self, geometry_id: str) -> None:
        slot = self.id_to_slot.pop(geometry_id, None)
        if slot is None:
            return
        self.version += 1
        if self.geoms[slot] is None:
            self.lazy_count -= 1
        last = len(self.ids) - 1
        if slot != last:
            last_id = self.ids[last]
            self.ids[slot] = last_id
            self.geoms[slot] = self.geoms[last]
            self.lazy_spec[slot] = self.lazy_spec[last]
            self.polylines[slot] = self.polylines[last]
            self.bounds[slot] = self.bounds[last]
            self.kinds[slot] = self.kinds[last]
            self.cx[slot] = self.cx[last]
            self.cy[slot] = self.cy[last]
            self.hx[slot] = self.hx[last]
            self.hy[slot] = self.hy[last]
            self.ux[slot] = self.ux[last]
            self.uy[slot] = self.uy[last]
            self.r_box[slot] = self.r_box[last]
            self.entry_hw[slot] = self.entry_hw[last]
            self.order_seq[slot] = self.order_seq[last]
            self.id_to_slot[last_id] = slot
        self.ids.pop()
        self.geoms.pop()
        self.lazy_spec.pop()
        self.polylines.pop()
        py_cache = getattr(self, "_py_corr_cache", None)
        if py_cache is not None:
            if slot != last and last in py_cache:
                py_cache[slot] = py_cache.pop(last)
            else:
                py_cache.pop(slot, None)
        if self._exact_cache_cap is not None:
            from nuplan._fast.geometry_cpp import get_fast_sim_cpp

            cpp_mod = get_fast_sim_cpp()
            swap_c = getattr(cpp_mod, "exact_corridor_cache_swap_pop_c", None) if cpp_mod is not None else None
            if swap_c is not None:
                swap_c(self._exact_cache_cap, slot, last)
            else:
                self._exact_cache_cap = None

    def remove_batch(self, geometry_ids: Any, cpp_mod: Any) -> bool:
        """Batch-remove geometry IDs from both ``_geom_map`` and slot tables in C++."""
        rm_c = getattr(cpp_mod, "remove_batch_c", None)
        if rm_c is None:
            return False
        removed, lazy_delta = rm_c(
            geometry_ids,
            self._geom_map,
            self.id_to_slot,
            self.ids,
            self.geoms,
            self.lazy_spec,
            self.polylines,
            self.bounds,
            self.kinds,
            self.cx,
            self.cy,
            self.hx,
            self.hy,
            self.ux,
            self.uy,
            self.r_box,
            self.entry_hw,
            self.order_seq,
            self._exact_cache_cap,
        )
        if removed:
            self.version += removed
            self.lazy_count += lazy_delta
            if self._py_corr_cache is not None:
                self._py_corr_cache.clear()
        return True

    def intersects_dict(self, geometry: Any) -> Dict[str, Any]:
        """Fast AABB prefilter + lazy materialization preserving insertion order for ``STRTreeOccupancyMap.intersects``."""
        self._sync_mode()
        if not self._geom_map:
            return {}
        gb = geometry.bounds
        if not gb:
            return {}
        n = len(self.ids)
        b = self.bounds[:n]
        x0, y0, x1, y1 = gb
        cand = np.flatnonzero((b[:, 0] <= x1) & (b[:, 2] >= x0) & (b[:, 1] <= y1) & (b[:, 3] >= y0))
        if len(cand) == 0:
            return {}
        ids = self.ids
        geoms = self.geoms
        hit_slots: List[Tuple[int, str, Any]] = []
        order_seq = self.order_seq
        inter_fn = _SHAPELY_INTERSECTS if _HAS_SHAPELY_LIB else None
        for i in cand.tolist():
            g = geoms[i]
            if g is None:
                g = self.materialize_slot(i)
            if inter_fn is not None:
                if inter_fn(g, geometry):
                    hit_slots.append((int(order_seq[i]), ids[i], g))
            elif g.intersects(geometry):
                hit_slots.append((int(order_seq[i]), ids[i], g))
        if len(hit_slots) > 1:
            hit_slots.sort(key=lambda item: item[0])
        return {gid: g for _, gid, g in hit_slots}

    def corridor_query_nearest(
        self,
        agent_token: str,
        q_pts: np.ndarray,
        q_half_w: float,
        q_buf_fn: Callable[[], Any],
        cpp_mod: Any,
        occ_map_cls: Type[Any],
    ) -> Optional[Tuple[str, Any, float]]:
        """Run C++20 tight corridor prefilter + lazy Shapely verification + exact nearest query.

        Returns ``None`` if only ``agent_token`` itself intersects its corridor (free road),
        otherwise returns ``(nearest_id, nearest_geom, relative_distance)`` bit-exact to
        ``self.intersects(q_buf).get_nearest_entry_to(agent_token)``.
        """
        self._sync_mode()
        self_slot = self.id_to_slot.get(agent_token)
        assert self_slot is not None, "Agent's baseline does not intersect the agent itself"
        if is_exact_math_mode():
            q_corr = build_corridor_from_pts_py(q_pts, q_half_w, False)
            return corridor_query_nearest_exact_py(self, self_slot, q_corr)
        n = len(self.ids)
        cqn_geos = getattr(cpp_mod, "corridor_query_nearest_geos", None) if cpp_mod is not None else None
        if cqn_geos is not None and cpp_mod.geos_bridge_available():
            res = cqn_geos(
                q_pts,
                q_half_w,
                n,
                self.bounds,
                self.kinds,
                self.cx,
                self.cy,
                self.hx,
                self.hy,
                self.ux,
                self.uy,
                self.polylines,
                self.entry_hw,
                self_slot,
                0.005,
                agent_token,
                self.ids,
                self.geoms,
                self.lazy_spec,
                self._geom_map,
            )
            if res is None:
                return None
            if len(res) == 4:
                best_gid, best_geom, dist, lazy_delta = res
                self.lazy_count += lazy_delta
                return best_gid, best_geom, dist
            tag, lazy_delta = res
            self.lazy_count += lazy_delta
            if tag is None:
                return None
            # Exact distance tie ("TIE"): fall back to vanilla STRtree tie-breaking.
            q_buf = q_buf_fn()
            self.materialize_all()
            self_geom = self.geoms[self_slot]
            full_occ = occ_map_cls(self._geom_map)
            full_tree, full_idx = full_occ._build_strtree()
            hit_indices = full_tree.query(q_buf)
            hit_map: Dict[str, Any] = {
                full_idx[id(g)]: g for g in full_tree.geometries.take(hit_indices) if g.intersects(q_buf)
            }
            if len(hit_map) <= 1:
                return None
            sub = occ_map_cls(hit_map)
            strtree, index_by_id = sub._build_strtree(agent_token)
            nearest = strtree.geometries.take(strtree.nearest(self_geom))
            return index_by_id[id(nearest)], nearest, fast_nearest_distance(self_geom, nearest)

        prefilter_obb = getattr(cpp_mod, "corridor_prefilter_obb", None)
        if prefilter_obb is not None:
            cands_lb = prefilter_obb(
                q_pts,
                q_half_w,
                n,
                self.bounds,
                self.kinds,
                self.cx,
                self.cy,
                self.hx,
                self.hy,
                self.ux,
                self.uy,
                self.polylines,
                self.entry_hw,
                self_slot,
                0.005,
            )
            if not cands_lb:
                return None

            ids = self.ids
            geoms = self.geoms
            q_buf: Optional[Any] = None
            self_geom: Optional[Any] = None
            best_d = math.inf
            best_gid = ""
            best_geom: Optional[Any] = None
            has_hit = False
            has_tie = False
            n_cands = len(cands_lb)
            dist_fn = _SHAPELY_DIST if _HAS_SHAPELY_LIB else shapely.distance
            inter_fn = _SHAPELY_INTERSECTS if _HAS_SHAPELY_LIB else None

            for pos, (idx, d_lb, status) in enumerate(cands_lb):
                if has_hit and d_lb > best_d:
                    break
                gid = ids[idx]
                if gid in agent_token:
                    continue
                geom = geoms[idx]
                if geom is None:
                    geom = self.materialize_slot(idx)
                if status != 2:
                    if q_buf is None:
                        q_buf = q_buf_fn()
                    if inter_fn is not None:
                        if not inter_fn(geom, q_buf):
                            continue
                    elif not geom.intersects(q_buf):
                        continue

                if not has_hit and pos == n_cands - 1:
                    if self_geom is None:
                        self_geom = geoms[self_slot]
                        if self_geom is None:
                            self_geom = self.materialize_slot(self_slot)
                    return gid, geom, fast_nearest_distance(self_geom, geom)

                if self_geom is None:
                    self_geom = geoms[self_slot]
                    if self_geom is None:
                        self_geom = self.materialize_slot(self_slot)
                d = float(dist_fn(self_geom, geom))
                if not has_hit or d < best_d:
                    best_d = d
                    best_gid = gid
                    best_geom = geom
                    has_hit = True
                    has_tie = False
                elif d == best_d:
                    has_tie = True

            if not has_hit:
                return None
            assert self_geom is not None and best_geom is not None
            if not has_tie:
                return best_gid, best_geom, fast_nearest_distance(self_geom, best_geom)

            # Exact tie: fall back to exact vanilla STRtree query + tie-breaking so
            # R-tree leaf ordering matches vanilla STRTreeOccupancyMap.intersects() identically.
            if q_buf is None:
                q_buf = q_buf_fn()
            self.materialize_all()
            full_occ = occ_map_cls(self._geom_map)
            full_tree, full_idx = full_occ._build_strtree()
            hit_indices = full_tree.query(q_buf)
            hit_map: Dict[str, Any] = {
                full_idx[id(g)]: g for g in full_tree.geometries.take(hit_indices) if g.intersects(q_buf)
            }
            sub = occ_map_cls(hit_map)
            strtree, index_by_id = sub._build_strtree(agent_token)
            nearest_index = strtree.nearest(self_geom)
            nearest = strtree.geometries.take(nearest_index)
            p1, p2 = nearest_points(self_geom, nearest)
            return index_by_id[id(nearest)], nearest, p1.distance(p2)

        cands = cpp_mod.corridor_prefilter(
            q_pts,
            q_half_w,
            n,
            self.bounds,
            self.kinds,
            self.cx,
            self.cy,
            self.r_box,
            self.polylines,
            self.entry_hw,
            self_slot,
            _CORRIDOR_EPS,
        )
        if not cands:
            return None

        q_buf = q_buf_fn()
        ids = self.ids
        geoms = self.geoms
        hit_ids: List[str] = []
        hit_geoms: List[Any] = []
        for idx in cands:
            gid = ids[idx]
            if gid in agent_token:
                continue
            geom = geoms[idx]
            if geom is None:
                geom = self.materialize_slot(idx)
            if geom.intersects(q_buf):
                hit_ids.append(gid)
                hit_geoms.append(geom)

        if not hit_geoms:
            return None

        self_geom = geoms[self_slot]
        if self_geom is None:
            self_geom = self.materialize_slot(self_slot)

        if len(hit_geoms) == 1:
            nearest = hit_geoms[0]
            return hit_ids[0], nearest, fast_nearest_distance(self_geom, nearest)

        dists = shapely.distance(self_geom, hit_geoms)
        min_d = float(np.min(dists))
        matches = np.flatnonzero(dists == min_d)
        if len(matches) == 1:
            k = int(matches[0])
            nearest = hit_geoms[k]
            return hit_ids[k], nearest, fast_nearest_distance(self_geom, nearest)

        # Exact tie: fall back to exact vanilla STRtree query + tie-breaking so
        # R-tree leaf ordering matches vanilla STRTreeOccupancyMap.intersects() identically.
        self.materialize_all()
        full_occ = occ_map_cls(self._geom_map)
        full_tree, full_idx = full_occ._build_strtree()
        hit_indices = full_tree.query(q_buf)
        hit_map: Dict[str, Any] = {
            full_idx[id(g)]: g for g in full_tree.geometries.take(hit_indices) if g.intersects(q_buf)
        }
        sub = occ_map_cls(hit_map)
        strtree, index_by_id = sub._build_strtree(agent_token)
        nearest_index = strtree.nearest(self_geom)
        nearest = strtree.geometries.take(nearest_index)
        p1, p2 = nearest_points(self_geom, nearest)
        return index_by_id[id(nearest)], nearest, p1.distance(p2)

    def corridor_query_nearest_path(
        self,
        agent_token: str,
        agent: Any,
        q_half_w: float,
        cpp_mod: Any,
        occ_map_cls: Type[Any],
        exact_mode: Optional[bool] = None,
    ) -> Optional[Tuple[str, Any, float]]:
        """Zero-alloc path-slicing C++20 GEOS corridor query for IDM agents."""
        if exact_mode is None:
            exact_mode = is_exact_math_mode()
        self._sync_mode(2 if exact_mode else (1 if is_fast_enabled() else 0))
        self_slot = self.id_to_slot.get(agent_token)
        assert self_slot is not None, "Agent's baseline does not intersect the agent itself"
        n = len(self.ids)
        if exact_mode:
            path = agent._path
            p = agent._state.progress
            lo = agent._fast_path_start
            hi = agent._fast_path_end
            bp = lo if not (p > lo) else (hi if p > hi else p)
            cqn_exact = getattr(cpp_mod, "corridor_query_nearest_path_exact_c", None) if cpp_mod is not None else None
            if cqn_exact is not None:
                pre_cap = getattr(path, "_fast_pre_segs_cap", None)
                if pre_cap is None or getattr(path, "_fast_pre_segs_hw", None) != q_half_w:
                    build_pre = getattr(cpp_mod, "build_precomputed_path_segments_c", None)
                    if build_pre is not None:
                        pre_cap = build_pre(path._xy_arr, q_half_w)
                        path._fast_pre_segs_cap = pre_cap
                        path._fast_pre_segs_hw = q_half_w
                return cqn_exact(
                    path._progress_arr,
                    path._xy_arr,
                    bp,
                    q_half_w,
                    n,
                    self_slot,
                    self._cpp_state,
                    self.get_exact_cache_cap(cpp_mod),
                    pre_cap,
                )
            q_corr = build_corridor_from_path_tail_py(path._progress_list, path._xy_arr, bp, q_half_w)
            return corridor_query_nearest_exact_py(self, self_slot, q_corr)
        cqn_path = getattr(cpp_mod, "corridor_query_nearest_path_geos", None) if cpp_mod is not None else None
        if cqn_path is not None and cpp_mod.geos_bridge_available():
            path = agent._path
            p = agent._state.progress
            lo = agent._fast_path_start
            hi = agent._fast_path_end
            bp = lo if not (p > lo) else (hi if p > hi else p)
            res = cqn_path(
                path._progress_arr,
                path._xy_arr,
                bp,
                q_half_w,
                n,
                self_slot,
                0.005,
                agent_token,
                self._cpp_state,
            )
            if res is None:
                return None
            if len(res) == 4:
                best_gid, best_geom, dist, lazy_delta = res
                self.lazy_count += lazy_delta
                return best_gid, best_geom, dist
            tag, lazy_delta = res
            self.lazy_count += lazy_delta
            if tag is None:
                return None
            # Exact distance tie ("TIE"): fall back to vanilla STRtree tie-breaking.
            q_buf = agent._fast_get_path_to_go_buffer()
            self.materialize_all()
            self_geom = self.geoms[self_slot]
            full_occ = occ_map_cls(self._geom_map)
            full_tree, full_idx = full_occ._build_strtree()
            hit_indices = full_tree.query(q_buf)
            hit_map: Dict[str, Any] = {
                full_idx[id(g)]: g for g in full_tree.geometries.take(hit_indices) if g.intersects(q_buf)
            }
            if len(hit_map) <= 1:
                return None
            sub = occ_map_cls(hit_map)
            strtree, index_by_id = sub._build_strtree(agent_token)
            nearest = strtree.geometries.take(strtree.nearest(self_geom))
            return index_by_id[id(nearest)], nearest, fast_nearest_distance(self_geom, nearest)
        return self.corridor_query_nearest(
            agent_token=agent_token,
            q_pts=agent._fast_get_path_to_go_xy(),
            q_half_w=q_half_w,
            q_buf_fn=agent._fast_get_path_to_go_buffer,
            cpp_mod=cpp_mod,
            occ_map_cls=occ_map_cls,
        )

    def _planner_tie_fallback(
        self,
        ego_token: str,
        ego_box: OrientedBox,
        q_poly: Any,
        occ_map_cls: Type[Any],
    ) -> Optional[Tuple[str, Any, float]]:
        self.materialize_all()
        full_occ = occ_map_cls(self._geom_map)
        full_tree, full_idx = full_occ._build_strtree()
        hit_indices = full_tree.query(q_poly)
        hit_map: Dict[str, Any] = {
            full_idx[id(g)]: g for g in full_tree.geometries.take(hit_indices) if g.intersects(q_poly)
        }
        if not hit_map:
            return None
        ego_geom = ego_box.geometry
        hit_map[ego_token] = ego_geom
        sub = occ_map_cls(hit_map)
        strtree, index_by_id = sub._build_strtree(ego_token)
        nearest = strtree.geometries.take(strtree.nearest(ego_geom))
        return index_by_id[id(nearest)], nearest, fast_nearest_distance(ego_geom, nearest)

    def planner_corridor_query_nearest(
        self,
        ego_token: str,
        q_pts: np.ndarray,
        q_half_w: float,
        ego_box: OrientedBox,
        q_poly_fn: Callable[[], Any],
        cpp_mod: Any,
        occ_map_cls: Type[Any],
    ) -> Optional[Tuple[str, Any, float]]:
        """C++20 square-cap + ego-box corridor query for ``AbstractIDMPlanner._get_leading_object``."""
        self._sync_mode()
        n = len(self.ids)
        if n == 0:
            return None
        if is_exact_math_mode():
            q_corr = build_corridor_from_pts_py(q_pts, q_half_w, True)
            return planner_corridor_query_nearest_exact_py(self, q_corr, ego_box, ego_token)
        pqn_geos = getattr(cpp_mod, "planner_corridor_query_nearest_geos", None) if cpp_mod is not None else None
        if pqn_geos is not None and cpp_mod.geos_bridge_available():
            ec = ego_box._center
            res = pqn_geos(
                q_pts,
                q_half_w,
                ec.x,
                ec.y,
                ec.heading,
                ego_box._width,
                ego_box._length,
                n,
                self.bounds,
                self.kinds,
                self.cx,
                self.cy,
                self.hx,
                self.hy,
                self.ux,
                self.uy,
                ego_token,
                self.ids,
                self.geoms,
                self.lazy_spec,
                self._geom_map,
                0.005,
            )
            if res is None:
                return None
            if len(res) == 4:
                best_gid, best_geom, dist, lazy_delta = res
                self.lazy_count += lazy_delta
                return best_gid, best_geom, dist
            tag, lazy_delta = res
            self.lazy_count += lazy_delta
            if tag is None:
                return None
            return self._planner_tie_fallback(ego_token, ego_box, q_poly_fn(), occ_map_cls)
        return None

    def planner_corridor_query_nearest_path(
        self,
        ego_token: str,
        ego_path: Any,
        start_p: float,
        end_p: float,
        q_half_w: float,
        ego_box: OrientedBox,
        cpp_mod: Any,
        occ_map_cls: Type[Any],
    ) -> Optional[Tuple[str, Any, float]]:
        """Zero-alloc path-slicing C++20 square-cap + ego-box corridor query for ``AbstractIDMPlanner``."""
        self._sync_mode()
        n = len(self.ids)
        if n == 0:
            return None
        if is_exact_math_mode():
            pqn_exact = getattr(cpp_mod, "planner_corridor_query_nearest_path_exact_c", None) if cpp_mod is not None else None
            if pqn_exact is not None:
                ec = ego_box._center
                return pqn_exact(
                    ego_path._progress_arr,
                    ego_path._xy_arr,
                    start_p,
                    end_p,
                    q_half_w,
                    ec.x,
                    ec.y,
                    ec.heading,
                    ego_box._width,
                    ego_box._length,
                    n,
                    self._cpp_state,
                    ego_token,
                    self.get_exact_cache_cap(cpp_mod),
                )
            q_corr = build_corridor_from_path_range_py(
                ego_path._progress_list, ego_path._xy_arr, start_p, end_p, q_half_w, True
            )
            return planner_corridor_query_nearest_exact_py(self, q_corr, ego_box, ego_token)
        pqn_path = getattr(cpp_mod, "planner_corridor_query_nearest_path_geos", None) if cpp_mod is not None else None
        if pqn_path is not None and cpp_mod.geos_bridge_available():
            ec = ego_box._center
            res = pqn_path(
                ego_path._progress_arr,
                ego_path._xy_arr,
                start_p,
                end_p,
                q_half_w,
                ec.x,
                ec.y,
                ec.heading,
                ego_box._width,
                ego_box._length,
                n,
                ego_token,
                self._cpp_state,
                0.005,
            )
            if res is None:
                return None
            if len(res) == 4:
                best_gid, best_geom, dist, lazy_delta = res
                self.lazy_count += lazy_delta
                return best_gid, best_geom, dist
            tag, lazy_delta = res
            self.lazy_count += lazy_delta
            if tag is None:
                return None
            pts_xy = ego_path._fast_trim_xy(start_p, end_p)
            q_poly = fast_union_pair(fast_square_buffer_linestring(pts_xy, q_half_w), ego_box.geometry)
            return self._planner_tie_fallback(ego_token, ego_box, q_poly, occ_map_cls)
        pts_xy = ego_path._fast_trim_xy(start_p, end_p)
        return self.planner_corridor_query_nearest(
            ego_token=ego_token,
            q_pts=pts_xy,
            q_half_w=q_half_w,
            ego_box=ego_box,
            q_poly_fn=lambda: fast_union_pair(fast_square_buffer_linestring(pts_xy, q_half_w), ego_box.geometry),
            cpp_mod=cpp_mod,
            occ_map_cls=occ_map_cls,
        )


def fast_get_nearest_entry_to(geom_map: Dict[str, Any], geometry_id: str) -> Optional[Tuple[str, Any, float]]:
    """Fast vectorized nearest-entry lookup; returns ``None`` on exact distance ties or empty geometries for STRtree fallback."""
    query_geom = geom_map[geometry_id]
    if query_geom.is_empty:
        return None
    other_ids: List[str] = []
    other_geoms: List[Any] = []
    for gid, geom in geom_map.items():
        if gid not in geometry_id:
            other_ids.append(gid)
            other_geoms.append(geom)
    if len(other_geoms) == 1:
        nearest = other_geoms[0]
        if nearest.is_empty:
            return None
        d_one = fast_nearest_distance(query_geom, nearest)
        if not math.isfinite(d_one):
            return None
        return other_ids[0], nearest, d_one
    if len(other_geoms) > 1:
        dists = shapely.distance(query_geom, other_geoms)
        min_d = float(np.min(dists))
        if not math.isfinite(min_d):
            return None
        matches = np.flatnonzero(dists == min_d)
        if len(matches) == 1:
            k = int(matches[0])
            nearest = other_geoms[k]
            d_best = fast_nearest_distance(query_geom, nearest)
            if not math.isfinite(d_best):
                return None
            return other_ids[k], nearest, d_best
    return None


# ---------------------------------------------------------------------------
# IDM simulation helpers
# ---------------------------------------------------------------------------


_REL_ANGLE_TLS = threading.local()
_PLAIN_F64_TYPES = (float, int, np.float64)


def fast_agent_relative_angle(ego_state: StateSE2, agent_state: StateSE2) -> float:
    """Bit-exact portable equivalent of ``get_agent_relative_angle`` using thread-local NumPy buffers."""
    ex = ego_state.x
    ey = ego_state.y
    eh = ego_state.heading
    ax = agent_state.x
    ay = agent_state.y
    if (
        type(ex) not in _PLAIN_F64_TYPES
        or type(ey) not in _PLAIN_F64_TYPES
        or type(eh) not in _PLAIN_F64_TYPES
        or type(ax) not in _PLAIN_F64_TYPES
        or type(ay) not in _PLAIN_F64_TYPES
    ):
        agent_vector = np.array([ax - ex, ay - ey])
        agent_vector = agent_vector / np.linalg.norm(agent_vector)
        ego_vector = np.array([np.cos(eh), np.sin(eh)])
        return float(np.arccos(np.dot(ego_vector, agent_vector)))
    bufs = getattr(_REL_ANGLE_TLS, "bufs", None)
    if bufs is None:
        bufs = (np.empty(2, dtype=np.float64), np.empty(2, dtype=np.float64))
        _REL_ANGLE_TLS.bufs = bufs
    av, ev = bufs
    av[0] = ax - ex
    av[1] = ay - ey
    norm = np.linalg.norm(av)
    if norm == 0.0:
        return float("nan")
    ev[0] = np.cos(eh)
    ev[1] = np.sin(eh)
    return float(np.arccos(np.dot(ev, av / norm)))


def fast_path_to_linestring(path: List[StateSE2]) -> LineString:
    """Fast Shapely 2.x LineString builder for a list of ``StateSE2``."""
    if _HAS_SHAPELY_LIB:
        n = len(path)
        coords = np.empty((n, 2), dtype=np.float64)
        for i, pt in enumerate(path):
            coords[i, 0] = pt.x
            coords[i, 1] = pt.y
        return _SHAPELY_LS(coords, 0)
    return shapely.linestrings([(point.x, point.y) for point in path])

