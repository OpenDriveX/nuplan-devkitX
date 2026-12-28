"""Zero-GeoPandas, fork-CoW C++20 ``NativeCityMap``-backed ``AbstractMap`` implementation.

Allows any custom Python ``AbstractPlanner`` (or feature builder) running in ``external_eval``
or ``interPlanX`` to query vector map layers, proximal objects, lane/roadblock graphs,
baselines, boundaries, stop lines, crosswalks, intersections, walkways, and carpark areas
directly from the process-shared C++20 ``NativeCityMap`` with ZERO per-worker GeoPandas,
pyogrio, or Shapely loading.

Falls back transparently to stock ``NuPlanMap`` ONLY for raster layers or unsupported custom
layer operations.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from functools import cached_property
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from nuplan._fast.geometry_cpp import get_fast_sim_cpp_raw
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.maps.abstract_map import AbstractMap, MapObject
from nuplan.common.maps.abstract_map_objects import (
    Intersection,
    Lane,
    LaneConnector,
    LaneGraphEdgeMapObject,
    PolygonMapObject,
    PolylineMapObject,
    RoadBlockGraphEdgeMapObject,
    StopLine,
)
from nuplan.common.maps.maps_datatypes import (
    IntersectionType,
    LaneConnectorType,
    RasterLayer,
    RasterMap,
    SemanticMapLayer,
    StopLineType,
)

# Shared integer layer codes matching csrc/native_features.cpp
LAYER_TO_CODE: Dict[SemanticMapLayer, int] = {
    SemanticMapLayer.LANE: 0,
    SemanticMapLayer.LANE_CONNECTOR: 1,
    SemanticMapLayer.ROADBLOCK: 2,
    SemanticMapLayer.ROADBLOCK_CONNECTOR: 3,
    SemanticMapLayer.STOP_LINE: 4,
    SemanticMapLayer.CROSSWALK: 5,
    SemanticMapLayer.INTERSECTION: 6,
    SemanticMapLayer.WALKWAYS: 7,
    SemanticMapLayer.CARPARK_AREA: 8,
    SemanticMapLayer.DRIVABLE_AREA: 9,
    SemanticMapLayer.TURN_STOP: 10,
}

AVAILABLE_MAP_OBJECT_LAYERS: Tuple[SemanticMapLayer, ...] = (
    SemanticMapLayer.LANE,
    SemanticMapLayer.LANE_CONNECTOR,
    SemanticMapLayer.ROADBLOCK,
    SemanticMapLayer.ROADBLOCK_CONNECTOR,
    SemanticMapLayer.STOP_LINE,
    SemanticMapLayer.CROSSWALK,
    SemanticMapLayer.INTERSECTION,
    SemanticMapLayer.WALKWAYS,
    SemanticMapLayer.CARPARK_AREA,
)

_AVAILABLE_SET = frozenset(AVAILABLE_MAP_OBJECT_LAYERS)


def resolve_native_gpkg_path(map_api: Any) -> Optional[str]:
    """Resolve a local ``.gpkg`` file path from any supported map API in O(1), or ``None``."""
    gpkg = getattr(map_api, "_native_gpkg_path", None)
    if isinstance(gpkg, str) and gpkg:
        return gpkg

    # Stock NuPlanMap backed by GPKGMapsDB (only if _vector_map hasn't been mutated in-memory)
    maps_db = getattr(map_api, "_maps_db", None)
    map_name = getattr(map_api, "_map_name", None)
    if maps_db is not None and isinstance(map_name, str):
        if getattr(map_api, "_is_mock", False):
            return None
        vec_map = getattr(map_api, "_vector_map", None)
        if isinstance(vec_map, dict) and vec_map:
            sigs = getattr(map_api, "_native_gpkg_layer_sigs", None)
            if not isinstance(sigs, dict):
                return None
            from nuplan._fast.maps import gdf_live_signature

            for lname, gdf in vec_map.items():
                expected = sigs.get(lname)
                if expected is None:
                    return None
                exp_sig = (
                    expected[0]
                    if (isinstance(expected, tuple) and len(expected) == 2 and isinstance(expected[0], tuple))
                    else expected
                )
                if exp_sig != gdf_live_signature(gdf):
                    return None
        map_root = getattr(maps_db, "_map_root", None)
        map_version = getattr(maps_db, "_map_version", None)
        if isinstance(map_root, str) and isinstance(map_version, str):
            from nuplan._fast.native_eval import _resolve_local_gpkg_path

            resolved = _resolve_local_gpkg_path(map_root, map_version, map_name)
            if resolved is not None:
                return resolved
    return None


def _build_shapely_polygon_from_rings(parts_rings: List[List[np.ndarray]]) -> Any:
    from shapely.geometry import MultiPolygon, Polygon

    if not parts_rings:
        return Polygon()
    if len(parts_rings) == 1:
        rings = parts_rings[0]
        if not rings:
            return Polygon()
        return Polygon(rings[0], rings[1:]) if len(rings) > 1 else Polygon(rings[0])
    polys = [Polygon(r[0], r[1:]) if len(r) > 1 else Polygon(r[0]) for r in parts_rings if r]
    return MultiPolygon(polys) if len(polys) > 1 else (polys[0] if polys else Polygon())


class _NativePolyline(PolylineMapObject):
    """C++20 NativeCityMap-backed ``PolylineMapObject`` (lazy Shapely LineString, cached discrete_path)."""

    def __init__(self, cpp: Any, gpkg_path: str, id_val: int, kind: int, handle: Any = None) -> None:
        # kind: 0 = baseline (id_val = bl_idx), 1 = boundary (id_val = boundary_fid)
        self._cpp = cpp
        self._handle = handle
        self._gpkg_path = gpkg_path
        self._id_val = int(id_val)
        self._kind = int(kind)
        self._loaded: Optional[Tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = None
        if kind == 1:
            super().__init__(str(id_val))
        else:
            fid = self._ensure_loaded()[0]
            super().__init__(str(fid))

    def _ensure_loaded(self) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, float]:
        loaded = self._loaded
        if loaded is None:
            res = self._cpp.native_map_get_polyline_c(self._gpkg_path, self._id_val, self._kind)
            if res is None:
                empty_xy = np.empty((0, 2), dtype=np.float64)
                empty_1d = np.empty(0, dtype=np.float64)
                loaded = (self._id_val, empty_xy, empty_1d, empty_1d, 0.0)
            else:
                loaded = res
            self._loaded = loaded
        return loaded

    @cached_property
    def linestring(self) -> Any:
        from shapely.geometry import LineString

        _, xy, _, _, _ = self._ensure_loaded()
        return LineString(xy)

    @cached_property
    def length(self) -> float:
        return float(self._ensure_loaded()[4])

    @cached_property
    def discrete_path(self) -> List[StateSE2]:
        _, xy, _, hd, _ = self._ensure_loaded()
        xs = xy[:, 0].tolist()
        ys = xy[:, 1].tolist()
        hs = hd.tolist()
        return [StateSE2(x, y, h) for x, y, h in zip(xs, ys, hs)]

    def get_nearest_arc_length_from_position(self, point: Point2D) -> float:
        h = self._handle
        if h is not None:
            res = h.baseline_query(self._id_val, 1, float(point.x), float(point.y), self._kind)
        else:
            res = self._cpp.native_map_baseline_query_c(
                self._gpkg_path, self._id_val, 1, float(point.x), float(point.y), self._kind
            )
        if res is not None:
            return float(res)
        from shapely.geometry import Point

        return float(self.linestring.project(Point(point.x, point.y)))

    def get_nearest_pose_from_position(self, point: Point2D) -> StateSE2:
        h = self._handle
        if h is not None:
            res = h.baseline_query(self._id_val, 0, float(point.x), float(point.y), self._kind)
        else:
            res = self._cpp.native_map_baseline_query_c(
                self._gpkg_path, self._id_val, 0, float(point.x), float(point.y), self._kind
            )
        if res is not None:
            return StateSE2(float(res[0]), float(res[1]), float(res[2]))
        from shapely.geometry import Point

        s = float(self.linestring.project(Point(point.x, point.y)))
        return self.get_state_at_arc_length(s)

    def get_state_at_arc_length(self, arc_length: float) -> StateSE2:
        h = self._handle
        if h is not None:
            res = h.baseline_query(self._id_val, 2, float(arc_length), 0.0, self._kind)
        else:
            res = self._cpp.native_map_baseline_query_c(
                self._gpkg_path, self._id_val, 2, float(arc_length), 0.0, self._kind
            )
        if res is not None:
            return StateSE2(float(res[0]), float(res[1]), float(res[2]))
        p1 = self.linestring.interpolate(arc_length)
        p2 = self.linestring.interpolate(arc_length + 0.5)
        if p2 == p1:
            p2 = self.linestring.interpolate(arc_length - 0.5)
            h_ang = math.atan2(p1.y - p2.y, p1.x - p2.x)
        else:
            h_ang = math.atan2(p2.y - p1.y, p2.x - p1.x)
        return StateSE2(p1.x, p1.y, h_ang)

    def get_curvature_at_arc_length(self, arc_length: float) -> float:
        h = self._handle
        if h is not None:
            res = h.baseline_query(self._id_val, 3, float(arc_length), 2.0, self._kind)
        else:
            res = self._cpp.native_map_baseline_query_c(
                self._gpkg_path, self._id_val, 3, float(arc_length), 2.0, self._kind
            )
        if res is not None:
            return float(res)
        from nuplan.common.maps.nuplan_map.utils import estimate_curvature_along_path

        return float(estimate_curvature_along_path(self.linestring, float(arc_length), 2.0))


class _NativePolyMixin:
    """Shared C++20 polygon methods (zero-Shapely containment/distance, lazy Shapely ``.polygon``)."""

    _cpp: Any
    _handle: Any
    _gpkg_path: str
    _fid_int: int
    _layer_code: int

    def contains_point(self, point: Point2D) -> bool:
        h = self._handle
        if h is not None:
            return bool(h.poly_contains(self._fid_int, self._layer_code, float(point.x), float(point.y)))
        return bool(
            self._cpp.native_map_poly_contains_c(
                self._gpkg_path, self._fid_int, self._layer_code, float(point.x), float(point.y)
            )
        )

    def _native_distance_to_point(self, x: float, y: float) -> float:
        h = self._handle
        if h is not None:
            return float(h.poly_distance(self._fid_int, self._layer_code, float(x), float(y)))
        return float(
            self._cpp.native_map_poly_distance_c(self._gpkg_path, self._fid_int, self._layer_code, float(x), float(y))
        )

    def _native_exterior_xy(self) -> Optional[np.ndarray]:
        parts = self._cpp.native_map_get_poly_rings_c(self._gpkg_path, self._fid_int, self._layer_code)
        # Only return single-part Polygon exterior; MultiPolygon (len(parts) != 1) must fall
        # through to .polygon.exterior so upstream AttributeError behavior is preserved.
        if parts and len(parts) == 1 and parts[0]:
            return parts[0][0]
        return None

    @cached_property
    def polygon(self) -> Any:
        parts = self._cpp.native_map_get_poly_rings_c(self._gpkg_path, self._fid_int, self._layer_code)
        return _build_shapely_polygon_from_rings(parts or [])


class _NativePolygonObject(_NativePolyMixin, PolygonMapObject):
    """Generic C++20-backed ``PolygonMapObject`` (Crosswalk, Walkway, CarparkArea)."""

    def __init__(self, cpp: Any, gpkg_path: str, fid: int, layer_code: int, handle: Any = None) -> None:
        super().__init__(str(fid))
        self._cpp = cpp
        self._handle = handle
        self._gpkg_path = gpkg_path
        self._fid_int = int(fid)
        self._layer_code = int(layer_code)


class _NativeIntersection(_NativePolyMixin, Intersection):
    """C++20-backed ``Intersection``."""

    def __init__(self, cpp: Any, gpkg_path: str, fid: int, handle: Any = None) -> None:
        super().__init__(str(fid), IntersectionType.DEFAULT)
        self._cpp = cpp
        self._handle = handle
        self._gpkg_path = gpkg_path
        self._fid_int = int(fid)
        self._layer_code = 6

    @property
    def interior_edges(self) -> List[LaneGraphEdgeMapObject]:
        raise NotImplementedError

    @property
    def incoming_edges(self) -> List[Lane]:
        raise NotImplementedError

    @property
    def center(self) -> Tuple[float, float]:
        raise NotImplementedError

    @property
    def is_signaled(self) -> bool:
        raise NotImplementedError


class _NativeStopLine(_NativePolyMixin, StopLine):
    """C++20-backed ``StopLine``."""

    def __init__(self, cpp: Any, gpkg_path: str, fid: int, stop_line_type: int, handle: Any = None) -> None:
        try:
            st_enum: Any = StopLineType(stop_line_type)
        except ValueError:
            st_enum = stop_line_type
        super().__init__(str(fid), st_enum)
        self._cpp = cpp
        self._handle = handle
        self._gpkg_path = gpkg_path
        self._fid_int = int(fid)
        self._layer_code = 4

    @property
    def intersection_from(self) -> Intersection:
        raise NotImplementedError

    @property
    def layer_type(self) -> StopLineType:
        raise NotImplementedError

    @property
    def parent(self) -> RoadBlockGraphEdgeMapObject:
        raise NotImplementedError


class _NativeLane(_NativePolyMixin, Lane):
    """C++20-backed ``Lane``."""

    def __init__(self, map_ref: _NativeBackedNuPlanMap, fid: int, info: Tuple[Any, ...]) -> None:
        super().__init__(str(fid))
        self._map = map_ref
        self._cpp = map_ref._cpp
        self._handle = map_ref._handle
        self._gpkg_path = map_ref._native_gpkg_path
        self._fid_int = int(fid)
        self._layer_code = 0
        (
            self._rb_fid,
            self._lane_idx,
            self._speed_lim,
            self._bl_idx,
            self._left_bnd_fid,
            self._right_bnd_fid,
            self._in_lc_fids,
            self._out_lc_fids,
            self._left_adj_fid,
            self._right_adj_fid,
        ) = info

    @cached_property
    def incoming_edges(self) -> List[LaneGraphEdgeMapObject]:
        return [
            obj
            for fid in self._in_lc_fids
            if (obj := self._map._get_map_object_int(fid, SemanticMapLayer.LANE_CONNECTOR)) is not None
        ]  # type: ignore[misc]

    @cached_property
    def outgoing_edges(self) -> List[LaneGraphEdgeMapObject]:
        return [
            obj
            for fid in self._out_lc_fids
            if (obj := self._map._get_map_object_int(fid, SemanticMapLayer.LANE_CONNECTOR)) is not None
        ]  # type: ignore[misc]

    @cached_property
    def parallel_edges(self) -> List[LaneGraphEdgeMapObject]:
        raise NotImplementedError

    @cached_property
    def baseline_path(self) -> PolylineMapObject:
        return self._map._get_baseline(self._bl_idx)

    @cached_property
    def left_boundary(self) -> PolylineMapObject:
        return self._map._get_boundary(self._left_bnd_fid)

    @cached_property
    def right_boundary(self) -> PolylineMapObject:
        return self._map._get_boundary(self._right_bnd_fid)

    def get_roadblock_id(self) -> str:
        return str(self._rb_fid)

    @cached_property
    def parent(self) -> RoadBlockGraphEdgeMapObject:
        return self._map._get_map_object_int(self._rb_fid, SemanticMapLayer.ROADBLOCK)  # type: ignore[return-value]

    @property
    def speed_limit_mps(self) -> Optional[float]:
        return float(self._speed_lim) if self._speed_lim is not None else None

    @property
    def index(self) -> int:
        return int(self._lane_idx)

    def is_left_of(self, other: Lane) -> bool:
        assert self.is_same_roadblock(other), "Lanes must be in the same roadblock"
        return int(self.index) < int(other.index)

    def is_right_of(self, other: Lane) -> bool:
        assert self.is_same_roadblock(other), "Lanes must be in the same roadblock"
        return int(self.index) > int(other.index)

    @cached_property
    def adjacent_edges(self) -> Tuple[Optional[LaneGraphEdgeMapObject], Optional[LaneGraphEdgeMapObject]]:
        left = (
            self._map._get_map_object_int(self._left_adj_fid, SemanticMapLayer.LANE)
            if self._left_adj_fid is not None
            else None
        )
        right = (
            self._map._get_map_object_int(self._right_adj_fid, SemanticMapLayer.LANE)
            if self._right_adj_fid is not None
            else None
        )
        return left, right  # type: ignore[return-value]

    def get_width_left_right(self, point: Point2D, include_outside: bool = False) -> Tuple[float, float]:
        raise NotImplementedError

    def oriented_distance(self, point: Point2D) -> float:
        raise NotImplementedError


class _NativeLaneConnector(_NativePolyMixin, LaneConnector):
    """C++20-backed ``LaneConnector``."""

    def __init__(self, map_ref: _NativeBackedNuPlanMap, fid: int, info: Tuple[Any, ...]) -> None:
        super().__init__(str(fid))
        self._map = map_ref
        self._cpp = map_ref._cpp
        self._handle = map_ref._handle
        self._gpkg_path = map_ref._native_gpkg_path
        self._fid_int = int(fid)
        self._layer_code = 1
        (
            self._rbc_fid,
            self._speed_lim,
            self._bl_idx,
            self._left_bnd_fid,
            self._right_bnd_fid,
            self._in_lane_fid,
            self._out_lane_fid,
            self._has_tl,
            self._sl_fids,
        ) = info

    @cached_property
    def incoming_edges(self) -> List[LaneGraphEdgeMapObject]:
        if self._in_lane_fid is None:
            return []
        obj = self._map._get_map_object_int(self._in_lane_fid, SemanticMapLayer.LANE)
        return [obj] if obj is not None else []  # type: ignore[list-item]

    @cached_property
    def outgoing_edges(self) -> List[LaneGraphEdgeMapObject]:
        if self._out_lane_fid is None:
            return []
        obj = self._map._get_map_object_int(self._out_lane_fid, SemanticMapLayer.LANE)
        return [obj] if obj is not None else []  # type: ignore[list-item]

    @cached_property
    def parallel_edges(self) -> List[LaneGraphEdgeMapObject]:
        raise NotImplementedError

    @cached_property
    def baseline_path(self) -> PolylineMapObject:
        return self._map._get_baseline(self._bl_idx)

    @cached_property
    def left_boundary(self) -> PolylineMapObject:
        return self._map._get_boundary(self._left_bnd_fid)

    @cached_property
    def right_boundary(self) -> PolylineMapObject:
        return self._map._get_boundary(self._right_bnd_fid)

    def get_roadblock_id(self) -> str:
        return str(self._rbc_fid)

    @cached_property
    def parent(self) -> RoadBlockGraphEdgeMapObject:
        return self._map._get_map_object_int(self._rbc_fid, SemanticMapLayer.ROADBLOCK_CONNECTOR)  # type: ignore[return-value]

    @property
    def speed_limit_mps(self) -> Optional[float]:
        return float(self._speed_lim) if self._speed_lim is not None else None

    def has_traffic_lights(self) -> bool:
        return bool(self._has_tl)

    @cached_property
    def stop_lines(self) -> List[StopLine]:
        return [
            obj
            for fid in self._sl_fids
            if (obj := self._map._get_map_object_int(fid, SemanticMapLayer.STOP_LINE)) is not None
        ]  # type: ignore[misc]

    def is_left_of(self, other: LaneConnector) -> bool:
        return False

    def is_right_of(self, other: LaneConnector) -> bool:
        return False

    @property
    def turn_type(self) -> LaneConnectorType:
        raise NotImplementedError

    def get_width_left_right(self, point: Point2D, include_outside: bool = False) -> Tuple[float, float]:
        raise NotImplementedError

    def oriented_distance(self, point: Point2D) -> float:
        raise NotImplementedError


class _NativeRoadBlock(_NativePolyMixin, RoadBlockGraphEdgeMapObject):
    """C++20-backed ``RoadBlockGraphEdgeMapObject`` (RoadBlock or RoadBlockConnector)."""

    def __init__(self, map_ref: _NativeBackedNuPlanMap, fid: int, is_connector: bool, info: Tuple[Any, ...]) -> None:
        super().__init__(str(fid))
        self._map = map_ref
        self._cpp = map_ref._cpp
        self._handle = map_ref._handle
        self._gpkg_path = map_ref._native_gpkg_path
        self._fid_int = int(fid)
        self._is_connector = bool(is_connector)
        self._layer_code = 3 if is_connector else 2
        self._interior_fids, self._in_fids, self._out_fids, self._inter_fid = info

    @cached_property
    def incoming_edges(self) -> List[RoadBlockGraphEdgeMapObject]:
        target_layer = SemanticMapLayer.ROADBLOCK if self._is_connector else SemanticMapLayer.ROADBLOCK_CONNECTOR
        return [
            obj
            for fid in self._in_fids
            if (obj := self._map._get_map_object_int(fid, target_layer)) is not None
        ]  # type: ignore[misc]

    @cached_property
    def outgoing_edges(self) -> List[RoadBlockGraphEdgeMapObject]:
        target_layer = SemanticMapLayer.ROADBLOCK if self._is_connector else SemanticMapLayer.ROADBLOCK_CONNECTOR
        return [
            obj
            for fid in self._out_fids
            if (obj := self._map._get_map_object_int(fid, target_layer)) is not None
        ]  # type: ignore[misc]

    @cached_property
    def interior_edges(self) -> List[LaneGraphEdgeMapObject]:
        target_layer = SemanticMapLayer.LANE_CONNECTOR if self._is_connector else SemanticMapLayer.LANE
        return [
            obj
            for fid in self._interior_fids
            if (obj := self._map._get_map_object_int(fid, target_layer)) is not None
        ]  # type: ignore[misc]

    @cached_property
    def children_stop_lines(self) -> List[StopLine]:
        raise NotImplementedError

    @cached_property
    def parallel_edges(self) -> List[RoadBlockGraphEdgeMapObject]:
        raise NotImplementedError

    @property
    def intersection(self) -> Optional[Intersection]:
        if not self._is_connector or self._inter_fid < 0:
            return None
        return self._map._get_map_object_int(self._inter_fid, SemanticMapLayer.INTERSECTION)  # type: ignore[return-value]


def _reconstruct_native_backed_map(
    gpkg_path: str, map_root: str, map_version: str, map_name: str
) -> _NativeBackedNuPlanMap:
    return get_native_backed_map_api(gpkg_path, map_root, map_version, map_name)


class _NativeBackedNuPlanMap(AbstractMap):
    """Drop-in ``AbstractMap`` backed directly by process-shared C++20 ``NativeCityMap``."""

    def __init__(self, gpkg_path: str, map_root: str, map_version: str, map_name: str) -> None:
        cpp = get_fast_sim_cpp_raw()
        if cpp is None or not hasattr(cpp, "native_map_proximal_fids_c"):
            raise RuntimeError("C++20 NativeCityMap bindings unavailable")
        handle_cls = getattr(cpp, "NativeCityMapHandle", None)
        handle: Any = None
        if handle_cls is not None:
            handle = handle_cls(gpkg_path, 1)
        elif hasattr(cpp, "preload_native_city_maps_c") and not cpp.preload_native_city_maps_c([gpkg_path], 1, False):
            raise RuntimeError(f"C++20 NativeCityMap does not support {gpkg_path}")
        self._cpp = cpp
        self._handle = handle
        self._native_gpkg_path = gpkg_path
        self._map_root = map_root
        self._map_version = map_version
        self._map_name = map_name
        self._fallback_nuplan_map: Optional[Any] = None
        self._obj_cache: Dict[SemanticMapLayer, Dict[str, Optional[MapObject]]] = defaultdict(dict)
        self._obj_cache_int: Dict[SemanticMapLayer, Dict[int, Optional[MapObject]]] = defaultdict(dict)
        self._layers_codes_cache: Dict[Tuple[SemanticMapLayer, ...], List[int]] = {}
        self._baseline_cache: Dict[int, _NativePolyline] = {}
        self._boundary_cache: Dict[int, _NativePolyline] = {}

    def __reduce__(self) -> Tuple[Any, Tuple[Any, ...]]:
        return _reconstruct_native_backed_map, (
            self._native_gpkg_path,
            self._map_root,
            self._map_version,
            self._map_name,
        )

    def _get_fallback_map(self) -> Any:
        fb = self._fallback_nuplan_map
        if fb is None:
            from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

            fb = get_maps_api(self._map_root, self._map_version, self._map_name)
            self._fallback_nuplan_map = fb
        return fb

    def _get_baseline(self, bl_idx: int) -> _NativePolyline:
        pl = self._baseline_cache.get(bl_idx)
        if pl is None:
            pl = _NativePolyline(self._cpp, self._native_gpkg_path, bl_idx, 0, self._handle)
            self._baseline_cache[bl_idx] = pl
        return pl

    def _get_boundary(self, bnd_fid: int) -> _NativePolyline:
        pl = self._boundary_cache.get(bnd_fid)
        if pl is None:
            pl = _NativePolyline(self._cpp, self._native_gpkg_path, bnd_fid, 1, self._handle)
            self._boundary_cache[bnd_fid] = pl
        return pl

    @property
    def map_name(self) -> str:
        return self._map_name

    def get_available_map_objects(self) -> List[SemanticMapLayer]:
        return list(AVAILABLE_MAP_OBJECT_LAYERS)

    def get_available_raster_layers(self) -> List[SemanticMapLayer]:
        return [SemanticMapLayer.DRIVABLE_AREA]

    def get_raster_map_layer(self, layer: SemanticMapLayer) -> RasterLayer:
        return self._get_fallback_map().get_raster_map_layer(layer)

    def get_raster_map(self, layers: List[SemanticMapLayer]) -> RasterMap:
        return self._get_fallback_map().get_raster_map(layers)

    def is_in_layer(self, point: Point2D, layer: SemanticMapLayer) -> bool:
        code = LAYER_TO_CODE.get(layer)
        if code is None:
            return bool(self._get_fallback_map().is_in_layer(point, layer))
        h = self._handle
        if h is not None:
            return bool(h.is_in_layer(float(point.x), float(point.y), code))
        return bool(self._cpp.native_map_is_in_layer_c(self._native_gpkg_path, float(point.x), float(point.y), code))

    def get_all_map_objects(self, point: Point2D, layer: SemanticMapLayer) -> List[MapObject]:
        if layer not in _AVAILABLE_SET:
            raise ValueError(f"Object representation for layer: {layer.name} is unavailable")
        code = LAYER_TO_CODE[layer]
        h = self._handle
        if h is not None:
            fids = h.all_fids_at(float(point.x), float(point.y), code)
        else:
            fids = self._cpp.native_map_all_fids_at_c(self._native_gpkg_path, float(point.x), float(point.y), code)
        icache = self._obj_cache_int[layer]
        out: List[MapObject] = []
        for fid in fids:
            obj = icache.get(fid)
            if obj is None and fid not in icache:
                sfid = str(fid)
                obj = self._build_map_object(fid, sfid, layer)
                icache[fid] = obj
                self._obj_cache[layer][sfid] = obj
            if obj is not None:
                out.append(obj)
        return out

    def get_one_map_object(self, point: Point2D, layer: SemanticMapLayer) -> Optional[MapObject]:
        objs = self.get_all_map_objects(point, layer)
        if len(objs) > 1:
            raise AssertionError(
                f"{len(objs)} map objects found. Expected only one. Try using get_all_map_objects()"
            )
        return objs[0] if objs else None

    def get_proximal_map_objects(
        self, point: Point2D, radius: float, layers: List[SemanticMapLayer]
    ) -> Dict[SemanticMapLayer, List[MapObject]]:
        layers_key = tuple(layers)
        codes = self._layers_codes_cache.get(layers_key)
        if codes is None:
            unsupported = [layer for layer in layers_key if layer not in _AVAILABLE_SET]
            assert len(unsupported) == 0, f"Object representation for layer(s): {unsupported} is unavailable"
            codes = [LAYER_TO_CODE[layer] for layer in layers_key]
            self._layers_codes_cache[layers_key] = codes
        h = self._handle
        if h is not None:
            fid_lists = h.proximal_fids(float(point.x), float(point.y), float(radius), codes)
        else:
            fid_lists = self._cpp.native_map_proximal_fids_c(
                self._native_gpkg_path, float(point.x), float(point.y), float(radius), codes
            )
        result: Dict[SemanticMapLayer, List[MapObject]] = defaultdict(list)
        obj_cache_int = self._obj_cache_int
        obj_cache_str = self._obj_cache
        for layer, fids in zip(layers_key, fid_lists):
            icache = obj_cache_int[layer]
            layer_objs: List[MapObject] = []
            for fid in fids:
                obj = icache.get(fid)
                if obj is None and fid not in icache:
                    sfid = str(fid)
                    obj = self._build_map_object(fid, sfid, layer)
                    icache[fid] = obj
                    obj_cache_str[layer][sfid] = obj
                if obj is not None:
                    layer_objs.append(obj)
            result[layer] = layer_objs
        return result

    def _build_map_object(self, fid_int: int, sfid: str, layer: SemanticMapLayer) -> Optional[MapObject]:
        if layer == SemanticMapLayer.LANE:
            info = self._cpp.native_map_get_lane_info_c(self._native_gpkg_path, fid_int)
            return _NativeLane(self, fid_int, info) if info is not None else None
        if layer == SemanticMapLayer.LANE_CONNECTOR:
            info = self._cpp.native_map_get_lc_info_c(self._native_gpkg_path, fid_int)
            return _NativeLaneConnector(self, fid_int, info) if info is not None else None
        if layer == SemanticMapLayer.ROADBLOCK:
            info = self._cpp.native_map_get_rb_info_c(self._native_gpkg_path, fid_int, False)
            return _NativeRoadBlock(self, fid_int, False, info) if info is not None else None
        if layer == SemanticMapLayer.ROADBLOCK_CONNECTOR:
            info = self._cpp.native_map_get_rb_info_c(self._native_gpkg_path, fid_int, True)
            return _NativeRoadBlock(self, fid_int, True, info) if info is not None else None
        if layer == SemanticMapLayer.STOP_LINE:
            if not self._cpp.native_map_has_fid_c(self._native_gpkg_path, fid_int, 4):
                return None
            stype = int(self._cpp.native_map_get_stop_line_type_c(self._native_gpkg_path, fid_int))
            return _NativeStopLine(self._cpp, self._native_gpkg_path, fid_int, stype, self._handle)
        if layer == SemanticMapLayer.INTERSECTION:
            if not self._cpp.native_map_has_fid_c(self._native_gpkg_path, fid_int, 6):
                return None
            return _NativeIntersection(self._cpp, self._native_gpkg_path, fid_int, self._handle)
        code = LAYER_TO_CODE.get(layer)
        if code is not None and self._cpp.native_map_has_fid_c(self._native_gpkg_path, fid_int, code):
            return _NativePolygonObject(self._cpp, self._native_gpkg_path, fid_int, code, self._handle)
        return None

    def _get_map_object_int(self, fid_int: int, layer: SemanticMapLayer) -> Optional[MapObject]:
        icache = self._obj_cache_int[layer]
        obj = icache.get(fid_int)
        if obj is None and fid_int not in icache:
            sfid = str(fid_int)
            obj = self._build_map_object(fid_int, sfid, layer)
            icache[fid_int] = obj
            self._obj_cache[layer][sfid] = obj
        return obj

    def get_map_object(self, object_id: str, layer: SemanticMapLayer) -> Optional[MapObject]:
        if layer not in _AVAILABLE_SET:
            raise ValueError(f"Object representation for layer: {layer.name} object: {object_id} is unavailable")
        sfid = str(object_id)
        cache = self._obj_cache[layer]
        if sfid in cache:
            return cache[sfid]
        try:
            fid_int = int(sfid)
        except (TypeError, ValueError):
            cache[sfid] = None
            return None
        icache = self._obj_cache_int[layer]
        if fid_int in icache:
            obj = icache[fid_int]
            cache[sfid] = obj
            return obj
        obj = self._build_map_object(fid_int, sfid, layer)
        icache[fid_int] = obj
        cache[sfid] = obj
        return obj

    def get_distance_to_nearest_map_object(
        self, point: Point2D, layer: SemanticMapLayer
    ) -> Tuple[Optional[str], Optional[float]]:
        code = LAYER_TO_CODE.get(layer)
        if code is None or layer == SemanticMapLayer.TURN_STOP:
            return self._get_fallback_map().get_distance_to_nearest_map_object(point, layer)
        h = self._handle
        if h is not None:
            res = h.nearest(float(point.x), float(point.y), code)
        else:
            res = self._cpp.native_map_nearest_c(self._native_gpkg_path, float(point.x), float(point.y), code)
        if res[0] is None:
            return None, None
        return str(res[0]), float(res[1])

    def get_distance_to_nearest_raster_layer(self, point: Point2D, layer: SemanticMapLayer) -> float:
        raise NotImplementedError

    def get_distances_matrix_to_nearest_map_object(
        self, points: List[Point2D], layer: SemanticMapLayer
    ) -> Optional[npt.NDArray[np.float64]]:
        code = LAYER_TO_CODE.get(layer)
        if code is None or layer == SemanticMapLayer.TURN_STOP:
            return self._get_fallback_map().get_distances_matrix_to_nearest_map_object(points, layer)
        if not points:
            return np.empty(0, dtype=np.float64)
        out = np.empty(len(points), dtype=np.float64)
        h = self._handle
        if h is not None:
            for i, pt in enumerate(points):
                res = h.nearest(float(pt.x), float(pt.y), code)
                out[i] = float(res[1]) if res[1] is not None else float("nan")
        else:
            for i, pt in enumerate(points):
                res = self._cpp.native_map_nearest_c(self._native_gpkg_path, float(pt.x), float(pt.y), code)
                out[i] = float(res[1]) if res[1] is not None else float("nan")
        return out

    def initialize_all_layers(self) -> None:
        self._cpp.native_map_preload_features_c([self._native_gpkg_path], 1)

    def __getattr__(self, name: str) -> Any:
        # Delegate any private NuPlanMap attributes accessed by legacy custom code to lazy fallback
        return getattr(self._get_fallback_map(), name)


_NATIVE_MAP_API_CACHE: Dict[Tuple[int, str], _NativeBackedNuPlanMap] = {}
_UNSUPPORTED_GPKG_CACHE: Dict[Tuple[int, str], Tuple[int, int, int, int]] = {}


def _gpkg_stat_ident(gpkg_path: str) -> Optional[Tuple[int, int, int, int]]:
    try:
        st = os.stat(gpkg_path)
        return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def get_native_backed_map_api(
    gpkg_path: str, map_root: str, map_version: str, map_name: str
) -> _NativeBackedNuPlanMap:
    """Return a per-process, file-identity-validated cached ``_NativeBackedNuPlanMap`` for ``gpkg_path``."""
    ident = _gpkg_stat_ident(gpkg_path)
    key = (os.getpid(), gpkg_path)
    cached = _NATIVE_MAP_API_CACHE.get(key)
    if cached is not None:
        if ident is not None and getattr(cached, "_cached_stat_ident", None) == ident:
            return cached
        _NATIVE_MAP_API_CACHE.pop(key, None)
    if ident is not None and _UNSUPPORTED_GPKG_CACHE.get(key) == ident:
        raise RuntimeError(f"C++20 NativeCityMap does not support {gpkg_path}")
    _UNSUPPORTED_GPKG_CACHE.pop(key, None)
    try:
        inst = _NativeBackedNuPlanMap(gpkg_path, map_root, map_version, map_name)
    except RuntimeError:
        cpp = get_fast_sim_cpp_raw()
        if ident is not None and cpp is not None and hasattr(cpp, "native_map_proximal_fids_c"):
            _UNSUPPORTED_GPKG_CACHE[key] = ident
        raise
    inst._cached_stat_ident = ident  # type: ignore[attr-defined]
    if ident is not None:
        _NATIVE_MAP_API_CACHE[key] = inst
    return inst


def clear_native_backed_map_api_cache() -> None:
    _NATIVE_MAP_API_CACHE.clear()
    _UNSUPPORTED_GPKG_CACHE.clear()
