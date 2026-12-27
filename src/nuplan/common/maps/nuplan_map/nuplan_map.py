from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import shapely.geometry as geom

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.gpkg_lazy import _LazyGpkgLayerBase
from nuplan._fast.maps import (
    fast_distance_to_nearest_map_object,
    fast_distances_to_nearest_map_object,
    fast_get_all_lane_connectors,
    fast_get_all_map_objects,
    fast_get_col_list,
    fast_get_proximal_map_objects,
    fast_is_in_turn_stop,
    gdf_live_signature,
    get_col_membership_set,
    get_fid_array,
    get_layer_geos_index,
    get_lazy_backend_for_gpkg_db,
    reconstruct_nuplan_map,
)
from nuplan.common.actor_state.state_representation import Point2D
from nuplan.common.maps.abstract_map import AbstractMap, MapObject
from nuplan.common.maps.abstract_map_objects import (
    Intersection,
    Lane,
    LaneConnector,
    RoadBlockGraphEdgeMapObject,
    StopLine,
)
from nuplan.common.maps.maps_datatypes import RasterLayer, RasterMap, SemanticMapLayer, StopLineType
from nuplan.common.maps.nuplan_map.intersection import NuPlanIntersection
from nuplan.common.maps.nuplan_map.lane import NuPlanLane
from nuplan.common.maps.nuplan_map.lane_connector import NuPlanLaneConnector
from nuplan.common.maps.nuplan_map.polygon_map_object import NuPlanPolygonMapObject
from nuplan.common.maps.nuplan_map.roadblock import NuPlanRoadBlock
from nuplan.common.maps.nuplan_map.roadblock_connector import NuPlanRoadBlockConnector
from nuplan.common.maps.nuplan_map.stop_line import NuPlanStopLine
from nuplan.common.maps.nuplan_map.utils import is_in_type, raster_layer_from_map_layer
from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB
from nuplan.database.maps_db.imapsdb import IMapsDB
from nuplan.database.maps_db.layer import MapLayer

if TYPE_CHECKING:
    from nuplan.common.maps.maps_datatypes import VectorLayer


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported module attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    return __getattr__(name)


def __getattr__(name: str) -> Any:
    if name == "VectorLayer":
        from nuplan.common.maps.maps_datatypes import VectorLayer

        globals()["VectorLayer"] = VectorLayer
        return VectorLayer
    if name == "geopandas":
        import geopandas

        globals()["geopandas"] = geopandas
        return geopandas
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"VectorLayer", "geopandas"})


def _empty_vector_layer() -> VectorLayer:
    vector_layer_cls = _get_lazy_attr("VectorLayer")

    return vector_layer_cls()


class NuPlanMap(AbstractMap):
    """
    NuPlanMap implementation of Map API.
    """

    def __init__(self, maps_db: IMapsDB, map_name: str) -> None:
        """
        Initializes the map class.
        :param maps_db: MapsDB instance.
        :param map_name: Name of the map.
        """
        self._maps_db = maps_db
        self._vector_map: Dict[str, VectorLayer] = defaultdict(_empty_vector_layer)
        self._raster_map: Dict[str, RasterLayer] = defaultdict(RasterLayer)
        self._map_objects: Dict[SemanticMapLayer, Dict[str, MapObject]] = defaultdict(dict)
        self._map_name = map_name

        self._map_object_getter: Dict[SemanticMapLayer, Callable[[str], MapObject]] = {
            SemanticMapLayer.LANE: self._get_lane,
            SemanticMapLayer.LANE_CONNECTOR: self._get_lane_connector,
            SemanticMapLayer.ROADBLOCK: self._get_roadblock,
            SemanticMapLayer.ROADBLOCK_CONNECTOR: self._get_roadblock_connector,
            SemanticMapLayer.STOP_LINE: self._get_stop_line,
            SemanticMapLayer.CROSSWALK: self._get_crosswalk,
            SemanticMapLayer.INTERSECTION: self._get_intersection,
            SemanticMapLayer.WALKWAYS: self._get_walkway,
            SemanticMapLayer.CARPARK_AREA: self._get_carpark_area,
        }

        self._vector_layer_mapping = {
            SemanticMapLayer.LANE: 'lanes_polygons',
            SemanticMapLayer.ROADBLOCK: 'lane_groups_polygons',
            SemanticMapLayer.INTERSECTION: 'intersections',
            SemanticMapLayer.STOP_LINE: 'stop_polygons',
            SemanticMapLayer.CROSSWALK: 'crosswalks',
            SemanticMapLayer.DRIVABLE_AREA: 'drivable_area',
            SemanticMapLayer.LANE_CONNECTOR: 'lane_connectors',
            SemanticMapLayer.ROADBLOCK_CONNECTOR: 'lane_group_connectors',
            SemanticMapLayer.BASELINE_PATHS: 'baseline_paths',
            SemanticMapLayer.BOUNDARIES: 'boundaries',
            SemanticMapLayer.WALKWAYS: 'walkways',
            SemanticMapLayer.CARPARK_AREA: 'carpark_areas',
        }
        self._raster_layer_mapping = {
            SemanticMapLayer.DRIVABLE_AREA: 'drivable_area',
        }

        # Special vector layer mapping for lane connector polygons.
        self._LANE_CONNECTOR_POLYGON_LAYER = 'gen_lane_connectors_scaled_width_polygons'
        self._lazy_backend: Any = None
        self._lazy_backend_checked: bool = False
        self._fast_dispatch: Dict[SemanticMapLayer, Tuple[Any, ...]] = {}
        self._native_gpkg_layer_sigs: Dict[str, Tuple[Any, ...]] = {}

    def __reduce__(self) -> Tuple[Any, Tuple[Any, ...]]:
        """
        Hints on how to reconstruct the object when pickling.
        This object is reconstructed by pickle to avoid serializing potentially large state/caches.
        :return: Object type and constructor arguments to be used.
        """
        if is_fast_enabled() and isinstance(self._maps_db, GPKGMapsDB):
            return reconstruct_nuplan_map, (self._maps_db._map_root, self._maps_db._map_version, self._map_name)
        return self.__class__, (self._maps_db, self._map_name)

    @property
    def map_name(self) -> str:
        """Inherited, see superclass."""
        return self._map_name

    def get_available_map_objects(self) -> List[SemanticMapLayer]:
        """Inherited, see superclass."""
        return list(self._map_object_getter.keys())

    def get_available_raster_layers(self) -> List[SemanticMapLayer]:
        """Inherited, see superclass."""
        return list(self._raster_layer_mapping.keys())

    def get_raster_map_layer(self, layer: SemanticMapLayer) -> RasterLayer:
        """Inherited, see superclass."""
        layer_id = self._semantic_raster_layer_map(layer)

        return self._load_raster_layer(layer_id)

    def get_raster_map(self, layers: List[SemanticMapLayer]) -> RasterMap:
        """Inherited, see superclass."""
        raster_map = RasterMap(layers=defaultdict(RasterLayer))

        for layer in layers:
            raster_map.layers[layer] = self.get_raster_map_layer(layer)

        return raster_map

    def _resolve_fast_dispatch(self, layer: SemanticMapLayer) -> Optional[Tuple[Any, ...]]:
        """Resolve and cache a direct C++/lazy dispatch handle for ``layer``, invalidated on ``_vector_map`` mutation."""
        dispatch = self.__dict__.get("_fast_dispatch")
        if dispatch is None:
            dispatch = {}
            self._fast_dispatch = dispatch
        entry = dispatch.get(layer)
        if entry is not None:
            vec_ref = entry[1]
            cur_vec = self._vector_map.get(entry[0])
            if cur_vec is vec_ref:
                cached_mgr = entry[12]
                if cached_mgr is not None:
                    if (
                        cur_vec._mgr is cached_mgr
                        and len(cached_mgr.axes[1]) == entry[2]
                        and gdf_live_signature(cur_vec) == entry[13]
                    ):
                        return entry
                elif vec_ref is None or (len(vec_ref) == entry[2] and gdf_live_signature(vec_ref) == entry[13]):
                    return entry
            dispatch.pop(layer, None)

        layer_name = self._vector_layer_mapping.get(layer)
        if layer_name is None:
            return None
        layer_obj = self._get_fast_layer(layer_name)
        if layer_obj is None:
            return None
        cur_vec = self._vector_map.get(layer_name)
        if isinstance(layer_obj, _LazyGpkgLayerBase):
            entry = (
                layer_name,
                cur_vec,
                0,
                2,
                layer_obj.is_in_xy,
                layer_obj.nearest_fid_dist_xy,
                layer_obj.containing_fids_xy,
                None,
                None,
                self._map_objects[layer],
                None,
                None,
                None,
                None,
            )
            dispatch[layer] = entry
            return entry
        cpp, cap = get_layer_geos_index(layer_obj)
        if cap is not None:
            fids = get_fid_array(layer_obj)
            mgr = getattr(cur_vec, "_mgr", None) if cur_vec is not None else None
            vec_sig = gdf_live_signature(cur_vec) if cur_vec is not None else None
            entry = (
                layer_name,
                cur_vec,
                len(mgr.axes[1]) if mgr is not None else len(layer_obj),
                1,
                cpp.geos_layer_contains_xy_c,
                cpp.geos_layer_nearest_xy_c,
                cpp.geos_layer_containing_indices_xy_c,
                cap,
                fids,
                self._map_objects[layer],
                getattr(cpp, "geos_layer_contains_xy_batch_c", None),
                getattr(cpp, "geos_layer_containing_indices_xy_batch_c", None),
                mgr,
                vec_sig,
            )
            dispatch[layer] = entry
            return entry
        return None

    def _supports_batch_layer_xy(self, layer: SemanticMapLayer, containing_objects: bool = False) -> bool:
        """Cheap precheck whether batch C++20 xy dispatch is supported (False for lazy .gpkg layers)."""
        if layer == SemanticMapLayer.TURN_STOP:
            return False
        if containing_objects and layer == SemanticMapLayer.LANE_CONNECTOR:
            lc_disp = self._resolve_fast_lc_dispatch()
            return lc_disp is not None and lc_disp[2] == 1 and lc_disp[6] is not None
        entry = self._resolve_fast_dispatch(layer)
        if entry is None or entry[3] != 1:
            return False
        return (entry[11] is not None) if containing_objects else (entry[10] is not None)

    def _batch_is_in_layer_xy(self, xs: npt.NDArray[np.float64], ys: npt.NDArray[np.float64], layer: SemanticMapLayer) -> Optional[npt.NDArray[np.uint8]]:
        """Batch C++20 point-in-layer containment check for float64 (xs, ys) arrays."""
        if layer == SemanticMapLayer.TURN_STOP:
            return None
        entry = self._resolve_fast_dispatch(layer)
        if entry is None or entry[3] != 1 or entry[10] is None:
            return None
        out = np.empty(xs.shape[0], dtype=np.uint8)
        entry[10](entry[7], xs, ys, out)
        return out

    def _batch_containing_map_objects_xy(
        self, xs: npt.NDArray[np.float64], ys: npt.NDArray[np.float64], layer: SemanticMapLayer
    ) -> Optional[List[List[MapObject]]]:
        """Batch C++20 containing map-objects lookup for float64 (xs, ys) arrays."""
        if layer == SemanticMapLayer.LANE_CONNECTOR:
            lc_disp = self._resolve_fast_lc_dispatch()
            if lc_disp is None or lc_disp[2] != 1 or lc_disp[6] is None:
                return None
            if lc_disp[1] == 0:
                return [[] for _ in range(xs.shape[0])]
            idx_lists = lc_disp[6](lc_disp[4], xs, ys)
            lc_ids = lc_disp[5]
            obj_cache = self._map_objects[SemanticMapLayer.LANE_CONNECTOR]
            get_lc = self._get_lane_connector
            res: List[List[MapObject]] = []
            for hits in idx_lists:
                if not hits:
                    res.append([])
                else:
                    row_objs: List[MapObject] = []
                    for i in hits:
                        fid = lc_ids[i]
                        obj = obj_cache.get(fid)
                        if obj is None:
                            obj = get_lc(fid)
                        row_objs.append(obj)
                    res.append(row_objs)
            return res
        entry = self._resolve_fast_dispatch(layer)
        if entry is None or entry[3] != 1 or entry[11] is None:
            return None
        if entry[2] == 0:
            return [[] for _ in range(xs.shape[0])]
        idx_lists = entry[11](entry[7], xs, ys)
        fids = entry[8]
        obj_cache = entry[9]
        get_obj = self.get_map_object
        res = []
        for hits in idx_lists:
            if not hits:
                res.append([])
            else:
                row_objs = []
                for i in hits:
                    fid = fids[i]
                    obj = obj_cache.get(fid)
                    if obj is None:
                        obj = get_obj(fid, layer)
                    row_objs.append(obj)
                res.append(row_objs)
        return res

    def is_in_layer(self, point: Point2D, layer: SemanticMapLayer) -> bool:
        """Inherited, see superclass."""
        if layer == SemanticMapLayer.TURN_STOP:
            if is_fast_enabled():
                stop_lines_fast = self._get_fast_vector_map_layer(SemanticMapLayer.STOP_LINE)
                hit = fast_is_in_turn_stop(point, stop_lines_fast)
                if not hit or is_exact_math_mode():
                    return hit
            stop_lines = self._get_vector_map_layer(SemanticMapLayer.STOP_LINE)
            in_stop_line = stop_lines.loc[stop_lines.contains(geom.Point(point.x, point.y))]

            return any(in_stop_line.loc[in_stop_line["stop_polygon_type_fid"] == StopLineType.TURN_STOP.value].values)

        if is_fast_enabled():
            entry = self._resolve_fast_dispatch(layer)
            if entry is not None:
                if entry[3] == 1:
                    return entry[4](entry[7], point.x, point.y)
                hit = entry[4](float(point.x), float(point.y))
                if hit is not None:
                    return bool(hit)
        return bool(is_in_type(point.x, point.y, self._get_fast_vector_map_layer(layer)))

    def get_all_map_objects(self, point: Point2D, layer: SemanticMapLayer) -> List[MapObject]:
        """Inherited, see superclass."""
        try:
            return self._get_all_map_objects(point, layer)
        except KeyError:
            raise ValueError(f"Object representation for layer: {layer.name} is unavailable")

    def get_one_map_object(self, point: Point2D, layer: SemanticMapLayer) -> Optional[MapObject]:
        """Inherited, see superclass."""
        map_objects = self.get_all_map_objects(point, layer)

        if len(map_objects) > 1:
            raise AssertionError(
                f"{len(map_objects)} map objects found. Expected only one. " "Try using get_all_map_objects()"
            )

        if len(map_objects) == 0:
            return None

        return map_objects[0]

    def get_proximal_map_objects(
        self, point: Point2D, radius: float, layers: List[SemanticMapLayer]
    ) -> Dict[SemanticMapLayer, List[MapObject]]:
        """Inherited, see superclass."""
        x_min, x_max = point.x - radius, point.x + radius
        y_min, y_max = point.y - radius, point.y + radius
        patch = geom.box(x_min, y_min, x_max, y_max)

        supported_layers = self.get_available_map_objects()
        unsupported_layers = [layer for layer in layers if layer not in supported_layers]

        assert len(unsupported_layers) == 0, f"Object representation for layer(s): {unsupported_layers} is unavailable"

        object_map: Dict[SemanticMapLayer, List[MapObject]] = defaultdict(list)

        for layer in layers:
            object_map[layer] = self._get_proximity_map_object(patch, layer)

        return object_map

    def get_map_object(self, object_id: str, layer: SemanticMapLayer) -> Optional[MapObject]:
        """Inherited, see superclass."""
        try:
            if object_id not in self._map_objects[layer]:
                map_object: MapObject = self._map_object_getter[layer](object_id)
                self._map_objects[layer][object_id] = map_object

            return self._map_objects[layer][object_id]
        except KeyError:
            raise ValueError(f"Object representation for layer: {layer.name} object: {object_id} is unavailable")

    def get_distance_to_nearest_map_object(
        self, point: Point2D, layer: SemanticMapLayer
    ) -> Tuple[Optional[str], Optional[float]]:
        """Inherited from superclass."""
        if is_fast_enabled():
            entry = self._resolve_fast_dispatch(layer)
            if entry is not None:
                px = float(point.x)
                py = float(point.y)
                kind = entry[3]
                if kind == 1:
                    fids = entry[8]
                    if len(fids) > 0 and math.isfinite(px) and math.isfinite(py):
                        res = entry[5](entry[7], px, py)
                        if res is not None:
                            return fids[res[0]], float(res[1])
                else:
                    res = entry[5](px, py)
                    if res is not None:
                        return res
            surfaces = self._get_fast_vector_map_layer(layer)
            if isinstance(surfaces, _LazyGpkgLayerBase):
                res = surfaces.nearest_fid_dist_xy(float(point.x), float(point.y))
                if res is not None:
                    return res
                if len(surfaces) > 0:
                    return fast_distance_to_nearest_map_object(point, surfaces.to_gdf())
            elif surfaces is not None and len(surfaces) > 0:
                return fast_distance_to_nearest_map_object(point, surfaces)

        surfaces = self._get_vector_map_layer(layer)

        if surfaces is not None:
            surfaces['distance_to_point'] = surfaces.apply(
                lambda row: geom.Point(point.x, point.y).distance(row.geometry), axis=1
            )
            surfaces = surfaces.sort_values(by='distance_to_point')

            # A single surface might be made up of multiple polygons (due to an old practice of annotating a long
            # surface with multiple polygons; going forward there are plans by the mapping team to update the maps such
            # that one surface is covered by at most one polygon), thus we simply pick whichever polygon is closest to
            # the point.
            nearest_surface = surfaces.iloc[0]
            nearest_surface_id = nearest_surface.fid
            nearest_surface_distance = nearest_surface.distance_to_point
        else:
            nearest_surface_id = None
            nearest_surface_distance = None

        return nearest_surface_id, nearest_surface_distance

    def get_distance_to_nearest_raster_layer(self, point: Point2D, layer: SemanticMapLayer) -> float:
        """Inherited from superclass"""
        raise NotImplementedError

    def get_distances_matrix_to_nearest_map_object(
        self, points: List[Point2D], layer: SemanticMapLayer
    ) -> Optional[npt.NDArray[np.float64]]:
        """
        Returns the distance matrix (in meters) between a list of points and their nearest desired surface.
            That distance is the L1 norm from the point to the closest location on the surface.
        :param points: [m] A list of x, y coordinates in global frame.
        :param layer: A semantic layer to query.
        :return: An array of shortest distance from each point to the nearest desired surface.
        """
        if is_fast_enabled():
            surfaces = self._get_fast_vector_map_layer(layer)
            if surfaces is not None and (isinstance(surfaces, _LazyGpkgLayerBase) or len(surfaces) > 0):
                return fast_distances_to_nearest_map_object(points, surfaces)

        surfaces = self._get_vector_map_layer(layer)

        if surfaces is not None:
            geopandas = _get_lazy_attr("geopandas")

            # Construct geo series
            corner_points = geopandas.GeoSeries([geom.Point(point.x, point.y) for point in points])

            # Distance
            distances = surfaces.geometry.apply(lambda g: corner_points.distance(g))

            # Distance to the nearest surface
            distances = np.asarray(distances.min())
            return cast(npt.NDArray[np.float64], distances)
        else:
            return None

    def initialize_all_layers(self) -> None:
        """
        Load all layers to vector map
        :param: None
        :return: None
        """
        for layer_name in self._vector_layer_mapping.values():
            self._load_vector_map_layer(layer_name)
        for layer_name in self._raster_layer_mapping.values():
            self._load_vector_map_layer(layer_name)
        self._load_vector_map_layer(self._LANE_CONNECTOR_POLYGON_LAYER)

    def _semantic_vector_layer_map(self, layer: SemanticMapLayer) -> str:
        """
        Mapping from SemanticMapLayer int to MapsDB internal representation of vector layers.
        :param layer: The querired semantic map layer.
        :return: A internal layer name as a string.
        @raise ValueError if the requested layer does not exist for MapsDBMap
        """
        try:
            return self._vector_layer_mapping[layer]
        except KeyError:
            raise ValueError("Unknown layer: {}".format(layer.name))

    def _semantic_raster_layer_map(self, layer: SemanticMapLayer) -> str:
        """
        Mapping from SemanticMapLayer int to MapsDB internal representation of raster layers.
        :param layer: The queried semantic map layer.
        :return: A internal layer name as a string.
        @raise ValueError if the requested layer does not exist for MapsDBMap
        """
        try:
            return self._raster_layer_mapping[layer]
        except KeyError:
            raise ValueError("Unknown layer: {}".format(layer.name))

    def _get_lazy_backend(self) -> Any:
        if not is_fast_enabled():
            return None
        if not self._lazy_backend_checked:
            self._lazy_backend_checked = True
            if isinstance(self._maps_db, GPKGMapsDB):
                self._lazy_backend = get_lazy_backend_for_gpkg_db(self._maps_db, self._map_name)
        return self._lazy_backend

    def _get_fast_layer(self, layer_name: str) -> Any:
        if layer_name in self._vector_map or not is_fast_enabled():
            return self._load_vector_map_layer(layer_name)
        backend = self._get_lazy_backend()
        if backend is not None:
            lazy_layer = backend.get_layer(layer_name)
            if lazy_layer is not None:
                return lazy_layer
        return self._load_vector_map_layer(layer_name)

    def _get_fast_vector_map_layer(self, layer: SemanticMapLayer) -> Any:
        layer_id = self._semantic_vector_layer_map(layer)
        return self._get_fast_layer(layer_id)

    def _get_fast_boundaries_layer(self) -> Any:
        if "boundaries" in self._vector_map:
            return self._vector_map["boundaries"]
        if is_fast_enabled():
            backend = self._get_lazy_backend()
            if backend is not None:
                lazy_layer = backend.get_layer("boundaries")
                if lazy_layer is not None:
                    return lazy_layer
            return None
        return self._get_vector_map_layer(SemanticMapLayer.BOUNDARIES)

    def _get_vector_map_layer(self, layer: SemanticMapLayer) -> VectorLayer:
        """Inherited, see superclass."""
        layer_id = self._semantic_vector_layer_map(layer)
        return self._load_vector_map_layer(layer_id)

    def _load_raster_layer(self, layer_name: str) -> RasterLayer:
        """
        Load and cache raster layers.
        :layer_name: the name of the vector layer to be loaded.
        :return: the loaded RasterLayer.
        """
        if layer_name not in self._raster_map:
            map_layer: MapLayer = self._maps_db.load_layer(self._map_name, layer_name)
            self._raster_map[layer_name] = raster_layer_from_map_layer(map_layer)

        return self._raster_map[layer_name]

    def _load_vector_map_layer(self, layer_name: str) -> VectorLayer:
        """
        Load and cache vector layers.
        :layer_name: the name of the vector layer to be loaded.
        :return: the loaded VectorLayer.
        """
        if layer_name not in self._vector_map:

            if layer_name == 'drivable_area':
                self._initialize_drivable_area()
            else:
                self._vector_map[layer_name] = self._maps_db.load_vector_layer(self._map_name, layer_name)
            sigs = self.__dict__.get("_native_gpkg_layer_sigs")
            if sigs is not None:
                from nuplan._fast.maps import snapshot_gdf_cow_signature

                gdf = self._vector_map[layer_name]
                sigs[layer_name] = snapshot_gdf_cow_signature(gdf)
        return self._vector_map[layer_name]

    def _get_all_map_objects(self, point: Point2D, layer: SemanticMapLayer) -> List[MapObject]:
        """
        Gets a list of lanes where its polygon overlaps the queried point.
        :param point: [m] x, y coordinates in global frame.
        :return: a list of lanes. An empty list if no lanes were found.
        """
        if layer == SemanticMapLayer.LANE_CONNECTOR:
            return self._get_all_lane_connectors(point)
        else:
            if is_fast_enabled():
                entry = self._resolve_fast_dispatch(layer)
                if entry is not None:
                    if entry[3] == 1:
                        hits = entry[6](entry[7], point.x, point.y)
                        if not hits:
                            return []
                        fids = entry[8]
                        obj_cache = entry[9]
                        out: List[MapObject] = []
                        for idx in hits:
                            fid = fids[idx]
                            obj = obj_cache.get(fid)
                            if obj is None:
                                obj = self.get_map_object(fid, layer)
                            out.append(obj)
                        return out
                    obj_cache = entry[9]
                    fids_hit = entry[6](float(point.x), float(point.y))
                    if fids_hit is not None:
                        if not fids_hit:
                            return []
                        out = []
                        for fid in fids_hit:
                            obj = obj_cache.get(fid)
                            if obj is None:
                                obj = self.get_map_object(fid, layer)
                            out.append(obj)
                        return out
                layer_df = self._get_fast_vector_map_layer(layer)
                return fast_get_all_map_objects(point, layer, layer_df, self.get_map_object)
            layer_df = self._get_vector_map_layer(layer)
            ids = layer_df.loc[layer_df.contains(geom.Point(point.x, point.y))]['fid'].tolist()

            return [self.get_map_object(map_object_id, layer) for map_object_id in ids]

    def _resolve_fast_lc_dispatch(self) -> Optional[Tuple[Any, ...]]:
        lc_disp = self.__dict__.get("_fast_lc_dispatch")
        cur_vec = self._vector_map.get(self._LANE_CONNECTOR_POLYGON_LAYER)
        if lc_disp is not None and lc_disp[0] is cur_vec:
            cached_mgr = lc_disp[7]
            if cached_mgr is not None:
                if (
                    cur_vec._mgr is cached_mgr
                    and len(cached_mgr.axes[1]) == lc_disp[1]
                    and gdf_live_signature(cur_vec) == lc_disp[8]
                ):
                    return lc_disp
            elif cur_vec is None or (len(cur_vec) == lc_disp[1] and gdf_live_signature(cur_vec) == lc_disp[8]):
                return lc_disp
        lane_connectors_df = self._get_fast_layer(self._LANE_CONNECTOR_POLYGON_LAYER)
        cur_vec = self._vector_map.get(self._LANE_CONNECTOR_POLYGON_LAYER)
        if isinstance(lane_connectors_df, _LazyGpkgLayerBase) and hasattr(
            lane_connectors_df, "containing_col_strs_xy"
        ):
            lc_disp = (cur_vec, 0, 2, lane_connectors_df.containing_col_strs_xy, None, None, None, None, None)
            self._fast_lc_dispatch = lc_disp
            return lc_disp
        cpp, cap = get_layer_geos_index(lane_connectors_df)
        if cap is not None:
            lc_str_list = [str(x) for x in fast_get_col_list(lane_connectors_df, "lane_connector_fid")]
            mgr = getattr(cur_vec, "_mgr", None) if cur_vec is not None else None
            vec_sig = gdf_live_signature(cur_vec) if cur_vec is not None else None
            lc_disp = (
                cur_vec,
                len(mgr.axes[1]) if mgr is not None else len(lane_connectors_df),
                1,
                cpp.geos_layer_containing_indices_xy_c,
                cap,
                lc_str_list,
                getattr(cpp, "geos_layer_containing_indices_xy_batch_c", None),
                mgr,
                vec_sig,
            )
            self._fast_lc_dispatch = lc_disp
            return lc_disp
        return None

    def _get_all_lane_connectors(self, point: Point2D) -> List[LaneConnector]:
        """
        Gets a list of lane connectors where its polygon overlaps the queried point.
        :param point: [m] x, y coordinates in global frame.
        :return: a list of lane connectors. An empty list if no lane connectors were found.
        """
        if is_fast_enabled():
            lc_disp = self._resolve_fast_lc_dispatch()
            if lc_disp is not None:
                kind = lc_disp[2]
                if kind == 1:
                    if lc_disp[1] == 0:
                        return []
                    hits = lc_disp[3](lc_disp[4], float(point.x), float(point.y))
                    if not hits:
                        return []
                    lc_ids = lc_disp[5]
                    return [self._get_lane_connector(lc_ids[idx]) for idx in hits]
                lc_strs = lc_disp[3](float(point.x), float(point.y), "lane_connector_fid")
                if lc_strs is not None:
                    return [self._get_lane_connector(lc_id) for lc_id in lc_strs] if lc_strs else []
            lane_connectors_df = self._get_fast_layer(self._LANE_CONNECTOR_POLYGON_LAYER)
            return cast(
                List[LaneConnector],
                fast_get_all_lane_connectors(point, lane_connectors_df, self._get_lane_connector),
            )
        lane_connectors_df = self._load_vector_map_layer(self._LANE_CONNECTOR_POLYGON_LAYER)
        ids = lane_connectors_df.loc[lane_connectors_df.contains(geom.Point(point.x, point.y))][
            'lane_connector_fid'
        ].tolist()
        lane_connector_ids = list(map(str, ids))

        return [self._get_lane_connector(lane_connector_id) for lane_connector_id in lane_connector_ids]

    def _get_proximity_map_object(self, patch: geom.Polygon, layer: SemanticMapLayer) -> List[MapObject]:
        """
        Gets nearby lanes within the given patch.
        :param patch: The area to be checked.
        :param layer: desired layer to check.
        :return: A list of map objects.
        """
        if is_fast_enabled():
            layer_df = self._get_fast_vector_map_layer(layer)
            return fast_get_proximal_map_objects(patch, layer, layer_df, self.get_map_object)
        layer_df = self._get_vector_map_layer(layer)
        map_object_ids = layer_df[layer_df['geometry'].intersects(patch)]['fid']

        return [self.get_map_object(map_object_id, layer) for map_object_id in map_object_ids]

    def _has_layer_id(self, layer: SemanticMapLayer, column: str, key: Any, as_int: bool = False) -> bool:
        """Check membership of an id in a vector map layer column in O(1) when fast mode is enabled."""
        if is_fast_enabled():
            layer_df = self._get_fast_vector_map_layer(layer)
            return key in get_col_membership_set(layer_df, column, as_int=as_int)
        layer_df = self._get_vector_map_layer(layer)
        return key in layer_df[column].tolist()

    def _get_lane(self, lane_id: str) -> Lane:
        """
        Gets the lane with the given lane id.
        :param lane_id: Desired unique id of a lane that should be extracted.
        :return: Lane object.
        """
        if not self._has_layer_id(SemanticMapLayer.LANE, "lane_fid", int(lane_id), as_int=True):
            return None
        return NuPlanLane(
            lane_id,
            self._get_fast_vector_map_layer(SemanticMapLayer.LANE),
            self._get_fast_vector_map_layer(SemanticMapLayer.LANE_CONNECTOR),
            self._get_fast_vector_map_layer(SemanticMapLayer.BASELINE_PATHS),
            self._get_fast_boundaries_layer(),  # type: ignore[arg-type]
            self._get_fast_vector_map_layer(SemanticMapLayer.STOP_LINE),
            self._get_fast_layer(self._LANE_CONNECTOR_POLYGON_LAYER),
            self,
        )

    def _get_lane_connector(self, lane_connector_id: str) -> LaneConnector:
        """
        Gets the lane connector with the given lane_connector_id.
        :param lane_connector_id: Desired unique id of a lane connector that should be extracted.
        :return: LaneConnector object.
        """
        if not self._has_layer_id(SemanticMapLayer.LANE_CONNECTOR, "fid", lane_connector_id):
            return None
        return NuPlanLaneConnector(
            lane_connector_id,
            self._get_fast_vector_map_layer(SemanticMapLayer.LANE),
            self._get_fast_vector_map_layer(SemanticMapLayer.LANE_CONNECTOR),
            self._get_fast_vector_map_layer(SemanticMapLayer.BASELINE_PATHS),
            self._get_fast_boundaries_layer(),  # type: ignore[arg-type]
            self._get_fast_vector_map_layer(SemanticMapLayer.STOP_LINE),
            self._get_fast_layer(self._LANE_CONNECTOR_POLYGON_LAYER),
            self,
        )

    def _get_roadblock(self, roadblock_id: str) -> RoadBlockGraphEdgeMapObject:
        """
        Gets the roadblock with the given roadblock_id.
        :param roadblock_id: Desired unique id of a roadblock that should be extracted.
        :return: RoadBlock object.
        """
        if not self._has_layer_id(SemanticMapLayer.ROADBLOCK, "fid", roadblock_id):
            return None
        return NuPlanRoadBlock(
            roadblock_id,
            self._get_fast_vector_map_layer(SemanticMapLayer.LANE),
            self._get_fast_vector_map_layer(SemanticMapLayer.LANE_CONNECTOR),
            self._get_fast_vector_map_layer(SemanticMapLayer.BASELINE_PATHS),
            self._get_fast_boundaries_layer(),  # type: ignore[arg-type]
            self._get_fast_vector_map_layer(SemanticMapLayer.ROADBLOCK),
            self._get_fast_vector_map_layer(SemanticMapLayer.ROADBLOCK_CONNECTOR),
            self._get_fast_vector_map_layer(SemanticMapLayer.STOP_LINE),
            self._get_fast_vector_map_layer(SemanticMapLayer.INTERSECTION),
            self._get_fast_layer(self._LANE_CONNECTOR_POLYGON_LAYER),
            self,
        )

    def _get_roadblock_connector(self, roadblock_connector_id: str) -> RoadBlockGraphEdgeMapObject:
        """
        Gets the roadblock connector with the given roadblock_connector_id.
        :param roadblock_connector_id: Desired unique id of a roadblock connector that should be extracted.
        :return: RoadBlockConnector object.
        """
        if not self._has_layer_id(SemanticMapLayer.ROADBLOCK_CONNECTOR, "fid", roadblock_connector_id):
            return None
        return NuPlanRoadBlockConnector(
            roadblock_connector_id,
            self._get_fast_vector_map_layer(SemanticMapLayer.LANE),
            self._get_fast_vector_map_layer(SemanticMapLayer.LANE_CONNECTOR),
            self._get_fast_vector_map_layer(SemanticMapLayer.BASELINE_PATHS),
            self._get_fast_boundaries_layer(),  # type: ignore[arg-type]
            self._get_fast_vector_map_layer(SemanticMapLayer.ROADBLOCK),
            self._get_fast_vector_map_layer(SemanticMapLayer.ROADBLOCK_CONNECTOR),
            self._get_fast_vector_map_layer(SemanticMapLayer.STOP_LINE),
            self._get_fast_vector_map_layer(SemanticMapLayer.INTERSECTION),
            self._get_fast_layer(self._LANE_CONNECTOR_POLYGON_LAYER),
            self,
        )

    def _initialize_drivable_area(self) -> None:
        """
        Drivable area is considered as the union of road_segments, intersections and generic_drivable_areas.
        Hence, the three layers has to be joined to cover all drivable areas.
        """
        road_segments = self._load_vector_map_layer('road_segments')
        intersections = self._load_vector_map_layer('intersections')
        generic_drivable_areas = self._load_vector_map_layer('generic_drivable_areas')
        car_parks = self._load_vector_map_layer('carpark_areas')
        self._vector_map['drivable_area'] = pd.concat(
            [road_segments, intersections, generic_drivable_areas, car_parks]
        ).dropna(axis=1, how='any')

    def _get_stop_line(self, stop_line_id: str) -> StopLine:
        """
        Gets the stop line with the given stop_line_id.
        :param stop_line_id: desired unique id of a stop line that should be extracted.
        :return: NuPlanStopLine object.
        """
        return (
            NuPlanStopLine(stop_line_id, self._get_fast_vector_map_layer(SemanticMapLayer.STOP_LINE))
            if self._has_layer_id(SemanticMapLayer.STOP_LINE, "fid", stop_line_id)
            else None
        )

    def _get_crosswalk(self, crosswalk_id: str) -> NuPlanPolygonMapObject:
        """
        Gets the stop line with the given crosswalk_id.
        :param crosswalk_id: desired unique id of a stop line that should be extracted.
        :return: NuPlanStopLine object.
        """
        return (
            NuPlanPolygonMapObject(crosswalk_id, self._get_fast_vector_map_layer(SemanticMapLayer.CROSSWALK))
            if self._has_layer_id(SemanticMapLayer.CROSSWALK, "fid", crosswalk_id)
            else None
        )

    def _get_intersection(self, intersection_id: str) -> Intersection:
        """
        Gets the stop line with the given stop_line_id.
        :param intersection_id: desired unique id of a stop line that should be extracted.
        :return: NuPlanStopLine object.
        """
        return (
            NuPlanIntersection(intersection_id, self._get_fast_vector_map_layer(SemanticMapLayer.INTERSECTION))
            if self._has_layer_id(SemanticMapLayer.INTERSECTION, "fid", intersection_id)
            else None
        )

    def _get_walkway(self, walkway_id: str) -> NuPlanPolygonMapObject:
        """
        Gets the walkway with the given walkway_id.
        :param walkway_id: desired unique id of a walkway that should be extracted.
        :return: NuPlanPolygonMapObject object.
        """
        return (
            NuPlanPolygonMapObject(walkway_id, self._get_fast_vector_map_layer(SemanticMapLayer.WALKWAYS))
            if self._has_layer_id(SemanticMapLayer.WALKWAYS, "fid", walkway_id)
            else None
        )

    def _get_carpark_area(self, carpark_area_id: str) -> NuPlanPolygonMapObject:
        """
        Gets the car park area with the given car_park_area_id.
        :param carpark_area_id: desired unique id of a car park that should be extracted.
        :return: NuPlanPolygonMapObject object.
        """
        return (
            NuPlanPolygonMapObject(carpark_area_id, self._get_fast_vector_map_layer(SemanticMapLayer.CARPARK_AREA))
            if self._has_layer_id(SemanticMapLayer.CARPARK_AREA, "fid", carpark_area_id)
            else None
        )
