from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from shapely.ops import nearest_points
from shapely.strtree import STRtree

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan._fast.occupancy import FastOccupancyIndex, fast_get_nearest_entry_to
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObject
from nuplan.planning.simulation.occupancy_map.abstract_occupancy_map import Geometry, OccupancyMap

GeometryMap = Dict[str, Geometry]


class STRTreeOccupancyMap(OccupancyMap):
    """
    OccupancyMap using an SR-tree to support efficient get-nearest queries.
    """

    def __init__(self, geom_map: GeometryMap):
        """
        Constructor of STRTreeOccupancyMap.
        :param geom_map: underlying geometries for occupancy map.
        """
        self._geom_map: GeometryMap = geom_map
        self._fast_index: Optional[FastOccupancyIndex] = None
        self._fast_parent_query: Optional[Tuple[STRTreeOccupancyMap, Geometry, int, List[Tuple[str, Geometry]]]] = None
        self._strtree_cache: Optional[Tuple[int, STRtree, Dict[int, str]]] = None

    def _get_fast_index(self) -> FastOccupancyIndex:
        if self._fast_index is None:
            self._fast_index = FastOccupancyIndex(self._geom_map)
        return self._fast_index

    def _fast_upsert_box(self, geometry_id: str, box: OrientedBox) -> None:
        self._strtree_cache = None
        self._get_fast_index().upsert_box(geometry_id, box)

    def _fast_upsert_open_loop_boxes(self, tracks: List[Any], cpp_mod: Optional[Any] = None) -> List[str]:
        self._strtree_cache = None
        return self._get_fast_index().upsert_open_loop_boxes(tracks, cpp_mod)

    def _fast_upsert_idm(
        self,
        geometry_id: str,
        pts_xy: np.ndarray,
        half_w: float,
        box: OrientedBox,
        poly_holder: List[Optional[Geometry]],
        cpp_mod: Any,
    ) -> None:
        self._strtree_cache = None
        self._get_fast_index().upsert_idm(geometry_id, pts_xy, half_w, box, poly_holder, cpp_mod)

    def _fast_upsert_idm_path_range_exact(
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
        self._strtree_cache = None
        self._get_fast_index().upsert_idm_path_range_exact(
            geometry_id, prog_arr, xy_arr, start_p, end_p, half_w, box, inner_spec, cpp_mod, prog_list
        )

    def _fast_upsert_corridor_rel_exact(
        self,
        geometry_id: str,
        ox: float,
        oy: float,
        pts_rel: np.ndarray,
        half_w: float,
        square_caps: bool,
        box: OrientedBox,
        materialize_fn: Callable[[], Geometry],
        cpp_mod: Any,
    ) -> None:
        self._strtree_cache = None
        self._get_fast_index().upsert_corridor_rel_exact(
            geometry_id, ox, oy, pts_rel, half_w, square_caps, box, materialize_fn, cpp_mod
        )

    def _fast_corridor_query_nearest(
        self,
        agent_token: str,
        q_pts: np.ndarray,
        q_half_w: float,
        q_buf_fn: Callable[[], Geometry],
        cpp_mod: Any,
    ) -> Optional[Tuple[str, Geometry, float]]:
        return self._get_fast_index().corridor_query_nearest(
            agent_token, q_pts, q_half_w, q_buf_fn, cpp_mod, STRTreeOccupancyMap
        )

    def _fast_corridor_query_nearest_path(
        self,
        agent_token: str,
        agent: Any,
        q_half_w: float,
        cpp_mod: Any,
    ) -> Optional[Tuple[str, Geometry, float]]:
        return self._get_fast_index().corridor_query_nearest_path(
            agent_token, agent, q_half_w, cpp_mod, STRTreeOccupancyMap
        )

    def _fast_planner_corridor_query_nearest(
        self,
        ego_token: str,
        q_pts: np.ndarray,
        q_half_w: float,
        ego_box: OrientedBox,
        q_poly_fn: Callable[[], Geometry],
        cpp_mod: Any,
    ) -> Optional[Tuple[str, Geometry, float]]:
        return self._get_fast_index().planner_corridor_query_nearest(
            ego_token, q_pts, q_half_w, ego_box, q_poly_fn, cpp_mod, STRTreeOccupancyMap
        )

    def _fast_planner_corridor_query_nearest_path(
        self,
        ego_token: str,
        ego_path: Any,
        start_p: float,
        end_p: float,
        q_half_w: float,
        ego_box: OrientedBox,
        cpp_mod: Any,
    ) -> Optional[Tuple[str, Geometry, float]]:
        return self._get_fast_index().planner_corridor_query_nearest_path(
            ego_token, ego_path, start_p, end_p, q_half_w, ego_box, cpp_mod, STRTreeOccupancyMap
        )

    def get_nearest_entry_to(self, geometry_id: str) -> Tuple[str, Geometry, float]:
        """Inherited, see superclass."""
        assert self.contains(geometry_id), "This occupancy map does not contain given geometry id"
        if self._fast_index is not None:
            self._fast_index.materialize_all()

        if is_fast_enabled():
            if is_exact_math_mode():
                # Deterministic tie-breaking by lexicographical geometry_id (independent of STRtree memory layout)
                query_geom = self._geom_map[geometry_id]
                if not query_geom.is_empty:
                    other_ids = [gid for gid in self._geom_map if gid != geometry_id]
                    if len(other_ids) == 1:
                        nearest = self._geom_map[other_ids[0]]
                        if not nearest.is_empty:
                            d = float(query_geom.distance(nearest))
                            if math.isfinite(d):
                                return other_ids[0], nearest, d
                    elif len(other_ids) > 1:
                        import shapely as _shp

                        other_geoms = [self._geom_map[gid] for gid in other_ids]
                        dists = _shp.distance(query_geom, other_geoms)
                        min_d = float(np.min(dists))
                        if math.isfinite(min_d):
                            matches = np.flatnonzero(dists == min_d)
                            best_k = min(matches.tolist(), key=lambda idx: other_ids[idx])
                            return other_ids[best_k], other_geoms[best_k], float(dists[best_k])
            fast_res = fast_get_nearest_entry_to(self._geom_map, geometry_id)
            if fast_res is not None:
                return fast_res
            if self._fast_parent_query is not None:
                parent_occ, query_geom, saved_ver, extra_inserts = self._fast_parent_query
                parent_idx = parent_occ._fast_index
                if parent_idx is not None and parent_idx.version == saved_ver:
                    parent_idx.materialize_all()
                    full_tree, full_idx = parent_occ._build_strtree()
                    hit_indices = full_tree.query(query_geom)
                    exact_hits = {
                        full_idx[id(g)]: g for g in full_tree.geometries.take(hit_indices) if g.intersects(query_geom)
                    }
                    for extra_gid, extra_geom in extra_inserts:
                        exact_hits[extra_gid] = extra_geom
                    sub_exact = STRTreeOccupancyMap(exact_hits)
                    strtree, index_by_id = sub_exact._build_strtree(geometry_id)
                    query_self = sub_exact.get(geometry_id)
                    nearest_index = strtree.nearest(query_self)
                    nearest = strtree.geometries.take(nearest_index)
                    p1, p2 = nearest_points(query_self, nearest)
                    return index_by_id[id(nearest)], nearest, p1.distance(p2)

        strtree, index_by_id = self._build_strtree(geometry_id)
        nearest_index = strtree.nearest(self.get(geometry_id))
        nearest = strtree.geometries.take(nearest_index)
        p1, p2 = nearest_points(self.get(geometry_id), nearest)
        return index_by_id[id(nearest)], nearest, p1.distance(p2)

    def intersects(self, geometry: Geometry) -> OccupancyMap:
        """Inherited, see superclass."""
        if is_fast_enabled():
            if not self._geom_map:
                return STRTreeOccupancyMap({})
            if is_exact_math_mode():
                fidx = self._get_fast_index()
                return STRTreeOccupancyMap(fidx.intersects_dict(geometry))
            # bit_exact mode: preserve exact upstream STRtree.query() traversal order.
            fidx = self._fast_index
            if fidx is not None:
                fidx._sync_mode(1)
            if fidx is None or fidx.lazy_count == 0:
                ver = fidx.version if fidx is not None else 0
                cache = self._strtree_cache
                if cache is None or cache[0] != ver:
                    strtree, index_by_id = self._build_strtree()
                    self._strtree_cache = (ver, strtree, index_by_id)
                else:
                    _, strtree, index_by_id = cache
                indices = strtree.query(geometry, predicate="intersects")
                return STRTreeOccupancyMap(
                    {index_by_id[id(geom)]: geom for geom in strtree.geometries.take(indices)}
                )
            # Lazy slots present: use AABB prefilter to avoid materializing untouched slots on 0/1 hits.
            hit_dict = fidx.intersects_dict(geometry)
            if len(hit_dict) <= 1:
                return STRTreeOccupancyMap(hit_dict)
            fidx.materialize_all()
            ver = fidx.version
            cache = self._strtree_cache
            if cache is None or cache[0] != ver:
                strtree, index_by_id = self._build_strtree()
                self._strtree_cache = (ver, strtree, index_by_id)
            else:
                _, strtree, index_by_id = cache
            indices = strtree.query(geometry)
            hit_geom_ids = {id(g) for g in hit_dict.values()}
            ordered_hits = {
                index_by_id[id(geom)]: geom
                for geom in strtree.geometries.take(indices)
                if id(geom) in hit_geom_ids
            }
            return STRTreeOccupancyMap(ordered_hits)

        if self._fast_index is not None:
            self._fast_index.materialize_all()
        strtree, index_by_id = self._build_strtree()
        indices = strtree.query(geometry)
        return STRTreeOccupancyMap(
            {index_by_id[id(geom)]: geom for geom in strtree.geometries.take(indices) if geom.intersects(geometry)}
        )

    def insert(self, geometry_id: str, geometry: Geometry) -> None:
        """Inherited, see superclass."""
        self._strtree_cache = None
        if self._fast_parent_query is not None:
            if geometry_id not in self._geom_map:
                self._fast_parent_query[3].append((geometry_id, geometry))
            else:
                self._fast_parent_query = None
        self._geom_map[geometry_id] = geometry
        if self._fast_index is not None:
            self._fast_index.upsert_geom(geometry_id, geometry)

    def get(self, geometry_id: str) -> Geometry:
        """Inherited, see superclass."""
        if self._fast_index is not None:
            self._fast_index._sync_mode()
        geom = self._geom_map[geometry_id]
        if geom is None and self._fast_index is not None:
            return self._fast_index.materialize_slot(self._fast_index.id_to_slot[geometry_id])
        return geom

    def set(self, geometry_id: str, geometry: Geometry) -> None:
        """Inherited, see superclass."""
        self._strtree_cache = None
        self._fast_parent_query = None
        self._geom_map[geometry_id] = geometry
        if self._fast_index is not None:
            self._fast_index.upsert_geom(geometry_id, geometry)

    def get_all_ids(self) -> List[str]:
        """Inherited, see superclass."""
        return list(self._geom_map.keys())

    def get_all_geometries(self) -> List[Geometry]:
        """Inherited, see superclass."""
        if self._fast_index is not None:
            self._fast_index.materialize_all()
        return list(self._geom_map.values())

    @property
    def size(self) -> int:
        """Inherited, see superclass."""
        return len(self._geom_map)

    def is_empty(self) -> bool:
        """Inherited, see superclass."""
        return not self._geom_map

    def contains(self, geometry_id: str) -> bool:
        """Inherited, see superclass."""
        return geometry_id in self._geom_map

    def remove(self, geometry_ids: List[str]) -> None:
        """Remove geometries from the occupancy map by ids."""
        self._strtree_cache = None
        self._fast_parent_query = None
        if not len(geometry_ids):
            return
        if self._fast_index is not None:
            cpp_mod = get_fast_sim_cpp()
            if cpp_mod is not None and self._fast_index.remove_batch(geometry_ids, cpp_mod):
                return
        for id in geometry_ids:
            assert id in self._geom_map, "Geometry does not exist in occupancy map"
            self._geom_map.pop(id)
            if self._fast_index is not None:
                self._fast_index.remove(id)

    def _get_other_geometries(self, ignore_id: str) -> GeometryMap:
        """
        Returns all geometries as except for one specified by ignore_id

        :param ignore_id: the key corresponding to the geometry to be skipped
        :return: GeometryMap
        """
        return {geom_id: geom for geom_id, geom in self._geom_map.items() if geom_id not in ignore_id}

    def _build_strtree(self, ignore_id: Optional[str] = None) -> Tuple[STRtree, Dict[int, str]]:
        """
        Constructs an STRTree from the geometries stored in the geometry map. Additionally, returns a index-id
        mapping to the original keys of the geometries. Has the option to build a tree omitting on geometry
        :param ignore_id: the key corresponding to the geometry to be skipped
        :return: STRTree containing the values of _geom_map, index mapping to the original keys
        """
        if ignore_id is not None:
            temp_geom_map = self._get_other_geometries(ignore_id)
        else:
            temp_geom_map = self._geom_map

        strtree = STRtree(list(temp_geom_map.values()))
        index_by_id = {id(geom): geom_id for geom_id, geom in temp_geom_map.items()}

        return strtree, index_by_id


class STRTreeOccupancyMapFactory:
    """
    Factory for STRTreeOccupancyMap.
    """

    @staticmethod
    def get_from_boxes(scene_objects: List[SceneObject]) -> OccupancyMap:
        """
        Builds an STRTreeOccupancyMap from a list of SceneObject. The underlying dictionary will have the format
          key    : value
        return {geom_id: geom for geom_id, geom in self._geom_map.items() if ge
          token1 : [Polygon, LineString]
          token2 : [Polygon, LineString]
        The polygon is derived from the corners of each SceneObject
        :param scene_objects: list of SceneObject to be converted
        :return: STRTreeOccupancyMap
        """
        return STRTreeOccupancyMap(
            {
                scene_object.track_token: scene_object.box.geometry
                for scene_object in scene_objects
                if scene_object.track_token is not None
            }
        )

    @staticmethod
    def get_from_geometry(geometries: List[Geometry], geometry_ids: Optional[List[str]] = None) -> OccupancyMap:
        """
        Builds an STRTreeOccupancyMap from a list of Geometry. The underlying dictionary will have the format
          key    : value
          token1 : [Polygon, LineString]
          token2 : [Polygon, LineString]]
        :param geometries: list of [Polygon, LineString]
        :param geometry_ids: list of corresponding ids
        :return: STRTreeOccupancyMap
        """
        if geometry_ids is None:
            return STRTreeOccupancyMap({str(geom_id): geom for geom_id, geom in enumerate(geometries)})

        return STRTreeOccupancyMap({str(geom_id): geom for geom_id, geom in zip(geometry_ids, geometries)})
