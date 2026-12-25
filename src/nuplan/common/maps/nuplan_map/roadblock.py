from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, List, Optional

import pandas as pd
from shapely.geometry import Polygon

import nuplan.common.maps.nuplan_map.roadblock_connector as roadblock_connector
from nuplan._fast.config import is_fast_enabled
from nuplan._fast.maps import fast_get_col_values_for_key, fast_get_geom_at, fast_get_row_pos
from nuplan.common.maps.abstract_map import AbstractMap
from nuplan.common.maps.abstract_map_objects import LaneGraphEdgeMapObject, RoadBlockGraphEdgeMapObject, StopLine
from nuplan.common.maps.maps_datatypes import SemanticMapLayer
from nuplan.common.maps.nuplan_map.lane import NuPlanLane
from nuplan.common.maps.nuplan_map.utils import get_all_rows_with_value, get_row_with_value

if TYPE_CHECKING:
    from nuplan.common.maps.maps_datatypes import VectorLayer


def __getattr__(name: str) -> Any:
    if name == "VectorLayer":
        from nuplan.common.maps.maps_datatypes import VectorLayer

        globals()["VectorLayer"] = VectorLayer
        return VectorLayer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"VectorLayer"})


class NuPlanRoadBlock(RoadBlockGraphEdgeMapObject):
    """
    NuPlanMap implementation of Roadblock.
    """

    def __init__(
        self,
        roadblock_id: str,
        lanes_df: VectorLayer,
        lane_connectors_df: VectorLayer,
        baseline_paths_df: VectorLayer,
        boundaries_df: VectorLayer,
        roadblocks_df: VectorLayer,
        roadblock_connectors_df: VectorLayer,
        stop_lines_df: VectorLayer,
        intersections_df: VectorLayer,
        lane_connector_polygon_df: VectorLayer,
        map_data: AbstractMap,
    ):
        """
        Constructor of NuPlanRoadBlock.
        :param roadblock_id: unique identifier of the roadblock.
        :param lanes_df: the geopandas GeoDataframe that contains all lanes in the map.
        :param lane_connectors_df: the geopandas GeoDataframe that contains all lane connectors in the map.
        :param baseline_paths_df: the geopandas GeoDataframe that contains all baselines in the map.
        :param boundaries_df: the geopandas GeoDataframe that contains all boundaries in the map.
        :param roadblocks_df: the geopandas GeoDataframe that contains all roadblocks (lane groups) in the map.
        :param roadblock_connectors_df: the geopandas GeoDataframe that contains all roadblock connectors (lane group
            connectors) in the map.
        :param stop_lines_df: the geopandas GeoDataframe that contains all stop lines in the map.
        :param lane_connector_polygon_df: the geopandas GeoDataframe that contains polygons for lane connectors.
        """
        super().__init__(roadblock_id)
        self._lanes_df = lanes_df
        self._lane_connectors_df = lane_connectors_df
        self._baseline_paths_df = baseline_paths_df
        self._boundaries_df_raw: Optional[VectorLayer] = boundaries_df
        self._roadblocks_df = roadblocks_df
        self._roadblock_connectors_df = roadblock_connectors_df
        self._stop_lines_df = stop_lines_df
        self._intersections_df = intersections_df
        self._lane_connector_polygon_df = lane_connector_polygon_df
        self._roadblock = None
        self._map_data = map_data

    @property
    def _boundaries_df(self) -> VectorLayer:
        if self._boundaries_df_raw is None:
            self._boundaries_df_raw = self._map_data._get_vector_map_layer(SemanticMapLayer.BOUNDARIES)  # type: ignore[attr-defined]
        return self._boundaries_df_raw

    @_boundaries_df.setter
    def _boundaries_df(self, value: Optional[VectorLayer]) -> None:
        self._boundaries_df_raw = value

    @cached_property
    def incoming_edges(self) -> List[RoadBlockGraphEdgeMapObject]:
        """Inherited from superclass."""
        if is_fast_enabled():
            roadblock_connectors_ids = fast_get_col_values_for_key(
                self._roadblock_connectors_df, "to_lane_group_fid", self.id, "fid"
            )
        else:
            roadblock_connectors_ids = get_all_rows_with_value(
                self._roadblock_connectors_df, "to_lane_group_fid", self.id
            )["fid"].tolist()

        return [
            roadblock_connector.NuPlanRoadBlockConnector(
                str(roadblock_connector_id),
                self._lanes_df,
                self._lane_connectors_df,
                self._baseline_paths_df,
                self._boundaries_df_raw,  # type: ignore[arg-type]
                self._roadblocks_df,
                self._roadblock_connectors_df,
                self._stop_lines_df,
                self._intersections_df,
                self._lane_connector_polygon_df,
                self._map_data,
            )
            for roadblock_connector_id in roadblock_connectors_ids
        ]

    @cached_property
    def outgoing_edges(self) -> List[RoadBlockGraphEdgeMapObject]:
        """Inherited from superclass."""
        if is_fast_enabled():
            roadblock_connectors_ids = fast_get_col_values_for_key(
                self._roadblock_connectors_df, "from_lane_group_fid", self.id, "fid"
            )
        else:
            roadblock_connectors_ids = get_all_rows_with_value(
                self._roadblock_connectors_df, "from_lane_group_fid", self.id
            )["fid"].to_list()

        return [
            roadblock_connector.NuPlanRoadBlockConnector(
                str(roadblock_connector_id),
                self._lanes_df,
                self._lane_connectors_df,
                self._baseline_paths_df,
                self._boundaries_df_raw,  # type: ignore[arg-type]
                self._roadblocks_df,
                self._roadblock_connectors_df,
                self._stop_lines_df,
                self._intersections_df,
                self._lane_connector_polygon_df,
                self._map_data,
            )
            for roadblock_connector_id in roadblock_connectors_ids
        ]

    @cached_property
    def interior_edges(self) -> List[LaneGraphEdgeMapObject]:
        """Inherited from superclass."""
        if is_fast_enabled():
            lane_ids = fast_get_col_values_for_key(self._lanes_df, "lane_group_fid", self.id, "fid")
        else:
            lane_ids = get_all_rows_with_value(self._lanes_df, "lane_group_fid", self.id)["fid"].to_list()

        return [
            NuPlanLane(
                str(lane_id),
                self._lanes_df,
                self._lane_connectors_df,
                self._baseline_paths_df,
                self._boundaries_df_raw,  # type: ignore[arg-type]
                self._stop_lines_df,
                self._lane_connector_polygon_df,
                self._map_data,
            )
            for lane_id in lane_ids
        ]

    @cached_property
    def polygon(self) -> Polygon:
        """Inherited from superclass."""
        if is_fast_enabled():
            pos = fast_get_row_pos(self._roadblocks_df, "fid", self.id)
            if pos >= 0:
                return fast_get_geom_at(self._roadblocks_df, pos)  # type: ignore[no-any-return]
        return self._get_roadblock().geometry

    @cached_property
    def children_stop_lines(self) -> List[StopLine]:
        """Inherited from superclass."""
        raise NotImplementedError

    @cached_property
    def parallel_edges(self) -> List[RoadBlockGraphEdgeMapObject]:
        """Inherited from superclass."""
        raise NotImplementedError

    def _get_roadblock(self) -> pd.Series:
        """
        Gets the series from the roadblock dataframe containing roadblock's id.
        :return: the respective series from the roadblocks dataframe.
        """
        if self._roadblock is None:
            self._roadblock = get_row_with_value(self._roadblocks_df, "fid", self.id)

        return self._roadblock
