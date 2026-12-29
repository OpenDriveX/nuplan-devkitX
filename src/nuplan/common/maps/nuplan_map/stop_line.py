from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, Optional

from shapely.geometry import Polygon

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.maps import fast_get_col_list, fast_get_geom_at, fast_get_row_pos
from nuplan.common.maps.abstract_map_objects import Intersection, RoadBlockGraphEdgeMapObject, StopLine
from nuplan.common.maps.maps_datatypes import StopLineType
from nuplan.common.maps.nuplan_map.utils import get_row_with_value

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


class NuPlanStopLine(StopLine):
    """
    NuPlanMap implementation of StopLine.
    """

    def __init__(self, stop_line_id: str, stop_lines_df: VectorLayer) -> None:
        """
        Constructor of NuPlanStopLine.
        :param stop_line_id: unique identifier of the stop line.
        :param stop_lines_df: the geopandas GeoDataframe that contains all stop lines in the map.
        """
        self._stop_lines_df = stop_lines_df
        self._stop_line_row_pos: Optional[int] = None
        if is_fast_enabled():
            pos = fast_get_row_pos(self._stop_lines_df, "fid", stop_line_id)
            if pos >= 0:
                self._stop_line = None
                self._stop_line_row_pos = pos
                stop_type = fast_get_col_list(self._stop_lines_df, "stop_polygon_type_fid")[pos]
                super().__init__(stop_line_id, stop_type)
                return
        self._stop_line = get_row_with_value(self._stop_lines_df, "fid", stop_line_id)
        super().__init__(stop_line_id, self._stop_line["stop_polygon_type_fid"])

    @cached_property
    def polygon(self) -> Polygon:
        """Inherited from superclass."""
        if is_fast_enabled() and self._stop_line_row_pos is not None:
            return fast_get_geom_at(self._stop_lines_df, self._stop_line_row_pos)  # type: ignore[no-any-return]
        if self._stop_line is None:
            self._stop_line = get_row_with_value(self._stop_lines_df, "fid", self.id)
        return self._stop_line.geometry

    @cached_property
    def intersection_from(self) -> Intersection:
        """Inherited from superclass"""
        raise NotImplementedError

    @cached_property
    def layer_type(self) -> StopLineType:
        """Inherited from superclass"""
        raise NotImplementedError

    @cached_property
    def parent(self) -> RoadBlockGraphEdgeMapObject:
        """Inherited from superclass"""
        raise NotImplementedError
