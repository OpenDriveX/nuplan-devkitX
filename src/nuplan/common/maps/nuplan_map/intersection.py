from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

from shapely.geometry import Polygon

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.maps import fast_get_geom_at, fast_get_row_pos
from nuplan.common.maps.abstract_map_objects import Intersection, Lane, LaneGraphEdgeMapObject
from nuplan.common.maps.maps_datatypes import IntersectionType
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


class NuPlanIntersection(Intersection):
    """
    NuPlanMap implementation of Intersection.
    """

    def __init__(self, intersection_id: str, intersections_df: VectorLayer) -> None:
        """
        Constructor of NuPlanIntersection.
        :param intersection_id: unique identifier of the intersection.
        :param intersections_df: the geopandas GeoDataframe that contains all intersections in the map.
        """
        self._intersections_df = intersections_df
        self._intersection_row_pos: Optional[int] = None
        if is_fast_enabled():
            pos = fast_get_row_pos(self._intersections_df, "fid", intersection_id)
            if pos >= 0:
                self._intersection = None
                self._intersection_row_pos = pos
                super().__init__(intersection_id, IntersectionType.DEFAULT)  # GPKG does not support intersection types yet
                return
        self._intersection = get_row_with_value(self._intersections_df, "fid", intersection_id)
        super().__init__(intersection_id, IntersectionType.DEFAULT)  # GPKG does not support intersection types yet

    @cached_property
    def polygon(self) -> Polygon:
        """Inherited from superclass."""
        if is_fast_enabled() and self._intersection_row_pos is not None:
            return fast_get_geom_at(self._intersections_df, self._intersection_row_pos)  # type: ignore[no-any-return]
        if self._intersection is None:
            self._intersection = get_row_with_value(self._intersections_df, "fid", self.id)
        return self._intersection.geometry

    @cached_property
    def interior_edges(self) -> List[LaneGraphEdgeMapObject]:
        """Inherited from superclass"""
        raise NotImplementedError

    @cached_property
    def incoming_edges(self) -> List[Lane]:
        """Inherited from superclass"""
        raise NotImplementedError

    @cached_property
    def center(self) -> Tuple[float, float]:
        """
        Returns center of intersection
        :return: Center of intersection
        """
        raise NotImplementedError

    @cached_property
    def is_signaled(self) -> bool:
        """
        Returns if intersection is signaled
        :return: True if intersection is signaled else False
        """
        raise NotImplementedError
