from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from typing import Any, List, Optional

import numpy as np
from shapely.geometry import Polygon

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import exact_obb_intersects
from nuplan._fast.geometry_cpp import (
    fast_collision_by_radius_check,
    fast_oriented_box_corners,
    fast_oriented_box_geometry,
)
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.geometry.transform import translate_longitudinally_and_laterally


class OrientedBoxPointType(IntEnum):
    """Enum for the point of interest in the oriented box."""

    FRONT_BUMPER = (1,)
    REAR_BUMPER = (2,)
    FRONT_LEFT = (3,)
    FRONT_RIGHT = (4,)
    REAR_LEFT = (5,)
    REAR_RIGHT = (6,)
    CENTER = (7,)
    LEFT = (8,)
    RIGHT = 9


@lru_cache()
def _oriented_box_corner_lru(box: OrientedBox, point: OrientedBoxPointType, exact: bool) -> Point2D:
    del exact
    if point == OrientedBoxPointType.FRONT_LEFT:
        return translate_longitudinally_and_laterally(box.center, box.half_length, box.half_width).point
    elif point == OrientedBoxPointType.FRONT_RIGHT:
        return translate_longitudinally_and_laterally(box.center, box.half_length, -box.half_width).point
    elif point == OrientedBoxPointType.REAR_LEFT:
        return translate_longitudinally_and_laterally(box.center, -box.half_length, box.half_width).point
    elif point == OrientedBoxPointType.REAR_RIGHT:
        return translate_longitudinally_and_laterally(box.center, -box.half_length, -box.half_width).point
    elif point == OrientedBoxPointType.CENTER:
        return box._center.point
    elif point == OrientedBoxPointType.FRONT_BUMPER:
        return translate_longitudinally_and_laterally(box.center, box.half_length, 0.0).point
    elif point == OrientedBoxPointType.REAR_BUMPER:
        return translate_longitudinally_and_laterally(box.center, -box.half_length, 0.0).point
    elif point == OrientedBoxPointType.LEFT:
        return translate_longitudinally_and_laterally(box.center, 0, box.half_width).point
    elif point == OrientedBoxPointType.RIGHT:
        return translate_longitudinally_and_laterally(box.center, 0, -box.half_width).point
    else:
        raise RuntimeError(f"Unknown point: {point}!")


class _ModeAwareCornerBound:
    __slots__ = ("_box",)

    def __init__(self, box: OrientedBox) -> None:
        self._box = box

    def __call__(self, point: OrientedBoxPointType) -> Point2D:
        return _oriented_box_corner_lru(self._box, point, is_exact_math_mode())

    @property
    def cache_info(self) -> Any:
        return _oriented_box_corner_lru.cache_info

    @property
    def cache_clear(self) -> Any:
        return _oriented_box_corner_lru.cache_clear

    @property
    def cache_parameters(self) -> Any:
        return _oriented_box_corner_lru.cache_parameters


class _ModeAwareCornerDescriptor:
    def __get__(self, obj: Optional[OrientedBox], objtype: Any = None) -> Any:
        if obj is None:
            return self
        return _ModeAwareCornerBound(obj)

    def __call__(self, box: OrientedBox, point: OrientedBoxPointType) -> Point2D:
        return _oriented_box_corner_lru(box, point, is_exact_math_mode())

    @property
    def cache_info(self) -> Any:
        return _oriented_box_corner_lru.cache_info

    @property
    def cache_clear(self) -> Any:
        return _oriented_box_corner_lru.cache_clear

    @property
    def cache_parameters(self) -> Any:
        return _oriented_box_corner_lru.cache_parameters


@dataclass(frozen=True)
class Dimension:
    """
    Dimensions of an oriented box
    """

    length: float  # [m] dimension
    width: float  # [m] dimension
    height: float  # [m] dimension


class OrientedBox:
    """Represents the physical space occupied by agents on the plane."""

    def __init__(self, center: StateSE2, length: float, width: float, height: float):
        """
        :param center: The pose of the geometrical center of the box
        :param length: The length of the OrientedBox
        :param width: The width of the OrientedBox
        :param height: The height of the OrientedBox
        """
        self._center = center
        self._length = length
        self._width = width
        self._height = height

    @property
    def dimensions(self) -> Dimension:
        """
        :return: Dimensions of this oriented box in meters
        """
        return Dimension(length=self.length, width=self.width, height=self.height)

    corner: Any = _ModeAwareCornerDescriptor()

    def all_corners(self) -> List[Point2D]:
        """
        Return 4 corners of oriented box (FL, RL, RR, FR)
        :return: all corners of a oriented box in a list
        """
        if is_fast_enabled():
            return fast_oriented_box_corners(self._center, self._width, self._length)
        return [
            self.corner(OrientedBoxPointType.FRONT_LEFT),
            self.corner(OrientedBoxPointType.REAR_LEFT),
            self.corner(OrientedBoxPointType.REAR_RIGHT),
            self.corner(OrientedBoxPointType.FRONT_RIGHT),
        ]

    @property
    def width(self) -> float:
        """
        Returns the width of the OrientedBox
        :return: The width of the OrientedBox
        """
        return self._width

    @property
    def half_width(self) -> float:
        """
        Returns the half width of the OrientedBox
        :return: The half width of the OrientedBox
        """
        return self._width / 2.0

    @property
    def length(self) -> float:
        """
        Returns the length of the OrientedBox
        :return: The length of the OrientedBox
        """
        return self._length

    @property
    def half_length(self) -> float:
        """
        Returns the half length of the OrientedBox
        :return: The half length of the OrientedBox
        """
        return self._length / 2.0

    @property
    def height(self) -> float:
        """
        Returns the height of the OrientedBox
        :return: The height of the OrientedBox
        """
        return self._height

    @property
    def half_height(self) -> float:
        """
        Returns the half height of the OrientedBox
        :return: The half height of the OrientedBox
        """
        return self._height / 2.0

    @property
    def center(self) -> StateSE2:
        """
        Returns the pose of the center of the OrientedBox
        :return: The pose of the center
        """
        return self._center

    @property
    def geometry(self) -> Polygon:
        """
        Returns the Polygon describing the OrientedBox, if not done yet it will build it lazily.
        :return: The Polygon of the OrientedBox
        """
        fast = is_fast_enabled()
        exact = fast and is_exact_math_mode()
        key = "_geom_exact" if exact else ("geometry" if fast else "_geom_slow")
        cached: Optional[Polygon] = self.__dict__.get(key)
        if cached is not None:
            return cached
        if fast:
            poly = fast_oriented_box_geometry(self._center, self._width, self._length)
        else:
            corners = [tuple(corner) for corner in self.all_corners()]
            poly = Polygon(corners)
        self.__dict__[key] = poly
        return poly

    @geometry.setter
    def geometry(self, value: Polygon) -> None:
        self.__dict__["geometry"] = value
        self.__dict__["_geom_exact"] = value
        self.__dict__["_geom_slow"] = value

    @geometry.deleter
    def geometry(self) -> None:
        self.__dict__.pop("geometry", None)
        self.__dict__.pop("_geom_exact", None)
        self.__dict__.pop("_geom_slow", None)

    def __hash__(self) -> int:
        """
        :return: hash for this object
        """
        return hash((self.center, self.width, self.height, self.length))

    def __eq__(self, other: object) -> bool:
        """
        Compare two oriented boxes
        :param other: object
        :return: true if other and self is equal
        """
        if not isinstance(other, OrientedBox):
            # Return NotImplemented in case the classes are not of the same type
            return NotImplemented
        return (
            math.isclose(self.width, other.width)
            and math.isclose(self.height, other.height)
            and math.isclose(self.length, other.length)
            and self.center == other.center
        )

    @classmethod
    def from_new_pose(cls, box: OrientedBox, pose: StateSE2) -> OrientedBox:
        """
        Initializer that create the same oriented box in a different pose.
        :param box: A sample box
        :param pose: The new pose
        :return: A new OrientedBox
        """
        return cls(pose, box.length, box.width, box.height)


def collision_by_radius_check(box1: OrientedBox, box2: OrientedBox, radius_threshold: Optional[float]) -> bool:
    """
    Quick check for whether two boxes are in collision using a radius check, if radius_threshold is None, an over-approximated circle around each box is considered to determine the radius
    :param box1: Oriented box (e.g., of ego)
    :param box2: Oriented box (e.g., of other tracks)
    :param radius_threshold: Radius threshold for quick collision check
    :return False if the distance between centers of the two boxes is larger than radius_threshold else True. If radius_threshold is None, radius_threshold is defined as the sum of the radius of the smallest over-approximated circles around each box
    centered at the box center (i.e., the radius_threshold is defined when over-approximated circles are external tangents).
    """
    if is_fast_enabled():
        return fast_collision_by_radius_check(box1, box2, radius_threshold)

    if not radius_threshold:
        w1, l1 = box1.width, box1.length
        w2, l2 = box2.width, box2.length
        radius_threshold = (np.hypot(w1, l1) + np.hypot(w2, l2)) / 2.0

    distance_between_centers = box1.center.distance_to(box2.center)

    return bool(distance_between_centers < radius_threshold)


def in_collision(box1: OrientedBox, box2: OrientedBox, radius_threshold: Optional[float] = None) -> bool:
    """
    Check for collision between two boxes. First do a quick check by approximating each box with a circle of given radius,
    if there is an overlap, check for the exact intersection using geometry Polygon
    :param box1: Oriented box (e.g., of ego)
    :param box2: Oriented box (e.g., of other tracks)
    :param radius: Radius for quick collision check
    :return True if there is a collision between the two boxes.
    """
    if is_exact_math_mode():
        if radius_threshold:
            if not fast_collision_by_radius_check(box1, box2, radius_threshold):
                return False
        c1 = box1._center
        c2 = box2._center
        return exact_obb_intersects(
            float(c1.x), float(c1.y), float(c1.heading), float(box1._width), float(box1._length),
            float(c2.x), float(c2.y), float(c2.heading), float(box2._width), float(box2._length),
        )
    return (
        bool(box1.geometry.intersects(box2.geometry))
        if collision_by_radius_check(box1, box2, radius_threshold)
        else False
    )
