import math
from typing import Any, List, Optional, Union

import numpy as np
import numpy.typing as npt
from shapely.geometry import Polygon

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.exact_math import (
    _dd_add,
    _dd_mul,
    _dd_sincos,
    _dd_two_sum,
    _exact_interp_heading_f64,
    exact_lateral_error_dd,
    exact_principal_value,
)
from nuplan.common.actor_state.oriented_box import Dimension, OrientedBox
from nuplan.common.actor_state.state_representation import Point2D, StateSE2
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.geometry.transform import translate_laterally, translate_longitudinally

_TWO_PI = 2 * np.pi
_INTERP1D_TYPE: Any = None
_LAZY_ATTRS = ("interp1d",)


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported module attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    return __getattr__(name)


def __getattr__(name: str) -> Any:
    global _INTERP1D_TYPE
    if name == "interp1d":
        from scipy.interpolate import interp1d

        _INTERP1D_TYPE = interp1d
        globals()["interp1d"] = interp1d
        return interp1d
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(_LAZY_ATTRS))


def lateral_distance(reference: StateSE2, other: Point2D) -> float:
    """
    Lateral distance from a point to a reference pose
    :param reference: the reference pose
    :param other: the query point
    :return: the lateral distance
    """
    if is_fast_enabled() and is_exact_math_mode():
        dx_dd = _dd_two_sum(float(other.x), -float(reference.x))
        dy_dd = _dd_two_sum(float(other.y), -float(reference.y))
        return float(exact_lateral_error_dd(dx_dd, dy_dd, (float(reference.heading), 0.0)))
    return float(
        -np.sin(reference.heading) * (other.x - reference.x) + np.cos(reference.heading) * (other.y - reference.y)
    )


def longitudinal_distance(reference: StateSE2, other: Point2D) -> float:
    """
    Longitudinal distance from a point to a reference pose
    :param reference: the reference pose
    :param other: the query point
    :return: the longitudinal distance
    """
    if is_fast_enabled() and is_exact_math_mode():
        dx_dd = _dd_two_sum(float(other.x), -float(reference.x))
        dy_dd = _dd_two_sum(float(other.y), -float(reference.y))
        sh, ch = _dd_sincos(float(reference.heading))
        p1 = _dd_mul(dx_dd[0], dx_dd[1], ch[0], ch[1])
        p2 = _dd_mul(dy_dd[0], dy_dd[1], sh[0], sh[1])
        return float(_dd_add(p1[0], p1[1], p2[0], p2[1])[0])
    return float(
        np.cos(reference.heading) * (other.x - reference.x) + np.sin(reference.heading) * (other.y - reference.y)
    )


def signed_lateral_distance(ego_state: StateSE2, other: Polygon) -> float:
    """
    Computes the minimal lateral distance of ego from another polygon
    :param ego_state: the state of ego
    :param other: the query polygon
    :return: the signed lateral distance
    """
    ego_half_width = get_pacifica_parameters().half_width
    ego_left = translate_laterally(ego_state, ego_half_width)
    ego_right = translate_laterally(ego_state, -ego_half_width)

    vertices = list(zip(*other.exterior.coords.xy))
    distance_left = max(min(lateral_distance(ego_left, Point2D(*vertex)) for vertex in vertices), 0)
    distance_right = max(min(-lateral_distance(ego_right, Point2D(*vertex)) for vertex in vertices), 0)
    return distance_left if distance_left > distance_right else -distance_right


def signed_longitudinal_distance(ego_state: StateSE2, other: Polygon) -> float:
    """
    Computes the minimal longitudinal distance of ego from another polygon
    :param ego_state: the state of ego
    :param other: the query polygon
    :return: the signed lateral distance
    """
    ego_half_length = get_pacifica_parameters().half_length
    ego_front = translate_longitudinally(ego_state, ego_half_length)
    ego_back = translate_longitudinally(ego_state, -ego_half_length)

    vertices = list(zip(*other.exterior.coords.xy))
    distance_front = max(min(longitudinal_distance(ego_front, Point2D(*vertex)) for vertex in vertices), 0)
    distance_back = max(min(-longitudinal_distance(ego_back, Point2D(*vertex)) for vertex in vertices), 0)
    return distance_front if distance_front > distance_back else -distance_back


def compute_distance(lhs: StateSE2, rhs: StateSE2) -> float:
    """
    Compute the euclidean distance between two points
    :param lhs: first point
    :param rhs: second point
    :return distance between two points
    """
    return float(np.hypot(lhs.x - rhs.x, lhs.y - rhs.y))


def compute_lateral_displacements(poses: List[StateSE2]) -> List[float]:
    """
    Computes the lateral displacements (y_t - y_t-1) from a list of poses

    :param poses: list of N poses to compute displacements from
    :return: list of N-1 lateral displacements
    """
    return [poses[idx].y - poses[idx - 1].y for idx in range(1, len(poses))]


def principal_value(
    angle: Union[float, int, npt.NDArray[np.float64]], min_: float = -np.pi
) -> Union[float, npt.NDArray[np.float64]]:
    """
    Wrap heading angle in to specified domain (multiples of 2 pi alias),
    ensuring that the angle is between min_ and min_ + 2 pi. This function raises an error if the angle is infinite
    :param angle: rad
    :param min_: minimum domain for angle (rad)
    :return angle wrapped to [min_, min_ + 2 pi).
    """
    ta = type(angle)
    if (is_fast_enabled() or is_exact_math_mode()) and (
        ta is float
        or ta is np.float64
        or (ta is int and -9007199254740992 <= angle <= 9007199254740992)  # type: ignore[operator]
    ):
        assert math.isfinite(angle), "angle is not finite"
        if is_exact_math_mode():
            return exact_principal_value(float(angle), float(min_))
        return (angle - min_) % _TWO_PI + min_

    assert np.all(np.isfinite(angle)), "angle is not finite"

    if is_exact_math_mode():
        arr = np.asarray(angle, dtype=np.float64)
        mn = float(min_)
        flat = [exact_principal_value(float(v), mn) for v in arr.flat]
        return np.asarray(flat, dtype=np.float64).reshape(arr.shape)

    lhs = (angle - min_) % _TWO_PI + min_

    return lhs


def l2_euclidean_corners_distance(box1: OrientedBox, box2: OrientedBox) -> float:
    """
    Computes the L2 norm [m] of the euclidean distance between the corners of an OrientedBox in two configurations.
    :param box1: The first box configuration.
    :param box2: The second box configuration.
    :return: [m] The norm of the euclidean distance.
    """
    distances = [
        np.linalg.norm(box1_corner.array - box2_corner.array)
        for box1_corner, box2_corner in zip(box1.all_corners(), box2.all_corners())
    ]
    return float(np.linalg.norm(distances))


def se2_box_distances(
    query: StateSE2, targets: list[StateSE2], box_size: Dimension, consider_flipped: bool = True
) -> List[float]:
    """
    Computes the minimal distance [m] from a query to a list of targets. The distance is computed using the norm of the
    euclidean distances between the corners of a box spawned using the pose as center and given dimensions.
    The query box is also rotated by 180deg and the minimum of the two distances is used.
    :param query: The query pose.
    :param targets: The targets to compute the distance.
    :param box_size: The size of the box to be constructed.
    :param consider_flipped: Whether to also check for the same query pose, but rotated by 180 degrees.
    :return: A list of distances [m] from query to targets
    """
    query_box = OrientedBox(query, box_size.length, box_size.width, box_size.height)
    backwards_query_box = OrientedBox.from_new_pose(query_box, StateSE2(query.x, query.y, query.heading + np.pi))
    target_boxes = [OrientedBox(target, box_size.length, box_size.width, box_size.height) for target in targets]
    if consider_flipped:
        return [
            min(
                l2_euclidean_corners_distance(query_box, target_box),
                l2_euclidean_corners_distance(backwards_query_box, target_box),
            )
            for target_box in target_boxes
        ]
    else:
        return [l2_euclidean_corners_distance(query_box, target_box) for target_box in target_boxes]


class AngularInterpolator:
    """Creates an angular linear interpolator."""

    def __init__(self, states: npt.NDArray[np.float64], angular_states: npt.NDArray[np.float64]):
        """
        :param states: x values for interpolation
        :param angular_states: y values for interpolation
        """
        interp1d_fn = _get_lazy_attr("interp1d")
        _angular_states = np.unwrap(angular_states, axis=0)

        self.interpolator = interp1d_fn(states, _angular_states, axis=0)
        self._exact_x: Optional[npt.NDArray[np.float64]] = None
        self._exact_y: Optional[npt.NDArray[np.float64]] = None
        if _INTERP1D_TYPE is not None and isinstance(self.interpolator, _INTERP1D_TYPE):
            xs = np.asarray(states, dtype=np.float64)
            ys = np.asarray(angular_states, dtype=np.float64)
            if xs.ndim == 1 and ys.ndim >= 1 and ys.shape[0] == xs.shape[0] and xs.shape[0] >= 2:
                order = np.argsort(xs, kind="mergesort")
                self._exact_x = np.ascontiguousarray(xs[order], dtype=np.float64)
                self._exact_y = np.ascontiguousarray(ys[order], dtype=np.float64)

    def interpolate(self, sampled_state: Union[float, List[float]]) -> npt.NDArray[np.float64]:
        """
        Interpolates a single state
        :param sampled_state: The state at which to perform interpolation
        :return: The value of the state interpolating linearly at the given state
        """
        if (
            is_fast_enabled()
            and is_exact_math_mode()
            and self._exact_x is not None
            and self._exact_y is not None
            and _INTERP1D_TYPE is not None
            and isinstance(self.interpolator, _INTERP1D_TYPE)
        ):
            xs = self._exact_x
            ys = self._exact_y
            q = np.asarray(sampled_state, dtype=np.float64)
            if np.any(q < xs[0]) or np.any(q > xs[-1]):
                return principal_value(self.interpolator(sampled_state))  # type: ignore
            if not np.all(np.isfinite(q)) or not np.all(np.isfinite(xs)) or not np.all(np.isfinite(ys)):
                return principal_value(self.interpolator(sampled_state))  # type: ignore
            n = int(xs.shape[0])
            trail_shape = ys.shape[1:]
            ys_2d = ys.reshape(n, -1)
            m_cols = int(ys_2d.shape[1])
            q_flat = q.reshape(-1)
            out = np.empty((q_flat.shape[0], m_cols), dtype=np.float64)
            for idx_q in range(q_flat.shape[0]):
                qv = float(q_flat[idx_q])
                hi = int(np.searchsorted(xs, qv, side="left"))
                if hi < 1:
                    hi = 1
                elif hi >= n:
                    hi = n - 1
                lo = hi - 1
                x_lo = float(xs[lo])
                x_hi = float(xs[hi])
                for c in range(m_cols):
                    val = _exact_interp_heading_f64(x_lo, x_hi, qv, float(ys_2d[lo, c]), float(ys_2d[hi, c]))
                    assert math.isfinite(val), "angle is not finite"
                    out[idx_q, c] = val
            return out.reshape(q.shape + trail_shape)
        return principal_value(self.interpolator(sampled_state))  # type: ignore
