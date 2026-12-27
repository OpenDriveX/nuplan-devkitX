from nuplan.planning.metrics.evaluation_metrics.base.within_bound_metric_base import WithinBoundMetricBase
from nuplan.planning.metrics.utils.state_extractors import extract_ego_yaw_rate


class EgoYawAccelerationStatistics(WithinBoundMetricBase):
    """Ego yaw acceleration metric."""

    _statistic_unit_name = "radians_per_second_squared"
    _extract_function = staticmethod(extract_ego_yaw_rate)
    _extract_function_params = {"deriv_order": 2, "poly_order": 3}

    def __init__(self, name: str, category: str, max_abs_yaw_accel: float) -> None:
        super().__init__(
            name=name,
            category=category,
            min_within_bound_threshold=-max_abs_yaw_accel,
            max_within_bound_threshold=max_abs_yaw_accel,
        )
        self._max_abs_yaw_accel = max_abs_yaw_accel
