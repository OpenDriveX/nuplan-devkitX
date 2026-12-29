from nuplan.planning.metrics.evaluation_metrics.base.within_bound_metric_base import WithinBoundMetricBase
from nuplan.planning.metrics.utils.state_extractors import extract_ego_acceleration


class EgoLonAccelerationStatistics(WithinBoundMetricBase):
    """Ego longitudinal acceleration metric."""

    _statistic_unit_name = "meters_per_second_squared"
    _extract_function = staticmethod(extract_ego_acceleration)
    _extract_function_params = {"acceleration_coordinate": "x"}

    def __init__(self, name: str, category: str, min_lon_accel: float, max_lon_accel: float) -> None:
        super().__init__(
            name=name,
            category=category,
            min_within_bound_threshold=min_lon_accel,
            max_within_bound_threshold=max_lon_accel,
        )
        self._min_lon_accel = min_lon_accel
        self._max_lon_accel = max_lon_accel
