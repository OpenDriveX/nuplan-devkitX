from nuplan.planning.metrics.evaluation_metrics.base.within_bound_metric_base import WithinBoundMetricBase
from nuplan.planning.metrics.utils.state_extractors import extract_ego_yaw_rate


class EgoYawRateStatistics(WithinBoundMetricBase):
    """Ego yaw rate metric."""

    _statistic_unit_name = "radians_per_second"
    _extract_function = staticmethod(extract_ego_yaw_rate)
    _extract_function_params = {}

    def __init__(self, name: str, category: str, max_abs_yaw_rate: float) -> None:
        super().__init__(
            name=name,
            category=category,
            min_within_bound_threshold=-max_abs_yaw_rate,
            max_within_bound_threshold=max_abs_yaw_rate,
        )
        self._max_abs_yaw_rate = max_abs_yaw_rate
