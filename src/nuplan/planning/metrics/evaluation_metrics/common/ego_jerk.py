from typing import Any, Dict

from nuplan.planning.metrics.evaluation_metrics.base.within_bound_metric_base import WithinBoundMetricBase
from nuplan.planning.metrics.utils.state_extractors import extract_ego_jerk


class EgoJerkStatistics(WithinBoundMetricBase):
    """Ego jerk metric."""

    _statistic_unit_name = 'meters_per_second_cubed'
    _extract_function = staticmethod(extract_ego_jerk)
    _extract_function_params: Dict[str, Any] = {'acceleration_coordinate': 'magnitude'}

    def __init__(self, name: str, category: str, max_abs_mag_jerk: float) -> None:
        """
        Initializes the EgoProgressAlongExpertRouteStatistics class
        :param name: Metric name
        :param category: Metric category
        :param max_abs_mag_jerk: Maximum threshold to define if absolute jerk is within bound.
        """
        super().__init__(
            name=name,
            category=category,
            min_within_bound_threshold=-max_abs_mag_jerk,
            max_within_bound_threshold=max_abs_mag_jerk,
        )
        self._max_abs_mag_jerk = max_abs_mag_jerk
