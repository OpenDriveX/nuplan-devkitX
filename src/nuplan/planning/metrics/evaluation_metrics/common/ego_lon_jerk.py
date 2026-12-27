from nuplan.planning.metrics.evaluation_metrics.base.within_bound_metric_base import WithinBoundMetricBase
from nuplan.planning.metrics.utils.state_extractors import extract_ego_jerk


class EgoLonJerkStatistics(WithinBoundMetricBase):
    """Ego longitudinal jerk metric."""

    _statistic_unit_name = "meters_per_second_cubed"
    _extract_function = staticmethod(extract_ego_jerk)
    _extract_function_params = {"acceleration_coordinate": "x"}

    def __init__(self, name: str, category: str, max_abs_lon_jerk: float) -> None:
        super().__init__(
            name=name,
            category=category,
            min_within_bound_threshold=-max_abs_lon_jerk,
            max_within_bound_threshold=max_abs_lon_jerk,
        )
        self._max_abs_lon_jerk = max_abs_lon_jerk
