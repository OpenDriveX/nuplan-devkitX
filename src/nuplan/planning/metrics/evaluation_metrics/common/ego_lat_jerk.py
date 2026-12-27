from nuplan.planning.metrics.evaluation_metrics.base.within_bound_metric_base import WithinBoundMetricBase
from nuplan.planning.metrics.utils.state_extractors import extract_ego_jerk


class EgoLatJerkStatistics(WithinBoundMetricBase):
    """Ego lateral jerk metric."""

    _statistic_unit_name = "meters_per_second_cubed"
    _extract_function = staticmethod(extract_ego_jerk)
    _extract_function_params = {"acceleration_coordinate": "y"}
