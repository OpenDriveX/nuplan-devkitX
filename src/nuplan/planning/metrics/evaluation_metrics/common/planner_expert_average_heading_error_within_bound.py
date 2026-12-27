from typing import Optional

from nuplan.planning.metrics.evaluation_metrics.common.planner_expert_average_l2_error_within_bound import (
    PlannerExpertAverageL2ErrorStatistics,
    _PlannerExpertDerivedErrorBase,
)


class PlannerExpertAverageHeadingErrorStatistics(_PlannerExpertDerivedErrorBase):
    """
    Average of absolute difference between planned ego heading and expert heading given a comparison time horizon.
    """

    _error_attr = "average_heading_errors"
    _metric_key = "planner_expert_AHE"
    _unit = "radian"

    def __init__(
        self,
        name: str,
        category: str,
        planner_expert_average_l2_error_within_bound_metric: PlannerExpertAverageL2ErrorStatistics,
        max_average_heading_error_threshold: float,
        metric_score_unit: Optional[str] = None,
    ) -> None:
        super().__init__(
            name=name,
            category=category,
            planner_expert_average_l2_error_within_bound_metric=planner_expert_average_l2_error_within_bound_metric,
            max_error_threshold=max_average_heading_error_threshold,
            metric_score_unit=metric_score_unit,
        )
        self._max_average_heading_error_threshold = max_average_heading_error_threshold
