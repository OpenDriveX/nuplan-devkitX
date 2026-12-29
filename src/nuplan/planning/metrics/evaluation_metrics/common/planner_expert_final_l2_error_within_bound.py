from typing import Optional

from nuplan.planning.metrics.evaluation_metrics.common.planner_expert_average_l2_error_within_bound import (
    PlannerExpertAverageL2ErrorStatistics,
    _PlannerExpertDerivedErrorBase,
)


class PlannerExpertFinalL2ErrorStatistics(_PlannerExpertDerivedErrorBase):
    """
    L2 error of planned ego pose w.r.t expert at the final pose given a comparison time horizon.
    """

    _error_attr = "final_displacement_errors"
    _metric_key = "planner_expert_FDE"
    _unit = "meter"

    def __init__(
        self,
        name: str,
        category: str,
        planner_expert_average_l2_error_within_bound_metric: PlannerExpertAverageL2ErrorStatistics,
        max_final_l2_error_threshold: float,
        metric_score_unit: Optional[str] = None,
    ) -> None:
        super().__init__(
            name=name,
            category=category,
            planner_expert_average_l2_error_within_bound_metric=planner_expert_average_l2_error_within_bound_metric,
            max_error_threshold=max_final_l2_error_threshold,
            metric_score_unit=metric_score_unit,
        )
        self._max_final_l2_error_threshold = max_final_l2_error_threshold
