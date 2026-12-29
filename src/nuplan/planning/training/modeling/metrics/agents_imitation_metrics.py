from typing import List

import torch

from nuplan.planning.training.modeling.metrics.abstract_training_metric import AbstractTrainingMetric
from nuplan.planning.training.modeling.types import TargetsType


class _AgentsTrajectoryTrainingMetric(AbstractTrainingMetric):
    """Shared base for agents trajectory metrics with a uniform name/target/batch-stack interface."""

    _default_name: str = ""
    _attr: str = ""
    _wrap_angle: bool = False

    def __init__(self, name: str = "") -> None:
        self._name = name or self._default_name

    def name(self) -> str:
        """Name of the metric."""
        return self._name

    def get_list_of_required_target_types(self) -> List[str]:
        """Implemented. See interface."""
        return ["agents_trajectory"]

    def compute(self, predictions: TargetsType, targets: TargetsType) -> torch.Tensor:
        """Computes the metric given the ground truth targets and the model's predictions."""
        pred_vals = getattr(predictions["agents_trajectory"], self._attr)
        targ_vals = getattr(targets["agents_trajectory"], self._attr)
        batch_size = predictions["agents_trajectory"].batch_size
        if self._wrap_angle:
            return torch.stack(
                [
                    torch.atan2(
                        torch.sin(err := torch.abs(pred_vals[i] - targ_vals[i])), torch.cos(err)
                    ).mean()
                    for i in range(batch_size)
                ]
            ).mean()
        return torch.stack(
            [torch.linalg.vector_norm(pred_vals[i] - targ_vals[i], dim=-1).mean() for i in range(batch_size)]
        ).mean()


class AgentsAverageDisplacementError(_AgentsTrajectoryTrainingMetric):
    """Metric representing the displacement L2 error averaged from all poses of all agents' trajectory."""

    _default_name = "agents_avg_displacement_error"
    _attr = "xy"

    def __init__(self, name: str = 'agents_avg_displacement_error') -> None:
        super().__init__(name)


class AgentsFinalDisplacementError(_AgentsTrajectoryTrainingMetric):
    """Metric representing the displacement L2 error from the final pose of all agents trajectory."""

    _default_name = "agents_final_displacement_error"
    _attr = "terminal_xy"

    def __init__(self, name: str = 'agents_final_displacement_error') -> None:
        super().__init__(name)


class AgentsAverageHeadingError(_AgentsTrajectoryTrainingMetric):
    """Metric representing the heading L2 error averaged from all poses of all agents trajectory."""

    _default_name = "agents_avg_heading_error"
    _attr = "heading"
    _wrap_angle = True

    def __init__(self, name: str = 'agents_avg_heading_error') -> None:
        super().__init__(name)


class AgentsFinalHeadingError(_AgentsTrajectoryTrainingMetric):
    """Metric representing the heading L2 error from the final pose of all agents agents."""

    _default_name = "agents_final_heading_error"
    _attr = "terminal_heading"
    _wrap_angle = True

    def __init__(self, name: str = 'agents_final_heading_error') -> None:
        super().__init__(name)
