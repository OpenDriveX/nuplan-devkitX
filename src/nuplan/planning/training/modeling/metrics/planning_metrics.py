from typing import List

import torch

from nuplan.planning.training.modeling.metrics.abstract_training_metric import AbstractTrainingMetric
from nuplan.planning.training.modeling.types import TargetsType


class _TrajectoryTrainingMetric(AbstractTrainingMetric):
    """Shared base for trajectory metrics with a uniform name/target interface."""

    _default_name: str = ""

    def __init__(self, name: str = "") -> None:
        self._name = name or self._default_name

    def name(self) -> str:
        """Name of the metric."""
        return self._name

    def get_list_of_required_target_types(self) -> List[str]:
        """Implemented. See interface."""
        return ["trajectory"]


class AverageDisplacementError(_TrajectoryTrainingMetric):
    """Metric representing the displacement L2 error averaged from all poses of a trajectory."""

    _default_name = "avg_displacement_error"

    def __init__(self, name: str = 'avg_displacement_error') -> None:
        super().__init__(name)

    def compute(self, predictions: TargetsType, targets: TargetsType) -> torch.Tensor:
        """Computes the metric given the ground truth targets and the model's predictions."""
        return torch.linalg.vector_norm(predictions["trajectory"].xy - targets["trajectory"].xy, dim=-1).mean()


class FinalDisplacementError(_TrajectoryTrainingMetric):
    """Metric representing the displacement L2 error from the final pose of a trajectory."""

    _default_name = "final_displacement_error"

    def __init__(self, name: str = 'final_displacement_error') -> None:
        super().__init__(name)

    def compute(self, predictions: TargetsType, targets: TargetsType) -> torch.Tensor:
        """Computes the metric given the ground truth targets and the model's predictions."""
        return torch.linalg.vector_norm(
            predictions["trajectory"].terminal_position - targets["trajectory"].terminal_position, dim=-1
        ).mean()


class AverageHeadingError(_TrajectoryTrainingMetric):
    """Metric representing the heading L2 error averaged from all poses of a trajectory."""

    _default_name = "avg_heading_error"

    def __init__(self, name: str = 'avg_heading_error') -> None:
        super().__init__(name)

    def compute(self, predictions: TargetsType, targets: TargetsType) -> torch.Tensor:
        """Computes the metric given the ground truth targets and the model's predictions."""
        errors = torch.abs(predictions["trajectory"].heading - targets["trajectory"].heading)
        return torch.atan2(torch.sin(errors), torch.cos(errors)).mean()


class FinalHeadingError(_TrajectoryTrainingMetric):
    """Metric representing the heading L2 error from the final pose of a trajectory."""

    _default_name = "final_heading_error"

    def __init__(self, name: str = 'final_heading_error') -> None:
        super().__init__(name)

    def compute(self, predictions: TargetsType, targets: TargetsType) -> torch.Tensor:
        """Computes the metric given the ground truth targets and the model's predictions."""
        errors = torch.abs(predictions["trajectory"].terminal_heading - targets["trajectory"].terminal_heading)
        return torch.atan2(torch.sin(errors), torch.cos(errors)).mean()
