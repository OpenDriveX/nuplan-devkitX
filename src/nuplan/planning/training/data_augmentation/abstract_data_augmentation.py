from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple, cast

from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.training.data_augmentation.data_augmentation_util import ParameterToScale, ScalingDirection
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType


class AbstractAugmentor(ABC):
    """Augmentor interface used in applying data augmentation techniques to input features/targets during training."""

    _required_features: Tuple[str, ...] = ()
    _required_targets: Tuple[str, ...] = ()
    _augment_prob: float = 0.0
    _random_offset_generator: Any = None

    def validate(self, features: FeaturesType, targets: TargetsType) -> None:
        """
        Checks whether the required feature/target tensor keys match the input feature/target tensor keys.
        :param features: Input feature tensors to be validated.
        :param targets: Input target tensors to be validated.
        """
        required_features = set(self.required_features)
        present_features = set(features.keys())
        assert len(required_features - present_features) == 0, (
            f'Augmentor requires features {required_features} but invoked with '
            f'features dict that contains features {present_features}'
        )

        required_target = set(self.required_targets)
        present_target = set(targets.keys())
        assert len(required_target - present_target) == 0, (
            f'Augmentor requires target {required_target} but invoked with '
            f'targets dict that contains target {present_target}'
        )

    @abstractmethod
    def augment(
        self, features: FeaturesType, targets: TargetsType, scenario: Optional[AbstractScenario] = None
    ) -> Tuple[FeaturesType, TargetsType]:
        """Run augmentation against the input feature and target tensors."""
        pass

    @property
    def required_features(self) -> List[str]:
        """List of required features by the augmentor."""
        return list(self._required_features)

    @property
    def required_targets(self) -> List[str]:
        """List of required targets by the augmentor."""
        return list(self._required_targets)

    @property
    def augmentation_probability(self) -> ParameterToScale:
        """Augmentation probability of the augmentor."""
        return ParameterToScale(
            param=self._augment_prob,
            param_name="_augment_prob",
            scaling_direction=ScalingDirection.MAX,
        )

    @property
    def get_schedulable_attributes(self) -> List[ParameterToScale]:
        """Gets attributes to be modified by augmentation scheduler callback."""
        if self._random_offset_generator is not None:
            return cast(List[ParameterToScale], self._random_offset_generator.get_schedulable_attributes())
        return []
