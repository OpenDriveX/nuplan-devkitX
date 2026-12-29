import os
from typing import Optional, Union

import torch

from nuplan._fast.config import is_fast_enabled
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType


def _torch_cuda_is_available() -> bool:
    """Check CUDA availability without triggering a ~2.4s cuInit(0) driver probe when CUDA is masked off."""
    fn = torch.cuda.is_available
    if getattr(fn, "__module__", None) == "torch.cuda":
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd is not None and cvd.strip().lower() in ("", "-1", "none", "void", "nodevfiles"):
            return False
    return bool(fn())


def _resolve_torch_device(device: Optional[Union[str, torch.device]]) -> torch.device:
    """Resolve explicit torch device override or select 'cuda' if available else 'cpu'."""
    if isinstance(device, torch.device):
        return device
    if device is None:
        return torch.device('cuda' if _torch_cuda_is_available() else 'cpu')
    if isinstance(device, str):
        cleaned = device.strip()
        if not cleaned or cleaned.lower() == 'auto':
            return torch.device('cuda' if _torch_cuda_is_available() else 'cpu')
        return torch.device(cleaned)
    raise ValueError(f"Invalid device={device!r}; expected 'auto', torch.device, device string, or None.")


class ModelLoader:
    """
    A class to load in an NNModel and prepare pytorch for inference.
    Used for simulating ML planners and smart agents throughout the nuPlan training framework.
    """

    def __init__(self, model: TorchModuleWrapper, device: Optional[Union[str, torch.device]] = "auto") -> None:
        """
        Initializes the ModelLoader class.
        :param model: Model to use for inference.
        :param device: Target torch device ('auto'/None selects CUDA if available else CPU;
            explicit 'cpu', 'cuda', 'cuda:0', or torch.device always wins).
        """
        if device is not None and not isinstance(device, (str, torch.device)):
            raise ValueError(f"Invalid device={device!r}; expected 'auto', torch.device, device string, or None.")
        self.feature_builders = model.get_list_of_required_feature()
        self._model = model
        self._device_spec: Optional[Union[str, torch.device]] = device
        self._initialized = False

    def _initialize_torch(self) -> None:
        """
        Sets up PyTorch for inference.
        """
        # We need only inference
        torch.set_grad_enabled(False)

        # Move to device
        self.device = _resolve_torch_device(self._device_spec)

    def _initialize_model(self) -> None:
        """
        Sets up the model.
        """
        self._model.eval()
        self._model = self._model.to(self.device)

    def initialize(self) -> None:
        """
        Initializes the ModelLoader
        """
        self._initialize_torch()
        self._initialize_model()
        self._initialized = True

    def build_features(self, current_input: PlannerInput, initialization: PlannerInitialization) -> FeaturesType:
        """
        Makes a single inference on a Pytorch/Torchscript model.
        :param current_input: Iteration specific inputs for building the feature.
        :param initialization: Additional data require for building the feature.
        :return: dictionary of FeaturesType types.
        """
        assert self._initialized, "The model loader has not been initialized!"

        features = {
            builder.get_feature_unique_name(): builder.get_features_from_simulation(current_input, initialization)
            for builder in self.feature_builders
        }
        if is_fast_enabled():
            dev_type = getattr(self.device, "type", str(self.device))
            is_cpu = dev_type == "cpu"
            out: FeaturesType = {}
            for name, feature in features.items():
                ft = feature.to_feature_tensor()
                ft_cls = type(ft)
                ft_cls_name = ft_cls.__name__
                is_stock_list_batched = ft_cls_name in (
                    "VectorSetMap",
                    "VectorMap",
                    "Agents",
                    "GenericAgents",
                ) and ft_cls.__module__.startswith("nuplan.planning.training.preprocessing.features.")
                # Only skip to_device(cpu) for verified stock features already residing on CPU;
                # always preserve to_device() for custom features or non-CPU tensors.
                skip_to_device = False
                if is_cpu and is_stock_list_batched:
                    if ft_cls_name in ("Agents", "GenericAgents"):
                        ego_list = getattr(ft, "ego", None)
                        sample = ego_list[0] if ego_list else None
                    elif ft_cls_name == "VectorMap":
                        coords_list = getattr(ft, "coords", None)
                        sample = coords_list[0] if coords_list else None
                    else:
                        coords_map = getattr(ft, "coords", None)
                        first_list = next(iter(coords_map.values()), None) if isinstance(coords_map, dict) else None
                        sample = first_list[0] if first_list else None
                    s_dev = getattr(sample, "device", None)
                    skip_to_device = s_dev is None or getattr(s_dev, "type", str(s_dev)) == "cpu"
                if not skip_to_device:
                    ft = ft.to_device(self.device)
                # Stock list-batched features already have batch_size == 1 after to_feature_tensor();
                # skip redundant collate([ft]) + __post_init__ validation when batch size is 1.
                if is_stock_list_batched:
                    bs_val = getattr(ft, "batch_size", None)
                    if bs_val is None:
                        bs_val = getattr(ft, "num_of_batches", None)
                    if bs_val == 1:
                        out[name] = ft
                        continue
                out[name] = ft.collate([ft])
            return out
        features = {name: feature.to_feature_tensor() for name, feature in features.items()}
        features = {name: feature.to_device(self.device) for name, feature in features.items()}
        features = {name: feature.collate([feature]) for name, feature in features.items()}
        return features

    def infer(self, features: FeaturesType) -> TargetsType:
        """
        Makes a single inference on a PyTorch model.

        :param features: dictionary of feature types
        :return: dictionary of target types
        """
        assert self._initialized is True, "The model loader has not been initialized!"
        with torch.inference_mode():
            return self._model.forward(features)
