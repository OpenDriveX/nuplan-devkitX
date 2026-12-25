from typing import Any, Callable, Dict, List, Optional, Tuple

import timm
import timm.models
import torch

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
from nuplan.planning.training.modeling.types import FeaturesType, TargetsType
from nuplan.planning.training.preprocessing.feature_builders.abstract_feature_builder import AbstractFeatureBuilder
from nuplan.planning.training.preprocessing.features.raster import Raster
from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
from nuplan.planning.training.preprocessing.target_builders.abstract_target_builder import AbstractTargetBuilder


def convert_predictions_to_trajectory(predictions: torch.Tensor) -> torch.Tensor:
    """
    Convert predictions tensor to Trajectory.data shape
    :param predictions: tensor from network
    :return: data suitable for Trajectory
    """
    num_batches = predictions.shape[0]
    return predictions.view(num_batches, -1, Trajectory.state_size())


def _get_first_conv_names(model: torch.nn.Module) -> Tuple[str, ...]:
    """
    Resolve stem convolution module name(s) via ``timm.models.get_model_traits``.
    :param model: instantiated timm backbone
    :return: tuple of dotted submodule names for the stem convolution(s)
    """
    traits = timm.models.get_model_traits(model)
    first_conv = traits.get("first_conv")
    if not first_conv:
        cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
        first_conv = cfg.get("first_conv")
    if isinstance(first_conv, str):
        return (first_conv,) if first_conv else ()
    if isinstance(first_conv, (list, tuple)):
        return tuple(name for name in first_conv if isinstance(name, str) and name)
    return ()


def _get_pretrained_in_chans(model: torch.nn.Module) -> int:
    """
    Determine the input channel count of the pretrained checkpoint metadata (defaults to 3 for RGB).
    :param model: instantiated timm backbone
    :return: channel count expected by the pretrained checkpoint before adaptation
    """
    cfg = getattr(model, "pretrained_cfg", None) or getattr(model, "default_cfg", None) or {}
    input_size = cfg.get("input_size")
    if isinstance(input_size, (list, tuple)) and len(input_size) >= 1:
        return int(input_size[0])
    return 3


class RasterModel(TorchModuleWrapper):
    """
    Wrapper around raster-based CNN/ViT model that consumes ego, agent and map data in rasterized format
    and regresses ego's future trajectory.
    """

    def __init__(
        self,
        feature_builders: List[AbstractFeatureBuilder],
        target_builders: List[AbstractTargetBuilder],
        model_name: str,
        pretrained: bool,
        num_input_channels: int,
        num_features_per_pose: int,
        future_trajectory_sampling: TrajectorySampling,
        reinit_first_conv_if_non_rgb: bool = False,
        use_channels_last: bool = False,
        use_bf16: bool = False,
        compile_model: bool = False,
        compile_mode: str = "default",
        compile_backend: Optional[str] = None,
        drop_path_rate: Optional[float] = None,
    ):
        """
        Initialize model.
        :param feature_builders: list of builders for features
        :param target_builders: list of builders for targets
        :param model_name: name of the model (e.g. resnet50, convnext_tiny, repvit_m1_0, local-dir:/path)
        :param pretrained: whether the model will be pretrained
        :param num_input_channels: number of input channels of the raster model
        :param num_features_per_pose: number of features per single pose
        :param future_trajectory_sampling: parameters of predicted trajectory
        :param reinit_first_conv_if_non_rgb: if True and pretrained channel count != num_input_channels,
            Kaiming-reinitialize the stem convolution(s) resolved via ``timm.models.get_model_traits``
        :param use_channels_last: opt-in NHWC memory format for Conv2d acceleration
        :param use_bf16: opt-in bfloat16 autocast around backbone forward (returns FP32 Trajectory)
        :param compile_model: opt-in ``torch.compile`` on backbone forward without altering ``state_dict`` keys
        :param compile_mode: ``torch.compile`` mode when using Inductor (default ``"default"``)
        :param compile_backend: optional ``torch.compile`` backend override (None uses PyTorch default Inductor)
        :param drop_path_rate: optional stochastic depth rate (only forwarded when > 0 for strict timm v1 args)
        """
        super().__init__(
            feature_builders=feature_builders,
            target_builders=target_builders,
            future_trajectory_sampling=future_trajectory_sampling,
        )

        num_output_features = future_trajectory_sampling.num_poses * num_features_per_pose
        create_kwargs: Dict[str, Any] = {
            "pretrained": pretrained,
            "num_classes": num_output_features,
            "in_chans": num_input_channels,
        }
        if drop_path_rate is not None and drop_path_rate > 0.0:
            create_kwargs["drop_path_rate"] = drop_path_rate
        self._model = timm.create_model(model_name, **create_kwargs)

        self._first_conv_names: Tuple[str, ...] = _get_first_conv_names(self._model)
        self.first_conv_name: Optional[str] = self._first_conv_names[0] if self._first_conv_names else None
        if pretrained and reinit_first_conv_if_non_rgb:
            pretrained_in_chans = _get_pretrained_in_chans(self._model)
            if num_input_channels != pretrained_in_chans:
                self._reinit_first_conv()

        self._use_channels_last: bool = bool(use_channels_last)
        self._use_bf16: bool = bool(use_bf16)
        self._compile_model: bool = bool(compile_model)
        self._compile_mode: str = compile_mode
        self._compile_backend: Optional[str] = compile_backend
        self._cl_device_type: Optional[str] = None
        self._compiled_forward: Optional[Callable[[torch.Tensor], torch.Tensor]] = None
        self._compiled_device_type: Optional[str] = None

        if self._use_channels_last:
            self._model.to(memory_format=torch.channels_last)
            self._cl_device_type = "cpu"

    def _reinit_first_conv(self) -> None:
        """Kaiming-reinitialize stem convolution module(s) resolved via timm model traits."""
        for conv_name in self._first_conv_names:
            module = self._model.get_submodule(conv_name)
            if isinstance(module, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    def _apply(self, fn: Any, recurse: bool = True) -> "RasterModel":
        """Invalidate cached compiled forward when parameters/buffers change device or dtype."""
        self._compiled_forward = None
        self._compiled_device_type = None
        return super()._apply(fn, recurse=recurse)

    def _get_forward_runner(self, device: torch.device) -> Callable[[torch.Tensor], torch.Tensor]:
        """Return backbone forward callable, lazily compiling for the active device when opted in."""
        if not self._compile_model:
            return self._model.forward
        if self._compiled_forward is None or self._compiled_device_type != device.type:
            compile_kwargs: Dict[str, Any] = {}
            if self._compile_backend is not None:
                compile_kwargs["backend"] = self._compile_backend
                if self._compile_backend == "inductor" and self._compile_mode:
                    compile_kwargs["mode"] = self._compile_mode
            elif self._compile_mode:
                compile_kwargs["mode"] = self._compile_mode
            self._compiled_forward = torch.compile(self._model.forward, **compile_kwargs)
            self._compiled_device_type = device.type
        return self._compiled_forward

    def forward(self, features: FeaturesType) -> TargetsType:
        """
        Predict
        :param features: input features containing
                        {
                            "raster": Raster,
                        }
        :return: targets: predictions from network
                        {
                            "trajectory": Trajectory,
                        }
        """
        raster: Raster = features["raster"]
        x = raster.data
        if self._use_channels_last:
            if self._cl_device_type != x.device.type and not torch.compiler.is_compiling():
                self._model.to(memory_format=torch.channels_last)
                self._cl_device_type = x.device.type
            if x.ndim == 4:
                x = x.to(memory_format=torch.channels_last)

        runner = self._get_forward_runner(x.device)
        use_internal_bf16 = (
            self._use_bf16
            and x.device.type in ("cuda", "cpu")
            and not torch.is_autocast_enabled(x.device.type)
        )
        if use_internal_bf16:
            with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16):
                predictions = runner(x)
            if predictions.dtype == torch.bfloat16:
                predictions = predictions.float()
        else:
            predictions = runner(x)

        return {"trajectory": Trajectory(data=convert_predictions_to_trajectory(predictions))}
