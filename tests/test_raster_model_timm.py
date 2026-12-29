"""Unit tests for timm v1.0.32 modernized RasterModel and packaging constraints."""

from __future__ import annotations

import ast
import pathlib
from typing import Any

import pytest
import yaml

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_RASTER_MODEL_PATH = _REPO_ROOT / "src" / "nuplan" / "planning" / "training" / "modeling" / "models" / "raster_model.py"
_RASTER_YAML_PATH = (
    _REPO_ROOT / "src" / "nuplan" / "planning" / "script" / "config" / "common" / "model" / "raster_model.yaml"
)
_PYPROJECT_PATH = _REPO_ROOT / "pyproject.toml"


def _require_torch_and_timm() -> tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    return torch, timm


def test_raster_model_config_defaults_and_pyproject_timm_floor() -> None:
    """Verify Hydra YAML defaults, timm>=1.0.20 floor, and absence of timm.scheduler."""
    cfg = yaml.safe_load(_RASTER_YAML_PATH.read_text(encoding="utf-8"))
    assert cfg["model_name"] == "resnet50"
    assert cfg["num_input_channels"] == 4
    assert cfg["reinit_first_conv_if_non_rgb"] is False
    assert cfg["use_channels_last"] is False
    assert cfg["use_bf16"] is False
    assert cfg["compile_model"] is False

    import tomllib

    pyproject = tomllib.loads(_PYPROJECT_PATH.read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    assert "timm>=1.0.20" in extras["torch"]
    assert "timm>=1.0.20" in extras["all"]
    assert "timm>=0.9" not in extras["torch"]
    assert "timm>=0.9" not in extras["all"]

    source = _RASTER_MODEL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("timm.scheduler"), f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("timm.scheduler"), f"Forbidden import: {node.module}"


@pytest.mark.parametrize(
    ("model_name", "expected_first_conv"),
    [
        ("resnet50", "conv1"),
        ("resnet50d", "conv1.0"),
        ("convnext_tiny", "stem.0"),
        ("vit_tiny_patch16_224", "patch_embed.proj"),
        ("repvit_m1_0", "stem.conv1.c"),
    ],
)
def test_modern_timm_backbones_construct_and_forward(model_name: str, expected_first_conv: str) -> None:
    """Modern timm v1 backbones build and run forward without NameError or strict-arg TypeError."""
    torch, _ = _require_torch_and_timm()
    from nuplan.planning.training.modeling.models.raster_model import RasterModel
    from nuplan.planning.training.preprocessing.features.raster import Raster

    sampling = TrajectorySampling(num_poses=16, time_horizon=8.0)
    model = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name=model_name,
        pretrained=False,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
    ).eval()

    assert model.first_conv_name == expected_first_conv
    first_conv = model._model.get_submodule(expected_first_conv)
    assert isinstance(first_conv, torch.nn.Conv2d)
    assert first_conv.in_channels == 4

    x = torch.randn(2, 4, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        out = model({"raster": Raster(data=x)})["trajectory"].data
    assert tuple(out.shape) == (2, 16, 3)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()


def test_resnet50_drop_in_state_dict_and_fp32_parity() -> None:
    """Modernized ResNet50 preserves exact state_dict keys and 0.0 / <=1e-5 FP32 parity."""
    torch, timm = _require_torch_and_timm()
    from nuplan.planning.training.modeling.models.raster_model import RasterModel
    from nuplan.planning.training.preprocessing.features.raster import Raster

    sampling = TrajectorySampling(num_poses=16, time_horizon=8.0)
    num_output_features = sampling.num_poses * 3

    torch.manual_seed(42)
    legacy = timm.create_model("resnet50", pretrained=False, num_classes=0, in_chans=4)
    legacy.fc = torch.nn.Linear(in_features=legacy.num_features, out_features=num_output_features)
    init_sd = {k: v.detach().clone() for k, v in legacy.state_dict().items()}

    modern = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name="resnet50",
        pretrained=False,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
    )
    assert list(modern._model.state_dict().keys()) == list(init_sd.keys())
    modern._model.load_state_dict(init_sd, strict=True)

    modern_cl = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name="resnet50",
        pretrained=False,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
        use_channels_last=True,
    )
    assert list(modern_cl._model.state_dict().keys()) == list(init_sd.keys())
    modern_cl._model.load_state_dict(init_sd, strict=True)

    torch.manual_seed(0)
    x = torch.randn(2, 4, 64, 64, dtype=torch.float32)
    target = torch.randn(2, 16, 3, dtype=torch.float32)

    legacy.eval()
    modern.eval()
    modern_cl.eval()
    with torch.no_grad():
        ref_eval = legacy(x).view(2, 16, 3)
        out_nchw = modern({"raster": Raster(data=x)})["trajectory"].data
        out_cl = modern_cl({"raster": Raster(data=x)})["trajectory"].data

    assert float((ref_eval - out_nchw).abs().max().item()) == 0.0
    assert float((ref_eval - out_cl).abs().max().item()) <= 1e-5

    # Single deterministic FP32 training step parity (forward + backward + optimizer)
    legacy.load_state_dict(init_sd, strict=True)
    modern._model.load_state_dict(init_sd, strict=True)
    legacy.train()
    modern.train()
    opt_ref = torch.optim.AdamW(legacy.parameters(), lr=1e-4)
    opt_mod = torch.optim.AdamW(modern.parameters(), lr=1e-4)

    loss_ref = torch.nn.functional.smooth_l1_loss(legacy(x).view(2, 16, 3), target)
    opt_ref.zero_grad(set_to_none=True)
    loss_ref.backward()
    opt_ref.step()

    loss_mod = torch.nn.functional.smooth_l1_loss(modern({"raster": Raster(data=x)})["trajectory"].data, target)
    opt_mod.zero_grad(set_to_none=True)
    loss_mod.backward()
    opt_mod.step()

    assert abs(float(loss_ref.item()) - float(loss_mod.item())) == 0.0
    max_param_diff = max(
        float((p_ref - p_mod).abs().max().item())
        for p_ref, p_mod in zip(legacy.parameters(), modern._model.parameters())
    )
    assert max_param_diff <= 1e-5


@pytest.mark.parametrize(
    ("model_name", "expected_first_conv", "deep_param_key"),
    [
        ("resnet50", "conv1", "layer1.0.conv1.weight"),
        ("resnet50d", "conv1.0", "layer1.0.conv1.weight"),
        ("convnext_tiny", "stem.0", "stages.0.blocks.0.conv_dw.weight"),
        ("repvit_m1_0", "stem.conv1.c", "stages.0.blocks.0.token_mixer.conv.c.weight"),
        ("vit_tiny_patch16_224", "patch_embed.proj", "blocks.0.attn.qkv.weight"),
    ],
)
def test_non_rgb_first_conv_reinit_via_traits_offline(
    model_name: str,
    expected_first_conv: str,
    deep_param_key: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offline local-dir 3ch->4ch load re-initializes trait-resolved first_conv only when opted in."""
    torch, timm = _require_torch_and_timm()
    from nuplan.planning.training.modeling.models.raster_model import RasterModel

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    sampling = TrajectorySampling(num_poses=16, time_horizon=8.0)

    torch.manual_seed(7)
    rgb_backbone = timm.create_model(model_name, pretrained=False, num_classes=10, in_chans=3)
    export_dir = tmp_path / f"{model_name}_3ch"
    timm.models.save_for_hf(rgb_backbone, str(export_dir), safe_serialization=True)

    adapted = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name=f"local-dir:{export_dir}",
        pretrained=True,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
        reinit_first_conv_if_non_rgb=False,
    )
    reinit = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name=f"local-dir:{export_dir}",
        pretrained=True,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
        reinit_first_conv_if_non_rgb=True,
    )

    assert adapted.first_conv_name == expected_first_conv
    assert reinit.first_conv_name == expected_first_conv

    w_adapted = adapted._model.get_submodule(expected_first_conv).weight.detach()
    w_reinit = reinit._model.get_submodule(expected_first_conv).weight.detach()
    assert torch.allclose(w_adapted[:, 0], w_adapted[:, 3]), (
        "timm adapt_input_conv repeats RGB channel 0 into channel 3"
    )
    assert not torch.allclose(w_reinit[:, 0], w_reinit[:, 3]), "Kaiming re-init must break cyclic RGB repetition"
    assert not torch.allclose(w_adapted, w_reinit)
    assert torch.isfinite(w_reinit).all()

    b_reinit = reinit._model.get_submodule(expected_first_conv).bias
    if b_reinit is not None:
        assert torch.equal(b_reinit.detach(), torch.zeros_like(b_reinit.detach()))

    # Deeper pretrained weights must be preserved bit-identically
    assert torch.equal(
        adapted._model.state_dict()[deep_param_key],
        reinit._model.state_dict()[deep_param_key],
    )


def test_offline_local_dir_4ch_roundtrip_preserves_trained_stem(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reloading a 4ch local-dir export preserves all weights (including first_conv) with 0.0 diff."""
    torch, timm = _require_torch_and_timm()
    from nuplan.planning.training.modeling.models.raster_model import RasterModel
    from nuplan.planning.training.preprocessing.features.raster import Raster

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    sampling = TrajectorySampling(num_poses=16, time_horizon=8.0)

    torch.manual_seed(11)
    original = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name="resnet18",
        pretrained=False,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
    ).eval()

    export_dir = tmp_path / "resnet18_4ch"
    timm.models.save_for_hf(original._model, str(export_dir), safe_serialization=True)

    reloaded = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name=f"local-dir:{export_dir}",
        pretrained=True,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
        reinit_first_conv_if_non_rgb=True,
    ).eval()

    x = torch.randn(2, 4, 64, 64, dtype=torch.float32)
    with torch.no_grad():
        out_orig = original({"raster": Raster(data=x)})["trajectory"].data
        out_reloaded = reloaded({"raster": Raster(data=x)})["trajectory"].data

    assert torch.equal(original._model.conv1.weight, reloaded._model.conv1.weight)
    assert float((out_orig - out_reloaded).abs().max().item()) == 0.0


def test_opt_in_channels_last_bf16_and_compile_cpu_safe() -> None:
    """Opt-in channels_last + BF16 + torch.compile is CPU-safe, preserves state_dict keys, and has 0 graph breaks."""
    torch, _ = _require_torch_and_timm()
    from nuplan.planning.training.modeling.models.raster_model import RasterModel
    from nuplan.planning.training.preprocessing.features.raster import Raster

    sampling = TrajectorySampling(num_poses=16, time_horizon=8.0)
    plain = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name="resnet18",
        pretrained=False,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
    )
    accel = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name="resnet18",
        pretrained=False,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
        use_channels_last=True,
        use_bf16=True,
        compile_model=True,
        compile_backend="eager",
    )

    assert list(accel.state_dict().keys()) == list(plain.state_dict().keys())
    assert accel._model.conv1.weight.is_contiguous(memory_format=torch.channels_last)

    x = torch.randn(2, 4, 64, 64, dtype=torch.float32)
    accel.eval()
    with torch.no_grad():
        out_eval = accel({"raster": Raster(data=x)})["trajectory"].data
    assert tuple(out_eval.shape) == (2, 16, 3)
    assert out_eval.dtype == torch.float32
    assert torch.isfinite(out_eval).all()
    # NumPy conversion must succeed (required by MLPlanner._infer_model)
    assert out_eval.cpu().detach().numpy().shape == (2, 16, 3)

    # state_dict keys and parameter counts remain identical after lazy compile
    assert list(accel.state_dict().keys()) == list(plain.state_dict().keys())
    assert len(list(accel.named_parameters())) == len(list(plain.named_parameters()))

    # Verify _apply invalidates compiled cache cleanly and train/backward works
    accel.to(torch.device("cpu"))
    assert accel._compiled_forward is None
    accel.train()
    out_train = accel({"raster": Raster(data=x)})["trajectory"].data
    loss = out_train.pow(2).mean()
    loss.backward()
    assert accel._model.conv1.weight.grad is not None
    assert accel._model.fc.weight.grad is not None
    assert torch.isfinite(accel._model.conv1.weight.grad).all()

    # Zero dynamo graph breaks on backbone forward
    explain = torch._dynamo.explain(accel._model.forward)(x.to(memory_format=torch.channels_last))
    assert explain.graph_break_count == 0

    # drop_path_rate forwarded when supported
    cnx = RasterModel(
        feature_builders=[],
        target_builders=[],
        model_name="convnext_tiny",
        pretrained=False,
        num_input_channels=4,
        num_features_per_pose=3,
        future_trajectory_sampling=sampling,
        drop_path_rate=0.1,
    )
    assert cnx.first_conv_name == "stem.0"


def test_hydra_raster_model_yaml_instantiate(tmp_path: pathlib.Path) -> None:
    """Hydra raster_model.yaml instantiates cleanly with defaults and modern backbone overrides."""
    torch, _ = _require_torch_and_timm()
    from hydra import compose, initialize_config_dir

    from nuplan.planning.script.builders.model_builder import build_torch_module_wrapper
    from nuplan.planning.training.modeling.models.raster_model import RasterModel
    from nuplan.planning.training.preprocessing.features.raster import Raster

    config_dir = str(_REPO_ROOT / "src" / "nuplan" / "planning" / "script" / "config" / "training")
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(
            config_name="default_training",
            overrides=[
                "+training=training_raster_model",
                f"group={tmp_path}",
                f"cache.cache_path={tmp_path / 'cache'}",
                "model.model_name=convnext_tiny",
                "model.pretrained=false",
                "model.use_channels_last=true",
                "model.use_bf16=true",
            ],
        )
    model = build_torch_module_wrapper(cfg.model)
    assert isinstance(model, RasterModel)
    assert model.first_conv_name == "stem.0"
    assert model._use_channels_last is True
    assert model._use_bf16 is True
    assert model._compile_model is False

    model.eval()
    x = torch.randn(1, 4, 224, 224, dtype=torch.float32)
    with torch.no_grad():
        out = model({"raster": Raster(data=x)})["trajectory"].data
    assert tuple(out.shape) == (1, 16, 3)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()

