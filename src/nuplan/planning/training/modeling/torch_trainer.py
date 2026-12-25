"""Lightweight pure-PyTorch training runtime replacing pytorch-lightning.

Implements only the training, callback, datamodule, checkpointing, and logging interfaces
actually used by nuPlan (``LightningModule``, ``LightningDataModule``, ``Callback``,
``ModelCheckpoint``, ``LearningRateMonitor``, ``GPUStatsMonitor``, ``DDPPlugin``,
``TrackioLogger``, ``TensorBoardLogger``, ``Trainer``, and ``seed_everything``).
"""

from __future__ import annotations

import atexit
import contextlib
import inspect
import json
import logging
import os
import pickle
import re
import struct
import sys
import weakref
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import torch
    import torch.nn as nn

    _ModuleBase: Any = nn.Module
except ImportError:  # pragma: no cover - allows importing Callback/seed/TrackioLogger without [torch]
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _ModuleBase = object

from nuplan.common.utils.seed import seed_everything

logger = logging.getLogger(__name__)

_TRACKIO_DIR_MODULES = (
    "trackio",
    "trackio.utils",
    "trackio.sqlite_storage",
    "trackio.bucket_storage",
    "trackio.registry_bucket",
)
_BLOCKED_TRACKIO_REMOTE_ENV_VARS = (
    "TRACKIO_SPACE_ID",
    "TRACKIO_BUCKET_ID",
    "TRACKIO_SERVER_URL",
    "TRACKIO_DATASET_ID",
    "TRACKIO_WEBHOOK_URL",
)
_BLOCKED_TRACKIO_REMOTE_KWARGS = (
    "space_id",
    "bucket_id",
    "server_url",
    "dataset_id",
    "webhook_url",
)
_ACTIVE_MANAGED_TRACKIO_DIR: Optional[str] = None


def _sanitize_trackio_name(name: str, default: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z._-]+", "_", str(name)).strip("._-")
    return cleaned or default


def _sanitize_scalar(value: Any) -> Optional[Union[int, float]]:
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    return None


def _sanitize_trackio_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not config:
        return {}
    clean: Dict[str, Any] = {}
    for key, val in config.items():
        ks = str(key)
        if ks.startswith("_"):
            continue
        if isinstance(val, (str, int, float, bool)) or val is None:
            clean[ks] = val
        elif isinstance(val, Path):
            clean[ks] = str(val)
        elif isinstance(val, (list, tuple)):
            clean[ks] = [str(item) if isinstance(item, Path) else item for item in val]
    return clean


def _set_trackio_module_dirs(target_dir: Path) -> None:
    """Sync cached ``TRACKIO_DIR`` / ``MEDIA_DIR`` / ``ARTIFACTS_DIR`` constants across all loaded trackio modules."""
    media_dir = target_dir / "media"
    artifacts_dir = target_dir / "artifacts"
    seen: set[str] = set()
    for mod_name in _TRACKIO_DIR_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            seen.add(mod_name)
            if hasattr(mod, "TRACKIO_DIR"):
                setattr(mod, "TRACKIO_DIR", target_dir)
            if hasattr(mod, "MEDIA_DIR"):
                setattr(mod, "MEDIA_DIR", media_dir)
            if hasattr(mod, "ARTIFACTS_DIR"):
                setattr(mod, "ARTIFACTS_DIR", artifacts_dir)
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod_name in seen or (mod_name != "trackio" and not mod_name.startswith("trackio.")):
            continue
        if hasattr(mod, "TRACKIO_DIR"):
            setattr(mod, "TRACKIO_DIR", target_dir)
        if hasattr(mod, "MEDIA_DIR"):
            setattr(mod, "MEDIA_DIR", media_dir)
        if hasattr(mod, "ARTIFACTS_DIR"):
            setattr(mod, "ARTIFACTS_DIR", artifacts_dir)


def _strip_blocked_trackio_remote_env_vars() -> None:
    for var in _BLOCKED_TRACKIO_REMOTE_ENV_VARS:
        if os.environ.get(var):
            logger.warning("Ignoring blocked remote Trackio env var %s to enforce local-only logging.", var)
            os.environ.pop(var, None)


def sync_trackio_dir(target_dir: Union[str, Path]) -> Path:
    """Point Trackio env var and all cached module-level Path constants strictly at ``target_dir``."""
    resolved = Path(target_dir).resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(resolved, 0o700)
    os.environ["TRACKIO_DIR"] = str(resolved)
    os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = "0"
    _strip_blocked_trackio_remote_env_vars()
    _set_trackio_module_dirs(resolved)
    return resolved


def _is_rank_zero(rank: Optional[int] = None) -> bool:
    if rank is not None:
        return int(rank) == 0
    if torch is not None:
        dist = getattr(torch, "distributed", None)
        if dist is not None and dist.is_available() and dist.is_initialized():
            return int(dist.get_rank()) == 0
    env_rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    try:
        return int(env_rank) == 0
    except ValueError:
        return True


def _is_distributed_runtime() -> bool:
    if torch is not None:
        dist = getattr(torch, "distributed", None)
        if dist is not None and dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size()) > 1
    try:
        return int(os.environ.get("WORLD_SIZE", "1")) > 1
    except ValueError:
        return False


def _is_safetensors_path(filepath: Union[str, Path]) -> bool:
    return Path(filepath).suffix.lower() == ".safetensors"


def _normalize_safetensors_device(map_location: Any) -> Union[str, int]:
    if map_location is None or callable(map_location):
        return "cpu"
    if isinstance(map_location, int):
        return map_location
    if torch is not None and isinstance(map_location, torch.device):
        if map_location.type == "cuda" and map_location.index is None:
            return "cuda:0"
        return str(map_location)
    if isinstance(map_location, str):
        cleaned = map_location.strip()
        if cleaned == "cuda":
            return "cuda:0"
        return cleaned or "cpu"
    return "cpu"


def _prepare_safetensors_state_dict(
    state_dict: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Deduplicate exact shared-tensor aliases and clone overlapping storage views for safetensors."""
    tensors: Dict[str, Any] = {}
    shared_aliases: Dict[str, str] = {}
    exact_seen: Dict[Tuple[int, int, Tuple[int, ...], Tuple[int, ...], str], str] = {}
    storage_seen: set[int] = set()

    for key, val in state_dict.items():
        if torch is None or not isinstance(val, torch.Tensor):
            continue
        t = val.detach()
        storage_ptr = int(t.untyped_storage().data_ptr())
        sig = (storage_ptr, int(t.storage_offset()), tuple(t.shape), tuple(t.stride()), str(t.dtype))
        if sig in exact_seen:
            shared_aliases[key] = exact_seen[sig]
            continue
        exact_seen[sig] = key
        if storage_ptr in storage_seen:
            t = t.clone().contiguous()
        elif not t.is_contiguous():
            t = t.contiguous()
        storage_seen.add(int(t.untyped_storage().data_ptr()))
        tensors[key] = t

    return tensors, shared_aliases


def _restore_shared_aliases(tensors: Dict[str, Any], shared_aliases: Dict[str, str]) -> Dict[str, Any]:
    for alias_key, canonical_key in shared_aliases.items():
        if canonical_key in tensors:
            tensors[alias_key] = tensors[canonical_key]
    return tensors


def _split_json_hparams(hparams: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    json_hparams: Dict[str, Any] = {}
    extra_hparams: Dict[str, Any] = {}
    for k, v in hparams.items():
        try:
            json.dumps(v)
            json_hparams[k] = v
        except (TypeError, ValueError):
            try:
                pickle.dumps(v)
                extra_hparams[k] = v
            except Exception:
                pass
    return json_hparams, extra_hparams


def _sidecar_state_path(filepath: Union[str, Path]) -> Path:
    path = Path(filepath)
    return path.with_suffix(".state.pt")


def save_safetensors_checkpoint(
    filepath: Union[str, Path],
    state_dict: Dict[str, Any],
    *,
    epoch: int = 0,
    global_step: int = 0,
    hyper_parameters: Optional[Dict[str, Any]] = None,
    optimizer_states: Optional[List[Any]] = None,
    grad_scaler_state: Optional[Any] = None,
) -> Path:
    """Save weights + metadata to ``.safetensors`` and optional training resume state to ``.state.pt``."""
    try:
        from safetensors.torch import save_file
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to save .safetensors checkpoints. "
            "Install with `pip install 'nuplan-devkitX[torch]'`."
        ) from exc

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    tensors, shared_aliases = _prepare_safetensors_state_dict(state_dict)
    json_hparams, extra_hparams = _split_json_hparams(hyper_parameters or {})

    metadata: Dict[str, str] = {
        "format": "pt",
        "epoch": str(int(epoch)),
        "global_step": str(int(global_step)),
    }
    if json_hparams:
        metadata["hyper_parameters"] = json.dumps(json_hparams)
    if shared_aliases:
        metadata["shared_aliases"] = json.dumps(shared_aliases)

    save_file(tensors, str(path), metadata=metadata)

    has_sidecar = bool(optimizer_states) or grad_scaler_state is not None or bool(extra_hparams)
    sidecar_path = _sidecar_state_path(path)
    if has_sidecar and torch is not None:
        sidecar_payload: Dict[str, Any] = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "optimizer_states": optimizer_states or [],
        }
        if grad_scaler_state is not None:
            sidecar_payload["grad_scaler_state"] = grad_scaler_state
        if extra_hparams:
            sidecar_payload["extra_hyper_parameters"] = extra_hparams
        torch.save(sidecar_payload, str(sidecar_path))
    elif sidecar_path.exists():
        with contextlib.suppress(OSError):
            sidecar_path.unlink()

    return path


def _read_safetensors_metadata_stdlib(filepath: Path) -> Dict[str, str]:
    """Read ONLY the UTF-8 JSON header ``__metadata__`` from a ``.safetensors`` file without loading tensors."""
    with filepath.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {filepath}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {filepath}")
    header = json.loads(header_bytes.decode("utf-8"))
    meta = header.get("__metadata__")
    return dict(meta) if isinstance(meta, dict) else {}


def _read_safetensors_metadata(filepath: Path) -> Dict[str, str]:
    try:
        from safetensors import safe_open

        with safe_open(str(filepath), framework="pt") as handle:
            meta = handle.metadata()
            return dict(meta) if meta else {}
    except ImportError:
        return _read_safetensors_metadata_stdlib(filepath)


def load_safetensors_checkpoint(
    filepath: Union[str, Path],
    map_location: Any = "cpu",
    *,
    include_sidecar: bool = False,
) -> Dict[str, Any]:
    """Load weights and header metadata from a ``.safetensors`` checkpoint."""
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ImportError(
            "safetensors is required to load .safetensors checkpoints. "
            "Install with `pip install 'nuplan-devkitX[torch]'`."
        ) from exc

    path = Path(filepath)
    device = _normalize_safetensors_device(map_location)
    metadata = _read_safetensors_metadata(path)
    state_dict = load_file(str(path), device=device)

    raw_aliases = metadata.get("shared_aliases")
    if raw_aliases:
        state_dict = _restore_shared_aliases(state_dict, json.loads(raw_aliases))

    hparams: Dict[str, Any] = {}
    raw_hparams = metadata.get("hyper_parameters")
    if raw_hparams:
        parsed = json.loads(raw_hparams)
        if isinstance(parsed, dict):
            hparams.update(parsed)

    payload: Dict[str, Any] = {
        "epoch": int(metadata.get("epoch", 0)),
        "global_step": int(metadata.get("global_step", 0)),
        "state_dict": state_dict,
        "hyper_parameters": hparams,
        "metadata": metadata,
    }

    if include_sidecar and torch is not None:
        sidecar_path = _sidecar_state_path(path)
        if sidecar_path.exists():
            sidecar = torch.load(str(sidecar_path), map_location=map_location, weights_only=False)
            if isinstance(sidecar, dict):
                if "optimizer_states" in sidecar:
                    payload["optimizer_states"] = sidecar["optimizer_states"]
                if "grad_scaler_state" in sidecar:
                    payload["grad_scaler_state"] = sidecar["grad_scaler_state"]
                extra_hp = sidecar.get("extra_hyper_parameters")
                if isinstance(extra_hp, dict):
                    payload["hyper_parameters"].update(extra_hp)

    return payload


def peek_checkpoint_epoch(filepath: Union[str, Path]) -> int:
    """Read checkpoint epoch fast via ``safe_open`` header peek for ``.safetensors``, falling back to ``torch.load``."""
    path = Path(filepath)
    if _is_safetensors_path(path):
        metadata = _read_safetensors_metadata(path)
        if "epoch" not in metadata:
            raise KeyError(f"Safetensors checkpoint {path} metadata missing 'epoch' key")
        return int(metadata["epoch"])
    if torch is None:
        raise ImportError("PyTorch is required to read legacy .ckpt checkpoints.")
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    return int(ckpt["epoch"])


class _AttributeDict(dict):
    """Dictionary with attribute access matching ``hparams`` expectations."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


class LightningModule(_ModuleBase):
    """Lightweight pure-PyTorch equivalent of ``pytorch_lightning.LightningModule``."""

    def __init__(self) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for LightningModule. Install with `pip install 'nuplan-devkitX[torch]'`.")
        super().__init__()
        self._hparams: _AttributeDict = _AttributeDict()
        self.trainer: Optional[Trainer] = None
        self._logged_step_metrics: Dict[str, float] = {}

    @property
    def hparams(self) -> _AttributeDict:
        return self._hparams

    @property
    def current_epoch(self) -> int:
        return self.trainer.current_epoch if self.trainer is not None else 0

    @property
    def global_step(self) -> int:
        return self.trainer.global_step if self.trainer is not None else 0

    @property
    def device(self) -> torch.device:
        for p in self.parameters():
            return p.device
        for b in self.buffers():
            return b.device
        return torch.device("cpu")

    def save_hyperparameters(self, *args: Any, ignore: Optional[Sequence[str]] = None, **kwargs: Any) -> None:
        """Capture caller ``__init__`` parameter arguments into ``self.hparams``."""
        ignored = set(ignore or ())
        ignored.add("self")
        ignored.add("__class__")
        allowed: Optional[set[str]] = None
        try:
            sig = inspect.signature(type(self).__init__)
            allowed = {name for name in sig.parameters if name != "self"}
        except (TypeError, ValueError):
            allowed = None
        if args:
            explicit = {a for a in args if isinstance(a, str)}
            if explicit:
                allowed = explicit if allowed is None else (allowed & explicit)
        frame = inspect.currentframe()
        try:
            caller = frame.f_back if frame is not None else None
            if caller is not None:
                for k, v in caller.f_locals.items():
                    if k in ignored or k.startswith("_"):
                        continue
                    if allowed is not None and k not in allowed:
                        continue
                    self._hparams[k] = v
        finally:
            del frame

    def log(
        self,
        name: str,
        value: Any,
        *args: Any,
        on_step: Optional[bool] = None,
        on_epoch: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        val = float(value.detach().item()) if isinstance(value, torch.Tensor) else float(value)
        self._logged_step_metrics[name] = val
        if self.trainer is not None:
            self.trainer.record_metric(name, val, on_step=on_step, on_epoch=on_epoch)

    def log_dict(
        self,
        dictionary: Dict[str, Any],
        *args: Any,
        on_step: Optional[bool] = None,
        on_epoch: Optional[bool] = None,
        **kwargs: Any,
    ) -> None:
        for k, v in dictionary.items():
            self.log(k, v, on_step=on_step, on_epoch=on_epoch)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        raise NotImplementedError

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        raise NotImplementedError

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        raise NotImplementedError

    def configure_optimizers(self) -> Any:
        raise NotImplementedError

    def optimizers(self) -> Any:
        if self.trainer is None or not self.trainer.optimizers:
            return None
        return self.trainer.optimizers[0] if len(self.trainer.optimizers) == 1 else self.trainer.optimizers

    def lr_schedulers(self) -> Any:
        if self.trainer is None or not self.trainer.lr_schedulers:
            return None
        scheds = [sc["scheduler"] for sc in self.trainer.lr_schedulers]
        return scheds[0] if len(scheds) == 1 else scheds

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        map_location: Any = None,
        strict: bool = True,
        weights_only: bool = False,
        **kwargs: Any,
    ) -> LightningModule:
        """Load a module from ``.safetensors``, legacy PL ``.ckpt``, or pure-PyTorch checkpoint."""
        if _is_safetensors_path(checkpoint_path):
            ckpt = load_safetensors_checkpoint(
                checkpoint_path,
                map_location=map_location if map_location is not None else "cpu",
                include_sidecar=False,
            )
            state_dict = ckpt["state_dict"]
            saved_hparams = dict(ckpt.get("hyper_parameters", {}))
        else:
            ckpt = torch.load(str(checkpoint_path), map_location=map_location, weights_only=weights_only)
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
                saved_hparams = dict(ckpt.get("hyper_parameters", {}))
            elif isinstance(ckpt, dict):
                state_dict = ckpt
                saved_hparams = {}
            else:
                raise ValueError(f"Unsupported checkpoint payload type: {type(ckpt)}")

        merged = {**saved_hparams, **kwargs}
        sig = inspect.signature(cls.__init__)
        init_kwargs: Dict[str, Any] = {}
        for name, param in sig.parameters.items():
            if name == "self":
                continue
            if name in merged:
                init_kwargs[name] = merged[name]
            elif param.default is inspect.Parameter.empty:
                # Provide safe defaults when instantiating wrappers for inference from checkpoint
                if name in ("objectives", "metrics"):
                    init_kwargs[name] = []
                elif name == "batch_size":
                    init_kwargs[name] = 1
        module = cls(**init_kwargs)
        module.load_state_dict(state_dict, strict=strict)
        return module


class LightningDataModule:
    """Lightweight pure-PyTorch equivalent of ``pytorch_lightning.LightningDataModule``."""

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        pass

    def teardown(self, stage: Optional[str] = None) -> None:
        pass

    def train_dataloader(self) -> Any:
        raise NotImplementedError

    def val_dataloader(self) -> Any:
        raise NotImplementedError

    def test_dataloader(self) -> Any:
        raise NotImplementedError

    def transfer_batch_to_device(self, batch: Any, device: torch.device, *args: Any) -> Any:
        return _move_to_device(batch, device)


class Callback:
    """Base training callback with default no-op lifecycle hooks."""

    def on_init_start(self, trainer: Trainer) -> None:
        pass

    def on_init_end(self, trainer: Trainer) -> None:
        pass

    def on_before_accelerator_backend_setup(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule, unused: Any = None) -> None:
        pass

    def on_batch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_validation_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule, unused: Any = None) -> None:
        pass

    def on_test_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_test_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_test_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        pass

    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule, unused: Any = None) -> None:
        pass


class ModelCheckpoint(Callback):
    """Pure-PyTorch checkpoint callback saving best/last/per-epoch checkpoints."""

    def __init__(
        self,
        dirpath: Optional[Union[str, Path]] = None,
        filename: Optional[str] = None,
        monitor: Optional[str] = None,
        save_last: Optional[bool] = False,
        save_top_k: int = 1,
        mode: str = "min",
        save_safetensors: bool = False,
        file_extension: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        self.dirpath: str = str(dirpath) if dirpath is not None else "checkpoints"
        self.filename = filename
        self.monitor = monitor
        self.save_last = bool(save_last)
        self.save_top_k = int(save_top_k)
        self.mode = mode
        if file_extension is not None:
            self.file_extension = file_extension if file_extension.startswith(".") else f".{file_extension}"
        else:
            self.file_extension = ".safetensors" if save_safetensors else ".ckpt"
        self.best_model_score: Optional[float] = None
        self.best_model_path: str = ""
        self._saved_k: List[Tuple[float, Path]] = []

    def _is_better(self, score: float, best: float) -> bool:
        return score > best if self.mode == "max" else score < best

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule, unused: Any = None) -> None:
        if self.save_top_k == 0 and not self.save_last:
            return
        is_main = trainer.accelerator.is_main_process if trainer.accelerator is not None else True
        ckpt_dir = Path(self.dirpath)
        if is_main:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
        ext = self.file_extension
        if self.save_last:
            trainer.save_checkpoint(str(ckpt_dir / f"last{ext}"))
        if self.monitor and self.monitor in trainer.callback_metrics and self.save_top_k != 0:
            score = float(trainer.callback_metrics[self.monitor])
            path = ckpt_dir / f"epoch={trainer.current_epoch}-step={trainer.global_step}{ext}"
            if self.best_model_score is None or self._is_better(score, self.best_model_score):
                self.best_model_score = score
                self.best_model_path = str(path)
            if self.save_top_k < 0 or len(self._saved_k) < self.save_top_k:
                trainer.save_checkpoint(str(path))
                self._saved_k.append((score, path))
            else:
                # Replace worst if improved
                worst_idx = max(
                    range(len(self._saved_k)),
                    key=lambda idx: -self._saved_k[idx][0] if self.mode == "max" else self._saved_k[idx][0],
                )
                if self._is_better(score, self._saved_k[worst_idx][0]):
                    old_path = self._saved_k[worst_idx][1]
                    if is_main:
                        if old_path.exists():
                            old_path.unlink()
                        old_sidecar = _sidecar_state_path(old_path)
                        if _is_safetensors_path(old_path) and old_sidecar.exists():
                            old_sidecar.unlink()
                    trainer.save_checkpoint(str(path))
                    self._saved_k[worst_idx] = (score, path)


class LearningRateMonitor(Callback):
    """Logs optimizer learning rates per step or epoch."""

    def __init__(self, logging_interval: Optional[str] = None, log_momentum: bool = False) -> None:
        self.logging_interval = logging_interval or "step"
        self.log_momentum = log_momentum

    def _log_lrs(self, trainer: Trainer, pl_module: LightningModule) -> None:
        for opt_idx, opt in enumerate(trainer.optimizers):
            raw_opt = getattr(opt, "optimizer", opt)
            for pg_idx, pg in enumerate(opt.param_groups):
                key = (
                    f"lr-{type(raw_opt).__name__}/pg{pg_idx}"
                    if len(opt.param_groups) > 1
                    else f"lr-{type(raw_opt).__name__}"
                )
                if len(trainer.optimizers) > 1:
                    key = f"{key}_{opt_idx}"
                pl_module.log(key, float(pg["lr"]))
                if self.log_momentum:
                    if "momentum" in pg:
                        pl_module.log(f"{key}-momentum", float(pg["momentum"]))
                    elif "betas" in pg and len(pg["betas"]) > 0:
                        pl_module.log(f"{key}-momentum", float(pg["betas"][0]))

    def on_batch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.logging_interval == "step":
            self._log_lrs(trainer, pl_module)

    def on_train_epoch_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.logging_interval == "epoch":
            self._log_lrs(trainer, pl_module)


class GPUStatsMonitor(Callback):
    """Lightweight CUDA memory logging callback (no-op on CPU)."""

    def __init__(self, intra_step_time: bool = False, inter_step_time: bool = False, **kwargs: Any) -> None:
        self.intra_step_time = intra_step_time
        self.inter_step_time = inter_step_time

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule, unused: Any = None) -> None:
        if torch is not None and torch.cuda.is_available():
            mem_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
            pl_module.log("gpu/memory_allocated_mb", mem_mb)


def _import_accelerate() -> Tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Lazily import Hugging Face Accelerate v1.16+ classes (zero import unless opted in)."""
    try:
        from accelerate import Accelerator
        from accelerate.state import AcceleratorState
        from accelerate.utils import (
            DataLoaderConfiguration,
            DistributedDataParallelKwargs,
            GradientAccumulationPlugin,
            ProjectConfiguration,
            TorchDynamoPlugin,
        )
    except ImportError as exc:
        raise ImportError(
            "accelerate>=1.16 is required when use_accelerate=True or AcceleratePlugin is enabled. "
            "Install with `pip install 'nuplan-devkitX[accelerate]'` or `uv sync --extra accelerate`."
        ) from exc
    return (
        Accelerator,
        AcceleratorState,
        DataLoaderConfiguration,
        DistributedDataParallelKwargs,
        GradientAccumulationPlugin,
        ProjectConfiguration,
        TorchDynamoPlugin,
    )


def _resolve_accelerate_mixed_precision(
    precision: Union[int, str],
    explicit_mixed_precision: Optional[str],
    use_cuda: bool,
) -> str:
    if not use_cuda:
        return "no"
    if explicit_mixed_precision is not None:
        mp = str(explicit_mixed_precision).strip().lower()
        if mp in ("", "no", "none", "fp32", "32"):
            return "no"
        if mp in ("bf16", "bf16-mixed"):
            return "bf16"
        if mp in ("fp16", "16", "16-mixed"):
            return "fp16"
        raise ValueError(f"Unsupported mixed_precision={explicit_mixed_precision!r}; expected 'no', 'bf16', or 'fp16'.")
    if precision in ("bf16", "bf16-mixed"):
        return "bf16"
    if precision in (16, "16", "16-mixed"):
        return "fp16"
    return "no"


def _is_accelerate_state_dir(filepath: Union[str, Path]) -> bool:
    path = Path(filepath)
    if not path.is_dir():
        return False
    return (
        (path / "trainer_meta.json").is_file()
        or (path / "random_states_0.pkl").is_file()
        or (path / "optimizer.bin").is_file()
        or any(path.glob("random_states_*.pkl"))
    )


class _AccelerateModuleAdapter(_ModuleBase):
    """Routes LightningModule stage hooks through DDP's ``forward()`` so multi-rank gradient sync fires."""

    def __init__(self, pl_module: LightningModule) -> None:
        super().__init__()
        self.module = pl_module

    def forward(self, *args: Any, _nuplan_stage: str = "forward", **kwargs: Any) -> Any:
        if _nuplan_stage == "train":
            return self.module.training_step(*args, **kwargs)
        if _nuplan_stage == "val":
            return self.module.validation_step(*args, **kwargs)
        if _nuplan_stage == "test":
            return self.module.test_step(*args, **kwargs)
        return self.module(*args, **kwargs)


@dataclass
class DDPPlugin:
    """DDP / Accelerate distributed plugin configuration.

    Setting ``use_accelerate=True`` (or using :class:`AcceleratePlugin`) activates the opt-in
    Hugging Face ``accelerate.Accelerator`` backend inside :class:`Trainer`.
    """

    find_unused_parameters: bool = False
    num_nodes: int = 1
    use_accelerate: bool = False
    mixed_precision: Optional[str] = None
    gradient_accumulation_steps: Optional[int] = None
    split_batches: bool = False
    sync_with_dataloader: bool = False
    device_placement: bool = False
    step_scheduler_with_optimizer: bool = False
    dynamo_backend: Optional[str] = None


@dataclass
class AcceleratePlugin(DDPPlugin):
    """Plugin opting into the ``accelerate.Accelerator`` backend by default."""

    use_accelerate: bool = True


class _FallbackExperimentWriter:
    """In-memory stub implementing the ``SummaryWriter`` / experiment methods used by nuPlan."""

    def __init__(self) -> None:
        self.scalars: List[Tuple[str, float, int]] = []
        self.images: List[Tuple[str, Any, int]] = []

    def add_scalar(self, tag: str, scalar_value: float, global_step: int = 0) -> None:
        self.scalars.append((tag, float(scalar_value), int(global_step)))

    def add_image(self, tag: str, img_tensor: Any, global_step: int = 0, **kwargs: Any) -> None:
        self.images.append((tag, img_tensor, int(global_step)))

    def add_images(self, tag: str, img_tensor: Any, global_step: int = 0, **kwargs: Any) -> None:
        self.images.append((tag, img_tensor, int(global_step)))

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


class _TrackioExperimentAdapter(_FallbackExperimentWriter):
    """Experiment writer adapter exposing ``SummaryWriter``-compatible methods backed by ``TrackioLogger``."""

    def __init__(self, owner: TrackioLogger) -> None:
        super().__init__()
        self._owner = owner

    def add_scalar(self, tag: str, scalar_value: float, global_step: int = 0) -> None:
        super().add_scalar(tag, scalar_value, global_step=global_step)
        self._owner.log_metrics({tag: float(scalar_value)}, step=int(global_step))

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        self._owner.log_metrics(metrics, step=step)

    def close(self) -> None:
        self._owner.finish()


class TrackioLogger:
    """Rank-0 local-only batched Trackio logger with graceful fallback when ``trackio`` is absent."""

    def __init__(
        self,
        save_dir: Union[str, Path],
        name: str = "default",
        version: Union[int, str, None] = "",
        log_graph: bool = False,
        prefix: str = "",
        project: Optional[str] = None,
        run_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        trackio_dir: Optional[Union[str, Path]] = None,
        rank: Optional[int] = None,
        *,
        space_id: Optional[str] = None,
        bucket_id: Optional[str] = None,
        server_url: Optional[str] = None,
        dataset_id: Optional[str] = None,
        webhook_url: Optional[str] = None,
        auto_log_gpu: bool = False,
        auto_log_cpu: bool = False,
        embed: bool = False,
        **kwargs: Any,
    ) -> None:
        del log_graph
        remote_values: Dict[str, Any] = {
            "space_id": space_id,
            "bucket_id": bucket_id,
            "server_url": server_url,
            "dataset_id": dataset_id,
            "webhook_url": webhook_url,
        }
        for key in _BLOCKED_TRACKIO_REMOTE_KWARGS:
            if key in kwargs and kwargs[key] is not None:
                remote_values[key] = kwargs[key]
        disallowed = [k for k, v in remote_values.items() if v is not None and str(v).strip() != ""]
        if disallowed:
            joined = ", ".join(disallowed)
            raise ValueError(
                f"Remote Trackio uploads ({joined}) are forbidden in nuplan-devkitX; "
                "use local TRACKIO_DIR storage only."
            )
        if auto_log_gpu or auto_log_cpu or embed:
            logger.warning(
                "TrackioLogger enforces auto_log_gpu=False, auto_log_cpu=False, embed=False; ignoring override."
            )

        self.save_dir = str(save_dir)
        self.name = name
        self.version = version if version is not None else ""
        self.prefix = prefix
        self.log_dir = str(Path(self.save_dir) / self.name / str(self.version))
        self.project = _sanitize_trackio_name(project or name or "nuplan", "nuplan")
        default_run = f"{name}_{self.version}" if self.version != "" else (name or "run")
        self.run_name = _sanitize_trackio_name(run_name or default_run, "run")
        self._config = config
        self._explicit_trackio_dir = Path(trackio_dir).resolve() if trackio_dir is not None else None
        env_trackio_dir = os.environ.get("TRACKIO_DIR")
        use_env_dir = (
            self._explicit_trackio_dir is None
            and bool(env_trackio_dir)
            and env_trackio_dir != _ACTIVE_MANAGED_TRACKIO_DIR
        )
        if self._explicit_trackio_dir is not None:
            self.trackio_dir: Path = self._explicit_trackio_dir
            self._should_manage_trackio_dir: bool = True
        elif use_env_dir and env_trackio_dir is not None:
            self.trackio_dir = Path(env_trackio_dir).resolve()
            self._should_manage_trackio_dir = False
        else:
            self.trackio_dir = (Path(self.log_dir) / "trackio").resolve()
            self._should_manage_trackio_dir = True
        self.enabled: bool = _is_rank_zero(rank)
        self.metrics_history: Dict[str, List[Tuple[int, float]]] = {}
        self._experiment: Any = None
        self._trackio: Any = None
        self._trackio_initialized: bool = False
        self._trackio_failed: bool = False
        self._prev_env: Optional[Dict[str, Optional[str]]] = None
        self._prev_mod_trackio_dir: Optional[Path] = None
        self._managed_trackio_dir: bool = False
        self._atexit_cb: Optional[Callable[[], None]] = None

    def _ensure_trackio(self) -> Any:
        global _ACTIVE_MANAGED_TRACKIO_DIR
        if not self.enabled or self._trackio_failed:
            return None
        if self._trackio_initialized:
            return self._trackio

        resolved_dir = self.trackio_dir
        self._managed_trackio_dir = self._should_manage_trackio_dir

        self._prev_env = {
            k: os.environ.get(k)
            for k in (
                "TRACKIO_DIR",
                "TRACKIO_LOGBOOK_AUTONOTE",
                "TRACKIO_HANDLE_SIGTERM",
            )
        }
        prev_utils = sys.modules.get("trackio.utils")
        self._prev_mod_trackio_dir = getattr(prev_utils, "TRACKIO_DIR", None) if prev_utils is not None else None

        if _is_distributed_runtime():
            os.environ.setdefault("TRACKIO_HANDLE_SIGTERM", "0")

        try:
            sync_trackio_dir(resolved_dir)
            if self._managed_trackio_dir:
                _ACTIVE_MANAGED_TRACKIO_DIR = str(resolved_dir)
            import trackio

            sync_trackio_dir(resolved_dir)
            trackio.init(
                project=self.project,
                name=self.run_name,
                config=_sanitize_trackio_config(self._config),
                resume="allow",
                space_id=None,
                bucket_id=None,
                server_url=None,
                dataset_id=None,
                webhook_url=None,
                embed=False,
                auto_log_gpu=False,
                auto_log_cpu=False,
            )
            self._trackio = trackio
            self._trackio_initialized = True
            self_ref = weakref.ref(self)

            def _cleanup_on_exit() -> None:
                inst = self_ref()
                if inst is not None:
                    inst.finish()

            atexit.register(_cleanup_on_exit)
            self._atexit_cb = _cleanup_on_exit
            return self._trackio
        except Exception as exc:
            logger.debug("Trackio unavailable or failed to initialize (degrading to in-memory history): %s", exc)
            self._trackio = None
            self._trackio_failed = True
            self._restore_trackio_env()
            return None

    def _restore_trackio_env(self) -> None:
        global _ACTIVE_MANAGED_TRACKIO_DIR
        if not self._managed_trackio_dir or self._prev_env is None:
            return
        if _ACTIVE_MANAGED_TRACKIO_DIR == str(self.trackio_dir):
            _ACTIVE_MANAGED_TRACKIO_DIR = None
        prev_dir = self._prev_env.get("TRACKIO_DIR")
        for key, old_val in self._prev_env.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val
        if prev_dir is not None:
            _set_trackio_module_dirs(Path(prev_dir).resolve())
        elif self._prev_mod_trackio_dir is not None:
            _set_trackio_module_dirs(Path(self._prev_mod_trackio_dir))
        self._managed_trackio_dir = False
        self._prev_env = None

    @property
    def experiment(self) -> Any:
        if self._experiment is None:
            self._experiment = _TrackioExperimentAdapter(self)
        return self._experiment

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """Log a batched scalar dict in a single Trackio call (rank 0 only)."""
        if not self.enabled or not metrics:
            return
        step_val = int(step) if step is not None else 0
        payload: Dict[str, Union[int, float]] = {}
        for key, val in metrics.items():
            scalar = _sanitize_scalar(val)
            if scalar is None:
                continue
            tag = f"{self.prefix}{key}" if self.prefix else str(key)
            payload[tag] = scalar
            self.metrics_history.setdefault(tag, []).append((step_val, float(scalar)))

        if not payload:
            return
        trackio_mod = self._ensure_trackio()
        if trackio_mod is not None:
            try:
                trackio_mod.log(payload, step=step_val if step is not None else None)
            except Exception as exc:
                logger.warning("Trackio log failed (continuing): %s", exc)

    def finish(self) -> None:
        cb = self._atexit_cb
        self._atexit_cb = None
        if cb is not None:
            with contextlib.suppress(Exception):
                atexit.unregister(cb)
        if self._trackio is not None:
            try:
                self._trackio.finish()
            except Exception as exc:
                logger.warning("Trackio finish failed (continuing): %s", exc)
            self._trackio = None
            self._trackio_initialized = False
        self._restore_trackio_env()

    def finalize(self, status: str = "success") -> None:
        del status
        self.finish()

    def close(self) -> None:
        self.finish()


class TensorBoardLogger(TrackioLogger):
    """Backward-compatible logger alias backed by local-only batched ``TrackioLogger``."""

    pass


class _LoggerCollection:
    """Wrapper matching PL's ``LoggerCollection`` when ``Trainer(logger=[...])`` is given a list."""

    def __init__(self, loggers: List[Any]) -> None:
        self._loggers = loggers

    @property
    def experiment(self) -> List[Any]:
        return [lg.experiment for lg in self._loggers]

    @property
    def log_dir(self) -> str:
        return self._loggers[0].log_dir if self._loggers else "."

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        for lg in self._loggers:
            if hasattr(lg, "log_metrics"):
                lg.log_metrics(metrics, step=step)

    def finish(self) -> None:
        for lg in self._loggers:
            if hasattr(lg, "finish"):
                lg.finish()

    def finalize(self, status: str = "success") -> None:
        for lg in self._loggers:
            if hasattr(lg, "finalize"):
                lg.finalize(status)
            elif hasattr(lg, "finish"):
                lg.finish()

    def __iter__(self) -> Any:
        return iter(self._loggers)

    def __len__(self) -> int:
        return len(self._loggers)

    def __getitem__(self, idx: int) -> Any:
        return self._loggers[idx]


class _CheckpointConnector:
    """Compatibility helper supporting ``EvaluationResumeCallback`` checkpoint restore."""

    def __init__(self, trainer: Trainer) -> None:
        self._trainer = trainer

    def restore_weights(self) -> None:
        path = self._trainer._resume_from_checkpoint
        if path and self._trainer._model is not None:
            self._trainer._load_checkpoint(path, self._trainer._model)


def _move_to_device(obj: Any, device: torch.device, non_blocking: Optional[bool] = None) -> Any:
    use_non_blocking = (torch.device(device).type == "cuda") if non_blocking is None else bool(non_blocking)
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=use_non_blocking)
    if hasattr(obj, "to_device") and callable(obj.to_device):
        return obj.to_device(device)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device, non_blocking=use_non_blocking) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, device, non_blocking=use_non_blocking) for v in obj)
    if isinstance(obj, list):
        return [_move_to_device(v, device, non_blocking=use_non_blocking) for v in obj]
    return obj


def _resolve_batch_limit(limit: Union[int, float, None], total: Optional[int]) -> Optional[int]:
    if limit is None:
        return None
    if isinstance(limit, float):
        if limit >= 1.0 or total is None:
            return None
        return max(1, int(total * limit))
    return int(limit)


class Trainer:
    """Pure-PyTorch training/validation/test engine compatible with nuPlan's training API."""

    def __init__(
        self,
        max_epochs: int = 1,
        callbacks: Optional[Sequence[Callback]] = None,
        logger: Optional[Union[TensorBoardLogger, Sequence[TensorBoardLogger], bool]] = None,
        plugins: Optional[Union[Any, Sequence[Any]]] = None,
        gpus: Optional[Union[int, Sequence[int]]] = None,
        accelerator: Optional[str] = None,
        devices: Optional[Union[int, Sequence[int], str]] = None,
        gradient_clip_val: Optional[float] = None,
        gradient_clip_algorithm: str = "norm",
        accumulate_grad_batches: int = 1,
        limit_train_batches: Union[int, float, None] = None,
        limit_val_batches: Union[int, float, None] = None,
        limit_test_batches: Union[int, float, None] = None,
        check_val_every_n_epoch: int = 1,
        overfit_batches: Union[int, float] = 0.0,
        resume_from_checkpoint: Optional[str] = None,
        precision: Union[int, str] = 32,
        fast_dev_run: Union[bool, int] = False,
        default_root_dir: Optional[str] = None,
        use_accelerate: bool = False,
        mixed_precision: Optional[str] = None,
        gradient_accumulation_steps: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        self.max_epochs = int(max_epochs)
        self.callbacks: List[Callback] = list(callbacks) if callbacks else []
        if logger is None or logger is False:
            self.loggers: List[Any] = []
            self.logger: Optional[Any] = None
        elif isinstance(logger, Sequence) and not isinstance(logger, (str, bytes)):
            self.loggers = list(logger)
            self.logger = _LoggerCollection(self.loggers) if self.loggers else None
        elif logger is True:
            self.loggers = [TrackioLogger(save_dir=default_root_dir or ".")]
            self.logger = self.loggers[0]
        else:
            self.loggers = [logger]
            self.logger = logger
        if plugins is None:
            self.plugins: List[Any] = []
        elif isinstance(plugins, Sequence) and not isinstance(plugins, (str, bytes)):
            self.plugins = list(plugins)
        else:
            self.plugins = [plugins]

        ddp_plugin = next((p for p in self.plugins if isinstance(p, DDPPlugin)), None)
        self._ddp_plugin: Optional[DDPPlugin] = ddp_plugin
        self.use_accelerate: bool = bool(use_accelerate or (ddp_plugin is not None and ddp_plugin.use_accelerate))
        if self.use_accelerate:
            _import_accelerate()

        self.gradient_clip_val = float(gradient_clip_val) if gradient_clip_val else 0.0
        self.gradient_clip_algorithm = gradient_clip_algorithm
        eff_ga = (
            gradient_accumulation_steps
            if gradient_accumulation_steps is not None
            else (
                ddp_plugin.gradient_accumulation_steps
                if (ddp_plugin is not None and ddp_plugin.gradient_accumulation_steps is not None)
                else accumulate_grad_batches
            )
        )
        self.accumulate_grad_batches = max(1, int(eff_ga))
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches
        self.limit_test_batches = limit_test_batches
        self.check_val_every_n_epoch = max(1, int(check_val_every_n_epoch))
        self.overfit_batches = overfit_batches
        self._resume_from_checkpoint = resume_from_checkpoint
        self.precision = precision
        self._explicit_mixed_precision: Optional[str] = (
            mixed_precision
            if mixed_precision is not None
            else (ddp_plugin.mixed_precision if ddp_plugin is not None else None)
        )
        self.fast_dev_run = fast_dev_run
        self.default_root_dir = default_root_dir or "."

        # Resolve device: prefer CUDA only when explicitly requested via gpus/accelerator and available
        if torch is None:
            raise ImportError("PyTorch is required for Trainer. Install with `pip install 'nuplan-devkitX[torch]'`.")
        use_cuda = False
        if torch.cuda.is_available():
            if isinstance(gpus, int) and gpus != 0:
                use_cuda = True
            elif isinstance(gpus, Sequence) and len(gpus) > 0:
                use_cuda = True
            elif accelerator in ("gpu", "cuda"):
                use_cuda = True
        self._use_cuda: bool = use_cuda
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self._use_grad_scaler: bool = (
            not self.use_accelerate
            and self.precision in (16, "16", "16-mixed")
            and self.device.type == "cuda"
        )
        self._grad_scaler: Any = (
            torch.amp.GradScaler(device=self.device.type, enabled=True) if self._use_grad_scaler else None
        )
        self.accelerator: Any = None
        self._prepared_model: Any = None
        self._accelerate_uses_adapter: bool = False

        self.current_epoch: int = 0
        self.global_step: int = 0
        self.num_training_batches: int = 0
        self.datamodule: Optional[LightningDataModule] = None
        self.optimizers: List[torch.optim.Optimizer] = []
        self.lr_schedulers: List[Dict[str, Any]] = []
        self.callback_metrics: Dict[str, float] = {}
        self.logged_metrics: Dict[str, float] = {}
        self._eval_stage: Optional[str] = None
        self._epoch_metric_sums: Dict[str, Tuple[float, int]] = {}
        self._train_epoch_metric_sums: Dict[str, Tuple[float, int]] = {}
        self._batching_step_metrics: bool = False
        self._pending_step_metrics: Dict[str, float] = {}
        self._model: Optional[LightningModule] = None
        self.checkpoint_connector = _CheckpointConnector(self)

        # Resolve primary checkpoint callback
        self.checkpoint_callback: Optional[ModelCheckpoint] = None
        for cb in self.callbacks:
            if isinstance(cb, ModelCheckpoint):
                self.checkpoint_callback = cb
                break
        if self.checkpoint_callback is None:
            ckpt_dir = Path(self.logger.log_dir) / "checkpoints" if self.logger is not None else Path(self.default_root_dir) / "checkpoints"
            self.checkpoint_callback = ModelCheckpoint(dirpath=str(ckpt_dir), save_top_k=0)

        self._fire("on_init_start")
        self._fire("on_init_end")

    def _fire(self, hook: str, *args: Any) -> None:
        for cb in self.callbacks:
            fn = getattr(cb, hook, None)
            if fn is not None:
                fn(self, *args)

    def _emit_metrics(self, metrics: Dict[str, float], step: int) -> None:
        if not metrics:
            return
        for lg in self.loggers:
            if hasattr(lg, "log_metrics"):
                lg.log_metrics(metrics, step=step)

    def _finalize_loggers(self, status: str = "success") -> None:
        for lg in self.loggers:
            if hasattr(lg, "finalize"):
                lg.finalize(status)
            elif hasattr(lg, "finish"):
                lg.finish()

    def _commit_metric(self, name: str, value: float) -> None:
        self.callback_metrics[name] = value
        self.logged_metrics[name] = value
        if self._batching_step_metrics:
            self._pending_step_metrics[name] = value
            return
        self._emit_metrics({name: value}, step=self.global_step)

    def _flush_step_metrics(self) -> None:
        if not self._pending_step_metrics:
            return
        batched = dict(self._pending_step_metrics)
        self._pending_step_metrics.clear()
        self._emit_metrics(batched, step=self.global_step)

    def record_metric(
        self,
        name: str,
        value: float,
        on_step: Optional[bool] = None,
        on_epoch: Optional[bool] = None,
    ) -> None:
        if self._eval_stage is not None:
            use_epoch = True if on_epoch is None else bool(on_epoch)
            use_step = False if on_step is None else bool(on_step)
            if use_epoch:
                prev_sum, prev_cnt = self._epoch_metric_sums.get(name, (0.0, 0))
                self._epoch_metric_sums[name] = (prev_sum + value, prev_cnt + 1)
            if use_step or not use_epoch:
                self._commit_metric(name, value)
        else:
            use_step = True if on_step is None else bool(on_step)
            use_epoch = False if on_epoch is None else bool(on_epoch)
            if use_epoch:
                prev_sum, prev_cnt = self._train_epoch_metric_sums.get(name, (0.0, 0))
                self._train_epoch_metric_sums[name] = (prev_sum + value, prev_cnt + 1)
            if use_step or not use_epoch:
                self._commit_metric(name, value)

    def _flush_metric_accumulator(self, acc: Dict[str, Tuple[float, int]]) -> None:
        batched: Dict[str, float] = {}
        for name, (total, cnt) in acc.items():
            if cnt > 0:
                val = total / float(cnt)
                self.callback_metrics[name] = val
                self.logged_metrics[name] = val
                batched[name] = val
        acc.clear()
        if batched:
            self._emit_metrics(batched, step=self.global_step)

    def _create_accelerator(self) -> Any:
        (
            Accelerator,
            AcceleratorState,
            DataLoaderConfiguration,
            DistributedDataParallelKwargs,
            GradientAccumulationPlugin,
            ProjectConfiguration,
            TorchDynamoPlugin,
        ) = _import_accelerate()

        dist = getattr(torch, "distributed", None)
        dist_init = bool(dist is not None and dist.is_available() and dist.is_initialized())
        try:
            env_world = int(os.environ.get("WORLD_SIZE", "1"))
        except ValueError:
            env_world = 1
        is_distributed = env_world > 1 or dist_init
        if is_distributed:
            os.environ.setdefault("TRACKIO_HANDLE_SIGTERM", "0")

        if not dist_init and AcceleratorState._shared_state:
            AcceleratorState._reset_state(True)

        prev_use_cpu = os.environ.get("ACCELERATE_USE_CPU")
        managed_cpu_env = False
        if not self._use_cuda:
            if is_distributed:
                # Accelerate v1.16 requires ACCELERATE_USE_CPU=true + cpu=False for MULTI_CPU gloo DDP
                os.environ["ACCELERATE_USE_CPU"] = "true"
                managed_cpu_env = True
                cpu_flag = False
            else:
                cpu_flag = True
        else:
            cpu_flag = False
            if prev_use_cpu is not None:
                os.environ.pop("ACCELERATE_USE_CPU", None)
                managed_cpu_env = True

        ddp_cfg = self._ddp_plugin
        find_unused = bool(ddp_cfg.find_unused_parameters) if ddp_cfg is not None else False
        split_batches = bool(ddp_cfg.split_batches) if ddp_cfg is not None else False
        sync_with_dl = bool(ddp_cfg.sync_with_dataloader) if ddp_cfg is not None else False
        device_placement = bool(ddp_cfg.device_placement) if ddp_cfg is not None else False
        step_sched = bool(ddp_cfg.step_scheduler_with_optimizer) if ddp_cfg is not None else False
        dynamo_backend = ddp_cfg.dynamo_backend if ddp_cfg is not None else None

        mixed_precision = _resolve_accelerate_mixed_precision(
            self.precision, self._explicit_mixed_precision, self._use_cuda
        )
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=find_unused)
        ga_plugin = GradientAccumulationPlugin(
            num_steps=self.accumulate_grad_batches,
            sync_with_dataloader=sync_with_dl,
        )
        dl_config = DataLoaderConfiguration(split_batches=split_batches)
        proj_cfg = ProjectConfiguration(project_dir=str(Path(self.default_root_dir).resolve()))
        dynamo_plugin = TorchDynamoPlugin(backend=dynamo_backend) if dynamo_backend else None

        try:
            accel = Accelerator(
                cpu=cpu_flag,
                device_placement=device_placement,
                mixed_precision=mixed_precision,
                gradient_accumulation_plugin=ga_plugin,
                dataloader_config=dl_config,
                step_scheduler_with_optimizer=step_sched,
                kwargs_handlers=[ddp_kwargs],
                project_config=proj_cfg,
                dynamo_plugin=dynamo_plugin,
            )
        except Exception:
            with contextlib.suppress(Exception):
                AcceleratorState._reset_state(True)
            raise
        finally:
            if managed_cpu_env:
                if prev_use_cpu is None:
                    os.environ.pop("ACCELERATE_USE_CPU", None)
                else:
                    os.environ["ACCELERATE_USE_CPU"] = prev_use_cpu

        self.accelerator = accel
        self.device = accel.device
        for lg in self.loggers:
            if isinstance(lg, TrackioLogger):
                lg.enabled = bool(accel.is_main_process)
        return accel

    def _finalize_accelerator(self) -> None:
        accel = self.accelerator
        self.accelerator = None
        self._prepared_model = None
        self._accelerate_uses_adapter = False
        if accel is None:
            return
        try:
            dist = getattr(torch, "distributed", None)
            if (
                getattr(accel, "num_processes", 1) > 1
                and dist is not None
                and dist.is_available()
                and dist.is_initialized()
            ):
                accel.wait_for_everyone()
        finally:
            try:
                accel.end_training()
            finally:
                with contextlib.suppress(Exception):
                    from accelerate.state import AcceleratorState

                    AcceleratorState._reset_state(True)

    def save_state(self, output_dir: Union[str, Path], safe_serialization: bool = True) -> Path:
        """Save full Accelerate state (model, optimizers, schedulers, RNG) via ``accelerator.save_state``."""
        if self.accelerator is None:
            raise RuntimeError(
                "Trainer.save_state() requires an active Accelerate backend (enable use_accelerate=True "
                "and call save_state inside a callback hook during fit/validate/test)."
            )
        target = Path(output_dir)
        if self.accelerator.is_main_process:
            target.mkdir(parents=True, exist_ok=True)
        if self.accelerator.num_processes > 1:
            self.accelerator.wait_for_everyone()
        self.accelerator.save_state(output_dir=str(target), safe_serialization=bool(safe_serialization))
        if self.accelerator.is_main_process:
            meta = {"epoch": int(self.current_epoch), "global_step": int(self.global_step)}
            (target / "trainer_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        if self.accelerator.num_processes > 1:
            self.accelerator.wait_for_everyone()
        return target

    def load_state(self, input_dir: Union[str, Path]) -> None:
        """Restore full Accelerate state (model, optimizers, schedulers, RNG) via ``accelerator.load_state``."""
        if self.accelerator is None:
            raise RuntimeError("Trainer.load_state() requires an active Accelerate backend (use_accelerate=True).")
        src = Path(input_dir)
        self.accelerator.load_state(str(src))
        meta_path = src / "trainer_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.current_epoch = int(meta.get("epoch", 0))
            self.global_step = int(meta.get("global_step", 0))

    def save_checkpoint(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
        if self.accelerator is not None:
            if path.suffix == "":
                self.save_state(path, safe_serialization=True)
                return
            if self.accelerator.num_processes > 1:
                self.accelerator.wait_for_everyone()
            if not self.accelerator.is_main_process:
                return
        path.parent.mkdir(parents=True, exist_ok=True)
        model = self._model
        safe_hparams: Dict[str, Any] = {}
        if model is not None:
            for k, v in model.hparams.items():
                try:
                    pickle.dumps(v)
                    safe_hparams[k] = v
                except Exception:
                    pass
        if _is_safetensors_path(path):
            save_safetensors_checkpoint(
                path,
                model.state_dict() if model is not None else {},
                epoch=self.current_epoch,
                global_step=self.global_step,
                hyper_parameters=safe_hparams,
                optimizer_states=[opt.state_dict() for opt in self.optimizers],
                grad_scaler_state=self._grad_scaler.state_dict() if self._grad_scaler is not None else None,
            )
            return
        payload: Dict[str, Any] = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "state_dict": model.state_dict() if model is not None else {},
            "hyper_parameters": safe_hparams,
            "optimizer_states": [opt.state_dict() for opt in self.optimizers],
        }
        if self._grad_scaler is not None:
            payload["grad_scaler_state"] = self._grad_scaler.state_dict()
        torch.save(payload, str(path))

    def _load_checkpoint(self, filepath: Union[str, Path], model: LightningModule) -> None:
        if self.accelerator is not None and _is_accelerate_state_dir(filepath):
            self.load_state(filepath)
            return
        if _is_safetensors_path(filepath):
            ckpt = load_safetensors_checkpoint(filepath, map_location=self.device, include_sidecar=True)
        else:
            ckpt = torch.load(str(filepath), map_location=self.device, weights_only=False)
        if isinstance(ckpt, dict) and "state_dict" in ckpt:
            model.load_state_dict(ckpt["state_dict"])
            self.current_epoch = int(ckpt.get("epoch", 0))
            self.global_step = int(ckpt.get("global_step", 0))
            opt_states = ckpt.get("optimizer_states", [])
            preserve_ctx_fn = getattr(torch.optim, "preserve_state_dtype_on_load", None)
            ctx = preserve_ctx_fn() if callable(preserve_ctx_fn) else nullcontext()
            with ctx:
                for opt, st in zip(self.optimizers, opt_states):
                    opt.load_state_dict(st)
            if self._grad_scaler is not None and "grad_scaler_state" in ckpt:
                self._grad_scaler.load_state_dict(ckpt["grad_scaler_state"])

    def _configure_optimizers(self, model: LightningModule) -> None:
        self.optimizers = []
        self.lr_schedulers = []
        opt_cfg = model.configure_optimizers()
        if isinstance(opt_cfg, torch.optim.Optimizer):
            self.optimizers = [opt_cfg]
        elif isinstance(opt_cfg, dict):
            self.optimizers = [opt_cfg["optimizer"]]
            sched_cfg = opt_cfg.get("lr_scheduler")
            if sched_cfg is not None:
                if isinstance(sched_cfg, dict):
                    self.lr_schedulers = [sched_cfg]
                else:
                    self.lr_schedulers = [{"scheduler": sched_cfg, "interval": "epoch", "frequency": 1}]
        elif isinstance(opt_cfg, (tuple, list)) and len(opt_cfg) == 2:
            self.optimizers = list(opt_cfg[0])
            for sc in opt_cfg[1]:
                if isinstance(sc, dict):
                    self.lr_schedulers.append(sc)
                else:
                    self.lr_schedulers.append({"scheduler": sc, "interval": "epoch", "frequency": 1})

    def _step_schedulers(self, interval: str, step_index: int = 1) -> None:
        for sc in self.lr_schedulers:
            if sc.get("interval", "epoch") != interval:
                continue
            freq = max(1, int(sc.get("frequency", 1)))
            if step_index % freq != 0:
                continue
            scheduler = sc["scheduler"]
            monitor = sc.get("monitor")
            if monitor:
                if monitor not in self.callback_metrics:
                    continue
                try:
                    scheduler.step(self.callback_metrics[monitor])
                    continue
                except TypeError:
                    pass
            scheduler.step()

    def _autocast_ctx(self) -> Any:
        if self.accelerator is not None:
            return self.accelerator.autocast()
        if self.precision in ("bf16", "bf16-mixed"):
            return torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        if self.precision in (16, "16", "16-mixed") and self.device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

    def _clip_gradients(self, model_for_clip: Any) -> None:
        if self.gradient_clip_val <= 0.0:
            return
        if self.accelerator is not None:
            if self.gradient_clip_algorithm == "value":
                self.accelerator.clip_grad_value_(model_for_clip.parameters(), self.gradient_clip_val)
            else:
                self.accelerator.clip_grad_norm_(model_for_clip.parameters(), self.gradient_clip_val)
            return
        if self.gradient_clip_algorithm == "value":
            nn.utils.clip_grad_value_(model_for_clip.parameters(), self.gradient_clip_val)
        else:
            nn.utils.clip_grad_norm_(model_for_clip.parameters(), self.gradient_clip_val)

    def _iter_limited(self, loader: Iterable[Any], limit: Optional[int]) -> Iterable[Tuple[int, Any]]:
        for idx, batch in enumerate(loader):
            if limit is not None and idx >= limit:
                break
            yield idx, batch

    def fit(
        self,
        model: LightningModule,
        train_dataloaders: Optional[Iterable[Any]] = None,
        val_dataloaders: Optional[Iterable[Any]] = None,
        datamodule: Optional[LightningDataModule] = None,
    ) -> None:
        self._model = model
        model.trainer = self
        self.datamodule = datamodule

        fit_status = "success"
        accel = self._create_accelerator() if self.use_accelerate else None
        try:
            self._fire("on_before_accelerator_backend_setup", model)
            if datamodule is not None:
                datamodule.prepare_data()
                datamodule.setup(stage="fit")
                train_loader = datamodule.train_dataloader()
                val_loader = datamodule.val_dataloader()
            else:
                train_loader = train_dataloaders
                val_loader = val_dataloaders
            assert train_loader is not None, "train_dataloaders or datamodule must be provided to Trainer.fit()"

            model.to(self.device)
            self._configure_optimizers(model)

            if accel is not None:
                if accel.num_processes > 1:
                    self._accelerate_uses_adapter = True
                    target_mod: Any = _AccelerateModuleAdapter(model)
                else:
                    self._accelerate_uses_adapter = False
                    target_mod = model
                prepared = accel.prepare(target_mod, *self.optimizers)
                if self.optimizers:
                    self._prepared_model = prepared[0]
                    self.optimizers = list(prepared[1:])
                else:
                    self._prepared_model = prepared
                if isinstance(train_loader, torch.utils.data.DataLoader):
                    train_loader = accel.prepare_data_loader(train_loader)
                if val_loader is not None and isinstance(val_loader, torch.utils.data.DataLoader):
                    val_loader = accel.prepare_data_loader(val_loader)
                for sc in self.lr_schedulers:
                    sched = sc.get("scheduler")
                    if sched is not None and hasattr(sched, "state_dict") and hasattr(sched, "load_state_dict"):
                        accel.register_for_checkpointing(sched)
            else:
                self._prepared_model = model
                self._accelerate_uses_adapter = False

            resumed = False
            if self._resume_from_checkpoint:
                self._load_checkpoint(self._resume_from_checkpoint, model)
                resumed = True

            n_train = len(train_loader) if hasattr(train_loader, "__len__") else None
            train_limit = 1 if self.fast_dev_run is True else (int(self.fast_dev_run) if self.fast_dev_run else _resolve_batch_limit(self.limit_train_batches, n_train))
            if self.overfit_batches:
                train_limit = _resolve_batch_limit(self.overfit_batches, n_train)
                val_loader = None
            self.num_training_batches = train_limit if train_limit is not None else (n_train or 1)
            max_epochs = 1 if self.fast_dev_run else self.max_epochs

            self._fire("on_fit_start", model)
            start_epoch = (self.current_epoch + 1) if resumed else self.current_epoch
            for epoch in range(start_epoch, max_epochs):
                self.current_epoch = epoch
                self._train_epoch_metric_sums.clear()
                set_epoch = getattr(train_loader, "set_epoch", None)
                if callable(set_epoch):
                    set_epoch(epoch)
                self._fire("on_epoch_start", model)
                self._fire("on_train_epoch_start", model)
                model.train()
                if self._prepared_model is not None and self._prepared_model is not model:
                    self._prepared_model.train()
                for opt in self.optimizers:
                    opt.zero_grad(set_to_none=True)

                if accel is not None:
                    self._fit_epoch_accelerate(
                        accel,
                        model,
                        self._prepared_model,
                        train_loader,
                        train_limit,
                        datamodule,
                    )
                else:
                    self._fit_epoch_native(model, train_loader, train_limit, datamodule)

                self._flush_metric_accumulator(self._train_epoch_metric_sums)
                self._fire("on_train_epoch_end", model)

                if val_loader is not None and ((epoch + 1) % self.check_val_every_n_epoch == 0):
                    self._run_eval_loop(model, val_loader, datamodule, stage="val")

                self._step_schedulers("epoch", epoch + 1)
                self._fire("on_epoch_end", model)

            self._fire("on_fit_end", model)
            if datamodule is not None:
                datamodule.teardown(stage="fit")
        except Exception:
            fit_status = "failed"
            raise
        finally:
            try:
                self._finalize_loggers(status=fit_status)
            finally:
                self._finalize_accelerator()

    def _fit_epoch_accelerate(
        self,
        accel: Any,
        model: LightningModule,
        prepared_model: Any,
        train_loader: Iterable[Any],
        train_limit: Optional[int],
        datamodule: Optional[LightningDataModule],
    ) -> None:
        pending_grads = False
        for batch_idx, batch in self._iter_limited(train_loader, train_limit):
            self._pending_step_metrics.clear()
            self._batching_step_metrics = True
            stepped = False
            try:
                batch_dev = (
                    datamodule.transfer_batch_to_device(batch, self.device)
                    if datamodule is not None
                    else _move_to_device(batch, self.device)
                )
                with accel.accumulate(prepared_model):
                    with accel.autocast():
                        if self._accelerate_uses_adapter:
                            loss = prepared_model(batch_dev, batch_idx, _nuplan_stage="train")
                        else:
                            loss = model.training_step(batch_dev, batch_idx)
                    accel.backward(loss)
                    pending_grads = True
                    if accel.sync_gradients:
                        self._clip_gradients(prepared_model)
                        for opt in self.optimizers:
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                        if not accel.optimizer_step_was_skipped:
                            self._step_schedulers("step", self.global_step + 1)
                        stepped = True
                        pending_grads = False
                self._fire("on_batch_end", model)
            finally:
                self._batching_step_metrics = False
                self._flush_step_metrics()
            if stepped:
                self.global_step += 1

        if pending_grads:
            self._clip_gradients(prepared_model)
            for opt in self.optimizers:
                opt.step()
                opt.zero_grad(set_to_none=True)
            if not accel.optimizer_step_was_skipped:
                self._step_schedulers("step", self.global_step + 1)
            self.global_step += 1

    def _fit_epoch_native(
        self,
        model: LightningModule,
        train_loader: Iterable[Any],
        train_limit: Optional[int],
        datamodule: Optional[LightningDataModule],
    ) -> None:
        pending_grads = False
        for batch_idx, batch in self._iter_limited(train_loader, train_limit):
            self._pending_step_metrics.clear()
            self._batching_step_metrics = True
            try:
                batch_dev = (
                    datamodule.transfer_batch_to_device(batch, self.device)
                    if datamodule is not None
                    else _move_to_device(batch, self.device)
                )
                with self._autocast_ctx():
                    loss = model.training_step(batch_dev, batch_idx)
                    if self.accumulate_grad_batches > 1:
                        loss = loss / float(self.accumulate_grad_batches)
                if self._grad_scaler is not None:
                    self._grad_scaler.scale(loss).backward()
                else:
                    loss.backward()
                pending_grads = True

                stepped = False
                if (batch_idx + 1) % self.accumulate_grad_batches == 0:
                    optimizer_stepped = True
                    if self._grad_scaler is not None:
                        scale_before = self._grad_scaler.get_scale()
                        if self.gradient_clip_val > 0.0:
                            for opt in self.optimizers:
                                self._grad_scaler.unscale_(opt)
                            self._clip_gradients(model)
                        for opt in self.optimizers:
                            self._grad_scaler.step(opt)
                            opt.zero_grad(set_to_none=True)
                        self._grad_scaler.update()
                        optimizer_stepped = self._grad_scaler.get_scale() >= scale_before
                    else:
                        self._clip_gradients(model)
                        for opt in self.optimizers:
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                    if optimizer_stepped:
                        self._step_schedulers("step", self.global_step + 1)
                    stepped = True
                    pending_grads = False
                self._fire("on_batch_end", model)
            finally:
                self._batching_step_metrics = False
                self._flush_step_metrics()
            if stepped:
                self.global_step += 1

        if pending_grads:
            optimizer_stepped = True
            if self._grad_scaler is not None:
                scale_before = self._grad_scaler.get_scale()
                if self.gradient_clip_val > 0.0:
                    for opt in self.optimizers:
                        self._grad_scaler.unscale_(opt)
                    self._clip_gradients(model)
                for opt in self.optimizers:
                    self._grad_scaler.step(opt)
                    opt.zero_grad(set_to_none=True)
                self._grad_scaler.update()
                optimizer_stepped = self._grad_scaler.get_scale() >= scale_before
            else:
                self._clip_gradients(model)
                for opt in self.optimizers:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            if optimizer_stepped:
                self._step_schedulers("step", self.global_step + 1)
            self.global_step += 1

    def _run_eval_loop(
        self,
        model: LightningModule,
        loader: Iterable[Any],
        datamodule: Optional[LightningDataModule],
        stage: str,
    ) -> List[Dict[str, float]]:
        is_val = stage == "val"
        n_total = len(loader) if hasattr(loader, "__len__") else None
        raw_lim = self.limit_val_batches if is_val else self.limit_test_batches
        limit = 1 if self.fast_dev_run is True else (int(self.fast_dev_run) if self.fast_dev_run else _resolve_batch_limit(raw_lim, n_total))

        self._fire("on_validation_start" if is_val else "on_test_start", model)
        self._fire("on_validation_epoch_start" if is_val else "on_test_epoch_start", model)
        model.eval()
        step_fn = model.validation_step if is_val else model.test_step
        self._epoch_metric_sums.clear()
        self._eval_stage = stage
        try:
            with torch.no_grad():
                for batch_idx, batch in self._iter_limited(loader, limit):
                    batch_dev = (
                        datamodule.transfer_batch_to_device(batch, self.device)
                        if datamodule is not None
                        else _move_to_device(batch, self.device)
                    )
                    with self._autocast_ctx():
                        step_fn(batch_dev, batch_idx)
        finally:
            self._eval_stage = None
        self._flush_metric_accumulator(self._epoch_metric_sums)
        self._fire("on_validation_epoch_end" if is_val else "on_test_epoch_end", model)
        self._fire("on_validation_end" if is_val else "on_test_end", model)
        return [dict(self.callback_metrics)]

    def validate(
        self,
        model: LightningModule,
        dataloaders: Optional[Iterable[Any]] = None,
        datamodule: Optional[LightningDataModule] = None,
    ) -> List[Dict[str, float]]:
        self._model = model
        model.trainer = self
        self.datamodule = datamodule
        val_status = "success"
        owned_accel = False
        if self.use_accelerate and self.accelerator is None:
            self._create_accelerator()
            owned_accel = True
        try:
            if datamodule is not None:
                datamodule.setup(stage="fit")
                loader = datamodule.val_dataloader()
            else:
                loader = dataloaders
            assert loader is not None, "dataloaders or datamodule must be provided to Trainer.validate()"
            model.to(self.device)
            if self.accelerator is not None and isinstance(loader, torch.utils.data.DataLoader):
                loader = self.accelerator.prepare_data_loader(loader)
            return self._run_eval_loop(model, loader, datamodule, stage="val")
        except Exception:
            val_status = "failed"
            raise
        finally:
            try:
                self._finalize_loggers(status=val_status)
            finally:
                if owned_accel:
                    self._finalize_accelerator()

    def test(
        self,
        model: LightningModule,
        dataloaders: Optional[Iterable[Any]] = None,
        datamodule: Optional[LightningDataModule] = None,
    ) -> List[Dict[str, float]]:
        self._model = model
        model.trainer = self
        self.datamodule = datamodule
        test_status = "success"
        owned_accel = False
        if self.use_accelerate and self.accelerator is None:
            self._create_accelerator()
            owned_accel = True
        try:
            if datamodule is not None:
                datamodule.setup(stage="test")
                loader = datamodule.test_dataloader()
            else:
                loader = dataloaders
            assert loader is not None, "dataloaders or datamodule must be provided to Trainer.test()"
            model.to(self.device)
            if self.accelerator is not None and isinstance(loader, torch.utils.data.DataLoader):
                loader = self.accelerator.prepare_data_loader(loader)
            res = self._run_eval_loop(model, loader, datamodule, stage="test")
            if datamodule is not None:
                datamodule.teardown(stage="test")
            return res
        except Exception:
            test_status = "failed"
            raise
        finally:
            try:
                self._finalize_loggers(status=test_status)
            finally:
                if owned_accel:
                    self._finalize_accelerator()


callbacks = SimpleNamespace(
    Callback=Callback,
    ModelCheckpoint=ModelCheckpoint,
    LearningRateMonitor=LearningRateMonitor,
    GPUStatsMonitor=GPUStatsMonitor,
)
loggers = SimpleNamespace(TrackioLogger=TrackioLogger, TensorBoardLogger=TensorBoardLogger)
plugins = SimpleNamespace(DDPPlugin=DDPPlugin, AcceleratePlugin=AcceleratePlugin)

__all__ = [
    "AcceleratePlugin",
    "Callback",
    "DDPPlugin",
    "GPUStatsMonitor",
    "LearningRateMonitor",
    "LightningDataModule",
    "LightningModule",
    "ModelCheckpoint",
    "TensorBoardLogger",
    "TrackioLogger",
    "Trainer",
    "callbacks",
    "load_safetensors_checkpoint",
    "loggers",
    "peek_checkpoint_epoch",
    "plugins",
    "save_safetensors_checkpoint",
    "seed_everything",
    "sync_trackio_dir",
]
