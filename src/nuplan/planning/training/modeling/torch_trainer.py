"""Lightweight pure-PyTorch training runtime replacing pytorch-lightning.

Implements only the training, callback, datamodule, checkpointing, and logging interfaces
actually used by nuPlan (``LightningModule``, ``LightningDataModule``, ``Callback``,
``ModelCheckpoint``, ``LearningRateMonitor``, ``GPUStatsMonitor``, ``DDPPlugin``,
``TensorBoardLogger``, ``Trainer``, and ``seed_everything``).
"""

from __future__ import annotations

import inspect
import logging
import pickle
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

try:
    import torch
    import torch.nn as nn

    _ModuleBase: Any = nn.Module
except ImportError:  # pragma: no cover - allows importing Callback/seed without [torch]
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _ModuleBase = object

from nuplan.common.utils.seed import seed_everything

logger = logging.getLogger(__name__)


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
        """Load a module from either a legacy PL ``.ckpt`` or pure-PyTorch checkpoint."""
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
        **kwargs: Any,
    ) -> None:
        self.dirpath: str = str(dirpath) if dirpath is not None else "checkpoints"
        self.filename = filename
        self.monitor = monitor
        self.save_last = bool(save_last)
        self.save_top_k = int(save_top_k)
        self.mode = mode
        self.best_model_score: Optional[float] = None
        self.best_model_path: str = ""
        self._saved_k: List[Tuple[float, Path]] = []

    def _is_better(self, score: float, best: float) -> bool:
        return score > best if self.mode == "max" else score < best

    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule, unused: Any = None) -> None:
        if self.save_top_k == 0 and not self.save_last:
            return
        ckpt_dir = Path(self.dirpath)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if self.save_last:
            trainer.save_checkpoint(str(ckpt_dir / "last.ckpt"))
        if self.monitor and self.monitor in trainer.callback_metrics and self.save_top_k != 0:
            score = float(trainer.callback_metrics[self.monitor])
            path = ckpt_dir / f"epoch={trainer.current_epoch}-step={trainer.global_step}.ckpt"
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
                    if old_path.exists():
                        old_path.unlink()
                    trainer.save_checkpoint(str(path))
                    self._saved_k[worst_idx] = (score, path)


class LearningRateMonitor(Callback):
    """Logs optimizer learning rates per step or epoch."""

    def __init__(self, logging_interval: Optional[str] = None, log_momentum: bool = False) -> None:
        self.logging_interval = logging_interval or "step"
        self.log_momentum = log_momentum

    def _log_lrs(self, trainer: Trainer, pl_module: LightningModule) -> None:
        for opt_idx, opt in enumerate(trainer.optimizers):
            for pg_idx, pg in enumerate(opt.param_groups):
                key = f"lr-{type(opt).__name__}/pg{pg_idx}" if len(opt.param_groups) > 1 else f"lr-{type(opt).__name__}"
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


@dataclass
class DDPPlugin:
    """Lightweight DDP configuration holder."""

    find_unused_parameters: bool = False
    num_nodes: int = 1


class _FallbackExperimentWriter:
    """In-memory stub implementing the TensorBoard ``SummaryWriter`` methods used by nuPlan."""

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


class TensorBoardLogger:
    """Lightweight logger backed by ``torch.utils.tensorboard.SummaryWriter`` when available."""

    def __init__(
        self,
        save_dir: Union[str, Path],
        name: str = "default",
        version: Union[int, str, None] = "",
        log_graph: bool = False,
        prefix: str = "",
        **kwargs: Any,
    ) -> None:
        self.save_dir = str(save_dir)
        self.name = name
        self.version = version if version is not None else ""
        self.prefix = prefix
        self.log_dir = str(Path(self.save_dir) / self.name / str(self.version))
        self._experiment: Any = None
        self.metrics_history: Dict[str, List[Tuple[int, float]]] = {}

    @property
    def experiment(self) -> Any:
        if self._experiment is None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                Path(self.log_dir).mkdir(parents=True, exist_ok=True)
                self._experiment = SummaryWriter(log_dir=self.log_dir)
            except Exception:
                self._experiment = _FallbackExperimentWriter()
        return self._experiment

    def log_metrics(self, metrics: Dict[str, float], step: int) -> None:
        for key, val in metrics.items():
            tag = f"{self.prefix}{key}" if self.prefix else key
            self.metrics_history.setdefault(tag, []).append((step, float(val)))
            try:
                self.experiment.add_scalar(tag, float(val), global_step=step)
            except Exception:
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
        plugins: Optional[Sequence[Any]] = None,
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
            self.loggers = [TensorBoardLogger(save_dir=default_root_dir or ".")]
            self.logger = self.loggers[0]
        else:
            self.loggers = [logger]
            self.logger = logger
        self.plugins: List[Any] = list(plugins) if plugins else []
        self.gradient_clip_val = float(gradient_clip_val) if gradient_clip_val else 0.0
        self.gradient_clip_algorithm = gradient_clip_algorithm
        self.accumulate_grad_batches = max(1, int(accumulate_grad_batches))
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches
        self.limit_test_batches = limit_test_batches
        self.check_val_every_n_epoch = max(1, int(check_val_every_n_epoch))
        self.overfit_batches = overfit_batches
        self._resume_from_checkpoint = resume_from_checkpoint
        self.precision = precision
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
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self._use_grad_scaler: bool = self.precision in (16, "16", "16-mixed") and self.device.type == "cuda"
        self._grad_scaler: Any = (
            torch.amp.GradScaler(device=self.device.type, enabled=True) if self._use_grad_scaler else None
        )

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

    def _commit_metric(self, name: str, value: float) -> None:
        self.callback_metrics[name] = value
        self.logged_metrics[name] = value
        for lg in self.loggers:
            if hasattr(lg, "log_metrics"):
                lg.log_metrics({name: value}, step=self.global_step)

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
        for name, (total, cnt) in acc.items():
            if cnt > 0:
                self._commit_metric(name, total / float(cnt))
        acc.clear()

    def save_checkpoint(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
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
        if self.precision in ("bf16", "bf16-mixed"):
            return torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        if self.precision in (16, "16", "16-mixed") and self.device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
        return nullcontext()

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
            self._fire("on_epoch_start", model)
            self._fire("on_train_epoch_start", model)
            model.train()
            for opt in self.optimizers:
                opt.zero_grad(set_to_none=True)

            pending_grads = False
            for batch_idx, batch in self._iter_limited(train_loader, train_limit):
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
                            if self.gradient_clip_algorithm == "value":
                                nn.utils.clip_grad_value_(model.parameters(), self.gradient_clip_val)
                            else:
                                nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip_val)
                        for opt in self.optimizers:
                            self._grad_scaler.step(opt)
                            opt.zero_grad(set_to_none=True)
                        self._grad_scaler.update()
                        optimizer_stepped = self._grad_scaler.get_scale() >= scale_before
                    else:
                        if self.gradient_clip_val > 0.0:
                            if self.gradient_clip_algorithm == "value":
                                nn.utils.clip_grad_value_(model.parameters(), self.gradient_clip_val)
                            else:
                                nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip_val)
                        for opt in self.optimizers:
                            opt.step()
                            opt.zero_grad(set_to_none=True)
                    if optimizer_stepped:
                        self._step_schedulers("step", self.global_step + 1)
                    stepped = True
                    pending_grads = False
                self._fire("on_batch_end", model)
                if stepped:
                    self.global_step += 1

            if pending_grads:
                optimizer_stepped = True
                if self._grad_scaler is not None:
                    scale_before = self._grad_scaler.get_scale()
                    if self.gradient_clip_val > 0.0:
                        for opt in self.optimizers:
                            self._grad_scaler.unscale_(opt)
                        if self.gradient_clip_algorithm == "value":
                            nn.utils.clip_grad_value_(model.parameters(), self.gradient_clip_val)
                        else:
                            nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip_val)
                    for opt in self.optimizers:
                        self._grad_scaler.step(opt)
                        opt.zero_grad(set_to_none=True)
                    self._grad_scaler.update()
                    optimizer_stepped = self._grad_scaler.get_scale() >= scale_before
                else:
                    if self.gradient_clip_val > 0.0:
                        if self.gradient_clip_algorithm == "value":
                            nn.utils.clip_grad_value_(model.parameters(), self.gradient_clip_val)
                        else:
                            nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip_val)
                    for opt in self.optimizers:
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                if optimizer_stepped:
                    self._step_schedulers("step", self.global_step + 1)
                self.global_step += 1

            self._flush_metric_accumulator(self._train_epoch_metric_sums)
            self._fire("on_train_epoch_end", model)

            if val_loader is not None and ((epoch + 1) % self.check_val_every_n_epoch == 0):
                self._run_eval_loop(model, val_loader, datamodule, stage="val")

            self._step_schedulers("epoch", epoch + 1)
            self._fire("on_epoch_end", model)

        self._fire("on_fit_end", model)
        if datamodule is not None:
            datamodule.teardown(stage="fit")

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
        if datamodule is not None:
            datamodule.setup(stage="fit")
            loader = datamodule.val_dataloader()
        else:
            loader = dataloaders
        assert loader is not None, "dataloaders or datamodule must be provided to Trainer.validate()"
        model.to(self.device)
        return self._run_eval_loop(model, loader, datamodule, stage="val")

    def test(
        self,
        model: LightningModule,
        dataloaders: Optional[Iterable[Any]] = None,
        datamodule: Optional[LightningDataModule] = None,
    ) -> List[Dict[str, float]]:
        self._model = model
        model.trainer = self
        self.datamodule = datamodule
        if datamodule is not None:
            datamodule.setup(stage="test")
            loader = datamodule.test_dataloader()
        else:
            loader = dataloaders
        assert loader is not None, "dataloaders or datamodule must be provided to Trainer.test()"
        model.to(self.device)
        res = self._run_eval_loop(model, loader, datamodule, stage="test")
        if datamodule is not None:
            datamodule.teardown(stage="test")
        return res


callbacks = SimpleNamespace(
    Callback=Callback,
    ModelCheckpoint=ModelCheckpoint,
    LearningRateMonitor=LearningRateMonitor,
    GPUStatsMonitor=GPUStatsMonitor,
)
loggers = SimpleNamespace(TensorBoardLogger=TensorBoardLogger)
plugins = SimpleNamespace(DDPPlugin=DDPPlugin)

__all__ = [
    "Callback",
    "DDPPlugin",
    "GPUStatsMonitor",
    "LearningRateMonitor",
    "LightningDataModule",
    "LightningModule",
    "ModelCheckpoint",
    "TensorBoardLogger",
    "Trainer",
    "callbacks",
    "loggers",
    "plugins",
    "seed_everything",
]
