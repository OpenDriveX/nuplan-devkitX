"""Wave 4 unit tests: batched local Trackio, .safetensors checkpoints/epoch peek, and PyTorch SequentialLR."""

from __future__ import annotations

import ast
import json
import os
import pathlib
import sqlite3
import statistics
import struct
import sys
import time
from typing import Any, List, Tuple
from unittest.mock import MagicMock, Mock, patch

import pytest
from omegaconf import OmegaConf

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "nuplan"
_PYPROJECT_PATH = _REPO_ROOT / "pyproject.toml"


def _require_torch() -> Any:
    return pytest.importorskip("torch")


def _require_safetensors() -> Tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors")
    return torch, safetensors


def _require_trackio() -> Any:
    return pytest.importorskip("trackio")


def _write_minimal_safetensors_file(path: pathlib.Path, metadata: dict[str, str]) -> None:
    """Write a valid minimal empty-tensor .safetensors file using stdlib only (no safetensors dep)."""
    header = {"__metadata__": metadata}
    header_bytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)


def test_wave4_pyproject_optional_deps_and_redlines() -> None:
    """Verify safetensors/trackio are opt-in [torch]/[all] extras, zero init_empty_weights, and no top-level leaks."""
    import tomllib

    pyproject = tomllib.loads(_PYPROJECT_PATH.read_text(encoding="utf-8"))
    core_deps = pyproject["project"]["dependencies"]
    extras = pyproject["project"]["optional-dependencies"]

    for dep in core_deps:
        low = dep.lower()
        assert not low.startswith("safetensors"), f"safetensors must not be in core deps: {dep}"
        assert not low.startswith("trackio"), f"trackio must not be in core deps: {dep}"

    assert "safetensors>=0.8.0" in extras["torch"]
    assert "trackio>=0.47.1" in extras["torch"]
    assert "safetensors>=0.8.0" in extras["all"]
    assert "trackio>=0.47.1" in extras["all"]

    # Redline: NEVER use init_empty_weights on <5M nuPlan models
    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        assert "init_empty_weights" not in text, f"Forbidden init_empty_weights in {py_file}"

    # Verify optional packages are not imported at module top-level in core runtime files
    guarded_files = [
        _SRC_ROOT / "planning" / "training" / "modeling" / "torch_trainer.py",
        _SRC_ROOT / "planning" / "simulation" / "callback" / "timing_callback.py",
        _SRC_ROOT / "planning" / "script" / "builders" / "simulation_callback_builder.py",
        _SRC_ROOT / "planning" / "script" / "builders" / "utils" / "utils_checkpoint.py",
    ]
    forbidden = {"trackio", "safetensors", "torch"}
    for py_file in guarded_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"Top-level import {alias.name} in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"Top-level import {node.module} in {py_file.name}"


def test_wave4_degraded_imports_without_trackio_and_safetensors(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Core modules, TrackioLogger, TimingCallback, and epoch peek degrade cleanly when optional libs are missing."""
    from nuplan.planning.script.builders.simulation_callback_builder import build_simulation_callbacks
    from nuplan.planning.script.builders.utils.utils_checkpoint import find_last_checkpoint_in_dir
    from nuplan.planning.simulation.callback.timing_callback import TimingCallback
    from nuplan.planning.training.modeling import torch_trainer as pl

    for mod_name in list(sys.modules):
        if mod_name in ("trackio", "safetensors") or mod_name.startswith(("trackio.", "safetensors.")):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "trackio", None)
    monkeypatch.setitem(sys.modules, "safetensors", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)

    # 1. TrackioLogger and backward-compatible TensorBoardLogger work cleanly without trackio
    lg = pl.TrackioLogger(save_dir=tmp_path, name="degraded_exp", version="0", trackio_dir=tmp_path / "trk")
    lg.log_metrics({"loss/train": 1.25, "lr": 0.001}, step=3)
    lg.experiment.add_image("vis_0", object(), global_step=3)
    lg.finish()
    assert lg.metrics_history["loss/train"] == [(3, 1.25)]
    assert lg.metrics_history["lr"] == [(3, 0.001)]
    assert len(lg.experiment.images) == 1

    tb = pl.TensorBoardLogger(save_dir=tmp_path, name="tb_compat", version="0", trackio_dir=tmp_path / "trk_tb")
    tb.log_metrics({"val/loss": 0.5}, step=1)
    tb.finish()
    assert tb.metrics_history["val/loss"] == [(1, 0.5)]

    # 2. TimingCallback via build_simulation_callbacks requires neither torch nor trackio
    cfg = OmegaConf.create(
        {
            "callback": {
                "timing_callback": {
                    "_target_": "nuplan.planning.simulation.callback.timing_callback.TimingCallback",
                }
            }
        }
    )
    callbacks = build_simulation_callbacks(cfg, tmp_path / "sim_out")
    assert len(callbacks) == 1
    tc = callbacks[0]
    assert isinstance(tc, TimingCallback)
    assert isinstance(tc._writer, pl.TrackioLogger)

    setup = Mock()
    setup.scenario = Mock()
    setup.scenario.token = "tok_degraded"
    tc._simulation_start = 10.0
    tc._step_duration = [0.1, 0.3]
    tc._planner_step_duration = [0.05, 0.15]
    with patch.object(TimingCallback, "_get_time", return_value=12.5):
        tc.on_simulation_end(setup, Mock(), Mock())
    assert tc._writer.metrics_history["simulation_elapsed_time"] == [(0, pytest.approx(2.5))]
    assert tc._writer.metrics_history["mean_step_time"] == [(0, pytest.approx(0.2))]
    tc._writer.finish()

    # 3. peek_checkpoint_epoch still reads .safetensors header via stdlib fallback without safetensors installed
    ckpt_dir = tmp_path / "exp_uid" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    st_file = ckpt_dir / "epoch=11.safetensors"
    _write_minimal_safetensors_file(st_file, {"format": "pt", "epoch": "11", "global_step": "440"})
    assert pl.peek_checkpoint_epoch(st_file) == 11
    assert find_last_checkpoint_in_dir(tmp_path, pathlib.Path("exp_uid")) == st_file

    # 4. Explicit safetensors save/load raises clear ImportError when safetensors is absent
    with pytest.raises(ImportError, match="safetensors"):
        pl.save_safetensors_checkpoint(tmp_path / "fail.safetensors", {})
    with pytest.raises(ImportError, match="safetensors"):
        pl.load_safetensors_checkpoint(st_file)


def test_wave4_trackio_local_hardening_isolation_and_batching(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Trackio 0.47.1 TRACKIO_DIR isolation, remote upload ban, rank-0 gating, and single-call batching."""
    trackio = _require_trackio()
    from nuplan.planning.simulation.callback.timing_callback import TimingCallback
    from nuplan.planning.training.modeling import torch_trainer as pl

    # 1. Remote upload arguments MUST be rejected immediately
    for forbidden_kw in ("space_id", "bucket_id", "server_url", "dataset_id", "webhook_url"):
        with pytest.raises(ValueError, match="forbidden"):
            pl.TrackioLogger(save_dir=tmp_path, name="bad", **{forbidden_kw: "user/remote"})

    # 2. Rank != 0 must not initialize Trackio or write any DB files
    rank1_dir = tmp_path / "rank1_dir"
    lg_r1 = pl.TrackioLogger(save_dir=tmp_path / "r1", name="r1", project="r1_proj", trackio_dir=rank1_dir, rank=1)
    lg_r1.log_metrics({"loss": 1.0}, step=0)
    lg_r1.finish()
    assert not rank1_dir.exists()

    # 3. Blocked remote env vars are stripped and TRACKIO_LOGBOOK_AUTONOTE=0 is enforced
    monkeypatch.setenv("TRACKIO_SPACE_ID", "should-be-stripped/space")
    monkeypatch.setenv("TRACKIO_BUCKET_ID", "should-be-stripped/bucket")

    # 4. Post-import TRACKIO_DIR isolation across two distinct directories + hardened init kwargs + batched log()
    dir_a = tmp_path / "trackio_a"
    dir_b = tmp_path / "trackio_b"

    init_calls: List[dict[str, Any]] = []
    log_calls: List[Tuple[dict[str, Any], Any]] = []
    orig_init = trackio.init
    orig_log = trackio.log

    def spy_init(*args: Any, **kwargs: Any) -> Any:
        init_calls.append(dict(kwargs))
        return orig_init(*args, **kwargs)

    def spy_log(metrics: dict[str, Any], step: Any = None) -> Any:
        log_calls.append((dict(metrics), step))
        return orig_log(metrics, step=step)

    with patch.object(trackio, "init", side_effect=spy_init), patch.object(trackio, "log", side_effect=spy_log):
        lg_a = pl.TrackioLogger(save_dir=tmp_path / "exp_a", name="run_a", project="proj_a", trackio_dir=dir_a)
        lg_a.log_metrics({f"m{i}": float(i) for i in range(12)}, step=0)
        lg_a.log_metrics({f"m{i}": float(i) + 0.5 for i in range(12)}, step=1)
        lg_a.finish()

        # After trackio has already been imported and initialized in dir_a, dir_b MUST still isolate cleanly
        lg_b = pl.TrackioLogger(save_dir=tmp_path / "exp_b", name="run_b", project="proj_b", trackio_dir=dir_b)
        lg_b.log_metrics({"eval/score": 0.95, "eval/loss": 0.12}, step=0)
        lg_b.finish()

    assert os.environ.get("TRACKIO_SPACE_ID") is None
    assert os.environ.get("TRACKIO_BUCKET_ID") is None
    assert len(init_calls) == 2
    for kw in init_calls:
        assert kw["auto_log_gpu"] is False
        assert kw["auto_log_cpu"] is False
        assert kw["embed"] is False
        assert kw["space_id"] is None
        assert kw["bucket_id"] is None
        assert kw["server_url"] is None
        assert kw["webhook_url"] is None

    # Strictly 1 trackio.log() call per batched log_metrics() call (NOT 12 per-scalar calls!)
    assert len(log_calls) == 3
    assert len(log_calls[0][0]) == 12 and log_calls[0][1] == 0
    assert len(log_calls[1][0]) == 12 and log_calls[1][1] == 1
    assert log_calls[2] == ({"eval/score": 0.95, "eval/loss": 0.12}, 0)

    # Verify SQLite isolation on disk
    db_a = dir_a / "proj_a.db"
    db_b = dir_b / "proj_b.db"
    assert db_a.exists() and not (dir_a / "proj_b.db").exists()
    assert db_b.exists() and not (dir_b / "proj_a.db").exists()

    with sqlite3.connect(db_a) as conn:
        rows_a = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    with sqlite3.connect(db_b) as conn:
        rows_b = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    assert rows_a == 2
    assert rows_b == 1

    # 5. TimingCallback batches all 5 metrics in 1 log_metrics call, while preserving SummaryWriter fallback
    dir_t = tmp_path / "trackio_timing"
    tc_writer = pl.TrackioLogger(save_dir=tmp_path / "sim", name="timing", project="sim_timing", trackio_dir=dir_t)
    tc_log_calls: List[Tuple[dict[str, Any], Any]] = []
    with patch.object(tc_writer, "log_metrics", side_effect=lambda m, step=None: tc_log_calls.append((dict(m), step))):
        tc = TimingCallback(writer=tc_writer)
        setup = Mock()
        setup.scenario = Mock()
        setup.scenario.token = "tok_batch"
        tc._simulation_start = 100.0
        tc._step_duration = [1.0, 3.0]
        tc._planner_step_duration = [0.2, 0.6]
        with patch.object(TimingCallback, "_get_time", return_value=105.0):
            tc.on_simulation_end(setup, Mock(), Mock())
    assert len(tc_log_calls) == 1
    assert set(tc_log_calls[0][0].keys()) == {
        "simulation_elapsed_time",
        "mean_step_time",
        "max_step_time",
        "max_planner_step_time",
        "mean_planner_step_time",
    }
    assert tc_log_calls[0][1] == 0

    # Legacy SummaryWriter fallback (object with add_scalar only) still works
    legacy_writer = MagicMock(spec=["add_scalar"])
    tc_legacy = TimingCallback(writer=legacy_writer)
    tc_legacy._simulation_start = 10.0
    tc_legacy._step_duration = [1.0]
    tc_legacy._planner_step_duration = [0.5]
    with patch.object(TimingCallback, "_get_time", return_value=12.0):
        tc_legacy.on_simulation_end(setup, Mock(), Mock())
    assert legacy_writer.add_scalar.call_count == 5


def test_wave4_trainer_batches_step_and_epoch_metrics(tmp_path: pathlib.Path) -> None:
    """Trainer.fit() must flush all scalars logged in one training step as a SINGLE batched log_metrics call."""
    torch = _require_torch()
    from nuplan.planning.training.modeling import torch_trainer as pl

    class MultiMetricModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 1)

        def forward(self, x: Any) -> Any:
            return self.lin(x)

        def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.log("loss/train", loss)
            self.log("objectives/train_l2", loss * 0.5)
            self.log("metrics/train_ade", loss.sqrt())
            return loss

        def validation_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.log("loss/val", loss)
            self.log("metrics/val_ade", loss.sqrt())
            return loss

        def configure_optimizers(self) -> Any:
            return torch.optim.SGD(self.parameters(), lr=0.05)

    recorded: List[Tuple[int, dict[str, float]]] = []

    class SpyLogger(pl.TrackioLogger):
        def log_metrics(self, metrics: dict[str, Any], step: int | None = None) -> None:
            recorded.append((int(step or 0), dict(metrics)))

    x = torch.randn(8, 4)
    y = torch.randn(8, 1)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4, shuffle=False)
    lr_cb = pl.LearningRateMonitor(logging_interval="step")
    spy = SpyLogger(save_dir=tmp_path, name="batch_check", trackio_dir=tmp_path / "trk")

    trainer = pl.Trainer(max_epochs=1, callbacks=[lr_cb], logger=[spy])
    trainer.fit(MultiMetricModel(), train_dataloaders=dl, val_dataloaders=dl)

    # 2 train steps + 1 val epoch flush = 3 total batched log_metrics calls (NOT 2*4 + 2 = 10 calls!)
    assert len(recorded) == 3
    assert set(recorded[0][1].keys()) == {"loss/train", "objectives/train_l2", "metrics/train_ade", "lr-SGD"}
    assert set(recorded[1][1].keys()) == {"loss/train", "objectives/train_l2", "metrics/train_ade", "lr-SGD"}
    assert set(recorded[2][1].keys()) == {"loss/val", "metrics/val_ade"}


def test_wave4_trainer_fit_and_test_auto_finalize_trackio(tmp_path: pathlib.Path) -> None:
    """Trainer.fit()/test() auto-finish real TrackioLogger (flushing SQLite rows & restoring TRACKIO_DIR)."""
    torch = _require_torch()
    _require_trackio()
    from nuplan.planning.training.modeling import torch_trainer as pl

    class SimpleModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 1)

        def forward(self, x: Any) -> Any:
            return self.lin(x)

        def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.log("loss/train", loss)
            self.log("metrics/train_mae", (self(x) - y).abs().mean())
            return loss

        def validation_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.log("loss/val", loss)
            return loss

        def test_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.log("loss/test", loss)
            return loss

        def configure_optimizers(self) -> Any:
            return torch.optim.SGD(self.parameters(), lr=0.05)

    orig_env_dir = os.environ.get("TRACKIO_DIR")
    isolated_dir = tmp_path / "auto_finalize_trk"
    lg = pl.TrackioLogger(
        save_dir=tmp_path / "exp",
        name="auto_fin_run",
        project="auto_fin_proj",
        trackio_dir=isolated_dir,
    )

    x = torch.randn(8, 4)
    y = torch.randn(8, 1)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4, shuffle=False)

    model = SimpleModel()
    trainer = pl.Trainer(max_epochs=1, logger=[lg])
    # Do NOT manually call lg.finish() — Trainer.fit() must auto-finalize Trackio and restore TRACKIO_DIR
    trainer.fit(model, train_dataloaders=dl, val_dataloaders=dl)

    assert lg._trackio_initialized is False
    assert lg._atexit_cb is None
    assert os.environ.get("TRACKIO_DIR") == orig_env_dir

    db_path = isolated_dir / "auto_fin_proj.db"
    assert db_path.exists()
    with sqlite3.connect(db_path) as conn:
        rows_after_fit = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    assert rows_after_fit > 0

    # Calling trainer.test() afterward must re-open cleanly, flush test metrics, and auto-finalize again
    trainer.test(model, dataloaders=dl)
    assert lg._trackio_initialized is False
    assert lg._atexit_cb is None
    assert os.environ.get("TRACKIO_DIR") == orig_env_dir
    with sqlite3.connect(db_path) as conn:
        rows_after_test = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    assert rows_after_test > rows_after_fit

    # Verify weakref atexit callback registers on log_metrics and unregisters cleanly via finalize() alias
    lg2 = pl.TrackioLogger(
        save_dir=tmp_path / "exp2",
        name="finalize_alias",
        project="auto_fin_proj2",
        trackio_dir=tmp_path / "auto_finalize_trk2",
    )
    lg2.log_metrics({"probe": 1.0}, step=0)
    assert lg2._trackio_initialized is True
    assert lg2._atexit_cb is not None
    lg2.finalize("success")
    assert lg2._trackio_initialized is False
    assert lg2._atexit_cb is None
    assert os.environ.get("TRACKIO_DIR") == orig_env_dir


def test_wave4_safetensors_shared_weights_parity_and_ckpt_fallback(tmp_path: pathlib.Path) -> None:
    """Safetensors save/load handles tied weights with 0.0 parity, resume sidecar, and legacy .ckpt fallback."""
    torch, safetensors = _require_safetensors()
    from nuplan.planning.script.builders.utils.utils_checkpoint import find_last_checkpoint_in_dir
    from nuplan.planning.training.modeling import torch_trainer as pl

    class TiedToyModel(pl.LightningModule):
        def __init__(self, hidden: int = 16, lr: float = 0.05) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.hidden = hidden
            self.lr = lr
            self.enc = torch.nn.Linear(hidden, hidden, bias=False)
            self.dec = torch.nn.Linear(hidden, hidden, bias=False)
            # Explicitly tie weights (exact shared storage alias)
            self.dec.weight = self.enc.weight
            self.head = torch.nn.Linear(hidden, 2)

        def forward(self, x: Any) -> Any:
            return self.head(self.dec(self.enc(x)))

        def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.log("loss/train", loss)
            return loss

        def validation_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.log("loss/val", loss)
            return loss

        def configure_optimizers(self) -> Any:
            return torch.optim.AdamW(self.parameters(), lr=self.lr)

    torch.manual_seed(123)
    x = torch.randn(8, 16)
    y = torch.randn(8, 2)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=4, shuffle=False)

    ckpt_dir = tmp_path / "run_001" / "checkpoints"
    ckpt_cb = pl.ModelCheckpoint(
        dirpath=str(ckpt_dir),
        monitor="loss/val",
        save_top_k=1,
        save_last=True,
        mode="min",
        save_safetensors=True,
    )
    model = TiedToyModel(hidden=16, lr=0.05)
    trainer = pl.Trainer(max_epochs=2, callbacks=[ckpt_cb], logger=False)
    trainer.fit(model, train_dataloaders=dl, val_dataloaders=dl)

    st_path = ckpt_dir / "epoch=1.safetensors"
    trainer.save_checkpoint(st_path)
    assert st_path.exists()
    assert (ckpt_dir / "last.safetensors").exists()
    assert ckpt_cb.best_model_path.endswith(".safetensors")
    assert st_path.with_suffix(".state.pt").exists()

    # Header metadata check via safetensors.safe_open
    with safetensors.safe_open(str(st_path), framework="pt") as handle:
        meta = handle.metadata()
    assert meta["format"] == "pt"
    assert meta["epoch"] == "1"
    assert "shared_aliases" in meta

    # Inference load_from_checkpoint: exact 0.0 bit-for-bit weight & output parity
    reloaded = TiedToyModel.load_from_checkpoint(st_path, map_location="cpu")
    model.eval()
    reloaded.eval()
    for k, orig_t in model.state_dict().items():
        assert torch.equal(orig_t.cpu(), reloaded.state_dict()[k].cpu()), f"Mismatch on {k}"
    with torch.no_grad():
        assert float((model(x) - reloaded(x)).abs().max().item()) == 0.0

    # Full resume from .safetensors + .state.pt sidecar restores epoch, global_step, and optimizer state
    resumed_model = TiedToyModel(hidden=16, lr=0.05)
    t_resume = pl.Trainer(max_epochs=3, resume_from_checkpoint=str(st_path), logger=False)
    t_resume.fit(resumed_model, train_dataloaders=dl, val_dataloaders=dl)
    assert t_resume.current_epoch == 2
    assert t_resume.global_step == trainer.global_step + 2

    # Legacy .ckpt save + load_from_checkpoint + peek_checkpoint_epoch fallback still works
    legacy_path = ckpt_dir / "epoch=1.ckpt"
    trainer.save_checkpoint(legacy_path)
    assert pl.peek_checkpoint_epoch(legacy_path) == 1
    reloaded_legacy = TiedToyModel.load_from_checkpoint(legacy_path, map_location="cpu")
    with torch.no_grad():
        assert float((model(x) - reloaded_legacy(x)).abs().max().item()) == 0.0

    # find_last_checkpoint_in_dir prefers .safetensors over .ckpt at same epoch and ignores .state.pt
    assert find_last_checkpoint_in_dir(tmp_path, pathlib.Path("run_001")) == st_path


def test_wave4_safetensors_fast_header_epoch_peek_and_training_builder(tmp_path: pathlib.Path) -> None:
    """Header-only safe_open epoch peek is faster than full torch.load and integrates with training_builder."""
    torch, _ = _require_safetensors()
    from nuplan.planning.script.builders.training_builder import build_trainer
    from nuplan.planning.training.modeling import torch_trainer as pl

    # 20 MB synthetic weight dict (~5M float32 values) to measure real header-only vs full deserialization
    big_sd = {f"layer_{i}.weight": torch.randn(512, 1024, dtype=torch.float32) for i in range(10)}

    exp_dir = tmp_path / "2026.12.25.10.00.00"
    ckpt_dir = exp_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    st_path = ckpt_dir / "epoch=7.safetensors"
    ckpt_path = ckpt_dir / "epoch=7.ckpt"

    pl.save_safetensors_checkpoint(st_path, big_sd, epoch=7, global_step=700)
    torch.save({"epoch": 7, "global_step": 700, "state_dict": big_sd}, str(ckpt_path))

    assert pl.peek_checkpoint_epoch(st_path) == 7
    assert pl.peek_checkpoint_epoch(ckpt_path) == 7

    st_times: List[float] = []
    ckpt_times: List[float] = []
    for _ in range(5):
        t0 = time.perf_counter()
        assert pl.peek_checkpoint_epoch(st_path) == 7
        st_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        assert pl.peek_checkpoint_epoch(ckpt_path) == 7
        ckpt_times.append(time.perf_counter() - t1)

    med_st = statistics.median(st_times)
    med_ckpt = statistics.median(ckpt_times)
    assert med_st < med_ckpt, f"Expected header-only safetensors peek ({med_st:.6f}s) < torch.load ({med_ckpt:.6f}s)"

    # Verify training_builder.build_trainer uses TrackioLogger + peek_checkpoint_epoch without calling torch.load
    cur_output_dir = tmp_path / "2026.12.25.12.00.00"
    cur_output_dir.mkdir(parents=True)
    cfg = OmegaConf.create(
        {
            "group": str(tmp_path / "logs"),
            "experiment": "w4_resume_exp",
            "output_dir": str(cur_output_dir),
            "date_format": "%Y.%m.%d.%H.%M.%S",
            "callbacks": {},
            "lightning": {
                "trainer": {
                    "params": {
                        "max_epochs": 5,
                        "num_nodes": 1,
                        "gpus": 0,
                    },
                    "overfitting": {"enable": False, "params": {}},
                    "checkpoint": {"resume_training": True},
                }
            },
        }
    )
    with patch("nuplan.planning.script.builders.training_builder.build_callbacks", return_value=[]):
        with patch("torch.load", side_effect=AssertionError("torch.load must not be called for .safetensors peek")):
            trainer = build_trainer(cfg)
    assert trainer.max_epochs == 12  # 5 + 7
    assert trainer._resume_from_checkpoint == str(st_path)
    assert isinstance(trainer.loggers[0], pl.TrackioLogger)


def test_wave4_sequential_lr_exact_zero_parity() -> None:
    """PyTorch built-in SequentialLR wrapper matches legacy custom SequentialLR with exact 0.0 step-by-step parity."""
    torch = _require_torch()
    from torch.optim import SGD
    from torch.optim.lr_scheduler import (
        CosineAnnealingLR,
        ExponentialLR,
        LambdaLR,
        MultiStepLR,
        StepLR,
    )
    from torch.optim.lr_scheduler import SequentialLR as TorchSequentialLR

    from nuplan.planning.script.builders.lr_scheduler_builder import build_lr_scheduler, get_warm_up_lr_scheduler_func
    from nuplan.planning.utils.lr_schedulers.sequential_lr_scheduler import SequentialLR

    def _trace_legacy_custom(optimizer: Any, schedulers: List[Any], milestones: List[int], steps: int) -> List[float]:
        """Exact original nuPlan custom SequentialLR step trajectory for reference."""
        ms = list(milestones) + [sys.maxsize]
        last_epoch = 0
        cur_idx = 0
        lrs = [float(optimizer.param_groups[0]["lr"])]
        for _ in range(steps):
            last_epoch += 1
            if last_epoch > ms[cur_idx]:
                cur_idx += 1
            schedulers[cur_idx].step()
            lrs.append(float(optimizer.param_groups[0]["lr"]))
        return lrs

    def _trace_sched(optimizer: Any, sched: Any, steps: int) -> List[float]:
        lrs = [float(optimizer.param_groups[0]["lr"])]
        for _ in range(steps):
            sched.step()
            lrs.append(float(optimizer.param_groups[0]["lr"]))
        return lrs

    base_lr = 1e-3
    warmup_steps = 5
    total_steps = 20
    schedule_factories = [
        ("multistep", lambda o: MultiStepLR(o, milestones=[5, 10], gamma=0.1)),
        ("cosine", lambda o: CosineAnnealingLR(o, T_max=15)),
        ("steplr", lambda o: StepLR(o, step_size=4, gamma=0.5)),
        ("exponential", lambda o: ExponentialLR(o, gamma=0.9)),
    ]

    for name, make_main in schedule_factories:
        # Reference legacy curve (main instantiated before warmup, matching lr_scheduler_builder.py)
        opt_ref = SGD([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
        main_ref = make_main(opt_ref)
        warm_ref = LambdaLR(opt_ref, get_warm_up_lr_scheduler_func(warmup_steps, "linear", final_div_factor=1.0))
        lrs_ref = _trace_legacy_custom(opt_ref, [warm_ref, main_ref], [warmup_steps], total_steps)

        # Wrapper SequentialLR (also tests legacy verbose=False kwarg)
        opt_new = SGD([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
        main_new = make_main(opt_new)
        warm_new = LambdaLR(opt_new, get_warm_up_lr_scheduler_func(warmup_steps, "linear", final_div_factor=1.0))
        sched_new = SequentialLR(opt_new, [warm_new, main_new], [warmup_steps], verbose=False)
        assert isinstance(sched_new, TorchSequentialLR)
        lrs_new = _trace_sched(opt_new, sched_new, total_steps)

        max_diff = max(abs(a - b) for a, b in zip(lrs_ref, lrs_new))
        assert max_diff == 0.0, f"{name}: expected 0.0 exact parity, got {max_diff}"

    # Verify build_lr_scheduler returns PyTorch built-in SequentialLR with 0.0 parity
    opt_cfg = SGD([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
    warm_cfg = OmegaConf.create(
        {
            "_target_": "torch.optim.lr_scheduler.LambdaLR",
            "lr_lambda": {
                "_target_": "nuplan.planning.script.builders.lr_scheduler_builder.get_warm_up_lr_scheduler_func",
                "warm_up_steps": warmup_steps,
                "warm_up_strategy": "linear",
            },
        }
    )
    main_cfg = OmegaConf.create(
        {
            "_target_": "torch.optim.lr_scheduler.MultiStepLR",
            "milestones": [5, 10],
            "gamma": 0.1,
        }
    )
    built = build_lr_scheduler(opt_cfg, lr=base_lr, warm_up_lr_scheduler_cfg=warm_cfg, lr_scheduler_cfg=main_cfg)
    assert isinstance(built["scheduler"], TorchSequentialLR)
    lrs_built = _trace_sched(opt_cfg, built["scheduler"], total_steps)

    opt_check = SGD([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
    main_check = MultiStepLR(opt_check, milestones=[5, 10], gamma=0.1)
    warm_check = LambdaLR(opt_check, get_warm_up_lr_scheduler_func(warmup_steps, "linear", final_div_factor=1.0))
    lrs_check = _trace_legacy_custom(opt_check, [warm_check, main_check], [warmup_steps], total_steps)
    assert max(abs(a - b) for a, b in zip(lrs_built, lrs_check)) == 0.0

    # Verify state_dict / load_state_dict resume mid-schedule matches uninterrupted schedule with 0.0 diff
    opt_full = SGD([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
    sched_full = SequentialLR(
        opt_full,
        [
            LambdaLR(opt_full, get_warm_up_lr_scheduler_func(warmup_steps, "linear", 1.0)),
            CosineAnnealingLR(opt_full, T_max=15),
        ],
        [warmup_steps],
    )
    lrs_full = _trace_sched(opt_full, sched_full, total_steps)

    opt_split = SGD([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
    sched_split = SequentialLR(
        opt_split,
        [
            LambdaLR(opt_split, get_warm_up_lr_scheduler_func(warmup_steps, "linear", 1.0)),
            CosineAnnealingLR(opt_split, T_max=15),
        ],
        [warmup_steps],
    )
    prefix = _trace_sched(opt_split, sched_split, 8)
    saved_opt_state = opt_split.state_dict()
    saved_state = sched_split.state_dict()

    opt_resumed = SGD([torch.nn.Parameter(torch.zeros(1))], lr=base_lr)
    sched_resumed = SequentialLR(
        opt_resumed,
        [
            LambdaLR(opt_resumed, get_warm_up_lr_scheduler_func(warmup_steps, "linear", 1.0)),
            CosineAnnealingLR(opt_resumed, T_max=15),
        ],
        [warmup_steps],
    )
    opt_resumed.load_state_dict(saved_opt_state)
    sched_resumed.load_state_dict(saved_state)
    suffix = []
    for _ in range(total_steps - 8):
        sched_resumed.step()
        suffix.append(float(opt_resumed.param_groups[0]["lr"]))
    assert max(abs(a - b) for a, b in zip(lrs_full, prefix + suffix)) == 0.0
