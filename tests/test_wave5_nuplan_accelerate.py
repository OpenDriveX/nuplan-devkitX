"""Wave 5 unit tests: opt-in [accelerate] backend replacing the dead DDPPlugin stub in torch_trainer."""

from __future__ import annotations

import ast
import json
import os
import pathlib
import socket
import sqlite3
import subprocess
import sys
from typing import Any, List, Tuple
from unittest.mock import patch

import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "nuplan"
_PYPROJECT_PATH = _REPO_ROOT / "pyproject.toml"


def _require_torch_and_accelerate() -> Tuple[Any, Any]:
    torch = pytest.importorskip("torch")
    accelerate = pytest.importorskip("accelerate")
    return torch, accelerate


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_wave5_pyproject_accelerate_extra_and_redlines() -> None:
    """Verify [accelerate] is strictly opt-in, zero init_empty_weights, and zero top-level accelerate imports."""
    import tomllib

    pyproject = tomllib.loads(_PYPROJECT_PATH.read_text(encoding="utf-8"))
    core_deps = pyproject["project"]["dependencies"]
    extras = pyproject["project"]["optional-dependencies"]

    for dep in core_deps:
        assert not dep.lower().startswith("accelerate"), f"accelerate must not be in core deps: {dep}"
    for dep in extras["torch"]:
        assert not dep.lower().startswith("accelerate"), f"accelerate must remain opt-in outside [torch]: {dep}"
    assert "accelerate>=1.16" in extras["accelerate"]

    # Redline: NEVER use init_empty_weights on <5M nuPlan models; zero top-level accelerate import
    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        assert "init_empty_weights" not in text, f"Forbidden init_empty_weights in {py_file}"

    trainer_path = _SRC_ROOT / "planning" / "training" / "modeling" / "torch_trainer.py"
    tree = ast.parse(trainer_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] != "accelerate", f"Top-level accelerate import in {trainer_path.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] != "accelerate", f"Top-level accelerate import in {trainer_path.name}"


def test_wave5_degraded_imports_without_accelerate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default use_accelerate=False works with zero accelerate import; opt-in without accelerate raises ImportError."""
    from nuplan.planning.training.modeling import torch_trainer as pl

    for mod_name in list(sys.modules):
        if mod_name == "accelerate" or mod_name.startswith("accelerate."):
            monkeypatch.setitem(sys.modules, mod_name, None)
    monkeypatch.setitem(sys.modules, "accelerate", None)

    # Default DDPPlugin (use_accelerate=False) never imports accelerate
    default_plugin = pl.plugins.DDPPlugin(find_unused_parameters=False, num_nodes=1)
    assert default_plugin.use_accelerate is False

    # Opt-in paths MUST fail fast with actionable ImportError mentioning nuplan-devkitX[accelerate]
    with pytest.raises(ImportError, match=r"nuplan-devkitX\[accelerate\]"):
        pl.Trainer(use_accelerate=True, logger=False)
    with pytest.raises(ImportError, match=r"nuplan-devkitX\[accelerate\]"):
        pl.Trainer(plugins=pl.DDPPlugin(use_accelerate=True), logger=False)
    with pytest.raises(ImportError, match=r"nuplan-devkitX\[accelerate\]"):
        pl.Trainer(plugins=[pl.AcceleratePlugin()], logger=False)

    # When torch is installed, default Trainer(use_accelerate=False) runs end-to-end with accelerate blocked
    if pl.torch is not None:
        torch = pl.torch

        class TinyModel(pl.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.lin = torch.nn.Linear(4, 1)

            def forward(self, x: Any) -> Any:
                return self.lin(x)

            def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
                x, y = batch
                return torch.nn.functional.mse_loss(self(x), y)

            def configure_optimizers(self) -> Any:
                return torch.optim.SGD(self.parameters(), lr=0.05)

        x = torch.randn(4, 4)
        y = torch.randn(4, 1)
        trainer = pl.Trainer(max_epochs=1, plugins=[default_plugin], logger=False)
        assert trainer.use_accelerate is False
        trainer.fit(TinyModel(), train_dataloaders=[(x, y)])
        assert trainer.accelerator is None


def test_wave5_accelerate_fp32_zero_parity_ddp_plugin_and_sequential_lr() -> None:
    """Opt-in Accelerate achieves 0.0 FP32 parity, activates DDPPlugin, and preserves epoch SequentialLR."""
    torch, _ = _require_torch_and_accelerate()
    from torch.optim.lr_scheduler import LambdaLR, MultiStepLR

    from nuplan.planning.script.builders.lr_scheduler_builder import get_warm_up_lr_scheduler_func
    from nuplan.planning.training.modeling import torch_trainer as pl
    from nuplan.planning.utils.lr_schedulers.sequential_lr_scheduler import SequentialLR

    class ParityModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Linear(6, 12), torch.nn.ReLU(), torch.nn.Linear(12, 2))
            self.step_losses: List[float] = []
            self.epoch_lrs: List[float] = []

        def forward(self, features: dict[str, Any]) -> dict[str, Any]:
            return {"pred": self.net(features["x"])}

        def training_step(self, batch: Tuple[dict[str, Any], dict[str, Any], List[str]], batch_idx: int) -> Any:
            features, targets, scenarios = batch
            assert isinstance(scenarios, list) and all(isinstance(s, str) for s in scenarios)
            pred = self(features)["pred"]
            loss = torch.nn.functional.mse_loss(pred, targets["y"])
            self.step_losses.append(float(loss.detach().item()))
            self.log("loss/train", loss)
            return loss

        def configure_optimizers(self) -> Any:
            opt = torch.optim.SGD(self.parameters(), lr=0.05, momentum=0.9)
            main_sched = MultiStepLR(opt, milestones=[2], gamma=0.5)
            warm_sched = LambdaLR(opt, get_warm_up_lr_scheduler_func(2, "linear", final_div_factor=1.0))
            seq = SequentialLR(opt, [warm_sched, main_sched], milestones=[2])
            return {"optimizer": opt, "lr_scheduler": {"scheduler": seq, "interval": "epoch"}}

    class InspectAccelerateCallback(pl.Callback):
        def __init__(self) -> None:
            self.seen_ddp_find_unused: bool | None = None
            self.seen_sync_trace: List[bool] = []
            self.epoch_lrs: List[float] = []

        def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            if trainer.accelerator is not None:
                self.seen_ddp_find_unused = bool(trainer.accelerator.ddp_handler.find_unused_parameters)

        def on_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            if trainer.accelerator is not None:
                self.seen_sync_trace.append(bool(trainer.accelerator.sync_gradients))

        def on_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            self.epoch_lrs.append(float(trainer.optimizers[0].param_groups[0]["lr"]))

    torch.manual_seed(17)
    batches = [
        ({"x": torch.randn(4, 6)}, {"y": torch.randn(4, 2)}, [f"scen_{i}_{j}" for j in range(4)])
        for i in range(4)
    ]

    torch.manual_seed(42)
    m_base = ParityModel()
    init_sd = {k: v.detach().clone() for k, v in m_base.state_dict().items()}

    m_acc = ParityModel()
    m_acc.load_state_dict(init_sd, strict=True)

    cb_base = InspectAccelerateCallback()
    t_base = pl.Trainer(
        max_epochs=3,
        accumulate_grad_batches=2,
        gradient_clip_val=1.0,
        callbacks=[cb_base, pl.LearningRateMonitor(logging_interval="step")],
        logger=False,
    )
    t_base.fit(m_base, train_dataloaders=batches)

    cb_acc = InspectAccelerateCallback()
    ddp_plugin = pl.DDPPlugin(find_unused_parameters=True, use_accelerate=True)
    t_acc = pl.Trainer(
        max_epochs=3,
        accumulate_grad_batches=2,
        gradient_clip_val=1.0,
        plugins=[ddp_plugin],
        callbacks=[cb_acc, pl.LearningRateMonitor(logging_interval="step")],
        logger=False,
    )
    t_acc.fit(m_acc, train_dataloaders=batches)

    assert cb_acc.seen_ddp_find_unused is True
    assert cb_acc.seen_sync_trace == [False, True, False, True] * 3
    assert "lr-SGD" in t_acc.logged_metrics
    assert t_acc.accelerator is None  # cleaned up in finally

    # Exact 0.0 FP32 loss, LR, and parameter parity
    assert len(m_base.step_losses) == len(m_acc.step_losses) == 12
    assert max(abs(a - b) for a, b in zip(m_base.step_losses, m_acc.step_losses)) == 0.0
    assert max(abs(a - b) for a, b in zip(cb_base.epoch_lrs, cb_acc.epoch_lrs)) == 0.0
    for k, ref_t in m_base.state_dict().items():
        assert torch.equal(ref_t, m_acc.state_dict()[k]), f"Param diff on {k}"

    # Verify AcceleratePlugin shorthand activates Accelerate identically
    m_plugin = ParityModel()
    m_plugin.load_state_dict(init_sd, strict=True)
    t_plugin = pl.Trainer(
        max_epochs=3,
        accumulate_grad_batches=2,
        gradient_clip_val=1.0,
        plugins=pl.AcceleratePlugin(find_unused_parameters=False),
        logger=False,
    )
    t_plugin.fit(m_plugin, train_dataloaders=batches)
    assert max(abs(a - b) for a, b in zip(m_base.step_losses, m_plugin.step_losses)) == 0.0
    for k, ref_t in m_base.state_dict().items():
        assert torch.equal(ref_t, m_plugin.state_dict()[k])


def test_wave5_accelerate_save_load_state_rng_resume_determinism(tmp_path: pathlib.Path) -> None:
    """save_state/load_state restores model, optimizer, SequentialLR, and RNG state with 0.0 resume diff."""
    torch, _ = _require_torch_and_accelerate()
    from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

    from nuplan.planning.script.builders.lr_scheduler_builder import get_warm_up_lr_scheduler_func
    from nuplan.planning.training.modeling import torch_trainer as pl
    from nuplan.planning.utils.lr_schedulers.sequential_lr_scheduler import SequentialLR

    class StochasticModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 2)
            self.seen_epochs: List[int] = []
            self.epoch_losses: dict[int, List[float]] = {}

        def forward(self, x: Any) -> Any:
            # Deliberately draw unseeded RNG noise during training to verify RNG checkpoint restore
            noise = torch.randn_like(x) * 0.1
            return self.lin(x + noise)

        def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.epoch_losses.setdefault(self.current_epoch, []).append(float(loss.detach().item()))
            return loss

        def configure_optimizers(self) -> Any:
            opt = torch.optim.AdamW(self.parameters(), lr=0.05)
            main_sched = CosineAnnealingLR(opt, T_max=4)
            warm_sched = LambdaLR(opt, get_warm_up_lr_scheduler_func(1, "linear", 1.0))
            seq = SequentialLR(opt, [warm_sched, main_sched], milestones=[1])
            return {"optimizer": opt, "lr_scheduler": {"scheduler": seq, "interval": "epoch"}}

    state_dir = tmp_path / "accel_state_ep0"

    class SaveAfterEpoch0(pl.Callback):
        def on_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            pl_module.seen_epochs.append(trainer.current_epoch)  # type: ignore[attr-defined]

        def on_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            if trainer.current_epoch == 0:
                trainer.save_state(state_dir, safe_serialization=True)

    torch.manual_seed(99)
    batches = [(torch.randn(4, 4), torch.randn(4, 2)) for _ in range(3)]

    torch.manual_seed(7)
    m_full = StochasticModel()
    init_sd = {k: v.detach().clone() for k, v in m_full.state_dict().items()}

    torch.manual_seed(2026)
    t_full = pl.Trainer(
        max_epochs=2,
        use_accelerate=True,
        callbacks=[SaveAfterEpoch0()],
        logger=False,
    )
    t_full.fit(m_full, train_dataloaders=batches)
    assert m_full.seen_epochs == [0, 1]
    assert (state_dir / "trainer_meta.json").is_file()
    assert (state_dir / "model.safetensors").is_file()
    assert (state_dir / "random_states_0.pkl").is_file()

    # Perturb global RNG before resuming so only loaded RNG state can reproduce epoch 1
    torch.manual_seed(999999)
    m_resumed = StochasticModel()
    m_resumed.load_state_dict(init_sd, strict=True)

    class RecordEpoch(pl.Callback):
        def on_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            pl_module.seen_epochs.append(trainer.current_epoch)  # type: ignore[attr-defined]

    t_resumed = pl.Trainer(
        max_epochs=2,
        use_accelerate=True,
        resume_from_checkpoint=str(state_dir),
        callbacks=[RecordEpoch()],
        logger=False,
    )
    t_resumed.fit(m_resumed, train_dataloaders=batches)

    assert m_resumed.seen_epochs == [1]
    assert m_resumed.epoch_losses[1] == m_full.epoch_losses[1]
    for k, ref_t in m_full.state_dict().items():
        assert torch.equal(ref_t, m_resumed.state_dict()[k]), f"Resume param diff on {k}"


def test_wave5_accelerate_2rank_gloo_ddp_no_sync_trackio_and_teardown(tmp_path: pathlib.Path) -> None:
    """Real 2-rank CPU gloo DDP verifies no_sync(), cross_rank_diff==0.0, single rank-0 Trackio, and teardown order."""
    _require_torch_and_accelerate()
    pytest.importorskip("trackio")

    port = _find_free_port()
    out_dir = tmp_path / "ddp_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    trackio_dir = tmp_path / "ddp_trackio"
    state_dir = tmp_path / "ddp_state"

    worker_script = tmp_path / "run_ddp_worker.py"
    worker_script.write_text(
        """
import json
import os
import pathlib
import sys
import torch
from nuplan.planning.training.modeling import torch_trainer as pl

rank = int(os.environ["RANK"])
out_dir = pathlib.Path(sys.argv[1])
trackio_dir = pathlib.Path(sys.argv[2])
state_dir = pathlib.Path(sys.argv[3])

class DdpToyModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2))

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = torch.nn.functional.mse_loss(self(x), y)
        self.log("loss/train", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

sync_trace = []
lifecycle_events = []
dist_type = None
num_procs = None
sigterm_val = None

class AuditCallback(pl.Callback):
    def on_fit_start(self, trainer, pl_module):
        global dist_type, num_procs, sigterm_val
        accel = trainer.accelerator
        dist_type = str(accel.distributed_type)
        num_procs = int(accel.num_processes)
        sigterm_val = os.environ.get("TRACKIO_HANDLE_SIGTERM")
        orig_wait = accel.wait_for_everyone
        orig_end = accel.end_training
        def wrapped_wait(*a, **kw):
            lifecycle_events.append("wait_for_everyone")
            return orig_wait(*a, **kw)
        def wrapped_end(*a, **kw):
            lifecycle_events.append("end_training")
            return orig_end(*a, **kw)
        accel.wait_for_everyone = wrapped_wait
        accel.end_training = wrapped_end

    def on_batch_end(self, trainer, pl_module):
        sync_trace.append(bool(trainer.accelerator.sync_gradients))

    def on_epoch_end(self, trainer, pl_module):
        trainer.save_state(state_dir, safe_serialization=True)

# Identical initial weights across ranks, DIFFERENT data per rank (so only real DDP sync keeps params identical!)
torch.manual_seed(42)
model = DdpToyModel()

torch.manual_seed(100 + rank)
batches = [(torch.randn(4, 4), torch.randn(4, 2)) for _ in range(4)]

trk_logger = pl.TrackioLogger(
    save_dir=out_dir / f"rank_{rank}",
    name="ddp_run",
    project="ddp_w5_proj",
    trackio_dir=trackio_dir / f"rank_{rank}_dir",
)

trainer = pl.Trainer(
    max_epochs=1,
    accumulate_grad_batches=2,
    plugins=[pl.DDPPlugin(find_unused_parameters=False, use_accelerate=True)],
    callbacks=[AuditCallback()],
    logger=[trk_logger],
)
trainer.fit(model, train_dataloaders=batches)

flat_params = torch.cat([p.detach().cpu().reshape(-1) for p in model.parameters()]).tolist()
result = {
    "rank": rank,
    "distributed_type": dist_type,
    "num_processes": num_procs,
    "sync_trace": sync_trace,
    "sigterm_val": sigterm_val,
    "lifecycle_events": lifecycle_events,
    "logger_enabled": bool(trk_logger.enabled),
    "logger_initialized_after_fit": bool(trk_logger._trackio_initialized),
    "flat_params": flat_params,
}
(out_dir / f"rank_{rank}.json").write_text(json.dumps(result), encoding="utf-8")
""",
        encoding="utf-8",
    )

    base_env = os.environ.copy()
    base_env.update(
        {
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(_REPO_ROOT / "src"),
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": "2",
            "LOCAL_WORLD_SIZE": "2",
            "OMP_NUM_THREADS": "1",
        }
    )
    base_env.pop("TRACKIO_HANDLE_SIGTERM", None)
    base_env.pop("TRACKIO_DIR", None)

    procs = []
    for r in (0, 1):
        env_r = dict(base_env)
        env_r["RANK"] = str(r)
        env_r["LOCAL_RANK"] = str(r)
        procs.append(
            subprocess.Popen(
                [sys.executable, str(worker_script), str(out_dir), str(trackio_dir), str(state_dir)],
                env=env_r,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )

    outputs = []
    for p in procs:
        stdout, stderr = p.communicate(timeout=90)
        outputs.append((p.returncode, stdout, stderr))

    for r, (rc, stdout, stderr) in enumerate(outputs):
        assert rc == 0, f"DDP rank {r} failed (rc={rc}):\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"

    r0 = json.loads((out_dir / "rank_0.json").read_text(encoding="utf-8"))
    r1 = json.loads((out_dir / "rank_1.json").read_text(encoding="utf-8"))

    for res in (r0, r1):
        assert "MULTI_CPU" in res["distributed_type"]
        assert res["num_processes"] == 2
        assert res["sync_trace"] == [False, True, False, True]
        assert res["sigterm_val"] == "0"
        assert res["logger_initialized_after_fit"] is False
        # Verify wait_for_everyone() was invoked strictly BEFORE end_training()
        ev = res["lifecycle_events"]
        assert "wait_for_everyone" in ev and "end_training" in ev
        end_idx = ev.index("end_training")
        assert any(idx < end_idx for idx, name in enumerate(ev) if name == "wait_for_everyone")

    # Cross-rank parameter parity MUST be exact 0.0 despite rank-divergent input batches
    cross_rank_diff = max(abs(a - b) for a, b in zip(r0["flat_params"], r1["flat_params"]))
    assert cross_rank_diff == 0.0, f"Expected cross_rank_param_max_diff == 0.0, got {cross_rank_diff}"

    # Single rank-0 Trackio writer: rank 0 wrote SQLite DB; rank 1 wrote nothing
    assert r0["logger_enabled"] is True
    assert r1["logger_enabled"] is False
    db0 = trackio_dir / "rank_0_dir" / "ddp_w5_proj.db"
    assert db0.exists()
    assert not (trackio_dir / "rank_1_dir").exists()
    with sqlite3.connect(db0) as conn:
        rows0 = conn.execute("SELECT COUNT(*) FROM metrics").fetchone()[0]
    assert rows0 > 0
    assert (state_dir / "trainer_meta.json").is_file()


def test_wave5_training_builder_forwards_use_accelerate_flag(tmp_path: pathlib.Path) -> None:
    """training_builder.build_trainer keeps use_accelerate=False by default and forwards explicit opt-in."""
    _require_torch_and_accelerate()
    from omegaconf import OmegaConf

    from nuplan.planning.script.builders.training_builder import build_trainer
    from nuplan.planning.training.modeling import torch_trainer as pl

    def _make_cfg(use_accel: bool | None) -> Any:
        params: dict[str, Any] = {"max_epochs": 1, "num_nodes": 1, "gpus": 0}
        if use_accel is not None:
            params["use_accelerate"] = use_accel
        return OmegaConf.create(
            {
                "group": str(tmp_path / "logs"),
                "experiment": "w5_accel_builder",
                "output_dir": str(tmp_path / "out"),
                "date_format": "%Y.%m.%d.%H.%M.%S",
                "callbacks": {},
                "lightning": {
                    "trainer": {
                        "params": params,
                        "overfitting": {"enable": False, "params": {}},
                        "checkpoint": {"resume_training": False},
                    }
                },
            }
        )

    with patch("nuplan.planning.script.builders.training_builder.build_callbacks", return_value=[]):
        t_default = build_trainer(_make_cfg(None))
        assert t_default.use_accelerate is False
        assert isinstance(t_default.plugins[0], pl.DDPPlugin)
        assert t_default.plugins[0].use_accelerate is False

        t_optin = build_trainer(_make_cfg(True))
        assert t_optin.use_accelerate is True
        assert isinstance(t_optin.plugins[0], pl.DDPPlugin)
        assert t_optin.plugins[0].use_accelerate is True
