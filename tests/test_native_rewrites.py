"""Regression tests for native stdlib/PyTorch rewrites (SQLite ORM, bundled SQLite, Trainer, S3, CLI, LRU)."""

from __future__ import annotations

import gzip
import importlib
import importlib.metadata as importlib_metadata
import io
import os
import pickle
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest

from nuplan._fast.geometry_cpp import get_fast_sim_cpp
from nuplan.common.utils.distributed_scenario_filter import DistributedScenarioFilter
from nuplan.common.utils.seed import seed_everything
from nuplan.database.common.sqlite_orm import create_engine, func, sessionmaker
from nuplan.database.nuplan_db.nuplan_scenario_queries import (
    get_ego_state_for_lidarpc_token_from_db,
    get_tracked_objects_for_lidarpc_token_from_db,
    get_traffic_light_status_for_lidarpc_token_from_db,
)
from nuplan.database.nuplan_db_orm.database_utils import list_categories, unique_scenario_tags
from nuplan.database.nuplan_db_orm.ego_pose import EgoPose
from nuplan.database.nuplan_db_orm.lidar_box import LidarBox
from nuplan.database.nuplan_db_orm.lidar_pc import LidarPc
from nuplan.database.nuplan_db_orm.log import Log
from nuplan.database.nuplan_db_orm.models import Base
from nuplan.database.nuplan_db_orm.nuplandb import NuPlanDB
from nuplan.planning.training.experiments.cache_metadata_entry import CacheMetadataEntry, save_cache_metadata


def _build_synthetic_nuplan_db(db_path: Path, n_frames: int = 20, boxes_per_frame: int = 4) -> List[str]:
    """Create a realistic nuPlan .db file covering all core tables and relationships."""
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE log (
            token BLOB PRIMARY KEY, vehicle_name TEXT, date TEXT, timestamp INTEGER,
            logfile TEXT, location TEXT, map_version TEXT
        );
        CREATE TABLE lidar (
            token BLOB PRIMARY KEY, log_token BLOB, channel TEXT,
            model TEXT, translation BLOB, rotation BLOB
        );
        CREATE TABLE camera (
            token BLOB PRIMARY KEY, log_token BLOB, channel TEXT,
            model TEXT, translation BLOB, rotation BLOB, intrinsic BLOB,
            distortion BLOB, width INTEGER, height INTEGER
        );
        CREATE TABLE ego_pose (
            token BLOB PRIMARY KEY, timestamp INTEGER,
            x REAL, y REAL, z REAL, qw REAL, qx REAL, qy REAL, qz REAL,
            vx REAL, vy REAL, vz REAL, acceleration_x REAL, acceleration_y REAL, acceleration_z REAL,
            angular_rate_x REAL, angular_rate_y REAL, angular_rate_z REAL, epsg INTEGER, log_token BLOB
        );
        CREATE TABLE scene (
            token BLOB PRIMARY KEY, log_token BLOB, name TEXT, goal_ego_pose_token BLOB, roadblock_ids TEXT
        );
        CREATE TABLE lidar_pc (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, lidar_token BLOB, scene_token BLOB,
            filename TEXT, timestamp INTEGER
        );
        CREATE TABLE image (
            token BLOB PRIMARY KEY, next_token BLOB, prev_token BLOB,
            ego_pose_token BLOB, camera_token BLOB, filename_jpg TEXT, timestamp INTEGER
        );
        CREATE TABLE category (token BLOB PRIMARY KEY, name TEXT, description TEXT);
        CREATE TABLE track (
            token BLOB PRIMARY KEY, category_token BLOB,
            width REAL, length REAL, height REAL, confidence REAL
        );
        CREATE TABLE lidar_box (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, track_token BLOB,
            next_token BLOB, prev_token BLOB,
            x REAL, y REAL, z REAL, width REAL, length REAL, height REAL,
            vx REAL, vy REAL, vz REAL, yaw REAL, confidence REAL
        );
        CREATE TABLE scenario_tag (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, type TEXT, agent_track_token BLOB
        );
        CREATE TABLE traffic_light_status (
            token BLOB PRIMARY KEY, lidar_pc_token BLOB, lane_connector_id INTEGER, status TEXT
        );
        """
    )

    def tok(i: int) -> bytes:
        return i.to_bytes(8, "big")

    log_tok = tok(1)
    lidar_tok = tok(2)
    scene_tok = tok(3)
    cat_veh = tok(10)
    cat_ped = tok(11)
    cur.execute("INSERT INTO log VALUES (?,?,?,?,?,?,?)", (log_tok, "veh-01", "2026-01-01", 1000, "test_log", "sg-one-north", "us-nv-las-vegas-strip"))
    cur.execute("INSERT INTO lidar VALUES (?,?,?,?,?,?)", (lidar_tok, log_tok, "MergedPointCloud", "velodyne", pickle.dumps([0.0, 0.0, 0.0]), pickle.dumps([1.0, 0.0, 0.0, 0.0])))
    cur.execute("INSERT INTO category VALUES (?,?,?)", (cat_veh, "vehicle", "car"))
    cur.execute("INSERT INTO category VALUES (?,?,?)", (cat_ped, "pedestrian", "person"))

    track_toks = [tok(100 + j) for j in range(boxes_per_frame)]
    for j, tt in enumerate(track_toks):
        ct = cat_veh if j % 2 == 0 else cat_ped
        cur.execute("INSERT INTO track VALUES (?,?,?,?,?,?)", (tt, ct, 2.0, 4.5, 1.6, 1.0))

    pc_toks = [tok(1000 + i) for i in range(n_frames)]
    ep_toks = [tok(2000 + i) for i in range(n_frames)]
    cur.execute("INSERT INTO scene VALUES (?,?,?,?,?)", (scene_tok, log_tok, "scene_0", ep_toks[-1], "1 2 3"))

    for i in range(n_frames):
        ts = 1_600_000_000_000_000 + i * 50_000
        cur.execute(
            "INSERT INTO ego_pose VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (ep_toks[i], ts, float(i * 0.5), float(i * 0.1), 0.0, 1.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.01, 32611, log_tok),
        )
        prev_t = pc_toks[i - 1] if i > 0 else None
        next_t = pc_toks[i + 1] if i + 1 < n_frames else None
        cur.execute(
            "INSERT INTO lidar_pc VALUES (?,?,?,?,?,?,?,?)",
            (pc_toks[i], next_t, prev_t, ep_toks[i], lidar_tok, scene_tok, f"f_{i}.pcd", ts),
        )
        for j in range(boxes_per_frame):
            bt = tok(10_000 + i * 100 + j)
            b_prev = tok(10_000 + (i - 1) * 100 + j) if i > 0 else None
            b_next = tok(10_000 + (i + 1) * 100 + j) if i + 1 < n_frames else None
            cur.execute(
                "INSERT INTO lidar_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (bt, pc_toks[i], track_toks[j], b_next, b_prev, float(i + j * 5.0), float(j * 2.0), 0.5, 2.0, 4.5, 1.6, 5.0, 0.1, 0.0, 0.05, 0.99),
            )
        if i % 5 == 0:
            cur.execute("INSERT INTO scenario_tag VALUES (?,?,?,?)", (tok(50_000 + i), pc_toks[i], "following_lane" if i % 10 == 0 else "near_pedestrian", track_toks[0]))
        cur.execute("INSERT INTO traffic_light_status VALUES (?,?,?,?)", (tok(60_000 + i), pc_toks[i], 42 + (i % 3), "green" if i % 2 == 0 else "red"))

    conn.commit()
    conn.close()
    return [t.hex() for t in pc_toks]


def test_native_sqlite_orm_full_read_write_and_lru(tmp_path: Path) -> None:
    """Verify native sqlite3 ORM replaces SQLAlchemy & cachetools with full query/relationship/LRU parity."""
    db_path = tmp_path / "synthetic_log.db"
    pc_hex_tokens = _build_synthetic_nuplan_db(db_path, n_frames=12, boxes_per_frame=4)

    db = NuPlanDB(data_root=str(tmp_path), load_path=str(db_path), maps_db=None)
    assert len(db.lidar_pc) == 12
    assert len(db.lidar_box) == 48
    assert db.log.vehicle_name == "veh-01"
    assert db.lidar_pc[0].token == pc_hex_tokens[0]
    assert db.lidar_pc[-1].token == pc_hex_tokens[-1]
    assert [pc.token for pc in db.lidar_pc[2:5]] == pc_hex_tokens[2:5]

    pc5 = db.lidar_pc.select_one(token=pc_hex_tokens[5])
    assert pc5 is not None
    assert pc5.prev.token == pc_hex_tokens[4]
    assert pc5.next.token == pc_hex_tokens[6]
    assert pc5.ego_pose.x == pytest.approx(2.5)
    assert pc5.scene.name == "scene_0"
    assert len(pc5.lidar_boxes) == 4

    # Exercise LidarBox.prev / next stdlib OrderedDict LRU cache
    box = pc5.lidar_boxes[0]
    assert box.category.name in ("vehicle", "pedestrian")
    assert box.prev is not None and box.next is not None
    assert box.prev.lidar_pc_token == pc_hex_tokens[4]
    assert box.next.lidar_pc_token == pc_hex_tokens[6]
    # Second call hits LRU cache and yields exact same neighbor
    assert box.prev.token == box.prev.token
    assert box.next.token == box.next.token

    # Test ORM query expressions, joins, func.abs, ordering, distinct, count, yield_per
    list_categories(db)
    assert {c.name for c in db.category} == {"vehicle", "pedestrian"}
    tags = set(unique_scenario_tags(db))
    assert tags == {"following_lane", "near_pedestrian"}

    closest = (
        db.session.query(LidarPc)
        .order_by(func.abs(LidarPc.timestamp - (1_600_000_000_000_000 + 3 * 50_000)))
        .first()
    )
    assert closest is not None and closest.token == pc_hex_tokens[3]

    joined_count = (
        db.session.query(LidarBox)
        .join(LidarPc, LidarBox.lidar_pc_token == LidarPc.token)
        .filter(LidarPc.timestamp >= 1_600_000_000_000_000 + 6 * 50_000)
        .count()
    )
    assert joined_count == 6 * 4
    yielded = list(db.session.query(EgoPose).yield_per(5))
    assert len(yielded) == 12
    db.remove_ref()

    # Test read-write create_all + add + commit roundtrip
    rw_db = tmp_path / "rw_roundtrip.db"
    engine = create_engine(f"sqlite:///{rw_db}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    sess = Session()
    sess.add(Log(token="00000000000000ff", vehicle_name="rw-car", date="2026-12-10", timestamp=42, logfile="rw", location="lv", map_version="v1"))
    sess.commit()
    fetched = sess.query(Log).filter_by(vehicle_name="rw-car").one()
    assert fetched.token == "00000000000000ff"
    assert fetched.timestamp == 42
    sess.close()
    engine.dispose()


def test_bundled_sqlite_355_bridge_version_parity_and_symbol_isolation(tmp_path: Path) -> None:
    """Verify C++20 sqlite_bridge embeds official SQLite >= 3.55.0 with zero symbol leak and exact query parity."""
    cpp = get_fast_sim_cpp()
    if cpp is None:
        pytest.skip("C++ extension unavailable")

    assert cpp.sqlite_bridge_available() is True
    ver_str = cpp.sqlite_bridge_version()
    ver_tuple = tuple(int(p) for p in ver_str.split(".")[:3])
    assert ver_tuple >= (3, 55, 0), f"Expected bundled SQLite >= 3.55.0, got {ver_str}"

    # Verify symbol isolation and absence of system libsqlite3 dynamic link
    so_path = Path(cpp.__file__).resolve()
    if sys.platform.startswith("linux") and shutil.which("ldd"):
        ldd_out = subprocess.check_output(["ldd", str(so_path)], text=True)
        assert "libsqlite3" not in ldd_out, f"Unexpected dynamic link to system libsqlite3:\n{ldd_out}"
    elif sys.platform == "darwin" and shutil.which("otool"):
        otool_out = subprocess.check_output(["otool", "-L", str(so_path)], text=True)
        assert "libsqlite3" not in otool_out, f"Unexpected dynamic link to system libsqlite3:\n{otool_out}"
    if shutil.which("nm"):
        if sys.platform.startswith("linux"):
            nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
            leaked = [line for line in nm_out.splitlines() if " sqlite3_" in line]
            assert leaked == [], f"Bundled sqlite3 symbols leaked into dynamic symbol table: {leaked[:10]}"
        elif sys.platform == "darwin":
            nm_out = subprocess.check_output(["nm", "-gU", str(so_path)], text=True)
            leaked = [line for line in nm_out.splitlines() if " _sqlite3_" in line]
            assert leaked == [], f"Bundled sqlite3 symbols leaked into dynamic symbol table: {leaked[:10]}"

    # Parity & concurrent coexistence test with Python stdlib sqlite3
    db_path = tmp_path / "bridge_parity.db"
    pc_tokens = _build_synthetic_nuplan_db(db_path, n_frames=16, boxes_per_frame=5)

    # Open a Python stdlib sqlite3 connection concurrently while C++ bundled SQLite reads the same DB
    from nuplan._fast.sqlite import (
        clear_ro_connection_caches,
        fetch_raw_tracked_objects_store_from_db,
        get_ego_states_for_lidarpc_tokens_from_db,
        get_parsed_tracked_objects_direct_from_db,
        get_timestamps_for_lidarpc_tokens_from_db,
        get_traffic_light_status_for_lidarpc_tokens_from_db,
        materialize_tracked_objects_from_store,
    )

    py_conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        clear_ro_connection_caches()
        ts_map = get_timestamps_for_lidarpc_tokens_from_db(str(db_path), pc_tokens)
        py_egos = [get_ego_state_for_lidarpc_token_from_db(str(db_path), t) for t in pc_tokens]
        ego_map = get_ego_states_for_lidarpc_tokens_from_db(str(db_path), pc_tokens)
        for i, tok in enumerate(pc_tokens):
            assert ts_map[tok] == py_egos[i].time_point.time_us
            assert ego_map[tok].rear_axle.x == pytest.approx(py_egos[i].rear_axle.x)

        # Direct C++20 bundled SQLite 3.55.0 bulk TrackedObject reader
        direct_objs = get_parsed_tracked_objects_direct_from_db(str(db_path), pc_tokens)
        assert direct_objs is not None and len(direct_objs) == len(pc_tokens)

        # Raw C++20 bundled SQLite 3.55.0 PyCapsule store + on-demand materialization
        raw_store = fetch_raw_tracked_objects_store_from_db(str(db_path), pc_tokens)
        assert raw_store is not None
        for i, tok in enumerate(pc_tokens):
            py_objs = list(get_tracked_objects_for_lidarpc_token_from_db(str(db_path), tok))
            mat_objs = materialize_tracked_objects_from_store(raw_store, tok)
            assert mat_objs is not None
            assert len(direct_objs[tok]) == len(mat_objs) == len(py_objs) == 5
            assert sorted(o.center.x for o in direct_objs[tok]) == pytest.approx(sorted(o.center.x for o in py_objs))

        tl_map = get_traffic_light_status_for_lidarpc_tokens_from_db(str(db_path), pc_tokens)
        for tok in pc_tokens:
            py_tls = list(get_traffic_light_status_for_lidarpc_token_from_db(str(db_path), tok))
            assert len(tl_map[tok]) == len(py_tls) == 1

        # Verify Python sqlite3 connection remains completely healthy
        assert py_conn.execute("SELECT COUNT(*) FROM lidar_pc").fetchone()[0] == 16
    finally:
        py_conn.close()
        clear_ro_connection_caches()


def test_seed_everything_and_trainer_non_torch_imports(tmp_path: Path) -> None:
    """Verify seed_everything and callback/logger classes work without pytorch_lightning."""
    s1 = seed_everything(1234, workers=True)
    assert s1 == 1234
    assert os.environ["PL_GLOBAL_SEED"] == "1234"
    assert os.environ["PL_SEED_WORKERS"] == "1"
    r1 = (random.random(), float(np.random.rand()))

    seed_everything(1234, workers=True)
    r2 = (random.random(), float(np.random.rand()))
    assert r1 == r2

    from nuplan.planning.training.callbacks.profile_callback import ProfileCallback
    from nuplan.planning.training.modeling import torch_trainer as pl

    assert issubclass(ProfileCallback, pl.Callback)
    assert hasattr(pl.callbacks, "ModelCheckpoint")
    assert hasattr(pl.callbacks, "LearningRateMonitor")
    assert hasattr(pl.callbacks, "GPUStatsMonitor")
    assert hasattr(pl.loggers, "TensorBoardLogger")
    assert hasattr(pl.plugins, "DDPPlugin")

    prof = ProfileCallback(output_dir=tmp_path)
    prof.start_profiler("unit")
    prof.save_profiler("unit_out")
    assert (tmp_path / "profiling" / "unit_out.html").exists()

    # Verify Hydra YAML target points to torch_trainer.LearningRateMonitor
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    import nuplan

    yaml_path = (
        Path(nuplan.__file__).resolve().parent
        / "planning/script/config/training/callbacks/learning_rate_monitor_callback.yaml"
    )
    cfg = OmegaConf.load(yaml_path)
    cb = instantiate(cfg.learning_rate_monitor_callback)
    assert isinstance(cb, pl.LearningRateMonitor)


def test_pure_pytorch_trainer_end_to_end_if_torch_available(tmp_path: Path) -> None:
    """Exercise pure-PyTorch Trainer fit/validate/test/checkpoint/load_from_checkpoint when torch is installed."""
    torch = pytest.importorskip("torch")
    from nuplan.planning.training.modeling import torch_trainer as pl

    class ToyModel(pl.LightningModule):
        def __init__(self, in_dim: int = 4, lr: float = 0.05) -> None:
            super().__init__()
            self.save_hyperparameters()
            self.linear = torch.nn.Linear(in_dim, 1)
            self.lr = lr

        def forward(self, x: Any) -> Any:
            return self.linear(x)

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

        def test_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
            x, y = batch
            loss = torch.nn.functional.mse_loss(self(x), y)
            self.log("loss/test", loss)
            return loss

        def configure_optimizers(self) -> Any:
            opt = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "epoch"}}

    seed_everything(7)
    x = torch.randn(16, 4)
    w_true = torch.tensor([[1.0], [-2.0], [0.5], [0.25]])
    y = x @ w_true
    ds = torch.utils.data.TensorDataset(x, y)
    train_loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)
    val_loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)

    ckpt_dir = tmp_path / "ckpts"
    ckpt_cb = pl.ModelCheckpoint(dirpath=str(ckpt_dir), monitor="loss/val", save_top_k=1, save_last=True, mode="min")
    lr_cb = pl.LearningRateMonitor(logging_interval="step", log_momentum=True)
    tb_logger = pl.TensorBoardLogger(save_dir=str(tmp_path), name="exp", version="0")

    model = ToyModel(in_dim=4, lr=0.1)
    initial_loss = float(torch.nn.functional.mse_loss(model(x), y).item())

    trainer = pl.Trainer(
        max_epochs=3,
        callbacks=[ckpt_cb, lr_cb],
        logger=[tb_logger],
        gradient_clip_val=1.0,
    )
    trainer.fit(model=model, train_dataloaders=train_loader, val_dataloaders=val_loader)
    final_loss = float(torch.nn.functional.mse_loss(model(x), y).item())
    assert final_loss < initial_loss
    assert (ckpt_dir / "last.ckpt").exists()
    assert ckpt_cb.best_model_path and Path(ckpt_cb.best_model_path).exists()
    assert "lr-SGD" in trainer.logged_metrics
    assert "lr-SGD-momentum" in trainer.logged_metrics

    val_res = trainer.validate(model=model, dataloaders=val_loader)
    test_res = trainer.test(model=model, dataloaders=val_loader)
    assert "loss/val" in val_res[0] and "loss/test" in test_res[0]

    reloaded = ToyModel.load_from_checkpoint(ckpt_cb.best_model_path)
    assert torch.allclose(reloaded(x), model(x))


def test_feature_cache_s3_gzip_pickle_without_joblib() -> None:
    """Verify FeatureCacheS3 uses stdlib gzip+pickle cleanly with joblib unavailable."""
    from nuplan.planning.training.preprocessing.utils.feature_cache import FeatureCacheS3

    class DummyFeature:
        def __init__(self, payload: Dict[str, Any]) -> None:
            self.payload = payload

        def serialize(self) -> Dict[str, Any]:
            return self.payload

        @classmethod
        def deserialize(cls, data: Dict[str, Any]) -> DummyFeature:
            return cls(data)

    mem_store: Dict[str, bytes] = {}

    class FakeS3Store:
        def put(self, key: str, value: io.BytesIO, ignore_if_client_error: bool = False) -> bool:
            mem_store[key] = value.getvalue()
            return True

        def get(self, key: str) -> io.BytesIO:
            return io.BytesIO(mem_store[key])

        def exists(self, key: str) -> bool:
            return key in mem_store

    cache = object.__new__(FeatureCacheS3)
    cache._s3_path = "s3://bucket/prefix"
    cache._store = FakeS3Store()

    with patch.dict(sys.modules, {"joblib": None}):
        feat = DummyFeature({"arr": np.array([1.0, 2.5, -3.0]), "meta": "ok"})
        assert cache.store_computed_feature_to_folder(Path("sample/feat"), feat) is True
        storage_key = cache.with_extension(Path("sample/feat"))
        raw = mem_store[storage_key]
        assert raw[:2] == b"\x1f\x8b"  # standard gzip magic header
        assert gzip.decompress(raw)
        loaded = cache.load_computed_feature_from_folder(Path("sample/feat"), DummyFeature)
        assert loaded.payload["meta"] == "ok"
        assert np.array_equal(loaded.payload["arr"], feat.payload["arr"])


def test_nuplan_cli_argparse_without_typer() -> None:
    """Verify nuplan_cli runs purely on stdlib argparse without typer or rich."""
    from nuplan.cli.nuplan_cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["db", "info", "nuplan_v0.2", "--data-root", "/tmp/data"])
    assert args.group == "db"
    assert args.command == "info"
    assert args.db_version == "nuplan_v0.2"
    assert args.data_root == "/tmp/data"


def test_s3_modules_fail_fast_without_urllib3_or_boto3() -> None:
    """Verify s3_utils, s3_store, and file_backed_barrier import without urllib3/boto3 and fail fast."""
    blocked = {"boto3": None, "botocore": None, "botocore.config": None, "botocore.exceptions": None, "urllib3": None}
    with patch.dict(sys.modules, blocked):
        import nuplan.common.utils.file_backed_barrier as fbb
        import nuplan.common.utils.s3_utils as s3_utils
        import nuplan.database.common.blob_store.s3_store as s3_store

        importlib.reload(s3_utils)
        importlib.reload(s3_store)
        importlib.reload(fbb)

        t0 = time.perf_counter()
        with pytest.raises(ImportError):
            s3_utils.get_s3_client()
        assert time.perf_counter() - t0 < 0.5

        t1 = time.perf_counter()
        with pytest.raises(ImportError):
            s3_store.S3Store("s3://bucket/prefix")
        assert time.perf_counter() - t1 < 0.5


def test_package_metadata_removed_dependencies_absent() -> None:
    """Verify installed nuplan-devkitX metadata excludes removed packages from core and extras."""
    reqs = importlib_metadata.requires("nuplan-devkitX") or []
    core_reqs = [r.split(";")[0].strip().lower() for r in reqs if "extra ==" not in r]
    all_reqs_lower = [r.lower() for r in reqs]

    for removed in ("rich", "typer", "cachetools", "sqlalchemy", "pytorch-lightning", "joblib"):
        assert not any(r.startswith(removed) for r in all_reqs_lower), f"Removed dep {removed} still in metadata: {reqs}"

    # urllib3 must NOT be in core deps; it belongs only in [s3] / [all]
    assert not any(r.startswith("urllib3") for r in core_reqs), f"urllib3 leaked into core deps: {core_reqs}"
    assert any("urllib3" in r and 'extra == "s3"' in r for r in all_reqs_lower)


def test_sqlite_orm_verifier_regressions(tmp_path: Path) -> None:
    """Regression suite for sqlite_orm: rollback identity clear, InExpr bind order, aggregates, defaults, FK DDL, order_by, limit/offset count, delete."""
    from nuplan.database.common.sqlite_orm import (
        Column,
        ForeignKey,
        Integer,
        String,
        declarative_base,
        relationship,
    )

    LocalBase = declarative_base()
    seq = iter(range(100, 200))

    class Parent(LocalBase):
        __tablename__ = "parent"
        id = Column(Integer, primary_key=True)
        name = Column(String, nullable=False, default="default_parent")
        code = Column(Integer, nullable=False, default=lambda: next(seq))
        children_desc = relationship("Child", order_by="rank desc")
        children_asc = relationship("Child", order_by=lambda: Child.rank.asc())

    class Child(LocalBase):
        __tablename__ = "child"
        id = Column(Integer, primary_key=True)
        parent_id = Column(Integer, ForeignKey("parent.id"), nullable=False)
        rank = Column(Integer, nullable=False, default=0)

    db_file = tmp_path / "orm_reg.db"
    eng = create_engine(f"sqlite:///{db_file}")
    LocalBase.metadata.create_all(eng)

    # Minor #9c: Foreign key DDL emitted in CREATE TABLE
    conn = eng.connect()
    fk_rows = conn.execute('PRAGMA foreign_key_list("child")').fetchall()
    assert len(fk_rows) == 1
    assert fk_rows[0][2] == "parent" and fk_rows[0][3] == "parent_id" and fk_rows[0][4] == "id"

    Session = sessionmaker(bind=eng)
    sess = Session()

    # Minor #9a: Column.default (scalar & callable) applied on flush without IntegrityError
    p1 = Parent(id=1)
    sess.add(p1)
    sess.commit()
    assert p1.name == "default_parent"
    assert p1.code == 100
    assert sess.get(Parent, 1).name == "default_parent"

    # Major #6: flush() -> rollback() -> get() must not return ghost object
    ghost = Parent(id=999, name="ghost", code=999)
    sess.add(ghost)
    sess.flush()
    assert sess.get(Parent, 999) is not None
    sess.rollback()
    assert sess.get(Parent, 999) is None

    # Populate children for InExpr, aggregate, relationship order_by, limit/offset count, delete tests
    sess.add_all([Child(id=1, parent_id=1, rank=10), Child(id=2, parent_id=1, rank=30), Child(id=3, parent_id=1, rank=20)])
    sess.commit()

    # Major #7: InExpr parameter binding order when LHS itself binds parameters
    matched = sess.query(Child).filter((Child.rank + 5).in_([15, 25])).order_by(Child.rank.asc()).all()
    assert [c.rank for c in matched] == [10, 20]

    # Major #8: single-expression aggregate queries
    assert sess.query(func.max(Child.rank)).scalar() == 30
    assert sess.query(func.min(Child.rank)).scalar() == 10
    assert sess.query(func.sum(Child.rank)).scalar() == 60
    assert sess.query(func.count(Child.id)).scalar() == 3

    # Minor #9b: Relationship order_by (both string and callable Expr)
    sess._identity_map.clear()
    p1_fresh = sess.get(Parent, 1)
    assert [c.rank for c in p1_fresh.children_desc] == [30, 20, 10]
    assert [c.rank for c in p1_fresh.children_asc] == [10, 20, 30]

    # Minor #9d: count() respects limit & offset
    assert sess.query(Child).count() == 3
    assert sess.query(Child).limit(2).count() == 2
    assert sess.query(Child).offset(2).count() == 1
    assert sess.query(Child).offset(1).limit(1).count() == 1

    # Minor #9e: session.delete(obj) & query.delete()
    c1 = sess.get(Child, 1)
    sess.delete(c1)
    sess.commit()
    assert sess.get(Child, 1) is None
    assert sess.query(Child).count() == 2

    deleted_cnt = sess.query(Child).filter(Child.rank >= 20).delete()
    sess.commit()
    assert deleted_cnt == 2
    assert sess.query(Child).count() == 0
    assert sess.get(Child, 2) is None
    sess.close()
    eng.dispose()


def test_lidar_box_lru_thread_safety() -> None:
    """Regression for Minor #11: concurrent reads, evictions, and cache_clear on _lru_by_track_token."""
    import concurrent.futures

    from nuplan.database.nuplan_db_orm.lidar_box import _lru_by_track_token

    @_lru_by_track_token(maxsize=16)
    def compute_track_list(self: Any) -> int:
        return int(self.track_token) * 2

    class DummyBox:
        def __init__(self, sess: object, tok: int) -> None:
            self._session = sess
            self.track_token = tok

    sess = object()
    errors: List[BaseException] = []

    def worker(tid: int) -> None:
        try:
            for step in range(400):
                tok = (tid * 7 + step) % 32
                val = compute_track_list(DummyBox(sess, tok))
                assert val == tok * 2
                if step % 97 == 0:
                    compute_track_list.cache_clear()  # type: ignore[attr-defined]
        except BaseException as exc:
            errors.append(exc)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(worker, i) for i in range(8)]
        for f in futs:
            f.result()
    assert errors == []


def test_pure_pytorch_trainer_verifier_regressions_if_torch_available(tmp_path: Path) -> None:
    """Regression suite for torch_trainer (Majors #1-#5, Minor #10) verified under real PyTorch."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("casadi")
    from unittest.mock import Mock

    from nuplan.planning.training.callbacks.stepwise_augmentation_scheduler import (
        StepwiseAugmentationProbabilityScheduler,
    )
    from nuplan.planning.training.data_augmentation.abstract_data_augmentation import AbstractAugmentor
    from nuplan.planning.training.data_augmentation.data_augmentation_util import ParameterToScale, ScalingDirection
    from nuplan.planning.training.modeling import torch_trainer as pl

    # 1. Major #1: OneCycleLR with interval="step", frequency=3, total_steps=4 over 12 train batches
    class OneCycleModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([1.0]))

        def training_step(self, batch: Any, batch_idx: int) -> Any:
            return (self.w * batch).sum() ** 2

        def configure_optimizers(self) -> Any:
            opt = torch.optim.SGD([self.w], lr=0.01)
            sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=0.1, total_steps=4)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step", "frequency": 3}}

    m1 = OneCycleModel()
    t1 = pl.Trainer(max_epochs=1, logger=False)
    t1.fit(m1, train_dataloaders=[torch.tensor([1.0]) for _ in range(12)])
    assert t1.global_step == 12
    assert t1.lr_schedulers[0]["scheduler"].last_epoch == 4

    # 2. Major #2 & #3: Epoch scheduler runs AFTER validation, and val/test logs epoch mean (not last batch)
    val_batch_losses = [10.0, 10.0, 10.0, 0.0]  # mean == 7.5, last == 0.0

    class PlateauAndMeanModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor([1.0]))
            self.seen_epochs: List[int] = []

        def training_step(self, batch: Any, batch_idx: int) -> Any:
            if batch_idx == 0:
                self.seen_epochs.append(self.current_epoch)
            return (self.w * batch).sum() ** 2

        def validation_step(self, batch: Any, batch_idx: int) -> Any:
            val = val_batch_losses[batch_idx]
            self.log("loss/val_loss", val)
            return torch.tensor(val)

        def test_step(self, batch: Any, batch_idx: int) -> Any:
            val = val_batch_losses[batch_idx]
            self.log("loss/test_loss", val)
            return torch.tensor(val)

        def configure_optimizers(self) -> Any:
            opt = torch.optim.SGD([self.w], lr=0.1)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=0)
            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "epoch", "monitor": "loss/val_loss"},
            }

    ckpt_dir = tmp_path / "plateau_ckpts"
    ckpt_cb = pl.ModelCheckpoint(dirpath=str(ckpt_dir), monitor="loss/val_loss", save_top_k=1, save_last=True, mode="min")
    m2 = PlateauAndMeanModel()
    t2 = pl.Trainer(max_epochs=2, callbacks=[ckpt_cb], logger=False)
    val_batches = [torch.tensor([1.0]) for _ in range(4)]
    t2.fit(m2, train_dataloaders=[torch.tensor([1.0])], val_dataloaders=val_batches)
    assert t2.callback_metrics["loss/val_loss"] == pytest.approx(7.5)
    assert ckpt_cb.best_model_score == pytest.approx(7.5)
    # Plateau on epoch 1 (7.5 not < 7.5 with patience=0) must halve lr from 0.1 -> 0.05
    assert t2.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.05)

    test_out = t2.test(m2, dataloaders=val_batches)
    assert test_out[0]["loss/test_loss"] == pytest.approx(7.5)

    # 3. Minor #10: resume_from_checkpoint resumes from completed_epoch + 1 (does not re-run epoch 0)
    m_ckpt = PlateauAndMeanModel()
    t_ep0 = pl.Trainer(max_epochs=1, logger=False)
    t_ep0.fit(m_ckpt, train_dataloaders=[torch.tensor([1.0])], val_dataloaders=val_batches)
    ep0_path = tmp_path / "epoch0.ckpt"
    t_ep0.save_checkpoint(ep0_path)

    m_resumed = PlateauAndMeanModel()
    t_resumed = pl.Trainer(max_epochs=2, resume_from_checkpoint=str(ep0_path), logger=False)
    t_resumed.fit(m_resumed, train_dataloaders=[torch.tensor([1.0])], val_dataloaders=val_batches)
    assert m_resumed.seen_epochs == [1]

    # 4. Major #4: global_step increments AFTER on_batch_end so StepwiseAugmentationProbabilityScheduler hits 0.25 milestone
    mock_aug = Mock(AbstractAugmentor)
    mock_aug._augment_prob = 0.5
    mock_aug.augmentation_probability = ParameterToScale(
        param=0.5, param_name="_augment_prob", scaling_direction=ScalingDirection.MAX
    )
    prob_history: List[float] = []

    class RecordAugCallback(pl.Callback):
        def on_batch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
            prob_history.append(float(mock_aug._augment_prob))

    aug_cb = StepwiseAugmentationProbabilityScheduler(
        max_augment_prob=0.8,
        pct_time_increasing=1.0,
        scheduling_strategy="milestones",
        milestones=[0.25, 0.5, 0.75, 1.0],
    )

    class ToyDM(pl.LightningDataModule):
        def __init__(self) -> None:
            self._train_set = Mock()
            self._train_set._augmentors = [mock_aug]

        def train_dataloader(self) -> Any:
            return [torch.tensor([1.0]), torch.tensor([1.0])]

        def val_dataloader(self) -> Any:
            return None

    t_aug = pl.Trainer(max_epochs=2, callbacks=[aug_cb, RecordAugCallback()], logger=False)
    t_aug.fit(OneCycleModel(), datamodule=ToyDM())
    # All 4 milestones (0.25, 0.50, 0.75, 1.00) must fire in order: 0.575, 0.65, 0.725, 0.80
    assert prob_history == pytest.approx([0.575, 0.65, 0.725, 0.80])

    # 5. Major #5: VisualizationCallback._log_batch works without tensorboard via _FallbackExperimentWriter
    pytest.importorskip("torchvision")
    from nuplan.planning.training.callbacks.visualization_callback import VisualizationCallback

    vis_cb = VisualizationCallback(images_per_tile=1, num_train_tiles=1, num_val_tiles=1, pixel_size=0.5)
    vis_cb._get_images_from_raster_features = lambda f, t, p: np.zeros((1, 8, 8, 3), dtype=np.uint8)  # type: ignore[method-assign]
    fallback_writer = pl._FallbackExperimentWriter()
    with patch.dict(sys.modules, {"torch.utils.tensorboard": None, "tensorboard": None}):
        vis_cb._log_batch(
            loggers=[fallback_writer],
            features={"raster": object()},  # type: ignore[dict-item]
            targets={"trajectory": object()},  # type: ignore[dict-item]
            predictions={"trajectory": object()},  # type: ignore[dict-item]
            batch_idx=0,
            training_step=3,
            prefix="val",
        )
    assert len(fallback_writer.images) == 1
    assert fallback_writer.images[0][0] == "val_visualization_0"
    assert fallback_writer.images[0][2] == 3




# ---------------------------------------------------------------------------
# Major #4: S3 CSV writes without s3fs / fsspec
# ---------------------------------------------------------------------------
def test_major4_s3_csv_writes_without_s3fs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    saved = []

    def fake_save_text(path: Path, text: str) -> None:
        saved.append((str(path), text))

    with patch("nuplan.planning.training.experiments.cache_metadata_entry.save_text", side_effect=fake_save_text):
        save_cache_metadata([CacheMetadataEntry(file_name=Path("a/b.gz"))], Path("s3://my-bucket/cache"), node_id=0)
    assert len(saved) == 1
    assert "s3:/my-bucket/cache/metadata/cache_metadata_node_0.csv" in saved[0][0].replace("\\", "/")
    assert "a/b.gz" in saved[0][1].replace("\\", "/")
    assert list(tmp_path.iterdir()) == []

    saved2 = []

    def fake_save_text2(path: Path, text: str) -> None:
        saved2.append((str(path), text))

    dsf = object.__new__(DistributedScenarioFilter)
    dsf._node_rank = 3

    class _FakeScen:
        token = "tok1"
        log_name = "log1"

    with patch("nuplan.common.utils.distributed_scenario_filter.save_text", side_effect=fake_save_text2):
        dsf._write_token_csv_file([_FakeScen()], "s3://my-bucket/dist_tokens")
    assert len(saved2) == 1
    assert "3.csv" in saved2[0][0]
    assert "tok1,log1" in saved2[0][1]
    assert list(tmp_path.iterdir()) == []


# ---------------------------------------------------------------------------
# Round 2 Major #3: s3_utils without boto3 raises ImportError immediately
# ---------------------------------------------------------------------------
def test_r2_major3_s3_utils_no_boto3_fails_immediately_without_retry(monkeypatch):
    from nuplan.common.utils import s3_utils

    assert Exception not in s3_utils.RETRYABLE_EXCEPTIONS
    monkeypatch.setattr(s3_utils, "_HAS_S3_DEPS", False)
    t0 = time.perf_counter()
    with pytest.raises(ImportError, match="nuplan-devkitX\\[s3\\]"):
        s3_utils.delete_file_from_s3(Path("dummy/key"), "dummy-bucket")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.3, f"Expected immediate ImportError without retry sleep, took {elapsed:.3f}s"


def test_pytorch_216_audit_optimizations_if_torch_available(tmp_path: Path) -> None:
    """Verify PyTorch 2.16 API updates: fused CUDA optimizers, FP16 GradScaler, SDPA, on-device helpers, inference_mode."""
    torch = pytest.importorskip("torch")
    from omegaconf import OmegaConf

    from nuplan.common.geometry.torch_geometry import (
        state_se2_tensor_to_transform_matrix,
        state_se2_tensor_to_transform_matrix_batch,
        transform_matrix_to_state_se2_tensor,
        transform_matrix_to_state_se2_tensor_batch,
    )
    from nuplan.common.utils.torch_math import approximate_derivatives_tensor, unwrap
    from nuplan.planning.simulation.planner.ml_planner.model_loader import ModelLoader
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from nuplan.planning.training.modeling import torch_trainer as pl
    from nuplan.planning.training.modeling.lightning_module_wrapper import LightningModuleWrapper
    from nuplan.planning.training.modeling.metrics.agents_imitation_metrics import AgentsAverageDisplacementError
    from nuplan.planning.training.modeling.metrics.planning_metrics import AverageDisplacementError
    from nuplan.planning.training.modeling.models.urban_driver_open_loop_model_utils import MultiheadAttentionGlobalHead
    from nuplan.planning.training.modeling.objectives.trajectory_weight_decay_imitation_objective import (
        TrajectoryWeightDecayImitationObjective,
    )
    from nuplan.planning.training.modeling.torch_module_wrapper import TorchModuleWrapper
    from nuplan.planning.training.preprocessing.features.agents_trajectories import AgentsTrajectories
    from nuplan.planning.training.preprocessing.features.trajectory import Trajectory
    from nuplan.planning.training.preprocessing.utils.vector_preprocessing import interpolate_points

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    # 1. torch_geometry: on-device, differentiable, non-mutating, torch.compile compatible
    for dev in devices:
        state = torch.tensor([3.0, -2.0, 0.5], dtype=torch.float32, device=dev, requires_grad=True)
        mat = state_se2_tensor_to_transform_matrix(state)
        assert mat.device.type == dev.type
        back = transform_matrix_to_state_se2_tensor(mat)
        assert back.device.type == dev.type
        torch.testing.assert_close(back, state)
        back.sum().backward()
        assert state.grad is not None

        states_b = torch.tensor([[1.0, 2.0, 0.3], [-4.0, 5.0, -1.1]], dtype=torch.float32, device=dev)
        mats_b = state_se2_tensor_to_transform_matrix_batch(states_b)
        mats_b_before = mats_b.clone()
        back_b = transform_matrix_to_state_se2_tensor_batch(mats_b)
        torch.testing.assert_close(mats_b, mats_b_before)  # input matrix not mutated
        torch.testing.assert_close(back_b, states_b)

        # torch_math on CPU and CUDA (both float32 & float64)
        y = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=torch.float32, device=dev)
        x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype=torch.float32, device=dev)
        deriv = approximate_derivatives_tensor(y, x, window_length=3, poly_order=2, deriv_order=1)
        assert deriv.device.type == dev.type
        torch.testing.assert_close(deriv, torch.ones_like(y))
        unwrapped = unwrap(torch.tensor([0.0, 3.0, -3.0], dtype=torch.float64, device=dev))
        assert unwrapped.device.type == dev.type

    # 2. vector_preprocessing.interpolate_points preserves (max_points, 2) even when max_points=1
    coords = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64)
    assert interpolate_points(coords, 1, interpolation="area").shape == (1, 2)
    assert interpolate_points(coords, 5, interpolation="linear").shape == (5, 2)

    # 3. MultiheadAttentionGlobalHead SDPA fast path (need_weights=False) matches need_weights=True
    head = MultiheadAttentionGlobalHead(global_embedding_size=32, num_timesteps=4, num_outputs=3, nhead=4, dropout=0.0)
    head.eval()
    inp = torch.randn(6, 2, 32)
    te = torch.randn(6, 2, 32)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    out_w, attns = head(inp, te, mask, need_weights=True)
    out_sdpa, attns_none = head(inp, te, mask, need_weights=False)
    assert attns is not None and attns_none is None
    torch.testing.assert_close(out_w, out_sdpa, atol=1e-5, rtol=1e-5)

    # 4. LightningModuleWrapper fused CUDA optimizer auto-selection + CPU fallback + explicit override
    class _DummyWrapper(TorchModuleWrapper):
        def __init__(self) -> None:
            super().__init__(TrajectorySampling(num_poses=2, time_horizon=1.0), [], [])
            self.lin = torch.nn.Linear(4, 6)

        def forward(self, features: Any) -> Any:
            return features

    adamw_cfg = OmegaConf.create({"_target_": "torch.optim.AdamW", "lr": 1e-3, "betas": [0.9, 0.999], "weight_decay": 0.01})
    lm_cpu = LightningModuleWrapper(_DummyWrapper(), [], [], batch_size=1, optimizer=adamw_cfg)
    opt_cpu = lm_cpu.configure_optimizers()
    assert isinstance(opt_cpu, torch.optim.AdamW)
    assert opt_cpu.defaults["lr"] == 1e-3 and opt_cpu.defaults["weight_decay"] == 0.01
    assert not opt_cpu.defaults.get("fused", False)

    if torch.cuda.is_available():
        lm_cuda = LightningModuleWrapper(_DummyWrapper(), [], [], batch_size=1, optimizer=adamw_cfg).cuda()
        opt_cuda = lm_cuda.configure_optimizers()
        assert isinstance(opt_cuda, torch.optim.AdamW)
        assert opt_cuda.defaults.get("fused") is True
        assert opt_cuda.defaults["lr"] == 1e-3 and opt_cuda.defaults["weight_decay"] == 0.01

        # Explicit fused=False must be respected
        adamw_no_fused = OmegaConf.create({"_target_": "torch.optim.AdamW", "lr": 1e-3, "fused": False})
        lm_cuda_nofused = LightningModuleWrapper(_DummyWrapper(), [], [], batch_size=1, optimizer=adamw_no_fused).cuda()
        opt_nofused = lm_cuda_nofused.configure_optimizers()
        assert opt_nofused.defaults.get("fused") is False

        # FP16 mixed precision + GradScaler + checkpoint save/resume + weights_only=True state_dict load
        class _AmpModel(pl.LightningModule):
            def __init__(self) -> None:
                super().__init__()
                self.net = torch.nn.Linear(4, 1)

            def forward(self, x: Any) -> Any:
                return self.net(x)

            def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> Any:
                x, y = batch
                return torch.nn.functional.mse_loss(self(x), y)

            def configure_optimizers(self) -> Any:
                return torch.optim.AdamW(self.parameters(), lr=1e-2, fused=True)

        m_amp = _AmpModel()
        ds_amp = torch.utils.data.TensorDataset(torch.randn(8, 4), torch.randn(8, 1))
        dl_amp = torch.utils.data.DataLoader(ds_amp, batch_size=4)
        t_amp = pl.Trainer(max_epochs=1, gpus=1, precision="16-mixed", gradient_clip_val=1.0, logger=False)
        t_amp.fit(m_amp, train_dataloaders=dl_amp)
        assert t_amp._grad_scaler is not None and t_amp._grad_scaler.is_enabled()
        assert isinstance(m_amp.optimizers(), torch.optim.AdamW)
        ckpt_path = tmp_path / "amp.ckpt"
        t_amp.save_checkpoint(ckpt_path)
        t_amp_resume = pl.Trainer(max_epochs=2, gpus=1, precision="16-mixed", resume_from_checkpoint=str(ckpt_path), logger=False)
        t_amp_resume.fit(_AmpModel(), train_dataloaders=dl_amp)
        assert t_amp_resume.current_epoch == 1

        # weights_only=True works for pure-tensor checkpoints
        pure_sd_path = tmp_path / "pure_sd.pt"
        torch.save({"state_dict": m_amp.state_dict()}, pure_sd_path)
        loaded_safe = _AmpModel.load_from_checkpoint(pure_sd_path, map_location="cpu", weights_only=True)
        torch.testing.assert_close(loaded_safe.net.weight, m_amp.net.weight.cpu())

        # Metrics & objectives stay on CUDA
        pred_t = Trajectory(data=torch.ones((2, 3, 3), device="cuda"))
        targ_t = Trajectory(data=torch.zeros((2, 3, 3), device="cuda"))
        ade = AverageDisplacementError().compute({"trajectory": pred_t}, {"trajectory": targ_t})
        assert ade.is_cuda
        pred_a = AgentsTrajectories(data=[torch.ones((3, 2, 6), device="cuda")])
        targ_a = AgentsTrajectories(data=[torch.zeros((3, 2, 6), device="cuda")])
        a_ade = AgentsAverageDisplacementError().compute({"agents_trajectory": pred_a}, {"agents_trajectory": targ_a})
        assert a_ade.is_cuda
        from nuplan.planning.scenario_builder.cache.cached_scenario import CachedScenario

        obj = TrajectoryWeightDecayImitationObjective(scenario_type_loss_weighting={})
        loss_cuda = obj.compute(
            {"trajectory": pred_t},
            {"trajectory": targ_t},
            [CachedScenario("", "t1", ""), CachedScenario("", "t2", "")],
        )
        assert loss_cuda.is_cuda

    # 5. ModelLoader.infer runs inside torch.inference_mode()
    seen_inference: List[bool] = []

    class _CheckInferenceModel(_DummyWrapper):
        def forward(self, features: Any) -> Any:
            seen_inference.append(torch.is_inference_mode_enabled())
            return features

    prev_grad = torch.is_grad_enabled()
    try:
        loader = ModelLoader(_CheckInferenceModel())
        loader.initialize()
        loader.infer({})
        assert seen_inference == [True]
    finally:
        torch.set_grad_enabled(prev_grad)


def test_abstract_augmentor_and_scheduler_updates_private_augment_prob() -> None:
    """AbstractAugmentor cannot be instantiated directly, and StepwiseAugmentationProbabilityScheduler updates _augment_prob."""
    import importlib.util
    import types
    from contextlib import nullcontext

    patches: Dict[str, Any] = {}
    if importlib.util.find_spec("torch") is None:
        for mod_name in ("torch", "torch.nn", "torch.utils", "torch.utils.data", "torch.utils.data.dataloader"):
            mod = types.ModuleType(mod_name)
            mod.__path__ = []  # type: ignore[attr-defined]
            patches[mod_name] = mod
        patches["torch"].Tensor = object
        patches["torch"].device = object
        patches["torch"].nn = patches["torch.nn"]
        patches["torch.nn"].Module = object
        patches["torch"].utils = patches["torch.utils"]
        patches["torch.utils"].data = patches["torch.utils.data"]
        patches["torch.utils.data"].dataloader = patches["torch.utils.data.dataloader"]
        patches["torch.utils.data.dataloader"].default_collate = lambda x: x
    if importlib.util.find_spec("casadi") is None:
        fake_casadi = types.ModuleType("casadi")
        for sym in ("DM", "Opti", "OptiSol", "cos", "diff", "sin", "sumsqr", "vertcat"):
            setattr(fake_casadi, sym, object)
        patches["casadi"] = fake_casadi

    before_mods = set(sys.modules)
    try:
        with patch.dict(sys.modules, patches) if patches else nullcontext():
            from nuplan.planning.training.callbacks.stepwise_augmentation_scheduler import (
                StepwiseAugmentationProbabilityScheduler,
            )
            from nuplan.planning.training.data_augmentation.abstract_data_augmentation import AbstractAugmentor
            from nuplan.planning.training.data_augmentation.agent_dropout_augmentation import AgentDropoutAugmentor
            from nuplan.planning.training.data_augmentation.gaussian_smooth_agent_augmentation import (
                GaussianSmoothAgentAugmentor,
            )

            with pytest.raises(TypeError):
                AbstractAugmentor()  # type: ignore[abstract]

            sched = StepwiseAugmentationProbabilityScheduler(
                max_augment_prob=0.8,
                pct_time_increasing=1.0,
                scheduling_strategy="linear",
            )
            for aug in (
                AgentDropoutAugmentor(augment_prob=0.2, dropout_rate=0.5),
                GaussianSmoothAgentAugmentor(
                    mean=[0.0, 0.0, 0.0],
                    std=[0.1, 0.1, 0.1],
                    low=[-0.1, -0.1, -0.1],
                    high=[0.1, 0.1, 0.1],
                    sigma=1.0,
                    augment_prob=0.2,
                ),
            ):
                sched._scale_augmentor(aug, cur_step=5, total_steps=10)
                assert aug._augment_prob == pytest.approx(0.5)
                assert not hasattr(aug, "augment_prob")
                assert aug.augmentation_probability.param_name == "_augment_prob"
                assert aug.augmentation_probability.param == pytest.approx(0.5)
    finally:
        if patches:
            for mod_name in list(sys.modules):
                if mod_name not in before_mods and (
                    mod_name.startswith("nuplan.planning.training.") or mod_name in patches
                ):
                    sys.modules.pop(mod_name, None)


def test_kinematic_bicycle_algo_exact_preserves_exact_rear_axle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under algo_exact, KinematicBicycleModel.propagate_state and C++ kernel record exact next_x/next_y in _exact_rear_axle."""
    import math

    from nuplan._fast.config import math_mode
    from nuplan.common.actor_state.car_footprint import CarFootprint
    from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimeDuration, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel

    vp = get_pacifica_parameters()
    r = float(vp.rear_axle_to_center)
    wb = float(vp.wheel_base)
    dt = 0.1
    ra_x, ra_y, h = 0.1, 0.2, 0.3
    vx, accel, sa = 1.23, 0.5, 0.04
    ideal_ax, ideal_sr = 1.2, 0.15

    ego0 = EgoState.build_from_rear_axle(
        rear_axle_pose=StateSE2(ra_x, ra_y, h),
        rear_axle_velocity_2d=StateVector2D(vx, 0.0),
        rear_axle_acceleration_2d=StateVector2D(accel, 0.0),
        tire_steering_angle=sa,
        time_point=TimePoint(1_000_000),
        vehicle_parameters=vp,
    )
    cmd = DynamicCarState.build_from_rear_axle(
        rear_axle_to_center_dist=r,
        rear_axle_velocity_2d=ego0.dynamic_car_state.rear_axle_velocity_2d,
        rear_axle_acceleration_2d=StateVector2D(ideal_ax, 0.0),
        tire_steering_rate=ideal_sr,
    )

    model = KinematicBicycleModel(vp)

    with math_mode("algo_exact"):
        # Reference algo_exact Euler step matching kinematic_bicycle_step_algo_raw (starts from ego0.rear_axle)
        ra0 = ego0.rear_axle
        yaw_dot = vx * math.tan(sa) / wb
        yd_c, yd_s = math.cos(yaw_dot), math.sin(yaw_dot)
        x_dot = (vx * math.cos(ra0.heading) + r * yd_c) + (-r) * yd_c
        y_dot = (vx * math.sin(ra0.heading) + r * yd_s) + (-r) * yd_s
        next_x = float(ra0.x + x_dot * dt)
        next_y = float(ra0.y + y_dot * dt)
        next_h = (ra0.heading + yaw_dot * dt + math.pi) % (2.0 * math.pi) - math.pi
        ch = math.cos(next_h)
        rt_x = (next_x + r * ch) + (-r) * ch
        assert rt_x != next_x, "Test coordinate must distinguish exact next_x from (+r)/(-r) round-trip"

        def _assert_exact_ra(nxt: EgoState) -> None:
            exact_ra = nxt.car_footprint.__dict__.get("_exact_rear_axle")
            assert exact_ra is not None
            assert exact_ra.x == next_x
            assert exact_ra.y == next_y
            assert exact_ra.heading == pytest.approx(next_h, abs=1e-15)
            assert nxt.car_footprint.rear_axle.x == rt_x
            assert exact_ra.x != nxt.car_footprint.rear_axle.x
            with math_mode("math_exact"):
                assert nxt.rear_axle.x == next_x
                assert nxt.rear_axle.y == next_y

        monkeypatch.setenv("NUPLAN_FAST", "1")
        monkeypatch.setenv("NUPLAN_FAST_CPP", "1")
        _assert_exact_ra(model.propagate_state(ego0, cmd, TimeDuration.from_s(dt)))

        cpp = get_fast_sim_cpp()
        if cpp is not None and hasattr(cpp, "kinematic_bicycle_propagate_algo_c"):
            nxt_cpp = cpp.kinematic_bicycle_propagate_algo_c(
                dt,
                1_100_000,
                float(ra0.x),
                float(ra0.y),
                float(ra0.heading),
                vx,
                accel,
                sa,
                float(ego0._dynamic_car_state._angular_velocity),
                ideal_ax,
                ideal_sr,
                float(model._accel_time_constant),
                float(model._steering_angle_time_constant),
                float(model._max_steering_angle),
                wb,
                r,
                vp,
                (EgoState, CarFootprint, DynamicCarState, StateSE2, StateVector2D, TimePoint),
            )
            _assert_exact_ra(nxt_cpp)

        monkeypatch.setenv("NUPLAN_FAST_CPP", "0")
        _assert_exact_ra(model.propagate_state(ego0, cmd, TimeDuration.from_s(dt)))
