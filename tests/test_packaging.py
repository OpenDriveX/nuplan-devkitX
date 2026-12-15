"""Packaging, resource completeness, and dependency stratification checks."""

from __future__ import annotations

import ast
import pathlib

import nuplan


def _nuplan_root() -> pathlib.Path:
    return pathlib.Path(nuplan.__file__).resolve().parent


def test_package_resources_complete() -> None:
    root = _nuplan_root()
    yaml_files = list(root.rglob("*.yaml"))
    json_files = list(root.rglob("*.json"))
    html_files = list((root / "planning" / "nuboard").rglob("*.html"))
    css_files = list((root / "planning" / "nuboard").rglob("*.css"))
    js_files = list((root / "planning" / "nuboard").rglob("*.js"))
    png_files = list((root / "planning" / "nuboard").rglob("*.png"))
    proto_files = list(root.rglob("*.proto"))

    assert len(yaml_files) == 143, f"Expected 143 YAML configs, found {len(yaml_files)}"
    assert len(json_files) == 75, f"Expected 75 JSON files, found {len(json_files)}"
    assert len(html_files) >= 5
    assert len(css_files) >= 8
    assert len(js_files) >= 1
    assert len(png_files) >= 1
    assert len(proto_files) >= 1


def test_zero_sqlalchemy_imports_in_package() -> None:
    root = _nuplan_root()
    offenders = []
    for py_file in sorted(root.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0].lower() == "sqlalchemy":
                        offenders.append(f"{py_file}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0].lower() == "sqlalchemy":
                    offenders.append(f"{py_file}:{node.lineno}")
    assert offenders == [], f"Unexpected sqlalchemy imports: {offenders}"


def test_core_runtime_modules_free_of_optional_top_level_imports() -> None:
    """Guard against optional/dev packages leaking into core runtime module imports."""
    root = _nuplan_root()
    checks = {
        root / "database" / "utils" / "pointclouds" / "lidar.py": {"pytest"},
        root / "common" / "utils" / "file_backed_barrier.py": {"botocore", "retry", "urllib3"},
        root / "common" / "utils" / "s3_utils.py": {"boto3", "botocore", "urllib3"},
        root / "database" / "common" / "blob_store" / "s3_store.py": {"boto3", "botocore", "urllib3"},
        root / "cli" / "nuplan_cli.py": {"typer", "rich"},
        root / "cli" / "db_cli.py": {"typer", "rich"},
        root / "planning" / "script" / "utils.py": {"pyinstrument", "profile_callback"},
        root / "planning" / "script" / "run_simulation.py": {"torch", "pytorch_lightning"},
        root / "planning" / "script" / "run_metric.py": {"torch", "pytorch_lightning"},
        root / "planning" / "script" / "run_submission_planner.py": {"torch", "pytorch_lightning"},
        root / "planning" / "script" / "builders" / "observation_builder.py": {
            "torch",
            "pytorch_lightning",
            "model_builder",
            "lightning_module_wrapper",
        },
        root / "planning" / "script" / "builders" / "planner_builder.py": {
            "torch",
            "pytorch_lightning",
            "model_builder",
            "lightning_module_wrapper",
            "ml_planner",
        },
        root / "planning" / "script" / "builders" / "simulation_callback_builder.py": {"torch"},
        root / "planning" / "simulation" / "callback" / "timing_callback.py": {"torch"},
        root / "planning" / "script" / "builders" / "worker_pool_builder.py": {"ray", "worker_ray"},
        root / "planning" / "script" / "builders" / "utils" / "utils_config.py": {"torch", "pytorch_lightning"},
        root / "planning" / "script" / "builders" / "scenario_builder.py": {"torch", "torch_module_wrapper"},
        root / "planning" / "training" / "modeling" / "torch_trainer.py": {"torch", "pytorch_lightning"},
        root / "planning" / "training" / "preprocessing" / "utils" / "feature_cache.py": {"joblib"},
    }
    offenders: list[str] = []
    for py_file, forbidden in checks.items():
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        offenders.append(f"{py_file.name}:{node.lineno}:{alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                parts = set(node.module.split("."))
                if parts & forbidden:
                    offenders.append(f"{py_file.name}:{node.lineno}:{node.module}")
    assert offenders == [], f"Unexpected top-level optional imports: {offenders}"

    from nuplan.database.utils.pointclouds.lidar import LidarPointCloud

    try:
        LidarPointCloud.load_pcd_bin(b"", pcd_bin_version=99)
    except ValueError as exc:
        assert "Unknown pcd bin file version: 99" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unknown pcd_bin_version")
