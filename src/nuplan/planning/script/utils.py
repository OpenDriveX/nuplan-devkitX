from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

from omegaconf import DictConfig

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.metric_handoff import metric_file_handoff_context
from nuplan.common.utils.file_backed_barrier import distributed_sync
from nuplan.common.utils.io_utils import safe_path_to_string
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.script.builders.folder_builder import build_simulation_experiment_folder
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.script.builders.main_callback_builder import build_main_multi_callback
from nuplan.planning.script.builders.utils.utils_config import update_config_for_simulation
from nuplan.planning.script.builders.worker_pool_builder import build_worker
from nuplan.planning.simulation.main_callback.multi_main_callback import MultiMainCallback
from nuplan.planning.simulation.runner.abstract_runner import AbstractRunner
from nuplan.planning.simulation.runner.executor import execute_runners
from nuplan.planning.simulation.runner.runner_report import RunnerReport
from nuplan.planning.utils.multithreading.worker_pool import WorkerPool

if TYPE_CHECKING:
    from nuplan.planning.training.callbacks.profile_callback import ProfileCallback

logger = logging.getLogger(__name__)

DEFAULT_DATA_ROOT = os.path.expanduser('~/nuplan/dataset')
DEFAULT_EXP_ROOT = os.path.expanduser('~/nuplan/exp')


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported module attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    return __getattr__(name)


def __getattr__(name: str) -> Any:
    if name == "pd":
        import pandas as pd

        globals()["pd"] = pd
        return pd
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"pd"})


@dataclass
class CommonBuilder:
    """Common builder data."""

    worker: WorkerPool
    multi_main_callback: MultiMainCallback
    output_dir: Path
    profiler: Optional[ProfileCallback]


def set_default_path() -> None:
    """
    This function sets the default paths as environment variables if none are set.
    These can then be used by Hydra, unless the user overwrites them from the command line.
    """
    if 'NUPLAN_DATA_ROOT' not in os.environ:
        logger.info(f'Setting default NUPLAN_DATA_ROOT: {DEFAULT_DATA_ROOT}')
        os.environ['NUPLAN_DATA_ROOT'] = DEFAULT_DATA_ROOT

    if 'NUPLAN_EXP_ROOT' not in os.environ:
        logger.info(f'Setting default NUPLAN_EXP_ROOT: {DEFAULT_EXP_ROOT}')
        os.environ['NUPLAN_EXP_ROOT'] = DEFAULT_EXP_ROOT


def save_runner_reports(reports: List[RunnerReport], output_dir: Path, report_name: str) -> None:
    """
    Save runner reports to a parquet file in the output directory.
    Output directory can be local or s3.
    :param reports: Runner reports returned from each simulation.
    :param output_dir: Output directory to save the report.
    :param report_name: Report name.
    """
    report_dicts = []
    for report in map(lambda x: x.__dict__, reports):  # type: ignore
        if (planner_report := report["planner_report"]) is not None:
            planner_report_statistics = planner_report.compute_summary_statistics()
            del report["planner_report"]
            report.update(planner_report_statistics)
        report_dicts.append(report)
    save_path = output_dir / report_name
    if is_fast_enabled() and report_dicts and not is_s3_path(save_path):
        try:
            import numpy as np
            import pyarrow as pa
            import pyarrow.parquet as pq

            from nuplan._fast.arrow_nopandas import pa_any_col_from_seq, pa_f64_from_numpy
            from nuplan._fast.metrics import _get_pandas_pyarrow_str_type

            keys = list(report_dicts[0].keys())
            if all(len(d) == len(keys) and d.keys() == report_dicts[0].keys() for d in report_dicts):
                str_t = _get_pandas_pyarrow_str_type(pa)
                cols: dict = {k: [d[k] for d in report_dicts] for k in keys}
                starts = np.asarray(cols["start_time"], dtype=np.float64)
                ends = np.asarray(cols["end_time"], dtype=np.float64)
                cols["duration"] = ends - starts
                pa_arrays = []
                pa_names = []
                for k, v in cols.items():
                    if isinstance(v, np.ndarray):
                        pa_arrays.append(pa_f64_from_numpy(pa, v))
                    else:
                        pa_arrays.append(pa_any_col_from_seq(pa, v, str_t))
                    pa_names.append(k)
                pq.write_table(pa.Table.from_arrays(pa_arrays, names=pa_names), safe_path_to_string(save_path))
                logger.info(f'Saved runner reports to {save_path}')
                return
        except Exception:
            pass
    pd = _get_lazy_attr("pd")

    df = pd.DataFrame(report_dicts)
    df['duration'] = df['end_time'] - df['start_time']

    df.to_parquet(safe_path_to_string(save_path))
    logger.info(f'Saved runner reports to {save_path}')


def set_up_common_builder(cfg: DictConfig, profiler_name: str) -> CommonBuilder:
    """
    Set up a common builder when running simulations.
    :param cfg: Hydra configuration.
    :param profiler_name: Profiler name.
    :return A data classes with common builders.
    """
    # Build multi main callback
    multi_main_callback = build_main_multi_callback(cfg)

    # After run_simulation start
    multi_main_callback.on_run_simulation_start()

    # Update and override configs for simulation
    update_config_for_simulation(cfg=cfg)

    # Configure logger
    build_logger(cfg)

    # Construct builder
    worker = build_worker(cfg)

    # Create output storage folder
    build_simulation_experiment_folder(cfg=cfg)

    # Simulation Callbacks
    output_dir = Path(cfg.output_dir)

    # Create profiler if enabled
    profiler = None
    if cfg.enable_profiling:
        from nuplan.planning.training.callbacks.profile_callback import ProfileCallback

        logger.info('Profiler is enabled!')
        profiler = ProfileCallback(output_dir=output_dir)

    if profiler:
        # Profile the simulation construction
        profiler.start_profiler(profiler_name)

    return CommonBuilder(
        worker=worker,
        multi_main_callback=multi_main_callback,
        output_dir=output_dir,
        profiler=profiler,
    )


def run_runners(
    runners: List[AbstractRunner], common_builder: CommonBuilder, profiler_name: str, cfg: DictConfig
) -> None:
    """
    Run a list of runners.
    :param runners: A list of runners.
    :param common_builder: Common builder.
    :param profiler_name: Profiler name.
    :param cfg: Hydra config.
    """
    assert len(runners) > 0, 'No scenarios found to simulate!'
    if common_builder.profiler:
        # Start simulation running profiling
        common_builder.profiler.start_profiler(profiler_name)

    logger.info('Executing runners...')
    handoff_dirs: List[Path] = []
    parquet_handoff_dirs: List[Path] = []
    if is_fast_enabled() and int(os.environ.get('NODE_RANK', 0)) == 0:
        from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback

        for cb in getattr(common_builder.multi_main_callback, "_main_callbacks", ()):
            if isinstance(cb, MetricFileCallback):
                out_p = getattr(cb, "_metric_file_output_path", None)
                if out_p is not None and not is_s3_path(out_p):
                    parquet_handoff_dirs.append(Path(out_p))
                if getattr(cb, "_delete_scenario_metric_files", False):
                    for p in getattr(cb, "_scenario_metric_paths", ()):
                        if not is_s3_path(p):
                            handoff_dirs.append(Path(p))
    with metric_file_handoff_context(handoff_dirs, parquet_output_dirs=parquet_handoff_dirs):
        reports = execute_runners(
            runners=runners,
            worker=common_builder.worker,
            num_gpus=cfg.number_of_gpus_allocated_per_simulation,
            num_cpus=cfg.number_of_cpus_allocated_per_simulation,
            exit_on_failure=cfg.exit_on_failure,
            verbose=cfg.verbose,
        )
        logger.info('Finished executing runners!')

        # Save RunnerReports as parquet file
        save_runner_reports(reports, common_builder.output_dir, cfg.runner_report_file)

        # Sync up nodes when running distributed simulation
        distributed_sync(Path(cfg.output_dir / Path("barrier")), cfg.distributed_timeout_seconds)

        # Only run on_run_simulation_end callbacks on master node
        if int(os.environ.get('NODE_RANK', 0)) == 0:
            common_builder.multi_main_callback.on_run_simulation_end()

    # Save profiler
    if common_builder.profiler:
        common_builder.profiler.save_profiler(profiler_name)
