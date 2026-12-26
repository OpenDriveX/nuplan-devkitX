import concurrent.futures
import logging
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.metric_handoff import clear_written_metric_parquets, lookup_written_metric_parquets
from nuplan.common.utils.io_utils import list_files_in_directory
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.metrics.aggregator.abstract_metric_aggregator import AbstractMetricAggregator
from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.simulation.main_callback.abstract_main_callback import AbstractMainCallback

logger = logging.getLogger(__name__)

_WEIGHTED_AVG_PARQUET_COLUMNS: List[str] = [
    "metric_statistics_name",
    "scenario_name",
    "scenario_type",
    "log_name",
    "planner_name",
    "metric_score",
]


def _load_metric_parquet_safe(
    file: Path, columns: Optional[List[str]]
) -> Tuple[Path, Optional[MetricStatisticsDataFrame], Optional[Exception]]:
    """Load one metric parquet file (with optional column projection and full-schema fallback)."""
    if columns is not None:
        try:
            return file, MetricStatisticsDataFrame.load_parquet(file, columns=columns), None
        except Exception:
            # Fall back to full-column read if a custom/legacy parquet lacks an optional projected column.
            pass
    try:
        return file, MetricStatisticsDataFrame.load_parquet(file), None
    except (FileNotFoundError, Exception) as e:
        return file, None, e


class MetricAggregatorCallback(AbstractMainCallback):
    """Callback to aggregate metrics after the simulation ends."""

    def __init__(self, metric_save_path: str, metric_aggregators: List[AbstractMetricAggregator]):
        """Callback to handle metric files at the end of process."""
        self._metric_save_path = Path(metric_save_path)
        self._metric_aggregators = metric_aggregators

    def on_run_simulation_end(self) -> None:
        """Callback before end of the main function."""
        start_time = time.perf_counter()

        s3_save_path = is_s3_path(self._metric_save_path)
        # Stop if no metric save path
        if not s3_save_path and not self._metric_save_path.exists():
            return

        fast_mode = is_fast_enabled()
        metrics: Optional[List[Path]] = None
        disk_load_cache: dict[
            Tuple[Tuple[str, ...], Optional[Tuple[str, ...]]],
            List[Tuple[str, MetricStatisticsDataFrame]],
        ] = {}

        # Run a list of metric aggregators
        for metric_aggregator in self._metric_aggregators:
            # Load metric parquet files
            metric_dataframes = {}

            if metrics is None or not fast_mode:
                if s3_save_path:
                    metrics = [
                        path for path in list_files_in_directory(self._metric_save_path) if path.suffix == ".parquet"
                    ]
                else:
                    metrics = list(self._metric_save_path.rglob("*.parquet"))

            if not metric_aggregator.challenge:
                challenge_metrics = list(metrics)
            else:
                challenge_metrics = [path for path in metrics if metric_aggregator.challenge in str(path)]

            # Only apply column projection when the concrete aggregator class explicitly declares
            # `_PARQUET_COLUMNS` on itself (so unknown subclasses overriding `__call__` always
            # receive full columns unless they explicitly opt in).
            raw_proj: Optional[Sequence[str]] = (
                type(metric_aggregator).__dict__.get("_PARQUET_COLUMNS", None)
                if fast_mode
                else None
            )
            if raw_proj is None and fast_mode and type(metric_aggregator) is WeightedAverageMetricAggregator:
                raw_proj = _WEIGHTED_AVG_PARQUET_COLUMNS
            projected_cols: Optional[List[str]] = list(raw_proj) if raw_proj is not None else None

            # Zero-pandas Arrow fast path for stock WeightedAverageMetricAggregator when
            # MetricFileCallback handed off validated in-memory projected PyArrow tables.
            if fast_mode and not s3_save_path and type(metric_aggregator) is WeightedAverageMetricAggregator:
                in_mem_arrow = lookup_written_metric_parquets(
                    self._metric_save_path, challenge_metrics, projected_cols, as_arrow=True
                )
                if in_mem_arrow is not None:
                    arrow_tables = {}
                    for metric_name, proj_tbl in in_mem_arrow.items():
                        stat_name = metric_name
                        try:
                            if proj_tbl.num_rows > 0:
                                first_name = proj_tbl.column("metric_statistics_name")[0].as_py()
                                if first_name is not None:
                                    stat_name = first_name
                        except Exception:
                            stat_name = metric_name
                        arrow_tables[stat_name] = proj_tbl
                    if arrow_tables:
                        logger.info(f"Running metric aggregator: {metric_aggregator.name}")
                        metric_aggregator.aggregate_from_arrow_tables(arrow_tables)
                        continue

            in_mem_dfs = (
                lookup_written_metric_parquets(self._metric_save_path, challenge_metrics, projected_cols)
                if fast_mode and not s3_save_path
                else None
            )
            cache_key: Optional[Tuple[Tuple[str, ...], Optional[Tuple[str, ...]]]] = (
                (
                    tuple(str(p) for p in challenge_metrics),
                    tuple(projected_cols) if projected_cols is not None else None,
                )
                if fast_mode and not s3_save_path and in_mem_dfs is None
                else None
            )
            if in_mem_dfs is not None:
                need_copy = len(self._metric_aggregators) > 1
                for metric_name, proj_df in in_mem_dfs.items():
                    stat_name = metric_name
                    try:
                        if len(proj_df):
                            stat_name = proj_df["metric_statistics_name"].iloc[0]
                    except (IndexError, KeyError, Exception):
                        stat_name = metric_name
                    metric_dataframes[stat_name] = MetricStatisticsDataFrame(
                        metric_statistic_name=stat_name,
                        metric_statistics_dataframe=proj_df.copy(deep=False) if need_copy else proj_df,
                    )
            elif cache_key is not None and cache_key in disk_load_cache:
                for stat_name, cached_msdf in disk_load_cache[cache_key]:
                    metric_dataframes[stat_name] = MetricStatisticsDataFrame(
                        metric_statistic_name=stat_name,
                        metric_statistics_dataframe=cached_msdf.metric_statistics_dataframe.copy(deep=False),
                    )
            elif fast_mode and not s3_save_path and len(challenge_metrics) >= 2:
                from nuplan._fast.hardware import compute_conservative_workers

                n_rd = min(
                    16,
                    max(1, compute_conservative_workers(use_process_pool=False, workload="io")),
                    len(challenge_metrics),
                )
                if n_rd >= 2:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=n_rd) as rd_pool:
                        loaded = list(
                            rd_pool.map(lambda p: _load_metric_parquet_safe(p, projected_cols), challenge_metrics)
                        )
                else:
                    loaded = [_load_metric_parquet_safe(p, projected_cols) for p in challenge_metrics]
                need_copy = len(self._metric_aggregators) > 1
                cached_items: List[Tuple[str, MetricStatisticsDataFrame]] = []
                for file, metric_statistic_dataframe, err in loaded:
                    if metric_statistic_dataframe is not None:
                        stat_name = metric_statistic_dataframe.metric_statistic_name
                        if need_copy:
                            metric_dataframes[stat_name] = MetricStatisticsDataFrame(
                                metric_statistic_name=stat_name,
                                metric_statistics_dataframe=metric_statistic_dataframe.metric_statistics_dataframe.copy(
                                    deep=False
                                ),
                            )
                        else:
                            metric_dataframes[stat_name] = metric_statistic_dataframe
                        cached_items.append((stat_name, metric_statistic_dataframe))
                    elif err is not None:
                        logger.info(f"Cannot load the file: {file}, error: {err}")
                if cache_key is not None and cached_items:
                    disk_load_cache[cache_key] = cached_items
            else:
                for file in challenge_metrics:
                    # Skip loading if the file cannot be loaded as parquet format
                    _, metric_statistic_dataframe, err = _load_metric_parquet_safe(file, projected_cols)
                    if metric_statistic_dataframe is not None:
                        metric_dataframes[metric_statistic_dataframe.metric_statistic_name] = (
                            metric_statistic_dataframe
                        )
                    elif err is not None:
                        logger.info(f"Cannot load the file: {file}, error: {err}")

            if metric_dataframes:
                logger.info(f"Running metric aggregator: {metric_aggregator.name}")
                metric_aggregator(metric_dataframes=metric_dataframes)
            else:
                logger.warning(f"{metric_aggregator.name}: No metric files found for aggregation!")
                logger.warning(
                    "If you didn't expect this, ensure that the challenge name is part of your submitted job name."
                )

        if fast_mode and not s3_save_path:
            clear_written_metric_parquets(self._metric_save_path)
        end_time = time.perf_counter()
        elapsed_time_s = end_time - start_time
        time_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_time_s))
        logger.info(f"Metric aggregator: {time_str} [HH:MM:SS]")
