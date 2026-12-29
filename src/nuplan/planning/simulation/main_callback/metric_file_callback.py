import concurrent.futures
import logging
import os
import pathlib
import pickle
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from nuplan._fast.config import is_exact_math_mode, is_fast_enabled
from nuplan._fast.metric_handoff import (
    PROJECTED_AGG_COLUMNS,
    consume_pending_metric_handoff,
    is_parquet_handoff_active,
    publish_written_metric_parquets,
)
from nuplan.common.utils.io_utils import (
    delete_file,
    list_files_in_directory,
    path_exists,
    read_pickle,
    safe_path_to_string,
)
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.metrics.metric_engine import JSON_FILE_EXTENSION
from nuplan.planning.simulation.main_callback.abstract_main_callback import AbstractMainCallback

logger = logging.getLogger(__name__)


def _get_lazy_attr(name: str) -> Any:
    """Resolve a lazily imported module attribute while respecting monkeypatches."""
    module_globals = globals()
    if name in module_globals:
        return module_globals[name]
    return __getattr__(name)


def __getattr__(name: str) -> Any:
    if name == "pandas":
        import pandas

        globals()["pandas"] = pandas
        return pandas
    if name == "MetricFileFastAggregator":
        from nuplan._fast.metrics import MetricFileFastAggregator

        globals()["MetricFileFastAggregator"] = MetricFileFastAggregator
        return MetricFileFastAggregator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"pandas", "MetricFileFastAggregator"})


def _concat_pa_tables_safe(tbl_list: List[Any]) -> Tuple[Any, bool]:
    """Concatenate PyArrow tables with permissive schema promotion and pandas fallback."""
    import pyarrow as pa

    if len(tbl_list) == 1:
        return tbl_list[0], True
    try:
        return pa.concat_tables(tbl_list, promote_options="permissive"), True
    except Exception:
        try:
            return pa.concat_tables(tbl_list, promote=True), True
        except Exception:
            pandas = _get_lazy_attr("pandas")

            return pandas.concat([t.to_pandas() for t in tbl_list], ignore_index=True), False


class MetricFileCallback(AbstractMainCallback):
    """Callback to handle metric files at the end of process."""

    def __init__(
        self, metric_file_output_path: str, scenario_metric_paths: List[str], delete_scenario_metric_files: bool = False
    ):
        """
        Constructor of MetricFileCallback.
        Output path can be local or s3.
        :param metric_file_output_path: Path to save integrated metric files.
        :param scenario_metric_paths: A list of paths with scenario metric files.
        :param delete_scenario_metric_files: Set True to delete scenario metric files.
        """
        self._metric_file_output_path = pathlib.Path(metric_file_output_path)
        if not is_s3_path(self._metric_file_output_path):
            self._metric_file_output_path.mkdir(exist_ok=True, parents=True)

        self._scenario_metric_paths = [
            pathlib.Path(scenario_metric_path) for scenario_metric_path in scenario_metric_paths
        ]
        self._delete_scenario_metric_files = delete_scenario_metric_files

    def on_run_simulation_end(self) -> None:
        """Callback before end of the main function."""
        start_time = time.perf_counter()

        fast_mode = is_fast_enabled()

        # Integrate scenario metric files into metric statistic files
        metrics = defaultdict(list)
        fast_aggregator: Optional[Any] = None
        pending_pa_tables: Dict[str, List[Any]] = {}

        def _get_fast_aggregator() -> Any:
            nonlocal fast_aggregator
            if fast_aggregator is None:
                aggregator_cls = _get_lazy_attr("MetricFileFastAggregator")

                fast_aggregator = aggregator_cls()
            return fast_aggregator

        # Stop if no metric path exists
        exact_mode = is_exact_math_mode()
        for scenario_metric_path in self._scenario_metric_paths:
            # If it's an dir in S3, path_exists will be False but there may be files
            s3_dir = is_s3_path(scenario_metric_path)
            if fast_mode and not s3_dir:
                dir_tables, dir_records = consume_pending_metric_handoff(scenario_metric_path)
                for mname, tbls in dir_tables.items():
                    pending_pa_tables.setdefault(mname, []).extend(tbls)
                if dir_records:
                    agg = _get_fast_aggregator()
                    for rec_batch in dir_records:
                        agg.add_records(rec_batch)
            if not s3_dir and not path_exists(scenario_metric_path):
                continue

            metric_files = list_files_in_directory(scenario_metric_path)
            if exact_mode:
                metric_files = sorted(metric_files, key=lambda p: p.name)
            valid_files = [p for p in metric_files if p.name.endswith(JSON_FILE_EXTENSION)]
            if not valid_files:
                continue

            if fast_mode and not s3_dir:
                agg = _get_fast_aggregator()

                def _read_local_bytes(path: pathlib.Path) -> bytes:
                    return path.read_bytes()

                if len(valid_files) >= 16:
                    from nuplan._fast.hardware import compute_conservative_workers

                    n_io = min(8, compute_conservative_workers(use_process_pool=False, workload="io"), len(valid_files))
                    with concurrent.futures.ThreadPoolExecutor(max_workers=n_io) as io_pool:
                        for raw in io_pool.map(
                            _read_local_bytes, valid_files, chunksize=max(1, len(valid_files) // (n_io * 4))
                        ):
                            agg.add_records(pickle.loads(raw))
                        # Defer unlinking until every temp file has been read, unpickled, and aggregated.
                        if self._delete_scenario_metric_files:
                            list(
                                io_pool.map(
                                    os.unlink, valid_files, chunksize=max(1, len(valid_files) // (n_io * 4))
                                )
                            )
                else:
                    for scenario_metric_file in valid_files:
                        agg.add_records(pickle.loads(_read_local_bytes(scenario_metric_file)))
                    if self._delete_scenario_metric_files:
                        for scenario_metric_file in valid_files:
                            os.unlink(scenario_metric_file)
            else:
                for scenario_metric_file in valid_files:
                    json_dataframe = read_pickle(scenario_metric_file)
                    if fast_mode:
                        _get_fast_aggregator().add_records(json_dataframe)
                    else:
                        pandas = _get_lazy_attr("pandas")

                        for dataframe in json_dataframe:
                            pandas_dataframe = pandas.DataFrame(dataframe)
                            metrics[dataframe['metric_statistics_name']].append(pandas_dataframe)

                    # Delete the temp file
                    if self._delete_scenario_metric_files:
                        delete_file(scenario_metric_file)

        if fast_mode:
            out_s3 = is_s3_path(self._metric_file_output_path)
            if not out_s3:
                payloads = fast_aggregator.prepare_parquet_payloads() if fast_aggregator is not None else []
                if pending_pa_tables:
                    payload_map: Dict[str, Tuple[Any, bool]] = {m: (p, is_pa) for m, p, is_pa in payloads}
                    for mname, tbls in pending_pa_tables.items():
                        merged_obj, merged_is_pa = _concat_pa_tables_safe(tbls)
                        existing = payload_map.get(mname)
                        if existing is None:
                            payload_map[mname] = (merged_obj, merged_is_pa)
                        else:
                            ex_obj, ex_is_pa = existing
                            if merged_is_pa and ex_is_pa:
                                payload_map[mname] = _concat_pa_tables_safe([merged_obj, ex_obj])
                            else:
                                pandas = _get_lazy_attr("pandas")

                                m_df = merged_obj.to_pandas() if merged_is_pa else merged_obj
                                e_df = ex_obj.to_pandas() if ex_is_pa else ex_obj
                                combined_df = pandas.concat([m_df, e_df], ignore_index=True)
                                payload_map[mname] = (combined_df, False)
                    payloads = [(m, obj, is_pa) for m, (obj, is_pa) in payload_map.items()]
                if payloads:
                    import pyarrow.parquet as pq

                    proj_cols_list = list(PROJECTED_AGG_COLUMNS)
                    proj_cols_set = set(PROJECTED_AGG_COLUMNS)
                    publish_active = is_parquet_handoff_active(self._metric_file_output_path)
                    published_entries: Dict[str, Tuple[int, int, str, Any]] = {}
                    pub_lock = __import__("threading").Lock()

                    def _write_payload(item: Tuple[str, Any, bool]) -> None:
                        metric_name, payload, is_pa = item
                        save_path_obj = self._metric_file_output_path / (metric_name + '.parquet')
                        save_path = safe_path_to_string(save_path_obj)
                        if is_pa:
                            pq.write_table(payload, save_path)
                        else:
                            payload.to_parquet(save_path)
                        if not publish_active:
                            return
                        try:
                            st = os.stat(save_path)
                            if is_pa:
                                avail = set(payload.column_names)
                                if proj_cols_set.issubset(avail):
                                    # Keep lightweight Arrow projection (zero pandas conversion/import!).
                                    proj_tbl = payload.select(proj_cols_list)
                                    with pub_lock:
                                        published_entries[os.path.realpath(save_path)] = (
                                            st.st_mtime_ns,
                                            st.st_size,
                                            metric_name,
                                            proj_tbl,
                                        )
                            elif hasattr(payload, "columns") and proj_cols_set.issubset(payload.columns):
                                proj_df = payload.loc[:, proj_cols_list].copy()
                                with pub_lock:
                                    published_entries[os.path.realpath(save_path)] = (
                                        st.st_mtime_ns,
                                        st.st_size,
                                        metric_name,
                                        proj_df,
                                    )
                        except OSError:
                            pass

                    if len(payloads) >= 2:
                        from nuplan._fast.hardware import compute_conservative_workers

                        n_wr = min(
                            24,
                            max(1, compute_conservative_workers(use_process_pool=False, workload="io")),
                            len(payloads),
                        )
                        if n_wr >= 2:
                            with concurrent.futures.ThreadPoolExecutor(max_workers=n_wr) as wr_pool:
                                list(wr_pool.map(_write_payload, payloads))
                        else:
                            for payload in payloads:
                                _write_payload(payload)
                    else:
                        _write_payload(payloads[0])
                    if published_entries:
                        publish_written_metric_parquets(self._metric_file_output_path, published_entries)
            else:
                pandas = _get_lazy_attr("pandas")

                finalized = fast_aggregator.finalize() if fast_aggregator is not None else {}
                for mname, tbls in pending_pa_tables.items():
                    import pyarrow as pa

                    tbl = tbls[0] if len(tbls) == 1 else pa.concat_tables(tbls)
                    df_t = tbl.to_pandas()
                    if mname in finalized:
                        finalized[mname] = pandas.concat([df_t, finalized[mname]], ignore_index=True)
                    else:
                        finalized[mname] = df_t
                for metric_statistics_name, concat_pandas in finalized.items():
                    save_path = self._metric_file_output_path / (metric_statistics_name + '.parquet')
                    concat_pandas.to_parquet(safe_path_to_string(save_path))
        else:
            pandas = _get_lazy_attr("pandas")

            for metric_statistics_name, dataframe in metrics.items():
                save_path = self._metric_file_output_path / (metric_statistics_name + '.parquet')
                concat_pandas = pandas.concat([*dataframe], ignore_index=True)
                concat_pandas.to_parquet(safe_path_to_string(save_path))

        end_time = time.perf_counter()
        elapsed_time_s = end_time - start_time
        time_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_time_s))
        logger.info(f"Metric files integration: {time_str} [HH:MM:SS]")
