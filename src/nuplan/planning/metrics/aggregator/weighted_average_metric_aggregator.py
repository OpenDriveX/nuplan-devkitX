from __future__ import annotations

import logging
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from nuplan._fast.config import is_fast_enabled
from nuplan.common.utils.io_utils import safe_path_to_string
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.metrics.aggregator.abstract_metric_aggregator import AbstractMetricAggregator
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

if TYPE_CHECKING:
    import pandas

logger = logging.getLogger(__name__)
metric_aggregator_dict_column = Dict[str, Dict[str, Any]]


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
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"pandas"})


class WeightedAverageMetricAggregator(AbstractMetricAggregator):
    """Metric aggregator by implementing weighted sum."""

    _PARQUET_COLUMNS: Optional[Tuple[str, ...]] = (
        "metric_statistics_name",
        "scenario_name",
        "scenario_type",
        "log_name",
        "planner_name",
        "metric_score",
    )

    def __init__(
        self,
        name: str,
        metric_weights: Dict[str, float],
        file_name: str,
        aggregator_save_path: Path,
        multiple_metrics: List[str],
        challenge_name: Optional[str] = None,
    ):
        """
        Initializes the WeightedAverageMetricAggregator class.
        :param name: Metric aggregator name.
        :param metric_weights: Weights for each metric. Default would be 1.0.
        :param file_name: Saved file name.
        :param aggregator_save_path: Save path for this aggregated parquet file.
        :param multiple_metrics: A list if metric names used in multiple factor when computing scenario scores.
        :param challenge_name: Optional, name of the challenge the metrics refer to, if set will be part of the
        output file name and path.
        """
        self._name = name
        self._metric_weights = metric_weights
        self._file_name = file_name

        if not self._file_name.endswith('.parquet'):
            self._file_name += '.parquet'

        self._aggregator_save_path = aggregator_save_path

        self._challenge_name = challenge_name

        if not is_s3_path(self._aggregator_save_path):
            self._aggregator_save_path.mkdir(exist_ok=True, parents=True)
        self._aggregator_type = 'weighted_average'
        self._multiple_metrics = multiple_metrics
        self._parquet_file = self._aggregator_save_path / self._file_name

        #  Aggregated metric dataframe: <scenario types, metric scores>
        self._aggregated_metric_dataframe: Optional[pandas.DataFrame] = None
        self._aggregated_columns: Optional[Dict[str, List[Any]]] = None

    @property
    def aggregated_metric_dataframe(self) -> Optional[pandas.DataFrame]:
        """Return the aggregated metric dataframe."""
        if self._aggregated_metric_dataframe is None and self._aggregated_columns is not None:
            pandas = _get_lazy_attr("pandas")

            self._aggregated_metric_dataframe = pandas.DataFrame(data=self._aggregated_columns)
        return self._aggregated_metric_dataframe

    @property
    def name(self) -> str:
        """
        Return the metric aggregator name.
        :return the metric aggregator name.
        """
        return self._name

    @property
    def final_metric_score(self) -> Optional[float]:
        """Return the final metric score."""
        # The last column (bottom right) should always be the final metric score from this aggregator
        if self._aggregated_metric_dataframe is not None:
            return self._aggregated_metric_dataframe.iloc[-1, -1]  # type: ignore
        if self._aggregated_columns is not None:
            last_col = next(reversed(self._aggregated_columns.values()), None)
            if last_col:
                return last_col[-1]  # type: ignore
        logger.warning('The metric not yet aggregated.')
        return None

    def _get_metric_weight(self, metric_name: str) -> float:
        """
        Get metric weights.
        :param metric_name: The metric name.
        :return Weight for the metric.
        """
        # Check any metric name specified in the metric weight dictionary, if no then the weight would be
        # default weight or 1.0
        weight: Optional[float] = self._metric_weights.get(metric_name, None)
        metric_weight = self._metric_weights.get('default', 1.0) if weight is None else weight

        return metric_weight

    def _compute_scenario_score(self, scenario_metric_columns: metric_aggregator_dict_column) -> None:
        """
        Compute scenario scores.
        :param scenario_metric_columns: Scenario metric column in the format of {scenario_names: {metric_column:
        value}}.
        """
        excluded_columns = frozenset(
            ('log_name', 'planner_name', 'aggregator_type', 'scenario_type', 'num_scenarios', 'score')
        )
        multiple_metrics = frozenset(self._multiple_metrics) if self._multiple_metrics else None
        weight_cache: Dict[str, float] = {}
        get_weight = self._get_metric_weight
        for columns in scenario_metric_columns.values():
            metric_scores = 0.0
            sum_weights = 0.0
            multiple_factor = 1.0
            for column_key, column_value in columns.items():
                # Skip if column key is excluded or the value is None
                if column_key in excluded_columns or column_value is None:
                    continue
                if multiple_metrics is not None and column_key in multiple_metrics:
                    multiple_factor *= column_value
                else:
                    weight = weight_cache.get(column_key)
                    if weight is None:
                        weight = get_weight(metric_name=column_key)
                        assert weight is not None, f"Metric: {column_key} weight " f"should not be None!"
                        weight_cache[column_key] = weight
                    sum_weights += weight
                    metric_scores += weight * column_value
            weighted_average_score = metric_scores / sum_weights if sum_weights else 0.0
            columns['score'] = multiple_factor * weighted_average_score

    @staticmethod
    def _group_scenario_type_metric(
        scenario_metric_columns: metric_aggregator_dict_column,
    ) -> metric_aggregator_dict_column:
        """
        Group scenario type metric columns in the format of {scenario_type: {metric_columns: value}}.
        :param scenario_metric_columns: Scenario metric columns in the format of {scenario_name: {metric_columns:
        value}}.
        :return Metric columns based on scenario type.
        """
        # Transform to scenario_type: {}
        scenario_type_dicts: metric_aggregator_dict_column = defaultdict(lambda: defaultdict(list))
        total_scenarios = len(scenario_metric_columns)
        for scenario_name, columns in scenario_metric_columns.items():
            scenario_type = columns['scenario_type']
            scenario_type_dicts[scenario_type]['scenario_name'].append(scenario_name)
            for column_key, column_value in columns.items():
                scenario_type_dicts[scenario_type][column_key].append(column_value)

        # Column get only first index value
        common_columns = ['planner_name', 'aggregator_type', 'scenario_type']
        # Excluded columns
        excluded_columns = ['scenario_name']
        scenario_type_metric_columns: metric_aggregator_dict_column = defaultdict(lambda: defaultdict())
        for scenario_type, columns in scenario_type_dicts.items():
            for key, values in columns.items():
                if key in excluded_columns:
                    continue
                elif key in common_columns:
                    scenario_type_metric_columns[scenario_type][key] = values[0]
                elif key == 'log_name':
                    scenario_type_metric_columns[scenario_type][key] = None
                # Handle the column num_scenarios specifically
                elif key == 'num_scenarios':
                    scenario_type_metric_columns[scenario_type]['num_scenarios'] = len(values)
                else:
                    available_values: npt.NDArray[np.float64] = np.asarray(
                        [value for value in values if value is not None]
                    )
                    value: Optional[float] = float(np.sum(available_values)) if available_values.size > 0 else None
                    # Handle the column final_score specifically for weighted average by the number of scenarios later
                    if key == 'score' and value is not None:
                        # scenario_type_score = sum(scenario_final_score) / total number of scenarios
                        score_value: float = value / len(values) if total_scenarios else 0.0
                        scenario_type_metric_columns[scenario_type][key] = score_value
                    else:
                        scenario_type_metric_columns[scenario_type][key] = value

        return scenario_type_metric_columns

    @staticmethod
    def _group_final_score_metric(
        scenario_type_metric_columns: metric_aggregator_dict_column,
    ) -> metric_aggregator_dict_column:
        """
        Compute a final score based on a group of scenario types.
        :param scenario_type_metric_columns: Scenario type metric columns in the format of {scenario_type:
        {metric_column: value}}.
        :return A dictionary of final score in the format of {'final_score': {metric_column: value}}.
        """
        # Transform to final_score: {}
        final_score_dicts: metric_aggregator_dict_column = defaultdict(lambda: defaultdict(list))
        for scenario_type, columns in scenario_type_metric_columns.items():
            for column_key, column_value in columns.items():
                final_score_dicts['final_score'][column_key].append(column_value)

        final_score_metric_columns: metric_aggregator_dict_column = defaultdict(lambda: defaultdict())
        total_scenarios = sum(final_score_dicts['final_score']['num_scenarios'])
        # Column get only first index value
        common_columns = ['planner_name', 'aggregator_type']
        for final_score_column_name, columns in final_score_dicts.items():
            for key, values in columns.items():
                if key == 'scenario_type':
                    final_score_metric_columns[final_score_column_name][key] = 'final_score'
                elif key == 'log_name':
                    final_score_metric_columns[final_score_column_name][key] = None
                elif key in common_columns:
                    final_score_metric_columns[final_score_column_name][key] = values[0]
                elif key == 'num_scenarios':
                    final_score_metric_columns[final_score_column_name][key] = total_scenarios
                else:
                    available_values: List[float] = []
                    if key == 'score':
                        for value, num_scenario in zip(values, columns['num_scenarios']):
                            if value is not None:
                                available_values.append(value * num_scenario)
                    else:
                        available_values = [value for value in values if value is not None]

                    if not available_values:
                        total_values = None
                    else:
                        available_value_array: npt.NDArray[np.float64] = np.asarray(available_values)
                        total_values = np.sum(available_value_array) / total_scenarios

                    final_score_metric_columns[final_score_column_name][key] = total_values
        return final_score_metric_columns

    def _group_scenario_metrics(
        self, metric_dataframes: Dict[str, MetricStatisticsDataFrame], planner_name: str
    ) -> metric_aggregator_dict_column:
        """
        Group scenario metrics in the format of {scenario_name: {metric_column: value}}.
        :param metric_dataframes: A dict of metric dataframes.
        :param planner_name: A planner name.
        :return Dictionary column format in metric aggregator in {scenario_name: {metric_column: value}}.
        """
        metric_names = sorted(list(metric_dataframes.keys()))
        columns = {
            column: None
            for column in ['log_name', 'planner_name', 'aggregator_type', 'scenario_type', 'num_scenarios']
            + metric_names
            + ['score']
        }

        scenario_metric_columns: metric_aggregator_dict_column = {}
        if is_fast_enabled():
            pandas = _get_lazy_attr("pandas")

            agg_type = self._aggregator_type
            for metric_name, metric_dataframe in metric_dataframes.items():
                raw_df = getattr(metric_dataframe, 'metric_statistics_dataframe', None)
                if (
                    isinstance(raw_df, pandas.DataFrame)
                    and not raw_df.empty
                    and 'planner_name' in raw_df.columns
                    and 'scenario_type' in raw_df.columns
                    and 'log_name' in raw_df.columns
                    and 'metric_score' in raw_df.columns
                ):
                    planners_arr = raw_df['planner_name'].to_numpy()
                    mask = planners_arr == planner_name
                    if not mask.any():
                        continue
                    if mask.all():
                        n_hit = len(raw_df)
                        scen_names = (
                            raw_df['scenario_name'].tolist()
                            if 'scenario_name' in raw_df.columns
                            else [None] * n_hit
                        )
                        scen_types = raw_df['scenario_type'].tolist()
                        log_names = raw_df['log_name'].tolist()
                        scores = raw_df['metric_score'].tolist()
                    else:
                        idx_pos = np.flatnonzero(mask)
                        n_hit = len(idx_pos)
                        scen_names = (
                            raw_df['scenario_name'].to_numpy()[idx_pos].tolist()
                            if 'scenario_name' in raw_df.columns
                            else [None] * n_hit
                        )
                        scen_types = raw_df['scenario_type'].to_numpy()[idx_pos].tolist()
                        log_names = raw_df['log_name'].to_numpy()[idx_pos].tolist()
                        scores = raw_df['metric_score'].to_numpy()[idx_pos].tolist()
                    for scenario_name, scenario_type, log_name, score in zip(
                        scen_names, scen_types, log_names, scores
                    ):
                        row_dict = scenario_metric_columns.get(scenario_name)
                        if row_dict is None:
                            row_dict = columns.copy()
                            scenario_metric_columns[scenario_name] = row_dict
                        row_dict['log_name'] = log_name
                        row_dict['planner_name'] = planner_name
                        row_dict['scenario_type'] = scenario_type
                        row_dict['aggregator_type'] = agg_type
                        row_dict[metric_name] = score
                    continue
                dataframe = metric_dataframe.query_scenarios(planner_names=(planner_name,))
                if dataframe.empty:
                    continue
                scen_names = (
                    dataframe['scenario_name'].tolist()
                    if 'scenario_name' in dataframe.columns
                    else [None] * len(dataframe)
                )
                scen_types = dataframe['scenario_type'].tolist()
                log_names = dataframe['log_name'].tolist()
                planner_col = dataframe['planner_name'].tolist()
                scores = dataframe['metric_score'].tolist()
                for scenario_name, scenario_type, log_name, p_name, score in zip(
                    scen_names, scen_types, log_names, planner_col, scores
                ):
                    row_dict = scenario_metric_columns.get(scenario_name)
                    if row_dict is None:
                        row_dict = columns.copy()
                        scenario_metric_columns[scenario_name] = row_dict
                    row_dict['log_name'] = log_name
                    row_dict['planner_name'] = p_name
                    row_dict['scenario_type'] = scenario_type
                    row_dict['aggregator_type'] = agg_type
                    row_dict[metric_name] = score
            return scenario_metric_columns

        for metric_name, metric_dataframe in metric_dataframes.items():
            # Get only dataframe with the planner names only
            dataframe = metric_dataframe.query_scenarios(planner_names=tuple([planner_name]))
            for _, data in dataframe.iterrows():
                scenario_name = data.get('scenario_name')
                if scenario_name not in scenario_metric_columns:
                    scenario_metric_columns[scenario_name] = deepcopy(columns)
                scenario_type = data['scenario_type']
                scenario_metric_columns[scenario_name]['log_name'] = data['log_name']
                scenario_metric_columns[scenario_name]['planner_name'] = data['planner_name']
                scenario_metric_columns[scenario_name]['scenario_type'] = scenario_type
                scenario_metric_columns[scenario_name]['aggregator_type'] = self._aggregator_type
                scenario_metric_columns[scenario_name][metric_name] = data['metric_score']
        return scenario_metric_columns

    def __call__(self, metric_dataframes: Dict[str, MetricStatisticsDataFrame]) -> None:
        """
        Run an aggregator to generate an aggregated parquet file.
        :param metric_dataframes: A dictionary of metric name and dataframe.
        """
        # Get all planner names
        planner_names = sorted(
            list(
                {
                    planner_name
                    for metric_statistic_dataframe in metric_dataframes.values()
                    for planner_name in metric_statistic_dataframe.planner_names
                }
            )
        )

        weighted_average_dataframe_columns: Dict[str, List[Any]] = dict()
        for planner_name in planner_names:

            metric_names = sorted(list(metric_dataframes.keys())) + ['score']
            dataframe_columns: Dict[str, List[Any]] = {
                'scenario': [],
                'log_name': [],
                'scenario_type': [],
                'num_scenarios': [],
                'planner_name': [],
                'aggregator_type': [],
            }
            metric_name_columns: Dict[str, List[float]] = {metric_name: [] for metric_name in metric_names}
            dataframe_columns.update(metric_name_columns)
            # Group scenario metrics
            scenario_metric_columns = self._group_scenario_metrics(
                metric_dataframes=metric_dataframes, planner_name=planner_name
            )

            # Compute scenario scores
            self._compute_scenario_score(scenario_metric_columns=scenario_metric_columns)
            # Get metric columns based on scenario types
            scenario_type_metric_columns = self._group_scenario_type_metric(
                scenario_metric_columns=scenario_metric_columns
            )

            # Compute a final score based on scenario types
            scenario_type_final_metric_columns = self._group_final_score_metric(
                scenario_type_metric_columns=scenario_type_metric_columns
            )

            # Append scenario type metric columns to scenario metric columns
            scenario_metric_columns.update(scenario_type_metric_columns)

            # Append final_score metric columns to scenario metric columns
            scenario_metric_columns.update(scenario_type_final_metric_columns)

            # Arrange columns into dict format
            for scenario_name, columns in scenario_metric_columns.items():
                dataframe_columns['scenario'].append(scenario_name)
                for key, value in columns.items():
                    dataframe_columns[key].append(value)
            if not weighted_average_dataframe_columns:
                weighted_average_dataframe_columns.update(dataframe_columns)
            else:
                for column_name, value in weighted_average_dataframe_columns.items():
                    value += dataframe_columns[column_name]
        # Convert to pandas dataframe
        pandas = _get_lazy_attr("pandas")

        self._aggregated_columns = None
        self._aggregated_metric_dataframe = pandas.DataFrame(data=weighted_average_dataframe_columns)

        # Save to a parquet file
        self._save_parquet(dataframe=self._aggregated_metric_dataframe, save_path=self._parquet_file)

    def aggregate_from_arrow_tables(self, arrow_tables: Dict[str, Any]) -> None:
        """Zero-pandas Arrow fast path producing a parquet file bit-identical to ``__call__``."""
        import pyarrow as pa
        import pyarrow.parquet as pq

        planner_set = set()
        col_cache: Dict[str, Tuple[List[Any], List[Any], List[Any], List[Any], List[Any], bool]] = {}
        for stat_name, tbl in arrow_tables.items():
            if tbl.num_rows == 0:
                continue
            names = set(tbl.column_names)
            p_col = tbl.column("planner_name")
            p_has_null = p_col.null_count > 0
            p_list = p_col.to_pylist()
            for p in p_list:
                if p is not None:
                    planner_set.add(p)
            s_names = tbl.column("scenario_name").to_pylist() if "scenario_name" in names else [None] * tbl.num_rows
            s_types = tbl.column("scenario_type").to_pylist()
            l_names = tbl.column("log_name").to_pylist()
            score_col = tbl.column("metric_score")
            if score_col.null_count > 0 and (
                pa.types.is_floating(score_col.type) or pa.types.is_integer(score_col.type)
            ):
                scores = [float("nan") if x is None else float(x) for x in score_col.to_pylist()]
            else:
                scores = score_col.to_pylist()
            col_cache[stat_name] = (p_list, s_names, s_types, l_names, scores, p_has_null)

        planner_names = sorted(planner_set)
        metric_names_sorted = sorted(arrow_tables.keys())
        agg_type = self._aggregator_type
        template_columns = {
            column: None
            for column in ['log_name', 'planner_name', 'aggregator_type', 'scenario_type', 'num_scenarios']
            + metric_names_sorted
            + ['score']
        }

        weighted_average_dataframe_columns: Dict[str, List[Any]] = {}
        for planner_name in planner_names:
            metric_names = metric_names_sorted + ['score']
            dataframe_columns: Dict[str, List[Any]] = {
                'scenario': [],
                'log_name': [],
                'scenario_type': [],
                'num_scenarios': [],
                'planner_name': [],
                'aggregator_type': [],
            }
            for metric_name in metric_names:
                dataframe_columns[metric_name] = []

            scenario_metric_columns: metric_aggregator_dict_column = {}
            for metric_name in arrow_tables.keys():
                cached = col_cache.get(metric_name)
                if cached is None:
                    continue
                p_list, scen_names, scen_types, log_names, scores, p_has_null = cached
                if len(planner_names) == 1 and not p_has_null:
                    for scenario_name, scenario_type, log_name, score in zip(
                        scen_names, scen_types, log_names, scores
                    ):
                        row_dict = scenario_metric_columns.get(scenario_name)
                        if row_dict is None:
                            row_dict = template_columns.copy()
                            scenario_metric_columns[scenario_name] = row_dict
                        row_dict['log_name'] = log_name
                        row_dict['planner_name'] = planner_name
                        row_dict['scenario_type'] = scenario_type
                        row_dict['aggregator_type'] = agg_type
                        row_dict[metric_name] = score
                else:
                    for p_name, scenario_name, scenario_type, log_name, score in zip(
                        p_list, scen_names, scen_types, log_names, scores
                    ):
                        if p_name != planner_name:
                            continue
                        row_dict = scenario_metric_columns.get(scenario_name)
                        if row_dict is None:
                            row_dict = template_columns.copy()
                            scenario_metric_columns[scenario_name] = row_dict
                        row_dict['log_name'] = log_name
                        row_dict['planner_name'] = p_name
                        row_dict['scenario_type'] = scenario_type
                        row_dict['aggregator_type'] = agg_type
                        row_dict[metric_name] = score

            self._compute_scenario_score(scenario_metric_columns=scenario_metric_columns)
            scenario_type_metric_columns = self._group_scenario_type_metric(
                scenario_metric_columns=scenario_metric_columns
            )
            scenario_type_final_metric_columns = self._group_final_score_metric(
                scenario_type_metric_columns=scenario_type_metric_columns
            )
            scenario_metric_columns.update(scenario_type_metric_columns)
            scenario_metric_columns.update(scenario_type_final_metric_columns)

            for scenario_name, columns in scenario_metric_columns.items():
                dataframe_columns['scenario'].append(scenario_name)
                for key, value in columns.items():
                    dataframe_columns[key].append(value)

            if not weighted_average_dataframe_columns:
                weighted_average_dataframe_columns.update(dataframe_columns)
            else:
                for column_name, value in weighted_average_dataframe_columns.items():
                    value += dataframe_columns[column_name]

        self._aggregated_columns = weighted_average_dataframe_columns
        self._aggregated_metric_dataframe = None

        if not weighted_average_dataframe_columns or is_s3_path(self._parquet_file):
            pandas = _get_lazy_attr("pandas")

            self._aggregated_metric_dataframe = pandas.DataFrame(data=weighted_average_dataframe_columns)
            self._save_parquet(dataframe=self._aggregated_metric_dataframe, save_path=self._parquet_file)
            return

        from nuplan._fast.arrow_nopandas import pa_f64_from_numpy, pa_str_from_seq
        from nuplan._fast.metrics import _get_pandas_pyarrow_str_type

        str_pa_type = _get_pandas_pyarrow_str_type(pa)
        str_cols = frozenset(('scenario', 'log_name', 'scenario_type', 'planner_name', 'aggregator_type'))
        pa_arrays = []
        pa_names = []
        for col_name, col_vals in weighted_average_dataframe_columns.items():
            pa_names.append(col_name)
            if col_name in str_cols:
                pa_arrays.append(pa_str_from_seq(pa, col_vals, str_pa_type))
            elif all(x is None for x in col_vals):
                pa_arrays.append(pa.nulls(len(col_vals), type=pa.null()))
            else:
                pa_arrays.append(
                    pa_f64_from_numpy(pa, [np.nan if x is None else float(x) for x in col_vals], nan_as_null=True)
                )
        pq.write_table(pa.Table.from_arrays(pa_arrays, names=pa_names), safe_path_to_string(self._parquet_file))

    def read_parquet(self) -> None:
        """Read a parquet file."""
        pandas = _get_lazy_attr("pandas")

        self._aggregated_columns = None
        self._aggregated_metric_dataframe = pandas.read_parquet(self._parquet_file)

    @property
    def parquet_file(self) -> Path:
        """Inherited, see superclass"""
        return self._parquet_file

    @property
    def challenge(self) -> Optional[str]:
        """Inherited, see superclass"""
        return self._challenge_name
