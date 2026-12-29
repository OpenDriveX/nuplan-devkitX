from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from nuplan.common.utils.io_utils import safe_path_to_string

if TYPE_CHECKING:
    import pandas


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


@dataclass
class MetricStatisticsDataFrame:
    """Metric statistics data frame class."""

    metric_statistic_name: str
    metric_statistics_dataframe: pandas.DataFrame
    time_series_unit_column: ClassVar[str] = 'time_series_unit'
    time_series_timestamp_column: ClassVar[str] = 'time_series_timestamps'
    time_series_values_column: ClassVar[str] = 'time_series_values'
    time_series_selected_frames_column: ClassVar[str] = 'time_series_selected_frames'

    def __eq__(self, other: object) -> bool:
        """Compare equality."""
        if not isinstance(other, MetricStatisticsDataFrame):
            return NotImplemented

        return self.metric_statistic_name == other.metric_statistic_name and self.metric_statistics_dataframe.equals(
            other.metric_statistics_dataframe
        )

    def __hash__(self) -> int:
        """Implement hash for caching."""
        return hash(self.metric_statistic_name) + id(self.metric_statistics_dataframe)

    @classmethod
    def load_parquet(cls, parquet_path: Path, columns: Optional[List[str]] = None) -> MetricStatisticsDataFrame:
        """
        Load a parquet file to this class.
        The path can be local or s3.
        :param parquet_path: A path to a parquet file.
        :param columns: Optional subset of columns to project during parquet reading.
        """
        pandas = _get_lazy_attr("pandas")

        path_str = safe_path_to_string(parquet_path)
        data_frame = pandas.read_parquet(path=path_str, columns=columns) if columns is not None else pandas.read_parquet(path=path_str)
        try:
            # Check if any rows.
            if not len(data_frame):
                raise IndexError

            # Load the main name of the metric statistics name by reading the first row.
            metric_statistics_name = data_frame['metric_statistics_name'][0]
        except (IndexError, Exception):
            # if failed to load the file, then we Assume the parquet file name is the metric statistic name
            metric_statistics_name = parquet_path.stem

        return MetricStatisticsDataFrame(
            metric_statistic_name=metric_statistics_name, metric_statistics_dataframe=data_frame
        )

    @lru_cache
    def query_scenarios(
        self,
        scenario_names: Optional[Tuple[str]] = None,
        scenario_types: Optional[Tuple[str]] = None,
        planner_names: Optional[Tuple[str]] = None,
        log_names: Optional[Tuple[str]] = None,
    ) -> pandas.DataFrame:
        """
        Query scenarios with a list of scenario types and planner names.
        :param scenario_names: A tuple of scenario names.
        :param scenario_types: A tuple of scenario types.
        :param planner_names: A tuple of planner names.
        :param log_names: A tuple of log names.
        :return Pandas dataframe after filtering.
        """
        if not scenario_names and not scenario_types and not planner_names:
            return self.metric_statistics_dataframe

        df = self.metric_statistics_dataframe
        # Fast path: single-planner dataset queried for its sole planner avoids boolean mask + copy.
        if (
            not scenario_names
            and not scenario_types
            and not log_names
            and planner_names
            and len(planner_names) == 1
        ):
            pnames = self.planner_names
            if len(pnames) == 1 and pnames[0] == planner_names[0]:
                return df
        mask: Optional[npt.NDArray[np.bool_]] = None
        if scenario_names:
            m = df['scenario_name'].isin(scenario_names).to_numpy(dtype=np.bool_, copy=False)
            mask = m if mask is None else (mask & m)
        if scenario_types:
            m = df['scenario_type'].isin(scenario_types).to_numpy(dtype=np.bool_, copy=False)
            mask = m if mask is None else (mask & m)
        if planner_names:
            m = df['planner_name'].isin(planner_names).to_numpy(dtype=np.bool_, copy=False)
            mask = m if mask is None else (mask & m)
        if log_names:
            m = df['log_name'].isin(log_names).to_numpy(dtype=np.bool_, copy=False)
            mask = m if mask is None else (mask & m)
        return df if mask is None else df.loc[mask]

    @cached_property
    def metric_statistics_names(self) -> List[str]:
        """Return metric statistic names."""
        return list(self.metric_statistics_dataframe['metric_statistics_name'].unique())

    @cached_property
    def metric_computator(self) -> str:
        """Return metric computator."""
        if len(self.metric_statistics_dataframe):
            return self.metric_statistics_dataframe["metric_computator"][0]  # type: ignore
        else:
            raise IndexError("No available records found!")

    @cached_property
    def metric_category(self) -> str:
        """Return metric category."""
        if len(self.metric_statistics_dataframe):
            return self.metric_statistics_dataframe["metric_category"][0]  # type: ignore
        else:
            raise IndexError("No available records found!")

    @cached_property
    def metric_score_unit(self) -> str:
        """Return metric score unit."""
        return self.metric_statistics_dataframe["metric_score_unit"][0]  # type: ignore

    @cached_property
    def scenario_types(self) -> List[str]:
        """Return a list of scenario types."""
        return list(self.metric_statistics_dataframe["scenario_type"].unique())

    @cached_property
    def scenario_names(self) -> List[str]:
        """Return a list of scenario names."""
        return list(self.metric_statistics_dataframe["scenario_name"])

    @cached_property
    def column_names(self) -> List[str]:
        """Return a list of column names in a table."""
        return list(self.metric_statistics_dataframe.columns)

    @cached_property
    def statistic_names(self) -> List[str]:
        """Return a list of statistic names in a table."""
        return [col.split('_stat_type')[0] for col in self.column_names if '_stat_type' in col]

    @cached_property
    def time_series_headers(self) -> List[str]:
        """Return time series headers."""
        return [self.time_series_unit_column, self.time_series_timestamp_column, self.time_series_values_column]

    @cached_property
    def get_time_series_selected_frames(self) -> Optional[List[int]]:
        """Return selected frames in time series."""
        try:
            return self.metric_statistics_dataframe[self.time_series_selected_frames_column].iloc[0]  # type: ignore
        except KeyError:
            return None

    @cached_property
    def time_series_dataframe(self) -> pandas.DataFrame:
        """Return time series dataframe."""
        return self.metric_statistics_dataframe.loc[:, self.time_series_headers]

    @lru_cache
    def statistics_dataframe(self, statistic_names: Optional[Tuple[str]] = None) -> pandas.DataFrame:
        """
        Return statistics columns
        :param statistic_names: A list of statistic names to query
        :return Pandas dataframe after querying.
        """
        if statistic_names:
            return self.metric_statistics_dataframe[statistic_names]

        statistic_headers = []
        for column_name in self.column_names:
            for statistic_name in self.statistic_names:
                if statistic_name in column_name:
                    statistic_headers.append(column_name)
                    continue

        return self.metric_statistics_dataframe[statistic_headers]

    @cached_property
    def planner_names(self) -> List[str]:
        """Return a list of planner names."""
        return list(self.metric_statistics_dataframe['planner_name'].unique())
