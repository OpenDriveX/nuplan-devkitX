from __future__ import annotations

from abc import ABCMeta, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

from nuplan.common.utils.io_utils import safe_path_to_string
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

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
    if name == "pyarrow":
        import pyarrow

        globals()["pyarrow"] = pyarrow
        return pyarrow
    if name == "pq":
        import pyarrow.parquet as pq

        globals()["pq"] = pq
        return pq
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"pandas", "pyarrow", "pq"})


class AbstractMetricAggregator(metaclass=ABCMeta):
    """Interface for metric aggregator"""

    @property
    @abstractmethod
    def name(self) -> str:
        """
        Returns the metric aggregator name
        :return the metric aggregator name.
        """
        pass

    @property
    @abstractmethod
    def final_metric_score(self) -> Optional[float]:
        """Returns the final metric score."""
        pass

    @abstractmethod
    def __call__(self, metric_dataframes: Dict[str, MetricStatisticsDataFrame]) -> None:
        """
        Run an aggregator to generate an aggregated parquet file
        :param metric_dataframes: A dictionary of metric name and dataframe.
        """
        pass

    @staticmethod
    def _save_with_metadata(dataframe: pandas.DataFrame, save_path: Path, metadata: Dict[str, str]) -> None:
        """
        Save to a parquet file with additional metadata using pyarrow
        :param dataframe: Pandas dataframe
        :param save_path: Path to save the dataframe.
        """
        pyarrow = _get_lazy_attr("pyarrow")
        pq = _get_lazy_attr("pq")

        pyarrow_table = pyarrow.Table.from_pandas(df=dataframe)
        schema_metadata = pyarrow_table.schema.metadata
        schema_metadata.update(metadata)
        updated_schema = pyarrow_table.schema.with_metadata(schema_metadata)
        pyarrow_table = pyarrow_table.cast(updated_schema)
        pq.write_table(pyarrow_table, str(save_path))

    @staticmethod
    def _save_parquet(dataframe: pandas.DataFrame, save_path: Path) -> None:
        """
        Save dataframe to a parquet file.
        The path can be local or s3.
        :param dataframe: Pandas dataframe.
        :param save_path: Path to save the dataframe.
        """
        dataframe.to_parquet(safe_path_to_string(save_path))

    @abstractmethod
    def read_parquet(self) -> None:
        """Read a parquet file, and update the dataframe."""
        pass

    @property
    @abstractmethod
    def parquet_file(self) -> Path:
        """Getter for the path to the generated parquet file."""
        pass

    @property
    @abstractmethod
    def challenge(self) -> Optional[str]:
        """Returns the name of the challenge, if applicable."""
        pass
