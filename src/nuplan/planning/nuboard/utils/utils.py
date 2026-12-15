import logging
import math
from pathlib import Path
from typing import Any, Iterable, List, Optional

import numpy as np
import pandas as pd

from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.nuboard.base.data_class import NuBoardFile

logger = logging.getLogger(__name__)


def sanitize_text_label(value: Any, default: Optional[str] = "") -> Optional[str]:
    """
    Sanitize an optional label/text value before passing it to Bokeh 3 string properties.

    Converts ``None``, floating-point/pandas ``NaN``/``NA`` values, empty strings, and literal
    ``"nan"`` strings into ``default`` so Bokeh 3 never receives ``float("nan")`` or ``"nan"``.
    :param value: Candidate text or DataFrame scalar value.
    :param default: Fallback value when ``value`` is missing or NaN.
    :return: Sanitized string or ``default``.
    """
    if value is None:
        return default
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() == "nan":
            return default
        return value
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return default
        return str(value)
    try:
        na_check = pd.isna(value)
        if isinstance(na_check, (bool, np.bool_)) and na_check:
            return default
    except (TypeError, ValueError):
        pass
    text = str(value)
    stripped = text.strip()
    if not stripped or stripped.lower() == "nan":
        return default
    return text


def extract_first_valid_text(values: Iterable[Any], default: str = "") -> str:
    """
    Return the first non-empty, non-NaN string from ``values``, or ``default`` if none exist.
    :param values: Iterable of candidate scalar values (e.g. a pandas Series column).
    :param default: Fallback string when all entries are missing/NaN.
    :return: First valid string or ``default``.
    """
    for value in values:
        cleaned = sanitize_text_label(value, default=None)
        if cleaned:
            return cleaned
    return default


def is_missing_scalar(value: Any) -> bool:
    """
    Return True when a DataFrame cell value is ``None`` or a scalar ``NaN``/``NA``.
    Safe on non-scalar entries such as lists or NumPy arrays (returns False for those).
    """
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return False
    try:
        na_check = pd.isna(value)
        return bool(na_check) if isinstance(na_check, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def metric_statistics_reader(parquet_file: Path) -> MetricStatisticsDataFrame:
    """
    Reader for a metric statistic parquet file.
    :param parquet_file: Parquet file path to read.
    :return MetricStatisticsDataFrame.
    """
    data_frame = MetricStatisticsDataFrame.load_parquet(parquet_file)
    return data_frame


def metric_aggregator_reader(parquet_file: Path) -> pd.DataFrame:
    """
    Reader for a metric aggregator parquet file.
    :param parquet_file: Parquet file path to read.
    :return Pandas data frame.
    """
    data_frame = pd.read_parquet(parquet_file)
    return data_frame


def check_nuboard_file_paths(main_paths: List[str]) -> List[Path]:
    """
    Check if given file paths are valid nuBoard files.
    :param main_paths: A list of file paths.
    :return A list of available nuBoard files.
    """
    available_paths = []
    for main_path in main_paths:
        main_folder_path: Path = Path(main_path)
        if main_folder_path.is_dir():
            # Search for nuboard event files.
            files = list(main_folder_path.iterdir())
            event_files = [file for file in files if file.name.endswith(NuBoardFile.extension())]

            if len(event_files) > 0:
                # Descending order.
                event_files = sorted(event_files, reverse=True)
                # Load the first file only.
                available_paths.append(event_files[0])
        elif main_folder_path.is_file() and main_folder_path.name.endswith(NuBoardFile.extension()):
            available_paths.append(main_folder_path)
        else:
            raise RuntimeError(f"{str(main_folder_path)} is not a valid nuBoard file")

        if len(available_paths) == 0:
            logger.info("No available nuBoard files are found.")

    return available_paths


def read_nuboard_file_paths(file_paths: List[Path]) -> List[NuBoardFile]:
    """
    Read a list of file paths to NuBoardFile data class.
    :param file_paths: A list of file paths.
    :return A list of NuBoard files.
    """
    nuboard_files = []
    for file_path in file_paths:
        nuboard_file = NuBoardFile.load_nuboard_file(file_path)
        nuboard_file.current_path = file_path.parents[0]
        nuboard_files.append(nuboard_file)

    return nuboard_files
