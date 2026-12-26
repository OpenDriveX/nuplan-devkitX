import logging
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
from bokeh.document.document import Document
from bokeh.models import ColumnDataSource, DataTable, TableColumn

from nuplan.planning.nuboard.base.base_tab import BaseTab
from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
from nuplan.planning.nuboard.tabs.config.overview_tab_config import (
    OVERVIEW_PLANNER_CHECKBOX_GROUP_NAME,
    OverviewAggregatorData,
    OverviewTabDataTableConfig,
    OverviewTabDefaultDataSourceDictConfig,
    OverviewTabExperimentTableColumnConfig,
    OverviewTabPlannerTableColumnConfig,
    OverviewTabScenarioTypeTableColumnConfig,
)
from nuplan.planning.nuboard.utils.utils import is_missing_scalar, sanitize_text_label

logger = logging.getLogger(__name__)


class OverviewTab(BaseTab):
    """Overview tab in nuBoard."""

    def __init__(self, doc: Document, experiment_file_data: ExperimentFileData):
        """
        Overview tab to visualize general metric results about simulation.
        :param doc: Bokeh HTML document.
        :param experiment_file_data: Experiment file data.
        """
        super().__init__(doc=doc, experiment_file_data=experiment_file_data)

        self._aggregator_metric_data: Dict[str, List[OverviewAggregatorData]] = {}

        self._default_datasource_dict = dict(**OverviewTabDefaultDataSourceDictConfig.get_config())
        self._default_datasource = ColumnDataSource(data=self._default_datasource_dict)

        self._default_columns = [
            TableColumn(**OverviewTabExperimentTableColumnConfig.get_config()),
            TableColumn(**OverviewTabScenarioTypeTableColumnConfig.get_config()),
            TableColumn(**OverviewTabPlannerTableColumnConfig.get_config()),
        ]

        self.table = DataTable(
            source=self._default_datasource, columns=self._default_columns, **OverviewTabDataTableConfig.get_config()
        )

        self.planner_checkbox_group.name = OVERVIEW_PLANNER_CHECKBOX_GROUP_NAME

    def file_paths_on_change(
        self, experiment_file_data: ExperimentFileData, experiment_file_active_index: List[int]
    ) -> None:
        """
        Interface to update layout when file_paths is changed.
        :param experiment_file_data: Experiment file data.
        :param experiment_file_active_index: Active indexes for experiment files.
        """
        try:
            self._experiment_file_data = experiment_file_data
            self._experiment_file_active_index = experiment_file_active_index

            self._overview_on_change()
        except Exception:
            logger.exception("Failed to refresh overview tab after experiment file change.")

    def _click_planner_checkbox_group(self, attr: Any) -> None:
        """
        Click event handler for planner_checkbox_group.
        :param attr: Clicked attributes.
        """
        try:
            self._update_overview_table(self._aggregator_metric_data)
        except Exception:
            logger.exception("Failed to update overview table on planner selection change.")

    def _overview_on_change(self) -> None:
        """Callback when metric search bar changes."""
        try:
            # Aggregator metric aggregator data
            self._aggregator_metric_data = self._aggregate_metric_aggregator()
            self._update_overview_table(data=self._aggregator_metric_data)
        except Exception:
            logger.exception("Failed to update overview tab.")

    def _aggregate_metric_aggregator(self) -> Dict[str, List[OverviewAggregatorData]]:
        """
        Aggregate metric aggregator data.
        :return: A dictionary of metric aggregator names and their metric scores.
        """
        data: Dict[str, List[OverviewAggregatorData]] = defaultdict(list)
        # For planner checkbox
        planner_names: List[str] = []
        # Loop through all metric aggregators
        for index, metric_aggregator_dataframes in enumerate(self.experiment_file_data.metric_aggregator_dataframes):
            if index not in self._experiment_file_active_index:
                continue
            for metric_aggregator_filename, metric_aggregator_dataframe in metric_aggregator_dataframes.items():
                # Iterate through rows
                for _, row_data in metric_aggregator_dataframe.iterrows():
                    num_scenarios = row_data["num_scenarios"]
                    if not num_scenarios or is_missing_scalar(num_scenarios):
                        continue

                    aggregator_type = sanitize_text_label(row_data["aggregator_type"], default="") or ""
                    planner_name = sanitize_text_label(row_data["planner_name"], default=None)
                    scenario_type = sanitize_text_label(row_data["scenario_type"], default=None)
                    if not planner_name or not scenario_type:
                        continue
                    metric_score = row_data["score"]
                    # Add aggregator data to the data dictionary, the key is
                    data[metric_aggregator_filename].append(
                        OverviewAggregatorData(
                            aggregator_type=aggregator_type,
                            planner_name=planner_name,
                            scenario_type=scenario_type,
                            num_scenarios=int(num_scenarios),
                            score=metric_score,
                            aggregator_file_name=metric_aggregator_filename,
                        )
                    )
                    planner_names.append(planner_name)

        sorted_planner_names = sorted(list(set(planner_names)))
        with self._suppress_planner_checkbox_callback():
            self.planner_checkbox_group.labels = sorted_planner_names
            self.planner_checkbox_group.active = [index for index in range(len(sorted_planner_names))]
        return data

    def _update_overview_table(self, data: Dict[str, List[OverviewAggregatorData]]) -> None:
        """
        Update overview table with the new metric aggregator data.
        :param data: Metric aggregator data.
        """
        # Get all planner names
        planner_names = sorted(
            list(
                {
                    metric_aggregator_data.planner_name
                    for _, metric_aggregator_data_list in data.items()
                    for metric_aggregator_data in metric_aggregator_data_list
                    if metric_aggregator_data.planner_name in self.enable_planner_names
                }
            )
        )
        planner_name_columns: Dict[str, List[Any]] = {planner_name: [] for planner_name in planner_names}
        metric_aggregator_files: List[str] = []
        scenario_types: List[str] = []
        for metric_file, metric_aggregator_data_list in data.items():
            metric_scores: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
            initial_planner_names: List[str] = []
            for metric_aggregator_data in metric_aggregator_data_list:
                initial_planner_names.append(metric_aggregator_data.planner_name)
                if metric_aggregator_data.planner_name not in self.enable_planner_names:
                    continue

                rounded_score: Any = (
                    '-' if is_missing_scalar(metric_aggregator_data.score) else np.round(metric_aggregator_data.score, 4)
                )
                metric_scores[metric_aggregator_data.planner_name][metric_aggregator_data.scenario_type] = [
                    rounded_score,
                    metric_aggregator_data.num_scenarios,
                ]

            # Compute unified ordered scenario types across all active planners in this file
            scenario_type_counts: Dict[str, Any] = {}
            for values in metric_scores.values():
                for st_name, score_info in values.items():
                    if st_name not in scenario_type_counts:
                        scenario_type_counts[st_name] = score_info[1]

            ordered_raw_types: List[str] = []
            if "final_score" in scenario_type_counts:
                ordered_raw_types.append("final_score")
            ordered_raw_types.extend(sorted(st_name for st_name in scenario_type_counts if st_name != "final_score"))

            metric_aggregator_file_scenario_types: List[str] = [
                f'all ({scenario_type_counts[st_name]})'
                if st_name == 'final_score'
                else f'{st_name} ({scenario_type_counts[st_name]})'
                for st_name in ordered_raw_types
            ]

            if metric_aggregator_file_scenario_types:
                metric_aggregator_files += [metric_file] + [''] * (len(metric_aggregator_file_scenario_types) - 1)
            scenario_types += metric_aggregator_file_scenario_types

            # Align every planner column to the unified scenario types for this file
            for planner_name in planner_names:
                values = metric_scores.get(planner_name)
                if values:
                    planner_name_columns[planner_name] += [
                        values[st_name][0] if st_name in values else '-' for st_name in ordered_raw_types
                    ]
                else:
                    planner_name_columns[planner_name] += ['-'] * len(metric_aggregator_file_scenario_types)
        if planner_name_columns:
            data_sources: Dict[str, List[Any]] = {
                'experiment': metric_aggregator_files,
                'scenario_type': scenario_types,
            }
            data_sources.update(planner_name_columns)

            # Make planner columns
            planner_table_columns = [
                TableColumn(field=planner_name, title=f'Evaluation Score {index+1}: {planner_name}', sortable=False)
                for index, planner_name in enumerate(planner_name_columns.keys())
            ]
            columns = [
                TableColumn(**OverviewTabExperimentTableColumnConfig.get_config()),
                TableColumn(**OverviewTabScenarioTypeTableColumnConfig.get_config()),
            ]
            columns += planner_table_columns
            self.table.columns = columns
            self.table.source.data = data_sources
        else:
            self.table.columns = self._default_columns
            self.table.source.data = self._default_datasource_dict
