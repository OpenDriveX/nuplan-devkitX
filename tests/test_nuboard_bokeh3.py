"""Tests verifying NuBoard Bokeh 3.x compatibility, Shadow DOM styles, NaN guards, and callback recovery."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, List
from uuid import uuid4

import bokeh
import numpy as np
import pandas as pd
import pytest
from bokeh.document import Document
from bokeh.models import ColumnDataSource, Div, HoverTool, Plot, TextInput
from bokeh.plotting import figure

from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame
from nuplan.planning.nuboard.base.base_tab import BaseTab
from nuplan.planning.nuboard.base.data_class import NuBoardFile
from nuplan.planning.nuboard.base.experiment_file_data import ExperimentFileData
from nuplan.planning.nuboard.nuboard import NuBoard
from nuplan.planning.nuboard.style import NUBOARD_STYLESHEETS
from nuplan.planning.nuboard.tabs.cloud_tab import CloudTab
from nuplan.planning.nuboard.tabs.config.histogram_tab_config import (
    HistogramTabFigureStyleConfig,
    HistogramTabFigureTitleDivStyleConfig,
)
from nuplan.planning.nuboard.tabs.configuration_tab import ConfigurationTab
from nuplan.planning.nuboard.tabs.histogram_tab import HistogramTab
from nuplan.planning.nuboard.tabs.js_code.cloud_tab_js_code import (
    S3TabContentDataSourceOnSelected,
    S3TabContentDataSourceOnSelectedLoadingJSCode,
)
from nuplan.planning.nuboard.tabs.overview_tab import OverviewTab
from nuplan.planning.nuboard.tabs.scenario_tab import ScenarioTab
from nuplan.planning.nuboard.utils.test.utils import create_sample_simulation_log
from nuplan.planning.nuboard.utils.utils import extract_first_valid_text, sanitize_text_label
from nuplan.planning.scenario_builder.test.mock_abstract_scenario_builder import MockAbstractScenarioBuilder


def _nuboard_root() -> Path:
    import nuplan.planning.nuboard as nuboard_pkg

    return Path(nuboard_pkg.__file__).resolve().parent


def _drain_next_tick_callbacks(doc: Document) -> None:
    for cb in list(doc.callbacks._session_callbacks):
        if cb.__class__.__name__ == "NextTickCallback":
            doc.remove_next_tick_callback(cb)
            cb.callback()


def _collect_plots(model: Any) -> List[Plot]:
    found: List[Plot] = []
    if isinstance(model, Plot):
        found.append(model)
    for child in getattr(model, "children", []):
        item = child[0] if isinstance(child, tuple) else child
        found.extend(_collect_plots(item))
    return found


def test_bokeh_version_and_scatter_markers() -> None:
    major = int(bokeh.__version__.split(".")[0])
    assert major >= 3, f"Expected Bokeh 3.x, got {bokeh.__version__}"

    fig = figure(width=200, height=200)
    for sign in (
        "circle",
        "diamond",
        "plus",
        "square",
        "triangle",
        "inverted_triangle",
        "star",
        "asterisk",
        "dot_circle",
        "diamond_cross",
    ):
        renderer_fn = BaseTab.get_scatter_render_func(sign, fig)
        renderer_fn(x=[0.0], y=[1.0], size=4)


def test_histogram_title_div_uses_bokeh3_styles() -> None:
    cfg = HistogramTabFigureTitleDivStyleConfig.get_config("ego_progress")
    assert "styles" in cfg and "style" not in cfg
    div = Div(**cfg)
    assert div.styles["font-weight"] == "bold"


def test_cloud_table_customjs_supports_shadow_dom() -> None:
    js = S3TabContentDataSourceOnSelected.get_js_code(TextInput(), TextInput())
    assert "shadowRoot" in js.code
    assert "[data-root-id] > *" in js.code
    assert ".bk-root" not in js.code
    assert ".children[3].children[2]" not in js.code
    assert ColumnDataSource(data={"a": [1]}).data["a"] == [1]

    loading_js = S3TabContentDataSourceOnSelectedLoadingJSCode.get_js_code(
        source=ColumnDataSource(data={"object": ["-"]}),
        selected_column=TextInput(),
    )
    assert "selected_column.value === '0'" in loading_js.code


def test_zero_bk_root_residuals_and_bokeh3_layout_rules() -> None:
    """Assert zero stale .bk-root selectors/queries remain in NuBoard CSS, HTML, JS, or Python."""
    root = _nuboard_root()
    offenders: List[str] = []
    for ext in ("*.css", "*.js", "*.html", "*.py"):
        for path in sorted(root.rglob(ext)):
            if "__pycache__" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if "bk-root" in line:
                    offenders.append(f"{path.relative_to(root)}:{lineno}: {line.strip()}")
    assert offenders == [], f"Found stale .bk-root references: {offenders}"

    # Verify key Bokeh 3 layout rules target [data-root-id] > * (not bare [data-root-id] display:contents boxes)
    scenario_css = (root / "resource" / "css" / "scenario.css").read_text(encoding="utf-8")
    assert ".scenario-tab-panel-title [data-root-id] > *" in scenario_css
    assert "display: inline-flex;" in scenario_css
    assert "display: inline-block" in NUBOARD_STYLESHEETS["scenario_title_div"]

    style_css = (root / "resource" / "style.css").read_text(encoding="utf-8")
    assert ".modal-footer-btn-section [data-root-id] > *" in style_css
    assert ".experiment-file-path-item [data-root-id] > *" in style_css

    overview_css = (root / "resource" / "css" / "overview.css").read_text(encoding="utf-8")
    assert ".overview-section .overview-table-row [data-root-id] > *" in overview_css

    histogram_css = (root / "resource" / "css" / "histogram.css").read_text(encoding="utf-8")
    assert ".histogram-plot-section .histogram-table-row [data-root-id] > *" in histogram_css

    cloud_css = (root / "resource" / "css" / "cloud.css").read_text(encoding="utf-8")
    assert ".cloud-tab-section .cloud-table-section [data-root-id] > *" in cloud_css
    assert ".cloud-download-section [data-root-id] > *" in cloud_css


def test_nan_text_sanitization_and_histogram_nan_units(tmp_path: Path) -> None:
    """Verify NaN/None/literal-'nan' labels and DataFrame units never raise Bokeh 3 ValueErrors."""
    assert sanitize_text_label(float("nan"), default="") == ""
    assert sanitize_text_label(np.nan, default=None) is None
    assert sanitize_text_label(pd.NA, default="value") == "value"
    assert sanitize_text_label("nan", default="value") == "value"
    assert sanitize_text_label("NaN", default=None) is None
    assert sanitize_text_label("meters_per_second", default="value") == "meters_per_second"
    assert extract_first_valid_text([np.nan, None, "", "seconds"], default="value") == "seconds"
    assert extract_first_valid_text([np.nan, None, "nan"], default="value") == "value"

    # Verify figure config helper sanitizes float NaN cleanly
    fig_cfg = HistogramTabFigureStyleConfig.get_config(
        title=float("nan"),  # type: ignore[arg-type]
        x_axis_label=float("nan"),  # type: ignore[arg-type]
        width=300,
        height=250,
    )
    fig = figure(**fig_cfg)
    assert fig.title.text == ""
    assert fig.xaxis[0].axis_label is None

    # Synthetic metric parquet containing both all-NaN units and row-0-NaN mixed units
    metric_dir = tmp_path / "metrics"
    metric_dir.mkdir()
    sim_dir = tmp_path / "simulations"
    sim_dir.mkdir()
    agg_dir = tmp_path / "aggregator_metric"
    agg_dir.mkdir()

    synthetic_df = pd.DataFrame(
        {
            "scenario_name": ["sc_0", "sc_1", "sc_2"],
            "log_name": ["log_a", "log_a", "log_a"],
            "scenario_type": ["stationary", "stationary", "stationary"],
            "planner_name": ["TestPlanner", "TestPlanner", "TestPlanner"],
            "metric_statistics_name": ["synthetic_nan_metric"] * 3,
            "metric_computator": ["synthetic_nan_metric"] * 3,
            "metric_category": ["Dynamic"] * 3,
            "metric_score_unit": ["score"] * 3,
            "metric_score": [1.0, 0.5, 0.8],
            "all_nan_unit_stat_type": ["MAX", "MAX", "MAX"],
            "all_nan_unit_stat_value": [1.0, 2.0, np.nan],
            "all_nan_unit_stat_unit": [np.nan, np.nan, np.nan],
            "row0_nan_count_stat_type": ["COUNT", "COUNT", "COUNT"],
            "row0_nan_count_stat_value": [np.nan, 1.0, 2.0],
            "row0_nan_count_stat_unit": [np.nan, "count", "count"],
            "row0_nan_mps_stat_type": ["MEAN", "MEAN", "MEAN"],
            "row0_nan_mps_stat_value": [np.nan, 0.4, 0.9],
            "row0_nan_mps_stat_unit": [np.nan, "meters_per_second", "meters_per_second"],
            "time_series_unit": [np.nan, np.nan, np.nan],
            "time_series_timestamps": [None, None, None],
            "time_series_values": [None, None, None],
        }
    )
    synthetic_df.to_parquet(metric_dir / "synthetic_nan_metric.parquet")

    nb_file = NuBoardFile(
        simulation_main_path=str(tmp_path),
        metric_main_path=str(tmp_path),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=tmp_path,
    )
    efd = ExperimentFileData(file_paths=[nb_file])
    doc = Document()
    hist_tab = HistogramTab(doc=doc, experiment_file_data=efd)
    hist_tab.file_paths_on_change(efd, [0])
    hist_tab.scenario_type_multi_choice.value = ["all"]
    hist_tab.metric_name_multi_choice.value = ["synthetic_nan_metric"]
    hist_tab._setting_modal_query_button_on_click()
    _drain_next_tick_callbacks(doc)

    plots = _collect_plots(hist_tab.histogram_plots)
    assert len(plots) == 3
    labels_by_title = {p.title.text: p.xaxis[0].axis_label for p in plots}
    assert labels_by_title["all_nan_unit"] == "value"
    assert labels_by_title["row0_nan_count"] == "count"
    assert labels_by_title["row0_nan_mps"] == "meters_per_second"
    for p in plots:
        assert p.xaxis[0].axis_label is None or p.xaxis[0].axis_label.lower() != "nan"
        factors = getattr(p.x_range, "factors", None)
        if factors is not None:
            assert all(str(f).lower() != "nan" for f in factors)

    # Verify ScenarioTab._render_scalar_figure also sanitizes NaN labels cleanly
    scalar_fig = ScenarioTab._render_scalar_figure(
        title=float("nan"),  # type: ignore[arg-type]
        y_axis_label=float("nan"),  # type: ignore[arg-type]
        x_axis_label=float("nan"),  # type: ignore[arg-type]
        hover=HoverTool(),
        sizes=[300, 200],
    )
    assert scalar_fig.title.text == ""
    assert scalar_fig.yaxis[0].axis_label is None
    assert scalar_fig.xaxis[0].axis_label is None


def test_cloud_tab_empty_selection_and_missing_s3_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify CloudTab handles empty/invalid selection values and missing S3 deps without raising or hanging."""
    monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
    doc = Document()
    efd = ExperimentFileData(file_paths=[])
    cfg_tab = ConfigurationTab(doc=doc, experiment_file_data=efd, tabs=[])
    cloud_tab = CloudTab(doc=doc, configuration_tab=cfg_tab)

    # 1. Empty selected_column must not raise ValueError and must signal loading end
    prev_tags = list(cloud_tab.data_table.tags)
    cloud_tab._selected_column.value = ""
    cloud_tab._s3_data_source_on_selected("indices", [], [0])
    assert cloud_tab.data_table.tags != prev_tags

    # 2. Non-integer selected_column must not raise ValueError and must signal loading end
    prev_tags = list(cloud_tab.data_table.tags)
    cloud_tab._selected_column.value = "not-an-int"
    cloud_tab._s3_data_source_on_selected("indices", [], [0])
    assert cloud_tab.data_table.tags != prev_tags

    # 3. Out-of-range row index must not raise IndexError
    prev_tags = list(cloud_tab.data_table.tags)
    cloud_tab._selected_column.value = "1"
    cloud_tab._s3_data_source_on_selected("indices", [], [99])
    assert cloud_tab.data_table.tags != prev_tags

    # 4. Clicking download with default '-' bucket must show message and reset button cleanly
    cloud_tab._s3_download_button_on_click()
    _drain_next_tick_callbacks(doc)
    assert cloud_tab.s3_error_text.text == "Please connect to a s3 bucket"
    assert cloud_tab.s3_download_button.disabled is False
    assert cloud_tab.s3_download_button.label == "Download"


def test_loading_overlay_recovery_on_callback_exceptions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify loading-end signals fire and errors are logged when callbacks fail or return early."""
    monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
    doc = Document()
    efd = ExperimentFileData(file_paths=[])

    # 1. HistogramTab: early return on planner toggle + forced exception in query
    hist_tab = HistogramTab(doc=doc, experiment_file_data=efd)
    prev_tags = list(hist_tab.histogram_plots.tags)
    hist_tab._click_planner_checkbox_group([])
    assert hist_tab.histogram_plots.tags != prev_tags

    def boom_hist() -> Any:
        raise RuntimeError("synthetic histogram error")

    monkeypatch.setattr(hist_tab, "_aggregate_statistics", boom_hist)
    prev_tags = list(hist_tab.histogram_plots.tags)
    with caplog.at_level(logging.ERROR):
        hist_tab._setting_modal_query_button_on_click()
    assert hist_tab.histogram_plots.tags != prev_tags
    assert "synthetic histogram error" in caplog.text

    # 2. ScenarioTab: forced exception in query must still bump loading-end tag and log
    scenario_tab = ScenarioTab(
        experiment_file_data=efd,
        scenario_builder=MockAbstractScenarioBuilder(),
        doc=doc,
        vehicle_parameters=get_pacifica_parameters(),
        async_rendering=False,
    )

    def boom_scenario() -> Any:
        raise RuntimeError("synthetic scenario error")

    monkeypatch.setattr(scenario_tab, "_render_simulations", boom_scenario)
    prev_tags = list(scenario_tab.simulation_tile_layout.tags)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        scenario_tab._scenario_modal_query_button_on_click()
    assert scenario_tab.simulation_tile_layout.tags != prev_tags
    assert "synthetic scenario error" in caplog.text

    # 3. CloudTab: forced exception in blob store update must bump loading-end tag and log
    cfg_tab = ConfigurationTab(doc=doc, experiment_file_data=efd, tabs=[])
    cloud_tab = CloudTab(doc=doc, configuration_tab=cfg_tab)
    monkeypatch.setattr(
        "nuplan.planning.nuboard.tabs.cloud_tab.get_s3_client",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("synthetic s3 error")),
    )
    prev_tags = list(cloud_tab.data_table.tags)
    caplog.clear()
    with caplog.at_level(logging.ERROR):
        cloud_tab._s3_modal_query_on_click()
    assert cloud_tab.data_table.tags != prev_tags
    assert "synthetic s3 error" in cloud_tab.s3_error_text.text
    assert "synthetic s3 error" in caplog.text


def test_nuboard_synthetic_end_to_end_callbacks_and_doc_validate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify full synthetic NuBoard playback, overview, histogram, and scenario rendering validate in Bokeh 3."""
    monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
    metric_dir = tmp_path / "metrics"
    sim_dir = tmp_path / "simulations"
    agg_dir = tmp_path / "aggregator_metric"
    metric_dir.mkdir()
    sim_dir.mkdir()
    agg_dir.mkdir()

    # Create synthetic simulation log (.msgpack.xz)
    sim_leaf = sim_dir / "SimplePlanner" / "test_type" / "dummy_log" / "dummy_scenario"
    sim_leaf.mkdir(parents=True)
    sim_log = create_sample_simulation_log(sim_leaf / f"{uuid4()}.msgpack.xz")
    sim_log.save_to_file()

    # Create synthetic metric parquet (with time series and NaN unit) and aggregator parquet
    metric_df = pd.DataFrame(
        {
            "scenario_name": ["dummy_scenario"],
            "log_name": ["dummy_log"],
            "scenario_type": ["test_type"],
            "planner_name": ["SimplePlanner"],
            "metric_statistics_name": ["ego_speed_metric"],
            "metric_computator": ["ego_speed_metric"],
            "metric_category": ["Dynamic"],
            "metric_score_unit": ["score"],
            "metric_score": [0.95],
            "mean_speed_stat_type": ["MEAN"],
            "mean_speed_stat_value": [5.2],
            "mean_speed_stat_unit": [np.nan],
            "time_series_unit": [np.nan],
            "time_series_timestamps": [[0, 1000]],
            "time_series_values": [[1.0, 2.0]],
        }
    )
    metric_df.to_parquet(metric_dir / "ego_speed_metric.parquet")

    agg_df = pd.DataFrame(
        {
            "scenario": ["dummy_scenario", "final_score", "test_type"],
            "log_name": ["dummy_log", np.nan, np.nan],
            "scenario_type": ["test_type", "final_score", "test_type"],
            "num_scenarios": [np.nan, 1.0, 1.0],
            "planner_name": ["SimplePlanner", "SimplePlanner", "SimplePlanner"],
            "aggregator_type": ["weighted_average", "weighted_average", "weighted_average"],
            "ego_speed_metric": [0.95, 0.95, 0.95],
            "score": [0.95, 0.95, 0.95],
        }
    )
    agg_df.to_parquet(agg_dir / "weighted_average_metrics.parquet")

    nb_file = NuBoardFile(
        simulation_main_path=str(tmp_path),
        metric_main_path=str(tmp_path),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=tmp_path,
    )
    efd = ExperimentFileData(file_paths=[nb_file])
    doc = Document()

    overview_tab = OverviewTab(doc=doc, experiment_file_data=efd)
    histogram_tab = HistogramTab(doc=doc, experiment_file_data=efd)
    scenario_tab = ScenarioTab(
        experiment_file_data=efd,
        scenario_builder=MockAbstractScenarioBuilder(),
        doc=doc,
        vehicle_parameters=get_pacifica_parameters(),
        async_rendering=False,
    )
    config_tab = ConfigurationTab(
        doc=doc,
        experiment_file_data=efd,
        tabs=[overview_tab, histogram_tab, scenario_tab],
    )
    _drain_next_tick_callbacks(doc)

    # Overview populated and planner toggle works
    assert len(overview_tab.table.source.data["scenario_type"]) == 2
    overview_tab.planner_checkbox_group.active = []
    assert overview_tab.table.source.data["scenario_type"] == ["-"]
    overview_tab.planner_checkbox_group.active = [0]
    assert len(overview_tab.table.source.data["scenario_type"]) == 2

    # Histograms query renders with sanitized axis label
    histogram_tab.scenario_type_multi_choice.value = ["all"]
    histogram_tab.metric_name_multi_choice.value = ["ego_speed_metric"]
    histogram_tab._setting_modal_query_button_on_click()
    _drain_next_tick_callbacks(doc)
    assert len(_collect_plots(histogram_tab.histogram_plots)) >= 1

    # Scenario query, slider step, and legend checkbox toggles render cleanly
    scenario_tab.scalar_scenario_type_select.value = "test_type"
    scenario_tab.scalar_log_name_select.value = "dummy_log"
    scenario_tab.scalar_scenario_name_select.value = "dummy_scenario"
    scenario_tab._scenario_modal_query_button_on_click()
    _drain_next_tick_callbacks(doc)

    assert len(scenario_tab.simulation_tile.figures) == 1
    sim_fig = scenario_tab.simulation_tile.figures[0]
    sim_fig.slider.value = 1
    _drain_next_tick_callbacks(doc)
    scenario_tab.traj_checkbox_group.active = [0]
    scenario_tab.object_checkbox_group.active = [0]
    scenario_tab.map_checkbox_group.active = [0]
    assert scenario_tab.scenario_title_div.text == "test_type - dummy_log - dummy_scenario"

    # Toggle experiment checkbox off and back on via ConfigurationTab
    config_tab.experiment_file_path_checkbox_group.active = []
    config_tab.experiment_file_path_checkbox_group.active = [0]
    _drain_next_tick_callbacks(doc)

    # Validate full Bokeh 3 document
    doc.add_root(overview_tab.table)
    doc.add_root(histogram_tab.histogram_plots)
    doc.add_root(scenario_tab.simulation_tile_layout)
    doc.add_root(scenario_tab.ego_expert_states_layout)
    doc.add_root(scenario_tab.time_series_layout)
    doc.add_root(scenario_tab.scenario_score_layout)
    doc.validate()
    assert isinstance(MetricStatisticsDataFrame.load_parquet(metric_dir / "ego_speed_metric.parquet"), MetricStatisticsDataFrame)


def test_nuboard_main_page_validates_in_bokeh3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
    (tmp_path / "metrics").mkdir()
    (tmp_path / "simulations").mkdir()
    nb_file = NuBoardFile(
        simulation_main_path=str(tmp_path),
        metric_main_path=str(tmp_path),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
    )
    nb_path = tmp_path / ("test" + nb_file.extension())
    nb_file.save_nuboard_file(nb_path)

    doc = Document()
    nuboard = NuBoard(
        nuboard_paths=[str(nb_path)],
        scenario_builder=MockAbstractScenarioBuilder(),
        vehicle_parameters=get_pacifica_parameters(),
        profiler_path=None,
    )
    nuboard.main_page(doc=doc)
    assert len(doc.roots) == 34
    doc.validate()
    # Verify Shadow DOM stylesheets are attached to Bokeh 3 widgets
    styled_roots = [r for r in doc.roots if getattr(r, "stylesheets", None)]
    assert len(styled_roots) >= 15


def test_metric_summary_callback_handles_nan_count_bool_and_continuous_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify MetricSummaryCallback renders summary.pdf without KeyError when stats contain NaN."""
    monkeypatch.setenv("NUPLAN_FAST", "1")
    from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback

    metric_dir = tmp_path / "metrics"
    agg_dir = tmp_path / "aggregator_metric"
    summary_dir = tmp_path / "summary"
    metric_dir.mkdir()
    agg_dir.mkdir()

    metric_df = pd.DataFrame(
        {
            "scenario_name": ["sc_a", "sc_b"],
            "log_name": ["log_a", "log_b"],
            "scenario_type": ["type_a", "type_a"],
            "planner_name": ["SimplePlanner", "SimplePlanner"],
            "metric_statistics_name": ["ego_lane_change", "ego_lane_change"],
            "metric_computator": ["ego_lane_change", "ego_lane_change"],
            "metric_category": ["Planning", "Planning"],
            "metric_score_unit": ["score", "score"],
            "metric_score": [1.0, 0.5],
            "partial_count_stat_type": ["COUNT", "COUNT"],
            "partial_count_stat_value": [np.nan, 2.0],
            "partial_count_stat_unit": [np.nan, "count"],
            "all_nan_count_stat_type": ["COUNT", "COUNT"],
            "all_nan_count_stat_value": [np.nan, np.nan],
            "all_nan_count_stat_unit": ["count", "count"],
            "partial_bool_stat_type": ["BOOLEAN", "BOOLEAN"],
            "partial_bool_stat_value": [np.nan, 1.0],
            "partial_bool_stat_unit": ["boolean", "boolean"],
            "all_nan_cont_stat_type": ["MEAN", "MEAN"],
            "all_nan_cont_stat_value": [np.nan, np.nan],
            "all_nan_cont_stat_unit": ["meters", "meters"],
            "time_series_unit": [np.nan, np.nan],
            "time_series_timestamps": [[0, 1000], [0, 1000]],
            "time_series_values": [[1.0, 2.0], [1.0, 2.0]],
        }
    )
    metric_df.to_parquet(metric_dir / "ego_lane_change.parquet")

    from nuplan._fast.config import math_mode

    cb = MetricSummaryCallback(
        metric_save_path=str(metric_dir),
        metric_aggregator_save_path=str(agg_dir),
        summary_output_path=str(summary_dir),
        pdf_file_name="summary.pdf",
    )
    with math_mode("math_exact"):
        cb.on_run_simulation_end()
    pdf_path = summary_dir / "summary.pdf"
    assert pdf_path.is_file() and pdf_path.stat().st_size > 0


def test_bokeh3_primary_buttons_free_of_spectre_purple_bleed() -> None:
    """Verify Bokeh 3 primary buttons avoid Spectre .btn.btn-primary bleed and style hover/disabled cleanly."""
    from nuplan.planning.nuboard.tabs.config.cloud_tab_config import (
        S3TabDownloadButtonConfig,
        S3TabS3ModalQueryButtonConfig,
    )
    from nuplan.planning.nuboard.tabs.config.histogram_tab_config import HistogramTabModalQueryButtonConfig
    from nuplan.planning.nuboard.tabs.config.scenario_tab_config import ScenarioTabModalQueryButtonConfig

    for cfg_cls in (
        S3TabDownloadButtonConfig,
        S3TabS3ModalQueryButtonConfig,
        HistogramTabModalQueryButtonConfig,
        ScenarioTabModalQueryButtonConfig,
    ):
        cfg = cfg_cls.get_config()
        assert "btn" not in cfg["css_classes"], f"{cfg_cls.__name__} must not attach Spectre .btn to shadow host"
        assert "btn-primary" not in cfg["css_classes"], f"{cfg_cls.__name__} must not attach Spectre .btn-primary"
        assert "modal-btn" in cfg["css_classes"]

    for key in ("modal_primary_button", "s3_download_button"):
        css = NUBOARD_STYLESHEETS[key]
        assert "#337ab7" in css
        assert "#286090" in css
        assert ":hover" in css
        assert "[disabled]" in css

    style_css = (_nuboard_root() / "resource" / "style.css").read_text(encoding="utf-8")
    assert "[data-root-id] > .btn.btn-primary" in style_css
    assert "background: transparent !important;" in style_css
    assert "--bokeh-font-size: 13px;" in style_css

    for key in ("planner_checkbox", "experiment_checkbox", "scenario_legend_checkbox"):
        css = NUBOARD_STYLESHEETS[key]
        assert "13px" in css
        assert "font-weight: 700;" in css

    table_css = NUBOARD_STYLESHEETS["data_table"]
    assert ".slick-cell a" in table_css
    assert "text-decoration: none;" in table_css
    assert "#00B7FF" in table_css


def test_index_html_renders_unique_roots_and_modal_resize(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify index.html renders 34 unique data-root-id containers without duplicates or mixed-content HTTP."""
    import re
    from types import SimpleNamespace

    from bokeh.embed.server import server_html_page_for_session
    from bokeh.resources import CDN

    monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
    (tmp_path / "metrics").mkdir()
    (tmp_path / "simulations").mkdir()
    nb_file = NuBoardFile(
        simulation_main_path=str(tmp_path),
        metric_main_path=str(tmp_path),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
    )
    nb_path = tmp_path / ("unique_roots" + nb_file.extension())
    nb_file.save_nuboard_file(nb_path)

    doc = Document()
    nuboard = NuBoard(
        nuboard_paths=[str(nb_path)],
        scenario_builder=MockAbstractScenarioBuilder(),
        vehicle_parameters=get_pacifica_parameters(),
        profiler_path=None,
    )
    nuboard.main_page(doc=doc)
    sess = SimpleNamespace(id="sid_test", token="tok_test", document=doc)
    html = server_html_page_for_session(
        sess,  # type: ignore[arg-type]
        CDN,
        "nuBoard",
        template=doc.template,
        template_variables=doc.template_variables,
    )
    root_ids = re.findall(r'data-root-id="([^"]+)"', html)
    assert len(root_ids) == 34
    assert len(set(root_ids)) == 34

    index_html = (_nuboard_root() / "templates" / "index.html").read_text(encoding="utf-8")
    assert "http://" not in index_html

    utils_js = (_nuboard_root() / "resource" / "scripts" / "utils.js").read_text(encoding="utf-8")
    open_modal_body = utils_js.split("function openModal")[1].split("function closeModal")[0]
    assert 'dispatchEvent(new Event("resize"))' in open_modal_body


def test_js_on_click_callbacks_resolve_event_origin() -> None:
    """Verify Bokeh 3 js_on_click CustomJS callbacks resolve cb_obj.origin for ButtonClick events."""
    from nuplan.planning.nuboard.tabs.js_code.histogram_tab_js_code import (
        HistogramTabLoadingJSCode,
        HistogramTabUpdateWindowsSizeJSCode,
    )
    from nuplan.planning.nuboard.tabs.js_code.scenario_tab_js_code import (
        ScenarioTabLoadingJSCode,
        ScenarioTabUpdateWindowsSizeJSCode,
    )

    for cls in (
        HistogramTabLoadingJSCode,
        HistogramTabUpdateWindowsSizeJSCode,
        ScenarioTabLoadingJSCode,
        ScenarioTabUpdateWindowsSizeJSCode,
    ):
        js = cls.get_js_code()
        assert "cb_obj.origin" in js.code
        assert "console.log" not in js.code


def test_simulation_tile_async_doc_lock_and_video_button(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify async SimulationTile defers Bokeh model mutations via next-tick and video button holds doc lock."""
    import time

    from nuplan.planning.nuboard.base.simulation_tile import SimulationTile

    # Video button callback must run under document lock (mutates video_button.disabled/label)
    assert getattr(SimulationTile._video_button_on_click, "nolock", False) is False

    monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
    sim_dir = tmp_path / "simulations"
    sim_leaf = sim_dir / "SimplePlanner" / "test_type" / "dummy_log" / "dummy_scenario"
    sim_leaf.mkdir(parents=True)
    sim_log = create_sample_simulation_log(sim_leaf / f"{uuid4()}.msgpack.xz")
    sim_log.save_to_file()

    nb_file = NuBoardFile(
        simulation_main_path=str(tmp_path),
        metric_main_path=str(tmp_path),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=tmp_path,
    )
    efd = ExperimentFileData(file_paths=[nb_file])
    doc = Document()
    scenario_tab = ScenarioTab(
        experiment_file_data=efd,
        scenario_builder=MockAbstractScenarioBuilder(),
        doc=doc,
        vehicle_parameters=get_pacifica_parameters(),
        async_rendering=True,
    )
    scenario_tab.file_paths_on_change(efd, [0])
    _drain_next_tick_callbacks(doc)
    doc.add_root(scenario_tab.simulation_tile_layout)

    # Assert background threads never emit DocumentPatchedEvent (only safe SessionCallbackAdded via add_next_tick_callback)
    import threading

    from bokeh.document.events import DocumentPatchedEvent

    main_tid = threading.get_ident()
    off_thread_mutations: List[str] = []

    def _check_thread(event: Any) -> None:
        if threading.get_ident() != main_tid and isinstance(event, DocumentPatchedEvent):
            off_thread_mutations.append(repr(event))

    doc.on_change(_check_thread)

    scenario_tab.scalar_scenario_type_select.value = "test_type"
    scenario_tab.scalar_log_name_select.value = "dummy_log"
    scenario_tab.scalar_scenario_name_select.value = "dummy_scenario"
    scenario_tab._scenario_modal_query_button_on_click()

    # Wait briefly for background threads to enqueue next-tick callbacks, then drain on main thread
    for _ in range(40):
        _drain_next_tick_callbacks(doc)
        if (
            scenario_tab.simulation_tile.figures
            and scenario_tab.simulation_tile.figures[0].expert_trajectory_plot is not None
            and scenario_tab.simulation_tile.figures[0].ego_state_plot is not None
            and scenario_tab.simulation_tile.figures[0].ego_state_plot.plot is not None
        ):
            break
        time.sleep(0.05)

    assert off_thread_mutations == [], f"Background thread mutated Bokeh Document directly: {off_thread_mutations}"
    assert len(scenario_tab.simulation_tile.figures) == 1
    sim_fig = scenario_tab.simulation_tile.figures[0]
    assert sim_fig.expert_trajectory_plot is not None
    assert sim_fig.ego_state_plot is not None and sim_fig.ego_state_plot.plot is not None
    assert sim_fig.slider.end >= 1
    doc.validate()


def test_programmatic_checkbox_updates_suppress_spurious_rerenders(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify internal programmatic CheckboxGroup.active updates do not double-trigger click handlers."""
    monkeypatch.setenv("NUPLAN_EXP_ROOT", str(tmp_path))
    (tmp_path / "metrics").mkdir()
    (tmp_path / "simulations").mkdir()
    (tmp_path / "aggregator_metric").mkdir()

    nb_file = NuBoardFile(
        simulation_main_path=str(tmp_path),
        metric_main_path=str(tmp_path),
        metric_folder="metrics",
        simulation_folder="simulations",
        aggregator_metric_folder="aggregator_metric",
        current_path=tmp_path,
    )
    efd = ExperimentFileData(file_paths=[nb_file])
    doc = Document()

    scenario_tab = ScenarioTab(
        experiment_file_data=efd,
        scenario_builder=MockAbstractScenarioBuilder(),
        doc=doc,
        vehicle_parameters=get_pacifica_parameters(),
        async_rendering=False,
    )
    calls: List[Any] = []
    orig_click = scenario_tab._click_planner_checkbox_group
    monkeypatch.setattr(scenario_tab, "_click_planner_checkbox_group", lambda attr: calls.append(attr))

    # Internal programmatic reset must NOT invoke _click_planner_checkbox_group
    scenario_tab._update_planner_names()
    assert calls == []

    # Direct user/external change MUST still invoke _click_planner_checkbox_group
    scenario_tab.planner_checkbox_group.labels = ["PlannerA"]
    scenario_tab.planner_checkbox_group.active = [0]
    assert calls == [[0]]
    monkeypatch.setattr(scenario_tab, "_click_planner_checkbox_group", orig_click)
