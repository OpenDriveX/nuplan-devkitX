from typing import Any, Dict

from nuplan.common.maps.abstract_map import SemanticMapLayer

MOTIONAL_PALETTE: Dict[str, str] = {
    "motional_purple": "#5C48F6",
    "hyundai_blue": "#0A2972",
    "navy": "#030A14",
    "medium_asphalt": "#828791",
    "light_asphalt": "#D2DCDC",
    "dark_asphalt": "#40444A",
    "solid_aqua": "#00f6ff",
}

PLOT_PALETTE: Dict[str, str] = {
    "font_lavender_gray": "#adb9e3",
    "font_white": "#c9eaf1",
    "background_white": "#fafafa",
    "background_black": "#000000",
    "chart_green": "#00FF73",
    "chart_yellow": "#E2FF1A",
}

default_data_table: Dict[str, Any] = {'row_height': 80}

default_multi_choice_style: Dict[str, Any] = {'option_limit': 10}

default_spinner_style: Dict[str, Any] = {'width': 300, 'low': 1}
default_div_style: Dict[str, Any] = {'margin': (5, 5, 5, 30), 'width': 800}
base_tab_style: Dict[str, Any] = {
    "plot_sizes": (350, 300),
    "plot_frame_sizes": (1200, 1200),
    "search_criteria_sizes": (80, 80),
}

simulation_tile_style: Dict[str, Any] = {
    "figure_sizes": (500, 500),
    "render_figure_sizes": (1500, 1500),
    "figure_margins": [5, 40, 0, 30],
    "figure_title_text_font_size": "10pt",
    "video_button_margins": [5, 40, 5, 35],  # Top, right, bottom, left
    "frame_control_button_margins": [5, 19, 5, 35],  # Top, right, bottom, left
    "slider_margins": [5, 40, 0, 30],
    "background_color": "#000000",
    "mission_goal_color": "#00FF00",
    "mission_goal_alpha": 0.0,
    "mission_goal_line_width": 2,
    "decimal_points": 2,
}

simulation_tile_trajectory_style: Dict[str, Any] = {
    "ego": {"line_color": "#00C8C8", "line_alpha": 0.8, "line_width": 2},
    "expert_ego": {"line_color": "#FA9600", "line_alpha": 0.8, "line_width": 2},
}

simulation_tile_agent_style: Dict[str, Any] = {
    "ego": {"fill_color": "#FFFFFF", "fill_alpha": 1.0, "line_color": "#808080", "line_width": 2},
    "vehicles": {"fill_color": "#84E573", "fill_alpha": 0.5, "line_color": "#84E573", "line_width": 1},
    "pedestrians": {"fill_color": "#4D83E1", "fill_alpha": 0.5, "line_color": "#4D83E1", "line_width": 1},
    "bicycles": {"fill_color": "#FF4D4D", "fill_alpha": 0.5, "line_color": "#FF4D4D", "line_width": 1},
    "genericobjects": {"fill_color": "#AE4DFF", "fill_alpha": 0.5, "line_color": "#AE4DFF", "line_width": 1},
    "traffic_cone": {"fill_color": "#FF9D4D", "fill_alpha": 0.5, "line_color": "#FF9D4D", "line_width": 1},
    "barrier": {"fill_color": "#FFCC4D", "fill_alpha": 0.5, "line_color": "#FFCC4D", "line_width": 1},
    "czone_sign": {"fill_color": "#00f6ff", "fill_alpha": 0.5, "line_color": "#00f6ff", "line_width": 1},
}

simulation_map_layer_color: Dict[SemanticMapLayer, Any] = {
    SemanticMapLayer.LANE: {"fill_color": "#4D6680", "fill_color_alpha": 0.5, "line_color": "#2d3ea7"},
    SemanticMapLayer.WALKWAYS: {"fill_color": "#7e772e", "fill_color_alpha": 0.5, "line_color": "#7e772e"},
    SemanticMapLayer.CARPARK_AREA: {"fill_color": "#ff7f00", "fill_color_alpha": 0.5, "line_color": "#ff7f00"},
    SemanticMapLayer.PUDO: {"fill_color": "#AF75A7", "fill_color_alpha": 0.3, "line_color": "#AF75A7"},
    SemanticMapLayer.INTERSECTION: {"fill_color": "#7C8691", "fill_color_alpha": 0.5, "line_color": "#2d3ea7"},
    SemanticMapLayer.STOP_LINE: {"fill_color": "#FF0101", "fill_color_alpha": 0.5, "line_color": "#FF0101"},
    SemanticMapLayer.CROSSWALK: {"fill_color": "#B5B5B5", "fill_color_alpha": 0.3, "line_color": "#B5B5B5"},
    SemanticMapLayer.ROADBLOCK: {"fill_color": "#0000C0", "fill_color_alpha": 0.2, "line_color": "#0000C0"},
    SemanticMapLayer.BASELINE_PATHS: {"line_color": "#CBCBCB", "line_color_alpha": 1.0},
    SemanticMapLayer.LANE_CONNECTOR: {"line_color": "#CBCBCB", "line_color_alpha": 1.0},
}

configuration_tab_style: Dict[str, Any] = {
    "file_path_input_margin": [15, 0, 50, 30],
    "folder_path_selection_margin": [12, 0, 0, 6],
    "main_board_layout_height": 600,
}

overview_tab_style: Dict[str, Any] = {
    "table_margins": [20, 0, 0, 50],
    "table_width": 800,
    "table_height": 300,
    "scatter_size": 10,
    "statistic_figure_margin": [10, 20, 20, 30],
    "plot_legend_background_fill_alpha": 0.3,
    "plot_grid_line_color": "white",
    "overview_title_div_margin": [10, 20, 20, 30],
}

scenario_tab_style: Dict[str, Any] = {
    "default_div_width": 800,
    "col_offset_width": 400,
    "ego_expert_state_figure_sizes": [500, 250],
    "scenario_metric_score_figure_sizes": [400, 350],
    "time_series_figure_margins": [10, 20, 20, 30],
    "time_series_figure_title_text_font_size": "0.9em",
    "time_series_figure_xaxis_axis_label_text_font_size": "0.8em",
    "time_series_figure_xaxis_major_label_text_font_size": "0.8em",
    "time_series_figure_yaxis_axis_label_text_font_size": "0.8em",
    "time_series_figure_yaxis_major_label_text_font_size": "0.8em",
    "plot_legend_label_text_font_size": "0.7em",
}

# Bokeh 3.x Shadow DOM stylesheets (replaces legacy light-DOM .bk-* selectors)
NUBOARD_STYLESHEETS: Dict[str, str] = {
    "planner_checkbox": """
        :host {
            width: 80%;
            min-width: 65%;
            max-width: 80%;
            --bokeh-base-font: Helvetica, Arial, sans-serif;
            --bokeh-font-size: 13px;
            font-family: Helvetica, Arial, sans-serif;
            font-size: 13px;
            color: #333;
        }
        .bk-input-group {
            word-wrap: break-word;
            word-break: break-all;
            overflow-wrap: break-word;
            white-space: normal;
            flex-wrap: wrap;
        }
        .bk-inline label, label {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            margin-left: 8px;
            font-weight: 700;
            color: #333;
        }
    """,
    "experiment_checkbox": """
        :host {
            width: 95%;
            padding: 5px;
            overflow-y: auto;
            overflow-x: hidden;
            height: 90%;
            box-sizing: border-box;
            --bokeh-base-font: Helvetica, Arial, sans-serif;
            --bokeh-font-size: 13px;
            font-family: Helvetica, Arial, sans-serif;
            font-size: 13px;
            color: #333;
        }
        .bk-input-group {
            word-wrap: break-word;
            word-break: break-all;
            overflow-wrap: break-word;
            white-space: normal;
        }
        .bk-input-group label {
            display: flex;
            align-items: flex-start;
            gap: 6px;
            margin-bottom: 5px;
            font-weight: 700;
            color: #333;
        }
        .bk-input-group input[type="checkbox"] {
            margin-top: 3px;
            flex-shrink: 0;
        }
    """,
    "file_input": """
        :host {
            display: none;
        }
        input[type="file"] {
            display: none;
        }
    """,
    "modal_primary_button": """
        :host {
            display: inline-block;
            vertical-align: middle;
            width: unset;
            height: unset;
            margin: unset;
            --default: #337ab7;
            --default-border: #2e6da4;
            --default-hover: #286090;
            --default-hover-border: #204d74;
            --default-active: #204d74;
            --default-active-border: #122b40;
            --default-disabled: #337ab7;
            --default-disabled-border: #2e6da4;
        }
        .bk-btn, .bk-btn-default {
            background-color: #337ab7;
            border-color: #2e6da4;
            color: #fff;
        }
        .bk-btn:hover, .bk-btn-default:hover,
        .bk-btn:focus, .bk-btn-default:focus {
            background-color: #286090;
            border-color: #204d74;
            color: #fff;
        }
        .bk-btn:active, .bk-btn-default:active,
        .bk-active.bk-btn-default {
            background-color: #204d74;
            border-color: #122b40;
            color: #fff;
        }
        .bk-btn[disabled], .bk-btn-default[disabled],
        .bk-btn-default[disabled]:hover {
            background-color: #337ab7;
            border-color: #2e6da4;
            color: #fff;
            opacity: 0.65;
        }
    """,
    "s3_download_button": """
        :host {
            display: inline-block;
            vertical-align: middle;
            height: unset;
            --default: #337ab7;
            --default-border: #2e6da4;
            --default-hover: #286090;
            --default-hover-border: #204d74;
            --default-active: #204d74;
            --default-active-border: #122b40;
            --default-disabled: #337ab7;
            --default-disabled-border: #2e6da4;
        }
        .bk-btn, .bk-btn-default {
            background-color: #337ab7;
            border-color: #2e6da4;
            color: #fff;
        }
        .bk-btn:hover, .bk-btn-default:hover,
        .bk-btn:focus, .bk-btn-default:focus {
            background-color: #286090;
            border-color: #204d74;
            color: #fff;
        }
        .bk-btn:active, .bk-btn-default:active,
        .bk-active.bk-btn-default {
            background-color: #204d74;
            border-color: #122b40;
            color: #fff;
        }
        .bk-btn[disabled], .bk-btn-default[disabled],
        .bk-btn-default[disabled]:hover {
            background-color: #337ab7;
            border-color: #2e6da4;
            color: #fff;
            opacity: 0.65;
        }
    """,
    "data_table": """
        :host {
            width: 100%;
            height: 100%;
            margin: auto;
            overflow-y: auto;
            overflow-x: auto;
            box-sizing: border-box;
        }
        .slick-header.ui-state-default {
            border: unset;
        }
        .slick-cell {
            border-right: 1px solid #ddd;
            word-wrap: break-word;
            word-break: break-all;
            overflow-wrap: break-word;
            white-space: normal;
            font-size: 14px;
            cursor: pointer;
        }
        .slick-cell a {
            color: #00B7FF;
            text-decoration: none;
        }
        .slick-cell a:hover,
        .slick-cell a:focus {
            color: #00B7FF;
            text-decoration: underline;
        }
        .slick-row {
            border-left: 1px solid #ddd;
            border-bottom: 1px solid #ddd;
            box-sizing: border-box;
        }
        .slick-pane-header {
            height: 30px;
            border-top: 1px solid #ddd;
            width: 100%;
            box-sizing: border-box;
        }
        .slick-pane-top {
            border-top: 3px solid #ddd;
        }
        .slick-header-column {
            height: 30px;
            word-wrap: break-word;
            word-break: break-all;
            overflow-wrap: break-word;
            white-space: normal;
            font-size: 12px;
            font-weight: bold;
            box-sizing: border-box;
        }
    """,
    "modal_input": """
        :host {
            width: 100%;
            height: unset;
            margin: unset;
        }
    """,
    "multi_choice_50": """
        :host {
            width: 100%;
            background: #fff;
        }
        .choices__inner {
            overflow: auto;
            height: 50px;
        }
    """,
    "multi_choice_40": """
        :host {
            width: 100%;
        }
        .choices__inner {
            height: 40px;
        }
    """,
    "spinner_full": """
        :host {
            width: 100%;
        }
    """,
    "default_div": """
        :host {
            width: 80%;
            font-size: 1.2em;
        }
    """,
    "histogram_plots": """
        :host {
            width: 100%;
            height: 100%;
            margin: auto;
            overflow-y: auto;
            overflow-x: auto;
        }
        .bk-tooltip {
            pointer-events: auto;
            overflow-y: auto;
            overflow-x: hidden;
            min-height: 100px;
            max-height: 250px;
        }
        .bk-tooltip:hover {
            display: block;
        }
    """,
    "tooltip": """
        .bk-tooltip {
            pointer-events: auto;
        }
        .bk-tooltip:hover {
            display: block;
        }
    """,
    "scenario_title_div": """
        :host {
            display: inline-block;
            vertical-align: baseline;
            font-size: 12px;
            height: unset;
            width: unset;
        }
    """,
    "scenario_legend_checkbox": """
        :host {
            width: 100%;
            --bokeh-base-font: Helvetica, Arial, sans-serif;
            --bokeh-font-size: 13px;
            font-family: Helvetica, Arial, sans-serif;
            font-size: 13px;
        }
        .bk-input-group label {
            color: black;
            border-bottom: 1px solid rgba(191, 191, 191, 0.6);
            padding: 14px 28px;
            font-size: 0.9em;
            font-weight: 700;
            width: 100%;
            box-sizing: border-box;
            display: flex;
            align-items: center;
            gap: 6px;
        }
    """,
    "scenario_layout": """
        :host {
            width: 100%;
            height: 100%;
            margin: auto;
            overflow-y: auto;
            overflow-x: auto;
        }
    """,
    "scenario_simulation_layout": """
        :host {
            width: 100%;
            height: 100%;
            margin: auto;
            background: #fff;
        }
    """,
    "video_button": """
        :host {
            width: 40%;
        }
        button, .bk-btn {
            width: 100%;
            font-size: 12px;
        }
    """,
    "frame_control_button": """
        button, .bk-btn {
            font-size: 12px;
        }
    """,
    "s3_error_text": """
        :host {
            width: 100%;
        }
    """,
    "s3_bucket_name": """
        :host {
            display: inline-block;
            width: auto;
            height: auto;
        }
    """,
    "s3_download_input": """
        :host {
            display: inline-block;
            vertical-align: middle;
        }
    """,
}
