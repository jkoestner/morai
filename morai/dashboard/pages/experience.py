"""Experience dashboard."""

import ast

import dash_ag_grid as dag
import dash_bootstrap_components as dbc
import dash_extensions.enrich as dash
import dash_mantine_components as dmc
import polars as pl
from dash_extensions.enrich import (
    ALL,
    Input,
    Output,
    State,
    callback,
    callback_context,
    dcc,
    html,
)

from morai.dashboard.components import common_build, dash_formats
from morai.dashboard.utils import dashboard_helper as dh
from morai.experience import charters, experience
from morai.forecast import metrics
from morai.utils import custom_logger

logger = custom_logger.setup_logging(__name__)
# `enable_string_cache` helps with categorical type values
pl.enable_string_cache()


dash.register_page(__name__, path="/experience", title="morai - Experience", order=2)

FILTER_PREFIX = "experience"

#   _                            _
#  | |    __ _ _   _  ___  _   _| |_
#  | |   / _` | | | |/ _ \| | | | __|
#  | |__| (_| | |_| | (_) | |_| | |_
#  |_____\__,_|\__, |\___/ \__,_|\__|
#              |___/


def layout():
    """Experience layout."""
    return html.Div(
        [
            dcc.Store(id="store-initial-filters", storage_type="session"),
            dcc.Store(id="store-filter-values", storage_type="session"),
            dcc.Store(id="store-bookmarks", storage_type="local"),
            _build_header(),
            _build_cards_row(),
            _build_main_content(),
            dcc.Download(id="download-dataframe-csv"),
            dbc.Toast(
                id="experience-toast",
                header="Error",
                is_open=False,
                dismissable=True,
                icon="danger",
                className="toast",
                style={"position": "fixed", "top": 10, "right": 10, "zIndex": 1050},
            ),
        ],
        className="container-fluid px-4 py-3",
    )


def _build_header():
    """Build the header section with a modern gradient design."""
    return html.Div(
        [
            html.Div(
                [
                    html.H4(
                        [
                            html.I(className="fas fa-chart-line me-2"),
                            "Experience Analysis",
                        ],
                        className="mb-1",
                    ),
                    html.P(
                        "Analyze and visualize your experience data",
                        className="text-white-50 mb-0 small",
                    ),
                ],
                className="bg-gradient bg-primary text-white p-4 mb-4 rounded-3 shadow-sm",
            ),
            dbc.Row(
                html.Div(
                    id="data-description",
                    className="mb-3",
                ),
            ),
        ]
    )


def _build_cards_row():
    """Build the cards section with improved styling."""
    return dbc.Row(
        [
            dbc.Col(
                dcc.Loading(
                    children=[
                        html.Div(
                            id="card",
                            className="bg-white rounded-3 shadow-sm p-3 border border-light hover-shadow",
                            style={"minHeight": "250px", "minWidth": "250px"},
                        ),
                    ],
                    id="loading-card",
                    custom_spinner=dmc.Skeleton(visible=True, h="100%", w="100%"),
                ),
                width="auto",
            ),
            dbc.Col(
                dcc.Loading(
                    children=[
                        html.Div(
                            id="filtered-card",
                            className="bg-white rounded-3 shadow-sm p-3 border border-light hover-shadow",
                            style={"minHeight": "250px", "minWidth": "250px"},
                        ),
                    ],
                    id="loading-filtered-card",
                    custom_spinner=dmc.Skeleton(visible=True, h="100%", w="100%"),
                ),
                width="auto",
            ),
            dbc.Col(
                html.Div(
                    id="active-filters-card",
                    className="bg-white rounded-3 shadow-sm p-3 border border-light hover-shadow",
                ),
                width="auto",
            ),
        ],
        className="mb-4 g-3",
    )


def _build_main_content():
    """Build the main content section with tabs."""
    return dbc.Row(
        [
            # Selectors column (left)
            _build_selectors_column(),
            # chart column (middle)
            dbc.Col(
                common_build._build_tabbed_content(
                    tabs=[
                        common_build.TabSpec(label="Chart", tab_id="chart"),
                        common_build.TabSpec(label="Table", tab_id="table"),
                        common_build.TabSpec(label="Rank", tab_id="rank"),
                    ],
                    prefix=FILTER_PREFIX,
                    filter_panel=common_build.FilterPanel(
                        children=_build_filter_children()
                    ),
                    include_secondary_chart=True,
                ),
                xs=12,
                lg=9,
            ),
        ],
        className="g-3",
    )


def _build_selectors_column():
    """Build the selectors column with improved styling and spacing."""
    return dbc.Col(
        html.Div(
            [
                html.Label(
                    [html.I(className="fas fa-tools me-2"), "Analysis Tool"],
                    className="text-dark fw-semibold mb-2 fs-5",
                ),
                dcc.Dropdown(
                    id="tool-selector",
                    options=[
                        {"label": "📊 Chart Analysis", "value": "chart"},
                        {"label": "📈 Rate Comparison", "value": "compare"},
                        {"label": "🎯 Target Analysis", "value": "target"},
                        {"label": "⚖️ Relative Risk", "value": "relative"},
                    ],
                    value="chart",
                    clearable=False,
                    className="border-0 shadow-sm mb-2",
                    style={
                        "borderRadius": "8px",
                        "fontSize": "15px",
                    },
                ),
                html.P(
                    "Visualize experience data across features with flexible charting.",
                    id="tool-description",
                    style={
                        "fontSize": "0.85em",
                        "color": "gray",
                        "marginTop": "0px",
                        "marginBottom": "10px",
                    },
                ),
                html.Button(
                    [html.I(className="fas fa-sync-alt me-2"), "Update Analysis"],
                    id="update-content-button",
                    n_clicks=0,
                    className="btn btn-primary w-100 shadow-sm mb-4",
                    style={"borderRadius": "8px", "fontSize": "15px"},
                ),
                html.H5(
                    [html.I(className="fas fa-sliders-h me-2"), "Analysis Options"],
                    className="text-dark fw-semibold mb-3 fs-5",
                ),
                html.Div(
                    id="chart-selectors",
                    className="overflow-auto custom-scrollbar selector-container",
                    style={
                        "max-height": "calc(100vh - 300px)",
                        "backgroundColor": "#f0f7f0",
                        "padding": "15px",
                        "borderRadius": "8px",
                        "width": "100%",
                    },
                ),
            ],
            className="bg-white rounded-3 shadow-sm p-4 border border-light h-100 mb-3 mb-lg-0",
            style={"minWidth": "100%"},
        ),
        xs=12,
        lg=3,
    )


def _build_filter_children():
    """Build the contents of the filter offcanvas panel."""
    return [
        html.H4(
            [html.I(className="fas fa-filter me-2"), "Data Filters"],
            className="mb-3",
        ),
        _build_bookmarks_card(),
        html.Button(
            [html.I(className="fas fa-undo me-2"), "Reset Filters"],
            id={"type": "filter-reset-button", "prefix": FILTER_PREFIX},
            n_clicks=0,
            className="btn btn-outline-primary w-100 shadow-sm mb-4",
        ),
        html.Div(
            id=f"{FILTER_PREFIX}-filters",
            className="overflow-auto custom-scrollbar",
            style={
                "max-height": "calc(100vh - 300px)",
                "backgroundColor": "#f0f7f0",
                "padding": "15px",
                "borderRadius": "8px",
                "width": "100%",
            },
        ),
    ]


def _build_bookmarks_card():
    """Build the bookmarks card inside the filter panel."""
    return dbc.Card(
        [
            dbc.CardHeader(
                html.H6(
                    [html.I(className="fas fa-bookmark me-2"), "Bookmarks"],
                    className="mb-0",
                )
            ),
            dbc.CardBody(
                [
                    dbc.Row(
                        [
                            dbc.Col(
                                dbc.Input(
                                    id="bookmark-name-input",
                                    placeholder="Bookmark name...",
                                    size="sm",
                                ),
                                width=9,
                            ),
                            dbc.Col(
                                dbc.Button(
                                    "Save",
                                    id="save-bookmark-button",
                                    color="success",
                                    size="sm",
                                    n_clicks=0,
                                    className="w-100",
                                ),
                                width=3,
                            ),
                        ],
                        className="mb-2 g-1",
                    ),
                    dcc.Dropdown(
                        id="bookmark-dropdown",
                        placeholder="Select bookmark...",
                        className="mb-2",
                    ),
                    dbc.Row(
                        [
                            dbc.Col(
                                dbc.Button(
                                    [html.I(className="fas fa-upload me-1"), "Load"],
                                    id="load-bookmark-button",
                                    color="primary",
                                    size="sm",
                                    n_clicks=0,
                                    className="w-100",
                                ),
                                width=6,
                            ),
                            dbc.Col(
                                dbc.Button(
                                    [html.I(className="fas fa-trash me-1"), "Delete"],
                                    id="delete-bookmark-button",
                                    color="outline-danger",
                                    size="sm",
                                    n_clicks=0,
                                    className="w-100",
                                ),
                                width=6,
                            ),
                        ],
                        className="g-1",
                    ),
                ],
                className="p-2",
            ),
        ],
        className="mb-3 shadow-sm",
    )


#    ____      _ _ _                _
#   / ___|__ _| | | |__   __ _  ___| | _____
#  | |   / _` | | | '_ \ / _` |/ __| |/ / __|
#  | |__| (_| | | | |_) | (_| | (__|   <\__ \
#   \____\__,_|_|_|_.__/ \__,_|\___|_|\_\___/


@callback(
    [
        Output("store-initial-filters", "data"),
        Output("chart-selectors", "children"),
        Output(f"{FILTER_PREFIX}-filters", "children"),
        Output("card", "children"),
    ],
    [Input("store-dataset", "data")],
    [State("store-config", "data"), State("store-filter-values", "data")],
)
def load_data(dataset_name, config, saved_filter_values):
    """Load data and create selectors."""
    if not dataset_name or config is None:
        raise dash.exceptions.PreventUpdate

    try:
        config = dh.get_trusted_config(config)
        dataset = dh.load_dataset(config)
    except (ValueError, FileNotFoundError) as err:
        raise dash.exceptions.PreventUpdate from err

    logger.debug("generate selectors and filters")
    filter_dict = dh.generate_filters(
        df=dataset,
        prefix=FILTER_PREFIX,
        config=config,
        initial_values=saved_filter_values,
    )
    selectors_default = dh.generate_selectors(
        config=config,
        prefix="chart",
        selector_dict={
            "x_axis": True,
            "y_axis": True,
            "target": False,
            "color": True,
            "chart_type": True,
            "numerator": True,
            "denominator": True,
            "multi_numerator": False,
            "multi_denominator": False,
            "secondary": True,
            "x_bins": True,
            "add_line": True,
            "rates": False,
            "weights": False,
            "normalize": True,
            "y_log": True,
            "relative": False,
            "relative_to": False,
            "relative_cols": False,
            "subset_dict": False,
            "flip_x_color": False,
            "rank_columns": True,
        },
    )
    logger.debug("generating card")
    card = dh.generate_card(
        df=dataset,
        card_list=dh.get_card_list(config),
        title="All Data",
        color="LightSkyBlue",
    )

    # Store only plain JSON-serializable filter metadata in the browser session
    filter_metadata = {
        "str_cols": filter_dict["str_cols"],
        "num_cols": filter_dict["num_cols"],
        "cat_values": filter_dict["cat_values"],
        "min_max": filter_dict["min_max"],
    }

    return (
        filter_metadata,
        selectors_default,
        filter_dict["filters"],
        card,
    )


@callback(
    [
        Output(f"{FILTER_PREFIX}-tab-content", "children"),
        Output(f"{FILTER_PREFIX}-chart-secondary", "children"),
        Output("filtered-card", "children"),
        Output("experience-toast", "is_open"),
        Output("experience-toast", "children"),
    ],
    [
        # tabs
        Input(f"{FILTER_PREFIX}-tabs", "active_tab"),
        # update button
        Input("update-content-button", "n_clicks"),
        # tools
        State("tool-selector", "value"),
        # selectors
        State({"type": "chart-selector", "index": ALL}, "value"),
        State({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
        State({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
        # stores
        State("store-dataset", "data"),
        State("store-initial-filters", "data"),
        State("store-config", "data"),
    ],
    prevent_initial_call=True,
)
def update_tab_content(
    active_tab,
    n_clicks,
    tool,
    selectors,
    str_filters,
    num_filters,
    dataset,
    filter_dict,
    config,
):
    """Create chart and table for experience analysis."""
    if not n_clicks and not active_tab:  # Prevent update if neither trigger is present
        raise dash.exceptions.PreventUpdate

    try:
        logger.debug("creating tab content")
        config = dh.get_trusted_config(config)
        dataset = dh.load_dataset(config)
        config_dataset = config["datasets"][config["general"]["dataset"]]
        allowed_features = set(config_dataset["columns"]["features"])

        # callback context
        states_info = dh._inputs_flatten_list(callback_context.states_list)
        x_axis = dh._inputs_parse_id(states_info, "x_axis_selector")
        y_axis = dh._inputs_parse_id(states_info, "y_axis_selector")
        color = dh._inputs_parse_id(states_info, "color_selector")
        chart_type = dh._inputs_parse_id(states_info, "chart_type_selector")
        rates = dh._inputs_parse_id(states_info, "rates_selector")
        weights = dh._inputs_parse_id(states_info, "weights_selector")
        secondary = dh._inputs_parse_id(states_info, "secondary_selector")
        x_bins = dh._inputs_parse_id(states_info, "x_bins_selector")
        add_line = dh._inputs_parse_id(states_info, "add_line_selector")
        y_log = dh._inputs_parse_id(states_info, "y_log_selector")
        numerator = dh._inputs_parse_id(states_info, "numerator_selector")
        denominator = dh._inputs_parse_id(states_info, "denominator_selector")
        target = dh._inputs_parse_id(states_info, "target_selector")
        normalize = dh._inputs_parse_id(states_info, "normalize_selector")
        relative = dh._inputs_parse_id(states_info, "relative_selector")
        relative_to = dh._inputs_parse_id(states_info, "relative_to_selector")
        relative_cols = dh._inputs_parse_id(states_info, "relative_cols_selector")
        subset_dict = dh._inputs_parse_id(states_info, "subset_dict_selector")
        flip_x_color = dh._inputs_parse_id(states_info, "flip_x_color_selector")
        rank_columns = dh._inputs_parse_id(states_info, "rank_columns_selector")
        if not subset_dict or subset_dict.strip() == "":
            subset_dict = None
        else:
            try:
                subset_dict = ast.literal_eval(subset_dict)
            except Exception:
                logger.warning(f"`{subset_dict}` is not a dictionary.")
                subset_dict = None

        # filter the dataset - only filter what's needed
        # pre-collect to avoid multiple downstream collections
        logger.debug("filtering dataset")
        str_cols = (
            [col for col in filter_dict.get("str_cols", []) if col in allowed_features]
            if isinstance(filter_dict, dict)
            else None
        )
        num_cols = (
            [col for col in filter_dict.get("num_cols", []) if col in allowed_features]
            if isinstance(filter_dict, dict)
            else None
        )
        filtered_df = dh.filter_data(
            df=dataset,
            callback_context=states_info,
            str_cols=str_cols,
            num_cols=num_cols,
        )
        if isinstance(filtered_df, pl.LazyFrame):
            filtered_df = filtered_df.collect().lazy()
        logger.debug("filtered dataset")

        # create cards
        card_list = dh.get_card_list(config)
        filtered_card = dh.generate_card(
            df=filtered_df,
            card_list=card_list,
            title="Filtered",
            color="LightGreen",
        )

        chart_secondary = None
        tab_content = None

        # Early validation for chart/table tabs
        if (
            active_tab in [f"{FILTER_PREFIX}-tab-chart", f"{FILTER_PREFIX}-tab-table"]
        ) and (x_axis is None or y_axis is None):
            return (
                "Select X-Axis and Y-Axis to view content",
                None,
                filtered_card,
                False,
                "",
            )

        # update tab content based on tab and tool
        if active_tab == f"{FILTER_PREFIX}-tab-chart":
            if tool == "compare":
                chart = charters.compare_rates(
                    df=filtered_df,
                    x_axis=x_axis,
                    rates=rates,
                    weights=weights,
                    secondary=secondary,
                    x_bins=x_bins,
                )
            elif tool == "chart":
                if normalize:
                    filtered_df = experience.normalize(
                        df=filtered_df,
                        features=normalize,
                        normalize_col=numerator,
                        weight_col=denominator,
                        add_norm_col=False,
                        ratio=True,
                    )
                chart = charters.chart(
                    df=filtered_df,
                    x_axis=x_axis,
                    y_axis=y_axis if chart_type != "heatmap" else color,
                    color=color if chart_type != "heatmap" else y_axis,
                    type=chart_type,
                    numerator=numerator,
                    denominator=denominator,
                    x_bins=x_bins,
                    add_line=add_line,
                    y_log=y_log,
                )
                if secondary:
                    if color:
                        type = "histogram"
                        barmode = "group"
                    else:
                        type = "bar"
                        barmode = "relative"
                    chart_secondary = charters.chart(
                        df=filtered_df,
                        x_axis=x_axis,
                        y_axis=secondary,
                        color=color,
                        type=type,
                        x_bins=x_bins,
                        barmode=barmode,
                    )
                    chart_secondary = dcc.Graph(figure=chart_secondary)
            elif tool == "target":
                chart = charters.target(
                    df=filtered_df,
                    target=[target],
                    features=config_dataset["columns"]["features"],
                    numerator=numerator,
                    denominator=denominator,
                    add_line=add_line,
                )
            elif tool == "relative":
                chart = charters.relative_risk(
                    df=filtered_df,
                    y_axis=y_axis,
                    features=relative,
                    numerator=numerator,
                    denominator=denominator,
                    relative_to=relative_to,
                    relative_cols=relative_cols,
                    subset_dict=subset_dict,
                    x_bins=x_bins,
                    add_line=add_line,
                    flip_x_color=flip_x_color,
                )
                if flip_x_color:
                    relative, relative_cols = relative_cols, relative
                if secondary:
                    if relative_cols:
                        type = "histogram"
                        barmode = "group"
                    else:
                        type = "bar"
                        barmode = "relative"
                    chart_secondary = charters.chart(
                        df=filtered_df,
                        x_axis=relative,
                        y_axis=secondary,
                        color=relative_cols,
                        type=type,
                        x_bins=x_bins,
                        barmode=barmode,
                    )
                    chart_secondary = dcc.Graph(figure=chart_secondary)
            tab_content = html.Div([dcc.Graph(figure=chart)])

        elif active_tab == f"{FILTER_PREFIX}-tab-table":
            if tool == "compare":
                table = charters.compare_rates(
                    df=filtered_df,
                    x_axis=x_axis,
                    rates=rates,
                    weights=weights,
                    secondary=secondary,
                    x_bins=x_bins,
                    display=False,
                )
            elif tool == "chart":
                table = charters.chart(
                    df=filtered_df,
                    x_axis=x_axis,
                    y_axis=y_axis,
                    color=color,
                    type=chart_type,
                    numerator=numerator,
                    denominator=denominator,
                    x_bins=x_bins,
                    add_total=True,
                    display=False,
                )
            elif tool == "target":
                # give blank table
                table = filtered_df.head(0)
            elif tool == "relative":
                table = charters.relative_risk(
                    df=filtered_df,
                    y_axis=y_axis,
                    features=relative,
                    numerator=numerator,
                    denominator=denominator,
                    relative_to=relative_to,
                    relative_cols=relative_cols,
                    subset_dict=subset_dict,
                    x_bins=x_bins,
                    add_line=add_line,
                    flip_x_color=flip_x_color,
                    display=False,
                )

            columnDefs = dash_formats.get_column_defs(table)
            grid = dag.AgGrid(
                id={"type": "data-table", "tab": "table", "page": FILTER_PREFIX},
                rowData=table.to_dict("records"),
                columnDefs=columnDefs,
                dashGridOptions={
                    "enableRangeSelection": True,
                    "copyHeadersToClipboard": True,
                    "enableCellTextSelection": True,
                    "defaultColDef": {
                        "sortable": True,
                        "filter": True,
                        "resizable": True,
                    },
                },
                className="ag-theme-alpine",
                columnSize="sizeToFit",
            )

            export_button = common_build._build_export_button("table", FILTER_PREFIX)
            tab_content = html.Div([export_button, grid])

        elif active_tab == f"{FILTER_PREFIX}-tab-rank":
            rank_features = (
                rank_columns if rank_columns else config_dataset["columns"]["features"]
            )
            rank = metrics.ae_rank(
                df=filtered_df,
                features=rank_features,
                actuals=config_dataset["columns"]["actuals_amt"],
                expecteds=config_dataset["columns"]["expecteds_amt"],
                exposures=config_dataset["columns"]["exposure_amt"],
                bin_threshold=20,
                n_bins=10,
            )

            columnDefs = dash_formats.get_column_defs(rank)

            grid = dag.AgGrid(
                id={"type": "data-table", "tab": "rank", "page": FILTER_PREFIX},
                rowData=rank.to_dict("records"),
                columnDefs=columnDefs,
                dashGridOptions={
                    "enableRangeSelection": True,
                    "copyHeadersToClipboard": True,
                    "enableCellTextSelection": True,
                    "defaultColDef": {
                        "sortable": True,
                        "filter": True,
                        "resizable": True,
                    },
                },
                className="ag-theme-alpine",
                columnSize="sizeToFit",
            )

            rank_description = html.P(
                children=[
                    "Rank identifies features driving A/E deviations. "
                    "'Issue' ranks high-loss values with high-loss percentages. "
                    "'Driver' ranks high-loss values with small exposure.",
                    html.Br(),
                    "Issue = abs((actuals - expected) * (actuals/expected - 1))",
                    html.Br(),
                    "Driver = abs((actuals - expected) * (1 - exposure/total_exposure))",
                ],
                style={"fontSize": "0.85em", "color": "gray", "marginBottom": "6px"},
            )

            export_button = common_build._build_export_button("rank", FILTER_PREFIX)
            tab_content = html.Div([rank_description, export_button, grid])

        return tab_content, chart_secondary, filtered_card, False, ""

    except Exception as e:
        logger.error(f"Error updating tab content: {e}")
        return dash.no_update, dash.no_update, dash.no_update, True, str(e)


@callback(
    [
        Output({"type": "chart-selector-group", "index": ALL}, "style"),
    ],
    [Input("tool-selector", "value")],
    [State({"type": "chart-selector-group", "index": ALL}, "id")],
    prevent_initial_call=True,
)
def toggle_tool(tool, all_selectors):
    """Toggle selectors based on tool."""
    logger.debug("toggle selectors")
    chart_selectors = [
        "x_axis",
        "y_axis",
        "color",
        "chart_type",
        "numerator",
        "denominator",
        "secondary",
        "x_bins",
        "add_line",
        "normalize",
        "y_log",
        "rank_columns",
    ]
    compare_selectors = [
        "x_axis",
        "rates",
        "weights",
        "secondary",
        "x_bins",
    ]
    target_selectors = [
        "target",
        "multi_numerator",
        "multi_denominator",
        "add_line",
    ]
    relative_selectors = [
        "y_axis",
        "relative",
        "relative_cols",
        "numerator",
        "denominator",
        "secondary",
        "x_bins",
        "add_line",
        "relative_to",
        "subset_dict",
        "flip_x_color",
    ]
    # determine which selectors to toggle
    if tool == "chart":
        show_selectors = chart_selectors
    elif tool == "compare":
        show_selectors = compare_selectors
    elif tool == "target":
        show_selectors = target_selectors
    elif tool == "relative":
        show_selectors = relative_selectors
    else:
        return [dash.no_update for _ in all_selectors]

    # hide or show selectors
    style_updates = []
    for selector_id in all_selectors:
        selector_key = selector_id["index"]
        if selector_key in show_selectors:
            style_updates.append({"display": "block"})
        else:
            style_updates.append({"display": "none"})

    return style_updates


@callback(
    Output("tool-description", "children"),
    [Input("tool-selector", "value")],
    prevent_initial_call=True,
)
def update_tool_description(tool):
    """Update tool description based on selected tool."""
    descriptions = {
        "chart": "Visualize experience data across features with flexible charting.",
        "compare": "Compare multiple rate side by side.",
        "target": "Analyze how features relate to a selected target metric.",
        "relative": (
            "Relative risk compares the 'y-axis' of each 'relative feature' "
            "against a reference level, with the option to split by 'relative "
            "columns'. "
        ),
    }
    return descriptions.get(tool, "")


@callback(
    Output("active-filters-card", "children"),
    [
        Input({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
        Input({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
    ],
    [
        State({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "id"),
        State({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "id"),
        State("store-initial-filters", "data"),
    ],
    prevent_initial_call=True,
)
def update_active_filters_card(
    str_filters, num_filters, str_filter_ids, num_filter_ids, filter_dict
):
    """Update the card showing active filters."""
    if not isinstance(filter_dict, dict):
        raise dash.exceptions.PreventUpdate

    active_filters = []

    # Check string filters
    for filter_val, filter_id in zip(str_filters, str_filter_ids, strict=False):
        col = filter_id["index"]
        unique_count = len(filter_dict["cat_values"][col])
        if filter_val and len(filter_val) < unique_count:
            active_filters.append(col)

    # Check numeric filters
    for filter_val, filter_id in zip(num_filters, num_filter_ids, strict=False):
        if filter_val:
            col = filter_id["index"]
            min_val = filter_dict["min_max"][f"{col}_min"]
            max_val = filter_dict["min_max"][f"{col}_max"]
            if (filter_val[0] > min_val) or (filter_val[1] < max_val):
                active_filters.append(col)

    # Create card content
    if not active_filters:
        content = [
            html.H6("Active Filters", className="mb-2"),
            html.P("None", className="text-muted mb-0"),
        ]
    else:
        content = [
            html.H6("Active Filters", className="mb-2"),
            html.Ul(
                [html.Li(col) for col in sorted(active_filters)],
                className="mb-0 ps-3",
            ),
        ]

    return content


@callback(
    Output("store-filter-values", "data"),
    Input({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
    Input({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
    State({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "id"),
    State({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "id"),
    prevent_initial_call=True,
)
def save_filter_state(str_vals, num_vals, str_ids, num_ids):
    """Persist current filter values to session store for cross-navigation restore."""
    str_filters = {
        id_["index"]: val for id_, val in zip(str_ids, str_vals, strict=False)
    }
    num_filters = {
        id_["index"]: val for id_, val in zip(num_ids, num_vals, strict=False)
    }
    return {"str_filters": str_filters, "num_filters": num_filters}


@callback(
    Output({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
    Output({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
    Input({"type": "filter-reset-button", "prefix": FILTER_PREFIX}, "n_clicks"),
    State("store-initial-filters", "data"),
    prevent_initial_call=True,
)
def reset_filters(n_clicks, filter_dict):
    """Clear the filters."""
    if not n_clicks or not isinstance(filter_dict, dict):
        raise dash.exceptions.PreventUpdate
    str_reset = [[]] * len(filter_dict["str_cols"])
    num_reset = [
        [filter_dict["min_max"][f"{col}_min"], filter_dict["min_max"][f"{col}_max"]]
        for col in filter_dict["num_cols"]
    ]
    return str_reset, num_reset


@callback(
    Output("bookmark-dropdown", "options"),
    Input("store-bookmarks", "data"),
    prevent_initial_call=True,
)
def update_bookmark_dropdown(bookmarks):
    """Populate the bookmark dropdown from the bookmarks store."""
    if not bookmarks:
        return []
    return [{"label": name, "value": name} for name in sorted(bookmarks.keys())]


@callback(
    Output("store-bookmarks", "data"),
    Output("bookmark-name-input", "value"),
    Input("save-bookmark-button", "n_clicks"),
    State("bookmark-name-input", "value"),
    State({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
    State({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
    State({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "id"),
    State({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "id"),
    State("store-bookmarks", "data"),
    prevent_initial_call=True,
)
def save_bookmark(n_clicks, name, str_vals, num_vals, str_ids, num_ids, bookmarks):
    """Save current filter state as a named bookmark."""
    if not name or not name.strip():
        raise dash.exceptions.PreventUpdate
    bookmarks = dict(bookmarks) if bookmarks else {}
    str_filters = {
        id_["index"]: val for id_, val in zip(str_ids, str_vals, strict=False)
    }
    num_filters = {
        id_["index"]: val for id_, val in zip(num_ids, num_vals, strict=False)
    }
    bookmarks[name.strip()] = {"str_filters": str_filters, "num_filters": num_filters}
    return bookmarks, ""


@callback(
    Output(
        {"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL},
        "value",
        allow_duplicate=True,
    ),
    Output(
        {"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL},
        "value",
        allow_duplicate=True,
    ),
    Input("load-bookmark-button", "n_clicks"),
    State("bookmark-dropdown", "value"),
    State("store-bookmarks", "data"),
    State({"type": "filter-str", "prefix": FILTER_PREFIX, "index": ALL}, "id"),
    State({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "id"),
    State({"type": "filter-num", "prefix": FILTER_PREFIX, "index": ALL}, "value"),
    prevent_initial_call=True,
)
def load_bookmark(n_clicks, selected, bookmarks, str_ids, num_ids, current_num_vals):
    """Apply a saved bookmark's filter values to the current filters."""
    if not selected or not bookmarks or selected not in bookmarks:
        raise dash.exceptions.PreventUpdate
    bookmark = bookmarks[selected]
    str_vals = [bookmark["str_filters"].get(id_["index"], []) for id_ in str_ids]
    num_vals = [
        bookmark["num_filters"].get(id_["index"], current_num_vals[i])
        for i, id_ in enumerate(num_ids)
    ]
    return str_vals, num_vals


@callback(
    Output("store-bookmarks", "data", allow_duplicate=True),
    Input("delete-bookmark-button", "n_clicks"),
    State("bookmark-dropdown", "value"),
    State("store-bookmarks", "data"),
    prevent_initial_call=True,
)
def delete_bookmark(n_clicks, selected, bookmarks):
    """Delete the selected bookmark from the store."""
    if not selected or not bookmarks or selected not in bookmarks:
        raise dash.exceptions.PreventUpdate
    bookmarks = dict(bookmarks)
    del bookmarks[selected]
    return bookmarks
