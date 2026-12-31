"""
Utilities for app.

Provides functions for common used functions in app.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import dash_bootstrap_components as dbc
import duckdb
import pandas as pd
import polars as pl
import yaml
from dash import dcc, html

from morai.experience import tables
from morai.forecast import metrics
from morai.utils import custom_logger, helpers

logger = custom_logger.setup_logging(__name__)

num_to_str_count = 10


def convert_to_short_number(number: float) -> str:
    """
    Convert number to short number.

    Parameters
    ----------
    number : float
        Number to convert to short number.

    Returns
    -------
    str
        Short number.

    """
    for unit in ["", "K", "M", "B", "T"]:
        if abs(number) < 1000:
            return f"{number:.1f}{unit}"
        number /= 1000
    return f"{number:.1f}T"


def read_table(filepath: "Path") -> pl.LazyFrame:
    """
    Read table from file.

    Parameters
    ----------
    filepath : Path
        Path to the file.
    **kwargs
        Additional arguments for reading the file.

    Returns
    -------
    df : pl.LazyFrame
        Lazy Dataframe from the file.

    """
    if filepath.suffix == ".csv":
        df = pl.scan_csv(filepath)
    elif filepath.suffix == ".parquet":
        df = pl.scan_parquet(filepath)
    elif filepath.suffix == ".xlsx":
        df = pl.read_excel(filepath, sheet_name="rate_table").lazy()
    else:
        raise ValueError(f"File type not supported: {filepath}")

    # return dataframe
    if isinstance(df, pl.LazyFrame):
        df = df.collect()

    return df


def filter_data(
    df: pd.DataFrame | pl.LazyFrame,
    callback_context: list[dict],
    str_cols: list[str] | None = None,
    num_cols: list[str] | None = None,
    num_to_str_count: int = num_to_str_count,
    mult_table: pd.DataFrame | None = None,
) -> pd.DataFrame | pl.LazyFrame:
    """
    Filter data based on the callback context.

    Parameters
    ----------
    df : pd.DataFrame or pl.LazyFrame
        Lazy dataframe to filter.
    callback_context : list
        List of callback context.
    str_cols : list, optional
        List of string/categorical columns from generate_filters.
    num_cols : list, optional
        List of numeric columns from generate_filters.
    num_to_str_count : int
        Number of unique values to convert to string.
    mult_table : pd.DataFrame
        Multiplier dataframe to adjust a rate_table.

    Returns
    -------
    filtered_df : pd.DataFrame or pl.LazyFrame
        Filtered dataframe.

    """
    is_lazy = isinstance(df, pl.LazyFrame)
    if not is_lazy:
        df = pl.from_pandas(df).lazy()
    schema = df.collect_schema()

    # get string and numeric columns if not provided - collect
    # ideally would avoid to collect
    if str_cols is None or num_cols is None:
        str_cols = []
        num_cols = []
        numeric_cols_from_schema = [
            col_name
            for col_name, dtype in schema.items()
            if dtype in pl.datatypes.group.NUMERIC_DTYPES
        ]
        if numeric_cols_from_schema:
            unique_counts = df.select(
                [pl.col(c).n_unique().alias(c) for c in numeric_cols_from_schema]
            ).collect()
            for col_name in numeric_cols_from_schema:
                if unique_counts[col_name][0] < num_to_str_count:
                    str_cols.append(col_name)
                else:
                    num_cols.append(col_name)
        non_numeric_cols = [
            col_name
            for col_name, dtype in schema.items()
            if dtype not in pl.datatypes.group.NUMERIC_DTYPES
        ]
        str_cols.extend(non_numeric_cols)

    filtered_df = df

    # filter string columns
    for col in str_cols:
        str_values = _inputs_parse_id(callback_context, col)
        if str_values:
            if schema[col] in pl.datatypes.group.NUMERIC_DTYPES:
                str_values = [float(i) for i in str_values]
            filtered_df = filtered_df.filter(pl.col(col).is_in(str_values))

    # filter numeric columns
    for col in num_cols:
        num_values = _inputs_parse_id(callback_context, col)
        if num_values:
            filtered_df = filtered_df.filter(
                (pl.col(col) >= num_values[0]) & (pl.col(col) <= num_values[1])
            )

    # convert back to pandas
    if not is_lazy:
        filtered_df = filtered_df.collect().to_pandas()

    # apply the multiplier table if exists
    if mult_table is not None and not mult_table.empty:
        mult_table_cols = mult_table["category"].tolist()
        selected_dict = {}
        for mult in mult_table_cols:
            mult_values = _inputs_parse_id(callback_context, mult)
            if mult_values:
                selected_dict[mult] = [str(mult_values)]
        mt = tables.MortTable()
        filtered_df = mt.calc_derived_table_from_mults(
            selected_dict=selected_dict, rate_table=filtered_df, mult_table=mult_table
        )

    return filtered_df


def generate_filters(
    df: pd.DataFrame | pl.LazyFrame,
    prefix: str,
    num_to_str_count: int = num_to_str_count,
    config: dict[str, Any] | None = None,
    exclude_cols: list[str] | None = None,
    mult_table: pd.DataFrame | pl.LazyFrame | None = None,
    initial_values: dict | None = None,
) -> dict:
    """
    Generate a dictionary of dashboard options from dataframe.

    Parameters
    ----------
    df : pd.DataFrame or pl.LazyFrame
        Lazy dataframe to generate dropdown options.
    prefix : str
        Prefix for the dropdown options.
    num_to_str_count : int
        Number of unique values to convert to string.
    config : dict
        Configuration dictionary.
    exclude_cols : list
        List of columns to exclude from the dropdown options.
    mult_table : pd.DataFrame or pl.LazyFrame, optional
        Options to include from the mult_table.
    initial_values : dict, optional
        Initial values for the filters, with keys "str_filters" and "num_filters"
        mapping to dicts of column name to selected values.

    Returns
    -------
    filter_dict : dict
        Dictionary for the dashboard including following keys:
            - filters: list of filters
            - str_cols: list of string columns
            - num_cols: list of numeric columns

    """
    # initialize
    filters = []
    str_cols = []
    num_cols = []
    duckdb_filepath: Path | None = None

    # get column types
    is_lazy = isinstance(df, pl.LazyFrame)
    cat_orders: dict = {}
    if not is_lazy:
        for _col in df.columns:
            if hasattr(df[_col], "cat") and df[_col].cat.ordered:
                cat_orders[_col] = df[_col].cat.categories.tolist()
        df = pl.from_pandas(df).lazy()
    schema = df.collect_schema()
    columns = list(schema.keys())

    if config:
        config_dataset = config["datasets"][config["general"]["dataset"]]
        config_columns = config_dataset["columns"]["features"]
        columns = [col for col in columns if col in config_columns]

        # remove measure and rates from filters
        config_measures = config_dataset["columns"]["measures"]
        config_rates = config_dataset["columns"]["rates"]
        measures_and_rates = [
            col for col in columns if col in config_measures or col in config_rates
        ]
        exclude_cols = (
            exclude_cols + measures_and_rates if exclude_cols else measures_and_rates
        )

        # validated filepath of the data source (prevents traversal and SQLi)
        duckdb_filepath = get_dataset_filepath(config_dataset["filename"])

    if exclude_cols:
        columns = [col for col in columns if col not in exclude_cols]

    if not columns:
        return {}

    columns = sorted(columns)

    # get unique counts and categorical values
    cat_values: dict[str, list] = {}
    if duckdb_filepath:
        with duckdb.connect(
            ":memory:",
            config={
                "autoinstall_known_extensions": False,
                "autoload_known_extensions": False,
            },
        ) as con:
            rel = (
                con.read_parquet(str(duckdb_filepath))
                if duckdb_filepath.suffix.lower() == ".parquet"
                else con.read_csv(str(duckdb_filepath))
            )
            counts_expr = ", ".join(
                [
                    f'COUNT(DISTINCT "{_escape_sql_ident(col)}") '
                    f'as "{_escape_sql_ident(col)}"'
                    for col in columns
                ]
            )
            unique_counts = rel.aggregate(counts_expr).pl().row(0, named=True)

            cat_cols, num_cols_list = _classify_filter_columns(
                columns=columns,
                schema=schema,
                unique_counts=unique_counts,
                num_to_str_count=num_to_str_count,
                config=config,
            )

            for col in cat_cols:
                escaped_col = _escape_sql_ident(col)
                unique_vals = set(
                    rel.project(
                        f'CAST("{escaped_col}" AS VARCHAR) as "{escaped_col}"'
                    )
                    .distinct()
                    .pl()[col]
                    .drop_nulls()
                    .to_list()
                )
                if col in cat_orders:
                    ordered = [v for v in cat_orders[col] if str(v) in unique_vals]
                    cat_values[col] = ordered
                else:
                    cat_values[col] = sorted(unique_vals)
    else:
        unique_counts = (
            df.select([pl.col(col).n_unique().alias(col) for col in columns])
            .collect()
            .row(0, named=True)
        )

        cat_cols, num_cols_list = _classify_filter_columns(
            columns=columns,
            schema=schema,
            unique_counts=unique_counts,
            num_to_str_count=num_to_str_count,
            config=config,
        )

        if cat_cols:
            cat_df = df.select(cat_cols).collect()
            for col in cat_cols:
                unique_vals = set(
                    cat_df[col].drop_nulls().unique().cast(pl.Utf8).to_list()
                )
                if col in cat_orders:
                    ordered = [v for v in cat_orders[col] if str(v) in unique_vals]
                    cat_values[col] = ordered
                else:
                    cat_values[col] = sorted(unique_vals)

    # get numeric min/max values - collect
    min_max: dict[str, Any] = {}
    if num_cols_list:
        min_max_exprs = []
        for col in num_cols_list:
            min_max_exprs.append(pl.col(col).min().alias(f"{col}_min"))
            min_max_exprs.append(pl.col(col).max().alias(f"{col}_max"))
        min_max = df.select(min_max_exprs).collect().row(0, named=True)

    # create filters
    for col in columns:
        if col in cat_cols:
            options = [{"label": str(i), "value": i} for i in cat_values[col]]

            filter = html.Div(
                [
                    dbc.Button(
                        [
                            html.Span(col, style={"flex-grow": 1}),
                            html.I(className="fas fa-chevron-down"),
                        ],
                        id={
                            "type": "filter-collapse-button",
                            "prefix": prefix,
                            "index": col,
                        },
                        className="mb-2 w-100 text-start d-flex align-items-center",
                        color="light",
                    ),
                    dbc.Collapse(
                        dcc.Checklist(
                            id={
                                "type": "filter-str",
                                "prefix": prefix,
                                "index": col,
                            },
                            options=options,
                            value=(
                                initial_values.get("str_filters", {}).get(col, [])
                                if initial_values
                                else []
                            ),
                            className="ms-2",
                            labelStyle={"display": "block"},
                        ),
                        id={
                            "type": "filter-collapse",
                            "prefix": prefix,
                            "index": col,
                        },
                        is_open=False,
                    ),
                ],
                className="mb-3",
            )
            str_cols.append(col)

        else:
            min_val = min_max[f"{col}_min"]
            max_val = min_max[f"{col}_max"]

            filter = html.Div(
                [
                    dbc.Button(
                        [
                            html.Span(col, style={"flex-grow": 1}),
                            html.I(className="fas fa-chevron-down"),
                        ],
                        id={
                            "type": "filter-collapse-button",
                            "prefix": prefix,
                            "index": col,
                        },
                        className="mb-2 w-100 text-start d-flex align-items-center",
                        color="light",
                    ),
                    dbc.Collapse(
                        dcc.RangeSlider(
                            id={
                                "type": "filter-num",
                                "prefix": prefix,
                                "index": col,
                            },
                            min=min_val,
                            max=max_val,
                            step=1,
                            marks=None,
                            value=(
                                initial_values.get("num_filters", {}).get(
                                    col, [min_val, max_val]
                                )
                                if initial_values
                                else [min_val, max_val]
                            ),
                            tooltip={"placement": "top"},
                        ),
                        id={
                            "type": "filter-collapse",
                            "prefix": prefix,
                            "index": col,
                        },
                        is_open=False,
                    ),
                ],
                className="mb-3",
            )
            num_cols.append(col)
        filters.append(filter)

    # create radio options for mult_table
    if mult_table is not None and not mult_table.empty:
        categories = mult_table["category"].unique()
        for category in categories:
            mult_table_options = mult_table[mult_table["category"] == category][
                "subcategory"
            ].unique()
            options = [
                {"label": str(i), "value": i} for i in sorted(mult_table_options)
            ]

            default_value = options[0]["value"] if len(options) > 0 else None

            filter = html.Div(
                [
                    dbc.Button(
                        [
                            html.Span(category, style={"flex-grow": 1}),
                            html.I(className="fas fa-chevron-down"),
                        ],
                        id={
                            "type": "filter-collapse-button",
                            "prefix": prefix,
                            "index": category,
                        },
                        className="mb-2 w-100 text-start d-flex align-items-center",
                        color="light",
                    ),
                    dbc.Collapse(
                        dcc.RadioItems(
                            id={
                                "type": "filter-str",
                                "prefix": prefix,
                                "index": category,
                            },
                            options=options,
                            value=default_value,
                            className="ms-2",
                            labelStyle={"display": "block"},
                        ),
                        id={
                            "type": "filter-collapse",
                            "prefix": prefix,
                            "index": category,
                        },
                        is_open=False,
                    ),
                ],
                className="mb-3",
            )
            str_cols.append(category)
            filters.append(filter)

    filter_dict = {
        "filters": filters,
        "str_cols": str_cols,
        "num_cols": num_cols,
        "cat_values": cat_values,
        "min_max": min_max,
    }
    return filter_dict


def get_active_filters(
    callback_context: Any,
    str_filters: list[Any] | None = None,
    num_filters: list[Any] | None = None,
) -> list[Any]:
    """
    Create a list of active filters for display.

    Parameters
    ----------
    callback_context : dash.callback_context
        The callback context containing states information
    str_filters : list, optional
        List of string filter values
    num_filters : list, optional
        List of numeric filter values (min/max pairs)

    Returns
    -------
    list
        List of html.Div elements representing active filters

    """
    active_filters_list = []

    # string filters
    if str_filters:
        for i, filter_value in enumerate(str_filters):
            if filter_value:
                col_name = [k["id"]["index"] for k in callback_context.states_list[0]][
                    i
                ]
                active_filters_list.append(
                    html.Div(
                        [
                            html.Strong(f"{col_name}: "),
                            ", ".join(str(v) for v in filter_value),
                        ],
                        className="mb-1",
                    )
                )

    # numeric filters
    if num_filters:
        for i, filter_value in enumerate(num_filters):
            if filter_value:
                col_name = [k["id"]["index"] for k in callback_context.states_list[1]][
                    i
                ]
                active_filters_list.append(
                    html.Div(
                        [
                            html.Strong(f"{col_name}: "),
                            f"{filter_value[0]} - {filter_value[1]}",
                        ],
                        className="mb-1",
                    )
                )

    return active_filters_list


def toggle_collapse(callback_context: Any, is_open: list, children: list) -> tuple:
    """
    Toggle collapse state of filter checklists.

    Parameters
    ----------
    callback_context : dash.callback_context
        The callback context containing states information
    is_open : List
        List of current collapse states
    children : List
        List of current button children

    Returns
    -------
    tuple
        Updated collapse states and button children

    """
    # callback not triggered
    ctx = callback_context
    if not ctx.triggered:
        return [False] * len(is_open), children

    # find which button was clicked
    button_id = callback_context.triggered[0]["prop_id"].split(".")[0]
    button_idx = json.loads(button_id)["index"]

    # initialize
    new_is_open = []
    new_children = []

    # update collapse states and button content
    for _, (col, is_open_state, child) in enumerate(
        zip(
            [x["id"]["index"] for x in callback_context.inputs_list[0]],
            is_open,
            children,
            strict=False,
        )
    ):
        # collapse state
        new_state = not is_open_state if col == button_idx else is_open_state
        new_is_open.append(new_state)

        # button content
        label = child[0]["props"]["children"]  # Get the column name
        new_children.append(
            [
                html.Span(label, style={"flex-grow": 1}),
                html.I(className=f"fas fa-chevron-{'up' if new_state else 'down'}"),
            ]
        )

    return new_is_open, new_children


def get_card_list(config: dict[str, Any]) -> list[str]:
    """
    Get list of variables to display in cards.

    Parameters
    ----------
    config : dict
        Configuration dictionary.

    Returns
    -------
    card_list : list
        List of cards.

    """
    config_dataset = config["datasets"][config["general"]["dataset"]]
    card_list = [
        config_dataset["columns"]["exposure_cnt"],
        config_dataset["columns"]["actuals_cnt"],
        config_dataset["columns"]["exposure_amt"],
        config_dataset["columns"]["actuals_amt"],
    ]
    return card_list


def generate_card(
    df: pl.LazyFrame,
    card_list: list[str],
    title: str = "Data",
    color: str = "Azure",
    inverse: bool = False,
    **kwargs,
) -> dbc.Card:
    """
    Generate cards.

    Parameters
    ----------
    df : pl.LazyFrame
        Lazy dataframe to gather KPI from.
    card_list : list
        List of cards to generate.
    title : str
        Title of the card.
    color : str
        Color of the card.
    inverse : bool
        Inverse color of text.
    **kwargs
        Additional arguments for card.

    Returns
    -------
    cards : list
        List of cards.

    """
    card_body_content = []

    # calculate sums for the card list columns in one go to optimize performance
    sums = df.select([pl.col(c).sum().alias(c) for c in card_list]).collect()
    for column in card_list:
        column_sum = sums[column][0]
        value_text = f"{column}: {convert_to_short_number(column_sum)}"
        card_body_content.append(html.P(value_text, className="card-text"))

    card = dbc.Card(
        [dbc.CardHeader(title), dbc.CardBody(card_body_content)],
        color=color,
        inverse=inverse,
        style={"width": "auto"},
        **kwargs,
    )

    return card


def generate_selectors(
    config: dict[str, Any],
    prefix: str,
    selector_dict: dict[str, bool],
) -> list[html.Div]:
    """
    Generate selectors.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    prefix : str
        Prefix to add to the selectors.
    selector_dict : dict
        Dictionary of selectors with the key as the selector and value
        as the value for displaying the selector.

    Returns
    -------
    selectors : list
        List of selectors.

    """
    config_dataset = config["datasets"][config["general"]["dataset"]]
    prefix_group = f"{prefix}-selector-group"
    prefix_selector = f"{prefix}-selector"

    # html elements
    all_selectors = [
        html.Div(
            id={"type": prefix_group, "index": "model_file"},
            children=[
                html.Label("Model"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "model_file_selector"},
                    options=[
                        {"label": key, "value": key}
                        for key in list_files_in_folder(helpers.FILES_PATH / "models")
                        if key.endswith(".joblib")
                    ],
                    placeholder="Select a Model",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("model_file") == True
            else {"display": "none"},
        ),
        # selectors
        html.H5(
            "Selectors",
            style={
                "border-bottom": "1px solid black",
                "padding-bottom": "5px",
            },
        ),
        html.Div(
            id={"type": prefix_group, "index": "x_axis"},
            children=[
                html.Label("X-Axis"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "x_axis_selector"},
                    options=config_dataset["columns"]["features"],
                    value=config_dataset["defaults"]["x_axis"],
                    clearable=False,
                    placeholder="Select X-Axis",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("x_axis") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "relative"},
            children=[
                html.Div(
                    [
                        html.Label("X-Axis/Relative Feature"),
                        html.Span(
                            "ℹ",  # Info icon  # noqa: RUF001
                            id="relative-info",
                            style={
                                "marginLeft": "8px",
                                "cursor": "help",
                                "color": "#007bff",
                                "fontWeight": "bold",
                                "fontSize": "16px",
                                "position": "relative",
                            },
                            title=(
                                "Relative feature is the feature that'd be "
                                "compared to while the relative columns would "
                                "be different segments if selected."
                            ),
                        ),
                    ],
                    style={"display": "flex", "alignItems": "center"},
                ),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "relative_selector"},
                    options=config_dataset["columns"]["features"],
                    value=None,
                    placeholder="Select Relative Feature",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("relative") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "y_axis"},
            children=[
                html.Label("Y-Axis"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "y_axis_selector"},
                    options=["ratio", "risk"] + config_dataset["columns"]["measures"],
                    value=config_dataset["defaults"]["y_axis"],
                    clearable=False,
                    placeholder="Select Y-Axis",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("y_axis") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "color"},
            children=[
                html.Label("Color"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "color_selector"},
                    options=config_dataset["columns"]["features"],
                    value=None,
                    placeholder="Select Color",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("color") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "relative_cols"},
            children=[
                html.Label("Color/Relative Columns"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "relative_cols_selector"},
                    options=config_dataset["columns"]["features"],
                    value=None,
                    placeholder="Select Relative Columns",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("relative_cols") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "chart_type"},
            children=[
                html.Label("Chart Type"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "chart_type_selector"},
                    options=["line", "bar", "heatmap"],
                    value="line",
                    placeholder="Select Chart Type",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("chart_type") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "target"},
            children=[
                html.Label("Target"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "target_selector"},
                    options=["ratio", "risk"] + config_dataset["columns"]["measures"],
                    value=config_dataset["defaults"]["y_axis"],
                    clearable=False,
                    placeholder="Select Target",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("target") == True
            else {"display": "none"},
        ),
        # additional options
        html.H5("Additional Options"),
        html.Div(
            id={"type": prefix_group, "index": "numerator"},
            children=[
                html.Label("Numerator"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "numerator_selector"},
                    options=config_dataset["columns"]["measures"],
                    value=config_dataset["defaults"]["numerator"],
                    placeholder="Select Numerator",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("numerator") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "denominator"},
            children=[
                html.Label("Denominator"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "denominator_selector"},
                    options=config_dataset["columns"]["measures"],
                    value=config_dataset["defaults"]["denominator"],
                    placeholder="Select Denominator",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("denominator") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "secondary"},
            children=[
                html.Label("Secondary"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "secondary_selector"},
                    options=config_dataset["columns"]["measures"],
                    value=None,
                    placeholder="Select Secondary",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("secondary") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "x_bins"},
            children=[
                html.Label("X Bins"),
                dbc.Input(
                    id={"type": prefix_selector, "index": "x_bins_selector"},
                    type="number",
                    value=None,
                    placeholder="Input X Bins",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("x_bins") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "normalize"},
            children=[
                html.Div(
                    [
                        html.Label("Normalize"),
                        html.Span(
                            "ℹ",  # Info icon  # noqa: RUF001
                            id="normalize-info",
                            style={
                                "marginLeft": "8px",
                                "cursor": "help",
                                "color": "#007bff",
                                "fontWeight": "bold",
                                "fontSize": "16px",
                                "position": "relative",
                            },
                            title=(
                                "Normalization adjusts values relative to the "
                                "selected features. Currently only supported when "
                                "'ratio' and 'risk' are selected for y-axis."
                            ),
                        ),
                    ],
                    style={"display": "flex", "alignItems": "center"},
                ),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "normalize_selector"},
                    options=config_dataset["columns"]["features"],
                    value=None,
                    clearable=True,
                    multi=True,
                    placeholder="Normalize By",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("normalize") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "add_line"},
            children=[
                html.Label("Y=1 Line"),
                dbc.Checkbox(
                    id={"type": prefix_selector, "index": "add_line_selector"},
                    value=False,
                    label="show line",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("add_line") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "y_log"},
            children=[
                html.Label("Y Log"),
                dbc.Checkbox(
                    id={"type": prefix_selector, "index": "y_log_selector"},
                    value=False,
                    label="show log scale",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("y_log") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "rates"},
            children=[
                html.Label("Rates"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "rates_selector"},
                    options=config_dataset["columns"]["rates"],
                    value=config_dataset["defaults"]["rates"],
                    clearable=False,
                    multi=True,
                    placeholder="Select Rates",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("rates") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "weights"},
            children=[
                html.Label("Weights"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "weights_selector"},
                    options=config_dataset["columns"]["measures"],
                    value=config_dataset["defaults"]["weights"],
                    multi=True,
                    placeholder="Select Weights",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("weights") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "pdp_weight"},
            children=[
                html.Label("PDP Weight"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "pdp_weight_selector"},
                    options=config_dataset["columns"]["measures"],
                    value=config_dataset["defaults"]["denominator"],
                    placeholder="Select Weight",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("pdp_weight") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "multi_numerator"},
            children=[
                html.Label("Multi Numerator"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "multi_numerator_selector"},
                    options=config_dataset["columns"]["measures"],
                    value=[config_dataset["defaults"]["numerator"]],
                    multi=True,
                    placeholder="Select Numerators",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("multi_numerator") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "multi_denominator"},
            children=[
                html.Label("Multi Denominator"),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "multi_denominator_selector"},
                    options=config_dataset["columns"]["measures"],
                    value=[config_dataset["defaults"]["denominator"]],
                    multi=True,
                    placeholder="Select Denominators",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("multi_denominator") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "relative_to"},
            children=[
                html.Div(
                    [
                        html.Label("Relative To"),
                        html.Span(
                            "ℹ",  # Info icon  # noqa: RUF001
                            id="relative-info",
                            style={
                                "marginLeft": "8px",
                                "cursor": "help",
                                "color": "#007bff",
                                "fontWeight": "bold",
                                "fontSize": "16px",
                                "position": "relative",
                            },
                            title=(
                                "Aggregate: compares to the overall aggregate. "
                                "Reference: compares to the lowest value in the group, "
                                "so that the lowest point will be 1."
                                "Subset: compares to a specific subset based on the "
                                "subset dict. "
                            ),
                        ),
                    ],
                    style={"display": "flex", "alignItems": "center"},
                ),
                dcc.Dropdown(
                    id={"type": prefix_selector, "index": "relative_to_selector"},
                    options=["aggregate", "subset", "reference"],
                    value="reference",
                    placeholder="Select Relative To",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("relative_to") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "subset_dict"},
            children=[
                html.Label("Subset Dict"),
                dcc.Textarea(
                    id={"type": prefix_selector, "index": "subset_dict_selector"},
                    placeholder='e.g. {"lob": ["Term", "UL"], "year": [2020, 2021]}',
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("subset_dict") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "flip_x_color"},
            children=[
                html.Label("Flip X Color"),
                dbc.Checkbox(
                    id={"type": prefix_selector, "index": "flip_x_color_selector"},
                    value=False,
                    label="flip x to color",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("flip_x_color") == True
            else {"display": "none"},
        ),
        html.Div(
            id={"type": prefix_group, "index": "rank_columns"},
            children=[
                html.Label("Rank Columns"),
                dcc.Dropdown(
                    id={
                        "type": prefix_selector,
                        "index": "rank_columns_selector",
                    },
                    options=config_dataset["columns"]["features"],
                    value=config_dataset["columns"]["features"],
                    multi=True,
                    placeholder="Select Rank Columns",
                ),
            ],
            style={"display": "block"}
            if selector_dict.get("rank_columns") == True
            else {"display": "none"},
        ),
    ]

    # filter selectors
    selectors = [
        selector
        for selector in all_selectors
        if hasattr(selector, "id") and selector.id.get("index") in selector_dict.keys()
    ]

    return selectors


def _escape_sql_ident(identifier: str) -> str:
    """Escape double quotes in a SQL identifier."""
    return identifier.replace('"', '""')


def _classify_filter_columns(
    columns: list[str],
    schema: Any,
    unique_counts: dict[str, Any],
    num_to_str_count: int,
    config: dict[str, Any] | None = None,
) -> tuple[list[str], list[str]]:
    """Classify filter columns into categorical and numeric lists."""
    cat_cols: list[str] = []
    num_cols_list: list[str] = []
    for col in columns:
        col_dtype = schema[col]
        if col_dtype not in pl.datatypes.group.NUMERIC_DTYPES:
            cat_cols.append(col)
        elif unique_counts[col] < num_to_str_count:
            cat_cols.append(col)
        else:
            num_cols_list.append(col)

    filter_type_overrides = config.get("filter_type_overrides", {}) if config else {}
    for col, filter_type in filter_type_overrides.items():
        if col not in columns:
            continue
        if filter_type == "checklist" and col in num_cols_list:
            num_cols_list.remove(col)
            cat_cols.append(col)
        elif filter_type == "slider" and col in cat_cols:
            cat_cols.remove(col)
            num_cols_list.append(col)

    return cat_cols, num_cols_list


def load_config(
    dash_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Load the yaml configuration file.

    Parameters
    ----------
    dash_config_path : str | Path | None
        Path to the yaml configuration file. Defaults to
        ``helpers.DASH_CONFIG_PATH``.

    Returns
    -------
    config : dict
        Configuration dictionary.

    """
    if dash_config_path is None:
        dash_config_path = helpers.DASH_CONFIG_PATH
    with open(dash_config_path, "r") as file:
        config = yaml.safe_load(file)
    config.pop("tokens", None)
    return config


def get_trusted_config(
    client_config: dict[str, Any] | str | None,
    dash_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Reload server-side dashboard config and select only a validated dataset.

    Client-side ``dcc.Store`` payloads can be tampered with, so dataset
    definitions, file paths, and column metadata are always read from the
    server configuration file.

    Parameters
    ----------
    client_config : dict | str | None
        Untrusted dataset name or config-shaped payload from the browser.
    dash_config_path : str | Path
        Path to the server dashboard configuration file.

    Returns
    -------
    config : dict
        Trusted server-side configuration dictionary.

    """
    server_config = load_config(dash_config_path)
    selected_dataset: Any = None
    if isinstance(client_config, str):
        selected_dataset = client_config
    elif isinstance(client_config, dict):
        general = client_config.get("general")
        if isinstance(general, dict):
            selected_dataset = general.get("dataset")
    elif client_config is not None:
        raise ValueError("Invalid configuration selection.")

    if selected_dataset is not None:
        if not isinstance(selected_dataset, str) or selected_dataset not in (
            server_config.get("datasets", {})
        ):
            raise ValueError(f"Unknown dataset: {selected_dataset!r}")
        server_config["general"]["dataset"] = selected_dataset

    return server_config


def get_dataset_filepath(filename: str) -> Path:
    """
    Resolve a dataset filename inside ``FILES_PATH / 'dataset'`` safely.

    Prevents path traversal outside the dataset directory and restricts files
    to supported dataset formats (``.parquet``, ``.csv``).

    Parameters
    ----------
    filename : str
        Dataset filename from the server configuration.

    Returns
    -------
    filepath : Path
        Validated resolved path to the dataset file.

    """
    if not isinstance(filename, str) or not filename:
        raise ValueError("Invalid dataset filename.")
    dataset_dir = (helpers.FILES_PATH / "dataset").resolve()
    filepath = (dataset_dir / filename).resolve()
    if not filepath.is_relative_to(dataset_dir) or filepath == dataset_dir:
        raise ValueError(f"Invalid dataset path: {filename!r}")
    if filepath.suffix.lower() not in {".parquet", ".csv"}:
        raise ValueError(f"Unsupported dataset file type: {filepath.suffix!r}")
    return filepath


def _get_allowed_filepath(
    folder_name: str,
    filename: str,
    allowed_suffixes: set[str],
) -> Path:
    """
    Resolve a plain filename inside ``FILES_PATH / folder_name`` safely.

    Enforces no path separators, server-side allowlist membership against the
    directory's files, allowed suffix, and resolved containment.
    """
    if not isinstance(filename, str) or not filename:
        raise ValueError(f"Invalid {folder_name} filename.")
    if Path(filename).name != filename:
        raise ValueError(f"Invalid {folder_name} filename: {filename!r}")
    base_dir = (helpers.FILES_PATH / folder_name).resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Directory does not exist: {base_dir}")
    allowed_files = {
        name
        for name in list_files_in_folder(str(base_dir))
        if Path(name).suffix.lower() in allowed_suffixes
    }
    if filename not in allowed_files:
        raise ValueError(f"File not allowed or not found: {filename!r}")
    filepath = (base_dir / filename).resolve()
    if (
        not filepath.is_relative_to(base_dir)
        or filepath.suffix.lower() not in allowed_suffixes
    ):
        raise ValueError(f"Invalid file path: {filename!r}")
    return filepath


def get_model_filepath(model_file: str) -> Path:
    """
    Resolve a model filename inside ``FILES_PATH / 'models'`` safely.

    Validates that ``model_file`` is a plain ``.joblib`` filename present in
    ``FILES_PATH / 'models'`` and does not traverse outside that directory.

    Parameters
    ----------
    model_file : str
        Model filename selected in the dashboard.

    Returns
    -------
    filepath : Path
        Validated resolved path to the ``.joblib`` model file.

    """
    return _get_allowed_filepath("models", model_file, {".joblib"})


def get_rate_filepath(rate_file: str) -> Path:
    """
    Resolve a rate filename inside ``FILES_PATH / 'rates'`` safely.

    Validates that ``rate_file`` is a plain ``.csv`` or ``.xlsx`` filename
    present in ``FILES_PATH / 'rates'`` and does not traverse outside that
    directory.

    Parameters
    ----------
    rate_file : str
        Rate filename selected in the dashboard.

    Returns
    -------
    filepath : Path
        Validated resolved path to the rate file.

    """
    return _get_allowed_filepath("rates", rate_file, {".csv", ".xlsx"})


@lru_cache(maxsize=8)
def _load_dataset_cached(filepath_str: str, mtime_ns: int) -> pl.LazyFrame:
    """Scan a validated parquet or csv dataset into an immutable LazyFrame."""
    del mtime_ns  # used solely as cache invalidation key
    filepath = Path(filepath_str)
    if filepath.suffix.lower() == ".parquet":
        return pl.scan_parquet(filepath)
    if filepath.suffix.lower() == ".csv":
        return pl.scan_csv(filepath)
    raise ValueError(f"Unsupported dataset file type: {filepath.suffix!r}")


def load_dataset(config: dict[str, Any]) -> pl.LazyFrame:
    """
    Load the active dataset from a trusted server config using an LRU cache.

    Parameters
    ----------
    config : dict
        Trusted server-side dashboard configuration dictionary.

    Returns
    -------
    lzdf : pl.LazyFrame
        LazyFrame scanning the validated dataset file.

    """
    dataset_name = config["general"]["dataset"]
    config_dataset = config["datasets"][dataset_name]
    file_path = get_dataset_filepath(config_dataset["filename"])
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path.name}")
    return _load_dataset_cached(str(file_path), file_path.stat().st_mtime_ns)


@lru_cache(maxsize=2)
def _load_model_results_cached(
    filepath_str: str, mtime_ns: int
) -> metrics.ModelResults:
    """Load ``model_results.json`` into a cached ``ModelResults`` instance."""
    del mtime_ns  # used solely as cache invalidation key
    return metrics.ModelResults(filepath=filepath_str)


def load_model_results() -> metrics.ModelResults:
    """
    Load ``FILES_PATH / 'result' / 'model_results.json'`` using an LRU cache.

    Returns
    -------
    model_results : metrics.ModelResults
        Loaded model results object.

    """
    filepath = (helpers.FILES_PATH / "result" / "model_results.json").resolve()
    if not filepath.is_file():
        raise FileNotFoundError("model_results.json not found.")
    return _load_model_results_cached(str(filepath), filepath.stat().st_mtime_ns)


def write_config(
    config: dict[str, Any], dash_config_path: str = helpers.DASH_CONFIG_PATH
) -> None:
    """
    Write the yaml configuration file.

    Parameters
    ----------
    config : dict
        Configuration dictionary.
    dash_config_path : str
        Path to the yaml configuration file.


    """
    with open(dash_config_path, "w") as file:
        yaml.dump(config, file, default_flow_style=False, sort_keys=False)


def list_files_in_folder(folder_path: str) -> list[str]:
    """
    List files in the directory.

    Parameters
    ----------
    folder_path : str
        Path to the folder.

    Returns
    -------
    files : list
        List of files in the folder.

    """
    # List all entries in the given folder
    all_entries = os.listdir(folder_path)
    # Filter out entries that are files
    files = [
        entry
        for entry in all_entries
        if os.path.isfile(os.path.join(folder_path, entry))
    ]
    return files


def flatten_columns(
    df: pd.DataFrame | pl.LazyFrame,
) -> pd.DataFrame | pl.LazyFrame:
    """
    Flatten columns in dataframe.

    Parameters
    ----------
    df : pd.DataFrame or pl.LazyFrame
        DataFrame to flatten columns.

    Returns
    -------
    df : pd.DataFrame or pl.LazyFrame
        DataFrame with flattened columns.

    """
    # check if lazy
    is_lazy = isinstance(df, pl.LazyFrame)

    if is_lazy:
        schema = df.collect_schema()
        columns = list(schema.keys())
        new_columns = []
        for col in columns:
            if isinstance(col, tuple):
                new_columns.append("__".join(str(c).strip() for c in col))
            else:
                new_columns.append(col)
        rename_dict = {
            old: new
            for old, new in zip(columns, new_columns, strict=False)
            if old != new
        }
        df = df.rename(rename_dict)
    else:  # pandas
        df = df.copy()
        columns = df.columns
        new_columns = []
        for col in columns:
            if isinstance(col, tuple):
                new_columns.append("__".join(str(c).strip() for c in col))
            else:
                new_columns.append(col)
        df.columns = new_columns

    return df


def _inputs_flatten_list(input_list: list[Any]) -> list[Any]:
    flat_list = []
    for item in input_list:
        if isinstance(item, dict):
            flat_list.append(item)
        elif isinstance(item, list):
            flat_list.extend(_inputs_flatten_list(item))
    return flat_list


def _inputs_parse_id(input_list: list[Any], id_value: str) -> Any:
    """
    Parse inputs for id value.

    This will get the value of an id from a dash callback_context list.

    Parameters
    ----------
    input_list : list
        List of inputs.
    id_value : str
        ID value to parse.

    Returns
    -------
    str
        Value of id value.

    """
    for input in input_list:
        input_id = input.get("id")
        # id is a dict
        if isinstance(input_id, dict):
            if input_id.get("index") == id_value:
                return input.get("value", None)
        elif isinstance(input_id, str):
            if input_id == id_value:
                return input.get("value", None)
    return None


def _inputs_parse_type(input_list: list, type_value: str, prefix: str) -> list:
    """
    Parse inputs for type value.

    This will get a list with a certain type from a dash callback_context list.

    Parameters
    ----------
    input_list : list
        List of inputs.
    type_value : str
        type to parse.
    prefix : str
        prefix of the id to parse.

    Returns
    -------
    list
        List of inputs with type value.

    """
    type_list = []
    for input in input_list:
        input_id = input.get("id")
        # id is a dict
        if isinstance(input_id, dict):
            if input_id.get("type") != type_value:
                continue
            if prefix is not None and input_id.get("prefix") != prefix:
                continue
            type_list.append(input)
    return type_list
