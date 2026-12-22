"""
CDC Data.

This module contains functions to work with CDC data. The CDC data is a
collection of data from the CDC Wonder database.

Link: https://wonder.cdc.gov/

There are data limitations from the CDC web service listed here
https://wonder.cdc.gov/datause.html#

For API use the following link is a reference on how to use.
https://wonder.cdc.gov/wonder/help/wonder-api.html

For instance the web service does not provide support for location based filters.

If wanting to further develop integration the following repository is a good
reference.

Link: https://github.com/alipphardt/cdc-wonder-api
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import requests

from morai.forecast import graduation
from morai.utils import custom_logger, helpers, sql
from morai.utils.custom_logger import suppress_logs
from morai.utils.helpers import check_merge

logger = custom_logger.setup_logging(__name__)

if TYPE_CHECKING:
    from pathlib import Path

# global variables
AGE_GROUP_ORDER = [
    "Not Stated",
    "< 1 year",
    "1-4 years",
    "5-9 years",
    "10-14 years",
    "5-14 years",
    "15-19 years",
    "20-24 years",
    "15-24 years",
    "25-34 years",
    "35-44 years",
    "45-54 years",
    "55-64 years",
    "65-74 years",
    "75-84 years",
    "85+ years",
    "All ages",
]


def get_cdc_data_xml(
    xml_filename: str,
    parse_date_col: str | None = None,
    convert_dtypes: bool = True,
    clean_df: bool = True,
) -> pd.DataFrame:
    """
    Get CDC data from an XML file.

    Parameters
    ----------
    xml_filename : str
        Path to the XML file that contains the request parameters.
    parse_date_col : str, optional
        Column name to parse dates.
    convert_dtypes : bool, optional
        Convert data types to the correct type.
    clean_df : bool, optional
        Clean the DataFrame.

    Returns
    -------
    cdc_df : pd.DataFrame
        DataFrame object.

    """
    # read the xml file
    xml_filepath = helpers.FILES_PATH / "integrations" / "cdc" / "xml" / xml_filename
    if not xml_filepath.exists():
        logger.error(f"File not found: {xml_filepath}")
        return None
    with open(xml_filepath, "r") as file:
        xml_request = file.read()

    # query cdc wonder
    data_id = _xml_parse_dataid(xml_request)
    url = f"https://wonder.cdc.gov/controller/datarequest/{data_id}"
    logger.debug(f"requesting data from CDC Wonder: {url}")

    # https://wonder.cdc.gov/datause.html
    response = requests.post(
        url, data={"request_xml": xml_request, "accept_datause_restrictions": "true"}
    )

    if response.status_code == 200:
        xml_response = response.text
    else:
        raise Exception(f"Error: {response.status_code, response.text}")

    # create the dataframe from the response
    logger.debug("creating dataframe from response")
    cdc_df = _xml_create_df(xml_response=xml_response)

    # parse the date-like column
    if parse_date_col:
        cdc_df[parse_date_col] = _parse_date_col(df=cdc_df, col=parse_date_col)

    # clean the dataframe
    if clean_df:
        cdc_df = suppress_logs(helpers.clean_df)(cdc_df, update_cat=False)
        if "year" in cdc_df.columns:
            cdc_df["year"] = cdc_df["year"].str[:4]
        if parse_date_col == "Month":
            cdc_df["reported_date"] = cdc_df["month"]
            cdc_df["month"] = cdc_df["month"].dt.month
        if parse_date_col == "mmwr_week_date":
            cdc_df["mmwr_week"] = cdc_df["mmwr_week_date"].dt.isocalendar().week
            cdc_df["mmwr_year"] = cdc_df["mmwr_week_date"].dt.isocalendar().year

    if convert_dtypes:
        cdc_df = _infer_dtypes(cdc_df)

    return cdc_df


def get_cdc_data_txt(
    txt_filename: str, convert_dtypes: bool = True, clean_df: bool = True
) -> pd.DataFrame:
    """
    Get CDC data from a TXT file.

    Parameters
    ----------
    txt_filename : str
        Path to the TXT file that contains the data.
    convert_dtypes : bool, optional
        Convert data types to the correct type.
    clean_df : bool, optional
        Clean the DataFrame.

    Returns
    -------
    cdc_df : pd.DataFrame
        DataFrame object.

    """
    # read the txt file
    txt_filepath = helpers.FILES_PATH / "integrations" / "cdc" / "txt" / txt_filename
    if not txt_filepath.exists():
        logger.error(f"File not found: {txt_filepath}")
        return None
    cdc_df = pd.read_csv(txt_filepath, sep="\t")

    # clean the dataframe
    if clean_df:
        cdc_df = suppress_logs(helpers.clean_df)(cdc_df, update_cat=False)
        if "notes" in cdc_df.columns:
            cdc_df = cdc_df.drop(columns=["notes"])
        # delete rows with all null values
        cdc_df = cdc_df.dropna(how="all")

    if convert_dtypes:
        cdc_df = _infer_dtypes(cdc_df)

    return cdc_df


def get_cdc_data_sql(db_filepath: str | Path, table_name: str) -> pd.DataFrame:
    """
    Get CDC data from a SQLite database.

    Parameters
    ----------
    db_filepath : str | Path
        Database file path.
    table_name : str
        Table name.

    Returns
    -------
    cdc_df : pd.DataFrame
        DataFrame object.

    """
    # read the data from the database
    query = f"""
            SELECT *
            FROM {table_name}
            """
    cdc_df = sql.read_sql(db_filepath, query)

    # get last date
    last_date = cdc_df["added_at"].max()

    # correctly order the age groups
    if "age_groups" in cdc_df.columns:
        cdc_df["age_groups"] = pd.Categorical(
            cdc_df["age_groups"], categories=AGE_GROUP_ORDER, ordered=True
        )
        cdc_df["age_groups"] = cdc_df["age_groups"].cat.remove_unused_categories()

    logger.debug(
        f"table `{table_name}` last updated at: {last_date}, rows: {len(cdc_df)}"
    )

    return cdc_df


def get_last_updated(table_name: str | None = None) -> dict:
    """
    Get the last updated meta of a table.

    Parameters
    ----------
    table_name : str, optional
        The name of the table to check. If None, defaults to "mcd18_cod".

    Returns
    -------
    last_update_meta : dict
        A dictionary containing:
        - "last_updated": The maximum "added_at" date from the table.
        - "data_through": The maximum "data_through" date from the table.
        - "days_elapsed": The number of days elapsed in the year
        - "recent_week": The recent week data is through

    """
    if table_name is None:
        table_name = "mcd18_cod"
    db_filepath = helpers.FILES_PATH / "integrations" / "cdc" / "cdc.sql"

    # query the table
    query = (
        f"SELECT MAX(added_at) as last_updated, MAX(data_through) as "
        f"data_through FROM {table_name}"
    )
    try:
        result = sql.read_sql(db_filepath, query)
    except Exception:
        logger.error(
            f"Error querying table `{table_name}` for last updated date: {db_filepath}"
        )
        return {
            "last_updated": None,
            "data_through": None,
            "days_elapsed": None,
        }
    last_updated = result["last_updated"].iloc[0]
    data_through = result["data_through"].iloc[0]
    start_of_year = pd.Timestamp(f"{data_through.year}-01-01")
    days_elapsed = (data_through - start_of_year).days + 1
    recent_week = data_through.isocalendar().week

    # create the dict
    result = {
        "last_updated": last_updated,
        "data_through": data_through,
        "days_elapsed": days_elapsed,
        "recent_week": recent_week,
    }

    return result


@lru_cache(maxsize=10)
def get_cdc_reference(sheet_name: str) -> pd.DataFrame:
    """
    Get CDC reference data.

    Parameters
    ----------
    sheet_name : str
        Sheet name.

    Returns
    -------
    reference_df : pd.DataFrame
        DataFrame object.

    """
    # read the data from the database
    filepath = helpers.FILES_PATH / "integrations" / "cdc" / "cdc_reference.xlsx"
    if not filepath.exists():
        logger.error(f"The reference file was not found here: {filepath}")
        return None
    reference_df = pd.read_excel(filepath, sheet_name=sheet_name)

    return reference_df


def map_reference(
    df: pd.DataFrame,
    col: str,
    on_dict: dict | None = None,
    sheet_name: str = "cod",
    category: str | None = None,
) -> pd.DataFrame:
    """
    Map a column from the CDC reference to the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe to map the column onto.
    col : str
        The column in the reference to map.
    on_dict : dict, optional
        Dictionary of the columns to match on.
        e.g. {"df_column": "reference_column"}
        If not provided, the default is {"icd-10_113_cause_list": "wonder_cause"}.
    sheet_name : str, optional
        The sheet name to use.
    category : str, optional
        The category to use.

    Returns
    -------
    df : pd.DataFrame
        The dataframe with the column mapped.

    """
    logger.debug(f"mapping reference column: {col}")
    # get the mapping sheet with appropiate reference and col
    mapping = get_cdc_reference(sheet_name=sheet_name)
    if category is not None:
        if category not in mapping["category"].unique():
            logger.error(f"The category {category} does not exist.")
            return df
        mapping = mapping[mapping["category"] == category]
    if on_dict is None:
        on_dict = {"icd-10_113_cause_list": "cause_wonder"}
    df_on = next(iter(on_dict.keys()))
    reference_on = next(iter(on_dict.values()))
    mapping = mapping[[reference_on, col]]
    mapping = mapping.drop_duplicates()

    # merge the col into the df
    df = check_merge(pd.merge)(
        left=df,
        right=mapping,
        how="left",
        left_on=df_on,
        right_on=reference_on,
    )

    # drop the reference column
    if reference_on != df_on and reference_on in df.columns:
        df = df.drop(columns=[reference_on])

    return df


def calc_mi(
    df: pd.DataFrame, rolling: int = 10, options: list | None = None
) -> pd.DataFrame:
    """
    Calculate the crude mortality improvement using a standardized population.

    The dataframe will create mi on a 1 year lookback and {rolling} lookback
    with different options. The rolling window is inclusive of the current year.
    For example, `rolling=5` for observation year 2025 uses the period
    2020-2025 (6 data points / 5 years of change).
      - "loglin": log-linear regression
      - "whl": whittaker-henderson-lowrie graduation
      - "geo": geometric (multiplicative) mortality improvement

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe that contains the deaths and the population by time period.
    rolling : int, optional
        The rolling time period.
    options: list, optional
        The options for the mortality improvement calculation.
        - "loglin": log-linear regression
        - "whl": whittaker-henderson-lowrie graduation
        - "geo": geometric (multiplicative) mortality improvement

    Returns
    -------
    mi_df : pd.DataFrame
        DataFrame object.

    """
    # validations
    # check if the columns exist
    columns_needed = ["year", "age_groups", "deaths", "population"]
    if not all(col in df.columns for col in columns_needed):
        logger.error(f"Columns not found: {columns_needed}")
        return None

    # check rolling parameter
    if rolling < 2:
        logger.error("The rolling parameter must be >= 2")
        return None

    if options is None:
        options = ["loglin", "whl", "geo"]

    # start calculation
    logger.info(
        "calculating mortality improvement by using a `2000 age adjusted` crude "
        "mortality rate"
    )

    # groupby year and age_groups and calculate crude 2000 adjusted mortality rate
    mi_grouped = (
        df.groupby(["year", "age_groups"])[["deaths", "population"]].sum().reset_index()
    )
    mi_grouped = map_reference(
        df=mi_grouped,
        col="population_%",
        on_dict={"age_groups": "age_bucket"},
        sheet_name="age_std_2000",
    )
    total_weight = mi_grouped.groupby("age_groups")["population_%"].first().sum()
    mi_grouped["population_%"] = mi_grouped["population_%"] / total_weight
    mi_grouped["crude_adj"] = (
        mi_grouped["deaths"]
        / mi_grouped["population"]
        * 100000
        * mi_grouped["population_%"]
    )
    mi_grouped["crude_adj_var"] = (
        mi_grouped["deaths"]
        * (100000 * mi_grouped["population_%"] / mi_grouped["population"]) ** 2
    )

    # calculate mortality improvement for each age_group
    mi_df_list = []
    for age_group in [*mi_grouped["age_groups"].unique(), "All ages"]:
        # filter and groupby
        if age_group == "All ages":
            mi_df_age = mi_grouped.copy()
        else:
            mi_df_age = mi_grouped[mi_grouped["age_groups"] == age_group]

        mi_df_age = (
            mi_df_age.groupby(["year"])[
                ["crude_adj", "crude_adj_var", "deaths", "population"]
            ]
            .sum()
            .reset_index()
        )
        mi_df_age["age_groups"] = age_group

        # 1-year MI
        mi_df_age["1_year_mi_pct"] = 1 - (
            mi_df_age["crude_adj"] / mi_df_age["crude_adj"].shift(1)
        )

        if "geo" in options:
            # geometric (multiplicative) MI
            n_years = mi_df_age["year"] - mi_df_age["year"].shift(rolling)
            mi_df_age[f"{rolling}_year_geo_mi_pct"] = 1 - (
                mi_df_age["crude_adj"] / mi_df_age["crude_adj"].shift(rolling)
            ) ** (1 / n_years)

        if "loglin" in options:
            # log-linear MI
            log_rate = np.log(mi_df_age["crude_adj"])
            year = mi_df_age["year"].astype(float)
            window = rolling + 1
            slope = log_rate.rolling(window).cov(year) / year.rolling(window).var()
            mi_df_age[f"{rolling}_year_mi_pct"] = 1 - np.exp(slope)

        if "whl" in options:
            # whittaker-henderson-lowrie (whl)
            log_rate = np.log(mi_df_age["crude_adj"])
            whl_weights = mi_df_age["crude_adj"] ** 2 / mi_df_age["crude_adj_var"]
            # optional: exclude covid from the trend
            # whl_weights = whl_weights.where(~mi_df_age["year"].between(2020, 2022), 0)
            # remove any infinite values
            valid = np.isfinite(log_rate) & np.isfinite(whl_weights)
            smooth_log = graduation.whl(
                rates=log_rate.where(valid, 0),
                weights=whl_weights.where(valid, 0),
                horizontal_order=3,
                horizontal_lambda=400,
            )
            smooth_log = pd.Series(smooth_log, index=mi_df_age.index)
            mi_df_age["whl_3_pct"] = 1 - np.exp(smooth_log.diff())

        mi_df_list.append(mi_df_age)
    mi_df = pd.concat(mi_df_list, ignore_index=True)

    # re-apply categorical ordering
    mi_df["age_groups"] = pd.Categorical(
        mi_df["age_groups"], categories=AGE_GROUP_ORDER, ordered=True
    )

    return mi_df


def compare_dfs(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    compare_col_dict: dict | None = None,
    compare_value_dict: dict | None = None,
) -> pd.DataFrame:
    """
    Compare two DataFrames.

    The comparison groups the dataframes by the columns and then compares the values
    chosen.

    Parameters
    ----------
    left_df : pd.DataFrame
        Left DataFrame.
    right_df : pd.DataFrame
        Right DataFrame.
    compare_col_dict : dict, optional
        Dictionary of the columns to compare.
    compare_value_dict : dict, optional
        Dictionary of the values to compare.

    Returns
    -------
    comparison_df : pd.DataFrame
        DataFrame object.

    """
    # set the default values
    if compare_value_dict is None:
        compare_value_dict = {"deaths": "deaths"}
    if compare_col_dict is None:
        compare_col_dict = {"year": "year"}

    # get the columns and values to compare
    left_col = next(iter(compare_col_dict.keys()))
    left_value = next(iter(compare_value_dict.keys()))
    right_col = next(iter(compare_col_dict.values()))
    right_value = next(iter(compare_value_dict.values()))

    # compare the dfs
    compare_df = left_df.groupby(left_col)[left_value].sum().reset_index()
    compare_df = compare_df.merge(
        right_df.groupby(right_col)[right_value].sum().reset_index(),
        how="outer",
        left_on=left_col,
        right_on=right_col,
        suffixes=("_left", "_right"),
    )
    compare_df[f"{left_value}_diff"] = (
        compare_df[f"{left_value}_left"] - compare_df[f"{right_value}_right"]
    )

    return compare_df


def get_top_deaths_by_age_group(
    df: pd.DataFrame, year: int, cod_col: str = "simple_grouping"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Get the top deaths by age group for a given year.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame object.
    year : int
        Year to get the top deaths by age group.
    cod_col : str, optional
        Column name to get the top deaths by.

    Returns
    -------
    (deaths_pivot, names_pivot) : tuple
        Tuple of the deaths pivot and the names pivot

    """
    # filter to year
    df_year = df[df["year"] == year].copy()

    # drop column if exists and filter out look up column
    if cod_col in df_year.columns:
        df_year = df_year.drop(columns=[cod_col])
    df_year = df_year[df_year["icd_sub_chapter"].notna()]

    # map the cod column
    df_year = map_reference(
        df=df_year,
        col=cod_col,
        on_dict={"icd_sub_chapter": "wonder_sub_chapter"},
    )

    # re-apply categorical ordering
    df_year["age_groups"] = pd.Categorical(
        df_year["age_groups"], categories=AGE_GROUP_ORDER, ordered=True
    )

    # group the data for top 10 deaths in each age_group
    grouped = (
        df_year.groupby(["age_groups", cod_col], observed=True)["deaths"]
        .sum()
        .reset_index()
    )
    grouped = grouped.sort_values(by=["age_groups", "deaths"], ascending=[True, False])
    top_deaths = grouped.groupby("age_groups", observed=False).head(10).copy()
    top_deaths["rank"] = top_deaths.groupby("age_groups", observed=False)[
        "deaths"
    ].rank(method="first", ascending=False)

    # create the pivots
    deaths_pivot = top_deaths.pivot(index="rank", columns="age_groups", values="deaths")
    names_pivot = top_deaths.pivot(index="rank", columns="age_groups", values=cod_col)

    return (deaths_pivot, names_pivot)


def _xml_parse_dataid(xml_string: str) -> str:
    """
    Parse the data-id from an XML string object for CDC Wonder.

    Parameters
    ----------
    xml_string : str
        XML string object.

    Returns
    -------
    data_id : str
        Data ID.

    """
    root = ET.fromstring(xml_string)
    param = root.find(".//parameter[name='B_1']/value")
    if param is None:
        raise ValueError("Could not find parameter 'B_1' in XML.")
    value = param.text
    if value is None:
        raise ValueError("Parameter 'B_1' has no text value.")
    data_id = value.split(".")[0]

    return data_id


def _xml_create_df(xml_response: str) -> pd.DataFrame:
    """
    Create a DataFrame from an XML string object.

    This is only for cdc wonder data.

    Parameters
    ----------
    xml_response : str
        XML string object that is the response

    Returns
    -------
    df : pd.DataFrame
        DataFrame object.

    """
    root = ET.fromstring(xml_response)

    # initialize variables
    column_values: list[str | None] = []
    cells: list[str | None] = []
    data_through: str | datetime | None = None

    # get the data-table
    data_table = root.find(".//data-table")
    if data_table is None:
        raise ValueError("Could not find 'data-table' in XML.")

    # check if show-totals is true
    param = root.find(".//parameter[@code='O_show_totals']/value")
    if param is None:
        raise ValueError("Could not find parameter 'O_show_totals' in XML.")
    show_totals = param.text
    if show_totals is None:
        raise ValueError("Parameter 'O_show_totals' has no text value.")
    if show_totals == "true":
        logger.warning(
            "show totals is true, this should be false with option `O_show_totals`"
        )

    # get the cdc mapping for columns
    cdc_mapping = get_cdc_reference(sheet_name="mapping")
    cdc_mapping = cdc_mapping[cdc_mapping["category"] == "mortality"]
    cdc_mapping.set_index("key", inplace=True)
    cdc_mapping = cdc_mapping["value"].to_dict()

    # get the column names
    byvariables = []
    for var in root.findall(".//byvariables/variable"):
        code = var.get("code")
        if code is not None:
            byvariables.append(code.split(".")[1])

    measure_parent = root.find(".//measure-selections")
    if measure_parent is None:
        raise ValueError("Could not find 'measure-selections' in XML.")
    measure_selections = []
    for measure in measure_parent.findall(".//measure"):
        code = measure.get("code")
        if code is not None:
            measure_selections.append(code.split(".")[1])
    columns = byvariables + measure_selections
    columns = [cdc_mapping.get(col, col) for col in columns]
    num_columns = len(columns)

    # initialize row-span counts and values for each column
    row_span_counts = [0] * num_columns
    column_values = [None] * num_columns

    # iterate over the rows
    rows = []
    for row in data_table.findall("r"):
        row_cells = row.findall("c")
        cell_idx = 0
        cells = []

        for idx in range(num_columns):
            if row_span_counts[idx] > 0:
                row_span_counts[idx] -= 1
            else:  # noqa: PLR5501
                if cell_idx < len(row_cells):
                    cell = row_cells[cell_idx]
                    cell_idx += 1
                    if "r" in cell.attrib:
                        # row-spanning cell
                        value = cell.get("l") or cell.get("v") or cell.text
                        row_span_counts[idx] = int(cell.attrib["r"]) - 1
                        column_values[idx] = value
                    else:
                        # regular cell
                        value = cell.get("v") or cell.get("l") or cell.text
                        column_values[idx] = value
                else:
                    # no more cells
                    column_values[idx] = None
            cells.append(column_values[idx])
        rows.append(cells)

    df = pd.DataFrame(rows, columns=columns)

    # add data_through column
    dataset = root.find(".//dataset")
    data_through = None
    if dataset is not None and "vintage" in dataset.attrib:
        vintage = dataset.attrib["vintage"]
        match = re.search(r"([A-Za-z]+ \d{1,2}, \d{4})", vintage)
        if match:
            try:
                data_through = datetime.strptime(match.group(1), "%B %d, %Y")
            except Exception:
                data_through = match.group(1)
    df["data_through"] = data_through

    return df


def _parse_date_col(df: pd.DataFrame, col: str = "Month") -> pd.Series:
    """
    Parse a cdc column that is date-like into a datetime series.

    CDC has a few columns from the wonder data that are date-like but will not
    parse to a friendly format without some cleaning.

    Options
    - Month
      - example: "Feb., 2026 (provisional and partial)"
      - clean: "2026-02-01"
    - mmwr_week_date
      - example: "2026 Week 13 ending April 04, 2026 (provisional)"
      - clean: "2026-04-04"

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame object.
    col : str
        Column name to parse dates such as "Month" or "MMWR Week".

    Returns
    -------
    parsed_dates : pd.Series
        Series of parsed dates.

    """
    if col not in df.columns:
        logger.error(f"Column not found: {col}")
        return pd.Series([None] * len(df))
    if col == "Month":
        parsed_dates = [date.split(" (")[0].strip() for date in df[col]]
        parsed_dates = [date.replace(".", "") for date in parsed_dates]
        parsed_dates = pd.to_datetime(parsed_dates, format="%b, %Y")
    elif col == "mmwr_week_date":
        parsed_dates = pd.to_datetime(
            df[col].str.extract(r"ending (\w+ \d{2}, \d{4})", expand=False),
            format="%B %d, %Y",
            errors="coerce",
        )
    parsed_dates = pd.Series(parsed_dates)

    return parsed_dates


def _infer_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Infer data types from a DataFrame.

    Adjusts the following columns to numeric
    - deaths
    - population
    - year

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame object.

    Returns
    -------
    df : pd.DataFrame
        DataFrame object with inferred data types.

    """
    comma_cols = [col for col in ["deaths", "population"] if col in df.columns]
    for col in comma_cols:
        if not hasattr(df[col], "str"):
            continue
        df[col] = pd.to_numeric(df[col].str.replace(",", ""), errors="coerce")

    float_cols = [col for col in ["placeholder"] if col in df.columns]
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    int_cols = [col for col in ["year"] if col in df.columns]
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce", downcast="integer")

    return df
