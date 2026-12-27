"""
Rate Table Builder.

Provides a generic `RateTable` for any 1-d rate table (e.g. termination,
lapse, or any other actuarial rate) and a mortality-specific subclass
`MortTable` that adds SOA table support and mortality improvement (MI).

A 1-d table has a 'vals' column with all other columns as features/keys.

RateTable supports rate types: csv, workbook
MortTable additionally supports: soa
"""

from __future__ import annotations

import ast
import copy
import itertools
import operator
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
import polars as pl
import pymort
import yaml

from morai.forecast import preprocessors
from morai.models import core
from morai.utils import custom_logger, helpers
from morai.utils.custom_logger import suppress_logs
from morai.utils.helpers import check_merge

logger = custom_logger.setup_logging(__name__)

if TYPE_CHECKING:
    from xml.etree.ElementTree import Element


class RateTable:
    """
    A generic rate table class that can be used to build a 1-d rate table.

    A 1-d table has a 'vals' column and all other columns are the features/keys
    (e.g. age, duration, sex). This base class supports loading rates from
    csv files and Excel workbooks. For mortality-specific functionality
    (SOA tables, mortality improvement) use `MortTable`.

    Subclasses can extend the supported rate types by extending the
    `_builders` class attribute with additional `{rate_type: method_name}`
    entries.
    """

    # allowed rate_types
    _builders: ClassVar = {
        "csv": "_build_from_csv",
        "workbook": "_build_from_workbook",
    }

    def __init__(
        self,
        rate: str | None = None,
        rate_filename: str | Path | None = None,
    ) -> None:
        """
        Initialize the RateTable.

        Parameters
        ----------
        rate : str, optional (default=None)
            The rate to use for the table, looked up in the rate mapping file.
        rate_filename : str, optional (default=None)
            The filename of the rate map. Default name is rate_map.yaml.

        """
        self.rate_table: pd.DataFrame | None = None
        self.mult_table: pd.DataFrame | None = None
        self.rate_dict: dict[str, Any] | None = None
        self.rate_name: str | None = None
        if rate_filename is None:
            rate_filename = "rate_map.yaml"

        # building rate based on the rate file
        if rate:
            self.rate_dict = get_rate_dict(rate, rate_filename)
            rate_type = next(iter(self.rate_dict["type"].keys()))
            logger.info(f"building table for rate: '{rate}' with format: '{rate_type}'")
            self.rate_name = f"qx_{self.rate_dict['rate']}"

            builder_name = self._builders.get(rate_type)
            if builder_name is None:
                supported = sorted(self._builders.keys())
                raise ValueError(
                    f"rate type '{rate_type}' is not supported by "
                    f"{type(self).__name__}. Supported types: {supported}."
                )
            builder = getattr(self, builder_name)
            builder()

            # allow subclasses to do post-build work (e.g. load mi_table)
            self._post_init()

    def _post_init(self) -> None:
        """Post initialization work."""
        return

    # ------------------------------------------------------------------ #
    # builders                                                            #
    # ------------------------------------------------------------------ #

    def _build_from_csv(self) -> None:
        """Build the rate_table from a csv as specified in rate_dict."""
        assert self.rate_dict is not None
        col_keys = self.rate_dict["keys"] + ["vals"]
        csv_location = get_filepath(self.rate_dict["type"]["csv"]["filename"])
        try:
            self.rate_table = pd.read_csv(csv_location, usecols=col_keys)
        except ValueError as ve:
            raise ValueError(f"Error reading csv: {csv_location}. ") from ve

    def _build_from_workbook(self) -> None:
        """Build the rate_table (and mult_table) from a workbook."""
        assert self.rate_dict is not None
        workbook_location = get_filepath(self.rate_dict["type"]["workbook"]["filename"])
        self.rate_table, self.mult_table = self.build_table_workbook(
            file_location=workbook_location,
            has_mults=self.rate_dict["type"]["workbook"]["mult_table"],
        )

    def build_table_workbook(
        self, file_location: str | Path, has_mults: bool = False
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """
        Build a 1-d rate table from a workbook.

        A 1-d table is where there is a 'vals' column and all the other columns are the
        features. If the workbook has a multiplier table, then the multiplier table will
        be returned as well.

        Parameters
        ----------
        file_location : str
            The location of the workbook.
        has_mults : bool, optional (default=False)
            Whether the workbook has a multiplier table.

        Returns
        -------
        rate_table : pd.DataFrame
            The rate table.
        mult_table : pd.DataFrame
            The multiplier table.

        """
        mult_table = None

        # read in the rate_table
        try:
            rate_table = pd.read_excel(file_location, sheet_name="rate_table")
        except ValueError as ve:
            raise ValueError(
                f"Error reading workbook: {file_location}. "
                f"The Excel file should have a sheet named 'rate_table'. "
            ) from ve

        # read in the mult_table
        if has_mults:
            try:
                mult_table = pd.read_excel(file_location, sheet_name="mult_table")
            except ValueError as ve:
                raise ValueError(
                    f"Error reading workbook: {file_location}. "
                    f"The Excel file should have a sheet named 'mult_table'. "
                ) from ve

        self.rate_table = rate_table
        self.mult_table = mult_table

        return rate_table, mult_table

    # ------------------------------------------------------------------ #
    # derived tables                                                      #
    # ------------------------------------------------------------------ #

    def calc_derived_table_from_mults(
        self,
        selected_dict: dict[str, list] | None = None,
        keep_mult: bool = False,
        rate_table: pd.DataFrame | None = None,
        mult_table: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """
        Calculate a derived rate table from the rate table and multiplier table.

        The derived table is calculated by multiplying the rate table by the
        multiplier table given the selected multiplier columns.

        Parameters
        ----------
        selected_dict : dict, optional (default=None)
            The selected multiplier columns.
            If None, then the first subcategory multiplier of each category
            will be used.
            e.g.
                {
                    "category": ["subcategory"],
                    "category2": ["subcategory2"],
                }
        keep_mult : bool, optional (default=False)
            Whether to keep the mult column in the derived table.
        rate_table : pd.DataFrame, optional (default=None)
            The rate table to use for calculating the derived table.
        mult_table : pd.DataFrame, optional (default=None)
            The multiplier table to use for calculating the derived table.

        Returns
        -------
        derived_table : pd.DataFrame
            The derived table.

        """
        if rate_table is None:
            rate_table = self.rate_table
        if mult_table is None:
            mult_table = self.mult_table
        if rate_table is None or mult_table is None:
            raise ValueError(
                "calc_derived_table_from_mults requires the rate table and "
                "multiplier table to be set."
            )

        # get subcategory multipliers if not provided
        if selected_dict is None:
            first_mults = mult_table.groupby("category").first().reset_index()
            selected_dict = (
                first_mults.set_index("category")["subcategory"]
                .apply(lambda x: [x])
                .to_dict()
            )

        # select the rows in mult_table that match the selected mults
        selected_mults = mult_table[
            mult_table.apply(
                lambda row: (
                    row["subcategory"] in selected_dict.get(row["category"], [])
                ),
                axis=1,
            )
        ]
        selected_mults_grade = []
        selected_mults_mult = []

        # calculate the multiplier and grade if exists
        derived_table = rate_table.copy()
        derived_table["_mult"] = 1
        for _, row in selected_mults.iterrows():
            if "grade" in row and not pd.isna(row["grade"]):
                derived_table["_mult"] *= _formula_grade(
                    df=derived_table,
                    multiple=row["multiple"],
                    formula=row["grade"],
                )
                selected_mults_grade.append(row["subcategory"])
            else:
                derived_table["_mult"] *= row["multiple"]
                selected_mults_mult.append(row["subcategory"])

        logger.info(
            f"derived table average multiplier: `{derived_table['_mult'].mean():.2f}`"
        )
        if selected_mults_mult:
            logger.info(
                f"used the following subcategories with mult: `{selected_mults_mult}`"
            )
        if selected_mults_grade:
            logger.info(
                f"used the following subcategories with grade: `{selected_mults_grade}`"
            )

        # apply the multiplier
        derived_table["vals"] = derived_table["vals"] * derived_table["_mult"]
        if not keep_mult:
            derived_table = derived_table.drop(columns=["_mult"])

        return derived_table

    # ------------------------------------------------------------------ #
    # internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _merge_tables(
        self,
        merge_table: pd.DataFrame,
        source_table: pd.DataFrame,
        merge_keys: list[str],
        column_rename: str,
        extra_dims_list: list[tuple[str, Any]] | None = None,
    ) -> pd.DataFrame:
        """
        Merge the source table into the merge table.

        Handles:
          - rename 'vals' column to a unique name during the merge
          - inject extra dimension values onto the source table
          - fill the merge_table 'vals' column from the merged source values

        Parameters
        ----------
        merge_table : pd.DataFrame
            The table to merge into.
        source_table : pd.DataFrame
            The table to merge from.
        merge_keys : list
            The keys to merge on.
        column_rename : str
            The column to rename.
        extra_dims_list : list, optional (default=None)
            A list of tuples of extra dimensions to merge.

        Returns
        -------
        merge_table : pd.DataFrame
            The merged table.

        """
        if extra_dims_list is None:
            extra_dims_list = []
        source_table = source_table.rename(columns={"vals": column_rename})
        for dim_name, dim_value in extra_dims_list:
            source_table[dim_name] = dim_value
        merge_table = merge_table.merge(source_table, on=merge_keys, how="left")
        merge_table["vals"] = (
            merge_table["vals"].astype(float).fillna(merge_table[column_rename])
        )
        merge_table = merge_table.drop(columns=column_rename)
        return merge_table


class MortTable(RateTable):
    """
    A mortality table class that builds a 1-d mortality table.

    Extends `RateTable` with mortality-specific functionality:
        - Building tables from SOA mortality table ids (mort.soa.org)
        - Mortality improvement (MI) loading and application
        - Select-and-ultimate handling
        - Default max_age = 121

    Inherits csv and workbook rate loading from `RateTable`.
    """

    # extend the base registry with the soa builder
    _builders: ClassVar[dict[str, str]] = {
        **RateTable._builders,
        "soa": "_build_from_soa",
    }

    def __init__(
        self,
        rate: str | None = None,
        rate_filename: str | Path | None = None,
    ) -> None:
        """
        Initialize the MortTable.

        Parameters
        ----------
        rate : str, optional (default=None)
            A rate to use for the table. The rate can be e.g. "vbt15".
        rate_filename : str, optional (default=None)
            The filename of the rate map. Default name is rate_map.yaml.

        """
        # mortality-specific state, set before super().__init__ so that
        # builders called during __init__ can read them
        self.mi_table: pd.DataFrame | None = None
        self.select_period: int | None = None
        self.max_age: int = 121
        super().__init__(rate=rate, rate_filename=rate_filename)

    def _post_init(self) -> None:
        """Load the mi_table after the rate table is built, if configured."""
        assert self.rate_dict is not None
        mi_filename = self.rate_dict.get("mi_table", {}).get("mi_filename")
        if mi_filename:
            self.mi_table = self.get_mi_table(mi_filename)

    # ------------------------------------------------------------------ #
    # soa builder                                                         #
    # ------------------------------------------------------------------ #

    def _build_from_soa(self) -> None:
        """Build the rate_table from a list of SOA table ids."""
        assert self.rate_dict is not None
        self.rate_table = self.build_table_soa(
            table_list=self.rate_dict["type"]["soa"]["table_list"],
            extra_dims=self.rate_dict["type"]["soa"]["extra_dims"],
            juv_list=self.rate_dict["type"]["soa"]["juv_list"],
            extend=self.rate_dict["type"]["soa"]["extend"],
        )

    def build_table_soa(
        self,
        table_list: list[int],
        extra_dims: dict[str, Any] | None = None,
        juv_list: list[int | None] | None = None,
        extend: bool = False,
        add_year: float | None = None,
    ) -> pd.DataFrame:
        """
        Build a 1-d mortality dataframe from a list of tables.

        The 1-d table will have issue age and duration go to 121.

        The table_list should be a list of mortality table id numbers from mort.soa.org.
        The list of tables should match the combinations of the extra dimensions
        and will be in the order of lexicographic combinations so that the
        leftmost elements vary the slowest.

        Example
        -------
        extra_dims = {"sex": ["F", "M"], "smoker_status": ["NS", "S"]}
        table_list = [3224, 3234, 3252, 3262]
        juv_list = [3273, 3273, 3274, 3274]
        mort_table = mt.build_table_soa(
            table_list=table_list, extra_dims=extra_dims, juv_list=juv_list, extend=True
        )

        Parameters
        ----------
        table_list : list
            A list of mortality table id numbers from mort.soa.org.
        extra_dims : dict, optional (default=None)
            A dictionary of extra dimensions to add to the table.
            e.g. extra_dims={"sex":["F","M"], "smoker_status":["NS","S"]}
        juv_list : list, optional (default=None)
            A list of juvenile select tables to merge into the table. The list should
            should have the same length as table_list and will only use issue ages 0-17.
        extend : bool, optional (default=False)
            Whether to extend the table to fill in missing values.
        add_year : float, optional (default=None)
            Whether to add a year to the table.

        Returns
        -------
        mort_table : DataFrame
            The 1-d mortality table.

        """
        max_age = self.max_age
        select_period = self.select_period

        extra_dims = extra_dims or {}
        extra_dims_keys = list(extra_dims.keys())
        combinations = list(itertools.product(*extra_dims.values()))
        juv_list = juv_list or [None] * len(table_list)

        if len(table_list) != len(combinations):
            raise ValueError(
                f"the tables length: {len(table_list)}, does not match the "
                f"combinations length: {len(combinations)}"
            )

        # mortality grid
        dims = {
            "issue_age": range(max_age + 1),
            "duration": range(1, max_age + 2),
        } | extra_dims
        mort_table = suppress_logs(_create_grid)(dims=dims, max_age=max_age)
        mort_table["vals"] = np.nan
        if "attained_age" not in mort_table.columns:
            mort_table["attained_age"] = (
                mort_table["issue_age"] + mort_table["duration"] - 1
            )
            mort_table = mort_table[mort_table["attained_age"] <= max_age]

        for table, combo, juv_table_id in zip(table_list, combinations, juv_list):
            extra_dims_list = list(zip(extra_dims.keys(), combo))
            # get soa table
            soa_xml = self.get_soa_xml(table_id=table)
            # determine if select and ultimate
            num_tables = len(soa_xml.Tables)

            # select and ultimate
            if num_tables == 2:
                # select table
                select_table, select_period, _ = self._process_soa_table(
                    soa_xml=soa_xml, table_index=0, is_select=True
                )
                mort_table = self._merge_tables(
                    merge_table=mort_table,
                    source_table=select_table,
                    merge_keys=["issue_age", "duration", *extra_dims_keys],
                    column_rename="vals_sel",
                    extra_dims_list=extra_dims_list,
                )

                if juv_table_id:
                    juv_xml = self.get_soa_xml(table_id=juv_table_id)
                    juv_table, juv_select_period, _ = self._process_soa_table(
                        soa_xml=juv_xml, table_index=0, is_select=True
                    )
                    juv_table = juv_table[juv_table["issue_age"] <= 17]
                    if len(juv_xml.Tables) == 1:
                        logger.warning(
                            f"Juvenile table: {juv_table_id} has only one table "
                            f"and is not select and ultimate. Skipping."
                        )
                    elif juv_select_period != select_period:
                        logger.warning(
                            f"Juvenile table: {juv_table_id} has a different select "
                            f"period than the main table: {table}. Skipping."
                        )
                    else:
                        mort_table = self._merge_tables(
                            merge_table=mort_table,
                            source_table=juv_table,
                            merge_keys=["issue_age", "duration", *extra_dims_keys],
                            column_rename="vals_juv",
                            extra_dims_list=extra_dims_list,
                        )

                # ult table
                ult_table, _select_period, _min_age = self._process_soa_table(
                    soa_xml=soa_xml, table_index=1, is_select=True
                )
                mort_table = self._merge_tables(
                    merge_table=mort_table,
                    source_table=ult_table,
                    merge_keys=["attained_age", *extra_dims_keys],
                    column_rename="vals_ult",
                    extra_dims_list=extra_dims_list,
                )
            # aggregate or ultimate
            elif num_tables == 1:
                # ult table
                ult_table, _, _ = self._process_soa_table(
                    soa_xml=soa_xml, table_index=0, is_select=False
                )
                mort_table = self._merge_tables(
                    merge_table=mort_table,
                    source_table=ult_table,
                    merge_keys=["attained_age", *extra_dims_keys],
                    column_rename="vals_ult",
                    extra_dims_list=extra_dims_list,
                )
            else:
                raise ValueError(
                    f"Can't handle the number of tables: {num_tables} "
                    f"for table: {table}"
                )

        if extend:
            fill_keys = ["issue_age", "attained_age"]
            missing = len(mort_table[mort_table["vals"].isnull()])
            for key in fill_keys:
                grouped = mort_table.groupby([key, *extra_dims_keys], group_keys=False)
                mort_table["vals"] = grouped["vals"].apply(
                    lambda x: x.astype(float).ffill().bfill()
                )

        if add_year:
            mort_table["year"] = add_year
            dims = dims | {"year": [add_year]}

        logger.info(f"Created table that has the following dims: {dims}")
        logger.info(f"Table has {len(mort_table)} cells.")
        logger.info(f"tables: {table_list}")
        if juv_table_id:
            logger.info(f"juveniles: {juv_list}")
        if extend:
            logger.info(f"extend: True, filled in {missing} missing values.")

        self.rate_table = mort_table
        self.table_list = table_list
        self.extra_dims = extra_dims
        self.juv_list = juv_list
        self.extend = extend
        self.select_period = select_period

        return mort_table

    def get_soa_xml(self, table_id: int) -> Any:
        """
        Get the soa xml object.

        This is a wrapper for pymort.MortXML.from_id.

        Parameters
        ----------
        table_id : int
            The table id.

        Returns
        -------
        soa_xml : pymort.MortXML
            an xml object from pymort.

        """
        soa_xml = pymort.MortXML.from_id(table_id)
        return soa_xml

    # ------------------------------------------------------------------ #
    # mortality improvement                                               #
    # ------------------------------------------------------------------ #

    def get_mi_table(self, filename: str) -> Any:
        """
        Get the MI table from a file.

        Parameters
        ----------
        filename : str
            The name of the file to read the MI table from.

        Returns
        -------
        mi_table : pd.DataFrame
            The MI table.

        """
        logger.info(f"loading mi_table from file: {filename}")
        file_location = get_filepath(filename)
        try:
            mi_table = pd.read_csv(file_location)
        except ValueError as ve:
            raise ValueError(f"Error reading file: {file_location}.") from ve

        # ensure the mi_table has an mi column
        if "mi" not in mi_table.columns:
            raise ValueError(
                f"The mi_table `{file_location}` does not have a `mi` column, "
                f"which is needed to calculate the MI rates."
            )

        self.mi_table = mi_table

        return mi_table

    def apply_mi_to_rate_table(
        self,
        mi_years: int = 0,
        keep_mi: bool = False,
        rate_table: pd.DataFrame = None,
        mi_table: pd.DataFrame = None,
        rate_name: str = "vals",
    ) -> pd.DataFrame:
        """
        Adjust rate_table using the MI table.

        The MI table will be merged using the columns in the mi_table that are
        also in the rate_table.

        The years parameter will apply multiplicative MI: (1 - MI)**years

        Parameters
        ----------
        mi_years : int, optional (default=0)
            The number of years to apply MI for to calculate the rate.
        keep_mi : bool, optional (default=False)
            Whether to keep the mi column in the rate table.
        rate_table : pd.DataFrame, optional (default=None)
            The rate table to use for calculating the MI rates.
        mi_table : pd.DataFrame, optional (default=None)
            The MI table to use for calculating the MI rates.
        rate_name : str, optional (default="vals")
            The name of the rate column in the rate table.

        Returns
        -------
        rate_table : pd.DataFrame
            The rate table with mi applied.

        """
        if rate_table is None:
            rate_table = self.rate_table
        if mi_table is None:
            mi_table = self.mi_table

        # calculate mi rates
        if mi_years != 0:
            if mi_table is None:
                logger.warning("there is no mi_table set currently.")
                return rate_table

            logger.info(f"calculating mi rates for {mi_years} years.")

            # merge data
            merge_cols = [
                col
                for col in mi_table.columns
                if col in rate_table.columns and col != "mi"
            ]
            rate_table = rate_table.merge(
                mi_table[[*merge_cols, "mi"]],
                on=merge_cols,
                how="left",
                suffixes=("", "_mi"),
            )

            # check na's
            mi_nans = rate_table["mi"].isnull().sum()
            if mi_nans > 0:
                logger.warning(
                    f"there are `{mi_nans}` missing rates in the mi column, "
                    f"defaulting to 0."
                )
                rate_table["mi"] = rate_table["mi"].fillna(0)

            # calculate new rates
            rate_table[rate_name] = (
                rate_table[rate_name] * (1 - rate_table["mi"]) ** mi_years
            )
            if not keep_mi:
                rate_table = rate_table.drop(columns=["mi"])

        return rate_table

    # ------------------------------------------------------------------ #
    # internal soa helpers                                                #
    # ------------------------------------------------------------------ #

    def _process_soa_table(
        self, soa_xml: Element, table_index: int, is_select: bool
    ) -> tuple[Any, Any, Any | None]:
        """
        Gather the metadata from the soa table.

        Parameters
        ----------
        soa_xml : xml object
            xml objects that comes from mort.soa.org.
        table_index : int
            The table index.
        is_select : bool
            Whether the table is a select and ultimate table.

        Returns
        -------
        soa_table : pymort.MortXML
            an xml object from pymort.
        select_period : int | None
            The select period.
        min_age : int | None
            The minimum age.

        """
        soa_table = soa_xml.Tables[table_index].Values.reset_index()  # type: ignore[attr-defined]
        soa_table.columns = soa_table.columns.str.lower()

        if table_index == 0 and is_select:
            soa_table = soa_table.rename(columns={"age": "issue_age"})
            select_period = (
                soa_xml.Tables[table_index].MetaData.AxisDefs[1].MaxScaleValue  # type: ignore[attr-defined]
            )
            min_age = None
        elif table_index == 1 and is_select:
            soa_table = soa_table.rename(columns={"age": "attained_age"})
            select_period = None
            min_age = soa_xml.Tables[1].MetaData.AxisDefs[0].MinScaleValue  # type: ignore[attr-defined]
        else:
            soa_table = soa_table.rename(columns={"age": "attained_age"})
            select_period = None
            min_age = None

        return soa_table, select_period, min_age


def generate_table(
    model: Any,
    mapping: dict[str, Any],
    preprocess_feature_dict: dict[str, Any],
    preprocess_params: dict[str, Any],
    grid: pd.DataFrame | None = None,
    mult_features: list[str] | None = None,
    mult_method: str = "glm",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate a 1-d rate table based on model predictions.

    A 1-d table is where there is a 'vals' column and all the other columns are the
    features.

    Parameters
    ----------
    model : model
        The model to use for generating the table
    mapping : dict
        The mapping dictionary. This is used for a number of processes
          - creating the grid if it is not provided
          - identifying the mult_features and then predicting based on type
          - remapping the encoded values back to the original values
    preprocess_feature_dict : dict
        The preprocess feature dictionary that was used for the model that will
        encode the features
    preprocess_params : dict
        The parameters that were used for preprocessing that will also be used to
        encode the features
    grid : pd.DataFrame, optional
        The grid to use for the table.
    mult_features : list, optional
        The features to use for the multiplier table. This is based on the method
        of `mult_method`.
    mult_method : str, optional
        The method to use for the multiplier table. With a GLM the multiplier is
        an odds ratio so it is not a constant scalar. The multiplier wears off the
        closer the prediction is to 1.

        The options are:
          - "glm": uses the initial log ratio of the glm model. This is the default.
            When predictions are low there is not much difference between the multiplier
            however when the predictions are high there will be large differences in
            glm multiplier.
          - "mean": the mean prediction for the feature



    Returns
    -------
    tuple
        rate_table : pd.DataFrame
            The 1-d rate_table
        mult_table : pd.DataFrame
            The multiplier table

    """
    # initialize the variables
    logger.info(f"generating table for model {type(model).__name__}")
    core.ModelWrapper(model).check_predict()
    rate_mapping = mapping
    rate_feature_dict = {
        k: v
        for k, v in preprocess_feature_dict.items()
        if k not in ["target", "weight"]
    }
    mult_table = None

    # remove the 'add_constant' parameter, due to already in mapping
    preprocess_params["add_constant"] = False

    # create separate mult_mapping and rate_mapping
    if mult_features:
        logger.warning(
            "THIS IS EXPERIMENTAL: "
            "the multipliers most likely not match the predictions exactly from "
            "the model and is used to simplify the output."
        )
        mult_mapping = {k: v for k, v in rate_mapping.items() if k in mult_features}
        rate_mapping = _remove_mult_from_rate_mapping(
            mapping=rate_mapping, mult_features=mult_features
        )

    # create the grid from the mapping
    if grid is None:
        grid = suppress_logs(_create_grid)(mapping=rate_mapping)
        grid = suppress_logs(_remove_duplicates)(df=grid)

    # preprocess the data
    preprocess_dict = suppress_logs(preprocessors.preprocess_data)(
        model_data=grid,
        feature_dict=rate_feature_dict,
        **preprocess_params,
    )
    rate_table = preprocess_dict["md_encoded"]

    # add the mult_features to the predictions
    if mult_features:
        rate_table = _add_null_mult_features(
            df=rate_table, mapping=mapping, mult_features=mult_features
        )

    # prediction needs to be in same order as model
    model_features = core.ModelWrapper(model).get_features()
    rate_table = rate_table.loc[:, model_features]

    # make predictions
    try:
        rate_table["vals"] = model.predict(rate_table)
    except Exception as e:
        raise ValueError("Error during preprocessing or prediction") from e

    # create the multiplier table
    if mult_features:
        mult_list = []
        if mult_method == "mean":
            logger.info("creating multiplier table based on the 'mean'")
            base = rate_table["vals"].mean()

            for feature, feature_map in mult_mapping.items():
                mult_table = rate_table.copy()
                mult_table = mult_table.drop(columns=["vals"])
                feature_vals = list(feature_map["values"].keys())
                feature_encoded = list(feature_map["values"].values())
                feature_type = feature_map["type"]

                if feature_type == "ohe":
                    for i, value in enumerate(feature_encoded):
                        if i == 0:
                            vals = model.predict(mult_table)
                        else:
                            mult_table[value] = 1
                            vals = model.predict(mult_table)
                            mult_table[value] = 0

                        multiple = vals.mean() / base
                        mult_list.append(
                            {
                                "category": feature,
                                "subcategory": feature_vals[i],
                                "multiple": multiple,
                            }
                        )

                # add all feature values to the table
                else:
                    extended_tables = [
                        mult_table.assign(**{feature: value})
                        for value in feature_encoded
                    ]
                    extended_table = pd.concat(extended_tables, ignore_index=True)
                    extended_table["vals"] = model.predict(extended_table)

                    grouped = extended_table.groupby(feature)["vals"].mean()
                    for i, value in enumerate(feature_encoded):
                        multiple = grouped.loc[value] / base
                        mult_list.append(
                            {
                                "category": feature,
                                "subcategory": feature_vals[i],
                                "multiple": multiple,
                            }
                        )
        elif mult_method == "glm":
            logger.info("creating multiplier table based on the 'glm'")
            for feature, feature_map in mult_mapping.items():
                if not hasattr(model, "params"):
                    raise ValueError(
                        f"model: {model}, does not have 'params' attribute"
                    )
                odds = np.exp(model.params)
                feature_vals = list(feature_map["values"].keys())
                if feature_map["type"] == "ohe":
                    for feature_val in feature_vals:
                        feature_lookup = f"{feature}_{feature_val}"
                        multiple = odds.get(feature_lookup, 1)
                        mult_list.append(
                            {
                                "category": feature,
                                "subcategory": feature_val,
                                "multiple": multiple,
                            }
                        )
                else:
                    for i, feature_val in enumerate(feature_vals):
                        multiple = np.exp(model.params.get(feature, 0) * i)
                        mult_list.append(
                            {
                                "category": feature,
                                "subcategory": feature_val,
                                "multiple": multiple,
                            }
                        )
        else:
            raise ValueError(f"mult_method: {mult_method} not recognized")

        mult_table = pd.DataFrame(mult_list)
        mult_table = mult_table.sort_values(by=["category", "subcategory"])
        logger.info(f"mult_table rows: {mult_table.shape[0]}")

    rate_table = preprocessors.remap_values(df=rate_table, mapping=mapping)
    col_reorder = [col for col in rate_table.columns if col != "vals"] + ["vals"]
    rate_table = rate_table[col_reorder]
    if mult_features is not None:
        rate_table = rate_table.drop(columns=mult_features)
    logger.info(f"rate_table shape: {rate_table.shape}")

    return rate_table, mult_table


def map_rates(
    df: pd.DataFrame,
    rate: str,
    rate_to_df_map: dict[str, str] | None = None,
    rate_filename: str | None = None,
    table_class: type[RateTable] = MortTable,
) -> pd.DataFrame:
    """
    Map rates to the DataFrame.

    The rate will be mapped as "qx_{rate_name}".

    This function also handles:
        - Multiples
        - MI rates (only when `table_class` is `MortTable` or a subclass that
          exposes `mi_table`)

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to map the rates to.
    rate : str
        The rate to map to be looked up in the rate mapping file.
    rate_to_df_map : dict, optional
        The key dictionary. If no key dictionary is provided, the mapping will
        be based on the key list in the rate file mapping.
          - The keys are the rate map keys
          - The values are the dataframe keys
          - e.g. {"attained_age": "age", "year": "study_year"}
    rate_filename : str, optional
        The location of the rate map file. If none this is assumed to
        be in the dataset/tables folder.
    table_class : type[RateTable], optional (default=MortTable)
        The table class to use to load the rate. Use `MortTable` for mortality
        rates (default, supports soa + mi_table) or `RateTable` for generic
        rates (termination, lapse, etc - supports csv/workbook only).

    Returns
    -------
    df : pd.DataFrame
        The DataFrame with the mapped rates.

    """
    # get the table
    mt = suppress_logs(table_class)(rate=rate, rate_filename=rate_filename)
    rate_name = mt.rate_name
    rate_dict = mt.rate_dict
    rate_type = next(iter(rate_dict["type"].keys()))
    rate_table = mt.rate_table
    mult_table = mt.mult_table
    mi_table = getattr(mt, "mi_table", None)
    logger.info(f"mapping rate: '{rate_name}' with format: '{rate_type}'")

    # create table_to_df_map if not provided
    # based on the rate_dict "keys"
    if rate_to_df_map is None:
        logger.debug(
            "create 'rate_to_df_map' which assumes the keys in rate "
            "are the same in the df."
        )
        rate_cols = rate_dict["keys"]
        rate_to_df_map = {col: col for col in rate_cols}
    table_to_df_map = rate_to_df_map.copy()

    # renaming the df columns temporarily to merge rates
    missing_cols = [col for col in table_to_df_map.values() if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"The following columns are missing from the DataFrame used in "
            f"'rate_to_df_map': {missing_cols}"
        )
    df_to_table_map = {v: k for k, v in table_to_df_map.items()}
    df = df.rename(columns=df_to_table_map)

    # get mi_table parameters
    if mi_table is not None:
        mi_year_col = rate_dict["mi_table"].get("mi_year_col", None)
        mi_start_year = rate_dict["mi_table"].get("mi_start_year", None)
        mi_years = 1
        if mi_year_col and mi_year_col not in df.columns:
            raise ValueError(f"mi_year_col: '{mi_year_col}' not found in df.")

    # getting the keys
    table_keys = list(table_to_df_map.keys())
    rate_keys = [key for key in table_keys if key in rate_table.columns]
    mult_keys = []
    mi_keys = []

    if mult_table is not None:
        mult_keys = [
            key for key in table_keys if key in list(mult_table["category"].unique())
        ]

    if mi_table is not None:
        mi_keys = [key for key in table_keys if key in mi_table.columns]

    # update the rate_table
    # adjust dtypes to match df
    # rename the rate_table column 'vals' to 'rate_name'
    for rate_col in rate_keys:
        rate_table[rate_col] = rate_table[rate_col].astype(df[rate_col].dtype)
    rate_table = rate_table[[*rate_keys, "vals"]]
    rate_table = rate_table.rename(columns={"vals": rate_name})
    if rate_name in df.columns:
        logger.warning(
            f"rate: '{rate_name}' already exists in the DataFrame. "
            f"Overwriting the rate."
        )
        df = df.drop(columns=[rate_name])

    # update the mult_table
    # this performs a lookup for each category in the mult_table
    # to map the multiples to the df
    if mult_table is not None:
        for mult_col in mult_keys:
            columns = ["subcategory", "multiple"]
            grade_col = f"_grade_{mult_col}"
            mult_colname = f"_mult_{mult_col}"
            if "grade" in mult_table.columns and mult_table["grade"].notna().any():
                columns.append("grade")

            mult_map = mult_table[mult_table["category"] == mult_col][columns].rename(
                columns={
                    "subcategory": mult_col,
                    "multiple": mult_colname,
                    **({"grade": grade_col} if "grade" in columns else {}),
                }
            )
            df = check_merge(pd.merge)(
                left=df,
                right=mult_map,
                how="left",
                on=mult_col,
            )

            # grade multiple if grade column exists
            if grade_col in df.columns:
                graded_mult = pd.Series(index=df.index, dtype=float)
                for unique_formula in df[grade_col].dropna().unique():
                    mask = df[grade_col] == unique_formula
                    graded_mult[mask] = _formula_grade(
                        df=df.loc[mask],
                        multiple=mult_colname,
                        formula=unique_formula,
                    )
                df[mult_colname] = graded_mult
                df = df.drop(columns=[grade_col])

            # check for missing values in table
            missing_mult_values = set(df[mult_col].unique()) - set(
                mult_map[mult_col].unique()
            )
            if missing_mult_values:
                logger.warning(
                    f"Missing values in the mult_table for '{mult_col}' but in df: "
                    f"{missing_mult_values}"
                )
        mult_cols = [col for col in df.columns if "_mult_" in col]

    # merge in the rate_table rates
    df = check_merge(pd.merge)(
        left=df,
        right=rate_table,
        on=rate_keys,
        how="left",
    )

    # apply the multiples if exists
    if mult_table is not None:
        for mult_col in mult_cols:
            df[rate_name] = df[rate_name] * df[mult_col]
        df = df.drop(columns=mult_cols)
    logger.info(
        f"the mapped rates are based on the following keys: {rate_keys + mult_keys}"
    )

    # apply mi to df
    if mi_table is not None:
        # merge mi
        mi_table = mi_table.rename(columns={"mi": "_mi"})
        mi_table = mi_table[[*mi_keys, "_mi"]]
        logger.info(f"the mapped mi are based on the following keys: {mi_keys}")
        df = check_merge(pd.merge)(
            left=df,
            right=mi_table,
            on=mi_keys,
            how="left",
        )

        # check for missing values in mi_table
        if df["_mi"].isnull().any():
            logger.warning(
                "There are missing values in the MI table. "
                "Filling with 1. Example: "
                f"{df[df['_mi'].isnull()].head(1).to_dict(orient='records')[0]}"
            )
            df["_mi"] = df["_mi"].fillna(1)

        # multiply mi
        if mi_year_col and mi_start_year:
            logger.info(
                f"applying MI to df with year_col: `{mi_year_col}` "
                f"and year_start: `{mi_start_year}`"
            )
            try:
                df["_mi"] = (1 - df["_mi"]) ** (df[mi_year_col] - mi_start_year)
            except Exception as e:
                logger.error(f"Error applying MI to df: {e}")
        else:
            logger.info(f"applying `{mi_years}` years of MI")
            df["_mi"] = (1 - df["_mi"]) ** mi_years

        # update rate
        df[rate_name] = df[rate_name] * df["_mi"]
        df = df.drop(columns=["_mi"])

    # check if there are any missing rates
    missing_rates = df[df[rate_name].isnull()]
    if not missing_rates.empty:
        logger.warning(
            f" there are '{len(missing_rates)}' missing values for '{rate_name}'."
        )

    # rename the df back to original
    df = df.rename(columns=table_to_df_map)

    return df


def compare_tables(
    table_1: pd.DataFrame, table_2: pd.DataFrame, value_col: str = "vals"
) -> pd.DataFrame:
    """
    Compare two tables.

    Table 1 is used as the source of the keys to compare on.

    Parameters
    ----------
    table_1 : pd.DataFrame
        The first table.
    table_2 : pd.DataFrame
        The second table.
    value_col : str, optional
        The column to compare.

    Returns
    -------
    compare_df : pd.DataFrame
        DataFrame of the comparison with the ratio of the table_1/table_2 values.

    """
    if not isinstance(table_1, pd.DataFrame) or not isinstance(table_2, pd.DataFrame):
        raise ValueError("Both tables must be pandas DataFrames.")
    if value_col not in table_1.columns or value_col not in table_2.columns:
        raise ValueError(f"Value column: {value_col} not in both tables.")

    # get the common keys to compare on
    common_keys = list(set(table_1.columns) & set(table_2.columns) - {value_col})
    if not common_keys:
        raise ValueError("No common keys between the two tables.")
    logger.info(f"Comparing tables on keys: {common_keys}")

    # get the unique keys dict for each table
    unique_keys = {}
    for i, table in enumerate([table_1, table_2]):
        table_name = f"table_{i + 1}"
        unique_cols = set(table.columns) - set(common_keys) - {value_col}
        if unique_cols:
            unique_keys[table_name] = {
                key: len(table[key].unique()) for key in unique_cols
            }
            if table_name == "table_1":
                logger.info(f"{table_name} has extra keys: {unique_cols}.")
            # aggregate table_2 if it has extra keys
            elif table_name == "table_2":
                table_2 = table_2.groupby(common_keys, as_index=False).agg(
                    {value_col: "mean"}
                )
                logger.info(
                    f"{table_name} has extra keys: {unique_cols}. "
                    f"Calculated mean for '{value_col}' column."
                )

    # compare
    compare_df = table_1.merge(
        table_2,
        on=common_keys,
        suffixes=("_1", "_2"),
    )
    compare_df = compare_df.rename(columns={"vals_1": "table_1", "vals_2": "table_2"})
    compare_df["ratio"] = compare_df["table_1"] / compare_df["table_2"]

    return compare_df


def check_aa_ia_dur_cols(df: pd.DataFrame, max_age: int = 121) -> pd.DataFrame:
    """
    Check attained age, issue age, and duration columns.

    Removes invalid rows for attained age, duration, and issue age. Will also
    cap the attained age at the max_age.

    attained_age = issue_age + duration - 1

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame.
    max_age : int, optional (default=121)
        The maximum age.

    Returns
    -------
    df : pd.DataFrame
        The DataFrame with the columns checked.

    """
    initial_rows = len(df)
    invalid_mask = None
    cap_mask = None

    # check for invalid attained age / duration / issue age combos
    if all(col in df.columns for col in ["attained_age", "issue_age", "duration"]):
        invalid_mask = df["attained_age"] <= df["duration"] - 1
        invalid_mask = invalid_mask | (df["attained_age"] < df["issue_age"])
    elif all(col in df.columns for col in ["attained_age", "duration"]):
        invalid_mask = df["attained_age"] <= df["duration"] - 1
    elif all(col in df.columns for col in ["attained_age", "issue_age"]):
        invalid_mask = df["attained_age"] < df["issue_age"]

    if invalid_mask is not None:
        removed_invalid = df[invalid_mask]
        if len(removed_invalid) > 0:
            example_invalid = removed_invalid.head(1).to_dict(orient="records")[0]
            logger.info(
                f"Removed '{len(removed_invalid)}' rows where attained_age, issue_age, "
                f"or duration was invalid. \n"
                f"Example: {example_invalid}"
            )
            df = df[~invalid_mask]

    # cap the max attained age
    if "attained_age" in df.columns:
        cap_mask = df["attained_age"] > max_age
    elif all(col in df.columns for col in ["issue_age", "duration"]):
        cap_mask = (df["issue_age"] + df["duration"] - 1) > max_age

    if cap_mask is not None:
        removed_cap = df[cap_mask]
        if len(removed_cap) > 0:
            example_cap = removed_cap.head(1).to_dict(orient="records")[0]
            logger.info(
                f"Removed '{len(removed_cap)}' rows where attained_age, issue_age, "
                f"or duration was invalid. \n"
                f"Example: {example_cap}"
            )
            df = df[~cap_mask]

    removed_rows = initial_rows - len(df)
    if removed_rows:
        df = df.reset_index(drop=True)

    return df


def add_aa_ia_dur_cols(df: pd.DataFrame, max_age: int = 121) -> pd.DataFrame:
    """
    Add attained age, issue age, and duration columns.

    Adds the columns if they are not present. Will also cap the attained age at
    the max_age.

    attained_age = issue_age + duration - 1

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame.
    max_age : int, optional (default=121)
        The maximum age.

    Returns
    -------
    df : pd.DataFrame
        The DataFrame with the columns added.

    """
    initial_rows = len(df)

    # check duplicates
    duplicate_mask = df.duplicated()
    if duplicate_mask.any():
        logger.warning(
            f"there are '{len(df[duplicate_mask])}' duplicate rows in the "
            f"DataFrame and should be removed."
        )

    # check for invalid attained age / duration / issue age combos
    if all(col in df.columns for col in ["attained_age", "issue_age", "duration"]):
        pass
    elif all(col in df.columns for col in ["attained_age", "duration"]):
        df["issue_age"] = df["attained_age"] - df["duration"] + 1
    elif all(col in df.columns for col in ["attained_age", "issue_age"]):
        df["duration"] = df["attained_age"] - df["issue_age"] + 1
    elif all(col in df.columns for col in ["issue_age", "duration"]):
        df["attained_age"] = df["issue_age"] + df["duration"] - 1
    elif all(col in df.columns for col in ["issue_age"]):
        attained_ages = pd.DataFrame({"attained_age": range(1, max_age + 1)})
        df = df.merge(attained_ages, how="cross")
        df["duration"] = df["attained_age"] - df["issue_age"] + 1
    elif all(col in df.columns for col in ["attained_age"]):
        issue_ages = pd.DataFrame({"issue_age": range(1, max_age + 1)})
        df = df.merge(issue_ages, how="cross")
        df["duration"] = df["attained_age"] - df["issue_age"] + 1
    elif all(col in df.columns for col in ["duration"]):
        issue_ages = pd.DataFrame({"issue_age": range(1, max_age + 1)})
        df = df.merge(issue_ages, how="cross")
        df["attained_age"] = df["issue_age"] + df["duration"] - 1
    else:
        raise ValueError(
            "attained_age, issue_age, or duration columns must be provided."
        )

    df = check_aa_ia_dur_cols(df)

    added_rows = len(df) - initial_rows
    if added_rows > 0:
        logger.info(
            f"Added '{added_rows}' rows for attained_age, issue_age, or duration."
        )

    return df


def add_ultimate(
    select_table: pd.DataFrame, ultimate_table: pd.DataFrame | None = None
) -> pd.DataFrame:
    """
    Extend the select table with the ultimate table.

    Parameters
    ----------
    select_table : pd.DataFrame
        The select table.
    ultimate_table : optional, pd.DataFrame
        The ultimate table.
        If None, the ultimate table is created by using the max rate from the
        select table for each attained age.

    Returns
    -------
    extended_table : pd.DataFrame
        The extended table with the ultimate rates added.

    """
    # validate select_table
    missing_select_cols = [
        col
        for col in ["issue_age", "duration", "vals"]
        if col not in select_table.columns
    ]
    if missing_select_cols:
        raise ValueError(f"select_table must have '{missing_select_cols}' column(s).")

    # get the select groupby columns
    select_group_cols = [
        col
        for col in select_table.columns
        if col not in ["vals", "issue_age", "duration", "attained_age"]
    ]
    select_rows = len(select_table)

    # create ultimate table if not provided
    if ultimate_table is None:
        logger.debug("creating ultimate table from max rates of the select table.")
        select_table = add_aa_ia_dur_cols(select_table)
        ultimate_table = select_table.groupby(
            [*select_group_cols, "attained_age"], as_index=False
        ).agg({"vals": "max"})

    # validate ultimate_table
    missing_ultimate_cols = [
        col for col in ["attained_age", "vals"] if col not in ultimate_table.columns
    ]
    if missing_ultimate_cols:
        raise ValueError(
            f"ultimate_table must have '{missing_ultimate_cols}' column(s)."
        )

    # get the max attained age
    max_attained_age = ultimate_table["attained_age"].max()

    # get all combinations needed
    extension_rows = []
    unique_groups = select_table[[*select_group_cols, "issue_age"]].drop_duplicates()

    for _, row in unique_groups.iterrows():
        issue_age = row["issue_age"]
        max_duration = max_attained_age - issue_age + 1
        durations = np.arange(1, max_duration + 1)
        attained_ages = issue_age + durations - 1

        # issue_age dataframe with all durations and attained_ages
        temp_df = pd.DataFrame({"duration": durations, "attained_age": attained_ages})
        for col in [*select_group_cols, "issue_age"]:
            temp_df[col] = row[col]

        extension_rows.append(temp_df)

    full_table = pd.concat(extension_rows, ignore_index=True)

    # merge the select and ultimate tables
    extended_table = full_table.merge(
        select_table,
        on=[*select_group_cols, "issue_age", "duration"],
        how="left",
    )

    # fill in missing vals from ultimate table
    ultimate_merge_cols = [col for col in ultimate_table.columns if col not in ["vals"]]
    extended_table = extended_table.merge(
        ultimate_table,
        on=ultimate_merge_cols,
        how="left",
        suffixes=("", "_ultimate"),
    )
    extended_table["vals"] = extended_table["vals"].fillna(
        extended_table["vals_ultimate"]
    )
    extended_table = extended_table.drop(columns=["vals_ultimate"])
    extended_table_rows = len(extended_table)
    logger.info(
        f"added '{extended_table_rows - select_rows}' rows to extend the table with "
        f"a max attained age of '{max_attained_age}'."
    )

    return extended_table


def output_table(
    rate_table: pd.DataFrame,
    filename: str = "table.csv",
    mult_table: pd.DataFrame | None = None,
) -> None:
    """
    Output the table to a csv file.

    Parameters
    ----------
    rate_table : pd.DataFrame
        The DataFrame.
    filename : str, optional (default="table.csv")
        The name of the file.
    mult_table : pd.DataFrame, optional (default=None)
        The multiplier table.

    """
    path = helpers.FILES_PATH / "rates" / filename

    # check if path exists
    if not path.parent.exists():
        logger.error(f"directory does not exist: {path.parent}")
    else:
        if mult_table is None:
            # check if .csv if not change it to .csv
            if path.suffix != ".csv":
                logger.warning(
                    f"changing file extension to .csv as it was {path.suffix}"
                )
                path = path.with_suffix(".csv")
            rate_table.to_csv(path, index=False)
        else:
            if path.suffix != ".xlsx":
                logger.warning(
                    f"changing file extension to .xlsx as it was {path.suffix}"
                )
                path = path.with_suffix(".xlsx")
            with pd.ExcelWriter(path) as writer:
                rate_table.to_excel(writer, sheet_name="rate_table", index=False)
                if mult_table is not None:
                    mult_table.to_excel(writer, sheet_name="mult_table", index=False)
        logger.info(f"saving table to {path}")


def get_su_table(df: pd.DataFrame, select_period: int) -> pd.DataFrame:
    """
    Calculate the select and ultimate ratio.

    The select and ultimate ratio is calculated by dividing the ultimate values
    by the select values. The ultimate values are the minimum issue age values.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame.
    select_period : int
        The select period.

    Returns
    -------
    df : pd.DataFrame
        The DataFrame with the ratio column.

    """
    # getting the ultimate period and table
    if isinstance(select_period, str):
        logger.debug(
            f"select period is: '{select_period}'. Defaulting to 'max duration'"
        )
        # max duration
        select_period = df["duration"].max()

    # the minimum issue age will be used for the ultimate values
    logger.debug(
        f"calculating select ultimate ratio for select period: '{select_period}'"
    )
    ult = df[df["issue_age"] == df["issue_age"].min()].rename(
        columns={"vals": "vals_ult"}
    )
    drop_cols = [
        col
        for col in ult.columns
        if any(keyword in col for keyword in ["duration", "issue_age"])
    ]
    if drop_cols:
        ult = ult.drop(columns=drop_cols)

    # merge the ultimate values and calculate the ratio
    merge_cols = [col for col in ult.columns if col != "vals_ult"]
    df = df.merge(ult, on=merge_cols, how="left")
    df["su_ratio"] = df["vals_ult"] / df["vals"]
    df = df[df["duration"] <= (select_period + 1)]

    return df


def get_rates(rate_filename: str | None = None) -> list[str]:
    """
    Get the possible rates in rate mapping file.

    Parameters
    ----------
    rate_filename : str, optional
        The filename of the rate map file. If none this is assumed to
        be in the dataset/tables folder.

    Returns
    -------
    rates : list
        The rates in the rate mapping file.

    """
    # load rate map file
    if rate_filename is None:
        rate_filename = "rate_map.yaml"
    rate_map_location = get_filepath(rate_filename)
    with open(rate_map_location, "r") as file:
        rate_map = yaml.safe_load(file)

    rates = list(rate_map.keys())

    return rates


def get_rate_dict(rate: str, rate_filename: str | Path | None = None) -> dict[str, Any]:
    """
    Process the rate file.

    Parameters
    ----------
    rate : str
        The rate to be looked up in the rate mapping file.
    rate_filename : str, optional
        The filename of the rate map file. If none this is assumed to
        be in the dataset/tables folder.

    Returns
    -------
    rate_dict : dict
        The rate dictionary

    """
    # load rate map file
    if rate_filename is None:
        rate_filename = "rate_map.yaml"
    rate_map_location = get_filepath(rate_filename)
    with open(rate_map_location, "r") as file:
        rate_map = yaml.safe_load(file)

    # check if rate is in the rate mapping
    if rate not in rate_map:
        rates = list(rate_map.keys())
        raise ValueError(f"Rate: {rate} not in rate_mapping. Try one of: {rates}.")

    # get the rate dictionary
    logger.info(f"loading '{rate}' from mapping file: {rate_map_location}")
    rate_dict = rate_map[rate]

    return rate_dict


def get_filepath(filename: str | Path) -> Path:
    """
    Get the file path based on a number of paths.

    Parameters
    ----------
    filename : str | Path
        The file location.

    Returns
    -------
    filepath : Path
        The file.

    """
    filepaths = [
        helpers.FILES_PATH / "rates" / filename,
        helpers.ROOT_PATH / "tests" / "files" / "experience" / "tables" / filename,
        Path(filename),
    ]
    for filepath in filepaths:
        if filepath.exists():
            break
    if not filepath.exists():
        raise ValueError(f"File: {filename} not found in any of the paths.")
    return filepath


def _add_null_mult_features(
    df: pd.DataFrame, mapping: dict[str, dict[str, Any]], mult_features: list[str]
) -> pd.DataFrame:
    logger.debug("adding initial value for multiplier features")
    for feature in mult_features:
        type_ = mapping[feature]["type"]
        if type_ == "ohe":
            ohe_dict = dict(list(mapping[feature]["values"].items())[1:])
            for col in ohe_dict.values():
                df[col] = 0
        else:
            df[feature] = next(iter(mapping[feature]["values"].values()))

    return df


def _remove_mult_from_rate_mapping(
    mapping: dict[str, dict[str, Any]], mult_features: list[str]
) -> dict[str, dict[str, Any]]:
    logger.debug("removing multiplier features from rate mapping")
    mapping = copy.deepcopy(mapping)
    for key, sub_dict in mapping.items():
        if key in mult_features and "values" in sub_dict:
            first_key = next(iter(sub_dict["values"]))
            sub_dict["values"] = {first_key: sub_dict["values"][first_key]}
    return mapping


def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicates from the DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame.

    Returns
    -------
    df : pd.DataFrame
        The DataFrame without duplicates.

    """
    initial_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed_rows = initial_rows - len(df)
    logger.info(f"Removed '{removed_rows}' duplicates.")

    return df


def _create_grid(
    dims: dict[str, list[Any] | np.ndarray] | None = None,
    mapping: dict[str, dict[str, Any]] | None = None,
    max_age: int = 121,
    max_grid_size: int = 5_000_000,
    mult_features: list[str] | None = None,
) -> pd.DataFrame:
    """
    Create an empty grid from the dimensions.

    Parameters
    ----------
    dims : dict
        The dimensions where it is structured as {dim_name: dim_values}.
    mapping : dict
        The mapping where it is structured as {dim_name: {"values": dim_values}}.
    max_age : int, optional (default=121)
        The maximum age.
    max_grid_size : int, optional (default=5,000,000)
        The maximum grid size.
    mult_features : list, optional
        The features to use for the multiplier table.

    Returns
    -------
    mort_grid : pd.DataFrame
        The grid.

    """
    if dims and mapping:
        raise ValueError("Either dims or mapping must be provided.")
    if mapping:
        if mult_features:
            mapping = _remove_mult_from_rate_mapping(mapping, mult_features)
        dims = {col: list(val["values"].keys()) for col, val in mapping.items()}
    if not dims:
        raise ValueError("Dims should be provided if mapping is not provided.")
    dimensions = list(dims.values())

    # check the grid size before creating it
    grid_size = 1
    for dimension in dimensions:
        grid_size *= len(dimension)
    logger.info(f"Grid size: {grid_size} combinations.")
    if grid_size > max_grid_size:
        raise ValueError(
            f"Grid size too large: {grid_size} combinations. "
            f"Maximum allowed is {max_grid_size}."
        )

    grid = list(itertools.product(*dimensions))
    column_names = list(dims.keys())
    logger.info(f"Creating grid with dimensions: {column_names}")

    # create mort grid (polars is much quicker)
    mort_grid = pl.DataFrame(grid, schema=column_names, orient="row")
    mort_grid = mort_grid.sort(by=mort_grid.columns)

    # convert objects to categorical
    mort_grid = mort_grid.with_columns(
        [
            pl.col(name).cast(pl.Categorical)
            for name in mort_grid.columns
            if mort_grid[name].dtype == pl.Utf8
        ]
    )
    mort_grid = mort_grid.to_pandas()
    mort_grid = check_aa_ia_dur_cols(mort_grid, max_age=max_age)

    return mort_grid


_MAX_FORMULA_AST_NODES = 250

_GRADE_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
}

_GRADE_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}

_GRADE_CMP_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_SAFE_GRADE_NP_FUNCS: dict[str, Any] = {
    "abs": np.abs,
    "ceil": np.ceil,
    "clip": np.clip,
    "exp": np.exp,
    "floor": np.floor,
    "log": np.log,
    "log10": np.log10,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "power": np.power,
    "round": np.round,
    "select": np.select,
    "sqrt": np.sqrt,
    "where": np.where,
}

_SAFE_GRADE_SERIES_METHODS: set[str] = {
    "abs",
    "add",
    "clip",
    "div",
    "fillna",
    "mask",
    "mul",
    "pow",
    "round",
    "sub",
    "where",
}


def _eval_grade_call(node: ast.Call, df: pd.DataFrame, multiple_val: Any) -> Any:
    """Evaluate an allowlisted np.* or pd.Series method call in a grade formula."""
    if not isinstance(node.func, ast.Attribute):
        raise ValueError("Only allowlisted np.* or Series methods may be called.")
    method_name = node.func.attr
    args = [_eval_grade_node(arg, df, multiple_val) for arg in node.args]
    kwargs: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:
            raise ValueError("Keyword unpacking (**kwargs) is not allowed.")
        kwargs[kw.arg] = _eval_grade_node(kw.value, df, multiple_val)

    if isinstance(node.func.value, ast.Name) and node.func.value.id == "np":
        np_func = _SAFE_GRADE_NP_FUNCS.get(method_name)
        if np_func is None:
            raise ValueError(f"Disallowed numpy function: np.{method_name}")
        return np_func(*args, **kwargs)

    target = _eval_grade_node(node.func.value, df, multiple_val)
    if isinstance(target, pd.Series) and method_name in _SAFE_GRADE_SERIES_METHODS:
        return getattr(target, method_name)(*args, **kwargs)

    raise ValueError(f"Disallowed method call in grade formula: {method_name!r}")


def _eval_grade_node(node: ast.AST, df: pd.DataFrame, multiple_val: Any) -> Any:
    """Safely evaluate a restricted AST node for rate grading formulas."""
    result: Any
    if isinstance(node, ast.Expression):
        result = _eval_grade_node(node.body, df, multiple_val)
    elif isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float, bool, str)):
            raise ValueError(
                f"Unsupported constant type in grade formula: {node.value!r}"
            )
        result = node.value
    elif isinstance(node, ast.Name):
        if node.id != "multiple":
            raise ValueError(f"Disallowed identifier in grade formula: {node.id!r}")
        result = multiple_val
    elif isinstance(node, ast.List):
        result = [_eval_grade_node(elt, df, multiple_val) for elt in node.elts]
    elif isinstance(node, ast.Tuple):
        result = tuple(_eval_grade_node(elt, df, multiple_val) for elt in node.elts)
    elif isinstance(node, ast.Subscript):
        if not (isinstance(node.value, ast.Name) and node.value.id == "df"):
            raise ValueError("Subscripting is only allowed on dataframe columns.")
        if not (
            isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str)
        ):
            raise ValueError("Dataframe column subscript must be a string literal.")
        col_name = node.slice.value
        if col_name not in df.columns:
            raise ValueError(
                f"Variable '{col_name}' not found in dataframe or rate map."
            )
        result = df[col_name]
    elif isinstance(node, ast.UnaryOp):
        unary_fn = _GRADE_UNARY_OPS.get(type(node.op))
        if unary_fn is None:
            raise ValueError(
                f"Unsupported unary operator: {type(node.op).__name__}"
            )
        result = unary_fn(_eval_grade_node(node.operand, df, multiple_val))
    elif isinstance(node, ast.BinOp):
        bin_fn = _GRADE_BIN_OPS.get(type(node.op))
        if bin_fn is None:
            raise ValueError(
                f"Unsupported binary operator: {type(node.op).__name__}"
            )
        result = bin_fn(
            _eval_grade_node(node.left, df, multiple_val),
            _eval_grade_node(node.right, df, multiple_val),
        )
    elif isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Chained comparisons are not supported in grade formula.")
        cmp_fn = _GRADE_CMP_OPS.get(type(node.ops[0]))
        if cmp_fn is None:
            raise ValueError(
                f"Unsupported comparison operator: {type(node.ops[0]).__name__}"
            )
        result = cmp_fn(
            _eval_grade_node(node.left, df, multiple_val),
            _eval_grade_node(node.comparators[0], df, multiple_val),
        )
    elif isinstance(node, ast.Call):
        result = _eval_grade_call(node, df, multiple_val)
    else:
        raise ValueError(
            f"Unsupported syntax in grade formula: {type(node).__name__}"
        )

    return result


def _formula_grade(df: pd.DataFrame, multiple: float | str, formula: str) -> pd.Series:
    """
    Calculate individual grade from a formula string and multiple.

    Uses a restricted AST evaluator (no ``eval()``) supporting arithmetic,
    comparisons, ``['col']`` column lookups, ``multiple``, and an allowlist of
    pure-math ``np.*`` functions and ``pd.Series`` methods.

    If ``multiple`` is a string it is treated as a column name in ``df``;
    if numeric, it is used directly as a scalar value.

    Parameters
    ----------
    df : pd.DataFrame
        The dataframe to calculate the grade on.
    multiple : float or str
        The multiple value or column name of the multiple to use in the formula.
          - value is useful for when calculating derived table
          - column name is useful when mapping rates
    formula : str
        The formula to use to calculate the grade.

    Returns
    -------
    graded_mult : pd.Series
        The graded multiple.

    """
    if not isinstance(formula, str) or not formula.strip():
        raise ValueError("Grade formula must be a non-empty string.")

    # check if variables exist in df
    variables = list(set(re.findall(r"\[\s*['\"](\w+)['\"]\s*\]", formula)))
    missing_variables = [
        variable for variable in variables if variable not in df.columns
    ]
    if missing_variables:
        raise ValueError(
            f"Variables {missing_variables} not found in dataframe or "
            f"are not in the rate map."
        )

    # replace ['variable'] with df["variable"] for AST parsing
    parsed_formula = re.sub(
        r"\[\s*['\"](\w+)['\"]\s*\]",
        r'df["\1"]',
        formula,
    )

    if isinstance(multiple, str):
        if multiple not in df.columns:
            raise ValueError(f"Multiple column '{multiple}' not found in dataframe.")
        multiple_val: Any = df[multiple]
    else:
        multiple_val = multiple

    logger.debug(f"calculating grade using formula: {parsed_formula}")
    try:
        tree = ast.parse(parsed_formula.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Syntax error in grade formula: {formula!r}") from e

    if sum(1 for _ in ast.walk(tree)) > _MAX_FORMULA_AST_NODES:
        raise ValueError("Grade formula exceeds maximum allowed complexity.")

    return _eval_grade_node(tree, df=df, multiple_val=multiple_val)
