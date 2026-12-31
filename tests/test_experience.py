"""Tests the experience."""

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from morai.experience import experience, tables
from morai.utils import helpers

test_experience_path = helpers.ROOT_PATH / "tests" / "files" / "experience"
complex_norm_df = pd.read_csv(test_experience_path / "complex_normalization.csv")
normalization_df = pd.read_csv(test_experience_path / "simple_normalization.csv")
experience_df = pd.read_csv(
    test_experience_path / "sample_experience_data_specific.csv"
)
variance_df = pd.read_excel(
    test_experience_path / "sample_experience_data_variance.xlsx",
    sheet_name="data",
)

# create a mortality study with the expecteds and variances
variance_study_df = experience.create_study(
    df=variance_df,
    bos="1/1/2010",
    eos="12/31/2019",
    study_decrement="D",
    exposure_method="annual",
    calendar_exposure=False,
    study_frequency="annually",
)
variance_study_df["year"] = variance_study_df["bos_date"].dt.year
variance_study_df = tables.map_rates(
    df=variance_study_df,
    rate="basic_mortality",
    rate_filename="rate_map_test.yaml",
)
variance_study_df["expected_base_cnt"] = (
    variance_study_df["qx_basic_mortality"] * variance_study_df["exposure_cnt"]
)
variance_study_df["variance_base_cnt"] = experience.calc_variance(
    seriatim_df=variance_study_df,
    rate_col="qx_basic_mortality",
    exposure_col="exposure_cnt",
    distribution="binomial",
)


def test_relative_risk_aggregate() -> None:
    """Tests the relative risk calculation."""
    test_df = experience.calc_relative_risk(
        df=complex_norm_df, features=["year"], risk_col=["year_lob_rate"]
    )
    total_mean = test_df["year_lob_rate"].mean()
    year_mean = test_df[test_df["year"] == 2019]["year_lob_rate"].mean()
    year_risk = round(year_mean / total_mean, 3)

    # polars
    experience_lf = pl.from_pandas(complex_norm_df).lazy()
    test_lf = experience.calc_relative_risk(
        df=experience_lf, features=["year"], risk_col=["year_lob_rate"]
    )
    test_lf = test_lf.collect().to_pandas()

    assert (
        round(test_df[test_df["year"] == 2019]["relative_risk"].iloc[0], 3) == year_risk
    ), (
        "Expected relative risk to be average rate for feature group divided "
        "by the average rate for all groups"
    )
    assert (
        round(test_lf[test_lf["year"] == 2019]["relative_risk"].iloc[0], 3) == year_risk
    ), (
        "Expected relative risk to be average rate for feature group divided "
        "by the average rate for all groups"
    )


def test_relative_risk_weighted() -> None:
    """Tests the relative risk calculation with weights."""
    test_df = experience.calc_relative_risk(
        df=normalization_df,
        features=["sex"],
        risk_col=["rate"],
        weight_col=["exposures"],
    )

    # polars
    experience_lf = pl.from_pandas(normalization_df).lazy()
    test_lf = experience.calc_relative_risk(
        df=experience_lf,
        features=["sex"],
        risk_col=["rate"],
        weight_col=["exposures"],
    )
    test_lf = test_lf.collect().to_pandas()

    assert round(test_df[test_df["sex"] == "M"]["relative_risk"].iloc[0], 3) == 0.75, (
        "Expected relative risk to be weighted average rate for feature group divided "
        "by the weighted average rate for all groups"
    )
    assert round(test_lf[test_lf["sex"] == "M"]["relative_risk"].iloc[0], 3) == 0.75, (
        "Expected relative risk to be weighted average rate for feature group divided "
        "by the weighted average rate for all groups"
    )


def test_relative_risk_reference() -> None:
    """Tests the relative risk calculation with reference."""
    test_df = experience.calc_relative_risk(
        df=complex_norm_df,
        features=["year"],
        risk_col=["year_lob_multi_rate"],
        relative_to="reference",
    )
    reference_mean = test_df[test_df["year"] == 2019]["year_lob_multi_rate"].mean()
    year_mean = test_df[test_df["year"] == 2020]["year_lob_multi_rate"].mean()
    year_risk = round(year_mean / reference_mean, 3)

    # polars
    experience_lf = pl.from_pandas(complex_norm_df).lazy()
    test_lf = experience.calc_relative_risk(
        df=experience_lf,
        features=["year"],
        risk_col=["year_lob_multi_rate"],
        relative_to="reference",
    )
    test_lf = test_lf.collect().to_pandas()

    assert (
        round(test_df[test_df["year"] == 2020]["relative_risk"].iloc[0], 3) == year_risk
    ), (
        "Expected relative risk to be average rate for feature group divided "
        "by the average rate for reference"
    )
    assert (
        round(test_lf[test_lf["year"] == 2020]["relative_risk"].iloc[0], 3) == year_risk
    ), (
        "Expected relative risk to be average rate for feature group divided "
        "by the average rate for reference"
    )


def test_relative_risk_reference_by() -> None:
    """Tests the relative risk calculation with reference."""
    test_df = experience.calc_relative_risk(
        df=complex_norm_df,
        features=["year"],
        risk_col=["year_lob_multi_rate"],
        relative_to="reference",
        relative_cols=["lob"],
    )
    reference_mean = test_df[(test_df["year"] == 2019) & (test_df["lob"] == "UL")][
        "year_lob_multi_rate"
    ].mean()
    year_mean = test_df[(test_df["year"] == 2020) & (test_df["lob"] == "UL")][
        "year_lob_multi_rate"
    ].mean()
    year_risk = round(year_mean / reference_mean, 3)

    # polars
    experience_lf = pl.from_pandas(complex_norm_df).lazy()
    test_lf = experience.calc_relative_risk(
        df=experience_lf,
        features=["year"],
        risk_col=["year_lob_multi_rate"],
        relative_to="reference",
        relative_cols=["lob"],
    )
    test_lf = test_lf.collect().to_pandas()

    assert (
        round(
            test_df[(test_df["year"] == 2020) & (test_df["lob"] == "UL")][
                "relative_risk"
            ].iloc[0],
            3,
        )
        == year_risk
    ), (
        "Expected relative risk to be average rate for feature group divided "
        "by the average rate for reference that is in the same relative group"
    )
    assert (
        round(
            test_lf[(test_lf["year"] == 2020) & (test_lf["lob"] == "UL")][
                "relative_risk"
            ].iloc[0],
            3,
        )
        == year_risk
    ), (
        "Expected relative risk to be average rate for feature group divided "
        "by the average rate for reference that is in the same relative group"
    )


def test_relative_risk_subset() -> None:
    """Tests the relative risk calculation with subset."""
    test_df = experience.calc_relative_risk(
        df=complex_norm_df,
        features=["year"],
        risk_col=["year_lob_multi_rate"],
        relative_to="subset",
        relative_cols=["lob"],
        subset_dict={"year": [2019, 2020]},
    )
    reference_mean = test_df[
        (test_df["year"].isin([2019, 2020])) & (test_df["lob"] == "UL")
    ]["year_lob_multi_rate"].mean()
    year_mean = test_df[(test_df["year"] == 2020) & (test_df["lob"] == "UL")][
        "year_lob_multi_rate"
    ].mean()
    year_risk = round(year_mean / reference_mean, 3)

    # polars
    experience_lf = pl.from_pandas(complex_norm_df).lazy()
    test_lf = experience.calc_relative_risk(
        df=experience_lf,
        features=["year"],
        risk_col=["year_lob_multi_rate"],
        relative_to="subset",
        relative_cols=["lob"],
        subset_dict={"year": [2019, 2020]},
    )
    test_lf = test_lf.collect().to_pandas()

    assert (
        round(
            test_df[(test_df["year"] == 2020) & (test_df["lob"] == "UL")][
                "relative_risk"
            ].iloc[0],
            3,
        )
        == year_risk
    ), (
        "Expected relative risk to be average rate for feature group divided "
        "by the average rate for subset"
    )
    assert (
        round(
            test_lf[(test_lf["year"] == 2020) & (test_lf["lob"] == "UL")][
                "relative_risk"
            ].iloc[0],
            3,
        )
        == year_risk
    ), (
        "Expected relative risk to be average rate for feature group divided "
        "by the average rate for subset"
    )


def test_normalize() -> None:
    """Tests the normalization calculation."""
    test_df = experience.normalize(
        df=complex_norm_df,
        features=["year"],
        normalize_col=["year_rate"],
        add_norm_col=True,
    )

    # polars
    experience_lf = pl.from_pandas(complex_norm_df).lazy()
    test_lf = experience.normalize(
        df=experience_lf,
        features=["year"],
        normalize_col=["year_rate"],
        add_norm_col=True,
    )
    test_lf = test_lf.collect().to_pandas()

    assert (
        round(test_df[test_df["year"] == 2019]["year_rate_norm"].iloc[0], 3) == 1.075
    ), "The normalized rate should be 1.075 after normalizing column"
    assert (
        round(test_lf[test_lf["year"] == 2019]["year_rate_norm"].iloc[0], 3) == 1.075
    ), "The normalized rate should be 1.075 after normalizing column"


def test_normalize_weighted() -> None:
    """Tests the normalization calculation with weights."""
    test_df = experience.normalize(
        df=normalization_df,
        features=["sex"],
        normalize_col=["rate"],
        weight_col=["exposures"],
        add_norm_col=True,
    )

    # polars
    experience_lf = pl.from_pandas(normalization_df).lazy()
    test_lf = experience.normalize(
        df=experience_lf,
        features=["sex"],
        normalize_col=["rate"],
        weight_col=["exposures"],
        add_norm_col=True,
    )
    test_lf = test_lf.collect().to_pandas()

    assert round(test_df[test_df["sex"] == "M"]["rate_norm"].iloc[0], 3) == 0.133, (
        "The normalized rate should be 0.133 after normalizing column"
    )
    assert round(test_lf[test_lf["sex"] == "M"]["rate_norm"].iloc[0], 3) == 0.133, (
        "The normalized rate should be 0.133 after normalizing column"
    )


def test_normalize_ratio() -> None:
    """Tests the normalization calculation with ratio option."""
    test_df = experience.normalize(
        df=normalization_df,
        features=["sex"],
        normalize_col=["deaths"],
        weight_col=["exposures"],
        add_norm_col=True,
        ratio=True,
    )

    # polars
    experience_lf = pl.from_pandas(normalization_df).lazy()
    test_lf = experience.normalize(
        df=experience_lf,
        features=["sex"],
        normalize_col=["deaths"],
        weight_col=["exposures"],
        add_norm_col=True,
        ratio=True,
    )
    test_lf = test_lf.collect().to_pandas()

    assert round(test_df[test_df["sex"] == "M"]["deaths_norm"].iloc[0], 3) == 133.333, (
        "The normalized rate should be 133.333 after normalizing column"
    )
    assert round(test_lf[test_lf["sex"] == "M"]["deaths_norm"].iloc[0], 3) == 133.333, (
        "The normalized rate should be 133.333 after normalizing column"
    )


def test_exposure_policy() -> None:
    """Tests using policy exposure instead of calendar exposure."""
    test_df = experience.create_study(
        df=experience_df,
        bos="1/1/2023",
        eos="12/31/2023",
        study_frequency="annually",
        study_decrement="D",
        exposure_method="annual",
        calendar_exposure=False,
        get_exposures=True,
        get_actuals=False,
    )

    # 2024 is a leap year and uses 366 days and the policy duration crosses.
    # The after exposure on a policy basis will go from 10/23/2023 to 10/22/2024,
    # which crosses the leap day.
    assert (
        test_df[
            (test_df["id"] == 1)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 70 / 366
    ), "Expected exposure to be using 366 days for policy year as in leap year."


def test_exposure_annual_calendar() -> None:
    """Tests the annual exposure calculation."""
    test_df = experience.create_study(
        df=experience_df,
        bos="1/1/2022",
        eos="3/31/2024",
        study_frequency="annually",
        study_decrement="D",
        exposure_method="annual",
        calendar_exposure=True,
        get_exposures=True,
        get_actuals=False,
    )
    test_df = test_df[test_df["exposure_cnt"] != 0]

    # not in study period
    # issued after study period
    assert test_df[(test_df["id"] == 1) & (test_df["bos_date"] == "1/1/2022")].empty, (
        "Expected no rows for policy not in study period"
    )
    # decrement under study - terminated before study period
    assert test_df[(test_df["id"] == 2) & (test_df["bos_date"] == "1/1/2023")].empty, (
        "Expected no rows for policy not in study period"
    )
    # decrement not under study - terminated before study period
    assert test_df[(test_df["id"] == 3) & (test_df["bos_date"] == "1/1/2023")].empty, (
        "Expected no rows for policy not in study period"
    )

    # inforce
    # active
    assert (
        test_df[
            (test_df["id"] == 4)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be 365 for inforce policy in total"
    assert (
        test_df[
            (test_df["id"] == 4)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 5)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), "Expected exposure to be 365 for inforce policy in total"
    # issued during study period
    assert test_df[
        (test_df["id"] == 5)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 5)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 70 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # new issue - death
    assert test_df[
        (test_df["id"] == 6)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 6)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # new issue - lapse
    assert test_df[
        (test_df["id"] == 7)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 7)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # decrement not under study
    # before anniversary
    assert (
        test_df[
            (test_df["id"] == 8)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 3)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert test_df[
        (test_df["id"] == 8)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 4)
    ].empty, (
        "Expected exposure to be up until termination for decrement not under study, "
        "since termination is before anniversary there is no exposure after anniversary"
    )
    # on anniversary
    assert (
        test_df[
            (test_df["id"] == 9)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 10)
        ]["exposure_cnt"].iloc[0]
        == 99 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert (
        test_df[
            (test_df["id"] == 9)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 1 / 365
    ), (
        "Expected exposure to be up until termination for decrement not under study, "
        "since termination is on anniversary there is 1 day exposure after anniversary"
    )
    # after anniversary
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 7)
        ]["exposure_cnt"].iloc[0]
        == 197 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 8)
        ]["exposure_cnt"].iloc[0]
        == 100 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    # in the future
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 6)
        ]["exposure_cnt"].iloc[0]
        == 197 / 365
    ), "Expected exposure to be same as inforce policy"
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 7)
        ]["exposure_cnt"].iloc[0]
        == 168 / 365
    ), "Expected exposure to be same as inforce policy"

    # decrement under study
    # before anniversary
    assert (
        test_df[
            (test_df["id"] == 11)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 9)
        ]["exposure_cnt"].iloc[0]
        == 130 / 365
    ), "Expected exposure to be up until anniversary for decrement under study"
    assert test_df[
        (test_df["id"] == 11)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 10)
    ].empty, (
        "Expected exposure to be up until anniversary for decrement under study, "
        "since termination is before anniversary there is no exposure after anniversary"
    )
    # on anniversary
    assert (
        test_df[
            (test_df["id"] == 12)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 10)
        ]["exposure_cnt"].iloc[0]
        == 65 / 365
    ), "Expected exposure to be up until anniversary for decrement under study"
    assert (
        test_df[
            (test_df["id"] == 12)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 365 / 365
    ), (
        "Expected exposure to be up until anniversary for decrement under study, "
        "since termination is on anniversary there is a full year of exposure after "
        "anniversary"
    )
    # after anniversary
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be up until termination for decrement under study"
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 5)
        ]["exposure_cnt"].iloc[0]
        == 365 / 365
    ), (
        "Expected exposure to be up until termination for decrement under study, "
        "since termination is after anniversary there is a full year of exposure after "
        "anniversary"
    )
    # in the future
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 3)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be same as inforce policy"
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), "Expected exposure to be same as inforce policy"

    # partial year
    # decrement not under study
    assert (
        test_df[
            (test_df["id"] == 14)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 66 / 366
    ), (
        "Expected exposure to be up until min(termination, anniversary, eos) for "
        "decrement not under study"
    )
    assert (
        test_df[
            (test_df["id"] == 14)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 12)
        ]["exposure_cnt"].iloc[0]
        == 25 / 366
    ), (
        "Expected exposure to be up until min(termination, eos) for "
        "decrement not under study"
    )
    # decrement under study
    assert (
        test_df[
            (test_df["id"] == 15)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 331 / 366
    ), "Expected exposure to be up until anniversary for decrement under study"
    assert test_df[
        (test_df["id"] == 15)
        & (test_df["bos_date"] == "1/1/2024")
        & (test_df["policy_dur"] == 5)
    ].empty, (
        "Expected exposure to be 0 for policy that decremented before the anniversary"
    )

    # frequency exposure check
    frequency_df = experience.create_study(
        df=experience_df,
        bos="1/1/2023",
        eos="12/31/2023",
        study_frequency="monthly",
        study_decrement="D",
        exposure_method="annual",
        calendar_exposure=True,
        get_exposures=True,
        get_actuals=False,
    )

    assert frequency_df[frequency_df["exposure_cnt"] < 0].empty, (
        "There should be no negative exposures"
    )

    assert (
        frequency_df[
            (frequency_df["id"] == 12)
            & (frequency_df["bos_date"] == "3/1/2023")
            & (frequency_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 365 / 365
    ), "Expected exposure to be from bos to anniversary"

    assert (
        frequency_df[
            (frequency_df["id"] == 12)
            & (frequency_df["bos_date"] == "4/1/2023")
            & (frequency_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 0 / 365
    ), "Expected exposure to be from bos to anniversary"

    assert (
        frequency_df[
            (frequency_df["id"] == 11)
            & (frequency_df["bos_date"] == "1/1/2023")
            & (frequency_df["policy_dur"] == 9)
        ]["exposure_cnt"].iloc[0]
        == 31 / 365
    ), "Expected exposure to be from bos to eos"


def test_exposure_distributed_calendar() -> None:
    """Tests the distributed exposure calculation."""
    test_df = experience.create_study(
        df=experience_df,
        bos="1/1/2022",
        eos="3/31/2024",
        study_frequency="annually",
        study_decrement="D",
        exposure_method="distributed",
        calendar_exposure=True,
        get_exposures=True,
        get_actuals=False,
    )
    test_df = test_df[test_df["exposure_cnt"] != 0]

    # not in study period
    # issued after study period
    assert test_df[(test_df["id"] == 1) & (test_df["bos_date"] == "1/1/2022")].empty, (
        "Expected no rows for policy not in study period"
    )
    # decrement not under study - terminated before study period
    assert test_df[(test_df["id"] == 3) & (test_df["bos_date"] == "1/1/2023")].empty, (
        "Expected no rows for policy not in study period"
    )

    # inforce
    # active
    assert (
        test_df[
            (test_df["id"] == 4)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be 365 for inforce policy in total"
    assert (
        test_df[
            (test_df["id"] == 4)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 5)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), "Expected exposure to be 365 for inforce policy in total"
    # issued during study period
    assert test_df[
        (test_df["id"] == 5)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 5)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 70 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # new issue - death
    assert test_df[
        (test_df["id"] == 6)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 6)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # new issue - lapse
    assert test_df[
        (test_df["id"] == 7)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 7)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # decrement not under study
    # before anniversary
    assert (
        test_df[
            (test_df["id"] == 8)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 3)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert test_df[
        (test_df["id"] == 8)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 4)
    ].empty, (
        "Expected exposure to be up until termination for decrement not under study, "
        "since termination is before anniversary there is no exposure after anniversary"
    )
    # on anniversary
    assert (
        test_df[
            (test_df["id"] == 9)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 10)
        ]["exposure_cnt"].iloc[0]
        == 99 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert (
        test_df[
            (test_df["id"] == 9)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 1 / 365
    ), (
        "Expected exposure to be up until termination for decrement not under study, "
        "since termination is on anniversary there is 1 day exposure after anniversary"
    )
    # after anniversary
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 7)
        ]["exposure_cnt"].iloc[0]
        == 197 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 8)
        ]["exposure_cnt"].iloc[0]
        == 100 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    # in the future
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 6)
        ]["exposure_cnt"].iloc[0]
        == 197 / 365
    ), "Expected exposure to be same as inforce policy"
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 7)
        ]["exposure_cnt"].iloc[0]
        == 168 / 365
    ), "Expected exposure to be same as inforce policy"

    # decrement under study
    # before anniversary
    assert (
        test_df[
            (test_df["id"] == 11)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 9)
        ]["exposure_cnt"].iloc[0]
        == 130 / 365
    ), "Expected exposure to be up until anniversary for decrement under study"
    assert test_df[
        (test_df["id"] == 11)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 10)
    ].empty, (
        "Expected exposure to be up until anniversary for decrement under study, "
        "since termination is before anniversary there is no exposure after anniversary"
    )
    # on anniversary
    assert (
        test_df[
            (test_df["id"] == 12)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 10)
        ]["exposure_cnt"].iloc[0]
        == 65 / 365
    ), "Expected exposure to be up until anniversary for decrement under study"
    assert (
        test_df[
            (test_df["id"] == 12)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 300 / 365
    ), (
        "Expected exposure to be up until anniversary for decrement under study, "
        "since termination is on anniversary there is a full year of exposure after "
        "anniversary"
    )
    # after anniversary
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be up until termination for decrement under study"
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 5)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), (
        "Expected exposure to be up until termination for decrement under study, "
        "since termination is after anniversary there is a full year of exposure after "
        "anniversary"
    )
    # in the future
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 3)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be same as inforce policy"
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), "Expected exposure to be same as inforce policy"
    # terminated before study period
    assert (
        test_df[
            (test_df["id"] == 2)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 328 / 365
    ), "Expected exposure to be up until anniversary for decrement under study"
    assert test_df[
        (test_df["id"] == 2)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 5)
    ].empty, (
        "Expected exposure to be up until anniversary for decrement under study, "
        "since termination is before anniversary from the prior year, "
        "there is no exposure after anniversary"
    )

    # partial year
    # decrement not under study
    assert (
        test_df[
            (test_df["id"] == 14)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 66 / 366
    ), (
        "Expected exposure to be up until min(termination, anniversary, eos) for "
        "decrement not under study"
    )
    assert (
        test_df[
            (test_df["id"] == 14)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 12)
        ]["exposure_cnt"].iloc[0]
        == 25 / 366
    ), (
        "Expected exposure to be up until min(termination, eos) for "
        "decrement not under study"
    )
    # decrement under study
    assert (
        test_df[
            (test_df["id"] == 15)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 91 / 366
    ), "Expected exposure to be up until anniversary for decrement under study"
    assert test_df[
        (test_df["id"] == 15)
        & (test_df["bos_date"] == "1/1/2024")
        & (test_df["policy_dur"] == 5)
    ].empty, (
        "Expected exposure to be 0 for policy that decremented before the anniversary"
    )

    # frequency exposure check
    frequency_df = experience.create_study(
        df=experience_df,
        bos="1/1/2023",
        eos="12/31/2023",
        study_frequency="monthly",
        study_decrement="D",
        exposure_method="distributed",
        calendar_exposure=True,
        get_exposures=True,
        get_actuals=False,
    )

    assert frequency_df[frequency_df["exposure_cnt"] < 0].empty, (
        "There should be no negative exposures"
    )

    assert (
        frequency_df[
            (frequency_df["id"] == 12)
            & (frequency_df["bos_date"] == "3/1/2023")
            & (frequency_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 25 / 365
    ), "Expected exposure to be from bos to anniversary"

    assert (
        frequency_df[
            (frequency_df["id"] == 12)
            & (frequency_df["bos_date"] == "4/1/2023")
            & (frequency_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 30 / 365
    ), "Expected exposure to be from bos to anniversary"

    assert (
        frequency_df[
            (frequency_df["id"] == 11)
            & (frequency_df["bos_date"] == "1/1/2023")
            & (frequency_df["policy_dur"] == 9)
        ]["exposure_cnt"].iloc[0]
        == 31 / 365
    ), "Expected exposure to be from bos to eos"


def test_exposure_exact_calendar() -> None:
    """Tests the exact exposure calculation."""
    test_df = experience.create_study(
        df=experience_df,
        bos="1/1/2022",
        eos="3/31/2024",
        study_frequency="annually",
        study_decrement="D",
        exposure_method="exact",
        calendar_exposure=True,
        get_exposures=True,
        get_actuals=False,
    )
    test_df = test_df[test_df["exposure_cnt"] != 0]

    # not in study period
    # issued after study period
    assert test_df[(test_df["id"] == 1) & (test_df["bos_date"] == "1/1/2022")].empty, (
        "Expected no rows for policy not in study period"
    )
    # decrement under study - terminated before study period
    assert test_df[(test_df["id"] == 2) & (test_df["bos_date"] == "1/1/2023")].empty, (
        "Expected no rows for policy not in study period"
    )
    # decrement not under study - terminated before study period
    assert test_df[(test_df["id"] == 3) & (test_df["bos_date"] == "1/1/2023")].empty, (
        "Expected no rows for policy not in study period"
    )

    # inforce
    # active
    assert (
        test_df[
            (test_df["id"] == 4)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be 365 for inforce policy in total"
    assert (
        test_df[
            (test_df["id"] == 4)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 5)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), "Expected exposure to be 365 for inforce policy in total"
    # issued during study period
    assert test_df[
        (test_df["id"] == 5)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 5)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 70 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # new issue - death
    assert test_df[
        (test_df["id"] == 6)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 6)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # new issue - lapse
    assert test_df[
        (test_df["id"] == 7)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 0)
    ].empty, "Expected exposure to be 0 for inforce policy issued during study period"
    assert (
        test_df[
            (test_df["id"] == 7)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 1)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), (
        "Expected exposure to be up until eos for inforce policy issued during "
        "study period"
    )
    # decrement not under study
    # before anniversary
    assert (
        test_df[
            (test_df["id"] == 8)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 3)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert test_df[
        (test_df["id"] == 8)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 4)
    ].empty, (
        "Expected exposure to be up until termination for decrement not under study, "
        "since termination is before anniversary there is no exposure after anniversary"
    )
    # on anniversary
    assert (
        test_df[
            (test_df["id"] == 9)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 10)
        ]["exposure_cnt"].iloc[0]
        == 99 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert (
        test_df[
            (test_df["id"] == 9)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 1 / 365
    ), (
        "Expected exposure to be up until termination for decrement not under study, "
        "since termination is on anniversary there is 1 day exposure after anniversary"
    )
    # after anniversary
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 7)
        ]["exposure_cnt"].iloc[0]
        == 197 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 8)
        ]["exposure_cnt"].iloc[0]
        == 100 / 365
    ), "Expected exposure to be up until termination for decrement not under study"
    # in the future
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 6)
        ]["exposure_cnt"].iloc[0]
        == 197 / 365
    ), "Expected exposure to be same as inforce policy"
    assert (
        test_df[
            (test_df["id"] == 10)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 7)
        ]["exposure_cnt"].iloc[0]
        == 168 / 365
    ), "Expected exposure to be same as inforce policy"

    # decrement under study
    # before anniversary
    assert (
        test_df[
            (test_df["id"] == 11)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 9)
        ]["exposure_cnt"].iloc[0]
        == 33 / 365
    ), "Expected exposure to be up until date of decrement for decrement under study"
    assert test_df[
        (test_df["id"] == 11)
        & (test_df["bos_date"] == "1/1/2023")
        & (test_df["policy_dur"] == 10)
    ].empty, (
        "Expected exposure to be up until date of decrement for decrement under study, "
        "since termination is before anniversary there is no exposure after anniversary"
    )
    # on anniversary
    assert (
        test_df[
            (test_df["id"] == 12)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 10)
        ]["exposure_cnt"].iloc[0]
        == 65 / 365
    ), "Expected exposure to be up until date of decrement for decrement under study"
    assert (
        test_df[
            (test_df["id"] == 12)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 1 / 365
    ), (
        "Expected exposure to be up until date of decrement for decrement under study, "
        "since termination is on date of decrement there is 1 day of "
        "exposure after date of decrement"
    )
    # after anniversary
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be up until termination for decrement under study"
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2023")
            & (test_df["policy_dur"] == 5)
        ]["exposure_cnt"].iloc[0]
        == 33 / 365
    ), "Expected exposure to be up until termination for decrement under study."
    # in the future
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 3)
        ]["exposure_cnt"].iloc[0]
        == 329 / 365
    ), "Expected exposure to be same as inforce policy"
    assert (
        test_df[
            (test_df["id"] == 13)
            & (test_df["bos_date"] == "1/1/2022")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 36 / 365
    ), "Expected exposure to be same as inforce policy"

    # partial year
    # decrement not under study
    assert (
        test_df[
            (test_df["id"] == 14)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 66 / 366
    ), (
        "Expected exposure to be up until min(termination, anniversary, eos) for "
        "decrement not under study"
    )
    assert (
        test_df[
            (test_df["id"] == 14)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 12)
        ]["exposure_cnt"].iloc[0]
        == 25 / 366
    ), (
        "Expected exposure to be up until min(termination, eos) for "
        "decrement not under study"
    )
    # decrement under study
    assert (
        test_df[
            (test_df["id"] == 15)
            & (test_df["bos_date"] == "1/1/2024")
            & (test_df["policy_dur"] == 4)
        ]["exposure_cnt"].iloc[0]
        == 67 / 366
    ), "Expected exposure to be up until decrement for decrement under study"
    assert test_df[
        (test_df["id"] == 15)
        & (test_df["bos_date"] == "1/1/2024")
        & (test_df["policy_dur"] == 5)
    ].empty, (
        "Expected exposure to be 0 for policy that decremented before the anniversary"
    )

    # frequency exposure check
    frequency_df = experience.create_study(
        df=experience_df,
        bos="1/1/2023",
        eos="12/31/2023",
        study_frequency="monthly",
        study_decrement="D",
        exposure_method="exact",
        calendar_exposure=True,
        get_exposures=True,
        get_actuals=False,
    )

    assert frequency_df[frequency_df["exposure_cnt"] < 0].empty, (
        "There should be no negative exposures"
    )

    assert (
        frequency_df[
            (frequency_df["id"] == 12)
            & (frequency_df["bos_date"] == "3/1/2023")
            & (frequency_df["policy_dur"] == 11)
        ]["exposure_cnt"].iloc[0]
        == 1 / 365
    ), "Expected exposure to be from bos to anniversary"

    assert (
        frequency_df[
            (frequency_df["id"] == 11)
            & (frequency_df["bos_date"] == "1/1/2023")
            & (frequency_df["policy_dur"] == 9)
        ]["exposure_cnt"].iloc[0]
        == 31 / 365
    ), "Expected exposure to be from bos to eos"


def test_date_from_parts() -> None:
    """Tests the date from parts calculation."""
    test_dates = experience._date_from_parts(
        year=pd.Series([2018, 2019]),
        month=pd.Series([2, 2]),
        day=pd.Series([29, 29]),
    )

    expected_dates = pd.Series([pd.Timestamp("2018-02-28"), pd.Timestamp("2019-02-28")])

    pd.testing.assert_series_equal(
        test_dates.reset_index(drop=True),
        expected_dates,
        check_names=False,
        check_dtype=False,
    )


def test_get_study_periods() -> None:
    """Tests the study period generation."""
    study_periods = experience._get_study_periods(
        pd.Timestamp("01-15-2025"), pd.Timestamp("12-31-2025"), "monthly"
    )

    expected_periods = [
        (pd.Timestamp("2025-01-15"), pd.Timestamp("2025-01-31")),
        (pd.Timestamp("2025-02-01"), pd.Timestamp("2025-02-28")),
        (pd.Timestamp("2025-03-01"), pd.Timestamp("2025-03-31")),
        (pd.Timestamp("2025-04-01"), pd.Timestamp("2025-04-30")),
        (pd.Timestamp("2025-05-01"), pd.Timestamp("2025-05-31")),
        (pd.Timestamp("2025-06-01"), pd.Timestamp("2025-06-30")),
        (pd.Timestamp("2025-07-01"), pd.Timestamp("2025-07-31")),
        (pd.Timestamp("2025-08-01"), pd.Timestamp("2025-08-31")),
        (pd.Timestamp("2025-09-01"), pd.Timestamp("2025-09-30")),
        (pd.Timestamp("2025-10-01"), pd.Timestamp("2025-10-31")),
        (pd.Timestamp("2025-11-01"), pd.Timestamp("2025-11-30")),
        (pd.Timestamp("2025-12-01"), pd.Timestamp("2025-12-31")),
    ]

    assert study_periods == expected_periods, "Expected monthly study periods to match"


def test_actuals() -> None:
    """Tests the actuals calculation."""
    # create test dataframe
    bos_date = pd.Timestamp("2024-01-01")
    eos_date = pd.Timestamp("2024-12-31")
    columns = [
        "termination_reason",
        "termination_date",
        "anniversary_date",
        "anniversary_position",
        "bos_date",
        "eos_date",
    ]
    rows = [
        (
            "death",
            "2024-03-01",
            "2024-06-01",
            "before",
            bos_date,
            eos_date,
        ),
        (
            "death",
            "2024-07-01",
            "2024-06-01",
            "on_after",
            bos_date,
            eos_date,
        ),
        (
            "lapse",
            "2024-03-01",
            "2024-06-01",
            "before",
            bos_date,
            eos_date,
        ),
        (
            "death",
            "2025-02-01",
            "2025-06-01",
            "before",
            bos_date,
            eos_date,
        ),
    ]
    test_df = pd.DataFrame(rows, columns=columns)
    date_cols = ["termination_date", "anniversary_date", "bos_date", "eos_date"]
    test_df[date_cols] = test_df[date_cols].apply(pd.to_datetime)

    # calculate actuals
    actuals = experience.calc_actuals(
        study_df=test_df,
        study_decrement="death",
    )

    assert actuals.tolist() == [
        1,
        1,
        0,
        0,
    ]
    assert actuals.sum() == 2


def test_variance() -> None:
    """Tests the variance calculation."""
    # create test dataframe
    columns = ["rate", "exposure", "amount"]
    rows = [
        # rate, exposure, amount
        (0.10, 1.0, 100.0),
        (0.20, 0.5, 200.0),
        (0.30, 1.0, 50.0),
    ]
    test_df = pd.DataFrame(rows, columns=columns)

    # calculate variance
    variance_binomial = experience.calc_variance(
        seriatim_df=test_df,
        rate_col="rate",
        exposure_col="exposure",
        amount_col="amount",
        distribution="binomial",
    )
    variance_poisson = experience.calc_variance(
        seriatim_df=test_df,
        rate_col="rate",
        exposure_col="exposure",
        amount_col="amount",
        distribution="poisson",
    )
    variance_binomial_dispersion = experience.calc_variance(
        seriatim_df=test_df,
        rate_col="rate",
        exposure_col="exposure",
        amount_col="amount",
        distribution="binomial",
        dispersion=2.0,
    )

    # calculate expected variance
    # binomial variance = n * q * p
    check_binomial = pd.Series(
        [
            100**2 * 1.0 * 0.10 * 0.90,
            200**2 * 0.5 * 0.20 * 0.80,
            50**2 * 1.0 * 0.30 * 0.70,
        ]
    )
    # poisson variance = n * q
    check_poisson = pd.Series(
        [
            100**2 * 1.0 * 0.10,
            200**2 * 0.5 * 0.20,
            50**2 * 1.0 * 0.30,
        ]
    )
    # dispersion = scaled binomial
    check_binomial_dispersion = check_binomial * 2.0

    pd.testing.assert_series_equal(variance_binomial, check_binomial, check_names=False)
    pd.testing.assert_series_equal(variance_poisson, check_poisson, check_names=False)
    pd.testing.assert_series_equal(
        variance_binomial_dispersion, check_binomial_dispersion, check_names=False
    )


def test_estimate_sigma_phi() -> None:
    """Tests the sigma estimate using the phi method."""
    result = experience.estimate_sigma(
        df=variance_study_df,
        assumption="base",
        suffix="cnt",
        group_col="year",
        method="phi",
    )

    # totals by year, used to calculate the checks
    year_df = variance_study_df.groupby("year")[
        ["actual_cnt", "expected_base_cnt", "variance_base_cnt"]
    ].sum()
    actuals = year_df["actual_cnt"].to_numpy()
    expecteds = year_df["expected_base_cnt"].to_numpy()
    variances = year_df["variance_base_cnt"].to_numpy()

    # scale by the A/E total
    check_ae = actuals.sum() / expecteds.sum()
    expecteds_scaled = expecteds * check_ae
    variances_scaled = variances * check_ae

    # phi = sum((actuals - expecteds)^2 / process_variance) / degrees_of_freedom
    check_phi = ((actuals - expecteds_scaled) ** 2 / variances_scaled).sum() / 9
    # mu_bar = sum((1 - share) * expecteds^2 / process_variance) / degrees_of_freedom
    share = expecteds / expecteds.sum()
    check_mu_bar = ((1 - share) * expecteds_scaled**2 / variances_scaled).sum() / 9
    check_sigma = np.sqrt((check_phi - 1) / check_mu_bar)

    # confidence intervals
    check_phi_lower = 9 * check_phi / stats.chi2.ppf(0.975, 9)
    check_phi_upper = 9 * check_phi / stats.chi2.ppf(0.025, 9)
    check_sigma_lower = np.sqrt((check_phi_lower - 1) / check_mu_bar)
    check_sigma_upper = np.sqrt((check_phi_upper - 1) / check_mu_bar)

    assert result["degrees_of_freedom"] == 9
    assert result["trend_slope"] is None
    assert np.isclose(result["ae_total"], check_ae)
    assert np.isclose(result["phi"], check_phi)
    assert np.isclose(result["sigma"], check_sigma)
    assert np.isclose(result["phi_ci"][0], check_phi_lower)
    assert np.isclose(result["phi_ci"][1], check_phi_upper)
    assert np.isclose(result["sigma_ci"][0], check_sigma_lower)
    assert np.isclose(result["sigma_ci"][1], check_sigma_upper)


def test_estimate_sigma_subtraction() -> None:
    """Tests the sigma estimate using the subtraction method."""
    result = experience.estimate_sigma(
        df=variance_study_df,
        assumption="base",
        suffix="cnt",
        group_col="year",
        method="subtraction",
    )

    # totals by year, used to calculate the checks
    year_df = variance_study_df.groupby("year")[
        ["actual_cnt", "expected_base_cnt", "variance_base_cnt"]
    ].sum()
    actuals = year_df["actual_cnt"].to_numpy()
    expecteds = year_df["expected_base_cnt"].to_numpy()
    variances = year_df["variance_base_cnt"].to_numpy()

    # scale by the A/E total
    check_ae = actuals.sum() / expecteds.sum()
    expecteds_scaled = expecteds * check_ae
    variances_scaled = variances * check_ae

    # variance left = 1 - 2 * share + sum(share^2)
    share = expecteds / expecteds.sum()
    variance_left = 1 - 2 * share + (share**2).sum()
    check_process = (variance_left * variances_scaled).sum()
    check_between = (variance_left * expecteds_scaled**2).sum()

    # sigma^2 = (total_variance - process_variance) / expecteds^2
    check_total = ((actuals - expecteds_scaled) ** 2).sum()
    check_sigma = np.sqrt((check_total - check_process) / check_between)

    assert np.isclose(result["phi"], check_total / check_process)
    assert np.isclose(result["sigma"], check_sigma)


def test_estimate_sigma_unscaled() -> None:
    """Tests the sigma estimate without scaling by the A/E total."""
    result = experience.estimate_sigma(
        df=variance_study_df,
        assumption="base",
        suffix="cnt",
        group_col="year",
        scale_ae=False,
    )

    # totals by year, used to calculate the checks
    year_df = variance_study_df.groupby("year")[
        ["actual_cnt", "expected_base_cnt", "variance_base_cnt"]
    ].sum()
    actuals = year_df["actual_cnt"].to_numpy()
    expecteds = year_df["expected_base_cnt"].to_numpy()
    variances = year_df["variance_base_cnt"].to_numpy()

    # no A/E is estimated, so all 10 degrees of freedom are kept
    check_phi = ((actuals - expecteds) ** 2 / variances).sum() / 10
    check_mu_bar = (expecteds**2 / variances).sum() / 10
    check_sigma = np.sqrt((check_phi - 1) / check_mu_bar)

    assert result["degrees_of_freedom"] == 10
    assert result["ae_total"] == 1.0
    assert np.isclose(result["phi"], check_phi)
    assert np.isclose(result["sigma"], check_sigma)


def test_estimate_sigma_detrend() -> None:
    """Tests the sigma estimate when removing the mortality improvement."""
    result = experience.estimate_sigma(
        df=variance_study_df,
        assumption="base",
        suffix="cnt",
        group_col="year",
        detrend=True,
    )

    # totals by year, used to calculate the checks
    year_df = variance_study_df.groupby("year")[
        ["actual_cnt", "expected_base_cnt", "variance_base_cnt"]
    ].sum()
    actuals = year_df["actual_cnt"].to_numpy()
    expecteds = year_df["expected_base_cnt"].to_numpy()
    variances = year_df["variance_base_cnt"].to_numpy()

    # fit a line through the A/E of each year
    ae = actuals / expecteds
    x = np.arange(10) - 4.5  # years from the middle of the study
    check_slope = (x * ae).sum() / (x**2).sum()
    ae_fit = ae.mean() + check_slope * x
    expecteds_scaled = expecteds * ae_fit
    variances_scaled = variances * ae_fit

    # how much each year's A/E (column) moves each year's residual (row)
    residual_weights = np.eye(10) - (1 / 10 + np.outer(x, x) / (x**2).sum())

    # add up what is left of each year's variance in the residuals
    check_process = 0
    check_between = 0
    for i in range(10):
        for j in range(10):
            left = (residual_weights[i, j] * expecteds[i] / expecteds[j]) ** 2
            check_process += left * variances_scaled[j] / variances_scaled[i]
            check_between += left * expecteds_scaled[j] ** 2 / variances_scaled[i]

    check_total = ((actuals - expecteds_scaled) ** 2 / variances_scaled).sum()
    check_sigma = np.sqrt((check_total - check_process) / check_between)

    assert result["degrees_of_freedom"] == 8
    assert np.isclose(result["trend_slope"], check_slope)
    assert np.isclose(result["phi"], check_total / check_process)
    assert np.isclose(result["sigma"], check_sigma)


def test_component_variance() -> None:
    """Tests the component variance calculation."""
    # calculate sigma
    sigma_dict = experience.estimate_sigma(
        df=variance_study_df,
        assumption="base",
        suffix="cnt",
        group_col="year",
        method="phi",
    )
    sigma = sigma_dict["sigma"]
    ae_total = sigma_dict["ae_total"]
    component_dict = {
        "ae_total": {"ae_total": ae_total},
        "components": {"flu": {"sigma": sigma, "group_cols": "year"}},
    }

    # results
    variance_df = experience.calc_component_variance(
        seriatim_df=variance_study_df,
        assumption="base",
        suffix="cnt",
        groupby_cols=["year"],
        component_dict=component_dict,
    )
    variance_unscaled_df = experience.calc_component_variance(
        seriatim_df=variance_study_df,
        assumption="base",
        suffix="cnt",
        groupby_cols=["year"],
        component_dict=component_dict,
        scale_ae=False,
    )
    variance_all_df = experience.calc_component_variance(
        seriatim_df=variance_study_df.assign(study="all"),
        assumption="base",
        suffix="cnt",
        groupby_cols=["study"],
        component_dict=component_dict,
    )

    # totals by year, used to calculate the checks
    year_df = variance_study_df.groupby("year")[
        ["actual_cnt", "expected_base_cnt", "variance_base_cnt"]
    ].sum()
    expecteds = year_df["expected_base_cnt"].to_numpy()
    variances = year_df["variance_base_cnt"].to_numpy()

    # calculate expected variance
    # total_variance = process_variance * A/E + sigma^2 * (expected * A/E)^2
    check_process = variances * ae_total
    check_flu = sigma**2 * (expecteds * ae_total) ** 2
    check_total = check_process + check_flu
    check_unscaled = variances + sigma**2 * expecteds**2

    # by year
    assert sigma > 0
    assert np.allclose(variance_df["variance_process_cnt"], check_process)
    assert np.allclose(variance_df["variance_component_flu_cnt"], check_flu)
    assert np.allclose(variance_df["variance_total_cnt"], check_total)
    assert np.allclose(variance_df["sd_process_cnt"], np.sqrt(check_process))
    assert np.allclose(variance_df["sd_total_cnt"], np.sqrt(check_total))
    assert np.allclose(variance_unscaled_df["variance_total_cnt"], check_unscaled)

    # all years, each year has its own flu shock so the variances add up
    result = variance_all_df.loc["all"]
    assert np.isclose(result["variance_component_flu_cnt"], check_flu.sum())
    assert np.isclose(result["variance_total_cnt"], check_total.sum())


def test_confidence_intervals() -> None:
    """Tests the confidence interval calculation."""
    # totals by year, used to calculate the checks
    year_df = variance_study_df.groupby("year")[
        ["actual_cnt", "expected_base_cnt", "variance_base_cnt"]
    ].sum()
    expecteds = year_df["expected_base_cnt"].to_numpy()
    variances = year_df["variance_base_cnt"].to_numpy()

    lower_95, upper_95 = experience.calc_confidence_intervals(
        summary_df=year_df,
        estimate_col="expected_base_cnt",
        variance_col="variance_base_cnt",
    )
    lower_90, upper_90 = experience.calc_confidence_intervals(
        summary_df=year_df,
        estimate_col="expected_base_cnt",
        variance_col="variance_base_cnt",
        confidence_level=0.90,
    )

    # z-scores are 1.96 for 95% and 1.645 for 90%
    check_sd = np.sqrt(variances)
    assert np.allclose(lower_95, expecteds - 1.959964 * check_sd)
    assert np.allclose(upper_95, expecteds + 1.959964 * check_sd)
    assert np.allclose(lower_90, expecteds - 1.644854 * check_sd)
    assert np.allclose(upper_90, expecteds + 1.644854 * check_sd)


def test_summarize_study() -> None:
    """Tests the study summary with and without component variance."""
    # totals by year, used to calculate the checks
    year_df = variance_study_df.groupby("year")[
        ["actual_cnt", "expected_base_cnt", "variance_base_cnt"]
    ].sum()
    actuals = year_df["actual_cnt"].to_numpy()
    expecteds = year_df["expected_base_cnt"].to_numpy()
    variances = year_df["variance_base_cnt"].to_numpy()

    # calculate sigma
    sigma_dict_phi = experience.estimate_sigma(
        df=variance_study_df,
        assumption="base",
        suffix="cnt",
        group_col="year",
        method="phi",
    )

    # summarize study with component variance
    summary_df = experience.summarize_study(
        study_df=variance_study_df,
        groupby_cols=["year"],
        assumptions=["base"],
        suffixes=["cnt"],
        ratios=["ae", "ao"],
        confidence_level=0.95,
        component_dicts={
            "component_cnt": {
                "ae_total": sigma_dict_phi,
                "components": {"flu": sigma_dict_phi},
            }
        },
    )
    # summarize study without component variance
    summary_process_df = experience.summarize_study(
        study_df=variance_study_df,
        groupby_cols=["year"],
        assumptions=["base"],
        suffixes=["cnt"],
        ratios=["ae"],
        confidence_level=0.95,
    )
    summary_df = summary_df.sort_values("year")
    summary_process_df = summary_process_df.sort_values("year")

    # calculate expected ratios, mortality is 10% so exposure is expected / 0.10
    check_ae = actuals / expecteds
    check_ao = actuals / (expecteds / 0.10)

    # calculate expected variance
    # total_variance = process_variance * A/E + sigma^2 * (expected * A/E)^2
    ae_total = sigma_dict_phi["ae_total"]
    sigma = sigma_dict_phi["sigma"]
    check_variance = variances * ae_total + sigma**2 * (expecteds * ae_total) ** 2

    # confidence intervals are around an A/E of 1.0
    check_margin = 1.96 * np.sqrt(check_variance) / expecteds
    check_margin_process = 1.96 * np.sqrt(variances) / expecteds

    assert summary_df["year"].tolist() == list(range(2010, 2020))
    assert np.allclose(summary_df["actual_cnt"], actuals)
    assert np.allclose(summary_df["expected_base_cnt"], expecteds)
    assert np.allclose(summary_df["ae_base_cnt"], check_ae)
    assert np.allclose(summary_df["ao_cnt"], check_ao)

    # with component variance
    assert np.allclose(summary_df["variance_base_cnt"], check_variance)
    assert np.allclose(summary_df["ci_lower_ae_base_cnt"], 1 - check_margin)
    assert np.allclose(summary_df["ci_upper_ae_base_cnt"], 1 + check_margin)

    # without component variance, only the process variance is used
    assert np.allclose(summary_process_df["variance_base_cnt"], variances)
    assert np.allclose(
        summary_process_df["ci_lower_ae_base_cnt"], 1 - check_margin_process
    )
    assert np.allclose(
        summary_process_df["ci_upper_ae_base_cnt"], 1 + check_margin_process
    )


def test_calc_moments() -> None:
    """Tests the moments of a binomial distribution."""
    # create test dataframe
    columns = ["rate", "exposure", "amount"]
    rows = [
        # rate, exposure, amount
        (0.10, 1.0, 100.0),
        (0.20, 0.5, 200.0),
        (0.30, 1.0, 50.0),
    ]
    test_df = pd.DataFrame(rows, columns=columns)

    # calculate moments
    moments_cnt_df = experience.calc_moments(
        seriatim_df=test_df.copy(),
        rate_col="rate",
        exposure_col="exposure",
    )
    moments_amt_df = experience.calc_moments(
        seriatim_df=test_df.copy(),
        rate_col="rate",
        exposure_col="exposure",
        amount_col="amount",
        sffx="amt",
    )

    # mean = amount * exposure * rate
    check_amt_mean = [
        100 * 1.0 * 0.10,
        200 * 0.5 * 0.20,
        50 * 1.0 * 0.30,
    ]
    # variance = amount^2 * exposure * rate * (1 - rate)
    check_amt_variance = [
        100**2 * 1.0 * 0.10 * 0.90,
        200**2 * 0.5 * 0.20 * 0.80,
        50**2 * 1.0 * 0.30 * 0.70,
    ]
    # third central moment = amount^3 * exposure * rate * (1 - rate) * (1 - 2 * rate)
    check_amt_third = [
        100**3 * 1.0 * 0.10 * 0.90 * 0.80,
        200**3 * 0.5 * 0.20 * 0.80 * 0.60,
        50**3 * 1.0 * 0.30 * 0.70 * 0.40,
    ]

    # combine the moments
    variance = moments_amt_df["moment_amt_2_p1"] - moments_amt_df["moment_amt_2_p2"]
    third = (
        moments_amt_df["moment_amt_3_p1"]
        - 3 * moments_amt_df["moment_amt_3_p2"]
        + 2 * moments_amt_df["moment_amt_3_p3"]
    )

    # count checks
    assert np.allclose(moments_cnt_df["moment_1"], [0.10, 0.10, 0.30])
    assert np.allclose(moments_cnt_df["moment_2_p2"], [0.01, 0.02, 0.09])
    assert np.allclose(moments_cnt_df["moment_3_p3"], [0.001, 0.004, 0.027])

    # amount checks
    assert np.allclose(moments_amt_df["moment_amt_1"], check_amt_mean)
    assert np.allclose(variance, check_amt_variance)
    assert np.allclose(third, check_amt_third)


def test_calc_qx_exp_ae() -> None:
    """Tests the rate, expected, and A/E from the model predictions."""
    # create test dataframe
    columns = ["exposure", "actual"]
    rows = [
        # exposure, actual
        (100.0, 12.0),
        (200.0, 30.0),
        (0.0, 0.0),  # no exposure
        (50.0, 1.0),  # prediction is 0
    ]
    test_df = pd.DataFrame(rows, columns=columns)
    predictions = pd.Series([0.10, 0.20, 0.10, 0.0])

    # calculate qx, expected, and ae
    model_df = experience.calc_qx_exp_ae(
        model_data=test_df,
        predictions=predictions,
        model_name="glm",
        exposure_col="exposure",
        actual_col="actual",
    )

    # A/E is 0 with no exposure and missing when the expected is 0
    check_exp = [10.0, 40.0, 0.0, 0.0]
    check_ae = [1.2, 0.75, np.nan, np.nan]

    assert np.allclose(model_df["qx_glm"], predictions)
    assert np.allclose(model_df["exp_glm"], check_exp)
    assert np.allclose(model_df["ae_glm"], check_ae, equal_nan=True)
