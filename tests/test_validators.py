"""Tests the validators."""

import pandas as pd
import polars as pl
import pytest

from morai.experience import validators
from morai.utils import helpers

test_validators_path = (
    helpers.ROOT_PATH / "tests" / "files" / "experience" / "validators"
)
lzdf = pl.scan_csv(test_validators_path / "shapes.csv")


def test_get_checks() -> None:
    """Tests the get checks function."""
    check_dict = validators.get_checks(
        checks_path=test_validators_path / "test_checks.yaml"
    )
    assert isinstance(check_dict, dict), "Check dict should be a dictionary"
    assert len(check_dict) == 2, "Check dict should have 2 checks"


def test_run_checks() -> None:
    """Tests the run checks function."""
    check_dict = validators.get_checks(
        checks_path=test_validators_path / "test_checks.yaml"
    )
    check_output = validators.run_checks(lzdf=lzdf, check_dict=check_dict)
    assert isinstance(check_output, pd.DataFrame), "Check output should be a DataFrame"
    assert len(check_output) == 2, "Check output should have 2 checks"
    assert (
        check_output.loc[check_output["checks"] == "logic_circle", "percent"].iloc[0]
        == 0
    ), "Check output should have 0 percent as all circles have 0 sides"
    assert (
        check_output.loc[check_output["checks"] == "limit_id", "result"].iloc[0] == 1
    ), "Check should show 1 failure the triangle since it has id of 3"


def test_single_check() -> None:
    """Tests the single check function."""
    check_dict = validators.get_checks(
        checks_path=test_validators_path / "test_checks.yaml"
    )
    single_check = validators.view_single_check(
        lzdf=lzdf, check_dict=check_dict, check_name="limit_id"
    )
    assert single_check.shape == (1, 3)


def test_replace_newlines_in_dict() -> None:
    """Tests the replace newlines in dict function."""
    data = {
        "a": "new\nline",
        "b": {"b1": "new\nline", "b2": ["line1", {"b21": "new\nline"}]},
    }
    expected = {
        "a": "new line",
        "b": {"b1": "new line", "b2": ["line1", {"b21": "new line"}]},
    }
    result = validators._replace_newlines_in_dict(data, old="\n", new=" ")
    assert result == expected


def test_repo_checks_yaml_parses_safely() -> None:
    """All default repository checks in files/checks/checks.yaml must parse."""
    checks = validators.get_checks()
    assert len(checks) > 0
    for check_name, check_expr in checks.items():
        parsed = validators._parse_check_expr(check_expr)
        assert isinstance(parsed, pl.Expr), f"Check '{check_name}' did not parse"


def test_parse_check_expr_supports_expr_methods() -> None:
    """Allowlisted Polars Expr methods (is_in, is_null, str.*) work in checks."""
    check_dict = {
        "in_shapes": "pl.col('shape').is_in(['circle'])",
        "str_starts": "pl.col('shape').str.starts_with('tri')",
    }
    output = validators.run_checks(lzdf=lzdf, check_dict=check_dict)
    assert output.loc[output["checks"] == "in_shapes", "result"].iloc[0] == 1
    assert output.loc[output["checks"] == "str_starts", "result"].iloc[0] == 1


def test_checks_block_unsafe_expressions() -> None:
    """Malicious check expressions must be rejected without executing code."""
    unsafe_checks = [
        "__import__('os').system('echo pwned')",
        "open('README.md').read()",
        "pl.read_csv('README.md')",
        "(1).__class__.__mro__",
        "(lambda: pl.col('id') > 0)()",
        "exec('import os')",
    ]
    for bad_expr in unsafe_checks:
        with pytest.raises(ValueError):
            validators._parse_check_expr(bad_expr)
        with pytest.raises(ValueError):
            validators.view_single_check(
                lzdf=lzdf, check_dict={"bad": bad_expr}, check_name="bad"
            )

    # run_checks catches evaluation errors per check and records None
    out = validators.run_checks(lzdf=lzdf, check_dict={"bad": unsafe_checks[0]})
    assert pd.isna(out.loc[out["checks"] == "bad", "result"].iloc[0])
