"""Validating module."""

from __future__ import annotations

import ast
import operator
import os
from typing import Any

import pandas as pd
import polars as pl
import yaml

from morai.utils import custom_logger, helpers

logger = custom_logger.setup_logging(__name__)

_MAX_CHECK_AST_NODES = 500

_CHECK_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_CHECK_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.Invert: operator.invert,
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_CHECK_CMP_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_SAFE_POLARS_EXPR_METHODS: set[str] = {
    "abs",
    "clip",
    "count",
    "fill_nan",
    "fill_null",
    "is_between",
    "is_finite",
    "is_in",
    "is_infinite",
    "is_nan",
    "is_not_nan",
    "is_not_null",
    "is_null",
    "len",
    "max",
    "mean",
    "min",
    "n_unique",
    "round",
    "sum",
}

_SAFE_POLARS_STR_METHODS: set[str] = {
    "contains",
    "ends_with",
    "len_chars",
    "starts_with",
    "strip_chars",
    "to_lowercase",
    "to_uppercase",
}

_SAFE_POLARS_DT_METHODS: set[str] = {
    "day",
    "month",
    "year",
}


def _eval_check_call(node: ast.Call) -> Any:
    """Evaluate an allowlisted pl.col, pl.lit, or pl.Expr method call."""
    if not isinstance(node.func, ast.Attribute):
        raise ValueError(
            "Only pl.col, pl.lit, and allowlisted Expr methods are permitted."
        )
    method_name = node.func.attr
    args = [_eval_check_node(arg) for arg in node.args]
    kwargs: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:
            raise ValueError("Keyword unpacking (**kwargs) is not allowed.")
        kwargs[kw.arg] = _eval_check_node(kw.value)

    # pl.col(...) or pl.lit(...)
    if isinstance(node.func.value, ast.Name) and node.func.value.id == "pl":
        if method_name == "col":
            if len(args) != 1 or kwargs or not isinstance(args[0], str):
                raise ValueError("pl.col() requires a single string column name.")
            return pl.col(args[0])
        if method_name == "lit":
            if len(args) != 1 or kwargs:
                raise ValueError("pl.lit() requires a single literal argument.")
            return pl.lit(args[0])
        raise ValueError(f"Disallowed polars function in check: pl.{method_name}")

    # expr.str.<method>(...) or expr.dt.<method>(...)
    if isinstance(node.func.value, ast.Attribute) and node.func.value.attr in {
        "str",
        "dt",
    }:
        namespace = node.func.value.attr
        base_expr = _eval_check_node(node.func.value.value)
        if not isinstance(base_expr, pl.Expr):
            raise ValueError(f"Namespace '.{namespace}' requires a Polars Expr.")
        allowed = (
            _SAFE_POLARS_STR_METHODS
            if namespace == "str"
            else _SAFE_POLARS_DT_METHODS
        )
        if method_name not in allowed:
            raise ValueError(
                f"Disallowed Polars .{namespace} method: {method_name!r}"
            )
        return getattr(getattr(base_expr, namespace), method_name)(*args, **kwargs)

    # expr.<method>(...)
    target = _eval_check_node(node.func.value)
    if isinstance(target, pl.Expr) and method_name in _SAFE_POLARS_EXPR_METHODS:
        return getattr(target, method_name)(*args, **kwargs)

    raise ValueError(f"Disallowed method call in check: {method_name!r}")


def _eval_check_node(node: ast.AST) -> Any:
    """Safely evaluate a restricted AST node into a Polars expression."""
    result: Any
    if isinstance(node, ast.Expression):
        result = _eval_check_node(node.body)
    elif isinstance(node, ast.Constant):
        if not (isinstance(node.value, (int, float, str, bool)) or node.value is None):
            raise ValueError(
                f"Unsupported literal in check expression: {node.value!r}"
            )
        result = node.value
    elif isinstance(node, ast.List):
        result = [_eval_check_node(elt) for elt in node.elts]
    elif isinstance(node, ast.Tuple):
        result = tuple(_eval_check_node(elt) for elt in node.elts)
    elif isinstance(node, ast.UnaryOp):
        unary_fn = _CHECK_UNARY_OPS.get(type(node.op))
        if unary_fn is None:
            raise ValueError(
                f"Unsupported unary operator in check: {type(node.op).__name__}"
            )
        result = unary_fn(_eval_check_node(node.operand))
    elif isinstance(node, ast.BinOp):
        bin_fn = _CHECK_BIN_OPS.get(type(node.op))
        if bin_fn is None:
            raise ValueError(
                f"Unsupported binary operator in check: {type(node.op).__name__}"
            )
        result = bin_fn(_eval_check_node(node.left), _eval_check_node(node.right))
    elif isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ValueError("Chained comparisons are not supported in check logic.")
        cmp_fn = _CHECK_CMP_OPS.get(type(node.ops[0]))
        if cmp_fn is None:
            raise ValueError(
                f"Unsupported comparison operator: {type(node.ops[0]).__name__}"
            )
        result = cmp_fn(
            _eval_check_node(node.left), _eval_check_node(node.comparators[0])
        )
    elif isinstance(node, ast.Call):
        result = _eval_check_call(node)
    else:
        raise ValueError(
            f"Unsupported syntax in check expression: {type(node).__name__}"
        )

    return result


def _parse_check_expr(check_logic_str: str) -> pl.Expr:
    """
    Safely parse a Polars check expression string without ``eval()``.

    Parameters
    ----------
    check_logic_str : str
        A Polars boolean expression string (e.g. ``pl.col('age') < 0``).

    Returns
    -------
    expr : pl.Expr
        The parsed Polars expression.

    """
    if not isinstance(check_logic_str, str) or not check_logic_str.strip():
        raise ValueError("Check expression must be a non-empty string.")
    try:
        tree = ast.parse(check_logic_str.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(
            f"Syntax error in check expression: {check_logic_str!r}"
        ) from e

    if sum(1 for _ in ast.walk(tree)) > _MAX_CHECK_AST_NODES:
        raise ValueError("Check expression exceeds maximum allowed complexity.")

    expr = _eval_check_node(tree)
    if not isinstance(expr, pl.Expr):
        raise ValueError("Check expression must evaluate to a Polars Expr.")
    return expr


def get_checks(checks_path: str | None = None) -> dict[str, Any]:
    """
    Get the checks from the checks_path.

    Parameters
    ----------
    checks_path : str
        The path to the checks file.

    Returns
    -------
    check_dict : dict
        The checks as a dictionary.

    """
    if checks_path is None:
        checks_path = os.path.join(helpers.ROOT_PATH, "files", "checks", "checks.yaml")
    try:
        with open(checks_path, "r") as file:
            logger.info(f"Loading checks from {checks_path}.")
            check_dict = yaml.safe_load(file)
            check_dict = _replace_newlines_in_dict(check_dict, "\n", " ")
    except FileNotFoundError:
        logger.error(f"Config file not found at: {checks_path}")
        raise

    total_checks = len(check_dict)
    logger.info(f"Loaded {total_checks} checks.")

    return check_dict


def run_checks(
    lzdf: pl.LazyFrame, check_dict: dict[str, Any] | None = None
) -> pd.DataFrame:
    """
    Run checks defined in check_dict on the dataframe df.

    The checks should be written in a way that they evaluate True if check fails.

    For instance, if you want to make sure that a circle is round, you would write a
    check: `circle != round`, to see how many circles are not round.

    Parameters
    ----------
    lzdf : pl.LazyFrame
        The LazyFrame to validate.
    check_dict : dict, optional (default=None)
        A dictionary of checks to run on the DataFrame.

    Returns
    -------
    check_output : pd.DataFrame
        The results of the checks.

    """
    # check to make sure lzdf is a LazyFrame
    if not isinstance(lzdf, pl.LazyFrame):
        raise TypeError(f"lzdf must be a LazyFrame, not {type(lzdf)}")

    # get the checks
    if check_dict is None:
        check_dict = get_checks()
    else:
        if not isinstance(check_dict, dict):
            raise TypeError(f"check_dict must be a dictionary, not {type(check_dict)}")
        logger.info("Using check_dict passed to function.")

    # get the total rows
    total_rows = lzdf.select(pl.len()).collect().item()

    # run the checks
    total_checks = len(check_dict)
    logger.info(f"Running {total_checks} checks")
    check_output = {}
    for idx, (check_name, check_logic_str) in enumerate(check_dict.items(), start=1):
        # add a running total of the checks in logger
        print(f"Running check {idx} of {total_checks}...", end="\r")
        try:
            check_logic = _parse_check_expr(check_logic_str)
            result = lzdf.filter(check_logic).collect().height
            check_output[check_name] = result
        except Exception as e:
            logger.error(f"Error evaluating check '{check_name}': {e}")
            check_output[check_name] = None
    print(f"Completed checks {idx} of {total_checks}...")
    logger.info(f"Completed {total_checks} checks")

    # create a dataframe of the check results
    check_output = pd.DataFrame(
        list(check_output.items()), columns=["checks", "result"]
    )
    check_output["percent"] = (
        check_output["result"] / total_rows if total_rows else None
    )

    return check_output


def view_single_check(
    lzdf: pl.LazyFrame, check_dict: dict[str, Any], check_name: str, limit: int = 10
) -> pd.DataFrame:
    """
    View the results of a specific check.

    Parameters
    ----------
    lzdf : pl.LazyFrame
        The LazyFrame to validate.
    check_dict : dict
        A dictionary of checks to run on the DataFrame.
    check_name : str
        The name of the check to view.
    limit : int, optional (default=10)
        The number of rows to return.

    Returns
    -------
    single_check : pd.DataFrame
        The results of the checks.

    """
    if check_name not in check_dict:
        raise ValueError(f"Check '{check_name}' not found in check_dict")
    check_logic_str = check_dict[check_name]
    check_logic = _parse_check_expr(check_logic_str)
    single_check = lzdf.filter(check_logic).limit(limit).collect()
    return single_check


def _replace_newlines_in_dict(
    d: dict[str, str | dict[str, Any]], old: str, new: str
) -> dict[str, str | dict[str, Any]]:
    """
    Recursively replace newline characters in all string values of a dictionary.

    This is useful for yaml files that have multiline strings.

    Parameters
    ----------
    d : dict
        The dictionary to update.
    old : str
        The string to replace.
    new : str
        The string to replace with.

    Returns
    -------
    d : dict
        The updated dictionary.

    """
    for k, v in d.items():
        if isinstance(v, str):
            d[k] = v.replace(old, new)
        elif isinstance(v, dict):
            d[k] = _replace_newlines_in_dict(v, old, new)
        elif isinstance(v, list):
            d[k] = [
                _replace_newlines_in_dict(item, old, new)
                if isinstance(item, dict)
                else item
                for item in v
            ]
    return d
