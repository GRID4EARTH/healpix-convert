"""
Formulas of the ERA5 HK27 variable table, evaluated on source fields.

A formula (``formula`` in :mod:`healpix_convert.settings.era5_hk27`) is
``name = expression; ...; expression``. Only numbers, the names of its sources,
the table constants (``G0``, ``RD``, ``RV``, ``RHO_WATER``), the pressure of the
level ``p`` (Pa, on pressure levels) and the functions below are known; the
expression is walked node by node, never passed to ``eval``.

The fields are arrays on the source grid: the formula is evaluated before
resampling.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from healpix_convert.settings import era5_hk27 as hk


def esat_water(t: np.ndarray) -> np.ndarray:
    """Saturation vapour pressure over water (Pa) at temperature ``t`` (K):
    Tetens formula with the IFS constants (IFS documentation, part IV, 7.2.1)."""
    return 611.21 * np.exp(17.502 * (t - 273.16) / (t - 32.19))


FUNCTIONS: dict[str, Callable[..., Any]] = {
    "minimum": np.minimum,
    "maximum": np.maximum,
    "esat_water": esat_water,
}
CONSTANTS: dict[str, float] = {
    "G0": hk.G0,
    "RD": hk.RD,
    "RV": hk.RV,
    "RHO_WATER": hk.RHO_WATER,
}
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}

assert set(FUNCTIONS) | set(CONSTANTS) | {"p"} == hk.FORMULA_NAMES


def evaluate(
    formula: str,
    fields: Mapping[str, Any],
    p: float | None = None,
) -> Any:
    """The value of ``formula`` for the source ``fields`` (``{name: array}``).

    ``p`` is the pressure of the level in Pa, for formulas on pressure levels.
    Raises ``ValueError`` for a name that is not known or a construct that is
    not allowed.
    """
    hk.formula_names(formula)  # refuses anything but arithmetic, calls, names
    names: dict[str, Any] = {**CONSTANTS, **fields}
    if p is not None:
        names["p"] = p
    parts = [part.strip() for part in formula.split(";")]
    for part in parts[:-1]:
        target, expression = part.split("=", 1)
        names[target.strip()] = _value(
            ast.parse(expression.strip(), mode="eval"), names
        )
    return _value(ast.parse(parts[-1], mode="eval"), names)


def _value(node: ast.AST, names: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _value(node.body, names)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise ValueError(f"unknown name {node.id!r} in a formula")
        return names[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](
            _value(node.left, names), _value(node.right, names)
        )
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_value(node.operand, names))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in FUNCTIONS
        and not node.keywords
    ):
        return FUNCTIONS[node.func.id](*(_value(a, names) for a in node.args))
    raise ValueError(f"{ast.dump(node)} is not allowed in a formula")
