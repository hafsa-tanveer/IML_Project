"""Input validation for one observation entered in the app."""
from __future__ import annotations

import math

import pandas as pd

from src.features import feature_names, feature_specs


def validate_row(values: dict) -> tuple[pd.DataFrame | None, list[str]]:
    """Check one observation against schema.json.

    Returns (one-row DataFrame in schema order, []) if valid,
    or (None, [error messages]) if not.
    """
    errors: list[str] = []
    clean: dict = {}
    for spec in feature_specs():
        name, label = spec["name"], spec.get("label", spec["name"])
        if name not in values or values[name] is None or values[name] == "":
            errors.append(f"{label}: a value is required.")
            continue
        v = values[name]
        if spec["type"] == "categorical":
            if v not in spec["categories"]:
                errors.append(f"{label}: '{v}' is not one of {spec['categories']}.")
                continue
            clean[name] = v
        else:
            try:
                num = float(v)
            except (TypeError, ValueError):
                errors.append(f"{label}: must be a number.")
                continue
            if math.isnan(num) or math.isinf(num):
                errors.append(f"{label}: must be a finite number.")
                continue
            if spec["type"] == "integer" and not num.is_integer():
                errors.append(f"{label}: must be a whole number.")
                continue
            if not spec["min"] <= num <= spec["max"]:
                errors.append(f"{label}: must be between {spec['min']} and {spec['max']}.")
                continue
            clean[name] = int(num) if spec["type"] == "integer" else num
    unknown = set(values) - set(feature_names())
    if unknown:
        errors.append(f"Unexpected fields: {sorted(unknown)}.")
    if errors:
        return None, errors
    return pd.DataFrame([clean])[feature_names()], []
