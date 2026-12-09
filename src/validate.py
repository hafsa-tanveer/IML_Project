"""Input validation for one observation, against the final artifacts/schema.json.

Schema format (written by src/train.py):
  {"name": ..., "type": "number",   "min": ..., "max": ..., "default": ...}
  {"name": ..., "type": "category", "allowed": [...],     "default": ...}
Category values are text, including the ID columns ("1", not 1).
"""
from __future__ import annotations

import math

import pandas as pd

from src.labels import feature_label
from src.model_io import load_schema


def default_values(schema: dict | None = None) -> dict:
    schema = schema or load_schema()
    return {f["name"]: f["default"] for f in schema["features"]}


def validate_row(values: dict, schema: dict | None = None) -> tuple[pd.DataFrame | None, list[str]]:
    """Return (one-row DataFrame in model column order, []) if valid, else (None, error messages)."""
    schema = schema or load_schema()
    errors: list[str] = []
    clean: dict = {}

    for spec in schema["features"]:
        name = spec["name"]
        label = feature_label(name)
        v = values.get(name)
        if v is None or (isinstance(v, str) and v.strip() == ""):
            errors.append(f"{label}: a value is required.")
            continue

        if spec["type"] == "category":
            v = str(v)
            if v not in spec["allowed"]:
                errors.append(f"{label}: '{v}' is not an allowed value.")
                continue
            clean[name] = v

        elif spec["type"] == "number":
            try:
                num = float(v)
            except (TypeError, ValueError):
                errors.append(f"{label}: must be a number.")
                continue
            if not math.isfinite(num):
                errors.append(f"{label}: must be a finite number.")
                continue
            if not num.is_integer():
                errors.append(f"{label}: must be a whole number (it is a count).")
                continue
            if not spec["min"] <= num <= spec["max"]:
                errors.append(f"{label}: must be between {spec['min']} and {spec['max']}.")
                continue
            clean[name] = int(num)

        else:
            errors.append(f"{label}: unknown type '{spec['type']}' in schema.json.")

    unknown = set(values) - {f["name"] for f in schema["features"]}
    if unknown:
        errors.append(f"Unexpected fields: {sorted(unknown)}.")
    if errors:
        return None, errors
    return pd.DataFrame([clean])[schema["feature_order"]], []
