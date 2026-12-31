"""Pure formatters for the public RMFKT report and console."""
import csv
from io import StringIO
import json
import math


_NAMES = {"eda": "EDA", "eedi": "Eedi", "ednet_kt3": "EdNet-KT3", "ednet_kt4": "EdNet-KT4"}
_CORE = ("nll", "marg", "auc", "macro_auc", "acc", "f1", "rmse", "brier", "ece", "dep", "gain")
_SHORT = ("nll", "auc", "gain")


def _number(value, spec=".5f"):
    if not math.isfinite(value):
        raise ValueError("non-finite report value")
    return format(value, spec)


def _inline(value, key=None):
    """Keep decimal precision in JSON numbers, without converting them to strings."""
    if isinstance(value, dict):
        pairs = (f"{json.dumps(k)}: {_inline(v, k)}" for k, v in value.items())
        return "{" + ", ".join(pairs) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_inline(v) for v in value) + "]"
    if key == "sec" and value is not None:
        return _number(value, ".2f")
    if isinstance(value, float):
        return _number(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False)
