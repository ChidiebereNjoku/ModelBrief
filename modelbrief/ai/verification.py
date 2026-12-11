"""Conservative verification of explicitly formatted AI metric claims.

Only standalone split.metric = number claims are checked. A verified number
never establishes the truth of surrounding prose or causal interpretations.
"""
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from numbers import Real
import math
import re

_CLAIM = re.compile(
    r"^\s*(?:-\s+)?(?P<split>[a-z_]+)\.(?P<metric>[a-z][a-z0-9_]*)"
    r"\s*=\s*(?P<value>[+-]?(?:\d{1,18}(?:\.\d{1,12})?|\.\d{1,12}))\s*(?P<percent>%)?\s*$",
    re.IGNORECASE,
)
_SPLITS = {"train", "validation", "test"}
# Metrics bounded in [0, 1] that may be written as percentages. Includes the
# averaging variants of precision, recall and F1, not only the weighted ones
# ModelBrief currently reports. Metrics that can be negative (r2,
# explained_variance, silhouette) or are already percentages (mape, smape) are
# deliberately excluded.
_FRACTIONS = {"accuracy", "balanced_accuracy", "roc_auc", "average_precision",
              "iou", "mean_iou", "dice"} | {
    f"{metric}{suffix}" for metric in ("precision", "recall", "f1")
    for suffix in ("", "_weighted", "_macro", "_micro", "_binary", "_samples")}
_COUNTS = {"samples"}
# A standalone number, not a digit inside an identifier such as r2 or f1_weighted.
_NUMBER = re.compile(r"(?<![^\W\d])[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)")
# A split.metric = ... assignment is a numerical claim even when its value is malformed.
_ASSIGNMENT = re.compile(r"[a-z_]+\.[a-z][a-z0-9_]*\s*=", re.IGNORECASE)
_STATUSES = ("verified", "contradicted", "unverifiable")


def _is_finite_scalar(value):
    """True for a real, non-bool, finite number; never raises (e.g. 10**400)."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError, ValueError):
        return False


def verify_insights(text, performance):
    """Return per-line evidence, not a blanket truth rating for the explanation."""
    records = []
    lines = text.splitlines() if isinstance(text, str) else []
    for line in lines:
        if not line.strip():
            continue
        record = {"claim": line.strip(), "status": "unverifiable"}
        match = _CLAIM.fullmatch(line)
        if match is None:
            if _NUMBER.search(line) is None and _ASSIGNMENT.search(line) is None:
                # No number to check: a qualitative observation, kept out of the
                # verification statistics rather than counted as unverifiable.
                record.update(status="qualitative",
                              reason="Qualitative observation; contains no numerical claim")
            else:
                record["reason"] = "Not a standalone, supported split.metric = number claim"
            records.append(record)
            continue
        split, metric = match.group("split").lower(), match.group("metric").lower()
        record["evidence"] = f"MODEL PERFORMANCE.{split}.{metric}"
        split_metrics = performance.get(split) if isinstance(performance, Mapping) else None
        expected = split_metrics.get(metric) if isinstance(split_metrics, Mapping) else None
        if split not in _SPLITS:
            record["reason"] = "Unsupported split"
        elif not isinstance(performance, Mapping):
            record["reason"] = "MODEL PERFORMANCE is missing or malformed"
        elif not isinstance(split_metrics, Mapping):
            record["reason"] = f"Metrics for the {split} split are missing or malformed"
        elif not _is_finite_scalar(expected):
            record["reason"] = "Missing or non-finite scalar metric"
        elif match.group("percent") and metric not in _FRACTIONS:
            record["reason"] = "Percent notation is not supported for this metric"
        else:
            try:
                raw = Decimal(match.group("value"))
                percent = bool(match.group("percent"))
                scale = Decimal(100) if percent else Decimal(1)
                claimed = raw / scale
                actual = Decimal(str(expected))
                # Half a unit of displayed precision, capped at 0.005 metric units.
                # Integer counts must match exactly. Never use a broad relative tolerance.
                tolerance = (Decimal(0) if metric in _COUNTS else
                             min(Decimal("0.005"), Decimal(1).scaleb(raw.as_tuple().exponent)
                                 / (2 * scale)))
                # Tiny float conversion noise is allowed only for non-count values.
                if metric not in _COUNTS:
                    tolerance += Decimal("0.000000000001")
                record.update(claimed=float(claimed), actual=float(actual),
                              tolerance=float(tolerance),
                              status="verified" if abs(actual - claimed) <= tolerance else "contradicted")
            except (InvalidOperation, ValueError, OverflowError):
                record["reason"] = "Numeric conversion failed"
        records.append(record)
    if not records:
        records.append({"claim": "", "status": "unverifiable", "reason": "No nonempty text findings"})
    return records


def verification_section(text, performance):
    records = verify_insights(text, performance)
    claims = [r for r in records if r["status"] in _STATUSES]
    return {
        "scope": ("Only standalone numeric explanation claims are checked. Qualitative "
                  "observations are counted separately and excluded from the summary. "
                  "Recommendations are not verified."),
        "summary": {status: sum(r["status"] == status for r in claims) for status in _STATUSES},
        "qualitative_observations": sum(r["status"] == "qualitative" for r in records),
        **{f"finding_{i}": r for i, r in enumerate(claims, 1)},
    }
