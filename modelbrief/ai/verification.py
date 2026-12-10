"""Conservative verification of explicitly formatted AI metric claims.

Only standalone split.metric = number claims are checked. A verified number
never establishes the truth of surrounding prose or causal interpretations.
"""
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
_FRACTIONS = {"accuracy", "balanced_accuracy", "precision_weighted", "recall_weighted",
              "f1_weighted", "roc_auc", "iou", "dice"}
_COUNTS = {"samples"}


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
            record["reason"] = "Not a standalone, supported split.metric = number claim"
            records.append(record)
            continue
        split, metric = match.group("split").lower(), match.group("metric").lower()
        record["evidence"] = f"MODEL PERFORMANCE.{split}.{metric}"
        split_metrics = performance.get(split, {}) if split in _SPLITS else {}
        expected = split_metrics.get(metric)
        if (isinstance(expected, bool) or not isinstance(expected, Real)
                or not math.isfinite(expected)):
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
    return {
        "scope": ("Only standalone numeric explanation claims are checked. "
                  "Other text and recommendations are unverified."),
        "summary": {status: sum(r["status"] == status for r in records)
                    for status in ("verified", "contradicted", "unverifiable")},
        **{f"finding_{i}": r for i, r in enumerate(records, 1)},
    }
