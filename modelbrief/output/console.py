import json

WIDTH = 72
TOP_FEATURES = 5


class ConsoleReport(str):
    def _repr_pretty_(self, p, cycle):
        p.text(str(self))


def _bullets(title, items):
    return ["", title, *["- " + x for x in items]] if items else []


def _format_number(value):
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def _is_metric(value):
    # bool is an int subclass; flags such as predictions_generated are not metrics.
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _performance_lines(performance):
    """One row per metric, one column per split. Matrices and nested values are left to the detail view."""
    splits = list(performance)
    names = []
    for split in performance.values():
        names += [k for k, v in split.items() if _is_metric(v) and k not in names]
    if not names:
        return []
    label = max(len(n) for n in names) + 2
    lines = [" " * label + "".join(f"{s:>12}" for s in splits)]
    for name in names:
        row = "".join(f"{_format_number(performance[s].get(name, '-')):>12}" for s in splits)
        lines.append(f"{name:<{label}}{row}")
    return lines


def _feature_lines(content):
    """Ranking rows are (name, importance) pairs from the adapter; anything else is printed as is."""
    top = (content.get("ranking") or [])[:TOP_FEATURES]
    pairs = [r for r in top if isinstance(r, (list, tuple)) and len(r) == 2]
    if len(pairs) != len(top):
        return [f"{i}. {r}" for i, r in enumerate(top, 1)]
    width = max((len(str(name)) for name, _ in pairs), default=0)
    return [f"{i}. {name!s:<{width}}  {_format_number(value)}" for i, (name, value) in enumerate(pairs, 1)]


def render_summary(result):
    task = result.metadata.get("task", "unknown")
    lines = ["=" * WIDTH, f"MODELBRIEF SUMMARY  (task: {task})", "=" * WIDTH]
    lines += _bullets("WARNINGS", result.warnings)

    performance = result.section("MODEL PERFORMANCE")
    perf_lines = _performance_lines(performance.content) if performance else []
    if perf_lines:
        lines += ["", "METRICS PER SPLIT", *perf_lines]

    features = result.section("FEATURE IMPORTANCE")
    feature_lines = _feature_lines(features.content) if features else []
    if feature_lines:
        lines += ["", f"TOP {len(feature_lines)} FEATURES", *feature_lines]

    lines += _bullets("RECOMMENDATIONS", result.recommendations)
    return lines


def render_console(result, detail=True):
    """Summary first (warnings, metrics per split, top features), full sections after."""
    lines = render_summary(result)
    if detail:
        lines += ["", "=" * WIDTH, "MODELBRIEF REPORT", "=" * WIDTH]
        for s in result.sections:
            lines += ["", s.title.upper(), "-" * len(s.title), json.dumps(s.content, indent=2, default=str)]
            if s.narrative:
                lines.append(s.narrative)
    return ConsoleReport("\n".join(lines))
