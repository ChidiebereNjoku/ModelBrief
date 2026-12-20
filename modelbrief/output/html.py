import html
from collections import Counter
from importlib.resources import files
from pathlib import Path

from .content import METRIC_HELP, PERFORMANCE_NOTE, feature_importance_note, misclassification_rate
from .content import same_data as _same_data
from .content import valid_feature_ranking as _valid_ranking
from .labels import display_name as _name
from .matrix import render_matrix


def _text(value):
    return html.escape(str(value), quote=True)


def _ambiguous_labels(values):
    counts = Counter(_name(value) for value in values)
    return {name for name, count in counts.items() if count > 1}


def _display(value, ambiguous):
    name = _name(value)
    return f"{name} ({value})" if name in ambiguous else name


def _label(value, ambiguous=()):
    return f'<span title="{_text(value)}">{_text(_display(value, ambiguous))}</span>'


def _value(value):
    if isinstance(value, dict):
        if not value:
            return '<span class="muted">Empty object</span>'
        ambiguous = _ambiguous_labels(value)
        rows = "".join(
            f'<tr><th scope="row">{_label(key, ambiguous)}</th><td>{_value(item)}</td></tr>'
            for key, item in value.items()
        )
        return f'<div class="table-wrap"><table class="nested-table"><tbody>{rows}</tbody></table></div>'
    if isinstance(value, (list, tuple)):
        if not value:
            return '<span class="muted">Empty list</span>'
        if all(isinstance(item, dict) for item in value):
            columns = list(dict.fromkeys(key for item in value for key in item))
            ambiguous = _ambiguous_labels(columns)
            headings = "".join(f'<th scope="col">{_label(key, ambiguous)}</th>' for key in columns)
            rows = "".join(
                "<tr>" + "".join(
                    f'<td>{_value(item[key]) if key in item else "—"}</td>' for key in columns
                ) + "</tr>"
                for item in value
            )
            return f'<div class="table-wrap"><table><thead><tr>{headings}</tr></thead><tbody>{rows}</tbody></table></div>'
        if all(not isinstance(item, (dict, list, tuple)) for item in value):
            return '<span class="inline-list">' + ", ".join(_value(item) for item in value) + "</span>"
        return '<ol class="value-list">' + "".join(f"<li>{_value(item)}</li>" for item in value) + "</ol>"
    if value is None:
        return '<span class="muted">None</span>'
    if isinstance(value, float):
        return f'<span class="number">{_text(value)}</span>'
    if isinstance(value, str) and (
        value != value.strip() or "  " in value or any(char in value for char in "\n\r\t")
    ):
        return f'<span class="text-value">{_text(value)}</span>'
    return _text(value)


def _fields(content):
    ambiguous = _ambiguous_labels(content)
    rows = "".join(
        f'<tr><th scope="row">{_label(key, ambiguous)}</th><td>{_value(value)}</td></tr>'
        for key, value in content.items()
    )
    return f'<div class="table-wrap"><table><tbody>{rows}</tbody></table></div>'


def _dataset(content):
    if not content or not all(isinstance(split, dict) for split in content.values()):
        return _fields(content)
    keys = list(dict.fromkeys(
        key for split in content.values() for key in split
        if key != "available" or not isinstance(split[key], bool)
    ))
    ambiguous_keys = _ambiguous_labels(keys)
    ambiguous_splits = _ambiguous_labels(content)
    headings = "".join(
        f'<th scope="col">{_label(name, ambiguous_splits)}'
        + (' <span class="split-unavailable">Unavailable</span>' if split.get("available") is False else "")
        + (' <span>Available</span>' if split.get("available") is True else "")
        + "</th>"
        for name, split in content.items()
    )
    rows = "".join(
        f'<tr><th scope="row">{_label(key, ambiguous_keys)}</th>'
        + "".join(
            f'<td data-split="{_text(_display(name, ambiguous_splits) + (" · Unavailable" if split.get("available") is False else ""))}">'
            f'{_value(split[key]) if key in split else "—"}</td>'
            for name, split in content.items()
        ) + "</tr>"
        for key in keys
    )
    if not rows:
        rows = '<tr><td colspan="' + str(len(content) + 1) + '">No dataset details are available.</td></tr>'
    return ('<div class="table-wrap comparison-wrap"><table class="comparison-table">'
            f'<thead><tr><th scope="col">Dataset detail</th>{headings}</tr></thead><tbody>{rows}</tbody></table></div>')


def _matrix(value, labels=None):
    if not (isinstance(value, (list, tuple)) and value
            and all(isinstance(row, (list, tuple)) and len(row) == len(value) for row in value)):
        return None
    known_labels = isinstance(labels, (list, tuple)) and len(labels) == len(value)
    names = labels if known_labels else [f"Position {index + 1}" for index in range(len(value))]
    note = "" if known_labels else (
        '<p class="matrix-note">Class labels are unavailable; positions follow the matrix class order.</p>'
    )
    cells = [[_value(cell) for cell in row] for row in value]
    return render_matrix(names, cells) + note


def _performance(content, labels, section_index):
    if not content or not all(isinstance(split, dict) for split in content.values()):
        return _fields(content)
    matrices = {
        name: _matrix(split.get("confusion_matrix"), labels.get(name))
        for name, split in content.items()
    }
    metrics = list(dict.fromkeys(
        metric for name, split in content.items() for metric in split
        if metric != "confusion_matrix" or matrices[name] is None
    ))
    if not metrics and not any(matrices.values()):
        return f'<p class="section-description">{_text(PERFORMANCE_NOTE)}</p>' + _fields(content)
    ambiguous_metrics = _ambiguous_labels(metrics)
    ambiguous_splits = _ambiguous_labels(content)
    headings = "".join(f'<th scope="col">{_label(split, ambiguous_splits)}</th>' for split in content)
    rows = []
    detailed_rows = []
    for metric_index, metric in enumerate(metrics):
        values = {
            name: split[metric] for name, split in content.items()
            if metric in split and (metric != "confusion_matrix" or matrices[name] is None)
        }
        cells = "".join(
            f'<td data-split="{_text(_display(name, ambiguous_splits))}">'
            f'{_value(values[name]) if name in values else "—"}</td>'
            for name in content
        )
        target = detailed_rows if any(isinstance(value, (dict, list, tuple)) for value in values.values()) else rows
        definition = METRIC_HELP.get(metric)
        help_control = ""
        if definition:
            tooltip_id = f"metric-help-{section_index}-{metric_index}"
            help_control = (
                f' <button class="metric-info" type="button" aria-label="About {_text(_name(metric))}" '
                f'aria-describedby="{tooltip_id}">i</button>'
                f'<span id="{tooltip_id}" class="metric-tooltip" popover="manual" role="tooltip">'
                f'{_text(definition)}</span><noscript><span class="metric-nojs"> {_text(definition)}</span></noscript>'
            )
        target.append(f'<tr><th scope="row">{_label(metric, ambiguous_metrics)}{help_control}</th>{cells}</tr>')

    def comparison(table_rows):
        return (
            '<div class="comparison-wrap"><table class="comparison-table performance-table">'
            '<thead><tr><th scope="col">Metric</th>'
            f'{headings}</tr></thead><tbody>{"".join(table_rows)}</tbody></table></div>'
        )

    details = (
        f'<details class="subsection"><summary>Detailed metrics</summary>{comparison(detailed_rows)}</details>'
        if detailed_rows else ""
    )
    matrix_order = sorted(matrices, key=lambda name: {"test": 0, "validation": 1, "train": 2}.get(name, 3))
    matrix_html = "".join(
        f'<div class="matrix-panel"><h4>{_text(_display(name, ambiguous_splits))} split</h4>{matrices[name]}</div>'
        for name in matrix_order if matrices[name] is not None
    )
    if matrix_html:
        matrix_html = f'<div class="matrices"><h3>Confusion matrices</h3><div class="matrix-grid">{matrix_html}</div></div>'
    metrics_html = (comparison(rows) if rows else "") + details
    if metrics_html and matrix_html:
        metrics_html = f'<div class="performance-layout"><div>{metrics_html}</div>{matrix_html}</div>'
    else:
        metrics_html += matrix_html
    return (
        f'<p class="section-description">{_text(PERFORMANCE_NOTE)}</p>' + metrics_html
    )


def _feature_importance(content, method):
    ranking = content.get("ranking")
    if not _valid_ranking(ranking):
        return _fields(content)
    if not ranking:
        extra = {key: value for key, value in content.items() if key != "ranking"}
        return '<p class="muted">No feature importance scores are available.</p>' + (_fields(extra) if extra else "")
    note = feature_importance_note(method)
    maximum = max(abs(item[1]) for item in ranking)

    def item_html(item):
        name, value = item
        width = 100 * abs(value) / maximum if maximum else 0
        return (
            '<li class="feature-row">'
            f'<span class="feature-name">{_text(name)}</span>'
            f'<span class="feature-track" aria-hidden="true"><span style="width:{width:.2f}%"></span></span>'
            f'<span class="feature-score">{_value(value)}</span></li>'
        )

    first = "".join(item_html(item) for item in ranking[:10])
    remaining = "".join(item_html(item) for item in ranking[10:])
    remaining_count = len(ranking) - 10
    more = (
        f'<details class="more-features"><summary>Show remaining {remaining_count} '
        f'{"feature" if remaining_count == 1 else "features"}</summary>'
        f'<ol class="feature-list" start="11">{remaining}</ol></details>'
        if remaining else ""
    )
    extra = {
        key: value for key, value in content.items()
        if key != "ranking" and (key != "available" or not isinstance(value, bool))
    }
    status = ""
    if isinstance(content.get("available"), bool):
        state = "available" if content["available"] else "unavailable"
        status = f'<p class="muted">Feature importance is marked {state}.</p>'
    return (
        f'{status}<p class="section-description">{_text(note)} Bar length represents absolute magnitude.</p>'
        f'<ol class="feature-list">{first}</ol>{more}' + (_fields(extra) if extra else "")
    )


def _error_analysis(content, split_name, samples):
    details = {
        key: value for key, value in content.items()
        if key != "available" or not isinstance(value, bool)
    }
    if content.get("available") is False:
        return '<p class="muted">Error analysis is unavailable.</p>' + (_fields(details) if details else "")
    if not details:
        return _fields(content)

    status = '<p class="muted">Error analysis is available.</p>' if content.get("available") is True else ""
    split_note = f'<p class="section-description">Based on the {_text(_name(split_name))} split.</p>' if split_name else ""
    examples = {key: details.pop(key) for key in ("examples", "largest") if key in details}
    summary = []
    if "error_count" in details:
        count = details.pop("error_count")
        summary.append((
            "Misclassified", f"{count:,}" if isinstance(count, int) and not isinstance(count, bool) else _value(count),
        ))
        rate = misclassification_rate(count, samples)
        if rate is not None:
            summary.append(("Misclassification rate", rate))
    if "mean_absolute_error" in details:
        summary.append(("Mean absolute error", _value(details.pop("mean_absolute_error"))))

    cards = "".join(f'<div><dt>{label}</dt><dd>{value}</dd></div>' for label, value in summary)
    tables = []
    for key, rows in examples.items():
        if isinstance(rows, (list, tuple)) and rows:
            preview, remaining = rows[:5], rows[5:]
            heading = "Largest errors" if key == "largest" else "Misclassified examples"
            more = (
                f'<details class="subsection"><summary>Show remaining {len(remaining)} examples</summary>'
                f'{_value(remaining)}</details>'
                if remaining else ""
            )
            tables.append(
                f'<div class="error-examples"><h3>{heading}</h3>'
                f'<p class="section-description">Showing {len(preview)} of {len(rows)} examples.</p>'
                f'{_value(preview)}{more}</div>'
            )
        else:
            tables.append(_fields({key: rows}))
    return (
        status + split_note + (f'<dl class="error-summary">{cards}</dl>' if cards else "")
        + (_fields(details) if details else "") + "".join(tables)
    )


def _figure(figure):
    title = _text(figure.get("title", "Chart"))
    return (
        '<figure>'
        f'<img src="data:image/png;base64,{_text(figure["data"])}" alt="{title}"/>'
        f'<figcaption>{title}</figcaption></figure>'
    )


def _figure_group(figures):
    if not figures:
        return ""
    return '<div class="chart-grid">' + "".join(_figure(figure) for figure in figures) + "</div>"


def _include_figure(figure):
    return not (
        figure.get("source") == "modelbrief"
        and figure.get("title") in ("Feature importance", "Confusion matrix")
    )


def _overview(result, figures, label_note=""):
    model_section = result.section("MODEL OVERVIEW")
    performance_section = result.section("MODEL PERFORMANCE")
    model = model_section.content.get("model_class") if model_section else None
    task = result.metadata.get("task")
    performance = performance_section.content if performance_section else {}
    split_name = next(
        (name for name in ("test", "validation", "train") if isinstance(performance.get(name), dict)),
        None,
    )
    split = performance[split_name] if split_name else {}
    if task == "classification":
        preferred = ("accuracy", "balanced_accuracy", "f1_weighted", "roc_auc")
    elif task in ("regression", "time_series"):
        preferred = ("mae", "rmse", "r2", "median_ae")
    else:
        preferred = ()
    metrics = [name for name in preferred if name in split and isinstance(split[name], (int, float))]
    cards = "".join(
        f'<article class="metric-card"><span class="metric-card-label">{_label(metric)}</span>'
        f'<div class="metric-card-value{" metric-card-value-long" if len(str(split[metric])) > 10 else ""}">'
        f'{_value(split[metric])}</div></article>'
        for metric in metrics
    )
    if not cards:
        cards = '<p class="empty-summary">No overview metrics are available for this report.</p>'
    context = f'{_text(split_name.capitalize())} split' if split_name else "No evaluation split"
    samples = split.get("samples")
    if isinstance(samples, int):
        context += f" · {_text(samples)} examples"
    visuals = _figure_group(figures)
    model_text = _text(model) if model is not None else "Not provided"
    task_text = _text(str(task).replace("_", " ").capitalize()) if task else "Not specified"
    return f"""
    <section id="report-overview" class="overview">
        <div class="overview-layout">
            <div>
                <h1>Model evaluation report</h1>
                <div class="context-grid">
                    <div><span>Model</span><strong>{model_text}</strong></div>
                    <div><span>Task</span><strong>{task_text}</strong></div>
                    <div><span>Evaluation data</span><strong>{context}</strong></div>
                </div>
            </div>
            <div>
                <div class="metric-grid">{cards}</div>
                <p class="overview-note">Analysis of a supplied, already-trained model. ModelBrief did not retrain it.
                    Use validation data for model selection and reserve test data for final evaluation.</p>
            </div>
        </div>
        {label_note}{visuals}
    </section>
    """


def _document(result):
    sections = []
    navigation = ['<li><a href="#report-overview">Evaluation summary</a></li>']
    model_section = result.section("MODEL OVERVIEW")
    performance_section = result.section("MODEL PERFORMANCE")
    performance = performance_section.content if performance_section else {}
    labels = result.metadata.get("confusion_matrix_labels", {})
    labels = labels if isinstance(labels, dict) else {}
    if result.warnings:
        navigation.append('<li><a href="#report-warnings">Warnings</a></li>')

    section_titles = {section.title for section in result.sections}
    chart_labels = result.metadata.get("confusion_matrix_chart_labels")
    label_note = (
        '<p class="section-description">Supplied confusion-matrix labels (in matrix order): '
        f'{_value(chart_labels)}</p>' if chart_labels is not None else ""
    )
    label_section = next(
        (title for title in ("MODEL PERFORMANCE", "CONFUSION MATRIX") if title in section_titles), None,
    )
    figures_by_section = {}
    for figure in result.figures:
        if not _include_figure(figure):
            continue
        title = figure.get("title")
        destination = {"Residuals": "ERROR ANALYSIS", "Confusion matrix": "CONFUSION MATRIX",
                       "Feature importance": "FEATURE IMPORTANCE"}.get(title, "MODEL PERFORMANCE")
        if title == "Confusion matrix" and "MODEL PERFORMANCE" in section_titles:
            destination = "MODEL PERFORMANCE"
        if destination not in section_titles:
            destination = "MODEL PERFORMANCE" if "MODEL PERFORMANCE" in section_titles else "SUMMARY"
        figures_by_section.setdefault(destination, []).append(figure)

    priorities = {"MODEL PERFORMANCE": 0, "DATASET": 1, "FEATURE IMPORTANCE": 2,
                  "ERROR ANALYSIS": 3, "MODEL OVERVIEW": 4}
    ordered_sections = sorted(enumerate(result.sections), key=lambda item: priorities.get(item[1].title, 5))
    for index, section in ordered_sections:
        if (section.title == "PARAMETERS" and not section.narrative and model_section
                and "parameters" in model_section.content
                and _same_data(section.content, model_section.content["parameters"])):
            continue
        if (section.title == "TASK" and not section.narrative and model_section
                and "task" in model_section.content
                and _same_data(model_section.content["task"], result.metadata.get("task"))
                and result.metadata.get("task") is not None
                and _same_data(section.content, {"detected_or_requested": result.metadata["task"]})):
            continue
        if section.title == "CONFUSION MATRIX" and not section.narrative:
            matrix = section.content.get("matrix")
            extras = set(section.content) - {"available", "matrix"}
            if (not extras and section.content.get("available") is True
                    and any(isinstance(split, dict) and _same_data(split.get("confusion_matrix"), matrix)
                            and _matrix(matrix, labels.get(name)) is not None
                            for name, split in performance.items())):
                continue
        section_id = f"report-section-{index}"
        title = section.title.capitalize() if section.title.isupper() else section.title
        title = _text("Model details" if section.title == "MODEL OVERVIEW" else title)
        navigation.append(f'<li><a href="#{section_id}">{title}</a></li>')
        if section.title == "MODEL PERFORMANCE":
            content = _performance(section.content, labels, index)
        elif section.title == "DATASET":
            content = _dataset(section.content)
        elif section.title == "FEATURE IMPORTANCE":
            content = _feature_importance(section.content, result.metadata.get("feature_importance_method"))
        elif section.title == "CONFUSION MATRIX":
            matrix = _matrix(section.content.get("matrix"))
            extra = {key: value for key, value in section.content.items() if key != "matrix"}
            if matrix:
                content = (_fields(extra) if extra else "") + matrix
            elif _same_data(section.content, {"available": False, "matrix": None}):
                content = '<p class="muted">Confusion matrix is unavailable.</p>'
            else:
                content = _fields(section.content)
        elif section.title == "ERROR ANALYSIS":
            error_split = result.metadata.get("error_analysis_split")
            split = performance.get(error_split)
            samples = split.get("samples") if isinstance(split, dict) else None
            content = _error_analysis(section.content, error_split, samples)
        else:
            content = _fields(section.content)
        if section.title == label_section:
            content += label_note
            label_note = ""
        if section.title == "MODEL OVERVIEW" and "parameters" in section.content:
            summary = {key: value for key, value in section.content.items() if key != "parameters"}
            content = (
                _fields(summary)
                + '<details class="subsection"><summary>Model parameters</summary>'
                + _value(section.content["parameters"]) + "</details>"
            )
        figures = _figure_group(figures_by_section.pop(section.title, []))
        if section.title == "ERROR ANALYSIS" and figures:
            content = f'<div class="error-layout"><div>{content}</div>{figures}</div>'
        else:
            content += figures
        layout_class = {
            "DATASET": "dataset-section",
            "FEATURE IMPORTANCE": "feature-section",
        }.get(section.title)
        class_attr = f' class="{layout_class}"' if layout_class else ""
        narrative = f"<p>{_text(section.narrative)}</p>" if section.narrative else ""
        sections.append(f'<section id="{section_id}"{class_attr}><h2>{title}</h2>{narrative}{content}</section>')

    warnings = ""
    if result.warnings:
        items = "".join(f"<li>{_text(warning)}</li>" for warning in result.warnings)
        warnings = f'<section id="report-warnings" class="warnings"><h2>Warnings</h2><ul>{items}</ul></section>'

    recommendations = ""
    if result.recommendations:
        navigation.append('<li><a href="#report-recommendations">Recommendations</a></li>')
        items = "".join(f"<li>{_text(item)}</li>" for item in result.recommendations)
        recommendations = (
            '<section id="report-recommendations"><h2>Recommendations</h2>'
            f"<ul>{items}</ul></section>"
        )

    overview = _overview(result, [figure for group in figures_by_section.values() for figure in group], label_note)
    styles = files(__package__).joinpath("report.css").read_text(encoding="utf-8")
    doc = f"""
    <!doctype html>
    <html lang="en">
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>ModelBrief report</title>
        <style>{styles}</style>
    </head>
    <body>
        <a class="skip-link" href="#report-content">Skip to report content</a>
        <header class="masthead">
            <div class="masthead-inner">
                <span class="wordmark">ModelBrief</span>
            </div>
        </header>
        <div class="layout">
            <aside class="report-sidebar">
                <nav aria-label="Report sections"><h2>Report sections</h2><ul>{''.join(navigation)}</ul></nav>
            </aside>
            <main id="report-content">
                {overview}
                {warnings}
                <div id="report-sections">{''.join(sections)}</div>
                {recommendations}
            </main>
        </div>
        <script>
        (() => {{
            const nativePopover = typeof HTMLElement.prototype.showPopover === "function"
                && typeof HTMLElement.prototype.hidePopover === "function";
            let active;
            const tooltipFor = button => document.getElementById(button.getAttribute("aria-describedby"));

            function close() {{
                if (!active) return;
                const tooltip = tooltipFor(active);
                if (nativePopover) tooltip.hidePopover();
                else tooltip.classList.remove("is-visible");
                active = undefined;
            }}

            function position() {{
                const tooltip = tooltipFor(active);
                const button = active.getBoundingClientRect();
                const bounds = tooltip.getBoundingClientRect();
                const edge = 8;
                tooltip.style.left = Math.max(edge, Math.min(button.left, innerWidth - bounds.width - edge)) + "px";
                const top = button.bottom + bounds.height + edge <= innerHeight ?
                    button.bottom - 1 : button.top - bounds.height + 1;
                tooltip.style.top = Math.max(edge, top) + "px";
            }}

            function show(button) {{
                if (active !== button) {{
                    close();
                    active = button;
                    const tooltip = tooltipFor(button);
                    if (nativePopover) tooltip.showPopover();
                    else tooltip.classList.add("is-visible");
                }}
                position();
            }}

            document.querySelectorAll(".metric-info").forEach(button => {{
                const tooltip = tooltipFor(button);
                function leave(event) {{
                    if (event.pointerType === "mouse" && !button.contains(event.relatedTarget)
                            && !tooltip.contains(event.relatedTarget)
                            && active === button && document.activeElement !== button) close();
                }}
                button.addEventListener("pointerenter", event => {{
                    if (event.pointerType === "mouse") show(button);
                }});
                button.addEventListener("pointerleave", leave);
                tooltip.addEventListener("pointerleave", leave);
                button.addEventListener("focus", () => show(button));
                button.addEventListener("blur", () => {{
                    if (active === button) close();
                }});
                button.addEventListener("click", () => show(button));
            }});
            document.addEventListener("pointerdown", event => {{
                if (active && !active.contains(event.target) && !tooltipFor(active).contains(event.target)) close();
            }});
            document.addEventListener("keydown", event => {{
                if (event.key === "Escape") close();
            }});
            document.addEventListener("scroll", () => {{
                if (!active) return;
                if (active === document.activeElement) position();
                else close();
            }}, true);
            window.addEventListener("resize", close);
        }})();
        </script>
    </body>
    </html>
    """
    return doc


def render_html(result, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_document(result), encoding="utf-8")
    return p
