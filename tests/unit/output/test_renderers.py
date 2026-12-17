import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from pypdf import PdfReader

from modelbrief.core.result import ReportResult
from modelbrief.output.console import ConsoleReport, render_console
from modelbrief.output.html import render_html
from modelbrief.output.pdf import _render_document, render_pdf


def tiny_png():
    fig, ax = plt.subplots(figsize=(1, 1))
    ax.plot([0, 1], [0, 1])
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def sample_result(**extra):
    result = ReportResult(metadata={"task": "classification"})
    result.add("MODEL OVERVIEW", {"model_class": "Dummy"})
    result.add("MODEL PERFORMANCE", {"test": {"accuracy": 0.75}}, narrative="Looks fine.")
    for key, value in extra.items():
        setattr(result, key, value)
    return result


def test_console_lists_sections_and_narrative():
    text = render_console(sample_result())

    assert isinstance(text, ConsoleReport)
    assert "MODEL OVERVIEW" in text
    assert "MODEL PERFORMANCE" in text
    assert '"accuracy": 0.75' in text
    assert "Looks fine." in text


def test_console_shows_warnings_and_recommendations_only_when_present():
    plain = render_console(sample_result())
    full = render_console(sample_result(warnings=["test analysis skipped"], recommendations=["Get more data"]))

    assert "WARNINGS" not in plain
    assert "RECOMMENDATIONS" not in plain
    assert "- test analysis skipped" in full
    assert "- Get more data" in full


def test_html_is_written_and_creates_folders(tmp_path):
    path = render_html(sample_result(), tmp_path / "nested" / "report.html")
    page = path.read_text(encoding="utf-8")

    assert path.exists()
    assert page.lstrip().startswith("<!doctype html>")
    assert '<a href="#report-overview">Evaluation summary</a>' in page
    assert ">Model details</a>" in page
    assert "<h2>Model details</h2>" in page
    assert "<h2>Model performance</h2>" in page
    assert "ModelBrief did not retrain it." in page
    assert "<p>Looks fine.</p>" in page


def test_html_escapes_report_content(tmp_path):
    result = ReportResult()
    result.add("<b>TITLE</b>", {"<key>": "<script>alert(1)</script>"})
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page
    assert "&lt;b&gt;TITLE&lt;/b&gt;" in page


def test_html_includes_recommendations_and_figures(tmp_path):
    result = sample_result(
        recommendations=["Get more data"],
        figures=[{"title": "Confusion matrix", "data": tiny_png()}],
    )
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert "<h2>Recommendations</h2>" in page
    assert "<li>Get more data</li>" in page
    assert 'src="data:image/png;base64,' in page
    assert "<figcaption>Confusion matrix</figcaption>" in page


def test_html_compares_splits_and_preserves_nested_results(tmp_path):
    result = ReportResult()
    result.add("MODEL PERFORMANCE", {
        "train": {"accuracy": 0.912345678, "confusion_matrix": [[1, 2], [3, 4]], "custom_details": {"a": 12}},
        "validation": {"accuracy": 0.75, "custom_metric": 42, "custom_details": {"a": 24}},
    })
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert '<nav aria-label="Report sections">' in page
    assert 'href="#report-section-0"' in page
    assert "0.912345678" in page
    assert "Custom metric" in page
    assert '<td data-split="Validation">42</td>' in page
    assert '<h4>Train split</h4>' in page
    assert '<td class="matrix-match"><strong>1</strong><span>Correct</span></td>' in page
    assert '<td class="matrix-error"><strong>2</strong><span>Misclassified</span></td>' in page
    assert page.count('<summary>Detailed metrics</summary>') == 1
    assert '<td>12</td>' in page and '<td>24</td>' in page
    assert "Class labels are unavailable" in page
    assert '<summary>Metric definitions</summary>' not in page
    assert 'aria-label="About Accuracy" aria-describedby="metric-help-0-0"' in page
    assert 'id="metric-help-0-0" class="metric-tooltip" popover="manual" role="tooltip"' in page
    assert '<noscript><span class="metric-nojs">' in page
    assert "should use held-out data" in page
    assert "Fraction of predictions that are correct." in page
    assert "class imbalance can make it misleading" in page


def test_html_overview_uses_one_split_without_mixing_metrics(tmp_path):
    result = ReportResult(metadata={"task": "regression"})
    result.add("MODEL OVERVIEW", {"model_class": "<Model>"})
    result.add("MODEL PERFORMANCE", {
        "train": {"samples": 90, "mae": 0.1, "rmse": 0.2},
        "validation": {"samples": 10, "mae": 1.23456789},
    })
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    overview = page.split('<section id="report-overview"', 1)[1].split("</section>", 1)[0]

    assert "&lt;Model&gt;" in overview
    assert "Validation split · 10 examples" in overview
    assert "1.23456789" in overview
    assert "Full precision" not in page
    assert 'title="rmse"' not in overview
    assert "Use validation data for model selection" in overview


def test_html_overview_handles_missing_metrics(tmp_path):
    result = ReportResult(metadata={"task": "classification"})
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert "No evaluation split" in page
    assert "No overview metrics are available" in page


def test_full_numeric_values_fit_overview_cards(tmp_path):
    from playwright.sync_api import sync_playwright

    result = ReportResult(metadata={"task": "classification"})
    result.add("MODEL PERFORMANCE", {"test": {
        "accuracy": 0.8958333333333333, "precision": 0.8123456789012345,
        "recall": 0.7234567890123456, "f1": 0.6345678901234567,
    }})
    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page()
            page.set_content(html)
            for width in (1440, 800, 375):
                page.set_viewport_size({"width": width, "height": 900})
                value = page.locator(".metric-card-value .number").first
                assert value.inner_text() == "0.8958333333333333"
                assert value.evaluate("(element) => element.getClientRects().length") == 1
                assert value.evaluate("""(element) => {
                    const value = element.getBoundingClientRect();
                    const card = element.closest(".metric-card").getBoundingClientRect();
                    return value.left >= card.left && value.right <= card.right;
                }""")
        finally:
            browser.close()


def test_html_shows_escaped_analysis_warnings(tmp_path):
    result = sample_result(warnings=["test skipped: <invalid>"])
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert 'href="#report-warnings"' in page
    assert "<h2>Warnings</h2>" in page
    assert "test skipped: &lt;invalid&gt;" in page


def test_html_transposes_dataset_and_deduplicates_only_identical_sections(tmp_path):
    result = ReportResult(metadata={"task": "classification"})
    result.add("MODEL OVERVIEW", {
        "model_class": "Dummy", "task": "classification", "parameters": {"max_depth": 3},
    })
    result.add("DATASET", {
        "train": {"available": True, "rows": 40, "shape": (40, 4)},
        "validation": {"available": False},
        "test": {"available": True, "rows": 20},
    })
    result.add("TASK", {"detected_or_requested": "classification"})
    result.add("PARAMETERS", {"max_depth": 3})
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert '<th scope="col"><span title="train">Train</span> <span>Available</span></th>' in page
    assert '<td data-split="Train">40</td>' in page
    assert 'data-split="Validation · Unavailable"' in page
    assert "Unavailable</span>" in page
    assert page.count('title="max_depth"') == 1
    assert "<h2>Parameters</h2>" not in page
    assert "<h2>Task</h2>" not in page

    result.section("PARAMETERS").content["max_depth"] = 4
    result.section("TASK").content["detected_or_requested"] = "regression"
    page = render_html(result, tmp_path / "different.html").read_text(encoding="utf-8")
    assert "<h2>Parameters</h2>" in page
    assert "<h2>Task</h2>" in page


def test_html_renders_labeled_matrices_without_redundant_generated_charts(tmp_path):
    result = ReportResult(metadata={"confusion_matrix_labels": {"test": ["<cat>", "dog"]}})
    matrix = [[3, 1], [2, 4]]
    result.add("MODEL PERFORMANCE", {"test": {"accuracy": 0.7, "confusion_matrix": matrix}})
    result.add("CONFUSION MATRIX", {"available": True, "matrix": matrix})
    result.figures = [
        {"title": "Confusion matrix", "data": tiny_png(), "source": "modelbrief"},
        {"title": "Other", "data": tiny_png()},
    ]
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert '<h4>Test split</h4>' in page
    assert '<th scope="col">&lt;cat&gt;</th>' in page
    assert '<th scope="row">dog</th><td class="matrix-error"><strong>2</strong>' in page
    assert '<td class="matrix-match"><strong>4</strong><span>Correct</span></td>' in page
    assert "<h2>Confusion matrix</h2>" not in page
    assert "<h2>Charts</h2>" not in page
    assert "<figcaption>Confusion matrix</figcaption>" not in page
    assert "<figcaption>Other</figcaption>" in page


def test_exports_preserve_custom_charts_with_builtin_titles(tmp_path):
    result = ReportResult()
    result.add("MODEL PERFORMANCE", {"test": {"confusion_matrix": [[2, 1], [1, 2]]}})
    result.add("CONFUSION MATRIX", {"available": True, "matrix": [[2, 1], [1, 2]]})
    result.add("FEATURE IMPORTANCE", {"available": True, "ranking": [("x", 0.7)]})
    result.figures = [
        {"title": "Confusion matrix", "data": tiny_png()},
        {"title": "Feature importance", "data": tiny_png()},
    ]

    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = PdfReader(render_pdf(result, tmp_path / "report.pdf"))
    text = " ".join(page.extract_text() for page in pdf.pages)

    assert "<figcaption>Confusion matrix</figcaption>" in page
    assert "<figcaption>Feature importance</figcaption>" in page
    assert "Confusion matrix" in text and "Feature importance" in text
    assert sum(len(page.images) for page in pdf.pages) >= 1


def test_exports_preserve_supplied_labels_without_generated_confusion_chart(tmp_path):
    result = ReportResult(metadata={
        "confusion_matrix_labels": {"test": ["0", "1"]},
        "confusion_matrix_chart_labels": ["First class", "Second class"],
    })
    result.add("MODEL PERFORMANCE", {"test": {"confusion_matrix": [[2, 1], [1, 2]]}})
    result.figures = [{
        "title": "Confusion matrix", "data": tiny_png(), "source": "modelbrief", "has_custom_labels": True,
    }]

    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    text = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    assert "<figcaption>Confusion matrix</figcaption>" not in page
    for output in (page, text):
        assert "First class" in output and "Second class" in output


def test_html_keeps_custom_chart_when_its_section_is_not_applicable(tmp_path):
    result = ReportResult(metadata={"task": "regression"})
    result.add("CONFUSION MATRIX", {"available": False, "matrix": None})
    result.figures = [{"title": "Confusion matrix", "data": tiny_png()}]

    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert "<h2>Confusion matrix</h2>" in page
    assert "Confusion matrix is unavailable." in page
    assert "<figcaption>Confusion matrix</figcaption>" in page


def test_html_bounds_error_preview_and_places_residual_chart_inline(tmp_path):
    result = ReportResult(metadata={"error_analysis_split": "test"})
    result.add("MODEL PERFORMANCE", {"test": {"samples": 40_000}})
    result.add("ERROR ANALYSIS", {
        "available": True, "error_count": 4000,
        "examples": [{"index": i, "actual": "yes", "predicted": "no"} for i in range(4000)],
    })
    page = render_html(result, tmp_path / "classification.html").read_text(encoding="utf-8")
    errors = page.split("<h2>Error analysis</h2>", 1)[1].split("</section>", 1)[0]

    assert "<dd>4,000</dd>" in errors
    assert "<dd>10.0%</dd>" in errors
    assert "Showing 5 of 4000 examples." in errors
    assert "Show remaining 3995 examples" in errors
    assert errors.count("<tr>") == 4002
    assert "<td>3999</td>" in errors

    result.section("ERROR ANALYSIS").content = {"available": True, "mean_absolute_error": 0.4}
    result.figures = [{"title": "Residuals", "data": tiny_png()}]
    page = render_html(result, tmp_path / "regression.html").read_text(encoding="utf-8")
    errors = page.split("<h2>Error analysis</h2>", 1)[1].split("</section>", 1)[0]
    assert "<figcaption>Residuals</figcaption>" in errors


def test_html_preserves_unusual_error_example_values(tmp_path):
    result = ReportResult()
    result.add("ERROR ANALYSIS", {"available": True, "examples": "Unavailable from adapter"})

    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert "Unavailable from adapter" in page


def test_html_keeps_parameters_when_non_scalar_values_cannot_be_compared(tmp_path):
    result = ReportResult()
    result.add("MODEL OVERVIEW", {"parameters": {"weights": np.array([1, 2])}})
    result.add("PARAMETERS", {"weights": np.array([1, 2])})

    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert "<h2>Parameters</h2>" in page
    assert page.count('title="weights"') == 2


def test_html_feature_scores_remain_available_and_escaped(tmp_path):
    result = ReportResult(metadata={"feature_importance_method": "absolute_coefficients"})
    result.add("FEATURE IMPORTANCE", {
        "available": True,
        "ranking": [("<feature>", 2.0)] + [(f"f{i}", 0.5) for i in range(10)],
    })
    page = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")

    assert "Absolute model coefficients" in page
    assert "do not indicate direction or causation" in page
    assert "&lt;feature&gt;" in page
    assert "Show remaining 1 feature" in page
    assert "f9" in page


def test_pdf_is_written_and_creates_folders(tmp_path):
    path = render_pdf(sample_result(), tmp_path / "nested" / "report.pdf")

    assert path.exists()
    assert path.read_bytes().startswith(b"%PDF")


def test_pdf_with_figures_and_recommendations(tmp_path):
    plain = render_pdf(sample_result(), tmp_path / "plain.pdf")
    full = render_pdf(
        sample_result(
            recommendations=["Get more data"],
            figures=[{"title": "Residuals", "data": tiny_png()}],
        ),
        tmp_path / "full.pdf",
    )

    assert full.read_bytes().startswith(b"%PDF")
    assert full.stat().st_size > plain.stat().st_size


def test_pdf_keeps_tall_chart_and_caption_on_one_page(tmp_path):
    fig, ax = plt.subplots(figsize=(1, 8))
    ax.plot([0, 1], [0, 1])
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    result = sample_result(figures=[{
        "title": "TALLCHARTMARKER", "data": base64.b64encode(buffer.getvalue()).decode(),
    }])
    result.add("CUSTOM", {"description": "filler " * 120})

    pages = PdfReader(render_pdf(result, tmp_path / "tall.pdf")).pages
    image_pages = []
    caption_pages = []
    for index, page in enumerate(pages):
        painted = []

        def find_image(operator, operands, cm, tm, *, page=page, painted=painted):
            if operator == b"Do":
                resource = page["/Resources"]["/XObject"][operands[0]].get_object()
                if resource.get("/Subtype") == "/Image":
                    painted.append(cm)

        text = page.extract_text(visitor_operand_before=find_image)
        if painted:
            image_pages.append(index)
            for width, _, _, height, x, y in painted:
                assert x > 20 and y > 20
                assert x + width < float(page.mediabox.width) - 20
                assert y + height < float(page.mediabox.height) - 20
        if "TALLCHARTMARKER" in text:
            caption_pages.append(index)

    assert len(image_pages) == 1
    assert image_pages == caption_pages
    assert pages[-1].extract_text().strip()


def test_pdf_keeps_svg_chart_with_its_heading(tmp_path):
    document = """
    <style>
        .grid { display: grid; grid-template-columns: 1fr 1fr; }
        svg { width: 400px; height: 400px; }
    </style>
    <main>
        <div style="height: 740px"></div>
        <div class="grid">
            <div>
                <h3>SVGCHARTHEADING</h3>
                <svg viewBox="0 0 400 400">
                    <text x="10" y="20">SVGTOPMARKER</text>
                    <text x="10" y="390">SVGBOTTOMMARKER</text>
                </svg>
            </div>
            <div><h3>NEIGHBORINGPANEL</h3></div>
        </div>
    </main>
    """
    path = tmp_path / "svg.pdf"
    path.write_bytes(_render_document(document))

    texts = [page.extract_text() for page in PdfReader(path).pages]
    pages = [index for index, text in enumerate(texts) if "SVGCHARTHEADING" in text]
    assert len(pages) == 1
    assert "SVGTOPMARKER" in texts[pages[0]]
    assert "SVGBOTTOMMARKER" in texts[pages[0]]


def test_pdf_repeats_table_headers_on_continuation_pages(tmp_path):
    result = ReportResult()
    result.add("ERROR ANALYSIS", {
        "available": True,
        "examples": [
            {"index": i, "actual": f"ROWMARKER{i:03}", "predicted": f"PREDICTEDMARKER{i:03}"}
            for i in range(80)
        ],
    })

    pages = PdfReader(render_pdf(result, tmp_path / "long-table.pdf")).pages
    continuation_pages = 0
    for page in pages:
        text = page.extract_text()
        if "ROWMARKER" in text:
            assert "Index" in text and "Actual" in text and "Predicted" in text
            for index in range(80):
                if f"ROWMARKER{index:03}" in text:
                    assert f"PREDICTEDMARKER{index:03}" in text
            continuation_pages += 1
    assert continuation_pages >= 3
    assert pages[-1].extract_text().strip()


def pdf_text(path):
    return " ".join(" ".join(page.extract_text() for page in PdfReader(path).pages).split())


def test_pdf_preserves_long_values_metrics_and_warnings(tmp_path):
    result = sample_result(warnings=["WARNINGMARKER"], recommendations=["RECOMMENDATIONMARKER"])
    result.section("MODEL PERFORMANCE").content = {
        "train": {"accuracy": 0.123456789, "confusion_matrix": [[2, 1], [1, 3]]},
        "test": {"accuracy": 0.987654321},
    }
    result.add("CUSTOM", {"large_value": ("word " * 1500) + "FINALMARKER"})

    path = render_pdf(result, tmp_path / "long.pdf")
    text = pdf_text(path)

    for value in ("0.123456789", "0.987654321", "WARNINGMARKER", "RECOMMENDATIONMARKER", "FINALMARKER"):
        assert value in text
    assert text.count("word") == 1500
    assert len(PdfReader(path).pages) > 1


def test_pdf_rejects_broken_figures(tmp_path):
    result = ReportResult(warnings=["<invalid & warning>"], recommendations=["<use & review>"])
    result.add("<custom>", {"<field>": "<value & more>"}, narrative="<narrative>")
    result.figures = [{"title": "<broken>"}]

    with pytest.raises(ValueError, match="no image data"):
        render_pdf(result, tmp_path / "escaped.pdf")
    assert not (tmp_path / "escaped.pdf").exists()


def test_exports_preserve_split_content_and_paginated_details(tmp_path):
    result = ReportResult(metadata={
        "task": "classification",
        "feature_importance_method": "absolute_coefficients",
        "confusion_matrix_labels": {name: ["Alpha", "Beta"] for name in ("train", "validation", "test")},
    }, warnings=["WARNMARKER"], recommendations=["RECOMMENDMARKER"])
    result.add("MODEL OVERVIEW", {"model_class": "MARKERMODEL", "parameters": {"max_depth": 17}})
    result.add("DATASET", {
        "train": {"rows": 111},
        "validation": {"rows": 22},
        "test": {"rows": 33},
    })
    result.add("MODEL PERFORMANCE", {
        "train": {"accuracy": 0.123456789, "confusion_matrix": [[101, 102], [103, 104]]},
        "validation": {"accuracy": 0.234567891, "confusion_matrix": [[201, 202], [203, 204]]},
        "test": {"accuracy": 0.345678912, "confusion_matrix": [[301, 302], [303, 304]]},
    }, narrative="PERFORMANCENARRATIVE")
    result.add("FEATURE IMPORTANCE", {
        "available": True, "ranking": [(f"FEATUREMARKER{i:02}", i / 10) for i in range(25)],
    })
    result.add("ERROR ANALYSIS", {
        "available": True,
        "examples": [{"index": i, "actual": f"ACTUALMARKER{i:02}", "predicted": "NO"} for i in range(30)],
    })
    result.add("CUSTOM", {"custom_field": "CUSTOMVALUEMARKER"}, narrative="CUSTOMNARRATIVE")
    result.figures = [{"title": "CUSTOMFIGUREMARKER", "data": tiny_png()}]

    html = render_html(result, tmp_path / "complete.html").read_text(encoding="utf-8")
    path = render_pdf(result, tmp_path / "complete.pdf")
    text = pdf_text(path)

    for marker in (
        "MARKERMODEL", "Max depth", "17", "111", "22", "33",
        "0.123456789", "0.234567891", "0.345678912",
        "101", "102", "103", "104", "201", "202", "203", "204",
        "301", "302", "303", "304", "Alpha", "Beta",
        "Correct", "Misclassified", "PERFORMANCENARRATIVE",
        "FEATUREMARKER24", "2.4", "Absolute model coefficients",
        "ACTUALMARKER29", "CUSTOMVALUEMARKER", "CUSTOMNARRATIVE",
        "WARNMARKER", "RECOMMENDMARKER", "CUSTOMFIGUREMARKER",
    ):
        assert marker in html
        assert marker in text
    assert len(PdfReader(path).pages) > 1


def test_pdf_preserves_unicode_and_escaped_markup(tmp_path):
    result = ReportResult()
    result.add("CUSTOM", {"label": "café 東京 Δ Привет <value>"})
    text = pdf_text(render_pdf(result, tmp_path / "unicode.pdf"))
    assert "café 東京 Δ Привет <value>" in text


def test_html_and_pdf_show_original_values_inline_without_precision_section(tmp_path):
    result = ReportResult()
    result.add("FEATURE IMPORTANCE", {"ranking": [("feature_a", 1.234567890123)]})
    result.add("ERROR ANALYSIS", {
        "available": True, "examples": [{"index": 42, "actual": 2.34567890123, "predicted": 0}],
    })
    html = render_html(result, tmp_path / "precise.html").read_text(encoding="utf-8")
    text = pdf_text(render_pdf(result, tmp_path / "precise.pdf"))
    for output in (html, text):
        assert "1.234567890123" in output
        assert "2.34567890123" in output
        assert "Full precision" not in output
        assert "Full value:" not in output
    assert "feature_a 1.234567890123" in text
    assert "42 2.34567890123 0" in text


def test_pdf_multiclass_matrix_and_missing_split(tmp_path):
    result = ReportResult(metadata={"task": "classification"})
    result.add("DATASET", {"train": {"available": False}, "test": {"available": True, "rows": 15}})
    result.add("MODEL PERFORMANCE", {"test": {
        "samples": 15, "accuracy": 0.6, "confusion_matrix": [[5, 1, 0], [1, 3, 0], [0, 1, 4]],
    }})
    text = pdf_text(render_pdf(result, tmp_path / "multiclass.pdf"))
    assert "Class labels are unavailable" in text
    assert "Position 3" in text
    assert "Misclassified" in text and "Correct" in text
    assert "Unavailable" in text and "15" in text


def test_pdf_regression_keeps_residual_chart_and_values(tmp_path):
    result = ReportResult(metadata={"task": "regression"})
    result.add("MODEL PERFORMANCE", {"validation": {"mae": 1.23456789, "r2": 0.54321098}})
    result.add("ERROR ANALYSIS", {"mean_absolute_error": 1.23456789})
    result.figures = [{"title": "Residuals", "data": tiny_png()}]
    text = pdf_text(render_pdf(result, tmp_path / "regression.pdf"))
    assert "1.23456789" in text
    assert "0.54321098" in text
    assert "Residuals" in text


def test_html_and_pdf_include_metric_and_error_context(tmp_path):
    result = ReportResult(metadata={"task": "classification", "error_analysis_split": "test"})
    result.add("MODEL PERFORMANCE", {"test": {"samples": 20, "accuracy": 0.9, "roc_auc": 0.95}})
    result.add("ERROR ANALYSIS", {
        "available": True, "error_count": 2, "examples": [{"index": 3, "actual": "yes", "predicted": "no"}],
    })
    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for text in (
        "Training scores are typically in-sample.",
        "Fraction of predictions that are correct.",
        "How well scores rank classes across thresholds.",
        "Based on the Test split.",
        "Misclassification rate",
        "10.0%",
    ):
        assert text in html
        assert text in pdf
    assert "Misclassified" in pdf


@pytest.mark.parametrize("count,samples", [(1, 0), (3, 2), (-1, 5), (1.5, 5), (True, 5), (1, True)])
def test_html_and_pdf_omit_invalid_misclassification_rates(tmp_path, count, samples):
    result = ReportResult(metadata={"error_analysis_split": "test"})
    result.add("MODEL PERFORMANCE", {"test": {"samples": samples}})
    result.add("ERROR ANALYSIS", {"available": True, "error_count": count})
    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    assert "Misclassification rate" not in html
    assert "Misclassification rate" not in pdf
    if isinstance(count, bool):
        assert "<dd>True</dd>" in html
        assert "Misclassified True" in pdf


def test_pdf_keeps_labels_for_large_matrices_and_many_splits(tmp_path):
    labels = [f"CLASSMARKER{i}" for i in range(7)]
    matrix = [[int(row == column) for column in range(7)] for row in range(7)]
    result = ReportResult(metadata={"confusion_matrix_labels": {"test": labels}})
    result.add("MODEL PERFORMANCE", {
        "test": {"confusion_matrix": matrix},
        "train": {"samples": 12},
        "validation": {"samples": 13},
        "extra1": {"samples": 14},
        "extra2": {"samples": 15},
    })
    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for label in labels:
        assert label in html
        assert label in pdf
    assert "Actual / predicted" in pdf
    assert "Extra2" in pdf
    assert "15" in pdf


def test_pdf_splits_wide_matrix_without_clipping_columns(tmp_path):
    labels = [f"CLASS{i:02}" for i in range(50)]
    matrix = [[10000 + column if row == 0 else 0 for column in range(50)] for row in range(50)]
    result = ReportResult(metadata={"confusion_matrix_labels": {"test": labels}})
    result.add("MODEL PERFORMANCE", {"test": {"confusion_matrix": matrix}})

    text = pdf_text(render_pdf(result, tmp_path / "wide.pdf"))

    for index in range(50):
        assert f"CLASS{index:02}" in text
        assert str(10000 + index) in text
    assert "Columns 1–7 of 50" in text
    assert "Columns 50–50 of 50" in text


def test_standalone_matrix_preserves_availability_in_both_formats(tmp_path):
    result = ReportResult()
    result.add("CONFUSION MATRIX", {"available": False, "matrix": [[2, 1], [1, 3]]})
    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    assert "False" in html and "Position 2" in html
    assert "False" in pdf and "Position 2" in pdf
    assert "Class labels are unavailable" in pdf


def test_pdf_empty_feature_ranking_and_unavailable_error_analysis(tmp_path):
    result = ReportResult()
    result.add("FEATURE IMPORTANCE", {"available": False, "ranking": []})
    result.add("ERROR ANALYSIS", {"available": False})
    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for text in ("No feature importance scores are available.", "Error analysis is unavailable."):
        assert text in html
        assert text in pdf


def test_available_empty_error_analysis_is_not_reported_unavailable(tmp_path):
    result = ReportResult()
    result.add("ERROR ANALYSIS", {"available": True})

    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for output in (html, pdf):
        assert "Available" in output and "True" in output
        assert "Error analysis is unavailable." not in output


def test_available_error_analysis_retains_its_status_with_results(tmp_path):
    result = ReportResult()
    result.add("ERROR ANALYSIS", {"available": True, "error_count": 2})

    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for output in (html, pdf):
        assert "Error analysis is available." in output
        assert "Misclassified" in output


def test_empty_performance_splits_and_original_task_value_are_retained(tmp_path):
    result = ReportResult(metadata={"task": "custom_task_name"})
    result.add("TASK", {"detected_or_requested": "custom_task_name"})
    result.add("MODEL PERFORMANCE", {"test": {}})

    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for output in (html, pdf):
        assert "custom_task_name" in output
        assert "Test" in output and "Empty" in output


def test_distinct_field_names_remain_distinguishable_in_both_exports(tmp_path):
    result = ReportResult()
    result.add("CUSTOM", {
        "a_b": "FIRSTVALUE", "a b": "SECONDVALUE",
        "nested": {"nested_key": "ONE", "nested key": "TWO"},
    })
    result.add("MODEL PERFORMANCE", {"test": {"custom_metric": 11, "custom metric": 22}})
    result.add("DATASET", {
        "train_a": {"feature_x": 1, "feature x": 2},
        "train a": {"feature_x": 3, "feature x": 4},
    })

    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for output in (html, pdf):
        assert "A b (a_b)" in output
        assert "A b (a b)" in output
        assert "Custom metric (custom_metric)" in output
        assert "Custom metric (custom metric)" in output
        assert "Nested key (nested_key)" in output
        assert "Nested key (nested key)" in output
        assert "Train a (train_a)" in output
        assert "Train a (train a)" in output
        assert "Feature x (feature_x)" in output
        assert "Feature x (feature x)" in output


def test_empty_list_and_empty_object_remain_distinguishable(tmp_path):
    result = ReportResult()
    result.add("CUSTOM", {"list_value": [], "object_value": {}})

    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for output in (html, pdf):
        assert "Empty list" in output
        assert "Empty object" in output


def test_multiline_section_values_keep_line_breaks_in_html_and_pdf(tmp_path):
    from playwright.sync_api import sync_playwright

    result = ReportResult()
    result.add("AI EXPLANATION", {"text": "FIRSTLINEMARKER\n  SECONDLINEMARKER"})
    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = render_pdf(result, tmp_path / "report.pdf")

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_page()
            page.set_content(html)
            text = page.locator("#report-section-0 td").inner_text()
            assert "FIRSTLINEMARKER\n  SECONDLINEMARKER" in text
        finally:
            browser.close()
    text = "\n".join(page.extract_text() for page in PdfReader(pdf).pages)
    assert "FIRSTLINEMARKER\n" in text
    assert "SECONDLINEMARKER" in text


def test_unavailable_regression_matrix_remains_in_both_reports(tmp_path):
    result = ReportResult(metadata={"task": "regression"})
    result.add("CONFUSION MATRIX", {"available": False, "matrix": None})

    html = render_html(result, tmp_path / "report.html").read_text(encoding="utf-8")
    pdf = pdf_text(render_pdf(result, tmp_path / "report.pdf"))

    for output in (html, pdf):
        assert "Confusion matrix" in output
        assert "Confusion matrix is unavailable." in output


def test_pdf_reports_unloadable_images(tmp_path):
    result = sample_result(figures=[{"title": "Bad image", "data": "not-an-image"}])
    with pytest.raises(ValueError, match="Bad image"):
        render_pdf(result, tmp_path / "broken.pdf")
    assert not (tmp_path / "broken.pdf").exists()


def test_pdf_works_when_event_loop_is_running(tmp_path):
    import asyncio

    async def create_report():
        return render_pdf(sample_result(), tmp_path / "async.pdf")

    assert asyncio.run(create_report()).read_bytes().startswith(b"%PDF")


def test_pdf_reports_missing_browser(tmp_path, monkeypatch):
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(tmp_path / "empty-browser-cache"))
    with pytest.raises(RuntimeError, match="playwright install chromium"):
        render_pdf(sample_result(), tmp_path / "report.pdf")
    assert not (tmp_path / "report.pdf").exists()


def test_pdf_reports_missing_playwright(tmp_path, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "playwright", None)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    with pytest.raises(RuntimeError, match=r"modelbrief\[pdf\]"):
        render_pdf(sample_result(), tmp_path / "report.pdf")
    assert not (tmp_path / "report.pdf").exists()
