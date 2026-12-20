# Getting started

ModelBrief requires Python 3.10 or newer. Install the core package with `pip install modelbrief`, then create reports using an already-trained model and any available test data.

For installation steps, environment setup, editable development installation, examples, and troubleshooting, see the root [Getting Started.md](../Getting%20Started.md) guide and follow the instructions.

HTML reports include an overview of available metrics, dataset and metric
comparisons, split-labeled confusion matrices, feature rankings, and analysis
warnings. Feature-importance scores and confusion matrices are shown in the redesigned
rankings and matrices rather than duplicated charts. Residual plots and custom charts
remain in the report when available.
Hover over, focus, or tap the information icon beside a metric in
**Model performance** to read its definition.
The overview uses the test split if present, followed by validation and training.
Numeric values are shown without rounding. Error analysis previews up to five examples;
any remaining examples can be expanded. Multiline text keeps its line breaks, empty lists and
objects are distinguished, and original field names are shown when readable labels would otherwise be ambiguous.
The HTML report is a standalone file and works offline.

To export PDFs, install the optional browser dependency and its Chromium runtime:

```bash
pip install "modelbrief[pdf]"
python -m playwright install chromium
```

PDFs use the HTML report's styling at a fixed desktop viewport. Expandable sections are opened for export;
metric explanations appear in an additional section.
Wide tables are split into column groups to avoid clipping. Pagination,
wide-table layout and interactive controls necessarily differ from the HTML report.
PDF export keeps charts and short sections together where possible, scales tall charts to fit,
and repeats column headers when long tables continue onto another page.
PDF export runs Chromium locally and does not send report data over the network.
Text rendering depends on the fonts available on the exporting system.
