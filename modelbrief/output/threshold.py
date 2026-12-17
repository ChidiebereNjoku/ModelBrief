import html
import json

from .matrix import render_matrix


def render_threshold_explorer(explorer):
    label = html.escape(explorer["positive_label"])
    counts = json.dumps(explorer["counts"], allow_nan=False)
    initial_index = min(range(len(explorer["counts"])), key=lambda index: abs(explorer["counts"][index][0] - 0.5))
    initial_threshold = explorer["counts"][initial_index][0]
    ticks = (0, 0.25, 0.5, 0.75, 1)
    x_ticks = "".join(
        f'<line x1="{60 + 396 * value}" y1="16" x2="{60 + 396 * value}" y2="236"/>'
        f'<text x="{60 + 396 * value}" y="257" text-anchor="middle">{value:.2f}</text>'
        for value in ticks
    )
    y_ticks = "".join(
        f'<line x1="60" y1="{236 - 220 * value}" x2="456" y2="{236 - 220 * value}"/>'
        f'<text x="50" y="{236 - 220 * value}" dy="0.35em" text-anchor="end">{value:.2f}</text>'
        for value in ticks
    )
    matrix = render_matrix(
        ("Positive", "Negative"), (("", ""), ("", "")), positive_index=0,
        cell_ids=(("threshold-tp", "threshold-fn"), ("threshold-fp", "threshold-tn")),
    )
    return f"""
    <section id="threshold-explorer">
        <h2>Validation threshold explorer</h2>
        <p class="section-description">A score at or above the threshold is predicted as
            <strong>{label}</strong>, the positive class.</p>
        <div id="threshold-workspace" hidden>
            <div class="threshold-interaction">
                <div class="threshold-controls">
                    <div class="threshold-heading">
                        <label for="threshold-slider">Probability threshold</label>
                        <output id="threshold-value" for="threshold-slider">{initial_threshold}</output>
                    </div>
                    <input id="threshold-slider" type="range" min="0" max="{len(explorer["counts"]) - 1}"
                           step="1" value="{initial_index}" aria-valuetext="Probability threshold {initial_threshold}">
                    <div class="threshold-range" aria-hidden="true">
                        <span>Lower cutoff</span>
                        <span>Higher cutoff</span>
                    </div>
                    <div class="threshold-actions">
                        <span>The slider steps through distinct score cutoffs.</span>
                        <button id="threshold-reset" type="button">Reset threshold</button>
                    </div>
                </div>
                <dl id="threshold-metrics" class="threshold-stats" aria-label="Metrics at the selected threshold">
                    <div><dt>Precision</dt><dd id="threshold-precision">—</dd></div>
                    <div><dt>Recall</dt><dd id="threshold-recall">—</dd></div>
                    <div><dt>F1 score</dt><dd id="threshold-f1">—</dd></div>
                    <div><dt>Specificity</dt><dd id="threshold-specificity">—</dd></div>
                    <div><dt>Predicted positive</dt><dd id="threshold-positive">—</dd></div>
                </dl>
            </div>
            <div class="explorer-layout">
                <div class="explorer-panel">
                    <h3>Precision–recall curve</h3>
                    <p class="curve-legend">Selected threshold</p>
                    <svg id="threshold-curve" viewBox="0 0 480 290" role="img"
                         aria-label="Precision versus recall, with the selected threshold marked">
                        <g id="threshold-x-ticks" class="plot-ticks">{x_ticks}</g>
                        <g id="threshold-y-ticks" class="plot-ticks">{y_ticks}</g>
                        <path class="plot-axis" d="M60 16V236H456" fill="none"/>
                        <text x="258" y="282" text-anchor="middle">Recall</text>
                        <text x="14" y="126" text-anchor="middle" transform="rotate(-90 14 126)">Precision</text>
                        <polyline id="threshold-line" fill="none"/>
                        <circle id="threshold-marker" r="6"/>
                    </svg>
                    <p id="threshold-curve-message" class="explorer-note" hidden></p>
                </div>
                <div class="explorer-panel">
                    <h3>Confusion matrix</h3>
                    {matrix}
                </div>
            </div>
        </div>
        <noscript><p class="explorer-note">Enable JavaScript to use the threshold explorer.</p></noscript>
        <p class="explorer-note threshold-footer">Choose thresholds on validation data and reserve test data for final
            evaluation. This HTML contains aggregate counts and distinct score cutoffs.</p>
    </section>
    <script>
    (() => {{
        const rows = {counts};
        const element = id => document.getElementById(id);
        const slider = element("threshold-slider");
        const reset = element("threshold-reset");
        const legend = document.querySelector("#threshold-explorer .curve-legend");
        const curve = element("threshold-curve");
        const message = element("threshold-curve-message");
        const number = new Intl.NumberFormat(document.documentElement.lang || undefined);
        const ratio = (numerator, denominator) => denominator ? numerator / denominator : null;
        const text = value => value === null ? "N/A" : value.toFixed(3);
        const points = rows.map(([, tp, fp, , fn]) => {{
            const recall = ratio(tp, tp + fn);
            const precision = ratio(tp, tp + fp);
            return recall === null || precision === null ? null :
                [60 + 396 * recall, 236 - 220 * precision];
        }});
        const curvePoints = points.filter(point => point !== null);
        const hasCurve = curvePoints.length > 0;
        if (hasCurve) curvePoints.push([60, 16]);
        element("threshold-line").setAttribute("points", curvePoints.map(point => point.join(",")).join(" "));
        curve.toggleAttribute("hidden", !hasCurve);
        legend.hidden = !hasCurve;

        function update() {{
            const index = Number(slider.value);
            const [threshold, tp, fp, tn, fn] = rows[index];
            element("threshold-value").textContent = String(threshold);
            slider.setAttribute("aria-valuetext", `Probability threshold ${{threshold}}`);
            for (const [name, value] of Object.entries({{tp, fp, tn, fn}})) {{
                element("threshold-" + name).textContent = number.format(value);
            }}
            element("threshold-precision").textContent = text(ratio(tp, tp + fp));
            element("threshold-recall").textContent = text(ratio(tp, tp + fn));
            element("threshold-f1").textContent = text(ratio(2 * tp, 2 * tp + fp + fn));
            element("threshold-specificity").textContent = text(ratio(tn, tn + fp));
            element("threshold-positive").textContent = number.format(tp + fp);
            reset.disabled = index === {initial_index};
            const marker = element("threshold-marker");
            const point = points[index];
            marker.style.display = point ? "" : "none";
            message.hidden = Boolean(point);
            if (point) {{
                marker.setAttribute("cx", point[0]);
                marker.setAttribute("cy", point[1]);
            }} else {{
                message.textContent = hasCurve ?
                    "No point at this threshold because precision or recall is undefined." :
                    "The curve is unavailable because precision and recall are never both defined.";
            }}
        }}
        slider.addEventListener("input", update);
        reset.addEventListener("click", () => {{
            slider.value = {initial_index};
            slider.focus();
            update();
        }});
        slider.disabled = rows.length === 1;
        update();
        element("threshold-workspace").hidden = false;
    }})();
    </script>
    """
