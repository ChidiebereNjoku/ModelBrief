import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .html import _document, _include_figure

_PREPARE_PDF = """
() => {
    const definitions = Array.from(document.querySelectorAll(".metric-info")).map(button => ({
        name: button.getAttribute("aria-label"),
        text: document.getElementById(button.getAttribute("aria-describedby")).textContent.trim()
    }));
    document.querySelectorAll("details").forEach(item => { item.open = true; });
    for (const wrapper of document.querySelectorAll(".table-wrap, .comparison-wrap")) {
        if (wrapper.scrollWidth <= wrapper.clientWidth + 1) continue;
        const table = wrapper.querySelector(":scope > table");
        if (!table) continue;
        const groups = Array.from(table.children).filter(group => ["THEAD", "TBODY", "TFOOT"].includes(group.tagName));
        const rows = groups.flatMap(group => Array.from(group.children).filter(row => row.tagName === "TR"));
        const columns = rows.reduce((maximum, row) => Math.max(maximum, row.cells.length), 0);
        if (columns <= 8) {
            table.style.tableLayout = "fixed";
            if (wrapper.scrollWidth > wrapper.clientWidth + 1) {
                throw new Error("Cannot fit report table in PDF without clipping.");
            }
            continue;
        }
        if (rows.some(row => row.cells.length !== columns
                || Array.from(row.cells).some(cell => cell.colSpan !== 1 || cell.rowSpan !== 1))) {
            throw new Error("Cannot split irregular report table in PDF without losing content.");
        }
        const chunks = [];
        for (let start = 1; start < columns; start += 7) {
            const end = Math.min(start + 7, columns);
            const caption = document.createElement("p");
            caption.textContent = `Columns ${start}–${end - 1} of ${columns - 1}`;
            const copy = table.cloneNode(false);
            for (const group of groups) {
                const copiedGroup = group.cloneNode(false);
                for (const row of group.children) {
                    if (row.tagName !== "TR") continue;
                    const copiedRow = row.cloneNode(false);
                    copiedRow.append(row.cells[0].cloneNode(true));
                    for (let index = start; index < end; index++) copiedRow.append(row.cells[index].cloneNode(true));
                    copiedGroup.append(copiedRow);
                }
                copy.append(copiedGroup);
            }
            chunks.push(caption, copy);
        }
        wrapper.replaceChildren(...chunks);
    }
    if (!definitions.length) return;
    const section = document.createElement("section");
    section.className = "pdf-additional-details";
    const title = document.createElement("h2");
    title.textContent = "Additional report details";
    section.append(title);
    const subheading = document.createElement("h3");
    subheading.textContent = "Metric definitions";
    section.append(subheading);
    const table = document.createElement("table");
    const body = document.createElement("tbody");
    for (const entry of definitions) {
        const row = document.createElement("tr");
        const term = document.createElement("th");
        const value = document.createElement("td");
        term.textContent = entry.name;
        value.textContent = entry.text;
        row.append(term, value);
        body.append(row);
    }
    table.append(body);
    section.append(table);
    document.querySelector("main").append(section);
}
"""


def _render_document(document):
    try:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError as exc:
        if exc.name not in ("playwright", "playwright.sync_api"):
            raise
        raise RuntimeError(
            "PDF export requires Playwright. Install modelbrief[pdf], then run "
            "'python -m playwright install chromium'."
        ) from exc

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch()
        except PlaywrightError as exc:
            raise RuntimeError(
                "Could not start Chromium for PDF export. Run 'python -m playwright install chromium'. "
                f"Browser error: {exc}"
            ) from exc
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page.route("**/*", lambda route: route.abort())
            page.set_content(document, wait_until="load")
            page.emulate_media(media="screen")
            page.add_style_tag(content=(
                "h1, h2, h3, h4 { break-after: avoid; } "
                ".layout { padding-bottom: 0; } "
                "section { box-decoration-break: clone; } "
                ".table-wrap, .comparison-wrap { overflow: visible; } "
                "thead { display: table-header-group; break-inside: avoid; } "
                "tr, .feature-row, .pdf-keep-together { break-inside: avoid; } "
                "figure img { max-height: 165mm; object-fit: contain; } "
                ".pdf-additional-details th { width: 30%; } "
                ".pdf-additional-details th, .pdf-additional-details td { padding: 6px 12px; }"
            ))
            broken = page.evaluate(
                "() => Array.from(document.images).filter(image => !image.complete || !image.naturalWidth)"
                ".map(image => image.alt || 'untitled')"
            )
            if broken:
                raise ValueError(f"Could not render report figures in PDF: {', '.join(broken)}")
            page.evaluate("() => document.fonts.ready")
            page.evaluate(_PREPARE_PDF)
            page.evaluate("""
                () => {
                    for (const element of document.querySelectorAll(
                        "section, figure, .matrix-panel, .error-summary, "
                        + ".metric-grid, .context-grid, div:has(> svg)"
                    )) {
                        // Leave headroom for the printable A4 page at the export scale.
                        if (element.getBoundingClientRect().height <= 800) {
                            element.classList.add("pdf-keep-together");
                        }
                    }
                }
            """)
            return page.pdf(
                format="A4", landscape=True, scale=0.78, print_background=True,
                margin={"top": "10mm", "bottom": "10mm", "left": "8mm", "right": "8mm"},
            )
        finally:
            browser.close()


def render_pdf(result, path):
    """Write a PDF using the same HTML and styling as the interactive report.

    PDF export requires the ``pdf`` extra and a Playwright Chromium installation.
    Expandable content is included and metric explanations are appended
    because a PDF cannot expose interactive controls.
    """
    for figure in result.figures:
        if _include_figure(figure) and "data" not in figure:
            raise ValueError(f"Report figure has no image data: {figure.get('title', 'untitled')}")
    document = _document(result)
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        data = _render_document(document)
    else:
        with ThreadPoolExecutor(max_workers=1) as executor:
            data = executor.submit(_render_document, document).result()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return destination
