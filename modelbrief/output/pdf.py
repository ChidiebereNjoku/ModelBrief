import base64
import io
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _escape(text):
    # Paragraph parses its input as markup, so "<" or "&" in free text would break rendering.
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_pdf(result, path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()

    story = [
        Paragraph("ModelBrief Report", styles["Title"]),
        Paragraph(
            "Analysis of a supplied, already-trained model. ModelBrief did not retrain it.",
            styles["BodyText"],
        ),
        Spacer(1, 12),
    ]

    if result.warnings:
        story += [Paragraph("WARNINGS", styles["Heading2"]), Spacer(1, 6)]
        story += [Paragraph(f"• {_escape(w)}", styles["BodyText"]) for w in result.warnings]
        story += [Spacer(1, 12)]

    # Main report sections
    for s in result.sections:
        story += [Paragraph(s.title, styles["Heading2"])]

        data = [
            [
                Paragraph("Field", styles["BodyText"]),
                Paragraph("Value", styles["BodyText"]),
            ]
        ]

        for k, v in s.content.items():
            value = json.dumps(v, indent=2, default=str)[:5000]

            data.append(
                [
                    Paragraph(str(k), styles["BodyText"]),
                    Paragraph(_escape(value), styles["BodyText"]),
                ]
            )

        table = Table(
            data,
            colWidths=[1.7 * inch, 5.1 * inch],
            repeatRows=1,
        )

        table.setStyle(
            TableStyle(
                [
                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.HexColor("#185abd"),
                    ),
                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.white,
                    ),
                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.25,
                        colors.grey,
                    ),
                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "TOP",
                    ),
                    (
                        "PADDING",
                        (0, 0),
                        (-1, -1),
                        6,
                    ),
                ]
            )
        )

        story += [
            table,
            Spacer(1, 14),
        ]

        if s.narrative:
            story += [
                Paragraph(_escape(s.narrative), styles["BodyText"]),
                Spacer(1, 10),
            ]

    # AI recommendations
    if getattr(result, "recommendations", None):
        story += [
            Paragraph("RECOMMENDATIONS", styles["Heading2"]),
            Spacer(1, 6),
        ]

        for recommendation in result.recommendations:
            story += [
                Paragraph(
                    f"• {_escape(recommendation)}",
                    styles["BodyText"],
                ),
                Spacer(1, 6),
            ]

    # Figures
    for f in result.figures:
        try:
            story += [
                Paragraph(
                    f.get("title", "Figure"),
                    styles["Heading3"],
                ),
                Image(
                    io.BytesIO(base64.b64decode(f["data"])),
                    width=6.4 * inch,
                    height=4.2 * inch,
                ),
                Spacer(1, 10),
            ]
        except Exception:  # noqa: BLE001, S110 - best-effort fallback
            pass

    SimpleDocTemplate(
        str(p),
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36,
    ).build(story)

    return p
