from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet


def build_report(
    *,
    outpath: Path,
    title: str,
    segment: str,
    config: Dict[str, object],
    headline: Dict[str, str],
    requirement_lines: List[str],
    uncertainty_lines: List[str],
    plots: List[Path],
    extra_tables: Optional[List[List[List[object]]]] = None,
) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    style_title = styles["Title"]
    style_h2 = styles["Heading2"]
    style_body = styles["BodyText"]

    doc = SimpleDocTemplate(str(outpath), pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
    story = []

    story.append(Paragraph(title, style_title))
    story.append(Paragraph(segment, style_body))
    story.append(Spacer(1, 0.2 * inch))

    # Headline summary
    story.append(Paragraph("Forecast headline", style_h2))
    for k, v in headline.items():
        story.append(Paragraph(f"<b>{k}:</b> {v}", style_body))
    story.append(Spacer(1, 0.2 * inch))

    # Requirements
    story.append(Paragraph("Thresholds / requirements (inversion of TEA)", style_h2))
    if requirement_lines:
        for line in requirement_lines:
            story.append(Paragraph(f"• {line}", style_body))
    else:
        story.append(Paragraph("No requirement inversion available.", style_body))
    story.append(Spacer(1, 0.2 * inch))

    # Uncertainty
    story.append(Paragraph("Dominant uncertainties and suggested data to collect", style_h2))
    if uncertainty_lines:
        for line in uncertainty_lines:
            story.append(Paragraph(f"• {line}", style_body))
    else:
        story.append(Paragraph("No sensitivity results (insufficient samples or missing data).", style_body))

    story.append(PageBreak())

    # Plots
    story.append(Paragraph("Plots", style_h2))
    for p in plots:
        if not p.exists():
            continue
        img = Image(str(p))
        # Keep aspect ratio
        target_w = 6.5 * inch
        ratio = (img.imageHeight / img.imageWidth) if img.imageWidth else 0.75
        img.drawWidth = target_w
        img.drawHeight = target_w * ratio
        story.append(img)
        story.append(Spacer(1, 0.15 * inch))

    # Config appendix (compact)
    story.append(PageBreak())
    story.append(Paragraph("Model and scenario inputs", style_h2))

    # Config table
    rows = [["Parameter", "Value"]]
    for k in ["beta", "S_star", "horizon_years", "start_year", "inertia", "pre_maturity_share_cap", "discount_rate"]:
        if k in config:
            rows.append([k, str(config[k])])
    t = Table(rows, colWidths=[2.5 * inch, 4.0 * inch])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 0.2 * inch))

    params = config.get("params", {}) if isinstance(config.get("params", {}), dict) else {}
    if params:
        story.append(Paragraph("Segment parameters", style_h2))
        rows2 = [["Parameter", "Value"]]
        for k in sorted(params.keys()):
            rows2.append([k, str(params[k])])
        t2 = Table(rows2, colWidths=[3.0 * inch, 3.5 * inch])
        t2.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        story.append(t2)

    doc.build(story)
