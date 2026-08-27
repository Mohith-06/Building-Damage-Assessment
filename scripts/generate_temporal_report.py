import os
import json
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                 Table, TableStyle, PageBreak)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

TREND_COLORS = {
    "worsening": "#EF4444",
    "improving": "#22C55E",
    "stable": "#6B7280",
    "fluctuating": "#EAB308",
}

DARK = HexColor("#111827")
GRAY = HexColor("#6B7280")
LIGHTGRAY = HexColor("#F3F4F6")
BORDER = HexColor("#E5E7EB")


def generate_temporal_pdf(temporal_json_path, chart_path, output_pdf_path, disaster_name="Unnamed scene"):
    with open(temporal_json_path) as f:
        data = json.load(f)

    days = data["days"]
    buildings = data["buildings"]

    trend_counts = {}
    for b in buildings:
        trend_counts[b["trend"]] = trend_counts.get(b["trend"], 0) + 1

    doc = SimpleDocTemplate(output_pdf_path, pagesize=A4,
                             topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                             leftMargin=1.8 * cm, rightMargin=1.8 * cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("t", parent=styles["Title"], fontSize=26, textColor=DARK, spaceAfter=4)
    subtitle_style = ParagraphStyle("s", parent=styles["Normal"], fontSize=12, textColor=GRAY, spaceAfter=18)
    section_style = ParagraphStyle("sec", parent=styles["Heading2"], fontSize=15, textColor=DARK, spaceBefore=14, spaceAfter=8)
    body_style = ParagraphStyle("b", parent=styles["Normal"], fontSize=10, textColor=HexColor("#374151"), leading=14)

    elements = []
    elements.append(Spacer(1, 1.5 * cm))
    elements.append(Paragraph("Temporal Damage Progression Report", title_style))
    elements.append(Paragraph(disaster_name, subtitle_style))
    elements.append(Paragraph(f"Timeline: {' → '.join(days)}", body_style))
    elements.append(Paragraph(f"Generated {datetime.now().strftime('%d %B %Y, %H:%M')}", body_style))
    elements.append(Spacer(1, 0.9 * cm))

    trend_data = [["Worsening", "Improving", "Stable", "Fluctuating"],
                  [str(trend_counts.get("worsening", 0)), str(trend_counts.get("improving", 0)),
                   str(trend_counts.get("stable", 0)), str(trend_counts.get("fluctuating", 0))]]
    t = Table(trend_data, colWidths=[4 * cm] * 4)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
        ("BACKGROUND", (0, 1), (-1, 1), LIGHTGRAY),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    elements.append(t)
    elements.append(Spacer(1, 0.7 * cm))

    if os.path.exists(chart_path):
        elements.append(Paragraph("Average severity over time", section_style))
        elements.append(Image(chart_path, width=15.5 * cm, height=9.7 * cm))

    elements.append(PageBreak())
    elements.append(Paragraph("Per-building trend detail", section_style))

    table_header = ["ID"] + days + ["Trend"]
    table_rows = [table_header]
    for b in buildings:
        row = [str(b["building_id"])]
        for day_entry in b["timeline"]:
            row.append(day_entry["class_name"])
        row.append(b["trend"].upper())
        table_rows.append(row)

    col_widths = [1.5 * cm] + [3 * cm] * len(days) + [3 * cm]
    detail_table = Table(table_rows, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#FFFFFF"), LIGHTGRAY]),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    for i, b in enumerate(buildings, start=1):
        trend_hex = TREND_COLORS.get(b["trend"], "#6B7280")
        style_cmds.append(("TEXTCOLOR", (-1, i), (-1, i), HexColor(trend_hex)))
        style_cmds.append(("FONTNAME", (-1, i), (-1, i), "Helvetica-Bold"))
    detail_table.setStyle(TableStyle(style_cmds))
    elements.append(detail_table)

    doc.build(elements)
    print(f"Saved PDF: {output_pdf_path}")


if __name__ == "__main__":
    TEMPORAL_JSON = r"D:\Building-Damage-Assessment-2\outputs\temporal_test\temporal_results.json"
    CHART_PATH = r"D:\Building-Damage-Assessment-2\outputs\temporal_test\severity_trend.png"
    OUTPUT_PDF = r"D:\Building-Damage-Assessment-2\outputs\temporal_test\temporal_report.pdf"

    generate_temporal_pdf(TEMPORAL_JSON, CHART_PATH, OUTPUT_PDF,
                          disaster_name="Hurricane Florence — Test Scene")