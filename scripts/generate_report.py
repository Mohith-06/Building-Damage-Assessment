import os
import json
from datetime import datetime
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                 Table, TableStyle, PageBreak, HRFlowable)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

CLASS_COLORS_HEX = {
    "no-damage": "#22C55E",
    "minor-damage": "#EAB308",
    "major-damage": "#F97316",
    "destroyed": "#EF4444",
}

DARK = HexColor("#111827")
GRAY = HexColor("#6B7280")
LIGHTGRAY = HexColor("#F3F4F6")
BORDER = HexColor("#E5E7EB")


def build_summary_chart(counts, out_path):
    labels = ["no-damage", "minor-damage", "major-damage", "destroyed"]
    values = [counts.get(l, 0) for l in labels]
    colors = [CLASS_COLORS_HEX[l] for l in labels]

    plt.figure(figsize=(6.2, 3.2))
    bars = plt.bar(labels, values, color=colors, width=0.6)
    plt.title("Damage distribution", fontsize=12, color="#111827")
    for b, v in zip(bars, values):
        plt.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=9)
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def styles_setup():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("t", parent=styles["Title"], fontSize=26, textColor=DARK, spaceAfter=4),
        "subtitle": ParagraphStyle("s", parent=styles["Normal"], fontSize=12, textColor=GRAY, spaceAfter=18),
        "section": ParagraphStyle("sec", parent=styles["Heading2"], fontSize=15, textColor=DARK, spaceBefore=14, spaceAfter=8),
        "body": ParagraphStyle("b", parent=styles["Normal"], fontSize=10, textColor=HexColor("#374151"), leading=14),
        "card_title": ParagraphStyle("ct", parent=styles["Normal"], fontSize=11, textColor=DARK, spaceAfter=2),
    }


def generate_pdf(results_json_path, annotated_image_path, gradcam_dir, output_pdf_path,
                  disaster_name="Unnamed scene"):
    with open(results_json_path) as f:
        data = json.load(f)

    buildings = data["buildings"]
    counts = data["counts"]
    total = data["total_buildings"]
    damaged = [b for b in buildings if b["class_name"] != "no-damage"]
    undamaged = [b for b in buildings if b["class_name"] == "no-damage"]

    chart_path = os.path.join(os.path.dirname(output_pdf_path), "_summary_chart.png")
    build_summary_chart(counts, chart_path)

    doc = SimpleDocTemplate(output_pdf_path, pagesize=A4,
                             topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                             leftMargin=1.8 * cm, rightMargin=1.8 * cm)
    s = styles_setup()
    elements = []

    # --- Cover ---
    elements.append(Spacer(1, 1.5 * cm))
    elements.append(Paragraph("Building Damage Assessment Report", s["title"]))
    elements.append(Paragraph(disaster_name, s["subtitle"]))
    elements.append(Paragraph(f"Generated {datetime.now().strftime('%d %B %Y, %H:%M')}", s["body"]))
    elements.append(Spacer(1, 0.9 * cm))

    summary_data = [
        ["Total buildings", "No-damage", "Minor", "Major", "Destroyed"],
        [str(total), str(counts.get("no-damage", 0)), str(counts.get("minor-damage", 0)),
         str(counts.get("major-damage", 0)), str(counts.get("destroyed", 0))]
    ]
    t = Table(summary_data, colWidths=[3.2 * cm] * 5)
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
    elements.append(Image(chart_path, width=15 * cm, height=7.7 * cm))
    elements.append(Spacer(1, 0.6 * cm))

    if os.path.exists(annotated_image_path):
        elements.append(Paragraph("Annotated scene", s["section"]))
        img = PILImage.open(annotated_image_path)
        ratio = img.height / img.width
        w = 16.5 * cm
        h = min(w * ratio, 17 * cm)
        w = h / ratio if h == 17 * cm else w
        elements.append(Image(annotated_image_path, width=w, height=h))

    elements.append(PageBreak())

    # --- Damaged building detail cards ---
    elements.append(Paragraph(f"Damaged buildings — detail ({len(damaged)})", s["section"]))
    if not damaged:
        elements.append(Paragraph("No damaged buildings detected in this scene.", s["body"]))
    for b in damaged:
        color_hex = CLASS_COLORS_HEX.get(b["class_name"], "#6B7280")
        gradcam_file = b.get("gradcam_path")
        gradcam_path = os.path.join(os.path.dirname(gradcam_dir), gradcam_file) if gradcam_file else None

        elements.append(Paragraph(f'Building {b["building_id"]}', s["card_title"]))
        elements.append(Paragraph(
            f'<font color="{color_hex}"><b>{b["class_name"].upper()}</b></font> '
            f'&nbsp;&nbsp; Confidence: {int(b["confidence"] * 100)}%',
            s["body"]
        ))
        if gradcam_path and os.path.exists(gradcam_path):
            elements.append(Spacer(1, 0.15 * cm))
            elements.append(Image(gradcam_path, width=5 * cm, height=5 * cm))
        elements.append(Spacer(1, 0.3 * cm))
        elements.append(HRFlowable(width="100%", thickness=0.5, color=BORDER))
        elements.append(Spacer(1, 0.3 * cm))

    # --- No-damage summary table ---
    if undamaged:
        elements.append(PageBreak())
        elements.append(Paragraph(f"No-damage buildings — summary ({len(undamaged)})", s["section"]))
        table_data = [["Building ID", "Confidence"]]
        for b in undamaged:
            table_data.append([str(b["building_id"]), f'{int(b["confidence"] * 100)}%'])
        nd_table = Table(table_data, colWidths=[8 * cm, 8 * cm])
        nd_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), DARK),
            ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#FFFFFF"), LIGHTGRAY]),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        elements.append(nd_table)

    doc.build(elements)
    print(f"Saved PDF: {output_pdf_path}")


if __name__ == "__main__":
    RESULTS_JSON = r"D:\Building-Damage-Assessment-2\outputs\inference_test\results.json"
    ANNOTATED_IMG = r"D:\Building-Damage-Assessment-2\outputs\inference_test\annotated_result.png"
    GRADCAM_DIR = r"D:\Building-Damage-Assessment-2\outputs\inference_test\gradcam"
    OUTPUT_PDF = r"D:\Building-Damage-Assessment-2\outputs\inference_test\damage_report.pdf"

    generate_pdf(RESULTS_JSON, ANNOTATED_IMG, GRADCAM_DIR, OUTPUT_PDF,
                 disaster_name="Hurricane Florence — Test Scene")