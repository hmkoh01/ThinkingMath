"""
PDF generator for geometry practice test.
Reads output/questions.json and produces a formatted A4 PDF.
"""
import json
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage,
    Table, TableStyle, PageBreak, KeepTogether,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from PIL import Image as PILImage

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
JSON_PATH = os.path.join(OUTPUT_DIR, "questions.json")
PDF_PATH = os.path.join(OUTPUT_DIR, "geometry_practice_test.pdf")

PAGE_W, PAGE_H = A4
MARGIN = 2 * cm
MAX_IMG_W = 10 * cm
MAX_IMG_H = 7 * cm


def get_image_dimensions(img_path):
    """Return scaled (width, height) for an image fitting within MAX bounds."""
    try:
        with PILImage.open(img_path) as im:
            orig_w, orig_h = im.size
        scale = min(MAX_IMG_W / orig_w, MAX_IMG_H / orig_h)
        return orig_w * scale, orig_h * scale
    except Exception:
        return MAX_IMG_W, MAX_IMG_H


def build_styles():
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ExamTitle",
        parent=styles["Heading1"],
        fontSize=18,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontSize=11,
        alignment=TA_CENTER,
        spaceAfter=2,
        textColor=colors.grey,
    )
    unit_style = ParagraphStyle(
        "UnitHeader",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#555555"),
        spaceBefore=4,
        spaceAfter=2,
        fontName="Helvetica-Oblique",
    )
    qnum_style = ParagraphStyle(
        "QuestionNum",
        parent=styles["Normal"],
        fontSize=11,
        fontName="Helvetica-Bold",
        spaceBefore=8,
        spaceAfter=2,
    )
    qtext_style = ParagraphStyle(
        "QuestionText",
        parent=styles["Normal"],
        fontSize=10.5,
        leading=15,
        spaceAfter=4,
    )
    note_style = ParagraphStyle(
        "DiagramNote",
        parent=styles["Normal"],
        fontSize=8.5,
        textColor=colors.grey,
        fontName="Helvetica-Oblique",
        spaceAfter=4,
        alignment=TA_CENTER,
    )
    option_style = ParagraphStyle(
        "Option",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        leftIndent=6,
    )
    answer_key_style = ParagraphStyle(
        "AnswerKey",
        parent=styles["Heading2"],
        fontSize=13,
        spaceBefore=10,
        spaceAfter=6,
        alignment=TA_CENTER,
    )
    return {
        "title": title_style,
        "subtitle": subtitle_style,
        "unit": unit_style,
        "qnum": qnum_style,
        "qtext": qtext_style,
        "note": note_style,
        "option": option_style,
        "answer_key": answer_key_style,
        "normal": styles["Normal"],
    }


def build_option_table(options, style):
    """Render 5 options in a 2-column table layout."""
    if not options:
        return None

    # Pad to even number for 2-col layout
    padded = list(options)
    if len(padded) % 2 == 1:
        padded.append("")

    rows = []
    for j in range(0, len(padded), 2):
        left = Paragraph(padded[j], style["option"])
        right = Paragraph(padded[j + 1] if j + 1 < len(padded) else "", style["option"])
        rows.append([left, right])

    col_w = (PAGE_W - 2 * MARGIN) / 2
    tbl = Table(rows, colWidths=[col_w, col_w])
    tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
    ]))
    return tbl


def question_block(q, styles):
    """Return a list of flowables for one question."""
    elements = []

    elements.append(Paragraph(f"Section: {q.get('unit', '')}", styles["unit"]))
    n = q.get("number", "?")
    elements.append(Paragraph(f"Question {n}", styles["qnum"]))

    qtext = q.get("question") or q.get("raw", "")[:300]
    if not qtext:
        qtext = "(No question text extracted — see raw output)"
    elements.append(Paragraph(qtext, styles["qtext"]))

    # Image
    img_path = q.get("image")
    if img_path and os.path.exists(img_path):
        elements.append(Paragraph("[Diagram — not to scale]", styles["note"]))
        iw, ih = get_image_dimensions(img_path)
        img_elem = RLImage(img_path, width=iw, height=ih, hAlign="CENTER")
        elements.append(img_elem)
        elements.append(Spacer(1, 0.2 * cm))

    # Options
    options = q.get("options", [])
    if options:
        tbl = build_option_table(options, styles)
        if tbl:
            elements.append(tbl)
    else:
        # Fallback: raw text for options not parsed
        raw = q.get("raw", "")
        import re
        found = re.findall(r"[(\[]?([A-E])[).\]]\s*[^\n]+", raw)
        for opt in found[:5]:
            elements.append(Paragraph(opt, styles["option"]))

    elements.append(Spacer(1, 0.3 * cm))
    return elements


def build_answer_key(questions, styles):
    """Build answer key table flowable."""
    elements = []
    elements.append(Paragraph("Answer Key", styles["answer_key"]))

    data = [["Q", "Unit", "Answer"]]
    for q in questions:
        ans = q.get("answer") or "—"
        data.append([str(q.get("number", "?")), q.get("unit", ""), ans])

    col_widths = [1.5 * cm, 8 * cm, 3 * cm]
    tbl = Table(data, colWidths=col_widths)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E4057")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2F7")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(tbl)
    return elements


def main():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    styles = build_styles()

    doc = SimpleDocTemplate(
        PDF_PATH,
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
        title="Y7 Selective School Geometry Practice Test",
        author="GeoUni",
    )

    story = []

    # Cover / header
    story.append(Paragraph("Year 7 Selective High School", styles["title"]))
    story.append(Paragraph("Geometry Practice Test", styles["title"]))
    story.append(Paragraph(
        "Topics: Angles &amp; Position · Perimeter &amp; Area · 2D &amp; 3D Shapes",
        styles["subtitle"],
    ))
    story.append(Paragraph(
        f"Total: {len(questions)} questions &nbsp;|&nbsp; Multiple choice (A–E)",
        styles["subtitle"],
    ))
    story.append(Spacer(1, 0.6 * cm))

    # Pair questions: 2 per page
    for idx in range(0, len(questions), 2):
        block = []
        block.extend(question_block(questions[idx], styles))
        if idx + 1 < len(questions):
            block.extend(question_block(questions[idx + 1], styles))
        story.append(KeepTogether(block))
        if idx + 2 < len(questions):
            story.append(PageBreak())

    # Answer key on new page
    story.append(PageBreak())
    story.extend(build_answer_key(questions, styles))

    doc.build(story)
    print(f"PDF saved to: {PDF_PATH}")

    # Summary
    n_img = sum(1 for q in questions if q.get("image") and os.path.exists(q["image"]))
    print(f"Questions: {len(questions)}, Images included: {n_img}/{len(questions)}")


if __name__ == "__main__":
    main()
