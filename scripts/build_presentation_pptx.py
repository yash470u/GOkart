"""Generate the complete 25-slide GOkart Final Project Presentation (.pptx) with logos, diagrams, charts & UI screenshots."""

from __future__ import annotations

from pathlib import Path
from PIL import Image as PilImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt


ROOT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT_DIR / "storage" / "artifacts" / "report_assets"
DIAGRAMS_DIR = ASSETS_DIR / "diagrams"
SHOTS_DIR = ASSETS_DIR / "screenshots"
LOGOS_DIR = ASSETS_DIR / "logos"
REPORT_DIR = ROOT_DIR / "report"

# Brand Palette (forest-green editorial rubric style)
C_DARK_GREEN = RGBColor(17, 56, 37)       # #113825
C_MID_GREEN = RGBColor(25, 111, 75)       # #196F4B
C_MINT_BG = RGBColor(239, 246, 242)       # #EFF6F2
C_MINT_BORDER = RGBColor(74, 138, 108)    # #4A8A6C
C_AMBER_BG = RGBColor(253, 240, 224)      # #FDF0E0
C_AMBER_BORDER = RGBColor(194, 107, 41)   # #C26B29
C_CANVAS = RGBColor(250, 251, 249)        # #FAFBF9
C_WHITE = RGBColor(255, 255, 255)
C_INK = RGBColor(28, 36, 32)              # #1C2420
C_MUTED = RGBColor(92, 104, 98)           # #5C6862
C_LIGHT_BORDER = RGBColor(213, 224, 218)  # #D5E0DA
C_RED_STAT = RGBColor(176, 48, 56)        # #B03038
C_BLUE_STAT = RGBColor(44, 98, 165)       # #2C62A5

FONT_SERIF = "Georgia"
FONT_SANS = "Calibri"


def set_slide_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    border_color: RGBColor | None = None,
    border_pt: float = 1.25,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_text_box(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str = "",
    font_name: str = FONT_SANS,
    font_size: float = 14,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_INK,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    if text:
        lines = text.split("\n")
        for li, line in enumerate(lines):
            p = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            r = p.add_run()
            r.text = line
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = color
    return tb


def add_card_text(
    shape,
    title: str | None = None,
    body: str = "",
    title_size: float = 14,
    body_size: float = 13,
    title_color: RGBColor = C_MID_GREEN,
    body_color: RGBColor = C_INK,
    align: PP_ALIGN = PP_ALIGN.CENTER,
    valign: MSO_ANCHOR = MSO_ANCHOR.MIDDLE,
    title_font: str = FONT_SANS,
    body_font: str = FONT_SANS,
    body_bold: bool = False,
) -> None:
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.08)
    tf.margin_bottom = Inches(0.08)
    first = True
    if title is not None:
        p = tf.paragraphs[0]
        p.alignment = align
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = title
        r.font.name = title_font
        r.font.size = Pt(title_size)
        r.font.bold = True
        r.font.color.rgb = title_color
        first = False
    if body:
        for line in body.split("\n"):
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.alignment = align
            p.space_after = Pt(2)
            r = p.add_run()
            r.text = line
            r.font.name = body_font
            r.font.size = Pt(body_size)
            r.font.bold = body_bold
            r.font.color.rgb = body_color


def add_bullets(
    slide,
    items: list[str] | list[tuple[str, str]],
    left: float = 0.55,
    top: float = 1.45,
    width: float = 4.35,
    height: float = 5.15,
    font_size: float = 15.5,
    space_after: float = 12,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.02)

    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.22

        r_bul = p.add_run()
        r_bul.text = "•  "
        r_bul.font.name = FONT_SANS
        r_bul.font.size = Pt(font_size)
        r_bul.font.bold = True
        r_bul.font.color.rgb = C_MID_GREEN

        if isinstance(item, tuple):
            lead, rest = item
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_SANS
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = C_INK

            r_rest = p.add_run()
            r_rest.text = rest
            r_rest.font.name = FONT_SANS
            r_rest.font.size = Pt(font_size)
            r_rest.font.color.rgb = C_INK
        else:
            r = p.add_run()
            r.text = item
            r.font.name = FONT_SANS
            r.font.size = Pt(font_size)
            r.font.color.rgb = C_INK


def add_header_and_footer(
    slide,
    badge: str,
    title: str,
    source_text: str,
    slide_num: int,
) -> None:
    set_slide_bg(slide, C_CANVAS)

    badge_shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.55), Inches(0.36), Inches(0.60), Inches(0.60))
    badge_shp.fill.solid()
    badge_shp.fill.fore_color.rgb = C_MID_GREEN
    badge_shp.line.fill.background()
    badge_shp.shadow.inherit = False
    tf = badge_shp.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = badge
    r.font.name = FONT_SANS
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = C_WHITE

    add_text_box(
        slide,
        left=1.30,
        top=0.35,
        width=11.45,
        height=0.65,
        text=title,
        font_name=FONT_SERIF,
        font_size=26,
        bold=True,
        color=C_DARK_GREEN,
        valign=MSO_ANCHOR.MIDDLE,
    )

    add_text_box(
        slide,
        left=0.55,
        top=6.98,
        width=10.5,
        height=0.34,
        text=source_text,
        font_name=FONT_SANS,
        font_size=10,
        color=C_MUTED,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_text_box(
        slide,
        left=11.8,
        top=6.98,
        width=0.95,
        height=0.34,
        text=str(slide_num),
        font_name=FONT_SANS,
        font_size=10.5,
        bold=True,
        color=C_MUTED,
        align=PP_ALIGN.RIGHT,
        valign=MSO_ANCHOR.MIDDLE,
    )


def add_picture_fit(
    slide,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    frame_fill: RGBColor | None = C_WHITE,
    frame_border: RGBColor | None = C_LIGHT_BORDER,
    pad: float = 0.08,
):
    if frame_fill is not None:
        add_rect(slide, left, top, max_w, max_h, frame_fill, border_color=frame_border, border_pt=1.0, rounded=True)

    avail_w = max_w - 2 * pad
    avail_h = max_h - 2 * pad
    with PilImage.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    w = avail_w
    h = w / ratio
    if h > avail_h:
        h = avail_h
        w = h * ratio

    px = left + (max_w - w) / 2.0
    py = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def set_cell_border(cell, color_hex: str = "D5E0DA", width_pt: float = 0.75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    w_emu = str(int(width_pt * 12700))
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        for old in tcPr.findall(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{edge}"):
            tcPr.remove(old)
        ln = parse_xml(
            f'<a:{edge} {nsdecls("a")} w="{w_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
            f'</a:{edge}>'
        )
        tcPr.append(ln)


def add_styled_table(
    slide,
    headers: list[str],
    rows: list[list[str]],
    left: float,
    top: float,
    width: float,
    row_height: float = 0.44,
    col_widths: list[float] | None = None,
    font_size: float = 12.5,
    highlight_rows: dict[int, RGBColor] | None = None,
    col_aligns: list[PP_ALIGN] | None = None,
):
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(row_height * n_rows)
    )
    tbl = shape.table
    tbl.first_row = False
    tbl.horz_banding = False

    if col_widths:
        for ci, cw in enumerate(col_widths):
            tbl.columns[ci].width = Inches(cw)

    for ci, h_text in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_DARK_GREEN
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        set_cell_border(cell, "113825", 0.75)
        p = cell.text_frame.paragraphs[0]
        p.alignment = col_aligns[ci] if col_aligns else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_SANS
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, row in enumerate(rows, start=1):
        bg_color = (highlight_rows or {}).get(ri - 1)
        if bg_color is None:
            bg_color = C_MINT_BG if ri % 2 == 1 else C_WHITE
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_color
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_border(cell, "D5E0DA", 0.75)
            p = cell.text_frame.paragraphs[0]
            p.alignment = col_aligns[ci] if col_aligns else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_SANS
            r.font.size = Pt(font_size)
            r.font.bold = (highlight_rows is not None and (ri - 1) in highlight_rows and ci == 0)
            r.font.color.rgb = C_INK
    return shape


def add_arrow_connector(slide, x1: float, y1: float, x2: float, y2: float, color: RGBColor = C_MUTED, pt: float = 1.75):
    conn = slide.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(pt)
    ln = conn.line._get_or_add_ln()
    ln.append(parse_xml(f'<a:tailEnd {nsdecls("a")} type="triangle" w="med" len="med"/>'))
    return conn


def add_notes(slide, notes: str) -> None:
    slide.notes_slide.notes_text_frame.text = notes


def build_deck() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: COVER SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_DARK_GREEN)

    # Compact institutional badge strip with snug KCC & AKTU logos
    add_rect(s1, 0.72, 0.48, 1.92, 0.92, C_WHITE, border_color=C_AMBER_BORDER, border_pt=1.5)
    add_picture_fit(s1, LOGOS_DIR / "kcc_logo.png", 0.80, 0.54, 0.80, 0.80, frame_fill=None, pad=0.0)
    add_picture_fit(s1, LOGOS_DIR / "aktu_logo.png", 1.72, 0.54, 0.82, 0.80, frame_fill=None, pad=0.0)
    add_text_box(
        s1, 2.82, 0.54, 5.85, 0.80,
        "KCC INSTITUTE OF TECHNOLOGY AND MANAGEMENT\nDr. A.P.J. Abdul Kalam Technical University, Lucknow · Session 2025–2026",
        font_size=12, bold=True, color=RGBColor(214, 232, 222), valign=MSO_ANCHOR.MIDDLE, line_spacing=1.25,
    )

    add_text_box(
        s1, 0.72, 1.72, 8.2, 1.75,
        "GOkart: Continual Learning\nGrocery Recognition",
        font_name=FONT_SERIF, font_size=40, bold=True, color=C_WHITE,
    )
    add_text_box(
        s1, 0.72, 3.55, 8.2, 0.55,
        "Class-Incremental SKU Recognition Using Elastic Weight Consolidation (EWC)",
        font_size=17.5, color=RGBColor(228, 240, 233),
    )
    add_text_box(
        s1, 0.72, 4.30, 8.2, 1.75,
        "Team Members:  Shivansh Saxena · Bhumika · Yash Gupta · Aadarsh Mishra\n"
        "Project Guide:   Mr. Faheem Khan (Assistant Professor, Dept. of CSE)\n"
        "Department of Computer Science & Engineering · Greater Noida",
        font_size=15, color=RGBColor(200, 220, 210), line_spacing=1.35,
    )

    stage_cards = [
        ("+15 SKUs  →  81 Total (Stage 5)", False),
        ("+15 SKUs  →  66 Total (Stage 4)", False),
        ("+15 SKUs  →  51 Total (Stage 3)", False),
        ("+15 SKUs  →  36 Total (Stage 2)", False),
        ("Stage 1:  21 Base SKUs", True),
    ]
    for idx, (label, is_bold) in enumerate(stage_cards):
        cy = 1.15 + idx * 1.10
        card = add_rect(s1, 9.25, cy, 3.45, 0.88, C_WHITE, border_color=C_AMBER_BORDER, border_pt=2.0)
        add_card_text(card, title=None, body=label, body_size=15.5 if not is_bold else 16, body_color=C_DARK_GREEN, body_bold=is_bold)

    add_text_box(
        s1, 0.72, 6.85, 11.9, 0.35,
        "Full-Stack Platform · PyTorch 2.11 + CUDA RTX 4050 · FastAPI + SQLite · Next.js 14 · GroceryStoreDataset (81 SKUs, 5,421 Images)",
        font_size=10.5, color=RGBColor(170, 198, 182),
    )
    add_notes(s1, "Welcome the panel. Introduce GOkart: a continual learning grocery recognition platform built with Elastic Weight Consolidation at KCC Institute under Mr. Faheem Khan.")

    # =========================================================================
    # SLIDE 2: 1. PAPER OVERVIEW
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header_and_footer(s2, "1", "Paper Overview", "Source: GOkart IEEE Review Manuscript §I & Executed Benchmark Summary", 2)
    add_bullets(s2, [
        ("Title:", "GOkart: A Continual Learning Platform for Incremental Grocery Product Recognition Using EWC"),
        ("Authors:", "Shivansh Saxena, Bhumika, Yash Gupta, Aadarsh Mishra & Faheem Khan (Dept. of CSE, KCCITM)"),
        ("Year & Type:", "2026 — Pre-experimental IEEE-format framework paper implemented & verified in this FYP"),
        ("Core Problem:", "Adding new grocery SKUs causes catastrophic forgetting when fine-tuning sequentially — old-class accuracy drops to 0.48%"),
    ], font_size=16, space_after=14)

    b1 = add_rect(s2, 5.65, 1.55, 6.35, 1.15, C_MINT_BG, C_MINT_BORDER)
    add_card_text(b1, "1. Retail Catalogue Expands Continually", "New seasonal SKUs and redesigned packaging arrive", title_size=15, title_color=C_DARK_GREEN, body_size=14)
    b2 = add_rect(s2, 5.65, 3.20, 6.35, 1.15, C_MINT_BG, C_MINT_BORDER)
    add_card_text(b2, "2. Naive Fix Fine-Tunes on New SKUs Only", "Gradient updates overwrite prior product features", title_size=15, title_color=C_DARK_GREEN, body_size=14)
    b3 = add_rect(s2, 5.65, 4.85, 6.35, 1.25, C_AMBER_BG, C_AMBER_BORDER)
    add_card_text(b3, "3. Result: Catastrophic Forgetting", "Old-SKU accuracy collapses to 0.48% (Φ_T = 76.52%)\nGOkart applies Fisher EWC with zero archived photos", title_size=15.5, title_color=C_INK, body_size=14)
    add_arrow_connector(s2, 8.82, 2.70, 8.82, 3.20, C_MID_GREEN)
    add_arrow_connector(s2, 8.82, 4.35, 8.82, 4.85, C_AMBER_BORDER)
    add_notes(s2, "Explain the paper metadata cleanly: authored at KCCITM in 2026, addressing catastrophic forgetting in continually expanding grocery catalogs where fine-tuning wipes old-SKU accuracy to 0.48%.")

    # =========================================================================
    # SLIDE 3: 2. OBJECTIVE / RESEARCH PROBLEM
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header_and_footer(s3, "2", "Objective / Research Problem", "Source: Review Paper §IV (Problem Formulation & Hypotheses H1–H3)", 3)
    add_bullets(s3, [
        ("No Task ID at Test:", "Class-Incremental Learning (CIL) predicts across all C₁:t SKUs (21 → 81)"),
        ("Learn New SKUs:", "Adapt accurately to each newly introduced disjoint product batch"),
        ("Keep Earlier SKUs:", "Protect prior weights without storing or replaying old images"),
        ("Fair Cost Audit:", "Measure storage bytes S, train time, & latency alongside accuracy"),
        ("Controlled Test:", "Evaluate EWC against equal Sequential Fine-Tuning (λ = 0)"),
    ], font_size=15.5, space_after=13)

    tri = [
        ("Plasticity", "Learn new SKUs\n(A_new)", 5.20),
        ("Stability", "Keep old SKUs\n(A_old)", 7.75),
        ("Efficiency", "Bound bytes S &\ninference ms", 10.30),
    ]
    for t_head, t_sub, tx in tri:
        c = add_rect(s3, tx, 1.50, 2.40, 1.38, C_MINT_BG, C_MINT_BORDER)
        add_card_text(c, t_head, t_sub, title_size=16, title_color=C_DARK_GREEN, body_size=14)

    add_styled_table(
        s3,
        headers=["Hypothesis", "Testable Statement Evaluated in Benchmark"],
        rows=[
            ["H1", "EWC lowers forgetting vs. Sequential FT (λ = 0) for an appropriate range of λ"],
            ["H2", "Excessively large λ over-stiffens parameters and degrades new-SKU accuracy A_new"],
            ["H3", "Standalone EWC leaves a measurable classifier imbalance between old and new classes"],
        ],
        left=5.20, top=3.20, width=7.50, row_height=0.72,
        col_widths=[1.45, 6.05], font_size=14,
    )
    add_notes(s3, "State that checkout scanners have no task ID at test time. Highlight the three-way trade-off and hypotheses H1-H3.")

    # =========================================================================
    # SLIDE 4: 3. METHODOLOGY / APPROACH: DATA AND SETUP
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header_and_footer(s4, "3", "Methodology / Approach: Dataset & Setup", "Source: grocery_store_seed42_manifest.json & data_pipeline.py", 4)
    add_bullets(s4, [
        ("Dataset:", "GroceryStoreDataset — 81 SKUs, 5,421 images (2,640 train / 296 val / 2,485 test; seed=42)"),
        ("Stage Split:", "5 mutually disjoint stages: 21 + 15 + 15 + 15 + 15 SKUs (stage-only val)"),
        ("Preprocessing:", "224×224 RGB, ImageNet norm; GPU Crop, HFlip, & ColorJitter"),
        ("Training Setup:", "ResNet-18 (11.23M params), AdamW lr = 3e-4, batch = 32, 8 epochs/stage, Fisher 512 samples"),
        ("Hardware:", "RTX 4050 (6 GB VRAM), PyTorch 2.11.0+cu128, AMP FP16"),
    ], font_size=15, space_after=11)

    add_picture_fit(s4, ASSETS_DIR / "fig_1_1_sample_skus.png", 5.20, 1.48, 7.55, 2.55, frame_fill=C_WHITE, frame_border=C_LIGHT_BORDER, pad=0.06)

    stage_info = [
        ("Stage 1", "21 SKUs\n\n623 test", True),
        ("Stage 2", "+15 SKUs\n\n1,136 cum.", False),
        ("Stage 3", "+15 SKUs\n\n1,585 cum.", False),
        ("Stage 4", "+15 SKUs\n\n2,100 cum.", False),
        ("Stage 5", "+15 SKUs\n\n2,485 cum.", False),
    ]
    for si, (st_lbl, st_body, is_first) in enumerate(stage_info):
        sx = 5.20 + si * 1.53
        c = add_rect(
            s4, sx, 4.30, 1.41, 1.85,
            C_AMBER_BG if is_first else C_MINT_BG,
            C_AMBER_BORDER if is_first else C_MINT_BORDER,
        )
        add_card_text(c, st_lbl, st_body, title_size=13.5, title_color=C_DARK_GREEN, body_size=13)
    add_arrow_connector(s4, 5.25, 6.38, 12.68, 6.38, C_MUTED, 1.5)
    add_text_box(s4, 5.20, 6.45, 7.55, 0.35, "Cumulative no-task-ID test evaluation grows cleanly after every stage (C₁:t)", font_size=11.5, italic=True, color=C_MUTED, align=PP_ALIGN.CENTER)
    add_notes(s4, "Detail the verified dataset split and preprocessing: 81 classes, 5,421 images resized to 224x224, ResNet-18 backbone, AdamW at 3e-4, batch size 32, and RTX 4050 AMP FP16.")

    # =========================================================================
    # SLIDE 5: 3. METHODOLOGY / APPROACH: INCREMENTAL WORKFLOW
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header_and_footer(s5, "3", "Methodology / Approach: Incremental Workflow", "Source: EWC Pipeline Architecture (fig_3_3_ewc_pipeline.png) & trainer.py", 5)
    add_bullets(s5, [
        ("Stage 1:", "Train ResNet-18 + 21-class linear head using standard cross-entropy"),
        ("Fisher Pass:", "Estimate per-sample diagonal Fisher (512 samples, batch=1) & save anchor θ*"),
        ("Head Expansion:", "Append 15 unpenalized output rows; keep prior rows bit-for-bit intact"),
        ("EWC Update:", "Train on current stage images only with quadratic spring penalty"),
        ("Cumulative Eval:", "Test across all seen SKUs C₁:t (no task ID); save state & repeat"),
    ], font_size=15.5, space_after=13)
    add_picture_fit(s5, DIAGRAMS_DIR / "fig_3_3_ewc_pipeline.png", 5.15, 1.42, 7.60, 5.30)
    add_notes(s5, "Walk step-by-step through the incremental loop shown in Figure 3.3: initial training, per-sample Fisher pass, unpenalized head expansion, regularized training, and cumulative evaluation.")

    # =========================================================================
    # SLIDE 6: 4. MODELS / ARCHITECTURE: ALGORITHMS COMPARED
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header_and_footer(s6, "4", "Models / Architecture: Algorithms Compared", "Source: backbone.py, baselines.py & run_benchmark.py (13 Runs)", 6)
    add_bullets(s6, [
        ("Backbone (g_φ):", "timm ResNet-18 (11,227,685 params at 81 SKUs; supports ResNet-34/50, MobileNetV3, ConvNeXt)"),
        ("Classifier (h_ψ):", "ExpandableClassifierHead supporting linear or cosine (scale=16) logits"),
        ("13 Benchmark Runs:", "Controlled comparison under seed=42, batch=32, lr=3e-4, 8 epochs"),
        ("EWC Variants:", "Separate (λ ∈ {5..5000}), Online (γ=0.9), Empirical Fisher, Weight Align, Cosine"),
        ("Benchmarks:", "SeqFT (lower baseline), LwF, iCaRL (200 exemplars), & Joint (non-CIL upper)"),
    ], font_size=15, space_after=12)

    add_styled_table(
        s6,
        headers=["Method", "Old-Class Protection Mechanism", "Old Images", "Role"],
        rows=[
            ["Sequential FT", "None (λ = 0)", "0 MB", "Lower Baseline"],
            ["Separate EWC", "Diagonal Fisher penalty, one (θ*, F) pair per stage", "0 MB", "Proposed"],
            ["Online EWC", "Single running Fisher F̃ = γF̃ + Fₜ (γ = 0.9)", "0 MB", "Proposed (Compact)"],
            ["LwF", "Logit knowledge distillation from Stage t−1 teacher", "0 MB", "Distillation Ref."],
            ["iCaRL", "200 herding exemplars + nearest-mean / distillation", "4.36 MB", "Replay Comparison"],
            ["Joint Upper", "Offline training on all 81 SKUs simultaneously", "All Photos", "Upper Bound"],
        ],
        left=5.15, top=1.50, width=7.60, row_height=0.72,
        col_widths=[1.40, 3.65, 1.05, 1.50], font_size=12.5,
        highlight_rows={1: C_AMBER_BG, 2: C_AMBER_BG},
    )
    add_notes(s6, "Clarify the exact ResNet-18 backbone used for all 13 runs (11.23M parameters) and contrast zero-replay regularization against LwF, iCaRL exemplar replay, and Joint training.")

    # =========================================================================
    # SLIDE 7: 4. MODELS / ARCHITECTURE: SEVEN-MODULE SYSTEM ARCHITECTURE
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header_and_footer(s7, "4", "Models / Architecture: Seven-Module Platform", "Source: GOkart Full-Stack System Architecture (fig_3_2_system_architecture.png)", 7)
    add_bullets(s7, [
        ("Modules 1–2:", "Dataset manifest splitter & timm backbone + ExpandableClassifierHead"),
        ("Module 3 (EWC):", "Per-sample diagonal Fisher estimator (batch=1) & quadratic loss engine"),
        ("Modules 4–5:", "CUDA AMP multi-stage trainer + byte-exact cost & forgetting profiler"),
        ("Module 6 (FastAPI):", "REST + SSE service (:8000) backed by 6-table SQLite & checkpoint store"),
        ("Module 7 (Next.js):", "5-screen UI (:3000) — Overview, Scanner, Training Studio, Analytics, Catalog"),
    ], font_size=15.5, space_after=13)
    add_picture_fit(s7, DIAGRAMS_DIR / "fig_3_2_system_architecture.png", 5.15, 1.42, 7.60, 5.30)
    add_notes(s7, "Present our three-tier modular architecture connecting the Next.js operator dashboard to FastAPI/SQLite and the five PyTorch continual learning modules.")

    # =========================================================================
    # SLIDE 8: 4. MODELS / ARCHITECTURE: EWC FORMULATION
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header_and_footer(s8, "4", "Models / Architecture: Elastic Weight Consolidation", "Source: Review Paper §VI (Eq. 2–4) & backend/app/ml/ewc.py", 8)
    add_bullets(s8, [
        ("Bayesian Motivation:", "Approximates prior posterior as Gaussian centered at anchor θ*ₖ"),
        ("Per-Sample Fisher:", "batch_size = 1 prevents opposing sample gradients from cancelling out"),
        ("Separate EWC:", "Sums quadratic spring over all past stages (linear 493.02 MB cost)"),
        ("Online EWC:", "Decaying running Fisher caps memory at constant 134.66 MB"),
        ("New Output Rows:", "Newly appended SKU classifier weights stay unpenalized (F = 0)"),
    ], font_size=15.5, space_after=13)

    eq_cards = [
        ("Parameter Importance — Diagonal Fisher (Eq. 2)", "Fᵢ = E [ ( ∂ log p(ŷ | x; θ) / ∂θᵢ )² ]", 1.55),
        ("EWC Regularized Loss Objective (Eq. 3)", "L(θ) = L_new(θ) + (λ / 2) Σᵢ Fᵢ (θᵢ − θ*ᵢ)²", 3.30),
        ("Online Fisher Accumulator (Eq. 4,  0 < γ ≤ 1)", "F̃ₖ = γ F̃ₖ₋₁ + Fₖ    (γ = 0.9 in GOkart)", 5.05),
    ]
    for eq_title, eq_formula, ey in eq_cards:
        ec = add_rect(s8, 5.25, ey, 7.45, 1.48, C_MINT_BG, C_MINT_BORDER)
        add_card_text(ec, eq_title, eq_formula, title_size=14, title_color=C_MID_GREEN, body_size=17.5, body_font=FONT_SERIF, body_bold=True)
    add_notes(s8, "Explain Eq. 2-4 cleanly: Fisher measures how sensitive outputs are to each weight, Eq. 3 pulls vital old weights back like a quadratic spring scaled by lambda, and Eq. 4 merges Fisher matrices online.")

    # =========================================================================
    # SLIDE 9: 4. MODELS / ARCHITECTURE: TRAINING & INFERENCE SEQUENCE
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header_and_footer(s9, "4", "Models / Architecture: Training & Inference Sequence", "Source: GOkart Sequence Diagram (fig_3_4_sequence_diagram.png)", 9)
    add_bullets(s9, [
        ("Run Dispatch:", "POST /api/runs triggers M4 Trainer across Stages 1..5 in background thread"),
        ("EWC Hook:", "Trainer requests penalty from M3 Consolidator & updates Fisher Fₜ post-stage"),
        ("Live Telemetry:", "SSE stream broadcasts per-epoch loss & stage A_old / A_new / Φₜ live"),
        ("Live Inference:", "POST /api/predict checks OOD confidence (< 45%) & retired SKU status"),
        ("Side-by-Side Mode:", "Evaluates active EWC model alongside Sequential FT on identical input"),
    ], font_size=15.5, space_after=13)
    add_picture_fit(s9, DIAGRAMS_DIR / "fig_3_4_sequence_diagram.png", 5.15, 1.42, 7.60, 5.30)
    add_notes(s9, "Trace end-to-end execution from launching an incremental run via FastAPI and SSE live updates to real-time image inference with Out-Of-Distribution gating.")

    # =========================================================================
    # SLIDE 10: 5. RESULTS / PERFORMANCE: FINAL-STAGE MEASURED TABLE
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header_and_footer(s10, "5", "Results / Performance: Measured 13-Run Benchmark", "Source: benchmark_summary.json & SQLite Telemetry (seed=42, RTX 4050 FP16)", 10)
    add_bullets(s10, [
        ("SeqFT Collapse:", "Final accuracy falls to 13.84%; old SKUs hit 0.48% (Φ_T = 76.52%)"),
        ("EWC Gain (λ=1000):", "Cuts forgetting to 58.73% & lifts old retention 22.5× to 10.81%"),
        ("Cosine Head Best Avg:", "Hits 39.70% avg incremental Ā & 19.72% final A_T (no replay)"),
        ("iCaRL Replay Reference:", "Reaches 48.05% final A_T & 40.19% A_old using 200 images (4.36 MB)"),
        ("Metrics & Latency:", "Sub-ms GPU batch speed (0.68–1.04 ms/img); P/R/F1/AUC/RMSE N/A"),
    ], font_size=14.8, space_after=11)

    add_styled_table(
        s10,
        headers=["Run", "Ā", "A_T", "A_old", "A_new", "Φ_T", "Time", "Mem(MB)", "ms/img"],
        rows=[
            ["seq_ft (λ=0)", "30.56%", "13.84%", "0.48%", "86.75%", "76.52%", "79.6s", "44.91", "1.04"],
            ["ewc_sep_lam50", "30.94%", "16.26%", "5.05%", "77.40%", "69.40%", "211.9s", "493.02", "0.97"],
            ["ewc_online_lam50", "31.11%", "16.30%", "4.95%", "78.18%", "69.59%", "158.1s", "134.66", "0.96"],
            ["ewc_sep_lam1000", "30.97%", "18.91%", "10.81%", "63.12%", "58.73%", "140.4s", "493.02", "0.71"],
            ["ewc_sep_lam5000", "29.49%", "15.90%", "13.38%", "29.61%", "52.13%", "136.6s", "493.02", "0.70"],
            ["ewc_cosine_lam50", "39.70%", "19.72%", "6.81%", "90.13%", "81.86%", "135.4s", "493.02", "0.71"],
            ["lwf (distill)", "29.77%", "14.41%", "1.76%", "83.38%", "71.34%", "46.6s", "44.91", "0.68"],
            ["icarl_b200 (200 ex.)", "52.44%", "48.05%", "40.19%", "90.91%", "40.66%", "87.0s", "49.27", "0.85"],
            ["joint_upper (Non-CIL)", "68.53%", "74.97%", "75.95%", "69.61%", "-0.55%", "127.5s", "44.91", "0.68"],
        ],
        left=5.00, top=1.48, width=7.85, row_height=0.52,
        col_widths=[1.75, 0.72, 0.72, 0.74, 0.74, 0.74, 0.78, 0.86, 0.80],
        font_size=11.0,
        highlight_rows={3: C_AMBER_BG, 7: C_AMBER_BG},
    )
    add_notes(s10, "Walk through the exact measured results table: point out 0.48% old accuracy in fine-tuning, 10.81% with EWC lambda=1000, 39.70% A_bar with cosine head, and 48.05% under iCaRL replay.")

    # =========================================================================
    # SLIDE 11: 5. RESULTS / PERFORMANCE: ACCURACY ACROSS STAGES
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_header_and_footer(s11, "5", "Results / Performance: Accuracy Across 5 Stages", "Source: Benchmark Plot fig_overall_accuracy.png (81 SKUs Total)", 11)
    add_bullets(s11, [
        ("Stage 1 Start:", "All linear runs begin at 59.07% on 21 initial SKUs (cosine head starts 80.42%)"),
        ("Non-Replay Drop:", "From Stage 2 to 5, EWC & LwF converge into the 13.64%–19.72% band"),
        ("iCaRL Stability:", "Holds 48.05% final accuracy (Ā = 52.44%) via 200 stored exemplars"),
        ("Joint Ceiling:", "Offline all-data reference climbs smoothly to 74.97% at Stage 5"),
    ], font_size=15.5, space_after=14)
    add_picture_fit(s11, ASSETS_DIR / "fig_overall_accuracy.png", 5.10, 1.42, 7.65, 5.25)
    add_notes(s11, "Point out the trajectory curves: every replay-free regularization method declines steeply as classes expand to 81 without task IDs, whereas iCaRL retains much higher cumulative accuracy.")

    # =========================================================================
    # SLIDE 12: 5. RESULTS / PERFORMANCE: OLD VS NEW CLASSES
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_header_and_footer(s12, "5", "Results / Performance: Old vs. New Class Balance", "Source: Benchmark Plot fig_old_vs_new.png (Stage 5 Classifier Imbalance)", 12)
    add_bullets(s12, [
        ("Severe Drift (SeqFT):", "86.75% on Stage 5 new SKUs vs. 0.48% on old SKUs (86.27-pt gap)"),
        ("EWC Gain (λ=1000):", "Lifts A_old to 10.81% while holding A_new at 63.12% (52.31-pt gap)"),
        ("Over-Penalty (λ=5000):", "Pushes A_old to 13.38% but crushes new-SKU learning to 29.61%"),
        ("Key Finding (H3):", "Proves classifier bias toward new rows persists without exemplars/BiC"),
    ], font_size=15.5, space_after=14)
    add_picture_fit(s12, ASSETS_DIR / "fig_old_vs_new.png", 5.10, 1.42, 7.65, 5.25)
    add_notes(s12, "Emphasize how separating A_old (blue) and A_new (orange) directly proves Hypothesis H3: even when EWC protects backbone weights, classifier output bias strongly favors Stage 5 classes.")

    # =========================================================================
    # SLIDE 13: 5. RESULTS / PERFORMANCE: EFFECT OF LAMBDA
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_header_and_footer(s13, "5", "Results / Performance: Sensitivity to Penalty λ", "Source: Benchmark Plot fig_lambda_ablation.png (λ ∈ {0..5000})", 13)
    add_bullets(s13, [
        ("λ = 0 (SeqFT):", "Maximum plasticity (86.75% A_new) & worst forgetting (76.52% Φ_T)"),
        ("λ = 5 to 1000:", "Overall A_T climbs steadily to 18.91%; forgetting drops to 58.73%"),
        ("λ = 5000:", "Excessive stiffness collapses new-SKU learning down to 29.61% (H2)"),
        ("Empirical Fisher:", "At λ=50 scores 15.94% A_T vs. 16.26% for sampled-label Fisher"),
    ], font_size=15.5, space_after=14)
    add_picture_fit(s13, ASSETS_DIR / "fig_lambda_ablation.png", 5.10, 1.42, 7.65, 5.25)
    add_notes(s13, "Use the lambda sweep to explain stability-plasticity tuning: moving lambda up raises old-SKU retention monotonically up to 1000 before lambda=5000 over-freezes the network.")

    # =========================================================================
    # SLIDE 14: 5. RESULTS / PERFORMANCE: STORAGE & RUNTIME COST
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    add_header_and_footer(s14, "5", "Results / Performance: Storage & Runtime Overhead", "Source: Benchmark Plot fig_storage_comparison.png & SQLite Byte Profiler", 14)
    add_bullets(s14, [
        ("Separate EWC (493.02 MB):", "Stores 4 prior (θ*, F) pairs totaling 448.11 MB + 44.91 MB model"),
        ("Online EWC (134.66 MB):", "Fixed single running (θ*, F̃) cuts EWC storage 3.66× (158.1 s)"),
        ("iCaRL (49.27 MB):", "200 saved exemplar tensors take only 4.36 MB (+ 44.91 MB model, 87.0 s)"),
        ("Latency & Privacy:", "All runs predict in 0.68–1.04 ms/img; EWC avoids archiving historical photos"),
    ], font_size=15.2, space_after=13)
    add_picture_fit(s14, ASSETS_DIR / "fig_storage_comparison.png", 5.10, 1.42, 7.65, 5.25)
    add_notes(s14, "Show the hidden cost of regularization: Separate EWC uses 493 MB of parameter/Fisher tensors versus Online EWC's 134.7 MB (3.66x reduction). All runs infer in around 1 ms per image.")

    # =========================================================================
    # SLIDE 15: 6. STRENGTHS
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    add_header_and_footer(s15, "6", "Strengths of the Methodology & Platform", "Source: Review Paper §IV, §VIII & Verified RTX 4050 Benchmark Evidence", 15)
    add_bullets(s15, [
        ("Honest CIL Protocol:", "Evaluates C₁:t with zero task IDs & strict stage-only validation splits"),
        ("Separated Diagnostics:", "Tracks A_old, A_new, & forgetting Φₜ instead of masking drift"),
        ("Byte & Speed Audits:", "Reports exact MB tensors, GPU runtime, and per-image latency together"),
        ("Full Working Software:", "Goes beyond offline scripts with Scanner, OOD gate, Studio, & Rollback"),
    ], font_size=15.5, space_after=14)

    add_styled_table(
        s15,
        headers=["Hypothesis", "Measured RTX 4050 Evidence", "Verdict"],
        rows=[
            ["H1: EWC reduces forgetting vs. SeqFT", "Φ_T drops 76.52% → 58.73%; A_old rises 0.48% → 10.81% (λ=1000)", "Supported"],
            ["H2: Large λ hurts new SKUs", "A_new drops 86.75% (λ=0) → 63.12% (1000) → 29.61% (5000)", "Supported"],
            ["H3: Old/new classifier imbalance remains", "At λ=1000, A_old = 10.81% vs. A_new = 63.12% (52.31-pt gap)", "Supported"],
        ],
        left=5.15, top=1.65, width=7.55, row_height=1.05,
        col_widths=[2.35, 3.85, 1.35], font_size=13.5,
        highlight_rows={0: C_MINT_BG, 2: C_MINT_BG},
    )
    add_notes(s15, "Highlight the methodological rigor of separating old vs new accuracy and verify that all three pre-stated hypotheses H1-H3 were cleanly confirmed by the data.")

    # =========================================================================
    # SLIDE 16: 7. WEAKNESSES / LIMITATIONS
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    add_header_and_footer(s16, "7", "Weaknesses / Limitations", "Source: Review Paper §IX & Measured GPU Benchmark Trade-Offs", 16)
    add_bullets(s16, [
        ("Framework-Only Paper:", "Submitted IEEE draft had no experiments; all metrics come from this FYP build"),
        ("Diagonal Fisher Only:", "Ignores off-diagonal parameter correlations across deep layers"),
        ("Output Logit Bias:", "Without exemplars or BiC, EWC retains only 10.81% A_old vs. 40.19% iCaRL"),
        ("Storage & Scale:", "Separate EWC grows linearly (493.02 MB); tested on single seed & 81 SKUs"),
    ], font_size=15.5, space_after=14)

    weak_cards = [
        ("10.81%", "Best EWC old-SKU\nretention (λ = 1000)", C_RED_STAT, 5.20, 32),
        ("75.95%", "Joint non-CIL\nold-SKU upper bound", C_MUTED, 7.80, 32),
        ("493.02 MB", "Stage 5 Separate EWC\npeak tensor memory", C_AMBER_BORDER, 10.40, 27),
    ]
    for stat, cap, scol, wx, fsz in weak_cards:
        add_rect(s16, wx, 1.75, 2.35, 4.10, C_MINT_BG, C_LIGHT_BORDER)
        add_text_box(s16, wx + 0.08, 2.45, 2.19, 0.90, stat, font_name=FONT_SERIF, font_size=fsz, bold=True, color=scol, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text_box(s16, wx + 0.12, 3.55, 2.11, 1.25, cap, font_size=14, color=C_INK, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP, line_spacing=1.25)
    add_notes(s16, "Be candid about limitations: diagonal Fisher ignores parameter correlations, standalone EWC leaves an old/new classifier gap compared to Joint and iCaRL, and Separate EWC takes 493 MB.")

    # =========================================================================
    # SLIDE 17: 8. RESEARCH GAPS
    # =========================================================================
    s17 = prs.slides.add_slide(blank)
    add_header_and_footer(s17, "8", "Research Gaps Identified", "Source: Review Paper §III-B (Table III Gap Matrix)", 17)
    add_bullets(s17, [
        ("Siloed Literature:", "Retail papers fix label sets; CIL studies rarely evaluate grocery SKUs"),
        ("Zero-Replay Vacuum:", "Few benchmarks test sequential SKUs when historical photos are blocked"),
        ("Masked Classifier Bias:", "Average accuracy hides severe old-class collapse behind high new scores"),
        ("Missing Byte Audits:", "Regularization papers omit fair Fisher byte & latency comparison vs. replay"),
        ("No Deployment Tools:", "Research repos lack live OOD rejection, retirement, & safe rollback"),
    ], font_size=15, space_after=12)

    add_styled_table(
        s17,
        headers=["Challenge", "Literature Provides", "Open Question Addressed in GOkart"],
        rows=[
            ["Forgetting", "EWC, replay, distillation", "How much old SKU accuracy does EWC preserve?"],
            ["Historical Data", "iCaRL / episodic buffers", "How does zero-replay EWC behave across 5 stages?"],
            ["New Acquisition", "Expandable heads", "Can new SKUs be added without erasing prior packs?"],
            ["Imbalance", "BiC / UCIR / Cosine", "How severely do old vs. new logits diverge?"],
            ["SKU Complexity", "GroZi, Products-6K/10K", "Does fine-grained similarity intensify drift?"],
            ["Cost Consistency", "Isolated accuracy tables", "How do Fisher MB bytes & ms compare fairly?"],
        ],
        left=5.15, top=1.48, width=7.60, row_height=0.73,
        col_widths=[1.45, 2.30, 3.85], font_size=12.5,
    )
    add_notes(s17, "Summarize Table III from the review paper: the core gap lies at the intersection of sequential fine-grained retail SKUs, zero-replay constraints, separated stability metrics, and byte-level cost.")

    # =========================================================================
    # SLIDE 18: 9. RELEVANCE TO OUR PROJECT: FROM PAPER TO CODE
    # =========================================================================
    s18 = prs.slides.add_slide(blank)
    add_header_and_footer(s18, "9", "Relevance to Our Project: Paper to Code", "Source: Codebase Modules 1–7, pytest (8/8 Passed) & verify_e2e.py", 18)
    add_bullets(s18, [
        ("Disjoint Engine:", "Module 1 builds seed=42 disjoint splits & GPU uint8 augmentation cache"),
        ("Expandable Net:", "Module 2 preserves old head rows bit-for-bit & supports Cosine / WA"),
        ("True Fisher EWC:", "Module 3 runs batch=1 Fisher (Eq. 2), Separate (Eq. 3) & Online (Eq. 4)"),
        ("Controlled Suite:", "Modules 4–5 execute all 13 runs & track A_old, A_new, Φₜ, S, & ms"),
        ("Full-Stack Extra:", "Modules 6–7 add FastAPI, SQLite, Live Scanner, Studio, & Rollback UI"),
    ], font_size=15, space_after=12)

    add_styled_table(
        s18,
        headers=["Paper Concept / Equation", "Implemented GOkart File", "Verified Role in FYP"],
        rows=[
            ["Stage splits & val (§IV, VII-B)", "backend/app/ml/data_pipeline.py", "Disjoint C₁..C₅ manifest; 4× RAM/GPU speed"],
            ["Classifier expansion (§V-E)", "backend/app/ml/backbone.py", "Linear/Cosine ExpandableClassifierHead + WA"],
            ["Fisher & EWC loss (Eq. 2–4)", "backend/app/ml/ewc.py", "Sampled/Empirical Fisher + Online γ = 0.9"],
            ["Baselines & AMP (§VII-C)", "trainer.py & baselines.py", "SeqFT, LwF, iCaRL Herding, Joint + SSE queue"],
            ["Metrics & bytes (Eq. 5–6)", "metrics.py & profiler.py", "A_old/A_new/Φₜ + exact serialized MB & ms"],
            ["Rollout safeguards (§IX-B)", "FastAPI + SQLite + Next.js", "OOD rejection, multi-crop, Studio, Rollback UI"],
        ],
        left=5.15, top=1.48, width=7.60, row_height=0.73,
        col_widths=[2.30, 2.35, 2.95], font_size=12.2,
        highlight_rows={5: C_AMBER_BG},
    )
    add_notes(s18, "Map every equation and constraint in the paper directly to Python modules 1-5, and emphasize that modules 6 and 7 add operational deployment tools beyond the paper.")

    # =========================================================================
    # SLIDE 19: 9. RELEVANCE TO OUR PROJECT: DATABASE & ROLLBACK SCHEMA
    # =========================================================================
    s19 = prs.slides.add_slide(blank)
    add_header_and_footer(s19, "9", "Relevance to Our Project: Database & Rollback Design", "Source: SQLite ER Schema (fig_3_6_er_diagram.png) & backend/app/api/", 19)
    add_bullets(s19, [
        ("6-Table Schema:", "Tracks datasets, SKUs, runs, stage metrics, checkpoints, & scan logs"),
        ("Zero Photo Archive:", "Stores weights & Fisher tensors without keeping old customer images"),
        ("OOD & Retirement:", "Flags confidence < 45% or high normalized entropy + retired SKUs"),
        ("One-Click Rollback:", "Toggles active SQLite checkpoint pointer cleanly without retraining"),
        ("Multi-Crop Ready:", "Decoupled crop proposals classify cluttered shelves cleanly"),
    ], font_size=15.2, space_after=13)
    add_picture_fit(s19, DIAGRAMS_DIR / "fig_3_6_er_diagram.png", 5.15, 1.42, 7.60, 5.30)
    add_notes(s19, "Show Figure 3.6's normalized SQLite schema tracking every SKU's stage provenance, checkpoint byte counts, prediction audit logs, and instant stage rollback.")

    # =========================================================================
    # SLIDE 20: 9. RELEVANCE TO OUR PROJECT: LIVE NEXT.JS WEB PLATFORM
    # =========================================================================
    s20 = prs.slides.add_slide(blank)
    add_header_and_footer(s20, "9", "Relevance to Our Project: Live Web Platform (Next.js)", "Source: Verified Chrome Production Build (localhost:3000 + FastAPI :8000)", 20)

    ui_shots = [
        (SHOTS_DIR / "fig_3_8_main_screen.png", "Live Scanner (/recognize): EWC vs. SeqFT Side-by-Side + OOD", 0.55, 1.24),
        (SHOTS_DIR / "fig_4_6_studio_ui.png", "Training Studio (/studio): Incremental SKU Onboarding (No Replay)", 6.80, 1.24),
        (SHOTS_DIR / "fig_4_5_analytics_ui.png", "Analytics (/experiments): Interactive Stability & Forgetting Charts", 0.55, 4.08),
        (SHOTS_DIR / "fig_4_7_catalog_ui.png", "Catalog & Rollback (/catalog): Safe Stage Checkpoint Switching", 6.80, 4.08),
    ]
    for path_img, lbl, ux, uy in ui_shots:
        add_picture_fit(s20, path_img, ux, uy, 6.00, 2.40, frame_fill=RGBColor(13, 19, 31), frame_border=C_MINT_BORDER, pad=0.03)
        cap_box = add_rect(s20, ux, uy + 2.42, 6.00, 0.34, C_DARK_GREEN, rounded=True)
        add_card_text(cap_box, None, lbl, body_size=11.5, body_color=C_WHITE, body_bold=True)
    add_notes(s20, "Demonstrate the real Next.js screenshots captured from the live running platform: side-by-side EWC vs SeqFT scanner, zero-replay Training Studio uploader, Recharts Analytics, and 1-click Rollback.")

    # =========================================================================
    # SLIDE 21: 10. SCOPE
    # =========================================================================
    s21 = prs.slides.add_slide(blank)
    add_header_and_footer(s21, "10", "Scope (In-Scope and Out-of-Scope)", "Source: Review Paper §III-C (Scope) & Report §1.5", 21)

    add_rect(s21, 0.65, 1.45, 5.85, 5.20, C_MINT_BG, C_MINT_BORDER)
    add_text_box(s21, 0.90, 1.65, 5.35, 0.50, "In Scope", font_name=FONT_SERIF, font_size=22, bold=True, color=C_MID_GREEN)
    add_bullets(s21, [
        "Class-incremental image classification across disjoint SKU batches (C₁:₅, 81 SKUs) with zero task IDs",
        "Zero-replay Separate & Online EWC alongside SeqFT, LwF, iCaRL, & Joint baselines",
        "Ablations on λ, online γ, empirical vs. sampled Fisher, Cosine head, & Weight Align",
        "Honest A_old, A_new, Φₜ, byte footprint S, GPU runtime & latency reporting",
        "Live FastAPI + Next.js web workflows: OOD rejection, multi-crop, Studio onboarding & Rollback",
    ], left=0.85, top=2.30, width=5.40, height=4.15, font_size=15, space_after=13)

    add_rect(s21, 6.85, 1.45, 5.85, 5.20, C_AMBER_BG, C_AMBER_BORDER)
    add_text_box(s21, 7.10, 1.65, 5.35, 0.50, "Out of Scope", font_name=FONT_SERIF, font_size=22, bold=True, color=C_AMBER_BORDER)
    add_bullets(s21, [
        "Training custom shelf object detectors (YOLO / RT-DETR) on dense multi-item store scenes",
        "Visual packaging-redesign adaptation modifying existing old SKU appearances",
        "Open-set large-scale visual retrieval across noisy cross-domain web lighting",
        "Cloud POS billing gateway or commercial barcode ERP inventory sync",
    ], left=7.05, top=2.30, width=5.40, height=4.15, font_size=15, space_after=15)
    add_notes(s21, "Clearly state system boundaries: strictly scoped to incremental SKU classification and platform tools, separating shelf detection and commercial ERP integration out of scope.")

    # =========================================================================
    # SLIDE 22: C. CONCLUSION
    # =========================================================================
    s22 = prs.slides.add_slide(blank)
    add_header_and_footer(s22, "C", "Conclusion", "Source: Measured 13-Run GPU Summary & Report Ch. 5", 22)
    add_bullets(s22, [
        ("SeqFT Failure:", "Sequential fine-tuning forgets 76.52% and drops old SKUs to 0.48%"),
        ("EWC Gains:", "Separate EWC (λ=1000) lowers forgetting to 58.73% without old photos"),
        ("Replay Superiority:", "iCaRL reaches 48.05% A_T via 200 exemplars, proving bias dominates CIL"),
        ("Online Efficiency:", "Online EWC caps Fisher + anchor memory at 134.66 MB (3.66× less)"),
        ("Delivered System:", "Verified end-to-end platform running live with tests & browser checks"),
    ], font_size=15.5, space_after=13)

    add_rect(s22, 5.20, 1.55, 7.50, 2.25, C_MINT_BG, C_LIGHT_BORDER)
    add_text_box(s22, 5.30, 1.85, 7.30, 1.05, "76.52%  →  58.73%", font_name=FONT_SERIF, font_size=40, bold=True, color=C_MID_GREEN, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text_box(s22, 5.30, 2.95, 7.30, 0.55, "Aggregate forgetting reduced by Separate EWC (λ = 1000, zero stored photos)", font_size=14.5, color=C_INK, align=PP_ALIGN.CENTER)

    add_rect(s22, 5.20, 4.10, 3.60, 2.20, C_MINT_BG, C_LIGHT_BORDER)
    add_text_box(s22, 5.30, 4.45, 3.40, 0.90, "48.05%", font_name=FONT_SERIF, font_size=38, bold=True, color=C_BLUE_STAT, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text_box(s22, 5.30, 5.38, 3.40, 0.70, "Final accuracy with iCaRL replay\n(200 exemplars, 49.27 MB)", font_size=13.5, color=C_INK, align=PP_ALIGN.CENTER, line_spacing=1.25)

    add_rect(s22, 9.10, 4.10, 3.60, 2.20, C_MINT_BG, C_LIGHT_BORDER)
    add_text_box(s22, 9.20, 4.45, 3.40, 0.90, "3.66×", font_name=FONT_SERIF, font_size=38, bold=True, color=C_AMBER_BORDER, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    add_text_box(s22, 9.20, 5.38, 3.40, 0.70, "Less peak EWC storage with Online\n(134.66 MB vs. 493.02 MB)", font_size=13.5, color=C_INK, align=PP_ALIGN.CENTER, line_spacing=1.25)
    add_notes(s22, "Close findings concisely: EWC reliably improves over naive fine-tuning without keeping photos and Online EWC cuts storage 3.66x, while transparent metrics prove bias correction or tiny replay is still needed for production accuracy.")

    # =========================================================================
    # SLIDE 23: F. FUTURE WORK
    # =========================================================================
    s23 = prs.slides.add_slide(blank)
    add_header_and_footer(s23, "F", "Future Work", "Source: Review Paper §X & Report §5 (Roadmap)", 23)
    add_bullets(s23, [
        ("Bias Correction (BiC):", "Apply post-stage logit calibration over EWC protected backbones"),
        ("Hybrid EWC + Memory:", "Pair Online EWC (134.66 MB) with 1–2 exemplars/class (< 5 MB)"),
        ("Detector + Classifier:", "Integrate YOLO / RT-DETR detector for full checkout baskets"),
        ("Packaging Redesign:", "Support controlled adaptation when existing SKU labels evolve"),
        ("Large-Scale Benchmarks:", "Evaluate multi-seed 6,348-SKU Products-6K & 10,000-SKU Products-10K"),
    ], font_size=15.5, space_after=14)

    roadmap = [
        "1. Add Classifier Bias Correction (BiC / UCIR)",
        "2. Hybrid Online EWC + Tiny Exemplar Memory",
        "3. Integrate Shelf Detector (YOLO / RT-DETR)",
        "4. Handle Existing SKU Packaging Redesigns",
        "5. Scale to Multi-Seed Products-6K & Products-10K",
    ]
    for ri, r_text in enumerate(roadmap):
        rx = 5.15 + ri * 0.44
        ry = 1.60 + ri * 0.96
        rw = 5.65
        rc = add_rect(s23, rx, ry, rw, 0.72, C_MINT_BG, C_MINT_BORDER)
        add_card_text(rc, None, r_text, body_size=15, body_color=C_DARK_GREEN, align=PP_ALIGN.LEFT, body_bold=True)
    add_notes(s23, "Present the 5 logical next extensions: combining EWC with BiC or tiny memory, pairing a shelf object detector, handling package refreshes, and scaling to Products-6K and Products-10K.")

    # =========================================================================
    # SLIDE 24: R. REFERENCES (1 OF 2)
    # =========================================================================
    s24 = prs.slides.add_slide(blank)
    add_header_and_footer(s24, "R", "References (1 of 2)", "Source: GOkart Project Report & Review Paper Bibliography", 24)
    refs_1 = [
        '[1] K. Georgiadis et al., "Products-6K: A large-scale groceries product recognition dataset," in Proc. PETRA, 2021.',
        '[2] M. Masana et al., "Class-incremental learning: Survey and performance evaluation," IEEE Trans. Pattern Anal. Mach. Intell., vol. 45, no. 5, 2023.',
        '[3] J. Bako and J. Kalita, "Addressing catastrophic forgetting in class-incremental learning—A survey," Artificial Intelligence Review, vol. 59, art. 180, 2026.',
        '[4] Z. Mai et al., "Online continual learning in image classification: An empirical survey," Neurocomputing, vol. 469, pp. 28–51, 2022.',
        '[5] D.-W. Zhou et al., "Class-incremental learning: A survey," arXiv preprint, 2023.',
        '[6] Y. Luo, L. Yin, W. Bai, and K. Mao, "An appraisal of incremental learning methods," Entropy, vol. 22, art. 1190, 2020.',
        '[7] G. M. van de Ven and A. S. Tolias, "Three scenarios for continual learning," arXiv preprint, 2019.',
        '[8] Z. Li and D. Hoiem, "Learning without forgetting," in Proc. ECCV, 2016.',
    ]
    tb1 = s24.shapes.add_textbox(Inches(0.65), Inches(1.38), Inches(12.0), Inches(5.45))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    for i, ref in enumerate(refs_1):
        p = tf1.paragraphs[0] if i == 0 else tf1.add_paragraph()
        p.space_after = Pt(11)
        r = p.add_run()
        r.text = ref
        r.font.name = FONT_SANS
        r.font.size = Pt(14.5)
        r.font.color.rgb = C_INK
    add_notes(s24, "References 1 through 8 covering retail datasets, continual learning surveys, and Learning without Forgetting.")

    # =========================================================================
    # SLIDE 25: R. REFERENCES (2 OF 2)
    # =========================================================================
    s25 = prs.slides.add_slide(blank)
    add_header_and_footer(s25, "R", "References (2 of 2)", "Source: GOkart Project Report & Review Paper Bibliography", 25)
    refs_2 = [
        '[9] S.-A. Rebuffi et al., "iCaRL: Incremental classifier and representation learning," in Proc. CVPR, 2017.',
        '[10] D. Lopez-Paz and M. Ranzato, "Gradient episodic memory for continual learning," in Proc. NeurIPS, 2017.',
        '[11] R. Kemker and C. Kanan, "FearNet: Brain-inspired model for incremental learning," in Proc. ICLR, 2018.',
        '[12] A. Mallya and S. Lazebnik, "PackNet: Adding multiple tasks to a single network by iterative pruning," in Proc. CVPR, 2018.',
        '[13] A. Mallya, D. Davis, and S. Lazebnik, "Piggyback: Adapting a single network to multiple tasks by learning to mask weights," in Proc. ECCV, 2018.',
        '[14] J. Serra et al., "Overcoming catastrophic forgetting with hard attention to the task," arXiv:1801.01423, 2018.',
        '[15] M. Riemer et al., "Learning to learn without forgetting by maximizing transfer and minimizing interference," in Proc. ICLR, 2019.',
        '[16] M. Klasson, C. Zhang, and H. Kjellstrom, "A hierarchical grocery store image dataset with visual and semantic labels," in Proc. IEEE WACV, 2019.',
    ]
    tb2 = s25.shapes.add_textbox(Inches(0.65), Inches(1.38), Inches(12.0), Inches(5.45))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    for i, ref in enumerate(refs_2):
        p = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
        p.space_after = Pt(11)
        r = p.add_run()
        r.text = ref
        r.font.name = FONT_SANS
        r.font.size = Pt(14.5)
        r.font.color.rgb = C_INK
    add_notes(s25, "References 9 through 16 including iCaRL, GEM, FearNet, PackNet, HAT, and Marcus Klasson's GroceryStoreDataset. Thank the panel and invite questions.")

    out_path = REPORT_DIR / "GOkart_Project_Presentation.pptx"
    prs.save(str(out_path))
    print(f"[ok] Saved 25-slide presentation to {out_path}")
    return out_path


if __name__ == "__main__":
    build_deck()
