"""Generate the complete GOkart KCC/AKTU Final Major Project Report (.docx) with embedded diagrams & screenshots."""

from __future__ import annotations

from pathlib import Path
from PIL import Image as PilImage
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor


ROOT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT_DIR / "storage" / "artifacts" / "report_assets"
DIAGRAMS_DIR = ASSETS_DIR / "diagrams"
SHOTS_DIR = ASSETS_DIR / "screenshots"
LOGOS_DIR = ASSETS_DIR / "logos"
REPORT_DIR = ROOT_DIR / "report"


def _set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=80, bottom=80, left=120, right=120) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_page_border(section) -> None:
    sectPr = section._sectPr
    pgBorders = parse_xml(
        f'<w:pgBorders {nsdecls("w")} w:offsetFrom="page">'
        '<w:top w:val="double" w:sz="12" w:space="24" w:color="111827"/>'
        '<w:left w:val="double" w:sz="12" w:space="24" w:color="111827"/>'
        '<w:bottom w:val="double" w:sz="12" w:space="24" w:color="111827"/>'
        '<w:right w:val="double" w:sz="12" w:space="24" w:color="111827"/>'
        "</w:pgBorders>"
    )
    sectPr.append(pgBorders)


def _set_footer_page_number(section, fmt: str = "decimal", start: int | None = None, restart: bool = False) -> None:
    sectPr = section._sectPr
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), fmt)
    if restart and start is not None:
        pgNumType.set(qn("w:start"), str(start))
    sectPr.append(pgNumType)

    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(10)
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _style_run(run, size: int = 12, bold: bool = False, italic: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_heading(doc: Document, text: str, level: int = 1, center: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.keep_with_next = True
    if level == 1:
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(8)
        r = p.add_run(text)
        _style_run(r, size=16, bold=True, color=RGBColor(15, 23, 42))
    elif level == 2:
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(text)
        _style_run(r, size=13, bold=True, color=RGBColor(15, 23, 42))
    else:
        p.paragraph_format.space_before = Pt(7)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(text)
        _style_run(r, size=12, bold=True, color=RGBColor(30, 41, 59))


def add_body(doc: Document, text: str, bold_prefix: str = "", space_after: int = 6, justify: bool = True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.25
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _style_run(rb, size=12, bold=True)
    r = p.add_run(text)
    _style_run(r, size=12)


def add_bullets(doc: Document, items: list[tuple[str, str] | str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.2
        p.paragraph_format.space_after = Pt(3)
        if isinstance(item, tuple):
            rb = p.add_run(item[0])
            _style_run(rb, size=12, bold=True)
            rt = p.add_run(item[1])
            _style_run(rt, size=12)
        else:
            rt = p.add_run(item)
            _style_run(rt, size=12)


def add_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    font_size: int = 10,
    cell_pad_tb: int = 75,
) -> None:
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.keep_with_next = True
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(4)
        cr = cp.add_run(caption)
        _style_run(cr, size=11, bold=True, color=RGBColor(15, 23, 42))

    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_trPr = table.rows[0]._tr.get_or_add_trPr()
    hdr_trPr.append(OxmlElement("w:tblHeader"))
    hdr_trPr.append(OxmlElement("w:cantSplit"))

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        _set_cell_bg(cell, "E2E8F0")
        _set_cell_margins(cell, top=cell_pad_tb, bottom=cell_pad_tb)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        _style_run(r, size=font_size, bold=True, color=RGBColor(15, 23, 42))

    for i, row in enumerate(rows, start=1):
        row_trPr = table.rows[i]._tr.get_or_add_trPr()
        row_trPr.append(OxmlElement("w:cantSplit"))
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            if i % 2 == 0:
                _set_cell_bg(cell, "F8FAFC")
            _set_cell_margins(cell, top=cell_pad_tb, bottom=cell_pad_tb)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(val)
            _style_run(r, size=font_size)

    if col_widths:
        for row in table.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Inches(w)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, caption: str, img_path: Path, width_in: float = 5.8, max_height_in: float = 6.6) -> None:
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure asset: {img_path}")
    with PilImage.open(img_path) as im:
        px_w, px_h = im.size
    final_w = width_in
    if px_w > 0 and px_h > 0:
        rendered_h = width_in * (px_h / px_w)
        if rendered_h > max_height_in:
            final_w = max_height_in * (px_w / px_h)

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.keep_with_next = True
    cp.paragraph_format.space_before = Pt(8)
    cp.paragraph_format.space_after = Pt(4)
    cr = cp.add_run(caption)
    _style_run(cr, size=11, bold=True, color=RGBColor(15, 23, 42))

    ip = doc.add_paragraph()
    ip.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ip.paragraph_format.space_after = Pt(8)
    ip.add_run().add_picture(str(img_path), width=Inches(final_w))


def configure_section(section, top=0.9, bottom=0.9, left=1.0, right=1.0) -> None:
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(top)
    section.bottom_margin = Inches(bottom)
    section.left_margin = Inches(left)
    section.right_margin = Inches(right)
    _add_page_border(section)


def build_report() -> Path:
    doc = Document()
    configure_section(doc.sections[0])
    _set_footer_page_number(doc.sections[0], fmt="upperRoman", start=1, restart=True)

    # =========================================================================
    # PAGE I: COVER PAGE
    # =========================================================================
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(14)
    p.add_run().add_picture(str(LOGOS_DIR / "kcc_logo.png"), width=Inches(1.18))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("A Project/Dissertation Final Report On")
    _style_run(r, size=16, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(16)
    r = p.add_run(
        "‘GOkart: A Continual Learning Platform for Incremental Grocery\nProduct Recognition Using Elastic Weight Consolidation (EWC)’"
    )
    _style_run(r, size=14, bold=True, color=RGBColor(15, 23, 42))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("Submitted in partial fulfillment of the requirement\nfor the award of degree\nof")
    _style_run(r, size=14)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run("BACHELOR OF TECHNOLOGY\nIN\nCOMPUTER SCIENCE AND ENGINEERING")
    _style_run(r, size=14.5, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(12)
    p.add_run().add_picture(str(LOGOS_DIR / "aktu_logo.png"), width=Inches(1.38))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("Dr A P J ABDUL KALAM TECHNICAL UNIVERSITY,\nLUCKNOW")
    _style_run(r, size=14.5, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("SESSION (2025-2026)")
    _style_run(r, size=14, bold=True)

    doc.add_page_break()

    # =========================================================================
    # PAGE II: SUBMITTED BY / SUPERVISION
    # =========================================================================
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    c0, c1 = tbl.rows[0].cells[0], tbl.rows[0].cells[1]
    for c in (c0, c1):
        tcPr = c._tc.get_or_add_tcPr()
        tcBorders = parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/>'
            '<w:bottom w:val="none"/><w:right w:val="none"/>'
            "</w:tcBorders>"
        )
        tcPr.append(tcBorders)
        c.width = Inches(3.1)

    p0 = c0.paragraphs[0]
    p0.paragraph_format.line_spacing = 1.4
    _style_run(p0.add_run("Submitted By :\n\n"), size=13, bold=True)
    _style_run(p0.add_run("Group Members’ Names\n"), size=13, bold=True)
    _style_run(
        p0.add_run(
            "1) Shivansh Saxena ([Roll No.])\n"
            "2) Bhumika ([Roll No.])\n"
            "3) Yash Gupta ([Roll No.])\n"
            "4) Aadarsh Mishra ([Roll No.])"
        ),
        size=12,
    )

    p1 = c1.paragraphs[0]
    p1.paragraph_format.line_spacing = 1.4
    _style_run(p1.add_run("Under The Supervision of :\n\n"), size=13, bold=True)
    _style_run(p1.add_run("Mr. Faheem Khan\n(Assistant Professor)\nDepartment of CSE"), size=12)

    doc.add_page_break()

    # =========================================================================
    # PAGE III: ACKNOWLEDGEMENT
    # =========================================================================
    add_heading(doc, "Acknowledgement", level=1, center=True)
    add_body(
        doc,
        "We would like to express our sincere gratitude to our project supervisor, Mr. Faheem Khan, Assistant Professor, for his valuable guidance, continuous support, and constructive feedback throughout the design and implementation of GOkart. His technical insights and regular project reviews helped shape both the theoretical methodology and the working software platform.",
    )
    add_body(
        doc,
        "We are deeply thankful to KCC Institute of Technology & Management, Greater Noida, for providing the computing infrastructure and academic environment required to execute deep learning experiments. We extend heartfelt thanks to all faculty members of the Department of Computer Science & Engineering for their cooperation and encouragement.",
    )
    add_body(
        doc,
        "We also thank our classmates and friends for testing early versions of the recognition scanner and offering valuable suggestions. Finally, we are grateful to our parents and families for their constant emotional support and encouragement throughout this work.",
    )

    doc.add_page_break()

    # =========================================================================
    # PAGE IV: DECLARATION
    # =========================================================================
    add_heading(doc, "Declaration", level=1, center=True)
    add_body(
        doc,
        "We hereby declare that the project entitled – “GOkart: A Continual Learning Platform for Incremental Grocery Product Recognition Using Elastic Weight Consolidation (EWC)”, which is being submitted as the final project report of the 7th Semester in the Department of Computer Science & Engineering of KCC Institute of Technology and Management, Greater Noida (U.P.), is an authentic record of our genuine work carried out under the guidance of Mr. Faheem Khan, Department of Computer Science & Engineering, KCC Institute of Technology and Management, G.B. Nagar (U.P.).",
    )
    add_body(doc, "Date: 28/12/2026", space_after=18)

    dtbl = doc.add_table(rows=1, cols=2)
    dtbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    dc0, dc1 = dtbl.rows[0].cells[0], dtbl.rows[0].cells[1]
    for c in (dc0, dc1):
        c._tc.get_or_add_tcPr().append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/><w:right w:val="none"/></w:tcBorders>'
            )
        )
        c.width = Inches(3.1)
    _style_run(dc0.paragraphs[0].add_run("Place: Greater Noida"), size=12)
    dp1 = dc1.paragraphs[0]
    dp1.paragraph_format.line_spacing = 1.35
    _style_run(dp1.add_run("Group Members:\n"), size=12, bold=True)
    _style_run(
        dp1.add_run(
            "1) Shivansh Saxena ([Roll No.])\n"
            "2) Bhumika ([Roll No.])\n"
            "3) Yash Gupta ([Roll No.])\n"
            "4) Aadarsh Mishra ([Roll No.])"
        ),
        size=12,
    )

    add_body(
        doc,
        "\nThis is to certify that the above statement made by the candidates is correct to the best of my knowledge.",
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE V: TABLE OF CONTENT
    # =========================================================================
    add_heading(doc, "Table of Content", level=1, center=True)
    add_table(
        doc,
        "",
        ["S. No.", "Section", "Page No."],
        [
            ["1", "Introduction", "1 - 4"],
            ["2", "Literature Review & Existing System", "4 - 6"],
            ["3", "System Analysis", "6 - 17"],
            ["4", "Modules / Functionality / Work Progress Status", "17 - 24"],
            ["5", "Conclusion And Future Scope", "24 - 25"],
            ["6", "References", "25 - 26"],
        ],
        col_widths=[0.8, 4.1, 1.3],
        font_size=11,
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE VI: LIST OF FIGURES
    # =========================================================================
    add_heading(doc, "List of Figures", level=1, center=True)
    add_table(
        doc,
        "",
        ["S. No.", "Figure No.", "Title", "Page No."],
        [
            ["1", "Figure 1.1", "Sample GroceryStoreDataset SKUs Across Stages 1–5", "1"],
            ["2", "Figure 3.1", "Use Case Diagram of GOkart", "8"],
            ["3", "Figure 3.2", "System Architecture of GOkart", "9"],
            ["4", "Figure 3.3", "EWC Incremental Pipeline Architecture", "9"],
            ["5", "Figure 3.4", "Sequence Diagram of Incremental Training & Inference", "10"],
            ["6", "Figure 3.5", "Activity Diagram of User Interaction", "11"],
            ["7", "Figure 3.6", "Entity Relationship Diagram of GOkart", "11"],
            ["8", "Figure 3.7", "Welcome Screen UI Screenshot (Overview Dashboard)", "12"],
            ["9", "Figure 3.8", "Live SKU Scanner UI Screenshot (Side-by-Side Comparison)", "13"],
            ["10", "Figure 3.9", "Core Module Setup (Expandable Head)", "14"],
            ["11", "Figure 3.10", "Main Logic (Diagonal Fisher & EWC Penalty)", "15"],
            ["12", "Figure 3.11", "API Endpoint (Live Prediction & OOD Route)", "16"],
            ["13", "Figure 4.1", "Class-Incremental Accuracy A_t Across 5 Stages", "20"],
            ["14", "Figure 4.2", "Final-Stage Stability (A_old) vs. Plasticity (A_new)", "20"],
            ["15", "Figure 4.3", "Stability-Plasticity Trade-Off Across Lambda", "21"],
            ["16", "Figure 4.4", "Peak Storage Overhead Comparison", "21"],
            ["17", "Figure 4.5", "Live Web Analytics Dashboard Screenshot (/experiments)", "22"],
            ["18", "Figure 4.6", "Incremental Training Studio UI Screenshot (/studio)", "22"],
            ["19", "Figure 4.7", "SKU Catalog & Checkpoint Rollback UI Screenshot (/catalog)", "23"],
        ],
        col_widths=[0.6, 1.0, 3.8, 0.8],
        font_size=8.5,
        cell_pad_tb=26,
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE VII: LIST OF TABLES
    # =========================================================================
    add_heading(doc, "List of Tables", level=1, center=True)
    add_table(
        doc,
        "",
        ["S. No.", "Table No.", "Title", "Page No."],
        [
            ["1", "Table 1.1", "Advantages of the Proposed System", "4"],
            ["2", "Table 2.1", "Comparative Evaluation of Fine-Tuning, iCaRL Replay, and GOkart (EWC)", "5"],
            ["3", "Table 3.1", "Feasibility Overview", "8"],
            ["4", "Table 3.2", "Benefits of the Proposed System", "16"],
            ["5", "Table 4.1", "Modules & Functionality Summary (Modules 1–7)", "17"],
            ["6", "Table 4.2", "Work Progress Status of GOkart (Weeks 1–12)", "24"],
            ["7", "Table 4.3", "Measured 13-Run Continual Learning Benchmark on GroceryStoreDataset", "19 - 20"],
        ],
        col_widths=[0.7, 1.1, 3.5, 0.9],
        font_size=10,
    )
    doc.add_page_break()

    # =========================================================================
    # PAGE VIII: ABSTRACT
    # =========================================================================
    add_heading(doc, "Abstract", level=1, center=True)
    add_body(
        doc,
        "Supermarket product catalogues change continuously as new Stock-Keeping Units (SKUs) launch and packaging evolves, yet retraining image classifiers from scratch on all historical photos is expensive and often restricted by storage or privacy policies. Fine-tuning solely on new products causes catastrophic forgetting, erasing recognition of older items. This project builds GOkart, a complete full-stack class-incremental learning platform using Elastic Weight Consolidation (EWC), backed by a PyTorch CUDA engine, a FastAPI and SQLite service layer, and a five-screen Next.js web interface. EWC estimates per-parameter importance via diagonal Fisher information and applies a quadratic penalty during subsequent stages without storing historical photos. Evaluated across 81 fine-grained GroceryStoreDataset classes over five incremental stages on an NVIDIA RTX 4050 GPU, EWC (lambda=1000) reduces forgetting from 76.52% to 58.73% and lifts old-class retention from 0.48% to 10.81%, while Online EWC cuts peak storage 3.66x relative to separate-pair snapshots and exposes remaining class-incremental bias alongside an iCaRL replay comparison (48.05% final accuracy).",
    )

    # =========================================================================
    # START MAIN ARABIC-NUMBERED SECTION (CHAPTERS 1-6)
    # =========================================================================
    main_sec = doc.add_section()
    configure_section(main_sec)
    _set_footer_page_number(main_sec, fmt="decimal", start=1, restart=True)

    # -------------------------------------------------------------------------
    # CHAPTER 1: INTRODUCTION
    # -------------------------------------------------------------------------
    add_heading(doc, "1. Introduction", level=1)
    add_heading(doc, "1.1 Background", level=2)
    add_body(
        doc,
        "Automatic grocery product recognition powers modern self-checkout kiosks, mobile shopping assistants, and automated shelf-auditing systems [1]. Unlike coarse image classification (such as distinguishing an apple from a milk carton), retail recognition operates at the Stock-Keeping Unit (SKU) level, where visually similar products differ only by subtle variations in packaging, flavor label, color, or pack size.",
    )
    add_body(
        doc,
        "In rapidly growing Indian and global retail markets, supermarkets onboard seasonal items, regional brands, and redesigned packages almost every week while earlier SKUs stay on shelves. Traditional deep learning classifiers assume a fixed label set trained once offline and retrained from scratch whenever the catalog expands. On real store catalogs spanning hundreds or thousands of SKUs [1], full historical retraining is slow, energy-intensive, and impossible whenever storage limits or supplier licensing prevent retaining older product images.",
    )
    add_body(
        doc,
        "Continual Learning addresses this limitation by updating a deployed neural network incrementally across sequential product batches while retaining prior knowledge [2], [4]. Recognizing these operational needs, this project presents GOkart, an end-to-end continual learning platform built around Elastic Weight Consolidation (EWC) with full empirical tracking of retention, plasticity, forgetting, runtime, and storage overhead. Figure 1.1 illustrates five representative grocery SKUs spanning Stages 1 through 5 of Marcus Klasson's GroceryStoreDataset.",
    )
    add_figure(
        doc,
        "Figure 1.1 Sample GroceryStoreDataset SKUs Across Incremental Stages 1–5",
        ASSETS_DIR / "fig_1_1_sample_skus.png",
        width_in=5.8,
        max_height_in=2.4,
    )

    add_heading(doc, "1.2 Problem Statement", level=2)
    add_heading(doc, "Understanding the Users' Challenges", level=3)
    add_body(
        doc,
        "Store operators and retail ML teams need product recognition systems that adapt immediately when new SKUs arrive at checkout or on shelves. When a model is simply fine-tuned on the newest SKU photos alone, gradient updates overwrite the shared feature representations that previously separated older products—a failure known as catastrophic forgetting [2], [3].",
    )
    add_heading(doc, "Shortcomings in Current Systems", level=3)
    add_body(
        doc,
        "Existing retail systems either freeze the catalog completely between expensive full-retraining cycles or rely on keeping large historical replay buffers of older product images [2]. Furthermore, academic studies frequently report only a single aggregate accuracy figure, hiding whether an update silently broke older SKU recognition while scoring high on newly added classes [3], [5].",
    )
    add_heading(doc, "The Core Challenge", level=3)
    add_body(
        doc,
        "At inference time, a real checkout scanner receives no hint ('task ID') indicating whether a scanned item belongs to Batch 1 or Batch 5; it must predict across every SKU seen so far (Class-Incremental Learning). A reliable solution must meet four criteria:",
    )
    add_bullets(
        doc,
        [
            "Preserve recognition accuracy on previously learned SKUs without replaying stored historical images.",
            "Maintain sufficient plasticity to learn visually similar newly introduced SKUs accurately.",
            "Measure old-class accuracy, new-class accuracy, forgetting, latency, and storage transparently.",
            "Expose practical deployment safeguards including out-of-catalogue rejection, SKU retirement, and checkpoint rollback.",
        ],
    )
    add_heading(doc, "Why a More Advanced Solution Is Needed", level=3)
    add_body(
        doc,
        "Retail engineers need both an experimentally honest continual-learning engine and a usable visual platform where new SKUs can be onboarded, benchmarked against sequential fine-tuning and replay baselines, and tested live before rollout.",
    )
    add_heading(doc, "Closing the Gap", level=3)
    add_body(doc, "GOkart resolves this gap by combining three integrated layers:")
    add_bullets(
        doc,
        [
            "A PyTorch + CUDA continual learning pipeline implementing expandable classifiers and per-sample diagonal Fisher EWC.",
            "A FastAPI + SQLite backend managing datasets, stage checkpoints, SSE training streams, and live inference.",
            "A 5-screen Next.js web application for live checkout scanning, incremental SKU onboarding, and forgetting analytics.",
        ],
    )
    add_heading(doc, "Key Takeaway", level=3)
    add_body(
        doc,
        "GOkart transforms continual learning from an offline research equation into an inspectable, real-time grocery SKU recognition system that measures forgetting openly instead of masking it.",
    )

    add_heading(doc, "1.3 Aim of the Project", level=2)
    add_body(
        doc,
        "The aim of this project is to design, implement, and empirically evaluate GOkart, a real-world class-incremental grocery SKU recognition platform powered by Elastic Weight Consolidation (EWC). The platform combines a pre-trained ResNet-18 backbone paired with an incrementally expandable linear/cosine classifier head, per-sample diagonal Fisher importance estimation, and CUDA-accelerated training across disjoint SKU stages. All historical data constraints, stage-only validation rules, out-of-catalogue confidence rejection, and checkpoint rollback workflows are enforced end-to-end inside a SQLite-backed web application.",
    )

    add_heading(doc, "1.4 Objectives of the Project", level=2)
    add_bullets(
        doc,
        [
            "To design and implement an end-to-end Class-Incremental Learning pipeline for grocery SKU images without task identifiers.",
            "To implement both Separate-Pair EWC and Online EWC regularization alongside Sequential Fine-Tuning, LwF, iCaRL, and Joint baselines.",
            "To provide live SKU recognition with side-by-side Baseline vs. EWC prediction, OOD rejection, and decoupled shelf multi-crop support.",
            "To measure old-class retention (A_old), new-class plasticity (A_new), forgetting (Phi_t), storage footprint (S), and inference latency cleanly.",
            "To deploy a responsive Next.js + FastAPI platform capable of live incremental SKU onboarding and safe stage checkpoint rollback.",
        ],
    )

    add_heading(doc, "1.5 Scope of the Project", level=2)
    add_body(doc, "The scope of GOkart covers:")
    add_bullets(
        doc,
        [
            "Incremental image classification over disjoint grocery product stages with no historical photo replay in EWC modes.",
            "Controlled hyperparameter ablations (penalty lambda, online decay gamma, sampled vs. empirical Fisher, cosine head, weight alignment).",
            "Full-stack web management for live scanning, incremental training, experiment charts, and checkpoint rollback.",
        ],
    )
    add_body(doc, "The project strictly scopes out:")
    add_bullets(
        doc,
        [
            "Training custom bounding-box object detectors on dense store shelves (full-frame scenes use a decoupled multi-crop helper so detection errors do not pollute classification metrics).",
            "Multi-store cloud POS payment integration or automated barcode/ERP inventory synchronization.",
        ],
    )

    add_heading(doc, "1.6 Target Users", level=2)
    add_bullets(
        doc,
        [
            "Store & Self-Checkout Operators: Scan items via upload or webcam and compare predictions with OOD and retired-SKU warnings.",
            "Retail Catalog Administrators: Onboard newly launched SKUs incrementally without re-collecting old product photos, or roll back bad updates.",
            "ML Researchers & Students: Inspect forgetting metrics, stability-plasticity curves, Fisher memory footprints, and confusion matrices.",
        ],
    )

    add_heading(doc, "1.7 Advantages of the Proposed System", level=2)
    add_table(
        doc,
        "Table 1.1 Advantages of the Proposed System",
        ["Existing Systems", "GOkart Proposed System"],
        [
            ["Full retraining on old + new photos wastes time and storage.", "Trains only on newly arrived stage images while protecting key weights via EWC."],
            ["Plain fine-tuning erases old SKUs (0.48% old-class retention).", "EWC retains up to 10.81% old accuracy without storing any historical images."],
            ["Single aggregate accuracy hides classifier bias.", "Reports A_old, A_new, and Forgetting Phi_t separately at every stage."],
            ["Unbounded storage growth in naive snapshot logs.", "Online EWC caps Fisher + anchor memory at a constant 134.66 MB (3.66x savings)."],
            ["Research scripts lack live operational controls.", "Full Next.js + FastAPI platform with live scanner, OOD gate, and checkpoint rollback."],
        ],
        col_widths=[3.1, 3.1],
    )

    # -------------------------------------------------------------------------
    # CHAPTER 2: LITERATURE REVIEW & EXISTING SYSTEM
    # -------------------------------------------------------------------------
    add_heading(doc, "2. Literature Review & Existing System", level=1)
    add_heading(doc, "2.1 Review of Existing Research Work", level=2)
    add_body(
        doc,
        "Continual learning research divides sequential learning into task-incremental, domain-incremental, and class-incremental settings [2], [7]. Unlike task-incremental benchmarks where a task identifier narrows down valid outputs at test time, Class-Incremental Learning (CIL) requires predicting across all classes encountered so far without a task ID [2], [5].",
    )
    add_body(
        doc,
        "Major mitigation strategies fall into four families: Regularization methods such as EWC and Progress & Compress penalize shifts in important parameters using Fisher curvature [2]; Distillation methods such as Learning without Forgetting (LwF) match outputs from the previous model as a teacher [8]; Replay methods such as iCaRL and GEM retain small exemplar buffers or statistics [9], [10]; and Bias-Correction methods such as BiC, UCIR, and Weight Alignment rebalance output-layer norms skewed toward recent classes [3], [5].",
    )
    add_body(
        doc,
        "Despite strong progress on general benchmarks, surveys indicate that standalone regularization struggles in class-incremental image recognition [2], [3]. Meanwhile, grocery recognition benchmarks—including GroZi-120, Freiburg Groceries, Products-6K [1], Products-10K, RPC, and Marcus Klasson's GroceryStoreDataset [16]—focus primarily on static fixed-label evaluation rather than sequential SKU arrival.",
    )

    add_heading(doc, "2.2 Traditional Retail Recognition Systems", level=2)
    add_body(doc, "Historically, retail vision systems have relied on:")
    add_bullets(
        doc,
        [
            "Barcode scanning and manual PLU lookups at checkout counters.",
            "Static single-shot CNN classifiers trained once on a closed SKU snapshot.",
        ],
    )
    add_body(doc, "These conventional methods are limited because:")
    add_bullets(
        doc,
        [
            "Fresh produce and unbarcoded items cannot be scanned via standard UPC codes.",
            "Retraining monolithic models from scratch delays new SKU onboarding.",
            "Historical image archives may be unavailable due to storage, vendor licensing, or privacy limits.",
        ],
    )

    add_heading(doc, "2.3 Technology-Based Solutions in Continual Retail", level=2)
    add_body(
        doc,
        "Modern continual learning methods address forgetting in different ways. Replay frameworks like iCaRL [9] achieve high accuracy by herding representative exemplars per class, but require permanent image retention. Parameter-isolation architectures such as PackNet [12] and Progressive Neural Networks require task identity or grow network capacity per stage [5]. Learning without Forgetting (LwF) [8] avoids storing images via logit distillation, yet lacks protection against representation drift on fine-grained classes.",
    )

    add_heading(doc, "2.4 Research Gap Identification", level=2)
    add_body(doc, "Reviewing continual learning and retail vision together exposes four clear practical gaps:")
    add_bullets(
        doc,
        [
            ("Gap 1 — Missing Sequential SKU Evaluation: ", "Retail datasets are rarely evaluated under disjoint multi-stage SKU introduction."),
            ("Gap 2 — Hidden Stability–Plasticity Trade-offs: ", "Aggregate accuracy conceals severe old/new class imbalance in fine-grained products."),
            ("Gap 3 — Unmeasured Memory Overhead: ", "Regularization methods store parameter anchors and Fisher tensors whose byte cost must be compared fairly against replay buffers."),
            ("Gap 4 — Lack of Usable Platforms: ", "Research codebases seldom provide live inference, OOD rejection, and checkpoint rollback tools."),
        ],
    )

    add_table(
        doc,
        "Table 2.1 Comparative Evaluation of Baseline Fine-Tuning, iCaRL Replay, and GOkart (EWC)",
        ["Evaluation Criterion", "Sequential Fine-Tuning", "iCaRL Exemplar Replay [9]", "GOkart (EWC Separate / Online)"],
        [
            ["Historical Image Storage", "None (0 MB)", "Required (4.36 MB for 200 imgs)", "None (stores theta* & Fisher F only)"],
            ["Old-Class Retention (A_T^old)", "Collapsed (0.48%)", "Strong (40.19%)", "Improved over FT (10.81% at lam=1000)"],
            ["Forgetting (Phi_T)", "Severe (76.52%)", "Moderate (40.66%)", "Reduced (58.73% at lam=1000)"],
            ["Peak Storage Footprint (S)", "44.91 MB", "49.27 MB", "493.02 MB (Sep) / 134.66 MB (Online)"],
            ["Platform & OOD Readiness", "Offline script only", "Offline research script", "Full Next.js + FastAPI + Rollback UI"],
        ],
        col_widths=[1.6, 1.4, 1.5, 1.7],
    )

    add_heading(doc, "2.5 Relevance to the Project", level=2)
    add_body(
        doc,
        "The literature directly guides GOkart's experimental design: evaluating EWC against sequential fine-tuning on identical backbones and data splits, reporting old-class and new-class accuracy separately, comparing Separate-Pair vs. Online EWC storage overhead, and including LwF, iCaRL, Cosine Head, Weight Alignment, and Joint Training as transparent contextual references.",
    )

    add_heading(doc, "2.6 Elastic Weight Consolidation & Stability–Plasticity", level=2)
    add_body(
        doc,
        "EWC approximates the Bayesian posterior over network weights after earlier stages as a diagonal Gaussian centered at the previous optimal parameters theta*. The diagonal Fisher Information Matrix F_i measures how sensitive predicted class probabilities are to small changes in each weight. During new-stage learning, a quadratic spring penalty (lambda / 2) * sum F_i * (theta_i - theta*_i)^2 protects critical weights while leaving low-Fisher weights free to adapt. Online EWC maintains one exponentially decayed Fisher accumulator F_tilde_k = gamma * F_tilde_{k-1} + F_k, preventing memory from growing linearly with the number of stages.",
    )

    add_heading(doc, "2.7 Justification for GOkart", level=2)
    add_body(
        doc,
        "GOkart is proposed to bridge continual learning theory and practical supermarket SKU deployment by measuring accuracy, forgetting, training runtime, latency, and exact byte storage side by side inside an accessible web platform.",
    )

    # -------------------------------------------------------------------------
    # CHAPTER 3: SYSTEM ANALYSIS
    # -------------------------------------------------------------------------
    add_heading(doc, "3. System Analysis", level=1)
    add_heading(doc, "3.1 Existing System", level=2)
    add_body(
        doc,
        "Conventional retail recognition models train once on a frozen product catalog. Whenever new SKUs arrive, operators either rebuild the entire dataset archive and retrain from scratch (slow and storage-heavy) or fine-tune exclusively on new images, causing severe catastrophic forgetting of older products.",
    )

    add_heading(doc, "3.2 Proposed System", level=2)
    add_body(
        doc,
        "GOkart introduces a modular continual learning platform where new SKU subsets arrive sequentially across stages. After each training stage, the system estimates per-sample diagonal Fisher importance, stores lightweight anchor parameters, expands the classifier head cleanly for subsequent SKUs, and serves live predictions through a FastAPI + Next.js web application.",
    )

    add_heading(doc, "3.3 System Overview", level=2)
    add_body(doc, "The end-to-end platform executes four core operational processes:")
    add_bullets(
        doc,
        [
            "Data Partitioning: Split datasets into disjoint stage classes C_1..C_T with strict stage-only validation and cumulative test sets.",
            "Incremental Training & Consolidation: Train Stage 1 with cross-entropy, estimate diagonal Fisher, expand the head for Stage t > 1, and train with the EWC penalty.",
            "Evaluation & Cost Profiling: Measure A_t, A_old, A_new, Phi_t, exact byte storage S, training time, and inference latency.",
            "Live Serving & Lifecycle Control: Serve Top-K SKU recognition, OOD rejection, Baseline-vs-EWC comparison, live onboarding, and checkpoint rollback.",
        ],
    )

    add_heading(doc, "3.4 System Requirements", level=2)
    add_body(doc, "Functional Requirements:", bold_prefix="")
    add_bullets(
        doc,
        [
            "Register datasets and automatically build reproducible disjoint CIL stage manifests.",
            "Execute Separate-Pair EWC, Online EWC, and baseline runs with live Server-Sent Events (SSE) progress.",
            "Classify uploaded or webcam product images with confidence thresholds, OOD rejection, and side-by-side baseline comparison.",
            "Onboard brand-new SKU image folders incrementally and roll back or retire SKUs via SQLite registry controls.",
        ],
    )
    add_body(doc, "Non-Functional Requirements:", bold_prefix="")
    add_bullets(
        doc,
        [
            ("Usability: ", "Clean 5-page dashboard with 1-click sample product loading and CSV/chart exports."),
            ("Performance & Reliability: ", "CUDA AMP mixed precision on RTX 4050 (6 GB VRAM) achieving < 1 ms/image batch inference and sub-25 ms single-image GPU prediction."),
            ("Privacy & Storage Efficiency: ", "Zero raw historical image storage required for EWC and Online EWC modes."),
            ("Scalability & Reproducibility: ", "Fixed random seeds, deterministic manifests, and full Table VI parameter logging in SQLite."),
        ],
    )

    add_heading(doc, "3.5 Use Case Description", level=2)
    add_body(
        doc,
        "Three primary actors interact with GOkart: Store Operators scan products in the Live Scanner and inspect OOD/retired-SKU flags; Catalog Administrators upload new SKU photos in Training Studio or roll back checkpoints in Catalog; and ML Researchers run lambda/Fisher ablations and export forgetting analytics.",
    )
    add_figure(doc, "Figure 3.1 Use Case Diagram of GOkart", DIAGRAMS_DIR / "fig_3_1_use_case.png")

    add_heading(doc, "3.6 Feasibility Overview", level=2)
    add_body(doc, "A three-dimensional feasibility assessment confirms practical viability on standard laptop workstation hardware:")
    add_table(
        doc,
        "Table 3.1 Feasibility Overview",
        ["Feasibility Type", "Observation"],
        [
            ["Technical", "Fully built on open-source Python 3.13, PyTorch 2.11+CUDA 12.8, FastAPI, SQLite, and Next.js 14; runs smoothly within 6 GB RTX 4050 VRAM."],
            ["Economic", "Zero proprietary cloud fees or paid licenses required; MIT-licensed GroceryStoreDataset and open tools minimize implementation and maintenance cost."],
            ["Operational", "Browser UI provides 1-click sample scanning, live onboarding forms, visual charts, and safe checkpoint rollback for non-ML store staff."],
        ],
        col_widths=[1.5, 4.7],
    )

    add_heading(doc, "3.7 System Architecture", level=2)
    add_body(
        doc,
        "GOkart follows a strict 3-tier modular architecture: Module 7 (Next.js frontend on port 3000) communicates via HTTP JSON and SSE with Module 6 (FastAPI service layer on port 8000), which orchestrates Modules 1–5 (PyTorch continual learning engine) backed by SQLite metadata and disk tensor checkpoints.",
    )
    add_figure(doc, "Figure 3.2 System Architecture of GOkart", DIAGRAMS_DIR / "fig_3_2_system_architecture.png")

    add_heading(doc, "3.8 EWC Incremental Pipeline", level=2)
    add_body(
        doc,
        "The EWC pipeline trains Stage 1 normally, computes per-sample diagonal Fisher curvature, and anchors parameters before Stage t > 1 arrives. New classifier rows are initialized cleanly and left unpenalized while all prior weights receive quadratic stiffness proportional to lambda * F.",
    )
    add_figure(doc, "Figure 3.3 EWC Incremental Pipeline Architecture", DIAGRAMS_DIR / "fig_3_3_ewc_pipeline.png")
    add_body(doc, "The pipeline operates in four sequential steps:")
    add_bullets(
        doc,
        [
            "Train Stage 1 on initial SKUs C_1 using standard cross-entropy loss.",
            "Estimate per-sample diagonal Fisher F_t and store parameter anchor theta*_t.",
            "Expand classifier head h_psi with unpenalized rows for newly arrived classes C_t and optimize Eq. (3).",
            "Evaluate over all cumulative classes C_1:t without task IDs, log metrics, and update Separate or Online EWC state.",
        ],
    )

    add_heading(doc, "3.9 Sequence of Operation", level=2)
    add_body(
        doc,
        "During training and inference, requests pass cleanly from the browser client through FastAPI to the Training Controller, EWC Consolidator, and SQLite/checkpoint storage.",
    )
    add_figure(doc, "Figure 3.4 Sequence Diagram of Incremental Training & Live Inference", DIAGRAMS_DIR / "fig_3_4_sequence_diagram.png")

    add_heading(doc, "3.10 Workflow Behavior Model", level=2)
    add_body(
        doc,
        "Upon opening the dashboard, users branch cleanly into Live Product Scanning (with OOD checking and Baseline comparison), Incremental SKU Onboarding (updating checkpoints without old images), or Benchmark Analytics (inspecting stability-plasticity charts and exporting tables).",
    )
    add_figure(doc, "Figure 3.5 Activity Diagram of User Interaction", DIAGRAMS_DIR / "fig_3_5_activity_diagram.png")

    add_heading(doc, "3.11 Database Schema", level=2)
    add_body(
        doc,
        "All dataset manifests, SKU statuses, experiment hyperparameters, per-stage accuracies, checkpoint byte counts, and prediction audit logs are stored in a normalized 6-table SQLite database (gokart.db) rather than storing raw historical customer photos.",
    )
    add_figure(doc, "Figure 3.6 Entity Relationship Diagram of GOkart", DIAGRAMS_DIR / "fig_3_6_er_diagram.png")
    add_body(doc, "The relational schema guarantees:")
    add_bullets(
        doc,
        [
            "Traceable stage provenance linking every SKU class to the exact stage in which it was introduced.",
            "Exact byte-level storage accounting (model weights, Fisher tensors, anchors, and replay buffers) per checkpoint.",
            "Instant safe checkpoint switching and rollback without corrupting earlier model states.",
        ],
    )

    add_heading(doc, "3.12 User Interface Implementation", level=2)
    add_body(
        doc,
        "The Next.js 14 frontend uses a dark high-contrast retail-command theme with responsive navigation across Overview, Live Scanner, Training Studio, Analytics, and Catalog & Rollback. Figures 3.7 and 3.8 show actual screenshots captured from the live running platform.",
    )
    add_figure(doc, "Figure 3.7 Welcome Screen UI Screenshot (Overview Dashboard)", SHOTS_DIR / "fig_3_7_welcome_screen.png")
    add_figure(doc, "Figure 3.8 Live SKU Scanner UI Screenshot (Side-by-Side EWC vs. SeqFT)", SHOTS_DIR / "fig_3_8_main_screen.png")
    add_body(doc, "Key user interface capabilities include:")
    add_bullets(
        doc,
        [
            "Live GPU telemetry badge, active checkpoint summary, and EWC formulation display.",
            "Side-by-side EWC vs. Sequential Fine-Tuning inference with Top-5 probability bars and Stage provenance tags.",
            "Adjustable Out-of-Catalogue (OOD) rejection slider, webcam capture, and decoupled shelf multi-crop scanning.",
        ],
    )

    add_heading(doc, "3.13 Code-Level Implementation", level=2)
    add_body(
        doc,
        "Figures 3.9–3.11 showcase actual production code from the core expandable classifier, per-sample diagonal Fisher estimator, and FastAPI inference endpoint.",
    )
    add_figure(doc, "Figure 3.9 Core Module Setup — ExpandableClassifierHead (backbone.py)", SHOTS_DIR / "fig_3_9_core_module_code.png")
    add_figure(doc, "Figure 3.10 Main Logic — Per-Sample Diagonal Fisher Estimator (ewc.py)", SHOTS_DIR / "fig_3_10_main_logic_code.png")
    add_figure(doc, "Figure 3.11 API Endpoint — Live Predict & Comparison Route (inference.py)", SHOTS_DIR / "fig_3_11_api_endpoint_code.png")

    add_heading(doc, "3.14 Benefits of Proposed System", level=2)
    add_table(
        doc,
        "Table 3.2 Benefits of the Proposed System",
        ["Limitation in Conventional Workflows", "Measured Benefit in GOkart"],
        [
            ["Historical product photos must be archived forever.", "EWC consolidates knowledge using Fisher importance without retaining old images."],
            ["No visibility into old-class erasure during updates.", "Tracks A_old, A_new, and Phi_t at every stage and visualizes classifier imbalance."],
            ["Linear memory growth with multi-stage EWC snapshots.", "Online EWC maintains constant 134.66 MB peak storage across 5 stages."],
            ["Unknown/outside products force false store checkouts.", "Confidence threshold & normalized entropy flag Out-of-Catalogue inputs safely."],
            ["Harmful model updates require manual redeployment.", "1-click checkpoint rollback restores any earlier safe stage instantaneously."],
        ],
        col_widths=[3.1, 3.1],
    )

    add_heading(doc, "3.15 Operational Summary", level=2)
    add_bullets(
        doc,
        [
            "Register grocery image dataset and partition SKUs deterministically into disjoint stages.",
            "Train Stage 1, consolidate parameter importance, and expand the head cleanly for new stages.",
            "Evaluate cumulative accuracy, old/new balance, forgetting, storage, and inference speed.",
            "Serve live predictions, compare checkpoints side-by-side, and onboard new SKUs from the browser UI.",
        ],
    )
    add_body(doc, "This modular workflow ensures transparent, reproducible, and practically deployable incremental grocery recognition.")

    # -------------------------------------------------------------------------
    # CHAPTER 4: MODULES / FUNCTIONALITY / BENCHMARKS / PROGRESS
    # -------------------------------------------------------------------------
    add_heading(doc, "4. Modules / Functionality / Work Progress Status", level=1)
    add_heading(doc, "4.1 Introduction", level=2)
    add_body(
        doc,
        "This chapter details the seven software modules implemented in GOkart, their completion and verification status, the measured 13-run experimental evaluation on GroceryStoreDataset, and the 12-week project timeline.",
    )

    add_heading(doc, "4.2 List of Modules and Functional Description", level=2)
    add_table(
        doc,
        "Table 4.1 Modules & Functionality Summary",
        ["Module", "Description"],
        [
            ["Module 1: Dataset & Stage Splitter", "Ingests datasets, builds disjoint C_1..C_T splits, and caches uint8 tensors for GPU transforms."],
            ["Module 2: Backbone & Expandable Head", "Provides ResNet/MobileNet/ConvNeXt backbones, dynamic row expansion, and bias layers."],
            ["Module 3: EWC Consolidation Engine", "Computes per-sample sampled/empirical diagonal Fisher and Separate/Online penalties."],
            ["Module 4: Training Controller & Baselines", "Runs SeqFT, EWC, LwF, iCaRL, Weight Alignment, Cosine Head, and Joint training."],
            ["Module 5: Evaluation & Cost Profiler", "Measures A_t, A_bar, A_old, A_new, Phi_t, exact byte storage S, and GPU/CPU timings."],
            ["Module 6: FastAPI & SQLite Backend", "Exposes REST/SSE endpoints, OOD checks, multi-crop mode, onboarding, and rollback."],
            ["Module 7: Next.js Web Platform", "5-page interactive frontend for scanning, training, analytics charts, and catalog control."],
        ],
        col_widths=[2.4, 3.8],
    )

    modules_detail = [
        ("4.2.1 Module 1: Dataset Ingestion & Stage Splitter", "Handles deterministic dataset loading, official train/val/test parsing, and class-incremental partitioning.", ["Parses GroceryStoreDataset (81 classes, 5,421 images) and generic class-folder datasets.", "Enforces mutually disjoint stage sets C_s intersect C_t = empty and stage-only validation.", "RAM-caches resized uint8 tensors paired with batched GPU torchvision.transforms.v2 augmentations (4x speedup)."], "Completed and verified via test_disjoint_stage_manifest in pytest."),
        ("4.2.2 Module 2: Backbone & Expandable Classifier", "Constructs the feature extractor g_phi and dynamically expandable classifier head h_psi.", ["Wraps timm backbones (ResNet-18/34/50, MobileNetV3-Large, ConvNeXt-Tiny).", "Appends new class weight/bias rows while preserving prior rows bit-for-bit.", "Supports cosine-normalized heads, BiC affine layer, and replay-free Weight Alignment."], "Completed and verified via test_expandable_head_preserves_old_weights and test_weight_alignment_balances_norms."),
        ("4.2.3 Module 3: EWC Consolidation Engine", "Computes parameter importance after each stage and enforces the quadratic penalty.", ["Estimates diagonal Fisher using batch_size=1 so per-sample gradients do not cancel across batches.", "Supports both sampled-label Fisher (Eq. 2) and empirical Fisher, plus optional normalization.", "Implements Separate-Pair EWC (Eq. 3) and decaying Online EWC (Eq. 4), leaving new rows unpenalized."], "Completed and verified via test_ewc_penalty_zero_at_anchor_and_unpenalized_new_rows."),
        ("4.2.4 Module 4: Training Controller & Baselines", "Coordinates reproducible multi-stage experiments under CUDA AMP mixed precision.", ["Runs Sequential FT (lambda=0), Separate/Online EWC, LwF Distillation, iCaRL Herding Replay, and Joint Upper Bound.", "Streams live epoch loss, stage validation accuracy, and stage metrics via callback queues.", "Saves stage checkpoints, EWC Fisher tensors, and Table VI configs to disk."], "Completed and verified via test_end_to_end_smoke_experiment and full 13-run GPU suite."),
        ("4.2.5 Module 5: Evaluation & Cost Profiler", "Quantifies retention, plasticity, forgetting, memory cost, and latency after every stage.", ["Computes A_t, A_bar, A_old, A_new, per-class confusion matrices, and Phi_t (Eq. 6).", "Measures exact tensor + exemplar buffer byte footprint S = S_theta + S_F + S_theta* + S_mem.", "Records wall-clock training time and CUDA-synchronized inference latency."], "Completed and verified via test_forgetting_phi_formula and export_report_assets.py."),
        ("4.2.6 Module 6: FastAPI Backend & SQLite Store", "Provides the REST + SSE API layer and relational metadata persistence.", ["Serves live Top-K prediction, OOD confidence rejection, decoupled multi-crop shelf scanning, and Baseline vs. EWC compare.", "Handles live SKU photo uploads to incrementally extend the active checkpoint.", "Manages SKU active/retired flags and 1-click checkpoint rollback in SQLite."], "Completed and verified via FastAPI TestClient suite and verify_e2e.py."),
        ("4.2.7 Module 7: Next.js Web Platform", "Delivers a responsive 5-screen web interface for operators and researchers.", ["Overview (/), Live Scanner (/recognize), and Training Studio (/studio) with real-time SSE console.", "Analytics (/experiments) with 5 Recharts plots, 13-run comparison table, and 81-SKU confusion matrix.", "Catalog (/catalog) for SKU status control and checkpoint activation/rollback."], "Completed, production-built (next build), and verified live in Chrome with zero console/HTTP errors."),
    ]
    for title, desc, funcs, status in modules_detail:
        add_heading(doc, title, level=3)
        add_body(doc, desc, space_after=3)
        add_body(doc, "Key functionalities:", space_after=2)
        add_bullets(doc, funcs)
        add_body(doc, f"Status: {status}", space_after=6, justify=False)

    # 4.3 Experimental Results
    add_heading(doc, "4.3 Experimental Benchmark Results (GroceryStoreDataset)", level=2)
    add_body(
        doc,
        "All 13 controlled runs were executed on an NVIDIA GeForce RTX 4050 Laptop GPU (PyTorch 2.11.0+cu128, AMP FP16) over Marcus Klasson's GroceryStoreDataset (81 fine-grained classes, 5,421 smartphone images, split into 21 + 15 + 15 + 15 + 15 disjoint stages, 8 epochs/stage, batch size 32, AdamW lr=3e-4, seed=42). Table 4.3 and Figures 4.1–4.7 report the measured benchmark outcomes and live interactive web dashboards.",
    )
    add_table(
        doc,
        "Table 4.3 Measured 13-Run Continual Learning Benchmark on GroceryStoreDataset (81 SKUs, 5 Stages)",
        ["Run", "Method", "Lam", "A_bar (%)", "A_T (%)", "A_old (%)", "A_new (%)", "Phi_T (%)", "Time (s)", "Mem (MB)"],
        [
            ["seq_ft", "Sequential FT", "0", "30.56", "13.84", "0.48", "86.75", "76.52", "79.6", "44.91"],
            ["ewc_sep_lam5", "Separate EWC", "5", "30.47", "14.53", "2.71", "78.96", "72.36", "193.4", "493.02"],
            ["ewc_sep_lam50", "Separate EWC", "50", "30.94", "16.26", "5.05", "77.40", "69.40", "211.9", "493.02"],
            ["ewc_online_lam50", "Online EWC", "50", "31.11", "16.30", "4.95", "78.18", "69.59", "158.1", "134.66"],
            ["ewc_sep_lam250", "Separate EWC", "250", "30.96", "17.26", "6.81", "74.29", "64.81", "193.8", "493.02"],
            ["ewc_sep_lam1000", "Separate EWC", "1000", "30.97", "18.91", "10.81", "63.12", "58.73", "140.4", "493.02"],
            ["ewc_sep_lam5000", "Separate EWC", "5000", "29.49", "15.90", "13.38", "29.61", "52.13", "136.6", "493.02"],
            ["ewc_emp_lam50", "Empirical Fisher", "50", "31.12", "15.94", "3.57", "83.38", "72.63", "142.0", "493.02"],
            ["ewc_wa_lam50", "EWC + Weight Align", "50", "29.86", "13.64", "2.67", "73.51", "70.21", "144.0", "493.02"],
            ["ewc_cosine_lam50", "EWC + Cosine Head", "50", "39.70", "19.72", "6.81", "90.13", "81.86", "135.4", "493.02"],
            ["lwf", "LwF Distillation", "0", "29.77", "14.41", "1.76", "83.38", "71.34", "46.6", "44.91"],
            ["icarl_b200", "iCaRL (200 Ex.)", "0", "52.44", "48.05", "40.19", "90.91", "40.66", "87.0", "49.27"],
            ["joint_upper", "Joint (Non-CIL)", "0", "68.53", "74.97", "75.95", "69.61", "-0.55", "127.5", "44.91"],
        ],
        col_widths=[1.48, 1.24, 0.34, 0.44, 0.44, 0.45, 0.45, 0.45, 0.43, 0.48],
        font_size=7,
        cell_pad_tb=45,
    )

    add_figure(doc, "Figure 4.1 Class-Incremental Accuracy A_t Across 5 Stages", ASSETS_DIR / "fig_overall_accuracy.png")
    add_figure(doc, "Figure 4.2 Final-Stage Stability (A_old) vs. Plasticity (A_new)", ASSETS_DIR / "fig_old_vs_new.png")
    add_figure(doc, "Figure 4.3 Stability–Plasticity Trade-Off Across Lambda", ASSETS_DIR / "fig_lambda_ablation.png")
    add_figure(doc, "Figure 4.4 Peak Storage Overhead Comparison (Model + Fisher + Replay)", ASSETS_DIR / "fig_storage_comparison.png")
    add_figure(doc, "Figure 4.5 Live Web Analytics Dashboard Screenshot (/experiments)", SHOTS_DIR / "fig_4_5_analytics_ui.png", width_in=5.8, max_height_in=3.8)
    add_figure(doc, "Figure 4.6 Incremental Training Studio UI Screenshot (/studio)", SHOTS_DIR / "fig_4_6_studio_ui.png", width_in=5.8, max_height_in=3.8)
    add_figure(doc, "Figure 4.7 SKU Catalog & Checkpoint Rollback UI Screenshot (/catalog)", SHOTS_DIR / "fig_4_7_catalog_ui.png", width_in=5.8, max_height_in=3.8)

    doc.add_page_break()
    add_heading(doc, "4.4 Work Progress Status Table", level=2)
    add_table(
        doc,
        "Table 4.2 Work Progress Status of GOkart",
        ["Week", "Duration", "Major Tasks & Activities", "Progress Review"],
        [
            ["1 – 2", "Weeks 1–2", "Literature survey on catastrophic forgetting, EWC, and retail SKU datasets; problem formulation.", "Completed: Research paper & gap matrix finalized."],
            ["3 – 4", "Weeks 3–4", "Backend: Python 3.13 CUDA environment, Module 1 dataset splitter, Module 2 expandable backbone.", "Completed: Disjoint stage & weight-preservation tests passed."],
            ["5 – 6", "Weeks 5–6", "Backend: Module 3 per-sample Fisher EWC engine, Module 4 training controller & contextual baselines.", "Completed: Gradient & smoke pipeline verified."],
            ["7 – 8", "Weeks 7–8", "Backend: Module 5 evaluator/cost profiler, Module 6 FastAPI + SQLite REST/SSE endpoints.", "Completed: API integration tests passed."],
            ["9 – 10", "Weeks 9–10", "Frontend: Module 7 Next.js 5-page platform (Overview, Scanner, Studio, Analytics, Catalog).", "Completed: Production build & browser verification passed."],
            ["11 – 12", "Weeks 11–12", "Experiments & Testing: 13-run RTX 4050 benchmark, asset exports, E2E verification, final report.", "Completed: 8/8 pytest, E2E, and Chrome UI checks passed."],
        ],
        col_widths=[0.7, 1.0, 2.5, 2.0],
        font_size=10,
    )
    add_body(doc, "All seven modules, experimental runs, and live web verification checks are completed and documented.")

    # -------------------------------------------------------------------------
    # CHAPTER 5: CONCLUSION AND FUTURE SCOPE
    # -------------------------------------------------------------------------
    add_heading(doc, "5. Conclusion And Future Scope", level=1)
    add_heading(doc, "Conclusion", level=2)
    add_body(
        doc,
        "The GOkart project successfully builds and evaluates a full-stack class-incremental grocery SKU recognition platform using Elastic Weight Consolidation (EWC). Whereas static training fails to adapt and sequential fine-tuning suffers near-total erasure of older SKUs (A_T^old = 0.48%, Phi_T = 76.52%), EWC reduces forgetting to 58.73% and improves old-class accuracy to 10.81% at lambda=1000 without storing historical product images.",
    )
    add_body(
        doc,
        "Measured multi-stage experiments on 81 GroceryStoreDataset classes confirm all three working hypotheses: EWC lowers forgetting relative to sequential fine-tuning; excessive stiffness (lambda=5000) degrades new-SKU plasticity from 63.12% down to 29.61%; and standalone regularization retains an old/new classifier gap compared to exemplar replay (iCaRL reaches 48.05% A_T using 4.36 MB of kept images, whereas Online EWC reduces Fisher storage 3.66x from 493.02 MB to 134.66 MB). Adding a Cosine head boosts average incremental accuracy to 39.70%.",
    )

    add_heading(doc, "Future Scope", level=2)
    add_bullets(
        doc,
        [
            ("Hybrid EWC + Minimal Exemplar Memory: ", "Combine Online EWC with a tiny 1–2 exemplar/class replay buffer to eliminate residual class-incremental classifier bias."),
            ("Classifier Bias Correction (BiC / UCIR): ", "Evaluate balanced post-stage logit calibration on top of EWC to separate representation drift from output magnitude bias."),
            ("Two-Stage Shelf Detection + Classification: ", "Pair GOkart's continual classifier with a dedicated YOLO/RT-DETR shelf detector for multi-item checkout baskets."),
            ("Packaging-Change Adaptation: ", "Handle existing SKU visual refreshes where old appearances must be smoothly updated rather than rigidly frozen."),
            ("Multi-Seed Large-Scale SKU Benchmarks: ", "Extend evaluation across multiple random class orders on 6,348-SKU Products-6K and 10,000-SKU Products-10K catalogs."),
        ],
    )
    add_body(doc, "Together, these extensions chart a clear path toward privacy-preserving continual retail AI deployment.")

    # -------------------------------------------------------------------------
    # CHAPTER 6: REFERENCES
    # -------------------------------------------------------------------------
    add_heading(doc, "6. References", level=1)
    refs = [
        '[1] K. Georgiadis et al., "Products-6K: A large-scale groceries product recognition dataset," in Proc. PETRA, 2021.',
        '[2] M. Masana et al., "Class-incremental learning: Survey and performance evaluation," IEEE Trans. Pattern Anal. Mach. Intell., vol. 45, no. 5, 2023.',
        '[3] J. Bako and J. Kalita, "Addressing catastrophic forgetting in class-incremental learning—A survey," Artificial Intelligence Review, vol. 59, art. 180, 2026.',
        '[4] Z. Mai et al., "Online continual learning in image classification: An empirical survey," Neurocomputing, vol. 469, pp. 28–51, 2022.',
        '[5] D.-W. Zhou et al., "Class-incremental learning: A survey," arXiv preprint, 2023.',
        '[6] Y. Luo, L. Yin, W. Bai, and K. Mao, "An appraisal of incremental learning methods," Entropy, vol. 22, art. 1190, 2020.',
        '[7] G. M. van de Ven and A. S. Tolias, "Three scenarios for continual learning," arXiv preprint, 2019.',
        '[8] Z. Li and D. Hoiem, "Learning without forgetting," in Proc. ECCV, 2016.',
        '[9] S.-A. Rebuffi et al., "iCaRL: Incremental classifier and representation learning," in Proc. CVPR, 2017.',
        '[10] D. Lopez-Paz and M. Ranzato, "Gradient episodic memory for continual learning," in Proc. NeurIPS, 2017.',
        '[11] R. Kemker and C. Kanan, "FearNet: Brain-inspired model for incremental learning," in Proc. ICLR, 2018.',
        '[12] A. Mallya and S. Lazebnik, "PackNet: Adding multiple tasks to a single network by iterative pruning," in Proc. CVPR, 2018.',
        '[13] A. Mallya, D. Davis, and S. Lazebnik, "Piggyback: Adapting a single network to multiple tasks by learning to mask weights," in Proc. ECCV, 2018.',
        '[14] J. Serra et al., "Overcoming catastrophic forgetting with hard attention to the task," arXiv:1801.01423, 2018.',
        '[15] M. Riemer et al., "Learning to learn without forgetting by maximizing transfer and minimizing interference," in Proc. ICLR, 2019.',
        '[16] M. Klasson, C. Zhang, and H. Kjellstrom, "A hierarchical grocery store image dataset with visual and semantic labels," in Proc. IEEE WACV, 2019.',
    ]
    for ref in refs:
        add_body(doc, ref, space_after=4, justify=False)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out_docx = REPORT_DIR / "GOkart_Final_Project_Report.docx"
    doc.save(out_docx)
    print(f"[ok] Saved Word report to {out_docx}")
    return out_docx


if __name__ == "__main__":
    build_report()
