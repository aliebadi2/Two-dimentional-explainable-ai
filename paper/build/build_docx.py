"""Build the paper DOCX from paper.md, then export a PDF via Word."""
from __future__ import annotations

import os
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
MD = Path(os.environ.get("PAPER_MD", str(HERE / "paper.md")))
OUT = Path(os.environ.get("PAPER_OUT", str(HERE.parent / "paper_v1.docx")))
FIG = Path(os.environ.get("PAPER_FIG", str(HERE.parent / "figures")))

NAVY = RGBColor(0x1F, 0x3A, 0x5F)
GREY = RGBColor(0x55, 0x5F, 0x6D)


def add_page_number(par):
    run = par.add_run()
    for kind, text in (("begin", None), ("instr", " PAGE "), ("separate", None), ("end", None)):
        if kind == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
        run._r.append(el)


def set_cell_border(cell, **kwargs):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    for edge in ("top", "bottom"):
        if edge in kwargs:
            el = borders.find(qn(f"w:{edge}"))
            if el is None:
                el = OxmlElement(f"w:{edge}")
                borders.append(el)
            for k, v in kwargs[edge].items():
                el.set(qn(f"w:{k}"), str(v))


def inline(par, text, size=None, color=None, italic=False):
    parts = re.split(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", text)
    for part in parts:
        if not part:
            continue
        bold = part.startswith("**") and part.endswith("**")
        ital = part.startswith("*") and part.endswith("*") and not bold and len(part) > 2
        code = part.startswith("`") and part.endswith("`")
        clean = part[2:-2] if bold else part[1:-1] if (ital or code) else part
        run = par.add_run(clean)
        run.bold = bold
        run.italic = ital or italic
        if code:
            run.font.name = "Consolas"
        if size:
            run.font.size = Pt(size)
        if color:
            run.font.color.rgb = color


def add_paragraph(doc, text, size=10.5, first=0.0, before=0, after=6, justify=True, color=None, italic=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.15
    pf.first_line_indent = Cm(first)
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    inline(p, text, size=size, color=color, italic=italic)
    return p


def add_heading(doc, text, level):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(14 if level == 2 else 10)
    pf.space_after = Pt(6)
    pf.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(13 if level == 2 else 11.5)
    run.font.color.rgb = NAVY
    if level == 2:
        pPr = p._p.get_or_add_pPr()
        pBdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "2")
        bottom.set(qn("w:color"), "1F3A5F")
        pBdr.append(bottom)
        pPr.append(pBdr)
    return p


def add_table(doc, rows):
    ncol = max(len(r) for r in rows)
    table = doc.add_table(rows=0, cols=ncol)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for ri, row in enumerate(rows):
        cells = table.add_row().cells
        for j in range(ncol):
            cell = cells[j]
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            txt = row[j] if j < len(row) else ""
            inline(p, txt, size=8.2)
            if ri == 0:
                for run in p.runs:
                    run.bold = True
                set_cell_border(cell, top={"val": "single", "sz": 8}, bottom={"val": "single", "sz": 6})
            if ri == len(rows) - 1:
                set_cell_border(cell, bottom={"val": "single", "sz": 8})
    # spacing after table
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return table


def main():
    text = MD.read_text(encoding="utf-8")
    lines = text.splitlines()

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.2)
    sec.bottom_margin = Cm(2.2)
    sec.left_margin = Cm(2.3)
    sec.right_margin = Cm(2.3)

    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)

    # footer page number
    footer_p = sec.footer.paragraphs[0]
    footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_page_number(footer_p)

    title_done = False
    subtitle_done = False
    in_refs = False
    i = 0
    fig_no = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            i += 1
            continue

        if stripped == "[[PAGEBREAK]]":
            doc.add_page_break()
            i += 1
            continue

        if stripped.startswith("[[FIG:"):
            m = re.match(r"\[\[FIG:([^|]+)\|(.*)\]\]", stripped)
            name, caption = m.group(1), m.group(2)
            img = FIG / f"{name}.png"
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            width = Cm(14.0) if name in ("fig3_budget", "fig4_budget", "fig5_transfer") else Cm(16.0)
            p.add_run().add_picture(str(img), width=width)
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            cap.paragraph_format.space_after = Pt(10)
            inline(cap, caption, size=8.8, color=GREY)
            i += 1
            continue

        if stripped.startswith("# ") and not title_done:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(stripped[2:])
            run.bold = True
            run.font.size = Pt(17)
            run.font.color.rgb = NAVY
            title_done = True
            i += 1
            continue

        if stripped.startswith("## ") and not subtitle_done and not stripped.startswith("## Abstract"):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(8)
            run = p.add_run(stripped[3:])
            run.italic = True
            run.font.size = Pt(11.5)
            run.font.color.rgb = GREY
            subtitle_done = True
            i += 1
            continue

        if stripped.startswith("## "):
            heading = stripped[3:]
            in_refs = heading.strip().lower() == "references"
            add_heading(doc, heading, 2)
            i += 1
            continue

        if stripped.startswith("### "):
            add_heading(doc, stripped[4:], 3)
            i += 1
            continue

        if stripped.startswith("**Table "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.keep_with_next = True
            inline(p, stripped, size=8.8, color=GREY)
            i += 1
            continue

        if stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = lines[i].strip().strip("|")
                cells = [c.strip() for c in row.split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                add_table(doc, rows)
            continue

        if stripped.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.12
            inline(p, stripped[2:], size=10.3)
            i += 1
            continue

        # author line / affiliation
        if stripped.startswith("**Ali Ebadi"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            inline(p, stripped, size=11)
            i += 1
            continue
        if stripped.startswith("Department of Electrical"):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(10)
            run = p.add_run(stripped)
            run.font.size = Pt(9.5)
            run.font.color.rgb = GREY
            i += 1
            continue

        if in_refs:
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_after = Pt(3)
            pf.line_spacing = 1.05
            pf.left_indent = Cm(0.6)
            pf.first_line_indent = Cm(-0.6)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            inline(p, stripped, size=9)
            i += 1
            continue

        # abstract body: slightly smaller, italic label handled by heading
        add_paragraph(doc, stripped, size=10.5, after=6)
        i += 1

    # core properties
    doc.core_properties.title = os.environ.get(
        "PAPER_TITLE", "When Combining Explainers Hurts")
    doc.core_properties.author = "Ali Ebadi; Razieh Rastgoo"
    doc.core_properties.subject = os.environ.get(
        "PAPER_SUBJECT", "Cross-family fusion, exact-occlusion measurement, and arbitration for time-series forecasters")
    doc.core_properties.keywords = os.environ.get(
        "PAPER_KEYWORDS", "explainable AI; time-series forecasting; faithfulness; counterfactual; time-frequency; occlusion")

    doc.save(str(OUT))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
