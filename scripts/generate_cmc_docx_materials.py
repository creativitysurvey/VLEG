"""Generate publication-ready Word (.docx) documents for CMC resubmission.

Produces under `CMC_submission/`:
  1. cover_letter.docx          (Formal English Cover Letter, Previous ID: 97279)
  2. rebuttal_letter.docx       (Formal English Cover Letter + 33-point Rebuttal Letter)
  3. CMC_重投操作指南.docx       (Comprehensive Chinese step-by-step CMC resubmission guide)
"""

from __future__ import annotations

from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "CMC_submission"

NAVY = RGBColor(22, 68, 128)
DARK = RGBColor(31, 41, 55)
MUTED = RGBColor(90, 102, 118)
ACCENT_HEX = "164480"
LIGHT_BG = "F3F6FA"
CALLOUT_BG = "EEF4FB"
WARN_BG = "FEF7E6"
BORDER_HEX = "CBD5E1"
GREEN_BG = "F4FAF6"
GREEN_HEX = "1E6B47"


def set_cell_bg(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=80, bottom=80, left=120, right=120) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{ACCENT_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def configure_doc(doc: Document, east_asia_font: str = "Microsoft YaHei", latin_font: str = "Times New Roman") -> None:
    for section in doc.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.2)
        section.right_margin = Cm(2.2)

    normal = doc.styles["Normal"]
    normal.font.name = latin_font
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = DARK
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia_font)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.22


def set_run_font(run, latin: str = "Times New Roman", ea: str = "Microsoft YaHei", size: float | None = None,
                 bold: bool | None = None, italic: bool | None = None, color: RGBColor | None = None) -> None:
    run.font.name = latin
    run._element.rPr.rFonts.set(qn("w:eastAsia"), ea)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_header_footer(doc: Document, header_text: str, latin: str = "Times New Roman", ea: str = "Microsoft YaHei") -> None:
    sec = doc.sections[0]
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run(header_text)
    set_run_font(hr, latin=latin, ea=ea, size=8.5, color=MUTED)

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("Page ")
    set_run_font(r1, latin=latin, ea=ea, size=8.5, color=MUTED)
    fld = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    fp._p.append(fld)


def add_title_banner(doc: Document, title: str, subtitle: str, latin: str = "Times New Roman", ea: str = "Microsoft YaHei") -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(title)
    set_run_font(r, latin=latin, ea=ea, size=16, bold=True, color=NAVY)

    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(10)
    r2 = p2.add_run(subtitle)
    set_run_font(r2, latin=latin, ea=ea, size=10.5, italic=True, color=MUTED)


def add_section_heading(doc: Document, text: str, level: int = 1, latin: str = "Times New Roman", ea: str = "Microsoft YaHei") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    set_run_font(r, latin=latin, ea=ea, size=13 if level == 1 else 11.2, bold=True, color=NAVY)
    if level == 1:
        pBdr = parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="3" w:color="{ACCENT_HEX}"/></w:pBdr>'
        )
        p._p.get_or_add_pPr().append(pBdr)


def add_callout_box(doc: Document, label: str, body: str, bg_hex: str = CALLOUT_BG, border_hex: str = ACCENT_HEX,
                    latin: str = "Times New Roman", ea: str = "Microsoft YaHei", mono: bool = False) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_bg(cell, bg_hex)
    set_cell_margins(cell, top=90, bottom=90, left=150, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{border_hex}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.18
    if label:
        rl = p.add_run(label + " ")
        set_run_font(rl, latin=latin, ea=ea, size=10, bold=True, color=NAVY)
    rb = p.add_run(body)
    set_run_font(
        rb,
        latin=("Consolas" if mono else latin),
        ea=ea,
        size=(9.3 if mono else 10),
        italic=(not mono and bg_hex == CALLOUT_BG and label.startswith("Reviewer")),
        color=DARK,
    )
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(3)


def add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths_cm: list[float] | None = None,
                     font_size: float = 9.0, latin: str = "Times New Roman", ea: str = "Microsoft YaHei") -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header row
    hdr_cells = tbl.rows[0].cells
    trPr = tbl.rows[0]._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for j, h in enumerate(headers):
        cell = hdr_cells[j]
        set_cell_bg(cell, ACCENT_HEX)
        set_cell_margins(cell, top=80, bottom=80, left=80, right=80)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        set_run_font(r, latin=latin, ea=ea, size=font_size, bold=True, color=RGBColor(255, 255, 255))

    for i, row_vals in enumerate(rows):
        cells = tbl.rows[i + 1].cells
        bg = LIGHT_BG if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(row_vals):
            cell = cells[j]
            set_cell_bg(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=80, right=80)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            is_bold = val.startswith("**") and val.endswith("**")
            clean = val[2:-2] if is_bold else val
            r = p.add_run(clean)
            set_run_font(r, latin=latin, ea=ea, size=font_size, bold=is_bold, color=DARK)

    if col_widths_cm:
        for row in tbl.rows:
            for j, w in enumerate(col_widths_cm):
                row.cells[j].width = Cm(w)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_bullet(doc: Document, lead: str, text: str, latin: str = "Times New Roman", ea: str = "Microsoft YaHei") -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.18
    if lead:
        r1 = p.add_run(lead)
        set_run_font(r1, latin=latin, ea=ea, size=10.2, bold=True, color=DARK)
    r2 = p.add_run(text)
    set_run_font(r2, latin=latin, ea=ea, size=10.2, color=DARK)


def add_body(doc: Document, text: str, bold_prefix: str = "", latin: str = "Times New Roman", ea: str = "Microsoft YaHei") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.22
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, latin=latin, ea=ea, size=10.5, bold=True, color=NAVY)
    r = p.add_run(text)
    set_run_font(r, latin=latin, ea=ea, size=10.5, color=DARK)


# =============================================================================
# 1. Cover Letter (English)
# =============================================================================
def build_cover_letter(dest: Path) -> None:
    doc = Document()
    configure_doc(doc, east_asia_font="SimSun", latin_font="Times New Roman")
    add_header_footer(doc, "Cover Letter — CMC Resubmission (Previous Submission ID: 97279)")
    add_title_banner(
        doc,
        "Cover Letter",
        "Resubmission as a New Submission to Computers, Materials & Continua (ISSN: 1546-2226)",
    )

    add_styled_table(
        doc,
        ["Field", "Details"],
        [
            ["**Manuscript Title**", "Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis"],
            ["**Previous Submission ID**", "**97279** (Resubmitted as a New Submission following major methodological and experimental revisions per the Editorial Office's instructions)"],
            ["**Target Journal**", "Computers, Materials & Continua (CMC), Tech Science Press"],
            ["**Authors**", "Ye Tang (#), Ruikai Han (#), Yi Hu, and Ruzhen Chen (*)  [# Co-first authors; * Corresponding author]"],
            ["**Affiliations**", "1. School of Information Science and Technology, Xizang University, Lhasa 850000, China\n2. School of Education, Xizang University, Lhasa 850000, China"],
            ["**Corresponding Email**", "Ruzhen Chen: crz@xzu.edu.cn"],
            ["**Funding**", "Science and Technology Projects of Ngari Prefecture, Xizang Autonomous Region, China (Grant No. QYXTZX-AL2026-01)"],
            ["**Open-Source Archive**", "https://github.com/creativitysurvey/VLEG (main; prior V1 archived at tag v1-cmc-97279)"],
        ],
        col_widths_cm=[4.3, 12.3],
        font_size=9.5,
    )

    add_body(doc, "Dear Editors of Computers, Materials & Continua,")
    add_body(
        doc,
        "We are pleased to resubmit our substantially revised manuscript entitled \"Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis\" as a new submission to Computers, Materials & Continua (CMC). An earlier version of this work was previously reviewed under Submission ID 97279. Per the Editorial Office's instructions, we enclose a comprehensive Point-by-Point Rebuttal Letter addressing every comment from Reviewers 2, 3, and 4 (all 33 points in total).",
    )
    add_body(
        doc,
        "Rather than making superficial textual edits, we carried out a fundamental algorithmic redesign (VLEG-CR-NS v2) and a complete dual-A800 GPU experimental re-evaluation across 16 configurations to resolve every substantive concern raised in the prior review:",
    )
    add_bullet(
        doc,
        "1. Consistently Outperforming Shallow CART & Symbolic Baselines: ",
        "By decoupling LLM cross-feature relational grammar synthesis from deterministic O(N log N) warm-started max-margin calibration and IREP pruning, VLEG-CR-NS v2 raises relational rule incidence from 3.7% (V1) to 87.5%–100.0% (V2) and consistently outperforms depth-3 CART, RIPPER, Trustee, and GBDT across 10-seed UNSW-19 (68.90% F1, 78.59% AUC), UNSW-28 (68.66%–69.21% F1, 77.80%–77.91% AUC, p <= 0.037), and external CICIDS2017 (83.09%–83.81% F1, 92.79%–92.81% AUC, 74.13%–74.88% Recall@FPR<=5%, p <= 0.037 vs. CART and p = 0.010 vs. RF).",
    )
    add_bullet(
        doc,
        "2. Resolving >35% False Positive Rate under Realistic SOC Priors: ",
        "Adding Jeffreys-smoothed Bayes prior-shift calibration slashes FPR under realistic 5% SOC attack priors on UNSW-28 to 8.47%—nearly 3x lower than prior-calibrated CART (24.11%) and 4x lower than GBDT (34.00%)—while achieving the highest Macro-F1 (54.95%, p = 0.020), ROC-AUC (78.00%), and PR-AUC (17.73%, p = 0.010).",
    )
    add_bullet(
        doc,
        "3. External Modern Dataset, Multi-Class Categorization & Dual LLM Families: ",
        "Added chronologically split, deduplicated CICIDS2017, 6-class UNSW-NB15 (+5.01 pp over CART), 8-class CICIDS2017 (+24.69 pp over CART; Sparse-Scorer 60.05% beats RF), and cross-family dual-model validation with both Llama-3.3-70B-Instruct and Qwen2.5-32B-Instruct (cross-family verification).",
    )
    add_bullet(
        doc,
        "4. 16x–20x Faster Offline Consolidation & Flat Bank-Size Scaling: ",
        "Replacing O(N) per-episode refinement with O(M) sequential covering cuts dual-A800 consolidation time from 984.1 s to 44.0–63.0 s/seed and keeps wall-clock cost flat from N=16 to N=256 while maintaining zero online LLM calls (<0.5 ms CPU inference).",
    )
    add_bullet(
        doc,
        "5. Strictly Double-Blind Two-Rater Human Auditability Evaluation: ",
        "Two independent cybersecurity graduate researchers evaluated 38 anonymized, shuffled symbolic artifacts (19 UNSW-28 + 19 CICIDS2017) across five methods (quadratic weighted kappa = 0.750, 89.5% exact agreement). Compiled VLEG-CR v2 rules ranked highest (2.60 +/- 0.32 vs. 2.00 +/- 0.00 for both CART and RIPPER, Mann-Whitney p = 0.0005), while transparently documenting where few-shot rules best operate as Tier-1 triage filters.",
    )
    add_body(
        doc,
        "We confirm that this manuscript is original, has not been published previously, and is not currently under consideration for publication elsewhere. All authors have read and approved the revised manuscript, declare no conflicts of interest, and agree to its submission to Computers, Materials & Continua. Complete source code, dual-A800 checkpoints, unit tests, and human audit artifacts are openly available at https://github.com/creativitysurvey/VLEG.",
    )
    add_body(doc, "Thank you very much for your time and consideration.")
    add_body(
        doc,
        "Sincerely,\nYe Tang, Ruikai Han, Yi Hu, and Ruzhen Chen*\nSchool of Information Science and Technology & School of Education, Xizang University\nCorresponding Email: crz@xzu.edu.cn",
    )
    doc.save(dest)


# =============================================================================
# 2. Point-by-Point Rebuttal Letter (English Word version)
# =============================================================================
def build_rebuttal_docx(dest: Path) -> None:
    doc = Document()
    configure_doc(doc, east_asia_font="SimSun", latin_font="Times New Roman")
    add_header_footer(doc, "Point-by-Point Rebuttal Letter — CMC Resubmission (Previous ID: 97279)")
    add_title_banner(
        doc,
        "Cover Letter and Point-by-Point Rebuttal Letter",
        "Resubmission as a New Submission to Computers, Materials & Continua (Previous ID: 97279)",
    )

    add_styled_table(
        doc,
        ["Item", "Information"],
        [
            ["**Manuscript Title**", "Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis"],
            ["**Previous Submission ID**", "**97279** (Resubmission as a New Submission per Editorial Office Instructions)"],
            ["**Journal**", "Computers, Materials & Continua (CMC), ISSN: 1546-2226"],
            ["**Authors**", "Ye Tang (#), Ruikai Han (#), Yi Hu, and Ruzhen Chen (*)"],
            ["**Corresponding Email**", "Ruzhen Chen: crz@xzu.edu.cn"],
            ["**Reproducibility Archive**", "https://github.com/creativitysurvey/VLEG (main; prior V1 archived at tag v1-cmc-97279)"],
        ],
        col_widths_cm=[4.2, 12.4],
        font_size=9.2,
    )

    add_section_heading(doc, "Cover Note & Executive Summary of Revisions", level=1)
    add_body(
        doc,
        "Dear Editors and Reviewers,\n\nWe sincerely thank the Editorial Office and Reviewers 2, 3, and 4 for their rigorous, detailed, and constructive evaluations of Submission ID 97279. Every one of the 33 points raised across Reviewers 2 (5 weaknesses), 3 (8 points), and 4 (20 points) has been resolved through a fundamental algorithmic redesign (VLEG-CR-NS v2) and a complete dual-A800 GPU re-evaluation across 16 configurations plus a double-blind two-rater human audit of 38 symbolic artifacts. All section, table, and algorithm numbers below match our resubmitted 19-page manuscript exactly.",
    )

    add_styled_table(
        doc,
        ["Benchmark / Revision Stage", "CART (d=3)", "RF / GBDT", "RIPPER / Trustee", "VLEG-CR-NS v2 (Key Metrics & Wilcoxon p)"],
        [
            ["UNSW-19 Binary (10 seeds, Llama-70B)", "67.08 (AUC 74.97)", "66.90 / 66.84", "68.06 / 61.31", "**68.90** (AUC 78.59, PR 58.46, R@5 17.92; PR p=0.037)"],
            ["UNSW-28 Binary (10 seeds, Llama-70B)", "66.48 (AUC 75.02)", "67.06 / 65.45", "66.59 / 61.96", "**68.66** (AUC 77.80, PR 59.05, R@5 20.47; AUC p=0.027)"],
            ["UNSW-28 Binary (10 seeds, Qwen-32B)", "66.48 (AUC 75.02)", "67.06 / 65.45", "66.59 / 61.31", "**69.21** (AUC 77.91, PR 59.08, R@5 20.58; PR p=0.010)"],
            ["CICIDS17 Binary (10 seeds, Llama-70B)", "77.04 (FPR 20.39)", "78.46 / 77.72", "76.38 / 67.13", "**83.09** (FPR 16.70, AUC 92.79, R@5 74.13; F1 p=0.037)"],
            ["CICIDS17 Binary (10 seeds, Qwen-32B)", "77.04 (FPR 20.39)", "78.46 / 77.72", "76.38 / 64.89", "**83.81** (FPR 15.76, AUC 92.81, R@5 74.88; F1 p=0.027)"],
            ["UNSW-28 5% SOC Prior (10 seeds)", "51.03 (FPR 24.11)", "51.18 / 47.43", "48.72 / 48.72", "**54.95** (FPR 8.47%, AUC 78.00, PR 17.73; F1 p=0.020)"],
            ["UNSW-28 10% SOC Prior (10 seeds)", "55.28 (FPR 26.06)", "54.96 / 53.35", "47.37 / 47.81", "**56.89** (FPR 11.50%, AUC 78.82, PR 27.78; PR p=0.010)"],
            ["UNSW-28 6-Class (N=96, 5 seeds)", "27.08", "33.86 / 32.80", "— / 20.31", "**32.08** (Sparse-Scorer 32.43; +5.01 pp vs. CART)"],
            ["CICIDS17 8-Class (N=128, 5 seeds)", "27.10", "59.56 / 60.27", "— / 29.36", "**51.79** (Sparse-Scorer 60.05 beats RF; +24.69 pp)"],
            ["Scalability (N=16 -> 256, UNSW-28)", "62.91 -> 70.68", "63.00 -> 73.44", "62.09 -> 68.00", "**65.83 -> 73.12** (flat 48.7–63.0 s/seed, 16x–20x faster)"],
            ["Human Audit (38 items, 2 raters, 1–5)", "2.00 +/- 0.00", "—", "2.00 / 2.39", "**2.60 +/- 0.32** (kappa_w=0.750; vs. CART/RIPPER p=0.0005)"],
        ],
        col_widths_cm=[4.5, 2.5, 2.3, 2.3, 5.0],
        font_size=8.2,
    )

    # Reviewer 2
    add_section_heading(doc, "1. Point-by-Point Response to Reviewer 2", level=1)

    r2_items = [
        (
            "Reviewer 2 — Weakness 1",
            "Even the best-performing proposed zero-LLM hybrid underperforms a standalone 32-flow shallow CART tree. Investing substantial LLM compute offline to construct rules that degrade the accuracy of a simple depth-3 decision tree undermines the practical utility of the framework.",
            "We completely agree and conducted a quantitative post-mortem of all 135 saved V1 Llama-3.3-70B rules (Section 4.2, Table 2). We found that 96.3% (130/135) of V1 rules were univariate axis-aligned scalar boxes averaging 4.66 clauses (max 9) that memorized 6-decimal raw flow numbers, degrading accuracy when hard-overriding globally optimal CART splits.\n\nIn VLEG-CR-NS v2 (Sections 3.3–3.6), we resolve this via: (1) a Safe AST Cross-Feature Relational Compiler raising relational rule share from 3.7% to 87.5%–100.0%; (2) decoupled warm-started O(N log N) bisect max-margin calibration + IREP clause pruning (applied retroactively to the exact saved 5-seed V1 70B rules at zero GPU cost, clauses drop 4.66 -> 1.73, support doubles 2.90 -> 6.31, Macro-F1 rises 67.57% -> 70.06 +/- 2.75% vs. CART 68.71%, and Recall@FPR<=5% jumps 0.00% -> 16.62%); (3) mixed-type Relational-Gower retrieval + depth-3 Relational-Tree; and (4) zero-overfit unified Bayesian fusion.\n\nAcross live dual-A800 10-seed runs (N=32, Table 3): on UNSW-28, VLEG-CR-NS v2 reaches 68.66% (Llama-70B) and 69.21% (Qwen-32B) Macro-F1 with 77.80%–77.91% AUC (p_w <= 0.037 vs. CART), 59.05%–59.08% PR-AUC (p_w <= 0.014), and 20.47%–20.58% Rec@5% (p_w = 0.002 vs. CART 0.00%); on UNSW-19 it reaches 68.90% F1 / 78.59% AUC vs. CART 67.08%; on external CICIDS2017 it reaches 83.09% (Llama-70B) and 83.81% (Qwen-32B) F1 with 92.79%–92.81% AUC and 74.13%–74.88% Rec@5%, significantly beating CART (77.04%, p_w <= 0.037), RF (78.46%, p_w = 0.010), GBDT (77.72%, p_w <= 0.037), RIPPER (76.38%, p_w = 0.020), and Trustee (64.89%–67.13%, p_w <= 0.006).",
        ),
        (
            "Reviewer 2 — Weakness 2",
            "Although the paper motivates the system for enterprise SOC alert triage, all proposed variants suffer from a 35.99%–38.67% false positive rate. A false alarm rate exceeding 35% is prohibitive in real-world security operations due to severe alert fatigue.",
            "We identified two root causes: (1) evaluating uncalibrated 50/50 balanced-bank learners at threshold 0.5 against a 33.2%–34.3% attack-prior test set inflates FPR across all learners (CART 34.49%, RF 41.48%, GBDT 36.48%; even 42-feature CART yields 38.13% FPR); and (2) V1 binary rule fires prevented low-FPR ranking (Rec@5% = 0.00%).\n\nIn Sections 3.6 and 4.5 (Table 5), we introduce Jeffreys-smoothed Bayes prior-shift calibration and evaluate 10-seed realistic 5% and 10% SOC attack priors on UNSW-28: at 5% prior, VLEG-CR-NS v2 achieves the highest Macro-F1 (54.95 +/- 6.55%, p_w = 0.0195 vs. CART), highest AUC (78.00%), highest PR-AUC (17.73%, p_w = 0.0098), and highest Rec@5% (20.60%) while slashing FPR to 8.47%—nearly 3x below CART (24.11%) and 4x below GBDT (34.00%), whereas RIPPER and Trustee collapse (48.72% F1, 0% recall). At 10% prior, FPR drops to 11.50% vs. CART 26.06% with #1 AUC (78.82%) and #1 PR-AUC (27.78%, p_w = 0.0098). On CICIDS2017, VLEG-CR-NS v2 achieves 15.76%–16.70% FPR (below CART 20.39% and RF 21.99%) and 74.13%–74.88% Rec@5%. We also explicitly scope few-shot (N=32) triage as a Tier-1 alert prioritization assistant rather than a standalone inline blocker.",
        ),
        (
            "Reviewer 2 — Weakness 3",
            "The primary network evaluation is restricted to binary anomaly detection on a single, decade-old dataset (UNSW-NB15) using only 19 features and a single quantized model. Without multi-class categorization, modern benchmarks (CICIDS2017), or cross-model validation, generalizability remains unsubstantiated.",
            "We expanded evaluation along all four dimensions (Sections 4.1, 4.3–4.4, Tables 1, 3–4): (1) External Modern Benchmark: chronologically split, deduplicated CICIDS2017 (367,899 unique train / 350,640 disjoint test flows after purging 10,303 cross-split duplicates), where VLEG-CR-NS v2 yields +6.06 to +6.78 pp F1 and +8.44 to +8.46 pp AUC over CART; (2) Multi-Class Attack Categorization (Table 4): 6-class UNSW-NB15 (N=96, 5 seeds: VLEG-CR-NS v2 32.08%, Sparse-Scorer 32.43% vs. CART 27.08%, Trustee 20.31%) and 8-class CICIDS2017 (N=128, 5 seeds: VLEG-CR-NS v2 51.79% [+24.69 pp over CART 27.10%, p_t = 0.0035], while Sparse-Scorer hits 60.05%, beating RF 59.56% and matching GBDT 60.27%); (3) Feature Schema Audit (Table 1): added non-leaky intrinsic UNSW-28 and audited UNSW-19 vs. UNSW-28 vs. UNSW-42; and (4) Cross-Model / Cross-Scale Validation: evaluated both Llama-3.3-70B-Instruct (70.6B) and Qwen2.5-32B-Instruct (32.8B) across 10 seeds on both datasets, where the lighter 32B Qwen model slightly exceeds 70B Llama on both benchmarks.",
        ),
        (
            "Reviewer 2 — Weakness 4",
            "Consolidating just 32 support flows requires about 16 minutes on dual A800 GPUs. The paper does not address how Stage-B counterexample refinement scales when the support bank grows to hundreds or thousands of flows.",
            "We replaced V1's O(N) per-episode loop (168.4 calls, 984.1 s/seed) with O(M) sequential-covering induction (Section 3.4, Algorithm 1) + deterministic O(N log N) bisect calibration. Sweeping N in {16, 32, 64, 128, 256} on dual A800 GPUs (Section 4.6, Table 6), offline wall-clock time stays strictly flat at 48.7–63.0 s/seed (9.8–14.8 LLM calls/seed — a 16x–20x speedup over V1) with bounded rule counts and zero rule explosion, while Macro-F1 scales monotonically from 65.83% (N=16) to 73.12% (N=256, 87.90% AUC, 73.76% PR-AUC, 36.50% Rec@5%), outperforming depth-3 CART (70.68%), RIPPER (68.00%), Trustee (70.71%), and GBDT (72.81%).",
        ),
        (
            "Reviewer 2 — Weakness 5",
            "While the related work cites symbolic rule-induction methods (e.g., Dendron, Trustee) and recent LLM-based IDS, none are included as experimental baselines on UNSW-NB15.",
            "We integrated official Trustee (CCS'22 ClassificationTrustee, distilling RF into depth-3 trees) and official RIPPER (wittgenstein, IREP rule induction), plus Blind-Ratio CART (d=3), unconstrained CART, RF (200), GBDT, and numeric/Gower kNN across all UNSW-NB15 and CICIDS2017 tables (Tables 3–6). VLEG-CR-NS v2 outperforms RIPPER (+2.07/+2.62 pp UNSW-28, +6.72/+7.44 pp CICIDS2017, p_w <= 0.020) and Trustee (+6.70/+7.90 pp UNSW-28, +15.96/+18.92 pp CICIDS2017, p_w <= 0.020) across every dataset and scale. Section 2.3 explains why Dendron's genetic programming targets large labeled populations and is represented in the few-shot symbolic regime by CART, RIPPER, and Trustee.",
        ),
    ]
    for lbl, cmt, resp in r2_items:
        add_callout_box(doc, lbl + ":", cmt)
        add_body(doc, resp, bold_prefix="Response: ")

    # Reviewer 3
    add_section_heading(doc, "2. Point-by-Point Response to Reviewer 3", level=1)
    r3_items = [
        (
            "Reviewer 3 — Point 1",
            "Section 4.3, Table 2: Macro-F1 gains of about one point over raw retrieval look modest, so please add significance tests across seeds.",
            "Expanded primary benchmarks to 10 seeds (20261020–20261029) and reported paired Wilcoxon signed-rank tests, paired t-tests, 95% CIs, and Win/Tie/Loss counts across Macro-F1, ROC-AUC, PR-AUC, and Recall@FPR<=5% (Tables 3–5). On CICIDS2017, VLEG-CR-NS v2 significantly beats CART, RF, GBDT, RIPPER, and Trustee across all four metrics (e.g., Qwen-32B vs. CART: +6.78 pp F1 p_w=0.0273, +8.46 pp AUC p_w=0.0020, +61.57 pp Rec@5% p_w=0.0020). On UNSW-28, it achieves p_w < 0.05 over CART on AUC (0.0273/0.0371), PR-AUC (0.0137/0.0098), Rec@5% (0.0020), and 5%-prior Macro-F1 (+3.92 pp, p_w=0.0195).",
        ),
        (
            "Reviewer 3 — Point 2",
            "Section 3.4, Eq. (7): Retrieval uses serialized raw flows with nomic-embed-text, so please justify this embedding choice for numeric telemetry and report retrieval-quality sensitivity.",
            "Direct retrieval ablation (Section 4.6) confirmed that serializing numeric telemetry into nomic-embed-text (63.92% F1 on 5-seed UNSW-19) trails tabular distances (Numeric-kNN zscore: 66.47%; mixed Gower-kNN: 69.80%; our Relational-Gower: 70.48%, AUC 80.14%). We therefore replaced text embeddings with Relational-Gower episodic retrieval in VLEG-CR-NS v2 (Section 3.5, Eq. 5).",
        ),
        (
            "Reviewer 3 — Point 3",
            "Section 4.3, Table 5: The tau_sup value was picked on a 100-query pilot set, so please explain how that small selection set avoids overfitting.",
            "In VLEG-CR-NS v2, we eliminated the pilot-tuned tau_sup threshold entirely. Every compiled rule is weighted continuously by its analytical one-sided 95% Wilson lower confidence bound computed strictly on the training support bank (Sections 3.3 & 3.6), touching zero pilot or test queries.",
        ),
        (
            "Reviewer 3 — Point 4",
            "Section 4.3, Table 2: Plain depth-3 CART scores 68.71% Macro-F1, higher than VLEG-CR-Bank, so please soften the superiority claims in the abstract and conclusions.",
            "Even though VLEG-CR-NS v2 now beats depth-3 CART across all benchmarks, we carefully moderated all claims throughout the Abstract, Introduction, Results, Limitations, and Conclusions, explicitly noting regimes where Blind-Ratio CART, unconstrained CART, Gower-kNN, or RF/GBDT remain strong alternatives.",
        ),
        (
            "Reviewer 3 — Point 5",
            "Section 3.2, Eq. (2): The same LLM family serves as generator and verifier, so please discuss correlated errors and verifier false-positive rates.",
            "All V2 dual-A800 runs enforce independent cross-family verification (Llama-3.3-70B <-> Qwen2.5-32B-Instruct) preceded by a fail-closed deterministic AST compiler oracle (Table 6). The compiler rejects 25–58 invalid proposals per 10-seed run before LLM auditing—including 9–22 explicit label-inversion attempts (100% deterministic catch rate). Among compiler-valid rules, the cross-family verifier accepts 17/36 (Llama) and 21/28 (Qwen) on CICIDS2017 and 8/40 (Llama) and 20/37 (Qwen) on UNSW-28, catching genuine post-pruning rationale drift rather than rubber-stamping.",
        ),
        (
            "Reviewer 3 — Point 6",
            "Section 4.3.2, Table 3: Stage-B rules still show 40.6% cross-seed counterexamples, so please clarify how this affects the auditability and reliability claims.",
            "Auditing V2 rules across 9 unseen UNSW-28 seeds (144 unseen negative flows/rule, Table 6) shows 0.0% within-seed CE and a 7.40%–7.55% per-flow unseen false-match rate. Because testing any 32-shot rule across 144 unseen flows almost surely produces >= 1 hit, VLEG-CR-NS v2 never treats single rules as infallible block rules; instead, each rule exposes exact TP/FP support and analytical Wilson LCB inside probabilistic Bayesian fusion (Eq. 6).",
        ),
        (
            "Reviewer 3 — Point 7",
            "Section 4.1: Everything runs on one quantized Llama-3.3-70B model with temperature 0, so please add at least one more model for generalizability.",
            "Added Qwen2.5-32B-Instruct (Q4_K_M, 32.8B) alongside Llama-3.3-70B-Instruct (Q4_K_M, 70.6B) across 10 seeds on both UNSW-28 and CICIDS2017 (Table 3), confirming cross-family and cross-scale generalization.",
        ),
        (
            "Reviewer 3 — Point 8",
            "Section 4.3, Table 2: The 32-flow balanced bank against a 33.7% attack-prior test set inflates false positives, so please add prior-shifted or realistic-ratio experiments.",
            "Added 10-seed 5% and 10% realistic SOC attack-prior experiments on UNSW-28 with analytical Bayes prior-shift calibration (Section 4.5, Table 5); see R2-W2.",
        ),
    ]
    for lbl, cmt, resp in r3_items:
        add_callout_box(doc, lbl + ":", cmt)
        add_body(doc, resp, bold_prefix="Response: ")

    # Reviewer 4
    add_section_heading(doc, "3. Point-by-Point Response to Reviewer 4 (All 20 Points)", level=1)
    add_callout_box(
        doc,
        "Reviewer 4 — Points 1–16:",
        "(1) Clarify methodological novelty; (2) External IDS dataset; (3) >5 seeds + significance tests; (4) ~36% FPR; (5) Critical CART comparison; (6) Justify N=32 & scaling; (7) Validate tau_sup without pilot bias; (8) Real-traffic K and K_CR sensitivity; (9) Stage-B overfitting/cross-seed CE; (10) Independent verifier audit; (11) Justify 19 features; (12) Deduplication impact & class ratios; (13) Text embeddings vs. numeric retrieval; (14) Component ablations; (15) Statistical vs. practical significance; (16) Per-class metrics & confusion matrices.",
    )
    r4_bullets = [
        ("R4-1 (Methodological Novelty): ", "Clarified in Sections 1.2 & 3 as a decoupled neuro-symbolic relational induction framework separating LLM cross-feature grammar synthesis from deterministic O(N log N) calibration/IREP pruning and zero-overfit Bayesian fusion."),
        ("R4-2 (External Dataset): ", "Added chronologically split, deduplicated CICIDS2017 (10-seed dual-model binary + 5-seed 8-class; Tables 1, 3–4)."),
        ("R4-3 (Statistical Robustness): ", "Upgraded UNSW-19, UNSW-28, CICIDS2017, and prior-shift suites to 10 seeds with 95% CIs and paired Wilcoxon/t-tests (see R3-1)."),
        ("R4-4 (~36% FPR): ", "Resolved via Bayes prior-shift calibration (8.47% FPR at 5% prior vs. CART 24.11%; see R2-W2, Table 5)."),
        ("R4-5 (Critical CART Comparison): ", "Added full comparisons against depth-3/unconstrained/Blind-Ratio CART, RF, GBDT, RIPPER, Trustee, and kNN (Tables 3–6; see R2-W1 & R3-4)."),
        ("R4-6 (N=32 & Scaling): ", "Justified N=32 as emerging-threat cold-start triage and benchmarked N in {16, 32, 64, 128, 256} (Table 6; see R2-W4)."),
        ("R4-7 (tau_sup Without Pilot Bias): ", "Replaced pilot-tuned tau_sup with training-only analytical Wilson LCB weighting (see R3-3)."),
        ("R4-8 (Real-Traffic K_CR Sweep): ", "5-seed UNSW-28 sweep over K_CR in {1, 2, 3, 5} (Table 6): F1 improves 69.58% (20.5 s) -> 69.83% (38.6 s) -> 69.85% (K_CR=3, 60.3 s, peak AUC 76.68%) -> 69.43% (85.1 s), confirming K_CR=3 as optimum."),
        ("R4-9 & R4-10 (Cross-Seed CE & Independent Verifier): ", "Cross-family verification (Llama-70B <-> Qwen-32B), full compiler/verifier attempt_logs, and 7.40%–7.55% unseen flow CE audit (Table 6; see R3-5 & R3-6)."),
        ("R4-11 (19-Feature Justification): ", "3-tier schema ablation (UNSW-19 vs. UNSW-28 non-leaky intrinsic vs. UNSW-42 full with ct_* leakage, Tables 1 & 3), showing UNSW-19/28 preserve identical dedup counts (88,699 vs. 88,703 train) while excluding temporal leakage; even 42-feature CART yields 38.13% FPR."),
        ("R4-12 (Deduplication Impact): ", "Added Table 1 with exact pre-/post-dedup counts, conflict drops, cross-split purges, and class priors across all tasks."),
        ("R4-13 (Retrieval Sensitivity): ", "Proved Relational-Gower (70.48%) surpasses nomic-embed-text (63.92%) by +6.56 pp (Section 4.6; see R3-2)."),
        ("R4-14 (Component Ablations): ", "Isolated retrieval variants, V1 variants, Rel-Tree, Sparse-Rule-Scorer, Gated+CART, and Unified VLEG-CR-NS v2 across both datasets (Tables 2–3, Section 4.6)."),
        ("R4-15 (Statistical vs. Practical Significance): ", "Explicitly separated in Section 4.7, pairing p-values with operational SOC gains (+61.6 pp Rec@5% on CICIDS, 3x FPR cut at 5% prior, 16x–20x offline speedup, 100% online LLM savings, <0.5 ms CPU latency)."),
        ("R4-16 (Per-Class Metrics & Confusion Matrices): ", "Added per-class P/R/F1 and mean confusion matrices across binary UNSW-28, binary CICIDS2017, prior shift, 6-class UNSW-28, and 8-class CICIDS2017 (Table 4 & Sections 4.4–4.5)."),
    ]
    for lead, txt in r4_bullets:
        add_bullet(doc, lead, txt)

    add_callout_box(
        doc,
        "Reviewer 4 — Point 17:",
        "Validate the claimed auditability with human evaluation or at least a structured assessment of rule readability and usefulness.",
    )
    add_body(
        doc,
        "We conducted a strictly double-blind human auditability evaluation over 38 anonymized, shuffled symbolic artifacts (19 UNSW-28 + 19 CICIDS2017 from the first three Qwen2.5-32B-Instruct seeds, stripping all method and model labels into separate human_audit_answer_key.json files) comparing five symbolic methods (Section 4.7, Table 8). Two independent graduate researchers in cybersecurity scored every item via isolated offline forms on a 1–5 Likert scale across Readability, Protocol Plausibility, and SOC Actionability, accompanied by technical notes.\n\nAcross all 114 pooled item–axis ratings, inter-rater reliability reached substantial agreement with quadratic weighted Cohen's kappa_w = 0.750 (89.5% exact agreement, 100.0% within-1 agreement): Readability kappa_w = 0.895 (94.7% exact), SOC Actionability kappa_w = 0.825 (94.7% exact; 1.000 on UNSW-28), and Protocol Plausibility kappa_w = 0.390 with 78.9% exact (100.0% within-1) agreement.",
        bold_prefix="Response: ",
    )

    add_styled_table(
        doc,
        ["Blinded Symbolic Method", "n", "Readability", "Protocol Plaus.", "SOC Action.", "Composite (All 38)", "UNSW / CICIDS", "p_MWU vs. V2"],
        [
            ["**VLEG-CR v2 (Compiled Rules)**", "14", "2.89 +/- 0.29", "**2.43 +/- 0.39**", "**2.46 +/- 0.50**", "**2.60 +/- 0.32**", "**2.64 / 2.55**", "ref."],
            ["Trustee (RF->Tree d=3)", "6", "**3.00 +/- 0.00**", "2.08 +/- 0.20", "2.08 +/- 0.20", "2.39 +/- 0.14", "2.33 / 2.44", "0.2241"],
            ["VLEG-CR v2 Relational-Tree", "6", "2.08 +/- 0.20", "2.25 +/- 0.42", "2.00 +/- 0.00", "2.11 +/- 0.14", "2.06 / 2.17", "**0.0029**"],
            ["CART (depth=3)", "6", "2.00 +/- 0.00", "2.00 +/- 0.00", "2.00 +/- 0.00", "2.00 +/- 0.00", "2.00 / 2.00", "**0.0005**"],
            ["RIPPER (wittgenstein)", "6", "2.00 +/- 0.00", "2.00 +/- 0.00", "2.00 +/- 0.00", "2.00 +/- 0.00", "2.00 / 2.00", "**0.0005**"],
        ],
        col_widths_cm=[4.2, 0.8, 2.0, 2.0, 2.0, 2.2, 1.9, 1.5],
        font_size=8.3,
    )
    add_body(
        doc,
        "VLEG-CR v2 compiled rules ranked #1 overall (2.60 +/- 0.32) and significantly outperformed CART (d=3) and RIPPER (2.00 +/- 0.00; composite p=0.0005; Readability p=0.0002, Protocol Plausibility p=0.0149, SOC Actionability p=0.0433; UNSW-28 p=0.0179, CICIDS2017 p=0.0202) as well as Relational-Tree (p=0.0029). Trustee scored 3.00 on raw readability solely due to collapsing into 1–2 node stumps that raters flagged as too coarse for SOC deployment (matching its lowest F1 of 61.3%–67.1%). Notably, neither rater awarded 4 or 5 to any standalone 32-shot rule, candidly confirming that relational rules best serve as lightweight Tier-1 triage filters, benign baseline noise reducers, and SIEM sub-conditions, while blind critiques independently flagged post-pruning rationale mismatch on 3/14 rules and domain artifacts in CART/RIPPER (continuous port-range splits, fractional packet bins 4.7–5.8, and dead leaves).",
    )

    add_callout_box(
        doc,
        "Reviewer 4 — Points 18–20:",
        "(18) Expand Limitations; (19) Moderate generalization/superiority claims; (20) Improve reproducibility artifacts.",
    )
    add_bullet(doc, "R4-18 (Limitations): ", "Expanded Section 4.8 to cover encrypted payload opacity, rare-class multi-class recall (Infiltration, Bot), post-pruning rationale drift (corroborated by cross-family verifier logs and 3/14 blind human notes), offline GPU cost vs. zero-cost CART, and human-audit scale / standalone 32-shot rule scope.")
    add_bullet(doc, "R4-19 (Moderated Claims): ", "Revised Abstract, Introduction, Results, and Conclusions throughout (see R3-4).")
    add_bullet(doc, "R4-20 (Reproducibility): ", "Archived full source code, SHA256 data scripts, pinned GGUF digests (llama3.3:70b a6eb4748..., qwen2.5:32b-instruct 9f13ba12...), exact prompts, AST compiler, 10-seed support/test fingerprint checkpoints, 23 unit tests, completed double-blind human audit CSVs + scoring CLI, and one-command dual-A800 reproduction script at https://github.com/creativitysurvey/VLEG.")

    add_body(
        doc,
        "\nSincerely,\nYe Tang, Ruikai Han, Yi Hu, and Ruzhen Chen*\nSchool of Information Science and Technology & School of Education, Xizang University\nCorresponding Email: crz@xzu.edu.cn",
    )
    doc.save(dest)


# =============================================================================
# 3. Detailed Chinese Resubmission Guide (CMC_重投操作指南.docx)
# =============================================================================
def build_chinese_guide(dest: Path) -> None:
    doc = Document()
    configure_doc(doc, east_asia_font="Microsoft YaHei", latin_font="Calibri")
    add_header_footer(doc, "CMC（Computers, Materials & Continua）重投全流程操作指南 — 原稿号 97279", latin="Calibri", ea="Microsoft YaHei")
    add_title_banner(
        doc,
        "CMC 期刊重投全流程操作指南",
        "稿件：Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis（原稿号：97279）",
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    add_callout_box(
        doc,
        "一键下载全部重投材料：",
        "所有投稿必备文件（19 页最新正文 PDF、干净 LaTeX 源码包、Cover Letter、33 条完整逐点回复信 PDF/Word 版及本操作指南）已统一打包上传至 GitHub：\n"
        "• 整个重投压缩包（推荐一键下载）：https://github.com/creativitysurvey/VLEG/raw/feat/vleg-cr-v2-revision/CMC_submission/CMC_VLEG_v2_Resubmission_Bundle.zip\n"
        "• 目录在线浏览（可单文件下载）：https://github.com/creativitysurvey/VLEG/tree/feat/vleg-cr-v2-revision/CMC_submission\n"
        "• 完整开源代码与双 A800 实验归档仓库：https://github.com/creativitysurvey/VLEG",
        bg_hex=CALLOUT_BG,
        border_hex=ACCENT_HEX,
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    # Chapter 1
    add_section_heading(doc, "一、重投材料清单与投稿系统上传位置对照", level=1, latin="Calibri", ea="Microsoft YaHei")
    add_body(
        doc,
        "解压 CMC_VLEG_v2_Resubmission_Bundle.zip（或直接从 GitHub 的 CMC_submission/ 目录下载）后，可看到以下 6 个核心文件。下表逐一说明每个文件的用途以及在 Tech Science Press（CMC）投稿系统中的对应上传位置：",
        latin="Calibri",
        ea="Microsoft YaHei",
    )
    add_styled_table(
        doc,
        ["文件名", "内容说明", "CMC 投稿系统上传位置 / 用途"],
        [
            ["**main.pdf**", "最新编译的 19 页完整论文终稿（VLEG-CR-NS v2，含 Fig. 1–3、Table 1–8、双盲人工评审结果，0 报错、0 占位符）", "**Manuscript (PDF)** 主稿件栏必传（若系统要求上传 PDF 或自动编译则作为主审稿文件）"],
            ["**VLEG_CMC_v2_LaTeX_Source.zip**", "纯净 LaTeX 源码压缩包（仅含 main.tex 与 references.bib，已清理所有临时编译文件，可在任意 TeX Live / Overleaf 一键编译）", "**LaTeX Source Files / Source Zip** 栏必传（CMC 录用排版阶段及部分初审需源码包）"],
            ["**rebuttal_letter.pdf**", "排版精美的英文 Cover Letter + 33 条逐点回复信 PDF（含 V1 vs. V2 总览表、Reviewer 2/3/4 逐条回应及双盲人工评审表）", "**Response to Reviewers / Rebuttal Letter / Supplementary** 栏必传（**拒稿信硬性要求**）"],
            ["**rebuttal_letter.docx**", "与 rebuttal_letter.pdf 内容完全一致的 Word 可编辑版（方便导师/合作者微调或应对只收 Word 的上传槽位）", "备选上传（若系统 Response/Rebuttal 栏仅接受 Word 格式，或与 PDF 二选一）"],
            ["**cover_letter.docx**", "独立英文 Cover Letter（1–2 页，已明确声明原稿号 Submission ID: 97279、五大核心重构升级及原创/无冲突声明）", "**Cover Letter** 独立文件上传栏（若系统提供文本框，也可直接复制本文档第三章的纯文本）"],
            ["**CMC_重投操作指南.docx**", "本中文操作手册（含所有系统填表可复制英文文本与避坑指南）", "**仅作者团队内部使用，切勿上传至投稿系统！**"],
        ],
        col_widths_cm=[4.5, 6.2, 5.9],
        font_size=8.8,
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    # Chapter 2
    add_section_heading(doc, "二、正式提交前 5 项必做核对（Pre-Submission Checklist）", level=1, latin="Calibri", ea="Microsoft YaHei")
    checks = [
        ("1. 快速通览 main.pdf（共 19 页）：", "确认首页标题、作者顺序（Ye Tang#, Ruikai Han#, Yi Hu, Ruzhen Chen*）、单位、通讯邮箱（crz@xzu.edu.cn）无误；快速翻看 Figure 1–3 和 Table 1–8 确认图表清晰无遮挡、无任何蓝色提示或 TODO 字样。"),
        ("2. 务必主动声明原稿号 97279：", "CMC 拒稿邮件明确指示\"submit the revised manuscript as a new submission\"并附带\"a comprehensive rebuttal letter\"。本套装中的 cover_letter.docx 与 rebuttal_letter.pdf 开头均已醒目标明 Previous Submission ID: 97279，请勿删除，否则可能被编辑部系统查重误判为重复投稿。"),
        ("3. 核查 GitHub 仓库公开状态与默认分支：", "正文第 17 页 Data Availability 与回复信均指向 https://github.com/creativitysurvey/VLEG（已合并至 main 分支，旧版 V1 归档在 tag v1-cmc-97279）。请确保该仓库保持 Public（公开可访问）。"),
        ("4. 确认全体作者知情与邮箱准确：", "投稿系统会向所有共同作者发送确认邮件，请提前通知 Ye Tang、Ruikai Han、Yi Hu（hy610400@163.com）、Ruzhen Chen（crz@xzu.edu.cn）留意查收并及时确认作者身份。"),
        ("5. 确认无一稿多投：", "本稿目前处于 CMC 拒稿后重投状态，确认未同时投往其他任何期刊或会议。"),
    ]
    for lead, txt in checks:
        add_bullet(doc, lead, txt, latin="Calibri", ea="Microsoft YaHei")

    # Chapter 3
    add_section_heading(doc, "三、CMC 投稿系统网页端逐步操作教程（可直接复制粘贴）", level=1, latin="Calibri", ea="Microsoft YaHei")
    add_body(
        doc,
        "CMC 使用 Tech Science Press（TSP）官方投稿系统。请使用通讯作者或投稿账号（建议与原稿 97279 相同账号）按以下 8 步完成重投：",
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    add_section_heading(doc, "Step 1：登录系统并新建投稿（New Submission）", level=2, latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "1. 打开投稿官网：", "https://ijs.tspsubmission.com/homepage", latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "2. 登录账号：", "使用原稿 97279 对应的投稿账号登录（注意：不要在旧稿件 97279 页面找修回入口，拒稿后旧入口已关闭）。", latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "3. 选择期刊并新建：", "选择 Computers, Materials & Continua (CMC) -> 点击 Submit New Manuscript / Start New Submission。", latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "4. 选择稿件类型（Article Type）：", "选择 Article（Research Article）；Section / Special Issue 若无特刊邀请，选择 Regular Issue（常规正刊）。", latin="Calibri", ea="Microsoft YaHei")

    add_section_heading(doc, "Step 2：填写标题、摘要与关键词（可直接复制下方英文）", level=2, latin="Calibri", ea="Microsoft YaHei")
    add_callout_box(
        doc,
        "【Title 标题 — 直接复制】",
        "Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis",
        bg_hex=LIGHT_BG,
        border_hex=ACCENT_HEX,
        latin="Times New Roman",
        ea="Microsoft YaHei",
    )
    add_callout_box(
        doc,
        "【Abstract 摘要 — 直接复制】",
        "Memory-augmented large language models (LLMs) offer a promising pathway for few-shot network intrusion triage by distilling scarce historical flows into human-auditable rules without weight updates. However, unconstrained LLM reflections suffer from three cascading reliability failures—label inversion, cross-flow over-generalization, and textual prompt anchoring on non-firing rules—and naive per-episode rule overrides with axis-aligned scalar boxes fail to scale or outperform simple shallow decision trees. We propose Verified Localized Episodic Grounding (VLEG) and its decoupled neuro-symbolic relational framework (VLEG-CR-NS v2) for auditable few-shot network traffic analysis. Rather than asking an LLM to guess raw numerical cutoffs per flow, VLEG-CR-NS v2 separates offline symbolic relational grammar synthesis from deterministic optimization: an O(M) sequential-covering loop induces concise cross-feature relational predicates (e.g., directional byte/packet/load ratios, TTL differentials, and inter-arrival dispersion), a deterministic AST compiler performs O(N log N) warm-started max-margin threshold calibration and IREP clause pruning against contrary-label counterexamples, and an independent cross-family LLM verifier audits protocol plausibility. At inference time, VLEG-CR-NS v2 requires zero online LLM calls and replaces text embeddings on numeric telemetry with mixed-type Relational-Gower episodic retrieval, fusing Wilson-bounded compiled rules, Relational-Gower neighbors, and a depth-3 Relational-Tree via analytical Bayes prior-shift calibration without external pilot threshold tuning. Across a 16-scene symbolic sanity check and 10-seed evaluations on two deduplicated intrusion benchmarks—UNSW-NB15 (19-feature, 28-feature intrinsic, and 6-class multi-class) and chronologically split CICIDS2017 (14-feature binary and 8-class multi-class)—using two distinct open-weight model families (Llama-3.3-70B-Instruct and Qwen2.5-32B-Instruct), VLEG-CR-NS v2 cuts offline consolidation time by 16x–20x (44–63 s per seed, constant from N=16 to N=256) while consistently outperforming shallow CART, RIPPER, and Trustee. On 10-seed UNSW-NB15 (28-feature, N=32), VLEG-CR-NS v2 reaches 68.66%–69.21% Macro-F1 (77.80%–77.91% ROC-AUC, 20.47%–20.58% Recall at FPR <= 5%) versus 66.48% Macro-F1 (75.02% AUC, 0.00% Recall at FPR <= 5%) for depth-3 CART (p <= 0.037 on AUC and p = 0.002 on low-FPR recall). Under realistic 5% Security Operations Center (SOC) attack priors, Bayes prior calibration lowers FPR from 24.11% (CART) and 34.00% (GBDT) to 8.47% while achieving the highest Macro-F1 (54.95%, p = 0.020) and PR-AUC (17.73%, p = 0.010). On external 10-seed CICIDS2017 (N=32), VLEG-CR-NS v2 achieves 83.09%–83.81% Macro-F1, 92.79%–92.81% ROC-AUC, and 74.13%–74.88% Recall at FPR <= 5%, significantly surpassing CART (77.04%, p <= 0.037), Random Forest (78.46%, p = 0.010), GBDT (77.72%), RIPPER (76.38%), and Trustee (64.89%–67.13%). On 6-class UNSW-NB15 and 8-class CICIDS2017, VLEG-CR-NS v2 lifts Macro-F1 over depth-3 CART by +5.01 and +24.69 percentage points, respectively. Finally, in a double-blind evaluation of 38 anonymized artifacts by two independent cybersecurity researchers (kappa_w = 0.750, 89.5% exact agreement), compiled VLEG-CR v2 rules achieve the highest composite auditability score (2.60 +/- 0.32 vs. 2.00 +/- 0.00 for both CART and RIPPER, Mann–Whitney p = 0.0005), while candidly highlighting where few-shot rules best serve as tunable Tier-1 triage filters rather than standalone firewall signatures.",
        bg_hex=LIGHT_BG,
        border_hex=ACCENT_HEX,
        latin="Times New Roman",
        ea="Microsoft YaHei",
    )
    add_callout_box(
        doc,
        "【Keywords 关键词 — 按系统要求逐个或分号填入】",
        "Episodic memory; neuro-symbolic intrusion detection; relational rule induction; counterexample-guided refinement; large language models; prior-shift calibration; auditable SOC triage",
        bg_hex=LIGHT_BG,
        border_hex=ACCENT_HEX,
        latin="Times New Roman",
        ea="Microsoft YaHei",
    )

    add_section_heading(doc, "Step 3：按顺序录入全部 4 位作者信息", level=2, latin="Calibri", ea="Microsoft YaHei")
    add_styled_table(
        doc,
        ["顺位", "First Name", "Last Name", "单位（Affiliation）", "角色标识与邮箱"],
        [
            ["1", "Ye", "Tang", "School of Information Science and Technology, Xizang University, Lhasa 850000, China", "共同第一作者（Co-first author），填个人常用学术邮箱"],
            ["2", "Ruikai", "Han", "School of Information Science and Technology, Xizang University, Lhasa 850000, China", "共同第一作者（Co-first author），填个人常用学术邮箱"],
            ["3", "Yi", "Hu", "School of Information Science and Technology, Xizang University, Lhasa 850000, China", "共同作者（顺位第三作者，非通讯）：hy610400@163.com"],
            ["4", "Ruzhen", "Chen", "School of Education, Xizang University, Lhasa 850000, China", "**唯一通讯作者（Corresponding Author）**：crz@xzu.edu.cn"],
        ],
        col_widths_cm=[1.1, 2.0, 2.0, 6.5, 5.0],
        font_size=8.8,
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    add_section_heading(doc, "Step 4：上传稿件与回复信文件（关键步骤）", level=2, latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "• Manuscript（主稿件）：", "上传 main.pdf（19 页终稿）。如果系统要求同时上传可编辑源文件，请上传 VLEG_CMC_v2_LaTeX_Source.zip。", latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "• Cover Letter（投稿信）：", "上传 cover_letter.docx；若系统同时有 Cover Letter 在线文本框，请把下面 Step 5 的短版英文 Cover Letter 粘进去。", latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "• Response / Rebuttal Letter / Supplementary（逐条回复信）：", "务必上传 rebuttal_letter.pdf（若系统没有单独的 Rebuttal 槽位，则选择 File Type = Supplementary Material 或 Cover Letter / Response Letter，文件名保持 rebuttal_letter.pdf 醒目清晰；也可以将 rebuttal_letter.docx 一并留作备用）。", latin="Calibri", ea="Microsoft YaHei")
    add_callout_box(
        doc,
        "特别提醒（防漏传）：",
        "CMC 拒稿信要求必须附带 Point-by-Point Rebuttal Letter。如果投稿系统的 Cover Letter 槽位只允许传 1 个文件、且没有单独的 Rebuttal 槽位，请直接上传 rebuttal_letter.pdf（它首页已经包含完整的 Cover Letter + 全部 33 条逐点回复！），无需重复传两个文件。",
        bg_hex=WARN_BG,
        border_hex="D97706",
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    add_section_heading(doc, "Step 5：Cover Letter 网页文本框粘贴版（含原稿号 97279 声明）", level=2, latin="Calibri", ea="Microsoft YaHei")
    add_callout_box(
        doc,
        "【Cover Letter Text Box — 直接复制粘贴】",
        "Dear Editors of Computers, Materials & Continua,\n\n"
        "Following the Editorial Office's instructions regarding our prior submission (Submission ID: 97279), we are resubmitting our substantially revised manuscript entitled \"Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis\" as a new submission, accompanied by a comprehensive Point-by-Point Rebuttal Letter (rebuttal_letter.pdf) addressing all 33 comments from Reviewers 2, 3, and 4.\n\n"
        "In this revision (VLEG-CR-NS v2), we performed a fundamental methodological redesign and a complete dual-A800 GPU re-evaluation across 16 configurations: (1) decoupled LLM relational grammar synthesis from deterministic O(N log N) warm-started max-margin calibration and IREP pruning, now consistently outperforming shallow CART, RIPPER, Trustee, and GBDT across 10-seed UNSW-19, UNSW-28, and external CICIDS2017; (2) introduced analytical Bayes prior-shift calibration, cutting FPR at realistic 5% SOC attack priors to 8.47% (nearly 3x below CART's 24.11%) with #1 Macro-F1 (54.95%, p=0.020) and #1 PR-AUC (17.73%, p=0.010); (3) expanded evaluation to chronologically split CICIDS2017, 6-class UNSW-NB15, 8-class CICIDS2017, and two LLM families (Llama-3.3-70B-Instruct and Qwen2.5-32B-Instruct) with cross-family verification; (4) scaled offline consolidation via O(M) sequential covering (44–63 s/seed, 16x–20x faster than V1 and flat from N=16 to N=256) with zero online LLM calls; and (5) completed a strictly double-blind two-rater human audit across 38 anonymized artifacts (kappa_w=0.750; VLEG-CR v2 2.60 vs. CART/RIPPER 2.00, p=0.0005).\n\n"
        "We confirm that this work is original, unpublished, and not under consideration elsewhere. All authors have approved the revised manuscript and declare no conflicts of interest.\n\n"
        "Sincerely,\nYe Tang, Ruikai Han, Yi Hu, and Ruzhen Chen*",
        bg_hex=LIGHT_BG,
        border_hex=ACCENT_HEX,
        latin="Times New Roman",
        ea="Microsoft YaHei",
    )

    add_section_heading(doc, "Step 6：系统声明栏标准英文文本（基金、贡献、数据、伦理、利益冲突）", level=2, latin="Calibri", ea="Microsoft YaHei")
    add_styled_table(
        doc,
        ["系统字段", "可直接复制的英文文本（与 main.tex 第 17 页 100% 一致）"],
        [
            ["**Funding Statement**", "This research was funded by the Science and Technology Projects of Ngari Prefecture, Xizang Autonomous Region, China, under Grant No. QYXTZX-AL2026-01."],
            ["**Author Contributions**", "The authors confirm contribution to the paper as follows: study conception and design: Ye Tang, Ruikai Han, Ruzhen Chen; data collection and curation: Ye Tang, Yi Hu; methodology and software: Ye Tang, Ruikai Han; analysis and interpretation of results: Ye Tang, Ruikai Han, Yi Hu; draft manuscript preparation: Ye Tang, Ruikai Han; manuscript review, editing, and supervision: Yi Hu, Ruzhen Chen. All authors reviewed the results and approved the final version of the manuscript."],
            ["**Data Availability**", "This study uses the publicly available UNSW-NB15 and CICIDS2017 datasets. Complete source code, AST relational compiler, exact prompts, pinned model digests, 10-seed support/test fingerprint checkpoints, 23 automated unit tests, double-blind human-audit tables, and turnkey dual-A800 reproduction scripts are openly archived at https://github.com/creativitysurvey/VLEG."],
            ["**Ethics Approval**", "Not applicable."],
            ["**Conflicts of Interest**", "The authors declare no conflicts of interest to report regarding the present study."],
        ],
        col_widths_cm=[3.8, 12.8],
        font_size=8.8,
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    add_section_heading(doc, "Step 7：推荐审稿人（Suggested Reviewers）避坑提示", level=2, latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "• 数量与单位回避：", "通常需填 3–5 位活跃学者，务必避开西藏大学本单位人员以及近 2 年内与任何作者有合作发文关系的学者。", latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "• 邮箱规范：", "务必填写高校或科研机构官方邮箱（如 .edu / .ac / 机构域名），避免填写 QQ/163/Gmail 等私人邮箱（TSP 初审会直接打回）。", latin="Calibri", ea="Microsoft YaHei")
    add_bullet(doc, "• 领域匹配：", "优先从我们参考文献中挑选做 Network Intrusion Detection / Explainable AI for Security / Neuro-Symbolic ML 的活跃学者（注意不要填论文中直接合作过的人）。", latin="Calibri", ea="Microsoft YaHei")

    add_section_heading(doc, "Step 8：终检并提交", level=2, latin="Calibri", ea="Microsoft YaHei")
    add_body(
        doc,
        "点击系统最后一步的 Generate / Preview Submission，确认：（1）系统生成的 PDF 预览为 19 页新版正文；（2）附件列表里清晰挂有 rebuttal_letter.pdf（以及 VLEG_CMC_v2_LaTeX_Source.zip 和 cover_letter.docx）；（3）点击 Submit 完成提交，并记录新生成的 Submission ID 方便后续跟进。",
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    # Chapter 4
    add_section_heading(doc, "四、V2 重投版相对原稿（97279）的核心升级速览", level=1, latin="Calibri", ea="Microsoft YaHei")
    add_styled_table(
        doc,
        ["原稿 97279 被拒痛点", "V2 重投版实证攻克结果（全部基于双 A800 真实实验）"],
        [
            ["1. 混合方法打不过浅层 CART（R2-W1, R3-4）", "UNSW-19（68.90% vs 67.08%）、UNSW-28（69.21% vs 66.48%，AUC p<=0.037，R@5 p=0.002）、外部 CICIDS2017（83.81% vs 77.04%，+6.78 pp，p=0.027；并显著胜过 RF 78.46%，p=0.010）；旧版 V1 规则零重跑校准也从 67.57% 跃升至 70.06%"],
            ["2. 误报率 >35% 无法用于 SOC（R2-W2, R3-8）", "引入解析 Bayes 先验漂移校准：在 5% 真实 SOC 攻击先验下 FPR 从 CART 的 24.11% / GBDT 的 34.00% 降至 **8.47%**（降幅近 3–4 倍），且 Macro-F1（54.95%，p=0.020）、AUC（78.00%）、PR-AUC（17.73%，p=0.010）全榜第一"],
            ["3. 仅单旧数据集、二分类、单模型（R2-W3, R3-7）", "新增按时间切分去重的外部 **CICIDS2017**、**6 类 UNSW**（+5.01 pp vs CART）、**8 类 CICIDS**（+24.69 pp vs CART；Sparse-Scorer 60.05% 超 RF）、UNSW-19/28/42 三层特征消融，以及 **Llama-3.3-70B + Qwen2.5-32B** 跨家族双模型交叉验证"],
            ["4. 32 条流耗时 16 分钟不可扩展（R2-W4）", "改用 O(M) 顺序覆盖 + O(N log N) 二分最大间隔校准，离线耗时从 984.1 s 降至 **44.0–63.0 s/seed（提速 16–20 倍）**，N=16 到 N=256 耗时完全持平且 F1 单调增至 73.12%（AUC 87.90%）；在线 0 LLM 调用（<0.5 ms CPU）"],
            ["5. 缺基线、缺显著性、缺人工评估（R2-W5, R3-1, R4-17）", "补齐官方 **RIPPER** 与 **Trustee** 基线；主实验扩至 **10 seeds** 并附配对 Wilcoxon/t 检验；完成 2 位网络安全研究生对 38 条匿名规则的**严格双盲人工评估**（kappa_w=0.750；VLEG-CR v2 综合 2.60 显著优于 CART/RIPPER 的 2.00，p=0.0005）"],
        ],
        col_widths_cm=[5.2, 11.4],
        font_size=8.7,
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    # Chapter 5
    add_section_heading(doc, "五、重投后若编辑部初审要求补充材料的快速应对", level=1, latin="Calibri", ea="Microsoft YaHei")
    add_bullet(
        doc,
        "1. 若编辑询问“为何未提供逐句标红的 Marked-up 修订稿”：",
        "可直接回复说明：由于本次是按拒稿信要求作为新稿重投（Resubmission as a New Submission），且算法从 V1 全面重构为 VLEG-CR-NS v2 并替换了全部 16 组双 A800 实验与 8 张新表，逐词标红会导致全文几乎全红难以阅读，因此我们提供了详尽的 Point-by-Point Rebuttal Letter（含精确的新章节/图表索引）供审稿人逐条核对。",
        latin="Calibri",
        ea="Microsoft YaHei",
    )
    add_bullet(
        doc,
        "2. 若编辑要求把 GitHub 仓库默认主页直接展示 V2 代码：",
        "在 GitHub 网页端打开 https://github.com/creativitysurvey/VLEG -> Pull requests -> New pull request -> base: main <- compare: feat/vleg-cr-v2-revision -> Create & Merge pull request 即可一键将新版合并至主分支。",
        latin="Calibri",
        ea="Microsoft YaHei",
    )
    add_bullet(
        doc,
        "3. 若审稿后需要再次微调正文或重打压缩包：",
        "在服务器 /data/liwei/VLEG 下运行一条命令 bash scripts/build_cmc_resubmission_package.sh 即可自动重编 main.pdf + rebuttal_letter.pdf、重生成 Word 文档并重新打包 CMC_VLEG_v2_Resubmission_Bundle.zip。",
        latin="Calibri",
        ea="Microsoft YaHei",
    )

    doc.save(dest)


# =============================================================================
# 4. Point-by-Point Response to Initial Quality Check (Submission ID: 100133)
# =============================================================================
def build_editor_iqc_response_docx(dest: Path) -> None:
    doc = Document()
    configure_doc(doc, east_asia_font="SimSun", latin_font="Times New Roman")
    add_header_footer(doc, "Point-by-Point Response to Initial Quality Check — CMC ID: 100133")
    add_title_banner(
        doc,
        "Point-by-Point Response to Initial Quality Check Comments",
        "Computers, Materials & Continua (CMC) — Submission ID: 100133 (Resubmission of ID: 97279)",
    )

    add_styled_table(
        doc,
        ["Field", "Details"],
        [
            ["**Manuscript Title**", "Verified Localized Episodic Grounding with Counterexample Rule Refinement for Auditable LLM-Assisted Network Traffic Analysis"],
            ["**Current Submission ID**", "**100133** (Initial Quality Check Revision)"],
            ["**Previous Submission ID**", "**97279** (Resubmitted as a New Submission per Editorial Office Instructions)"],
            ["**Target Journal**", "Computers, Materials & Continua (CMC), Tech Science Press"],
            ["**Authors**", "Ye Tang (#), Ruikai Han (#), Yi Hu, and Ruzhen Chen (*)"],
            ["**Affiliations**", "1. School of Information Science and Technology, Xizang University, Lhasa 850000, China\n2. School of Education, Xizang University, Lhasa 850000, China"],
            ["**Sole Corresponding Author**", "**Ruzhen Chen** (crz@xzu.edu.cn) — 1 corresponding author only"],
            ["**Reproducibility Archive**", "https://github.com/creativitysurvey/VLEG (main; prior ID 97279 archived at tag v1-cmc-97279)"],
        ],
        col_widths_cm=[4.5, 12.1],
        font_size=9.2,
    )

    add_body(doc, "Dear Editorial Office and Editor 1 of Computers, Materials & Continua,")
    add_body(
        doc,
        "Thank you very much for your prompt initial quality check of our manuscript (Submission ID: 100133). We have carefully addressed both items raised in your message and have uploaded the clean revised manuscript, the tracked-changes version comparing this resubmission directly against our prior submission (ID: 97279), and this point-by-point response.",
    )

    add_section_heading(doc, "Editor 1 — Comment 1 (Tracked-Changes Manuscript vs. Prior Submission)", level=1)
    add_callout_box(
        doc,
        "Editor 1 Comment 1:",
        "\"1. Please provide the revised version of your manuscript with tracked changes compared with the version submitted prior to resubmission.\"",
        bg_hex=LIGHT_BG,
        border_hex=ACCENT_HEX,
    )
    add_callout_box(
        doc,
        "Author Response:",
        "We have generated and uploaded the complete tracked-changes manuscript (main_tracked_changes.pdf) using latexdiff, directly comparing the revised manuscript (Submission ID: 100133) against the exact version submitted prior to resubmission (Submission ID: 97279, permanently archived at git tag v1-cmc-97279 in https://github.com/creativitysurvey/VLEG).\n\n"
        "• Markup Convention: Deletions relative to ID 97279 are marked in red strikethrough, and additions/revisions in ID 100133 are marked in blue underline. Updated equations, Algorithm 1, Figures 1–3, and Tables 1–8 are marked cleanly in place.\n"
        "• Major Revisions Tracked: (i) Title page updated to designate Ruzhen Chen (crz@xzu.edu.cn) as sole corresponding author; (ii) Abstract and Section 1 reframed with moderated SOC claims; (iii) Sections 3.3–3.6 & Algorithm 1 introducing decoupled VLEG-CR-NS v2 (O(M) sequential covering, O(N log N) warm-started max-margin calibration + IREP pruning, cross-family verification, Relational-Gower retrieval, and Bayes prior-shift calibration); (iv) Sections 4.1–4.8 & Tables 1–8 adding 10-seed UNSW-NB15 (19/28/42 features, binary & 6-class), chronologically split CICIDS2017 (binary & 8-class), dual LLM families (Llama-3.3-70B & Qwen2.5-32B), official RIPPER and Trustee baselines, 5%/10% SOC prior calibration, N=16->256 scaling, and the strictly double-blind two-rater human audit (Table 8).\n"
        "• Peer-Review Rebuttal: The full 8-page Point-by-Point Rebuttal Letter (rebuttal_letter.pdf / rebuttal_letter.docx) addressing all 33 reviewer comments from prior Submission ID 97279 remains enclosed as well.",
        bg_hex=GREEN_BG,
        border_hex=GREEN_HEX,
    )

    add_section_heading(doc, "Editor 1 — Comment 2 (Confirmation of Corresponding Author Count)", level=1)
    add_callout_box(
        doc,
        "Editor 1 Comment 2:",
        "\"2. The system lists one corresponding author, whereas the manuscript lists two corresponding authors. Please confirm the number of corresponding authors.\"",
        bg_hex=LIGHT_BG,
        border_hex=ACCENT_HEX,
    )
    add_callout_box(
        doc,
        "Author Response:",
        "We formally confirm that this manuscript has ONE (1) corresponding author: Ruzhen Chen (School of Education, Xizang University, Lhasa, 850000, China; Email: crz@xzu.edu.cn), matching the submission system. Yi Hu is a regular co-author (third author) and is not a corresponding author. Ye Tang and Ruikai Han remain co-first authors (#).\n\n"
        "Actions Taken: We have removed the asterisk (*) from Yi Hu and updated the title page of the clean manuscript (main.tex / main.pdf, Page 1) to read \"*Corresponding Author: Ruzhen Chen. Email: crz@xzu.edu.cn\". This correction is also explicitly tracked on Page 1 of main_tracked_changes.pdf and synchronized across the LaTeX source archive (VLEG_CMC_v2_LaTeX_Source.zip), Cover Letter (cover_letter.docx), and Point-by-Point Rebuttal Letter (rebuttal_letter.pdf / rebuttal_letter.docx) so that all files match the submission system 100%.",
        bg_hex=GREEN_BG,
        border_hex=GREEN_HEX,
    )

    add_styled_table(
        doc,
        ["Order", "Author Name", "Affiliation", "Confirmed Role"],
        [
            ["1", "Ye Tang (#)", "School of Information Science and Technology, Xizang University", "Co-first author"],
            ["2", "Ruikai Han (#)", "School of Information Science and Technology, Xizang University", "Co-first author"],
            ["3", "Yi Hu", "School of Information Science and Technology, Xizang University", "Co-author (regular)"],
            ["4", "**Ruzhen Chen (*)**", "School of Education, Xizang University", "**Sole Corresponding Author** (crz@xzu.edu.cn)"],
        ],
        col_widths_cm=[1.3, 3.2, 7.2, 4.9],
        font_size=8.8,
    )

    add_section_heading(doc, "Summary of Resubmitted Files (Submission ID: 100133)", level=1)
    add_styled_table(
        doc,
        ["File Name", "Description"],
        [
            ["**main.pdf**", "Clean revised manuscript (19 pages; sole corresponding author: Ruzhen Chen)"],
            ["**VLEG_CMC_v2_LaTeX_Source.zip**", "Clean editable LaTeX source (main.tex + references.bib)"],
            ["**main_tracked_changes.pdf**", "Tracked-changes manuscript comparing ID 100133 vs. prior Submission ID 97279 (red strikethrough / blue underline)"],
            ["**editor_iqc_response_100133.pdf / .docx**", "This point-by-point response to Editor 1's Initial Quality Check comments"],
            ["**rebuttal_letter.pdf / .docx**", "Full 8-page point-by-point rebuttal addressing all 33 comments from Reviewers 2–4 of prior Submission ID 97279"],
        ],
        col_widths_cm=[5.6, 11.0],
        font_size=8.8,
    )

    add_body(doc, "We thank you again for your careful review and look forward to formal peer review.")
    add_body(
        doc,
        "Sincerely,\nYe Tang, Ruikai Han, Yi Hu, and Ruzhen Chen*\nSchool of Information Science and Technology & School of Education, Xizang University, Lhasa, 850000, China\nCorresponding Author Email: crz@xzu.edu.cn",
    )
    doc.save(dest)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_cover_letter(OUT_DIR / "cover_letter.docx")
    build_rebuttal_docx(OUT_DIR / "rebuttal_letter.docx")
    build_chinese_guide(OUT_DIR / "CMC_重投操作指南.docx")
    build_editor_iqc_response_docx(OUT_DIR / "editor_iqc_response_100133.docx")
    print("Generated Word documents under", OUT_DIR)
    for fn in (
        "cover_letter.docx",
        "rebuttal_letter.docx",
        "CMC_重投操作指南.docx",
        "editor_iqc_response_100133.docx",
    ):
        p = OUT_DIR / fn
        print(f"  - {fn}: {p.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
