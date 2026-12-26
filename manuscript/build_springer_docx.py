#!/usr/bin/env python3
"""Build Springer-formatted Word (.docx) manuscripts for Paper A (1D viscous & hypodissipative gCLM).

Requires: pandoc (3.x), python-docx (1.x)
Outputs inside manuscript/:
  - Ozer_2026_JNS_Viscous_gCLM_Springer.docx
  - Ozer_2026_JNS_Cover_Letter.docx
"""

from __future__ import annotations

import re
import subprocess
import zipfile
from pathlib import Path

import docx
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

MS_DIR = Path(__file__).resolve().parent
REPO_ROOT = MS_DIR.parent
PANDOC = "/Users/ozer_mm_macbook/.local/bin/pandoc"

DARK = RGBColor(0x11, 0x11, 0x11)
MUTED = RGBColor(0x33, 0x33, 0x33)
RULE_HEX = "111111"
MID_HEX = "444444"
HDR_BG = "F5F5F5"
BOX_BG = "FAFAFA"
BOX_BORDER = "BBBBBB"

# Explicit table column widths (in inches, summing to 6.27 in for A4 with 1 in margins)
TABLE_WIDTHS: dict[int, list[float]] = {
    1: [0.68, 0.36, 0.38, 0.36, 0.40, 0.85, 0.47, 0.47, 0.54, 0.42, 1.34],
    2: [0.34, 0.48, 0.32, 0.34, 0.32, 0.34, 0.54, 0.42, 0.42, 0.44, 0.46, 0.38, 0.54, 0.93],
    3: [0.60, 0.60, 1.45, 1.15, 1.25, 1.22],
    4: [1.35, 0.55, 0.55, 0.82, 0.82, 1.00, 1.18],
}

# Verified citation & label maps (populated dynamically from main.aux if present)
DEFAULT_CREF_KIND = {
    "sec": "Section",
    "eq": "Eq.",
    "thm": "Theorem",
    "prop": "Proposition",
    "lem": "Lemma",
    "rem": "Remark",
    "tab": "Table",
    "fig": "Figure",
}


def _parse_main_aux() -> tuple[dict[str, tuple[str, str]], dict[str, int]]:
    labels: dict[str, tuple[str, str]] = {}
    cites: dict[str, int] = {}
    aux_path = MS_DIR / "main.aux"
    if not aux_path.exists():
        raise FileNotFoundError("main.aux not found; compile main.tex with tectonic --keep-intermediates first.")
    aux_txt = aux_path.read_text(encoding="utf-8")
    for m in re.finditer(r"\\newlabel\{([^}@]+)\}\{\{([^}]+)\}", aux_txt):
        lbl, num = m.group(1), m.group(2)
        prefix = lbl.split(":", 1)[0]
        kind = DEFAULT_CREF_KIND.get(prefix, "")
        labels[lbl] = (kind, num)
    for m in re.finditer(r"\\bibcite\{([^}]+)\}\{(\d+)\}", aux_txt):
        cites[m.group(1)] = int(m.group(2))
    return labels, cites


def _parse_bbl_entries() -> list[tuple[str, str]]:
    """Parse main.bbl into ordered (key, latex_text) entries."""
    bbl = (MS_DIR / "main.bbl").read_text(encoding="utf-8")
    body = re.search(r"\\begin\{thebibliography\}\{[^}]+\}(.*)\\end\{thebibliography\}", bbl, flags=re.S)
    assert body is not None, "Could not locate thebibliography in main.bbl"
    raw_items = re.split(r"\\bibitem\{([^}]+)\}", body.group(1))[1:]
    entries: list[tuple[str, str]] = []
    for i in range(0, len(raw_items), 2):
        key = raw_items[i].strip()
        txt = raw_items[i + 1].strip()
        txt = txt.replace("\\newblock ", " ").replace("~", " ")
        txt = re.sub(r"\s+", " ", txt)
        entries.append((key, txt))
    return entries


def _expand_macros(tex: str) -> str:
    # Unwrap \texorpdfstring{A}{B} -> A (balanced braces)
    def unwrap_texorpdf(s: str) -> str:
        out = []
        i = 0
        tok = "\\texorpdfstring"
        while i < len(s):
            idx = s.find(tok, i)
            if idx == -1:
                out.append(s[i:])
                break
            out.append(s[i:idx])
            j = idx + len(tok)
            while j < len(s) and s[j].isspace():
                j += 1
            if j < len(s) and s[j] == "{":
                depth = 1
                k = j + 1
                while k < len(s) and depth > 0:
                    if s[k] == "{":
                        depth += 1
                    elif s[k] == "}":
                        depth -= 1
                    k += 1
                first_arg = s[j + 1 : k - 1]
                # Skip second arg
                j2 = k
                while j2 < len(s) and s[j2].isspace():
                    j2 += 1
                if j2 < len(s) and s[j2] == "{":
                    depth = 1
                    k2 = j2 + 1
                    while k2 < len(s) and depth > 0:
                        if s[k2] == "{":
                            depth += 1
                        elif s[k2] == "}":
                            depth -= 1
                        k2 += 1
                    k = k2
                out.append(first_arg)
                i = k
            else:
                out.append(tok)
                i = j
        return "".join(out)

    tex = unwrap_texorpdf(tex)
    repls = [
        (r"\\Bg(?![a-zA-Z])", r"B_\\gamma"),
        (r"\\Hilb(?![a-zA-Z])", r"\\mathcal{H}"),
        (r"\\R(?![a-zA-Z])", r"\\mathbb{R}"),
        (r"\\C(?![a-zA-Z])", r"\\mathbb{C}"),
        (r"\\N(?![a-zA-Z])", r"\\mathbb{N}"),
        (r"\\Z(?![a-zA-Z])", r"\\mathbb{Z}"),
        (r"\\e(?![a-zA-Z])", r"\\mathrm{e}"),
        (r"\\dd(?![a-zA-Z])", r"\\,\\mathrm{d}"),
        (r"\\supp(?![a-zA-Z])", r"\\operatorname{supp}"),
    ]
    for pat, rep in repls:
        tex = re.sub(pat, rep, tex)

    def wrap_cmd(s: str, cmd: str, left_d: str, right_d: str) -> str:
        out = []
        i = 0
        while i < len(s):
            idx = s.find(cmd, i)
            if idx == -1:
                out.append(s[i:])
                break
            # Ensure command boundary (not prefix of a longer command)
            after = idx + len(cmd)
            if after < len(s) and s[after].isalpha():
                out.append(s[i:after])
                i = after
                continue
            out.append(s[i:idx])
            j = after
            while j < len(s) and s[j].isspace():
                j += 1
            if j < len(s) and s[j] == "{":
                depth = 1
                k = j + 1
                while k < len(s) and depth > 0:
                    if s[k] == "{":
                        depth += 1
                    elif s[k] == "}":
                        depth -= 1
                    k += 1
                inner = s[j + 1 : k - 1]
                out.append(left_d + inner + right_d)
                i = k
            else:
                out.append(cmd)
                i = after
        return "".join(out)

    tex = wrap_cmd(tex, r"\norm", r"\left\|", r"\right\|")
    tex = wrap_cmd(tex, r"\abs", r"\left|", r"\right|")
    return tex


def _resolve_refs_and_cites(tex: str, labels: dict[str, tuple[str, str]], cites: dict[str, int]) -> str:
    def rep_cite(m: re.Match[str]) -> str:
        keys = [k.strip() for k in m.group(1).split(",")]
        nums = sorted(cites[k] for k in keys)
        return "[" + ", ".join(str(n) for n in nums) + "]"

    def rep_eqref(m: re.Match[str]) -> str:
        lbl = m.group(1).strip()
        _, num = labels[lbl]
        return f"({num})"

    def rep_cref(m: re.Match[str]) -> str:
        lbls = [k.strip() for k in m.group(1).split(",")]
        if len(lbls) == 1:
            kind, num = labels[lbls[0]]
            return f"{kind} {num}".strip()
        kinds = [labels[k][0] for k in lbls]
        nums = [labels[k][1] for k in lbls]
        if len(set(kinds)) == 1 and kinds[0]:
            plural = {
                "Lemma": "Lemmas",
                "Theorem": "Theorems",
                "Section": "Sections",
                "Table": "Tables",
                "Figure": "Figures",
                "Proposition": "Propositions",
                "Remark": "Remarks",
            }.get(kinds[0], kinds[0] + "s")
            if len(nums) == 2:
                return f"{plural} {nums[0]} and {nums[1]}"
            return f"{plural} " + ", ".join(nums[:-1]) + f", and {nums[-1]}"
        return ", ".join(f"{k} {n}".strip() for k, n in zip(kinds, nums))

    def rep_ref(m: re.Match[str]) -> str:
        lbl = m.group(1).strip()
        return labels[lbl][1]

    tex = re.sub(r"~?\\cite\{([^}]+)\}", lambda m: (" " if m.group(0).startswith("~") else "") + rep_cite(m), tex)
    tex = re.sub(r"~?\\eqref\{([^}]+)\}", lambda m: (" " if m.group(0).startswith("~") else "") + rep_eqref(m), tex)
    tex = re.sub(r"\\Cref\{([^}]+)\}", rep_cref, tex)
    tex = re.sub(r"\\cref\{([^}]+)\}", rep_cref, tex)
    tex = re.sub(r"\\ref\{([^}]+)\}", rep_ref, tex)
    return tex


def _convert_theorems_and_proofs(tex: str, labels: dict[str, tuple[str, str]]) -> str:
    envs = {
        "theorem": "Theorem",
        "proposition": "Proposition",
        "lemma": "Lemma",
        "remark": "Remark",
    }

    def rep_env(m: re.Match[str]) -> str:
        env_name = m.group(1)
        opt_title = (m.group(2) or "").strip()
        body = m.group(3).strip()
        lbl_m = re.search(r"\\label\{([^}]+)\}", body)
        num = labels[lbl_m.group(1)][1] if lbl_m and lbl_m.group(1) in labels else ""
        body = re.sub(r"\\label\{[^}]+\}", "", body).strip()
        kind = envs[env_name]
        head = f"\\textbf{{{kind} {num}" + (f" ({opt_title})" if opt_title else "") + ".}"
        if env_name == "remark":
            head = f"\\textit{{{kind} {num}" + (f" ({opt_title})" if opt_title else "") + ".}"
        return f"\n\n\\begin{{quote}}\n{head} {body}\n\\end{{quote}}\n\n"

    pat = re.compile(r"\\begin\{(theorem|proposition|lemma|remark)\}(?:\[([^\]]*)\])?(.*?)\\end\{\1\}", flags=re.S)
    tex = pat.sub(rep_env, tex)

    def rep_proof(m: re.Match[str]) -> str:
        body = m.group(1).strip()
        return f"\n\n\\noindent\\textit{{Proof.}} {body} $\\square$\n\n"

    tex = re.sub(r"\\begin\{proof\}(.*?)\\end\{proof\}", rep_proof, tex, flags=re.S)
    return tex


def _replace_figures(tex: str) -> str:
    def rep_fig(m: re.Match[str]) -> str:
        body = m.group(1)
        inc = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", body)
        cap = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", body, flags=re.S)
        lbl = re.search(r"\\label\{([^}]+)\}", body)
        assert inc and cap
        pdf_path = inc.group(1)
        stem = Path(pdf_path).stem
        png_path = f"../figures/{stem}.png"
        fig_num = ""
        if lbl:
            fig_num = lbl.group(1)
        cap_txt = cap.group(1).strip()
        return (
            f"\n\n\\begin{{figure}}[htbp]\n"
            f"\\centering\n"
            f"\\includegraphics[width=6.1in]{{{png_path}}}\n"
            f"\\caption{{{cap_txt}}}\n"
            f"\\end{{figure}}\n\n"
        )

    return re.sub(r"\\begin\{figure\}(?:\[[^\]]*\])?(.*?)\\end\{figure\}", rep_fig, tex, flags=re.S)


def _replace_equations(tex: str, labels: dict[str, tuple[str, str]]) -> str:
    """Append clean equation numbers inside display math and simplify align/equation wrappers."""
    def rep_eq(m: re.Match[str]) -> str:
        body = m.group(1).strip()
        lbl_m = re.search(r"\\label\{([^}]+)\}", body)
        num = labels[lbl_m.group(1)][1] if lbl_m and lbl_m.group(1) in labels else None
        body = re.sub(r"\\label\{[^}]+\}", "", body).strip()
        if num:
            return f"\n\n\\[\n{body} \\qquad \\text{{({num})}}\n\\]\n\n"
        return f"\n\n\\[\n{body}\n\\]\n\n"

    tex = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", rep_eq, tex, flags=re.S)

    def rep_align(m: re.Match[str]) -> str:
        body = m.group(1).strip()
        # Replace each line's \label{...} with \qquad \text{(n.m)}
        lines = re.split(r"\\\\", body)
        new_lines = []
        for ln in lines:
            lm = re.search(r"\\label\{([^}]+)\}", ln)
            num = labels[lm.group(1)][1] if lm and lm.group(1) in labels else None
            ln_clean = re.sub(r"\\label\{[^}]+\}", "", ln).strip()
            if num:
                ln_clean = ln_clean + f" \\qquad \\text{{({num})}}"
            new_lines.append(ln_clean)
        joined = " \\\\\n".join(new_lines)
        return f"\n\n\\[\n\\begin{{aligned}}\n{joined}\n\\end{{aligned}}\n\\]\n\n"

    tex = re.sub(r"\\begin\{align\}(.*?)\\end\{align\}", rep_align, tex, flags=re.S)
    return tex


def _replace_tables(tex: str, labels: dict[str, tuple[str, str]]) -> str:
    """Clean tabular formatting for Pandoc (strip @{}, expand multicolumn cleanly)."""
    def rep_tab(m: re.Match[str]) -> str:
        body = m.group(1)
        cap_m = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", body, flags=re.S)
        lbl_m = re.search(r"\\label\{([^}]+)\}", body)
        tab_m = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", body, flags=re.S)
        assert cap_m and tab_m
        num = labels[lbl_m.group(1)][1] if lbl_m and lbl_m.group(1) in labels else ""
        cap_txt = cap_m.group(1).strip()
        tab_body = tab_m.group(1)
        # Expand \multicolumn{7}{l}{...} -> put text in first cell + 6 empty cells for pandoc
        tab_body = re.sub(
            r"\\multicolumn\{(\d+)\}\{[^}]+\}\{((?:[^{}]|\{[^{}]*\})*)\}",
            lambda mm: mm.group(2) + " & " * (int(mm.group(1)) - 1),
            tab_body,
        )
        # Replace custom spacing $Z_0{+}Z_1$ and 1.295\mathrm{e}{-2} nicely for Word math
        tab_body = tab_body.replace(r"Z_0{+}Z_1", r"Z_0+Z_1")
        tab_body = re.sub(r"\\mathrm\{e\}\{([^}]+)\}", r"\\times 10^{\1}", tab_body)
        # Count max columns
        rows = [r.strip() for r in tab_body.split(r"\\") if r.strip() and "&" in r]
        ncols = max(r.count("&") + 1 for r in rows)
        col_spec = "l" + "r" * (ncols - 1)
        # Re-insert table caption explicitly above the table
        return (
            f"\n\n\\noindent\\textbf{{Table {num}:}} {cap_txt}\n\n"
            f"\\begin{{tabular}}{{{col_spec}}}\n{tab_body}\n\\end{{tabular}}\n\n"
        )

    return re.sub(r"\\begin\{table\}(?:\[[^\]]*\])?(.*?)\\end\{table\}", rep_tab, tex, flags=re.S)


def _preprocess_main_tex() -> tuple[str, int]:
    labels, cites = _parse_main_aux()
    bbl_entries = _parse_bbl_entries()

    raw = (MS_DIR / "main.tex").read_text(encoding="utf-8")
    # Strip preamble & extract body inside \begin{document}...\end{document}
    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", raw, flags=re.S)
    assert m is not None
    body = m.group(1)

    # Remove LaTeX-only layout commands
    body = re.sub(r"\\maketitle", "", body)
    body = re.sub(r"\\vspace\*?\{[^}]*\}", "", body)
    body = re.sub(r"\\medskip|\\smallskip|\\bigskip|\\newpage", "\n\n", body)
    body = re.sub(r"\\setcounter\{tocdepth\}\{\d+\}", "", body)
    body = re.sub(r"\{\\small\\setlength\{\\parskip\}\{0pt\}\\tableofcontents\}", "", body)
    body = re.sub(r"\\footnotesize", "", body)
    body = re.sub(r"\\noindent\\textbf\{Keywords:\}", "\\\\paragraph{Keywords.}", body)
    body = re.sub(r"\\noindent\\textbf\{MSC 2020:\}", "\\\\paragraph{MSC 2020.}", body)
    # Convert abstract environment to explicit heading
    body = re.sub(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}",
        lambda mm: "\n\n\\section*{Abstract}\n" + mm.group(1).strip() + "\n\n",
        body,
        flags=re.S,
    )

    # Clean section labels after expanding macros
    body = _expand_macros(body)
    body = _replace_figures(body)
    body = _replace_tables(body, labels)
    body = _convert_theorems_and_proofs(body, labels)
    body = _replace_equations(body, labels)
    body = _resolve_refs_and_cites(body, labels, cites)

    # Remove stray \label{...} inside section headings
    body = re.sub(r"\\label\{[^}]+\}", "", body)
    # Clean centered URL block
    body = re.sub(
        r"\\begin\{center\}\s*\{\\small\\url\{([^}]+)\}\}\s*\\end\{center\}",
        lambda mm: f"\n\n\\url{{{mm.group(1)}}}\n\n",
        body,
    )
    # Normalize \begin{enumerate}[...] / \begin{itemize}[...] optional args for pandoc
    body = re.sub(r"\\begin\{(enumerate|itemize)\}\[[^\]]*\]", r"\\begin{\1}", body)

    # Build explicit numbered References section from main.bbl
    refs_lines = ["\n\n\\section*{References}\n"]
    for idx, (_key, txt) in enumerate(bbl_entries, 1):
        refs_lines.append(f"\\noindent [{idx}] {txt}\n\n")
    refs_block = "".join(refs_lines)
    body = re.sub(r"\\bibliographystyle\{[^}]+\}\s*\\bibliography\{[^}]+\}", lambda _: refs_block, body)

    # Emit clean standalone LaTeX wrapper for Pandoc
    wrapper = (
        "\\documentclass{article}\n"
        "\\usepackage{amsmath,amssymb,graphicx,hyperref,booktabs}\n"
        "\\begin{document}\n"
        + body
        + "\n\\end{document}\n"
    )
    tmp_tex = MS_DIR / "_tmp_main_for_pandoc.tex"
    tmp_tex.write_text(wrapper, encoding="utf-8")
    return str(tmp_tex), len(bbl_entries)


# ---------------------------------------------------------------------------
# python-docx formatting helpers (Springer JNS clean monochrome styling)
# ---------------------------------------------------------------------------

def _set_run_font(run, name="Times New Roman", size_pt=None, bold=None, italic=None, color=DARK):
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def _set_omml_font_size(element, size_pt: float):
    """Set Cambria Math and explicit w:sz / w:szCs on every math run inside element."""
    half_pts = str(int(round(size_pt * 2)))
    m_ns = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    for mr in element.iter(f"{{{m_ns}}}r"):
        rPr = mr.find(f"{{{w_ns}}}rPr")
        if rPr is None:
            rPr = OxmlElement("w:rPr")
            mr.insert(0, rPr)
        rFonts = rPr.find(f"{{{w_ns}}}rFonts")
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs"):
            rFonts.set(qn(attr), "Cambria Math")
        for tag in ("w:sz", "w:szCs"):
            el = rPr.find(qn(tag))
            if el is None:
                el = OxmlElement(tag)
                rPr.append(el)
            el.set(qn("w:val"), half_pts)


def _set_cell_width(cell, width_in: float):
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is not None:
        tcPr.remove(tcW)
    tcPr.append(parse_xml(f'<w:tcW {nsdecls("w")} w:w="{int(round(width_in * 1440))}" w:type="dxa"/>'))


def _set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcBorders"))
    if old is not None:
        tcPr.remove(old)
    parts = []
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None:
            parts.append(f'<w:{side} w:val="none"/>')
        else:
            val, sz, color = spec
            parts.append(f'<w:{side} w:val="{val}" w:sz="{sz}" w:space="0" w:color="{color}"/>')
    tcPr.append(parse_xml(f'<w:tcBorders {nsdecls("w")}>{"".join(parts)}</w:tcBorders>'))


def _set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def _set_cell_margins(cell, top=42, bottom=42, left=38, right=38):
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcMar"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    ))


def _set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(OxmlElement("w:tblHeader"))


def _set_table_fixed(table, widths_in: list[float]):
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is not None:
        tblPr.remove(tblW)
    total_dxa = sum(int(round(w * 1440)) for w in widths_in)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblLayout = tblPr.find(qn("w:tblLayout"))
    if tblLayout is not None:
        tblPr.remove(tblLayout)
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))
    tblGrid = table._tbl.find(qn("w:tblGrid"))
    if tblGrid is not None:
        table._tbl.remove(tblGrid)
    grid_cols = "".join(f'<w:gridCol w:w="{int(round(w * 1440))}"/>' for w in widths_in)
    tblPr.addnext(parse_xml(f'<w:tblGrid {nsdecls("w")}>{grid_cols}</w:tblGrid>'))


def _style_para_border(p, left_hex=BOX_BORDER, fill_hex=BOX_BG):
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="12" w:space="8" w:color="{left_hex}"/>'
        f'</w:pBdr>'
    )
    old_b = pPr.find(qn("w:pBdr"))
    if old_b is not None:
        pPr.remove(old_b)
    pPr.append(pBdr)
    old_s = pPr.find(qn("w:shd"))
    if old_s is not None:
        pPr.remove(old_s)
    pPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def _format_main_docx(raw_docx: Path, out_docx: Path) -> None:
    doc = docx.Document(str(raw_docx))

    # Page setup: A4, 1 in margins
    for sec in doc.sections:
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.69)
        sec.top_margin = Inches(1.0)
        sec.bottom_margin = Inches(1.0)
        sec.left_margin = Inches(1.0)
        sec.right_margin = Inches(1.0)
        # Clean centered page numbers in footer
        footer = sec.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = fp.add_run()
        _set_run_font(r, size_pt=10, color=MUTED)
        fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
        instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
        fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
        r._r.append(fld1)
        r._r.append(instr)
        r._r.append(fld2)

    # Prepend clean Springer title block (Title, Author, Affiliation, E-mail)
    first_p = doc.paragraphs[0]
    p_title = first_p.insert_paragraph_before(
        "Unconditional Banach-Space Computer-Assisted Proofs, Spectral Obstructions, "
        "and Branch Termination for Self-Similar Viscous gCLM Singularities"
    )
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(12)
    p_title.paragraph_format.line_spacing = 1.15
    for r in p_title.runs:
        _set_run_font(r, size_pt=16, bold=True, color=DARK)

    p_auth = first_p.insert_paragraph_before("Muhammed Mira\u00e7 \u00d6zer")
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_after = Pt(4)
    for r in p_auth.runs:
        _set_run_font(r, size_pt=12.5, bold=False, color=DARK)

    p_aff = first_p.insert_paragraph_before(
        "Department of Aircraft Maintenance and Repair, Faculty of Applied Sciences,\n"
        "\u0130stanbul Ayd\u0131n University, Istanbul 34295, Turkey\n"
        "mmiracozer@aydin.edu.tr"
    )
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_after = Pt(16)
    p_aff.paragraph_format.line_spacing = 1.15
    for r in p_aff.runs:
        _set_run_font(r, size_pt=10.5, italic=True, color=MUTED)

    # Style body paragraphs, headings, theorem quote blocks, captions, references
    in_refs = False
    for p in doc.paragraphs:
        if p in (p_title, p_auth, p_aff):
            continue
        st = p.style.name if p.style else ""
        txt = p.text.strip()
        if txt == "References":
            in_refs = True
        has_img = bool(p._p.findall(".//" + qn("a:blip")))

        if st.startswith("Heading 1"):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(16)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _set_run_font(r, size_pt=13.5, bold=True, color=DARK)
            _set_omml_font_size(p._p, 13.0)
        elif st.startswith("Heading 2"):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _set_run_font(r, size_pt=12.0, bold=True, color=DARK)
            _set_omml_font_size(p._p, 11.5)
        elif st.startswith("Heading 3"):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(9)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _set_run_font(r, size_pt=11.5, bold=True, italic=True, color=DARK)
            _set_omml_font_size(p._p, 11.0)
        elif has_img:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            # Scale image width to 6.15 in preserving aspect ratio
            for ext in p._p.findall(".//" + qn("wp:extent")):
                cx = int(ext.get("cx"))
                cy = int(ext.get("cy"))
                target_cx = int(6.15 * 914400)
                if cx > 0:
                    target_cy = int(round(cy * (target_cx / cx)))
                    ext.set("cx", str(target_cx))
                    ext.set("cy", str(target_cy))
            for ext in p._p.findall(".//" + qn("a:ext")):
                cx = int(ext.get("cx"))
                cy = int(ext.get("cy"))
                target_cx = int(6.15 * 914400)
                if cx > 100000:
                    target_cy = int(round(cy * (target_cx / cx)))
                    ext.set("cx", str(target_cx))
                    ext.set("cy", str(target_cy))
        elif txt.startswith("Figure ") or txt.startswith("Image Caption") or st in ("Image Caption", "Caption"):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                _set_run_font(r, size_pt=9.5, color=MUTED)
            _set_omml_font_size(p._p, 9.5)
        elif txt.startswith("Table ") and ":" in txt[:12]:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.keep_with_next = True
            for r in p.runs:
                _set_run_font(r, size_pt=9.5, color=DARK)
            _set_omml_font_size(p._p, 9.5)
        elif st == "Block Text" or re.match(r"^(Theorem|Proposition|Lemma|Remark)\s+\d+\.\d+", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.right_indent = Inches(0.10)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.35
            _style_para_border(p)
            for r in p.runs:
                _set_run_font(r, size_pt=11.0, color=DARK)
            _set_omml_font_size(p._p, 11.0)
        elif in_refs and re.match(r"^\[\d+\]", txt):
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.left_indent = Inches(0.32)
            p.paragraph_format.first_line_indent = Inches(-0.32)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            for r in p.runs:
                _set_run_font(r, size_pt=10.0, color=DARK)
            _set_omml_font_size(p._p, 10.0)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.5
            for r in p.runs:
                rst = r.style.name if r.style else ""
                if "Verbatim" in rst or "Code" in rst:
                    _set_run_font(r, name="Courier New", size_pt=10.0, color=DARK)
                else:
                    _set_run_font(r, name="Times New Roman", size_pt=12.0, color=DARK)
            _set_omml_font_size(p._p, 11.5)

    # Style monochrome Springer Booktabs tables
    for t_idx, table in enumerate(doc.tables, 1):
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        ncols = len(table.columns)
        widths = TABLE_WIDTHS.get(t_idx)
        if not widths or len(widths) != ncols:
            widths = [6.27 / ncols] * ncols
        _set_table_fixed(table, widths)
        fsize = 6.8 if ncols >= 13 else (7.8 if ncols >= 10 else 8.5)
        n_rows = len(table.rows)
        for r_idx, row in enumerate(table.rows):
            _set_row_cant_split(row)
            if r_idx == 0:
                _set_row_header(row)
            for c_idx, cell in enumerate(row.cells):
                _set_cell_width(cell, widths[c_idx])
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                _set_cell_margins(cell, top=36, bottom=36, left=24, right=24)
                top_b = ("single", 12, RULE_HEX) if r_idx == 0 else None
                bot_b = (
                    ("single", 12, RULE_HEX)
                    if r_idx == n_rows - 1
                    else (("single", 6, MID_HEX) if r_idx == 0 else None)
                )
                _set_cell_borders(cell, top=top_b, bottom=bot_b, left=None, right=None)
                if r_idx == 0:
                    _set_cell_shading(cell, HDR_BG)
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(0)
                    p.paragraph_format.space_after = Pt(0)
                    p.paragraph_format.line_spacing = 1.05
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                    for r in p.runs:
                        _set_run_font(r, size_pt=fsize, bold=(r_idx == 0), color=DARK)
                    _set_omml_font_size(p._p, fsize)

    doc.save(str(out_docx))


def _build_cover_letter_docx() -> Path:
    raw = (MS_DIR / "cover_letter_jns.tex").read_text(encoding="utf-8")
    m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", raw, flags=re.S)
    assert m is not None
    body = m.group(1)
    body = body.replace(r"\today", "December 26, 2026")
    body = re.sub(r"\\begin\{enumerate\}\[[^\]]*\]", r"\\begin{enumerate}", body)
    body = re.sub(r"\\medskip|\\smallskip|\\bigskip", "\n\n", body)
    body = re.sub(r"\\href\{mailto:([^}]+)\}\{([^}]+)\}", r"\2", body)
    wrapper = "\\documentclass{article}\n\\usepackage{amsmath,amssymb,hyperref}\n\\begin{document}\n" + body + "\n\\end{document}\n"
    tmp_tex = MS_DIR / "_tmp_cover.tex"
    tmp_raw = MS_DIR / "_tmp_cover_raw.docx"
    out_docx = MS_DIR / "Ozer_2026_JNS_Cover_Letter.docx"
    tmp_tex.write_text(wrapper, encoding="utf-8")

    subprocess.run([PANDOC, str(tmp_tex), "--from=latex", "--to=docx", "-o", str(tmp_raw)], check=True)
    doc = docx.Document(str(tmp_raw))
    for sec in doc.sections:
        sec.page_width = Inches(8.27)
        sec.page_height = Inches(11.69)
        sec.top_margin = Inches(0.88)
        sec.bottom_margin = Inches(0.88)
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.95)
    for p in doc.paragraphs:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if len(p.text) > 120 else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5.5)
        p.paragraph_format.line_spacing = 1.18
        for r in p.runs:
            rst = r.style.name if r.style else ""
            if "Verbatim" in rst or "Code" in rst:
                _set_run_font(r, name="Courier New", size_pt=9.5, color=DARK)
            else:
                _set_run_font(r, name="Times New Roman", size_pt=11.0, color=DARK)
        _set_omml_font_size(p._p, 10.5)
    doc.save(str(out_docx))
    tmp_tex.unlink(missing_ok=True)
    tmp_raw.unlink(missing_ok=True)
    return out_docx


def _audit_docx(docx_path: Path) -> dict[str, int | list[str]]:
    with zipfile.ZipFile(docx_path) as zf:
        xml = zf.read("word/document.xml").decode("utf-8")
    # Strip tags to inspect visible text for raw LaTeX tokens
    text_only = re.sub(r"<[^>]+>", "", xml)
    bad_tokens = []
    for pat in (r"\\cite", r"\\Cref", r"\\cref", r"\\eqref", r"\\frac", r"\\Bg\b", r"\\norm\b", r"\\abs\b", r"\\texorpdfstring"):
        if re.search(pat, text_only):
            bad_tokens.append(pat)
    n_imgs = len(re.findall(r"<a:blip\b", xml))
    n_tbls = len(re.findall(r"<w:tbl>", xml))
    n_omml_inline = len(re.findall(r"<m:oMath\b", xml))
    n_omml_para = len(re.findall(r"<m:oMathPara\b", xml))
    n_refs = len(re.findall(r"\[\d+\]\s+[A-Z]", text_only))
    return {
        "file": docx_path.name,
        "bytes": docx_path.stat().st_size,
        "images": n_imgs,
        "tables": n_tbls,
        "omml_inline": n_omml_inline,
        "omml_display": n_omml_para,
        "refs_detected": n_refs,
        "raw_latex_tokens": bad_tokens,
    }


def main() -> None:
    tmp_tex_str, n_refs = _preprocess_main_tex()
    tmp_raw = MS_DIR / "_tmp_main_raw.docx"
    out_main = MS_DIR / "Ozer_2026_JNS_Viscous_gCLM_Springer.docx"

    subprocess.run([PANDOC, tmp_tex_str, "--from=latex", "--to=docx", "-o", str(tmp_raw)], check=True)
    _format_main_docx(tmp_raw, out_main)
    Path(tmp_tex_str).unlink(missing_ok=True)
    tmp_raw.unlink(missing_ok=True)

    out_cover = _build_cover_letter_docx()

    a_main = _audit_docx(out_main)
    a_cover = _audit_docx(out_cover)
    print("MAIN DOCX AUDIT:", a_main, f"(expected_refs={n_refs})")
    print("COVER DOCX AUDIT:", a_cover)
    assert not a_main["raw_latex_tokens"], f"Raw LaTeX left in main DOCX: {a_main['raw_latex_tokens']}"
    assert not a_cover["raw_latex_tokens"], f"Raw LaTeX left in cover DOCX: {a_cover['raw_latex_tokens']}"
    assert a_main["images"] == 5, f"Expected 5 images, got {a_main['images']}"
    assert a_main["tables"] == 4, f"Expected 4 tables, got {a_main['tables']}"
    assert a_main["omml_inline"] + a_main["omml_display"] > 0, "Expected OMML equations!"
    print("DOCX_AUDIT_PASS")


if __name__ == "__main__":
    main()
