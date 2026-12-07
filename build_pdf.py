"""Typeset the local PAH manuscript with headless Chrome, then render every page for inspection."""

import base64
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import markdown
import pymupdf

ROOT = Path(__file__).resolve().parent
STEM = "PAH_Translational_Pharmacology_Preprint"
TITLE = "Phenylketonuria: functional genomics, active-site chaperone SASA, and benzofuran C5 vector design for PAH"
SUBJECT = "Phenylketonuria (PAH) translational pharmacology: 2025-2026 human functional genomics audit, 960-point biological-assembly SASA, and parent-ligand Compound 3S benzofuran C5 vector design"
CSS = """
@page {
  size: letter; margin: 0.56in 0.70in 0.59in;
  @bottom-left { content: "BAILEY   /   PAH TRANSLATIONAL PHARMACOLOGY"; font: 7pt Arial; color: #586c73; }
  @bottom-right { content: counter(page); font: 8pt Arial; color: #586c73; }
}
* {box-sizing: border-box}
html {font-family: Charter, "Bitstream Charter", "Iowan Old Style", serif; font-size: 10.2pt; line-height: 14.25pt; color: #172c35; font-variant-numeric: lining-nums; font-feature-settings: "lnum" 1}
body {margin: 0}
h1,h2,h3,.byline,.meta,th {font-family: Arial, sans-serif}
h1 {font-size: 19.6pt; line-height: 1.13; letter-spacing: -.35pt; color:#103a42; margin: 4pt 0 9pt}
h2 {font-size: 14.4pt; line-height:1.16; margin: 11pt 0 6pt; color: #154950}
h2,h3 {break-after: avoid; page-break-after: avoid}
h3 + p, .table-note {break-after: avoid; page-break-after: avoid}
.table-note {margin: 2pt 0 5pt; font: 8.8pt/1.32 Arial, sans-serif; color: #425b64}
h3 {font-size: 11pt; margin:10pt 0 3pt; color:#19565b}
p {margin:4.5pt 0 6.5pt; orphans: 2; widows: 2}
ul {padding-left: 16pt; margin: 4pt 0 7pt}
ul li {margin: 0 0 3.5pt; break-inside: avoid}
hr {border: none; border-top: 1px solid #d4e0e2; margin: 7pt 0 9pt}
.byline {font-size: 11.4pt; font-weight: bold; margin:0}
.meta {font-size: 8.8pt; line-height:1.45; color:#52656e; margin:3pt 0 11pt}
a {color:#105c67; text-decoration:none; hyphens: none}
table {border-collapse:collapse; width:100%; margin:5.5pt 0; font: 7.95pt/1.22 Arial,sans-serif}
.keep-table {break-inside: avoid; page-break-inside: avoid}
thead {display:table-header-group}
tr {break-inside:avoid; page-break-inside:avoid}
th {text-align:left; color:#164c52; background:#e6efed; border-bottom:1px solid #70a098}
td, th {padding:2.6pt 4.1pt; vertical-align:top}
td {border-bottom:.5pt solid #dae2e4}
figure {margin:7pt 0 6pt; break-inside:avoid}
figure img {display:block;width:100%;height:auto}
figure.chemistry img {width:100%;margin:0 auto}
figcaption {font:8.7pt/1.30 Arial,sans-serif; color:#425b64; margin:3.5pt 0}
code {font-size:8pt;hyphens: none}
.nowrap,sup,sub {white-space: nowrap}
sup,sub {line-height: 0}
ol {padding-left: 18pt; margin:5pt 0; font-size:8.6pt; line-height:1.23}
ol li {margin:0 0 1.8pt; break-inside:avoid}
"""


def embed(match):
    name = match[1]
    path = (ROOT / name).resolve()
    if ROOT not in path.parents or not path.is_file():
        raise ValueError(name)
    encoded = base64.b64encode(path.read_bytes()).decode()
    return f'src="data:image/png;base64,{encoded}"'


_SUP_TRANS = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "−0123456789")
_MONTHS = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
)
_NOWRAP_RE = re.compile(
    r"(?:"
    # 1. Statistical equalities/inequalities with optional range or scientific notation
    r"\b(?:MW\s+p|paired\s+[pq]|Welch\s+[pq]|[pq](?:_panel)?|ρ|r)\s*(?:&lt;|&gt;|[=<>≤≥])\s*[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?|\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
    # 2. Standalone scientific notation
    r"|[+−-]?\d+(?:\.\d+)?\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+"
    # 3. Sample sizes / denominators and fraction-percentage equalities
    r"|\b\d+/\d+\s*=\s*\d+(?:\.\d+)?%"
    r"|\b(?:m_panel|[Nnm])\s*=\s*\d+(?:,\d+)*(?:\s+vs\s+\d+(?:,\d+)*)?"
    # 3b. Panel q shorthand and log2 / ray expressions
    r"|\bq_panel\s+[+−-]?\d+(?:\.\d+)?(?:\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
    r"|\blog₂\(count \+ 1\)"
    r"|[+−-]?\d+(?:\.\d+)?\s*→\s*[+−-]?\d+(?:\.\d+)?"
    r"|\b\d+(?:,\d+)*-residue\b"
    r"|\b\d+-(?:mo|wk|yr|d)\b"
    # 4. Full and abbreviated dates
    r"|\b\d{1,2}\s+" + _MONTHS + r"(?:\s+\d{4})?\b"
    r"|\b" + _MONTHS + r"\s+\d{4}\b"
    # 5. Descriptor comparisons
    r"|\b(?:TPSA|MW|cLogP|charge|HBD|HBA)\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?\s+vs\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?(?:\s*Å²)?"
    r"|\b(?:TPSA|MW|cLogP|charge|HBD|HBA)\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?(?:\s*Å²)?"
    # 6. Preposition or delta + inequality + number + unit
    r"|(?:ΔSASA|Δ)\s*(?:&lt;|&gt;|[≤≥<>])\s*[+−-]?\d+(?:\.\d+)?(?:\s*Å²)?"
    r"|(?:\bat\s+)?(?:&lt;|&gt;|[≤≥<>])\s*[+−-]?\d+(?:,\d+)*(?:\.\d+)?(?:\s*(?:mg/kg/day|mg/kg|mg/day|mg|µmol/L|nM|mM|µM|Å²?|%|days|weeks|wk|months|mo|years|yr|h))?"
    # 7. Delta / change values
    r"|(?:\bdelta|ΔSASA|Δ)\s*[+−-]?\d+(?:\.\d+)?(?:\s*Å²)?"
    # 8. Numeric vs comparisons
    r"|(?<![\w.])[+−-]?\d+(?:,\d+)*(?:\.\d+)?%?\s+vs\s+[+−-]?\d+(?:,\d+)*(?:\.\d+)?%?(?:\s*(?:Å²?|µmol/L|µM|nM|mM|mg/kg/day|mg/kg|mg))?"
    # 9. Confidence intervals and numeric ranges with units
    r"|(?:95% CI\s+)?[+−-]?\d+(?:\.\d+)?(?:\s*[–]\s*|\s+to\s+)[+−-]?\d+(?:\.\d+)?(?:\s*(?:percentage points|Å²?|%|pp|µmol/L|nM|mM|µM|mg/kg/day|mg/kg|mg/day|mg|days|weeks|wk|months|mo|years|yr|log₂))?"
    # 10. Numbers with units
    r"|(?<![\w.])\d+(?:\.\d+)?-fold\b"
    r"|(?<![\w.])[+−-]?\d+(?:,\d+)*(?:\.\d+)?\s*(?:log₂|percentage points|mg/kg/day|mg/kg|mg/day|mg|µmol/L|nM|mM|µM|Å²?|hours|h|days|weeks|wk|months|mo|years|seconds|s|yr|pp|aa)\b"
    # 11. Strict identifiers and compound/table/figure tokens
    r"|PAH-OPT-\d+(?:–\d+)?"
    r"|\benableIndirect:\s+false\b"
    r"|\bpH\s+\d+(?:\.\d+)?"
    r"|\b(?:PMID|DOI|PDB|GSE|NCT|Table|Figure)\s+[A-Za-z0-9._/()-]+"
    # 12. Named chemical / biological hyphenated tokens that must never split across lines
    r"|\b(?:6R-BH4|7,8-BH2|Fe\(III\)|Fe\(II\)|Fe\(III/II\)|Cα|CAL–H17|CAH–H6|CAZ–H7|CAF–H3|C3–H13|NAS–Fe|NAJ–Fe|O3–Fe|O4–Fe|C2–Ser23\.O|CAF–Ser23\.O|O9–Ser23\.OG|ACT–ACT|L-Phe|D5-Phe|PE-LNP|JNT-517|SYNB1934|SYNB1618|HMI-102|BMN 307|GSK-J4|CCD-18Co|PRISM-1|PRISM-2|165-304|hydroxamic_acid|Michael_acceptor_1|Oxygen-nitrogen_single_bond|thiol_2|5-hydroxymethyl|5-carbamoyl|5-\(2-hydroxyethoxy\)|5-\(2-hydroxyacetamido\)|5-methylsulfonyl|5-sulfamoyl|coordinate-completeness-matched|tetramer-compatible|stereochemistry-preserving|pan-HDACi|pan-HDAC|bi-site|X-ray|post-hoc|dimorphite-dl|rs113883650|C-terminal|BH-FDR|BH4-bound|BH4-synthesis|BH4-responsive|BH4-deficient|2-His-1-carboxylate|co-crystallized|Hurtado-Guerrero|10/14 THA|4/14 THA)\b"
    r")"
)


def _format_sub_sup(text):
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*×\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: f"{m.group(1)} × 10<sup>{m.group(2).translate(_SUP_TRANS)}</sup>",
        text,
    )
    text = text.replace("log₂", "log<sub>2</sub>").replace("log₁₀", "log<sub>10</sub>")
    text = re.sub(r"\bq_panel\b", "q<sub>panel</sub>", text)
    text = re.sub(r"\bm_panel\b", "m<sub>panel</sub>", text)
    text = text.replace("sp²", "sp<sup>2</sup>")
    return text


def _wrap_nowrap(match):
    return f'<span class="nowrap">{_format_sub_sup(match.group(0))}</span>'


def main():
    md = (ROOT / (STEM + ".md")).read_text(encoding="utf-8")
    rendered = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
    rendered = re.sub(r'src="(figures/[^"]+)"', embed, rendered)
    # Keep Table 4 (Data and code availability) intact on a single page
    rendered = re.sub(
        r"(<h3>Table 4\.[^<]*</h3>\s*(?:<p class=\"table-note\">.*?</p>\s*)?<table>.*?</table>)",
        r'<div class="keep-table">\1</div>',
        rendered,
        flags=re.DOTALL,
    )
    rendered = rendered.replace("<em>Pah</em>enu2", '<span class="nowrap"><em>Pah</em><sup>enu2</sup></span>')

    # Pass 1: glue inline bracket citations to the preceding token via &nbsp;
    bits = re.split(r"(<[^>]*>)", rendered)
    for i in range(0, len(bits), 2):
        bits[i] = re.sub(
            r"(\S+)\s+(\[\d+(?:(?:\s*,\s*|[–\-])\d+)*\][.,;:]?)",
            r'\1&nbsp;<span class="nowrap">\2</span>',
            bits[i],
        )
    rendered = "".join(bits)

    # Pass 2: wrap prioritized non-breaking scientific spans in a single pass per text node
    bits = re.split(r"(<[^>]*>)", rendered)
    in_code = False
    for i, chunk in enumerate(bits):
        if i % 2 == 1:
            low = chunk.lower()
            if low.startswith("<code"):
                in_code = True
            elif low.startswith("</code"):
                in_code = False
            continue
        if in_code or not chunk:
            continue
        out = []
        pos = 0
        for m in _NOWRAP_RE.finditer(chunk):
            if m.start() > pos:
                out.append(_format_sub_sup(chunk[pos : m.start()]))
            out.append(_wrap_nowrap(m))
            pos = m.end()
        if pos < len(chunk):
            out.append(_format_sub_sup(chunk[pos:]))
        bits[i] = "".join(out)

    doc = (
        '<!doctype html><html><head><meta charset="utf-8"><meta name="author" content="Jacob M. Bailey"><title>'
        + TITLE
        + "</title><style>"
        + CSS
        + "</style></head><body>"
        + "".join(bits)
        + "</body></html>"
    )
    chrome = (
        os.environ.get("CHROME_BIN")
        or shutil.which("google-chrome")
        or shutil.which("chromium")
        or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    )
    dest = ROOT / (STEM + ".pdf")
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="pah-print-") as tmp:
        page = Path(tmp) / "preprint.html"
        page.write_text(doc, encoding="utf-8")
        pdf = Path(tmp) / "preprint.pdf"
        subprocess.run(
            [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-pdf-header-footer",
                "--disable-extensions",
                "--user-data-dir=" + tmp + "/profile",
                "--print-to-pdf=" + str(pdf),
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        if not pdf.exists():
            raise RuntimeError("Chrome did not produce a PDF")
        shutil.copyfile(pdf, dest)

    audit = ROOT / ".cache" / "rendered"
    audit.mkdir(parents=True, exist_ok=True)
    for old in audit.glob("page-*.png"):
        old.unlink()
    with pymupdf.open(dest) as pdf:
        meta = dict(pdf.metadata)
        meta["author"] = "Jacob M. Bailey"
        meta["title"] = TITLE
        meta["subject"] = SUBJECT
        pdf.set_metadata(meta)
        pdf.saveIncr()
        for i, page in enumerate(pdf, 1):
            txt = page.get_text().strip()
            if len(txt) < 60:
                raise ValueError(f"Empty page {i}")
            if "class=" in txt or "<span" in txt:
                raise ValueError(f"Raw HTML leaked onto page {i}")
            page.get_pixmap(dpi=150, alpha=False).save(audit / f"page-{i:02}.png")
        print(f"{len(pdf)} PDF pages rendered at 150 dpi.")


if __name__ == "__main__":
    main()
