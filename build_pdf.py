"""Typeset the local SERPINA1 manuscript with headless Chrome, then render every page for inspection."""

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
STEM = "SERPINA1_Translational_Pharmacology_Preprint"
TITLE = "Alpha-1 antitrypsin deficiency: multi-omic biomarker divergence, cryptic-pocket remodeling, and BMN 349 exit-vector design"
SUBJECT = "Alpha-1 antitrypsin deficiency translational pharmacology: 2025-2026 human multi-omics audit, 960-point SERPINA1 SASA forensics, and BMN 349 chemistry"
CSS = """
@page {
  size: letter; margin: 0.60in 0.72in 0.63in;
  @bottom-left { content: "BAILEY   /   SERPINA1 TRANSLATIONAL PHARMACOLOGY"; font: 7pt Arial; color: #586c73; }
  @bottom-right { content: counter(page); font: 8pt Arial; color: #586c73; }
}
* {box-sizing: border-box}
html {font-family: Georgia, serif; font-size: 10.3pt; line-height: 14.25pt; color: #172c35}
body {margin: 0}
h1,h2,h3,.byline,.meta,th {font-family: Arial, sans-serif}
h1 {font-size: 20.5pt; line-height: 1.12; letter-spacing: -.4pt; color:#103a42; margin: 5pt 0 10pt}
h2 {font-size: 14.8pt; line-height:1.16; margin: 12pt 0 7pt; color: #154950}
h2,h3 {break-after: avoid; page-break-after: avoid}
h3 + p, .table-note {break-after: avoid; page-break-after: avoid}
.table-note {margin: 2pt 0 5pt; font: 8.8pt/1.32 Arial, sans-serif; color: #425b64}
h3 {font-size: 11pt; margin:11pt 0 3pt; color:#19565b}
p {margin:5pt 0 7pt; orphans: 2; widows: 2}
ul {padding-left: 16pt; margin: 5pt 0 8pt}
ul li {margin: 0 0 4pt; break-inside: avoid}
hr {border: none; border-top: 1px solid #d4e0e2; margin: 8pt 0 10pt}
.byline {font-size: 11.4pt; font-weight: bold; margin:0}
.meta {font-size: 8.8pt; line-height:1.45; color:#52656e; margin:3pt 0 12pt}
a {color:#105c67; text-decoration:none; hyphens: none}
table {border-collapse:collapse; width:100%; margin:7pt 0; font: 8.2pt/1.28 Arial,sans-serif}
thead {display:table-header-group}
tr {break-inside:avoid; page-break-inside:avoid}
th {text-align:left; color:#164c52; background:#e6efed; border-bottom:1px solid #70a098}
td, th {padding:3.4pt 4.5pt; vertical-align:top}
td {border-bottom:.5pt solid #dae2e4}
figure {margin:8pt 0 7pt; break-inside:avoid}
figure img {display:block;width:100%;height:auto}
figure.chemistry img {width:94%;margin:0 auto}
figcaption {font:8.8pt/1.32 Arial,sans-serif; color:#425b64; margin:4pt 0}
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
    r"\b(?:[pq](?:_panel|_epic)?|ρ|r)\s*(?:&lt;|&gt;|[=<>≤≥])\s*[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?|\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
    # 2. Standalone scientific notation
    r"|[+−-]?\d+(?:\.\d+)?\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+"
    # 3. Sample sizes / denominators (N = 204, n = 38, m = 20,129, m_panel = 24)
    r"|\b(?:m_panel|m_epic|[Nnm])\s*=\s*\d+(?:,\d+)*(?:\s+vs\s+\d+(?:,\d+)*)?"
    # 3b. Panel q shorthand without =
    r"|\bq_(?:panel|epic)\s+[+−-]?\d+(?:\.\d+)?(?:\s*×\s*10[⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)?"
    # 4. Full and abbreviated dates
    r"|\b\d{1,2}\s+" + _MONTHS + r"(?:\s+\d{4})?\b"
    r"|\b" + _MONTHS + r"\s+\d{4}\b"
    # 5. Descriptor comparisons (e.g., cLogP 3.745 vs 2.625–3.786; MW 408.8 vs 452.9–493.9; TPSA 78.4 vs 78.9–112.7 Å²)
    r"|\b(?:TPSA|MW|cLogP|charge|HBD|HBA)\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?\s+vs\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?(?:\s*Å²)?"
    # 5b. Single descriptor pairs
    r"|\b(?:TPSA|MW|cLogP|charge|HBD|HBA)\s+[+−-]?\d+(?:\.\d+)?(?:[–-]\d+(?:\.\d+)?)?(?:\s*Å²)?"
    # 6. Preposition or delta + inequality + number + unit (e.g., at ≥ 100 mg/kg/day, ΔSASA > 1 Å², Δβ ≤ −0.25)
    r"|(?:ΔSASA|Δβ)\s*(?:&lt;|&gt;|[≤≥<>])\s*[+−-]?\d+(?:\.\d+)?(?:\s*Å²)?"
    r"|(?:\bat\s+)?(?:&lt;|&gt;|[≤≥<>])\s*[+−-]?\d+(?:,\d+)*(?:\.\d+)?(?:\s*(?:mg/kg/day|mg/kg|mg|µM|µg/mL|g/L|Å²?|%|days|weeks|wk|months|mo|years|h))?"
    # 6b. "vs median 0.307%" and similar vs-median comparisons
    r"|\bvs\s+median\s+[+−-]?\d+(?:\.\d+)?%?"
    # 7. Delta / change values
    r"|(?:\bdelta|Δβ|ΔSASA|Δ)\s*[+−-]?\d+(?:\.\d+)?(?:\s*Å²)?"
    # 8. Plus-minus estimates
    r"|(?<![\w.])[+−-]?\d+(?:\.\d+)?\s*±\s*\d+(?:\.\d+)?(?:\s*(?:g/L|µM|points))?"
    # 9. Numeric vs comparisons
    r"|(?<![\w.])[+−-]?\d+(?:,\d+)*(?:\.\d+)?%?\s+vs\s+[+−-]?\d+(?:,\d+)*(?:\.\d+)?%?(?:\s*(?:Å²?|µM|g/L|mg|mg/kg|hours|h))?"
    # 10. Confidence intervals and numeric ranges with units
    r"|(?:95% CI\s+)?[+−-]?\d+(?:\.\d+)?(?:\s*[–]\s*|\s+to\s+)[+−-]?\d+(?:\.\d+)?(?:\s*(?:percentage points|Å²?|%|pp|µM|g/L|mg/kg/day|mg/kg|mg|µg/mL|hours|h|days|weeks|wk|months|mo|years|log₂\s+units))?"
    # 11. Numbers with units and N-fold tokens
    r"|(?<![\w.])\d+(?:\.\d+)?-fold\b"
    r"|(?<![\w.])[+−-]?\d+(?:,\d+)*(?:\.\d+)?\s*(?:log₂\s+units|percentage points|g/L/year|g/L|Å²?|µM|µg/mL|mg/kg/day|mg/kg|mg|hours|h|days|weeks|wk|months|mo|years|seconds|s|yr|pp)\b"
    # 12. Strict identifiers and compound/table/figure tokens
    r"|SERPINA1-OPT-\d+(?:–\d+)?"
    r"|\bcmpd\s+\d+\b"
    r"|#\d+\s+Phe\d+"
    r"|\bWT\s+0h\b"
    r"|\benableIndirect:\s+false\b"
    r"|\b(?:PMID|DOI|PDB|GSE|NCT|Table|Figure)\s+[A-Za-z0-9._/()-]+"
    # 13. Chemical and hyphenated named tokens that must never split across lines
    r"|\b(?:7-fluoro-2-oxoindoline|2-oxoindoline|2-amino-2-oxoethyl|2-methoxyethyl|2-hydroxyethyl|2-acetamidoethyl|mono-anionic|multi-omics|multi-omic|RAPID-OLE|RCL-ablated|domain-swapped|Aα-Val360|SERPINA1-994|X-ray|post-dose|anti-polymer)\b"
    r"|\b(?:BMN\s+349|VX-864|VX-668|WVE-006|BEAM-302|INBRX-101|YOLT-202|GSK716|A1C33|Z-AAT|M-AAT|Pi\*?ZZ|Pi\*?MZ|Glu342Lys|Glu366Lys|Glu264Val|Glu288Val|C232S|N14–H18|IL-6|3’UTR|5’UTR|3'UTR|5'UTR|cfDNA|α1-antitrypsin)\b"
    r")"
)


def _format_sub_sup(text):
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*×\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)",
        lambda m: f"{m.group(1)} × 10<sup>{m.group(2).translate(_SUP_TRANS)}</sup>",
        text,
    )
    text = text.replace("log₂", "log<sub>2</sub>").replace("log₁₀", "log<sub>10</sub>")
    text = text.replace("IC₅₀", "IC<sub>50</sub>")
    text = re.sub(r"\bq_panel\b", "q<sub>panel</sub>", text)
    text = re.sub(r"\bm_panel\b", "m<sub>panel</sub>", text)
    text = re.sub(r"\bq_epic\b", "q<sub>epic</sub>", text)
    text = re.sub(r"\bm_epic\b", "m<sub>epic</sub>", text)
    return text


def _wrap_nowrap(match):
    return f'<span class="nowrap">{_format_sub_sup(match.group(0))}</span>'


def main():
    md = (ROOT / (STEM + ".md")).read_text(encoding="utf-8")
    rendered = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
    rendered = re.sub(r'src="(figures/[^"]+)"', embed, rendered)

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
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="serpina1-print-") as tmp:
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
