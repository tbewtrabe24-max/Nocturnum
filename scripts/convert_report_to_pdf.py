"""Convert reports/Nocturnum_Technical_Research_Report.md to a publication-grade PDF via Edge headless."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "reports" / "Nocturnum_Technical_Research_Report.md"
HTML_PATH = ROOT / "reports" / "presentation_defense" / "Nocturnum_Technical_Research_Report_render.html"
PDF_PATH = ROOT / "reports" / "Nocturnum_Technical_Research_Report.pdf"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def _clean_latex_to_html(expr: str) -> str:
    """Convert the report's inline/display LaTeX expressions into clean offline HTML."""
    s = expr.strip()
    replacements = [
        (r"\Delta t", "&Delta;t"),
        (r"\Delta\text{frames}", "&Delta;frames"),
        (r"\Delta x", "&Delta;x"),
        (r"\Delta y", "&Delta;y"),
        (r"\Delta I", "&Delta;I"),
        (r"\Delta", "&Delta;"),
        (r"\omega_x", "&omega;<sub>x</sub>"),
        (r"\omega_y", "&omega;<sub>y</sub>"),
        (r"\|\omega(t)\|", "||&omega;(t)||"),
        (r"\|\omega\|", "||&omega;||"),
        (r"\omega", "&omega;"),
        (r"\tau_{1\%}", "&tau;<sub>1%</sub>"),
        (r"\tau_{5\%}", "&tau;<sub>5%</sub>"),
        (r"\tau_\alpha", "&tau;<sub>&alpha;</sub>"),
        (r"\alpha", "&alpha;"),
        (r"\epsilon", "&epsilon;"),
        (r"\kappa", "&kappa;"),
        (r"\pi", "&pi;"),
        (r"\mathbb{R}^8", "&#8477;<sup>8</sup>"),
        (r"\mathbb{R}", "&#8477;"),
        (r"\in", "&isin;"),
        (r"\le", "&le;"),
        (r"\ge", "&ge;"),
        (r"\pm", "&plusmn;"),
        (r"\land", "&and;"),
        (r"\times", "&times;"),
        (r"\cdot", "&middot;"),
        (r"\to", "&rarr;"),
        (r"\rightarrow", "&rarr;"),
        (r"^\circ/\text{s}", "&deg;/s"),
        (r"^\circ", "&deg;"),
        (r"\text{fps}_{\text{container}}", "fps<sub>container</sub>"),
        (r"\text{MAE}_x", "MAE<sub>x</sub>"),
        (r"\text{mad}_{t-1}", "mad<sub>t&minus;1</sub>"),
        (r"\text{mad}_{t+1}", "mad<sub>t+1</sub>"),
        (r"\text{mad}", "mad"),
        (r"\text{clip\_log\_jerk\_over\_vel}", "clip_log_jerk_over_vel"),
        (r"\text{ s}", " s"),
        (r"\text{ px}", " px"),
        (r"\text{ clips}", " clips"),
        (r"\text{max}", "max"),
        (r"\arctan", "arctan"),
        (r"\log", "log"),
        (r"\left(", "("),
        (r"\right)", ")"),
        (r"\!", ""),
        (r"\qquad", "&nbsp;&nbsp;&nbsp;&nbsp;"),
        (r"\,", "&thinsp;"),
        (r"\{", "{"),
        (r"\}", "}"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)
    # Resolve \text{...} and subscripts first so \frac has no nested braces
    for _ in range(5):
        s_new = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
        s_new = re.sub(r"_\{([^{}]+)\}", r"<sub>\1</sub>", s_new)
        s_new = re.sub(r"\^\{([^{}]+)\}", r"<sup>\1</sup>", s_new)
        s_new = re.sub(r"\\sqrt\{([^{}]+)\}", r"&radic;(\1)", s_new)
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s_new)
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", s)
    return s


def preprocess_math(md_text: str) -> str:
    # Display math $$...$$
    def _disp(m):
        return f'\n<div class="math-block">{_clean_latex_to_html(m.group(1))}</div>\n'

    md_text = re.sub(r"\$\$(.+?)\$\$", _disp, md_text, flags=re.DOTALL)

    # Inline math $...$ (avoid matching currency or empty)
    def _inl(m):
        return f'<span class="math-inline">{_clean_latex_to_html(m.group(1))}</span>'

    md_text = re.sub(r"(?<!\\)\$([^\$\n]+?)\$", _inl, md_text)
    return md_text


def main() -> None:
    md_raw = MD_PATH.read_text(encoding="utf-8")
    md_proc = preprocess_math(md_raw)

    html_body = markdown.markdown(
        md_proc,
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        output_format="html5",
    )

    # Resolve relative image paths from reports/ to file:/// URIs for Edge headless
    base_uri = (ROOT / "reports").resolve().as_uri()
    html_body = re.sub(
        r'src="(presentation_defense/[^"]+)"',
        lambda m: f'src="{base_uri}/{m.group(1)}"',
        html_body,
    )

    css = """
    @page {
        size: A4;
        margin: 16mm 15mm 16mm 15mm;
    }
    body {
        font-family: 'Segoe UI', Calibri, Arial, sans-serif;
        font-size: 9.5pt;
        line-height: 1.45;
        color: #1e293b;
    }
    h1 {
        font-size: 18pt;
        color: #0f172a;
        border-bottom: 2.5px solid #0f172a;
        padding-bottom: 5px;
        margin-top: 0;
        margin-bottom: 8px;
    }
    h2 {
        font-size: 13pt;
        color: #0f172a;
        border-bottom: 1px solid #cbd5e1;
        padding-bottom: 3px;
        margin-top: 16px;
        margin-bottom: 7px;
        break-after: avoid;
    }
    h3 {
        font-size: 10.5pt;
        color: #0d9488;
        margin-top: 11px;
        margin-bottom: 4px;
        break-after: avoid;
    }
    p, li {
        margin-top: 3px;
        margin-bottom: 5px;
    }
    code {
        font-family: Consolas, 'Courier New', monospace;
        font-size: 8.4pt;
        background: #f1f5f9;
        padding: 1px 4px;
        border-radius: 3px;
        color: #0f172a;
    }
    pre {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 3px solid #0d9488;
        padding: 8px 10px;
        font-size: 8.2pt;
        line-height: 1.38;
        white-space: pre-wrap;
        break-inside: avoid;
    }
    pre code {
        background: transparent;
        padding: 0;
    }
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 8px 0 11px 0;
        font-size: 8pt;
    }
    thead {
        display: table-header-group;
    }
    tr {
        break-inside: avoid;
    }
    th {
        background: #0f172a;
        color: #ffffff;
        font-weight: 600;
        text-align: left;
        padding: 4.5px 6px;
        border: 1px solid #0f172a;
    }
    td {
        padding: 4px 6px;
        border: 1px solid #cbd5e1;
        vertical-align: top;
    }
    tbody tr:nth-child(even) {
        background: #f8fafc;
    }
    img {
        display: block;
        max-width: 100%;
        height: auto;
        margin: 8px auto 4px auto;
        border: 1px solid #e2e8f0;
        border-radius: 4px;
        break-inside: avoid;
    }
    .math-block {
        background: #f8fafc;
        border-left: 3px solid #2563eb;
        padding: 6px 12px;
        margin: 7px 0;
        font-family: 'Cambria Math', 'Segoe UI Symbol', Georgia, serif;
        font-size: 9.6pt;
        text-align: center;
        break-inside: avoid;
    }
    .math-inline {
        font-family: 'Cambria Math', 'Segoe UI Symbol', Georgia, serif;
        font-style: italic;
    }
    hr {
        border: none;
        border-top: 1px solid #cbd5e1;
        margin: 12px 0;
    }
    a {
        color: #0d9488;
        text-decoration: none;
    }
    """

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Nocturnum Technical Research Report</title>
<style>{css}</style>
</head>
<body>
{html_body}
</body>
</html>
"""
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(full_html, encoding="utf-8")

    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            str(EDGE_EXE),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            f"--user-data-dir={tmpdir}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            HTML_PATH.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    if res.returncode != 0 or not PDF_PATH.exists():
        raise RuntimeError(f"Edge PDF export failed (rc={res.returncode}): {res.stderr}")

    size_kb = PDF_PATH.stat().st_size / 1024.0
    print(f"PDF generated successfully -> {PDF_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
