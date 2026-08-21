"""Build the integrated Frictionless technical documentation PDF.

Concatenates the markdown deliverables, renders Mermaid diagrams with a local
mermaid.min.js (offline), embeds the real screenshots, and prints a PDF with
headless Chromium (Playwright). No source logic is touched.

Usage:
    python scripts/build_docs_pdf.py

Outputs:
    docs/_pdf_build.html   (intermediate)
    docs/FRICTIONLESS_TECHNICAL_DOCUMENTATION.pdf
"""
import re
import datetime
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

DOCS = Path(__file__).resolve().parents[1] / "docs"

PARTS = [
    ("Part 1 — Project Documentation", "PROJECT_DOCUMENTATION.md"),
    ("Part 2 — Architecture Deep Dive", "ARCHITECTURE.md"),
    ("Part 3 — Security, Privacy & Threat Model", "SECURITY.md"),
    ("Part 4 — API Reference", "API_REFERENCE.md"),
    ("Part 5 — UI Guide", "UI_GUIDE.md"),
    ("Part 6 — Developer Guide", "DEVELOPER_GUIDE.md"),
    ("Part 7 — Diagram Collection", "DIAGRAMS.md"),
    ("Part 8 — Changelog", "CHANGELOG.md"),
]

MD = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"])

CSS = """
@page { size: A4; margin: 18mm 14mm 20mm 14mm; }
* { box-sizing: border-box; }
body { font-family: Inter, 'Segoe UI', system-ui, -apple-system, sans-serif;
       color: #172033; font-size: 10.5px; line-height: 1.55; }
h1 { font-size: 21px; color: #0B1628; border-bottom: 2px solid #1677FF; padding-bottom: 6px;
     page-break-after: avoid; }
h2 { font-size: 15px; color: #0B1628; margin-top: 18px; page-break-after: avoid; }
h3 { font-size: 12.5px; color: #12233D; page-break-after: avoid; }
h4 { font-size: 11px; color: #44506A; }
p, li { font-size: 10.5px; }
code, pre { font-family: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace; }
pre { background: #0B1628; color: #D7E3F4; padding: 8px 10px; border-radius: 6px;
      font-size: 9px; overflow-x: auto; page-break-inside: avoid; }
pre.mermaid, div.mermaid { background: #fff; color: #172033; text-align: center;
      page-break-inside: avoid; padding: 6px 0; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9.5px;
        page-break-inside: auto; }
th { background: #EEF2F6; color: #12233D; text-align: left; }
th, td { border: 1px solid #D5DDE8; padding: 4px 6px; vertical-align: top; }
tr { page-break-inside: avoid; }
img { max-width: 100%; border: 1px solid #D5DDE8; border-radius: 6px; margin: 6px 0;
      page-break-inside: avoid; }
blockquote { border-left: 3px solid #1677FF; background: #F2F7FF; margin: 8px 0;
             padding: 6px 10px; color: #1259C4; page-break-inside: avoid; }
hr { border: none; border-top: 1px solid #E2E8F0; margin: 14px 0; }
.part { page-break-before: always; }
.cover { page-break-after: always; text-align: center; padding-top: 60mm; }
.cover .brand { font-size: 30px; font-weight: 800; letter-spacing: 2px; color: #0B1628; }
.cover .sub { font-size: 14px; color: #1677FF; margin-top: 8px; }
.cover .meta { margin-top: 30mm; font-size: 11px; color: #667085; line-height: 2; }
.toc { page-break-after: always; }
.toc h2 { border: none; }
"""


def md_to_html(path: Path) -> str:
    MD.reset()
    text = path.read_text(encoding="utf-8")
    html = MD.convert(text)
    # Mermaid fenced blocks -> mermaid divs (browser decodes entities on render)
    html = re.sub(r'<pre><code class="language-mermaid">(.*?)</code></pre>',
                  r'<div class="mermaid">\1</div>', html, flags=re.S)
    html = re.sub(r'<pre class="mermaid"><code>(.*?)</code></pre>',
                  r'<div class="mermaid">\1</div>', html, flags=re.S)
    return html


def build() -> None:
    body = []
    today = datetime.date.today().isoformat()
    body.append(f"""<div class="cover">
      <div class="brand">FRICTIONLESS</div>
      <div class="sub">Evidence-First Dispute &amp; Chargeback Resolution</div>
      <div class="sub" style="color:#667085">Comprehensive Technical Documentation</div>
      <div class="meta">American Express Codestreet Hackathon — Grand Finale Prototype<br/>
      Team: Sayantika Chakraborty · Soham Shah · Anumita<br/>
      Generated {today} · Synthetic demo data · MVP security posture</div>
    </div>""")
    body.append('<div class="toc"><h2>Contents</h2><ol>')
    for title, _ in PARTS:
        body.append(f"<li>{title}</li>")
    body.append("</ol></div>")
    for title, fname in PARTS:
        body.append(f'<section class="part"><h1 style="border:none;color:#1677FF;font-size:13px;">{title}</h1>')
        body.append(md_to_html(DOCS / fname))
        body.append("</section>")

    html = f"""<!doctype html><html><head><meta charset="utf-8"/>
    <style>{CSS}</style>
    <script src="assets/mermaid.min.js"></script>
    </head><body>{''.join(body)}
    <script>
      mermaid.initialize({{ startOnLoad: true, theme: 'neutral', securityLevel: 'loose' }});
    </script></body></html>"""

    (DOCS / "_pdf_build.html").write_text(html, encoding="utf-8")
    print("wrote docs/_pdf_build.html")

    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        pg = b.new_page()
        pg.goto((DOCS / "_pdf_build.html").as_uri(), wait_until="networkidle")
        # wait for mermaid to render all diagrams
        pg.wait_for_timeout(1500)
        try:
            pg.wait_for_selector(".mermaid svg", timeout=20000)
        except Exception:
            print("WARN: no mermaid svg found (diagrams may be empty)")
        pg.wait_for_timeout(1200)
        n = pg.eval_on_selector_all(".mermaid svg", "els => els.length")
        print("mermaid diagrams rendered:", n)
        pg.pdf(path=str(DOCS / "FRICTIONLESS_TECHNICAL_DOCUMENTATION.pdf"),
               format="A4", print_background=True,
               margin={"top": "14mm", "bottom": "16mm", "left": "12mm", "right": "12mm"})
        b.close()
    print("wrote docs/FRICTIONLESS_TECHNICAL_DOCUMENTATION.pdf")


if __name__ == "__main__":
    build()
