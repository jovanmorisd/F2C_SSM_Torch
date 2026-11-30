"""Convert a report-style Markdown file to print-ready HTML (A4) for Chrome's --print-to-pdf.
Usage: python md2html.py <in.md> <out.html> ["footer text"]
"""
import re
import sys
import html

import markdown

src, out = sys.argv[1], sys.argv[2]
text = open(src, encoding="utf-8").read()


def math_to_html(expr: str) -> str:
    expr = html.escape(expr)
    expr = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", expr)
    expr = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", expr)
    return f'<span class="math">{expr}</span>'


# Inline math $...$ (no display math in this document)
text = re.sub(r"\$([^$\n]+)\$", lambda m: math_to_html(m.group(1)), text)

# First H1 becomes the title block; the bold lines right after it become the subtitle.
lines = text.split("\n")
title = lines[0].lstrip("# ").strip()
# Python-Markdown needs a blank line before a list that follows a paragraph line
# (GitHub does not), so insert one where missing.
fixed = []
list_re = re.compile(r"^\s*([-*]|\d+\.)\s")
in_fence = False
for ln in lines[1:]:
    if ln.lstrip().startswith("```"):
        in_fence = not in_fence
    if not in_fence and list_re.match(ln) and fixed and fixed[-1].strip() and not list_re.match(fixed[-1]) \
            and not fixed[-1].startswith(("|", ">")) and not fixed[-1].startswith("  "):
        fixed.append("")
    fixed.append(ln)
body_md = "\n".join(fixed)

body = markdown.markdown(body_md, extensions=["tables", "toc", "sane_lists", "fenced_code"])

# Split "Title: subtitle" for the cover heading
main, _, sub = title.partition(":")
title_html = f'<h1 class="doc-title">{html.escape(main.strip())}</h1>'
if sub:
    title_html += f'<div class="doc-subtitle">{html.escape(sub.strip().strip("()"))}</div>'

css = r"""
@page { size: A4; margin: 18mm 16mm 20mm 16mm;
  @bottom-right { content: "Page " counter(page) " of " counter(pages); font: 8.5pt 'Segoe UI', Arial, sans-serif; color: #7a8291; }
  @bottom-left { content: "__FOOTER__"; font: 8.5pt 'Segoe UI', Arial, sans-serif; color: #7a8291; }
}
:root { --ink:#1d2433; --muted:#5b6475; --accent:#1f5fa8; --accent-soft:#e8f0fa; --rule:#d7dce4; --zebra:#f6f8fb; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: 'Segoe UI', 'Calibri', Arial, sans-serif; color: var(--ink); font-size: 10pt; line-height: 1.5; margin: 0; background: #fff; }
.doc-title { font-size: 21pt; line-height: 1.2; margin: 0 0 4pt; color: var(--accent); font-weight: 700; letter-spacing: -0.2pt; }
.doc-subtitle { font-size: 12.5pt; color: var(--muted); margin-bottom: 10pt; }
.title-rule { height: 3pt; background: linear-gradient(90deg, var(--accent), #6aa3e0 60%, transparent); border: 0; margin: 0 0 12pt; }
h2 { font-size: 14pt; color: var(--accent); margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 1.2pt solid var(--rule); break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }
p { margin: 4pt 0 6pt; }
ul, ol { margin: 3pt 0 7pt; padding-left: 18pt; }
li { margin: 1.5pt 0; }
strong { color: #0f1726; }
a { color: var(--accent); text-decoration: none; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f0f2f6; padding: 0 3pt; border-radius: 3pt; }
blockquote { margin: 8pt 0 10pt; padding: 7pt 11pt; background: var(--accent-soft); border-left: 3.5pt solid var(--accent); border-radius: 0 4pt 4pt 0; }
blockquote p { margin: 3pt 0; }
hr { border: 0; border-top: 1pt solid var(--rule); margin: 12pt 0; }
table { width: 100%; border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.8pt; line-height: 1.38; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: var(--accent); color: #fff; text-align: left; font-weight: 600; padding: 4.5pt 6pt; vertical-align: bottom; }
td { padding: 4pt 6pt; border-bottom: 0.8pt solid var(--rule); vertical-align: top; }
tbody tr:nth-child(even) td { background: var(--zebra); }
pre { background: #f4f6fa; border: 0.8pt solid var(--rule); border-radius: 4pt; padding: 8pt 10pt; margin: 6pt 0 10pt; white-space: pre-wrap; }
pre code { background: none; padding: 0; font-size: 8.2pt; line-height: 1.42; color: #1d2433; }
.math { font-family: 'Cambria Math', 'Cambria', 'Times New Roman', serif; font-style: italic; }
.math sub { font-style: italic; }
"""

doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{css}</style></head>
<body>
{title_html}
<hr class="title-rule">
{body}
</body></html>"""

footer = sys.argv[3] if len(sys.argv) > 3 else "F2C-SSM"
doc = doc.replace("__FOOTER__", footer.replace('"', "'"))
open(out, "w", encoding="utf-8").write(doc)
print("wrote", out)
