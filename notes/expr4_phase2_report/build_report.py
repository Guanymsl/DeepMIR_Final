"""Assemble sections/*.md into EXPR4_PHASE2_RESEARCH_REPORT_20261220.md and render a PDF (Edge headless).

Usage: python build_report.py [--no-pdf]
Sections are split on '## <number>.' / '## 附錄 <letter>' headings and re-ordered (1..28, then A, B, C, ...).
Math in $...$ / $$...$$ is protected from Markdown and rendered by KaTeX when the HTML is printed.
"""
import html
import pathlib
import re
import subprocess
import sys

import markdown

HERE = pathlib.Path(__file__).resolve().parent
NAME = "EXPR4_PHASE2_RESEARCH_REPORT_20261220"
HEAD = re.compile(r"^## (?:(\d+)\.|附錄 ([A-Z]))")


def collect():
    blocks = {}
    for f in sorted((HERE / "sections").glob("*.md")):
        cur, buf = None, []
        for line in f.read_text(encoding="utf-8").splitlines():
            m = HEAD.match(line)
            if m:
                if cur is not None:
                    blocks[cur] = "\n".join(buf).strip() + "\n"
                cur = (0, int(m.group(1))) if m.group(1) else (1, ord(m.group(2)))
                if cur in blocks:
                    raise SystemExit(f"duplicate section {line!r} in {f.name}")
                buf = [line]
            elif cur is not None:
                buf.append(line)
        if cur is not None:
            blocks[cur] = "\n".join(buf).strip() + "\n"
    return blocks


def assemble():
    blocks = collect()
    nums = [k[1] for k in blocks if k[0] == 0]
    missing = [n for n in range(1, 29) if n not in nums]
    front = (HERE / "FRONT.md").read_text(encoding="utf-8").strip() + "\n"
    toc = ["## 目錄", ""]
    for k in sorted(blocks):
        title = blocks[k].splitlines()[0][3:]
        toc.append("- " + re.sub(r"^(\d+)\.", r"\1\\.", title))
    body = [front, "\n".join(toc) + "\n"]
    if missing:
        body.append("> 本版缺少的章節(撰寫中):" + "、".join(map(str, missing)) + "\n")
    body += [blocks[k] for k in sorted(blocks)]
    md = "\n\n".join(body)
    (HERE / f"{NAME}.md").write_text(md, encoding="utf-8", newline="\n")
    return md, missing


CSS = """
@page { size: A4; margin: 16mm 14mm 16mm 14mm; }
body { font-family: "Microsoft JhengHei", "Noto Sans TC", "PingFang TC", sans-serif; font-size: 10.5pt; line-height: 1.55; color: #1a1a1a; }
h1 { font-size: 19pt; border-bottom: 2px solid #333; padding-bottom: 4px; }
h2 { font-size: 14.5pt; border-bottom: 1px solid #999; padding-bottom: 2px; margin-top: 22px; page-break-after: avoid; }
h3 { font-size: 12pt; margin-top: 14px; page-break-after: avoid; }
table { border-collapse: collapse; margin: 8px 0; font-size: 8.6pt; width: 100%; page-break-inside: auto; }
th, td { border: 1px solid #bbb; padding: 3px 5px; vertical-align: top; word-break: break-word; }
th { background: #eef1f5; }
tr { page-break-inside: avoid; }
img { max-width: 100%; max-height: 120mm; display: block; margin: 8px auto; page-break-inside: avoid; }
blockquote { border-left: 3px solid #7a8ca5; margin: 6px 0; padding: 2px 10px; color: #333; background: #f6f8fb; }
code { font-family: Consolas, monospace; font-size: 9pt; background: #f2f2f2; padding: 0 2px; }
pre { background: #f4f4f4; padding: 6px; font-size: 8.5pt; white-space: pre-wrap; }
.katex { font-size: 1.0em; }
"""

KATEX = """
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body,{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],throwOnError:false});"></script>
"""


LIST = re.compile(r"^( *)([-*+]|\d+\.) ")


def normalize_lists(md):
    """Python-Markdown needs a blank line before a list and 4-space nesting; the sections use 2-3 spaces."""
    out, prev_list, in_code = [], False, False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else LIST.match(line)
        if m:
            n = len(m.group(1))
            level = 0 if n == 0 else (1 if n <= 4 else 2 if n <= 8 else 3)
            line = " " * (4 * level) + line[n:]
            if out and out[-1].strip() and not prev_list:
                out.append("")
            prev_list = True
        elif line.strip() and not line.startswith(" "):
            prev_list = False
        out.append(line)
    return "\n".join(out)


def to_html(md):
    md = normalize_lists(md)
    # "[a, b](X05, ...)" is a CI followed by a parenthetical, not a link
    md = re.sub(r"\]\((?![A-Za-z][A-Za-z0-9+.-]*:|assets/|\.{0,2}/|#|[^)\s]+\.(?:md|png|pdf|csv|json)\))", "] (", md)
    stash = []

    def keep(m):
        stash.append(m.group(0))
        return f"MATHSTASH{len(stash) - 1}X"

    protected = re.sub(r"\$\$.+?\$\$|(?<![\\\w])\$[^$\n]+?\$", keep, md, flags=re.S)
    body = markdown.markdown(protected, extensions=["tables", "fenced_code", "sane_lists"])
    body = re.sub(r"MATHSTASH(\d+)X", lambda m: html.escape(stash[int(m.group(1))]), body)
    return f"<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'><title>{NAME}</title><style>{CSS}</style>{KATEX}</head><body>{body}</body></html>"


def to_pdf(html_path, pdf_path):
    edge = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    cmd = [str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=15000",
           f"--print-to-pdf={pdf_path}", html_path.as_uri()]
    subprocess.run(cmd, check=True, timeout=180, capture_output=True)


if __name__ == "__main__":
    md, missing = assemble()
    h = HERE / f"{NAME}.html"
    h.write_text(to_html(md), encoding="utf-8")
    print("markdown:", HERE / f"{NAME}.md", "| missing sections:", missing or "none")
    if "--no-pdf" not in sys.argv:
        pdf = HERE / f"{NAME}.pdf"
        to_pdf(h, pdf)
        print("pdf:", pdf, pdf.stat().st_size, "bytes")
