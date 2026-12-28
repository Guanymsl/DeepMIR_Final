"""Assemble the milestone Markdown files into one HTML (MathJax) and print it to PDF with headless Chrome.
usage: python build_pdf.py MILESTONE_DIR OUT.pdf TITLE_STAMP"""
import base64, html, re, subprocess, sys, tempfile
from pathlib import Path
import markdown
D, OUT, STAMP = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
PARTS = [("Part I · Executive Summary", "EXECUTIVE_SUMMARY.md"), ("Part I · 方法演進", "METHOD_EVOLUTION.md"),
         ("Part II · 研究歷史", "RESEARCH_TIMELINE.md"), ("Part III · 方法與數學", "METHODS.md"),
         ("Part IV · 實驗結果", "BENCHMARK.md"), ("Part IV · 負面結果", "NEGATIVE_RESULTS.md"),
         ("Part V · 文獻與貢獻", "LITERATURE.md"), ("Part VI · Reproducibility", "REPRODUCIBILITY.md")]
MATH = re.compile(r"(\$\$.+?\$\$|\\\[.+?\\\]|(?<![\\$])\$(?!\s)[^$\n]+?(?<!\s)\$)", re.S)


LIST = re.compile(r"^(\s*)([-*]|\d+\.)\s")


def fix_lists(text):
    """python-markdown needs a blank line before a list and 4-space nesting; the docs use GitHub style."""
    out, prev = [], ""
    for line in text.split("\n"):
        m = LIST.match(line)
        if m:
            ind = len(m.group(1))
            if 0 < ind < 4:
                line = "    " + line.lstrip()
            if prev.strip() and not LIST.match(prev) and not prev.startswith("    "):
                out.append("")
        out.append(line); prev = line
    return "\n".join(out)


def conv(text, base):
    text = fix_lists(text)
    store = []
    def keep(m):
        store.append(m.group(0)); return f"\u0000M{len(store)-1}\u0000"
    text = MATH.sub(keep, text)
    codes = []
    def keepc(m):
        codes.append(m.group(0)); return f"\u0001C{len(codes)-1}\u0001"
    text = re.sub(r"`[^`\n]+`", keepc, text)
    text = re.sub(r"\[(?=[\s+\-\u2212\d\[])", r"\\[", text)   # CI brackets like [-0.2, -0.1](0/7) are not links
    text = re.sub("\u0001C(\\d+)\u0001", lambda m: codes[int(m.group(1))], text)
    h = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
    h = re.sub("\u0000M(\\d+)\u0000", lambda m: html.escape(store[int(m.group(1))], quote=False), h)
    def img(m):
        p = (base / m.group(1)).resolve()
        if p.exists():
            return f'src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"'
        return m.group(0)
    return re.sub(r'src="([^"]+\.png)"', img, h)


body, toc = [], []
for i, (title, f) in enumerate(PARTS):
    p = D / f
    if not p.exists():
        continue
    toc.append(f'<li><a href="#p{i}">{title}</a></li>')
    body.append(f'<section id="p{i}" class="part"><div class="partlabel">{title}</div>{conv(p.read_text(encoding="utf-8"), D)}</section>')
CSS = """
@page { size: A4; margin: 16mm 15mm 18mm 15mm; }
body { font-family: 'Microsoft JhengHei', Arial, sans-serif; color: #173042; font-size: 10.2pt; line-height: 1.55; }
h1 { font-size: 19pt; color: #0f4c52; margin: 0.2em 0 0.4em; } h2 { font-size: 14pt; color: #126e75; margin-top: 1.2em; border-bottom: 1px solid #d9e2ea; }
h3 { font-size: 11.5pt; margin-top: 1em; } table { border-collapse: collapse; margin: 0.6em 0; font-size: 8.6pt; width: 100%; page-break-inside: auto; }
th, td { border-bottom: 1px solid #d9e2ea; padding: 3px 5px; text-align: left; vertical-align: top; } th { background: #eef4f6; }
tr { page-break-inside: avoid; } code { font-family: Consolas, monospace; font-size: 8.6pt; background: #f2f5f7; padding: 0 2px; word-break: break-all; }
pre { background: #f2f5f7; padding: 6px; font-size: 8pt; white-space: pre-wrap; } blockquote { border-left: 3px solid #126e75; margin: 0.5em 0; padding: 0.2em 0.8em; color: #40596b; background: #f5f9fa; }
img { max-width: 100%; } .part { page-break-before: always; } .partlabel { color: #8a99a6; font-size: 9pt; letter-spacing: 0.05em; }
.cover { text-align: left; padding-top: 30mm; } .cover h1 { font-size: 24pt; } .muted { color: #536975; }
"""
cover = (f'<div class="cover"><div class="muted">DeepMIR 期末專題 · 研究里程碑 · {html.escape(STAMP)}</div>'
         '<h1>固定 ACE-Step 下的 Temporal Credit Diffusion RL</h1><h2 style="border:0">研究里程碑報告:2026-12-10 → 2026-12-15</h2>'
         '<p class="muted">繁體中文，保留英文術語。前段(Part I)是重點摘要;後段是完整技術細節，供研究者與 AI 獨立審查。'
         '所有數字皆來自真實 GPU 訓練與評估(REAL),TOY 模擬另行標示。尚未完成的項目標為 Pending,不補造數據。</p>'
         f'<h3>目錄</h3><ol>{"".join(toc)}</ol></div>')
doc = (f'<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><title>RESEARCH_MILESTONE 2026-12-10 to 2026-12-15</title><style>{CSS}</style>'
       '<script>window.MathJax={tex:{inlineMath:[["$","$"]],displayMath:[["$$","$$"],["\\\\[","\\\\]"]]},svg:{fontCache:"global"}};</script>'
       '<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script></head><body>'
       + cover + "".join(body) + "</body></html>")
tmp = Path(tempfile.gettempdir()) / "milestone_build.html"
tmp.write_text(doc, encoding="utf-8")
chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=60000",
                "--run-all-compositor-stages-before-draw", f"--print-to-pdf={OUT}", tmp.as_uri()], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
md = [f"# RESEARCH_MILESTONE 2026-12-10 → 2026-12-15({STAMP})\n\n合併自本資料夾各文件，順序同 PDF。圖片路徑相對本資料夾。\n"]
for title, f in PARTS:
    p = D / f
    if p.exists():
        md.append(f"\n\n---\n\n<!-- {title} · {f} -->\n\n" + p.read_text(encoding="utf-8"))
(D / "RESEARCH_MILESTONE.md").write_text("".join(md), encoding="utf-8", newline="\n")
import subprocess as _sp, sys as _sys
_sp.run([_sys.executable, str(Path(__file__).with_name("strip_meta.py")), str(OUT)], check=True)
print("pdf", OUT, OUT.stat().st_size)
