"""Markdown -> PDF (pypandoc + XeLaTeX, Traditional Chinese). Run from the overnight root."""
import shutil
import subprocess
import sys
from pathlib import Path

import pypandoc

SYMBOLS = {"−": "-", "≈": "\\approx", "∈": "\\in", "≤": "\\leq", "≥": "\\geq", "→": "\\to", "×": "\\times",
           "±": "\\pm", "λ": "\\lambda", "σ": "\\sigma", "Δ": "\\Delta", "β": "\\beta", "τ": "\\tau",
           "√": "\\surd", "·": "\\cdot", "∥": "\\parallel", "←": "\\leftarrow", "°": "^{\\circ}", "ĝ": "\\hat{g}", "ᵀ": "^{\\top}", "ℓ": "\\ell", "∎": "\\blacksquare", "∝": "\\propto"}
src = Path(sys.argv[1]).resolve()
root = src.parent
build = root / "_build"
build.mkdir(exist_ok=True)
tex = pypandoc.convert_file(str(src), "latex", format="markdown+tex_math_dollars+pipe_tables+lists_without_preceding_blankline",
                            extra_args=["--standalone", "-V", "CJKmainfont=Microsoft JhengHei",
                                        "-V", "mainfont=Microsoft JhengHei", "-V", "geometry:margin=1.9cm",
                                        "-V", "fontsize=10pt", "-V", "colorlinks=true"])
import re
tex = re.sub(r"(\w)\u0304", r"\\ensuremath{\\bar{\1}}", re.sub(r"(\w)\u0302", r"\\ensuremath{\\hat{\1}}", tex))
tex = tex.replace("\r\n", "\n").replace("\\makesavenoteenv{longtable}", "")
pre = "\\usepackage{newunicodechar}\n\\setlength{\\emergencystretch}{4em}\n" + "".join(
    f"\\newunicodechar{{{k}}}{{\\ensuremath{{{v}}}}}\n" for k, v in SYMBOLS.items())
tex = tex.replace("\\begin{document}", pre + "\\begin{document}", 1)
name = src.stem
(build / f"{name}.tex").write_text(tex, encoding="utf-8", newline="\n")
for _ in range(2):
    run = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={build}",
                          str(build / f"{name}.tex")], cwd=root, capture_output=True, text=True,
                         encoding="utf-8", errors="replace")
log = (build / f"{name}.log").read_text(encoding="utf-8", errors="replace")
errors = [line for line in log.splitlines() if line.startswith("!")]
missing = sorted({line.split("Missing character: There is no ")[1][:1] for line in log.splitlines()
                  if "Missing character" in line})
if (build / f"{name}.pdf").exists():
    shutil.copy(build / f"{name}.pdf", root / f"{name}.pdf")
print(f"exit={run.returncode} errors={errors[:3]} missing={missing}")
