"""Write report_ismir_anon.tex: report_ismir.tex with author names, student IDs and e-mails replaced (public repository).
Usage (from ismir/): python -I -X utf8 tools/make_anon.py
"""
import re, sys
from pathlib import Path
t = Path("report_ismir.tex").read_text("utf8")
m = re.search(r"\\threeauthors\n(?:  \{.*\n){3}", t)
a = re.findall(r"\{([^{}()]+) \((B\d+)\)\}", m.group(0)); assert len(a) == 3
for i, (name, sid) in enumerate(a, 1): t = t.replace(name, f"Author {i}").replace(sid, f"ID {i}")
t, n = re.subn(r"\\def\\authorname\{.*\}", r"\\def\\authorname{Authors}", t); assert n == 1
left = [w for name, sid in a for w in [sid, *re.split(r"[ -]", name)] if len(w) > 3 and re.search(rf"\b{re.escape(w)}\b", t)]
if left or re.search(r"\bB\d{8}\b", t): sys.exit(f"still in text: {left}")
Path("report_ismir_anon.tex").write_text(t, "utf8", newline="\n"); print("ok")
