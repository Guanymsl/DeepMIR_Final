"""Blank the /Creator and /Producer strings (headless-browser user agent) of a PDF in place.
Same-length replacement keeps xref offsets valid.  usage: python strip_meta.py FILE.pdf"""
import sys
p = sys.argv[1]; b = bytearray(open(p, "rb").read())
for key in (b"/Creator (", b"/Producer ("):
    i = b.find(key)
    if i < 0:
        continue
    j = k = i + len(key)
    while not (b[k] == 0x29 and b[k - 1] != 0x5C):   # ')' not preceded by '\'
        k += 1
    b[j:k] = b" " * (k - j)
open(p, "wb").write(bytes(b)); print("stripped", p)
