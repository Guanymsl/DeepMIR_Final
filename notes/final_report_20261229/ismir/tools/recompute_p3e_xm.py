"""Recompute every P3E and XM number used in report_ismir.tex from the archived JSON files.

Usage: python -I -X utf8 tools/recompute_p3e_xm.py data > data/RECOMPUTED.txt
Reads data/p3e/p3e_test_stats_s4{2,3,4}.json, data/xm/xm_eps_verdict.json and data/card/card_stats_ws3_s42.json. Writes nothing.
"""
import json, math, sys
from pathlib import Path

D = Path(sys.argv[1])
SEEDS, ARMS = (42, 43, 44), ("R0", "R1", "R2", "R3")
OWN = {"R0": "R0", "R1": "R1", "R2": "R2", "R3": "z_ab"}  # the metric each arm was trained on
P = {s: json.loads((D / f"p3e/p3e_test_stats_s{s}.json").read_text("utf8"))["comparisons"] for s in SEEDS}


def get(s, arm, w, ref, m):
    c = P[s][f"{arm}e_{w}_u200__vs__{ref}"]
    e = c["fad_delta"] if m == "fad" else c[m]
    mean = e.get("diff", e.get("mean")) if m == "fad" else e["mean"]
    if m == "fad":
        mean = c["fad_delta_point"]
    lo, hi = e["ci95"]
    return mean, lo, hi


def excl(t):
    return t[1] > 0 or t[2] < 0


def gate(s, arm, w):
    c, f, k = (get(s, arm, w, "B0", m) for m in ("clap", "fad", "kl_passt"))
    failed = [n for n, bad in (("C", c[1] < -0.01), ("F", f[2] > 0.50), ("K", k[2] > 0.05)) if bad]
    imp = c[1] > 0 or f[2] < 0 or k[2] < 0
    lab = "FAIL" if failed else ("PASS" if imp else "NONINF")
    j = P[s][f"{arm}e_{w}_u200__vs__B0"]["gq"]["gq"]
    assert lab == j, (s, arm, w, lab, j)
    return lab, failed


print("== 1. Per record vs Base (point [95% CI]); * = CI excludes 0")
for w in ("ema", "raw"):
    for arm in ARMS:
        for s in SEEDS:
            row = []
            for m in ("m3", "clap", "fad", "kl_passt", "centroid_hz", "pq", "ce", "z_ab"):
                t = get(s, arm, w, "B0", m)
                d = 1 if m == "centroid_hz" else 4
                row.append(f"{m} {t[0]:+.{d}f} [{t[1]:+.{d}f},{t[2]:+.{d}f}]{'*' if excl(t) else ''}")
            print(f"{w} {arm} s{s} {gate(s, arm, w)[0]:6s} {''.join(gate(s, arm, w)[1]) or '-':3s} | " + " | ".join(row))

print("\n== 2. Mean and range over seeds vs Base; n* = seeds whose CI excludes 0")
for w in ("ema", "raw"):
    for arm in ARMS:
        for m in ("m3", "clap", "fad", "kl_passt", "centroid_hz", "pq", "ce", "z_ab"):
            t = [get(s, arm, w, "B0", m) for s in SEEDS]
            v = [x[0] for x in t]
            d = 1 if m == "centroid_hz" else 4
            print(f"{w} {arm} {m:12s} mean {sum(v)/3:+.{d}f} range {min(v):+.{d}f}..{max(v):+.{d}f} n*={sum(map(excl, t))}")

print("\n== 3. Counts")
for w in ("ema", "raw"):
    lab = [gate(s, a, w)[0] for a in ARMS for s in SEEDS]
    fail = [f for a in ARMS for s in SEEDS for f in gate(s, a, w)[1]]
    fad = [get(s, a, w, "B0", "fad") for a in ARMS for s in SEEDS]
    own = [get(s, a, w, "B0", OWN[a]) for a in ARMS for s in SEEDS]
    m3 = [get(s, a, w, "B0", "m3") for a in ARMS for s in SEEDS]
    print(f"{w}: labels {dict((x, lab.count(x)) for x in ('PASS', 'NONINF', 'FAIL'))}; bounds kept {12 - lab.count('FAIL')}/12; "
          f"failed bounds {dict((x, fail.count(x)) for x in 'CFK')}; FAD point worse {sum(t[0] > 0 for t in fad)}/12, "
          f"CI excludes 0 (worse) {sum(t[1] > 0 for t in fad)}/12; own reward up with CI>0 {sum(t[1] > 0 for t in own)}/12; "
          f"M3 up with CI>0 {sum(t[1] > 0 for t in m3)}/12")
m = {w: sum(get(s, a, w, "B0", "m3")[0] for a in ARMS for s in SEEDS) / 12 for w in ("ema", "raw")}
r = [get(s, a, "ema", "B0", "m3")[0] / get(s, a, "raw", "B0", "m3")[0] for a in ARMS for s in SEEDS]
print(f"M3 gain EMA/raw: mean of 12 {m['ema']:.4f}/{m['raw']:.4f} = {m['ema']/m['raw']:.3f}; per record {min(r):.3f}..{max(r):.3f}")

print("\n== 4. Arm vs R0 at EMA u200 (replicated = same sign in 3 seeds and seed-42 CI excludes 0)")
print("(the archived files hold no raw-vs-raw arm contrast, so none is reported)")
for arm in ("R1", "R2", "R3"):
    for mm in ("m3", "ce", "pq", "z_ab", "centroid_hz", "clap", "kl_passt", "fad"):
        t = [get(s, arm, "ema", "R0e_ema_u200", mm) for s in SEEDS]
        v = [x[0] for x in t]
        same = all(x > 0 for x in v) or all(x < 0 for x in v)
        d = 1 if mm == "centroid_hz" else 4
        print(f"ema {arm}-R0 {mm:12s} " + " ".join(f"{x[0]:+.{d}f}[{x[1]:+.{d}f},{x[2]:+.{d}f}]{'*' if excl(x) else ''}" for x in t)
              + f" mean {sum(v)/3:+.{d}f} n*={sum(map(excl, t))} replicated={same and excl(t[0])}")

print("\n== 5. XM: DDPO with beta 9.03e-4 vs the formal same-seed run with beta 0.04")
X = json.loads((D / "xm/xm_eps_verdict.json").read_text("utf8"))
for s in SEEDS:
    e = X["seeds"][str(s)]
    m, f = e["measured"], X["formal_check"][str(s)]
    rho = m["R"] / (m["Phi"] / 0.980)
    assert abs(rho - m["rho"]) < 1e-9 and abs(m["R"] - (m["d"] / m["d_n"]) ** 2) < 1e-9
    low = rho - 0.016
    print(f"s{s} d {m['d']:.3f} R {m['R']:.4f} Phi {m['Phi']:.4f} rho {rho:.4f} f10 {m['f10']:.4f} {e['category']} | formal d {f['d']:.3f} "
          f"R {f['R']:.4f} Phi {f['Phi']:.4f} rho {f['rho']:.4f} f10 {f['f10']:.4f} | d2 ratio {m['R']/f['R']:.3f} Phi ratio {m['Phi']/f['Phi']:.3f} "
          f"| rho-.016 = {low:.4f} still >= 1.20: {low >= 1.20} | d in [19.5,21.9]: {19.5 <= m['d'] <= 21.9}")
print("verdict", json.dumps(X["verdict"], ensure_ascii=False))
print(f"beta ratio .04/{X['seeds']['42']['measured']['kl_beta']} = {0.04 / X['seeds']['42']['measured']['kl_beta']:.1f}")


# ---- LaTeX generated from the same values, so nothing is typed by hand ----
def sg(x, d):
    r = f"{x:+.{d}f}"
    return "$0$" if float(r) == 0 and d == 0 else f"${r}$"


def flag(s, a, w):
    lab, failed = gate(s, a, w)
    return {"PASS": "P", "NONINF": "N"}.get(lab) or r"$\times$" + "".join(failed)


print("\n== 6. LaTeX")
print("%TABLE")
for w, h in (("ema", "EMA (primary)"), ("raw", "Raw (secondary)")):
    print(r"\multicolumn{7}{l}{\emph{" + h + r"}}\\")
    for a in ARMS:
        c = [a]
        for mm, d in (("m3", 2), ("fad", 2), ("centroid_hz", 0)):
            v = [get(s, a, w, "B0", mm)[0] for s in SEEDS]
            c.append(f"{sg(min(v), d)} to {sg(max(v), d)}")
        print(" & ".join(c + [flag(s, a, w) for s in SEEDS]) + r"\\")
print("%FIG")
mk = {"R0": "*", "R1": "square*", "R2": "triangle*", "R3": "diamond*"}
for w in ("ema", "raw"):
    for a in ARMS:
        pts = " ".join(f"({get(s, a, w, 'B0', 'm3')[0]:.3f},{get(s, a, w, 'B0', 'fad')[2]:.3f})" for s in SEEDS)
        fill = f"p3e{a}" if w == "ema" else "white"
        extra = "" if w == "ema" else ",forget plot"
        print(rf"\addplot[only marks,mark={mk[a]},mark size=1.7pt,draw=p3e{a},mark options={{fill={fill}}}{extra}] coordinates {{{pts}}};")
x = " ".join(f"({get(s, a, w, 'B0', 'm3')[0]:.3f},{get(s, a, w, 'B0', 'fad')[2]:.3f})" for w in ("ema", "raw") for a in ARMS for s in SEEDS
             if gate(s, a, w)[1] and "F" not in gate(s, a, w)[1])
print(rf"\addplot[only marks,mark=x,mark size=3pt,thick,black,forget plot] coordinates {{{x}}};")
print("%APPENDIX")
for w, h in (("ema", "EMA (primary)"), ("raw", "Raw (secondary)")):
    print(r"\multicolumn{8}{l}{\emph{" + h + r"}}\\")
    for a in ARMS:
        for s in SEEDS:
            c = [f"{a}, s{s}"]
            for mm, d in (("m3", 3), ("pq", 3), ("clap", 4), ("fad", 2), ("kl_passt", 3), ("centroid_hz", 0)):
                m, lo, hi = get(s, a, w, "B0", mm)
                c.append(f"${m:+.{d}f}$ $[{lo:+.{d}f}, {hi:+.{d}f}]$")
            print(" & ".join(c + [flag(s, a, w)]) + r"\\")
print("%END")

print("\n== 7. Test-card check: the same two EMA u200 seed-42 checkpoints, generated and scored on a second card against that card's own Base")
C = json.loads((D / "card/card_stats_ws3_s42.json").read_text("utf8"))
print("second card:", C["gpu"], "records:", C["records"], "notes:", C["notes"])


def cget(rec, ref, m):
    c = C["comparisons"][f"{rec}__vs__{ref}"]
    e = c["fad_delta"] if m == "fad" else c[m]
    return c["fad_delta_point"] if m == "fad" else e["mean"], *e["ci95"]


def fmt(t, m):
    d = 1 if m == "centroid_hz" else 4
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f},{t[2]:+.{d}f}]{'*' if excl(t) else ' '}"


shift = {}
for a in ("R0", "R1"):
    c, f, k = (cget(a + "w", "B0w", m) for m in ("clap", "fad", "kl_passt"))
    bad = c[1] < -0.01 or f[2] > 0.50 or k[2] > 0.05
    lab = "FAIL" if bad else ("PASS" if c[1] > 0 or f[2] < 0 or k[2] < 0 else "NONINF")
    assert lab == C["comparisons"][f"{a}w__vs__B0w"]["gq"]["gq"]
    print(f"{a}: GQ 5090 {gate(42, a, 'ema')[0]} | second card {lab}")
    for m in ("m3", "clap", "fad", "kl_passt", "centroid_hz", "pq", "ce", "z_ab"):
        x, y = get(42, a, "ema", "B0", m), cget(a + "w", "B0w", m)
        print(f"  {m:12s} 5090 {fmt(x, m)} | second card {fmt(y, m)} | shift of point {y[0]-x[0]:+.4f}, lower {y[1]-x[1]:+.4f}, upper {y[2]-x[2]:+.4f}")
        shift[a, m] = (y[1] - x[1], y[2] - x[2])
print("R1-R0:")
for m in ("m3", "pq", "ce", "z_ab", "centroid_hz", "clap", "kl_passt", "fad"):
    print(f"  {m:12s} 5090 {fmt(get(42, 'R1', 'ema', 'R0e_ema_u200', m), m)} | second card {fmt(cget('R1w', 'R0w', m), m)}")
print("Failed EMA bounds and their margin, next to the largest |shift| of the same bound between the two cards")
mv = {"C": max(abs(shift[a, "clap"][0]) for a in ("R0", "R1")), "F": max(abs(shift[a, "fad"][1]) for a in ("R0", "R1")),
      "K": max(abs(shift[a, "kl_passt"][1]) for a in ("R0", "R1"))}
print("  largest shift:", {k: round(v, 4) for k, v in mv.items()})
for a in ARMS:
    for s in SEEDS:
        for b in gate(s, a, "ema")[1]:
            t = get(s, a, "ema", "B0", {"C": "clap", "F": "fad", "K": "kl_passt"}[b])
            print(f"  {a} s{s} {b}: " + (f"lower {t[1]:+.4f} vs -0.01, short by {-0.01 - t[1]:.4f}" if b == "C" else
                  f"upper {t[2]:+.4f} vs {0.5 if b == 'F' else 0.05}, over by {t[2] - (0.5 if b == 'F' else 0.05):.4f}"))
