"""Write NUMBERS_SOURCE.md: main result numbers (test100, P3E, v1, dose, XM, test card, wave-29 pilots and probe) -> file, key, value.
Values are read from the data files; each printed form is checked against report_ismir.tex.
Usage (from ismir/): python -I -X utf8 tools/make_numbers_source.py . <math_analysis_dir>
(the math notes of branch codex/math-analysis; the older copy on this branch lacks some of the quoted lines)
"""
import json, re, sys
from pathlib import Path
I, M = Path(sys.argv[1]), Path(sys.argv[2])
tex = next(p for p in (I / "report_ismir.tex", I / "report_ismir_anon.tex") if p.exists()).read_text("utf8")
J = lambda p: json.loads((I / p).read_text("utf8"))
P = {s: J(f"data/p3e/p3e_test_stats_s{s}.json")["comparisons"] for s in (42, 43, 44)}
C = J("data/card/card_stats_ws3_s42_4runs.json")["comparisons"]
X = J("data/xm/xm_eps_verdict.json")
SEEDS, ARMS = (42, 43, 44), ("R0", "R1", "R2", "R3")
pf = lambda s: f"data/p3e/p3e_test_stats_s{s}.json"
cf, xf = "data/card/card_stats_ws3_s42_4runs.json", "data/xm/xm_eps_verdict.json"
rows, missing = [], []
def add(where, shown, file, key, value, check=None):
    for c in ([shown] if check is None else check):
        if c not in tex: missing.append((where, c))
    v = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    rows.append(f"| {where} | {shown} | `{file}` | `{key}` | {v} |")
def head(t): rows.extend(["", f"## {t}", "", "| Where | Printed | File | Key | Value |", "|---|---|---|---|---|"])
def get(c, m): return (c["fad_delta_point"], c["fad_delta"]["ci95"]) if m == "fad" else (c[m]["mean"], c[m]["ci95"])
def bounds(c): return {"C": get(c, "clap")[1][0] >= -.01, "F": get(c, "fad")[1][1] <= .5, "K": get(c, "kl_passt")[1][1] <= .05}
def flag(c):
    b = bounds(c); ok = all(b.values()); assert ok == c["gq"]["noninferior"], "bounds disagree with gq.noninferior"
    return {"PASS": "P", "NONINF": "N"}[c["gq"]["gq"]] if ok else r"$\times$" + "".join(k for k in "CFK" if not b[k])

head("Table tab:p3e, Table tab:p3e_full, Fig. panels2(c): one block per run")
fmt = {"m3": "+.3f", "pq": "+.3f", "clap": "+.4f", "fad": "+.2f", "kl_passt": "+.3f", "centroid_hz": "+.0f"}
for pick in ("ema", "raw"):
    for a in ARMS:
        for s in SEEDS:
            k = f"{a}e_{pick}_u200__vs__B0"; c = P[s][k]
            for m, f in fmt.items():
                p, ci = get(c, m); shown = f"${p:{f}}$ $[{ci[0]:{f}}, {ci[1]:{f}}]$"
                key = f"comparisons.{k}." + ("fad_delta_point / fad_delta.ci95" if m == "fad" else f"{m}.mean / .ci95")
                add(f"tab:p3e_full {a} {pick} s{s} {m}", shown, pf(s), key, [p, *ci])
            pt = f"({get(c,'m3')[0]:.3f},{get(c,'fad')[1][1]:.3f})"
            add(f"Fig. 3(c) {a} {pick} s{s}", pt, pf(s), f"comparisons.{k}.m3.mean ; fad_delta.ci95[1]", [get(c, "m3")[0], get(c, "fad")[1][1]])
            add(f"gate {a} {pick} s{s}", flag(c), pf(s), f"comparisons.{k}.gq", c["gq"])

head("Section 5.3 text: counts over the 24 runs")
def count(pick, f): return sum(bool(f(P[s][f"{a}e_{pick}_u200__vs__B0"], a)) for a in ARMS for s in SEEDS)
own = {"R0": "R0", "R1": "R1", "R2": "R2", "R3": "z_ab"}
keep = lambda c, a: c["gq"]["noninferior"]
allp = "data/p3e/p3e_test_stats_s{42,43,44}.json"
n = {p: count(p, keep) for p in ("ema", "raw")}
add("EMA keeps bounds", f"{n['ema']} of 12", allp, "count comparisons.R*e_ema_u200__vs__B0.gq.noninferior", n["ema"], [f"in {n['ema']} of 12 runs"])
add("raw keeps bounds", f"{n['raw']} of 12", allp, "count comparisons.R*e_raw_u200__vs__B0.gq.noninferior", n["raw"], [f"in {n['raw']} of 12 runs"])
v = count("ema", lambda c, a: c["gq"]["gq"] == "NONINF"); add("EMA NONINF", f"{v} of these are NONINF", allp, "count gq.gq == NONINF (EMA)", v)
v = count("raw", lambda c, a: not bounds(c)["F"]); add("raw FAD bound fails", f"fail FAD in the other {v}", allp, "count fad_delta.ci95[1] > 0.5 (raw)", v)
v = sum(count(p, lambda c, a: c["fad_delta_point"] > 0) for p in n); add("FAD point worse", f"worse than Base in all {v}", allp, "count fad_delta_point > 0", v)
v = sum(count(p, lambda c, a: c["m3"]["ci95"][0] > 0 and c[own[a]]["ci95"][0] > 0) for p in n)
add("M3 and own reward CI > 0", f"all {v} evaluations", allp, "count m3.ci95[0] > 0 and own reward (R0, R1, R2, z_ab for R3).ci95[0] > 0", v)
g = {p: sum(P[s][f"{a}e_{p}_u200__vs__B0"]["m3"]["mean"] for a in ARMS for s in SEEDS) / 12 for p in n}
add("EMA / raw M3 gain", f"{g['ema']/g['raw']:.2f} of raw", allp, "mean m3.mean (EMA) / mean m3.mean (raw)", g["ema"] / g["raw"])
lo = P[44]["R2e_ema_u200__vs__B0"]["clap"]["ci95"][0]; add("single PASS (R2 s44)", f"${lo:+.4f}$", pf(44), "comparisons.R2e_ema_u200__vs__B0.clap.ci95[0]", lo)
for a in ("R0", "R1"):
    v = sum(P[s][f"{a}e_ema_u200__vs__B0"]["gq"]["noninferior"] for s in SEEDS)
    add(f"{a} EMA keeps bounds", f"{v} of 3", allp, f"count comparisons.{a}e_ema_u200__vs__B0.gq.noninferior", v)
k = "R1e_ema_u200__vs__R0e_ema_u200"
v = [P[s][k]["centroid_hz"]["mean"] for s in SEEDS]; add("R1-R0 centroid", "/".join(f"${x:+.0f}$" for x in v), allp, f"comparisons.{k}.centroid_hz.mean", v)
v = [P[s][k]["m3"]["mean"] for s in SEEDS]; add("R1-R0 M3", "/".join(f"${x:+.3f}$" for x in v), allp, f"comparisons.{k}.m3.mean", v)
ci = {m: [get(P[s][k], m)[1] for s in SEEDS] for m in ("clap", "fad", "kl_passt")}
assert all(a < 0 < b for x in ci.values() for a, b in x)
pq = [[P[s][k]["pq"]["mean"], *P[s][k]["pq"]["ci95"]] for s in SEEDS]
assert all(x[0] > 0 for x in pq) and [x[1] > 0 for x in pq] == [True, True, False]
assert all(P[s][k]["m3"]["ci95"][1] < 0 < P[s][k]["centroid_hz"]["ci95"][0] for s in SEEDS)
rows.append(f"| R1-R0 PQ: higher in 3 seeds, CI includes 0 at s44 | text only | `{allp}` | `comparisons.{k}.pq` | {json.dumps(pq)} |")
rows.append(f"| CLAP, FAD, KL unresolved | all CIs include 0 | `{allp}` | `comparisons.{k}.*.ci95` | {json.dumps(ci)} |")

head("Table 1, row R1 (EMA u200, seed 42)")
for m, f in (("m3", "+.3f"), ("clap", "+.3f"), ("fad", "+.2f"), ("kl_passt", "+.3f"), ("centroid_hz", "+.0f")):
    p, c = get(P[42]["R1e_ema_u200__vs__B0"], m); star = "^{*}" if c[0] > 0 or c[1] < 0 else ""
    add(f"R1 {m}", f"${p:{f}}{star}$", pf(42), f"comparisons.R1e_ema_u200__vs__B0.{m}", [p, *c])

head("Test-card check (Table tab:card and text)")
shift = {}
for a in ("R0", "R1"):
    for gpu, d, k, file in (("5090", P[42], f"{a}e_ema_u200__vs__B0", pf(42)), ("5070 Ti", C, f"{a}w__vs__B0w", cf)):
        c = d[k]
        for m, i, f in (("clap", 0, "+.4f"), ("fad", 1, "+.3f"), ("kl_passt", 1, "+.3f")):
            v = get(c, m)[1][i]; shift.setdefault((a, m), []).append(v); add(f"{a} {gpu} {m} bound", f"${v:{f}}$", file, f"comparisons.{k}.{m} CI bound [{i}]", v)
        for m, f in (("m3", "+.3f"), ("centroid_hz", "+.0f")): add(f"{a} {gpu} {m}", f"${get(c,m)[0]:{f}}$", file, f"comparisons.{k}.{m}.mean", get(c, m)[0])
        add(f"{a} {gpu} gate", c["gq"]["gq"], file, f"comparisons.{k}.gq.gq", c["gq"]["gq"])
for gpu, d, k, file in (("5090", P[42], "R1e_ema_u200__vs__R0e_ema_u200", pf(42)), ("5070 Ti", C, "R1w__vs__R0w", cf)):
    p, c = get(d[k], "m3"); add(f"R1-R0 M3 {gpu}", f"${p:+.3f}$ $[{c[0]:+.3f}, {c[1]:+.3f}]$", file, f"comparisons.{k}.m3", [p, *c])
    v = d[k]["centroid_hz"]["mean"]; add(f"R1-R0 centroid {gpu}", f"${v:+.0f}$", file, f"comparisons.{k}.centroid_hz.mean", v)
v = max(abs(x - y) for (a, m), (x, y) in shift.items() if m == "kl_passt"); add("largest KL bound shift", f"{v:.3f}", pf(42) + " , " + cf, "max |difference of kl_passt.ci95[1]|, R0 and R1", v, [f"moved by up to {v:.3f}"])
miss = [x for s in SEEDS for a in ARMS for c in [P[s][f"{a}e_ema_u200__vs__B0"]] for x in (-.01 - get(c, "clap")[1][0], get(c, "fad")[1][1] - .5, get(c, "kl_passt")[1][1] - .05) if x > 0]
add("largest EMA bound miss", f"at most {max(miss):.3f}", allp, "max excess over a gate bound, EMA runs", max(miss))

head("Table 1 and text: DDPO and NFT on test100, three seeds (`W28B_STATS_ALG`)")
W, wf = J("data/w28b/stats_alg.json"), "data/w28b/stats_alg.json"
T1 = {"DDPO s42": "B1", "DDPO s43": "D_s43", "DDPO s44": "D_s44", "NFT 1e-4 s42": "B2", "NFT 1e-4 s43": "N_s43", "NFT 1e-4 s44": "N_s44", "NFT c_ref=1 s42": "B3"}
star = lambda c: "^{*}" if c[0] > 0 or c[1] < 0 else ""
texrow = {}
for name, a in T1.items():
    k = f"{a}__vs__B0"; c = W["comparisons"][k]; cells = []
    for m, f in (("m3", "+.3f"), ("clap", "+.3f"), ("fad", "+.2f"), ("kl_passt", "+.3f"), ("centroid_hz", "+.0f")):
        v, ci = get(c, m); shown = f"${v:{f}}{star(ci)}$"; cells.append(shown)
        add(f"tab:objective {name} {m}", shown, wf, f"comparisons.{k}.{m}", [v, *ci])
    row = " & ".join(cells)
    if row not in tex: missing.append((name, row))
    assert c["gq"]["gq"] == "FAIL"; add(f"{name} gate", "FAIL", wf, f"comparisons.{k}.gq.gq", c["gq"]["gq"], [])
B = lambda a, m, i: get(W["comparisons"][f"{a}__vs__B0"], m)[1][i]
D3, N3 = ("B1", "D_s43", "D_s44"), ("B2", "N_s43", "N_s44")
v = [B(a, "clap", 0) for a in D3]; add("DDPO CLAP lower bounds", ", ".join(f"${x:+.4f}$" for x in v), wf, "comparisons.{B1,D_s43,D_s44}__vs__B0.clap.ci95[0]", v)
v = [B(a, "kl_passt", 1) for a in D3]; add("DDPO KL upper bounds s42, s43", ", ".join(f"${x:+.3f}$" for x in v[:2]), wf, "comparisons.{B1,D_s43}__vs__B0.kl_passt.ci95[1]", v); assert v[2] <= .05
v = [B(a, "fad", 1) for a in D3]; add("DDPO FAD upper bound s43", f"${v[1]:+.2f}$", wf, "comparisons.D_s43__vs__B0.fad_delta.ci95[1]", v); assert v[0] <= .5 and v[2] <= .5
pr = ("B2__vs__B1", "N_s43__vs__D_s43", "N_s44__vs__D_s44")
for m, f in (("m3", "+.3f"), ("fad", "+.2f")):
    v = [get(W["comparisons"][k], m) for k in pr]; assert all(x[1][0] > 0 for x in v)
    add(f"NFT minus DDPO, {m}", "/".join(f"${x[0]:{f}}$" for x in v), wf, "comparisons.{B2__vs__B1,N_s43__vs__D_s43,N_s44__vs__D_s44}." + m, v)
R3 = W["replication"]
for a, m, want in (("nft", "m3", False), ("nft", "clap", True), ("nft", "fad", True), ("nft", "kl_passt", True), ("nft", "centroid_hz", True), ("ddpo", "clap", True), ("ddpo", "m3", False), ("ddpo", "fad", False), ("ddpo", "kl_passt", False)):
    ks = N3 if a == "nft" else D3; g3 = [get(W["comparisons"][f"{x}__vs__B0"], m) for x in ks]
    rep = len({x[0] > 0 for x in g3}) == 1 and (g3[0][1][0] > 0 or g3[0][1][1] < 0); assert rep == want, (a, m)
    add(f"replicated: {a} {m}", str(rep), wf, "same sign in 3 seeds and seed-42 CI excludes 0", [x[0] for x in g3], [])
for m in ("clap", "fad", "kl_passt"): assert all((lambda ci: ci[0] > 0 or ci[1] < 0)(get(W["comparisons"][f"{x}__vs__B0"], m)[1]) for x in N3)
v = [get(W["comparisons"][f"{x}__vs__B0"], "centroid_hz")[0] for x in N3]; add("abstract: centroid fall", f"{-max(v):.0f}--{-min(v):.0f}", wf, "comparisons.{B2,N_s43,N_s44}__vs__B0.centroid_hz.mean", v)

head("Test-card check: DDPO and NFT 1e-4, seed 42 (Table tab:card and text)")
for a, name in (("B1", "DDPO"), ("B2", "NFT 1e-4")):
    for gpu, d, k, file in (("5090", W["comparisons"], f"{a}__vs__B0", wf), ("5070 Ti", C, f"{a}w__vs__B0w", cf)):
        c = d[k]; assert c["gq"]["gq"] == "FAIL"
        vals = [(get(c, "clap")[1][0], "+.4f"), (get(c, "fad")[1][1], "+.3f"), (get(c, "kl_passt")[1][1], "+.3f"), (get(c, "m3")[0], "+.3f"), (get(c, "centroid_hz")[0], "+.0f")]
        row = f"{gpu} & " + " & ".join(f"${v:{f}}$" for v, f in vals)
        add(f"tab:card {name} {gpu}", row.replace(" & ", " ; "), file, f"comparisons.{k}: clap.ci95[0], fad_delta.ci95[1], kl_passt.ci95[1], m3.mean, centroid_hz.mean, gq", [v for v, _ in vals] + [c["gq"]["gq"]], [row])
        if a == "B2": ci = c["m3"]["ci95"]; add(f"NFT M3 CI {gpu}", f"$[{ci[0]:+.3f}, {ci[1]:+.3f}]$", file, f"comparisons.{k}.m3.ci95", ci)
for a in ("R0", "R1"):
    for gpu, d, k in (("5090", P[42], f"{a}e_ema_u200__vs__B0"), ("5070 Ti", C, f"{a}w__vs__B0w")):
        c = d[k]; vals = [(get(c, "clap")[1][0], "+.4f"), (get(c, "fad")[1][1], "+.3f"), (get(c, "kl_passt")[1][1], "+.3f"), (get(c, "m3")[0], "+.3f"), (get(c, "centroid_hz")[0], "+.0f")]
        row = f"{gpu} & " + " & ".join(f"${v:{f}}$" for v, f in vals)
        if row not in tex: missing.append((a, row))

head("Direction-changing pilots, D100, seed 42 (`W29_GATE_{LAG,FOA}_s42`; Table tab:w29 and text)")
G = {a: J(f"data/w29/w29_gate_{a}_s42.json") for a in ("LAG", "FOA")}; gf = "data/w29/w29_gate_{LAG,FOA}_s42.json"
def pilot(label, key, f, bold=(None, None)):
    cells, val = [], []
    for a, b in zip(("LAG", "FOA"), bold):
        s = G[a]["statistics"]; x = [s[z][key] for z in ("point", "lower", "upper")]; val.append(x)
        q = [f"{v:{f}}" for v in x]
        if b is not None: q[b] = r"\mathbf{" + q[b] + "}"
        cells.append(f"${q[0]}$ $[{q[1]}, {q[2]}]$")
    add(f"tab:w29 {label}", " / ".join(cells), gf, f"statistics.{{point,lower,upper}}.{key}", val, [" & ".join(cells)])
for args in (("M3 vs Base", "dm3_x", "+.3f"), ("centroid vs Base", "dcent_x", "+.0f"), ("M3 vs control", "d_m3", "+.3f"), ("slope improvement", "improvement", ".2f"),
             ("FAD", "d_fad", "+.2f"), ("KL-PaSST", "d_kl_passt", "+.3f", (None, 2)), ("CU", "d_cu", "+.3f", (1, 1)), ("PC", "d_pc", "+.3f"), ("CLAP", "d_clap", "+.3f")): pilot(*args)
s = {a: G[a]["statistics"] for a in G}
v = [s[a]["point"]["dm3_c"] for a in G]; assert v[0] == v[1]; add("control M3", f"${v[0]:+.3f}$", gf, "statistics.point.dm3_c", v[0], [f"control ${v[0]:+.3f}$", f"gains ${v[0]:+.2f}$ M3"])
v = [s[a]["point"]["dcent_c"] for a in G]; assert v[0] == v[1]; add("control centroid", f"${v[0]:+.0f}$", gf, "statistics.point.dcent_c", v[0], [f"control ${v[0]:+.0f}$", f"darkens by {-v[0]:.0f}"])
v = [(G[a]["secondary"]["pilot_a_design"]["fad_x"], G[a]["secondary"]["pilot_a_design"]["fad_c_matched"]) for a in G]
add("FAD at matched M3 (control)", " / ".join(f"{x:.2f} ({c:.2f})" for x, c in v), gf, "secondary.pilot_a_design.fad_x, .fad_c_matched", v, [" & ".join(f"{x:.2f} ({c:.2f})" for x, c in v), " and ".join(f"{x:.2f} vs {c:.2f}" for x, c in v)])
v = [s[a]["point"]["cent_ratio_xb"] for a in G]; add("centroid / Base", f"{v[0]:.2f} / {v[1]:.2f}", gf, "statistics.point.cent_ratio_xb", v, [rf"{v[0]:.2f} & \textbf{{{v[1]:.2f}}}"]); assert v[0] < 1.10 < v[1]
assert all(s[a]["primary_pass"] and not G[a]["pass"] and s[a]["n_flags"] == 0 for a in G)
assert {a: sorted(k for k, x in s[a]["noninf"].items() if not x) for a in G} == {"LAG": ["cu"], "FOA": ["cu", "kl"]} or {a: sum(not x for x in s[a]["noninf"].values()) for a in G} == {"LAG": 1, "FOA": 2}
moved = {a: sorted(k for k, x in s[a]["h_disp"].items() if x["supported"]) for a in G}; assert moved == {"LAG": [], "FOA": ["fade5", "lufs"]} and [s[a]["h_disp_supported"] for a in G] == [False, True]
rows.append(f"| gate, reasons, displacement | text and table | `{gf}` | `pass ; reasons ; statistics.h_disp` | {json.dumps({a: [G[a]['pass'], G[a]['reasons'], moved[a]] for a in G})} |")

if (I / "data/w29/w32_gate_LAG_s43.json").exists():  # exploratory seeds 43 / 44 (wave 32); rules in tools/w32_exploratory.py
    import importlib.util
    sp = importlib.util.spec_from_file_location("w32", I / "tools/w32_exploratory.py"); W = importlib.util.module_from_spec(sp); sp.loader.exec_module(W)
    head("Pilots with exploratory seeds 43 and 44, D100 (`W32_GATE_{LAG,FOA}_s{43,44}`; Table tab:w32)")
    for ln in W.table().splitlines():
        if ln.endswith("\\\\") and ln not in tex: missing.append(("tab:w32", ln[:80]))
    RD = {}
    for a in ("LAG", "FOA"):
        r, v = W.read(a)
        for z in W.SEEDS:
            f = f"data/w29/{'w29' if z == 42 else 'w32'}_gate_{a}_s{z}.json"
            for lab, k, fm, chk in W.ROWS:
                rows.append(f"| tab:w32 {a} s{z} {k} | {W.cell(r[z], k, fm, chk)} | `{f}` | `statistics.{{point,lower,upper}}.{k}` | {json.dumps([d[k] for d in r[z]['stats']] if r[z]['stats'] else None)} |")
            rows.append(f"| tab:w32 {a} s{z} gate | {'PASS' if r[z]['pass'] else 'FAIL'} | `{f}` | `pass ; reasons` | {json.dumps(r[z]['reasons'])} |")
        RD[a] = (r, v)
        rows.append(f"| reading rules R1-R5, {a} | text | `tools/w32_exploratory.py` | `read` | {json.dumps(v)} |")
    pt = {(a, z): RD[a][0][z]["stats"] for a in RD for z in W.SEEDS}; wf = "data/w29/{w29,w32}_gate_*.json"
    v = [x[0]["dm3_x"] / x[0]["dm3_c"] for x in pt.values()]
    add("share of control M3 gain, six runs", f"{100*min(v):.0f}--{100*max(v):.0f} %", wf, "dm3_x / dm3_c", v, [rf"{100*min(v):.0f}--{100*max(v):.0f}\,\% of the control's gain"])
    assert all(RD[a][1][k] for a in RD for k in ("R1", "R2", "R3"))
    n = sum(RD[a][0][z]["pass"] for a, z in pt); assert n == 1 and RD["LAG"][0][43]["pass"]; add("pilot gates passed", "1/6", wf, "pass", n, ["only one of six gates passed"])
    assert sum(any(k in RD[a][0][z]["failed"] for k in ("audiobox_cu", "kl_passt")) for a, z in pt) == 5; add("CU or KL-PaSST not non-inferior", "5/6", wf, "statistics.noninf", 5, ["failed non-inferiority to the control in five of six runs"])
    f4 = {a: RD[a][1]["R4"] for a in RD}; assert (f4["LAG"]["audiobox_cu"], f4["LAG"]["kl_passt"], f4["FOA"]["kl_passt"], f4["FOA"]["audiobox_cu"]) == ([42, 44], [44], [42, 44], [42, 43])
    assert not any(f4[a][k] for a in f4 for k in ("fad", "audiobox_pc")) and not f4["LAG"]["stops"] and f4["FOA"]["stops"] == {42: ["stop_centroid_overshoot"]}
    add("failed checks by seed", "text", wf, "statistics.noninf ; statistics.stops", f4, ["The constraint fails Audiobox CU at seeds 42 and 44 and KL-PaSST at 44; orthogonalization fails KL-PaSST at 42 and 44, CU at 42 and 43, and overshoots at 42"])
    assert RD["LAG"][1]["R5"] == {} and {z: sorted(x) for z, x in RD["FOA"][1]["R5"].items()} == {42: ["fade5", "lufs"], 43: ["crest_db", "fade5", "lufs"]}
    add("displacement by seed", "text", wf, "statistics.h_disp", {a: RD[a][1]["R5"] for a in RD}, ["at seeds 42 and 43: by our preregistered rule this is displacement", "at seeds 42 (loudness, fade) and 43 (loudness, crest, fade)"])
    assert [z for z in W.SEEDS if RD["LAG"][0][z]["disp"]] == [43, 44] and all(RD["LAG"][0][z]["disp"] == ["fade5"] for z in (43, 44))
    assert all(x[0]["d_fad"] < 0 for x in pt.values()); u = [k for k, x in pt.items() if x[2]["d_fad"] < 0]; assert len(u) == 4; add("FAD below control", "6/6 points, 4/6 upper bounds", wf, "statistics.{point,upper}.d_fad", [x[2]["d_fad"] for x in pt.values()], ["with an upper bound below zero in four"])
    b = {k for k, x in pt.items() if x[1]["dcent_x"] > 0}; assert b == {("LAG", 44), ("FOA", 42), ("FOA", 44)}; add("centroid above Base", "LAG s44, FOA s42, FOA s44", wf, "statistics.lower.dcent_x", [x[1]["dcent_x"] for x in pt.values()], ["at seed 44 for both variants"])
    b = [k for k, x in pt.items() if x[2]["d_ce"] < 0]; assert len(b) == 5; pq = [x[0]["d_pq"] for x in pt.values()]; assert min(pq) < 0 < max(pq); add("CE below control", "5/6", wf, "statistics.upper.d_ce", [x[2]["d_ce"] for x in pt.values()], ["CE is below the control's in five of six runs"])
    x = pt["FOA", 42][0]; add("FOA s42 overshoot", f"{x['improvement']:.2f} ; {x['cent_ratio_xb']:.2f}", wf, "improvement ; cent_ratio_xb", [x["improvement"], x["cent_ratio_xb"]], [f"({x['improvement']:.2f} of the darkening removed, centroid {x['cent_ratio_xb']:.2f} times Base)", f"overshoots ({x['cent_ratio_xb']:.2f} times Base)"])
    hf = {k: [d["hf_improvement"] for d in x] for k, x in pt.items()}; assert hf["LAG", 43][1] > 0 > hf["FOA", 44][1] and all(x[1] > 0 for k, x in hf.items() if k != ("FOA", 44))
    add("HF slope improvement, weakest runs", "LAG s43 ; FOA s44", wf, "statistics.{point,lower,upper}.hf_improvement", [hf["LAG", 43], hf["FOA", 44]], [f"{hf['LAG', 43][0]:.2f} for the constraint at seed 43 and {hf['FOA', 44][0]:.2f}, with an interval that includes zero, for orthogonalization at seed 44"])
    assert not any(RD[a][0][z]["flags"] for a, z in pt)
    assert all(RD[a][0][z]["diversity"] == "vggish_mean_fallback" for a, z in pt)

head("Permuted-reward control, D100, seeds 42-44 (Table tab:shuffle and text; preregistered label REWARD)")
sf = "data/shuffle/shuffle_result.json"; H = J(sf); assert H["label"] == "REWARD" and not H["missing"]
for nm, key in (("permuted - Base", "T_shuffled_minus_base"), ("true - permuted", "R_informative_minus_shuffled")):
    for z in SEEDS:
        d = H[key][str(z)]; cells = [f"${d[k]['delta']:{f}}$ $[{d[k]['ci95'][0]:{f}}, {d[k]['ci95'][1]:{f}}]$" for k, f in (("m3", "+.3f"), ("clap", "+.4f"), ("fad", "+.2f"), ("kl_passt", "+.3f"), ("centroid_hz", "+.0f"), ("lufs", "+.2f"), ("crest_db", "+.2f"), ("fade5", "+.3f"))]
        add(f"tab:shuffle {nm} s{z}", " ; ".join(cells), sf, f"{key}.{z}.{{m3,clap,fad,kl_passt,centroid_hz,lufs,crest_db,fade5}}", [d["fad"]["delta"], d["fad"]["ci95"]], [f"s{z} & " + " & ".join(cells[:4]), f"s{z} & " + " & ".join(cells[4:])])
r, t0 = ([H[k][str(z)]["fad"]["delta"] for z in SEEDS] for k in ("R_informative_minus_shuffled", "T_shuffled_minus_base"))
sup = lambda v, ci: min(v) > 0 and ci[0] > 0
assert sup(r, H["R_informative_minus_shuffled"]["42"]["fad"]["ci95"]) and not sup(t0, H["T_shuffled_minus_base"]["42"]["fad"]["ci95"])
assert not sup([H["T_shuffled_minus_base"][str(z)]["m3"]["delta"] for z in SEEDS], H["T_shuffled_minus_base"]["42"]["m3"]["ci95"])
add("FAD true - permuted", " / ".join(f"{x:+.2f}" for x in r), sf, "R_informative_minus_shuffled.*.fad.delta", r, [f"${r[0]:+.2f}$, ${r[1]:+.2f}$ and ${r[2]:+.2f}$ higher"])
add("FAD permuted - Base", " / ".join(f"{x:+.2f}" for x in t0), sf, "T_shuffled_minus_base.*.fad.delta", t0, [f"(${t0[0]:+.2f}$, ${t0[1]:+.2f}$, ${t0[2]:+.2f}$)"])
v = [H["displacement"][f"shuf_s{z}"] / H["displacement"][f"inf_s{z}"] for z in SEEDS]; assert all(abs(a - H["update_size"]["ratio"][str(z)]) < 1e-9 for a, z in zip(v, SEEDS)) and max(v) < 0.9
add("displacement permuted / true", " / ".join(f"{x:.2f}" for x in v), sf, "displacement.shuf_s* / displacement.inf_s*", v, [f"({v[0]:.2f}, {v[1]:.2f} and {v[2]:.2f} of the informative displacement)"])

head("Random-displacement probe (`W29_PROBE`, 8 prompts, seed 42, RTX 5070 Ti; measurement only)")
pb = J("data/w29/w29_probe.json"); v = pb["summary"]["Y_ddpo"] / pb["summary"]["Y_rand_mean"]; assert len(pb["random"]) == 5 and pb["bank"]["prompts"] == 8
add("DDPO drift / random drift", f"{v:.1f}", "data/w29/w29_probe.json", "summary.Y_ddpo / summary.Y_rand_mean", v, [rf"${v:.1f}\times$ the mean of five random LoRA displacements"])

head("Table tab:v1 and text: 1.5 SFT and the mean ensemble on test100 (`SFT_STATS_CORE`, `SFT_STATS_MEANO`, `W28B_STATS_MEANO`)")
KF, MF, WF, RF = "data/w28b/sft_stats_core.json", "data/w28b/sft_stats_meano.json", "data/w28b/stats_meano.json", "data/w28b/sft_stats_r2.json"
K, KM, WM, KR = (J(f)["comparisons"] for f in (KF, MF, WF, RF))
assert all(KR[k] == K[k] for k in (f"R0{w}_s{s}__vs__S0" for w in "er" for s in SEEDS))  # same R0 records in both statistics files
for name, tag, d, file, key, ok in (
        ("SFT DDPO", "SFT DDPO", K, KF, "D_s{}__vs__S0", 2), ("SFT NFT 1e-4", "SFT NFT", K, KF, "N_s{}__vs__S0", 0),
        ("SFT mean ensemble", "SFT mean ens.", KM, MF, "M_s{}__vs__S0", 0), ("SFT R0 EMA", "SFT R0 (EMA)", K, KF, "R0e_s{}__vs__S0", 3),
        ("SFT R1 EMA", "SFT R1 (EMA)", K, KF, "R1e_s{}__vs__S0", 3), ("SFT R2 EMA", "SFT R2 (EMA)", KR, RF, "R2e_s{}__vs__S0", 3), ("1.5 Base mean ensemble", "1.5 mean ens.", WM, WF, "M_s{}__vs__B0", 0)):
    cs = [d[key.format(s)] for s in SEEDS]; cells = []
    for m, f in (("m3", "+.2f"), ("fad", "+.2f"), ("centroid_hz", "+.0f")):
        v = [get(c, m)[0] for c in cs]; shown = f"${min(v):{f}}$ to ${max(v):{f}}$"; cells.append(shown)
        add(f"tab:v1 {name} {m}", shown, file, f"comparisons.{key.format('{42,43,44}')}.{m}", v)
    n1 = sum(all(bounds(c).values()) for c in cs); assert n1 == ok == sum(c["gq"]["noninferior"] for c in cs)
    row = " & ".join([tag, *cells, f"{n1}/3"])
    add(f"tab:v1 {name} gate (whole row checked)", f"{n1}/3", file, f"count comparisons.{key.format('*')}.gq.noninferior", [c["gq"]["gq"] for c in cs], [row])
bad = [K[f"N_s{s}__vs__S0"] for s in SEEDS] + [KM[f"M_s{s}__vs__S0"] for s in SEEDS] + [WM[f"M_s{s}__vs__B0"] for s in SEEDS]
assert all(not any(bounds(c).values()) for c in bad)
add("NFT and mean ensemble break all three bounds", "breaks all three bounds in 3/3 seeds", f"{KF} , {MF} , {WF}", "bounds of N_s*__vs__S0, M_s*__vs__S0, M_s*__vs__B0", [flag(c) for c in bad])
ME = [WM["M_s42__vs__B2"], WM["M_s43__vs__N_s43"], WM["M_s44__vs__N_s44"]]
v = [get(c, "centroid_hz") for c in ME]; assert all(x[1][0] > 0 for x in v); add("1.5 Base mean ensemble minus NFT, centroid", f"{min(x[0] for x in v):.0f}--{max(x[0] for x in v):.0f}", WF, "comparisons.{M_s42__vs__B2,M_s43__vs__N_s43,M_s44__vs__N_s44}.centroid_hz", v, [f"darkens {min(x[0] for x in v):.0f}--{max(x[0] for x in v):.0f}\\,Hz less than M3 alone"])
v = [get(c, "m3") for c in ME]; assert all(x[1][1] < 0 for x in v); add("1.5 Base mean ensemble minus NFT, M3", "gains less M3", WF, "same comparisons .m3", v)
v = [get(c, "fad") for c in ME]; assert [x[1][1] < 0 for x in v] == [False, True, False] and [x[1][0] > 0 for x in v] == [True, False, True]; add("1.5 Base mean ensemble minus NFT, FAD", "its FAD is lower in one seed and higher in the other two", WF, "same comparisons .fad_delta", v)
v = [get(KM[f"M_s{s}__vs__N_s{s}"], "centroid_hz") for s in SEEDS]; assert v[0][1][0] <= 0 <= v[0][1][1]; add("SFT mean ensemble minus NFT, centroid", "On SFT its smaller darkening is not replicated", MF, "comparisons.M_s*__vs__N_s*.centroid_hz (seed-42 CI includes 0)", v)
v = [get(KM[f"M_s{s}__vs__S0"], "m3") for s in SEEDS]; assert v[0][1][1] < 0 and v[1][1][1] < 0; add("SFT mean ensemble vs untrained, M3 s42 and s43", f"at seeds 42 and 43 (${v[0][0]:+.2f}$, ${v[1][0]:+.2f}$)", MF, "comparisons.M_s42/43__vs__S0.m3 (both CIs below 0)", v)
v = [get(K[f"N_s{s}__vs__S0"], "m3") for s in SEEDS]; assert v[0][1][1] < 0 < min(v[1][1][0], v[2][1][0]); add("SFT NFT vs untrained, M3", f"{v[1][0]:+.2f}, {v[2][0]:+.2f}; {v[0][0]:+.2f}", KF, "comparisons.N_s*__vs__S0.m3 (all CIs exclude 0)", v, ["M3 rises at seeds 43 and 44 but falls at seed 42"])
w = [abs(get(K[f"N_s{s}__vs__S0"], "centroid_hz")[0]) for s in SEEDS]; add("SFT NFT vs untrained, centroid range", f"{min(w):.0f}--{max(w):.0f}", KF, "comparisons.N_s*__vs__S0.centroid_hz", w, [f"$-{max(w):.0f}$ to $-{min(w):.0f}$"])
v = [get(K[f"D_s{s}__vs__S0"], "m3") for s in SEEDS]; assert min(x[0] for x in v) < 0 < max(x[0] for x in v); add("SFT DDPO M3 not replicated", "DDPO keeps the bounds in 2/3 seeds without a replicated M3 gain", KF, "comparisons.D_s*__vs__S0.m3", v)
KA = K | KR
v = [KA[f"{a}e_s{s}__vs__S0"]["gq"]["gq"] for a in ("R0", "R1", "R2") for s in SEEDS]; assert set(v) == {"NONINF"}; add("SFT R0, R1, R2 EMA labels", "always as NONINF", f"{KF} , {RF}", "comparisons.R{0,1,2}e_s*__vs__S0.gq.gq", v, ["R0, R1 and R2 after 200 updates keep them in 3/3 seeds each with EMA weights, always as NONINF"])
v = [KA[f"{a}r_s{s}__vs__S0"]["gq"]["gq"] for a in ("R0", "R1", "R2") for s in SEEDS]; assert sum(x != "FAIL" for x in v) == 1; add("SFT R0, R1, R2 raw labels", "in only 1 of 9 runs with raw weights", f"{KF} , {RF}", "comparisons.R{0,1,2}r_s*__vs__S0.gq.gq", v)
RR = [K[f"R1e_s{s}__vs__R0e_s{s}"] for s in SEEDS]
v = [get(c, "centroid_hz") for c in RR]; assert v[0][1][0] > 0 and all(x[0] > 0 for x in v); add("SFT R1 minus R0 (EMA), centroid", f"{min(x[0] for x in v):.0f}--{max(x[0] for x in v):.0f}", KF, "comparisons.R1e_s*__vs__R0e_s*.centroid_hz", v, [f"With EMA, R1 darkens {min(x[0] for x in v):.0f}--{max(x[0] for x in v):.0f}\\,Hz and R2"])
v = [get(c, "m3") for c in RR]; assert v[0][1][1] < 0 and all(x[0] < 0 for x in v); add("SFT R1 minus R0 (EMA), M3", "with slightly lower M3", KF, "comparisons.R1e_s*__vs__R0e_s*.m3", v, ["both with slightly lower M3"])
R2 = [KR[f"R2e_s{s}__vs__R0e_s{s}"] for s in SEEDS]
v = [get(c, "centroid_hz") for c in R2]; assert v[0][1][0] > 0 and all(x[0] > 0 for x in v); add("SFT R2 minus R0 (EMA), centroid", f"{min(x[0] for x in v):.0f}--{max(x[0] for x in v):.0f}", RF, "comparisons.R2e_s*__vs__R0e_s*.centroid_hz", v, [f"R2 {min(x[0] for x in v):.0f}--{max(x[0] for x in v):.0f}\\,Hz less than R0"])
v = [get(c, "m3") for c in R2]; assert v[0][1][1] < 0 and all(x[0] < 0 for x in v); add("SFT R2 minus R0 (EMA), M3", "both with slightly lower M3", RF, "comparisons.R2e_s*__vs__R0e_s*.m3", v)
v = [get(KR[f"R2e_s{s}__vs__S0"], "fad") for s in SEEDS]; assert all(x[1][0] < 0 < x[0] < x[1][1] for x in v); add("SFT R2 EMA FAD not resolved", "Its EMA $\\Delta$FAD is worse but unresolved", RF, "comparisons.R2e_s*__vs__S0.fad_delta.ci95", v)
v = [KR[f"R2r_s{s}__vs__S0"] for s in SEEDS]; assert all(not bounds(c)["F"] and get(c, "fad")[1][0] > 0 for c in v)
for m, f in (("m3", "+.2f"), ("fad", "+.2f")):
    w = [get(c, m)[0] for c in v]; add(f"SFT R2 raw {m}", f"${min(w):{f}}$ to ${max(w):{f}}$", RF, f"comparisons.R2r_s*__vs__S0.{m}", w, [f"gain more M3 (${min(w):{f}}$ to ${max(w):{f}}$)" if m == "m3" else f"fail the FAD bound in 3/3 seeds, with $\\Delta$FAD ${min(w):{f}}$ to ${max(w):{f}}$ and every CI above zero"])
for a, d, f in (("R1", K, KF), ("R2", KR, RF)):  # ensembles against R0 on SFT: FAD unresolved with EMA, replicated worse with raw weights
    assert all(x[1][0] < 0 < x[1][1] for x in (get(d[f"{a}e_s{s}__vs__R0e_s{s}"], "fad") for s in SEEDS))
    v = [get(d[f"{a}r_s{s}__vs__R0r_s{s}"], "fad") for s in SEEDS]; assert v[0][1][0] > 0 and all(x[0] > 0 for x in v); w = [x[0] for x in v]
    add(f"SFT {a} minus R0 (raw), FAD", f"{a} (${min(w):+.2f}$ to ${max(w):+.2f}$)", f, f"comparisons.{a}r_s*__vs__R0r_s*.fad_delta (EMA pairs: all CIs include zero)", v, [f"{a} (${min(w):+.2f}$ to ${max(w):+.2f}$)", "FAD is unresolved with EMA but worse with raw weights for both R1"])
assert all(get(KR[f"R2r_s{s}__vs__S0"], "m3")[0] > get(KR[f"R2e_s{s}__vs__S0"], "m3")[0] for s in SEEDS)

head("Table tab:v1 and text: ACE-Step v1 on test100 (`V1C_TEST_STATS`, `V1E_TEST_STATS`)")
V, vf = J("data/v1c/v1c_test_stats.json")["comparisons"], "data/v1c/v1c_test_stats.json"
E, ef = J("data/v1e/v1e_test100_stats_extract.json")["comparisons"], "data/v1e/v1e_test100_stats_extract.json"
for name, a, d, file, ok in (("NFT 1e-4", "F", V, vf, 0), ("NFT c_ref=1", "S", V, vf, 0), ("mean ensemble", "E", E, ef, 1)):
    cs = [d[f"{a}_s{s}__vs__V0"] for s in SEEDS]
    for m, f in (("m3", "+.2f"), ("fad", "+.2f"), ("centroid_hz", "+.0f")):
        v = [get(c, m)[0] for c in cs]; add(f"tab:v1 {name} {m}", f"${min(v):{f}}$ to ${max(v):{f}}$", file, f"comparisons.{a}_s{{42,43,44}}__vs__V0.{m}", v)
    n1 = sum(c["gq"]["noninferior"] for c in cs); assert n1 == ok; add(f"tab:v1 {name} gate", f"{n1}/3", file, f"count comparisons.{a}_s*__vs__V0.gq.noninferior", [c["gq"]["gq"] for c in cs])
six = [V[f"{a}_s{s}__vs__V0"] for a in "FS" for s in SEEDS]
v = [get(c, "clap")[1][0] for c in six]; assert all(x < -.01 for x in v); add("CLAP lower bound below -0.01", "in all six", vf, "comparisons.{F,S}_s*__vs__V0.clap.ci95[0]", v)
v = [get(c, "kl_passt")[1][1] for c in six]; assert sum(x > .05 for x in v) == 5; add("KL upper bound above +0.05", "in five", vf, "comparisons.{F,S}_s*__vs__V0.kl_passt.ci95[1]", v)
v = [get(c, "fad")[1] for c in six]; assert all(x[0] <= 0 for x in v); add("FAD not significantly worse", "in any of the six runs", vf, "comparisons.{F,S}_s*__vs__V0.fad_delta.ci95", v)
EF = [E[f"E_s{s}__vs__F_s{s}"] for s in SEEDS]
v = [-get(c, "fad")[0] for c in EF]; add("ensemble minus NFT, FAD", f"{min(v):.2f}--{max(v):.2f}", ef, "-comparisons.E_s*__vs__F_s*.fad_delta_point", v)
v = [get(c, "centroid_hz")[0] for c in EF]; add("ensemble minus NFT, centroid", f"{min(v):.0f}--{max(v):.0f}", ef, "comparisons.E_s*__vs__F_s*.centroid_hz.mean", v)
v = [get(c, "m3") for c in EF]; assert [x[1][1] < 0 for x in v] == [True, False, False]; add("ensemble minus NFT, M3 lower at s42 only", "with lower M3 at seed 42", ef, "comparisons.E_s*__vs__F_s*.m3", v)
assert not any(c["gq"]["noninferior"] for c in EF); add("ensemble against NFT, gate", "without passing the gate against it in any seed", ef, "comparisons.E_s*__vs__F_s*.gq.gq", [c["gq"]["gq"] for c in EF])

head("Table tab:v1 and text: the P3E recipe and DDPO on ACE-Step v1, test100 (`V1_STATS_P3`; DDPO from `MATRIX_v1p3`)")
Q, qf = J("data/v1p3/p3_test_stats.json")["comparisons"], "data/v1p3/p3_test_stats.json"
DD, df = J("data/v1p3/v1_ddpo_extract.json")["comparisons"], "data/v1p3/v1_ddpo_extract.json"
for tag, d, file, key, ok, mark in (("v1 DDPO", DD, df, "D_s{}__vs__V0", 0, ""), ("v1 R0 (EMA)", Q, qf, "R0e_s{}__vs__V0", 3, r"$^{\dagger}$"), ("v1 R1 (EMA)", Q, qf, "R1e_s{}__vs__V0", 3, r"$^{\dagger}$")):
    cs = [d[key.format(s)] for s in SEEDS]; cells = []
    for m, f in (("m3", "+.2f"), ("fad", "+.2f"), ("centroid_hz", "+.0f")):
        v = [get(c, m)[0] for c in cs]; lo, hi = (f"{x:{f}}".replace("+0", "0") if f == "+.0f" and round(x) == 0 else f"{x:{f}}" for x in (min(v), max(v))); shown = f"${lo}$" if lo == hi else f"${lo}$ to ${hi}$"; cells.append(shown)
        add(f"tab:v1 {tag} {m}", shown, file, f"comparisons.{key.format('{42,43,44}')}.{m}", v)
    n1 = sum(all(bounds(c).values()) for c in cs); assert n1 == ok == sum(c["gq"]["noninferior"] for c in cs)
    assert not mark or {c["gq"]["gq"] for c in cs} == {"PASS"}
    add(f"tab:v1 {tag} gate (whole row checked)", f"{n1}/3", file, f"count comparisons.{key.format('*')}.gq.noninferior", [c["gq"]["gq"] for c in cs], [" & ".join([tag, *cells, f"{n1}/3{mark}"])])
assert [E[f"E_s{s}__vs__V0"]["gq"]["gq"] for s in SEEDS] == ["PASS", "FAIL", "FAIL"]; add("tab:v1 mean ensemble dagger", "1/3 with dagger", ef, "comparisons.E_s*__vs__V0.gq.gq", ["PASS", "FAIL", "FAIL"], [r"& 1/3$^{\dagger}$"])
# "Only the strong reference with EMA weights passed in more than one training seed, and only on v1": count PASS over seeds 42-44 for every arm on every generator
npass = {(g, a): sum(d[k.format(s)]["gq"]["gq"] == "PASS" for s in SEEDS) for g, d, arms in (
    ("v1", V, {"F": "F_s{}__vs__V0", "S": "S_s{}__vs__V0"}), ("v1", E, {"E": "E_s{}__vs__V0"}), ("v1", DD, {"D": "D_s{}__vs__V0"}),
    ("v1", Q, {a: a + "_s{}__vs__V0" for a in ("R0e", "R1e", "R0r", "R1r")}), ("SFT", K, {a: a + "_s{}__vs__S0" for a in ("D", "N", "R0e", "R1e", "R0r", "R1r")}), ("SFT", KR, {a: a + "_s{}__vs__S0" for a in ("R2e", "R2r")})) for a, k in arms.items()}
npass |= {("1.5", f"{a}_{w}"): sum(P[s][f"{a}e_{w}_u200__vs__B0"]["gq"]["gq"] == "PASS" for s in SEEDS) for a in ("R0", "R1", "R2", "R3") for w in ("ema", "raw")}
assert {k for k, n in npass.items() if n > 1} == {("v1", "R0e"), ("v1", "R1e")} and npass["v1", "R0e"] == npass["v1", "R1e"] == 3
assert not any(n for (g, a), n in npass.items() if g != "v1" and a[:2] in ("R0", "R1"))
add("only one recipe passes in more than one training seed", "only on v1, R0 and R1 EMA, 3/3 each", f"{qf} ; {vf} ; {ef} ; {df} ; {KF} ; {RF} ; data/p3e/*.json", "count gq.gq == PASS over seeds 42-44, all arms at 200 updates or the original recipes", {f"{g} {a}": n for (g, a), n in npass.items()}, ["Only the strong reference with EMA weights passed in more than one training seed, and only on v1"])
assert not any(K[f"{a}_s{s}__vs__S0"]["gq"]["gq"] == "PASS" for a in ("D", "R0e", "R1e") for s in SEEDS)
rep = lambda v: (all(x[0] > 0 for x in v) or all(x[0] < 0 for x in v)) and not v[0][1][0] <= 0 <= v[0][1][1]
cs = [DD[f"D_s{s}__vs__V0"] for s in SEEDS]
assert all(get(c, "clap")[1][1] < 0 < get(c, "kl_passt")[1][0] for c in cs) and all(get(c, "m3")[1][0] <= 0 for c in cs)
add("v1 DDPO text", "gains no M3; CLAP and KL worse in 3/3", df, "comparisons.D_s*__vs__V0.{m3,clap,kl_passt,fad_delta}.ci95", [[get(c, m) for m in ("m3", "clap", "kl_passt", "fad")] for c in cs], ["DDPO gains no M3 and significantly worsens CLAP and KL-PaSST in 3/3 seeds and FAD in two"]); assert sum(get(c, "fad")[1][0] > 0 for c in cs) == 2
EV = {a: [Q[f"{a}e_s{s}__vs__V0"] for s in SEEDS] for a in ("R0", "R1")}; RV = {a: [Q[f"{a}r_s{s}__vs__V0"] for s in SEEDS] for a in ("R0", "R1")}
assert all(rep([get(c, "fad") for c in cs]) and all(get(c, "fad")[1][1] < 0 for c in cs) for cs in EV.values())
v = [-get(c, "fad")[0] for cs in EV.values() for c in cs]; add("v1 R0, R1 EMA, FAD better", f"{min(v):.2f}--{max(v):.2f}", qf, "-comparisons.R{0,1}e_s*__vs__V0.fad_delta_point (all CIs below 0)", v, [f"FAD is {min(v):.2f}--{max(v):.2f} better than untrained v1"])
v = [get(c, "m3")[0] for cs in EV.values() for c in cs]; add("v1 R0, R1 EMA, M3", f"{min(v):+.2f} to {max(v):+.2f}", qf, "comparisons.R{0,1}e_s*__vs__V0.m3.mean", v, [f"small (${min(v):+.2f}$ to ${max(v):+.2f}$)"])
v = [-get(c, "centroid_hz")[0] for cs in EV.values() for c in cs]; add("v1 R0, R1 EMA, centroid", f"{min(v):.0f}--{max(v):.0f}", qf, "-comparisons.R{0,1}e_s*__vs__V0.centroid_hz.mean", v, [f"still darkens by {min(v):.0f}--{max(v):.0f}\\,Hz"]); assert tex.count(f"still darkens by {min(v):.0f}--{max(v):.0f}\\,Hz") == 2
v = [get(b, "m3")[0] / get(a, "m3")[0] for k in EV for a, b in zip(EV[k], RV[k])]; add("v1 raw / EMA, M3 gain", f"{min(v):.1f}--{max(v):.1f}", qf, "comparisons.R*r_s*__vs__V0.m3.mean / R*e_s*", v, [f"Raw weights gain {min(v):.1f}--{max(v):.1f} times as much M3"])
assert all(sum(c["gq"]["gq"] == "PASS" for c in cs) == 1 for cs in RV.values()); bad = [c for cs in RV.values() for c in cs if not c["gq"]["noninferior"]]; assert len(bad) == 4 and not any(bounds(c)["K"] for c in bad)
add("v1 raw gates", "1 of 3 per arm; four failures break KL", qf, "comparisons.R{0,1}r_s*__vs__V0", [flag(c) for cs in RV.values() for c in cs], ["pass in only 1 of 3 seeds per arm; all four failures break the KL-PaSST bound"])
RR = [Q[f"R1e_s{s}__vs__R0e_s{s}"] for s in SEEDS]; v = [get(c, "centroid_hz") for c in RR]; assert rep(v) and not any(rep([get(c, m) for c in RR]) for m in ("m3", "clap", "fad", "kl_passt"))
add("v1 R1 minus R0 (EMA), centroid", f"{min(x[0] for x in v):.0f}--{max(x[0] for x in v):.0f}", qf, "comparisons.R1e_s*__vs__R0e_s*.centroid_hz (m3, clap, fad, kl_passt not replicated)", v, [f"R1 darkens {min(x[0] for x in v):.0f}--{max(x[0] for x in v):.0f}\\,Hz less than R0, with no replicated difference in M3, CLAP, FAD or KL-PaSST"])
v = [P[s][f"{a}e_ema_u200__vs__B0"]["gq"]["gq"] for a in ("R0", "R1") for s in SEEDS] + [K[f"{a}e_s{s}__vs__S0"]["gq"]["gq"] for a in ("R0", "R1") for s in SEEDS]; assert "PASS" not in v
add("R0, R1 EMA on 1.5 Base and SFT", "no PASS", f"data/p3e/*.json , {KF}", "gq.gq of R{0,1} EMA vs Base / S0", v, ["the same two arms earn no PASS on 1.5 Base or SFT"])

head("Fig. 2(b) and Mitigation I: reference-strength dose on D100 (`../../expr4_phase2_report/assets/tables/`)")
import csv
TB = I / "../../expr4_phase2_report/assets/tables"; tab = {}
for f in ("master_vs_base.csv", "legacy_ext_vs_base.csv"):
    for r in csv.DictReader((TB / f).open(encoding="utf8")): tab[r["key"]] = (f, r)
num = lambda s: float(s.split()[0])
for c, k in (("3", "dose_3"), ("1", "c1_90_s42"), ("0.6", "dose_06"), ("0.3", "dose_03"), ("0.1", "leg_T08"), ("1e-2", "leg_T07"), ("1e-3", "leg_T42"), ("0", "leg_T41"),
             ("1e-4", "nft_1686"), ("1e-4", "nft_rep2_90"), ("1e-4", "nft_rep3_90"), ("1e-4, earlier runtime", "nft_r03")):
    f, r = tab[k]; assert r["seed"] == "42" and r["rounds"] == "200"
    add(f"Fig. 2(b) c_ref = {c}", f"({num(r['dFAD_95CI']):.3f},{num(r['dM3_95CI']):.3f})", f, f"key {k}: dFAD_95CI, dM3_95CI", f"FAD {r['dFAD_95CI']} ; M3 {r['dM3_95CI']} ; {r['GQ']}")
for k in ("nft_s43", "nft_s44"):
    f, r = tab[k]; add(f"D100 {k}", f"M3 {num(r['dM3_95CI']):+.3f}, FAD {num(r['dFAD_95CI']):+.2f}", f, f"key {k}", f"FAD {r['dFAD_95CI']} ; M3 {r['dM3_95CI']} ; {r['GQ']}", [f"${num(r['dM3_95CI']):+.3f}$", f"${num(r['dFAD_95CI']):+.2f}$"])

head("Preregistered epsilon-versus-KL test (XM)")
S = X["seeds"]; F = X["formal_check"]; beta = S["42"]["measured"]["kl_beta"]
add("beta", "9.03e-4", xf, "seeds.42.measured.kl_beta", beta, [r"9.03\times10^{-4}"]); add("beta ratio", "44-fold", xf + " ; XM_EPS_PREREG.md", "0.04 / kl_beta", .04 / beta)
rho = [S[str(s)]["measured"]["rho"] for s in SEEDS]; add("rho", "1.25, 1.46, 1.26", xf, "seeds.*.measured.rho", rho, [rf"$q = {rho[0]:.2f}$, {rho[1]:.2f} and {rho[2]:.2f}"])
add("d, seed 43", f"$d = {S['43']['measured']['d']:.2f}$", xf, "seeds.43.measured.d", S["43"]["measured"]["d"])
rows.append(f"| category | support, unclassified, support | `{xf}` | `seeds.*.category ; verdict.verdict` | {[S[str(s)]['category'] for s in SEEDS]} ; {X['verdict']['verdict']} |")
v = [S[str(s)]["measured"]["R"] for s in SEEDS]; add("d2 / white noise", "1.02, 1.18, 1.01", xf, "seeds.*.measured.R", v, [f"{v[0]:.2f}, {v[1]:.2f} and {v[2]:.2f} times the white-noise"])
v = [(S[str(s)]["measured"]["d"] / F[str(s)]["d"]) ** 2 for s in SEEDS]; add("d2 / formal", "1.35, 1.58, 1.33", xf, "(seeds.*.measured.d / formal_check.*.d)^2", v, [f"{v[0]:.2f}, {v[1]:.2f} and {v[2]:.2f} times larger"])
NX, nf = J("data/xm/xm_nft_arm.json"), "data/xm/xm_nft_arm.json"
v = [NX["xm_vs_base"][f"s{x}"]["fad"] for x in SEEDS]; assert all(NX["xm_vs_base"][f"s{x}"]["gq"] == "FAIL" for x in SEEDS)
z = "/".join(f"${x[0]:+.1f}$" for x in v); add("NFT at c_ref 4.4e-3, D100, FAD, seeds 42/43/44", z, nf, "xm_vs_base.s*.fad ; .gq", v, ["FAD " + z, r"4.4\times10^{-3}"])
v = [NX["xm_vs_base"][f"s{x}"]["m3"] for x in SEEDS]; z = "/".join(f"${x[0]:+.2f}$" for x in v); add("NFT at c_ref 4.4e-3, D100, M3, seeds 42/43/44", z, nf, "xm_vs_base.s*.m3", v, [r"$\Delta$M3 " + z])
b0 = NX["abs"]["base_ws4"]["fad"]; v = [G[a]["secondary"]["pilot_a_design"]["fad_x"] - b0 for a in G]; add("pilot FAD vs Base, D100", f"{v[0]:+.2f} / {v[1]:+.2f}", f"{gf} ; {nf}", "secondary.pilot_a_design.fad_x - abs.base_ws4.fad", v, [f"rises by ${v[0]:+.2f}$ and ${v[1]:+.2f}$"])
v = G["LAG"]["secondary"]["training_logs"]["method"]["sc_lambda_used"]; add("Lagrange multiplier", f"{v['mean']:.2f}, {v['max']:.2f}, {v['last']:.0f}", gf, "secondary.training_logs.method.sc_lambda_used", [v["mean"], v["max"], v["last"]], [f"averaged {v['mean']:.2f} (maximum {v['max']:.2f}, final {v['last']:.0f})"])
v = G["FOA"]["secondary"]["training_logs"]["method"]["sc_foa_removed"]["mean"]; add("reward variance removed", f"{v:.2f}", gf, "secondary.training_logs.method.sc_foa_removed.mean", v, [f"on average {v:.2f} of the within-group reward variance"])
head("Appendix app:xm: training on Audiobox production complexity (validation prompts, raw weights, update 200)")
ef = "../../hack_theory_20261223/e3_out/e3_result.json"; E = J(ef); assert E["label"] == "BRIGHTENS" and E["gain_condition"] is False
tri = lambda b, f: f"${b['mean']:{f}}$ $[{b['lo']:{f}}, {b['hi']:{f}}]$"
hz = lambda b: f"${b['mean']:+.0f}$\\,Hz $[{b['lo']:+.0f}, {b['hi']:+.0f}]$"
q = E["primary"]["d_centroid_hz"]; add("E3 centroid", hz(q), ef, "primary.d_centroid_hz.mean/.lo/.hi", [q["mean"], q["lo"], q["hi"]])
z = "/".join(f"${x:+.0f}$" for x in q["per_seed"]); add("E3 centroid per seed", z, ef, "primary.d_centroid_hz.per_seed", q["per_seed"])
for a, w in (("R0", "for R0"), ("R3", "for R3")):
    q = E["report_only"]["controls_already_seen"][a]["d_centroid_hz"]; add(f"E3 control {a} centroid", tri(q, "+.0f"), ef, f"report_only.controls_already_seen.{a}.d_centroid_hz", [q["mean"], q["lo"], q["hi"]], [tri(q, "+.0f") + " " + w])
q = E["report_only"]["d_pc"]; add("E3 PC", tri(q, "+.3f"), ef, "report_only.d_pc", [q["mean"], q["lo"], q["hi"]], ["PC rose by " + tri(q, "+.3f")])
q = E["primary"]["d_pc_minus_R0"]; add("E3 PC minus R0", tri(q, "+.3f"), ef, "primary.d_pc_minus_R0 ; gain_condition", [q["mean"], q["lo"], q["hi"], E["gain_condition"]], ["difference " + tri(q, "+.3f")])
def line(file, pat, base=M):
    for i, l in enumerate((base / file).read_text("utf8").splitlines(), 1):
        if re.search(pat, l): return i
    raise SystemExit(f"source line not found: {file} {pat}")
rows += ["", "## Values quoted from the reviewed math notes (`math_analysis_20261222/`)", "", "| Printed | File:line |", "|---|---|"]
for shown, file, pat, chk in (
    ("rho in [0.93, 1.02] supports epsilon", "XM_EPS_PREREG.md", r"^\| \[\.93, 1\.02\]", "[0.93, 1.02]"),
    ("rho >= 1.20 and d in [19.5, 21.9] supports KL", "XM_EPS_PREREG.md", r"^\| ≥ 1\.20", "[19.5, 21.9]"),
    ("40-43 % (DDPO)", "MATH_RESULTS.md", r"^\| 1\.5 DDPO（5 seed", "40--43"), ("0.1-4.3 % (NFT)", "MATH_RESULTS.md", r"^\| NFT c1e-4（4 run）", "0.1--4.3"),
    ("removing epsilon: about 15 % longer (13-15 %)", "MATH_RESULTS.md", r"更新長度只增加 13–15%", r"about 15\,\%"),
    ("halving beta: 2-7 % in d2, 5/5 (U3 ratio 1.02-1.07)", "MATH_RESULTS.md", r"U3 比值 1\.02–1\.07，5/5", r"2--7\,\%"),
    ("about 25 % shortfall in d2", "MATH_RESULTS.md", r"還有一個約 25%", r"about 25\,\%"),
    ("exploratory rho range 1.03-1.12", "MATH_RESULTS.md", r"範圍是 \[1\.03, 1\.12\]", "1.03--1.12")):
    if chk not in tex: missing.append((shown, chk))
    rows.append(f"| {shown} | `{file}:{line(file, pat)}` |")
HT = I / "../../hack_theory_20261223"
for shown, file, pat, chk in (
    ("M3 score vs centroid within prompts, Base: -0.24", "RESULTS.md", r"M3 是 −0\.238 \[−0\.304, −0\.174\]", r"(correlation $-0.24$)"),
    ("PC score vs centroid within prompts, Base: +0.22", "RESULTS.md", r"^\| \*\*Audiobox PC.*\+0\.22 \[0\.17, 0\.28\]", r"a higher one ($+0.22$)")):
    if chk not in tex: missing.append((shown, chk))
    rows.append(f"| {shown} | `../../hack_theory_20261223/{file}:{line(file, pat, HT)}` |")
rows.append("| 4-6 % of null effects called brighter (simulation) | `expr4/phase3/docs/e3/E3_PREREG.md`, section 5, on branch `codex/w33-mechanism` |")
if "calls 4--6" not in tex: missing.append(("false positive rate", "calls 4--6"))
if missing: raise SystemExit("NOT IN TEX: " + repr(missing))
out = ["# NUMBERS_SOURCE: main result numbers in report_ismir.tex (test100, P3E, v1, dose curve, XM, test card)", "",
 "Generated by `tools/make_numbers_source.py`; do not edit by hand. Paths are relative to this folder.",
 "\"Keeps the bounds\" means PASS or NONINF everywhere (`gq.noninferior`). In the card file, `gq_pass` counts the label PASS only.",
 "R0w and R1w are the EMA u200 seed-42 checkpoints of R0 and R1, tested on an RTX 5070 Ti; no raw weights were tested there.",
 "Not listed here: the RM probe, the feature-displacement counts and the mechanism numbers. Their sources are the reviewed notes in `../report_draft.md`, the CPU analysis and the math notes."] + rows
(I / "NUMBERS_SOURCE.md").write_text("\n".join(out) + "\n", "utf8", newline="\n")
print("rows", sum(r.startswith("| ") for r in rows), "all printed forms found in tex")
