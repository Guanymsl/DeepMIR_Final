"""Reward-KL figure (lc_report.md, review plan P1): test rm_ab gain vs base against the training KL estimate
and the CLAP text-alignment change. Run from the repo root.
Inputs: notes/**/*.txt pairs lines (X - base) and the JSON printed by scripts/kl_from_train_logs.py.
Usage: python scripts/reward_kl_plot.py kl_all.json notes/lc_data/reward_kl.png notes/lc_data/reward_kl.csv"""
import csv, glob, json, re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

kl_json, out_png, out_csv = sys.argv[1:4]
gain = {}
for f in glob.glob("notes/**/*.txt", recursive=True):
    for l in open(f, encoding="utf-8"):
        m = re.match(r"^(\S+) - base \(pairs (\d+)\)(.*)", l)
        if not m: continue
        v = {k: float(x) for k, x in re.findall(r"(\w+) ([+-]\d\.\d+)\*?", m.group(3))}
        v["pairs"] = int(m.group(2))
        if m.group(1) in gain:
            assert abs(gain[m.group(1)]["rm_ab"] - v["rm_ab"]) < 1e-9, (m.group(1), f)
        gain[m.group(1)] = v
KL = {}
for k, v in json.load(open(kl_json)).items():
    tag = k.split("|")[0]
    if v["kl_last5"] is not None: KL[tag] = v
KL["L120"] = {"kl_last5": KL["L1"]["kl_ep116_120"]}
KL["L180"] = {"kl_last5": KL["L1"]["kl_ep176_180"]}

# group, colour (validated categorical order), marker, members
G = [("Standard DDPO, β = 0.04", "#257de0", "o", ["B", "B1", "G1", "G2", "G3", "G4"]),
     ("Standard DDPO, β = 0.02", "#257de0", "<", ["K02s0", "K02s1", "K02s2"]),
     ("Standard DDPO, other β (seed 1)", "#257de0", "s", ["K30", "K10", "K01"]),
     ("Standard DDPO, longer training (120–180 ep)", "#257de0", "D", ["BL", "L120", "L180", "G2L"]),
     ("Local credit (LCv2)", "#f47230", "^", ["LC0v2", "LC1v2", "LC2v2", "LC3v2", "LC4v2"]),
     ("Local credit, longer training (120 ep)", "#f47230", "^", ["LC0v2L", "LC1v2L", "LC2v2L"]),
     ("Local credit, λ 0.5 / 2 (seed 2)", "#f47230", "h", ["LAM05s2", "LAM20s2"]),
     ("Within-clip centring only (CC)", "#00b894", "v", ["CC0", "CC1", "CC2", "CC3", "CC4"]),
     ("Time-misaligned credit (TP)", "#f2a600", "P", ["TP0", "TP1", "TP2", "TP3", "TP4"]),
     ("Shuffled credit (SH)", "#ee7fac", "X", ["SH0", "SH1", "SH2"]),
     ("Window-mean reward (BC)", "#008a17", "*", ["BC0", "BC1", "BC2", "BC3", "BC4"])]
label = {"K30": "β 0.3", "K10": "β 0.1", "B1": "β 0.04", "K01": "β 0.01", "K02s1": "β 0.02","BL": "120 ep, s0", "L120": "120 ep, s1", "L180": "180 ep, s1", "G2L": "120 ep, s2", "LAM05s2": "λ 0.5", "LAM20s2": "λ 2"}
rows = []
for g, c, mk, mem in G:
    for t in mem:
        assert gain[t]["pairs"] == 2212, t
        rows.append((g, t, KL[t]["kl_last5"], gain[t]["clap_text"], gain[t]["rm_ab"]))
with open(out_csv, "w", encoding="utf-8", newline="\n") as f:
    cw = csv.writer(f, lineterminator="\n")  # group names contain commas -> must be quoted
    cw.writerow(["group", "run", "train_kl_last5", "clap_text_vs_base", "rm_ab_vs_base"])
    for r in rows: cw.writerow([r[0], r[1], f"{r[2]:.4f}", f"{r[3]:+.4f}", f"{r[4]:+.4f}"])

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "font.family": "DejaVu Sans"})
fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.0), sharey=True)
for ax, xi, xl in [(axs[0], 2, "training KL to reference (per-dimension mean, last 5 epochs)"),
                   (axs[1], 3, "CLAP text alignment change vs base (test)")]:
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.axhline(0, color=AXIS, lw=0.8)
    for g, c, mk, mem in G:
        pts = [r for r in rows if r[0] == g]
        x = [p[xi] for p in pts]; y = [p[4] for p in pts]
        if g.startswith("Standard DDPO, other") and xi == 2:
            sw = sorted([r for r in rows if r[1] in ("K30", "K10", "B1", "K02s1", "K01")], key=lambda r: r[xi])
            ax.plot([r[xi] for r in sw], [r[4] for r in sw], color=c, lw=1.2, alpha=0.55, zorder=1)
        if "longer" in g:  # hollow: same family, more epochs
            ax.scatter(x, y, s=50, marker=mk, facecolor="white", edgecolor=c, linewidth=1.6, zorder=3, label=g)
        else:
            ax.scatter(x, y, s=90 if mk == "*" else 52, marker=mk, color=c, edgecolor="white", linewidth=1.0,
                       zorder=3, label=g)
        for p in pts:
            if xi == 2 and p[1] in label:
                off = {"L120": (5, 4), "G2L": (-4, -13), "LAM05s2": (-10, 7)}.get(p[1], (5, -3))
                ax.annotate(label[p[1]], (p[xi], p[4]), xytext=off,
                            textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xlabel(xl)
axs[0].set_ylabel("rm_ab gain vs base (test, 2212 paired clips)")
axs[0].set_title("Reward vs KL to the reference", loc="left", color=INK, fontsize=10)
axs[1].set_title("Reward vs text alignment", loc="left", color=INK, fontsize=10)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8, labelcolor=INK2)
fig.tight_layout(rect=(0, 0.19, 1, 1))
fig.savefig(out_png, dpi=200, facecolor="white")
for r in rows: print(f"{r[1]:6s} kl={r[2]:.4f} clap={r[3]:+.4f} rm_ab={r[4]:+.4f}")
