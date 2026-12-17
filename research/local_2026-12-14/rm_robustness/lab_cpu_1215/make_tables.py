"""Local: turn t1_results.json / t2_results.json (REAL panels) into the markdown tables used in RESULTS.md."""
import json
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
t1 = json.loads((D / "t1_results.json").read_text(encoding="utf-8"))
t2 = json.loads((D / "t2_results.json").read_text(encoding="utf-8"))
out = []
P = out.append


def f(b, nd=3, sign=True):
    if b is None or b.get("mean") is None:
        return "—"
    s = "+" if sign else ""
    return f"{b['mean']:{s}.{nd}f} [{b['ci95'][0]:{s}.{nd}f}, {b['ci95'][1]:{s}.{nd}f}]"


def excl(b):
    lo, hi = b["ci95"]
    return "*" if (lo > 0 or hi < 0) else ""


# ---------------- T1 ----------------
r = t1["reproduction"]
P("### T1 重現檢查(全部 264 個 clip,REAL)\n")
P("| 比較 | max |Δ| | mean |Δ| | median |Δ| | mean Δ |")
P("|---|---|---|---|---|")
for k, v in r.items():
    if "max_abs" in v:
        P(f"| {k} | {v['max_abs']:.2e} | {v['mean_abs']:.2e} | {v['median_abs']:.2e} | {v['mean_signed']:+.2e} |")
w = r["p2_minus_p1_waveform_snr_db"]
P(f"\nP2 與 P1 波形差:SNR 最小 {w['min']:.1f} dB、中位數 {w['median']:.1f} dB,最大單點差 {w['max_abs_sample_diff']:.2e}。\n")
P("clip 層級跨 checkpoint Pearson:" + ", ".join(f"{k} = {v:.3f}" for k, v in t1["clip_level_cross_checkpoint_pearson"].items()) + "\n")

COLS = [("stored_music", "已存 music"), ("music_P2", "music×P2"), ("music_P1", "music×P1"),
        ("sidecar_P2", "sidecar×P2"), ("sidecar_P1", "sidecar×P1"), ("stored_sidecar", "已存 sidecar")]
C1 = {46: ["A3-A0", "A6-A0", "R0A3-A0", "R0A6-A0", "PDA6-A0", "DMA6-A0", "A6-A3"],
      42: ["A3-A0", "A6-A0", "DDPO-A0", "A6-A3"]}
for win, label in (("center", "中央窗 [10,20) s"), ("win3", "三窗平均(0/10/20 s 起)")):
    P(f"### T1 配對對比,{label}(平均 [95% CI],* = CI 不含 0)\n")
    P("| seed | 對比 | " + " | ".join(c[1] for c in COLS) + " |")
    P("|---|---|" + "---|" * len(COLS))
    for seed, cs in C1.items():
        for c in cs:
            cells = []
            for k, _ in COLS:
                b = t1["contrasts"].get(f"s{seed}|{c}|{k}|{win}")
                cells.append((f(b) + excl(b)) if b else "—")
            P(f"| {seed} | {c} | " + " | ".join(cells) + " |")
    P("")
for win in ("w0", "w20"):
    P(f"### T1 單窗 {win}(起點 {'0' if win == 'w0' else '20'} s)A3−A0 / A6−A3\n")
    P("| seed | 對比 | music×P2 | music×P1 | sidecar×P2 | sidecar×P1 |")
    P("|---|---|---|---|---|---|")
    for seed in (46, 42):
        for c in ("A3-A0", "A6-A0", "A6-A3"):
            P(f"| {seed} | {c} | " + " | ".join(f(t1["contrasts"][f"s{seed}|{c}|{k}|{win}"]) for k in
                                                ("music_P2", "music_P1", "sidecar_P2", "sidecar_P1")) + " |")
    P("")
P("### T1 2×2 分解(對比的差;平均 [95% CI])\n")
P("| seed | 對比 | 窗 | checkpoint 主效應 (music−sidecar) | 前處理主效應 (P2−P1) | 交互作用 | 16-bit WAV 效應 (已存 sidecar − sidecar×P1) |")
P("|---|---|---|---|---|---|---|")
for seed, cs in C1.items():
    for c in cs:
        for win in ("center", "win3", "w20"):
            g = lambda nm: t1["decomposition"].get(f"s{seed}|{c}|{win}|{nm}")  # noqa: E731
            wv = g("wav16_effect(stored_sidecar - sidecar_P1)")
            P(f"| {seed} | {c} | {win} | {f(g('checkpoint_main(music-sidecar)'), 4)} | {f(g('preprocessing_main(P2-P1)'), 4)} | "
              f"{f(g('interaction'), 4)} | {f(wv, 4) if wv else '—'} |")
P("")
P("### T1 各臂平均(中央窗)\n")
P("| seed | 臂 | " + " | ".join(c[1] for c in COLS) + " |")
P("|---|---|" + "---|" * len(COLS))
for seed, arms in ((46, ["A0", "A3", "A6", "R0A3", "R0A6", "PDA6", "DMA6"]), (42, ["A0", "A3", "A6", "DDPO"])):
    for a in arms:
        P(f"| {seed} | {a} | " + " | ".join(f"{t1['means'][f's{seed}|{a}|{k}|center']['mean']:.4f}" for k, _ in COLS) + " |")
P("")

# ---------------- T2 ----------------
ck = t2["check_last1_rel_db_vs_stored"]
P(f"### T2 檢查:last1_rel_db(body 5–25 s 定義)vs 已存值:max |Δ| = {ck['max_abs']:.2e}(n = {ck['n_clips']})\n")
M = [("last1_rel_db_body024", "last1 dB", 2), ("last100_rel_db", "last100ms dB", 2), ("hard_cut", "硬切比例", 2),
     ("decay_slope_db_s", "末5s斜率 dB/s", 2), ("last100_minus_last1_db", "last100−last1 dB", 2),
     ("centroid_d_hz", "質心Δ Hz", 0), ("flatness_db_d", "平坦度Δ dB", 2), ("onset_rate_body", "onset/s 主體", 2),
     ("onset_rate_end5", "onset/s 末5s", 2), ("onset_d", "onsetΔ", 2)]
ARMS2 = [(46, a) for a in ("A0", "A3", "A6", "R0A3", "R0A6", "PDA6", "DMA6")] + \
        [(42, a) for a in ("A0", "A3", "A6", "DDPO")] + [(43, "A3"), (43, "A6"), (44, "A3"), (44, "A6")]
P("### T2 各臂平均(REAL,n = 24 / 臂)\n")
P("| seed | 臂 | " + " | ".join(m[1] for m in M) + " |")
P("|---|---|" + "---|" * len(M))
for s, a in ARMS2:
    P(f"| {s} | {a} | " + " | ".join(f"{t2['means'][f's{s}|{a}|{k}']['mean']:.{nd}f}" for k, _, nd in M) + " |")
P("")
C2 = {46: ["A3-A0", "A6-A0", "R0A3-A0", "R0A6-A0", "PDA6-A0", "DMA6-A0", "A6-A3", "R0A6-A6"],
      42: ["A3-A0", "A6-A0", "DDPO-A0", "A6-A3"], 43: ["A6-A3"], 44: ["A6-A3"]}
for group in (M[:5], M[5:]):
    P("### T2 配對對比(平均 [95% CI],* = CI 不含 0)\n")
    P("| seed | 對比 | " + " | ".join(m[1] for m in group) + " |")
    P("|---|---|" + "---|" * len(group))
    for s, cs in C2.items():
        for c in cs:
            P(f"| {s} | {c} | " + " | ".join(
                f(t2["contrasts"][f"s{s}|{c}|{k}"], nd) + excl(t2["contrasts"][f"s{s}|{c}|{k}"]) for k, _, nd in group) + " |")
    P("")
P("### T2 相關:last100ms 相對 dB vs 每秒 RM(seed 46)\n")
P("| 範圍 | 目標 | n | Pearson [CI] | Spearman [CI] | 同 prompt 內 Pearson [CI] |")
P("|---|---|---|---|---|---|")
def cf(v, nm):
    if nm not in v:
        return "—"
    lo, hi = v[f"{nm}_ci95"]
    ci = f"[{lo:+.3f}, {hi:+.3f}]" if lo is not None else "[—]"
    return f"{v[nm]:+.3f} {ci}"


for k, v in t2["correlations"].items():
    scope, tgt = k.split("|")[0] if k.startswith("pooled") else k.split("|")[1], k.split("~")[1]
    extra = f"(sd_x {v['sd_x']:.2f}, 相異值 {v['n_distinct_x']})"
    P(f"| {scope} {extra} | {tgt} | {v['n_clips']} | {cf(v, 'pearson')} | {cf(v, 'spearman')} | {cf(v, 'pearson_within_prompt')} |")
P("")
P("### T2 平均包絡(dB re 0–24 s 主體;50 ms 幀的 dB 在每段內平均)\n")
segs = [(20, 24), (24, 25), (25, 26), (26, 27), (27, 28), (28, 29), (29, 29.5), (29.5, 29.9), (29.9, 30)]
P("| seed | 臂 | " + " | ".join(f"{a:g}–{b:g}s" for a, b in segs) + " |")
P("|---|---|" + "---|" * len(segs))
for s, a in ARMS2:
    e = t2["mean_envelope_db_re_body_50ms"][f"s{s}|{a}"]
    vals = []
    for lo, hi in segs:
        i0, i1 = int(round(lo / .05)), int(round(hi / .05))
        seg = e[i0:i1]
        vals.append(f"{sum(seg) / len(seg):.1f}")
    P(f"| {s} | {a} | " + " | ".join(vals) + " |")
(D / "tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print(f"wrote tables.md ({len(out)} lines)")
