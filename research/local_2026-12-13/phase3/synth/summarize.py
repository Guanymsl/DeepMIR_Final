"""Compact summary of all finished synthetic runs (screen1/2/3): per env x arm x bias x N, mean over seeds of
true_end, true_peak, drop from peak, tail loudness end, proxy-true gap end. SYNTHETIC. Writes results/SYNTH_TABLE.md."""
import glob, json, collections, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
agg = collections.defaultdict(list)
for f in glob.glob(str(ROOT / "results/screen*/*.json")):
    try: d = json.load(open(f))
    except Exception: continue
    c = d["cfg"]; r = [x for x in d["rows"] if "true" in x]
    if not r: continue
    key = (c["env"], c.get("bias", 1.0), c.get("updates"), c["arm"]["name"])
    pk = max(r, key=lambda x: x["true"])
    agg[key].append({"seed": c["seed"], "end": r[-1]["true"], "peak": pk["true"], "drop": pk["true"] - r[-1]["true"],
                     "loud_tail": r[-1]["loud_tail"], "true_tail": r[-1]["true_tail"], "gap": r[-1]["proxy"] - r[-1]["true"]})
lines = ["# 合成結果總表(SYNTHETIC;自動產生)", "", "每格為各 seed 平均;n = seed 數。", "",
         "| env | bias | N | arm | n | true_end | true_peak | drop | true_tail | loud_tail | gap |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for k in sorted(agg, key=lambda k: (k[0], k[1], k[2], k[3])):
    v = agg[k]; m = lambda f: st.mean(x[f] for x in v)
    sd = f"±{st.stdev([x['end'] for x in v]):.3f}" if len(v) > 1 else ""
    lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(v)} | {m('end'):.3f}{sd} | {m('peak'):.3f} | {m('drop'):.3f} | {m('true_tail'):.3f} | {m('loud_tail'):.3f} | {m('gap'):.3f} |")
(ROOT / "results/SYNTH_TABLE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
