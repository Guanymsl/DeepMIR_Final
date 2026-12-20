"""Wave 25i (RTX 5070 Ti, s42, 200 rounds): stratified-timestep NFT (TS) vs the same-card formal control (ctrl).

Primary contrast TS - ctrl (pre-registered in PHASE2_W25I_PREREG.md); ctrl - R01 is a same-card, same-fingerprint
reproducibility check (R01 = the earlier 5070 Ti reproduction of formal NFT); arm - Base rows are the GQ screen.
Prompt-paired bootstrap (ext.phase2_paired_results). Arms missing locally are skipped.

Usage: python ext/analysis/p2_ws2_ts.py ARTIFACTS_DIR OUT.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # expr4/
from ext import phase2_paired_results as P

root, dest = Path(sys.argv[1]), Path(sys.argv[2])
arms = {
    'base5070': ('P2_WS2_recover_X01b', 'base'),
    'r01': ('P2_WS2_rep_evd', 'rep:R01_nft_rep5070:nft_u200'),
    'ctrl': ('P2_WS2_ctrl_weak_s42_u200/run/evd', None),
    'ts': ('P2_WS2_TS_s42_u200/run/evd', None),
}
have = {k: v for k, v in arms.items() if (root / v[0]).exists()}
contrasts = {
    'ts_minus_ctrl': {'ts': 1, 'ctrl': -1},
    'ctrl_minus_r01_repro': {'ctrl': 1, 'r01': -1},
    'ctrl_minus_base': {'ctrl': 1, 'base5070': -1},
    'ts_minus_base': {'ts': 1, 'base5070': -1},
}
P.ARMS = have
P.CONTRASTS = {k: v for k, v in contrasts.items() if all(a in have for a in v)}
rep = P.bootstrap_report(root, 1000)
dest.write_text(json.dumps(rep, indent=1), encoding="utf-8")
for k, v in rep["contrasts"].items():
    m = v["metrics"]
    gq = ""
    if k.endswith("_base"):
        ok = m['clap']['ci95'][0] >= -.01 and m['fad']['ci95'][1] <= .5 and m['kl_passt']['ci95'][1] <= .05
        imp = m['clap']['ci95'][0] > 0 or m['fad']['ci95'][1] < 0 or m['kl_passt']['ci95'][1] < 0
        gq = f" GQ={'PASS' if ok and imp else 'FAIL'}"
    print(f"{k:22s}", "  ".join(f"{x} {m[x]['delta']:+.3f} [{m[x]['ci95'][0]:+.3f},{m[x]['ci95'][1]:+.3f}]"
                                 for x in ("clap", "fad", "kl_passt", "m3", "centroid_hz") if x in m) + gq)
