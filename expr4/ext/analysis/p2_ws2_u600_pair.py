"""Same-card c=3 vs c=1 (600 rounds, s42): ws2 pair vs ws2 Base; 5090 pair vs 5090 Base (descriptive cross-card).

Usage: python ext/analysis/p2_ws2_u600_pair.py ARTIFACTS_DIR OUT.json
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # expr4/
from ext import phase2_paired_results as P
root = Path(sys.argv[1])
P.ARMS = {
    'base5070': ('P2_WS2_recover_X01b', 'base'), 'base5090': ('X01_cfg_1v7', 'base'),
    'w_c1': ('P2_WS2_NFT_boundary_c1_s42_u600/run/evd', None), 'w_c3': ('P2_WS2_NFT_boundary_c3_s42_u600/run/evd', None),
    'g_c1': ('P2_NFT_boundary_c1_s42_u600/run/evd', None), 'g_c3': ('P2_NFT_boundary_c3_s42_u600/run/evd', None),
}
P.CONTRASTS = {
    'ws2_c3_minus_c1': {'w_c3': 1, 'w_c1': -1}, 'ws2_c1_minus_base': {'w_c1': 1, 'base5070': -1}, 'ws2_c3_minus_base': {'w_c3': 1, 'base5070': -1},
    '5090_c3_minus_c1': {'g_c3': 1, 'g_c1': -1}, '5090_c1_minus_base': {'g_c1': 1, 'base5090': -1}, '5090_c3_minus_base': {'g_c3': 1, 'base5090': -1},
}
rep = P.bootstrap_report(root, 1000)
Path(sys.argv[2]).write_text(json.dumps(rep, indent=1), encoding="utf-8")
for k, v in rep["contrasts"].items():
    m = v["metrics"]
    gq = ""
    if k.endswith("_base"):
        ok = m['clap']['ci95'][0] >= -.01 and m['fad']['ci95'][1] <= .5 and m['kl_passt']['ci95'][1] <= .05
        imp = m['clap']['ci95'][0] > 0 or m['fad']['ci95'][1] < 0 or m['kl_passt']['ci95'][1] < 0
        gq = f" GQ={'PASS' if ok and imp else 'FAIL'}({ok},{imp})"
    print(f"{k:20s}", "  ".join(f"{x} {m[x]['delta']:+.3f} [{m[x]['ci95'][0]:+.3f},{m[x]['ci95'][1]:+.3f}]" for x in ("clap", "fad", "kl_passt", "m3")) + gq)
