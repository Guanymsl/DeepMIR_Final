"""Same-card treatment contrasts: ws2 R01/R02 vs ws2 Base, and 5090 R03/R04 vs 5090 Base (descriptive).

Usage: python ext/analysis/p2_ws2_same_card.py ARTIFACTS_DIR OUT.json
(ARTIFACTS_DIR holds P2_WS2_rep_evd, P2_WS2_recover_X01b, X01_cfg_1v7, X09_rep_evd and reference.npz/.json.)
"""
import json, sys, hashlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # expr4/
from ext import phase2_paired_results as P
root = Path(sys.argv[1])
for d in ("P2_WS2_rep_evd", "P2_WS2_recover_X01b"):
    st = json.loads((root/d/"STATUS.json").read_text(encoding="utf-8"))
    for name in ("per_clip.csv", "_features.npz"):
        want = st["outputs"].get(f"ext/{d}/{name}")
        got = hashlib.sha256((root/d/name).read_bytes()).hexdigest()
        print(d, name, "sha OK" if want == got else f"sha MISMATCH want={want} got={got}")
P.ARMS = {
    'base5070': ('P2_WS2_recover_X01b', 'base'),
    'r01': ('P2_WS2_rep_evd', 'rep:R01_nft_rep5070:nft_u200'),
    'r02': ('P2_WS2_rep_evd', 'rep:R02_ddpo_rep5070:ddpo_u200'),
    'base5090': ('X01_cfg_1v7', 'base'),
    'r03': ('X09_rep_evd', 'rep:R03_nft_rep5090:nft_u200'),
    'r04': ('X09_rep_evd', 'rep:R04_ddpo_rep5090:ddpo_u200'),
}
P.CONTRASTS = {
    'ws2_R01_nft_minus_base': {'r01': 1, 'base5070': -1},
    'ws2_R02_ddpo_minus_base': {'r02': 1, 'base5070': -1},
    'ws2_R01_minus_R02': {'r01': 1, 'r02': -1},
    '5090_R03_nft_minus_base': {'r03': 1, 'base5090': -1},
    '5090_R04_ddpo_minus_base': {'r04': 1, 'base5090': -1},
    '5090_R03_minus_R04': {'r03': 1, 'r04': -1},
    'base_5070_minus_5090_descriptive': {'base5070': 1, 'base5090': -1},
}
rep = P.bootstrap_report(root, 1000)
Path(sys.argv[2]).write_text(json.dumps(rep, indent=1), encoding="utf-8")
for k, v in rep["contrasts"].items():
    m = v["metrics"]
    print(f"{k:34s}", "  ".join(f"{x} {m[x]['delta']:+.4f} [{m[x]['ci95'][0]:+.4f},{m[x]['ci95'][1]:+.4f}]" for x in ("clap", "fad", "kl_passt", "m3")))
