"""Waves 25k/25l/25n: adaptive reference (AR) screens and training variability, prompt-paired on D100.

Arms missing locally are skipped, so this runs as results arrive.  GQ rows (arm - same-card Base) use the Phase-2
bounds: CLAP lower >= -.01, FAD upper <= +.50, KL upper <= +.05, plus one independent improvement.
Variability rows: same-fingerprint formal NFT s42 reruns (5090: 1686 + rep2 + rep3; 5070 Ti: R01 + ctrl + rep3).

Usage: python ext/analysis/p2_ar_var.py ARTIFACTS_DIR OUT.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # expr4/
from ext import phase2_paired_results as P

root, dest = Path(sys.argv[1]), Path(sys.argv[2])
E = lambda i: (f"{i}/run/evd", None)
arms = {
    'base5090': ('X01_cfg_1v7', 'base'), 'base5070': ('P2_WS2_recover_X01b', 'base'),
    'w1686': E('P2_Q4_modern_base_s42'), 'w5090_2': E('P2_VAR_nft_formal_s42_5090_rep2'),
    'w5090_3': E('P2_VAR_nft_formal_s42_5090_rep3'), 'c1_5090': E('P2_Q4_modern_highstrong_s42'),
    'r01': ('P2_WS2_rep_evd', 'rep:R01_nft_rep5070:nft_u200'), 'ctrl': E('P2_WS2_ctrl_weak_s42_u200'),
    'wws2_3': E('P2_VAR_nft_formal_s42_ws2_rep3'), 'c1_ws2': E('P2_WS2_strong_s42_u200'),
}
for c in ('pi', 'dual', 'prop'):
    arms[f'ar_{c}'] = E(f'P2_AR_{c}_d12_s42')
for d in ('06', '24'):
    arms[f'arws2_pi_{d}'] = E(f'P2_AR_WS2_pi_d{d}_s42')
have = {k: v for k, v in arms.items() if (root / v[0]).exists()}
con = {}
for a in [k for k in have if k.startswith('ar_')] + ['c1_5090', 'w1686', 'w5090_2', 'w5090_3']:
    con[f'{a}_minus_base'] = {a: 1, 'base5090': -1}
for a in [k for k in have if k.startswith('arws2_')] + ['c1_ws2', 'ctrl', 'wws2_3']:
    con[f'{a}_minus_base'] = {a: 1, 'base5070': -1}
for a in [k for k in have if k.startswith('ar_')]:
    con[f'{a}_minus_c1'] = {a: 1, 'c1_5090': -1}
for a in [k for k in have if k.startswith('arws2_')]:
    con[f'{a}_minus_c1'] = {a: 1, 'c1_ws2': -1}
con.update({'var5090_rep2_minus_1686': {'w5090_2': 1, 'w1686': -1}, 'var5090_rep3_minus_1686': {'w5090_3': 1, 'w1686': -1},
            'var5090_rep3_minus_rep2': {'w5090_3': 1, 'w5090_2': -1}, 'varws2_ctrl_minus_r01': {'ctrl': 1, 'r01': -1},
            'varws2_rep3_minus_r01': {'wws2_3': 1, 'r01': -1}, 'varws2_rep3_minus_ctrl': {'wws2_3': 1, 'ctrl': -1}})
P.ARMS = have
P.CONTRASTS = {k: v for k, v in con.items() if all(a in have for a in v)}
rep = P.bootstrap_report(root, 1000)
dest.write_text(json.dumps(rep, indent=1), encoding="utf-8")
for k, v in rep["contrasts"].items():
    m = v["metrics"]
    gq = ""
    if k.endswith("_base"):
        ok = m['clap']['ci95'][0] >= -.01 and m['fad']['ci95'][1] <= .5 and m['kl_passt']['ci95'][1] <= .05
        imp = m['clap']['ci95'][0] > 0 or m['fad']['ci95'][1] < 0 or m['kl_passt']['ci95'][1] < 0
        gq = f" GQ={'PASS' if ok and imp else ('NONINF' if ok else 'FAIL')}"
    print(f"{k:26s}", "  ".join(f"{x} {m[x]['delta']:+.3f} [{m[x]['ci95'][0]:+.3f},{m[x]['ci95'][1]:+.3f}]"
                                 for x in ("clap", "fad", "kl_passt", "m3") if x in m)
          + (f"  cen {m['centroid_hz']['delta']:+.0f}" if 'centroid_hz' in m else "") + gq)
