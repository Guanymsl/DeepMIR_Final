"""DDPO round-200 modern beta=.04 vs Base, vs historical T01/T02, and beta=.02 vs modern beta=.04 (D100, prompt-paired).

Usage: python ext/analysis/p2_ddpo_r200.py TMP_DIR OUT.json
(TMP_DIR holds expr4_phase2_inputs/paired19, expr4_phase2_inputs/paired20 and expr4_phase2_wave25e/evidence.)
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # expr4/
from ext import phase2_paired_results as P
B = Path(sys.argv[1]); p20 = B/"expr4_phase2_inputs"/"paired20"; p19 = B/"expr4_phase2_inputs"/"paired19"; ev = B/"expr4_phase2_wave25e"/"evidence"
P.ARMS = {
    'base': (str(p19/"X01_cfg_1v7"), 'base'),
    'm43': (str(p20/"P2_DDPO_modern_formal_r200"), 'ext:P2_DDPO_formal_s43_u600:r200'),
    'm44': (str(p20/"P2_DDPO_modern_formal_r200"), 'ext:P2_DDPO_formal_s44_u600:r200'),
    't01': (str(ev/"T01"/"run"/"evd"), None), 't02': (str(ev/"T02"/"run"/"evd"), None),
    'k43': (str(ev/"P2_DDPO_kl02_s43"/"run"/"evd"), None), 'k44': (str(ev/"P2_DDPO_kl02_s44"/"run"/"evd"), None),
}
P.CONTRASTS = {
    'modern_b04_s43_minus_base': {'m43': 1, 'base': -1}, 'modern_b04_s44_minus_base': {'m44': 1, 'base': -1},
    'modern_minus_old_b04_s43': {'m43': 1, 't01': -1}, 'modern_minus_old_b04_s44': {'m44': 1, 't02': -1},
    'b02_minus_modern_b04_s43': {'k43': 1, 'm43': -1}, 'b02_minus_modern_b04_s44': {'k44': 1, 'm44': -1},
    'b02_minus_old_b04_s43': {'k43': 1, 't01': -1}, 'b02_minus_old_b04_s44': {'k44': 1, 't02': -1},
    'old_b04_s43_minus_base': {'t01': 1, 'base': -1}, 'old_b04_s44_minus_base': {'t02': 1, 'base': -1},
}
rep = P.bootstrap_report(p19, 1000)
Path(sys.argv[2]).write_text(json.dumps(rep, indent=1), encoding="utf-8")
for k, v in rep["contrasts"].items():
    m = v["metrics"]
    gq = ""
    if k.endswith("_minus_base"):
        ok = m['clap']['ci95'][0] >= -.01 and m['fad']['ci95'][1] <= .5 and m['kl_passt']['ci95'][1] <= .05
        imp = m['clap']['ci95'][0] > 0 or m['fad']['ci95'][1] < 0 or m['kl_passt']['ci95'][1] < 0
        gq = f"  GQ={'PASS' if ok and imp else 'FAIL'}(noninf={ok},improve={imp})"
    print(f"{k:28s}", "  ".join(f"{x} {m[x]['delta']:+.4f} [{m[x]['ci95'][0]:+.4f},{m[x]['ci95'][1]:+.4f}]" for x in ("clap", "fad", "kl_passt", "m3")) + gq)
