"""Train / val summary of the LC runs and the rms_split sanity arms (reads train_log / eval_log only).
Usage (CPU):  python scripts/lc_summary.py > notes/lc_data/lc_summary.txt"""
import json, os
import numpy as np
B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (README: layout)
D = os.path.join(B, "runs", "ddpo")
def rows(d, f):
    p = os.path.join(D, d, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
print("== sanity: rms_split ('first half louder'), clip reward = mean window reward; lambda 0 vs 1 vs 1 with the local credit shuffled in the group")
for d in ("SAN_rms_lam0", "SAN_rms_lam1", "SAN_rms_shuf"):
    tr, ev = rows(d, "train_log.jsonl"), rows(d, "eval_log.jsonl")
    if not tr:
        print(d, "MISSING"); continue
    t = np.array([r["train_temporal"] for r in tr])
    print(f"{d}: epochs {len(tr)}  train R first5 {t[:5].mean():+.2f}  last5 {t[-5:].mean():+.2f}  "
          f"rms_db last5 {np.mean([r['train_rms_db'] for r in tr[-5:]]):+.2f}  masked {np.mean([r.get('masked', 0) for r in tr]):.3f} "
          f"masked_first {np.mean([r.get('masked_first', 0) for r in tr]):.4f} "
          f"seg_dev_first {np.mean([r.get('ratio_dev_seg_first', 0) for r in tr]):.2e}")
    for r in ev:
        print(f"   val ep{r['epoch']:3d} win_mean {r['win_mean']:+.2f} +- {r['win_mean_se']:.2f}  win_r {r['win_r']}  "
              f"rms_db {r['rms_db']:+.2f} silence {r['silence_frac']:.3f} rm_ab {r['rm_ab']:+.3f} clap {r['clap_text']:.3f}")
print("\n== LC main runs (val: 64 prompts x 2 seeds)")
for d in ("LC0_rmab_kl004_lam1_s0", "LC1_rmab_kl004_lam1_s1", "LC2_rmab_kl004_lam1_s2"):
    tr, ev = rows(d, "train_log.jsonl"), rows(d, "eval_log.jsonl")
    if not tr:
        print(d, "MISSING"); continue
    k = lambda key: np.mean([r.get(key, np.nan) for r in tr[-10:]])
    print(f"{d}: epochs {len(tr)} wall {tr[-1]['wall_h']}h  last10: adv_loc_rms {k('adv_loc_rms'):.3f} "
          f"clipfrac {k('clipfrac'):.3f} masked {k('masked'):.3f} masked_first {k('masked_first'):.4f} "
          f"seg_dev {k('ratio_dev_seg'):.2e} seg_dev_first {k('ratio_dev_seg_first'):.2e} "
          f"kl {k('kl'):.4f} win_within_sd {k('win_within_sd'):.3f} between_sd {k('win_between_sd'):.3f} mem {max(r['mem_gib'] for r in tr)}G")
    for r in ev:
        print(f"   val ep{r['epoch']:3d} rm_ab {r['rm_ab']:+.4f} win_mean {r.get('win_mean', float('nan')):+.4f} "
              f"win_r {r.get('win_r')} clap {r['clap_text']:.4f} PQ {r['PQ']:.3f}")
