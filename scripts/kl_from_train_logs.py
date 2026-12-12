"""Training-KL summary for the Reward-KL figure: reads runs/ddpo/*/train_log.jsonl (run from the data root,
CPU only) and prints JSON {"<tag>|<run dir>": {ep, kl_last5, kl_ep116_120, kl_ep176_180, kl_ep56_60, std0, std60}}.
kl = per-step Gaussian KL of the SDE transition to the reference, mean over latent dims (see lc_report.md).
Usage: python kl_from_train_logs.py > kl_all.json"""
import glob, json, os
out = {}
for d in sorted(glob.glob("runs/ddpo/*/train_log.jsonl")):
    run = os.path.basename(os.path.dirname(d)); tag = run.split("_")[0]
    L = [json.loads(x) for x in open(d) if x.strip()]
    kl = [r.get("kl") for r in L]
    def m(a, b):
        v = [x for x in kl[a:b] if isinstance(x, (int, float)) and x == x]
        return sum(v) / len(v) if v else None
    out[tag + "|" + run] = {"ep": len(L), "kl_last5": m(-5, None), "kl_ep116_120": m(115, 120),
                            "kl_ep176_180": m(175, 180), "kl_ep56_60": m(55, 60),
                            "std0": L[0].get("train_reward_std") if L else None,
                            "std60": L[60].get("train_reward_std") if len(L) > 60 else None}
print(json.dumps(out))
