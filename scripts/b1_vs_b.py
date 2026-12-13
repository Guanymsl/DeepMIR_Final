"""Paired B1 - B on the test set (same prompts, same seeds, both generated on the same 5070 Ti).
Uses make_report's own loader so rm_dragon(_so) are rescored exactly as in the report.
Bootstrap resamples prompts (clusters of 4 seeds), 10000 reps.
Sanity: also prints B1 - base and B - base, to compare with the raw report."""
import json, os, random, sys

B = (os.environ.get("DEEPMIR_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root (README: layout)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import make_report as mr  # noqa: E402

METRICS = ["rm_ab", "rm_dragon", "rm_dragon_so", "clap_text", "PQ", "CE", "CU", "PC", "rms_db", "silence_frac"]
info = json.load(open(f"{B}/report/report.json"))["cross_rm_heads"]
heads = {}
for name, v in info.items():
    if "path" in v:
        dk = torch.load(v["path"], map_location="cpu", weights_only=True)
        heads[name] = (dk["Z"].float(), dk["alpha"].float(), float(dk["config"]["gamma"]))
print("heads", {k: v.get("config") for k, v in info.items()})
R = {t: mr.load_gen(f"{B}/runs/eval/{d}", heads) for t, d in [("B1", "B1_test"), ("B", "B_test"), ("base", "base_test")]}


def diff(x, y):
    a, b = R[x], R[y]
    keys = sorted(set(a) & set(b))
    print(f"\n{x} - {y}: pairs {len(keys)}")
    random.seed(0)
    for m in METRICS:
        by_p = {}
        for kk in keys:
            va, vb = a[kk].get(m), b[kk].get(m)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va == va and vb == vb:
                by_p.setdefault(kk[0], []).append(va - vb)
        ps = list(by_p)
        if not ps:
            print(f"  {m}: missing")
            continue
        n = sum(len(v) for v in by_p.values())
        mean = sum(sum(v) for v in by_p.values()) / n
        boots = []
        for _ in range(10000):
            s = c = 0
            for p in random.choices(ps, k=len(ps)):
                s += sum(by_p[p]); c += len(by_p[p])
            boots.append(s / c)
        boots.sort()
        lo, hi = boots[249], boots[9749]
        print(f"  {m}: n={n} {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] {'*' if lo > 0 or hi < 0 else ''}")


diff("B1", "B")
diff("B1", "base")
diff("B", "base")
