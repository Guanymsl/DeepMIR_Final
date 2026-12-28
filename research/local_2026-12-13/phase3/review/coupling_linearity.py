"""Is the leverage Lambda = median ||g_loc||/||g_glob|| (synth/coupling_check.py, lambda = 1) linear in lambda?
Clipping saturates part of the lambda=1 credit; compare Lambda(lambda)/lambda for small lambda. CPU only."""
import json, os, sys
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
P3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3 / "synth"))
import synth_flow as sf
from coupling_check import grads

cache = P3 / "cache" / "synth_v1"
mu = sf.styles(); base = sf.Net(); base.load_state_dict(torch.load(cache / "base.pt", map_location="cpu"))
meta = json.loads((cache / "meta.json").read_text())
ref = sf.Net(); ref.load_state_dict(base.state_dict()); ref.requires_grad_(False)
res = {}
for kind in ("E0", "E2"):
    rm = None
    if kind == "E2":
        rm = sf.BinCNN(); rm.load_state_dict(torch.load(cache / "rm.pt", map_location="cpu"))
    env = sf.Env(kind, mu, "cpu", base, rm=rm, qstd=meta["q_bin_std"])
    g = torch.Generator().manual_seed(0)
    lams = (0.05, 0.25, 1.0)
    ratios = {l: [] for l in lams}; sat = {l: [] for l in lams}
    for k in range(24):
        p = torch.full((4,), k % sf.P, dtype=torch.long)
        x0 = sf.sample(base, p, torch.randn(4, sf.FR, sf.C, generator=g))
        r = env.reward(x0, p, g)
        t = 0.02 + 0.96 * torch.rand(4, generator=g); eps = torch.randn(x0.shape, generator=g)
        w3, _ = sf.cr.credit_weights(r, method="standard", strength=0., adv_clip=5.)
        g3 = grads(base, x0, p, w3.float().repeat_interleave(sf.FPB, 1), t, eps, ref)
        for l in lams:
            w6, st = sf.cr.credit_weights(r, method="double_centered", strength=l, adv_clip=5.)
            g6 = grads(base, x0, p, w6.float().repeat_interleave(sf.FPB, 1), t, eps, ref)
            ratios[l].append(float((g6 - g3).norm() / g3.norm())); sat[l].append(float(st["saturation_ratio"]))
    res[kind] = {str(l): {"median_ratio_over_lambda": sorted(v)[len(v) // 2] / l,
                          "mean_saturation": sum(sat[l]) / len(sat[l])} for l, v in ratios.items()}
print(json.dumps(res, indent=1))
(P3 / "review" / "coupling_linearity.json").write_text(json.dumps(res, indent=1))
