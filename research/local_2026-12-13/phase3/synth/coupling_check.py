"""Calibrate the synthetic model against the real ACE-Step matched-gradient diagnostic (Prop. K3):
per group (1 prompt x G=4), decompose the NFT gradient at current == old into
  null (all weights 0.5), glob = g(A3) - null, loc = g(A6) - g(A3)
and report ||loc|| / ||glob||. Real A6-2560 s45 checkpoint: 0.04-0.16 (median 0.075).
CPU only. SYNTHETIC."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import synth_flow as sf  # noqa: E402


def grads(net, x0, p, w, t, eps, ref):
    net.zero_grad(set_to_none=True)
    noised = (1 - t)[:, None, None] * x0 + t[:, None, None] * eps
    cur = net(noised, t, p)
    with torch.no_grad():
        o = cur.detach().clone()
        rf = ref(noised, t, p)
    loss, _ = sf.nft_loss(cur, o, rf, x0, noised, t, w, beta=1., adv_clip=5., reference_coefficient=1e-4)
    loss.backward()
    return torch.cat([q.grad.reshape(-1) for q in net.parameters() if q.grad is not None])


def main(env_kind="E2", groups=24, seed=0):
    dev = "cpu"
    cache = Path(__file__).resolve().parents[1] / "cache" / "synth_v1"
    mu = sf.styles().to(dev)
    base = sf.Net().to(dev); base.load_state_dict(torch.load(cache / "base.pt", map_location=dev))
    meta = json.loads((cache / "meta.json").read_text())
    rm = None
    if env_kind == "E2":
        rm = sf.BinCNN().to(dev); rm.load_state_dict(torch.load(cache / "rm.pt", map_location=dev))
    env = sf.Env(env_kind, mu, dev, base, rm=rm, qstd=meta["q_bin_std"])
    ref = sf.Net().to(dev); ref.load_state_dict(base.state_dict()); ref.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    ratios, coss, sub = [], [], {}
    for k in range(groups):
        p = torch.full((4,), k % sf.P, dtype=torch.long)
        x0 = sf.sample(base, p, torch.randn(4, sf.FR, sf.C, generator=g))
        r = env.reward(x0, p, g)
        t = 0.02 + 0.96 * torch.rand(4, generator=g)
        eps = torch.randn(x0.shape, generator=g)
        out = {}
        for name, lam in (("null", None), ("A3", 0.0), ("A6", 1.0)):
            if lam is None:
                w = torch.full((4, sf.T), 0.5)
            else:
                w, _ = sf.cr.credit_weights(r, method="double_centered" if lam else "standard", strength=lam, adv_clip=5.)
            wf = w.float().repeat_interleave(sf.FPB, dim=1)
            out[name] = grads(base, x0, p, wf, t, eps, ref)
        glob, loc = out["A3"] - out["null"], out["A6"] - out["A3"]
        ratios.append(float(loc.norm() / glob.norm()))
        off = 0
        for nm, q in base.named_parameters():
            n = q.numel(); key = nm.split(".")[0] if not nm.startswith("enc") else ("enc.attn" if "self_attn" in nm else ("enc.ffn" if "linear" in nm else "enc.norm"))
            sub.setdefault(key, [0.0, 0.0]); sub[key][0] += float(loc[off:off+n].square().sum()); sub[key][1] += float(glob[off:off+n].square().sum()); off += n
        coss.append(float(torch.nn.functional.cosine_similarity(loc, glob, dim=0)))
    ratios.sort()
    res = {"env": env_kind, "groups": groups, "loc_over_glob_median": ratios[len(ratios) // 2],
           "loc_over_glob_q10_q90": [ratios[len(ratios) // 10], ratios[9 * len(ratios) // 10]],
           "cos_loc_glob_mean": sum(coss) / len(coss),
           "real_reference": "A6-2560 s45 matched: 0.04-0.16 (median 0.075)",
           "by_param_group_ratio_of_norms": {k: (v[0] / v[1]) ** 0.5 for k, v in sub.items()},
           "by_param_group_glob_energy_share": {k: v[1] / sum(u[1] for u in sub.values()) for k, v in sub.items()}}
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    out = [main(e) for e in ("E0", "E2")]
    Path(Path(__file__).resolve().parents[1] / "results" / "synth_coupling.json").write_text(json.dumps(out, indent=1))
