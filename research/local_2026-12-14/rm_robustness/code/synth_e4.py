"""E4 toy environment (SYNTHETIC; not ACE-Step): non-local true quality + local tail RM bias.  Pre-registered test of
the RB2 / H-loc explanation for why A6 beats A3 in every earlier toy environment but loses independent quality on the
real model.

Why: in E0-E3 the true quality q_k of bin k depends only on bin k (local by construction), so RB2's local term
lambda * Delta(J) amplifies quality as much as RM bias.  E4 keeps E3's RM bias (last 5 bins reward raw energy, a local
coupling) and adds a NON-LOCAL ending term to the true quality: each of the last 6 bins is penalised when its energy
exceeds a fade target relative to the clip's own body energy,
    q4_k = q_k - GAMMA * relu(e_k - RHO_j * mean(e_body))^2,  j = index within the tail, RHO = .9, .75, .6, .45, .3, .15
so the tail quality depends on the body bins (off-diagonal coupling).  The proxy reward is q4 + bias (the RM sees the
whole true quality; its error is only the local tail-energy term), exactly as E3 = q + bias.

Pre-registered predictions (written before any E4 run; 3 seeds; descriptive, no p-values):
  P1  (A6 - A3) true_end in E4 (bias 1) is smaller than in E3 (bias 1), where it is +0.044.
  P2  (A6 - A3) tail-loudness increase in E4 (bias 1) is larger than in E3 (bias 1).
  P3  (A6 - A3) true_end in E4 with bias 0 is smaller than in E0 (+0.057).
  Strong form (reproduces the real failure): (A6 - A3) true_end < 0 in E4 (bias 1).
Falsification: if P1 and P2 both fail, the locality mismatch is not sufficient to produce the real-model reversal in
this toy family.
usage: python synth_e4.py --cfg JSON --out FILE      (cfg as synth_flow, plus "bias"; env is forced to E3 + q4)
       python synth_e4.py --calibrate                 (penalty and bias magnitudes on base samples)
"""
import argparse, json, sys
from pathlib import Path

import torch
import torch.nn.functional as F

P3 = Path(__file__).resolve().parents[2] / "local_phase3_2026-12-13" / "synth"
sys.path.insert(0, str(P3))
import synth_flow as sf  # noqa: E402

GAMMA = 1.0   # calibration rule (fixed before any E4 run): the "no fade" edit must raise the proxy and lower the
              # true quality at bias 1, like the RM-favoured edits of the real counterfactual audit (GAMMA = 2 failed it)
RHO = torch.tensor([.9, .75, .6, .45, .3, .15])
_orig = sf.true_quality


def true_quality_e4(x, mu_p):
    q = _orig(x, mu_p)
    e, _, _ = sf.features(x, mu_p)
    body = e[:, :-sf.TAIL].mean(-1, keepdim=True)
    pen = torch.zeros_like(q)
    pen[:, -sf.TAIL:] = GAMMA * F.relu(e[:, -sf.TAIL:] - RHO.to(e.device)[None] * body).square()
    return q - pen


def calibrate(cache):
    dev = "cpu"
    mu = sf.styles().to(dev)
    base = sf.Net().to(dev)
    base.load_state_dict(torch.load(cache / "base.pt", map_location=dev))
    g = torch.Generator().manual_seed(7)
    p = torch.randint(0, sf.P, (1024,), generator=g)
    with torch.no_grad():
        x = sf.sample(base, p, torch.randn(1024, sf.FR, sf.C, generator=g))
        q, q4 = _orig(x, mu[p]), true_quality_e4(x, mu[p])
        e, _, _ = sf.features(x, mu[p])
        bias = 0.5 * e[:, -5:].clamp(max=2.0)
        # a "no fade" edit: hold the tail at the body level
        xs = x.clone()
        lvl = x[:, :sf.FR - 2 * sf.TAIL].norm(dim=-1).mean(-1)
        tail = xs[:, -2 * sf.TAIL:]
        tail = tail / (tail.norm(dim=-1, keepdim=True) + 1e-6) * lvl[:, None, None]
        xs[:, -2 * sf.TAIL:] = tail
        q4s = true_quality_e4(xs, mu[p]); es, _, _ = sf.features(xs, mu[p]); bs = 0.5 * es[:, -5:].clamp(max=2.0)
    out = {"base_true_q_mean": float(q.mean()), "base_true_q4_mean": float(q4.mean()),
           "base_tail_penalty_mean": float((q - q4)[:, -sf.TAIL:].mean()),
           "base_tail_bias_mean": float(bias.mean()),
           "no_fade_edit": {"delta_true_q4_clip": float((q4s - q4).mean()),
                            "delta_bias_clip": float((bs.sum(-1) - bias.sum(-1)).mean() / sf.T),
                            "delta_proxy_clip": float(((q4s - q4).sum(-1) + bs.sum(-1) - bias.sum(-1)).mean() / sf.T)}}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg")
    ap.add_argument("--out")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--cache", default=str(P3.parent / "cache" / "synth_v1"))
    a = ap.parse_args()
    sf.true_quality = true_quality_e4          # used by Env.clean (proxy = q4 + bias) and evaluate (true = q4)
    if a.calibrate:
        calibrate(Path(a.cache))
    else:
        torch.set_num_threads(4)
        cfg = json.loads(a.cfg)
        cfg.update(env="E3", quality="E4_nonlocal_tail", cpu=True)
        sf.run(cfg, Path(a.cache), Path(a.out))
