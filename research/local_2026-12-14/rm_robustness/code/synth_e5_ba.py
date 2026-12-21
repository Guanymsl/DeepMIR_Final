"""E5 (SYNTHETIC; E4 toy, not ACE-Step): bias-aware aggregation R0-body x temporal credit.  Pre-registered in
../E5_BA_PREREG.md before any E5 run.  R0-body: each sample's last TAIL bins of reward are replaced by the mean of its
first T - TAIL bins before the unchanged credit function runs, so A6's local credit on the tail is exactly 0 and the
global advantage sees only the body.  Arm key "r0body": true switches it on; everything else is synth_e4 / synth_flow.
usage: python synth_e5_ba.py --cfg JSON --out FILE
       python synth_e5_ba.py --selftest"""
import argparse, json
from pathlib import Path

import torch

import synth_e4 as e4          # sets the synth_flow import path and defines the E4 true quality
sf = e4.sf
_orig_credit = sf.credit


def r0_body(rewards):
    r = rewards.clone()
    r[..., -sf.TAIL:] = r[..., :-sf.TAIL].mean(-1, keepdim=True)
    return r


def credit_ba(rewards, arm, lam, running):
    return _orig_credit(r0_body(rewards) if arm.get("r0body") else rewards, arm, lam, running)


def selftest():
    g = torch.Generator().manual_seed(0)
    r = torch.randn(3, 4, sf.T, generator=g)
    w6, _ = credit_ba(r, {"name": "A6", "lam": 1, "r0body": True}, 1.0, None)
    w3, _ = credit_ba(r, {"name": "A3", "lam": 0, "r0body": True}, 0.0, None)
    tail = w6[..., -sf.TAIL:]
    ok1 = bool((tail - tail[..., :1]).abs().max() < 1e-6)             # tail weights constant within each sample
    ok2 = bool((tail[..., 0] - w3[..., 0]).abs().max() < 1e-6)        # and equal to the body-only global weight
    w6s, _ = credit_ba(r, {"name": "A6", "lam": 1}, 1.0, None)
    ok3 = bool((w6s[..., -sf.TAIL:] - w6s[..., -sf.TAIL:][..., :1]).abs().max() > 1e-3)   # standard A6 differs
    print("PASS" if ok1 else "FAIL", "R0-body: A6 tail weights constant within sample")
    print("PASS" if ok2 else "FAIL", "R0-body: A6 tail weight = A3-R0 (body-only global) weight")
    print("PASS" if ok3 else "FAIL", "control: standard A6 tail weights vary")
    return ok1 and ok2 and ok3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cache", default=str(e4.P3.parent / "cache" / "synth_v1"))
    a = ap.parse_args()
    sf.true_quality = e4.true_quality_e4
    sf.credit = credit_ba
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)
    torch.set_num_threads(3)
    cfg = json.loads(a.cfg)
    cfg.update(env="E3", quality="E4_nonlocal_tail", cpu=True, aggregation="r0body" if cfg["arm"].get("r0body") else "none")
    sf.run(cfg, Path(a.cache), Path(a.out))
