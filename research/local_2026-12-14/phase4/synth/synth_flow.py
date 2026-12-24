"""Phase IV synthetic arms on the Phase III testbed (SYNTHETIC; not ACE-Step).
Loads ../local_phase3_2026-12-13/synth/synth_flow.py read-only as module sf3 and patches two hooks:
  credit()   new credit families; t-dependent arms stash a bank of weights, one per noise bucket
  nft_loss() picks each sample's weight row by its sampled noise level t; the orth arm returns a surrogate loss whose
             gradient is g(w_A3) + P_perp(g_loc) with g_loc = g(w_A6) - g(w_A3), g_glob = g(w_A3) - g(0.5) (exact: the
             NFT loss is linear in w at fixed theta).
Arms (cfg["arm"]):
  {"band": B}                 band credit  c_im = sum_{|k-m|<=B}(r_ik - mean_g r_gk) / (min(2B+1,T) std_G(R))
                              (B=0 == A6 lam=1, B>=T-1 == A3; constant denominator = equal in-band pair weights)
  {"tband": [B_lo, B_mid, B_hi], "fixD": D}   band width by noise bucket t<.35 / .35-.7 / >=.7 (t=1 is noise);
                              fixD = shared denominator (constant gradient scale across t; Codex review 12-14)
  {"tlam": [l_lo, l_mid, l_hi]}    A6 lambda by noise bucket
  {"orth": true, "lam": 1}    A6 with the local gradient orthogonalised against the batch clip-level gradient
  {"diag": true, "lam": 1}    plain A6, but logs cos(g_loc, g_glob) per micro-step (leakage trajectory)"""
import argparse, importlib.util, json, sys
from pathlib import Path
import torch
P3 = Path(__file__).resolve().parents[2] / "local_phase3_2026-12-13" / "synth"
spec = importlib.util.spec_from_file_location("sf3", P3 / "synth_flow.py")
sf = importlib.util.module_from_spec(spec); sys.modules["sf3"] = sf; spec.loader.exec_module(sf)
_orig_credit, _orig_nft = sf.credit, sf.nft_loss
STASH, NETS, LEAK = {}, [], []
EDGES = (0.35, 0.7)

class RegNet(sf.Net):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); NETS.append(self)
sf.Net = RegNet

def band_weights(r, B, D=None):
    r = r.double(); Bb, G, T = r.shape
    R = r.mean(-1); s = R.std(-1, unbiased=False)[:, None, None]
    rc = r - r.mean(1, keepdim=True)
    cs = torch.cat([torch.zeros_like(rc[..., :1]), rc.cumsum(-1)], -1)
    m = torch.arange(T, device=r.device); lo = (m - B).clamp(min=0); hi = (m + B).clamp(max=T - 1)
    # constant denominator min(2B+1, T): every in-band pair gets the same weight (E4 unbiasedness); edge positions get
    # fewer terms instead of being up-weighted (dividing by the truncated count would over-weight the tail)
    # D (fixD): one denominator shared by every noise bucket, so the gradient scale does not change with t
    # (each bucket then estimates the same multiple (T/D)·mu when the true influence lies inside its band)
    avg = (cs[..., hi + 1] - cs[..., lo]) / float(D if D else min(2 * B + 1, T))
    c = avg / (s + 1e-4)
    return (0.5 + c / 10).clamp(0, 1)

def huber_weights(r, k, lam):
    """Bounded-influence local credit (robust-estimation thread, 12-14). Per batch item: take the A6 decomposition
    a_i + lam * l_ik from the vendored credit code, clip l at c = k * 1.4826 * MAD(l) (MAD over the G x T cell), then
    double-centre again (sum over time = 0 per sample, sum over the group = 0 per second) so the whole-clip push is
    untouched. k = inf reproduces A6 exactly (tested). Weight map as in the ltail arm: w = clamp(0.5 + a/10, 0, 1)."""
    ws = []
    for b in range(r.shape[0]):
        _, st = sf.cr.credit_weights(r[b], method="double_centered", strength=1.0, adv_clip=5.)
        loc = st["local_advantage"].double()
        mad = (loc - loc.median()).abs().median() * 1.4826
        c = k * float(mad) if float(mad) > 0 else float("inf")
        h = loc.clamp(-c, c)
        h = h - h.mean(-1, keepdim=True) - h.mean(0, keepdim=True) + h.mean()
        a = st["global_advantage"].double()[:, None] + lam * h
        ws.append((0.5 + a / 10).clamp(0, 1))
    return torch.stack(ws)

def credit(rewards, arm, lam, running):
    STASH.clear()
    if "band" in arm:
        w = band_weights(rewards, int(arm["band"]))
    elif "tband" in arm:
        bank = [band_weights(rewards, int(b), arm.get("fixD")) for b in arm["tband"]]
        STASH["bank"] = torch.stack(bank).float(); w = bank[0]
    elif "tlam" in arm:
        bank = [_orig_credit(rewards, {}, float(l), running)[0] for l in arm["tlam"]]
        STASH["bank"] = torch.stack(bank).float(); w = bank[0]
    elif "huber" in arm:
        w = huber_weights(rewards, float(arm["huber"]), float(arm.get("lam", 1.0)))
    elif arm.get("orth") or arm.get("diag"):
        w3 = _orig_credit(rewards, {}, 0.0, running)[0]
        w = _orig_credit(rewards, {}, float(arm.get("lam", 1.0)), running)[0]
        STASH["w3"], STASH["w6"], STASH["mode"] = w3.float(), w.float(), ("orth" if arm.get("orth") else "diag")
    else:
        return _orig_credit(rewards, arm, lam, running)
    w = w.to(rewards.dtype)
    sat = ((w <= 1e-6) | (w >= 1 - 1e-6)).double().mean()
    return w, {"saturation": float(sat)}

def _flat(ws, BG):
    return ws.reshape(BG, sf.T).repeat_interleave(sf.FPB, dim=1)

def nft_loss(cur, o, rf, x0, noised, t, wf, **kw):
    BG = wf.shape[0]
    if "bank" in STASH:
        idx = (t >= EDGES[0]).long() + (t >= EDGES[1]).long()
        bank = STASH["bank"].reshape(len(STASH["bank"]), BG, sf.T)
        wsel = bank[idx, torch.arange(BG, device=wf.device)]
        return _orig_nft(cur, o, rf, x0, noised, t, _flat(wsel, BG).to(wf.dtype), **kw)
    if "mode" in STASH:
        w3, w6 = _flat(STASH["w3"], BG).to(wf.dtype), _flat(STASH["w6"], BG).to(wf.dtype)
        L6, _ = _orig_nft(cur, o, rf, x0, noised, t, w6, **kw)
        L3, _ = _orig_nft(cur, o, rf, x0, noised, t, w3, **kw)
        L0, _ = _orig_nft(cur, o, rf, x0, noised, t, torch.full_like(w6, 0.5), **kw)
        params = [p for p in NETS[1].parameters() if p.requires_grad]
        gg = torch.autograd.grad(L3 - L0, params, retain_graph=True)
        gl = torch.autograd.grad(L6 - L3, params, retain_graph=True)
        dot = sum((a * b).sum() for a, b in zip(gl, gg)); n2 = sum((a * a).sum() for a in gg)
        nl2 = sum((a * a).sum() for a in gl)
        alpha = (dot / (n2 + 1e-30)).detach()
        LEAK.append([float(dot / (n2.sqrt() * nl2.sqrt() + 1e-30)), float(alpha), float(nl2.sqrt() / (n2.sqrt() + 1e-30))])
        if STASH["mode"] == "orth":
            return L6 - alpha * (L3 - L0), None
        return L6, None
    return _orig_nft(cur, o, rf, x0, noised, t, wf, **kw)

sf.credit, sf.nft_loss = credit, nft_loss

if __name__ == "__main__":
    try:
        sys.path.insert(0, str(P3)); from no_throttle import disable_throttling; disable_throttling()
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg"); ap.add_argument("--out"); ap.add_argument("--cache", default=str(P3.parent / "cache" / "synth_v1"))
    a = ap.parse_args()
    s = sf.run(json.loads(a.cfg), Path(a.cache), Path(a.out))
    if LEAK:
        Path(str(a.out) + ".leak.json").write_text(json.dumps({"cols": ["cos_loc_glob", "alpha", "norm_ratio_loc_glob"], "rows": LEAK}))
    last = s["rows"][-1]
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in last.items()}))
    print(f"seconds {s['seconds']:.1f}")
