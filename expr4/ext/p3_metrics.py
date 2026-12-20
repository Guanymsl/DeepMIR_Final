"""Expr4 Phase 3 clip-set evaluation shared by in-chain validation (ext/p3_train.py) and the checkpoint / test items
(ext/p3_eval.py). Every metric definition is the formal one, reused, never copied:

  rewards   M3 (frozen team server), Audiobox CE / PQ (official), z / AB_z / R0 / R1 / R2 (ext/p3_math.components)
  CLAP / spectral / VGGish / PaSST features: ext.score.score_set (formal extractors through eval views, CLAP text =
            the original caption), with embeddings so the PaSST logits and VGGish frames are kept per clip
  KL-PaSST  eval.kl_softmax_pairs(reference logits of the same prompt, clip logits) for prompts that have a reference
  FAD       ext.score.fad_set (VGGish, set level, prompt bootstrap) against the references of the same prompts;
            descriptive at n = 20 (never a stop rule)
  drift     the unified fixed-bank reference deviation of ext/num_refdev_unified.py (D_mean etc., v_theta vs v_ref on one
            fixed bank of training-prompt latents from the reference adapter; not the on-policy log value)
Paired deltas are per prompt (one clip per prompt, paired seeds): model - Base.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

import common as C

CLIP_FIELDS = ["prompt_id", "seed", "path", "sha256", "peak", "silent", "m3", "ce", "cu", "pc", "pq", "z_m3", "z_ab",
               "R0", "R1", "R2", "clap", "kl_passt", "centroid_hz", "rolloff85_hz"]
MEAN_KEYS = ("m3", "ce", "pq", "z_m3", "z_ab", "R0", "R1", "R2", "clap", "kl_passt", "centroid_hz", "rolloff85_hz")


# ---------------------------------------------------------------------------------------------------- references
def save_refs(path: Path, refs: dict) -> None:
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".npz"), vggish=refs["vggish"], passt_logits=refs["passt_logits"],
             clap_audio=refs.get("clap_audio", np.zeros((len(refs["ids"]), 0))))
    C.atomic_write_text(path.with_suffix(".json"), json.dumps(
        {"ids": refs["ids"], "prompts": refs["prompts"], "meta": refs.get("meta"), "missing": refs.get("missing", [])},
        ensure_ascii=False, indent=1))


def load_refs(path: Path) -> dict:
    import json
    path = Path(path)
    j = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    z = np.load(path.with_suffix(".npz"))
    out = {"ids": j["ids"], "index": {i: k for k, i in enumerate(j["ids"])}, "prompts": j["prompts"],
           "vggish": z["vggish"], "passt_logits": z["passt_logits"], "meta": j.get("meta"), "missing": j.get("missing", [])}
    if len(out["ids"]) != len(out["vggish"]) or len(out["ids"]) != len(out["passt_logits"]):
        raise RuntimeError(f"{path}: reference ids and features differ in length")
    return out


def build_refs(cfg: dict, vroot: Path, ids: list[str], srcs: list[Path], prompts: dict, log=print) -> dict:
    """Reference features of wav files through the formal extractors (ext.score.extract_view), devset.ensure_refs form."""
    from ext import score as S
    ec = S.E().C.eval_cfg(cfg)
    caps = [prompts[i][ec["clap"]["text_column"]] for i in ids]
    f = S.extract_view(cfg, Path(vroot), "reference", ids, srcs, caps, clap=True, av=True, log=log)
    return {"ids": list(ids), "index": {i: k for k, i in enumerate(ids)}, "prompts": {i: prompts[i] for i in ids},
            "vggish": f["vggish"], "passt_logits": f["passt_logits"], "clap_audio": f["clap_audio"]}


# ---------------------------------------------------------------------------------------------------- one clip set
class FormalEvaluator:
    """CLAP / spectral / KL-PaSST / FAD of one clip set (score_set + reference features). Callable."""

    def __init__(self, cfg: dict, refs: dict | None, log=print):
        self.cfg, self.refs, self.log = cfg, refs, log

    def __call__(self, rows: list[dict], prompts: dict, out_dir: Path, model: str) -> dict:
        from ext import score as S
        cfg, refs = self.cfg, self.refs
        out_dir = Path(out_dir)
        man = out_dir / "manifest.csv"
        C.write_csv(man, [{"model": model, "prompt_id": r["prompt_id"], "k": 0, "cfg_scale": 1.0, "steps": 50,
                           "path": r["path"], "sha256": r["sha256"], "block": "p3"} for r in rows],
                    ["model", "prompt_id", "k", "cfg_scale", "steps", "path", "sha256", "block"])
        S.score_set(cfg, man, out_dir, refs=None, metrics=("clap", "spectral"), embeddings=True, group_by=("model",),
                    prompts=prompts, log=self.log)
        per = {r["prompt_id"]: r for r in C.read_csv(out_dir / "per_clip.csv")}
        feats = S.load_features(out_dir)
        out = {pid: {k: _f(per[pid].get(k)) for k in ("clap", "centroid_hz", "rolloff85_hz")} for pid in per}
        pids = [r["prompt_id"] for r in rows]
        fad = None
        if refs is not None:
            have = [i for i, p in enumerate(pids) if p in refs["index"]]
            if have:
                ri = np.array([refs["index"][pids[i]] for i in have])
                kl = S.E().kl_softmax_pairs(refs["passt_logits"][ri], feats["passt_logits"][np.array(have)])
                for i, v in zip(have, kl):
                    out[pids[i]]["kl_passt"] = float(v)
                bs = S.boot_cfg(cfg)
                ec = S.E().C.eval_cfg(cfg)
                f = S.fad_set(feats["vggish"][np.array(have)], [pids[i] for i in have], refs, bs,
                              int(ec["fad"]["covariance_ddof"]))
                fad = {"fad": float(f["fad"]), "fad_ci95": f["fad_ci95"], "n_prompts": len(have)}
        for pid in out:
            out[pid].setdefault("kl_passt", None)
        return {"per_clip": out, "fad": fad}


def _f(v):
    if v in (None, ""):
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def score_clipset(cfg: dict, scorer, evaluator, rows: list[dict], waves, sr: int, prompts: dict, text_field: str,
                  out_dir: Path, model: str, silent_peak: float) -> dict:
    """Rewards (scorer.components) + formal metrics (evaluator) of one clip set -> per-clip rows + means + FAD.
    rows: [{prompt_id, seed, path (root-relative), sha256}] in the order of `waves` [N, C, T]."""
    import torch
    out_dir = Path(out_dir)
    texts = [prompts[r["prompt_id"]][text_field] for r in rows]
    w = torch.stack(list(waves)) if not hasattr(waves, "shape") else waves
    comps = scorer.components(w, sr, texts)
    ev = evaluator(rows, prompts, out_dir / "formal", model) if evaluator is not None else {"per_clip": {}, "fad": None}
    per = []
    for i, r in enumerate(rows):
        peak = float(w[i].abs().max())
        row = {"prompt_id": r["prompt_id"], "seed": r.get("seed"), "path": r["path"], "sha256": r["sha256"],
               "peak": peak, "silent": int(peak < silent_peak)}
        for k in ("m3", "ce", "cu", "pc", "pq", "z_m3", "z_ab", "R0", "R1", "R2"):
            row[k] = float(comps[k][i])
        row.update(ev["per_clip"].get(r["prompt_id"], {}))
        per.append(row)
    C.write_csv(out_dir / "per_clip_p3.csv", per, CLIP_FIELDS)
    means = {k: _mean([x.get(k) for x in per]) for k in MEAN_KEYS}
    means["score_sel"] = _mean([(x["z_m3"] + x["z_ab"]) / 2.0 for x in per])
    res = {"model": model, "n": len(per), "n_silent": int(sum(x["silent"] for x in per)), "means": means,
           "fad": ev["fad"], "per_clip": per}
    C.write_json(out_dir / "summary_p3.json", {k: v for k, v in res.items() if k != "per_clip"})
    return res


def _mean(vals):
    v = [float(x) for x in vals if x is not None and math.isfinite(float(x))]
    return float(np.mean(v)) if v else None


def paired_vs(base: dict, other: dict, keys=MEAN_KEYS + ("score_sel",), n_boot: int = 4000, seed: int = 42) -> dict:
    """Per-prompt paired deltas other - base (prompt-paired bootstrap CI, numpy default_rng(seed))."""
    from ext import p3_math as M
    bp = {r["prompt_id"]: r for r in base["per_clip"]}
    op = {r["prompt_id"]: r for r in other["per_clip"]}
    common = [p for p in bp if p in op]
    out = {}
    for k in keys:
        d = []
        for p in common:
            if k == "score_sel":
                a = (op[p]["z_m3"] + op[p]["z_ab"]) / 2.0
                b = (bp[p]["z_m3"] + bp[p]["z_ab"]) / 2.0
            else:
                a, b = op[p].get(k), bp[p].get(k)
            if a is not None and b is not None:
                d.append(float(a) - float(b))
        out[k] = M.paired_bootstrap(d, n_boot=n_boot, seed=seed)
    fb, fo = base.get("fad"), other.get("fad")
    out["fad_delta_point"] = (fo["fad"] - fb["fad"]) if fb and fo else None
    return out


# ---------------------------------------------------------------------------------------------------- unified drift
class DriftBank:
    """Fixed input bank of ext/num_refdev_unified.py (BANK_PROMPTS training prompts sorted_ids[i N // K], one clean
    latent each from the REFERENCE adapter through the NFT rollout path, TIMESTEPS grid indices, seeded noise)."""

    def __init__(self, bank: list[dict], indices: list[int]):
        self.bank, self.indices = bank, list(indices)
        self._vref = None

    @classmethod
    def create(cls, cfg: dict, policy, train_rows: list[dict], log) -> "DriftBank":
        import train as T
        from ext import num_refdev_unified as U
        ids = U.bank_ids([r["sample_id"] for r in train_rows], U.BANK_PROMPTS)
        by = {r["sample_id"]: r for r in train_rows}
        idx = U.grid_indices(int(cfg["train"]["acestep"]["steps"]), U.TIMESTEPS)
        saved_rng, saved_old = T.rng_state(), policy.old_state
        try:
            policy.old_state = {k: v.clone() for k, v in policy.reference_state.items()}
            bank = U.make_bank(cfg, policy, [by[i] for i in ids], idx, log, "p3 drift bank")
        finally:
            policy.old_state = saved_old
            T.restore_rng(saved_rng)
        return cls(bank, idx)

    def save(self, path: Path) -> str:
        import torch
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({"indices": self.indices, "bank": [{"sample_id": b["sample_id"], "seed": b["seed"], "x0": b["x0"],
                                                         "cond": {k: (v.detach().cpu() if hasattr(v, "detach") else v)
                                                                  for k, v in b["cond"].items()},
                                                         "noise_seeds": b["noise_seeds"]} for b in self.bank]}, tmp)
        import os
        os.replace(tmp, path)
        return C.sha256_file(path)

    @classmethod
    def load(cls, path: Path, device) -> "DriftBank":
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        for b in d["bank"]:
            b["cond"] = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b["cond"].items()}
        return cls(d["bank"], d["indices"])

    def metrics(self, policy, state: dict) -> dict:
        """D_mean / D_sum / D_L2 / D_rel (+ lora geometry) of `state` vs the reference adapter on this bank."""
        import train as T
        from ext import num_refdev_unified as U
        saved = T.rng_state()
        try:
            inputs = U.noised(policy, self.bank, self.indices)
            conds = {b["sample_id"]: b["cond"] for b in self.bank}
            if self._vref is None:
                self._vref = U.velocities(policy, policy.reference_state, inputs, conds)
            vt = U.velocities(policy, state, inputs, conds)
            x0 = self.bank[0]["x0"]
            m = U.metrics(vt, self._vref, int(x0.shape[-2]), int(x0.shape[-1]))
        finally:
            T.restore_rng(saved)
        m["D_mean_by_timestep"] = {str(k): v for k, v in m["D_mean_by_timestep"].items()}
        names = sorted(state)
        m.update(U.lora_geometry(state, policy.reference_state, names))
        return m
