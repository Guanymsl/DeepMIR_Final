"""Expr4 Phase 3 evaluation items (PHASE3_PREREG.md §7-§8, Amendment A1.2). NOT training.

`p3_ckpt_eval` (P3_RAWEMA_<arm>_S2 / _S3, analysis only, never selects a test checkpoint): for one arm and a list of
    checkpoints, the raw AND EMA LoRA weights (lora_raw.pt / lora_ema.pt, sha256-checked against WEIGHTS.json, the
    checkpoint META and the arm's resolved training fingerprint) plus Base, all generated on THIS card with the 20 VAL
    prompts and the paired seeds seed_for("expr4_val", id) through the validation path (policy.generate), scored with
    M3, CE, PQ, AB_z, R1, R2, CLAP, FAD (descriptive), KL-PaSST, centroid / rolloff and the unified fixed-bank drift vs
    Base (ext/p3_metrics.DriftBank; the arm's own bank file when present). Paired deltas vs the same-card Base.
`p3_test` (P3_TEST_*; lane = YAML field, all comparison items on ONE card): the 100 TEST prompts, CFG 1, 50 steps, 10 s,
    one clip per prompt with the FORMAL test seed seed_for("expr4_test", id) (the seed of the existing formal test
    outputs). One item = one arm (picks in order ema_u50, raw_u50, valsel; one model load, one record per checkpoint)
    or the baselines (B0 Base, B1 formal DDPO r200, B2 formal NFT r200, B3 = an accepted ext run checkpoint). B0-B2
    clips are reused when prompts, seed, settings, card (manifest gpu == this card) and wav sha256 match; otherwise
    regenerated here and labelled. Every set is (re)scored by this one evaluator (M3, CE, PQ, AB_z, R1, R2, CLAP, KL,
    FAD, spectral). The validation-selected checkpoint comes only from that arm's p3_val_summary.json (prereg §7);
    a stopped arm is reported as stopped, no substitute. Paired statistics vs B0 and vs R0 EMA u50 (prompt-paired
    bootstrap, 4,000 draws, FAD difference with 1,000 prompt resamples, numpy default_rng(42), GQ label) are computed
    by `p3_test_stats` from the per-checkpoint records once all test items have ended (CPU only).
Wave 27a (phase3/docs/V1C_PREREG.md): a p3_test YAML may set `backend: acestep_v1` (run_ext puts the v1 train section in
    cfg["train"]); the item then builds the v1 policy (algorithms/policy_v1) and accepts only the baseline specs `init`
    (= the initial LoRA, B = 0 = the Base model of that backend) and `ext:<ID>:rXXX` (the formal B0-B2 outputs and the
    Phase 3 arms are ACE-Step 1.5 and are refused). `init` is accepted for 1.5 too. `--limit-prompts N` cuts the TEST rows
    (limited runs are never results). `p3_test_stats` may name its comparator record (`comparator`, default B0, which keeps
    the B0 + R0 EMA u50 comparisons unchanged) and `groups` {name: [records in seed order]} for the metric-level
    replication summary (all seeds' mean deltas of one sign and the first seed's CI excluding 0).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import common as C
import train as T
from ext import p3_math as M
from ext import result

CK_KEYS = {"id", "type", "question", "arm", "seed", "split", "checkpoints", "weights", "calibration", "calibration_sha256",
           "val_refs", "run_name", "minutes_estimate", "controller", "expected", "notes"}
TEST_KEYS = {"id", "type", "question", "arm", "seed", "picks", "baselines", "reuse_formal", "calibration", "calibration_sha256", "run_name",
             "test_refs_dir", "seed_rule", "minutes_estimate", "controller", "expected", "notes", "backend", "generator"}
LOADER_SPECS = ("p3e:", "sftp3:")                                  # wave 28: P3E / SFT P3 LoRA via ext/gen.resolve_model
SEED_RULES = {"formal_test": lambda sid: C.seed_for("expr4_test", sid),          # the formal outputs/<model> clips
              "evd_k0": lambda sid: C.seed_for("expr4x_gen", sid, "0")}          # ext gen_set / EVD clip k = 0
STATS_KEYS = {"id", "type", "question", "items", "test_refs_dir", "minutes_estimate", "controller", "expected",
              "notes", "comparator", "groups", "pairs"}
PICKS = ("ema_u50", "raw_u50", "valsel")
FORMAL_BASELINES = {"B0": "baseline", "B1": "ddpo", "B2": "diffusion_nft"}
FORMAL_SPECS = {f"formal:{m}": m for m in FORMAL_BASELINES.values()}   # wave 28 fix: any key, e.g. B1w: formal:ddpo
INIT_SPEC = "init"                                                  # wave 27a: the initial LoRA (B = 0) of the built policy
CLIP_MAN = ["prompt_id", "seed", "path", "sha256", "peak", "lora_sha256", "gpu"]


def _base_cfg(cfg: dict) -> dict:
    from ext import train_variant as TV
    return TV.formal_base(cfg)


def _is_v1(base: dict) -> bool:
    return (base["train"].get("acestep") or {}).get("backend") == "acestep_v1"


def _build_test_policy(base: dict):
    """The policy of the resolved config: ACE-Step v1 (backend acestep_v1) or the formal ACE-Step 1.5 Base."""
    if _is_v1(base):
        from algorithms.policy_v1 import build_policy_v1
        return build_policy_v1(base)
    from algorithms.policy import build_policy
    return build_policy(base)


def _reset_cfg(base: dict) -> dict:
    """Config view for TV.reset_policy: a v1 run marks train.ext.backend (as v1 training runs do) so the 1.5 time-grid
    check is skipped; the v1 policy checks its own pinned grid (TS50) when it is built. 1.5: the config itself."""
    if not _is_v1(base):
        return base
    tc = dict(base["train"], ext=dict(base["train"].get("ext") or {}, backend="acestep_v1"))
    return dict(base, train=tc)


def _generate(base: dict, policy, rows: list[dict], state: dict, out_dir: Path, seed_fn, log, what: str) -> list[dict]:
    """One clip per prompt with `state` (restartable: verified clips are reused; RNG restored)."""
    sub = base["train"]["acestep"]["audio_subtype"]
    man = out_dir / "clips.csv"
    have = {r["prompt_id"]: r for r in (C.read_csv(man) if man.is_file() else [])}
    sha = policy.lora_sha256(state)
    outr = []
    saved = T.rng_state()
    try:
        for r in rows:
            seed = seed_fn(r["sample_id"])
            wav = out_dir / "audio" / f"{r['sample_id']}.wav"
            prev = have.get(r["sample_id"])
            if prev and wav.is_file() and int(prev["seed"]) == seed and prev.get("lora_sha256") == sha and \
                    C.sha256_file(wav) == prev["sha256"]:
                outr.append(prev)
                continue
            (wave, sr), _ = T.with_retries(lambda: policy.generate(r["gen_prompt"], seed, state),
                                           int(base["train"]["gen_retries"]), log, f"{what} {r['sample_id']}")
            a = T.check_audio(wave, sr, base)
            outr.append({"prompt_id": r["sample_id"], "seed": seed, "path": C.rel(base, wav),
                         "sha256": T.write_wav(wav, wave, sr, sub), "peak": a["peak"], "lora_sha256": sha,
                         "gpu": policy.gpu_name()})
            C.write_csv(man, outr, CLIP_MAN)
    finally:
        T.restore_rng(saved)
    C.write_csv(man, outr, CLIP_MAN)
    return outr


def _waves(base: dict, rows: list[dict]):
    from ext import score as S
    xs, sr = [], None
    for r in rows:
        w, sr = S.load_wave(C.root(base) / r["path"])
        xs.append(torch.as_tensor(np.asarray(w, dtype=np.float32)))
    return torch.stack(xs), sr


def checkpoint_weights(arm_run: Path, r: int, tag: str, want_fp: str) -> tuple[dict, dict]:
    d = arm_run / "checkpoints" / T.ckpt_name(r)
    meta = T.complete_checkpoint(d)
    w = C.read_json(d / "WEIGHTS.json")
    if not meta or not w:
        raise RuntimeError(f"checkpoint {d} is incomplete or has no WEIGHTS.json")
    if meta.get("fingerprint") != want_fp:
        raise RuntimeError(f"checkpoint {d} fingerprint differs from the arm's resolved training config")
    f = d / f"lora_{tag}.pt"
    if not f.is_file() or C.sha256_file(f) != w[f"lora_{tag}_sha256"]:
        raise RuntimeError(f"{f} missing or sha256 differs from WEIGHTS.json")
    return torch.load(f, map_location="cpu", weights_only=False), {"checkpoint": T.ckpt_name(r), "round": r,
                                                                     "weights": tag, "sha256": w[f"lora_{tag}_sha256"]}


def _arm_setup(base: dict, exp: dict, cal: dict):
    from ext import p3_train as P3
    arm = exp["arm"]
    if arm not in M.ARMS:
        raise ValueError(f"arm must be one of {M.ARMS}")
    seed = int(exp.get("seed", 42))
    tcfg = P3.resolve_train(base, arm, cal, n_train=len(C.load_split(base, "train")), seed=seed)
    arm_run = C.root(base) / "ext" / (exp.get("run_name") or P3.run_name(arm, seed)) / "run"
    return arm, arm_run, C.train_fingerprint(tcfg)


def _score_set(base, policy, scorer, evaluator, rows, prompts, tf, state, out_dir, name, seed_fn, log, clips=None):
    from ext import p3_metrics as PM
    clips = clips or _generate(base, policy, rows, state, out_dir, seed_fn, log, name)
    w, sr = _waves(base, clips)
    return PM.score_clipset(base, scorer, evaluator, clips, w, sr, prompts, tf, out_dir, name,
                            float(base["train"]["guards"]["silent_peak"]))


# ---------------------------------------------------------------------------------------------------- p3_ckpt_eval
def run_ckpt_eval(cfg: dict, exp: dict, out, log=None, *, policy=None, scorer=None, evaluator=None) -> dict:
    from ext import p3_metrics as PM
    from ext import p3_reward as PR
    from ext import train_variant as TV
    bad = sorted(set(exp) - CK_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    if exp.get("split", "val") != "val":
        raise ValueError("p3_ckpt_eval evaluates the validation split (the test split is p3_test)")
    out = Path(out)
    log = log or C.Log(out / "p3_ckpt_eval.log")
    flags = TV.run_flags(cfg, exp)
    base = _base_cfg(cfg)
    root = C.root(base)
    cal = PR.load_calibration(root / exp["calibration"], exp.get("calibration_sha256"))
    arm, arm_run, want_fp = _arm_setup(base, exp, cal)
    cks = [int(x) for x in exp["checkpoints"]]
    tags = list(exp.get("weights") or ["raw", "ema"])
    states = {(r, t): checkpoint_weights(arm_run, r, t, want_fp) for r in cks for t in tags}   # verified first
    rows = C.load_split(base, "val")[: int(base["train"]["val_prompts"])]
    tf = base["train"]["reward"]["text_field"]
    prompts = {r["sample_id"]: {"caption": r["caption"], "gen_prompt": r["gen_prompt"], tf: r[tf]} for r in rows}
    if policy is None:
        from algorithms.policy import build_policy
        policy = build_policy(base)
    TV.reset_policy(policy, base, int(base["train"]["lora"]["init_seed"]))
    if evaluator is None:
        refs = PM.load_refs(root / exp["val_refs"]) if exp.get("val_refs") else None
        evaluator = PM.FormalEvaluator(base, refs, log)
    own = scorer is None
    if own:
        scorer = PR.build_scorer(base, cal, mock=flags["mock_rm"])
    seed_fn = lambda sid: C.seed_for("expr4_val", sid)  # noqa: E731
    bank_file = arm_run / "p3_drift_bank.pt"
    t0 = time.time()
    try:
        if bank_file.is_file():
            bank, bank_src = PM.DriftBank.load(bank_file, policy.device), C.rel(base, bank_file)
        else:
            bank = PM.DriftBank.create(base, policy, C.train_sequence(C.load_split(base, "train")), log)
            bank.save(out / "p3_drift_bank.pt")
            bank_src = C.rel(base, out / "p3_drift_bank.pt")
        res_base = _score_set(base, policy, scorer, evaluator, rows, prompts, tf, policy.reference_state,
                              out / "base", "base", seed_fn, log)
        report = {"arm": arm, "split": "val", "gpu": policy.gpu_name(), "drift_bank": bank_src,
                  "status": "analysis only (A1.2): never selects a test checkpoint",
                  "base": {k: v for k, v in res_base.items() if k != "per_clip"}, "sets": {}}
        report["base"]["drift"] = bank.metrics(policy, policy.reference_state)
        for (r, tag), (st, meta) in states.items():
            name = f"{tag}_u{r}"
            res = _score_set(base, policy, scorer, evaluator, rows, prompts, tf, st, out / name, f"{arm}_{name}",
                             seed_fn, log)
            ent = {k: v for k, v in res.items() if k != "per_clip"}
            ent.update(meta=meta, deltas=PM.paired_vs(res_base, res), drift=bank.metrics(policy, st))
            report["sets"][name] = ent
            C.write_json(out / "p3_ckpt_eval.json", dict(report, partial=True))
            log(f"{arm} {name}: M3 {res['means']['m3']:.4f} D_mean {ent['drift']['D_mean']:.4g}")
        report["seconds"] = time.time() - t0
    finally:
        if own:
            scorer.close()
    C.write_json(out / "p3_ckpt_eval.json", report)
    n_sets = 1 + len(states)
    counts = {"weight_sets": n_sets, "clips": n_sets * len(rows)}
    want = 1 + len(cks) * len(tags)
    return result(counts, {"weight_sets": want, "clips": want * len(rows)}, [],
                  ["analysis only (A1.2): never selects a test checkpoint"], [out / "p3_ckpt_eval.json"],
                  arm=arm, checkpoints=cks, weights=tags, gpu=report["gpu"])


# ---------------------------------------------------------------------------------------------------- p3_test
def formal_reusable(base: dict, model: str, rows: list[dict], gpu: str, seed_fn=None) -> tuple[list[dict] | None, str]:
    """The formal outputs/<model> clips when prompts, formal test seed, duration, rate, card and sha256 all match."""
    man = C.path(base, "outputs", model, "manifest.csv")
    if not man.is_file():
        return None, "no formal manifest"
    got = {r["sample_id"]: r for r in C.read_csv(man)}
    out = []
    for r in rows:
        x = got.get(r["sample_id"])
        if not x:
            return None, f"missing {r['sample_id']}"
        if int(x["seed"]) != (seed_fn or SEED_RULES["formal_test"])(r["sample_id"]):
            return None, "seed differs"
        if x.get("gpu") != gpu:
            return None, f"card differs ({x.get('gpu')} vs {gpu})"
        if float(x["duration_s"]) != float(base["duration_s"]) or int(x["sample_rate"]) != int(base["sample_rate"]):
            return None, "settings differ"
        p = C.root(base) / x["wav_path"]
        if not p.is_file() or C.sha256_file(p) != x["wav_sha256"]:
            return None, f"wav missing / sha256 differs ({r['sample_id']})"
        out.append({"prompt_id": r["sample_id"], "seed": int(x["seed"]), "path": x["wav_path"],
                    "sha256": x["wav_sha256"], "gpu": x.get("gpu")})
    return out, "reused (prompts, seed, settings, card, sha256 match)"


def run_init_seed(base: dict, eid: str, sd: dict) -> int:
    """train.lora.init_seed of the ext run ext/<eid>, read from the run's own run/resolved_config.yaml (an `overrides:
    seed: s` run is trained from LoRA init seed s). The file must be the config the checkpoint was trained with: its
    header train fingerprint, the fingerprint recomputed from its body and the checkpoint's `fingerprint` all agree."""
    import re
    import yaml
    p = C.path(base, "ext", eid, "run", "resolved_config.yaml")
    if not p.is_file():
        raise RuntimeError(f"ext/{eid}: run/resolved_config.yaml missing (the run's LoRA init seed is unknown)")
    text = p.read_text(encoding="utf-8")
    m = re.search(r"train fingerprint = ([0-9a-f]{64})", text.splitlines()[0] if text else "")
    rc = yaml.safe_load(text) or {}
    if not m or m.group(1) != sd.get("fingerprint") or C.train_fingerprint(rc) != m.group(1):
        raise RuntimeError(f"ext/{eid}: run/resolved_config.yaml is not the training config of the checkpoint "
                           "(train fingerprints differ)")
    return int(rc["train"]["lora"]["init_seed"])


def ext_state(base: dict, spec: str, policy) -> tuple[dict, str]:
    """ext:<ID>:r<R> -> the LoRA of an accepted ext run checkpoint (STATUS PASS, complete checkpoint, same init).
    "Same init" = the checkpoint's reference LoRA is the initial LoRA of the run's own init seed (run_init_seed) on
    this policy: wave 27a fix for the seed 43 / 44 runs (`overrides: seed` also sets train.lora.init_seed), whose
    reference A differs from the base config's seed 42. The policy is put back to the base init afterwards."""
    from ext import train_variant as TV
    _, eid, rr = spec.split(":")
    r = int(rr.lstrip("r"))
    st = C.read_json(C.path(base, "ext", eid, "STATUS.json"), {}) or {}
    if st.get("state") != "PASS":
        raise RuntimeError(f"{spec}: ext/{eid} is not PASS")
    from ext import sft as SFT                                    # wave 28: never an SFT LoRA on another DiT or v.v.
    SFT.check_same_generator(SFT.model_config(base), SFT.run_model_config(C.path(base, "ext", eid, "run")), spec)
    d = C.path(base, "ext", eid, "run", "checkpoints", T.ckpt_name(r))
    meta = T.complete_checkpoint(d)
    if not meta:
        raise RuntimeError(f"{spec}: checkpoint incomplete")
    sd = torch.load(d / "state.pt", map_location="cpu", weights_only=False)
    seed, built = run_init_seed(base, eid, sd), int(base["train"]["lora"]["init_seed"])
    if seed == built:
        ref_sha = policy.lora_sha256(policy.reference_state)
    else:
        rcfg = _reset_cfg(base)
        try:
            TV.reset_policy(policy, dict(rcfg, train=dict(rcfg["train"], lora=dict(rcfg["train"]["lora"], init_seed=seed))),
                            built)
            ref_sha = policy.lora_sha256(policy.reference_state)
        finally:
            TV.reset_policy(policy, rcfg, built)
    if sd["reference_sha256"] != ref_sha:
        raise RuntimeError(f"{spec}: trained from another LoRA init (not the init of its own seed {seed})")
    return sd["lora"], meta["state_sha256"]


def test_refs(base: dict, out_dir: Path, rows: list[dict], prompts: dict, log) -> dict:
    from ext import p3_metrics as PM
    root = C.root(base)
    p = Path(out_dir) / "test_refs"
    if p.with_suffix(".json").is_file():
        return PM.load_refs(p)
    srcs = [Path(r["reference_path"]) if Path(r["reference_path"]).is_absolute() else root / r["reference_path"]
            for r in rows]
    srcs = [s if s.is_file() else root / "data" / "references" / f"{r['sample_id']}.wav" for s, r in zip(srcs, rows)]
    refs = PM.build_refs(base, Path(out_dir) / "view", [r["sample_id"] for r in rows], srcs, prompts, log)
    refs["meta"] = {"split": "test", "n": len(rows)}
    PM.save_refs(p, refs)
    return PM.load_refs(p)


def release_generator(box: list, log) -> None:
    """Free the GPU memory of a generator this module built, before any scorer is loaded (V1C_PREREG rev 4). `box` =
    [policy] and the caller holds no other reference (ws3 smoke 5: with the caller's local still bound, 7.6 GiB stayed
    allocated). The policy is dropped and collected; any of its torch modules that something else still references then
    has every parameter and buffer storage replaced by an empty CPU tensor, so the memory is freed whoever holds the
    module. Cached blocks go back to the driver (the watchdog reads whole-card memory). Logs which modules were still
    referenced and the CUDA sizes. The generator must not be used afterwards."""
    import gc
    import weakref
    policy = box.pop()
    mods = [v for v in vars(policy).values() if isinstance(v, torch.nn.Module)]
    parts = getattr(policy, "parts", None)
    if parts is not None and hasattr(parts, "__dict__"):
        mods += [v for v in vars(parts).values() if isinstance(v, torch.nn.Module)]
    refs = [weakref.ref(m) for m in mods]
    del policy, parts, mods
    gc.collect()
    cuda = torch.cuda.is_available()
    size = (lambda: f"CUDA allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB, reserved "
                    f"{torch.cuda.memory_reserved() / 2**20:.0f} MiB") if cuda else (lambda: "no CUDA")
    after_del = size()
    alive = [m for m in (r() for r in refs) if m is not None]
    with torch.no_grad():
        for m in alive:
            for t in list(m.parameters()) + list(m.buffers()):
                t.data = torch.empty(0, dtype=t.dtype)
    names = sorted({type(m).__name__ for m in alive})
    del alive
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    log(f"generator released before scoring: after del + gc {after_del}; modules still referenced "
        f"{names or 'none'}{' -> storage released' if names else ''}; now {size()}")


def run_test(cfg: dict, exp: dict, out, log=None, *, policy=None, scorer=None, evaluator=None) -> dict:
    import inference as I
    from ext import p3_metrics as PM
    from ext import p3_reward as PR
    from ext import train_variant as TV
    bad = sorted(set(exp) - TEST_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    if bool(exp.get("arm")) == bool(exp.get("baselines")):
        raise ValueError(f"{exp.get('id')}: give exactly one of `arm` (with picks) or `baselines`")
    rule = exp.get("seed_rule", "formal_test")
    if rule not in SEED_RULES:
        raise ValueError(f"seed_rule must be one of {sorted(SEED_RULES)}")
    seed_fn = SEED_RULES[rule]
    out = Path(out)
    log = log or C.Log(out / "p3_test.log")
    flags = TV.run_flags(cfg, exp)
    base = _base_cfg(cfg)
    v1 = _is_v1(base)                                     # wave 27a: checks before any file is read
    if v1 and exp.get("arm"):
        raise ValueError(f"{exp.get('id')}: backend acestep_v1 has no Phase 3 arm (the arms are ACE-Step 1.5)")
    from ext import sft as SFT
    sft = SFT.is_sft(base)                                # wave 28: the SFT generator (run_ext `generator`)
    for b, spec in (exp.get("baselines") or {}).items():
        if b in FORMAL_BASELINES or str(spec).startswith("formal:"):
            if v1 or sft:
                raise ValueError(f"{exp.get('id')}: backend acestep_v1 / the SFT generator cannot use the formal B0-B2 "
                                 f"outputs (ACE-Step 1.5 Base); use `{INIT_SPEC}` or ext:<ID>:rXXX")
            if b not in FORMAL_BASELINES and spec not in FORMAL_SPECS:
                raise ValueError(f"{exp.get('id')}: baseline {b} spec {spec!r} is not one of {sorted(FORMAL_SPECS)}")
        elif str(spec).startswith(LOADER_SPECS):       # p3e: 1.5 Base only; sftp3: SFT or v1 (resolve_sftp3 checks)
            if (str(spec).startswith("p3e:") and (v1 or sft)) or (str(spec).startswith("sftp3:") and not (v1 or sft)):
                raise ValueError(f"{exp.get('id')}: baseline {b} spec {spec!r} does not belong to this generator")
        elif spec != INIT_SPEC and not str(spec).startswith("ext:"):
            raise ValueError(f"{exp.get('id')}: baseline {b} spec {spec!r} is not formal:*, {INIT_SPEC}, ext:<ID>:rXXX, "
                             "p3e:<ID>:<pick> or sftp3:<ID>:<pick>")
    root = C.root(base)
    cal = PR.load_calibration(root / exp["calibration"], exp.get("calibration_sha256"))
    rows = C.load_split(base, "test")
    if flags.get("limit_prompts") is not None:            # wave 27a: smoke runs only (STATUS marks them limited)
        rows = rows[: int(flags["limit_prompts"])]
    tf = base["train"]["reward"]["text_field"]
    prompts = {r["sample_id"]: {"caption": r["caption"], "gen_prompt": r["gen_prompt"], tf: r[tf]} for r in rows}
    notes, todo = [], []
    own_policy = policy is None                        # built here -> released before scoring (rev 4, see below)
    if policy is None:
        policy = _build_test_policy(base)
    TV.reset_policy(policy, _reset_cfg(base), int(base["train"]["lora"]["init_seed"]))
    gpu = policy.gpu_name()
    # ---- what to evaluate (all checks before any generation)
    if exp.get("arm"):
        arm, arm_run, fp = _arm_setup(base, exp, cal)
        picks = list(exp.get("picks") or PICKS)
        if any(p not in PICKS for p in picks):
            raise ValueError(f"picks must be in {PICKS}")
        last = int(M.STAGES["S3"])                         # 50
        stop = C.read_json(arm_run / "P3_STOP.json")
        if stop or not T.complete_checkpoint(arm_run / "checkpoints" / T.ckpt_name(last)):
            notes.append(f"{arm}: stopped / not at update 50 ({(stop or {}).get('reason')}) -> reported as stopped, "
                         "no test substitute")
            C.write_json(out / "p3_test_index.json", {"arm": arm, "stopped": True, "notes": notes})
            return result({"records": 0}, {"records": 0}, [], notes, [out / "p3_test_index.json"], arm=arm, stopped=True)
        sel = (C.read_json(arm_run / "p3_val_summary.json") or {}).get("selection_final")
        for pk in picks:
            if pk == "ema_u50":
                todo.append((f"{arm}_ema_u{last}", *checkpoint_weights(arm_run, last, "ema", fp), None))
            elif pk == "raw_u50":
                todo.append((f"{arm}_raw_u{last}", *checkpoint_weights(arm_run, last, "raw", fp), None))
            elif not sel or sel.get("round") is None:
                notes.append(f"{arm}: validation-selected checkpoint NA (no candidate or no final selection)")
            elif int(sel["round"]) == last and "ema_u50" in picks:
                notes.append(f"{arm}: validation-selected = EMA u50 (record shared with ema_u50)")
            else:
                st, meta = checkpoint_weights(arm_run, int(sel["round"]), "ema", fp)
                todo.append((f"{arm}_valsel_ema_u{int(sel['round'])}", st, dict(meta, selection=sel), None))
    else:
        for b, spec in exp["baselines"].items():
            formal = FORMAL_BASELINES[b] if b in FORMAL_BASELINES else FORMAL_SPECS.get(str(spec))
            if formal:
                if exp.get("reuse_formal", True):
                    reuse, why = formal_reusable(base, formal, rows, gpu, seed_fn)
                else:
                    reuse, why = None, ("reuse_formal: false -> regenerated with the formal seeds on the same code "
                                        "path and card as the arms (old formal clips kept for an offline parity check)")
                notes.append(f"{b}: {why}")
                if reuse is not None:
                    todo.append((b, None, {"spec": spec, "reused": True}, reuse))
                else:
                    st, label, sha = I.model_state(base, formal, policy)
                    todo.append((b, st, {"spec": spec, "reused": False, "checkpoint": label, "sha256": sha,
                                         "label": f"regenerated on {gpu}"}, None))
            elif spec == INIT_SPEC:                    # wave 27a: the Base model of this backend (initial LoRA)
                ref, label, ck_sha = I.model_state(base, "baseline", policy)   # refuses a reference with lora_B != 0
                st = {k: v.clone() for k, v in ref.items()}
                todo.append((b, st, {"spec": spec, "reused": False, "checkpoint": label, "sha256": policy.lora_sha256(st),
                                     "base_checkpoint_sha256": ck_sha,
                                     "backend": "acestep_v1" if v1 else (SFT.GENERATOR if sft else "acestep_1.5"),
                                     "label": f"Base + initial LoRA (B = 0), regenerated on {gpu}"}, None))
            elif str(spec).startswith(LOADER_SPECS):   # wave 28: p3e: (P3E EMA / raw) or sftp3: (SFT P3, post-hoc final)
                from ext import gen as G
                m = SFT.resolve_sftp3(base, spec, policy, allow_none=True) if str(spec).startswith("sftp3:") else \
                    G.resolve_model(base, spec, policy)
                if m.get("skip"):
                    notes.append(f"{b}: {spec} not evaluated: {m['skip']}")
                    continue
                meta = {k: m[k] for k in ("spec", "kind", "round", "dir", "state_sha256", "label", "item", "arm", "pick")
                        if k in m}
                if "final" in m:
                    meta.update(final=m["final"], gates=m.get("gates"))
                todo.append((b, m["state"], dict(meta, reused=False, sha256=m["state_sha256"],
                                                 label=f"regenerated on {gpu}"), None))
            else:                                      # ext:<ID>:rXXX (other specs refused above)
                st, sha = ext_state(base, spec, policy)
                todo.append((b, st, {"spec": spec, "reused": False, "sha256": sha, "label": f"regenerated on {gpu}"},
                             None))
    if evaluator is None:
        refs = test_refs(base, root / exp["test_refs_dir"] if exp.get("test_refs_dir") else out, rows, prompts, log)
        evaluator = PM.FormalEvaluator(base, refs, log)
    test_rows = [{"sample_id": r["sample_id"], "gen_prompt": r["gen_prompt"]} for r in rows]
    index = {"gpu": gpu, "seed_rule": rule, "protocol": f"100 TEST prompts, CFG 1, 50 steps, 10 s, seed rule {rule}",
             "notes": notes, "records": {}}
    if v1:
        index["backend"] = "acestep_v1"                # 1.5 indexes keep their original keys
    elif sft:
        index["backend"] = SFT.GENERATOR               # wave 28: one generator per statistics item
        index["weights_sha256"] = SFT.WEIGHTS_SHA256
    # V1C_PREREG rev 4: every record's clips are generated first (same clips: per-clip seeds, RNG restored, verified
    # clips reused on a rerun); a generator built here is then released, and only after that are the scorers loaded,
    # so the generator and the M3 / Audiobox / CLAP-PaSST scorers are never on the GPU together (ws3: 84.6 % of the
    # card with both). The scores are the same functions of the same waves.
    gen = [(name, meta, clips if clips is not None else
            _generate(base, policy, test_rows, st, out / name, seed_fn, log, name)) for name, st, meta, clips in todo]
    todo = st = ref = None                             # (LoRA tensors only; the generator is `policy`)
    if own_policy:                                     # the box holds the only reference left
        box, policy = [policy], None
        release_generator(box, log)
    own = scorer is None
    if own:
        scorer = PR.build_scorer(base, cal, mock=flags["mock_rm"])
    try:
        for name, meta, clips in gen:                      # in pick order: one record per checkpoint
            res = _score_set(base, None, scorer, evaluator, test_rows, prompts, tf, None, out / name, name, seed_fn,
                             log, clips=clips)
            rec = {k: v for k, v in res.items() if k != "per_clip"}
            rec["meta"] = meta
            C.write_json(out / name / "p3_test_record.json", rec)
            index["records"][name] = C.rel(base, out / name / "p3_test_record.json")
            C.write_json(out / "p3_test_index.json", index)
            log(f"{name}: M3 {res['means']['m3']:.4f} CLAP {res['means']['clap']}")
    finally:
        if own:
            scorer.close()
    C.write_json(out / "p3_test_index.json", index)
    n = len(gen)
    return result({"records": n, "clips": n * len(rows)}, {"records": n, "clips": n * len(rows)}, [],
                  notes + ["test numbers stay closed until every Phase 3 test item has ended (prereg §7)"],
                  [out / "p3_test_index.json"], gpu=gpu, records=list(index["records"]))


# ---------------------------------------------------------------------------------------------------- p3_test_stats
def run_test_stats(cfg: dict, exp: dict, out, log=None) -> dict:
    """CPU: paired deltas vs B0 and vs R0 EMA u50 over every per-checkpoint test record (prereg §8). Refuses records
    from different cards (one-card rule)."""
    from ext import p3_metrics as PM
    from ext import score as S
    bad = sorted(set(exp) - STATS_KEYS)
    if bad:
        raise ValueError(f"{exp.get('id')}: unknown keys {bad}")
    pairs = exp.get("pairs") or []
    if not isinstance(pairs, list) or any(not isinstance(q, list) or len(q) != 2 or not all(isinstance(x, str) for x in q)
                                          or q[0] == q[1] for q in pairs):
        raise ValueError(f"{exp.get('id')}: pairs must be a list of [record, reference] name pairs")
    out = Path(out)
    log = log or C.Log(out / "p3_test_stats.log")
    base = _base_cfg(cfg)
    root = C.root(base)
    recs, gpus, rules, notes, backends = {}, set(), set(), [], set()
    for item in exp["items"]:
        idx = C.read_json(root / "ext" / item / "p3_test_index.json")
        if not idx:
            notes.append(f"{item}: no test index (item missing / failed)")
            continue
        if idx.get("stopped"):
            notes.append(f"{item}: arm stopped")
            continue
        gpus.add(idx["gpu"])
        rules.add(idx.get("seed_rule"))
        backends.add(idx.get("backend", "acestep_1.5"))
        for name, rel in idx["records"].items():
            d = (root / rel).parent
            per = C.read_csv(d / "per_clip_p3.csv")
            for x in per:
                for k in list(x):
                    if k not in ("prompt_id", "path", "sha256"):
                        x[k] = float(x[k]) if x[k] not in ("", None) else None
            recs[name] = {"per_clip": per, "dir": d, **C.read_json(root / rel)}
    if len(rules) > 1:
        raise RuntimeError(f"test records use several seed rules {sorted(map(str, rules))}")
    if len(gpus) > 1:
        raise RuntimeError(f"test records come from several cards {sorted(gpus)} (prereg: one card)")
    if len(backends) > 1:
        raise RuntimeError(f"test records come from several backends {sorted(backends)}")
    primary = str(exp.get("comparator") or "B0")
    rdir = root / (exp.get("test_refs_dir") or f"ext/{exp['items'][0]}")
    refs = PM.load_refs(rdir / "test_refs") if (rdir / "test_refs.json").is_file() else None
    if refs is None:
        notes.append("test reference features not found: FAD differences not computed")
    bs = {"seed": 42, "fad_n": 1000}
    comps = {}

    def compare(name, ref_name, gate, layer):
        r = recs[name]
        d = PM.paired_vs(recs[ref_name], r, n_boot=4000, seed=42)
        fa, fb = _vggish(r["dir"]), _vggish(recs[ref_name]["dir"])
        if refs is not None and fa is not None and fb is not None:
            d["fad_delta"] = S.fad_paired(fa, [x["prompt_id"] for x in r["per_clip"]], fb,
                                          [x["prompt_id"] for x in recs[ref_name]["per_clip"]], refs, bs)
        if gate:
            d["gq"] = M.gq_gate((d.get("clap") or {}).get("ci95"), (d.get("fad_delta") or {}).get("ci95"),
                                (d.get("kl_passt") or {}).get("ci95"))
            if layer:                                  # wave 27a (V1C_PREREG §5): the success layer of this comparison
                d["layer"] = success_layer(d["gq"], (d.get("fad_delta") or {}).get("ci95"),
                                           (d.get("kl_passt") or {}).get("ci95"))
        return d
    for ref_name in (("B0", f"R0_ema_u{int(M.STAGES['S3'])}") if primary == "B0" else (primary,)):
        if ref_name not in recs:
            notes.append(f"reference {ref_name} not available")
            continue
        for name in recs:
            if name == ref_name:
                continue
            comps[f"{name}__vs__{ref_name}"] = compare(name, ref_name, ref_name == primary, bool(exp.get("comparator")))
    for name, ref_name in pairs:                   # wave 27a (V1C_PREREG rev 3 §9): named pairs, the reference as comparator
        if name not in recs or ref_name not in recs:
            notes.append(f"pair {name} vs {ref_name}: record not available")
            continue
        comps.setdefault(f"{name}__vs__{ref_name}", compare(name, ref_name, True, True))
    rep = {"gpu": sorted(gpus), "records": sorted(recs), "comparisons": comps, "notes": notes,
           "labels": ["single training seed: CIs are prompt uncertainty, not seed variability",
                      "optimised rewards (M3, CE, PQ, AB, R1, R2) are not independent quality evidence"]}
    if exp.get("comparator"):
        rep["comparator"] = primary
    if pairs:
        rep["pairs"] = [list(q) for q in pairs]
    if exp.get("groups"):
        rep["replication"] = replication_summary(comps, exp["groups"], primary)
    C.write_json(out / "p3_test_stats.json", rep)
    return result({"records": len(recs)}, {"records": len(recs)}, [], notes, [out / "p3_test_stats.json"])


def success_layer(gq: dict, fad_ci, kl_ci) -> str:
    """Wave 27a (V1C_PREREG §5): "A" = GQ PASS with an improvement on an independent metric (FAD or KL-PaSST CI upper < 0);
    "A(CLAP)" = GQ PASS reached only through CLAP (CLAP shares the LAION-CLAP audio encoder with the M3 reward, so it is
    not independent of the optimised reward); "B" = NONINF (not worse; NOT an improvement); "FAIL"; "NA"."""
    g = (gq or {}).get("gq")
    if g == "PASS":
        indep = bool(fad_ci and fad_ci[1] < 0) or bool(kl_ci and kl_ci[1] < 0)
        return "A" if indep else "A(CLAP)"
    return {"NONINF": "B", "FAIL": "FAIL"}.get(g, "NA")


REPL_METRICS = ("clap", "kl_passt", "m3", "ce", "pq", "centroid_hz", "rolloff85_hz")


def replication_summary(comps: dict, groups: dict, primary: str) -> dict:
    """Wave 27a (V1C_PREREG §3): per group (records in seed order) and metric, the mean deltas vs `primary`, whether all
    are present and of one strict sign, whether the first record's CI excludes 0 (replicated = both), and the GQ labels.
    FAD uses the paired FAD difference (`fad_delta`: diff / ci95). Pure; missing records count as not replicated.
    A group entry [record, reference] (rev 3 §9) takes the comparison of that pair instead of record vs `primary`."""
    out = {}
    for g, names in groups.items():
        rows = [comps.get(f"{n[0]}__vs__{n[1]}" if isinstance(n, (list, tuple)) else f"{n}__vs__{primary}") for n in names]
        ent = {"records": [list(n) if isinstance(n, (list, tuple)) else n for n in names],
               "missing": [n if isinstance(n, str) else list(n) for n, r in zip(names, rows) if r is None],
               "gq": [((r or {}).get("gq") or {}).get("gq") for r in rows], "metrics": {}}
        ent["gq_pass"] = sum(1 for x in ent["gq"] if x == "PASS")
        ent["layer"] = [(r or {}).get("layer") for r in rows]
        for k in REPL_METRICS + ("fad",):
            if k == "fad":
                vals = [((r or {}).get("fad_delta") or {}).get("diff") for r in rows]
                ci = ((rows[0] or {}).get("fad_delta") or {}).get("ci95") if rows else None
            else:
                vals = [((r or {}).get(k) or {}).get("mean") for r in rows]
                ci = ((rows[0] or {}).get(k) or {}).get("ci95") if rows else None
            signs = [None if v is None else (1 if v > 0 else -1 if v < 0 else 0) for v in vals]
            same = bool(signs) and None not in signs and 0 not in signs and len(set(signs)) == 1
            excl = bool(ci) and (ci[0] > 0 or ci[1] < 0)
            ent["metrics"][k] = {"means": vals, "same_sign": same, "first_ci95": ci, "first_ci_excludes_0": excl,
                                 "replicated": bool(same and excl)}
        out[g] = ent
    return out


def _vggish(model_dir: Path):
    f = Path(model_dir) / "formal" / "_features.npz"
    if not f.is_file():
        return None
    return np.load(f)["vggish"]
