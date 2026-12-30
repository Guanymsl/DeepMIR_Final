"""Wave 33: noise-level gating of trained LoRA adapters (phase3/docs/W33_MECHANISM_PREREG.md; science spec: GPU_SPEC v2.2).

Item types (ext/run_ext.HANDLERS):
  w33_checks     S0-S7 of the spec on the real model + the facts the gate relies on; its PASS is required by the evaluations
  w33_eval       D100 evaluation of (checkpoint, condition) arms: generation under a condition, one scoring pass, one evd
                 folder per arm (manifest with the gate counts, per_clip.csv, _features.npz, set_metrics.json, latents.npz)
  w33_e1_gate    the mechanical E1 decision: runs a bundled, sha-pinned analysis script on the finished G2 items; no GPU
Conditions (50 steps, t_k = 1 - k/50):
  base                 the Base model (B = 0) through the stock path, no hook
  full | none | lowXX | highXX      ext/lora_gate.LoraGate, refresh="always"
  scale0XX | scale0XXX all steps, LoRA output x 0.XX(X): every lora_B tensor of the state is multiplied (B A x is linear in B);
                       policy.use_state restores the previous tensors exactly; runs through the `full` gate for the counts.
                       The state that is PASSED IN is scaled: policy.generate(caption, seed, state) overwrites the live
                       parameters with it, so scaling the live parameters before the call would have no effect
  scale1_XXX           the same with a factor above 1, 1.XXX (always three decimals; scale1_347 = x 1.347)
Every hooked clip checks, at its first decoder call, that the live LoRA parameters are the intended (scaled) state, and the
manifest records the sha256 of that state (lora_state_sha256).
The checkpoints are pinned: an item names the sha256 of every checkpoint state it uses (checkpoint_sha256, taken from the
evaluations that already exist) and stops before the first clip if the state on disk is another one.
Every clip record names its condition and the sha256 of lora_gate.py and this file; an attempt that finds clips of another
condition or code stops (gen.gen_set compares seed, caption, checkpoint and wav, but does not know about conditions).
ext/lora_gate.py is a byte copy of the reference implementation of the spec's author (REFERENCE_SHA256, compared at run time).
Nothing here is imported by an existing item type: gen.py / score.py / train_variant.py are used unchanged.
"""
from __future__ import annotations

import math
import os
import re
import time
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path

import numpy as np

import common as C
from ext import check, limit_rows, result
from ext import lora_gate as LG

REFERENCE_SHA256 = "7e6ff39d91213226a88d08c24d76b12170ecb941f1bd46705410e3d8e0bbc902"
STEPS = 50
GATE_FIELDS = ["gate_calls", "on_calls", "cache_refreshes", "t_on_max", "t_on_min", "t_dev_max"]
STATE_FIELD = "lora_state_sha256"                # sha256 of the adapter state a clip really ran with (after scaling)
CODE_FIELD = "gate_code_sha256"                 # sha256 of the code that made the clip (code_identity)
T_TOL = 0.004                                   # bf16 rounding of t in (0, 1] is at most 2^-9 = 0.00195
LORA_NAME = re.compile(r"^decoder\.(?:[\w]+\.)*?layers\.\d+\.(self_attn|cross_attn)\.([qkvo])_proj\.lora_[AB](\.|$)")
SCALE = re.compile(r"^scale0(\d\d|\d\d[1-9])$")  # the digits after the leading 0 are decimals; one name per number
SCALE_UP = re.compile(r"^scale1_([0-9]{3})$")     # 1.XXX, always three decimals: one name per number, never read as 0.XXX
# Steps with the LoRA on, largest and smallest t of them. Written by hand from the table in the preregistration (section 3) and
# deliberately NOT computed with lora_gate.gate_steps(): the gate itself uses that function, so a mistake there would agree.
EXPECTED_ON = {"none": (0, None, None),
               "full": (50, 1.00, 0.02),       # k = 0..49
               "low04": (20, 0.40, 0.02),      # k >= 30
               "low06": (30, 0.60, 0.02),      # k >= 20
               "low08": (40, 0.80, 0.02),      # k >= 10
               "high06": (20, 1.00, 0.62)}     # k < 20
S7_SCALES = ("scale025", "scale050", "scale075")
S7_DIFFERENT = 1e-2                             # spec 2.3: relative rms from which two clips count as different
S6_SAME, S6_DIFFERENT = 1e-4, 5e-3              # Amendment 1: relative rms of one decoder output, right / wrong adapter state


# ------------------------------------------------------------------------------------------------------ conditions
def parse_condition(name: str) -> dict:
    """{"name", "gate" (None = no hook), "scale", "on_steps"} of a condition name; unknown names raise."""
    if name == "base":
        return {"name": name, "gate": None, "scale": 1.0, "on_steps": 0}
    m = SCALE.match(name)
    if m:
        s = float("0." + m.group(1))
        if not 0 < s < 1:
            raise ValueError(f"condition {name!r}: the scale must be between 0 and 1")
        return {"name": name, "gate": "full", "scale": s, "on_steps": EXPECTED_ON["full"][0]}
    m = SCALE_UP.fullmatch(name)
    if m:
        s = float("1." + m.group(1))
        if not 1 < s < 2:
            raise ValueError(f"condition {name!r}: the scale must be between 1 and 2")
        return {"name": name, "gate": "full", "scale": s, "on_steps": EXPECTED_ON["full"][0]}
    if name not in EXPECTED_ON:
        raise ValueError(f"unknown condition {name!r} (base | {' | '.join(EXPECTED_ON)} | scale0XX | scale0XXX | scale1_XXX)")
    return {"name": name, "gate": name, "scale": 1.0, "on_steps": EXPECTED_ON[name][0]}


def gate_problems(name: str, rec: dict, refreshes: int = STEPS) -> list[str]:
    """The fields of a clip's gate record that differ from EXPECTED_ON (S3). k = 19 / 20 is seen by both the number of active
    steps and the t of the first / last active step (one step is 0.02, the tolerance 0.004)."""
    gate = parse_condition(name)["gate"]
    on, hi, lo = EXPECTED_ON[gate] if gate is not None else (0, None, None)
    calls = STEPS if gate is not None else 0
    want = {"gate_calls": calls, "on_calls": on, "cache_refreshes": refreshes if calls else 0}
    bad = [f for f, v in want.items() if int(rec[f]) != v]
    for f, v in (("t_on_max", hi), ("t_on_min", lo)):
        empty = rec[f] in ("", None)
        if not (empty if v is None else not empty and abs(float(rec[f]) - v) <= T_TOL):
            bad.append(f)
    return bad


def assert_reference_gate() -> None:
    sha = C.sha256_file(Path(LG.__file__))
    if sha != REFERENCE_SHA256:
        raise RuntimeError(f"ext/lora_gate.py has sha256 {sha}, not the pinned reference {REFERENCE_SHA256}")


def code_identity() -> str:
    """The code that decides under which condition a clip is made."""
    return f"lora_gate.py:{C.sha256_file(Path(LG.__file__))} w33.py:{C.sha256_file(Path(__file__))}"


def pinned_state(cfg: dict, exp: dict, spec: str, policy) -> dict:
    """gen.resolve_model() of a checkpoint whose state sha256 is the one written in the item; anything else raises."""
    from ext import gen as G
    pin = str((exp.get("checkpoint_sha256") or {}).get(spec))
    if not re.fullmatch(r"[0-9a-f]{64}", pin):
        raise RuntimeError(f"{spec}: the item names no expected state sha256 (checkpoint_sha256)")
    mdl = G.resolve_model(cfg, spec, policy)
    if mdl["state_sha256"] != pin:
        raise RuntimeError(f"{spec}: the checkpoint state has sha256 {mdl['state_sha256']}, the item expects {pin}")
    return mdl


def scaled_state(state: dict, scale: float) -> dict:
    """A new state dict with every lora_B multiplied by `scale` (the LoRA output is linear in B); the input is untouched."""
    kinds = {n: ("B" if "lora_B" in n else "A" if "lora_A" in n else None) for n in state}
    bad = [n for n, k in kinds.items() if k is None]
    if bad or "B" not in kinds.values():
        raise RuntimeError(f"cannot scale this adapter state: not lora_A / lora_B tensors {bad[:3]}")
    return {n: (v * float(scale) if kinds[n] == "B" else v.clone()) for n, v in state.items()}


def scale_facts(state: dict, scaled: dict, scale: float) -> dict:
    """S7 (iv): every lora_A unchanged element by element, and the Frobenius norm of all lora_B together = scale x the original."""
    norm = lambda s: sum(float((v.double() ** 2).sum()) for n, v in s.items() if "lora_B" in n) ** 0.5             # noqa: E731
    same_a = set(state) == set(scaled) and all(bool((v == scaled[n]).all()) for n, v in state.items() if "lora_A" in n)
    return {"lambda": float(scale), "lora_A_identical": same_a, "lora_B_norm_ratio": norm(scaled) / max(norm(state), 1e-300)}


def scale_ok(f: dict) -> bool:
    return bool(f["lora_A_identical"]) and abs(f["lora_B_norm_ratio"] / f["lambda"] - 1) <= 1e-5


def s7_verdicts(s7: dict) -> dict:
    """The S7 decision of spec v2.2 section 2.3 from the recorded numbers: {check name: bool}."""
    pairs, need = s7["pairs"], s7["different_prompts_needed"]
    all_pairs = {f"{a}|{b}" for a, b in combinations([*s7["scales"], "full"], 2)}               # 3 scales: 6 pairs, 4 scales: 10
    return {
        "S7_lambda0_equals_base": all(x <= s7["same_tolerance"] for x in s7["lambda0_vs_base"]),
        "S7_lambda1_equals_full": all(x <= s7["same_tolerance"] for x in s7["lambda1_vs_full"]),
        "S7_same_limit_below_different_limit": s7["same_tolerance"] < s7["different_from"],     # a noisy card must not blur (i)-(iii)
        "S7_scales_differ": len(s7["scales"]) >= 3 and set(pairs) == all_pairs and all(
            sum(x >= s7["different_from"] for x in v) >= need for v in pairs.values()),
        "S7_scaled_states": set(s7["states"]) == set(s7["scales"]) and all(scale_ok(f) for f in s7["states"].values())}


def gate_record(gate, ts) -> dict:
    """check_generation() + the largest deviation of the seen timesteps from the sampler's own grid (raises if off)."""
    rec = gate.check_generation()
    dev = max(abs(c[1] - float(ts[c[0]])) for c in gate.calls)
    if dev > T_TOL:
        raise RuntimeError(f"LoraGate: a decoder timestep differs from the sampler grid by {dev:.4f}")
    return {**rec, "t_dev_max": dev}


def assert_lora_in_decoder(policy) -> list[str]:
    """The gate toggles the adapters of decoder calls only: a LoRA tensor anywhere else (a condition encoder, say) would
    stay on and no output check would show it. Raises unless every trainable tensor is a decoder attention LoRA."""
    names = [n for n, _ in policy.lora_named]
    odd = [n for n in names if not LORA_NAME.search(n)]
    if odd or not names:
        raise RuntimeError(f"{len(odd)} of {len(names)} LoRA tensors are not in the decoder's attention layers: {odd[:3]}")
    return names


def assert_live_state(policy, state: dict) -> None:
    """The live LoRA parameters equal `state` (in the parameters' own dtype)."""
    import torch
    for n, p in policy.lora_named:
        if not torch.equal(p.detach(), state[n].to(p.device, p.dtype)):
            raise RuntimeError(f"{n}: the live LoRA parameter is not the state this condition asked for")


@contextmanager
def condition(policy, name: str, *, refresh: str = "always", sink=None, gate_factory=None):
    """Run policy.generate(caption, seed, state) under a condition. sink(seed, record) is called after every clip
    (before the wav is written). On exit the stock generate is back, the hook is gone and the adapters are enabled."""
    spec = parse_condition(name)
    if "generate" in vars(policy):
        raise RuntimeError("policy.generate is already wrapped (nested conditions are not supported)")
    stock = policy.generate
    gate, live = None, {"state": None, "checked": 0}
    if spec["gate"] is not None:
        assert_lora_in_decoder(policy)
        make = gate_factory or LG.LoraGate
        gate = make(policy.model.decoder, policy.lora_toggles(), LG.gate_steps(spec["gate"], STEPS), STEPS, refresh=refresh)

    memo: dict = {}                                     # the states of one arm are the same object for every clip

    def applied(state):
        if memo.get("source") is not state:
            st = scaled_state(state, spec["scale"]) if spec["scale"] != 1.0 else state
            memo.update(source=state, state=st, sha=f"lora:{policy.lora_sha256(st)}")
        return memo["state"], memo["sha"]

    def probe(mod, args):                               # read-only; the first decoder call of every hooked clip
        if live["state"] is not None:
            assert_live_state(policy, live["state"])
            live.update(state=None, checked=live["checked"] + 1)

    def generate(caption, seed, state):
        st, sha = applied(state)
        if gate is not None:
            gate.reset()
            live.update(state=st, checked=0)
        out = stock(caption, seed, st)
        if gate is not None and live["checked"] != 1:
            raise RuntimeError("the live LoRA state of this clip was never checked")
        rec = gate_record(gate, policy.ts) if gate is not None else {
            "gate_calls": 0, "on_calls": 0, "cache_refreshes": 0, "t_on_max": "", "t_on_min": "", "t_dev_max": ""}
        rec[STATE_FIELD] = sha
        if sink is not None:
            sink(int(seed), rec)
        return out

    policy.generate = generate
    try:
        if gate is None:
            yield None
        else:
            handle = policy.model.decoder.register_forward_pre_hook(probe)
            try:
                with gate:
                    yield gate
            finally:
                handle.remove()
    finally:
        del policy.generate


# ------------------------------------------------------------------------------------------------------ latents
def _npz_atomic(p: Path, **arrays) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, p)


def latent_sink(policy, folder: Path, seeds: dict, cond: str, code: str):
    """sink: folder/<prompt_id>_k<k>.npz with the final latent (float16), the gate record, the condition and the code of that clip."""
    def sink(seed, rec):
        pid, k = seeds[seed]
        lat = policy.last_clean
        if lat is None:
            raise RuntimeError("the policy kept no final latent (last_clean)")
        lat = lat.detach().float().cpu().numpy()
        if not np.isfinite(lat).all():
            raise RuntimeError("non-finite final latent")
        _npz_atomic(folder / f"{pid}_k{k}.npz", latent=lat.astype(np.float16), seed=np.int64(seed),
                    **{f: np.array("" if rec[f] == "" else float(rec[f])) for f in GATE_FIELDS},
                    **{STATE_FIELD: np.array(rec[STATE_FIELD]), "condition": np.array(cond), CODE_FIELD: np.array(code)})
    return sink


def read_latent(p: Path) -> tuple[np.ndarray, int, dict]:
    with np.load(p) as z:
        rec = {f: ("" if z[f].dtype.kind == "U" else float(z[f])) for f in GATE_FIELDS}
        for f in ("gate_calls", "on_calls", "cache_refreshes"):
            rec[f] = int(rec[f])
        rec.update({f: str(z[f]) if f in z.files else None for f in (STATE_FIELD, "condition", CODE_FIELD)})
        return z["latent"], int(z["seed"]), rec


def assert_same_origin(p: Path, rec: dict, cond: str, code: str) -> None:
    for f, want in (("condition", cond), (CODE_FIELD, code)):
        if rec[f] != want:
            raise RuntimeError(f"{p.parent.parent.name}/{p.name}: this clip was made with {f} {rec[f]!r}, the item now asks for {want!r}. "
                               "It is neither reused nor overwritten; a person has to move the old clips away")


def check_previous(d: Path, cond: str, code: str) -> int:
    """Before anything is generated: every clip that an earlier attempt left in this arm has a record of the same condition and
    the same code. Raises otherwise. Returns the number of records."""
    recs = {p.stem: p for p in sorted((d / "latents").glob("*.npz")) if not p.name.endswith(".tmp.npz")}      # .tmp = killed write
    for p in recs.values():
        assert_same_origin(p, read_latent(p)[2], cond, code)
    for r in C.read_csv(d / "manifest.csv") if (d / "manifest.csv").is_file() else []:
        if f"{r['prompt_id']}_k{int(r['k'])}" not in recs:
            raise RuntimeError(f"{d.name}: no latent / gate record for {r['prompt_id']} k{r['k']}, which an earlier attempt finished")
    return len(recs)


# ------------------------------------------------------------------------------------------------------ evaluation item
def _arms(exp: dict) -> list[dict]:
    """exp["arms"]: [{name, checkpoint, condition}]; `base` arms use the Base model whatever checkpoint is written."""
    out, seen = [], set()
    for a in exp["arms"]:
        unknown = set(a) - {"name", "checkpoint", "condition"}
        if unknown:
            raise ValueError(f"unknown arm keys {sorted(unknown)}")
        c = parse_condition(a["condition"])
        model = "base" if a["condition"] == "base" else a["checkpoint"]
        if (a["condition"] == "base") != (model == "base") or a["name"] in seen or not re.match(r"^[A-Za-z0-9_]+$", a["name"]):
            raise ValueError(f"bad or duplicate arm {a}")
        seen.add(a["name"])
        out.append({"name": a["name"], "model": model, "condition": a["condition"], "spec": c})
    return out


def arm_label(arm: dict) -> str:
    return "base" if arm["model"] == "base" else f"{arm['model']}@{arm['condition']}"


def scaled_arms(arms: list[dict], states: dict) -> dict:
    """S7 (iv) for every scale arm, on the state that condition() will apply. Raises before anything is generated."""
    facts = {}
    for a in arms:
        if a["spec"]["scale"] != 1.0:
            st = states[a["model"]]
            facts[a["name"]] = f = scale_facts(st, scaled_state(st, a["spec"]["scale"]), a["spec"]["scale"])
            if not scale_ok(f):
                raise RuntimeError(f"{a['name']}: the scaled state is wrong: {f}")
    return facts


def s7_audio(cfg: dict, s: dict, arms: list[dict], per_arm: dict, dev: list[dict]) -> dict:
    """S7 (iii) from the clips of this item: s = {arm, against, prompts, limit, record_vs}. Relative rms of the difference between the
    clips of `arm` and of each arm in `against` (denominator: the latter, which must have the larger scale), first `prompts` prompts.
    A checkpoint evaluated at a scale above 1 is therefore written as arm: full, against: [the scaled arm].
    limit true: >= S7_DIFFERENT on at least 9 of 10 prompts for every pair; false: recorded. The same file twice always fails.
    record_vs: the Base arm of the same item; its numbers (denominator: Base) never decide anything, a tiny effect is a result."""
    import torch
    from ext import score as S
    scale = {a["name"]: a["spec"]["scale"] for a in arms}
    if (set(s) != {"arm", "against", "prompts", "limit", "record_vs"} or not s["against"] or any(scale[b] <= scale[s["arm"]] for b in s["against"])
            or {a["name"]: a["condition"] for a in arms}.get(s["record_vs"]) != "base" or s["record_vs"] in s["against"]):
        raise ValueError(f"s7_audio: {s}")
    ids = [r["sample_id"] for r in dev[:int(s["prompts"])]]
    rows = {n: {r["prompt_id"]: r for r in per_arm[n] if int(r["k"]) == 0} for n in [s["arm"], *s["against"], s["record_vs"]]}
    wave = lambda r: torch.from_numpy(S.load_wave(C.root(cfg) / r["path"])[0])                                      # noqa: E731
    first, need, pairs, same = {i: wave(rows[s["arm"]][i]) for i in ids}, math.ceil(0.9 * len(ids) - 1e-9), {}, []
    for b in s["against"]:
        pairs[f"{s['arm']}|{b}"] = [rel_rms(first[i], wave(rows[b][i])) for i in ids]
        same += [f"{b}:{i}" for i in ids if rows[b][i]["sha256"] == rows[s["arm"]][i]["sha256"]]
    apart = {n: sum(x >= S7_DIFFERENT for x in v) for n, v in pairs.items()}
    own = [rel_rms(first[i], wave(rows[s["record_vs"]][i])) for i in ids]
    return {"record_only_vs_own_base": {"pair": f"{s['arm']}|{s['record_vs']}", "relative_rms": own, "threshold": S7_DIFFERENT,
                                        "prompts_at_or_above_threshold": sum(x >= S7_DIFFERENT for x in own), "prompts": len(ids)},
            "pairs": pairs, "different_from": S7_DIFFERENT, "different_prompts": apart, "different_prompts_needed": need,
            "limit": bool(s["limit"]), "same_file": same, "ok": not same and (not s["limit"] or all(n >= need for n in apart.values()))}


def run_eval(cfg: dict, exp: dict, out: Path, log, policy=None) -> dict:
    from ext import devset as DV
    from ext import gen as G
    from ext import score as S
    out = Path(out)
    assert_reference_gate()
    code = code_identity()
    paths = exp.get("_dev_paths") or DV.dev_paths(cfg)
    dev = limit_rows(cfg, DV.load_dev(paths), exp.get("prompts"))
    arms, ks = _arms(exp), [int(k) for k in exp.get("k", [0])]
    scored = bool(exp.get("score", True))
    failed, notes = [], []
    if policy is None:
        policy = G._policy(cfg)
    gpu = policy.gpu_name()
    want = exp.get("gpu_contains")
    if want and want.lower() not in str(gpu).lower():
        raise RuntimeError(f"this item needs a {want} card, got {gpu!r}")
    sha0, columns = policy.lora_sha256(), G.MANIFEST + ["condition", "lora_scale", "checkpoint_spec"] + GATE_FIELDS + [
        STATE_FIELD, CODE_FIELD, "latent_path", "latent_sha256"]
    models, pins = {a["model"] for a in arms} - {"base"}, exp.get("checkpoint_sha256") or {}
    if set(pins) - models:
        raise ValueError(f"checkpoint_sha256 names checkpoints that no arm uses: {sorted(set(pins) - models)}")
    s7_facts = scaled_arms(arms, {m: pinned_state(cfg, exp, m, policy)["state"] for m in sorted(models)})
    states = {**pins, "base": G.resolve_model(cfg, "base", policy)["state_sha256"]}                # what every manifest row must name
    old = {a["name"]: check_previous(out / "gen" / a["name"], a["condition"], code) for a in arms}
    if any(old.values()):
        log(f"clips of an earlier attempt, same condition and code: {old}")
    combined, per_arm = [], {}
    for arm in arms:
        d = out / "gen" / arm["name"]
        items = [{"model": arm["model"], "prompt_id": r["sample_id"], "caption": r["gen_prompt"], "k": k,
                  "cfg_scale": 1.0, "steps": STEPS, "block": arm["name"]} for r in dev for k in ks]
        seeds = {G.gen_seed(it["prompt_id"], it["k"]): (it["prompt_id"], it["k"]) for it in items}
        if len(seeds) != len(items):
            raise RuntimeError("two clips share a generation seed")
        log(f"arm {arm['name']}: {arm['model']} under {arm['condition']}, {len(items)} clips")
        lat = d / "latents"
        with condition(policy, arm["condition"], sink=latent_sink(policy, lat, seeds, arm["condition"], code)):
            man = G.gen_set(cfg, items, d, policy=policy, log=log)
        rows, stack, keys = G.manifest_rows(man, items), [], []
        for r in rows:
            p = lat / f"{r['prompt_id']}_k{int(r['k'])}.npz"
            if not p.is_file():
                raise RuntimeError(f"{arm['name']}: no latent / gate record for {r['prompt_id']} k{r['k']}")
            z, seed, rec = read_latent(p)
            if seed != int(r["seed"]):
                raise RuntimeError(f"{p.name}: seed {seed}, manifest {r['seed']}")
            assert_same_origin(p, rec, arm["condition"], code)
            stack.append(z)
            keys.append(f"{r['prompt_id']}|k{int(r['k'])}")
            r.update(rec, lora_scale=arm["spec"]["scale"], checkpoint_spec=arm["model"],
                     model=arm_label(arm), latent_path=C.rel(cfg, p), latent_sha256=C.sha256_file(p))
        e = out / "evd" / arm["name"]
        e.mkdir(parents=True, exist_ok=True)
        C.write_csv(e / "manifest.csv", rows, columns)
        _npz_atomic(e / "latents.npz", keys=np.array(keys), latents=np.stack(stack))
        per_arm[arm["name"]] = rows
        combined += rows
    man = out / "manifest.csv"
    C.write_csv(man, combined, columns)
    checks = {"gpu": gpu, "gate_code_sha256": code, "arms": {}, "S7_scaled_states": s7_facts}
    for arm in arms:
        rows = per_arm[arm["name"]]
        bad = [r["prompt_id"] for r in rows if not G.dit_ok(r) or gate_problems(arm["condition"], r)]
        checks["arms"][arm["name"]] = {"clips": len(rows), "bad": bad[:5], "on_steps": arm["spec"]["on_steps"],
                                       "state_sha256": sorted({r["checkpoint_sha256"] for r in rows}),
                                       "applied_state_sha256": sorted({r[STATE_FIELD] for r in rows})}
        check(failed, f"S3_{arm['name']}", rows and not bad and {r["checkpoint_sha256"] for r in rows} == {states[arm["model"]]}
              and len({r[STATE_FIELD] for r in rows}) == 1)
    by_state: dict = {}                                 # one applied state per (checkpoint, scale), a different one per scale
    for arm in arms:
        by_state.setdefault((arm["model"], arm["spec"]["scale"]), set()).update(r[STATE_FIELD] for r in per_arm[arm["name"]])
    shas = [x for v in by_state.values() for x in v]
    check(failed, "S7_applied_states", all(len(v) == 1 for v in by_state.values()) and len(set(shas)) == len(shas))
    if exp.get("s7_audio"):
        checks["S7_audio"] = s7_audio(cfg, exp["s7_audio"], arms, per_arm, dev)
        log(f"S7 {checks['S7_audio']}")
        check(failed, "S7_audio_differs", checks["S7_audio"]["ok"])
    check(failed, "adapter_state_restored", policy.lora_sha256() == sha0)
    outputs = [man] + [out / "evd" / a["name"] / f for a in arms for f in ("manifest.csv", "latents.npz")]
    if scored:
        refs = DV.ensure_refs(cfg, paths, dev, m3=False, log=log)
        S.score_set(cfg, man, out, refs=refs, metrics=("m3", "clap", "kl", "fad", "spectral"), embeddings=False,
                    group_by=("block",), prompts=DV.prompts_of(dev), log=log)
        outputs += split_scores(out, [a["name"] for a in arms]) + [out / "per_clip.csv", out / "set_metrics.json"]
        s4 = exp.get("s4")
        if s4 and not (len(dev) < 100):
            checks["S4"] = run_s4(cfg, exp, out, s4)
            log(f"S4 {checks['S4']}")
            check(failed, "S4_full_vs_existing", checks["S4"]["ok"])
        elif s4:
            notes.append("S4 skipped: limited prompts")
    C.write_json(out / "checks.json", checks)
    n = len(arms) * len(dev) * len(ks)
    want_n = (exp.get("expected") or {}).get("clips")
    if want_n is not None and not (cfg.get("ext_run") or {}).get("limited"):
        check(failed, "design_matches_prereg", n == int(want_n))
    counts, expected = {"clips": len(combined)}, {"clips": n}
    if scored:
        counts["scored"], expected["scored"] = len(C.read_csv(out / "per_clip.csv")), n
    outputs.append(out / "checks.json")
    return result(counts, expected, failed, notes, outputs, checks=checks)


def split_scores(out: Path, names: list[str]) -> list[Path]:
    """One evd/<arm>/ per arm from the combined scoring files (same rows, no recomputation)."""
    from ext import score as S
    per, sets, feats = C.read_csv(out / "per_clip.csv"), C.read_json(out / "set_metrics.json"), S.load_features(out)
    files = []
    for a in names:
        idx = [i for i, r in enumerate(per) if r["block"] == a]
        e = out / "evd" / a
        if [str(k) for k in feats["keys"][idx]] != [S.clip_key(per[i]) for i in idx]:
            raise RuntimeError(f"{a}: feature rows and per_clip rows are in a different order")
        C.write_csv(e / "per_clip.csv", [per[i] for i in idx], list(per[0]))
        C.write_json(e / "set_metrics.json", {a: sets[a]})
        _npz_atomic(e / "_features.npz", **{k: v[idx] for k, v in feats.items()})
        files += [e / "per_clip.csv", e / "set_metrics.json", e / "_features.npz"]
    return files


def _select(rows: list[dict], sel: dict) -> dict:
    """{(prompt_id, k): row} of the rows that match every key of `sel` (string comparison); duplicates raise."""
    out = {}
    for r in rows:
        if all(str(r.get(k)) == str(v) for k, v in sel.items()) and int(r["k"]) == 0:
            if r["prompt_id"] in out:
                raise RuntimeError(f"S4 reference: two rows for {r['prompt_id']}")
            out[r["prompt_id"]] = r
    return out


def run_s4(cfg: dict, exp: dict, out: Path, s4: dict) -> dict:
    """`full` (through the hook) against the existing D100 evaluation of the same checkpoint. s4: {file, select, mode
    [, base_file, base_select, tol]}. mode same_card: |mean M3 difference| <= tol (M3 is scored in batches of 8 whose
    composition differs, hence not exactly 0; the wav bytes are compared too). mode same_sign: the sign of the M3 gain
    over Base must agree, the difference is reported."""
    mine = _select(C.read_csv(out / "evd" / s4.get("arm", "full") / "per_clip.csv"), {})
    ref = _select(C.read_csv(C.path(cfg, "ext", *s4["file"].split("/"))), s4.get("select") or {})
    ids = [p for p in mine if p in ref]
    d = np.array([float(mine[p]["m3"]) - float(ref[p]["m3"]) for p in ids])
    info = {"mode": s4["mode"], "against": s4["file"], "prompts": len(ids), "m3_mean_diff": float(d.mean()) if len(d) else None,
            "m3_max_abs_diff": float(np.abs(d).max()) if len(d) else None,
            "same_wav_sha": int(sum(mine[p]["sha256"] == ref[p]["sha256"] for p in ids))}
    if s4["mode"] == "same_card":
        info["tolerance"] = float(s4.get("tol", 1e-3))
        info["ok"] = len(ids) == len(mine) and abs(info["m3_mean_diff"]) <= info["tolerance"]
    elif s4["mode"] == "same_sign":
        base = _select(C.read_csv(out / "evd" / "base" / "per_clip.csv"), {})
        bref = _select(C.read_csv(C.path(cfg, "ext", *s4["base_file"].split("/"))), s4.get("base_select") or {})
        g_new = float(np.mean([float(mine[p]["m3"]) - float(base[p]["m3"]) for p in ids]))
        g_old = float(np.mean([float(ref[p]["m3"]) - float(bref[p]["m3"]) for p in ids]))
        info.update(gain_here=g_new, gain_existing=g_old, ok=len(ids) == len(mine) and g_new * g_old > 0)
    else:
        raise ValueError(f"S4 mode {s4['mode']!r}")
    return info


# ------------------------------------------------------------------------------------------------------ S0-S7
def call_context(device: str) -> dict:
    """What the running thread adds to a decoder call: autocast (its state is per thread) and inference mode."""
    import threading

    import torch
    return {"device": device, "autocast": bool(torch.is_autocast_enabled(device)),
            "autocast_dtype": str(torch.get_autocast_dtype(device)).replace("torch.", ""),
            "inference_mode": bool(torch.is_inference_mode_enabled()), "thread": threading.current_thread().name}


class Capture:
    """Forward hook on the decoder: at the grid steps `at`, the output of the sampler's call and what is needed to repeat
    it (every argument except the cache, and the context of the calling thread), plus (every call) whether the decoder
    returned the cache object it was given."""

    def __init__(self, decoder, at, steps=STEPS):
        self.dec, self.at, self.steps, self.got, self.same_cache, self.h = decoder, set(at), steps, {}, [], None

    def _hook(self, mod, args, kwargs, output):
        k = round(self.steps * (1.0 - float(kwargs["timestep"].detach().float().reshape(-1)[0])))
        c = kwargs.get("past_key_values")
        if c is not None:
            self.same_cache.append(isinstance(output, (tuple, list)) and len(output) > 1 and output[1] is c)
        if k in self.at:
            import torch
            if args or c is None:
                raise RuntimeError("Capture: a decoder call with positional arguments or without a cache")
            ctx = call_context(kwargs["hidden_states"].device.type)
            with torch.inference_mode(False), torch.no_grad():       # ordinary tensors, also from inside inference mode
                kw = {n: v.detach().clone() if torch.is_tensor(v) else v for n, v in kwargs.items() if n != "past_key_values"}
                self.got[k] = {"x": kw["hidden_states"].float(), "v": output[0].detach().float().clone(), "kwargs": kw, "context": ctx}

    def __enter__(self):
        self.h = self.dec.register_forward_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.h.remove()
        return False


@contextmanager
def attention_facts(decoder, facts: dict):
    """Pre-hooks on the self_attn / cross_attn modules of the decoder layers: how they are called with a cache."""
    hs, seen = [], {"self": 0, "self_with_cache": 0, "cross": 0, "cross_warm": 0}

    def self_hook(mod, args, kwargs):
        seen["self"] += 1
        seen["self_with_cache"] += int(kwargs.get("past_key_value") is not None or kwargs.get("past_key_values") is not None
                                       or bool(kwargs.get("use_cache")))

    def cross_hook(mod, args, kwargs):
        seen["cross"] += 1
        c = kwargs.get("past_key_value", kwargs.get("past_key_values"))
        upd = getattr(c, "is_updated", None)
        seen["cross_warm"] += int(bool(upd) and bool(upd.get(getattr(mod, "layer_idx", None))))

    for n, m in decoder.named_modules():
        if n.rsplit(".", 1)[-1] == "self_attn":
            hs.append(m.register_forward_pre_hook(self_hook, with_kwargs=True))
        elif n.rsplit(".", 1)[-1] == "cross_attn":
            hs.append(m.register_forward_pre_hook(cross_hook, with_kwargs=True))
    try:
        yield
    finally:
        for h in hs:
            h.remove()
        facts.update(seen, hooked_modules=len(hs))


def rel_rms(a, b) -> float:
    return float(((a - b) ** 2).mean().sqrt() / (b ** 2).mean().sqrt().clamp_min(1e-12))


def repeat_call(decoder, call: dict, *, autocast=None):
    """One captured decoder call again, alone: the same arguments and calling context, a new empty cache, no hook, whatever
    adapter state is active now. autocast=True / False: not the captured autocast state but bf16 autocast on / off."""
    import torch
    c = call["context"]
    on = c["autocast"] if autocast is None else bool(autocast)
    dtype = torch.bfloat16 if autocast else getattr(torch, c["autocast_dtype"])
    with torch.inference_mode(c["inference_mode"]), torch.no_grad(), torch.autocast(c["device"], dtype=dtype, enabled=on):
        v = decoder(**call["kwargs"], past_key_values=LG._stock_cache())[0]
    with torch.inference_mode(False), torch.no_grad():
        return v.detach().float().clone()


def step_gaps(policy, cap: Capture, state: dict, on_steps, cond) -> dict:
    """Per captured step, relative rms of the sampler's decoder output against
      gap / gap_wrong_state                    the same call repeated with the adapters in the state the step must have had /
                                               in the other state (decides S6);
      velocity_gap / velocity_gap_wrong_state  policy.velocity(), the function of the training loss (recorded);
    and bf16_repeat_vs_velocity: the repeated call under bf16 autocast against policy.velocity(), adapters [on, off].
    Near 0 = autocast is the whole difference between the sampler and velocity()."""
    import torch
    out, dec = {}, policy.model.decoder

    def both(g, t):
        return (repeat_call(dec, g), repeat_call(dec, g, autocast=True), policy.velocity(g["x"], t, cond).detach().float())

    with torch.no_grad(), policy.use_state(state):
        for k, g in sorted(cap.got.items()):
            t, on = torch.tensor([float(policy.ts[k])]), k in on_steps
            v_on = both(g, t)
            with policy.adapters_disabled():
                v_off = both(g, t)
            v, right, wrong = g["v"].to(v_on[0].device), *((v_on, v_off) if on else (v_off, v_on))
            out[k] = {"on": on, "gap": rel_rms(v, right[0]), "gap_wrong_state": rel_rms(v, wrong[0]),
                      "velocity_gap": rel_rms(v, right[2]), "velocity_gap_wrong_state": rel_rms(v, wrong[2]),
                      "bf16_repeat_vs_velocity": [rel_rms(x[1], x[2]) for x in (v_on, v_off)], "context": g["context"]}
    return out


def s6_verdicts(s6: dict) -> dict:
    """The S6 decision of Amendment 1 from the recorded numbers: {check name: bool}. A NaN or a missing step fails."""
    g, same, diff = s6["relative_rms"], s6["same_limit"], s6["different_limit"]
    full = lambda n: [int(k) for k in sorted(g[n])] == sorted(s6["steps"])                                  # noqa: E731
    ok = {"S6_unhooked_call_repeats": all(full(n) and all(x["gap"] <= same for x in g[n].values())
                                          for n in ("full_unhooked", "base_unhooked"))}
    for n in ("low06", "high06"):
        ok[f"S6_{n}"] = full(n) and all(x["gap"] <= same for x in g[n].values())
        ok[f"S6_{n}_has_power"] = full(n) and all(x["gap_wrong_state"] >= diff for x in g[n].values())
    return ok


def run_checks(cfg: dict, exp: dict, out: Path, log, policy=None) -> dict:
    """S0-S7 (spec 2.3). exp: checkpoint, checkpoint_sha256, prompts (10), s6_steps [20, 30], s6_same, s6_different
    (relative rms, Amendment 1), s7_scales (default S7_SCALES), gpu_contains, expected.clips = (12 + number of scales) x prompts + 2."""
    import torch
    from ext import devset as DV
    from ext import gen as G
    out = Path(out)
    assert_reference_gate()
    lams = {str(n): parse_condition(str(n)) for n in exp.get("s7_scales", S7_SCALES)}
    lams = {n: c["scale"] for n, c in sorted(lams.items(), key=lambda x: x[1]["scale"])}     # ascending: a pair is (smaller, larger)
    if 1.0 in lams.values() or len(lams) < 3:
        raise ValueError(f"s7_scales {list(lams)}: at least three scaleXXX conditions are needed")
    dev = limit_rows(cfg, DV.load_dev(exp.get("_dev_paths") or DV.dev_paths(cfg)), int(exp.get("prompts", 10)))
    failed, notes, R = [], [], {}
    if policy is None:
        policy = G._policy(cfg)
    gpu, want = policy.gpu_name(), exp.get("gpu_contains")
    if want and want.lower() not in str(gpu).lower():
        raise RuntimeError(f"this item needs a {want} card, got {gpu!r}")
    mdl, base = pinned_state(cfg, exp, exp["checkpoint"], policy), G.resolve_model(cfg, "base", policy)
    state, sha0, at = mdl["state"], policy.lora_sha256(), [int(k) for k in exp.get("s6_steps", (20, 30))]
    dec, cap_of, clips, t0 = policy.model.decoder, {}, 0, time.time()
    facts: dict = {}
    names = [n for n, _ in policy.lora_named]
    odd = [n for n in names if not LORA_NAME.search(n)]
    facts["lora_tensors"], facts["lora_outside_decoder_attention"] = len(names), odd[:5]
    check(failed, "fact_lora_only_in_decoder_attention", names and not odd)

    def gen(i, st, watch=False, disabled=False):
        """One clip under whatever condition is active: (wave, final latent[, capture])."""
        nonlocal clips
        r = dev[i]
        seed = G.gen_seed(r["sample_id"], 0)
        with Capture(dec, at) as cap:
            if disabled:
                with policy.adapters_disabled():
                    wave, sr, retries, _, probe = G.generate_one(cfg, policy, r["gen_prompt"], seed, st, 1.0, STEPS, log, r["sample_id"])
            else:
                wave, sr, retries, _, probe = G.generate_one(cfg, policy, r["gen_prompt"], seed, st, 1.0, STEPS, log, r["sample_id"])
        clips += 1
        if retries or not G.dit_ok({"cfg_scale": 1.0, "steps": STEPS, **probe}):
            raise RuntimeError(f"{r['sample_id']}: {retries} retries, decoder probe {probe}")
        if not bool(torch.isfinite(wave).all()):                 # max() / min() over NaN could otherwise hide a failure
            raise RuntimeError(f"{r['sample_id']}: the audio is not finite")
        return wave.detach().float().cpu(), cap, ({k: v.clone() for k, v in policy.last_cond.items()} if watch else None)

    idx = range(len(dev))
    diff = lambda a, b: [float((x - y).abs().max()) for x, y in zip(a, b)]                                # noqa: E731
    rms = lambda a, b: [rel_rms(x, y) for x, y in zip(a, b)]                                              # noqa: E731
    watch: dict = {}
    with attention_facts(dec, watch):
        first = gen(0, state, True)
    plain = [first[0]] + [gen(i, state)[0] for i in idx if i]
    cap_of["full_unhooked"] = (first, state, LG.gate_steps("full", STEPS))
    facts["attention"], facts["returns_same_cache"] = watch, {"calls": len(first[1].same_cache), "same": sum(first[1].same_cache)}
    n_cross = watch["cross"] // STEPS
    check(failed, "fact_self_attention_uncached", watch["self"] > 0 and watch["self_with_cache"] == 0)
    check(failed, "fact_decoder_returns_its_cache", len(first[1].same_cache) == STEPS and all(first[1].same_cache))
    warm = {"seen": watch["cross_warm"], "if_reused_after_the_first_step": n_cross * (STEPS - 1), "gated": {}}
    facts["cross_attention_warm_cache_calls"] = warm
    check(failed, "fact_cross_attention_reuses_its_cache_without_a_hook", n_cross > 0 and watch["cross"] == n_cross * STEPS
          and watch["cross_warm"] == n_cross * (STEPS - 1))
    again = [gen(i, state)[0] for i in idx]
    floor = max(diff(plain, again))
    R["S0"] = {"max_abs_diff": floor, "per_prompt": diff(plain, again), "relative_rms": rms(again, plain)}
    log(f"S0 noise floor {floor:.3g}")
    with condition(policy, "full"):
        s1 = [gen(i, state)[0] for i in idx]
    R["S1"] = {"max_abs_diff": max(diff(s1, plain))}
    check(failed, "S1_full_equals_unhooked", R["S1"]["max_abs_diff"] <= floor)
    with condition(policy, "none"):
        s2 = [gen(i, state)[0] for i in idx]
    off = [gen(i, state, disabled=True)[0] for i in idx]
    b0 = gen(0, base["state"], True)
    zero = [b0[0]] + [gen(i, base["state"])[0] for i in idx if i]
    cap_of["base_unhooked"] = (b0, base["state"], LG.gate_steps("full", STEPS))
    R["S2"] = {"none_vs_adapters_disabled": max(diff(s2, off)), "none_vs_B0_state": max(diff(s2, zero)),
               "none_vs_full": min(diff(s2, plain))}
    check(failed, "S2_none_equals_base", R["S2"]["none_vs_adapters_disabled"] <= floor and R["S2"]["none_vs_B0_state"] <= floor)
    check(failed, "S2_has_power", R["S2"]["none_vs_full"] > max(floor, 1e-4))
    recs: list = []
    R["S5"] = {}
    for g in ("low06", "high06"):
        waves = {}
        for mode in ("always", "flip"):
            with condition(policy, g, refresh=mode, sink=lambda s, r, m=mode: recs.append({"gate": g, "refresh": m, **r})):
                w: dict = {}
                with attention_facts(dec, w):
                    a = gen(0, state, True)
                if mode == "always":                                # a new cache at every step: no call may find old keys / values
                    warm["gated"][g] = {"cross": w["cross"], "cross_warm": w["cross_warm"]}
                    check(failed, f"fact_{g}_never_reuses_a_cache", n_cross > 0 and w["cross"] == n_cross * STEPS and w["cross_warm"] == 0)
                waves[mode] = [a[0]] + [gen(i, state)[0] for i in idx if i]
            if mode == "always":
                cap_of[g] = (a, state, LG.gate_steps(g, STEPS))
        with condition(policy, g, refresh="never"):                 # not a check: how large the F1 error would have been
            stale = gen(0, state, True)
        cap_of[g + "_never"] = (stale, state, LG.gate_steps(g, STEPS))
        R["S5"][g] = {"flip_vs_always": max(diff(waves["flip"], waves["always"])),
                      "always_vs_full": min(diff(waves["always"], plain)),
                      "stale_cache_vs_always_first_prompt": diff([stale[0]], waves["always"][:1])[0]}
        check(failed, f"S5_{g}_flip_equals_always", R["S5"][g]["flip_vs_always"] <= floor)
    # S7 (thresholds of spec v2.2): the scaling acts on the state that is passed in (generate() overwrites the live parameters)
    waves7, sha7 = {}, {}
    ends = {lam: [gen(i, scaled_state(state, lam))[0] for i in idx] for lam in (0.0, 1.0)}
    for name in lams:
        with condition(policy, name, sink=lambda s, r, n=name: sha7.setdefault(n, set()).add(r[STATE_FIELD])):
            waves7[name] = [gen(i, state)[0] for i in idx]
    order = [*waves7.items(), ("full", plain)]                                   # the denominator is the larger scale
    pairs = {f"{a}|{b}": rms(x, y) for i, (a, x) in enumerate(order) for b, y in order[i + 1:]}
    same_tol, need = max(2.0 * max(R["S0"]["relative_rms"]), 1e-3), math.ceil(0.9 * len(dev) - 1e-9)       # 9 of 10
    states7 = {n: scale_facts(state, scaled_state(state, lam), lam) for n, lam in lams.items()}
    R["S7"] = {"scales": list(lams), "lambda0_vs_base": rms(ends[0.0], zero), "lambda1_vs_full": rms(ends[1.0], plain),
               "same_tolerance": same_tol, "pairs": pairs, "different_from": S7_DIFFERENT, "different_prompts_needed": need,
               "states": states7,
               "applied_state_sha256": {n: sorted(v) for n, v in sha7.items()},
               "max_abs_diff": {"lambda0_vs_base": max(diff(ends[0.0], zero)), "lambda1_vs_full": max(diff(ends[1.0], plain))}}
    for name, ok in s7_verdicts(R["S7"]).items():
        check(failed, name, ok)
    check(failed, "S7_state_sha", len({x for v in sha7.values() for x in v}) == len(lams) and all(
        sha7[n] == {f"lora:{policy.lora_sha256(scaled_state(state, lam))}"} for n, lam in lams.items()))
    bad = [{**r, "differs": p} for r in recs for p in [gate_problems(r["gate"], r, {"always": STEPS, "flip": 1}[r["refresh"]])] if p]
    R["S3"] = {"clips": len(recs), "bad": bad[:3], "t_dev_max": max(r["t_dev_max"] for r in recs)}
    check(failed, "S3_steps_grid_and_refreshes", len(recs) == 4 * len(dev) and not bad)
    gaps = {n: step_gaps(policy, w[1], st, on, w[2]) for n, (w, st, on) in cap_of.items()}
    R["S6"] = {"relative_rms": gaps, "steps": sorted(at), "same_limit": float(exp.get("s6_same", S6_SAME)),
               "different_limit": float(exp.get("s6_different", S6_DIFFERENT))}
    for name, ok in s6_verdicts(R["S6"]).items():
        check(failed, name, ok)
    worst = max((y for v in gaps.values() for x in v.values() for y in x["bf16_repeat_vs_velocity"]), key=lambda y: (math.isnan(y), y))
    R["S6"]["e1_condition"] = {"bf16_repeat_vs_velocity": worst, "limit": R["S6"]["same_limit"], "ok": worst <= R["S6"]["same_limit"]}
    if not R["S6"]["e1_condition"]["ok"]:                             # Amendment 1: not a condition of G2
        notes.append(f"S6: velocity() differs from the repeated call under bf16 autocast by {worst:.3g}: E1 must not be deployed")
    check(failed, "adapter_state_restored", policy.lora_sha256() == sha0)
    n_clips = (12 + len(lams)) * len(dev) + 2
    want_n = (exp.get("expected") or {}).get("clips")
    if want_n is not None and not (cfg.get("ext_run") or {}).get("limited"):
        check(failed, "design_matches_prereg", n_clips == int(want_n))
    C.write_json(out / "s_checks.json", {"checkpoint": exp["checkpoint"], "state_sha256": mdl["state_sha256"], "gpu": gpu,
                                         "prompts": [r["sample_id"] for r in dev], "facts": facts, "results": R, "failed": failed,
                                         "gate_code_sha256": code_identity(), "seconds": time.time() - t0})
    return result({"clips": clips}, {"clips": n_clips}, failed, notes, [out / "s_checks.json"], results=R, facts=facts)


# ------------------------------------------------------------------------------------------------------ E1 decision
def evd_map(root: Path, items: dict, *, relative: bool = False) -> dict:
    """{checkpoint name: {"item", "folders": {condition: evd folder}}} of finished `w33_eval` items (from their manifests)."""
    out = {}
    for name, item in items.items():
        d = Path(root) / "ext" / item
        folders = {}
        for m in sorted(d.glob("evd/*/manifest.csv")):
            cond = {r["condition"] for r in C.read_csv(m)}
            if len(cond) != 1:
                raise RuntimeError(f"{m}: {sorted(cond)} conditions in one arm")
            c = cond.pop()
            if c in folders:
                raise RuntimeError(f"{item}: two arms with condition {c!r} ({folders[c]} and {m.parent.name})")
            folders[c] = m.parent.relative_to(root).as_posix() if relative else str(m.parent)
        out[name] = {"item": item, "folders": folders}
    return out


MAP_FILES = ("manifest.csv", "latents.npz", "per_clip.csv", "_features.npz", "set_metrics.json")


def run_map(cfg: dict, exp: dict, out: Path, log) -> dict:
    """CPU item: the table (checkpoint, condition) -> evaluation folder of finished `w33_eval` items, as g2_map.json with paths
    relative to the expr4 root and the sha256 of every file, so that the analysis does not hard-code a path. PASS needs every
    item PASS and exactly the listed conditions with all their files. exp: items {checkpoint: item id}, conditions [..]."""
    out, root = Path(out), C.root(cfg)
    want, failed = set(exp["conditions"]) | {"base"}, []
    for n, i in exp["items"].items():
        state = (C.read_json(root / "ext" / i / "STATUS.json", {}) or {}).get("state")
        check(failed, f"{n}_item_{state}", state == "PASS")
    table, n_folders = evd_map(root, exp["items"], relative=True), 0
    for name, rec in table.items():
        check(failed, f"{name}_conditions", set(rec["folders"]) == want)
        rec["sha256"] = {}
        for cond, folder in rec["folders"].items():
            missing = [f for f in MAP_FILES if not (root / folder / f).is_file()]
            check(failed, f"{name}_{cond}_files", not missing)
            rec["sha256"][cond] = {f: C.sha256_file(root / folder / f) for f in MAP_FILES if f not in missing}
            n_folders += not missing
    dst = out / "g2_map.json"
    C.write_json(dst, {"id": exp["id"], "paths": "relative to the expr4 root", "base_condition": "base", "checkpoints": table})
    log(f"{n_folders} evaluation folders of {len(table)} checkpoints")
    return result({"folders": n_folders}, {"folders": len(table) * len(want)}, failed, [], [dst])


def run_e1_gate(cfg: dict, exp: dict, out: Path, log) -> dict:
    """The mechanical E1 decision: a bundled analysis script (pinned sha256) reads the finished G2 folders and writes a JSON
    with `e1_go` (true / false) and `reason`. Everything else than a clean run with e1_go == true means E1 does not run.
    exp: items {checkpoint: G2 item id}, analysis {script (relative to expr4/), sha256, args [.. {mapping} {out} ..], timeout_s}."""
    import subprocess
    import sys
    out, root, a = Path(out), C.root(cfg), exp["analysis"]
    script = Path(__file__).resolve().parent.parent / a["script"]
    if not re.match(r"^[0-9a-f]{64}$", str(a.get("sha256"))):
        raise ValueError("analysis.sha256 must be the full sha256 of the analysis script")
    if not script.is_file() or C.sha256_file(script) != a["sha256"]:
        raise RuntimeError(f"{a['script']} is missing or is not the pinned analysis script")
    if not any("{mapping}" in x for x in a["args"]) or not any("{out}" in x for x in a["args"]):
        raise ValueError("analysis.args must use {mapping} and {out}")
    states = {n: (C.read_json(root / "ext" / i / "STATUS.json", {}) or {}).get("state") for n, i in exp["items"].items()}
    ans, dst, why, go = out / "evd_map.json", out / "e1_analysis.json", [f"{n}: {s}" for n, s in states.items() if s != "PASS"], False
    if dst.exists():
        dst.unlink()                                    # own output of an earlier attempt: never judge a stale answer
    if not why:
        C.write_json(ans, evd_map(root, exp["items"]))
        cmd = [sys.executable, str(script)] + [x.replace("{mapping}", str(ans)).replace("{out}", str(dst)) for x in a["args"]]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=float(a.get("timeout_s", 900)))
            log(f"{a['script']}: exit code {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
            if r.returncode:
                why.append(f"analysis exit code {r.returncode}")
        except subprocess.TimeoutExpired:
            why.append("analysis timed out")
        try:
            j = C.read_json(dst) if dst.is_file() else None
        except ValueError:
            j = None
        if not isinstance(j, dict) or not isinstance(j.get("e1_go"), bool) or not str(j.get("reason") or "").strip():
            why.append("the analysis wrote no valid e1_go / reason")
        elif not why:
            go = j["e1_go"]
            if not go:
                why.append(str(j["reason"]))
    rec = {"id": exp["id"], "go": go, "reasons": why, "items": exp["items"], "item_states": states,
           "analysis_script": a["script"], "analysis_sha256": a["sha256"]}
    C.write_json(out / "e1_gate.json", rec)
    log(f"E1 {'GO' if go else 'NOT RUN'} {why}")
    return result({"gate_pass": int(go)}, {"gate_pass": 1}, [] if go else ["e1_condition_not_met"] + why, [],
                  [p for p in (out / "e1_gate.json", ans, dst) if p.is_file()], pass_=go, reasons=why)
