"""Wave 33d, G1b branching audit (ext/g1b.py): sampler against closed forms (S2, S3), restart check, guards, full item on fakes."""
from __future__ import annotations

import csv
import hashlib
import math
import re
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import common as C
import trainer_fakes as F

pytestmark = pytest.mark.skipif(not F.setup(), reason="GCCA code (gcca_experiment) not found")
import test_ext_infer_fakes as X  # noqa: E402
import w33_fakes as K  # noqa: E402
from ext import devset as DV  # noqa: E402
from ext import g1b as B  # noqa: E402
from ext import gen as G  # noqa: E402
from ext import run_ext as R  # noqa: E402

EXPR4 = Path(__file__).resolve().parents[1]
QUIET = lambda *_: None                                                                                 # noqa: E731
BF = torch.bfloat16


# ------------------------------------------------------------------------------------------------------- S2, S3, grid
def s2_error() -> float:
    """Largest relative error of the coded step against the reverse-time step written with the score, in float64 reference."""
    g, worst = torch.Generator().manual_seed(5), 0.0
    for t in (0.8, 0.79, 0.6, 0.41, 0.4, 0.2, 0.05, 0.02):
        x, v, xi = (torch.randn(2, 250, 64, generator=g, dtype=torch.float64) for _ in range(3))
        h = 0.01
        g2, score = 2 * t / (1 - t), -(x + (1 - t) * v) / t
        ref = x - h * (v - 0.5 * g2 * score) + math.sqrt(g2 * h) * xi
        for dt in (torch.float64, torch.float32):
            got = B.sde_step(x.to(dt), v.to(dt), t, h, xi.to(dt)).double()
            worst = max(worst, float((got - ref).norm() / ref.norm()))
    return worst


def s3_numbers(t0: float, n: int = 100) -> tuple[float, float, float, float]:
    """Data N(0, I): v is linear in x, so the completion is linear. Coordinate 0 carries x_t0, coordinate i the i-th step noise.
    Returns (coefficient, exact, variance, exact)."""
    k0 = B.start_index(t0, n)
    m = n - k0
    x = torch.zeros(m, dtype=torch.float64)
    x[0] = 1.0
    calls = []

    def velocity(y, t):
        return (2 * t - 1) / ((1 - t) ** 2 + t ** 2) * y

    def noise():
        calls.append(1)
        e = torch.zeros(m, dtype=torch.float64)
        e[len(calls)] = 1.0
        return e

    out = B.complete(x, k0, n, velocity, noise)
    d = (1 - t0) ** 2 + t0 ** 2
    assert len(calls) == m - 1
    return float(out[0]), (1 - t0) / d, float((out[1:] ** 2).sum()), t0 ** 2 / d


def test_s2_step_equals_the_score_form():
    assert s2_error() <= 1e-6


def test_s3_gaussian_closed_form():
    a, a0, v, v0 = s3_numbers(0.8)
    assert abs(v0 - 0.9412) < 1e-4
    assert abs(a / a0 - 0.932) <= 0.01 and abs(v / v0 - 1.005) <= 0.02
    for t0 in (0.6, 0.4):
        a, a0, v, v0 = s3_numbers(t0)
        assert abs(v / v0 - 1) <= 0.03
        f, _, w, _ = s3_numbers(t0, 1000)                                            # converges to the exact conditional law
        assert abs(f / a0 - 1) < abs(a / a0 - 1) + 1e-12 and abs(w / v0 - 1) < 0.005


def test_grid_and_number_of_calls():
    ts = B.grid(100)
    assert len(ts) == 101 and ts[0] == 1.0 and ts[-1] == 0.0
    assert np.allclose(np.diff(ts), -0.01, atol=1e-12)
    assert [B.start_index(t, 100) for t in (0.8, 0.6, 0.4)] == [20, 40, 60]
    for bad in (1.0, 0.0, 0.805):
        with pytest.raises(ValueError):
            B.start_index(bad, 100)
    seen = []
    B.complete(torch.zeros(3), 60, 100, lambda x, t: seen.append(t) or x * 0, lambda: torch.zeros(3))
    assert len(seen) == 40 and abs(seen[0] - 0.4) < 1e-12 and abs(seen[-1] - 0.01) < 1e-12


def test_last_step_is_noise_free_and_noising_formula():
    x, v = torch.tensor([1.5]), torch.tensor([0.25])
    out = B.complete(x, 99, 100, lambda *_: v, lambda: pytest.fail("noise in the last step"))
    assert torch.allclose(out, x - 0.01 * v)
    z = np.random.default_rng(0).normal(size=(250, 64)).astype(np.float32)
    e = B.noised(np.zeros_like(z), 0.6, 11) / 0.6
    assert torch.allclose(B.noised(z, 0.6, 11), 0.4 * torch.from_numpy(z) + 0.6 * e, atol=1e-6)
    assert abs(float(e.std()) - 1) < 0.03


# ------------------------------------------------------------------------------------------------------- fake generator
def _stock_loop(self, **kw):
    """Shaped like the stock one: bf16 arithmetic, one cache object, bf16 linspace grid ending in 0."""
    from transformers.cache_utils import DynamicCache, EncoderDecoderCache
    cond, _ = self._cond_from_kw(kw)
    x = torch.randn(1, self.T, 64, generator=torch.Generator().manual_seed(int(kw["seed"]))).to(BF)
    ts, cache = torch.linspace(1, 0, self.K + 1, dtype=BF), EncoderDecoderCache(DynamicCache(), DynamicCache())
    for k in range(self.K):
        tt = ts[k] * torch.ones((1,), dtype=BF)
        v, cache = self.model.decoder(hidden_states=x, timestep=tt, timestep_r=tt, attention_mask=cond["attn"],
                                      encoder_hidden_states=cond["enc"], encoder_attention_mask=cond["enc_m"],
                                      context_latents=cond["ctx"], use_cache=True, past_key_values=cache)
        x = x - v * ((ts[k] - ts[k + 1]) * torch.ones((1,), dtype=BF))[:, None, None]
    return {"target_latents": x, "time_costs": {"diffusion_time_cost": 0.0}}


def _sample(self, caption, seeds, old=True):
    res = {}

    def work():
        try:
            with torch.inference_mode():
                kw = {"caption": caption, "seed": int(seeds[0]), "src_latents": torch.zeros(1, self.T, 64, dtype=BF)}
                r = self._orig_generate_audio(**kw)
                assert set(r) == {"target_latents", "time_costs"} and r["target_latents"].dtype == BF
                with torch.inference_mode(False):
                    res["x"] = r["target_latents"].detach().float().cpu().clone()
        except BaseException as e:  # noqa: BLE001
            res["error"] = e

    with self.use_state(self.old_state if old else self.capture()), torch.no_grad(), torch.autocast("cpu", dtype=BF):
        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join()
        if "error" in res:
            raise res["error"]
        self.last_clean, cond = res["x"], self._cond(caption)
        with K.fixed():
            return self.last_clean.clone(), cond, [(self._audio(res["x"].clone()), 48000)]


def fake_policy(cfg):
    p = K.kv_policy(cfg)
    fwd = K.KVDecoder.forward

    class Dec(K.KVDecoder):
        def forward(self, hidden_states, **kw):
            v, cache = fwd(self, hidden_states, **kw)
            return (v + 0.5 * hidden_states.float()).to(BF), cache

    p.model.decoder.__class__ = Dec
    cond = p._cond
    ns = {"sample": _sample, "_orig_generate_audio": _stock_loop,
          "_cond_from_kw": lambda self, kw: ({k: v.to(BF) for k, v in cond(kw["caption"]).items()}, None)}
    p.__class__ = type("LoopFakePolicy", (type(p),), ns)
    return p


@pytest.fixture()
def world(tmp_path):
    cfg = C.load_config(root=tmp_path)
    cfg["ext_run"] = {"mock_rm": True, "limit_prompts": None, "limit_rounds": None, "limited": False}
    pol, paths = fake_policy(cfg), DV.dev_paths(cfg, n=2)
    X.synthetic_dev(cfg, paths, 2)
    d = tmp_path / "ext" / "POOL"
    d.mkdir(parents=True)
    sha = G.resolve_model(cfg, "base", pol)["state_sha256"]
    C.write_csv(d / "manifest.csv", [
        {"model": "base", "prompt_id": r["sample_id"], "k": k, "seed": G.gen_seed(r["sample_id"], k), "cfg_scale": "1", "steps": 50,
         "checkpoint_sha256": sha, "caption_sha256": C.sha256_text(r["gen_prompt"]), "gpu": "x"}
        for r in DV.load_dev(paths) for k in range(4)], G.MANIFEST)
    exp = {"id": "W33_G1B_BASE", "type": "g1b_branch", "prompts": 2, "trunks": 3, "t_starts": [0.8, 0.4], "sde_t_starts": [0.4], "sde_trunks": 2,
           "branches": 2, "ode_branches": 1,
           "grid_steps": 10, "s1_prompts": 1, "pool": {"manifest": "POOL/manifest.csv", "model": "base", "per_prompt": 4},
           "expected": {"clips": 26}, "_dev_paths": paths, "_stamp_base": tmp_path, "stamp": _stamp(tmp_path)}
    return cfg, pol, exp, tmp_path / "ext" / "W33_G1B_BASE"


def _stamp(base: Path) -> dict:
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()                                          # noqa: E731
    for n, t in (("rules.md", "rules"), ("a.py", "pass")):
        (base / n).write_text(t)
    (base / "sums.txt").write_text(f"{sha(base / 'rules.md')}  rules.md\n{sha(base / 'a.py')}  a.py\n")
    return {k: {"file": n, "sha256": sha(base / n)} for k, n in (("prereg", "rules.md"), ("analysis", "a.py"), ("sums", "sums.txt"))}


def _run(w, **kw):
    cfg, pol, exp, out = w
    out.mkdir(parents=True, exist_ok=True)
    return B.run(cfg, {**exp, **kw}, out, QUIET, policy=pol)


def _rows(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------------------------------------------- the whole item
def test_item_end_to_end_and_resume(world, monkeypatch):
    cfg, pol, exp, out = world
    before, orig = pol.lora_sha256(), pol._orig_generate_audio
    r = _run(world)
    assert r["failed"] == [], r
    assert pol.lora_sha256() == before and pol._orig_generate_audio == orig
    m, s = _rows(out / "manifest.csv"), _rows(out / "g1b_per_clip.csv")
    assert len(m) == len(s) == 26 and list(s[0]) == B.MERGED
    trunks, comps = [x for x in m if x["kind"] == "trunk"], [x for x in m if x["kind"] != "trunk"]
    assert len(trunks) == 6 and {x["model"] for x in trunks} == {"g1b_trunk_j0", "g1b_trunk_j1", "g1b_trunk_j2"}
    assert {(x["model"], x["kind"], x["t_start"], x["steps"], x["dit_calls"], x["grid_steps"], x["start_index"]) for x in comps} == \
        {(f"g1b_t040_j{j}", "sde", "0.4", "4", "4", "10", "6") for j in (0, 1)} | \
        {(f"g1b_ode_{t}_j{j}", "ode", v, n, n, "50", i) for t, v, n, i in (("t080", "0.8", "40", "10"), ("t040", "0.4", "20", "30"))
         for j in (0, 1, 2)}
    assert max(float(x["t_rounding_max"]) for x in comps if x["kind"] == "ode") == pytest.approx(0.0028125, abs=1e-9)
    assert {(x["kind"], x["noise_level"], x["step_seed"] == "") for x in m} == \
        {("trunk", "0", True), ("sde", "sqrt2", False), ("ode", "0", True)}
    x0 = {x["x0_key"]: x["x0_sha256"] for x in trunks}
    assert len(set(x0.values())) == 6 and all(x["x0_sha256"] == x0[x["x0_key"]] for x in comps)
    assert len({x["seed"] for x in m}) == 26 and len({x["sha256"] for x in m}) == 26
    assert len({x["eps_seed"] for x in comps}) == 12
    assert {x["eps_seed"] for x in comps if x["kind"] == "sde"} < {x["eps_seed"] for x in comps if x["kind"] == "ode"}
    assert all(math.isfinite(float(x["m3"])) and math.isfinite(float(x["centroid_hz"])) for x in s)
    assert {(x["kind"], x["branch"]) for x in s} == {("trunk", ""), ("sde", "0"), ("sde", "1"), ("ode", "0")}
    assert max(float(x["v_first_maxdiff"]) for x in comps) == 0.0                 # the three clips of one state start with one velocity
    # one completion recomputed from the stored files only
    c = next(x for x in comps if x["kind"] == "sde" and x["t_start"] == "0.4" and x["trunk"] == "1" and x["branch"] == "1")
    z = np.load(out / "gen" / "latents" / f"g1b_trunk_j{c['trunk']}" / f"{c['prompt_id']}_k0.npz")["latent"]
    v = np.load(cfg_path(cfg, c["velocity_path"]))
    t0, k0 = float(c["t_start"]), int(c["start_index"])
    eps = torch.randn(z.shape, generator=torch.Generator().manual_seed(int(c["eps_seed"])))
    x = (1 - t0) * torch.from_numpy(z) + t0 * eps
    assert np.array_equal(v["x"], x.numpy()) and float(v["t"]) == t0
    cap = next(q["gen_prompt"] for q in DV.load_dev(exp["_dev_paths"]) if q["sample_id"] == c["prompt_id"])
    with torch.no_grad(), pol.use_state(pol.reference_state):
        net = B.Net(pol, pol._cond_from_kw({"caption": cap})[0])
        gen, x = torch.Generator().manual_seed(int(c["step_seed"])), x[None]
        assert np.array_equal(net(x, t0)[0].numpy(), v["v"])
        net.reset()
        for i in range(k0, 10):
            t, h = 1 - i / 10, 0.1
            u = net(x, t)
            x = x - t * u if i == 9 else \
                x - h * (2 * u + x / (1 - t)) + math.sqrt(2 * t * h / (1 - t)) * torch.randn(z.shape, generator=gen)[None]
        got = np.load(cfg_path(cfg, c["latent_path"]))["latent"]
        assert got.dtype == np.float16 and np.allclose(got, x[0].to(BF).float().numpy(), atol=2e-2)
        # the ode clip of the same state, by a bf16 Euler loop written out
        o = next(x for x in comps if x["kind"] == "ode" and x["eps_seed"] == c["eps_seed"])
        x, ts = torch.from_numpy(v["x"]).to(BF)[None], torch.linspace(1, 0, 51, dtype=BF)
        net.reset()
        for i in range(30, 50):
            x = x - net(x, ts[i]) * (ts[i] - ts[i + 1])
        assert np.array_equal(np.load(cfg_path(cfg, o["latent_path"]))["latent"], x[0].float().numpy().astype(np.float16))
    # a second start makes nothing new; a lost file is made again, identically
    n = []
    real = type(pol).sample
    monkeypatch.setattr(type(pol), "sample", lambda self, *a, **k: n.append(1) or real(self, *a, **k))
    old = {k: (x["sha256"], x["latent_sha256"]) for x in m for k in [(x["model"], x["prompt_id"], x["k"])]}
    assert _run(world)["failed"] == [] and len(n) == 1                                                       # S1 only
    cfg_path(cfg, c["path"]).unlink()
    assert _run(world)["failed"] == [] and len(n) == 3
    new = _rows(out / "manifest.csv")
    assert {(x["model"], x["prompt_id"], x["k"]): x["sha256"] for x in new} == {k: v[0] for k, v in old.items()}


def cfg_path(cfg, rel):
    return C.root(cfg) / rel


def test_clips_of_other_code_or_source_stop_the_item(world, monkeypatch):
    assert _run(world)["failed"] == []
    man = world[3] / "manifest.csv"
    text = man.read_text(encoding="utf-8")
    monkeypatch.setattr(B, "code_identity", lambda: "g1b.py:other")
    with pytest.raises(RuntimeError, match="other code"):
        _run(world)
    monkeypatch.undo()
    rows = _rows(man)
    rows[-1]["x0_sha256"] = "0" * 64
    C.write_csv(man, rows, list(rows[0]))
    with pytest.raises(RuntimeError, match="x0_sha256"):
        _run(world)
    man.write_text(text, encoding="utf-8")
    assert _run(world)["failed"] == []


def test_failed_s1_stops_before_the_first_clip(world, monkeypatch):
    real, grid = B.ode, B.stock_grid
    monkeypatch.setattr(B, "make_trunks", lambda *a: pytest.fail("a clip was generated"))
    shifted = lambda n, d, t: torch.cat([grid(n, d, t)[:1], grid(n, d, t)[1:-1] + 2 ** -7, grid(n, d, t)[-1:]])     # noqa: E731
    for name, bad in (("ode", lambda x, ts, v, keep=(): (lambda r: (r[0] + (0 if keep else 1e-3), r[1]))(real(x, ts, v, keep))),
                      ("ode", lambda x, ts, v, keep=(): (real(x, ts, v, keep)[0] * float("nan"), real(x, ts, v, keep)[1])),
                      ("stock_grid", shifted)):
        monkeypatch.setattr(B, name, bad)
        r = _run(world)
        assert [f for f in r["failed"] if "S1" in str(f)] and not (world[3] / "manifest.csv").exists(), name
        monkeypatch.setattr(B, name, real if name == "ode" else grid)
    monkeypatch.undo()
    f = B.run_s1(world[0], world[1], G.resolve_model(world[0], "base", world[1])["state"], DV.load_dev(world[2]["_dev_paths"])[:1], 10,
                 [2, 6], QUIET)
    assert f["ok"] and f["n"] == 4 and f["max_abs_diff"] == 0.0
    assert {k for k in next(iter(f["prompts"].values())) if "_from_" in k} == \
        {"stock_from_10_of_50", "stock_from_30_of_50", "own_from_2_of_10", "own_from_6_of_10"}


def test_a_score_that_is_not_finite_never_passes(world, monkeypatch):
    from ext import score as S
    real = S.score_set

    def scored(cfg, man, out, **kw):
        r = real(cfg, man, out, **kw)
        rows = _rows(out / "per_clip.csv")
        next(x for x in rows if x["silent"] != "1")["m3"] = ""                                   # how a NaN is stored
        C.write_csv(out / "per_clip.csv", rows, list(rows[0]))
        return r
    monkeypatch.setattr(S, "score_set", scored)
    with pytest.raises(ValueError, match="could not convert"):                                   # the runner writes FAIL
        _run(world)
    monkeypatch.undo()
    assert _run(world)["failed"] == []


def test_a_retried_completion_is_the_same_clip(world, monkeypatch):
    cfg, pol, exp, out = world
    base = G.resolve_model(cfg, "base", pol)
    r = DV.load_dev(exp["_dev_paths"])[0]
    x, res = B.noised(np.zeros((pol.T, 64), np.float32), 0.8, 3), []
    fwd = type(pol.model.decoder).forward
    for kind, fail_at in (("sde", None), ("sde", 4), ("ode", None), ("ode", 4)):
        n = []

        def forward(self, hidden_states, **kw):
            n.append(1)
            if fail_at == len(n):
                raise RuntimeError("transient")
            return fwd(self, hidden_states, **kw)
        monkeypatch.setattr(type(pol.model.decoder), "forward", forward)
        info = {}
        with B.sampling_loop(pol, B.completion(pol, x, kind, 2, 10, 77 if kind == "sde" else "", info)):
            _, _, retries, _, probe = G.generate_one(cfg, pol, r["gen_prompt"], 5, base["state"], 1.0, 50, QUIET, "t")
        res.append(pol.last_clean.clone())
        assert retries == (fail_at is not None) and int(probe["dit_calls"]) == 8 and info["v_first"].shape == (1, pol.T, 64)
    assert torch.equal(res[0], res[1]) and torch.equal(res[2], res[3]) and not torch.equal(res[0], res[2])


# ------------------------------------------------------------------------------------------------------- guards
def test_stamp_guard(world, monkeypatch):
    cfg, pol, exp, out = world
    monkeypatch.setattr(type(pol), "sample", lambda *a, **k: pytest.fail("generated without fixed rules"))
    base, st = exp["_stamp_base"], exp["stamp"]
    assert B.check_stamp(exp, base) == {k: v["sha256"] for k, v in st.items()}
    for bad, msg in (({**st, "prereg": {"file": "rules.md", "sha256": "PENDING"}}, "not fixed"),
                     ({k: v for k, v in st.items() if k != "sums"}, "must name"),
                     ({**st, "analysis": {"file": "none.py", "sha256": "0" * 64}}, "missing"),
                     ({**st, "analysis": {"file": "a.py", "sha256": "0" * 64}}, "differs")):
        with pytest.raises(RuntimeError, match=msg):
            _run(world, stamp=bad)
    good, a = (base / "sums.txt").read_text(), C.sha256_file(base / "rules.md")
    for text, msg in (("nothing", "unreadable"), (f"{a}  rules.md\n", "does not list the analysis"),
                      (good + f"{a}  extra.json\n", "extra.json is missing"),
                      (good.replace(a, "0" * 64), "rules.md is missing or differs")):
        (base / "sums.txt").write_text(text)
        with pytest.raises(RuntimeError, match=msg):
            _run(world, stamp={**st, "sums": {"file": "sums.txt", "sha256": C.sha256_file(base / "sums.txt")}})


def test_pool_and_card_guards(world, monkeypatch):
    cfg, pol, exp, out = world
    monkeypatch.setattr(type(pol), "sample", lambda *a, **k: pytest.fail("generated"))
    with pytest.raises(RuntimeError, match="needs a"):
        _run(world, gpu_contains="5070")
    with pytest.raises(RuntimeError, match="do not match"):
        _run(world, pool={**exp["pool"], "per_prompt": 5})
    man = C.root(cfg) / "ext" / "POOL" / "manifest.csv"
    rows = _rows(man)
    keep = dict(rows[1])
    rows[1]["seed"] = B.trunk_seed(DV.load_dev(exp["_dev_paths"])[0]["sample_id"], 1)
    C.write_csv(man, rows, G.MANIFEST)
    with pytest.raises(RuntimeError, match="shared trunk seeds"):
        _run(world)
    for col, val in (("caption_sha256", "0"), ("checkpoint_sha256", "0"), ("steps", "27")):
        rows[1] = {**keep, col: val}
        C.write_csv(man, rows, G.MANIFEST)
        with pytest.raises(RuntimeError, match="do not match"):
            _run(world)


def test_formal_item_file():
    p = EXPR4 / "ext" / "experiments" / "W33_G1B_BASE.yaml"
    txt, e = p.read_text(encoding="utf-8"), R.load_experiment("W33_G1B_BASE")
    assert e["type"] == "w33_g1b" and R.handler(e["type"]) is B.run and R.optional_code(e) == [] and R.p3_gen_models(e) == []
    assert "ext/g1b.py" in R.TRAINER_CODE["w33_g1b"]
    assert (e["prompts"], e["trunks"], e["t_starts"], e["sde_t_starts"], e["sde_trunks"], e["branches"], e["ode_branches"], e["grid_steps"],
            e["s1_prompts"]) == (48, 4, [0.8, 0.6, 0.4], [0.6], 2, 2, 1, 100, 2)
    assert e["expected"] == {"clips": 960} and e["gpu_contains"] == "5070" and "checkpoint" not in e and "overrides" not in e
    assert "TEST" not in e["id"] and "test100" not in txt and "test_refs_dir" not in e
    assert not any(w in txt.lower() for w in ("bach" + "elor1", "icc" + "id", "/shared/", "/home/", "c:" + "/users", "app" + "data"))
    ids = {q.stem for q in p.parent.glob("*.yaml")} - {p.stem}
    assert not [i for i in ids if i.startswith(p.stem) or p.stem.startswith(i)]
    dev = [{"sample_id": f"x_dev_{i:03d}", "gen_prompt": "x"} for i in range(48)]
    tr, co = B.plan(dev, e)
    ode, sde = [i for i in co if i["kind"] == "ode"], [i for i in co if i["kind"] == "sde"]
    assert (len(tr), len(ode), len(sde), len(co)) == (192, 576, 192, 768)
    assert [sum(i["steps"] for i in x) for x in (tr, ode, sde)] == [9600, 17280, 11520]
    assert {(i["prompt_id"], i["j"], i["t0"], i["k"]) for i in sde} == {(r["sample_id"], j, 0.6, b) for r in dev for j in (0, 1) for b in (0, 1)}
    assert {(i["prompt_id"], i["j"], i["t0"], i["k"]) for i in ode} == {(r["sample_id"], j, t, 0) for r in dev for j in range(4)
                                                                       for t in (0.8, 0.6, 0.4)}
    state = {(i["prompt_id"], i["j"], i["t0"]): i["eps_seed"] for i in ode}
    assert all(state[i["prompt_id"], i["j"], i["t0"]] == i["eps_seed"] for i in sde)
    assert {(i["t0"], i["k0"]) for i in co if i["kind"] == "ode"} == {(0.8, 10), (0.6, 20), (0.4, 30)}
    from ext.lora_gate import gate_steps                                              # the hand-over steps of wave 33a
    assert [max(gate_steps(f"high{h:02d}", 50)) + 1 for h in (8, 6, 4)] == [10, 20, 30]
    with pytest.raises(RuntimeError, match="copy"):
        B.plan(dev[:1], {**e, "ode_branches": 2})
    for bad in ({"sde_t_starts": [0.5]}, {"sde_trunks": 5}, {"ode_branches": 0}):
        with pytest.raises(RuntimeError, match="also have an ode clip"):
            B.plan(dev[:1], {**e, **bad})
    assert not {G.gen_seed(r["sample_id"], k) for r in dev for k in range(64)} & {i["seed"] for i in tr + co}
    st = yaml.safe_load(txt)["stamp"]
    if re.fullmatch(r"[0-9a-f]{64}", st["prereg"]["sha256"]):                                       # after the rules were stamped
        assert B.check_stamp(e) == {k: v["sha256"] for k, v in st.items()}


if __name__ == "__main__":
    print("S2 max relative error", s2_error())
    for t_ in (0.8, 0.6, 0.4):
        a_, a0_, v_, v0_ = s3_numbers(t_)
        print(f"S3 t0={t_}: coefficient {a_:.6f} = {a_ / a0_:.5f} x exact {a0_:.6f}; variance {v_:.6f} = {v_ / v0_:.5f} x exact {v0_:.6f}")
