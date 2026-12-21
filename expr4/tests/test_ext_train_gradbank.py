"""X08 gradient bank (ext/gradbank.py), CPU: exact Gram accumulation, CountSketch, and the linearity identities the
offline analysis relies on, against the real ddpo_update / nft_update. NOT results."""
import time

import numpy as np
import pytest
import torch

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason="GCCA project (gcca_experiment) not found; set GCCA_ROOT")

import common as C  # noqa: E402
import reward as RW  # noqa: E402
from ext import gradbank as GB  # noqa: E402


def test_block_store_gram_is_exact_and_truncates(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 1001)).astype(np.float32)
    st = GB.BlockStore(tmp_path / "b", 1001, 128)
    assert len(st.bounds) == 8
    st.open()
    for v in X[:6]:
        st.append(torch.from_numpy(v))
    st.flush()
    st.close()
    assert st.rows() == 6
    st.truncate(4)                                             # resume after a crash mid-prompt
    assert st.rows() == 4
    st.open()
    for v in X[4:]:
        st.append(torch.from_numpy(v))
    st.close()
    assert np.array_equal(st.vectors(9), X)
    X64 = X.astype(np.float64)
    brute = np.array([[float(np.dot(X64[i], X64[j])) for j in range(9)] for i in range(9)])
    G = st.gram(9)
    assert G.dtype == np.float64 and np.allclose(G, brute, rtol=1e-13, atol=1e-10) and np.array_equal(G, G.T)
    rs = GB.RamStore(9, 1001, 128)                             # RAM fallback: same blocks, same Gram bit for bit
    for v in X:
        rs.append(torch.from_numpy(v))
    assert rs.rows() == 9 and np.array_equal(rs.gram(9), G) and np.array_equal(rs.vectors(9), X)


def test_store_choice(tmp_path, monkeypatch):
    import collections
    du = collections.namedtuple("du", "total used free")
    monkeypatch.setattr(GB.shutil, "disk_usage", lambda p: du(0, 0, 10 * 10**9))
    assert GB.choose_store("auto", tmp_path / "s", tmp_path, 100, 10**6, 46.0) == "disk"        # 0.4 GB
    monkeypatch.setattr(GB.shutil, "disk_usage", lambda p: du(0, 0, 10**8))
    assert GB.choose_store("auto", tmp_path / "s", tmp_path, 100, 10**6, 46.0) == "ram"
    with pytest.raises(RuntimeError, match="EXPR4_SCRATCH"):
        GB.choose_store("auto", tmp_path / "s", tmp_path, 1536, 5_505_024, 20.0)
    with pytest.raises(RuntimeError, match="needed"):
        GB.choose_store("disk", tmp_path / "s", tmp_path, 100, 10**6, 46.0)


def test_countsketch_linear_and_norm_preserving():
    D = 200_000
    cs = GB.CountSketch(D)
    assert cs.seed == C.seed_for("expr4x_gb", "countsketch")
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(D, generator=g, dtype=torch.float64), torch.randn(D, generator=g, dtype=torch.float64)
    assert torch.allclose(cs(a + 2 * b), cs(a) + 2 * cs(b), atol=1e-9)
    assert torch.equal(cs(a), GB.CountSketch(D)(a))
    assert abs(float(cs(a).square().sum()) / float(a.double().square().sum()) - 1) < 0.05
    ip, ip_s = float(a.double() @ (a + b).double()), float(cs(a) @ cs(a + b))
    assert abs(ip_s - ip) / abs(ip) < 0.1


@pytest.fixture
def moved_policy(tmp_path, monkeypatch):
    """Formal mini tree and a policy away from its init (B != 0), theta_old = theta."""
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    sd = torch.load(C.run_dir(cfg, "ddpo") / "checkpoints" / "round_003" / "state.pt", weights_only=False)["lora"]
    g = torch.Generator().manual_seed(7)
    lora = {k: v + 0.05 * torch.randn(v.shape, generator=g) for k, v in sd.items()}
    pol.assign(lora)
    pol.old_state = {k: v.clone() for k, v in lora.items()}
    return cfg, pol


@pytest.mark.parametrize("method", ["ddpo", "diffusion_nft"])
def test_update_gradient_is_linear_in_the_loss_inputs(moved_policy, method):
    """grad of the formal update = sum_i (-a_i logp_i + beta kl_i) / (G t_i) (DDPO) and
    sum_i (r_i pos_i + (1 - r_i) neg_i + c ref_i) / (G t_i) (NFT), for several advantage vectors."""
    cfg, pol = moved_policy
    prompt = C.train_sequence(C.load_split(cfg, "train"))[0]["gen_prompt"]
    seeds = [11, 12, 13, 14]
    ts = [[3, 17, 30, 44], [0, 9, 21, 49], [5, 6, 7, 8], [40, 2, 33, 25]]
    noise = [{j: 1000 * k + j for j in t} for k, t in enumerate(ts)]
    for adv in ([1.5, -0.5, 0.25, -1.25], [0.0, 0.0, 0.0, 0.0], [7.0, -9.0, 2.0, 0.5]):     # incl. clipping at +-5
        res = GB.linearity_check(pol, method, cfg, prompt, seeds, ts, adv, noise)
        assert res["norm"] > 0 and res["rel_err"] < 1e-5, res               # float32 rounding only
    # the check has power: a wrong decomposition (sign of the advantage term flipped) is far outside the tolerance
    name = "ddpo_combination" if method == "ddpo" else "nft_combination"
    orig = getattr(GB, name)
    if method == "ddpo":
        wrong = lambda comp, a, beta, t: orig(comp, -a, beta, t)                       # noqa: E731
    else:
        wrong = lambda comp, r, c, t: orig(comp, 1 - r, c, t)                          # noqa: E731
    setattr(GB, name, wrong)
    try:
        bad = GB.linearity_check(pol, method, cfg, prompt, seeds, ts, [1.5, -0.5, 0.25, -1.25], noise)
    finally:
        setattr(GB, name, orig)
    assert bad["rel_err"] > 0.1, bad
    # the KL / reference component is not trivially zero (the policy is away from its reference)
    if method == "ddpo":
        from algorithms.ddpo import ddpo_rollout
        c = GB.ddpo_components(pol, ddpo_rollout(pol, prompt, 11), ts[0])
        assert float(c["grads"]["kl"].norm()) > 0 and float(c["grads"]["logp"].norm()) > 0
    else:
        clean, cond = pol.sample(prompt, [11], old=True)[:2]
        c = GB.nft_components(pol, clean, cond, ts[0], noise[0], cfg["train"]["diffusion_nft"], 5.0)
        assert all(float(c["grads"][k].norm()) > 0 for k in ("pos", "neg", "ref"))


def test_gradbank_end_to_end_entries_equal_brute_force(tmp_path, monkeypatch):
    from algorithms.ddpo import ddpo_rollout
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    out = C.root(cfg) / "ext" / "X08_gradbank"
    exp = {"id": "X08_gradbank", "type": "grad_bank", "n_prompts": 2, "n_samples": 2, "block_bytes": 100 * 8 * 12,
           "scratch": str(tmp_path / "scratch"), "linearity_tol": 1e-5}
    (tmp_path / "scratch").mkdir()
    before = H.snapshot(C.root(cfg) / "runs")
    st = GB.run(cfg, exp, out, policy=pol, reward=RW.MockReward())
    assert st["state"] == "PASS", st["failed"]
    assert st["counts"] == st["expected"] == GB.expected_counts(exp)
    assert H.snapshot(C.root(cfg) / "runs") == before
    assert not any((tmp_path / "scratch").rglob("*.f32"))                 # block files removed
    meta = C.read_json(out / "meta.json")
    assert set(meta["states"]) == set(GB.STATES) and all(meta["linearity"][s]["pass"] for s in GB.STATES)
    # brute force: recompute the components of samples 0 and 1 of (DDPO, u200) and compare with the stored Gram
    z = np.load(out / "gram_ddpo_u200.npz")
    assert z["gram"].shape == (8, 8) and list(z["components"]) == ["logp", "kl"]
    assert [tuple(x) for x in z["labels"][:4].tolist()] == [(0, "logp", "t_train_001", 0), (0, "kl", "t_train_001", 0),
                                                            (1, "logp", "t_train_001", 1), (1, "kl", "t_train_001", 1)]
    lora = torch.load(C.run_dir(cfg, "ddpo") / "checkpoints" / "round_003" / "state.pt", weights_only=False)["lora"]
    pol.assign(lora)
    prompt = C.train_sequence(C.load_split(cfg, "train"))[0]["gen_prompt"]
    vecs = []
    for k in (0, 1):
        tr = ddpo_rollout(pol, prompt, int(z["seeds"][k]))
        c = GB.ddpo_components(pol, tr, z["timesteps"][k].tolist())
        vecs += [c["grads"]["logp"].double(), c["grads"]["kl"].double()]
        assert z["seeds"][k] == C.seed_for("expr4x_gb", "ddpo_u200", "t_train_001", k)
    brute = torch.stack(vecs) @ torch.stack(vecs).T
    assert np.allclose(z["gram"][:4, :4], brute.numpy(), rtol=1e-10, atol=1e-14)
    sk = np.load(out / "sketch_ddpo_u200.npy")
    assert sk.dtype == np.float16 and sk.shape == (8, GB.SKETCH_DIM)
    want = GB.CountSketch(vecs[0].numel())(vecs[0].float()).numpy()
    assert np.allclose(sk[0].astype(np.float64) * z["sketch_scale"][0], want, rtol=2e-3, atol=2e-3 * np.abs(want).max())
    assert np.allclose(z["rewards"][:2], RW.MockReward().score(
        torch.stack([ddpo_rollout(pol, prompt, int(z["seeds"][k])).audio for k in (0, 1)]), 48000,
        [C.train_sequence(C.load_split(cfg, "train"))[0][cfg["train"]["reward"]["text_field"]]] * 2))
    n = np.load(out / "gram_nft_theta0.npz")
    assert n["gram"].shape == (12, 12) and list(n["components"]) == ["pos", "neg", "ref"]
    assert np.all(np.linalg.eigvalsh(n["gram"]) > -1e-9 * np.abs(n["gram"]).max())
    # idempotent: nothing recomputed, STATUS rewritten
    g_m, s_m = (out / "gram_ddpo_u200.npz").stat().st_mtime_ns, (out / "STATUS.json").stat().st_mtime_ns
    time.sleep(1.1)
    st2 = GB.run(cfg, exp, out, policy=pol, reward=RW.MockReward())
    assert st2["state"] == "PASS" and (out / "gram_ddpo_u200.npz").stat().st_mtime_ns == g_m
    assert (out / "STATUS.json").stat().st_mtime_ns != s_m


def test_gradbank_resumes_mid_state(tmp_path, monkeypatch):
    """An interruption after the first prompt of a state: the rerun keeps that prompt's vectors and gives the same
    Gram matrix as an uninterrupted run."""
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    exp = {"id": "X08_gradbank", "type": "grad_bank", "n_prompts": 2, "n_samples": 2, "states": ["nft_theta0"],
           "block_bytes": 100 * 8 * 12, "scratch": str(tmp_path / "scratch"), "linearity_tol": 1e-5}
    (tmp_path / "scratch").mkdir()
    full = C.root(cfg) / "ext" / "full"
    assert GB.run(cfg, dict(exp, vector_store="ram"), full, policy=pol, reward=RW.MockReward())["state"] == "PASS"
    assert C.read_json(full / "meta.json")["states"]["nft_theta0"]["vector_store"] == "ram"
    part = C.root(cfg) / "ext" / "part"
    calls = {"n": 0}
    orig = GB.nft_components

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:                                     # first clip of the second prompt
            raise KeyboardInterrupt
        return orig(*a, **k)
    monkeypatch.setattr(GB, "nft_components", flaky)
    with pytest.raises(KeyboardInterrupt):
        GB.run(cfg, exp, part, policy=pol, reward=RW.MockReward())
    f = C.read_json(part / "STATUS.json")
    assert f["state"] == "FAIL" and f["failed"] == ["interrupted"] and f["retry_allowed"]
    assert C.read_json(part / "progress_nft_theta0.json")["done_prompts"] == 1
    monkeypatch.setattr(GB, "nft_components", orig)
    assert GB.run(cfg, exp, part, policy=pol, reward=RW.MockReward())["state"] == "PASS"
    assert C.read_json(part / "meta.json")["states"]["nft_theta0"]["vector_store"] == "disk"
    a, b = np.load(full / "gram_nft_theta0.npz"), np.load(part / "gram_nft_theta0.npz")
    assert np.array_equal(a["gram"], b["gram"]) and np.array_equal(a["rewards"], b["rewards"])
