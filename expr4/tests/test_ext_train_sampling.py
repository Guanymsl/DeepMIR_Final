"""ext/sampling.py (prompt sampling, two-stage G) and their trainer integration. CPU."""
import math

import numpy as np
import pytest

from ext import sampling as S


def test_uniform_until_statistics_exist():
    for kind in S.SAMPLERS:
        s = S.PromptSampler(kind, 5)
        assert np.allclose(s.probs(), 0.2)
    s = S.PromptSampler("difficulty", 5)
    s.update(0, [0.5, 0.5])                              # one value per reward: std 0 -> still uniform
    assert np.allclose(s.probs(), 0.2)


def test_difficulty_probabilities_by_hand():
    s = S.PromptSampler("difficulty", 4)
    s.update(0, [0.0, 1.0])            # mean 0.5
    s.update(1, [1.0, 1.0])            # mean 1.0
    s.update(0, [0.0, 0.0])            # EMA 0.5 * 0 + 0.5 * 0.5 = 0.25
    allr = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    gm, tau = np.mean(allr), np.std(allr)
    mu = np.array([0.25, 1.0, gm, gm])
    z = np.exp(-mu / tau - (-mu / tau).max())
    want = 0.8 * z / z.sum() + 0.2 / 4
    assert np.allclose(s.probs(), want / want.sum())
    assert s.probs()[0] > s.probs()[2] > s.probs()[1]                # harder prompts more often
    w, wn = s.importance_weight(s.probs()[0])
    assert w == pytest.approx(min(max(0.25 / s.probs()[0], 0.2), 5)) and wn == pytest.approx(1.0)
    w2, wn2 = s.importance_weight(0.01)
    assert w2 == 5.0 and wn2 == pytest.approx(5.0 / ((w + 5.0) / 2))


def test_progress_probabilities_by_hand():
    s = S.PromptSampler("progress", 4)
    s.update(0, [0.0])
    s.update(0, [1.0])                  # prog 1.0
    s.update(1, [0.2])
    s.update(1, [0.3])                  # prog 0.1
    assert s.prog.n == 2
    term_def = [1.0, 0.1]
    fill = np.percentile(term_def, 90)
    term = np.array([1.0, 0.1, fill, fill])
    tau = np.std(term_def)
    z = np.exp(term / tau - (term / tau).max())
    want = 0.8 * z / z.sum() + 0.05
    assert np.allclose(s.probs(), want)


def test_draws_are_seeded_by_round_and_state_roundtrips():
    s = S.PromptSampler("difficulty", 7)
    rng = np.random.default_rng(3)
    draws = []
    for r in range(1, 30):
        i, p = s.draw(r)
        assert abs(p.sum() - 1) < 1e-12 and np.all(p > 0)
        s.importance_weight(p[i])
        s.update(i, rng.normal(size=4))
        draws.append(i)
        t = S.PromptSampler("difficulty", 7, state=s.to_dict())
        assert t.to_dict() == s.to_dict() and np.array_equal(t.probs(), s.probs())
    from common import seed_for
    s0 = S.PromptSampler("uniform", 7)
    assert s0.draw(5)[0] == int(np.random.default_rng(seed_for("expr4x_ps", 5)).choice(7, p=np.full(7, 1 / 7)))
    sm = S.PromptSampler.summary(np.full(7, 1 / 7))
    assert sm["kl_to_uniform"] == pytest.approx(0.0, abs=1e-12) and sm["entropy"] == pytest.approx(math.log(7))


def test_two_stage_rule_and_exact_budget():
    two = S.TwoStageG(warmup=3)
    d = [two.decide(r, [0.0, g], used_before=0) for r, g in enumerate([0.5, 0.1, 0.3], start=1)]
    assert all(x["expand"] for x in d) and d[0]["threshold"] is None
    x = two.decide(4, [0.0, 0.29], used_before=0)               # median(0.5, 0.1, 0.3) = 0.3 > 0.29
    assert x["threshold"] == pytest.approx(0.3) and not x["expand"]
    x = two.decide(5, [0.0, 0.3], used_before=0)                # median(0.5, 0.1, 0.3, 0.29) = 0.295 <= 0.3
    assert x["expand"]
    x = two.decide(6, [1.0, 0.0], used_before=795)              # 795 + 8 > 800: blocked
    assert x["want_expand"] and not x["expand"] and x["budget_blocked"]
    assert S.TwoStageG(state=two.to_dict()).gaps == two.gaps
    # simulated runs: always exactly 800 clips, 100..400 rounds
    for seed in range(20):
        rng = np.random.default_rng(seed)
        t, used, rounds = S.TwoStageG(), 0, 0
        while not t.exhausted(used, rounds):
            rounds += 1
            used += 8 if t.decide(rounds, rng.normal(size=2), used)["expand"] else 2
        assert used == 800 and 100 <= rounds <= 400


def test_adaptive_g_and_sampling_through_the_trainer(tmp_path, monkeypatch):
    import test_ext_train_helpers as H
    if not H.READY:
        pytest.skip("GCCA project (gcca_experiment) not found")
    import common as C
    import reward as RW
    from ext import train_variant as TV
    (tmp_path / "cache").mkdir()
    cfg, pol = H.formal_tree(tmp_path / "cache", monkeypatch, tmp_path / "t")
    root = C.root(cfg)
    ag = {"first": 2, "expand_to": 6, "warmup": 2, "budget": 20, "max_rounds": 8}
    st = TV.run(cfg, H.exp("T_ag", "diffusion_nft", {"adaptive_g": ag}), root / "ext" / "T_ag", policy=pol,
                reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS", st["failed"]
    rows = C.read_csv(root / "ext" / "T_ag" / "run" / "training_log.csv")
    G = [int(r["group_size"]) for r in rows]
    assert sum(G) == 20 == st["counts"]["generated_samples"] and set(G) <= {2, 6} and G[:2] == [6, 6]
    assert st["counts"]["backward_calls"] == 20 * 4 and st["counts"]["rounds"] == len(rows)
    assert st["counts"]["checkpoints"][-1] == len(rows) and st["counts"]["checkpoints"] == st["counts"]["val_rounds"]
    assert [int(r["two_stage_expanded"]) for r in rows] == [int(g == 6) for g in G]
    assert [r["prompt_sample_id"] for r in rows][:4] == ["t_train_001", "t_train_002", "t_train_000", "t_train_001"]
    # difficulty sampling: sampling_log, IW as loss scale, probabilities logged
    st = TV.run(cfg, H.exp("T_ps", "ddpo", {"prompt_sampling": "difficulty", "rounds": 6}), root / "ext" / "T_ps",
                policy=pol, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert st["state"] == "PASS"
    sl = C.read_csv(root / "ext" / "T_ps" / "run" / "sampling_log.csv")
    assert [int(r["round"]) for r in sl] == list(range(1, 7))
    for r in sl:
        p = [float(x) for x in r["probs"].split(";")]
        assert abs(sum(p) - 1) < 1e-9 and float(r["p_chosen"]) == p[int(r["prompt_index"])]
    iw = [float(r["iw_raw"]) for r in sl]
    assert [float(r["iw"]) for r in sl] == pytest.approx([w / np.mean(iw[:i + 1]) for i, w in enumerate(iw)])
    logs = C.read_csv(root / "ext" / "T_ps" / "run" / "training_log.csv")
    assert [float(r["loss_scale"]) for r in logs] == pytest.approx([float(r["iw"]) for r in sl])
