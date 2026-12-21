import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_blitz_rows_cover_both_branches_with_whole_updates():
    from weekend_worker import BLITZ_TIERS, BLITZ_TRAIN_DEADLINE, TRAIN_DEADLINE, blitz_rows

    rows = blitz_rows()
    for tiers in BLITZ_TIERS.values():
        ids = [id_ for tier in tiers for id_ in tier]
        assert len(ids) == len(set(ids))
        for id_ in ids:
            assert 640 % rows[id_]["config"].get("group_size", 4) == 0
    assert rows["TH"]["method"] == "double_centered"
    assert rows["TH"]["config"] == {"smoothing": "moving_average", "mapping": "projection"}
    assert rows["TH_shift"]["placebo"] == "shift" and rows["TH_perm"]["placebo"] == "temporal_permutation"
    assert rows["TH_lr4"]["config"]["learning_rate"] == 4e-5 and rows["A3_lr10"]["method"] == "standard"
    assert BLITZ_TRAIN_DEADLINE > TRAIN_DEADLINE


def test_theory_credit_is_mean_preserving_and_drops_shared_profile():
    from tnft.credit import credit_weights

    gen = torch.Generator().manual_seed(0)
    profile = torch.linspace(0, -2, 30)  # identical for every sample, like the observed ending drop
    rewards = profile + .3 * torch.randn(4, 30, generator=gen)
    w, stats = credit_weights(rewards, method="double_centered", smoothing="moving_average",
                              mapping="projection")
    assert torch.allclose(stats["preservation_error"], torch.zeros(4, dtype=w.dtype), atol=1e-5)
    shifted, _ = credit_weights(rewards + 5 * profile, method="double_centered",
                                smoothing="moving_average", mapping="projection")
    assert torch.allclose(w, shifted, atol=1e-5)


def test_worker_deadlines_follow_phase():
    from weekend_worker import BLITZ_EVAL_DEADLINE, EVAL_DEADLINE, Worker

    assert Worker(0, "blitz").eval_deadline == BLITZ_EVAL_DEADLINE
    assert Worker(1, "fill").eval_deadline == EVAL_DEADLINE
    assert Worker(2, "blitz").prefix == "blitz" and Worker(2, "first").prefix == "weekend"


def _write(fold, label, values):
    (fold / label).mkdir(parents=True)
    rows = [{"example_id": f"e{i}", "R": v, "bottom10": v, "CLAP_center10s": 0.,
             "r": [0.] * 24 + [v * 5] * 6} for i, v in enumerate(values)]
    (fold / label / "scores.json").write_text(json.dumps({"rows": rows}))


def test_blitz_report_pairs_within_seed_and_keeps_full_family(tmp_path):
    from blitz_report import PRIMARY, contrasts, holm, positions

    for seed, shift in ((42, .03), (47, .01), (50, .02)):
        fold = tmp_path / f"s{seed}_30s"
        _write(fold, "A3", [0.] * 300)
        _write(fold, "TH", [shift] * 300)
        _write(fold, "TH_perm", [shift / 2] * 300)
    _write(tmp_path / "s53_30s", "TH", [1.] * 299)  # incomplete fold is ignored
    rows = holm(contrasts(tmp_path, PRIMARY["theory"], PRIMARY["theory"]), PRIMARY["theory"])
    th_perm = next(r for r in rows if r["contrast"] == "TH-TH_perm" and r["metric"] == "R")
    assert th_perm["n"] == 3 and abs(th_perm["mean"] - .01) < 1e-12 and th_perm["primary"]
    assert th_perm["holm_family_size"] == 8
    clap = next(r for r in rows if r["contrast"] == "TH-A3" and r["metric"] == "CLAP_center10s")
    assert not clap["primary"] and "holm_p" not in clap
    pos = positions(tmp_path)
    assert pos["TH-A3"]["n_seeds"] == 3 and abs(pos["TH-A3"]["ending_share_of_R_gain"] - 1) < 1e-9
