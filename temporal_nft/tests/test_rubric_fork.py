"""Reviewed-parent logic after the A8 commit, and R2 batch-credit edge cases."""
import copy
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train  # noqa: E402

OLD = "832ecb0c836befe8ad40b6f93d6d9bed3bc4b7d0b7339dd60b31238a03a7549f"
NEW = "d074c31de4cdd5f779ef7fc75f8f46ba561704ce7eeec05c09abb38b29e9a666"


def records(commit, credit_old=OLD, credit_new=NEW, other_new="b" * 64):
    hashes = {"scripts/train.py": "t" * 64, "tnft/credit.py": credit_old, "tnft/ddpo.py": "d" * 64,
              "tnft/objective.py": "o" * 64}
    saved = {"config": {}, "source_hashes": hashes, "git_provenance": {"commit": commit + "0" * 28},
             "gpu": "NVIDIA GeForce RTX 5090"}
    record = copy.deepcopy(saved)
    record["source_hashes"].update({"scripts/train.py": "n" * 64, "tnft/credit.py": credit_new,
                                    "tnft/ddpo.py": "e" * 64})
    record["git_provenance"] = {"commit": "f" * 40}
    if other_new:
        record["source_hashes"]["tnft/objective.py"] = saved["source_hashes"]["tnft/objective.py"]
    return saved, record


def check(saved, record, parent, cfg=None, method="standard"):
    cfg = cfg or {"seed": 47}
    return train.fork_mismatch(saved, record, dict(cfg), dict(cfg), 160, 160, 640, parent, method)


@pytest.mark.parametrize("commit,parent", [("2a038514901c", "weekend_confirm640_A3_s47_lane0"),
                                           ("85fe719dc45a", "weekend_confirm640_A3_s47_lane0"),
                                           ("89da0524e3a9", "monday_confirm640_A6_s47_lane0"),
                                           ("12f754f1f209", "formal_A6_s42_lane0")])
def test_reviewed_parents_extend_across_the_a8_commit(commit, parent):
    saved, record = records(commit)
    assert check(saved, record, parent) is None
    assert check(saved, record, parent, method="double_centered") is None


def test_equivalence_is_limited():
    saved, record = records("2a038514901c")
    parent = "weekend_confirm640_A3_s47_lane0"
    # A joint-mapping run is not covered by the bit-identity regression.
    assert check(saved, record, parent, cfg={"mapping": "joint"}) == "source hashes"
    # Any other credit.py revision, or another changed tnft file, is still refused.
    s2, r2 = records("2a038514901c", credit_new="c" * 64)
    assert check(s2, r2, parent) == "source hashes"
    s3, r3 = records("2a038514901c")
    r3["source_hashes"]["tnft/objective.py"] = "x" * 64
    assert check(s3, r3, parent) == "source hashes"
    # Reviewed commit but wrong prefix, or an unreviewed commit: source revision.
    assert check(saved, record, "monday_confirm640_A3_s47_lane0") == "source revision"
    s4, r4 = records("ffffffffffff")
    assert check(s4, r4, parent) == "source revision"
    # DDPO runs compare tnft/ddpo.py, which changed in 84af537.
    assert check(saved, record, parent, method="ddpo") == "source hashes"


def test_same_snapshot_fork_needs_no_review():
    saved, record = records("2a038514901c", credit_new=OLD)
    record["source_hashes"] = dict(saved["source_hashes"])
    record["git_provenance"] = saved["git_provenance"]
    assert check(saved, record, "monday_rubricR2_640_A3_s42_lane0") is None


def test_snapshot_credit_revision_is_reviewed():
    """The deployed tnft/credit.py must be a revision the fork review covers; a new revision needs
    a reviewed REVIEWED_EQUIVALENT entry first, or every Phase B fork of an older parent fails."""
    import hashlib
    current = hashlib.sha256((Path(__file__).resolve().parents[1] / "tnft/credit.py").read_bytes()).hexdigest()
    assert current in {OLD, NEW}, f"unreviewed tnft/credit.py revision {current}"
    assert {(k[1], k[2]) for k in train.REVIEWED_EQUIVALENT} == {(OLD, NEW)}


def test_hash_constants_match_the_regression_test():
    text = (Path(__file__).resolve().parent / "test_joint_projection.py").read_text()
    assert OLD in text  # the 89da052 credit.py the A8 regression rebuilds bit for bit


def cfg(**kw):
    base = {"adv_clip": 5., "lambda_local": 1., "batch_std": "raw", "batch_norm": True}
    base.update(kw)
    return base


def test_zero_variance_prompts_and_batch():
    G, T = 4, 30
    r = torch.rand(3, G, T)
    r[1] = .3  # one prompt with identical samples
    mask = torch.ones(3, G, T, dtype=torch.bool)
    w, s = train.batch_credit(r, mask, None, cfg(), "double_centered", "none", [1, 2, 3])
    assert torch.isfinite(w).all() and torch.equal(w[1], torch.full((G, T), .5))
    flat = torch.full((2, G, T), .7)
    w, s = train.batch_credit(flat, torch.ones_like(flat, dtype=torch.bool), None, cfg(),
                              "double_centered", "none", [1, 2])
    # fp32 std of a constant is not exactly 0, so kappa is only ~1; the weights are exactly 1/2.
    assert torch.equal(w, torch.full_like(flat, .5)) and torch.allclose(s["per_prompt_kappa"], torch.ones(2), atol=1e-2)


def test_lambda_zero_gives_identical_weights_loss_gradient_and_adamw_step():
    torch.manual_seed(0)
    r = torch.randn(3, 4, 30, dtype=torch.float64)
    mask = torch.ones_like(r, dtype=torch.bool)
    wa, _ = train.batch_credit(r, mask, None, cfg(lambda_local=0.), "standard", "none", [5, 6, 7])
    w6, _ = train.batch_credit(r, mask, None, cfg(lambda_local=0.), "double_centered", "none", [5, 6, 7])
    assert torch.equal(wa, w6)
    from tnft.objective import nft_loss
    steps = []
    for w in (wa, w6):
        torch.manual_seed(1)
        W = torch.nn.Parameter(torch.randn(8, 8, dtype=torch.float64) * .1)
        opt = torch.optim.AdamW([W], lr=3e-4, weight_decay=.01)
        torch.manual_seed(2)
        x0 = torch.randn(12, 30, 8, dtype=torch.float64)
        noise = torch.randn_like(x0)
        t = torch.rand(12, dtype=torch.float64) * .9 + .05
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * noise
        old, ref = xt @ torch.eye(8, dtype=torch.float64) * .9, xt * 1.1
        for i in range(12):
            loss, _ = nft_loss(xt[i:i + 1] @ W, old[i:i + 1], ref[i:i + 1], x0[i:i + 1], xt[i:i + 1],
                               t[i:i + 1], w.reshape(12, 30)[i:i + 1], reference_coefficient=1e-3)
            (loss / 12).backward()
        grad = W.grad.clone()
        opt.step()
        steps.append((grad, W.detach().clone()))
    assert torch.equal(steps[0][0], steps[1][0]) and torch.equal(steps[0][1], steps[1][1])
