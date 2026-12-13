"""Cumulative lambda schedules and unchanged fixed controls."""
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train  # noqa: E402


def spec(mode, knots):
    return {"mode": mode, "knots": knots}


@pytest.mark.parametrize(
    "schedule,expected",
    [
        (None, [1., 1., 1., 1., 1.]),
        (spec("step", [[160, 0.]]), [1., 0., 0., 0., 0.]),
        (spec("step", [[160, .5], [320, 0.]]), [1., .5, .5, 0., 0.]),
        (spec("linear", [[160, 1.], [320, 0.]]), [1., 1., .5, 0., 0.]),
    ],
)
def test_strength_at_cumulative_update(schedule, expected):
    parsed = train.parse_lambda_schedule({"lambda_local": 1., "lambda_schedule": schedule})
    assert [train.lambda_at_update(1., parsed, i) for i in (159, 160, 240, 320, 640)] == expected


@pytest.mark.parametrize("knots", [[], [[-1, 0.]], [[1, -1.]], [[1, 2.]], [[1, 1.], [1, 0.]], [[1, float("nan")]]])
def test_malformed_knots_fail_before_training(knots):
    with pytest.raises(ValueError):
        train.parse_lambda_schedule({"lambda_local": 1., "lambda_schedule": spec("step", knots)})


@pytest.mark.parametrize("knot", [640, 700])
def test_first_knot_must_be_reached_by_the_zero_based_run(knot):
    cfg = {"lambda_local": 1., "updates": 640, "lambda_schedule": spec("step", [[knot, .25]])}
    with pytest.raises(ValueError, match="before the run update budget"):
        train.parse_lambda_schedule(cfg)
    cfg["lambda_schedule"] = spec("step", [[639, .25]])
    assert train.lambda_at_update(1., train.parse_lambda_schedule(cfg), 639) == .25


def test_phase_two_floor_and_fork_use_cumulative_optimizer_updates():
    cfg = {"lambda_local": 1., "updates": 640, "group_size": 4}
    candidate = {**cfg, "lambda_schedule": spec("linear", [[260, 1.], [340, .25]])}
    schedule = train.parse_lambda_schedule(candidate)
    assert [train.lambda_at_update(1., schedule, u) for u in (160, 260, 300, 320, 340, 639)] == [
        1., 1., .625, .4375, .25, .25,
    ]
    assert train.future_lambda_fork(cfg, candidate, 160, "double_centered")
    assert not train.future_lambda_fork(cfg, candidate, 320, "double_centered")
    assert not train.future_lambda_fork(cfg, {**candidate, "lambda_local": .25,
                                    "lambda_schedule": spec("step", [[260, .25]])}, 160, "double_centered")


def test_fork_changes_only_future_schedule_after_verified_trainer_revision():
    cfg = {"lambda_local": 1., "seed": 42}
    old = {"source_hashes": {"scripts/train.py": train.FIXED_LAMBDA_TRAINER_SHA, "tnft/credit.py": "same"},
           "git_provenance": {"commit": "7df1fed"}}
    new = {"source_hashes": {"scripts/train.py": "reviewed-addition", "tnft/credit.py": "same"}}
    future = {**cfg, "lambda_schedule": spec("step", [[160, 0.]])}
    past = {**cfg, "lambda_schedule": spec("step", [[159, 0.]])}

    def mismatch(record, candidate):
        return train.fork_mismatch(old, record, cfg, candidate, 160, 160, 320, "monday_A6", "double_centered")

    assert mismatch(new, future) is None
    assert mismatch(new, past) == "source revision"
    assert mismatch(new, {**future, "seed": 43}) == "source revision"
    assert mismatch({"source_hashes": {**new["source_hashes"], "tnft/credit.py": "unreviewed"}}, future) == "source revision"
    assert mismatch(old, past) == "config"


@pytest.mark.parametrize("groups", [1, 2])
def test_zero_matches_standard_and_one_matches_fixed_temporal(groups):
    cfg = json.loads((ROOT / "configs/standard_nft.json").read_text())
    cfg.update(prompts_per_update=groups, batch_std="raw", batch_norm=True)
    rewards = torch.randn(groups, 4, 30, generator=torch.Generator().manual_seed(952))
    mask = torch.ones_like(rewards, dtype=torch.bool)
    mass = torch.ones_like(rewards)
    schedule = train.parse_lambda_schedule({"lambda_local": 1., "lambda_schedule": spec("step", [[2, 0.]])})

    def weights(method, value):
        if groups == 1:
            return train.credit_weights(rewards[0], mask[0], mass[0], method=method, strength=value,
                                        adv_clip=cfg["adv_clip"])[0]
        return train.batch_credit(rewards, mask, mass, {**cfg, "lambda_local": value}, method, "none", [1, 2])[0]

    assert torch.equal(weights("double_centered", train.lambda_at_update(1., schedule, 1)), weights("double_centered", 1.))
    assert torch.equal(weights("double_centered", train.lambda_at_update(1., schedule, 2)), weights("standard", 1.))


def test_resume_keeps_the_same_rng_driven_prompt_and_strength_sequence():
    unbroken = torch.Generator().manual_seed(910)
    schedule = train.parse_lambda_schedule({"lambda_local": 1., "lambda_schedule": spec("linear", [[2, 1.], [8, 0.]])})

    def rolls(first, stop, gen):
        return [(train.lambda_at_update(1., schedule, update), torch.randperm(10, generator=gen).tolist())
                for update in range(first, stop)]

    expected = rolls(0, 12, unbroken)
    interrupted = torch.Generator().manual_seed(910)
    prefix = rolls(0, 5, interrupted)
    saved = interrupted.get_state()
    recovered = torch.Generator().set_state(saved)
    assert prefix + rolls(5, 12, recovered) == expected
