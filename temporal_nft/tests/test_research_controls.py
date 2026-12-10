import torch

from tnft.credit import credit_weights


def test_same_sample_budget_and_complete_matrix():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
    from research_matrix import CORE, matrix, screens, training_config

    ids=set()
    for lane in range(3):
        rows,seed,samples=matrix("screen",lane)
        assert seed==42 and samples==160
        assert {"A3","A7"} <= {row["id"] for row in rows}
        for row in rows:
            cfg=training_config(row,seed,samples)
            assert cfg["updates"]*cfg["group_size"]==samples
            ids.add(row["id"])
        formal,formal_seed,budget=matrix("formal",lane)
        assert set(CORE)=={row["id"] for row in formal}
        assert formal_seed==42+lane and budget==640
    assert {row["id"] for row in screens()} <= ids


def test_alignment_controls_preserve_global_weight():
    r=torch.randn(4,30,generator=torch.Generator().manual_seed(555))
    base,stats=credit_weights(r,method="global_preserving",mapping="projection")
    for placebo in ("sample_shuffle","random_zero_mean","temporal_permutation","reverse","shift","average"):
        w,control=credit_weights(r,method="global_preserving",mapping="projection",placebo=placebo,seed=554)
        assert control["preservation_error"].max()<2e-7
        assert not torch.allclose(w,base)
        if placebo=="average":
            assert torch.allclose(w,stats["global_weight"][:,None].expand_as(w),atol=2e-7)
        elif placebo in ("random_zero_mean","sample_shuffle"):
            assert torch.allclose(control["local_advantage"].square().mean(-1),
                                  stats["local_advantage"].square().mean(-1),atol=3e-5,rtol=1e-6)


def test_smoothing_and_bounded_affine_preserve_mean():
    r=torch.randn(4,30,generator=torch.Generator().manual_seed(151))
    for smoothing in ("moving_average","gaussian","multiscale","none"):
        _,stats=credit_weights(r,method="clip_centered",mapping="bounded_affine",smoothing=smoothing)
        assert stats["preservation_error"].max()<2e-7
