import json

import numpy as np
import pytest

import eval_common as C
import plot as P

MODELS = ["baseline", "ddpo", "diffusion_nft"]


def cfg_for(root):
    return {"root": str(root), "eval": {}}


def write_metrics(root, clap=(0.30, 0.31, 0.33), fad=(9.5, 8.7, 8.9), kl=(1.2, 1.1, 1.15)):
    sm = {"models": {k: {"clap": {"mean": clap[i], "ci95": [clap[i] - .01, clap[i] + .01]},
                         "fad": {"value": fad[i], "bootstrap_ci95": [fad[i] - .5, fad[i] + .6]},
                         "kl_passt": {"mean": kl[i], "ci95": [kl[i] - .05, kl[i] + .05]}} for i, k in enumerate(MODELS)}}
    C.write_json(root / "eval" / "set_metrics.json", sm)


def write_logs(root, n=60, partial_gap=False):
    rng = np.random.default_rng(0)
    for m, off in (("ddpo", 0.0), ("diffusion_nft", 0.3)):
        rows = []
        for r in range(1, n + 1):
            if partial_gap and m == "ddpo" and r in (20, 21):
                continue
            raw = (rng.normal(size=4) * 0.2 + off + r * 0.005).round(4)
            rows.append({"round": r, "raw_rewards": json.dumps(raw.tolist()), "reward_mean": float(raw.mean())})
        C.write_csv(root / "runs" / m / "training_log.csv", rows, ["round", "raw_rewards", "reward_mean"])


def test_table1_bold_by_unrounded_and_missing_not_zero(tmp_path):
    # FAD 8.7001 vs 8.7004 round to the same 3 decimals but only the smaller is bold
    write_metrics(tmp_path, fad=(9.5, 8.7004, 8.7001))
    P.make_table1(cfg_for(tmp_path))
    md = (tmp_path / "results" / "table1_objective.md").read_text(encoding="utf-8")
    lines = [l for l in md.splitlines() if l.startswith("| ") and "Model" not in l]
    assert "**8.700**" in lines[2] and "**" not in lines[1].split("|")[3]
    assert "**0.3300**" in lines[2] and "↑" in md and "↓" in md
    csv_ = (tmp_path / "results" / "table1_objective.csv").read_text(encoding="utf-8")
    assert "ACE-Step 1.5 Base" in csv_
    # missing -> empty cell / dash, never 0
    P.make_table1({"root": str(tmp_path / "empty"), "eval": {}})
    md = (tmp_path / "empty" / "results" / "table1_objective.md").read_text(encoding="utf-8")
    assert "| - | - | - |" in md and "0.0" not in md
    assert ",,," in (tmp_path / "empty" / "results" / "table1_objective.csv").read_text(encoding="utf-8")


def test_table2_pending_without_responses(tmp_path):
    P.make_table2(cfg_for(tmp_path))
    md = (tmp_path / "results" / "table2_human.md").read_text(encoding="utf-8")
    assert md.count("Pending") >= 9 and "%" not in md.split("\n\n")[0]
    assert P.make_table2(cfg_for(tmp_path))["real"] is False


def human_summary(root, n=5, pcts=((50., 30., 20.), (40., 40., 20.), (30., 30., 40.))):
    dims = {}
    for d, p in zip(("overall", "quality", "alignment"), pcts):
        dims[d] = {"valid_votes": n * 20, "models": {k: {"percent": p[i], "cluster_bootstrap_ci95_percent": [p[i] - 8, p[i] + 8]}
                                                      for i, k in enumerate(MODELS)}}
    C.write_json(root / "blind_test" / "human_summary.json", {"state": "RESULTS", "n_respondents": n, "n_questions": 20,
                                                              "dimensions": dims, "warning": "fewer than 10 respondents: descriptive only"})


def test_table2_with_results_and_figure3(tmp_path):
    human_summary(tmp_path)
    cfg = cfg_for(tmp_path)
    assert P.make_table2(cfg)["real"]
    md = (tmp_path / "results" / "table2_human.md").read_text(encoding="utf-8")
    assert "**50.0%**" in md and "**40.0%**" in md and "Pending" not in md and "33.33%" in md
    r = P.make_figure3(cfg)
    assert r["drawn"] and r["problems"] == []
    assert (tmp_path / "results" / "figure3_human.png").is_file() and (tmp_path / "results" / "figure3_human.pdf").is_file()


def test_figure3_absent_when_pending(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "figure3_human.png").write_bytes(b"stale")
    assert P.make_figure3(cfg_for(tmp_path))["drawn"] is False
    assert not (tmp_path / "results" / "figure3_human.png").exists()


def test_figures_render_without_clipping_and_dpi(tmp_path):
    write_metrics(tmp_path)
    write_logs(tmp_path, partial_gap=True)
    res = P.make_all(cfg_for(tmp_path))
    assert res["figure1"]["drawn"] and res["figure2"]["drawn"] and not res["figure3"]["drawn"]
    assert res["figure1"]["problems"] == [] and res["figure2"]["problems"] == []
    assert res["figure1"]["ranges"] == {"ddpo": [1, 60], "diffusion_nft": [1, 60]}
    from PIL import Image
    for stem in ("figure1_training_reward", "figure2_objective"):
        im = Image.open(tmp_path / "results" / f"{stem}.png")
        assert im.info.get("dpi", (0, 0))[0] == pytest.approx(300, abs=1)
        assert (tmp_path / "results" / f"{stem}.pdf").stat().st_size > 1000
        assert im.convert("RGB").getpixel((2, 2)) == (255, 255, 255)
    assert json.loads((tmp_path / "results" / "STATUS.json").read_text())["state"] == "PASS"
    assert (tmp_path / "results" / "training_logs.csv").is_file()


def test_figure1_only_completed_range_and_shared_scale(tmp_path):
    write_logs(tmp_path, n=30)
    import matplotlib
    matplotlib.use("Agg")
    res = P.make_figure1(cfg_for(tmp_path))
    assert res["ranges"]["ddpo"] == [1, 30]
    c = P.load_training_curve(tmp_path / "runs" / "ddpo" / "training_log.csv")
    assert sorted(c) == list(range(1, 31))


def test_trailing_mean_has_no_padding():
    x, y = P.trailing_mean(np.arange(1, 6), np.array([1., 2, 3, 4, 5]), 3)
    assert list(x) == [3, 4, 5] and list(y) == [2.0, 3.0, 4.0]
    x, y = P.trailing_mean(np.array([1, 2, 4, 5]), np.array([1., 2, 4, 5]), 2)
    assert list(x) == [2, 5]


def test_parse_rewards_variants():
    assert P.parse_rewards("[1, 2, 3, 4]") == [1, 2, 3, 4]
    assert P.parse_rewards("1;2;3;4") == [1, 2, 3, 4]
    assert P.parse_rewards("nan,1") is None and P.parse_rewards("") is None


def test_layout_check_detects_overlap_and_clipping():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3, 2))
    ax.text(0.5, 0.5, "hello world")
    ax.text(0.5, 0.5, "hello world")
    ax.text(1.4, 0.5, "far outside", transform=ax.transAxes)
    fig.text(0.98, 0.5, "clipped at edge")
    pr = P.check_layout(fig)
    plt.close(fig)
    assert any("overlap" in x for x in pr) and any("clipped" in x for x in pr)
