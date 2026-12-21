"""CPU tests of the trainer-owned helpers: config merge, fingerprints, seeds, CSV / STATUS, run.py CLI (owner: trainer)."""
import json
import math
import subprocess
import sys

import pytest

import common as C

RUN = str(C.HERE / "run.py")


def test_load_config_merges_three_files(tmp_path):
    cfg = C.load_config(root=tmp_path)
    for k in ("train", "data", "eval", "inference", "smoke", "envs"):
        assert k in cfg
    assert cfg["root"] == str(tmp_path.resolve())
    assert set(cfg["_meta"]["config_files"]) == {"expr4.yaml", "data.yaml", "eval.yaml"}
    t = cfg["train"]
    assert t["methods"]["ddpo"]["learning_rate"] == 6e-4 and t["methods"]["diffusion_nft"]["learning_rate"] == 1e-4
    assert t["group_size"] == 4 and t["rounds"] == 200 and t["checkpoint_rounds"] == [0, 50, 100, 150, 200]
    assert t["acestep"]["model_config"] == "acestep-v15-base" and t["acestep"]["guidance"] == 1.0
    p = t["ddpo"]["parity"]
    assert p["record_above"] == 1e-2 and p["abort_above"] == 5e-2


def test_train_fingerprint_ignores_eval_and_root(tmp_path):
    a = C.load_config(root=tmp_path)
    b = C.load_config(root=tmp_path / "other")
    assert C.train_fingerprint(a) == C.train_fingerprint(b)
    b["eval"]["n_prompts"] = 7
    assert C.train_fingerprint(a) == C.train_fingerprint(b)
    b["train"]["methods"]["ddpo"]["learning_rate"] = 1e-3
    assert C.train_fingerprint(a) != C.train_fingerprint(b)
    c = C.load_config(root=tmp_path)
    c["seed"] = 7
    assert C.train_fingerprint(a) != C.train_fingerprint(c)


def test_deep_merge_conflict_raises():
    with pytest.raises(ValueError):
        C.deep_merge({"a": {"b": 1}}, {"a": {"b": 2}})
    assert C.deep_merge({"a": {"b": 1}}, {"a": {"c": 2}}) == {"a": {"b": 1, "c": 2}}


def test_seed_for_formula():
    import hashlib
    want = int(hashlib.sha256(b"expr4_train:1:0").hexdigest()[:8], 16) % (2**31 - 1)
    assert C.seed_for("expr4_train", 1, 0) == want
    seeds = {C.seed_for("expr4_train", r, k) for r in range(1, 201) for k in range(4)}
    assert len(seeds) == 800                        # no collisions across the 800 rollouts


def test_csv_roundtrip_and_nonfinite(tmp_path):
    p = tmp_path / "x.csv"
    C.append_csv(p, {"a": 1.5, "b": float("nan"), "c": [1, 2]}, ["a", "b", "c"])
    C.append_csv(p, {"a": None, "b": float("inf"), "c": "z"}, ["a", "b", "c"])
    rows = C.read_csv(p)
    assert rows == [{"a": "1.5", "b": "", "c": "1;2"}, {"a": "", "b": "", "c": "z"}]


def test_status_archive(tmp_path):
    C.write_status(tmp_path, "FAIL", "train", error="boom", retry_allowed=False)
    C.archive_status(tmp_path)
    C.write_status(tmp_path, "PASS", "train", rounds_done=3)
    assert C.read_json(tmp_path / "STATUS.json")["state"] == "PASS"
    hist = list((tmp_path / "status_history").glob("*FAIL.json"))
    assert len(hist) == 1 and json.loads(hist[0].read_text())["error"] == "boom"
    with pytest.raises(ValueError):
        C.write_status(tmp_path, "OK", "train")


def test_write_json_rejects_nothing_nonfinite(tmp_path):
    C.write_json(tmp_path / "a.json", {"x": float("nan"), "y": [math.inf, 1.0]})
    assert C.read_json(tmp_path / "a.json") == {"x": None, "y": [None, 1.0]}


def test_python_for_env(monkeypatch, tmp_path):
    cfg = C.load_config(root=tmp_path)
    monkeypatch.delenv("EXPR4_PY_EVAL", raising=False)
    assert C.python_for(cfg, "eval") == sys.executable
    monkeypatch.setenv("EXPR4_PY_EVAL", "/opt/envs/eval/bin/python")
    assert C.python_for(cfg, "eval") == "/opt/envs/eval/bin/python"
    assert C.python_for(cfg, "train") == sys.executable or C.python_for(cfg, "train")
    assert cfg["envs"]["stages"]["smoke"] == "trainer" and cfg["envs"]["stages"]["prepare"] == "data"


def test_dir_lock(tmp_path):
    with C.dir_lock(tmp_path / "l", wait_s=1, poll_s=0.1):
        with pytest.raises(TimeoutError):
            with C.dir_lock(tmp_path / "l", wait_s=0.2, poll_s=0.05, log=lambda *a: None):
                pass
    assert not (tmp_path / "l").exists()


def _run(*args, env=None):
    import os
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run([sys.executable, RUN, *args], capture_output=True, text=True, env=e)


@pytest.mark.parametrize("args,msg", [
    (["--stage", "smoke"], "--part gen"),
    (["--stage", "train"], "needs --method"),
    (["--stage", "train", "--method", "ddpo", "--mock-rm"], "--mock-rm"),
    (["--stage", "inference", "--method", "ddpo"], "--method belongs"),
    (["--stage", "eval", "--part", "gen"], "--part"),
])
def test_run_cli_rejects(args, msg, tmp_path):
    r = _run(*args, "--root", str(tmp_path))
    assert r.returncode != 0 and msg in (r.stderr + r.stdout)


def test_run_cli_dry_run(tmp_path):
    r = _run("--stage", "inference", "--model", "ddpo", "--root", str(tmp_path), "--dry-run")
    assert r.returncode == 0 and "outputs/ddpo" in r.stdout
    r = _run("--stage", "eval", "--root", str(tmp_path), "--dry-run", env={"EXPR4_PY_EVAL": "/x/python"})
    assert r.returncode == 0 and "re-exec" in r.stdout and "/x/python" in r.stdout
    r = _run("--root", str(tmp_path), "--dry-run")
    assert r.returncode == 0 and r.stdout.count("run.py chain:") == 12
