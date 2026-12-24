import copy
import csv
import json
import shutil

import numpy as np
import pytest

import blind_test as B
import eval_common as C
from synth import make_root

MODELS = ["baseline", "ddpo", "diffusion_nft"]


def cfg_for(root):
    return {"root": str(root), "eval": {"n_prompts": 20, "require_lock": False}}


@pytest.fixture()
def built(tmp_path):
    make_root(tmp_path, n=20, sr=16000, seconds=1.5)
    cfg = cfg_for(tmp_path)
    res = B.build(cfg)
    return tmp_path, cfg, res


def test_assignment_balance_for_many_seeds_and_sizes():
    for n in (20, 21, 19, 6, 7, 3):
        for seed in range(30):
            a = B.balanced_assignment(n, MODELS, seed)
            t = B.check_balance(a, MODELS)
            lo, hi = n // 3, -(-n // 3)
            assert all(lo <= c <= hi for m in t.values() for c in m.values())
    a20 = B.balanced_assignment(20, MODELS, 5)
    t = B.balance_table(a20, MODELS)
    assert all(c in (6, 7) for m in t.values() for c in m.values())
    assert B.balanced_assignment(20, MODELS, 5) == a20 != B.balanced_assignment(20, MODELS, 6)


def test_build_structure_and_audit(built):
    root, cfg, res = built
    pub = root / "blind_test" / "public"
    assert res["audit"]["pass"], res["audit"]["problems"]
    q = json.loads((pub / "questions.json").read_text(encoding="utf-8"))
    assert q["n_questions"] == 20 and len(q["questions"]) == 20 and [d["id"] for d in q["dimensions"]] == B.DIMS
    for x in q["questions"]:
        assert sorted(p.name for p in (pub / "audio" / x["id"]).iterdir()) == ["A.wav", "B.wav", "C.wav"]
    assert (pub / "index.html").is_file() and (root / "blind_test" / "private" / "answer_mapping.csv").is_file()
    assert (root / "blind_test" / "README.md").read_text(encoding="utf-8").count("python -m http.server") == 1
    assert not any("answer_mapping" in str(p) or "private" in str(p) for p in pub.rglob("*"))
    html = (pub / "index.html").read_text(encoding="utf-8")
    for bad in ("baseline", "ddpo", "diffusion_nft", "e4_test", "checkpoint"):
        assert bad not in html.lower()
    assert "http://" not in html and "https://" not in html  # no external services
    # each model exactly once per question, balance 6/7
    mp = C.read_csv(root / "blind_test" / "private" / "answer_mapping.csv")
    assert len(mp) == 60
    for qid in {m["question_id"] for m in mp}:
        assert sorted(m["model"] for m in mp if m["question_id"] == qid) == sorted(MODELS)
    bal = res["balance"]
    assert all(c in (6, 7) for m in bal.values() for c in m.values())


def test_blind_wavs_are_clean_and_restore_the_models(built):
    root, cfg, _ = built
    pub = root / "blind_test" / "public"
    for f in pub.rglob("*.wav"):
        assert B.riff_chunks(f) == ["fmt ", "data"]
    # originals untouched: sha of a source file equals the mapping's record
    mp = C.read_csv(root / "blind_test" / "private" / "answer_mapping.csv")
    for m in mp[:6]:
        assert C.sha256_file(root / "outputs" / m["model"] / f"{m['sample_id']}.wav") == m["source_wav_sha256"]


def test_deterministic_rebuild(built):
    root, cfg, res = built
    first = (root / "blind_test" / "private" / "answer_mapping.csv").read_text(encoding="utf-8")
    res2 = B.build(cfg)
    assert res2["version"] == res["version"]
    assert (root / "blind_test" / "private" / "answer_mapping.csv").read_text(encoding="utf-8") == first


def test_audit_catches_leaks_and_swaps(built):
    root, cfg, _ = built
    pub = root / "blind_test" / "public"
    (pub / "index.html").write_text((pub / "index.html").read_text(encoding="utf-8") + "<!-- ddpo -->", encoding="utf-8")
    assert not B.verify_build(cfg)["pass"]
    B.build(cfg)
    assert B.verify_build(cfg)["pass"]
    a, b = pub / "audio" / "q01" / "A.wav", pub / "audio" / "q01" / "B.wav"
    ta, tb = a.read_bytes(), b.read_bytes()
    a.write_bytes(tb)
    b.write_bytes(ta)
    assert not B.verify_build(cfg)["pass"]
    B.build(cfg)
    (pub / "audio" / "q02" / "extra.wav").write_bytes(b"x")
    assert not B.verify_build(cfg)["pass"]


# ---------------------------------------------------------------- responses (synthetic, test only)
def key_of(root):
    mp = C.read_csv(root / "blind_test" / "private" / "answer_mapping.csv")
    return {(m["question_id"], m["model"]): m["position"] for m in mp}


def make_resp(root, rid, choose=None, version=None, drop=None, ts="2026-12-16T10:00:00Z", bad_choice=None, extra_q=False):
    q = json.loads((root / "blind_test" / "public" / "questions.json").read_text(encoding="utf-8"))
    key = key_of(root)
    rng = np.random.default_rng(abs(hash(rid)) % 2**32)
    ans = {}
    for x in q["questions"]:
        ans[x["id"]] = {d: (key[(x["id"], choose)] if choose else "ABC"[rng.integers(3)]) for d in B.DIMS}
    if drop:
        ans.pop(drop)
    if bad_choice:
        ans["q03"]["quality"] = bad_choice
    if extra_q:
        ans["q99"] = {d: "A" for d in B.DIMS}
    return {"schema": B.SCHEMA, "version": version or q["version"], "respondent_id": rid, "submitted_at": ts, "n_questions": 20, "answers": ans}


def put(root, name, obj):
    d = root / "blind_test" / "responses"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj), encoding="utf-8")


def test_human_eval_pending_when_no_responses(built):
    root, cfg, _ = built
    s = B.human_eval(cfg)
    assert s["state"] == "PENDING" and s["n_respondents"] == 0 and s["dimensions"] == {}
    assert json.loads((root / "blind_test" / "human_summary.json").read_text(encoding="utf-8"))["state"] == "PENDING"


def test_human_eval_validation_dedupe_and_unblinding(built):
    root, cfg, _ = built
    put(root, "a.json", make_resp(root, "resp-aaa", choose="ddpo"))
    b = make_resp(root, "resp-bbb", choose="ddpo")
    b["answers"]["q01"]["quality"] = key_of(root)[("q01", "baseline")]      # one deviating vote
    put(root, "b.json", b)
    put(root, "a_again.json", make_resp(root, "resp-aaa", choose="baseline", ts="2026-12-17T10:00:00Z"))   # same id, later: dropped
    c = make_resp(root, "resp-ccc", choose="ddpo")
    put(root, "c_copy.json", c)                                           # distinct id but identical answers to a/b: dropped
    put(root, "wrongver.json", make_resp(root, "resp-ver", version="deadbeef0000"))
    put(root, "incomplete.json", make_resp(root, "resp-inc", drop="q05"))
    put(root, "badchoice.json", make_resp(root, "resp-bad", bad_choice="D"))
    put(root, "unknownq.json", make_resp(root, "resp-unk", extra_q=True))
    (root / "blind_test" / "responses" / "broken.json").write_text("{not json", encoding="utf-8")
    s = B.human_eval(cfg)
    v = json.loads((root / "blind_test" / "human_validation.json").read_text(encoding="utf-8"))
    assert s["n_respondents"] == 2 and v["n_accepted"] == 2
    assert len(v["duplicates_dropped"]) == 2 and len(v["rejected"]) == 5
    reasons = " | ".join(r["reason"] for r in v["rejected"])
    for frag in ("version mismatch", "incomplete", "invalid vote", "unknown question", "unreadable"):
        assert frag in reasons
    for dim in B.DIMS:
        m = s["dimensions"][dim]["models"]
        assert s["dimensions"][dim]["valid_votes"] == 40
        if dim == "quality":
            assert m["ddpo"]["votes"] == 39 and m["baseline"]["votes"] == 1
            assert m["ddpo"]["percent"] == pytest.approx(97.5)
        else:
            assert m["ddpo"]["percent"] == pytest.approx(100.0) and m["baseline"]["percent"] == 0.0
            assert m["ddpo"]["votes"] == 40 and m["ddpo"]["valid_votes"] == 40
    assert s["chance"] == pytest.approx(1 / 3) and s["warning"]


def test_human_eval_percentages_sum_and_csv_import(built):
    root, cfg, _ = built
    rids = ["r-one", "r-two", "r-three"]
    for r in rids[:2]:
        put(root, f"{r}.json", make_resp(root, r))
    third = make_resp(root, "r-three")
    with open(root / "blind_test" / "responses" / "r-three.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["respondent_id", "version", "submitted_at", "question_id"] + B.DIMS)
        for q, a in third["answers"].items():
            w.writerow(["r-three", third["version"], third["submitted_at"], q] + [a[d] for d in B.DIMS])
    s = B.human_eval(cfg)
    assert s["n_respondents"] == 3
    for dim in B.DIMS:
        tot = sum(m["percent"] for m in s["dimensions"][dim]["models"].values())
        assert tot == pytest.approx(100.0)
        assert s["dimensions"][dim]["valid_votes"] == 60
        assert sum(s["dimensions"][dim]["position_share_percent"].values()) == pytest.approx(100.0)
    # the unblinded counts equal an independent recount
    key = {(m["question_id"], m["position"]): m["model"] for m in C.read_csv(root / "blind_test" / "private" / "answer_mapping.csv")}
    cnt = {m: 0 for m in MODELS}
    for r in rids[:2]:
        for q, a in json.loads((root / "blind_test" / "responses" / f"{r}.json").read_text(encoding="utf-8"))["answers"].items():
            cnt[key[(q, a["overall"])]] += 1
    for q, a in third["answers"].items():
        cnt[key[(q, a["overall"])]] += 1
    for m in MODELS:
        assert s["dimensions"]["overall"]["models"][m]["votes"] == cnt[m]


def test_human_eval_never_counts_responses_of_other_version(built):
    root, cfg, _ = built
    put(root, "x.json", make_resp(root, "r-x", version="oldversion000"))
    assert B.human_eval(cfg)["state"] == "PENDING"
