"""CPU tests for expr4/dataset.py (synthetic captions and rows only; no private data)."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset as ds  # noqa: E402

KEEP = [
    ("A calm piano piece with soft strings. There are no vocals in this song.", "['piano', 'no vocals']"),
    ("An electric guitar plays a blues riff over a steady drum beat.", "['guitar', 'instrumental']"),
    ("Slow ambient pads and synth bass. No voice is present, purely instrumental.", "['ambient', 'no voice']"),
    ("A jazz trio with upright bass and brushed drums, without singing.", "['jazz', 'trio']"),
    ("A lo-fi beat with mellow keys, non-vocal.", "['lo-fi', 'instrumental']"),
]
DROP = [
    ("A female vocalist sings a gentle melody over acoustic guitar.", "['female vocals', 'guitar']", "voice_mention"),
    ("An instrumental track, but a man is rapping on top.", "['instrumental']", "contradiction"),
    ("A guitar riff and drums.", "['guitar', 'drums']", "no_explicit_instrumental_evidence"),
    ("Someone is humming along to an instrumental tune.", "['instrumental']", "uncertain_voice_mention"),
    ("A choir sings in the background of this instrumental piece.", "['choir']", "contradiction"),
    ("An instrumental piece with a crowd cheering.", "['instrumental']", "contradiction"),
    ("A guitar tutorial: how to play the intro. No vocals.", "['no vocals']", "non_music_content"),
    ("This is not an instrumental song; vocals are heard.", "['vocals']", "negated_instrumental"),
    ("Recording of an interview, no vocals in the music bed.", "['no vocals']", "voice_mention"),
    ("Sound effects of rain with a soft piano, instrumental.", "['instrumental']", "non_music_content"),
    ("A synth lead with a vocal chop sample. Instrumental.", "['instrumental', 'vocal chops']", "voice_mention"),
]


@pytest.mark.parametrize("cap,asp", KEEP)
def test_keep(cap, asp):
    r = ds.classify_text(cap, asp)
    assert r["keep"], r


@pytest.mark.parametrize("cap,asp,reason", DROP)
def test_drop(cap, asp, reason):
    r = ds.classify_text(cap, asp)
    assert not r["keep"] and reason in r["reasons"], r


def test_negation_is_per_item():
    # "no voice" in one aspect item must not negate a vocal mention in another item
    r = ds.classify_text("A pop song with an energetic beat.", "['no voice', 'male vocals']")
    assert not r["keep"]


def test_negation_stops_at_clause_boundary():
    r = ds.classify_text("No drums, vocals enter later. Instrumental intro.", "['instrumental']")
    assert not r["keep"] and "voice_mention" in r["reasons"]


def test_speaker_word_not_voice():
    assert ds.classify_text("Played through a large speaker system, purely instrumental.", "['instrumental']")["keep"]


def test_parse_aspects():
    assert ds.parse_aspects("['a b', 'c']") == ["a b", "c"]
    assert ds.parse_aspects("") == []
    assert ds.parse_aspects("a, b") == ["a", "b"]


def _rows(n_pool, pool, side="train", start=0, voice_every=3):
    out = []
    for i in range(n_pool):
        vocal = i % voice_every == 0
        cap = (f"Song {i + start} with a singer and guitar." if vocal
               else f"Piece number {i + start} for piano and strings. No vocals.")
        out.append({"example_id": f"{pool}_{i + start}_0", "ytid": f"{pool}{i + start}", "start_s": "0", "end_s": "10",
                    "caption": cap, "aspect_list": "['x']", "side": side, "pool": pool, "pool_rank": str(i)})
    return out


CFG = {"seed": 42, "n_train": 20, "n_val": 5, "n_test": 10, "n_human": 4, "excluded_pools": {"frozen": "x"},
       "trainval_pools": ["", "pilot_train"], "test_pools": ["reference_gradient"]}


def test_candidate_order_fixed_and_pool_only():
    rows = _rows(30, "reference_gradient", "heldout") + _rows(10, "frozen", "heldout")
    a = ds.candidate_order(rows, "reference_gradient", 42)
    b = ds.candidate_order(list(reversed(rows)), "reference_gradient", 42)
    assert [r["example_id"] for r in a] == [r["example_id"] for r in b]
    assert all(r["pool"] == "reference_gradient" for r in a) and len(a) == 30
    assert [r["example_id"] for r in a] != sorted(r["example_id"] for r in a)


def test_excluded_pools_only_counted():
    rows = _rows(30, "reference_gradient", "heldout") + _rows(7, "frozen", "heldout")
    assert ds.pool_split(rows, CFG) == {"frozen": 7}


def test_select_trainval_disjoint_and_unique():
    rows = _rows(80, "", "train") + _rows(20, "pilot_train", "train", start=1000)
    rows.append(dict(rows[1], example_id="dup_ytid"))  # same ytid
    rows.append(dict(rows[2], example_id="dup_cap", ytid="other"))  # same caption, other id
    forbid = {rows[4]["ytid"]}
    val, train, log, cnt = ds.select_trainval(rows, CFG, forbid_ytids=forbid)
    assert (len(val), len(train)) == (5, 20)
    ids = [r["ytid"] for r in val + train]
    assert len(set(ids)) == 25 and not (set(ids) & forbid)
    assert len({ds.norm_caption(r["caption"]) for r in val + train}) == 25
    assert all(ds.classify_text(r["caption"], r["aspect_list"])["keep"] for r in val + train)
    val2, train2, *_ = ds.select_trainval(rows, CFG, forbid_ytids=forbid)
    assert [r["ytid"] for r in train] == [r["ytid"] for r in train2]


def test_trainval_shortfall_raises():
    with pytest.raises(RuntimeError):
        ds.select_trainval(_rows(30, "", "train"), CFG)


def test_train_order_is_permutation_and_seeded():
    o = ds.train_order(200, 42)
    assert sorted(o) == list(range(200)) and o == ds.train_order(200, 42) and o != list(range(200))


def test_pick_human_subset_fixed_seed():
    test = [{"sample_id": f"e4_test_{i:03d}"} for i in range(100)]
    h = ds.pick_human(test, 20, 42)
    assert len(h) == 20 and len({r["sample_id"] for r in h}) == 20
    assert [r["sample_id"] for r in h] == [r["sample_id"] for r in ds.pick_human(test, 20, 42)]
    assert set(r["sample_id"] for r in h) <= set(r["sample_id"] for r in test)


def test_build_rows_anonymous_ids():
    rows = ds.build_rows(_rows(3, "", "train"), "val", CFG)
    assert [r["sample_id"] for r in rows] == ["e4_val_000", "e4_val_001", "e4_val_002"]
    assert all(r["gen_prompt"] == r["caption"] for r in rows)


def _mk_data(root):
    d = root / "data"
    (d / "references").mkdir(parents=True)
    for n in ds.DATA_FILES:
        (d / n).write_text(n, encoding="utf-8")
    (d / "references" / "e4_test_000.wav").write_bytes(b"abc")
    return d


def test_lock_roundtrip_and_tamper(tmp_path):
    d = _mk_data(tmp_path)
    ds.write_lock(d, CFG, {"train": 1})
    lock = ds.verify_lock(tmp_path)
    assert lock["counts"]["references"] == 1
    (d / "train.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(RuntimeError):
        ds.verify_lock(tmp_path)


def test_lock_detects_reference_change(tmp_path):
    d = _mk_data(tmp_path)
    ds.write_lock(d, CFG, {})
    (d / "references" / "e4_test_000.wav").write_bytes(b"abd")
    with pytest.raises(RuntimeError):
        ds.verify_lock(tmp_path)


def test_prepare_refuses_different_lock(tmp_path, monkeypatch):
    d = _mk_data(tmp_path)
    cfg = {"data": dict(CFG, env={"root": "R", "splits_csv": "S", "audio_dir": "A", "htdemucs_dir": "H"})}
    ds.write_lock(d, dict(CFG, seed=1), {})
    for k, v in (("R", str(tmp_path)), ("S", str(tmp_path / "s.csv")), ("A", str(tmp_path)), ("H", str(tmp_path))):
        monkeypatch.setenv(k, v)
    with pytest.raises(RuntimeError, match="different data configuration"):
        ds.prepare(cfg)
    ds.write_lock(d, cfg["data"], {})
    assert ds.prepare(cfg)["config_sha256"] == ds.cfg_fingerprint(cfg["data"])  # idempotent no-op


def test_audio_checks_and_fingerprint():
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    d = {"duration_s": 10.0, "out_sr": 44100, "min_duration_s": 9.98,
         "silence": {"frame_s": 0.5, "frame_db": -60.0, "max_silent_frac": 0.25, "min_rms_db": -45.0}}
    t = np.arange(441000) / 44100
    x = (0.1 * np.sin(2 * np.pi * 440 * t)).astype("float32")[None].repeat(2, 0)
    assert ds.audio_checks(x, d)[0]
    assert "silent_frames" in ds.audio_checks(np.zeros_like(x), d)[1] or "too_quiet" in ds.audio_checks(np.zeros_like(x), d)[1]
    assert "too_short" in ds.audio_checks(x[:, :300000], d)[1]
    half = x.copy(); half[:, 100000:] = 0
    assert "silent_frames" in ds.audio_checks(half, d)[1]
    assert ds.pcm_hash(x, d) == ds.pcm_hash(x.copy(), d) != ds.pcm_hash(x * 0.5, d)
    f1, f2 = ds.fingerprint(x, d), ds.fingerprint(x * 0.7, d)
    assert float(f1 @ f2) > 0.99


def test_extension_order_and_disjoint_trainval():
    rows = _rows(20, "reference_gradient", "heldout") + _rows(60, "", "train", start=100) + _rows(20, "pilot_train", "train", start=500)
    d = dict(CFG, test_extension_pools=["", "pilot_train"])
    g = ds.test_groups(rows, d)
    assert [n for n, _ in g] == ["reference_gradient", "train_side_extension"]
    assert {r["pool"] for r in g[1][1]} == {"", "pilot_train"} and len(g[1][1]) == 80
    test_y = {r["ytid"] for r in g[1][1][:10]}
    val, train, *_ = ds.select_trainval(rows, d, forbid_ytids=test_y)
    assert not ({r["ytid"] for r in val + train} & test_y)
