"""CPU tests of bs1770.py, listen_build.py (selection + an end-to-end build on synthetic audio) and
listen_analysis.py. Run: python scripts/test_listen.py  (prints PASS / raises).
--keep-bundle DIR also leaves the synthetic bundle in DIR (to click through listen_page.html)."""
import argparse, copy, hashlib, json, os, shutil, subprocess, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bs1770  # noqa: E402
import listen_analysis as la  # noqa: E402
import listen_build as lb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--keep-bundle", default=None)
args = ap.parse_args()


def check(name, cond):
    if not cond:
        raise AssertionError(name)
    print("ok", name)


# ---- loudness ----
FS = 48000
t = np.arange(10 * FS) / FS
s = np.sin(2 * np.pi * 997 * t)
(b1, a1), (b2, a2) = bs1770.k_weighting(FS)
check("K-weighting = published 48 kHz coefficients",
      np.allclose(b1, [1.53512485958697, -2.69169618940638, 1.19839281085285], atol=1e-9)
      and np.allclose(a1, [1, -1.69065929318241, 0.73248077421585], atol=1e-9)
      and np.allclose(b2, [1, -2, 1]) and np.allclose(a2, [1, -1.99004745483398, 0.99007225036621], atol=1e-9))
check("997 Hz 0 dBFS in one channel = -3.01 LUFS", abs(bs1770.integrated_loudness(np.stack([s, 0 * s], 1), FS) + 3.01) < 0.02)
check("997 Hz -20 dBFS both channels = -20 LUFS", abs(bs1770.integrated_loudness(np.stack([.1 * s, .1 * s], 1), FS) + 20) < 0.02)
q = np.concatenate([.1 * s[:5 * FS], .001 * s[:5 * FS]])
check("relative gate drops the -60 dBFS half", abs(bs1770.integrated_loudness(np.stack([q, q], 1), FS) + 20) < 0.3)
check("silence -> -inf", bs1770.integrated_loudness(np.zeros((FS, 2)), FS) == float("-inf"))
s12 = np.sin(2 * np.pi * 12000 * t + np.pi / 4)  # samples peak at 0.707, the waveform at 1.0
check("true peak sees the inter-sample peak", abs(bs1770.true_peak_db(s12)) < 0.2 and 20 * np.log10(np.abs(s12).max()) < -2.9)

# ---- selection ----
p1, p2 = lb.pools()
check("pools: 10 pilot + 30 formal prompts, disjoint, cover 0..39", len(p1) == 10 and len(p2) == 30 and sorted(p1 + p2) == list(range(40)))
sel = lb.select("pilot")
check("selection is deterministic", json.dumps(sel) == json.dumps(lb.select("pilot")))
main = [x for x in sel["trials"] if not x["repeat_of"]]
reps = [x for x in sel["trials"] if x["repeat_of"]]
check("pilot: 18 main trials + 2 repeats", len(main) == 18 and len(reps) == 2)
cells = {}
for x in main:
    cells.setdefault((x["train_seed"], x["comparison"]), []).append(x)
check("pilot: 6 cells x 3 items", len(cells) == 6 and all(len(v) == 3 for v in cells.values()))
check("pilot: prompts distinct within a cell and from the pilot pool",
      all(len({x["pi"] for x in v}) == 3 for v in cells.values()) and all(x["pi"] in p1 for x in main))
check("pilot: runs = LC<s>v2 vs B/B1/G2 or BC<s>", all(
    x["lc_run"] == f"LC{x['train_seed']}v2" and x["other_run"] == ({0: "B", 1: "B1", 2: "G2"}[x["train_seed"]] if x["comparison"] == "primary" else f"BC{x['train_seed']}")
    for x in main))
ids = {x["id"]: x for x in main}
check("repeats: one per comparison, copy their original",
      sorted(r["comparison"] for r in reps) == ["primary", "secondary"]
      and all({k: v for k, v in r.items() if k not in ("id", "repeat_of")} == {k: v for k, v in ids[r["repeat_of"]].items() if k not in ("id", "repeat_of")} for r in reps))
fo = lb.select("formal", items_per_cell=12, blocks=2, repeats=0)
fo30 = lb.select("formal", items_per_cell=30, repeats=0)
for nm, ss in (("pilot", sel), ("formal 12x2", fo), ("formal 30", fo30)):
    mt = [x for x in ss["trials"] if not x["repeat_of"]]
    clips_used = [(r, x["pi"], x["k"]) for x in mt for r in (x["lc_run"], x["other_run"])]
    check(f"{nm}: every clip is in one main trial only (LCv2 clips differ between its two comparisons)",
          len(clips_used) == len(set(clips_used)))
    check(f"{nm}: gen seeds are the unreleased k = 50, 51", {x["k"] for x in ss["trials"]} <= {50, 51}
          and ss["calibration"]["k"] in (50, 51))
for nm, ss in (("pilot", sel), ("formal 12x2", fo), ("formal 30", fo30)):
    cal = ss["calibration"]
    check(f"{nm}: calibration shares no (prompt, seed) with a trial", (cal["pi"], cal["k"]) not in {(x["pi"], x["k"]) for x in ss["trials"]})
check("pilot: the two comparisons of a seed use different prompts (pool allows it)", all(
    not ({x["pi"] for x in cells[(s, "primary")]} & {x["pi"] for x in cells[(s, "secondary")]}) for s in (0, 1, 2)))
cell_seq = [(x["train_seed"], x["comparison"]) for x in sorted(main, key=lambda x: x["id"])]
check("pilot: trial ids are not grouped by cell", sum(a != b for a, b in zip(cell_seq, cell_seq[1:])) > 8)
check("formal: prompts from the formal pool only", all(x["pi"] in p2 for x in fo["trials"]))
check("formal: every block gets every cell equally", all(
    sum(1 for x in fo["trials"] if x["block"] == b and x["train_seed"] == s and x["comparison"] == c) == 6
    for b in (1, 2) for s in (0, 1, 2) for c in lb.COMPARISONS))
for bad in (dict(items_per_cell=31, repeats=0), dict(items_per_cell=5, blocks=2, repeats=0), dict(items_per_cell=4, blocks=2, repeats=2)):
    try:
        lb.select("formal", **bad)
        raise AssertionError(f"select accepted {bad}")
    except ValueError:
        pass
check("bad formal arguments are refused", True)

# ---- end-to-end build on synthetic audio ----
import soundfile as sf  # noqa: E402

root = tempfile.mkdtemp(prefix="listen_test_")
try:
    prompts = [dict(ytid=f"yt{i:02d}", caption=f"caption {i}: a calm piano piece") for i in range(40)]
    os.makedirs(os.path.join(root, "data", "musiccaps"))
    json.dump(dict(test=prompts), open(os.path.join(root, "data", "musiccaps", "split_seed0.json"), "w"))
    rng = np.random.default_rng(1)
    need = {(r, x["pi"], x["k"]) for x in sel["trials"] for r in (x["lc_run"], x["other_run"])}
    need.add(("base", sel["calibration"]["pi"], sel["calibration"]["k"]))
    OFF = 1234567
    lens = set()
    for run, pi, k in need:
        d = os.path.join(root, "runs", "eval", lb.tag_of(run), "audio")
        os.makedirs(d, exist_ok=True)
        json.dump(dict(tag=lb.tag_of(run), seed_offset=OFF), open(os.path.join(d, "..", "args.json"), "w"))
        n = 3 * FS - int(rng.integers(0, 1000))  # lengths differ by < 1 %: cut to one length
        lens.add(n)
        tt = np.arange(n) / FS
        f0 = 220 * 2 ** (rng.integers(0, 24) / 12)
        x = np.sin(2 * np.pi * f0 * tt) * (0.05 + 0.85 * rng.random())  # different levels, peaks <= 0.9
        sf.write(os.path.join(d, f"{pi:04d}_{prompts[pi]['ytid']}_k{k}.wav"), np.stack([x, x], 1), FS, subtype="PCM_16")
    out = os.path.join(root, "out")
    env = dict(os.environ, DEEPMIR_ROOT=root, CUDA_VISIBLE_DEVICES="")
    build = [sys.executable, os.path.join(HERE, "listen_build.py"), "--stage", "pilot", "--min-listen", "1"]
    r = subprocess.run(build + ["--out", os.path.join(root, "bad"), "--submit-url", "http://example.invalid/x"],
                       env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    check("build refuses a non-https submit URL", r.returncode != 0 and not os.path.exists(os.path.join(root, "bad")))
    r = subprocess.run(build + ["--out", os.path.join(root, "out_flac"), "--format", "flac"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    check("build --format flac runs, no submit URL", r.returncode == 0 and all(
        f.endswith(".flac") for f in os.listdir(os.path.join(root, "out_flac", "bundle", "audio")))
          and 'window.LISTEN_SUBMIT_URL = "";' in open(os.path.join(root, "out_flac", "bundle", "config.js")).read())
    URL = "https://script.example.invalid/macros/s/XYZ/exec"
    r = subprocess.run(build + ["--out", out, "--submit-url", URL], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    check("build (default mp3) runs: " + (r.stdout.strip() or r.stderr.strip()[-400:]), r.returncode == 0)
    key = json.load(open(os.path.join(out, "key.json")))
    loud = json.load(open(os.path.join(out, "loudness.json")))
    check("build: one clip per (run, prompt, k) + calibration", len(key["clips"]) == len(need))
    check("build: loudness matched to the target", all(abs(v["lufs_out"] - key["target_lufs"]) < 0.1 for v in loud.values()))
    check("build: true peak <= -1 dBTP", max(v["tp_out_db"] for v in loud.values()) <= -1.0 + 1e-6)
    check("build: gain never pushes a clip above its headroom (auto target)",
          all(v["gain_db"] <= -1.0 - v["tp_db"] + 1e-6 for v in loud.values()))
    h = hashlib.sha256(open(os.path.join(out, "key.json"), "rb").read()).hexdigest()
    check("build: key.sha256 matches key.json", open(os.path.join(out, "key.sha256")).read().split()[0] == h)
    js = open(os.path.join(out, "bundle", "trials.js"), encoding="utf-8").read()
    cfg = json.loads(js[len("window.LISTEN = "):].rstrip().rstrip(";"))
    files = set(os.listdir(os.path.join(out, "bundle", "audio")))
    check("bundle: every trial clip and the calibration clip are there as mp3, nothing else",
          cfg["ext"] == "mp3" and files == {f"{c}.mp3" for x in cfg["trials"] for c in (x["a"], x["b"])} | {f"{cfg['calibration']}.mp3"})
    check("bundle: index.html, trials.js, config.js, audio/ and nothing else",
          sorted(os.listdir(os.path.join(out, "bundle"))) == ["audio", "config.js", "index.html", "trials.js"])
    check("bundle: config.js carries the submit URL", f"window.LISTEN_SUBMIT_URL = {json.dumps(URL)};"
          in open(os.path.join(out, "bundle", "config.js"), encoding="utf-8").read())
    check("mp3: decoded files at the target loudness (within 0.3 LU), no clipping",
          all(abs(v["file_lufs"] - key["target_lufs"]) < 0.3 and v["file_peak_db"] <= -0.1 for v in loud.values()))
    z, fz = sf.read(os.path.join(out, "bundle", "audio", f"{cfg['calibration']}.mp3"))
    check("mp3: 48 kHz stereo, about 320 kbit/s", fz == FS and z.ndim == 2 and z.shape[1] == 2 and
          280e3 < 8 * os.path.getsize(os.path.join(out, "bundle", "audio", f"{cfg['calibration']}.mp3")) / 3.0 < 380e3)
    check("bundle: trials.js carries no run names", not any(n in js for n in ("LC0v2", "BC0", "G2", '"B"', "B1")))
    check("bundle: clip ids are random hex, not derived from runs", all(len(c) == 8 and int(c, 16) >= 0 for c in key["clips"]))
    seltxt = open(os.path.join(out, "selection.json")).read()
    check("selection.json has no clip ids", not any(c in seltxt for c in key["clips"]))
    for tid, kt in key["trials"].items():
        cl = key["clips"]
        assert cl[kt["lc_clip"]]["run"] == kt["lc_run"] and cl[kt["other_clip"]]["run"] == kt["other_run"], tid
        assert cl[kt["lc_clip"]]["pi"] == kt["pi"] == cl[kt["other_clip"]]["pi"] and cl[kt["lc_clip"]]["k"] == kt["k"], tid
    check("key: every trial maps to LC / other clips of the same prompt and seed", True)
    for tid, x in [(x["id"], x) for x in cfg["trials"]]:
        assert {x["a"], x["b"]} == {key["trials"][tid]["lc_clip"], key["trials"][tid]["other_clip"]}, tid
    check("trials.js pairs = key pairs", True)
    tj = {x["id"]: x for x in cfg["trials"]}
    check("trials.js: a repeat has its original's default A/B, so the page's swap really swaps it",
          all((tj[x["id"]]["a"], tj[x["id"]]["b"]) == (tj[x["repeat_of"]]["a"], tj[x["repeat_of"]]["b"])
              for x in cfg["trials"] if x["repeat_of"]))
    check("key / loudness.json list clips by (random) id, not by run",
          list(key["clips"]) == sorted(key["clips"]) and list(loud) == sorted(loud))
    check("key carries min_listen_s, format and the gen seeds", key["min_listen_s"] == 1.0 and key["format"] == "mp3"
          and key["gen_ks"] == [50, 51])
    check("key records the secret seed offset and each clip's gen seed", key["gen_seed_offset"] == OFF and all(
        c["gen_seed"] == 100000 + 100 * c["pi"] + c["k"] + OFF for c in key["clips"].values()))
    sizes = {os.path.getsize(os.path.join(out, "bundle", "audio", f)) for f in files}
    check(f"bundle: source lengths differ ({len(lens)} lengths) but every mp3 is cut to one length, one file size",
          len(lens) > 1 and len(sizes) == 1 and key["n_samples"] == min(lens))
    sel_pub = {k: v for k, v in json.load(open(os.path.join(out, "selection.json"))).items() if k != "version"}
    cmap = sorted([c["run"], c["pi"], c["k"], cid] for cid, c in key["clips"].items())
    old = hashlib.sha256(json.dumps(dict(sel=sel_pub, clips=cmap), sort_keys=True).encode()).hexdigest()[:12]
    check("version is random, not a hash of the selection and the clip map (that would give the key away)",
          len(cfg["version"]) == 12 and cfg["version"] == key["version"] and old != key["version"])
    r = subprocess.run(build + ["--out", out], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    check("build refuses an existing --out (a rebuild would replace the key)", r.returncode != 0
          and hashlib.sha256(open(os.path.join(out, "key.json"), "rb").read()).hexdigest() == h)
    out2 = os.path.join(root, "out2")
    shutil.copytree(out, out2)
    r = subprocess.run(build + ["--out", out2, "--force"], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    key2 = json.load(open(os.path.join(out2, "key.json")))
    check("--force rebuild: new clip ids and a new version (old answers cannot mix in)", r.returncode == 0
          and key2["version"] != key["version"] and not set(key2["clips"]) & set(key["clips"]))
    r = subprocess.run(build[:-1] + ["2.8", "--out", os.path.join(root, "out_long")], env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    check("build refuses --min-listen longer than the clip - 0.5 s (page and analysis would disagree)",
          r.returncode != 0 and "min-listen" in (r.stdout + r.stderr))
    ap_lc = os.path.join(root, "runs", "eval", lb.tag_of("LC0v2"), "args.json")
    for bad_off, what in ((0, "zero"), (OFF + 1, "mixed")):
        json.dump(dict(seed_offset=bad_off), open(ap_lc, "w"))
        r = subprocess.run(build + ["--out", os.path.join(root, f"out_off_{what}")], env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        check(f"build refuses a {what} seed offset (public or mixed seeds)", r.returncode != 0 and "seed offset" in (r.stdout + r.stderr)
              and not os.path.exists(os.path.join(root, f"out_off_{what}", "bundle")))
    os.remove(ap_lc)
    r = subprocess.run(build + ["--out", os.path.join(root, "out_off_none")], env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    check("build refuses a set without args.json", r.returncode != 0 and "seed offset" in (r.stdout + r.stderr))
    json.dump(dict(seed_offset=OFF), open(ap_lc, "w"))
    silent_src = os.path.join(root, "runs", "eval", lb.tag_of("base"), "audio",
                              f"{sel['calibration']['pi']:04d}_{prompts[sel['calibration']['pi']]['ytid']}_k{sel['calibration']['k']}.wav")
    sf.write(silent_src, np.zeros((3 * FS, 2)), FS, subtype="PCM_16")
    r = subprocess.run(build + ["--out", os.path.join(root, "out_silent")], env=env, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    check("build refuses a silent source clip", r.returncode != 0 and "silent" in (r.stdout + r.stderr))
    if args.keep_bundle:
        if os.path.exists(args.keep_bundle):
            shutil.rmtree(args.keep_bundle)
        shutil.copytree(out, args.keep_bundle)
        print("kept bundle in", args.keep_bundle)
finally:
    shutil.rmtree(root, ignore_errors=True)

# ---- analysis ----
def session(code, key, choose, started="2026-12-04T10:00:00Z", flip_seed=0, drop=0, version=None, block=1, sid=None):
    """choose(trial) -> 'lc' | 'other' | 'tie'. Sides alternate pseudo-randomly; repeats swap sides."""
    rr = np.random.default_rng(flip_seed)
    resp, side = [], {}
    tids = [tid for tid in key["trials"] if key["trials"][tid]["block"] == block]
    order = [tid for tid in tids if not key["trials"][tid]["repeat_of"]] + [tid for tid in tids if key["trials"][tid]["repeat_of"]]
    for i, tid in enumerate(order[drop:]):
        kt = key["trials"][tid]
        lc_a = (not side[kt["repeat_of"]]) if kt["repeat_of"] in side else bool(rr.random() < .5)
        side[tid] = lc_a
        a, b = (kt["lc_clip"], kt["other_clip"]) if lc_a else (kt["other_clip"], kt["lc_clip"])
        c = choose(kt)
        ch = "tie" if c == "tie" else ("a" if (c == "lc") == lc_a else "b")
        resp.append(dict(trial=tid, position=i + 1, shown_a=a, shown_b=b, choice=ch, rt_s=60.0 + i, heard_a_s=12, heard_b_s=12,
                         plays_a=1, plays_b=1, comment="", at=started))
    s = dict(code=code, device="headphones", background="none", stage="pilot", block=block, version=version or key["version"],
             order=[x["trial"] for x in resp], responses=resp, started=started, finished=started)
    if sid:
        s["submission_id"] = sid
    return s


fkey = dict(stage="pilot", version="v0", trials={})
for x in sel["trials"]:
    o = x["repeat_of"] or x["id"]
    fkey["trials"][x["id"]] = dict(x, lc_clip=f"L{o}", other_clip=f"O{o}")
tmp = tempfile.mkdtemp(prefix="listen_an_")
try:
    # side mapping and scores
    S1 = session("P01", fkey, lambda kt: "lc")
    S2 = session("P02", fkey, lambda kt: "other", flip_seed=1)
    S3 = session("P03", fkey, lambda kt: "tie", flip_seed=2)
    rows = la.rows_of([S1, S2, S3], fkey)
    check("score: LCv2 chosen = 1 on either side", all(r["score"] == 1.0 for r in rows if r["listener"] == "P01")
          and {r["lc_side"] for r in rows if r["listener"] == "P01"} == {"a", "b"})
    check("score: other chosen = 0, tie = 0.5", all(r["score"] == 0.0 for r in rows if r["listener"] == "P02")
          and all(r["score"] == 0.5 for r in rows if r["listener"] == "P03"))
    bad = copy.deepcopy(S1)
    bad["responses"][0]["shown_a"] = "Lt999"
    try:
        la.rows_of([bad], fkey)
        raise AssertionError("mismatched clips accepted")
    except ValueError:
        pass
    check("answers whose clips do not match the key are refused", True)
    # session filtering
    paths = []
    for name, s in [("ok", S1), ("ok_copy", S1), ("same_code_other_session", dict(copy.deepcopy(S1), started="2026-12-05T00:00:00Z")),
                    ("short", session("P09", fkey, lambda kt: "lc", drop=5)), ("oldver", session("P08", fkey, lambda kt: "lc", version="vX"))]:
        p = os.path.join(tmp, name + ".json")
        json.dump(s, open(p, "w"))
        paths.append(p)
    with open(os.path.join(tmp, "zz_broken.json"), "w") as f:
        f.write("{ not json")
    with open(os.path.join(tmp, "zz_bom.json"), "w", encoding="utf-8-sig") as f:
        json.dump(session("P10", fkey, lambda kt: "lc", sid="b0b0"), f)
    allp = paths + [os.path.join(tmp, "zz_broken.json"), os.path.join(tmp, "zz_bom.json")]
    kept, notes = la.load_sessions(allp, fkey)
    check("sessions: a resent copy counts once; a later session with the same code is excluded (noted); "
          "short, wrong-version and broken files dropped; a BOM file is read",
          [la.label(s) for s in kept] == ["P01", "P10"] and kept[0]["started"] == S1["started"] and len(notes) == 5
          and sum("resubmitted" in n for n in notes) == 1 and sum("same code" in n for n in notes) == 1)
    kept, notes = la.load_sessions(allp, fkey, keep_same_code=True)
    check("--keep-same-code keeps it as P01#2 (noted)", [la.label(s) for s in kept] == ["P01", "P01#2", "P10"]
          and sum("separate sessions" in n for n in notes) == 1)
    try:
        la.load_sessions(paths + [os.path.join(tmp, "typo.json")], fkey)
        raise AssertionError("missing answer file accepted")
    except SystemExit:
        pass
    check("a missing answer file is an error, not a silent skip", True)
    deep = dict(session("P11", fkey, lambda kt: "lc", sid="d1"))
    deep_txt = json.dumps(deep)[:-1] + ', "x": ' + "[" * 20000 + "]" * 20000 + "}"
    lsid = session("P12", fkey, lambda kt: "lc")
    lsid["submission_id"] = ["a", "b"]
    with open(os.path.join(tmp, "zz_deep.json"), "w") as f:
        f.write(deep_txt)
    json.dump(lsid, open(os.path.join(tmp, "zz_listsid.json"), "w"))
    kept, notes = la.load_sessions([os.path.join(tmp, "zz_deep.json"), os.path.join(tmp, "zz_listsid.json"), paths[0]], fkey)
    check("deeply nested JSON and a list submission_id are skipped, not a crash",
          [s["code"] for s in kept] == ["P01"] and len(notes) == 2)
    kept, notes = la.load_sessions(paths[:1] + [os.path.join(tmp, "zz_bom.json")], fkey, allow_codes={"P10"})
    check("allow_codes: other codes skipped", [s["code"] for s in kept] == ["P10"] and len(notes) == 1)
    # quality checks the page guarantees (with min_listen_s in the key)
    k10 = dict(fkey, min_listen_s=10.0)
    forged = session("F01", k10, lambda kt: "lc", sid="f1")
    for r in forged["responses"]:
        r["heard_a_s"] = r["heard_b_s"] = 0
    fast = session("F02", k10, lambda kt: "lc", sid="f2")
    fast["responses"][3]["rt_s"] = 5.0
    junk_t = session("F03", k10, lambda kt: "lc", sid="f3")
    junk_t["responses"][2]["rt_s"] = "60"
    no_pos = session("F04", k10, lambda kt: "lc", sid="f4")
    del no_pos["responses"][1]["position"]
    qp = []
    for i, s in enumerate([session("G01", k10, lambda kt: "lc", sid="g1"), forged, fast, junk_t, no_pos]):
        qp.append(os.path.join(tmp, f"q{i}.json"))
        json.dump(s, open(qp[-1], "w"))
    kept, notes = la.load_sessions(qp, k10)
    check("quality: clips heard < min_listen_s, answer faster than the playback, non-numeric or missing fields -> skipped",
          [s["code"] for s in kept] == ["G01"] and len(notes) == 4)
    with open(os.path.join(tmp, "k10.json"), "w") as f:
        json.dump(k10, f)
    r = subprocess.run([sys.executable, os.path.join(HERE, "listen_analysis.py"), "--key", os.path.join(tmp, "k10.json"),
                        "--out", os.path.join(tmp, "an_q"), "--boot", "100"] + qp, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    check("analysis CLI survives junk sessions", r.returncode == 0)
    # two blocks: each session is checked against its own block
    fk2 = dict(stage="formal", version="v2", trials={})
    for x in fo["trials"]:
        fk2["trials"][x["id"]] = dict(x, lc_clip=f"L{x['id']}", other_clip=f"O{x['id']}")
    bp = []
    for b in (1, 2):
        bp.append(os.path.join(tmp, f"blk{b}.json"))
        json.dump(session("M1", fk2, lambda kt: "lc", block=b, sid=f"m{b}"), open(bp[-1], "w"))
    wrong = session("M2", fk2, lambda kt: "lc", block=1, sid="m3")
    wrong["block"] = 2
    bp.append(os.path.join(tmp, "blk_wrong.json"))
    json.dump(wrong, open(bp[-1], "w"))
    kept, notes = la.load_sessions(bp, fk2)
    check("blocks: complete sessions of each block kept (one code = one listener across blocks); answers from another block refused",
          sorted((s["block"], la.label(s)) for s in kept) == [(1, "M1"), (2, "M1")] and sum("malformed" in n for n in notes) == 1
          and len({r["li"] for r in la.rows_of(kept, fk2)}) == 1)
    # CSV export of the collection sheet: good rows + resubmission + junk the public endpoint could receive
    import csv as _csv
    S4 = session("P04", fkey, lambda kt: "lc", flip_seed=4)
    twice = copy.deepcopy(S4)
    twice["code"] = "P05"
    twice["responses"].append(dict(twice["responses"][0]))  # same trial answered twice
    swapped = copy.deepcopy(S4)
    swapped["code"] = "P06"
    swapped["responses"][0]["shown_a"] = "Ot999"
    junk_rows = ["not json", json.dumps([1, 2]), json.dumps({"version": fkey["version"], "code": "P07"}),
                 json.dumps(twice), json.dumps(swapped)]
    cp = os.path.join(tmp, "answers.csv")
    with open(cp, "w", encoding="utf-8", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["received_at", "submission_id", "code", "version", "json"])
        for i, body in enumerate([json.dumps(S4), json.dumps(S4)] + junk_rows):  # S4 sent twice (retry)
            w.writerow([f"2026-12-05T00:00:0{i}Z", "x", "c", "v", body])
    kept, notes = la.load_sessions([cp, paths[0]], fkey)
    check("csv: one session per valid row; a retried submission counted once; junk and malformed rows skipped",
          [s["code"] for s in kept] == ["P01", "P04"] and sum("malformed" in n for n in notes) == 3
          and sum("resubmitted" in n for n in notes) == 1 and len(notes) == 6)
    S13 = session("P13", fkey, lambda kt: "lc", sid="c950")
    S13["responses"][0]["comment"] = "第一段比較好聽"
    cp2 = os.path.join(tmp, "answers_cp950.csv")
    with open(cp2, "w", encoding="cp950", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["received_at", "json"])
        w.writerow(["2026-12-05T00:00:00Z", json.dumps(S13, ensure_ascii=False)])
    kept, notes = la.load_sessions([cp2], fkey)
    check("csv saved as cp950 (Excel, Traditional Chinese Windows) is read",
          [s["code"] for s in kept] == ["P13"] and kept[0]["responses"][0]["comment"] == "第一段比較好聽")
    # a known effect: 20 listeners, LCv2 preferred with p = 0.75 (no ties) -> CI around 0.75, above 0.5
    rr = np.random.default_rng(7)
    sess = [session(f"Q{i:02d}", fkey, lambda kt: "lc" if rr.random() < .75 else "other", flip_seed=i) for i in range(20)]
    rows = la.rows_of(sess, fkey)
    summ = la.summarise(rows, 2000, np.random.default_rng(0))
    p = summ["primary"]
    check(f"known effect: score {p['score']:.3f} [{p['lo']:.3f}, {p['hi']:.3f}] covers 0.75 and excludes 0.5",
          p["lo"] < 0.75 < p["hi"] and p["lo"] > 0.5)
    check("by-seed estimates exist for seeds 0, 1, 2", sorted(p["by_seed"]) == [0, 1, 2])
    diag = la.diagnostics(rows, sess, fkey)
    check("diagnostics: 20 x 2 repeat pairs counted", diag["repeat_pairs"] == 40)
    cons = la.diagnostics(la.rows_of([S1, S2], fkey), [S1, S2], fkey)
    check("repeat consistency = 1 for listeners who always pick the same clip", cons["repeat_agree"] == 1.0)
    check("position bias ~0.5 when sides are random", 0.4 < diag["chose_a_rate"] < 0.6)
    check("Fleiss kappa = 1 under full agreement", la.fleiss_kappa([[3, 0, 0], [0, 0, 3], [0, 3, 0]]) == 1.0)
    # variance components recover a known structure
    rr = np.random.default_rng(3)
    nl, nt = 60, 80
    y = 0.5 + rr.normal(0, .1, (nl, 1)) + rr.normal(0, .2, (1, nt)) + rr.normal(0, .3, (nl, nt))
    vr = [dict(li=i, trial=j, score=y[i, j]) for i in range(nl) for j in range(nt)]
    vc = la.variance_components(vr)
    check(f"variance components ~ (0.01, 0.04, 0.09): {vc['listener']:.3f}, {vc['trial']:.3f}, {vc['residual']:.3f}",
          abs(vc["listener"] - .01) < .006 and abs(vc["trial"] - .04) < .02 and abs(vc["residual"] - .09) < .01)
    check("design half-width shrinks with more listeners and blocks",
          la.design_halfwidth(vc, 1, 20, 9) < la.design_halfwidth(vc, 1, 10, 9) and la.design_halfwidth(vc, 2, 10, 9) < la.design_halfwidth(vc, 1, 10, 9))
    # CLI end to end
    kp = os.path.join(tmp, "key.json")
    json.dump(fkey, open(kp, "w"))
    for i, s in enumerate(sess[:5]):
        json.dump(s, open(os.path.join(tmp, f"resp_{i}.json"), "w"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "listen_analysis.py"), "--key", kp, "--out", os.path.join(tmp, "an"),
                        "--boot", "500", os.path.join(tmp, "resp_*.json")], capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    check("analysis CLI runs and writes report.md", r.returncode == 0 and os.path.exists(os.path.join(tmp, "an", "report.md")))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("PASS")
