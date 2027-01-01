"""RD1, step 1 (where the audio is; CPU, read-only on ROOT).  Rules: RD1_REWARD_DECOMPOSITION_PREREG.md
python rd1_extract.py ROOT OUTDIR [SKIPPED_ITEM,...|-] [RENAMED.txt]
python rd1_extract.py --config NEW.yaml FINISHED.yaml [ITEM]     before the runs: the keys in which two configs differ, and the weights; exit code 1 if anything is wrong
python rd1_extract.py --finished ROOT                            before the runs: would the extraction or the analysis stop at Base or at a finished M3 run; exit code 1 if so; needs the Base audio
Writes OUTDIR/CLIPS.csv (band levels and recorded columns of every evaluation clip: Base, 12 runs at update 125, 12 at update 50, 3 finished M3 runs at
update 50), OUTDIR/TRAIN.csv (the training clip logs of the 12 runs) and OUTDIR/META.json (configs, records of the runs, notes, FAD, round 1 of the finished M3 runs).
SKIPPED_ITEM: an item that does not exist or is not PASS; it is recorded, and the analysis gives its arm no label.
RENAMED.txt: lines "ITEM = ITEM_rN" (N >= 2) for an item that was repeated under a new name; printed and recorded.
Stops: a file of this package that is not the stamped one; a config that differs from that of the finished M3 run of the same seed in anything but the reward; an evaluated
checkpoint that is not the one its training run recorded; an absent column; other prompts than those of Base; a clip outside the folder of its item.  Every file that a label
uses must have the sha256 recorded by its item; for run/resolved_config.yaml and run/evd/manifest.csv, which the trainer does not register, see GPU_REQUEST_RD1.md.
Notes, no stop: evaluation seeds, card type, adapter displacement, the finished training logs.
Levels are those of eq1_extract.levels, imported and checked by hash.  Needs soundfile and yaml."""
import csv, hashlib, json, re, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; EQ1 = HERE.parent / "eq1"
for _n, _h in {"eq1_extract.py": "4033885e89010bff0714b055208b975923635ed6eb080958d975ab8785e3db9e", "eq1_bands.json": "dec21a6a4cc2b308e9b76885c3d070c2eadf1d00619431aa7cfa7a4ad6084130"}.items():
    if hashlib.sha256((EQ1 / _n).read_bytes()).hexdigest() != _h: raise SystemExit(f"{_n} is not the stamped file")
sys.path.insert(0, str(EQ1))
import eq1_extract as X
SEEDS, ARMS, BASE = (42, 43, 44), "ABCW", "P2_WS2_recover_X01b"
RUNS = [f"RD_{a}_s{s}" for a in ARMS for s in SEEDS]; EARLY = [f"RD50_{a}" for a in (*ARMS, "M3")]
COPY = ("m3", "clap", "centroid_hz", "rolloff85_hz", "bw30_hz", "peak", "rms", "silent")
HEAD = ("arm", "seed", "update", "prompt_id", *COPY, *X.LEV, "end")
MAY_DIFFER = "train.ext.band_reward"      # this key and what lies below it; train.ext.changed has its own rule; nothing else
LOG = ("round", "prompt_id", "clip", "peak", "m3", *X.LEV, "reward_used", "advantage")


ITEM_COLUMNS = ("prompt_id", "k", "model", "cfg_scale", "steps", "path", "sha256", *COPY)
PACKAGE = ("band_reward.py", "rd1_analyze.py", "rd1_constants.json", "rd1_extract.py", "rd1_make_constants.py", "rd1_rules.py", "rd1_weights.json")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stamped(folder=HERE):
    """every file named in SHA256SUMS is the stamped one, and the files that decide are named there; returns the sha256 of SHA256SUMS"""
    f = Path(folder) / "SHA256SUMS"
    if not f.is_file(): raise SystemExit("SHA256SUMS is missing: the package cannot be checked")
    want = {n.lstrip("*"): h for h, n in (x.split(None, 1) for x in f.read_text(encoding="utf-8").splitlines() if x.strip())}
    bad = [n for n in sorted({*want, *PACKAGE}) if n not in want or not (f.parent / n).is_file() or sha(f.parent / n) != want[n]]
    if bad: raise SystemExit("not the stamped file: " + ", ".join(bad))
    return sha(f)


def need(rows, columns, what):
    """stops on an absent column or a torn row, so that nothing missing is read as an empty value"""
    if not rows: raise SystemExit(f"{what}: no rows")
    miss = [c for c in columns if c not in rows[0]]
    if miss: raise SystemExit(f"{what}: no column {', '.join(miss)}")
    if any(r[c] is None for r in rows for c in columns): raise SystemExit(f"{what}: a row with too few values")
    return rows


def hundred(R, what, prompts=None, folder=None):
    """one clip for each of 100 prompts; prompts: exactly this set; folder: all clips lie in ext/<folder>/"""
    R = [r for r in (need(R, ITEM_COLUMNS, what) if R else ()) if int(r["steps"]) == 50 and float(r["cfg_scale"]) == 1 and int(r["k"]) == 0]; have = {r["prompt_id"] for r in R}
    if len(R) != 100 or len(have) != 100: raise SystemExit(f"{what}: not one clip for each of 100 prompts ({len(R)} clips, {len(have)} prompts)")
    if prompts is not None and have != set(prompts): raise SystemExit(f"{what}: the prompts are not those of Base (for example {sorted(have - set(prompts))[0]})")
    for r in R if folder else ():
        x = r["path"].split("/")
        if x[:2] != ["ext", folder] or len(x) < 3 or ".." in x: raise SystemExit(f"{what}: the clip {r['path']} is not in the folder of this item")
    return R


def number(st, item, want, *keys):
    x = st
    for k in keys: x = x.get(k) if isinstance(x, dict) else None
    if x != want: raise SystemExit(f"{item}: STATUS.json {'.'.join(keys)} is {x!r}, not {want}")


def flat(x, key=""):
    """{dotted key: value} of a config; an empty dict or a list is a value"""
    return {k: v for a, b in x.items() for k, v in flat(b, f"{key}{a}.").items()} if isinstance(x, dict) and x else {key[:-1]: x}


def config_differences(new, old):
    """the keys in which two resolved configs differ although they must not.  train.ext.band_reward is the one override; train.ext.changed, the list of overridden keys
    that the trainer keeps, must be the sorted old list with band_reward added"""
    a, b = (flat(x) for x in (new, old)); miss, key = object(), "train.ext.changed"; was = b.pop(key, None); now = a.pop(key, None)
    a, b = ({k: v for k, v in x.items() if k != MAY_DIFFER and not k.startswith(MAY_DIFFER + ".")} for x in (a, b))
    bad = [k for k in a.keys() | b.keys() if type(a.get(k, miss)) is not type(b.get(k, miss)) or a.get(k, miss) != b.get(k, miss)]
    return sorted(bad + ([] if isinstance(was, list) and now == sorted(was + ["band_reward"]) else [key]))


def real_seed(cfg):
    """train.ext.seed, or the top-level seed if that key is absent (seed 42: the trainer's default)"""
    return ((cfg.get("train") or {}).get("ext") or {}).get("seed", cfg.get("seed"))


def reward_problems(cfg, it=None):
    """(the arm whose alpha and weights the config has, what is wrong with its reward and its seed)"""
    C = json.loads((HERE / "rd1_constants.json").read_text(encoding="utf-8"))["arms"]; tr = cfg.get("train") or {}; x = (tr.get("ext") or {}).get("band_reward"); init = (tr.get("lora") or {}).get("init_seed"); s = real_seed(cfg)
    if not isinstance(x, dict): return None, ["train.ext.band_reward is missing"]
    def same(a):
        try: return x["alpha"] == a["alpha"] and np.shape(x["w"]) == (16,) and bool(np.abs(np.array(x["w"], float) - a["w"]).max() <= 1e-12)
        except (KeyError, TypeError, ValueError): return False
    arm = next((f"RD_{a}" for a in ARMS if same(C[a])), None); out = []
    if arm is None or it and arm != it[:4]: out.append("train.ext.band_reward has not the alpha and the 16 weights of " + (it[:4] if it else "any arm") + " in rd1_constants.json" + (f" but those of {arm}" if arm else ""))
    if set(x) - {"alpha", "w"}: out.append("train.ext.band_reward has other keys than alpha and w")
    if s not in SEEDS or it and s != int(it[-2:]): out.append(f"the seed is {s!r}")
    if init is not None and init != s: out.append(f"train.lora.init_seed is {init!r}, the seed is {s!r}")
    return arm, out


def run_record(root, it, name=None):
    """config and rd1_run.json of a training run, rd1_run.json checked against its STATUS.json and the config against the finished M3 run of the same seed.  name: its folder"""
    import yaml
    name = name or it; run, p0 = root / "ext" / name / "run", root / "ext" / f"P2_RSF_base_s{it[-2:]}" / "run/resolved_config.yaml"; p, q = run / "resolved_config.yaml", run / "rd1_run.json"
    st = X.record(root, name, q)
    if not p.is_file(): raise SystemExit(f"{it}: run/resolved_config.yaml is missing")
    if p.relative_to(root).as_posix() in st["outputs"]: X.record(root, name, p)
    if not p0.is_file(): raise SystemExit(f"{it}: the config of the finished M3 run of this seed is missing, so it cannot be shown that only the reward changed")
    new, old = (yaml.safe_load(x.read_text(encoding="utf-8")) for x in (p, p0)); bad = config_differences(new, old)
    if bad: raise SystemExit(f"{it}: the config differs from that of the finished M3 run in {', '.join(bad)}")
    bad = reward_problems(new, it)[1]
    if bad: raise SystemExit(f"{it}: {'; '.join(bad)}")
    r = json.loads(q.read_text(encoding="utf-8")); ck, go = r.get("checkpoints") or {}, r.get("continued_from")
    if any(not re.fullmatch("[0-9a-f]{64}", str(ck.get(k))) for k in ("50", "125")) or ck["50"] == ck["125"]: raise SystemExit(f"{it}: rd1_run.json has no two different sha256 for the checkpoints at 50 and 125")
    if not isinstance(go, list) or any(type(v) is not int or v not in (0, 50, 100) for v in go): raise SystemExit(f"{it}: rd1_run.json must have continued_from, a list of 0, 50 or 100 (empty if the run was never continued)")
    for n, h in trainer_hashes(root, name).items():
        if h != ck[n]: raise SystemExit(f"{it}: the sha256 of the checkpoint at {n} in rd1_run.json is not the one the trainer recorded (run/STATUS.json, META.json)")
    return {"seed": real_seed(new), "band_reward": new["train"]["ext"]["band_reward"], "sha256": {"this run": sha(p), "finished M3 run": sha(p0)}, "notes": config_notes(root, name)}, r


def trainer_hashes(root, name):
    """{"50", "125": sha256 of state.pt} as far as the trainer recorded them: run/STATUS.json (checkpoints.round_050, round_125) and run/checkpoints/round_*/META.json (state_sha256)"""
    def get(p, *keys):
        try:
            x = json.loads((root / "ext" / name / "run" / p).read_text(encoding="utf-8"))
            for k in keys: x = x[k]
            return x
        except (OSError, ValueError, KeyError, TypeError): return None
    out = {}
    for n, k in (("50", "round_050"), ("125", "round_125")):
        h = {x for x in (get("STATUS.json", "checkpoints", k), get(f"checkpoints/{k}/META.json", "state_sha256")) if x}
        if len(h) > 1: raise SystemExit(f"{name}: run/STATUS.json and checkpoints/{k}/META.json give different sha256 for the state")
        if h: out[n] = h.pop()
    return out


def config_notes(root, name):
    """the first line of run/resolved_config.yaml carries the sha256 of its content as compact sorted JSON and the fingerprint of run/STATUS.json.  Not an independent record: notes only"""
    import yaml
    p = root / "ext" / name / "run/resolved_config.yaml"; t = p.read_text(encoding="utf-8"); head = t.splitlines()[0] if t else ""; a, b = (re.search(w + r" = ([0-9a-f]{64})", head) for w in (r"sha256\(full\)", "fingerprint"))
    if not a or not b: return [f"{name}: run/resolved_config.yaml has no checksum line"]
    out = [] if hashlib.sha256(json.dumps(yaml.safe_load(t), sort_keys=True, separators=(",", ":")).encode()).hexdigest() == a[1] else [f"{name}: run/resolved_config.yaml does not have the checksum of its first line"]
    try: same = json.loads((p.parent / "STATUS.json").read_text(encoding="utf-8"))["fingerprint"] == b[1]
    except (OSError, ValueError, KeyError, TypeError): same = False
    return out + ([] if same else [f"{name}: the fingerprint of run/resolved_config.yaml is not confirmed by run/STATUS.json"])


def displacement(root, it):
    """{"50": D, "125": D} from run/rd1_displacement.json, or None with a printed reason: description only, so a missing or bad file stops nothing"""
    p = root / "ext" / it / "run/rd1_displacement.json"
    try:
        if not p.is_file(): raise ValueError("no file")
        X.record(root, it, p); x = json.loads(p.read_text(encoding="utf-8")); D = {k: float(x[k]) for k in ("0", "50", "125")}
        if x["definition"] != "scale*||BA||_F": raise ValueError("another definition")
        if not all(np.isfinite(v) for v in D.values()) or abs(D.pop("0")) > 1e-6 or min(D.values()) <= 0: raise ValueError("D must be 0 at the start and positive later")
        return D
    except (SystemExit, OSError, ValueError, KeyError, TypeError) as e: print(f"{it}: adapter displacement not available ({type(e).__name__}: {e})"); return None


def manifest(p, columns, what):
    """{(path, sha256 of the clip): row}; a second row for a clip must say the same in these columns"""
    M = {}
    for r in need(X.rd(p), ("path", "sha256", *columns), what):
        q = M.setdefault((r["path"], r["sha256"]), r)
        if any(q[c] != r[c] for c in columns): raise SystemExit(f"{what}: two different rows for the clip {r['path']}")
    return M


def evaluated(root, name, folder, rows, spec, *shas):
    """the checkpoint that made the clips, from the table and manifest.csv beside it, is the one that was trained; returns {prompt: generation seed} (empty: not recorded).
    The manifest of an evaluation inside a training run (folder run/evd) is not registered in STATUS.json, so there it is used if it exists; that of an evaluation item is registered and needed"""
    p = root / "ext" / name / folder / "manifest.csv"
    if {r["model"] for r in rows} != {spec}: raise SystemExit(f"{name}: per_clip.csv has another model than {spec}")
    if not folder: X.record(root, name, p)
    elif not p.is_file():
        if len(set(shas)) != 1 or not re.fullmatch("[0-9a-f]{64}", str(shas[0])): raise SystemExit(f"{name}: the evaluated checkpoint of {spec} is not the recorded one")
        return {}
    M = manifest(p, ("model", "checkpoint_sha256"), f"{name} manifest.csv"); m = [M.get((r["path"], r["sha256"])) for r in rows]
    if None in m: raise SystemExit(f"{name}: a clip of {spec} is not in manifest.csv")
    if {r["model"] for r in m} != {spec}: raise SystemExit(f"{name}: manifest.csv has another checkpoint than {spec}")
    h = {r["checkpoint_sha256"] for r in m}
    if len(h | set(shas)) != 1 or not re.fullmatch("[0-9a-f]{64}", str(*h)): raise SystemExit(f"{name}: the evaluated checkpoint of {spec} is not the recorded one")
    return {r["prompt_id"]: x.get("seed") for r, x in zip(rows, m) if x.get("seed")}


def in_run(root, it, name, prompts, *shas):
    """(rows, generation seeds) of the evaluation at update 125 inside a training run.  Its checkpoint: result.evd, the state file in outputs, the trainer's own record, manifest.csv, and shas must agree"""
    p = root / "ext" / name / "run/evd/per_clip.csv"; st = X.record(root, name, p); number(st, it, 125, "result", "evd", "round"); e = st["result"]["evd"]; spec = f"ext:{name}:r125"; number(st, it, spec, "result", "evd", "spec"); number(st, it, sha(p), "result", "evd", "per_clip_sha256")
    R = hundred(X.rd(p), it, prompts, name); t = trainer_hashes(root, name).get("125")
    return R, evaluated(root, name, "run/evd", R, spec, e.get("checkpoint_sha256"), st["outputs"].get(f"ext/{name}/run/checkpoints/round_125/state.pt"), *([t] if t else []), *shas)


def card(root, name):
    st = json.loads((root / "ext" / name / "STATUS.json").read_text(encoding="utf-8")); return st.get("host_gpu") or st.get("gpu")


def base_rows(root):
    """(the 100 Base clips, their generation seeds).  Its clips may lie in the folder of an older item, so their place is not checked; levels and M3 are, in the analysis"""
    p = root / "ext" / BASE / "per_clip.csv"; X.record(root, BASE, p); R = hundred([r for r in need(X.rd(p), ITEM_COLUMNS, BASE) if r["model"] == "base"], BASE); m = p.parent / "manifest.csv"
    M = {}                       # the seeds are only for a note: a clip with two different ones counts as not recorded
    for x in X.rd(m) if m.is_file() else (): M.setdefault((x.get("path"), x.get("sha256")), set()).add(x.get("seed"))
    return R, {r["prompt_id"]: s for r in R if len(x := M.get((r["path"], r["sha256"]), ())) == 1 and (s := next(iter(x)))}


def sources(root, skip, runs, names=None, notes=None):
    """(arm, seed, update, rows); runs {item: rd1_run.json}; names {item: folder} of repeated items; notes: a list that gets what is only reported"""
    name = lambda it: (names or {}).get(it, it); notes = [] if notes is None else notes; R, seeds = base_rows(root); P = {r["prompt_id"] for r in R}; gpu = card(root, BASE); yield "base", 0, 0, R
    def compare(what, item, s):
        bad = sum(s.get(p) != seeds.get(p) for p in P)
        if len(s) < 100 or len(seeds) < 100: notes.append(f"{what}: evaluation seeds not recorded for all clips, not compared with Base")
        elif bad: notes.append(f"{what}: {bad} of 100 clips have another evaluation seed than Base")
        c = card(root, item)
        if not c or c != gpu: notes.append(f"{what}: card type {c or 'not recorded'}, Base {gpu or 'not recorded'}")
    for it in RUNS:
        if it in skip: continue
        R, z = in_run(root, it, name(it), P, runs[it]["checkpoints"]["125"]); compare(f"{it} at 125", name(it), z); yield it[3], int(it[-2:]), 125, R
    for it in EARLY:
        if it in skip: continue
        p = root / "ext" / name(it) / "per_clip.csv"; X.record(root, name(it), p); T = need(X.rd(p), ITEM_COLUMNS, it); a = it[5:]
        for s in SEEDS:
            src = f"P2_RSF_base_s{s}" if a == "M3" else f"RD_{a}_s{s}"; spec = f"ext:{name(src)}:r050"
            if a != "M3" and src not in runs: raise SystemExit(f"{it}: {src} is in the skip list, so {it} must be there too")
            R = hundred([r for r in T if r["model"] == spec], f"{it} {spec}", P, name(it)); h = trainer_hashes(root, src).get("50") if a == "M3" else runs[src]["checkpoints"]["50"]
            if not h: notes.append(f"{it}: no record of the checkpoint of {src} at 50 was found; the evaluated one is not compared")
            compare(f"{it} s{s}", name(it), evaluated(root, name(it), "", R, spec, *([h] if h else []))); yield a, s, 50, R


def renamed(f):
    """{item: item_rN} from lines "ITEM = ITEM_rN", N >= 2, at most one per item"""
    out = {}
    for x in Path(f).read_text(encoding="utf-8").splitlines() if f else ():
        if not x.strip(): continue
        m = re.fullmatch(r"(\S+) = (\S+)", x.strip()); it = m and m[1]
        if it not in (*RUNS, *EARLY) or not re.fullmatch(re.escape(it) + r"_r([2-9]|[1-9][0-9]+)", m[2]): raise SystemExit(f"renamed items: the line {x.strip()!r} is not ITEM = ITEM_rN with N >= 2")
        if it in out: raise SystemExit(f"renamed items: two lines for {it}")
        out[it] = m[2]
    return out


def first_round(root, s):
    """raw M3 of round 1 of a finished run, for a note only: [] and a printed reason if its log is absent or has another format"""
    try: r = min(X.rd(root / "ext" / f"P2_RSF_base_s{s}" / "run/training_log.csv"), key=lambda r: int(r["round"])); return [float(v) for v in r["raw_rewards"].split(";")]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e: print(f"P2_RSF_base_s{s}: round 1 of training_log.csv not available ({type(e).__name__})"); return []


def finished(root):
    """where the extraction or the analysis would stop at Base or at a finished M3 run; reads no RD1 run.  The evaluation of those runs at 125 is used nowhere: a fault in it is only printed"""
    import yaml
    from rd1_analyze import check_base
    root = Path(root); bad = []; R, seeds, P = [], {}, set()
    try:
        R, seeds = base_rows(root); P = {r["prompt_id"] for r in R}; print("Base: 100 clips, seeds recorded:", len(seeds), "card:", card(root, BASE)); check_base(R, levels=False); print("Base: prompts and M3 are those of the finished table")
        check_base([r | dict(zip(X.LEV, (f"{v:.5f}" for v in X.levels(X.load(root, r))))) for r in R]); print("Base: the levels of the 100 clips are those of the finished table")
    except OSError as e: bad.append(f"Base: a file cannot be read ({type(e).__name__}), so Base is not compared with the finished table in full")
    except (SystemExit, KeyError, TypeError, ValueError) as e: bad.append(f"Base: {type(e).__name__} {e}")
    for s in SEEDS:
        it = f"P2_RSF_base_s{s}"; run = root / "ext" / it / "run"
        try:
            c = yaml.safe_load((run / "resolved_config.yaml").read_text(encoding="utf-8"))
            if real_seed(c) != s: bad.append(f"{it}: the config gives seed {real_seed(c)!r}")
            if not isinstance(((c.get("train") or {}).get("ext") or {}).get("changed"), list): bad.append(f"{it}: no list train.ext.changed in the config")
            print(f"{it}: card: {card(root, it)}, record of update 50: {'yes' if '50' in trainer_hashes(root, it) else 'no'}, round 1: {len(first_round(root, s))} values, FAD: {'yes' if fad(run / 'evd/set_metrics.json') is not None else 'no'}"); print("\n".join(config_notes(root, it)) or f"{it}: the config has the checksum of its first line")
        except (SystemExit, OSError, KeyError, TypeError, AttributeError, ValueError, yaml.YAMLError) as e: bad.append(f"{it}: {type(e).__name__} {e}")
        try: z = in_run(root, it, it, P or None)[1]; print(f"{it}: evaluation at 125 as expected, seeds equal to Base: {sum(p in z and z[p] == seeds.get(p) for p in P)} of 100")
        except (SystemExit, OSError, KeyError, TypeError, AttributeError, ValueError) as e: print(f"note, {it}: its evaluation at 125, which RD1 does not use, is not as the extractor expects it of an RD1 run: {type(e).__name__} {e}")
    return bad


def fad(p):
    """the one FAD in set_metrics.json, or None (descriptive only)"""
    try: v = [float(x["fad"]) for k, x in json.loads(p.read_text(encoding="utf-8")).items() if "|base|" not in k]; return v[0] if len(v) == 1 else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError): return None


def main(root, out, skip="", names=""):
    stamp = stamped(); root, out, skip, names = Path(root), Path(out), [s for s in skip.split(",") if s not in ("", "-")], renamed(names)
    if set(skip) - {*RUNS, *EARLY}: raise SystemExit("unknown item in the skip list")
    if set(skip) & set(names): raise SystemExit("an item is both skipped and renamed")
    name = lambda it: names.get(it, it); notes = []
    for it, n in names.items():
        print(f"renamed: {it} = {n}"); f = root / "ext" / it / "STATUS.json"
        if f.is_file() and json.loads(f.read_text(encoding="utf-8")).get("state") == "PASS": raise SystemExit(f"{it} itself is PASS, so {n} cannot stand in for it")
    for it in (*RUNS, *EARLY):
        x = sorted(p.name for p in (root / "ext").glob(f"{it}_r*") if p.name != name(it))
        if x: notes.append(f"{it}: there is also {', '.join(x)}, which is not used")
    out.mkdir(parents=True, exist_ok=True); meta = {"package": stamp, "skipped": skip, "renamed": names, "config": {}, "run": {}, "displacement": {}, "fad": {}, "m3_round1_finished_run": {}}
    for it in RUNS:
        if it not in skip: meta["config"][it], meta["run"][it] = run_record(root, it, name(it)); notes += meta["config"][it].pop("notes"); meta["displacement"][it] = displacement(root, name(it))
    S = list(sources(root, skip, meta["run"], names, notes)); logs = {}                           # all records are checked before anything is written
    for it in RUNS:
        if it in skip: continue
        run = root / "ext" / name(it) / "run"; p = run / "rd1_training_clips.csv"; X.record(root, name(it), p); meta["fad"][it] = fad(run / "evd/set_metrics.json"); logs[it] = need(X.rd(p), LOG, f"{it} rd1_training_clips.csv")
    with open(out / "TRAIN.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(("item", *LOG, "end")); w.writerows((it, *(r[c] for c in LOG), ".") for it, R in logs.items() for r in R)
    meta["m3_round1_finished_run"] = {str(s): first_round(root, s) for s in SEEDS}
    with open(out / "CLIPS.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(HEAD)
        for a, s, n, R in S:
            for r in R: w.writerow((a, s, n, r["prompt_id"], *(r[c] for c in COPY), *(f"{v:.5f}" for v in X.levels(X.load(root, r))), "."))
            print(a, s, n, flush=True)
    meta["notes"] = notes
    with open(out / "META.json", "x", encoding="utf-8", newline="\n") as f: json.dump(meta, f, indent=1)
    print("\n".join(["notes:", *(notes or ["none"]), "done"]))


def check(what, *a):
    """the two modes for use before the runs; returns the exit code"""
    stamped()
    if what == "--finished": bad = finished(*a)
    else:
        import yaml
        if len(a) > 2 and a[2] not in RUNS: raise SystemExit(f"unknown item {a[2]}")
        new, old = (yaml.safe_load(Path(p).read_text(encoding="utf-8")) for p in a[:2]); arm, wrong = reward_problems(new, *a[2:]); bad = [f"differs: {k}" for k in config_differences(new, old)] + wrong; print("weights of:", arm, "seed:", real_seed(new))
    print("\n".join(bad) or "OK: nothing differs that must not"); return int(bool(bad))


if __name__ == "__main__":
    A = sys.argv[1:]
    if A[:1] == ["--config"] and len(A) in (3, 4) or A[:1] == ["--finished"] and len(A) == 2: sys.exit(check(*A))
    if len(A) not in (2, 3, 4) or A[0].startswith("--"): raise SystemExit(__doc__)
    main(*A)
