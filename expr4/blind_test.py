"""Expr4 blind listening test (owner: eval): build the offline questionnaire, then validate / tabulate returned responses.

    build(cfg)       20 human_test questions x 3 models -> <root>/blind_test/{public,private,responses,README.md}
    human_eval(cfg)  responses/*.json|csv -> human_summary.json, human_validation.json, results/table2_human.* (Pending
                     table only while no valid response exists; answers are never simulated)

Blinding: a fixed-seed assignment puts every model in each of A / B / C either floor(n/3) or ceil(n/3) times (n = 20 ->
6 or 7); question order is shuffled with the same seed so q-numbers carry no information; the public files contain no model
names, ids, paths or answers; the A / B / C WAVs are re-encoded PCM_16 files with a bare RIFF header (no tags).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import struct
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_common as C  # noqa: E402

DIMS = ["overall", "quality", "alignment"]
POS = ["A", "B", "C"]
SCHEMA = "expr4-blind-responses-v1"


class BlindTestError(RuntimeError):
    pass


# ----------------------------------------------------------------------------------------------------------------------
# paths
# ----------------------------------------------------------------------------------------------------------------------
def bt_dirs(cfg: dict) -> dict[str, Path]:
    b = C.root_of(cfg) / "blind_test"
    return {"base": b, "public": b / "public", "private": b / "private", "responses": b / "responses"}


# ----------------------------------------------------------------------------------------------------------------------
# assignment
# ----------------------------------------------------------------------------------------------------------------------
def balanced_assignment(n: int, models: list[str], seed: int) -> list[tuple[str, ...]]:
    """n tuples (model at A, B, C ...).  Built from Latin squares (the cyclic rotations of one random permutation each), so
    every model sits in every position floor(n/3) or ceil(n/3) times; the order of the questions is then shuffled."""
    k = len(models)
    rng = random.Random(seed)
    out: list[tuple[str, ...]] = []
    while len(out) < n:
        p = list(models)
        rng.shuffle(p)
        rots = [tuple(p[(j + s) % k] for j in range(k)) for s in range(k)]
        take = min(k, n - len(out))
        # a partial square uses disjoint cells (rotations of one permutation never share a cell)
        out.extend(rots[:take])
    rng.shuffle(out)
    return out


def balance_table(assign: list[tuple[str, ...]], models: list[str]) -> dict[str, dict[str, int]]:
    t = {m: {p: 0 for p in POS[: len(models)]} for m in models}
    for row in assign:
        for pos, m in zip(POS, row):
            t[m][pos] += 1
    return t


def check_balance(assign, models) -> dict:
    n, k = len(assign), len(models)
    lo, hi = n // k, -(-n // k)
    t = balance_table(assign, models)
    ok = all(lo <= c <= hi for m in t.values() for c in m.values())
    ok &= all(sorted(r) == sorted(models) for r in assign)
    if not ok:
        raise BlindTestError(f"unbalanced assignment {t}")
    return t


# ----------------------------------------------------------------------------------------------------------------------
# audio
# ----------------------------------------------------------------------------------------------------------------------
def write_clean_wav(src, dst) -> dict:
    """Re-encode to PCM_16 WAV with a bare RIFF/fmt/data header (no LIST / ID3 / BWF chunks).  The source is only read."""
    import soundfile as sf
    x, sr = sf.read(str(src), dtype="float32", always_2d=True)
    clipped = int((np.abs(x) > 1.0).sum())
    pcm = np.clip(np.round(x * 32768.0), -32768, 32767).astype("<i2")
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dst), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if x.size else 0.0
    return {"sr": int(sr), "channels": int(x.shape[1]), "duration_s": len(x) / sr, "clipped_samples": clipped,
            "rms_dbfs": 20 * np.log10(rms) if rms > 0 else float("-inf")}


def riff_chunks(path) -> list[str]:
    b = Path(path).read_bytes()
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise BlindTestError(f"{path}: not a RIFF/WAVE file")
    i, ids = 12, []
    while i + 8 <= len(b):
        cid, size = b[i:i + 4].decode("latin1"), struct.unpack("<I", b[i + 4:i + 8])[0]
        ids.append(cid)
        i += 8 + size + (size & 1)
    return ids


# ----------------------------------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------------------------------
FORBIDDEN_RE = re.compile(r"\b(baseline|ddpo|diffusion|nft|checkpoints?|lora|ace-?step|m3|reward)\b|round_|e4_|sample_id|answer_mapping|private/", re.I)
PATH_RE = re.compile(r"([A-Za-z]:[\\/]|/shared/|/home/|/users/|\\\\|/tmp/|\.\./)", re.I)


def version_of(questions: list[dict], dims: dict) -> str:
    blob = json.dumps({"q": questions, "d": dims}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def build(cfg: dict) -> dict:
    ec = C.eval_cfg(cfg)
    bc = ec["blind"]
    root, d = C.root_of(cfg), bt_dirs(cfg)
    rows = C.read_csv(root / "data" / "human_test.csv")
    nq = int(bc["n_questions"])
    if len(rows) != nq or len({r["sample_id"] for r in rows}) != nq:
        raise BlindTestError(f"human_test.csv must hold {nq} distinct questions, found {len(rows)}")
    models = C.model_keys(ec)
    if len(models) != len(POS):
        raise BlindTestError("the blind test is defined for exactly three models")
    srcs = {}
    for r in rows:
        for m in models:
            p = root / "outputs" / m / f"{r['sample_id']}.wav"
            if not p.is_file():
                raise BlindTestError(f"missing generated clip {m}/{r['sample_id']} (one clip per model per question)")
            srcs[(r["sample_id"], m)] = p
    rng = random.Random(int(bc["seed"]))
    order = list(range(nq))
    rng.shuffle(order)
    assign = balanced_assignment(nq, models, int(bc["seed"]) + 1)
    balance = check_balance(assign, models)
    col = bc["prompt_column"]
    questions, mapping = [], []
    pub = d["public"]
    questions_meta = []
    for qi, ri in enumerate(order, start=1):
        r, perm = rows[ri], assign[qi - 1]
        qid = f"q{qi:02d}"
        questions_meta.append({"id": qid, "prompt": r[col], "audio": {p: f"audio/{qid}/{p}.wav" for p in POS}})
        for pos, m in zip(POS, perm):
            mapping.append({"question_id": qid, "position": pos, "model": m, "sample_id": r["sample_id"],
                            "source_wav_sha256": C.sha256_file(srcs[(r["sample_id"], m)]), "_src": srcs[(r["sample_id"], m)]})
    dims = {k: v for k, v in bc["questions"].items()}
    ver = version_of(questions_meta, dims)
    qjson = {"schema": "expr4-blind-questions-v1", "version": ver, "n_questions": nq, "positions": POS,
             "dimensions": [{"id": k, "text": v} for k, v in dims.items()], "questions": questions_meta}
    old = pub / "questions.json"
    if old.is_file() and d["responses"].is_dir() and any(d["responses"].iterdir()):
        if json.loads(old.read_text(encoding="utf-8")).get("version") != ver:
            raise BlindTestError("responses exist for a different questionnaire version; refusing to rebuild")
    import shutil
    if pub.exists():  # empty the folder but keep it (a running `http.server` may hold it as its working directory)
        for child in pub.iterdir():
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    for m in mapping:
        info = write_clean_wav(m.pop("_src"), pub / "audio" / m["question_id"] / f"{m['position']}.wav")
        m["blind_wav_sha256"] = C.sha256_file(pub / "audio" / m["question_id"] / f"{m['position']}.wav")
        m.update({"duration_s": info["duration_s"], "rms_dbfs": info["rms_dbfs"], "clipped_samples": info["clipped_samples"]})
    (pub / "questions.json").write_text(json.dumps(qjson, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (pub / "index.html").write_text(render_html(qjson), encoding="utf-8")
    d["private"].mkdir(parents=True, exist_ok=True)
    d["responses"].mkdir(parents=True, exist_ok=True)
    C.write_csv(d["private"] / "answer_mapping.csv", mapping,
                ["question_id", "position", "model", "sample_id", "source_wav_sha256", "blind_wav_sha256", "duration_s", "rms_dbfs",
                 "clipped_samples"])
    C.write_json(d["private"] / "build_info.json", {"seed": bc["seed"], "version": ver, "question_order": [rows[i]["sample_id"] for i in order],
                                                    "balance_model_by_position": balance, "prompt_column": col, "audio_format": bc["audio_format"]})
    (d["base"] / "README.md").write_text(readme_text(ver, nq), encoding="utf-8")
    audit = verify_build(cfg)
    C.write_json(d["private"] / "build_audit.json", audit)
    if not audit["pass"]:
        raise BlindTestError("build audit failed: " + "; ".join(audit["problems"][:5]))
    C.write_json(d["base"] / "STATUS.json", {"state": "PASS", "stage": "blind_test", "version": ver, "questions": nq, "clips": nq * 3,
                                             "errors": []})
    return {"version": ver, "balance": balance, "audit": audit}


def verify_build(cfg: dict) -> dict:
    """Checks on the built package: public holds no answers / paths / checkpoint names; one clip per model per question;
    clean RIFF headers; and un-blinding (answer_mapping + the public WAVs) restores the generated clip of each model."""
    import soundfile as sf
    ec = C.eval_cfg(cfg)
    d, root = bt_dirs(cfg), C.root_of(cfg)
    models = C.model_keys(ec)
    problems: list[str] = []
    pub = d["public"]
    q = json.loads((pub / "questions.json").read_text(encoding="utf-8"))
    mp = C.read_csv(d["private"] / "answer_mapping.csv")
    # 1. nothing identifying in public
    ids = {m["sample_id"] for m in mp}
    prompts = {x["prompt"] for x in q["questions"]}
    for f in pub.rglob("*"):
        if f.is_file() and f.suffix.lower() in (".html", ".json", ".js", ".css", ".txt", ".csv"):
            txt = f.read_text(encoding="utf-8")
            scrub = txt
            if f.name == "questions.json":
                scrub = json.dumps({k: v for k, v in q.items() if k != "questions"}) + json.dumps(
                    [{k: v for k, v in x.items() if k != "prompt"} for x in q["questions"]])
            if f.name == "index.html":  # the embedded copy of questions.json carries the prompts
                for p in prompts:
                    scrub = scrub.replace(json.dumps(p, ensure_ascii=False).replace("</", "<\\/"), "")
            hit = {m.group(0).lower() for m in FORBIDDEN_RE.finditer(scrub)}
            hit |= {k for k in models if re.search(r"\b" + re.escape(k) + r"\b", scrub, re.I)}
            if hit:
                problems.append(f"{f.name}: forbidden words {sorted(hit)}")
            if PATH_RE.search(scrub):
                problems.append(f"{f.name}: path-like text")
            if any(i in txt for i in ids):
                problems.append(f"{f.name}: contains a sample id")
    for p in prompts:
        if PATH_RE.search(p) or any(i in p for i in ids):
            problems.append("a prompt contains a path or id")
    # 2. structure: exactly 3 files per question named A/B/C, each model exactly once
    by_q: dict[str, list[dict]] = {}
    for m in mp:
        by_q.setdefault(m["question_id"], []).append(m)
    if sorted(by_q) != [x["id"] for x in q["questions"]] or len(by_q) != q["n_questions"]:
        problems.append("question ids differ between questions.json and the mapping")
    for qid, ms in by_q.items():
        if sorted(m["model"] for m in ms) != sorted(models) or sorted(m["position"] for m in ms) != POS:
            problems.append(f"{qid}: not exactly one clip per model in positions A/B/C")
        files = sorted(p.name for p in (pub / "audio" / qid).glob("*"))
        if files != [f"{p}.wav" for p in POS]:
            problems.append(f"{qid}: files {files}")
        if len({m["sample_id"] for m in ms}) != 1:
            problems.append(f"{qid}: clips of different prompts")
    # 3. clean headers and un-blinding
    for m in mp:
        wavp = pub / "audio" / m["question_id"] / f"{m['position']}.wav"
        if riff_chunks(wavp) != ["fmt ", "data"]:
            problems.append(f"{wavp.name}: RIFF chunks {riff_chunks(wavp)}")
        if C.sha256_file(wavp) != m["blind_wav_sha256"]:
            problems.append(f"{m['question_id']}/{m['position']}: sha mismatch")
        src = root / "outputs" / m["model"] / f"{m['sample_id']}.wav"
        a, _ = sf.read(str(wavp), dtype="float32", always_2d=True)
        b, _ = sf.read(str(src), dtype="float32", always_2d=True)
        if a.shape != b.shape or np.abs(a - b).max() > 1.0 / 32768 + 1e-7:
            problems.append(f"{m['question_id']}/{m['position']}: does not restore {m['model']}")
        if C.sha256_file(src) != m["source_wav_sha256"]:
            problems.append(f"{m['question_id']}/{m['position']}: source changed since build")
    # 4. balance
    assign = [tuple(next(x["model"] for x in ms if x["position"] == p) for p in POS) for _, ms in sorted(by_q.items())]
    try:
        bal = check_balance(assign, models)
    except BlindTestError as e:
        bal = None
        problems.append(str(e))
    return {"pass": not problems, "problems": problems, "balance_model_by_position": bal, "questions": len(by_q),
            "clips": len(mp), "public_files": sorted(str(f.relative_to(pub)).replace("\\", "/") for f in pub.rglob("*") if f.is_file())[:5]}


def readme_text(ver: str, nq: int) -> str:
    return f"""# Expr4 blind listening test (questionnaire version {ver})

The questionnaire is a static, fully offline page: no server-side code, no external services, nothing is uploaded.

## Run it locally
```bash
cd blind_test/public
python -m http.server 8000      # then open http://localhost:8000/index.html
```
(The page also works when `index.html` is opened directly from disk; a local server is only recommended for audio seeking.)

## For listeners
{nq} items, each with a text description and three clips A / B / C. Use headphones in a quiet room, listen to each clip
at least once, answer the three single-choice questions per item, press Submit (the page checks that every question is
answered) and send back the exported JSON (or CSV) file. Progress is saved in the browser, so the page can be closed and reopened.
The respondent ID is random and anonymous; do not put personal information in the file name.

## For the experimenter
* put returned files into `blind_test/responses/` and run `python run.py --stage human_eval`;
* `private/answer_mapping.csv` holds the answer key; never publish `private/` and never copy it into `public/`;
* limitation: clips keep their raw output loudness (no normalisation or repair, as the spec requires); level differences between models can bias preference and quality votes;
* files in `responses/` are never edited by the pipeline; duplicates and invalid files are reported, not deleted.
"""


# ----------------------------------------------------------------------------------------------------------------------
# the page
# ----------------------------------------------------------------------------------------------------------------------
HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Music listening test</title>
<style>
:root { --fg:#1b1f24; --muted:#5b6570; --line:#d7dce1; --accent:#0b5cad; --ok:#1a7f37; --bad:#b42318; --bg:#f6f8fa; }
* { box-sizing: border-box; }
body { margin:0; font:16px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color:var(--fg); background:#fff; }
header { border-bottom:1px solid var(--line); padding:14px 20px; background:var(--bg); }
header h1 { margin:0; font-size:20px; }
main { max-width:920px; margin:0 auto; padding:18px 20px 60px; }
#bar { height:8px; background:var(--line); border-radius:4px; overflow:hidden; margin:8px 0 4px; }
#fill { height:100%; width:0; background:var(--accent); transition:width .2s; }
#status { color:var(--muted); font-size:14px; }
.prompt { border-left:4px solid var(--accent); background:var(--bg); padding:10px 14px; margin:14px 0; }
.prompt .lbl { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); }
.clips { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:12px; margin:10px 0 16px; }
.clip { border:1px solid var(--line); border-radius:8px; padding:10px 12px; }
.clip h3 { margin:0 0 6px; font-size:16px; }
.clip audio { width:100%; }
button { font:inherit; padding:7px 14px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; }
button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
button:disabled { opacity:.45; cursor:default; }
fieldset { border:1px solid var(--line); border-radius:8px; margin:0 0 12px; padding:8px 14px 10px; }
fieldset.missing { border-color:var(--bad); }
legend { font-weight:600; padding:0 6px; }
label.opt { display:inline-block; margin-right:22px; cursor:pointer; }
nav { display:flex; gap:10px; align-items:center; margin:16px 0; flex-wrap:wrap; }
.dots { display:flex; flex-wrap:wrap; gap:5px; margin:12px 0; }
.dot { width:26px; height:26px; padding:0; font-size:12px; border-radius:50%; }
.dot.done { background:#dff3e4; border-color:var(--ok); }
.dot.cur { outline:2px solid var(--accent); }
#msg { margin:12px 0; padding:10px 14px; border-radius:6px; display:none; }
#msg.err { display:block; background:#fdecea; color:var(--bad); }
#msg.ok { display:block; background:#e8f5ec; color:var(--ok); }
.small { color:var(--muted); font-size:13px; }
</style>
</head>
<body>
<header><h1>Music listening test</h1>
<div class="small">Anonymous. Everything stays in your browser until you export the answer file. Respondent ID: <span id="rid"></span></div></header>
<main>
  <div id="bar"><div id="fill"></div></div>
  <div id="status"></div>
  <div class="dots" id="dots"></div>
  <section id="item">
    <div class="prompt"><div class="lbl">Text description</div><div id="prompt"></div></div>
    <div class="clips" id="clips"></div>
    <div id="qs"></div>
  </section>
  <nav>
    <button id="prev">&larr; Previous</button>
    <button id="next">Next &rarr;</button>
    <span style="flex:1"></span>
    <button id="submit" class="primary">Submit answers</button>
    <button id="reset">Reset</button>
  </nav>
  <div id="msg"></div>
  <section id="exp" style="display:none">
    <h2>Thank you</h2>
    <p>Your answers are complete. Download the file below and send it to the experimenter. You can export it again at any time.</p>
    <button id="dl-json" class="primary">Download JSON</button>
    <button id="dl-csv">Download CSV</button>
    <button id="edit">Edit answers</button>
  </section>
</main>
<script id="qdata" type="application/json">/*__QDATA__*/null</script>
<script>
"use strict";
const Q = JSON.parse(document.getElementById("qdata").textContent);
const POS = Q.positions, DIMS = Q.dimensions, N = Q.questions.length;
const KEY = "expr4_blind_" + Q.version, RKEY = "expr4_respondent_id";
function newId() { const a = new Uint8Array(6); (window.crypto || window.msCrypto).getRandomValues(a);
  return "r-" + Array.from(a, b => b.toString(16).padStart(2, "0")).join(""); }
function load() { try { return JSON.parse(localStorage.getItem(KEY)) || null; } catch (e) { return null; } }
let rid = localStorage.getItem(RKEY); if (!rid) { rid = newId(); localStorage.setItem(RKEY, rid); }
let S = load() || { respondent_id: rid, idx: 0, answers: {}, submitted_at: null };
if (S.respondent_id !== rid) S.respondent_id = rid;
function save() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) {} }
const $ = id => document.getElementById(id);
function answered(qid) { const a = S.answers[qid] || {}; return DIMS.filter(d => POS.includes(a[d.id])).length; }
function complete() { return Q.questions.every(q => answered(q.id) === DIMS.length); }
function total() { return Q.questions.reduce((s, q) => s + answered(q.id), 0); }
function msg(t, cls) { const m = $("msg"); m.textContent = t || ""; m.className = t ? cls : ""; }
function pauseOthers(cur) { document.querySelectorAll("audio").forEach(a => { if (a !== cur) a.pause(); }); }
function render() {
  const q = Q.questions[S.idx];
  $("rid").textContent = S.respondent_id;
  $("prompt").textContent = q.prompt;
  const clips = $("clips"); clips.textContent = "";
  POS.forEach(p => {
    const c = document.createElement("div"); c.className = "clip";
    const h = document.createElement("h3"); h.textContent = "Audio " + p; c.appendChild(h);
    const au = document.createElement("audio"); au.controls = true; au.preload = "auto"; au.src = q.audio[p];
    au.addEventListener("play", () => pauseOthers(au)); c.appendChild(au);
    const b = document.createElement("button"); b.textContent = "Replay from start"; b.style.marginTop = "6px";
    b.addEventListener("click", () => { au.currentTime = 0; au.play(); }); c.appendChild(b);
    clips.appendChild(c);
  });
  const qs = $("qs"); qs.textContent = "";
  DIMS.forEach(d => {
    const f = document.createElement("fieldset"); f.dataset.dim = d;
    const l = document.createElement("legend"); l.textContent = d.text; f.appendChild(l);
    POS.forEach(p => {
      const lab = document.createElement("label"); lab.className = "opt";
      const r = document.createElement("input"); r.type = "radio"; r.name = q.id + "_" + d.id; r.value = p;
      r.checked = (S.answers[q.id] || {})[d.id] === p;
      r.addEventListener("change", () => { (S.answers[q.id] = S.answers[q.id] || {})[d.id] = p; f.classList.remove("missing"); save(); progress(); });
      lab.appendChild(r); lab.appendChild(document.createTextNode(" Audio " + p)); f.appendChild(lab);
    });
    qs.appendChild(f);
  });
  $("prev").disabled = S.idx === 0; $("next").disabled = S.idx === N - 1;
  progress(); save();
}
function progress() {
  const done = Q.questions.filter(q => answered(q.id) === DIMS.length).length;
  $("fill").style.width = (100 * total() / (N * DIMS.length)) + "%";
  $("status").textContent = "Item " + (S.idx + 1) + " of " + N + " • " + done + " items fully answered • " + total() + " of " + (N * DIMS.length) + " answers";
  const dots = $("dots"); dots.textContent = "";
  Q.questions.forEach((q, i) => {
    const b = document.createElement("button"); b.className = "dot" + (answered(q.id) === DIMS.length ? " done" : "") + (i === S.idx ? " cur" : "");
    b.textContent = i + 1; b.title = "Go to item " + (i + 1); b.addEventListener("click", () => go(i)); dots.appendChild(b);
  });
}
function go(i) { pauseOthers(null); S.idx = Math.max(0, Math.min(N - 1, i)); msg(""); render(); window.scrollTo(0, 0); }
function missing() { const out = []; Q.questions.forEach((q, i) => DIMS.forEach(d => { if (!POS.includes((S.answers[q.id] || {})[d.id])) out.push([i, q.id, d.id]); })); return out; }
function payload() {
  const answers = {}; Q.questions.forEach(q => { answers[q.id] = {}; DIMS.forEach(d => { answers[q.id][d.id] = S.answers[q.id][d.id]; }); });
  return { schema: "expr4-blind-responses-v1", version: Q.version, respondent_id: S.respondent_id, submitted_at: S.submitted_at, n_questions: N, answers: answers };
}
function csvText() {
  const p = payload(), rows = [["respondent_id", "version", "submitted_at", "question_id"].concat(DIMS.map(d => d.id)).join(",")];
  Q.questions.forEach(q => rows.push([p.respondent_id, p.version, p.submitted_at, q.id].concat(DIMS.map(d => p.answers[q.id][d.id])).join(",")));
  return rows.join("\n") + "\n";
}
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type: type })), a = document.createElement("a");
  a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 2000);
}
$("prev").onclick = () => go(S.idx - 1);
$("next").onclick = () => go(S.idx + 1);
$("submit").onclick = () => {
  const m = missing();
  if (m.length) {
    const items = Array.from(new Set(m.map(x => x[0] + 1)));
    msg("Not complete: " + m.length + " question(s) unanswered in item(s) " + items.join(", ") + ". Please answer every question before submitting.", "err");
    go(m[0][0]); document.querySelectorAll("fieldset").forEach(f => { if (m.some(x => x[0] === S.idx && x[2] === f.dataset.dim)) f.classList.add("missing"); });
    msg("Not complete: " + m.length + " question(s) unanswered in item(s) " + items.join(", ") + ". Please answer every question before submitting.", "err");
    return;
  }
  S.submitted_at = new Date().toISOString(); save(); msg("All " + N * DIMS.length + " answers recorded.", "ok"); $("exp").style.display = "block";
  $("exp").scrollIntoView();
};
$("dl-json").onclick = () => download("expr4_responses_" + S.respondent_id + ".json", JSON.stringify(payload(), null, 2) + "\n", "application/json");
$("dl-csv").onclick = () => download("expr4_responses_" + S.respondent_id + ".csv", csvText(), "text/csv");
$("edit").onclick = () => { S.submitted_at = null; save(); $("exp").style.display = "none"; msg(""); };
$("reset").onclick = () => { if (confirm("Delete all of your answers on this device and start over?")) { S = { respondent_id: rid, idx: 0, answers: {}, submitted_at: null }; save(); $("exp").style.display = "none"; msg(""); render(); } };
if (S.submitted_at && complete()) $("exp").style.display = "block";
render();
</script>
</body>
</html>
"""


def render_html(qjson: dict) -> str:
    data = json.dumps(qjson, ensure_ascii=False).replace("</", "<\\/")
    return HTML.replace("/*__QDATA__*/null", data)


# ----------------------------------------------------------------------------------------------------------------------
# human_eval
# ----------------------------------------------------------------------------------------------------------------------
RID_RE = re.compile(r"^[A-Za-z0-9._-]{3,64}$")


def _parse_file(path: Path):
    """-> list of (respondent_id, version, submitted_at, answers{qid:{dim:choice}}, error|None)."""
    out = []
    try:
        if path.suffix.lower() == ".json":
            o = json.loads(path.read_text(encoding="utf-8"))
            objs = o if isinstance(o, list) else [o]
            for x in objs:
                if not isinstance(x, dict) or x.get("schema") != SCHEMA:
                    out.append((None, None, None, {}, "unknown schema"))
                else:
                    out.append((x.get("respondent_id"), x.get("version"), x.get("submitted_at"), x.get("answers"), None))
        elif path.suffix.lower() == ".csv":
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            grp: dict[str, list[dict]] = {}
            for r in rows:
                grp.setdefault(r.get("respondent_id") or "", []).append(r)
            if not rows:
                out.append((None, None, None, {}, "empty csv"))
            for rid, rs in grp.items():
                ans, vers = {}, {r.get("version") for r in rs}
                bad = None
                for r in rs:
                    if r.get("question_id") in ans:
                        bad = "repeated question rows"
                    ans[r.get("question_id")] = {d: r.get(d) for d in DIMS}
                out.append((rid, vers.pop() if len(vers) == 1 else None, rs[0].get("submitted_at"), ans,
                            bad or (None if len(vers) == 0 else "mixed versions")))
        else:
            out.append((None, None, None, {}, "unsupported file type"))
    except (OSError, ValueError) as e:
        out.append((None, None, None, {}, f"unreadable ({type(e).__name__})"))
    return out


def validate_response(rid, ver, answers, qjson) -> str | None:
    qids = [q["id"] for q in qjson["questions"]]
    if not isinstance(rid, str) or not RID_RE.match(rid):
        return "missing or malformed respondent_id"
    if ver != qjson["version"]:
        return f"version mismatch ({ver!r} != {qjson['version']!r})"
    if not isinstance(answers, dict):
        return "answers missing"
    unknown = sorted(set(answers) - set(qids))
    if unknown:
        return f"unknown question ids {unknown[:3]}"
    miss = [q for q in qids if q not in answers]
    if miss:
        return f"incomplete: {len(miss)} questions missing ({miss[:3]})"
    for q in qids:
        a = answers[q]
        if not isinstance(a, dict):
            return f"{q}: malformed"
        extra = set(a) - set(DIMS)
        if extra:
            return f"{q}: unknown dimensions {sorted(extra)}"
        for dname in DIMS:
            if a.get(dname) not in POS:
                return f"incomplete or invalid vote at {q}/{dname}"
    return None


def human_eval(cfg: dict) -> dict:
    """Import all response files, validate, drop duplicates, unblind, tabulate.  Only real responses are ever counted."""
    ec = C.eval_cfg(cfg)
    hc = ec["human"]
    d = bt_dirs(cfg)
    qjson = json.loads((d["public"] / "questions.json").read_text(encoding="utf-8"))
    mapping = C.read_csv(d["private"] / "answer_mapping.csv")
    key = {(m["question_id"], m["position"]): m["model"] for m in mapping}
    models = C.model_keys(ec)
    files = sorted(p for p in d["responses"].glob("*") if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in (".json", ".csv"))
    accepted, rejected, dupes = [], [], []
    seen_rid: dict[str, str] = {}
    seen_hash: dict[str, str] = {}
    cand = []
    for f in files:
        for rid, ver, ts, ans, err in _parse_file(f):
            cand.append((str(ts or ""), f.name, rid, ver, ans, err))
    cand.sort(key=lambda t: (t[0], t[1]))  # earliest submission first; ties by file name
    for ts, fname, rid, ver, ans, err in cand:
        err = err or validate_response(rid, ver, ans, qjson)
        if err:
            rejected.append({"file": fname, "respondent_id": rid if isinstance(rid, str) else None, "reason": err})
            continue
        h = hashlib.sha256(json.dumps(ans, sort_keys=True).encode()).hexdigest()
        if rid in seen_rid:
            dupes.append({"file": fname, "respondent_id": rid, "reason": "same respondent_id as " + seen_rid[rid]})
            continue
        if h in seen_hash:
            dupes.append({"file": fname, "respondent_id": rid, "reason": "identical answers to " + seen_hash[h]})
            continue
        seen_rid[rid], seen_hash[h] = fname, fname
        accepted.append({"respondent_id": rid, "file": fname, "answers": ans, "submitted_at": ts})
    nq = len(qjson["questions"])
    report = {"files_read": [p.name for p in files], "n_files": len(files), "n_accepted": len(accepted),
              "rejected": rejected, "duplicates_dropped": dupes, "questionnaire_version": qjson["version"]}
    C.write_json(d["base"] / "human_validation.json", report)
    summary = {"schema": "expr4-human-summary-v1", "state": "PENDING", "n_respondents": 0, "chance": hc["chance"],
               "questionnaire_version": qjson["version"], "n_questions": nq, "dimensions": {}, "models": models}
    if accepted:
        rng = np.random.default_rng(int(ec["bootstrap"]["seed"]))
        n = len(accepted)
        summary.update({"state": "RESULTS", "n_respondents": n})
        for dim in DIMS:
            # votes[r, m] = number of questions respondent r gave to model m
            votes = np.zeros((n, len(models)), np.int64)
            pos_share = np.zeros(len(POS))
            for ri, a in enumerate(accepted):
                for q in qjson["questions"]:
                    ch = a["answers"][q["id"]][dim]
                    votes[ri, models.index(key[(q["id"], ch)])] += 1
                    pos_share[POS.index(ch)] += 1
            tot = votes.sum()
            bidx = rng.integers(0, n, (int(hc["bootstrap_n"]), n))
            bs = votes[bidx].sum(1) / votes[bidx].sum((1, 2))[:, None] if n > 1 else None
            per_model = {}
            for mi, m in enumerate(models):
                pct = float(votes[:, mi].sum() / tot)
                ci = [float(np.quantile(bs[:, mi], .025)), float(np.quantile(bs[:, mi], .975))] if bs is not None else [None, None]
                per_model[m] = {"label": ec["models"][m]["label"], "votes": int(votes[:, mi].sum()), "valid_votes": int(tot), "percent": 100 * pct,
                                "cluster_bootstrap_ci95_percent": [None if c is None else 100 * c for c in ci],
                                "ci_excludes_chance": (None if ci[0] is None else bool(not (ci[0] <= hc["chance"] <= ci[1])))}
            summary["dimensions"][dim] = {"question": ec["blind"]["questions"][dim], "valid_votes": int(tot), "models": per_model,
                                          "position_share_percent": {p: 100 * float(s / tot) for p, s in zip(POS, pos_share)}}
        summary["warning"] = (f"fewer than {hc['min_respondents_warn']} respondents: descriptive only" if n < hc["min_respondents_warn"] else None)
        summary["respondent_ids_hash"] = hashlib.sha256(",".join(sorted(a["respondent_id"] for a in accepted)).encode()).hexdigest()[:12]
    C.write_json(d["base"] / "human_summary.json", summary)
    try:
        import plot
        plot.make_table2(cfg)
    except ImportError:  # plot.py not available: the JSON above is the authoritative output
        pass
    return summary


def _main(argv=None):
    ap = argparse.ArgumentParser(description="Expr4 blind test (normally started through run.py)")
    ap.add_argument("cmd", choices=["build", "human_eval", "verify"])
    ap.add_argument("--root")
    a = ap.parse_args(argv)
    cfg = C.load_cfg_cli(a.root)
    res = {"build": build, "human_eval": human_eval, "verify": verify_build}[a.cmd](cfg)
    print(json.dumps(C.clean_json(res), indent=2)[:4000])


if __name__ == "__main__":
    _main()
