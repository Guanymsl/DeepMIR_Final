"""Analyse the blind A/B listening test (hosting and collection: notes/listening_setup.md). numpy only, CPU.

Usage:
  python scripts/listen_analysis.py --key listen/pilot/key.json --out listen/pilot/analysis listen/pilot/responses/*.json
  python scripts/listen_analysis.py --key listen/pilot/key.json --out listen/pilot/analysis answers.csv   # sheet export
Answers can be downloaded answer files and/or CSV exports of the collection sheet (UTF-8, or cp950 as Excel on
a Traditional Chinese Windows saves it); malformed or other-version sessions are skipped with a note. A path
that does not exist is an error (a typo would otherwise drop data silently).

Score of one answer, from LCv2's side: 1 = LCv2 preferred, 0.5 = tie ("差不多"), 0 = the other preferred.
Primary estimate per comparison: mean score over first presentations (repeats excluded), training seeds
weighted equally, 95 % CI from a two-way (listener x prompt) pigeonhole bootstrap, so repeated answers
of one listener and repeated use of one prompt are not treated as independent. Every training seed is
also reported alone: votes do not replace training runs (3 runs per method).
Pilot diagnostics: time per trial, tie rate, A/B position bias, repeat consistency, listener agreement,
and variance components (listener, trial, residual) with the predicted CI half-width of formal designs.
"""
from __future__ import annotations

import argparse, csv, glob, io, json, os

import numpy as np

COMPARISONS = ("primary", "secondary")
LABEL = {"primary": "LCv2 vs DDPO", "secondary": "LCv2 vs BC"}


BAD_JSON = (KeyError, TypeError, ValueError, RecursionError)  # RecursionError: absurdly nested input


def _parse(text):
    try:
        return json.loads(text)
    except BAD_JSON:
        return None


def _read_text(p):
    raw = open(p, "rb").read()
    for enc in ("utf-8-sig", "cp950"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return None


def read_responses(paths):
    """-> [(name, parsed session or None)] from answer files (.json, one session each) and CSV exports of the
    collection sheet (.csv, one session per row in column 'json'; see listen_collect.gs)."""
    csv.field_size_limit(10 ** 8)
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"no such answer file: {missing[:5]}")
    out = []
    for p in sorted(paths):
        text = _read_text(p)
        if p.lower().endswith(".csv"):
            if text is None:
                out.append((f"{os.path.basename(p)}:undecodable", None))
                continue
            try:
                rows = list(csv.DictReader(io.StringIO(text, newline="")))
            except csv.Error:
                out.append((f"{os.path.basename(p)}:broken csv", None))
                continue
            for i, row in enumerate(rows):
                out.append((f"{os.path.basename(p)}:row{i + 2}", _parse(row.get("json")) if isinstance(row.get("json"), str) else None))
        else:
            out.append((os.path.basename(p), None if text is None else _parse(text)))
    return out


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x)


def problem(s, key):
    """None for a session the page could have produced, else what is wrong (the endpoint is public: anything
    can arrive). Every answer names a trial of the session's block, once, with that trial's two clips, a valid
    choice and numeric timing; each clip was heard for at least the key's min_listen_s (the page enforces it),
    and the answer time is not shorter than the two clips' played time (one plays at a time, at speed 1)."""
    try:
        if not (isinstance(s, dict) and isinstance(s["code"], str) and isinstance(s["started"], str)
                and isinstance(s["responses"], list) and isinstance(s.get("submission_id", ""), str)
                and s.get("block", 1) in {t["block"] for t in key["trials"].values()}):
            return "malformed session"
        need = key.get("min_listen_s")
        seen = set()
        for r in s["responses"]:
            t = key["trials"][r["trial"]]
            if r["trial"] in seen or t["block"] != s.get("block", 1) \
                    or {r["shown_a"], r["shown_b"]} != {t["lc_clip"], t["other_clip"]} or r["choice"] not in ("a", "b", "tie") \
                    or not all(_num(r[k]) for k in ("rt_s", "heard_a_s", "heard_b_s", "position")):
                return "malformed answers"
            seen.add(r["trial"])
            if need is not None and min(r["heard_a_s"], r["heard_b_s"]) < need - 0.15:
                return f"answer {r['trial']} heard {min(r['heard_a_s'], r['heard_b_s'])} s < {need} s"
            if r["rt_s"] * 1.05 + 1.0 < r["heard_a_s"] + r["heard_b_s"]:
                return f"answer {r['trial']} took {r['rt_s']} s but played {r['heard_a_s'] + r['heard_b_s']:.1f} s"
        return None
    except (KeyError, TypeError):
        return "malformed answers"


def load_sessions(paths, key, min_frac=0.9, allow_codes=None, keep_same_code=False):
    """-> (sessions kept, notes). One session per submission (a resent or re-downloaded copy counts once:
    same submission_id, or same code and start time for files without one). One session per code and block:
    a code is a person (a personal link opened twice, or the test redone), so a later complete session with
    the same code and block is excluded with a note. With keep_same_code, it is kept as code#2, code#3 ...
    (for codes listeners typed themselves, where two people may pick the same one). Sessions of one code in
    different blocks are one listener. With allow_codes (a set), other codes are skipped."""
    n_main = {}
    for t in key["trials"].values():
        if not t["repeat_of"]:
            n_main[t["block"]] = n_main.get(t["block"], 0) + 1
    notes, kept, seen = [], [], set()
    for name, s in read_responses(paths):
        if not isinstance(s, dict) or s.get("version") != key["version"]:
            notes.append(f"skip {name}: version {s.get('version') if isinstance(s, dict) else None} != key {key['version']}")
            continue
        why = problem(s, key)
        if why:
            notes.append(f"skip {name}: {why}")
            continue
        if allow_codes is not None and s["code"] not in allow_codes:
            notes.append(f"skip {name}: code {s['code']} not in the allowed list")
            continue
        sid = s.get("submission_id") or f"{s['code']}|{s['started']}"
        if sid in seen:
            notes.append(f"exclude resubmitted copy of {s['code']} ({sid})")
            continue
        seen.add(sid)
        nb = n_main[s.get("block", 1)]
        answered = sum(1 for r in s["responses"] if not key["trials"][r["trial"]]["repeat_of"])
        if answered < min_frac * nb:
            notes.append(f"exclude {s['code']}: answered {answered}/{nb} main trials (< {min_frac:.0%})")
            continue
        kept.append(s)
    kept.sort(key=lambda s: (s["code"], s.get("block", 1), s["started"]))
    count, out = {}, []
    for s in kept:
        g = (s["code"], s.get("block", 1))
        count[g] = count.get(g, 0) + 1
        if count[g] > 1 and not keep_same_code:
            notes.append(f"exclude later session of code {s['code']} block {g[1]} started {s['started'][:40]}: "
                         f"same code as an earlier complete one (counted once; --keep-same-code keeps both)")
            continue
        s["_label"] = s["code"] if count[g] == 1 else f"{s['code']}#{count[g]}"
        out.append(s)
    for (c, b), n in sorted(count.items()):
        if n > 1 and keep_same_code:
            notes.append(f"code {c} block {b} has {n} separate sessions (kept as {c}, {c}#2, ...): check whether one person did it twice")
    return out, notes


def label(s):
    return s.get("_label", s["code"])


def rows_of(sessions, key):
    """Flatten to one dict per answer with the LCv2-side score. li numbers listeners (labels): the sessions of
    one code in different blocks are one listener, i.e. one cluster in the bootstrap."""
    rows, lid = [], {}
    for s in sessions:
        li = lid.setdefault(label(s), len(lid))
        for r in s["responses"]:
            t = key["trials"][r["trial"]]
            shown = {"a": r["shown_a"], "b": r["shown_b"]}
            if {shown["a"], shown["b"]} != {t["lc_clip"], t["other_clip"]}:
                raise ValueError(f"{label(s)} {r['trial']}: shown clips do not match the key")
            lc_side = "a" if shown["a"] == t["lc_clip"] else "b"
            score = 0.5 if r["choice"] == "tie" else float(r["choice"] == lc_side)
            rows.append(dict(listener=label(s), li=li, trial=r["trial"], orig=t["repeat_of"] or r["trial"],
                             repeat=bool(t["repeat_of"]), comparison=t["comparison"], train_seed=t["train_seed"],
                             pi=t["pi"], k=t["k"], lc_side=lc_side, choice=r["choice"], score=score,
                             rt_s=r["rt_s"], position=r["position"]))
    return rows


def pigeonhole_ci(scores, li, pi, seeds, n_boot=10000, rng=None):
    """Mean score (training seeds weighted equally) and 95 % percentile CI, resampling listeners and
    prompts independently (each row weighted by the product of its listener and prompt multiplicities)."""
    rng = rng or np.random.default_rng(0)
    scores, li, pi, seeds = map(np.asarray, (scores, li, pi, seeds))
    ul, ul_idx = np.unique(li, return_inverse=True)
    up, up_idx = np.unique(pi, return_inverse=True)
    us = np.unique(seeds)

    def est(w):
        m = []
        for s in us:
            ws = w[..., seeds == s]
            m.append((ws * scores[seeds == s]).sum(-1) / np.maximum(ws.sum(-1), 1e-12))
        return np.mean(m, 0)

    point = float(est(np.ones(len(scores))))
    if len(ul) < 2 or len(up) < 2:
        return point, float("nan"), float("nan")
    wl = rng.multinomial(len(ul), np.full(len(ul), 1 / len(ul)), size=n_boot)
    wp = rng.multinomial(len(up), np.full(len(up), 1 / len(up)), size=n_boot)
    w = wl[:, ul_idx] * wp[:, up_idx]
    ok = np.all([w[:, seeds == s].sum(1) > 0 for s in us], 0)  # a draw that drops a whole seed is skipped
    b = est(w[ok])
    return point, float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fleiss_kappa(table):
    """table: (items, categories) counts with the same number of raters per item."""
    t = np.asarray(table, float)
    n = t.sum(1)
    if len(t) < 2 or np.any(n != n[0]) or n[0] < 2:
        return float("nan")
    n = n[0]
    p_j = t.sum(0) / t.sum()
    p_i = ((t * t).sum(1) - n) / (n * (n - 1))
    pe = (p_j ** 2).sum()
    return float((p_i.mean() - pe) / (1 - pe)) if pe < 1 else float("nan")


def variance_components(rows):
    """Two-way ANOVA without replication on a complete listener x trial table of scores (method of
    moments, negative estimates set to 0). -> dict(listener, trial, residual) or None if incomplete."""
    L = sorted({r["li"] for r in rows})
    T = sorted({r["trial"] for r in rows})
    if len(L) < 2 or len(T) < 2:
        return None
    y = np.full((len(L), len(T)), np.nan)
    for r in rows:
        y[L.index(r["li"]), T.index(r["trial"])] = r["score"]
    if np.isnan(y).any():
        return None
    nl, nt = y.shape
    g = y.mean()
    ms_l = nt * ((y.mean(1) - g) ** 2).sum() / (nl - 1)
    ms_t = nl * ((y.mean(0) - g) ** 2).sum() / (nt - 1)
    e = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + g
    ms_e = (e ** 2).sum() / ((nl - 1) * (nt - 1))
    return dict(listener=max((ms_l - ms_e) / nt, 0.0), trial=max((ms_t - ms_e) / nl, 0.0), residual=ms_e)


def design_halfwidth(vc, blocks, listeners_per_block, items_per_block):
    """Approximate 95 % CI half-width of the mean score for a design where every listener of a block
    rates all of that block's items of one comparison (normal approximation)."""
    var = (vc["listener"] / listeners_per_block + vc["trial"] / items_per_block
           + vc["residual"] / (listeners_per_block * items_per_block)) / blocks
    return 1.96 * float(np.sqrt(var))


def summarise(rows, n_boot, rng):
    main = [r for r in rows if not r["repeat"]]
    out = {}
    for c in COMPARISONS:
        R = [r for r in main if r["comparison"] == c]
        if not R:
            continue
        d = dict(n=len(R), listeners=len({r["li"] for r in R}), prompts=len({r["pi"] for r in R}))
        sc = np.array([r["score"] for r in R])
        d["win"], d["tie"], d["loss"] = int((sc == 1).sum()), int((sc == 0.5).sum()), int((sc == 0).sum())
        d["score"], d["lo"], d["hi"] = pigeonhole_ci(sc, [r["li"] for r in R], [r["pi"] for r in R],
                                                     [r["train_seed"] for r in R], n_boot, rng)
        nt = [r for r in R if r["score"] != 0.5]
        if nt:
            d["win_rate_no_ties"], d["nt_lo"], d["nt_hi"] = pigeonhole_ci(
                [r["score"] for r in nt], [r["li"] for r in nt], [r["pi"] for r in nt], [r["train_seed"] for r in nt], n_boot, rng)
        d["by_seed"] = {}
        for s in sorted({r["train_seed"] for r in R}):
            Rs = [r for r in R if r["train_seed"] == s]
            ss = np.array([r["score"] for r in Rs])
            m, lo, hi = pigeonhole_ci(ss, [r["li"] for r in Rs], [r["pi"] for r in Rs], [s] * len(Rs), n_boot, rng)
            d["by_seed"][s] = dict(n=len(Rs), win=int((ss == 1).sum()), tie=int((ss == 0.5).sum()), loss=int((ss == 0).sum()),
                                   score=m, lo=lo, hi=hi)
        d["vc"] = variance_components(R)
        out[c] = d
    return out


def diagnostics(rows, sessions, key):
    main = [r for r in rows if not r["repeat"]]
    rt = np.array([r["rt_s"] for r in rows])
    d = dict(listeners=len({label(s) for s in sessions}), answers=len(rows), rt_median_s=float(np.median(rt)) if len(rt) else float("nan"),
             rt_q1_s=float(np.percentile(rt, 25)) if len(rt) else float("nan"),
             rt_q3_s=float(np.percentile(rt, 75)) if len(rt) else float("nan"))
    multi = len({s.get("block", 1) for s in sessions}) > 1
    d["session_min"] = {(f"{label(s)} b{s.get('block', 1)}" if multi else label(s)): round(sum(r["rt_s"] for r in s["responses"]) / 60, 1)
                        for s in sessions}
    d["tie_rate"] = float(np.mean([r["choice"] == "tie" for r in main])) if main else float("nan")
    nt = [r for r in rows if r["choice"] != "tie"]
    d["chose_a_rate"] = float(np.mean([r["choice"] == "a" for r in nt])) if nt else float("nan")
    d["n_non_tie"] = len(nt)
    # repeat consistency: same preferred clip (or tie both times) on the original and its repeat
    pairs = []
    for r in rows:
        if r["repeat"]:
            o = [x for x in rows if x["li"] == r["li"] and x["trial"] == r["orig"]]
            if o:
                pairs.append(o[0]["score"] == r["score"])
    d["repeat_pairs"], d["repeat_agree"] = len(pairs), (float(np.mean(pairs)) if pairs else float("nan"))
    # agreement across listeners on the main trials (LCv2 / tie / other), only trials everyone answered
    nl = len(sessions)
    tab = []
    for t in sorted({r["trial"] for r in main}):
        sc = [r["score"] for r in main if r["trial"] == t]
        if len(sc) == nl:
            tab.append([sc.count(1.0), sc.count(0.5), sc.count(0.0)])
    d["fleiss_kappa"] = fleiss_kappa(tab) if tab else float("nan")
    d["per_listener"] = {}
    for s in sessions:
        R = [r for r in main if r["listener"] == label(s)]
        d["per_listener"][label(s)] = dict(device=s.get("device"), background=s.get("background"), n=len(R),
                                            score=float(np.mean([r["score"] for r in R])) if R else float("nan"),
                                            tie_rate=float(np.mean([r["choice"] == "tie" for r in R])) if R else float("nan"),
                                            rt_median_s=float(np.median([r["rt_s"] for r in R])) if R else float("nan"))
    return d


def fmt_ci(m, lo, hi):
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]" if not np.isnan(lo) else f"{m:.3f} [n/a]"


def report(summary, diag, notes, key):
    L = [f"# 聽測分析({key['stage']},version {key['version']})", ""]
    L += ["分數是 LCv2 那一邊的：選 LCv2 = 1,差不多 = 0.5,選另一邊 = 0。0.5 代表沒有偏好。",
          "區間是 95% 的 listener × prompt 雙向 bootstrap(重複題不計)。各 seed 等權平均。", ""]
    L += ["| 比較 | 票數 | 聽者 | prompt | 勝 / 平 / 負 | 分數 [95% CI] | 不計平手的勝率 [95% CI] |", "|---|---|---|---|---|---|---|"]
    for c, d in summary.items():
        nt = fmt_ci(d["win_rate_no_ties"], d["nt_lo"], d["nt_hi"]) if "win_rate_no_ties" in d else "n/a"
        L.append(f"| {LABEL[c]} | {d['n']} | {d['listeners']} | {d['prompts']} | {d['win']} / {d['tie']} / {d['loss']} | "
                 f"{fmt_ci(d['score'], d['lo'], d['hi'])} | {nt} |")
    L += ["", "各訓練 seed 分開(每個 seed 只有一個 run;聽者再多也不能取代更多訓練 run):", "",
          "| 比較 | seed | 票數 | 勝 / 平 / 負 | 分數 [95% CI] |", "|---|---|---|---|---|"]
    for c, d in summary.items():
        for s, e in d["by_seed"].items():
            L.append(f"| {LABEL[c]} | {s} | {e['n']} | {e['win']} / {e['tie']} / {e['loss']} | {fmt_ci(e['score'], e['lo'], e['hi'])} |")
    L += ["", "## pilot 檢查", "",
          f"- 聽者 {diag['listeners']} 人，答案 {diag['answers']} 筆(含重複題)。",
          f"- 每題時間中位數 {diag['rt_median_s']:.0f} 秒(四分位 {diag['rt_q1_s']:.0f}–{diag['rt_q3_s']:.0f})。"
          f"各人總時間(分鐘):{diag['session_min']}。",
          f"- 平手比例 {diag['tie_rate']:.2f}。",
          f"- 位置偏差：不計平手時選 A 的比例 {diag['chose_a_rate']:.2f}(n = {diag['n_non_tie']})。",
          f"- 重複題一致率 {diag['repeat_agree']:.2f}(n = {diag['repeat_pairs']} 對)。",
          f"- 聽者之間的一致性 Fleiss κ = {diag['fleiss_kappa']:.2f}(LCv2 / 平 / 另一邊三類)。", ""]
    L += ["| 聽者 | 裝置 | 背景 | 題數 | 平均分數 | 平手比例 | 每題秒數中位數 |", "|---|---|---|---|---|---|---|"]
    for code, e in diag["per_listener"].items():
        L.append(f"| {code} | {e['device']} | {e['background']} | {e['n']} | {e['score']:.2f} | {e['tie_rate']:.2f} | {e['rt_median_s']:.0f} |")
    L += ["", "## 變異成分與正式聽測的預估區間半寬", ""]
    for c, d in summary.items():
        vc = d["vc"]
        if not vc:
            L.append(f"- {LABEL[c]}:表格不完整(不是每位聽者都答了每一題),無法估計。")
            continue
        L.append(f"- {LABEL[c]}:聽者 {vc['listener']:.4f},題目 {vc['trial']:.4f},殘差 {vc['residual']:.4f}(分數尺度的變異數)。")
        L.append("")
        L.append("  | 區塊數 × 每區塊聽者 × 每區塊題數 | 預估 95% CI 半寬 |")
        L.append("  |---|---|")
        for b, lb, ib in [(1, 15, 9), (1, 20, 9), (2, 15, 9), (2, 20, 9), (3, 15, 9), (2, 15, 12), (3, 20, 12)]:
            L.append(f"  | {b} × {lb} × {ib} | ±{design_halfwidth(vc, b, lb, ib):.3f} |")
        L.append("")
    if notes:
        L += ["## 排除與略過", ""] + [f"- {n}" for n in notes]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--min-frac", type=float, default=0.9, help="drop sessions with fewer main trials answered")
    ap.add_argument("--allow-codes", default=None, help="file with one listener code per line; other codes are skipped")
    ap.add_argument("--keep-same-code", action="store_true",
                    help="keep later sessions that reuse a code (as code#2): only for codes listeners typed themselves")
    ap.add_argument("responses", nargs="+", help="answer .json files and/or .csv exports of the collection sheet")
    a = ap.parse_args()
    key = json.load(open(a.key, encoding="utf-8"))
    paths = [p for x in a.responses for p in (glob.glob(x) or [x])]
    allow = None
    if a.allow_codes:
        allow = {ln.strip() for ln in open(a.allow_codes, encoding="utf-8") if ln.strip()}
    sessions, notes = load_sessions(paths, key, a.min_frac, allow, a.keep_same_code)
    rows = rows_of(sessions, key)
    rng = np.random.default_rng(0)
    summary = summarise(rows, a.boot, rng)
    diag = diagnostics(rows, sessions, key)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(summary=summary, diagnostics=diag, notes=notes), f, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "rows.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = report(summary, diag, notes, key)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
