#!/usr/bin/env python3
"""Tests of g1b_render.py on SYNTHETIC results only. Run: python test_g1b_render.py
If G1B_RENDER_WORK is set and holds SYNTHETIC_*/g1b_result.json files, these are used; otherwise the test makes its own
with g1b_analyze.py (needs numpy) in a temporary folder."""
import contextlib
import copy
import csv
import io
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import g1b_render as R  # noqa: E402

CASES = ("consistent", "above", "below", "flag", "untestable", "notest")


def make_case(name, folder):
    """SYNTHETIC pool and audit CSVs -> g1b_analyze.main -> g1b_result.json."""
    import numpy as np
    import g1b_analyze as g
    tau = np.linspace(0.5, 0.8, 48)
    pr, pc, d = g.simulate(np.random.default_rng(21), tau)
    rng = np.random.default_rng(22)
    share = {"above": 0.7, "below": 1.0}.get(name, 0.9614)          # correlation of regenerated and trunk M3 at t = 0.6
    for l, rr in enumerate((0.75 if share < 1 else 1.0, share, 0.99 if share < 1 else 1.0)):
        d["ode_r"][:, :, l] = rr * d["trunk_r"] + np.sqrt(1 - rr * rr) * tau[:, None] * rng.standard_normal((48, 4))
    if name == "flag":
        d["ode_r"][:, :, 1] *= 1.25
    if name == "untestable":
        d["trunk_r"] = d["trunk_r"] + 0.5
    if name == "notest":
        d["ode_r"][:, :, 1] = pr.mean(1)[:, None]
    folder.mkdir(parents=True, exist_ok=True)
    pool = [dict(prompt_id=f"x_dev_{p:03d}", k=k, model="base", m3=repr(float(pr[p, k])), centroid_hz=repr(float(pc[p, k])))
            for p in range(48) for k in range(32)]
    rows = []

    def add(p, kind, j, t, b, r, c):
        rows.append(dict(prompt_id=f"x_dev_{p:03d}", kind=kind, trunk=j, t_start=t, branch=b, m3=repr(float(r)),
                         centroid_hz=repr(float(c)), silent=0))
    for p, j in itertools.product(range(48), range(4)):
        add(p, "trunk", j, "trunk", "", d["trunk_r"][p, j], d["trunk_c"][p, j])
        for l, t in enumerate(("0.8", "0.6", "0.4")):
            add(p, "ode", j, t, 0, d["ode_r"][p, j, l], d["ode_c"][p, j, l])
        for b in range(2 if j < 2 else 0):
            add(p, "sde", j, "0.6", b, d["sde_r"][p, j, b], d["sde_c"][p, j, b])
    for fn, rr in (("SYNTHETIC_pool.csv", pool), ("SYNTHETIC_g1b.csv", rows)):
        with open(folder / fn, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    with contextlib.redirect_stdout(io.StringIO()):
        rc = g.main(["--pool", str(folder / "SYNTHETIC_pool.csv"), "--g1b", str(folder / "SYNTHETIC_g1b.csv"),
                     "--colmap", str(HERE / "g1b_colmap.json"), "--out", str(folder), "--boot", "400"])
    assert rc == 0, f"g1b_analyze failed on case {name}"
    return folder / "g1b_result.json"


def walk(x, path=()):
    """Independent of the renderer: every scalar leaf."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from walk(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from walk(v, path + (i,))
    else:
        yield path, x


def dict_keys(x, path=()):
    items = x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ()
    for k, v in items:
        if isinstance(x, dict):
            yield path + (k,)
        yield from dict_keys(v, path + (k,))


def at(data, path):
    for k in path:
        data = data[k]
    return data


def ascii_form(s):
    return "".join(c if 32 <= ord(c) < 127 else json.dumps(c)[1:-1] for c in s)


def run(path):
    return subprocess.run([sys.executable, "-B", str(HERE / "g1b_render.py"), str(path)], capture_output=True)


def check(name, path, tmp):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    a, b = run(path), run(path)
    assert a.returncode == 0, f"(a) exit {a.returncode}: {a.stderr.decode()}"
    assert a.stdout == b.stdout and a.stdout, "(e) two runs differ"
    assert a.stdout.isascii() and b"\r" not in a.stdout and a.stdout.endswith(b"\n"), "ASCII / LF"
    text = a.stdout.decode("ascii")
    assert text == R.render(data), "in-process rendering differs from the command line"
    assert text.startswith(R.HEADER + "\n"), "header"
    nf = ns = 0
    for p, v in walk(data):                                         # (b)
        if isinstance(v, float):
            assert any(s in text for s in (f"{v:.4f}", f"{v:.3f}", repr(v))), f"(b) float {p} = {v!r} not in report"
            nf += 1
        elif isinstance(v, str):
            assert ascii_form(v) in text, f"(b) string {p} = {v!r} not in report"
            ns += 1
    changed = 0
    for p, v in walk(data):                                         # (c) every numeric, boolean, null and string leaf
        new = (not v) if isinstance(v, bool) else v + 1 if isinstance(v, (int, float)) else "CHANGED_VALUE"
        d2 = copy.deepcopy(data)
        at(d2, p[:-1])[p[-1]] = new
        assert R.render(d2) != text, f"(c) changing {p} does not change the report"
        changed += 1
    deleted = 0
    for p in dict_keys(data):                                       # (d) every key of the schema is required;
        if p[0] == "constants" and len(p) > 1:                      # the constants block is echoed as it is
            continue
        d2 = copy.deepcopy(data)
        del at(d2, p[:-1])[p[-1]]
        try:
            R.render(d2)
        except R.MissingKey as err:
            assert str(p[-1]) in str(err) or str(err).split()[0] in ".".join(map(str, p)), f"(d) {p}: message {err}"
            deleted += 1
            continue
        raise AssertionError(f"(d) deleting {p} was accepted")
    for p in (("P1", "label"), ("verdict",), ("estimates", "VR|0.6", "ci95")):
        d2 = copy.deepcopy(data)
        del at(d2, p[:-1])[p[-1]]
        bad = Path(tmp) / "SYNTHETIC_deleted.json"
        bad.write_text(json.dumps(d2), encoding="utf-8")
        c = run(bad)
        assert c.returncode != 0 and not c.stdout and str(p[-1]) in c.stderr.decode(), f"(d) command line, {p}"
    d2 = copy.deepcopy(data)                                        # an unknown field must appear under "Other fields"
    d2["zz_new"] = {"x": 123456789, "y": None, "z": []}
    other = R.render(d2).split("## Other fields")[1]
    assert all(s in other for s in ("| zz_new.x | 123456789 |", "| zz_new.y | null |", "| zz_new.z | [] |")), "Other fields"
    assert text.rstrip().endswith("## Other fields\n\nnone"), "unexpected entries under Other fields: " + text.split("## Other fields")[1]
    print(f"PASS {name}: P1 {data['P1']['label']}, P1n {data['P1']['P1n']['label']}, R3_CHECK {data['P1']['R3_CHECK']['label']}; "
          f"{len(text.splitlines())} lines, {nf} floats, {ns} strings, {changed} changes, {deleted} deletions", flush=True)
    return data["P1"]["label"]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = os.environ.get("G1B_RENDER_WORK")
        found = sorted(Path(work).glob("SYNTHETIC_*/g1b_result.json")) if work else []
        if found:
            paths = [(p.parent.name, p) for p in found]
        else:
            paths = [(n, make_case(n, Path(tmp) / f"SYNTHETIC_{n}")) for n in CASES]
        labels, failed = [], 0
        for name, path in paths:
            try:
                labels.append(check(name, path, tmp))
            except AssertionError as err:
                failed += 1
                print(ascii_form(f"FAIL {name}: {err}"), flush=True)
        if not failed and (len(paths) < 3 or len(set(labels)) < 2):
            failed = 1
            print(f"FAIL: need at least 3 results with 2 different primary labels; got {labels}")
    print(f"{failed} RENDER TESTS FAILED" if failed else f"ALL {len(paths)} RENDER TESTS PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
