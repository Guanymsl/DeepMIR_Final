"""Build weighted_projection.diff and reward_time_weights_v2.diff (stacked) against the vendor copy of
tnft/credit.py, then check them with `git apply --check` / `git apply` in a temporary directory (never
the real repo) and run the patched credit.py against the standalone modules.

Run: python check_diffs.py   (CPU only; prints PASS/FAIL, exits 1 on failure)
"""
import difflib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
VENDOR = HERE.parent / "vendor" / "credit_codex_worktree.py"
TARGET = "tnft/credit.py"
FAILS = []


def check(name, ok, detail=""):
    if not ok:
        FAILS.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def block(path, tag):
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    start, end = f"# >>> {tag}\n", f"# <<< {tag}\n"
    return text[text.index(start):text.index(end) + len(end)]


def unified(old, new):
    lines = difflib.unified_diff(old.splitlines(True), new.splitlines(True), f"a/{TARGET}", f"b/{TARGET}", n=3)
    return f"diff --git a/{TARGET} b/{TARGET}\n" + "".join(lines)


def main():
    for p in HERE.glob("*.py"):  # the repo uses LF line endings
        raw = p.read_bytes()
        if b"\r\n" in raw:
            p.write_bytes(raw.replace(b"\r\n", b"\n"))
    base = VENDOR.read_text(encoding="utf-8")
    step1 = base + block(HERE / "weighted_projection.py", "P3 weighted")
    step2 = step1 + block(HERE / "reward_time_weights_v2.py", "P3 time weights")
    d1, d2 = unified(base, step1), unified(step1, step2)
    (HERE / "weighted_projection.diff").write_bytes(d1.encode())
    (HERE / "reward_time_weights_v2.diff").write_bytes(d2.encode())
    removed = [ln for d in (d1, d2) for ln in d.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    check("diffs only add lines (no existing branch modified)", not removed, f"{len(removed)} removed lines")

    tmp = Path(tempfile.mkdtemp(prefix="p3diff_"))
    try:
        (tmp / "tnft").mkdir()
        shutil.copy(VENDOR, tmp / TARGET)
        run = lambda *a: subprocess.run(["git", "apply", *a], cwd=tmp, capture_output=True, text=True)  # noqa: E731
        r = run("--check", str(HERE / "weighted_projection.diff"))
        check("git apply --check weighted_projection.diff on a vendor copy", r.returncode == 0, r.stderr.strip())
        r = run("--check", str(HERE / "reward_time_weights_v2.diff"))
        check("reward_time_weights_v2.diff alone does not apply (stacked on the first)", r.returncode != 0)
        r = run(str(HERE / "weighted_projection.diff"))
        check("git apply weighted_projection.diff", r.returncode == 0, r.stderr.strip())
        r = run("--check", str(HERE / "reward_time_weights_v2.diff"))
        check("git apply --check reward_time_weights_v2.diff after the first", r.returncode == 0, r.stderr.strip())
        r = run(str(HERE / "reward_time_weights_v2.diff"))
        check("git apply reward_time_weights_v2.diff", r.returncode == 0, r.stderr.strip())
        patched = (tmp / TARGET).read_text(encoding="utf-8")
        check("patched file == vendor + both blocks", patched == step2)
        check("patched file starts with the unchanged vendor file", patched.startswith(base))

        spec = importlib.util.spec_from_file_location("credit_patched", tmp / TARGET)
        P = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(P)
        sys.path.insert(0, str(HERE))
        import reward_time_weights_v2 as RT
        import weighted_projection as WP
        import credit_codex_worktree as V
        worst = 0.
        for seed in range(30):
            g = torch.Generator().manual_seed(seed)
            G, T = (4, 30) if seed % 2 else (8, 5)
            r = torch.randn(G, T, generator=g, dtype=torch.float64)
            mask = torch.rand(G, T, generator=g) < 0.8
            mask[:, 0] = True
            mass = 0.2 + torch.rand(G, T, generator=g, dtype=torch.float64)
            v = torch.rand(T, generator=g, dtype=torch.float64) + 0.1
            for norm in ("global", "position", "position_shape"):
                a, _ = P.credit_weights_weighted(r, mask=mask, mass=mass, normalization=norm)
                b, _ = WP.credit_weights_weighted(r, mask=mask, mass=mass, normalization=norm)
                worst = max(worst, float((a - b).abs().max()))
            a, _ = P.credit_weights_time_weighted(r, v, mask=mask, mass=mass, mapping="box")
            b, _ = RT.credit_weights_time_weighted(r, v, mask=mask, mass=mass, mapping="box")
            worst = max(worst, float((a - b).abs().max()))
            for kw in ({"method": "double_centered"}, {"method": "double_centered", "normalization": "position"},
                       {"method": "clip_centered", "mapping": "projection"}):
                a, _ = P.credit_weights(r, mask=mask, mass=mass, **kw)
                b, _ = V.credit_weights(r, mask=mask, mass=mass, **kw)
                worst = max(worst, float((a - b).abs().max()))
        check("patched credit.py: new functions == standalone modules, old credit_weights bit-identical",
              worst == 0., f"max diff {worst:.1e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAIL'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
