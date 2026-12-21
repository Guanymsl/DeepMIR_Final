"""Unit tests for eval_std (no model weights needed). python tests/test_eval_std.py"""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval_std"))
tmp = tempfile.mkdtemp()
os.environ["EVAL_GPU_LOCK_DIR"] = tmp
import core, metrics as M  # noqa: E402
from scipy import linalg

rng = np.random.default_rng(0)
# Frechet: eigenvalue trace == scipy sqrtm trace (full rank), identical sets -> 0, isotropic closed form
X, Y = rng.normal(size=(400, 20)), rng.normal(size=(300, 20)) @ rng.normal(size=(20, 20)) * .3 + 1
m1, s1 = M.stats(X); m2, s2 = M.stats(Y)
ref = float((m1 - m2) @ (m1 - m2) + np.trace(s1) + np.trace(s2) - 2 * np.trace(linalg.sqrtm(s1 @ s2).real))
assert abs(M.frechet(m1, s1, m2, s2) - ref) < 1e-6 * max(1, abs(ref)), (M.frechet(m1, s1, m2, s2), ref)
assert abs(M.fd(X, X)) < 1e-8
d = 8; A = rng.normal(size=(200000, d)); B = 2 * rng.normal(size=(200000, d)) + .5
assert abs(M.fd(A, B) - (d * .25 + d * (1 - 2) ** 2)) < .1
# KID is unbiased: mean over replications ~ 0 for equal distributions
ks = [M.kid(rng.normal(size=(40, 16)), rng.normal(size=(40, 16))) for _ in range(300)]
assert abs(np.mean(ks)) < 3 * np.std(ks) / np.sqrt(len(ks))
# sufficient-statistics FD == FD of the concatenated frames
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval_std"))
import report  # noqa: E402
items_a = [rng.normal(size=(30, 6)) for _ in range(5)]; items_b = [rng.normal(size=(25, 6)) + .3 for _ in range(5)]
sa = [(len(x), x.sum(0), x.T @ x) for x in items_a]; sb = [(len(x), x.sum(0), x.T @ x) for x in items_b]
assert abs(report.fd_suff(sa, sb) - M.fd(np.concatenate(items_a), np.concatenate(items_b))) < 1e-9
assert M.sign_flip_p([1., 2., 3.]) == .25 and M.sign_flip_p([1., -1.]) == 1.0
# transforms: length kept, deterministic, intended edits only
x = (0.1 * rng.standard_normal((2, core.N))).astype(np.float32)
for t in core.TRANSFORMS:
    y = core.transform(x, t, "k")
    assert y.shape == x.shape and np.isfinite(y).all(), t
    assert np.array_equal(y, core.transform(x, t, "k")), t
noise = core.transform(x, "white_snr20", "k") - x
assert abs(20 * np.log10(core._rms(x) / core._rms(noise)) - 20) < .01
y = core.transform(x, "silence_tail3", "k"); k = 3 * core.SR
assert not y[:, -k:].any() and np.array_equal(y[:, :-k], x[:, :-k])
assert np.array_equal(core.transform(x, "shift5", "k"), np.roll(x, -5 * core.SR, 1))
assert np.allclose(core.transform(x, "gain_m6", "k") / x, 10 ** (-6 / 20), rtol=1e-5, atol=0)
y = core.transform(x, "white_tail3_m40", "k"); assert abs(20 * np.log10(core._rms(y[:, -k:])) + 40) < .1
assert np.array_equal(core.transform(x, "orig", "k"), x)
# GPU mutex: acquire/release; a foreign owner forces a yield and blocks acquisition
core.LOCKJSON.write_text(json.dumps({"owner": "none"}))
core.gpu_acquire("t", "test", log=lambda m: None, poll=0)
assert core.MUTEX.exists() and json.loads(core.LOCKJSON.read_text())["owner"] == "t"
core.gpu_release("t")
assert not core.MUTEX.exists() and json.loads(core.LOCKJSON.read_text())["owner"] == "released"
core.LOCKJSON.write_text(json.dumps({"owner": "codex"}))
assert core.gpu_should_yield("t")
core.LOCKJSON.write_text("not json")
assert core._json()["owner"] == "unreadable" and core.gpu_should_yield("t")
# FD-inf / bootstrap-correction variants on clustered synthetic frames (random effects: clip effect + frame noise)
rng = np.random.default_rng(3)
def clips(n, m=60, d=6, sb=1.0, sw=0.5):
    return [rng.standard_normal(d) * sb + rng.standard_normal((m, d)) * sw for _ in range(n)]
CA, CB = clips(30), clips(30)          # same distribution: true FD = 0
SA = [(len(x), x.sum(0), x.T @ x) for x in CA]; SB = [(len(x), x.sum(0), x.T @ x) for x in CB]
assert abs(report.fd_suff(report._agg(SA, np.ones(30)), SB) - report.fd_suff(SA, SB)) < 1e-10
cat = np.concatenate(CA); assert abs(report.fd_suff(SA, SB) - M.fd(cat, np.concatenate(CB))) < 1e-8
store = {f"a{i}": x for i, x in enumerate(CA)} | {f"b{i}": x for i, x in enumerate(CB)}
report.frames = lambda u: store[u]
plug = report.fd_suff(SA, SB)
fr = report.fd_inf_frames_fadtk_style([f"a{i}" for i in range(30)], [f"b{i}" for i in range(30)], min_n=100)
bc = report.fd_bc_clips(SA, SB, B=200)
# frame-level extrapolation cannot remove the clip-level bias; the clip bootstrap correction removes most of it
assert fr > 0.5 * plug, (fr, plug)
assert abs(bc) < 0.5 * plug, (bc, plug)
# stale Claude claim (no live mutex holder) is reclaimed; a Codex claim never is
core.MUTEX.unlink(missing_ok=True)
core.LOCKJSON.write_text(json.dumps({"owner": "claude-phase4"}))
core.gpu_acquire("claude-eval", "test", log=lambda m: None, poll=0)
assert json.loads(core.LOCKJSON.read_text())["owner"] == "claude-eval"; core.gpu_release("claude-eval")
core.MUTEX.write_text(json.dumps({"owner": "claude-phase4", "pid": os.getpid()}))
core.LOCKJSON.write_text(json.dumps({"owner": "claude-phase4"}))
assert not core._stale_claude_owner()            # holder alive -> not stale
core.MUTEX.unlink()
core.LOCKJSON.write_text(json.dumps({"owner": "codex-laptop"}))
assert not core._stale_claude_owner() and core.gpu_should_yield("claude-eval")
print("ALL PASS")
