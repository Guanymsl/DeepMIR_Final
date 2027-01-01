"""Tests of band_reward.py.  python test_band_reward.py            compares with rd1_golden.json (numpy only; run it on the training machine too)
python test_band_reward.py --write    makes rd1_golden.json.  If ../eq1 is present, also compares with the stamped eq1_extract.levels."""
import json, sys
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
import band_reward as B
HERE = Path(__file__).resolve().parent; W = json.loads((HERE / "rd1_weights.json").read_text()); G = HERE / "rd1_golden.json"; N = 96000


def clips():
    """2 s, 48 kHz, stereo; fixed seeds of the legacy generator, whose stream does not change between numpy versions"""
    r = lambda s: np.random.RandomState(s).standard_normal((N, 2)); t = np.arange(N)[:, None] / 48000; tone = lambda f: np.sin(2 * np.pi * f * t) * np.ones(2)
    return {"white": .1 * r(1), "red": .01 * np.cumsum(r(2), 0) / 10, "tones": .3 * tone(110) + .2 * tone(1000) + .1 * tone(5000), "left_only": .2 * r(3) * [1, 0], "quiet": 1e-3 * r(4), "loud": 3. * r(5),
            "hum_25Hz": .5 * tone(25), "one_click": np.eye(1, N, 40000).T * np.ones(2), "silence": np.zeros((N, 2))}


M3 = {k: round(.1 * i - .4, 1) for i, k in enumerate(clips())}
make = lambda: {k: {"m3": M3[k], "levels": B.band_levels(x, 48000).tolist(), "reward": {a: B.reward(M3[k], x, 48000, v["alpha"], v["w"]) for a, v in W["arms"].items()}} for k, x in clips().items()}


def refuses(f):
    try: f()
    except ValueError: return True
    return False


def main():
    n = 0
    def ok(x, what):
        nonlocal n; n += 1
        if not x: raise SystemExit(f"FAIL: {what}")
    C, J, H = clips(), make(), json.loads(G.read_text()); w = W["arms"]["RD_A"]["w"]
    for k in H:
        ok(np.abs(np.array(H[k]["levels"]) - J[k]["levels"]).max() < 1e-9, f"golden levels of {k}"); ok(all(abs(H[k]["reward"][a] - J[k]["reward"][a]) < 1e-9 for a in W["arms"]), f"golden rewards of {k}")
        ok(abs(J[k]["reward"]["RD_A"] + J[k]["reward"]["RD_B"] - J[k]["m3"]) < 1e-12, "reward of A + reward of B = M3")
    ok(set(H) == set(C), "golden clips"); ok(W["band_edges_hz"] == B.EDGES.tolist() and W["floor_power"] == B.FLOOR and W["n_fft"] == B.NFFT and W["hop"] == B.HOP, "constants in rd1_weights.json")
    x = B.normalise(C["white"]); ok(abs(np.abs(x).max() - B.PEAK) < 1e-15 and np.abs(B.normalise(x) - x).max() < 1e-15, "normalising twice changes nothing")
    ok(np.abs(B.band_levels(C["white"] * 7, 48000) - B.band_levels(C["white"], 48000)).max() < 1e-9, "levels do not depend on loudness"); ok(np.abs(np.array(J["silence"]["levels"]) + 90).max() < 1e-12, "silence is -90 dB in every band")
    ok(refuses(lambda: B.band_levels(C["white"], 48000.9)) and np.abs(B.band_levels(C["white"], 48000.) - J["white"]["levels"]).max() == 0, "a sample rate that is not exactly 48000"); ok(np.abs(B.band_levels(C["white"][:, :1] * [1, -1], 48000) + 90).max() < 1e-9, "antiphase stereo is at the floor (channel mean)")
    f32 = B.band_levels(C["white"].astype(np.float32), 48000); ok(np.abs(f32 - J["white"]["levels"]).max() < 1e-4, "single precision input")
    bad = C["white"].copy(); bad[5, 0] = np.nan; inf = C["white"].copy(); inf[5, 1] = np.inf
    for y, what in ((bad, "nan"), (inf, "inf"), (C["white"].T, "channel first"), (C["white"][:, :1], "mono"), (C["white"][:100], "too short")): ok(refuses(lambda: B.band_levels(y, 48000)), what)
    ok(refuses(lambda: B.band_levels(C["white"], 44100)), "wrong rate"); ok(refuses(lambda: B.reward(float("nan"), C["white"], 48000, 1, w)), "nan M3"); ok(refuses(lambda: B.combine(0., np.zeros(16), 1., w[:15])), "15 weights"); ok(refuses(lambda: B.combine(0., np.zeros(16), 1., [np.nan] * 16)), "nan weight")
    E = HERE.parent / "eq1"
    if (E / "eq1_extract.py").exists():
        sys.path.insert(0, str(E)); import eq1_extract as X
        for k, x in C.items(): ok(np.abs(X.levels(B.normalise(x)) - J[k]["levels"]).max() < 1e-9, f"eq1_extract.levels of {k}")
    else: print("eq1 not present: comparison with eq1_extract.levels left out")
    print(f"PASS {n} checks")


if __name__ == "__main__":
    if "--write" in sys.argv:
        with open(G, "w", encoding="utf-8", newline="\n") as f: json.dump(make(), f, indent=1); f.write("\n")
    main()
