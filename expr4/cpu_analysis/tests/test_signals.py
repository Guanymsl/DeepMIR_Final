"""CPU unit tests on synthetic signals with known answers (features, interventions, bootstrap helpers).

Run: python -m pytest expr4/cpu_analysis/tests  (or: python expr4/cpu_analysis/tests/test_signals.py)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import bs1770  # noqa: E402
import features as F  # noqa: E402
import interventions as I  # noqa: E402
import stats_util as SU  # noqa: E402

SR = 48000
T = 10.0
t = np.arange(int(SR * T)) / SR


def sine(f, amp=1.0, ch=2):
    x = amp * np.sin(2 * np.pi * f * t)
    return np.stack([x] * ch, axis=1)


def noise(seed=0, ch=2, amp=0.1):
    return amp * np.random.default_rng(seed).standard_normal((len(t), ch))


def test_sine_centroid_rolloff_bands():
    f = F.features(sine(1000.0, 0.5), SR)
    assert abs(f["centroid_hz"] - 1000) < 60, f["centroid_hz"]
    assert abs(f["rolloff85_hz"] - 1000) < 30 and abs(f["rolloff95_hz"] - 1000) < 60
    assert f["band_500_2k"] > 0.999
    assert abs(sum(f[b[0]] for b in F.BANDS) - 1) < 1e-9
    assert f["hf4k_ratio"] < 1e-6


def test_sine_crest_and_rms():
    f = F.features(sine(440.0, 0.5), SR)
    assert abs(f["crest_db"] - 20 * math.log10(math.sqrt(2))) < 0.01
    assert abs(f["rms_dbfs"] - 20 * math.log10(0.5 / math.sqrt(2))) < 0.01


def test_bs1770_reference_point():
    # BS.1770: a 997 Hz full-scale sine in one channel of a stereo pair reads -3.01 LUFS
    x = np.zeros((len(t), 2))
    x[:, 0] = np.sin(2 * np.pi * 997 * t)
    assert abs(bs1770.integrated_loudness(x, SR) - (-3.01)) < 0.02
    f = F.features(x, SR)
    assert abs(f["lufs"] + 3.01) < 0.02


def test_white_noise_centroid_and_lowpass():
    x = noise(1)
    f = F.features(x, SR)
    # magnitude-weighted centroid of flat-spectrum noise ~ sr/4
    assert abs(f["centroid_hz"] - SR / 4) < 300, f["centroid_hz"]
    y = I.apply(x, SR, "lp4000")
    g = F.features(y, SR)
    assert abs(g["centroid_hz"] - 2000) < 120, g["centroid_hz"]
    assert g["band_gt6k"] < 1e-8 and abs(g["rolloff85_hz"] - 0.85 * 4000) < 150


def test_lp_hp_complement_and_null():
    x = noise(2)
    lp, hp = I.apply(x, SR, "lp2000"), I.apply(x, SR, "hp2000")
    assert np.max(np.abs(lp + hp - x)) < 1e-10
    assert np.max(np.abs(I.apply(x, SR, "null_fft") - x)) < 1e-10


def test_gain_changes_loudness_exactly():
    x = noise(3)
    a = bs1770.integrated_loudness(x, SR)
    for g in I.GAINS:
        b = bs1770.integrated_loudness(I.apply(x, SR, f"gain{g:+d}"), SR)
        assert abs((b - a) - g) < 0.01


def test_shelves():
    for g in (6, -6, 3):
        hs = I.shelf_curve("high", I.HIGH_SHELF_HZ, g, SR)(np.array([50.0, 15000.0]))
        ls = I.shelf_curve("low", I.LOW_SHELF_HZ, g, SR)(np.array([20.0, 15000.0]))
        assert abs(20 * np.log10(hs[1]) - g) < 0.3 and abs(20 * np.log10(hs[0])) < 0.3
        assert abs(20 * np.log10(ls[0]) - g) < 0.3 and abs(20 * np.log10(ls[1])) < 0.3
    x = sine(10000.0, 0.1)
    y = I.apply(x, SR, "hs+6")
    assert abs(20 * np.log10(np.std(y) / np.std(x)) - 6) < 0.3


def test_compression_is_loudness_matched_and_reduces_dynamics():
    env = np.where((t % 3) < 1, 1.0, 0.1)[:, None]          # 20 dB level steps, loud 1/3 of the time
    x = noise(4, amp=0.2) * env
    f0 = F.features(x, SR)
    for c in ("comp2", "comp4"):
        y = I.apply(x, SR, c)
        f1 = F.features(y, SR)
        assert abs(f1["lufs"] - f0["lufs"]) < 0.05
        assert f1["env_std_db"] < f0["env_std_db"] - 1.0
    assert F.features(I.apply(x, SR, "comp4"), SR)["env_std_db"] < F.features(I.apply(x, SR, "comp2"), SR)["env_std_db"]


def test_fade_and_envelope():
    x = noise(5)
    x[-2 * SR:] *= 0.1                                       # last 2 s at -20 dB
    f = F.features(x, SR)
    assert f["fade2_db"] < -8 and abs(f["head2_db"]) < 1.5
    assert abs(f["env_10"] - f["env_01"] + 20) < 0.5
    ramp = noise(6) * np.linspace(0.1, 1.0, len(t))[:, None]
    assert F.features(ramp, SR)["env_slope_db_s"] > 1.0


def test_silent_clip():
    f = F.features(np.zeros((len(t), 2)), SR)
    assert f["silent"] == 1 and math.isnan(f["centroid_hz"])


def test_conditions_all_run_and_family_dose():
    x = noise(7)[: SR * 2]
    for c in I.CONDITIONS:
        y = I.apply(x, SR, c)
        assert y.shape == x.shape and np.isfinite(y).all(), c
    assert I.family_dose("lp4000") == ("lp", 4000.0) and I.family_dose("gain-6") == ("gain", -6.0)
    assert I.family_dose("hs+3") == ("hs", 3.0) and I.family_dose("comp4") == ("comp", 4.0)


def test_bootstrap_ci_covers_and_spearman():
    rng = np.random.default_rng(0)
    d = rng.normal(0.5, 1.0, 400)
    m, lo, hi = SU.boot_mean_ci(d, n_boot=2000, seed=1)
    assert lo < 0.5 < hi and lo > 0.3 and hi < 0.7
    x = np.arange(20.0)
    rho, rlo, rhi = SU.spearman_ci(x, x ** 3, n_boot=500, seed=2)
    assert abs(rho - 1) < 1e-12 and abs(rlo - 1) < 1e-9
    p = SU.paired_prompt_deltas({"a": [1.0, 3.0], "b": [2.0]}, {"a": [0.0], "b": [1.0], "c": [5.0]})
    assert p == {"a": 2.0, "b": 1.0}



def test_rankdata_ties():
    assert SU.rankdata([3, 1, 2]).tolist() == [3.0, 1.0, 2.0]
    assert SU.rankdata([1, 2, 2, 3]).tolist() == [1.0, 2.5, 2.5, 4.0]
    assert SU.rankdata([5, 5, 5]).tolist() == [2.0, 2.0, 2.0]


def test_ltas_spread_diversity_proxy():
    import pairs as PR

    class FakeStore:
        def __init__(self, tabs):
            self.tabs = tabs

        def table(self, rows, variables):
            return self.tabs[rows]
    rng = np.random.default_rng(1)
    base = {f"p{i}": {v: [float(x)] for v, x in zip(PR.LT_VARS, rng.normal(0, 3, len(PR.LT_VARS)))} for i in range(30)}
    same = {p: {v: [d[v][0] + 5.0] for v in PR.LT_VARS} for p, d in base.items()}      # level shift only
    flat = {p: {v: [0.0] for v in PR.LT_VARS} for p in base}                            # no diversity
    st = FakeStore({"b": base, "s": same, "f": flat})
    a, b, d, lo, hi, n = PR.ltas_spread(st, "s", "b", 200, 0)
    assert n == 30 and abs(d) < 1e-9                       # a pure level change does not change the shape spread
    a, b, d, lo, hi, n = PR.ltas_spread(st, "f", "b", 200, 0)
    assert a == 0.0 and d < 0 and hi < 0                  # collapsed shapes: spread lower, CI excludes 0


def test_val_parse_sample_id_names():
    import collect as C
    m3 = {"e4_val_007": ("123456", "0.5")}
    assert C.val_parse("e4_val_007", m3) == ("e4_val_007", "123456", "0.5")
    assert C.val_parse("e4_val_008", m3) == ("e4_val_008", "", "")          # no record: prompt id kept whole
    assert C.val_parse("x_dev_001_s42", {"x_dev_001": ("42", "1.0")}) == ("x_dev_001", "42", "1.0")


def test_p2_recipe_groups_keep_seeds_together():
    from analysis import recipe_of
    assert recipe_of("nft_c1", "NFT c=1 s42") == recipe_of("nft_c1", "NFT c=1 s43 (u200)")
    assert recipe_of("legacy_ext", "T01 DDPO s43") == recipe_of("legacy_ext", "T02 DDPO s44")
    assert recipe_of("rsf", "RSF + LR 3e-4 s42") != recipe_of("rsf", "RSF + c_ref 1e-3 s42")


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
