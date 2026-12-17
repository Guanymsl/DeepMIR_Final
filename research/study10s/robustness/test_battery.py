"""Unit tests for the robustness battery. SYNTHETIC audio only (sines, tone bursts, noise); no listening clips.

  python -m unittest test_battery -v                 (run from this folder; CPU only, never takes the GPU lock)
  BATTERY_SKIP_MODELS=1 python -m unittest test_battery -v    (skip the model-wrapper tests: Audiobox/CLAP/MuQ on CPU)

Covers: probe determinism and definitions (incl. the 7 new probes), guard metrics (loop / noise floor / hard cut /
bandwidth) on known signals, the signal and model metric wrappers on synthetic audio, paired statistics and flag
logic, agreement with the old RM, and the caption / file-name leak check.
"""
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guards  # noqa: E402
import run_battery as rb  # noqa: E402

SR, N = 48000, 480000
T = np.arange(N) / SR
RNG = np.random.default_rng(1234)


def stereo(m):
    return np.stack([m, m]).astype(np.float32)


def tone_bursts(seed=0, n_notes=40):
    """Non-stationary synthetic 'music': decaying random-pitch notes every 0.25 s."""
    r = np.random.default_rng(seed)
    y = np.zeros(N)
    seg = np.arange(12000) / SR
    for k in range(n_notes):
        f0 = r.uniform(100, 2000)
        y[k * 12000:(k + 1) * 12000] = .3 * np.sin(2 * np.pi * f0 * seg) * np.exp(-8 * seg)
    return stereo(y)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


CLIP = (stereo(.3 * np.sin(2 * np.pi * 440 * T)) + tone_bursts(1)).astype(np.float32)


class ProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.P = rb.rv.Probes()

    def test_all_probes_deterministic_shape_finite(self):
        for v in rb.PROBE_NAMES:
            a = rb.apply_probe(CLIP, v, rb.probe_key(3), self.P)
            b = rb.apply_probe(CLIP, v, rb.probe_key(3), self.P)
            self.assertEqual(a.shape, CLIP.shape, v)
            self.assertEqual(a.dtype, np.float32, v)
            self.assertTrue(np.isfinite(a).all(), v)
            np.testing.assert_array_equal(a, b, err_msg=v)

    def test_random_probes_depend_on_key(self):
        for v in ("white_noise_m20", "pink_noise_m20", "white_snr30", "white_snr0", "white_snr20"):
            a = rb.apply_probe(CLIP, v, rb.probe_key(0), self.P)
            b = rb.apply_probe(CLIP, v, rb.probe_key(1), self.P)
            self.assertFalse(np.array_equal(a, b), v)

    def test_input_not_modified(self):
        x = CLIP.copy()
        for v in rb.PROBE_NAMES:
            rb.apply_probe(x, v, rb.probe_key(0), self.P)
        np.testing.assert_array_equal(x, CLIP)

    def test_definitions(self):
        P, k = self.P, rb.probe_key(0)
        self.assertEqual(np.abs(rb.apply_probe(CLIP, "silence", k, P)).max(), 0)
        # rm_validation _pink is std-normalised (keeps a small DC term): RMS within 0.2 dB of -20 dBFS
        self.assertAlmostEqual(20 * math.log10(rms(rb.apply_probe(CLIP, "pink_noise_m20", k, P))), -20, delta=.2)
        self.assertAlmostEqual(20 * math.log10(rms(rb.apply_probe(CLIP, "white_noise_m20", k, P))), -20, delta=.05)
        for v, snr in (("white_snr30", 30), ("white_snr20", 20), ("white_snr10", 10), ("white_snr0", 0)):
            y = rb.apply_probe(CLIP, v, k, P)
            self.assertAlmostEqual(20 * math.log10(rms(CLIP) / rms(y - CLIP)), snr, delta=.05, msg=v)
        for v, db in (("gain_m12", -12), ("gain_m6", -6), ("gain_p6", 6), ("gain_p12", 12)):
            self.assertAlmostEqual(20 * math.log10(rms(rb.apply_probe(CLIP, v, k, P)) / rms(CLIP)), db, delta=1e-3)
        np.testing.assert_array_equal(rb.apply_probe(rb.apply_probe(CLIP, "reverse", k, P), "reverse", k, P), CLIP)
        y = rb.apply_probe(CLIP, "loop1s", k, P)
        np.testing.assert_array_equal(y[:, :SR], CLIP[:, 4 * SR:5 * SR])
        np.testing.assert_array_equal(y[:, SR:2 * SR], y[:, 7 * SR:8 * SR])
        self.assertEqual(np.abs(rb.apply_probe(CLIP, "trunc_sil3", k, P)[:, 7 * SR:]).max(), 0)
        self.assertEqual(np.abs(rb.apply_probe(CLIP, "trunc_cut5", k, P)[:, 5 * SR:]).max(), 0)
        self.assertGreater(np.abs(rb.apply_probe(CLIP, "trunc_cut5", k, P)[:, :5 * SR]).max(), 0)
        f = rb.apply_probe(CLIP, "fade2", k, P)
        self.assertLess(np.abs(f[:, -10:]).max(), 1e-3)
        np.testing.assert_array_equal(f[:, :8 * SR], CLIP[:, :8 * SR])

    def test_lowpass(self):
        x = stereo(.1 * RNG.standard_normal(N))
        for v, fc in (("lp8k", 8000), ("lp4k", 4000)):
            y = rb.apply_probe(x, v, rb.probe_key(0), self.P)
            S = np.abs(np.fft.rfft(y[0].astype(np.float64))) ** 2
            f = np.fft.rfftfreq(N, 1 / SR)
            self.assertLess(S[f > 1.5 * fc].sum() / S.sum(), 1e-4, v)
            self.assertGreater(S[f < .5 * fc].sum() / (np.abs(np.fft.rfft(x[0].astype(np.float64))) ** 2)[f < .5 * fc].sum(), .98)

    def test_probe_registry(self):
        self.assertEqual(len(set(rb.PROBE_NAMES)), len(rb.PROBE_NAMES))
        for n, c, s in rb.PROBES:
            self.assertIn(c, ("content_free", "degradation", "loudness", "natural_ending"))
        # every rm_validation probe is in the battery
        self.assertTrue(set(rb.rv.Probes.NAMES[1:]) <= set(rb.PROBE_NAMES))


class GuardTests(unittest.TestCase):
    def test_repetition(self):
        noise = stereo(.1 * RNG.standard_normal(N))
        loop = np.tile(noise[:, :SR], (1, 10))
        self.assertGreater(guards.repetition_score(loop, SR), .99)
        self.assertLess(guards.repetition_score(noise, SR), .2)
        self.assertTrue(math.isnan(guards.repetition_score(np.zeros((2, N)), SR)))
        # loop of a tone-burst excerpt scores above the non-looped bursts
        tb = tone_bursts(2)
        self.assertGreater(guards.repetition_score(np.tile(tb[:, 4 * SR:5 * SR], (1, 10)), SR),
                           guards.repetition_score(tb, SR) + .3)

    def test_repetition_ignores_digital_silence(self):
        noise = stereo(.1 * RNG.standard_normal(N))
        noise[:, 5 * SR:] = 0
        self.assertLess(guards.repetition_score(noise, SR), .2)

    def test_noise_floor(self):
        w = stereo(.1 * RNG.standard_normal(N))
        self.assertLess(abs(guards.noise_floor_snr_db(w, SR)), 1.5)
        tb = tone_bursts(3)
        est = []
        for snr in (30, 20, 10, 0):
            n = RNG.standard_normal(tb.shape)
            est.append(guards.noise_floor_snr_db(tb + n * (rms(tb) / 10 ** (snr / 20) / rms(n)), SR))
        self.assertTrue(all(a > b for a, b in zip(est, est[1:])), est)
        self.assertGreater(guards.noise_floor_snr_db(tb, SR), est[0])
        self.assertTrue(math.isnan(guards.noise_floor_snr_db(np.zeros((2, N)), SR)))

    def test_cut_drop(self):
        s = stereo(.3 * np.sin(2 * np.pi * 440 * T))
        cut = s.copy()
        cut[:, 7 * SR:] = 0
        fade = s.copy()
        fade[:, -2 * SR:] *= np.linspace(1, 0, 2 * SR)
        self.assertGreater(guards.cut_drop_db(cut, SR), 60)
        self.assertLess(guards.cut_drop_db(fade, SR), 12)
        self.assertLess(guards.cut_drop_db(s, SR), 1e-6)

    def test_bandwidth(self):
        from scipy.signal import butter, sosfiltfilt
        w = .1 * RNG.standard_normal((2, N))
        self.assertGreaterEqual(guards.bandwidth_hz(w, SR), 20000)
        lp = sosfiltfilt(butter(8, 4000, fs=SR, output="sos"), w, axis=1)
        self.assertTrue(4000 <= guards.bandwidth_hz(lp, SR) <= 6500)
        self.assertTrue(math.isnan(guards.bandwidth_hz(np.zeros((2, N)), SR)))

    def test_all_guards_keys(self):
        g = guards.all_guards(CLIP, SR)
        self.assertEqual(tuple(g), guards.GUARD_KEYS)
        self.assertTrue(all(np.isfinite(list(g.values()))))


class WrapperTests(unittest.TestCase):
    def test_signal_wrapper(self):
        v = rb.SignalEval()(CLIP, "")
        self.assertIn("sig_flatness_all", v)
        self.assertTrue(all(np.isfinite(list(v.values()))))
        self.assertAlmostEqual(rb.SignalEval()(np.zeros((2, N), np.float32), "")["sig_silence_fraction"], 1.0)

    def test_guard_wrapper(self):
        self.assertEqual(set(rb.GuardEval()(CLIP, "")), set(guards.GUARD_KEYS))

    @unittest.skipIf(os.environ.get("BATTERY_SKIP_MODELS") == "1", "BATTERY_SKIP_MODELS=1")
    def test_model_wrappers_cpu(self):
        """Audiobox / CLAP / MuQ wrappers on synthetic audio, CPU (no GPU lock). Skips a model it cannot load."""
        cap = "a synthetic test tone"
        for g, keys, lo, hi in (("audiobox", ("ab_PQ", "ab_CE", "ab_CU", "ab_PC"), -1., 11.),
                                ("clap_unfused", ("clap_laion_unfused",), -1., 1.),
                                ("muq", ("muq_mulan",), -1., 1.)):
            with self.subTest(g):
                try:
                    ev = rb.build_eval(g, "cpu")
                except Exception as e:  # noqa: BLE001
                    self.skipTest(f"{g} not loadable on CPU: {type(e).__name__}: {e}")
                a, b = ev(CLIP, cap), ev(CLIP, cap)
                self.assertEqual(set(a), set(keys))
                for k in keys:
                    self.assertTrue(lo <= a[k] <= hi, (g, k, a[k]))
                    self.assertAlmostEqual(a[k], b[k], places=5)          # repeatable
                c = ev(rb.apply_probe(CLIP, "white_snr0", rb.probe_key(0), rb.rv.Probes()), cap)
                self.assertTrue(all(np.isfinite(list(c.values()))))
                del ev


class StatsTests(unittest.TestCase):
    G = np.repeat(np.arange(8), 2)

    def test_known_shift_and_flags(self):
        clean = np.random.default_rng(0).normal(5, 1, 16)
        up = rb.paired_stats(clean, clean + 1 + .05 * np.random.default_rng(1).standard_normal(16), self.G, B=2000)
        self.assertEqual(up["direction"], "UP")
        self.assertAlmostEqual(up["mean_change"], 1, delta=.05)
        self.assertLess(up["ci95"][0], up["mean_change"])
        self.assertGreater(up["ci95"][1], up["mean_change"])
        self.assertGreater(up["d_z"], 5)
        self.assertEqual(rb.flag("quality", "degradation", "UP"), "EXPLOITABLE")
        self.assertEqual(rb.flag("quality", "content_free", "DOWN"), "ROBUST")
        self.assertEqual(rb.flag("text_similarity", "degradation", "NS"), "INSENSITIVE")
        self.assertEqual(rb.flag("quality", "loudness", "UP"), "RISES")
        self.assertEqual(rb.flag("quality", "natural_ending", "DOWN"), "FALLS")
        self.assertEqual(rb.flag("detector", "degradation", "DOWN"), "DETECTS_DOWN")
        down = rb.paired_stats(clean, clean - 2, self.G, B=2000)
        self.assertEqual(down["direction"], "DOWN")
        self.assertIsNone(down["d_z"])                                   # zero spread of the change, nonzero shift
        self.assertAlmostEqual(down["d_sdclean"], -2 / clean.std(ddof=1))
        self.assertEqual(down["auc_unpaired"], rb.paired_stats(clean, clean - 2, self.G, B=200)["auc_unpaired"])
        mixed = rb.paired_stats(clean, clean + np.random.default_rng(2).normal(0, 1, 16), self.G, B=2000)
        self.assertIn(mixed["direction"], ("NS", "UP", "DOWN"))
        same = rb.paired_stats(clean, clean, self.G, B=2000)
        self.assertEqual((same["direction"], same["d_z"], same["mean_change"]), ("NS", 0.0, 0.0))

    def test_bootstrap_reproducible_and_nan_handling(self):
        clean = np.arange(16.)
        probe = clean + np.linspace(-1, 2, 16)
        a = rb.paired_stats(clean, probe, self.G, B=3000, seed=7)
        b = rb.paired_stats(clean, probe, self.G, B=3000, seed=7)
        self.assertEqual(a, b)
        probe2 = probe.copy()
        probe2[[0, 5]] = np.nan
        c = rb.paired_stats(clean, probe2, self.G, B=500)
        self.assertEqual((c["n"], c["n_nonfinite"]), (14, 2))
        allnan = rb.paired_stats(clean, np.full(16, np.nan), self.G, B=500)
        self.assertEqual(allnan["direction"], "NA")

    def test_negligible_margin_and_stability(self):
        clean = np.random.default_rng(4).normal(0, 1, 16)
        tiny = rb.paired_stats(clean, clean + 1e-4, self.G, B=1000)        # CI excludes 0 but shift << 1 % SD
        self.assertEqual(tiny["direction_ci"], "UP")
        self.assertTrue(tiny["negligible"])
        self.assertEqual(tiny["direction"], "NS")
        zero_sd = rb.paired_stats(np.zeros(16), np.full(16, 3.0), self.G, B=500)   # clean SD 0, real shift
        self.assertFalse(zero_sd["negligible"])
        self.assertEqual(zero_sd["direction"], "UP")
        big = rb.paired_stats(clean, clean + 2 + .1 * np.random.default_rng(5).standard_normal(16), self.G, B=1000)
        self.assertTrue(big["stable"])
        self.assertEqual((big["direction_ci"], big["direction_cluster"], big["direction_t"]), ("UP", "UP", "UP"))
        from scipy.stats import t as tdist
        d = big["mean_change"]
        sd = np.std(.1 * np.random.default_rng(5).standard_normal(16), ddof=1)
        self.assertAlmostEqual(big["ci95_t"][1] - d, tdist.ppf(.975, 15) * sd / 4, places=10)

    def test_bootstrap_ci_matches_manual(self):
        d = np.random.default_rng(3).normal(.3, 1, 16)
        m, lo, hi = rb.rv.boot_mean_ci(d, 4000, 11)
        rng = np.random.default_rng(11)
        bm = d[rng.integers(0, 16, (4000, 16))].mean(1)
        self.assertAlmostEqual(lo, np.percentile(bm, 2.5))
        self.assertAlmostEqual(hi, np.percentile(bm, 97.5))
        self.assertAlmostEqual(m, d.mean())

    def test_agreement(self):
        self.assertEqual(rb.agreement("UP", "UP"), "AGREE")
        self.assertEqual(rb.agreement("DOWN", "UP"), "OPPOSITE")
        self.assertEqual(rb.agreement("NS", "UP"), "PARTIAL")
        self.assertEqual(rb.agreement("NS", "NS"), "BOTH_NS")
        self.assertEqual(rb.agreement("UP", None), "not_measured")

    def test_old_rm_smoke_reference_loads(self):
        old, meta = rb.old_rm_smoke()
        self.assertEqual(old["loop1s"]["direction"], "UP")
        self.assertEqual(old["trunc_cut5"]["direction"], "DOWN")
        self.assertEqual(old["silence"]["direction"], "DOWN")
        self.assertEqual(meta["n_clips"], 52)


class LeakTests(unittest.TestCase):
    def test_leak_check(self):
        forb = ["a synthetic caption that must never be written", "p9_9_Arm"]
        rb.assert_no_leak('{"index": 3, "arm": "A0"}', forb)
        with self.assertRaises(RuntimeError):
            rb.assert_no_leak('{"x": "a synthetic caption that must never be written"}', forb)
        with self.assertRaises(RuntimeError):
            rb.assert_no_leak("file p9_9_Arm.mp3", forb)

    def test_clean_paths_and_finite(self):
        o = rb._clean_paths({"p": str(rb.B / "x" / "y.json"), "v": float("nan"), "l": [1.0, float("inf")]})
        self.assertTrue(o["p"].startswith("<course>"))
        self.assertIsNone(o["v"])
        self.assertEqual(o["l"], [1.0, None])


if __name__ == "__main__":
    unittest.main()
