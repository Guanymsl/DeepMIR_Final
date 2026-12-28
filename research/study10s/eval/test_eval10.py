"""Unit tests on SYNTHETIC signals only (sine / silence / noise); no model weights or GPU needed.

  python -m unittest test_eval10 -v        (run from this folder)
"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval10  # noqa: E402
import paired  # noqa: E402

SR, N = 48000, 480000
t = np.arange(N) / SR


def stereo(m):
    return np.stack([m, m]).astype(np.float32)


SYN = {  # all synthetic
    "sine": stereo(.5 * np.sin(2 * np.pi * 440 * t)),
    "silence": np.zeros((2, N), np.float32),
    "noise": stereo(np.random.default_rng(0).uniform(-.5, .5, N)),
    "sine_tail_silent": stereo(.5 * np.sin(2 * np.pi * 440 * t) * (t < 9.0)),
    "square_clip": stereo(np.sign(np.sin(2 * np.pi * 100 * t))),
}


class SignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = eval10.Signal()

    def test_sine(self):
        m = self.s(SYN["sine"], "", None)
        self.assertAlmostEqual(m["sig_rms"], .5 / math.sqrt(2), places=4)
        self.assertAlmostEqual(m["sig_peak"], .5, places=3)
        self.assertEqual(m["sig_clipping_ratio"], 0)
        self.assertEqual(m["sig_silence_fraction"], 0)
        self.assertEqual(m["sig_trailing_silence_s"], 0)
        self.assertAlmostEqual(m["sig_last1_rel_db_10s"], 0, places=2)
        self.assertAlmostEqual(m["sig_crest_db"], 20 * math.log10(math.sqrt(2)), places=2)

    def test_silence(self):
        m = self.s(SYN["silence"], "", None)
        self.assertEqual(m["sig_rms"], 0)
        self.assertEqual(m["sig_silence_fraction"], 1)
        self.assertAlmostEqual(m["sig_trailing_silence_s"], 10, places=6)
        self.assertEqual(m["sig_trailing_silent_seconds_1s"], 10)

    def test_noise(self):
        m = self.s(SYN["noise"], "", None)
        self.assertAlmostEqual(m["sig_rms"], 1 / math.sqrt(12), places=2)
        self.assertGreater(m["sig_flatness_all"], .4)  # white noise ~0.56 (module docstring)
        self.assertLess(self.s(SYN["sine"], "", None)["sig_flatness_all"], .05)

    def test_tail_silence_and_last1(self):
        m = self.s(SYN["sine_tail_silent"], "", None)
        self.assertAlmostEqual(m["sig_trailing_silence_s"], 1.0, places=6)
        self.assertEqual(m["sig_trailing_silent_seconds_1s"], 1)
        self.assertLess(m["sig_last1_rel_db_10s"], -100)  # last second silent, body at -9 dBFS
        self.assertAlmostEqual(m["sig_body_db_10s"], 20 * math.log10(.5 / math.sqrt(2)), places=2)

    def test_clipping(self):
        m = self.s(SYN["square_clip"], "", None)
        self.assertGreater(m["sig_clipping_ratio"], .9)


class SetMetricTests(unittest.TestCase):
    def test_diversity(self):
        e = np.eye(4)
        keys = [("p0", 0), ("p1", 0), ("p0", 1), ("p1", 1)]
        same = np.ones((4, 3))
        self.assertAlmostEqual(eval10.diversity(keys, same)["across_prompts"], 0, places=9)
        d = eval10.diversity(keys, e)  # orthogonal -> distance 1
        self.assertAlmostEqual(d["across_prompts"], 1, places=9)
        self.assertAlmostEqual(d["within_prompt"], 1, places=9)
        emb = np.array([[1, 0], [0, 1], [1, 0], [0, 1.]])  # each prompt identical across k, prompts orthogonal
        d = eval10.diversity(keys, emb)
        self.assertAlmostEqual(d["within_prompt"], 0, places=9)
        self.assertAlmostEqual(d["across_prompts"], 1, places=9)

    def test_fd_and_kl(self):
        rm = eval10._rm()
        x = np.random.default_rng(1).normal(size=(500, 8))
        self.assertAlmostEqual(rm.fad(x, x), 0, places=6)
        self.assertGreater(rm.fad(x, x + 1), 7.9)  # mean shift of 1 in 8 dims -> 8
        lg = np.random.default_rng(2).normal(size=(3, 527))
        self.assertTrue(np.allclose(rm.kl_softmax_pairs(lg, lg), 0))
        self.assertTrue((rm.kl_softmax_pairs(lg, lg[::-1]) >= 0).all())

    def test_describe(self):
        d = eval10.describe([1., 2., 3., float("nan")])
        self.assertEqual(d, {"mean": 2., "sd": 1., "n": 3})


class PairedTests(unittest.TestCase):
    def test_known_shift(self):
        rng = np.random.default_rng(3)
        a, b = {}, {}
        for p in range(30):
            base = rng.normal()
            for k in range(2):
                a[(f"p{p}", k)] = {"example_id": f"p{p}", "k": k, "seed": 1, "m": base + rng.normal(0, .1)}
                b[(f"p{p}", k)] = {"example_id": f"p{p}", "k": k, "seed": 1, "m": base + .5 + rng.normal(0, .1)}
        r = paired.paired(a, b, ["m"], B=2000)["metrics"]["m"]
        self.assertAlmostEqual(r["mean_diff"], .5, delta=.06)
        self.assertTrue(r["ci95"][0] < .5 < r["ci95"][1])
        self.assertEqual((r["n_prompts"], r["n_pairs"]), (30, 60))

    def test_unpaired_rows_dropped(self):
        a = {("p0", 0): {"m": 1}, ("p1", 0): {"m": 1}}
        b = {("p0", 0): {"m": 2}}
        r = paired.paired(a, b, ["m"], B=100)
        self.assertEqual((r["n_common"], r["only_in_a"]), (1, 1))
        self.assertEqual(r["metrics"]["m"]["mean_diff"], 1.0)


class PairedSeedTests(unittest.TestCase):
    def test_seed_mismatch_excluded(self):
        a = {("p0", 0): {"seed": "1", "m": 1}, ("p1", 0): {"seed": "2", "m": 1}}
        b = {("p0", 0): {"seed": "1", "m": 3}, ("p1", 0): {"seed": "9", "m": 100}}
        r = paired.paired(a, b, ["m"], B=100)
        self.assertEqual((r["n_common"], r["seed_mismatch_excluded"]), (1, 1))
        self.assertEqual(r["metrics"]["m"]["mean_diff"], 2.0)


class EndToEndSignalOnly(unittest.TestCase):
    def test_pipeline_signal(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            clips, caps = d / "clips", {}
            clips.mkdir()
            for i, (name, x) in enumerate(SYN.items()):
                sf.write(clips / f"syn_{name}_k0.wav", x.T, SR, subtype="PCM_16")
                (clips / f"syn_{name}_k0.json").write_text(json.dumps({"example_id": f"syn_{name}", "k": 0, "seed": i,
                                                                      "arm": "SYNTHETIC"}))
                caps[f"syn_{name}"] = "synthetic test signal"
            (d / "caps.json").write_text(json.dumps(caps))
            s = eval10.main(["--clips", str(clips), "--out", str(d / "out"), "--metrics", "signal", "--device", "cpu",
                             "--captions", str(d / "caps.json"), "--label", "SYNTHETIC"])
            self.assertEqual(s["n_clips"], 5)
            self.assertEqual(s["metrics"]["sig_peak"]["n"], 5)
            self.assertIn("inference_s", s["not_available"])
            self.assertIn("newRM", s["not_available"])
            rows = (d / "out" / "per_clip.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 6)
            self.assertIn("newRM", rows[0])
            # cache reuse: a second run reads the cache (same wav, evaluator identity and caption)
            s2 = eval10.main(["--clips", str(clips), "--out", str(d / "out"), "--metrics", "signal", "--device", "cpu",
                              "--captions", str(d / "caps.json"), "--label", "SYNTHETIC"])
            self.assertEqual(s2["metrics"]["sig_rms"], s["metrics"]["sig_rms"])
            with self.assertRaises(SystemExit):  # unknown metric group is refused, not silently ignored
                eval10.main(["--clips", str(clips), "--out", str(d / "out3"), "--metrics", "signal,clap",
                             "--device", "cpu", "--captions", str(d / "caps.json")])
            meta = json.loads((clips / "syn_sine_k0.json").read_text())
            (clips / "syn_sine_k0.json").write_text(json.dumps({**meta, "wav_sha256": "0" * 64}))
            with self.assertRaises(SystemExit):  # JSON manifest sha256 must match the wav
                eval10.main(["--clips", str(clips), "--out", str(d / "out4"), "--metrics", "signal", "--device", "cpu",
                             "--captions", str(d / "caps.json")])
            (clips / "syn_sine_k0.json").write_text(json.dumps(meta))
            bad = clips / "bad_k0.wav"
            sf.write(bad, np.zeros((SR * 5, 2)), SR)
            (clips / "bad_k0.json").write_text(json.dumps({"example_id": "syn_sine", "k": 9}))
            with self.assertRaises(ValueError):  # a 5-s clip is refused, never padded
                eval10.main(["--clips", str(clips), "--out", str(d / "out2"), "--metrics", "signal", "--device", "cpu",
                             "--captions", str(d / "caps.json")])


if __name__ == "__main__":
    unittest.main()
