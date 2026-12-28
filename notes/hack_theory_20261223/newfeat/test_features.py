"""Each feature must move the way its name says on signals whose answer is known."""
import time, numpy as np
from features import features, SR, F
rng = np.random.default_rng(0); T = np.arange(10 * SR) / SR
tone = lambda *fs: sum(np.sin(2 * np.pi * f * T) for f in fs)
st = lambda l, r=None: (lambda x: x / np.abs(x).max() * .89)(np.stack([l, l if r is None else r], 1))
click = np.zeros(10 * SR); click[::SR // 2] = 1; click = np.convolve(click, np.exp(-np.arange(2400) / 300) * rng.normal(size=2400))[:10 * SR]
irr = np.zeros(10 * SR); irr[np.sort(rng.choice(10 * SR - 3000, 20, False))] = 1; irr = np.convolve(irr, np.exp(-np.arange(2400) / 300) * rng.normal(size=2400))[:10 * SR]
noise = rng.normal(size=10 * SR); chord = tone(220, 277.18, 329.63, 440); t0 = time.time(); f = lambda *a: features(st(*a))
a, n, c, i = f(chord), f(noise), f(click + 1e-3 * noise), f(irr + 1e-3 * noise)
seq = np.concatenate([tone(x)[:SR] for x in 440 * 2 ** (np.array([0, 5, 2, 7, 4, 9, 1, 6, 3, 8]) / 12)])
swell = chord * np.where(T < 5, .05, 1.)
ok = {"loud: chord louder than clicks at equal peak": a["loud_db"] > c["loud_db"] + 5,
      "dyn: a step of 26 dB": 24 < f(swell)["dyn_db"] < 28 and a["dyn_db"] < 1.5,
      "onset: two clicks per second": 1.8 <= c["onset_rate"] <= 2.1,
      "pulse: regular above irregular": c["pulse"] > .8 and c["pulse"] > i["pulse"] + .3,
      "chroma entropy: one note < chord < noise": f(tone(440))["chroma_entropy"] < a["chroma_entropy"] < n["chroma_entropy"] and n["chroma_entropy"] > .98,
      "chroma change: melody above held chord": f(seq)["chroma_change"] > a["chroma_change"] + .3,
      "percussive: clicks above chord": c["percussive"] > .8 > .2 > a["percussive"],
      "flatness: noise above chord": n["flatness"] > a["flatness"] + 3,
      "low: 80 Hz tone": f(tone(80))["low_db"] > -.2 and a["low_db"] < -20,
      "width: mono at the floor, opposite channels at 0 dB": a["width_db"] == -60 and abs(f(chord, -chord)["width_db"]) < .1 and -4 < f(noise, rng.normal(size=10 * SR))["width_db"] < -2,
      "silence gives finite values": all(np.isfinite(list(features(np.zeros((10 * SR, 2))).values())))}
for k, v in ok.items(): print("ok  " if v else "FAIL", k)
print(round((time.time() - t0) / 12, 2), "s per clip"); assert all(ok.values()) and set(a) == set(F); print("PASS")
