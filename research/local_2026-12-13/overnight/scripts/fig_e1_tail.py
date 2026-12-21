"""Figure: tail6 and body24 reward change for selected counterfactual edits (E1), base vs fine-tuned clips."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import RES

S = json.loads((RES / "e1_summary.json").read_text(encoding="utf-8"))["summary"]
conds = [("N_white_snr30", "white noise, SNR 30 dB (whole clip)"), ("N_white_snr10", "white noise, SNR 10 dB"),
         ("N_pink_snr20", "pink noise, SNR 20 dB"), ("N_hum60_-20dB", "60 Hz hum, −20 dB"),
         ("N_tone12k_-30dB", "12 kHz tone, −30 dB"), ("F_tail_from_12_18_eqrms", "tail ← seconds 12–18 (RMS-matched)"),
         ("L_tail_+6", "tail +6 dB"), ("L_tail_-6", "tail −6 dB"), ("F_fade_lin_27", "linear fade from 27 s"),
         ("F_cut_29", "hard cut at 29 s"), ("F_cut_27", "hard cut at 27 s"), ("N_dropout_27_1s", "1-s dropout at 27 s"),
         ("N_sham_polarity", "sham: polarity flip"), ("N_sham_int16", "sham: int16 round trip")]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
y = np.arange(len(conds))[::-1]
for ax, part in zip(axes, ("tail6", "body24")):
    for k, (arm, c, off) in enumerate((("base", "#7f7f7f", -.2), ("A3", "#1f77b4", 0), ("A6", "#d62728", .2))):
        for yi, (cid, _) in zip(y, conds):
            v = S.get(f"{arm}|{cid}")
            if v is None:
                continue
            m, lo, hi, _ = v[part]
            ax.errorbar(m, yi + off, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.5, color=c, capsize=2,
                        label=arm if yi == y[0] or not ax.get_legend_handles_labels()[1].count(arm) else None)
    ax.axvline(0, color="k", lw=.6)
    ax.set_title(f"Δ RM reward, {'tail 24–30 s' if part == 'tail6' else 'body 0–24 s'} (mean, 95% CI)", fontsize=9)
axes[0].set_yticks(y)
axes[0].set_yticklabels([n for _, n in conds], fontsize=8)
h, l = axes[0].get_legend_handles_labels()
seen = {}
for hh, ll in zip(h, l):
    seen.setdefault(ll, hh)
axes[0].legend(seen.values(), seen.keys(), fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(RES / "fig" / "e1_tail_sensitivity.png", dpi=150)
print("ok")
