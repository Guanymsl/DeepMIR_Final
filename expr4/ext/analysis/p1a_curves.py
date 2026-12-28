"""P1a analyses 1, 2, 5: learning curves, stability, 'DDPO barely moves', cost. Seeded; re-runnable.
Change-point methods are POST HOC (declared after seeing the aggregate curves in final_report.md)."""
import zlib
import numpy as np, pandas as pd
from scipy import stats
from p1a_common import *

M = METHODS
TL = {m: train_log(m) for m in M}
VM = {m: val_m3(m) for m in M}
SP = spectral(); SP = SP[SP.split == "val"].copy(); SP["round"] = SP["round"].astype(int)
VC = val_clap()
R = {}

# ---------- 1a. block table ------------------------------------------------
rows = []
for m in M:
    t = TL[m]
    for a in range(0, 200, 25):
        b = t.iloc[a:a + 25]
        rows.append(dict(method=m, rounds=f"{a+1}-{a+25}", reward_mean=b.reward_mean.mean(),
                         within_group_std_mean=b.reward_std.mean(), gradnorm_median=b.grad_norm.median(),
                         gradnorm_max=b.grad_norm.max(), clip_binds_frac=(b.grad_norm > 1.0).mean(),
                         refdev_mean=b.reference_deviation.mean(), refdev_max=b.reference_deviation.max()))
pd.DataFrame(rows).to_csv(OUT / "p1a_block_table.csv", index=False, float_format="%.6g")

# ---------- 1b. per-round curve file (rolling 20) ---------------------------
cur = []
for m in M:
    t = TL[m][["round", "reward_mean", "reward_std", "grad_norm", "reference_deviation"]].copy()
    t["method"] = m
    t["reward_roll20"] = t.reward_mean.rolling(20, min_periods=20).mean()
    t["reward_std_roll20"] = t.reward_std.rolling(20, min_periods=20).mean()
    t["clip_binds"] = (t.grad_norm > 1.0).astype(int)
    cur.append(t)
pd.concat(cur).to_csv(OUT / "p1a_training_curves.csv", index=False, float_format="%.6g")

# ---------- 1c. validation per checkpoint -----------------------------------
vc = VC.rename(columns={"clap": "val_clap"})
sp = SP.set_index(["model", "round", "sample_id"])[["centroid_hz", "rolloff85_hz", "hf_ratio", "bw30_hz"]]
val = {}
for m in M:
    d = VM[m].merge(vc[vc.method == m][["round", "sample_id", "val_clap"]], on=["round", "sample_id"])
    d = d.merge(sp.loc[m].reset_index(), on=["round", "sample_id"])
    d["method"] = m
    val[m] = d
V = pd.concat(val.values())
assert len(V) == 200
V.to_csv(OUT / "p1a_val_per_prompt.csv", index=False, float_format="%.6g")
# seeds identical across rounds?
seed_const = bool(all(VM[m].groupby("sample_id").seed.nunique().max() == 1 for m in M))
R["val_seed_constant_across_rounds"] = seed_const
vt = []
for m in M:
    for r in ROUNDS:
        d = val[m][val[m]["round"] == r].sort_values("sample_id")
        row = dict(method=m, round=r, n=len(d))
        for c in ["m3", "val_clap", "centroid_hz", "hf_ratio", "bw30_hz", "rolloff85_hz"]:
            lo, hi = boot_ci(d[c].values, k=zlib.crc32(f"{m}{r}{c}".encode()) % 1000)
            row[c] = d[c].mean(); row[c + "_lo"] = lo; row[c + "_hi"] = hi
        vt.append(row)
pd.DataFrame(vt).to_csv(OUT / "p1a_val_checkpoint_table.csv", index=False, float_format="%.6g")

def paired(m, c, r1, r0):
    a = val[m][val[m]["round"] == r1].sort_values("sample_id")[c].values
    b = val[m][val[m]["round"] == r0].sort_values("sample_id")[c].values
    d = a - b
    lo, hi = boot_ci(d, k=7)
    try: w = stats.wilcoxon(d).pvalue
    except Exception: w = np.nan
    return dict(mean_diff=float(d.mean()), ci95=[lo, hi], wilcoxon_p=float(w), frac_pos=float((d > 0).mean()),
                sd=float(d.std(ddof=1)), n=len(d))
pr = {}
for m in M:
    for c in ["m3", "val_clap", "centroid_hz", "hf_ratio", "bw30_hz"]:
        for r1, r0 in [(50, 0), (100, 0), (150, 0), (200, 0), (200, 150), (150, 100)]:
            pr[f"{m}|{c}|r{r1}-r{r0}"] = paired(m, c, r1, r0)
R["val_paired"] = pr

# ---------- 1d. change points (NFT, post hoc) --------------------------------
def best_split(y, lo=20, hi=180):
    y = np.asarray(y, float); N = len(y); best = (None, np.inf)
    for k in range(lo, hi + 1):
        s = ((y[:k] - y[:k].mean()) ** 2).sum() + ((y[k:] - y[k:].mean()) ** 2).sum()
        if s < best[1]: best = (k, s)
    return best[0], 1 - best[1] / ((y - y.mean()) ** 2).sum()

def cusum_arg(y):
    y = np.asarray(y, float); s = np.cumsum(y - y.mean()); return int(np.argmax(np.abs(s))) + 1

def two_knot(t, y, step=4, minsep=20, lo=10, hi=190):
    best = (None, np.inf, None)
    for k1 in range(lo, hi - minsep + 1, step):
        for k2 in range(k1 + minsep, hi + 1, step):
            X = np.column_stack([np.ones_like(t), t, np.maximum(t - k1, 0), np.maximum(t - k2, 0)])
            b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b; s = r @ r
            if s < best[1]: best = ((k1, k2), s, (X @ b))
    return best

t = np.arange(1, 201, dtype=float)
nft = TL["diffusion_nft"]
series = {"reward_mean": nft.reward_mean.values, "log10_gradnorm": np.log10(nft.grad_norm.values),
          "log10_refdev": np.log10(nft.reference_deviation.values + 1e-3), "reward_within_std": nft.reward_std.values}
cp = {}; g = rng(11)
for name, y in series.items():
    k, share = best_split(y); kc = cusum_arg(y)
    k100, share100 = best_split(y[99:], lo=10, hi=90); k100 += 99
    (k1, k2), sse, fit = two_knot(t, y)
    res = y - fit
    boots_split, boots_k1, boots_k2 = [], [], []
    for _ in range(200):
        yb = fit + res[block_idx(200, 10, g)]
        boots_split.append(best_split(yb)[0])
        (a, b), _, _ = two_knot(t, yb, step=8)
        boots_k1.append(a); boots_k2.append(b)
    cp[name] = dict(best_mean_shift_split_after_round=k, variance_share_explained=share,
                    split_ci95_blockboot=[float(np.percentile(boots_split, 2.5)), float(np.percentile(boots_split, 97.5))],
                    cusum_argmax_round=kc, split_within_100_200_after_round=k100, share_within_100_200=share100,
                    two_knot_rounds=[k1, k2],
                    two_knot_ci95_blockboot=[[float(np.percentile(boots_k1, 2.5)), float(np.percentile(boots_k1, 97.5))],
                                             [float(np.percentile(boots_k2, 2.5)), float(np.percentile(boots_k2, 97.5))]],
                    two_knot_r2=1 - sse / ((y - y.mean()) ** 2).sum())
R["nft_changepoints_post_hoc"] = cp
# DDPO reward for comparison
yd = TL["ddpo"].reward_mean.values
kd, shd = best_split(yd); R["ddpo_reward_best_split"] = dict(after_round=kd, variance_share=shd, cusum=cusum_arg(yd))

# ---------- 2. DDPO barely moves -------------------------------------------
dd = TL["ddpo"]; out2 = {}
out2["reward_slope_per_round"] = slope_ci(t, dd.reward_mean.values)
out2["reward_slope_nft_for_reference"] = slope_ci(t, nft.reward_mean.values)
out2["reward_slope_ddpo_log_gradnorm"] = slope_ci(t, np.log10(dd.grad_norm.values))
f50, l50 = dd.reward_mean.values[:50], dd.reward_mean.values[-50:]
gg = rng(12); db = []
for _ in range(5000):
    ia = block_idx(50, 5, gg); ib = block_idx(50, 5, gg); db.append(l50[ib].mean() - f50[ia].mean())
out2["reward_last50_minus_first50"] = dict(diff=float(l50.mean() - f50.mean()), ci95=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))])
sr = stats.spearmanr(t, dd.reward_mean.values); out2["reward_spearman_vs_round"] = dict(rho=float(sr.statistic), p=float(sr.pvalue))
# shared prompt-difficulty component: both arms use the same prompt order / seed table
a, b = TL["ddpo"].reward_mean.values, nft.reward_mean.values
out2["corr_reward_mean_ddpo_vs_nft_rounds1_50"] = float(stats.pearsonr(a[:50], b[:50]).statistic)
out2["round1_reward_mean_ddpo_vs_nft"] = [float(a[0]), float(b[0])]
out2["gradnorm"] = dict(median=float(dd.grad_norm.median()), max=float(dd.grad_norm.max()), clip_binds_frac=float((dd.grad_norm > 1).mean()),
                        nft_median=float(nft.grad_norm.median()), nft_max=float(nft.grad_norm.max()), nft_clip_binds_frac=float((nft.grad_norm > 1).mean()),
                        nft_clip_binds_rounds=[int(x) for x in nft["round"][nft.grad_norm > 1]],
                        ratio_nft_over_ddpo_median_by_block=[float(nft.grad_norm.iloc[i:i+25].median() / dd.grad_norm.iloc[i:i+25].median()) for i in range(0, 200, 25)])
out2["kl"] = dict(mean=float(dd.ddpo_kl.mean()), max=float(dd.ddpo_kl.max()), last20_mean=float(dd.ddpo_kl.iloc[-20:].mean()),
                  slope=slope_ci(t, dd.ddpo_kl.values), equals_reference_deviation=bool(np.allclose(dd.ddpo_kl, dd.reference_deviation)),
                  parity_events=int(dd.ddpo_parity_events.sum()), parity_max_from_status=status("ddpo")["ddpo_parity"]["max"],
                  clip_fraction_max=float(dd.ddpo_clip_fraction.max()), ratio_outside_max=float(dd.ddpo_ratio_outside_fraction.max()))
out2["val_m3_paired_0_to_200"] = pr["ddpo|m3|r200-r0"]
out2["val_m3_paired_0_to_150"] = pr["ddpo|m3|r150-r0"]
# per-prompt linear trend of M3 over the 5 checkpoints
sl = []
for sid, d in val["ddpo"].groupby("sample_id"):
    d = d.sort_values("round"); sl.append(np.polyfit(d["round"].values, d.m3.values, 1)[0])
sl = np.array(sl); out2["val_m3_per_prompt_slope_per_round"] = dict(mean=float(sl.mean()), ci95=boot_ci(sl, k=3), n=len(sl))
out2["val_m3_checkpoint_means"] = [float(val["ddpo"][val["ddpo"]["round"] == r].m3.mean()) for r in ROUNDS]
R["ddpo_barely_moves"] = out2

# ---------- 5. cost ----------------------------------------------------------
cost = {}
for m in M:
    s = status(m); tl = TL[m]
    rr = pd.read_csv(PRIV / "runs" / m / "resources.csv")
    cost[m] = dict(train_seconds=s["train_seconds"], train_gpu_min=s["train_seconds"] / 60, sum_round_seconds=float(tl.seconds.sum()),
                   overhead_seconds_validation_checkpoint_io=float(s["train_seconds"] - tl.seconds.sum()),
                   sec_per_round=float(tl.seconds.mean()), sec_rollout=float(tl.seconds_rollout.mean()), sec_reward=float(tl.seconds_reward.mean()),
                   sec_update=float(tl.seconds_update.mean()),
                   share_rollout=float(tl.seconds_rollout.sum() / tl.seconds.sum()), share_reward=float(tl.seconds_reward.sum() / tl.seconds.sum()),
                   share_update=float(tl.seconds_update.sum() / tl.seconds.sum()),
                   rollouts_per_s_training_only=float(4 / tl.seconds_rollout.mean()), samples_per_s_incl_update_reward=float(4 / tl.seconds.mean()),
                   samples_per_s_wallclock_incl_val=float(s["generated_samples"] / s["train_seconds"]),
                   peak_vram_allocated_gb=float(rr.peak_vram_gb.max()), peak_vram_reserved_gb=float(rr.peak_vram_reserved_gb.max()),
                   peak_rss_trainer_gb=float(rr.rss_gb.max()), peak_rss_tree_gb=s["peak_rss_tree_gb"], peak_gpu_used_gb=s["peak_gpu_used_gb"],
                   trainable_params=s["trainable_params"], optimizer_steps=s["optimizer_steps"], backward_calls=s["backward_calls"],
                   gpu=s["gpu"])
# values below are quoted from the public final_report.md section 5 (measured on the other GPU model, job-level timers)
test_gen_s = {"baseline": 155.0, "ddpo": 159.4, "diffusion_nft": 155.8}; eval_s = 58.0
pm = pd.read_csv(PUB / "per_sample_metrics.csv")
clap = pm.pivot(index="sample_id", columns="model", values="clap")
dm3 = {m: float(val[m][val[m]["round"] == 200].m3.mean() - val[m][val[m]["round"] == 0].m3.mean()) for m in M}
dclap = {m: float((clap[m] - clap["baseline"]).mean()) for m in M}
for m in M:
    c = cost[m]; c["test_generation_seconds_100_clips_from_report"] = test_gen_s[m]
    c["delta_val_m3_0_to_200"] = dm3[m]; c["delta_test_clap_vs_base"] = dclap[m]
    c["train_gpu_min_per_plus1_m3"] = c["train_gpu_min"] / dm3[m] if dm3[m] > 0.05 else None
    c["train_gpu_min_per_plus1_m3_note"] = "ratio is signed; undefined/meaningless when delta M3 is not distinguishable from 0 or negative"
    c["train_gpu_min_per_0p01_clap_change"] = c["train_gpu_min"] / (dclap[m] * 100) if dclap[m] != 0 else None
    c["train_gpu_min_per_0p01_clap_change_note"] = "negative = minutes spent per 0.01 CLAP LOSS (not a benefit)"
cost["eval_seconds_all_metrics_from_report"] = eval_s
R["cost"] = cost
pd.DataFrame([{k: v for k, v in cost[m].items() if not k.endswith("_note")} | {"method": m} for m in M]).to_csv(OUT / "p1a_cost_table.csv", index=False, float_format="%.6g")
jdump(R, "p1a_curves_results.json")

# ================= figures =====================================================
# Fig1 training curves
fig, ax = plt.subplots(2, 2, figsize=(10, 6.5))
for m in M:
    t_ = TL[m]
    ax[0, 0].plot(t_["round"], t_.reward_mean, color=COL[m], alpha=0.25, lw=0.8)
    ax[0, 0].plot(t_["round"], t_.reward_mean.rolling(20, min_periods=20).mean(), color=COL[m], lw=2, label=LABEL[m])
    ax[0, 1].plot(t_["round"], t_.reward_std.rolling(20, min_periods=20).mean(), color=COL[m], lw=2, label=LABEL[m])
ax[0, 0].set(title="Training reward (mean of 4 rollouts per round)", xlabel="round", ylabel="raw M3"); ax[0, 0].legend()
ax[0, 1].set(title="Within-group reward std (rolling 20)", xlabel="round", ylabel="std")
for m in M:
    vt_ = pd.DataFrame(vt); d = vt_[vt_.method == m]
    ax[1, 0].errorbar(d["round"], d.m3, yerr=[d.m3 - d.m3_lo, d.m3_hi - d.m3], color=COL[m], marker="o", capsize=3, label=LABEL[m])
    ax[1, 1].errorbar(d["round"], d.val_clap, yerr=[d.val_clap - d.val_clap_lo, d.val_clap_hi - d.val_clap], color=COL[m], marker="o", capsize=3, label=LABEL[m])
ax[1, 0].set(title="Validation M3 (20 prompts, 95% bootstrap CI)", xlabel="round", ylabel="M3")
ax[1, 1].set(title="Validation CLAP (20 prompts, 95% bootstrap CI)", xlabel="round", ylabel="CLAP")
fig.suptitle("Fig 1. Learning curves (single training run per method)"); fig.tight_layout(); savefig(fig, "fig1_learning_curves.png")

# Fig2 validation spectral per checkpoint
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for j, (c, ttl) in enumerate([("centroid_hz", "Spectral centroid (Hz)"), ("hf_ratio", "HF ratio (>4 kHz energy share)"), ("bw30_hz", "30 dB bandwidth (Hz)"), ("rolloff85_hz", "Rolloff 85% (Hz)")]):
    for m in M:
        d = pd.DataFrame(vt); d = d[d.method == m]
        ax[j].errorbar(d["round"], d[c], yerr=[d[c] - d[c + "_lo"], d[c + "_hi"] - d[c]], color=COL[m], marker="o", capsize=3, label=LABEL[m])
    ax[j].set(title=ttl, xlabel="round")
    if c == "hf_ratio": ax[j].set_yscale("log")
ax[0].legend(); fig.suptitle("Fig 2. Validation spectral features per checkpoint (20 prompts, 95% bootstrap CI)"); fig.tight_layout(); savefig(fig, "fig2_val_spectral.png")

# Fig3 optimiser diagnostics
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for m in M:
    t_ = TL[m]
    ax[0].semilogy(t_["round"], t_.grad_norm, color=COL[m], lw=0.9, label=LABEL[m])
ax[0].axhline(1.0, color="k", ls="--", lw=1); ax[0].text(3, 1.2, "clip = 1.0", fontsize=8)
ax[0].set(title="Gradient norm (pre-clip)", xlabel="round"); ax[0].legend(loc="lower right")
ax[1].semilogy(nft["round"], nft.reference_deviation + 1e-6, color=COL["diffusion_nft"], lw=0.9)
ax[1].axhline(0.05, color="k", ls="--", lw=1); ax[1].text(3, 0.06, "warn level 0.05 (20-round mean)", fontsize=8)
ax[1].set(title="NFT reference deviation ||v - v_ref||^2", xlabel="round")
ax[2].plot(dd["round"], dd.ddpo_kl, color=COL["ddpo"], lw=0.9); ax[2].set(title="DDPO KL to reference (parity events: 0)", xlabel="round")
fig.suptitle("Fig 3. Stability diagnostics"); fig.tight_layout(); savefig(fig, "fig3_stability.png")

# Fig4 change points
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
for a_, (name, y) in zip(ax, series.items()):
    c = cp[name]; a_.plot(t, y, color=COL["diffusion_nft"], lw=0.8, alpha=0.7)
    a_.plot(t, pd.Series(y).rolling(20, min_periods=20).mean(), color="k", lw=1.6)
    a_.axvline(c["best_mean_shift_split_after_round"], color="g", ls="--", label=f"split {c['best_mean_shift_split_after_round']}")
    for kk in c["two_knot_rounds"]: a_.axvline(kk, color="orange", ls=":")
    a_.set(title=name, xlabel="round"); a_.legend(fontsize=7)
fig.suptitle("Fig 4. NFT change points (POST HOC; green: best single mean shift; orange: two-knot piecewise-linear)"); fig.tight_layout(); savefig(fig, "fig4_nft_changepoints.png")

# Fig5 DDPO
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
y = dd.reward_mean.values; b, _ = ols(t, y)
ax[0].plot(t, y, color=COL["ddpo"], alpha=0.35, lw=0.8); ax[0].plot(t, pd.Series(y).rolling(20, min_periods=20).mean(), color=COL["ddpo"], lw=2)
ax[0].plot(t, b[0] + b[1] * t, "k--"); s_ = out2["reward_slope_per_round"]
ax[0].set(title=f"DDPO train reward; slope {s_['slope']*100:+.2f} /100 rounds\n95% block CI [{s_['ci_block'][0]*100:+.2f}, {s_['ci_block'][1]*100:+.2f}]", xlabel="round", ylabel="raw M3")
d200 = (val["ddpo"][val["ddpo"]["round"] == 200].sort_values("sample_id").m3.values - val["ddpo"][val["ddpo"]["round"] == 0].sort_values("sample_id").m3.values)
d150 = (val["ddpo"][val["ddpo"]["round"] == 150].sort_values("sample_id").m3.values - val["ddpo"][val["ddpo"]["round"] == 0].sort_values("sample_id").m3.values)
ax[1].boxplot([d150, d200], tick_labels=["150 - 0", "200 - 0"]); 
for i, d in enumerate([d150, d200], 1): ax[1].scatter(np.full(20, i) + rng(i).normal(0, 0.04, 20), d, s=10, color=COL["ddpo"])
ax[1].axhline(0, color="k", lw=0.8); w = out2["val_m3_paired_0_to_200"]
ax[1].set(title=f"DDPO per-prompt val M3 change\n200-0: {w['mean_diff']:+.3f} [{w['ci95'][0]:+.3f}, {w['ci95'][1]:+.3f}]", ylabel="delta M3")
ax[2].plot(dd["round"], dd.grad_norm, color=COL["ddpo"], lw=0.8, label="DDPO"); ax[2].plot(nft["round"], nft.grad_norm, color=COL["diffusion_nft"], lw=0.8, label="NFT")
ax[2].set_yscale("log"); ax[2].axhline(1, color="k", ls="--"); ax[2].legend(); ax[2].set(title="Gradient norm vs clip 1.0", xlabel="round")
fig.suptitle("Fig 5. 'DDPO barely moves' quantified"); fig.tight_layout(); savefig(fig, "fig5_ddpo_barely_moves.png")

# Fig8 cost
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
lab = [LABEL[m] for m in M]
for i, (ph, c_) in enumerate([("sec_rollout", "#6a994e"), ("sec_reward", "#bc4749"), ("sec_update", "#386fa4")]):
    bot = np.zeros(2) if i == 0 else sum(np.array([cost[m][p] for m in M]) for p in ["sec_rollout", "sec_reward", "sec_update"][:i])
    ax[0].bar(lab, [cost[m][ph] for m in M], bottom=bot, color=c_, label=ph.replace("sec_", ""))
ax[0].set(title="Seconds per round (mean)"); ax[0].legend(fontsize=7)
ax[1].bar(lab, [cost[m]["train_gpu_min"] for m in M], color=[COL[m] for m in M]); ax[1].set(title="Train wall-clock (min, incl. validation)")
ax[2].bar(lab, [cost[m]["peak_vram_allocated_gb"] for m in M], color=[COL[m] for m in M], label="allocated")
ax[2].bar(lab, [cost[m]["peak_gpu_used_gb"] for m in M], color="none", edgecolor="k", label="whole card (incl. reward server)"); ax[2].legend(fontsize=7); ax[2].set(title="Peak VRAM (GB)")
fig.suptitle("Fig 8. Cost (RTX 5070 Ti training)"); fig.tight_layout(); savefig(fig, "fig8_cost.png")
print("curves done")
