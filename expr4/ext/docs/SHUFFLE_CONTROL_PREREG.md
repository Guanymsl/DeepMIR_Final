# Shuffled-reward control for DiffusionNFT on M3: preregistration

Written 2026-12-23, before any `SHUF_*` record exists. Approved by the project owner on 2026-12-23 for exactly this scope: three runs (seeds 42, 43, 44) on one RTX 5070 Ti.

## Question
Original NFT raises M3 and lowers audio quality. Two explanations are open:
- **the reward**: the updates follow what M3 prefers, and that direction damages the audio;
- **the training itself**: updates of this size damage the audio whatever the reward says.

No NFT run with an uninformative reward exists, so the current results cannot separate the two. Two observations make the question necessary: across the finished runs ΔFAD does not track ΔM3 (ρ −0.03), and on test100 seed 42 loses the most quality while the confidence interval of its ΔM3 includes 0.

## Design
| | Informative run (finished) | Shuffled run (new) |
|---|---|---|
| Items | `P2_RSF_base_s42`, `_s43`, `_s44` | `SHUF_NFT_s42`, `_s43`, `_s44` |
| Score used for clip k | its own M3 score | the M3 score of clip π(k) of the same group of four |
| Everything else | formal NFT recipe, 125 updates, 500 clips | the same |

- π is drawn uniformly from all 24 orders in every round, the identity included. A uniform order has expected correlation 0 with the true reward. Excluding fixed points would give −1/3, a reversed reward.
- The order comes from its own random stream keyed on (run seed, round). LoRA initialisation, prompts, rollout seeds, timesteps and training noise are those of the informative run with the same seed. Round 1 therefore generates the same clips in both runs, up to GPU nondeterminism.
- The four rewards of a round keep their values, so the group mean, the standard deviation and the set of four advantages are what the same clips would give without shuffling.
- After round 1 the two runs hold different models, so later clips and rewards differ. The comparison is between training procedures, not between identical clips.
- Validation and the logged M3 columns keep the true scores. The log also records the order, the used scores and their correlation with the true scores in every round.

**Realised orders.** They follow from the fixed stream name and the seeds and were computed before the runs: 2, 4 and 4 of 125 rounds are the identity for s42, s43 and s44, and the expected correlation for exchangeable rewards averages −0.003, −0.008 and −0.059. The stream is not changed whatever these numbers are.

## Known before this was written
The informative runs are finished and their D100 results have been read (difference from the same-card Base, 95 % CI):

| Seed | ΔM3 | ΔCLAP | ΔFAD | ΔKL-PaSST |
|---|---|---|---|---|
| 42 | +0.645 [+0.547, +0.749] | −0.0005 [−0.0195, +0.0191] | +1.740 [+0.744, +2.622] | +0.088 [−0.023, +0.211] |
| 43 | +1.018 [+0.878, +1.168] | −0.0216 [−0.0458, +0.0017] | +2.607 [+1.348, +3.611] | +0.096 [−0.054, +0.258] |
| 44 | +0.595 [+0.496, +0.696] | −0.0011 [−0.0189, +0.0175] | +0.905 [+0.062, +1.724] | +0.083 [−0.029, +0.201] |

FAD is the only quality metric whose interval excludes 0 in all three seeds. It is therefore the primary metric here, and it was chosen with these results in view.

## Analysis
Script: `ext/analysis/p2x_shuffle_control.py`, committed with this document. Panel D100, 50 steps, raw weights at update 125, Base = `P2_WS2_recover_X01b` (same card). Paired prompt bootstrap: 4000 draws, the first 1000 for FAD, generator seed 42.

Per seed s:
- **T_s** = FAD(shuffled) − FAD(Base): damage without reward information;
- **R_s** = FAD(informative) − FAD(shuffled): damage added by the reward information.

A quantity is **supported** if it is positive in all three seeds and its s42 interval excludes 0. This is the replication rule used in the rest of the project.

| R | T | Label |
|---|---|---|
| supported | not supported | **REWARD**: the FAD loss needs an informative reward |
| not supported | supported | **TRAINING**: the FAD loss occurs without one |
| supported | supported | **BOTH**: report T_s / (T_s + R_s) per seed as a description |
| not supported | not supported | **UNRESOLVED** |

"Not supported" does not mean the effect is absent.

**Manipulation check.** The shuffled runs should not learn M3. If ΔM3 of the shuffled run against Base is supported by the same rule, the label gets the suffix `M3_ROSE` and may not be used as evidence about an uninformative reward.

**Secondary, descriptive, no label:** the same two differences for CLAP, KL-PaSST, M3, spectral centroid and high-frequency ratio, loudness and crest factor. The displacement of the adapted weights, D = scale x ||BA||_F over all LoRA pairs (`ext/rubric_gate.effective_displacement`), is reported for every trained arm. The centroid shows whether the darkening needs the reward.

## Use in the report
- REWARD: the FAD loss of original NFT may be described as caused by optimising M3 in this setting.
- TRAINING: "reward hacking" may be used only for the M3 rise and for changes that the shuffled runs do not show. The FAD loss is described as training damage.
- BOTH: both parts are named with their sizes.
- UNRESOLVED: the report says that the control did not separate the two.
- The result covers 125 updates, D100 and this recipe. It is not a statement about the 200-update test100 runs, DDPO, or other reward models.

## Limits fixed now
- No further seeds, updates, shuffling modes or metrics after the results are read, and no test100 evaluation of these runs.
- A run that diverges is kept and reported. A run that fails for a technical reason may be repeated by the controller with the same seed. If a seed stays missing, the label is UNRESOLVED.
- Three seeds give a weak test. A single s42 interval decides significance, as elsewhere in the project.

## Code change and cost
- New opt-in override `reward_shuffle` (`ext/reward_shuffle.py` and its hooks in `ext/train_variant.py`, `ext/run_ext.py`). Runs without it are unchanged (`tests/test_reward_shuffle.py`).
- Verification re-derives every order, every used score and every advantage from the log. A mismatch fails the run.
- Expected about 27 minutes and 10.9 GB GPU memory per run, measured on the three informative runs (1580 to 1636 s, 10.89 to 10.92 GB). One job at a time on that card. No other queue item changes.

## Amendment 1 (2026-12-23, before any shuffled run has started)
Proposed by the independent review. The runs, the primary metric and the label rule do not change.

**Update size.** Shuffled rewards point in unrelated directions from round to round, so the weights may move less than in the informative runs (D = 1.39, 1.81 and 1.42 for s42, s43 and s44). A small FAD loss would then not exclude that updates of the informative size damage the audio whatever their direction.
- The report gives D(shuffled) / D(informative) for every seed.
- If this ratio is below 0.9 in any seed, or missing, REWARD keeps its meaning "the FAD loss needs an informative reward", but the report must add that the control does not separate the direction of the update from its size. The value 0.9 was set without any shuffled result.

**Wording.** Under REWARD the report also says that T was "not supported", which does not mean zero.

**Power.** T_s + R_s is the informative effect, so an even split will probably end as UNRESOLVED.

**Script.** A round with four equal rewards has no correlation and is logged as an empty cell. The script now counts it as undefined instead of stopping. It also writes the ratios above.
