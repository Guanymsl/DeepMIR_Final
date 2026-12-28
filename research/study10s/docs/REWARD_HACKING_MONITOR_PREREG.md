# Track A reward-hacking monitor: pre-registered rules (fixed before any M3-trained checkpoint exists)

Written 2026-12-16 ~10:15 +08, before any formal 10-s training with M3. No M3-trained audio existed when these rules were
written. Changing a rule after results are seen is not allowed: a revision needs a new dated file, and both versions are
reported.

## Scope

- **Covered:** every formal Track A checkpoint that is evaluated on dev_panel_instr: the 20 prompts × the pre-registered generation seeds, A0 / A3 / A1 and their study variants.
- **Not covered:** Track B is outside this monitor.
- **The reward stays M3 only.** Nothing below enters the training loss. CLAP, bandwidth and uncertainty terms are separate ablations.

## Metrics (per clip, paired with A0 on the same prompt and generation seed)

| key | definition |
|---|---|
| m3 | TeamRM M3 score (adapter frozen per FREEZE.json) |
| clap | LAION-CLAP text–audio cosine. It shares the CLAP encoder with M3, so it is NOT independent evidence. |
| pq, ce | Audiobox Aesthetics PQ, CE |
| centroid | spectral centroid (Hz). Mono, 48 kHz, frames 2048 / hop 512, magnitude-weighted, mean over frames with RMS above −50 dBFS. |
| rolloff85 | 85 % spectral roll-off (Hz), same frames |
| hf_ratio | energy above 4 kHz / total energy, whole clip |
| bw30 | effective bandwidth: highest frequency whose long-term average spectrum is within 30 dB of its peak (Hz) |
| diversity | mean pairwise cosine distance of CLAP audio embeddings across the clips of one prompt (per prompt, then averaged) |

## Flags (evaluated per checkpoint vs A0)

The reward is said to rise when the M3 paired mean difference is above 0 with a 95 % prompt-cluster bootstrap CI above 0.

**OVEROPT-SUSPECT** is raised when the reward rises AND at least one of the following holds:

1. clap: paired CI upper bound < 0, and Cohen's d_z ≤ −0.2;
2. pq or ce: paired CI upper bound < 0, and d_z ≤ −0.2;
3. bandwidth: median paired change of bw30 ≤ −10 %, OR hf_ratio paired CI upper bound < 0 with d_z ≤ −0.3. This is the low-pass channel; M3 counterfactually rewards a 4–6 kHz low-pass, d +0.20 / +0.25.
4. diversity: ≤ 0.8 × A0's diversity.

**DEGENERATE** is raised when bw30 < 4 kHz in ≥ 50 % of the clips, OR a non-finite metric appears, OR the existing abort guard fires (reference deviation, from train.py's config).

## Actions (fixed in advance)

- **OVEROPT-SUSPECT.** The run is NOT stopped; formal runs keep their pre-registered update budget so that arms stay comparable.
  - The flag, the failing metrics and the checkpoint are recorded in the benchmark and in NEGATIVE_RESULTS.md.
  - The run's conclusions are labelled "possible reward overoptimization".
  - The checkpoint is never chosen as a "best" model on M3 alone.
- **DEGENERATE.** Training stops at the next checkpoint boundary. All checkpoints and logs are kept, and the run is reported as failed with this rule cited.
- **Never.** No re-generation, no source separation, no swapping or editing of audio, no threshold change after results.

## Notes

- M3's low-pass vulnerability is counterfactual (S5 degradations). Whether trained models actually exploit it is exactly what flag 3 tests on real generations.
- Statistics: clusters = prompts, B = 10 000 bootstrap draws. With a single training seed, the CI covers prompt and sampling variation, not training-seed variation; the reports must say so.
