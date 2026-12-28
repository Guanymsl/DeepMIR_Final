# Ten features nobody has looked at: does the reward's bias also predict their drift?

Written 2026-12-26 before any of these features was computed on a real clip. All runs were trained and their old features read
long ago, so this is a test on **new measurements of finished runs**, not a prospective test of new runs. Exploratory; it changes
no earlier verdict and does not enter the 12/29 report.

**Why.** The report describes reward hacking mostly through one number, the spectral centroid. Checklist item 15 asks for more
dimensions. In addition, the rule "drift = kappa x bias" was fitted on eight features (kappa 0.328 raw, 0.158 EMA). New features
allow a check of that rule with **no free parameter**.

**Clips.** Base pool: 50 prompts x 32 clips. Runs: five rewards (R0, R1, R2, R3, RPC), three seeds, 20 validation prompts,
Base / raw update 200 / EMA update 200, same noise seed within a prompt. No test100 clip.

**Features** (`features.py`, tested on synthetic signals in `test_features.py`): `loud_db`, `dyn_db`, `onset_rate`, `pulse`,
`chroma_entropy`, `chroma_change`, `percussive`, `flatness`, `low_db`, `width_db`. The first seven and `width_db` are musical or level
features; `flatness` and `low_db` are spectral and are expected to follow the centroid. Clips are peak-normalised, so `loud_db`
means "average level at a fixed peak". These are signal descriptors, not musical judgements.

**Prediction.** For reward r and feature f, rho[r, f] is the within-prompt correlation in the Base pool. The predicted drift in
units of the feature's pooled within-prompt SD is kappa x rho with kappa **fixed** at 0.328 (raw) and 0.158 (EMA).

**Main number (raw weights).** Skill = 1 - sum (drift - kappa rho)^2 / sum drift^2 over the 50 cells; 0 means "no better than
predicting no drift". 95 % interval from 4,000 joint bootstraps (pool prompts, validation prompts, seeds within a reward).
Reading: *the rule carries over* if the interval lies above 0; *it does not* if it lies below 0; otherwise open.
On synthetic data with a planted rule the interval sits below the point estimate (resampling adds noise once more), so it is on the
strict side for *carries over*; for *does not* the point estimate must be below 0 as well.

**Second numbers.** (a) The centred correlation over the 50 cells with its exact p-value over the 120 relabelings of the rewards;
(b) skill and centred correlation without `flatness` and `low_db`; (c) EMA; (d) for each of the 50 cells the mean drift with the
t interval over three seeds, with Holm over the 50 cells. A cell without a Holm-clear drift is "not shown", not "no drift".

**Limits known now.** Five rewards, three seeds, 20 prompts; the rewards share M3 or Audiobox, so the 50 cells are far from
independent; features correlate with each other and with the centroid; a feature with low within-prompt reliability gives a small
rho and a small drift and so counts little.
