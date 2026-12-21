# Expr4 extension — inference / eval implementation notes

Scope: `ext/run_ext.py`, `gen.py`, `score.py`, `devset.py`, `probe.py`, `bon.py`, `uncert.py`, `__init__.py`; the
`X*.yaml` / `XS_smoke.yaml` configs; `tests/test_ext_infer*.py`. No formal file is changed: no hook in `inference.py`
or `eval.py` was needed. CFG evidence is in `ext/docs/CFG_PATH.md`.

## Runner (`run_ext.py`)

- **Config.**
  - The config is `common.load_config()` + `cfg["ext"]` (the YAML) + `cfg["ext_run"]` (run flags).
  - Both are top-level dicts, so `train_fingerprint` is unchanged; a test checks this.
  - `resolved_config.yaml` is the public config. Its sha256 goes to STATUS. A different earlier copy is archived to
    `status_history/`.
- **STATUS.json is written on every exit:**
  - RUNNING at the start;
  - PASS / FAIL at the end;
  - FAIL with `reason: error | interrupted` on any exception, including SIGTERM, which goes through `train._sigterm`
    → `Interrupted`.
  - A config / YAML error also gets a FAIL STATUS, as long as the root is known.
- **PASS rule:** `counts == expected` and an empty `failed`.
- **Limited and mock runs:** `--limit-*` and `--mock-rm` set `limited` / `mock_rm` and add a note.
- **Idempotent path.** It applies when the previous STATUS is PASS with the same resolved-config sha256 and the same
  `code_sha256` (`ext/*.py` + the formal modules used, + the trainer file for trainer types).
  - Every recorded output is re-hashed, plus every wav listed in a recorded `*manifest.csv`.
  - If all match, STATUS is rewritten with a fresh `ended` and `idempotent: true`.
  - Otherwise the handler runs again. Handlers are restartable: clips with a matching manifest row and sha256 are not
    regenerated, and M3 scores are cached in `m3_cache.csv` by wav sha256 / text / reward identity.
  - `--force` skips the shortcut.
- **Resources.**
  - Through `C.ResourceMonitor`: RSS of the process tree, which includes the M3 server and the extractor
    subprocesses, and `nvidia-smi` used memory.
  - Through `C.torch_peaks`.
  - `peak_vram_gb = max(torch peak, nvidia-smi used)`; both are reported separately too.
- **Trainer types.** `train_variant` / `grad_bank` are imported lazily: `ext.train_variant:run`, `ext.gradbank:run`.

## Generation (`gen.py`)

- **Formal call.** `gen_set` calls the formal `policy.generate(caption, seed, state)` under `sampler(policy, scale,
  steps)`, which changes `gcfg["scale"]`, `K` and `ts` only, and restores them.
- **Seeds and files.**
  - Seed: `seed_for("expr4x_gen", prompt_id, k)`.
  - Path: `audio/<model>/cfg<s>_s<steps>/<pid>_k<k>.wav`. `:` of `ext:` specs becomes `_` in the path.
  - Format: float32 through `train.write_wav`.
  - Checks: `train.check_audio` and `train.with_retries`, as in the formal run.
- **Manifest.** The contract columns come first. Extra columns: `block`, `checkpoint(_sha256)`, `caption_sha256`, `rms`,
  `silent`, `retries`, `dit_calls`, `dit_rows`, `uncond_null`, `notes`.
- **`resolve_model`:**
  - `base`: `inference.model_state("baseline")`.
  - `ddpo|nft_[ur]NNN`: `runs/<method>/checkpoints/round_NNN`. STATUS must be PASS, and META sha256 == sha256(state.pt)
    == `STATUS.checkpoints[round]`. Fingerprint, LoRA layout and LoRA init must match.
  - `ext:<ID>:rNNN`: the same sha checks against `ext/<ID>/run/STATUS.json`, plus the layout check.
- **`DitProbe`.** A read-only decoder pre-hook that records calls, rows and the null-embedding check per clip.
- **`formal_identity`.** Regenerates one clip through `inference.model_state` + `policy.generate` with no override,
  and compares it with the stored clip (gate: max abs diff = 0).

## Scoring (`score.py`)

- **Formal extractors.** All features come from the formal `eval.extract_clap` / `extract_av` through `eval._dispatch`.
  The extractors are pointed at an **eval view**: a folder that mimics `data/test.csv` + `outputs/g/` (or
  `data/references/`), with hard links to the clips (symlink or copy as fallbacks), under `ext/<ID>/evalview/vNNN` or
  `ext/cache/dev_refs_<sha16>/`. eval's own cache logic therefore lands inside the allowed folders, never in
  `$EXPR4_ROOT/eval`. Views hold at most 1200 clips each.
- **Metric definitions.**
  - CLAP: cosine with the ORIGINAL caption.
  - KL: `eval.kl_softmax_pairs`, D100 reference logits vs clip logits, matched by prompt.
  - FAD: set level only. Pooled VGGish frames of the group vs the references of the group's prompts. The CI is a
    prompt bootstrap with the same draw for the generated and the reference frames, `fad_n = 1000`.
  - Spectral: `eval.spectral_metrics` on the channel mean at the clip's own rate.
  - Peak / RMS / silent: silent means `peak < train.guards.silent_peak`.
  - M3: `reward.build_reward` with text = `gen_prompt`.
- **Means and CIs.** Means are averaged per prompt first. CIs come from `eval.boot_mean_ci` over prompts (n = 10000,
  seed 20261216).
- **`paired(a, b, metric)`** computes `a − b` on the same (prompt_id, k), averaged per prompt. Output: bootstrap CI,
  `share_positive`.
- **`fad_paired`** computes FAD(a) − FAD(b) on the shared prompts, with one prompt bootstrap for a, b and the
  references.
- **Diversity** follows PREREG: the mean pairwise 1 − cos of the CLAP audio embeddings per prompt with K ≥ 2,
  averaged over prompts. `set_metrics` reports it for every group with repeated k. Comparisons pair it per prompt.
- **Outputs.**
  - `per_clip.csv`: the contract columns + `block`, `path`, `sha256`.
  - `set_metrics.json`: `{group: {n, means, ci95, fad, fad_ci95, fad_diagnostics, diversity…}}`.
  - `score_meta.json`.
  - `_features.npz`: internal.
  - `embeddings.npz`: `keys, clap_audio, vggish_mean, vggish_frames, passt_probs, passt_logits`.

## Experiments

- **`gen_eval` (X01–X04), shared machinery.**
  - The grid in the YAML gives the design count. A test checks it against PREREG: 600 / 300 / 1740 / 1200 / 600.
  - Named checks are gates.
  - `compare` lists `[a, b]` group keys `block|model|cfgS|sN`. A key may carry an `<EXP>:` prefix to use another
    experiment's per_clip / features, e.g. CFG 1 from X01 for X02 and X03, and base / u200 for X04.
  - A missing other experiment means the comparison is skipped with a note. It is not a failure.
  - `gpu_contains` gates the GPU type: X01–X04 on the 5090, X01b on the 5070.
- **X01:** `dit_calls`, `cfg_differs` (3 prompts × 3 models) and `formal_identity` for all three models are gates.
- **X01b:** `formal_identity` on the 5070 Ti is a gate. `cross_gpu` against the X01 clips is informational.
- **X02:** the diversity subset is block `div`, k1–3, the primary design. The k0 clips of X01 are not mixed in.
- **X03:** time per clip is `gen_seconds` in the manifest; its mean is in `set_metrics`.
- **X00 (`devset.py`).** The dataset.py functions are called in the test-reference order.
  - Candidates: rows of `trainval_pools`, minus the Expr4 train / val / test / human ytids, minus any ytid occurring in
    an `excluded_pools` row. They are sorted by `(seed_for("expr4x_dev", ytid), ytid)`.
  - **Stricter than PREREG (documented):** captions equal (`norm_caption`) to an Expr4 train / val / test caption are
    skipped too.
  - Shortfall: every passing candidate is used, `shortfall: true` is set, and downstream expected counts follow the
    realized n with a note.
  - Writes: references (PCM_16, 44.1 kHz), `dev.csv`, report and `LOCK_dev.json`, in that order. The LOCK is verified
    by every consumer.
  - Reference features and M3 are cached in `ext/cache/dev_refs_<lock sha16>/`.
  - HTDemucs runs in `$EXPR4_PY_DATA` when the current python lacks demucs.
  - `--limit-prompts` builds a separate small dev set under `ext/X00_devset/dev_limited/`; it never touches the
    formal D100.
- **X05 (`probe.py`).** 21 conditions × (D100 references + X01 base CFG-1 50-step k0 clips).
  - X01 clips are sha256-checked; missing ones are generated with the same seeds into `ext/X05/source/`.
  - The definitions (FFT brick-wall with a 100-Hz raised-cosine taper, H(fc) = 0.5; HP = 1 − LP; seeded noise; and the
    rest) are in the module docstring.
  - Scores: M3 + CLAP + spectral, paired against identity, in `analysis.json`.
- **X06 (`bon.py`).**
  - Primary BoN: disjoint blocks of N consecutive k (32/N replicates, argmax M3, ties → lowest k). FAD for every
    block, with a CI for block 0.
  - Secondary: the exact all-subsets expectation, weights `C(j−1,N−1)/C(32,N)`, ranking by (M3, −k).
  - Order statistics: the F(r)^N with-replacement prediction vs the measured and the exact values, plus Kolmogorov
    distances of the selected ranks.
  - RL (N = 1) vs base BoN(N), paired over prompts.
  - Outputs: `bon.json` / `bon_table.csv`.
  - These estimators match MATH §5 in `ext/math/mc_bon.py`: the plug-in `emax_from_sorted` and the U-statistic.
- **X07 (`uncert.py`).**
  - The M3 head HAS dropout: Robust_RM `tunejury.py` builds `TuneJury(..., dropout_rate=0.5)`. The upstream TuneJury
    block is Linear → BatchNorm1d → ReLU → Dropout, × 4 hidden layers. The `M3_best.pt` keys confirm the 4 BN layers.
  - A job in the M3 env (`$TEAM_RM_SERVER_PYTHON`, the env changes of `TeamRMSubprocess`) builds
    `TeamRM(microbatch=1, crop_pad="official_first_30s")` and scores each clip with the formal `rm.score`.
  - A head pre-hook captures the 2048-d input. The head is replayed in eval mode, which must equal μ_eval.
  - T passes follow with only `_DropoutNd` modules in train mode, seeded `seed_for("expr4x_mc", key, t)` inside the
    adapter's `deterministic_scope`; the head is back in eval mode afterwards. BatchNorm statistics are unchanged
    (tested).
  - The encoders are not re-run: σ is the head's dropout spread for a fixed embedding.
  - If an inventory ever shows no dropout, the job passes with `notes: ["N/A: no dropout layers", modules…]`.
- **XS_smoke:**
  - a 2-prompt dev set built with the real pipeline under `ext/XS_smoke/dev`;
  - gen_eval: 3 models × CFG {1, 7} × 10 steps + base CFG 1 × 50 steps (14 clips), with `dit_calls`, `cfg_differs`,
    `formal_identity(base)`, all metrics and embeddings;
  - probes: identity + zeros + lp1000 on 2 references + 2 clips;
  - BoN: 2 candidates;
  - MC dropout: T = 2 on references + pool + probes, in the real M3 env.

- **X99a / X99b collect (`collect.py`).**
  - Reads every `ext/*/STATUS.json`, `set_metrics.json`, `evd/set_metrics.json`, `run/training_log.csv` and the
    replicate roots `ext/R0*_*/runs/<method>/`.
  - Writes `EXPR4_EXTENSION_BENCHMARK.csv/.json` with the PREREG §14 columns. One row per scored group.
    `GPU-h` = wall hours of the last run.
  - Writes `publish/<exp>/` with STATUS, set_metrics and training logs:
    - path, id and caption scrub; caption / ytid columns dropped;
    - a file that still leaks after the scrub is withheld and reported;
    - no WAV, no checkpoint.
  - Writes `CHECKPOINT_MANIFEST.csv` (path, sha256, bytes).
  - PASS whenever it ran, and never idempotent. X99a has `after: [X01_cfg_1v7]`; X99b has `after: [X06_bonpool]`.

## Tests and dry run

- **`tests/test_ext_infer.py`.** The CPU double (`tests/test_ext_infer_fakes.py`) is the trainer's FakePolicy driven by a
  stock-like sampler: doubled batch + `null_condition_emb` + a copy of ACE-Step's APG with momentum. M3 is MockReward,
  and the CLAP / VGGish / PaSST extractors are stubs.
- **Covered:**
  - dispatch;
  - YAML / controller blocks and PREREG counts;
  - STATUS PASS / FAIL / interrupted / idempotent: STATUS is rewritten and its mtime changes;
  - paired seeds;
  - CFG call counting and override restore;
  - bit identity;
  - checkpoint sha checks;
  - probe operations: LP energy above fc + 50 ≈ 0, LP + HP = identity, SNR within 0.05 dB, and the rest;
  - BoN vs brute force, ties included;
  - the F^N formula vs brute force;
  - `score_set` contract columns and no FAD per clip;
  - the dev selection: exclusions, order, vocal / duplicate rejection, shortfall;
  - the dev LOCK;
  - MC dropout leaves BN untouched;
  - the restartable MC job.
- **CPU dry run:** `test_run_ext_smoke_dry_run_on_cpu` runs
  `run_ext.main(["--exp", "XS_smoke", "--mock-rm", "--limit-prompts", "2"])` end to end (mock DiT, synthetic 2-prompt
  dev set), twice; the second run takes the idempotent path. It asserts that every new file is under
  `$EXPR4_ROOT/ext/`. The command line itself cannot run on a CPU without the test harness: the real policy needs
  ACE-Step weights and CUDA, and the real dev set needs HTDemucs + MusicCaps.

## What the GPU smoke (XS_smoke) must verify

The CPU tests cannot show these:

1. **The real ACE-Step path.**
   - `dit_calls == steps` with rows 2 / 1.
   - `uncond_null == 1`: the decoder receives `encoder_hidden_states` as a keyword and the null embedding is not
     cast differently.
   - CFG-7 differs from CFG-1.
2. **Bit identity of the base CFG-1 50-step clip with the formal path on the RTX 5090.**
3. **The M3 server on raw D100 references (44.1 kHz) and on an all-zero clip** (probe `zeros`). If M3 raises on silence,
   X05's `zeros` condition fails.
4. **The eval extractors in `$EXPR4_PY_CLAP` / `$EXPR4_PY_AV` reading eval views.** Hard links on the shared FS must
   work, or the fallbacks must.
5. **The HTDemucs dev build through `$EXPR4_PY_DATA`.**
6. **The MC-dropout job inside the M3 env:** `TeamRM` builds, the head pre-hook fires, replay == μ_eval.

## Open risks

- **X00 and XS_smoke depend on the uploaded D100** (see "D100 build off-cluster"); a rebuild needs a local demucs
  env.
- **MATH §5 does not define the X07 "rank-consistent truth"** (`ext/math/mc_bon.py` covers BoN / the winner's curse).
  The calibration in `calibration.json` is PROVISIONAL: leave-one-out prompt mean (pool), identity M3 (probes). All raw
  passes are kept, so it can be recomputed.
- **The official Robust_RM scorer writes its text-embedding cache inside the Robust_RM checkout.** This is pre-existing
  M3 behaviour, also in training, and outside `$EXPR4_ROOT/ext`.
- **Disk:** about 50 GB of float32 WAVs (X06 18 GB, X05 15 GB, X02 7 GB, …).
- **Time budgets:** the controller `minutes` assume ≈1.5 s per 50-step clip at CFG 1 on the 5090 (formal timing), about
  2.5 s at CFG > 1, and ≈0.4 s M3 per clip. They are not measured for CFG > 1 or for M3 at scale; XS_smoke gives the
  first numbers.
- **No YAML for X08 (`grad_bank`) or for the R01–R04 EVD items (wave 24b).** `gen_eval` model specs cover formal and
  `ext:` runs but not replicate roots outside `$EXPR4_ROOT`.

## D100 build off-cluster (12/17)

- **Why off-cluster:** the cluster has no demucs environment, and Slurm jobs may not install one. D100 is therefore
  built locally on CPU with the same code (`ext/devset.py` `build()`: the same text filter, audio checks, dedupe,
  HTDemucs thresholds 0.2 / 0.45, and order `seed_for("expr4x_dev", ytid)`), as the formal Expr4 data stage was.
  - Environment: the Windows system Python 3.11 with demucs 4.1.0 and torch, HTDemucs on CPU.
  - Inputs:
    - HTDemucs weights sha256 `d9fa14133cfcc034…`, the same file as the formal data stage;
    - the formal `data/` copied read-only from the cluster, whose LOCK verified locally;
    - the MusicCaps splits CSV, sha256 identical on both machines;
    - the course MusicCaps mp3 archive: only the text-passing candidates were copied (180 listed, 176 present;
      4 absent from the archive itself are "undecodable", as they would be on the cluster).
  - The environment (`build_env`: python / torch / demucs versions, CPU, code sha256s) is stored in
    `LOCK_dev.json`. X00 copies it into STATUS notes and `devset_summary.json`.
- **Upload:** `ext/data/{dev.csv, dev_refs/, LOCK_dev.json, dev_filtering_report.md}`. The private local copy is
  outside the repo.
- **X00 is verify-only** (`build: local_only`): LOCK_dev + dev.csv + every reference sha256 are checked, HTDemucs is
  never run, and missing data gives a FAIL with that reason. It then computes and caches the reference
  CLAP / VGGish / PaSST / M3 as before.
- **XS_smoke** uses the first 2 prompts of the verified D100 (`derive_dev`: links, its own LOCK, `derived_from`) and
  no longer needs HTDemucs.
- **X07** `after` now includes X05_m3probe.

## Status at hand-off (12/17)

- **Implemented and CPU-tested:** devset, gen_eval, m3_probe, bon_pool, m3_uncert, smoke and collect. The YAMLs with
  controller blocks are XS_smoke, X00–X07, X01b and X99a / X99b.
- **CPU dry run:** XS_smoke with the mock DiT and mock M3 gives PASS with 14 clips; the second run takes the
  idempotent path.
- **Pending:**
  - GPU validation of every inference handler, through XS_smoke.
  - EVD of the R01–R04 replicate roots in `gen_eval`. Collect already reads their training logs and checkpoints.
  - A per-clip truth proxy for X07 (MATH §5).
