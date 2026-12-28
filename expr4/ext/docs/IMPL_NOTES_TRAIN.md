# Expr4 extension: trainer-side implementation notes

Owner: trainer. Scope: `train.py` and `algorithms/*` (default-off hooks), `ext/train_variant.py`, `ext/estimators.py`,
`ext/sampling.py`, `ext/gradbank.py`, `ext/experiments/{T*, X08_gradbank, XS_smoke_train}.yaml`,
`tests/test_ext_train_*.py`. Definitions follow `PREREG.md` §1–2 and `INTERFACE_EXT.md`. This file records the choices
the documents leave open and the risks of each choice.

## 1. Formal path

- **Default off.** Every hook in `train.py` returns the formal value unless `ext/train_variant.ExtTrainer` overrides
  it. The hooks are `Trainer._check_shape`, `_select_train_rows`, `_code_record`, `budget_exhausted`, `is_complete`,
  `rollout`, `update`, `book`, `_copy_round0`, `LOG_FIELDS` / `EXTRA_CSVS`, `run_dir_for(cfg)` (`cfg["_run_dir"]`),
  and `train(..., trainer_cls=)`. `ddpo_update` and `nft_update` take `loss_scale=1.0`. At 1.0 the backward expression
  is the formal one, character for character.
- **Evidence.** `tests/test_ext_train_variant.py` covers four points:
  - The formal mini run (both methods, 3 rounds, CPU fake policy) still gives the training-log rows, round-3 LoRA and
    θ_old that were recorded before the refactor. The sha256 values are pinned for torch 2.7.1+cu126 on win32;
    other platforms skip this test.
  - With no override, an override equal to the formal value, or `seed: 42`, the resolved train section equals the
    formal one and the fingerprint stays `6dd49a65…`.
  - The ExtTrainer seeds, timesteps and noise seeds for rounds 1–3 equal the formal ones.
  - An extension run without an override reproduces `runs/<method>/` bit for bit: log, every checkpoint's LoRA and
    θ_old, and the validation wav sha256.
- **Risk (code record).** `train.code_record()` hashes `train.py` and `algorithms/`, and both changed. The formal runs
  are complete (PASS). Their idempotent PASS path checks only the fingerprint, round count and checkpoint, so it is
  unaffected. A *resume* of an unfinished formal run made with the old code would be refused ("code differs").
  `inference.py` and `ext.gen.resolve_model` check the fingerprint and sha256, not the code record.

## 2. Training variants (`train_variant` handler)

`run(cfg, exp, out, log)` follows these steps:

1. Plan. The merged config is reduced to the formal keys: run_ext's `ext` / `ext_run` and YAML fields never enter
   the fingerprint. Overrides are applied. Expected counts are computed and must equal the YAML `expected`, except on
   limited runs.
2. Compare the base train fingerprint with `runs/<method>/STATUS.json`. A difference is NonRetryable.
3. Train through `train.train(..., trainer_cls=ExtTrainer)` in `ext/<ID>/run/`, which has the same layout as
   `runs/<method>/` plus `sampling_log.csv`.
4. Run EVD on the final checkpoint in the same process. `ext.score.evd` is called with spec `ext:<ID>:rXXX`, output
   goes to `run/evd/`, and `EVD_COMPLETE.json` records the checkpoint and output sha256.
5. Re-verify everything from disk and write `ext/<ID>/STATUS.json`.

**STATUS.json is rewritten on every exit path**, with a fresh `ended`:

- PASS;
- FAIL;
- interrupted (SIGTERM → `T.Interrupted`);
- exceptions (re-raised);
- already complete: training and EVD are re-verified by sha256, nothing is recomputed, and the record is rewritten.

run_ext writes its own record last, and it also rewrites on its idempotent path.

The handler returns the run_ext protocol dict: counts, expected, failed, notes, `outputs`, extra.
`counts_differ_from_expected` is left out of `failed` because run_ext adds it itself.

| Override | Meaning (interpretations in *italics*) |
|---|---|
| `seed: s` (≠ 42) | Rollout seeds `seed_for("expr4_train", "s<s>", r, k)`, timesteps `(…, "timestep")`, NFT forward noise `(…, j, "noise")`, and LoRA A init `lora.init_seed = s`. Top-level `seed` (torch RNG at start) and validation seeds are unchanged. *Salting the NFT noise is part of "seed".* |
| `learning_rate`, `kl_beta`, `nft.reference_coefficient` | The formal config keys. |
| `nft.old_decay: none` | `old_decay_type = 0`, i.e. upstream `return_decay` type 0: decay 0, so θ_old ← θ after every step. |
| `train_timesteps_per_sample`, `group_size`, `rounds` | Formal keys. G > 4 keeps one clip per backward pass, so trainer VRAM does not grow with G. Checkpoints = formal list ∩ [0, R] ∪ {R}. |
| `prompt_order: repeat` | Cycles through the formal order. It is required when R > 200 (T21/T22) and is otherwise a no-op. |
| `advantage` | `ext/estimators.py`. `group_std` keeps the formal float32 path. σ²_pool includes the current round. `loo` / `robust` are offline only (PREREG). |
| `adaptive_reference: {delta}` | After each step: `next = clip(used · exp(0.1 (D − δ)/δ), lo, hi)`, where D is the mean of the formal guard window (the last ≤ 20 rounds, the current one included; KL for DDPO, ‖v_θ − v_ref‖² for NFT). *During the first 19 rounds D averages over fewer rounds.* The log records `kl_beta_used` / `reference_coefficient_used`, `dual_D` and `dual_next`. |
| `adaptive_g: {}` | Two-stage: clips k = 0, 1 first, then k = 2–7 of the same seed list when expanding, with group_std on the realised group. *An expansion that would exceed the 800 budget is not made*, so the run ends at exactly 800 clips (every group is 2 or 8 clips) within 100–400 rounds. The final round becomes a checkpoint, and the realised counts are checked against the invariants. |
| `prompt_sampling` | Draw r uses `default_rng(seed_for("expr4x_ps", r))` over the 200 prompts with replacement. *IW "normalised to mean 1 within the run" is done online*: each weight is divided by the running mean of the clipped weights, the current one included. It is applied as a scale on the whole round loss (`loss_scale`). *Caveat:* under Adam a per-round constant scale acts only through the moment estimates and through gradient clipping, which is the usual IW-with-Adam behaviour. |
| `uncertainty` / `reward_lcb` (T31/T32) | `NotImplementedError` (pending X07); no YAML is provided. |

**Round 0.** The formal `runs/_shared_round0/val/round_000` is copied after sha256 checks and never generated or
written. Reuse requires these checks: same formal fingerprint, validation ids, prompts sha, data lock, and B = 0.
A salted A is allowed because with B = 0 the policy equals Base. If round 0 is missing, the handler raises
FileNotFoundError.

**Plumbing.** `--mock-rm` and `--limit-*` runs write `run/PLUMBING.json`. A real run moves a plumbing run aside to
`_plumbing_<stamp>/`. A plumbing run never touches a real one. `--limit-rounds N` caps the rounds (adaptive G caps
`max_rounds`). `--limit-prompts` limits only the EVD prompts.

**Policy reuse.** A run_ext job builds the policy from the variant's own config, so a salted init comes from
`GuidedPolicy._load` exactly as in production. When a policy is passed in (tests, XS_smoke_train),
`reset_policy` restores the build-time init. For a salted seed it re-runs `init_lora` in the dtype the build-time A
was written in. That dtype is detected by checking whether A is exactly representable in bf16 or fp16; the bf16 path
has not yet been seen on the GPU, so the smoke must confirm it (§5).

## 3. Gradient bank (X08, `grad_bank` handler)

- **States.**
  - ddpo_theta0 / nft_theta0: the formal initial LoRA.
  - ddpo_u200 / nft_u200: `runs/<m>/checkpoints/round_200`, read-only. The state.pt sha256 is checked against META
    and STATUS, and the fingerprint and reference init must match.
- **Samples.** The first 32 formal train prompts × 16 clips, with seeds `seed_for("expr4x_gb", <state>, prompt_id, k)`.
  Timesteps are `randperm(50)[:4]` from `(…, k, "timestep")`. NFT noise uses `(…, k, j, "noise")`. Every clip is
  scored with M3. NFT rolls out under θ_old = θ.
- **Components** (flattened LoRA gradients, fp32, D = 5,505,024):
  - DDPO: `logp_i = ∇ Σ_j log p(x_{j+1}|x_j) / (T·C)` and `kl_i = ∇ Σ_j ‖μ_θ − μ_ref‖²/(T·C)/(2σ_j²)`.
    The formal gradient is `Σ_i (−a_i logp_i + β kl_i)/(G t_i)` at ρ = 1, using the clipped advantages.
  - NFT: `pos_i` / `neg_i` are `nft_loss` with r = 1 / r = 0 and c = 0 (denominators detached as upstream).
    `ref_i = ∇ Σ_j average‖v_θ − v_ref‖²`. The formal gradient is `Σ_i (r_i pos_i + (1−r_i) neg_i + c ref_i)/(G t_i)`.
- **Linearity check.**
  - CPU: proven against the real `ddpo_update` / `nft_update`, which are run with a gradient-capturing optimizer and
    no clipping. Three advantage vectors are used, one of them clipped. The error is < 1e-5 relative to the summed
    term norms. A deliberately wrong decomposition scores > 0.1.
  - Runtime: each state repeats the check on 4 fresh clips; the pass tolerance is 0.05.
- **Outputs.**
  - `gram_<ddpo|nft>_<theta0|u200>.npz`:
    - gram: n×n float64, exactly symmetric;
    - labels: structured array of (sample, component, prompt, k);
    - rewards, prompts, ks, seeds, timesteps, sketch_scale, components, method, state.
  - `sketch_<…>.npy`: n×16384 float16, row-normalised. The sketch equals `npy.astype(float64) * sketch_scale[:, None]`.
    CountSketch seed `seed_for("expr4x_gb", "countsketch")`.
  - `meta.json`: definitions, per-state records with the npz/npy sha256, and the linearity results.
- **Memory.**
  - The n×D fp32 vectors of a state are streamed to column-block files: 34 GB per NFT state, 23 GB per DDPO state.
  - The files go under `ext/X08_gradbank/_scratch`, which keeps INTERFACE_EXT's write rule. An operator can name
    another disk with `$EXPR4_SCRATCH` or `exp.scratch`. The folder name is stable per output folder, so a
    resubmitted job resumes.
  - Plain file I/O is used, so the page cache is not counted in RSS. Only one ≤ 2 GB block is in RAM at a time.
  - The Gram matrix is accumulated block by block in float64 (on the GPU when available).
  - If that disk lacks room for the state, the vectors stay in RAM (`RamStore`) when RSS + vectors + 4 GB ≤
    `ram_budget_gb`, which defaults to 46 GB (the controller limit is 64). RAM mode restarts an interrupted state.
    Otherwise the job fails before any rollout, with a message.
  - Both modes give the same Gram matrix bit for bit (tested).
  - *Open:* the read-only probe did not locate `$EXPR4_ROOT` on the 5090 node, where `/` has about 31 GB free. If the
    root is there, every state runs in RAM mode (about 40 GB peak).
- **Resume.** Progress is recorded per prompt (`progress_<state>.json`, partial sketch). Block files are truncated to
  the recorded vector count, and completed states are re-verified by sha256. A CPU test interrupts a state mid-way
  and gets the same Gram matrix bit for bit.

## 4. Experiment YAMLs

- **Files.** One YAML per T01–T30 and T33–T40, plus X08_gradbank and XS_smoke_train. Each holds `id`, `type`,
  `method`, `question`, `overrides`, `expected` (computed by the resolution code and tested), `minutes_estimate` and
  `controller`.
- **Controller block.** lane per coordinator list; minutes = ceil(1.5 × estimate); `mem_gb` 40 for training (formal
  peak RSS tree 5.95 GB) and 64 for X08; `cpus` 6 (X08: 8); `after`: T* → [XS_smoke_train, X00_devset],
  X08 → [XS_smoke_train], XS → [].
- **Estimates.** Based on RTX 5070 Ti timings of the formal runs, so they are conservative for lane 0:
  - rollout 1.87 / 1.52 s per clip (DDPO / NFT);
  - 0.14 / 0.168 s per backward;
  - 85 s per 20-clip validation;
  - plus about 3 min for loading and about 12 min for EVD.

| ID | min | ID | min | ID | min |
|---|---|---|---|---|---|
| T01–T02, T11–T13, T25, T27, T34, T35, T37, T39 (DDPO formal-like) | 54 | T03–T10, T26, T28, T33, T36, T38, T40 (NFT formal-like) | 51 | T14 (16 timesteps) | 76 |
| T15 / T16 | 51 / 50 | T17 / T18 | 48 / 47 | T19 / T20 (G 8 × 200) | 87 / 81 |
| T21 / T22 (G 2 × 400) | 56 / 53 | T23 / T24 (G 32 × 25) | 50 / 47 | T29 / T30 (adaptive G) | 57 / 53 |
| X08_gradbank | 130 | XS_smoke_train | 35 | | |

## 5. XS_smoke_train (first GPU job, lane 1)

The smoke runs six short variants through the real Trainer on the 5070 Ti:

- `ddpo_mix`: seed 43, G 8, shrink, dual β, difficulty sampling with IW, and a resume test.
- `nft_mix`: seed 43, adaptive G (budget 24), rank, θ_old ← θ, dual c, and a resume test.
- `nft_progress`: progress sampling, c 0.1, lr 4e-5, plus EVD of the result.
- `ddpo_g2_tps16`: G 2, 16 timesteps, β 0, pooled, lr 2e-3.
- `ddpo_g32` and `nft_g32`: one round at G = 32, to measure the VRAM peak.

It also builds a 4-state gradient bank (1 prompt × 2 clips) with the GPU linearity check. Every check is written to
`ext/XS_smoke_train/SMOKE_REPORT.json` and STATUS.

**What the GPU smoke must show:**

1. PASS overall.
2. The resume tests restore state bit for bit.
3. Trainer `peak_vram_reserved_gb` ≤ 15 GB and `gpu_used_gb` ≤ 15.5 GB at G = 32. M3 runs in its own subprocess.
4. Linearity `rel_err` ≤ 0.05 for all 4 states under bf16. The error is relative to the summed norms of the combined
   terms. Record the values; CPU gives about 1e-7.
5. The u200 checkpoints load.
6. EVD of `ext:XS_smoke_train:r003` runs through `ext.score.evd`. It is skipped with a note while X00 has not
   locked the dev set.
7. Per-round seconds match the estimates above.
8. `reset_policy`'s detected init dtype is reported in the log, and the salted variants' round-0 COMPLETE.json shows
   `extension_lora_init_sha256` ≠ `lora_init_sha256`.

The same handler runs on the CPU fake policy in `tests/test_ext_train_smoke.py`.

## 6. Notes for the run_ext / controller owners

- `run_ext.code_sha256("train_variant")` hashes only `ext/train_variant.py`. A change to `estimators.py`,
  `sampling.py`, `train.py` or `algorithms/` is not part of run_ext's idempotency key. The trainer's own resume check
  covers all of them: a changed file makes the resume NonRetryable rather than silently continuing.
- The handlers read the flags from `cfg["ext_run"]` and never write to `$EXPR4_ROOT/{data,runs,…}`. The tests snapshot
  `runs/` and `data/` (content and mtime) before and after.

## 7. Pending / known limitations (independent review, 2026-12-17)

- **Force retry.** A training FAIL with `force_required` (a NonRetryableError: replay/first-pass limit, non-finite
  loss, "resume refused", LOCK failure) blocks reruns until diagnosis. The handler honours
  `cfg["ext_run"]["force_retry"]`, but `run_ext` does not set it yet; its `--force` only bypasses the idempotent
  PASS. **Pending:** a run_ext flag that sets `ext_run.force_retry`. The recovery string printed by train.py
  mentions `--force-retry`.
- **Code record.** A formal checkpoint written by the pre-hook `train.py` / `algorithms/*` cannot be resumed by this
  code ("resume refused: code"). Complete formal runs are unaffected. Do not swap code under a running formal
  replicate.
- **Gradient bank on a nearly full disk.** `choose_store` does not count the state's own partial block files, so a
  resumed state on a disk that only just fits may switch to RAM, which restarts the state. Low severity.
- **Plumbing runs** compare only (mock_rm, limited), not the limit values. A second plumbing run with another
  `--limit-rounds` fails `_check_resolved`; move `run/` aside by hand. Plumbing only.
- **IW normalisation** is online (running mean), so the applied weights average only approximately 1 over the run.
  Report this as a deviation in T37/T38.
- **T31 / T32** (uncertainty LCB) are not implemented; they are pending on X07.
- **Not yet run on a GPU:** the whole trainer-side extension. XS_smoke_train (§5) must PASS before any T or X08 job
  is trusted.
