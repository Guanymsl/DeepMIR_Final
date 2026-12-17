# Expr4 — shared interface (binding for every module)

Spec: `expr4/SPEC.md` (the formal Expr4 prompt; highest priority) + the engineering supplement (private copy outside the repo: `expr4_private/SPEC_EXECUTION.md` next to the worktree).
This file fixes names, layout and formats so the modules can be written in parallel. Change it only by agreement.

## 1. Code layout (repo `expr4/`, public; no private paths, ids, captions or audio in git)

| file | owner | contents |
|---|---|---|
| `run.py` | trainer | the only CLI. `python3 run.py` = all stages in order; `--stage {prepare,smoke,train,inference,eval,blind_test,plot,human_eval}`, `--method {ddpo,diffusion_nft}` for train, `--config configs/expr4.yaml`, `--root $EXPR4_ROOT` |
| `common.py` | trainer | config loading (yaml → dict + sha256 fingerprint), paths, `seed_for`, logging, env dispatch (run a stage function inside a named python env via subprocess) |
| `dataset.py` | data | `prepare(cfg)`: build and lock the splits and the 100 test references |
| `reward.py` | trainer | M3 scorer (frozen, eval, no grad; official Robust_RM inference code through the existing subprocess transport) |
| `algorithms/ddpo.py`, `algorithms/diffusion_nft.py` | trainer | the two objectives (from the reviewed implementations in `temporal_nft/tnft/`, documented in `METHODS.md`) |
| `train.py` | trainer | `train(cfg, method)`: 200 rollouts, checkpoints, in-loop validation generation + M3 |
| `inference.py` | trainer | `generate(cfg, model)`: generation for a given checkpoint and prompt list |
| `eval.py` | eval | `run_eval(cfg)`: CLAP / FAD (VGGish) / KL-PaSST + spectral diagnostics |
| `blind_test.py` | eval | `build(cfg)`, `human_eval(cfg)` |
| `plot.py` | eval | `make_all(cfg)`: tables and figures |
| `configs/expr4.yaml`, `configs/data.yaml`, `configs/eval.yaml` | trainer / data / eval | every setting, one file per owner; `common.load_config` merges the three (keys `train`, `data`, `eval` + shared top level) and saves the resolved copy with its sha256 per run |
| `METHODS.md` | trainer | sources, commits, formulas, adaptations, code locations |
| `README.md` | eval | setup, commands, resume, blind-test usage |
| `tests/` | each owner | CPU tests for its module |

## 2. Data root `$EXPR4_ROOT` (cluster: a private folder under the lab share; never in git)

```
data/   train.csv val.csv test.csv human_test.csv candidate_exclusions.csv
        dataset_statistics.json dataset_filtering_report.md references/<sample_id>.wav  LOCK.json
smoke/  (isolated smoke outputs; never mixed with formal results)
runs/<method>/  resolved_config.yaml  training_log.csv  checkpoints/round_{000,050,100,150,200}/
                val/round_XXX/<sample_id>.wav  val_m3.csv  resources.csv  STATUS.json
outputs/{baseline,ddpo,diffusion_nft}/<sample_id>.wav   outputs/generation_manifest.csv
eval/   cache/  per_sample_metrics.csv  set_metrics.json  spectral_diagnostics.csv
blind_test/public/ blind_test/private/answer_mapping.csv blind_test/responses/ blind_test/README.md
results/ table1_objective.{csv,md} table2_human.{csv,md} figure{1,2,3}_*.{png,pdf}
         per_sample_metrics.csv training_logs.csv spectral_diagnostics.csv experiment_config.yaml
         dataset_statistics.json final_report.md
```

## 3. File formats

- `train.csv / val.csv / test.csv`: `sample_id, split, ytid, start_s, end_s, caption, aspect_list, gen_prompt, order`
  (+ `reference_path, reference_sha256` in test). `sample_id` = `e4_<split>_<NNN>` (anonymous; the ytid stays only
  in the private CSV). `gen_prompt` is the exact text given to ACE-Step. `order` = fixed order (train: the single
  shuffle shared by both methods).
- `human_test.csv`: 20 rows of test, same columns.
- `LOCK.json`: sha256 of every data file + counts; every later stage refuses to run if it differs.
- `generation_manifest.csv`: `model, sample_id, seed, checkpoint, checkpoint_sha256, wav_path, wav_sha256, duration_s,
  sample_rate, gpu, retries, notes`.
- `training_log.csv`: one row per rollout round: `round, prompt_sample_id, seeds, raw_rewards(4), reward_mean, reward_std,
  loss_input_values(4), loss, grad_norm, lr, optimizer_steps, backward_calls, skipped, logprob_check_max (ddpo),
  seconds, peak_vram_gb, rss_gb`.

## 4. Seeds (shared by every model)

`seed_for(*items) = int(sha256(":".join(map(str, items))).hexdigest()[:8], 16) % (2**31 - 1)`
- train prompt order: one shuffle of the 200 train rows with `random.Random(42)`;
- rollout seeds: `seed_for("expr4_train", round, k)`, k = 0..3, identical for DDPO and DiffusionNFT;
- validation: `seed_for("expr4_val", sample_id)`; test: `seed_for("expr4_test", sample_id)`.

## 5. Fixed experiment settings (from the spec; do not change)

10 s, instrumental only, ACE-Step 1.5 **Base** (never Turbo), seed 42, A1 DDPO lr 6e-4, A3 DiffusionNFT lr 1e-4,
200 rounds × 1 prompt × G = 4, one optimizer update per round (if more, report separately), checkpoints at 0/50/100/150/200,
final comparison = round 200, both from the same base and the same LoRA init. M3 frozen. No Best-of-N, no reward shaping,
no extra arms, no tuning. The test split is never used for any choice.

## 6. Execution

Formal GPU work runs only as Slurm jobs submitted by the existing single controller (new reviewed items, one per stage).
Each stage must be idempotent and resumable: it verifies `LOCK.json` and the config fingerprint, skips finished valid
outputs, and resumes training from the latest complete checkpoint (LoRA, optimizer, scheduler, RNG, prompt cursor).
Each stage writes `STATUS.json` (`state: PASS|FAIL`, counts, errors) that the controller's acceptance reads.
