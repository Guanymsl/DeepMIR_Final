# Expr4 extension — code interface (contract between the extension modules)

Experiments, IDs and formulas are defined in `PREREG.md`; this file says how the code must be organised. Everything
lives under `expr4/ext/`. It reuses the existing Expr4 modules (`common`, `inference`, `eval`, `reward`, `train`,
`dataset`, `algorithms`) and never copies their logic.

## Ownership (two implementers work in parallel; do not edit the other's files)

- **Inference/eval owner**
  - Files: `ext/run_ext.py` (CLI and dispatch), `ext/gen.py`, `ext/score.py`, `ext/devset.py`, `ext/probe.py`,
    `ext/bon.py`, `ext/uncert.py`, `ext/experiments/X*.yaml`, `ext/experiments/XS_smoke.yaml`,
    `tests/test_ext_infer*.py`.
  - May add small, default-off hooks to `inference.py` and `eval.py`: a sampler override (cfg, steps) and per-clip
    embedding export.
- **Trainer owner**
  - Files: `train.py` and `algorithms/*` (default-off hooks only), `ext/train_variant.py`, `ext/gradbank.py`,
    `ext/experiments/T*.yaml`, `ext/experiments/XS_smoke_train.yaml`, `tests/test_ext_train*.py`.
  - May import `ext/gen.py` and `ext/score.py` to run EVD after training: call `ext.score.evd(...)`, read-only use.
  - Until those exist, code against the signatures below.
- **Neither owner** may change any default behaviour of the formal Expr4 path.
  - The existing 106 CPU tests must still pass.
  - Add a test proving that the formal training fingerprint, resolved config and seeds are unchanged when no override
    is given.

## CLI

```
python3 ext/run_ext.py --exp <ID> [--root $EXPR4_ROOT] [--mock-rm] [--limit-prompts N] [--limit-rounds N]
```

- **Config:**
  1. Read `ext/experiments/<ID>.yaml`, which has `id`, `type` and type-specific fields.
  2. Merge it with `common.load_config()`.
  3. Write `$EXPR4_ROOT/ext/<ID>/resolved_config.yaml` and its sha256.
- **Dispatch:** by `type` through `HANDLERS = {"devset", "gen_eval", "m3_probe", "bon_pool", "m3_uncert",
  "train_variant", "grad_bank", "smoke"}`. Each handler is `run(cfg: dict, exp: dict, out: Path, log) -> dict`.
- **Idempotency.**
  - If `STATUS.json` already says PASS with the same resolved-config sha, exit 0 without recomputing.
  - Generation skips clips already listed in the manifest with a matching sha256.
  - Training resumes from its latest complete checkpoint, through the existing `train.py` resume path.
- **Writes are limited to:**
  - `$EXPR4_ROOT/ext/<ID>/`;
  - `$EXPR4_ROOT/ext/data/` (X00 only);
  - `$EXPR4_ROOT/ext/cache/` (shared reference-feature cache, keyed by content sha).
  - **Never write to** `$EXPR4_ROOT/{data,runs,outputs,eval,results,blind_test,controller}`.
- **`STATUS.json`** is written atomically, last:

  ```
  {"experiment", "stage": "ext:<ID>", "type", "state": "PASS"|"FAIL", "failed": [check names],
   "counts": {...}, "expected": {...}, "started", "ended", "elapsed_s", "gpu", "peak_vram_gb", "peak_rss_gb",
   "resolved_config_sha256", "code_sha256", "mock_rm": bool, "notes": [...]}
  ```

  - PASS requires `counts == expected` and an empty `failed`.
  - `--mock-rm` and the `--limit-*` flags force `mock_rm: true` or `"limited": true`. The controller rejects either.
- **Resource monitoring** uses the same sampler as `train.py` / `inference.py` (peak VRAM, peak RSS of the process tree
  including the M3 subprocess). A SIGTERM writes `STATUS` FAIL with reason `interrupted` and keeps everything.

## Model specs (resolved by `ext/gen.py::resolve_model(spec)`)

| Spec | Resolves to |
|---|---|
| `base` | Base, no LoRA |
| `ddpo_u200`, `nft_u200`, `ddpo_r050`, … | `$EXPR4_ROOT/runs/<method>/checkpoints/round_XXX`. The checkpoint sha256 must equal the one recorded in that run's `STATUS.json` / checkpoint record. Otherwise FAIL. |
| `ext:<ID>:rXXX` | a checkpoint of an extension training run, also sha-checked |
| `p3:<ID>:ema_u50`, `p3:<ID>:raw_u50` | the u50 EMA / raw LoRA of the Phase 3 arm trained by stage-S3 item `<ID>` (e.g. `P3_R0_S3`), loaded by the Phase 3 test loader (`ext/p3_eval.checkpoint_weights`); item and run STATUS PASS, sha256 vs `WEIGHTS.json`, training fingerprint, LoRA keys / shapes / rank / alpha equal to the policy (`ext/gen.py::resolve_p3`) |

## Function contracts

```python
# ext/gen.py
def gen_set(cfg, items: list[dict], out_dir: Path, *, policy=None, log=None) -> Path:
    """items: {model, prompt_id, caption, k, cfg_scale, steps}. Seed = common.seed_for("expr4x_gen", prompt_id, str(k)).
    Writes out_dir/audio/<model>/cfg<cfg>_s<steps>/<prompt_id>_k<k>.wav (float32, same writer and peak handling as
    Expr4 inference) and out_dir/manifest.csv (model, prompt_id, k, seed, cfg_scale, steps, path, sha256, gen_seconds,
    peak, gpu). Reuses one loaded policy across models: swap LoRA state, never reload the DiT per clip."""

# ext/score.py
def score_set(cfg, manifest: Path, out_dir: Path, *, refs: dict | None, metrics=("m3","clap","kl","fad","spectral"),
              embeddings: bool = False, group_by=("model","cfg_scale","steps")) -> dict:
    """Per-clip CSV (per_clip.csv) + per-group set_metrics.json (means, 95% bootstrap CIs, FAD with prompt-bootstrap CI
    against refs). Same checkpoints, preprocessing and definitions as eval.py; M3 via reward.build_reward (frozen)."""

def evd(cfg, model_spec: str, out_dir: Path, *, cfg_scale=1.0, steps=50, policy=None, log=None) -> dict:
    """Generate D100 × k0 for one model and score it (EVD in PREREG §0). Returns the set_metrics dict."""

def paired(per_clip_a, per_clip_b, metric) -> dict:  # mean diff, 95% CI, share positive (same prompt_id, k)
```

## Outputs consumed by the analysis side (keep these names)

- `per_clip.csv`: prompt_id, k, model, cfg_scale, steps, m3, clap, kl_passt, centroid_hz, rolloff85_hz, hf_ratio,
  bw30_hz, peak, rms, silent, gen_seconds.
- `set_metrics.json`: `{group_key: {n, means, ci95, fad, fad_ci95}}`.
- **Training variants** write `run/` exactly like `runs/<method>/`: `training_log.csv`, `val_m3.csv`, checkpoints with
  0/50/100/150/200 and the final round, plus `evd/` (per_clip.csv, set_metrics.json).
- **Gradient bank:** `gram_<method>_<state>.npz` with arrays gram (n×n float64), labels (sample, component, prompt, k),
  rewards; plus `sketch_<method>_<state>.npy` (float16, n × 16384) and `meta.json`.

## Privacy

- Committed files contain no YouTube ids, captions, absolute cluster paths, user or host names, or the frozen-pool name.
  The frozen pool is referred to as `frozen_candidate_list`.
- Dev-set CSVs exist only under `$EXPR4_ROOT/ext/data/` and in the private local folder.
