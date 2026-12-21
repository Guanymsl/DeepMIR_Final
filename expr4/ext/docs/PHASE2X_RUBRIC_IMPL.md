# Phase 2X Rubric port: implementation note

This note covers the port of the teammate's commit 9954a3b (Rubric-aligned DiffusionNFT, parent af68e29) onto `codex/expr4-phase3` b1ba8eb. The work is on branch `codex/x-rubric`. The prereg is `PHASE2X_RUBRIC_PREREG.md`; the review this note answers is `notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md`.

## Commits

| commit | content |
|---|---|
| e937ce4 | `git cherry-pick -x 9954a3b`, with the teammate as author. Only `algorithms/policy.py` was applied. See below for what was resolved or not ported. |
| 135cd63 | `policy.py` restored to b1ba8eb; new `algorithms/policy_rubric.py` and `ext/rubric_variant.py`. |
| ff84321 | `run_ext.py` registration; `ext/rubric_gate.py`; the ten `P2X_RUB_*` YAMLs. |
| 35aff83, a59e0e1 | Prereg and `tests/test_rubric_port.py`. |
| b39e0fa | Fixes from the independent review. |

**Not ported from 9954a3b** (each recorded in the e937ce4 message):
- **`train_variant.py` / `estimators.py` conflicts.** Resolved to b1ba8eb, because P>1, batch_std, EMA and zero_signal were already ported there. The remaining knobs are re-ported as a separate experiment type.
- **RC YAML.** F5.
- **The two other YAMLs.** They used keys that `train_variant` cannot resolve and had no smoke or barrier.
- **READMEs.** One holds a local machine path, and they present synthetic results as findings.
- **The old test and study files.** They test the pre-port API and stub `sys.modules` globally. All of this remains available at 9954a3b.

## Design

**Why new types instead of editing `train_variant.py` / `policy.py`.** Both files are in every trainer code record:
- checkpoint resume refuses any code difference;
- NFT B3 needs exact equality of the checkpoint code map with `ext_code_record()`;
- DDPO B3 refuses a changed `policy.py`.

Editing them would have changed the digest of every existing method path. Instead, both files stay byte-identical to b1ba8eb (a test pins their sha256). The new modules enter a code record only for items of the new types.

**`algorithms/policy_rubric.py`.** `RubricPolicy(Expr4Policy)` adds:
- `lora.init` is filtered out before GuidedPolicy.
- **F1:** the fp32 decoder path is `model.decoder.float()` only. `decoder_dtype` is a read-only property, so the teammate's assignment crashed.
- The teammate's fp32 `velocity` / `sample` are kept.
- **E8:** the Gaussian A init is drawn on the fp32 masters, and reference / old states are re-captured.

**`ext/rubric_variant.py`:**
- **Types.** `rubric_variant` (NFT only) and `rubric_base_evd`.
- **Override resolution.** `apply_rubric_overrides` = `TV.apply_overrides` for the existing keys, plus `acestep.steps/shift`, `lora.r/alpha` (integers; E9), `lora.init`, `precision`, `nft.beta` and `weight_decay`. Values equal to the formal ones are dropped. With no Rubric key, the result is byte-identical to `train_variant` (tested on every NFT gold entry).
- **F4:** `backend` is refused. DDPO and `variants` are refused too (E3: no multi-variant smoke).
- **F2:** `rubric_policy_problems` checks:
  - the TV checks: K, time grid, LoRA r/alpha/targets, fp32 masters;
  - live lora_A/B ranks;
  - the decoder precision path;
  - a gaussian-built policy given a kaiming config.

  `rubric_reset_policy` raises `NonRetryableError` before any update. `run()` builds the policy from the item's own resolved config.
- **Round 0.** With any Rubric key, the run generates its own round 0 at its own sampler, after the zero-effect check (E7). Its record is labelled `rubric_variant`, never `acestep_v1`. Without a Rubric key, the formal shared round 0 is reused read-only.
- **Raw / EMA evaluation** (F6 and the wave-26f finding that `train_variant` validates `ema.use_for_eval` but evaluates raw weights). For items with `ema`, `use_for_eval` (default true) selects the weights for `val/` and `evd/`; the other weights go to `val_raw/` + `evd_raw/` (or `val_ema/` + `evd_ema/`).
  - EMA at checkpoint r is the live EMA at the current round, else `state.pt ext_state["ema"]`.
  - The real EVD gets the EMA weights through a scoped override of `ext.gen.resolve_model`. All checkpoint checks are unchanged, and the `state_sha256` is `ema:<sha>`, so no raw clip is reused.
  - A crash between the two EVDs re-runs only the missing one.
- **EVD sampler.** The EVD runs at the item's own steps (E10).
- **Optional YAML keys.** `evd_prompts` (smoke EVD on the first N D100 prompts, noted as not a result) and `limits` (VRAM peaks; a limit that cannot be measured fails).

**`ext/rubric_gate.py`.** `rubric_pilot_gate`, analysis only: G1-G4 exactly as prereg §5. A failure ends as FAIL `scientific_gate_not_qualified`, so the full arm (`after: [gate]`) never starts.

**`ext/run_ext.py`.** Three HANDLERS entries plus TRAINER_CODE entries for the new types only.

## New items (prefix `P2X_RUB_`; minutes = 3 × estimate; priority 150)

| id | lane | est. min | after | after_ended |
|---|---|---|---|---|
| P2X_RUB_smoke_ws2 | 1 | 15 | XS_smoke_train, X00_devset, P2_WS2_ctrl_weak_s42_u200 | - |
| P2X_RUB_base4030_ws2 | 1 | 12 | X00_devset, P2_WS2_clap_parity, P2X_RUB_smoke_ws2 | - |
| P2X_RUB_r32a64g_s42 | 1 | 55 | (as smoke) + P2X_RUB_smoke_ws2 | - |
| P2X_RUB_k40s3_s42 | 1 | 50 | (as smoke) + P2X_RUB_smoke_ws2 | - |
| P2X_RUB_ema09_s42 | 1 | 60 | (as smoke) + P2X_RUB_smoke_ws2 | - |
| P2X_RUB_smoke_full | 0 | 25 | XS_smoke_train, X00_devset | Phase 3 barrier |
| P2X_RUB_base4030_5090 | 0 | 12 | X00_devset, P2X_RUB_smoke_full | Phase 3 barrier |
| P2X_RUB_full_pilot25_s42 | 0 | 125 | XS_smoke_train, X00_devset, P2X_RUB_smoke_full | Phase 3 barrier |
| P2X_RUB_full_gate | 0 | 5 | pilot, base4030_5090 | Phase 3 barrier |
| P2X_RUB_full_lr1e4_s42 | 0 | 520 | XS_smoke_train, X00_devset, P2X_RUB_smoke_full, P2X_RUB_full_gate | Phase 3 barrier |

The Phase 3 barrier is `P3X_TEST_R0_s44`, `P3X_TEST_R1_s44` and `P3X_TEST_R2_s44`. All lane-1 items carry `ws2_shared_clap: true`. The lane-1 control `P2_RSF_base_s42` (wave 26f) is not in this tree and is used only in the analysis.

## Tests

Lab host, CPU, `nice 19`. Each file is run separately on the final tree. The summary line and rc are in the report.

`tests/test_rubric_port.py` (52 tests) covers:
- sha256 pins of `policy.py` / `train_variant.py`;
- existing code records free of the new modules;
- gold resolution unchanged (146 entries), with rubric-without-keys identical to `train_variant` on every NFT entry and DDPO refused;
- key validation and refusals;
- YAML plan / barrier / prefix / hygiene;
- F1 on a bf16 fake decoder;
- Gaussian init on fp32 masters;
- F2 refusals (r, alpha, steps, shift, precision, init);
- the handler-level F2 FAIL;
- rubric-without-keys trains bit-identically to `train_variant`;
- **evaluated weights:** val/EVD sha256 equal the EMA (or raw) weights of each checkpoint;
- the scope of the `resolve_model` override;
- resume equal to an uninterrupted run (gaussian + EMA);
- the Base EVD sampler;
- gate decisions on synthetic inputs (engineering only).

`test_ext_infer.py::test_handlers_cover_contract` fails on b1ba8eb as well: its expected HANDLERS set predates the Phase 2/3 types. It is reported as FAIL and was not changed.

## Open risks / not verified

- **No real-model run yet.** The smokes are the first. Specifically unverified: the ACE-Step 1.5 stock pipeline at 40 steps / shift 3 through RubricPolicy, own round 0 on the real model, the EMA EVD through the real `gen_set` / `score_set`, the r32 VRAM estimate on the 5070 Ti, and the fp32 path (E2; no item uses it).
- **Full arm controller minutes.** 1560 is above the 600-min lane-0 value of the older YAML tests. The lead must confirm the controller and Slurm limits, or restrict the item. The arm runs only after a gate PASS, which the review estimate makes unlikely.
- **`code_sha256` changes.** Editing `run_ext.py` changes `code_sha256` for every existing item. A re-invoked PASS item loses the idempotent shortcut and re-runs its handler: `train_variant` re-verifies only, `gen_eval` re-scores. Earlier handler additions had the same effect. Trainer code records and checkpoints are unaffected.
- **Existing analysis tools.** `phase2_quality_gate.signed_eval` reads 50-step EVDs only. For the 40-step arms, deltas must be computed from the per-clip files (prereg §7). B3 tools refuse rubric checkpoints, whose code map has two extra files.
- **`train_variant` itself still ignores `ema.use_for_eval`** (unchanged by design). A test refuses any deployable `train_variant` item that sets it; smoke `variants` are exempt.
- **Gate G3 caveat.** The deviation is measured on a different timestep distribution (prereg §5).
