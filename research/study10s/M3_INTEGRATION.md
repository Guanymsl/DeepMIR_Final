# M3 integration: adapter revision 2, training-environment parity, gate v1 and v2 (2026-12-16)

**Gate verdict: still NOT_ACCEPTED (v1 and v2).** The pre-registered thresholds and `rm/rm_validation.py` were not changed.
`2_compat10` went FAIL to PASS through an adapter fix; `1_fields` still FAILs because 2 licence fields only the M3 author can supply
are missing; ranking and hacking stay WARN. Formal Track A training uses M3 under a recorded user waiver
(`docs/M3_TRAINING_WAIVER_2026-12-16.md`), labelled "M3 (gate NOT_ACCEPTED; licence fields pending)". **No trained checkpoint and no training
result exist yet.** Everything below is scoring-only or engineering evidence.

Object under test: Robust_RM commit `087c9469983385c6066f32139e672bbfa43f5a62`, `M3_best.pt` sha256 `07e44165…`.
First validation: `M3_VALIDATION.md` (adapter revision 1). This file adds revision 2 and the training-environment route.

## 1. Stage results (revision 1, cluster scoring-only run, 320-clip instrumental pool)

| stage | result |
|---|---|
| S1 parity | Adapter on CUDA vs official on CPU: max abs diff 0.0025. Adapter on CPU vs official on CPU: 0 / 2.4e-7. Official CUDA path differs from official CPU by up to 0.22 (TF32 left on); the adapter disables TF32. Use the adapter, not `score_audio(device="cuda")`. |
| S2 pool (320 clips) | No NaN; mean -0.76, sd 0.84, range -4.35 to 0.62. Within-prompt sd 0.68, between-prompt sd 0.47 (between share 0.30). Repeat max diff 0. 0.035 s per clip. |
| S3 prompts | Own minus deranged prompt: +0.009 [-0.146, 0.171], own higher in 48.8 %. Instrument-word swap: -0.014 [-0.073, 0.050]. The text input has no measurable effect. |
| S5 degradations (40 clips, in reference-sd units) | Noise, clipping, dropout: monotone decreases (-0.4 to -2.4). Hum: penalised but anti-monotone. **Low-pass 6 kHz +0.20 and 4 kHz +0.25 (CI above 0)**; 2 kHz -0.16; 1 kHz -0.81. MP3 64 kbps +0.13; 16 kbps -0.27. |
| Within-prompt Pearson with other scorers | Audiobox PQ 0.54, CE 0.66, CU 0.60, PC 0.21; old RM 0.65; CLAP-LAION 0.43, CLAP-HW3 0.21, MuQ-MuLan 0.21. |
| BoN (pre-registered primary arm) | sigma_w 0.687; R(N) = 0.56 / 0.97 / 1.28 / 1.54 at N = 2 / 4 / 8 / 16; R16 inside the band, below the Gaussian 1.766. |

## 2. Gate v1 to v2 (same thresholds, same `rm_validation.py` sha256 `482c7721…`)

| item | gate_v1 (revision 1) | gate_v2 (revision 2) | note |
|---|---|---|---|
| 1_fields | FAIL (4 missing) | **FAIL** (2 missing: `licence_weights`, `licence_training_data`) | needs the M3 author: `docs/TEAMMATE_REQUEST_M3.md`; evidence for the other 2 in `docs/M3_FIELDS_EVIDENCE.md` |
| 2_compat10 | FAIL | **PASS** | batch-vs-single difference 6.57e-4 to 0; 9.9 / 10.1 / 30 s inputs accepted |
| 3_repeat | PASS | PASS | |
| 4_stats | PASS | PASS | sd 0.98 |
| 5_ranking | WARN 0.696 | WARN 0.696 (CI lower 0.654) | AIME test accuracy; old RM 0.699; possible contamination (TuneJury pre-training includes AIME pairs) |
| 6_probes | PASS | PASS | |
| 7_hacking | WARN MEDIUM | WARN MEDIUM | follows from the weak ranking |
| 8_freeze | PASS | PASS | new FREEZE written by `rm_validation` itself |
| **verdict** | **NOT_ACCEPTED** | **NOT_ACCEPTED** | |

Why the verdict stays NOT_ACCEPTED, in plain terms:
- two licence fields are missing and are not invented (the M3 repo has no LICENSE file; M3 inherits CC-BY-NC-4.0 terms from its TuneJury initialisation);
- ranking accuracy (0.696) is no better than the old RM's, and the AIME-test overlap with TuneJury pre-training is not excluded;
- M3 ignores the prompt text (S3) and rewards a 4 to 6 kHz low-pass (S5), which is why the reward-hacking monitor is pre-registered (`docs/REWARD_HACKING_MONITOR_PREREG.md`).

Correction to `M3_VALIDATION.md`: the gate_v1 `2_compat10` FAIL was not caused by the strict 10.0 s length refusal. `check_compat10` sets its
status from shape, finiteness and batch-vs-single difference only (tolerance max(1e-6, 1e-4 sd) = 8.5e-5). The measured 6.57e-4 came from
batch non-invariance under CUDA fp16 autocast (the official encoder batches CLAP across clips and MERT in pairs). A crop/pad option alone would not
have passed it.

## 3. Adapter revision 2

- Scores one clip per official call (batch-invariant) and adopts the official first-30-s length rule.
- On all 320 pool clips (exactly 10.0 s, 48 kHz stereo) revision 2 equals revision 1 at batch size 1 **bitwise**, also at batch 8.
- 9.9 s, 10.1 s, 30 s and 35 s inputs: bitwise equal to official `score_audio` on CUDA (deterministic scope) and on CPU; 35 s is cropped to 30 s.
- S1 (v2): batch 1/4/8/16 bitwise identical to each other. The official CUDA path still differs by up to 0.245 (cuDNN TF32), not an adapter effect.
- S3 (v2): unchanged (+0.0088 [-0.146, 0.171]).
- Frozen file hashes: `reward_adapter.py` `bf62b133…`, `rm_validation.py` `482c7721…`, `m3_score_server.py` `23946430…`; gate_v2 FREEZE `fef1f51d…`.
- Limits: bitwise equality with official M3 holds only for 48 kHz input with at most 2 channels (the gate's mono 16 to 48 kHz AIME items are resampled first, in v1 and v2 alike); training audio is unaffected.

## 4. How training reaches M3: subprocess transport

Pre-declared before any parity run: training-environment scores must be within 5e-3 of the M3-environment reference on the same 320 clips, and the
subprocess route must additionally be bitwise identical to revision 2 run in-process in the M3 environment.

| route | result | decision |
|---|---|---|
| **Subprocess** (`TEAM_RM_TRANSPORT=subprocess`): training-venv client, M3-venv server on the same GPU | **bitwise identical to revision 2 on 320/320 clips** (max diff 0.0). Against the revision-1 batch-8 reference: max 1.278e-3, mean 2.35e-4, which is exactly revision 1's own batch effect. | **chosen** |
| Overlay (M3 packages imported into the training process) | passed the 5e-3 tolerance on the first attempt (max 3.07e-3; 0 of 320 bitwise) | not chosen: not bitwise, process-wide side effects, indistinguishable by `verify_freeze`. Training refuses it. |

- Server cost: 9.3 s start-up; 0.043 s per clip at batch 8; 2.70 GB GPU memory plus the CUDA context (RTX 5070 Ti).
- Failure and lifetime tests F1 to F6 all PASS: NaN input raises and the server keeps serving; server kill raises and every later call raises; parent kill
  removes the server within 0.2 s (also when a forked child holds the pipe); same GPU; clean close rc 0; call deadline raises and the client stays unusable.
- An independent read-only review found issues (client broken-state on any mid-call exception including KeyboardInterrupt, write deadlines, header-length cap,
  start-up error handling, env scrubbing); all were fixed before the final job.

## 5. Open issues (not verified or not fixed)

1. `train10.verify_freeze` checks weights, evaluator hashes and preprocess, **not the gate verdict**. Training with M3 therefore rests on the recorded waiver.
   The Phase 22 launcher adds a guard: adapter `info()` (minus server/transport) must equal the FREEZE `adapter_info`, which pins `microbatch`.
2. `overlap_with_study_prompts`: 0 exact / 0 normalised matches between M3's own fine-tuning and held-out prompts and our 1314 / 78 / 20 instrumental prompts
   (counts only). **Not compared:** TuneJury's pre-training prompts (about 17.5K pairs, not in the Robust_RM repo). The field passes the gate's emptiness test with this gap open.
3. Revision 2 passes +/-1-sample clips unchanged (revision 1 padded or cropped). Exactly 10.0 s clips are identical.
4. Not run: multi-threaded use; the server under a different Slurm environment than the parity job; S5 under revision 2 (it uses 10.0 s clips, unchanged).
5. No trained checkpoint has been scored. All claims about M3 as a training reward are still prospective.
