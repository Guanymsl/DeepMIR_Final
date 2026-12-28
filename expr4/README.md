# Expr4: evaluation, blind test, tables and figures

Scope of this part: `eval.py`, `blind_test.py`, `plot.py`, `eval_common.py` (helpers), `configs/eval.yaml`, `tests/test_eval.py`,
`tests/test_blind_test.py`, `tests/test_plot.py`, `tests/synth.py`. Spec: `SPEC.md` sections 5, 6, 8; names and layout: `INTERFACE.md`.
Everything is keyed on `$EXPR4_ROOT` (private data root, never in git).

## Commands (through the single CLI `run.py`)
```bash
python3 run.py --stage eval --part refcache   # right after the data lock: cache reference features only (needs no generated audio)
python3 run.py --stage eval                   # one-to-one check, CLAP / FAD / KL-PaSST, spectral diagnostics
python3 run.py --stage blind_test             # build the questionnaire (public/, private/, README.md)
python3 run.py --stage human_eval             # import responses/*.json|csv, validate, dedupe, tabulate
python3 run.py --stage plot                   # Table 1/2, Figures 1-3 in results/
```
The modules also run standalone: `python eval.py run --root $EXPR4_ROOT [--part refcache]`, `python blind_test.py build|verify|human_eval --root ...`.
Every stage is idempotent. `eval` reuses a feature cache only when the wav sha256 list and the evaluator identity match, so it can be
restarted at any point. `eval/STATUS.json` (`state`: PASS / FAIL, counts, errors) is written by both the full run and `--part refcache`.

## Environments
| extractor | needs | selected by |
|---|---|---|
| CLAP | `laion_clap` (the M3 venv), HF cache with `lukewys/laion_clap` and `roberta-base` (offline) | `$EXPR4_PY_CLAP`, optional `$EXPR4_CLAP_CKPT` |
| VGGish + PaSST | torch, torchaudio, `av_bench` and `hear21passt` sources, hub weights | `$EXPR4_PY_AV`, `$EXPR4_METRICS_VENDOR` (folder holding `av_bench/`, `hear21passt/`, optional `site/` for timm), `$EXPR4_TORCH_HUB` (folder with `checkpoints/`, default torch's own) |

Unset `EXPR4_PY_*` means "the current interpreter". Weights are never downloaded implicitly and are sha256-checked
(`configs/eval.yaml`). The final computation, the blind test and the plots need only numpy, soundfile, pyyaml, matplotlib.

## Evaluator protocol (all frozen)
* Before any metric: the ids of the 3 model folders and of the references must equal the 100 ids of `data/test.csv`, one-to-one
  (no missing, extra or duplicated file; `LOCK.json`, `reference_sha256` and `generation_manifest.csv` hashes are re-verified;
  every clip must be finite, non-silent and 10 s +- 0.05 s). Original WAVs are only read.
* Audio preparation (the HW3 / av-benchmark one): mono = channel mean, DC removed, `torchaudio` sinc resampling, truncated / zero padded to exactly 10 s.
* **CLAP** (up): `music_audioset_epoch_15_esc_90.14.pt` (HTSAT-base + roberta, no fusion), 48 kHz, batch 1; cosine of the L2-normalised
  audio embedding and the L2-normalised **original caption** embedding, per sample, mean over 100; no x100 scaling.
* **FAD** (down): VGGish `vggish-10086976.pth` (av-benchmark port, postprocess off), 16 kHz, 10 frames x 128 per clip. One Frechet
  distance per model between the Gaussians of all pooled frames of its 100 clips and of the same 100 references (mean, covariance ddof 1);
  eigendecomposition form of the matrix square root (real, stable when singular), cross-checked against `scipy.linalg.sqrtm`, covariance
  rank / conditioning recorded. Per-sample FAD is never computed. Reference features are cached once (`eval/cache/av/reference.npz`).
  **Limitation:** 100 clips = 1000 correlated frames in 128 dimensions; the estimate is biased upward and only the ordering of the
  models on the same references is meaningful. The prompt bootstrap CI and a split-half reference value are reported as context.
* **KL-PaSST** (down): `passt-s-f128-p16-s10-ap.476-swa.pt` via `hear21passt.get_basic_model(mode="all")`, 32 kHz, 527 AudioSet logits.
  Per prompt `KL(softmax(reference) || softmax(generated))` (av-benchmark `kl_softmax`; float64 log-softmax, no epsilon), reference of the
  same prompt; mean over 100 prompts (per-sample values in `per_sample_metrics.csv`).
* **Spectral diagnostics** (analysis only, never in Table 1): centroid, rolloff85, hf_ratio (> 4 kHz energy share), bw30 (effective bandwidth),
  defined in `spectral_metrics`, for test audio, references and every `runs/<method>/val/round_XXX` clip.
* Outputs in `eval/`: `per_sample_metrics.csv`, `set_metrics.json` (means, SD, bootstrap CIs, paired differences vs A0, protocol, runtime,
  limitations), `spectral_diagnostics.csv`, `STATUS.json`, `cache/`.

## Resources (measured with the real models on synthetic 10 s clips, login-node CPU, 4 threads, nice 15)
10 prompts x (3 models + references) = 40 clips took 54 s wall in total: CLAP 0.12 s / clip, VGGish + PaSST 0.60 s / clip, plus ~15 s model loading.
Extrapolated to 100 references + 300 clips: about 6 min on 4 CPU threads (CLAP ~50 s, VGGish + PaSST ~4 min, final statistics incl. bootstrap < 1 min);
on the 5090 node (device auto -> cuda) an estimate of 1-2 min, dominated by loading and file I/O (not measured: no GPU job was submitted).
Peak RSS 3.7 GB, VRAM < 3 GB (estimate); the reference cache (`--part refcache`) costs about a quarter of the above.

## Blind test
`blind_test/public/` is a static offline page: `index.html` (questions embedded, no external requests), `questions.json`,
`audio/qNN/{A,B,C}.wav`. Local start: `cd blind_test/public && python -m http.server 8000`, open `http://localhost:8000/index.html`
(opening the file directly also works). 20 items x 3 clips, three single-choice questions per item, progress in `localStorage`,
completeness check on Submit, export JSON / CSV, anonymous random respondent ID.
* Fixed-seed Latin-square assignment: each model is at each of A / B / C 6 or 7 times; question order shuffled; file names anonymous;
  clips re-encoded as bare PCM_16 WAV (no tags), original rate and channels, no loudness change (RMS is recorded in the private mapping).
* `private/answer_mapping.csv` is the key and stays outside `public/`. `build` runs `verify_build`: nothing identifying in `public/`,
  one clip per model per question, clean RIFF headers, and un-blinding restores each model's clip.
* Limitation: raw outputs, original loudness kept (spec: no repair); loudness differences may bias votes.
* Text shown to listeners is `gen_prompt` (the exact text the models received); CLAP uses the original caption. Change `eval.blind.prompt_column` to alter this.
* Rebuilding with the same seed gives the same mapping and version; building is refused if responses exist for another version.
* `human_eval`: accepts `blind_test/responses/*.json|csv`; rejects (and reports) wrong schema / version, unknown or missing question
  ids, invalid votes; drops duplicates (same respondent ID, or identical answers); per dimension reports votes / valid votes per model in %,
  respondent-bootstrap 95 % CI, position shares, number of respondents and the 33.33 % baseline. With no valid response only the
  Pending table is written. Nothing is ever simulated.

## Tests
`cd expr4 && python -m pytest tests -q` (CPU only, synthetic audio; no model weights are needed).

## Public-copy note

The committed `configs/data.yaml` replaces the name of one excluded pool (the frozen holdout of earlier work) with the
placeholder `frozen_candidate_list`; nothing else differs. The locked Expr4 run used the original file
(sha256 `adfda801819ce7c32007ccc5dfcbe2ae3694874b164e90ba4a6e4db0c2acc571`), so `LOCK.json`'s `config_sha256` matches the original, not the public copy.
