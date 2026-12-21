# Expr4 Phase 3, Stage 0: offline reward evaluation (code)

Stage 0 scores existing audio only. It does not generate audio, does not train, and never requests a GPU. Everything
runs as cluster CPU jobs, driven by `s0driver.py`. A laptop is needed only for the optional Audiobox GPU parity
check. Audio, score caches and logs live in `<WORK>` (= `<SHARED>/phase3_stage0`) on the cluster. The repo holds
code, tables and figures only.

## Files

| File | Role |
|---|---|
| `s0common.py` | Shared definitions: sources (item / model filter), corruption variants, paths, CSV / WAV helpers, the priority-ordered clip table, work claims |
| `build_sources.py` | Collects the 6 × 100 clean D100 clips and the X06 Base BoN pool. Re-hashes every file against its item manifest and attaches the GPU EVD M3 |
| `make_corruptions.py` | 8 deterministic corruptions per clean clip (`--source KEY`). Uses the reviewed `ext.probe.fft_filter` and the BS.1770 code from `ext.matched_filter_probe` |
| `score_m3.py` | M3 (Robust_RM 087c9469, `M3_best.pt` sha256 07e44165…) on CPU, in the M3 venv, through the reviewed `reward_adapter.TeamRM` (revision 2, microbatch 1) and the official objects. Text = D100 `gen_prompt` |
| `score_audiobox.py` | Audiobox Aesthetics CE/CU/PC/PQ: official safetensors (sha256 a5a3c241…), vendored `audiobox_aesthetics` 0.0.4, official 16 kHz / 10 s windowing. `--device cpu` (Stage 0) or `cuda` (parity only) |
| `parity_ab.py` | Same-file Audiobox parity between two score CSVs |
| `analyze.py` | Calibration (PROVISIONAL or `--calibration calibration.json`), z / AB / R1 / R2, paired bootstrap deltas, correlations, source separation, M3 and Audiobox parity, the pre-registered gate, and the BoN variance / advantage simulation |
| `s0driver.py` | Job driver: `start`, `tick` (fills free CPU windows with resumable scoring chunks; heartbeat every 15 min; runs `aggregate` once everything is scored) and `status` |
| `run_job.sh` | Slurm wrapper: `sources`, `corrupt`, `chunk m3|ab`, `tick`, `analyze`, `interim`, `aggregate` |
| `../plot_results.py` | The single Matplotlib script for all Phase-3 figures (reads CSVs only) |

## Commands (on the cluster login node, in `<WORK>`; `env.sh` holds the site paths)

```bash
# one-time: copy code into <WORK>/code; env.sh exports P3S0_SHARED, P3S0_WORK, P3S0_EXPR4 (reviewed expr4 copy),
# P3S0_M3_REPO (Robust_RM overlay: code copied, checkpoints/data/study/.git symlinked, private cache),
# P3S0_M3_ADAPTER, P3S0_AB_PYLIB, P3S0_AB_SNAPSHOT, P3S0_NODES="<GPU_NODE>:8:48,<GPU_NODE_2>:10:12", PY_EVAL, PY_M3
source env.sh
$PY_EVAL code/s0driver.py start     # sources -> 6 corruption jobs -> scoring chain -> aggregate
$PY_EVAL code/s0driver.py status    # remaining clips, my jobs, free windows per node
touch STOP                          # halt the chain (running chunks finish)
# interim tables + figures from whatever is scored so far:
sbatch -p gpu --nice=100 --nodelist=<GPU_NODE> -c 1 --mem=1500M --time=15 --chdir=$P3S0_WORK \
       --output=logs/%x_%j.out -J p3s0_interim code/run_job.sh interim
# re-run everything downstream with the official calibration (one command; no rescoring):
sbatch ... code/run_job.sh aggregate --calibration <path>/calibration.json
```

Outputs: `<WORK>/out/tables/` (`offline_reward_scores.csv`, `table02_offline_robustness.csv/.md`,
`table_s0_*.csv/.md`, `stage0_summary.json`, `calibration_used.json`) and `<WORK>/out/figures/` (fig01–fig08 PDF +
PNG). These are copied into `expr4/phase3/tables/` and `expr4/phase3/figures/`.

Audiobox GPU parity (laptop, optional): copy the vendored package, the weights snapshot and ≥ 50 listed WAVs, then run
`score_audiobox.py --device cuda --clip-list <list> --tag parity[no]tf32 [--no-tf32] --out-dir <dir>`. Upload the CSV
to `<WORK>/scores/ab_cuda_*.csv`; `analyze.py` writes `table_s0_audiobox_parity.csv`.

## Scheduling rules

- Every job is a CPU job: `-p gpu --nice=100`, no `--gres`.
- My concurrent CPU / memory per node is capped by `P3S0_NODES`.
- A chunk's time limit ends 5 minutes before the next planned start of any other job on that node (`squeue --start`).
  So the backfill never delays a queued GPU job.
- Scorers stop at `--budget-min`. They resume from their CSV caches, and per-clip claims prevent duplicate work.
- Three failed chunks write `STOP`.

## Definitions

- **Corruptions:** see the docstring of `make_corruptions.py`.
  - **LPF:** loudness-matched at 8 / 6 / 4 kHz, plus a raw 4 kHz version.
  - **Gaussian noise:** SNR 20 / 10 dB, with the noise seed shared across sources per prompt.
  - **MP3:** 64 / 32 kbps CBR, libsndfile 1.2.2 (LAME / mpg123), time-aligned by cross-correlation.
- **Calibration and rewards:** see the docstring of `analyze.py` (spec section 5 formulas).
