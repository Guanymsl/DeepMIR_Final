# Phase 2X wave 26j — seed replication (s43/s44) of the 26f, 26g, 26i single-seed arms

Written 2026-12-21 ~09:40Z.

**Run status when this was written:**
- No XM, REG or Rubric arm had run.
- RSF s42 had finished `smoke`, `base`, `pooled`, `lr3e4` and `cref1e3`.
- AR2 had finished `smoke` and one control and was running `piemadb_d12_s42`.
- The author has not read any RSF or AR2 s42 metric. The RSF/XM/RUB rule below replicates every arm whatever its outcome, so no arm is selected by result.

**Why this document exists:**
- `PHASE2X_W26F_PREREG.md` (RSF, XM) and `PHASE2X_RUBRIC_PREREG.md` (single factors) both say a seed follow-up needs its own prereg, with a mechanical condition written before deployment.
- `PHASE2X_AR2_PREREG.md` §5 and `PHASE2X_REG_PREREG.md` §7 already fix their own replication gates. This wave only implements those gates as controller items; it changes no threshold.

**Code change:** two gate modes in `ext/phase2_quality_gate.py` (Part B). Training code, the formal paths and the evaluation are unchanged. Every existing item runs from its own pinned bundle.

## Part A — outcome-independent replication (22 items)

| Track (source prereg) | s42 arm | Card (lane) | Replicates |
|---|---|---|---|
| XM (26f §B) | `P2_XM_nft_c4428em6_s42`, `P2_XM_ddpo_b903em6_s42` | RTX 5090 (0) | `_s43`, `_s44` each |
| Rubric single factors (Rubric prereg A) | `P2X_RUB_r32a64g_s42`, `P2X_RUB_k40s3_s42`, `P2X_RUB_ema09_s42` | RTX 5070 Ti (1) | `_s43`, `_s44` each |
| RSF (26f §A) | `P2_RSF_{base, pooled, lr3e4, cref1e3, ts39, p8bstd}_s42` | RTX 5070 Ti (1) | `_s43`, `_s44` each |

**Mechanical condition:** a replicate starts only after its own s42 arm is PASS: the controller `after`, i.e. the run plus verification, EVD included.
- An arm that FAILs after controller retries is not replicated, and that is recorded.
- No other condition applies, and none depends on a metric.

**YAML rule:** each replicate is its s42 YAML with only these fields changed, enforced by test:
- `overrides.seed` (43 or 44). In `apply_overrides` this sets both the run seed and `train.lora.init_seed`, so the Gaussian LoRA init of `r32a64g` is redrawn per seed as well.
- `id`, `question` and the header comment.
- `controller.priority`.
- `controller.after`, which gets the s42 arm prepended.

Lane-0 replicates inherit the P3X s44 barrier through their s42 arm. `ts39` and `p8bstd` also keep their `after_ended` on `P3X_TEST_STATS_s43/s44`.

**Order:**
- Lane 0: priorities 200–203.
- Lane 1: priorities 220–237. The whole s43 set runs first, ordered RSF base, the three Rubric factors, then the other RSF arms. The s44 set follows. If time runs short, one complete replicate seed exists before the second one starts.

## Part B — gates that were already preregistered, now controller items

**AR2 (§5, including amendment A1, thresholds unchanged):**
- One gate item per V2 arm: `P2X_AR2_rep_gate_pirl` and `P2X_AR2_rep_gate_piemadb` (lane 1, priorities 214–215).
- Each runs the reviewed `ext/analysis/p2x_ar2_gate.py` on the arm, the same-card PI control `P2X_AR2_ctl_pi_d12_s42` and the c=1 control `P2_WS2_strong_s42_u200`.
- PASS iff G1 ∧ G2 ∧ G3. A PASS releases the four replicates already written in `ext/gated/`, moved unchanged into `ext/experiments/` with only the gate added to `after`, plus priority and comment (216–219).
- Not qualified → the gate ends FAIL and its replicates never start.
- Procedural change only: §5 said to move the YAMLs in by hand after evaluating. The controller now applies the same decision, so it no longer depends on a local session.

**REG (§7, thresholds unchanged):**
- `P2X_REG_rep_gate_ddpo` evaluates G1 ((c) vs (a)), then G2 on P_DDPO = ((b), (a)).
- `P2X_REG_rep_gate_nft` evaluates G2 on P_NFT = ((e), (d)).
- Both are lane 0, priorities 204–205.
- G1 reads (c) through `after_ended`, so a FAILed (c) is judged HOLD rather than blocking the gate.
- A PASS releases `P2X_REG_<X>_s43/_s44` and `P2X_REG_<N>_s43/_s44` (206–213). These are copies of the s42 YAMLs with only seed, id, question, comment, priority and `after` changed. (c) is never replicated.

Each gate writes every number it used and every condition's truth value to its decision JSON.

## Analysis (recorded now; descriptive)
- **Per seed:** the same comparisons as each source prereg.
  - RSF and Rubric factors: versus `P2_RSF_base_s4x` of the same seed and versus the same-card Base.
  - XM: versus the formal DDPO / NFT runs of the same seed and their Base.
  - REG and AR2: as in their own documents.
  - Metrics: the existing paired bootstrap for ΔM3, ΔCLAP, ΔKL-PaSST and ΔFAD, the GQ verdict, LoRA drift and reference deviation.
- **Across seeds (s42–s44):** the per-seed paired differences, their mean, and the number of seeds whose difference has the same sign (k of 3).
  - Three seeds support only "same sign in k/3 seeds"; this wave makes no significance or causal claim.
  - An arm with a missing seed is reported with the seeds it has.
- **Unchanged:** existing GQ rules and tolerances, FAD upper bound +0.50 included. The final test set is not used.

## Compute (estimates from the source YAMLs)
- **Lane 0:** XM 4 × ~50 min ≈ 3.3 GPU-h. REG adds at most 8 runs (≈ 5.5 GPU-h, as estimated in the REG prereg), only if a gate passes.
- **Lane 1:** 1850 min ≈ 31 GPU-h for Part A. AR2 adds at most 4 × 51 min if a gate passes.
- **Known cost:** a `p8bstd` replicate holds the 5070 Ti for about 400 min, with a 1200-min limit. An item deployed later with a higher priority, such as the Phase 3 Extension if its consent arrives, waits for the running job to end; the controller never preempts.

## Not changed
No threshold, tolerance, LR, reference, EMA or timestep setting of any existing arm. No new arm. No Phase 3 item. The teammate's Phase 3 specification is untouched.
