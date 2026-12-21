# Failure / correction log (overnight 2026-12-13)

Every bug or wrong turn tonight, including ones fixed before results were used.

1. **E1 RNG seeding was not reproducible.** First draft seeded per-clip noise with `hash(p.stem)`,
   which changes between Python processes (PYTHONHASHSEED). Fixed before the full run:
   `np.random.default_rng([20261213, zlib.crc32(stem), ord(family)])`.
2. **E1 dead code.** An `… if False else …` splice expression left from editing; removed. Added `--out`.
3. **Audiobox Aesthetics and LAION-CLAP are not installed locally** (`audiobox_aesthetics`,
   `laion_clap`, CLAP HF weights absent). Not downloaded (no permission for downloads tonight).
   Replacement: MuQ-MuLan-large (cached) for alignment; finished cluster Audiobox scores read-only.
4. **E3 KeyError.** Codex's offset file labels arms `A3/A6/B1/A6_perm`; the regen labels are
   `budget2560_*`. Mapped explicitly; rerun.
5. **E5 Body-Gate metric was wrong in the first run.** "Body increased" counted any increase
   `> 1e-9`, so second-order increases after an exact first-order projection were counted as
   failures (disp_gate looked worst, 90 %). Replaced by (a) first-order increase along the actual
   AdamW displacement with a relative tolerance and (b) realised increase > 0.1 % of the body loss;
   added a β sweep so gates are compared with a plain re-weighted objective (Pareto). Only the
   corrected numbers are reported.
6. **E5 annealing trigger "tail−body gap ≥ 0" never fired** in 640 updates for any run (A6 EMA gap
   rose from −1.38 to −0.13 but stayed negative). Replaced by a causal rise trigger (EMA gap 0.3 above
   its update-40 value). Both versions are recorded; the threshold 0.3 was picked after seeing the
   A6 curves of these same five runs, so the trigger timing is in-sample (stated in the results).
7. **Polarity is not a sham for this RM.** `N_sham_polarity` changes rewards (smoke: body −0.012,
   tail −0.039, max 0.116). Reported as a finding about the RM, not used as a null control.
8. **MuQ-MuLan pads short windows.** It embeds 10-s clips; a 6-s window is padded by repeating its
   own first 4 s. Same for every window/arm; documented, not corrected.
9. **1280-budget audio does not exist locally** (`quality1280/` holds LoRA states and scores only).
   Not generated on the cluster. See OVERNIGHT_HANDOFF_TO_CODEX.md for the exact request.
10. **The post-E1 chain never ran (lost ~9 h of wall time for E2/E3/analysis).**
    `scripts/pipeline_after_e1.sh` waited for E1 by searching process command lines for
    `e1_rm_stress.py`; its own PowerShell probe contained that string, so it always matched itself
    and the loop ran to its 4-h cap ("timeout waiting for E1"). E1 itself finished normally
    (7,086 rows, every family/seed/arm complete). E2, E3-final and the analysis were run by hand
    after 09:50 (user: continue locally; cluster GPU untouched). Fix for next time: wait on the PID.
11. **E1 duplicate rows.** Resume re-appended a few L-family rows (≤4 per arm); the analysis keeps
    the last row per (seed, arm, clip, condition).
12. **Independent check (10:20) found narrative errors; every number it recomputed from raw data
    (E8, E9, E1, E2b, E10) matched.** Fixed in the 10:40 revision:
    (a) "the RM cannot see the body degradation" was wrong: only the whole-clip mean misses it,
    RM body24 sees it (−0.18 / −0.19); (b) deviation and gradient-norm ranges came from s45/s46
    only but were quoted in a 10-seed context; A3 also drifts 3–8× (9/10 cross ×4), A6 39–90×;
    (c) my λ patch (00:30) duplicated Codex's c015f9d (02:14) with a conflicting config format and
    no longer applies to HEAD 9ad3b1f → superseded; I also had not read Codex's s50 switch trial;
    (d) off-by-one in the τ formula (all reported indices are 0-based); (e) E1 prompt count
    misstated (20 per seed × arm, not 40); (f) unlabeled s45-only A6−A6_perm, unlabeled λ-SD
    conditions, overstated CLAP claim, E5-vs-E9 gap-trigger definitions differ.
    Lesson: before writing a patch for a repo another executor is committing to, re-read its HEAD.
