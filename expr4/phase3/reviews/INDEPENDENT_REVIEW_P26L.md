DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 4505c30126a5bb3e8796ceaf8b195ed3334baf1f7718808cbf848e18cf49b6ed (735 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review of wave 26l (bundle expr4_phase3_w26l_v1, source c5798f4 on codex/w26l)

I did not write any of this. What I reviewed:
- the candidate folder `tmp/expr4_phase3_wave26l/`;
- the worktree `expr4_w26l` (clean, HEAD c5798f4);
- the candidate bundles of waves 26f, 26j and 26k, which hold the controls' code.

I did not touch the live controller and I did not deploy.

## Verdict

**ADOPT. No blockers.**

The deployment is clean:
- the wave appends exactly 9 items and changes nothing else;
- the bundle is byte-identical to the committed tree, minus the usual exclusions;
- every arm resolves to exactly the preregistered LR, c_ref and seed.

The design can answer the stated question. Its controls run on the same card, with the same recipe, budget and seeds.

The prereg's analysis rules have gaps (S1–S5 below). Close them with a dated amendment written before the first 26l arm reaches its EVD:
- given the queue position, that is at least 2–3 days away;
- none of the gaps changes what runs, so the amendment does not need a rebuild;
- if the bundle is rebuilt instead, the manifest above no longer applies and this review must be redone.

## Blockers

None.

## Science findings (non-blocking; amend `ext/docs/PHASE2X_W26L_PREREG.md` before any 26l EVD exists)

**S1. The "rescue" label has no branch for a seed whose control did not collapse. CI level, sign convention and FAIL handling are left implicit.**
- **Where:** prereg lines 39 and 59–61.
- **Why it matters:**
  - The collapse has been seen on one seed only (s42).
  - Q4 found the weak-reference FAD penalty strongly seed-dependent: the FAD interaction is +10.7, +4.4 and +2.9 for s42, s43 and s44 (`ext/docs/PHASE2_INCREMENT_2026-12-20.md:126`).
  - Suppose `P2_RSF_lr3e4_s43` does not collapse. Then criterion 1 (ΔFAD vs lr3e4, upper CI < 0) fails for every arm, and that seed is labelled "no rescue" although there was nothing to rescue. That counts against both "replicated" and P1.
- **Not stated:**
  - Δ = arm − control.
  - The CI is the 95 % percentile interval of the existing paired bootstrap.
  - The EVD used is the one at round 125.
  - What happens when something ends FAIL:
    - an arm ends FAIL on a guard (for example `silent_rounds`);
    - a control ends FAIL;
    - a replicate never starts because its s42 arm FAILed (line 39).
  - The last case means the replicate gate is not fully outcome-independent for catastrophic outcomes. The risk is low: `P2_RSF_lr3e4_s42` collapsed and still PASSed.
- **Minimal fix (text only):** add to lines 59–61:
  - "Δ = arm − control. The CI is the 95 % percentile interval of the existing prompt-paired bootstrap (default_rng(42), 4,000 draws, FAD on the first 1,000), computed on the round-125 EVD."
  - "A seed is 'n/a (no collapse)' when its `P2_RSF_lr3e4` has ΔFAD vs `P2_RSF_base` with upper CI ≤ +0.50. Such a seed is excluded from k, and the result is reported as k/n, n = evaluable seeds."
  - "An arm that ends FAIL, or whose replicate never ran because its s42 arm FAILed, is 'no rescue (FAIL)'. A control that ends FAIL makes its seed not evaluable."
  - "'Replicated' needs 3 of 3 evaluable seeds."

**S2. "Rescue" is judged on FAD alone, so an arm that simply stops learning also qualifies. CLAP, the other metric that collapsed, is ignored.**
- **Where:** prereg lines 59 and 68.
- **The risk is concrete:**
  - B3 found the c = 1 anchor self-limiting. In c = 1-trained runs the reference gradient stays at 0.1–0.2 of the policy gradient (`PHASE2_INCREMENT_2026-12-20.md:188-189`).
  - Q4 found that strong reference returns FAD and KL to near Base (`:133`).
  - An arm that hardly leaves the reference has about the Base model's FAD. That is at or below `P2_RSF_base`'s FAD, so criterion 2 passes trivially.
  - In `lr3e4_s42` the collapse in CLAP (0.059 vs 0.231) is as large as the collapse in FAD.
- **What is already there:** ΔM3 and ΔCLAP vs `P2_RSF_base` are in "Reported" (line 51). The gap is in how the label is read, not in the data collected.
- **Minimal fix:** fix the label's qualifiers now, before any result:
  - "rescue" also requires ΔCLAP vs `P2_RSF_base` lower CI ≥ −.01, the GQ CLAP margin;
  - it is printed as "rescue with reward retained" only if ΔM3 vs `P2_RSF_base` lower CI ≥ −0.05, the M3 margin of AR2 G3 (`PHASE2X_AR2_PREREG.md:66`);
  - otherwise it is printed as "rescue (reward reduced)".
  - Any other thresholds are acceptable if they are fixed now.

**S3. Interim-look selection: criterion 1 is effectively settled on s42 already, and P1 can be met with s42 plus one other seed.**
- **Where:** prereg lines 5–19, 59 and 68.
- **The problem:**
  - `P2_RSF_lr3e4_s42` was looked at and motivates the wave because it collapsed (FAD 26.1 vs 8.5).
  - On s42, any arm that does not collapse beats it.
  - If part of that collapse was an extreme draw, s42 comparisons against it lean toward "rescue".
  - Line 18 says the observation "is not used as" a result, yet it is the s42 comparator inside the label.
- **Why the design still holds:**
  - The binding criterion 2 (vs `P2_RSF_base_s42`) is not selected.
  - The s43/s44 controls were fixed before the look: 26j Part A was written when "the author has not read any RSF … s42 metric" (`PHASE2X_W26J_PREREG.md:9`).
- **Missing from the disclosure:** the Q4 2×2 and the B3 decomposition were already known (`PHASE2_INCREMENT_2026-12-20.md:101-133, 151-191`). They show that at LR 1e-4 strong reference returns FAD and KL to near Base. They, together with the 26f look, are the real prior for P1.
- **Minimal fix:**
  - state that criterion 1 carries no information on s42;
  - report P1 as written, and also restricted to s43/s44: P1 "confirmed" only if both s43 and s44 are "rescue";
  - add one disclosure line naming the Q4 and B3 results as known.

**S4. The disclosure contradicts itself on GQ.**
- **Where:** line 16 says "No bootstrap or GQ had been run yet"; line 64 says "The control itself fails GQ vs Base".
- **Possible readings:**
  - GQ was computed for a control. That is an extra look and belongs in the disclosure.
  - The sentence is an inference, from point values or from strict GQ's independent-gain conjunct, which formal NFT has never met.
- Line 64 also does not say which control it means.
- **Fix:** name the control and say how its GQ failure is known.

**S5. Predictions and the dose rule need tighter wording.**
- **P1 (line 68):** its second clause, "its FAD sits within +0.5 of the control", follows from the label already, and "the control" is not named (presumably `P2_RSF_base`).
- **P1 vs P2:** P2 (line 69) uses the point estimate ΔFAD > +0.5, while P1 uses the CI, so a seed can satisfy neither. That is acceptable, but say how "neither" is reported.
- **P2's mechanism:** a c = 1 failure does not show that the collapse is "driven by step size rather than by drift". B3 shows the anchor grows with drift and is weak early: the c = 1 gradient ratio is 0.025–0.22 at round 50 (`PHASE2_INCREMENT_2026-12-20.md:169-178`). c = 1 may simply act too late within 125 updates. Line 63 ("Nothing is called a cause") covers the report, but P2's wording should not later be quoted as a mechanism.
- **P3 (line 72) and the dose fraction (line 62):**
  - P3 gives no seed count.
  - The fraction (arm − base)/(lr3e4 − base) becomes undefined or unstable when lr3e4 − base ≈ 0. That is likely for M3, whose direction under weak-reference NFT flips by seed (`:128-133`).
  - Fix: "between" means the fraction lies in [0, 1] on a seed, reported as k/3; the fraction is "n/a" when the CI of (lr3e4 − base) contains 0.
- **No prediction for `lr3e4_c1e2`:**
  - By the linear scaling that line 70 itself uses, c_ref 1e-2 is at most ≈ 1.6e-2 of the policy gradient.
  - So "no rescue" is the default expectation unless drift is very large.
  - Writing that down costs one line.
- **Line 70's figure:** "≈ 1.6e-4 of the policy gradient" is the maximum of the measured range (formal s42 run, round 200; `:170, :182`), not a typical value.
  - At round 50 the formal ratio is 2.5e-6 to 2.2e-5.
  - "Comparable in scale" holds only at large drift (round 200, ratio 0.7–1.55).
  - For a 125-update wave this weakens rather than strengthens the stated expectation of P1.
  - Fix: cite the range.

## Deployment and controls findings (non-blocking)

**C1. Every arm–control pair crosses bundles. The recipe is the same in function but not in code digest; disclose this and check it at analysis time.**
- **Which bundles:**
  - controls: s42 from `expr4_phase3_w26f_v1`, s43/s44 from `expr4_phase3_w26j_v1`;
  - all arms: from `expr4_phase3_w26l_v1`.
- **What I diffed, 26f → 26l:**
  - Changed: `ext/gen.py`, `ext/phase2_quality_gate.py`, `ext/run_ext.py`, `ext/train_variant.py`.
  - Every hunk is opt-in:
    - the `p3:` model spec;
    - new gate modes and item types;
    - `reference_term`;
    - AR v2 controllers;
    - the v1 DDPO backend.
  - None of it is reached by `learning_rate`, `nft.reference_coefficient`, `seed` or `rounds`, and the code that resolves those keys is unchanged.
  - Byte-identical: `train.py`, `algorithms/*`, `common.py`, `eval*.py`, `reward.py`, `inference.py`, `configs/*`, `ext/estimators.py`, `ext/sampling.py`, and the launcher `expr4_p23b_v2` (93edf0e6, the same in 26f, 26j and 26l).
- **26j → 26l:** only `ext/gen.py`, `ext/phase2_quality_gate.py` and `ext/run_ext.py` changed (the 26k additions).
- **Shared rollouts:** rollout seeds depend only on (seed, round, k) (`ext/train_variant.py:785-791`), so each arm shares its round-1 rollouts with its same-seed controls.
- **The consequence:**
  - The STATUS `code_sha256` differs for all 9 pairs. `CODE_FILES` includes `ext/run_ext.py` and `ext/gen.py` (`ext/run_ext.py:82`), and `TRAINER_CODE` includes `ext/train_variant.py` (`:86`).
  - For s42, the checkpoint code record also differs in `ext/train_variant.py` (`EXT_CODE`, `ext/train_variant.py:133`).
  - A reused same-runtime guard such as `check_pair_metadata` (`ext/phase2_quality_gate.py:87-90`) would refuse these pairs.
  - Line 31 ("Same card, recipe and budget") says nothing about this.
- **Minimal fix:**
  - add the equivalence basis above to the prereg;
  - add one mechanical check at analysis time: the round-1 rollout rewards in `training_log.csv` must equal those of the same-seed controls, within numerical tolerance, because init, rollout seeds and the round-1 policy are identical;
  - on a mismatch, report the pair as cross-runtime and do not label it.

**C2. "so nothing deployed is delayed" (line 46) is not guaranteed.**
- **How the controller schedules:**
  - `live/advance.py:385` walks items in priority order but launches any eligible item into a free lane-1 slot.
  - Lane 1 holds up to two controller jobs (`QUEUE_DEPTH = 2`; `:31-34`, `:281-284`).
  - Nothing is preempted.
- **What is waiting:** in the live snapshot, 56 deployed lane-1 items are blocked on dependencies, among them:
  - the Phase 3 Extension lane-1 items at priority 85 (`P3E_CK_*`, `P3E_GATE_*`, `P3E_TEST*_STATS`, `P3E_MATCHED`), which wait on lane-0 training;
  - `P2_RSF_p8bstd_s43/s44` (priorities 228 and 237).
- **Effect:** an item that becomes ready while 26l items hold lane 1 waits behind up to two of them (about 50 min each, 150-min cap).
- **Context:**
  - Line 84 states the start condition correctly.
  - Every earlier lane-1 wave has the same property; the 26f prereg says its short arms "can delay a Phase 3 lane-1 analysis item … by up to two arms" (`PHASE2X_W26F_PREREG.md:27`).
  - 26l only extends that window by about 7.5 h.
- **Fix:**
  - reword line 46 the way 26f did;
  - if P3E must never wait, add `after_ended` on the P3E lane-1 terminal items, at the cost of delaying 26l until P3E ends.

**C3. Test nits.**
- `expr4/tests/test_w26l_rsl.py:39`: in a raw string, `[A-Za-z]:\\\\` matches only a doubled backslash, so a real `C:\Users` would pass. Use `[A-Za-z]:\\`.
- `:47` checks only that `P2_RSF_base_s42`'s priority is below 238, not every deployed lane-1 item. I checked the live plan directly: its maximum is 237.

**C4. The GQ restatement (line 54) omits strict GQ's independent-gain conjunct** (`ext/phase2_quality_gate.py:138-153`).
- "Unchanged rule" governs, and GQ is not the criterion here, so nothing is loosened.
- Fix the wording only.

## What I verified (all PASS)

1. **Plan delta.**
   - `base/26l/plan.json` is byte-identical to `live/plan.json` (sha fa4c2a84…), which matches the spec pin. `live/SHA256SUMS` checks clean.
   - The new plan `generated/26l/plan.json` (c5e36596…, matches EXPECTED) has:
     - 551 items = 542 + 9, the 9 appended at the end;
     - every existing item and its order unchanged;
     - no top-level key changed.
   - Each new item equals the deployed control item field for field, except id, argv, own `ACESTEP_PROJECT_ROOT`, status, accept.stage, priority and `after`.
   - Lane 1 for all; minutes 150 (within 10–1200); mem 40 GB (≤ 50); cpus 6 (≤ 16); `queue: true`; plan-level seed 42, as `e4_spec_problem` requires.
   - `e4_spec_problem` is None for all 9; the item digests, YAML sha256s and the ORDER sha all equal EXPECTED.
   - Ids are at most 25 characters (limit 44).
2. **Prefixes.**
   - The spec `order_add` is 26k's 371 entries unchanged plus 9 new ones, each an exact id.
   - Over ORDER and `order_add`, each new YAML matches exactly one prefix.
   - The 4 skipped lines are identical to 26j and 26k, and to the author's build log.
   - 429 already-deployed items (= 412 + 17), all "unchanged".
3. **Priorities.**
   - The maximum deployed lane-1 priority is 237, so 238–246 run last.
   - No priority collides in any lane.
   - The caveat is in C2.
4. **YAMLs.**
   - Each arm equals `P2_RSF_base_s42` except id, question, header comment, `overrides`, `controller.priority`, and (s43/s44) `controller.after`, which has the own s42 arm prepended.
   - Overrides: `{learning_rate: 3e-4, nft.reference_coefficient: 1.0}`, `{… 0.01}`, `{learning_rate: 2e-4}`, each plus `rounds: 125`, plus `seed` for s43/s44.
5. **Resolution.**
   - I resolved all 9 arms and all 6 controls through `apply_overrides` with my own script.
   - Arm vs same-seed `P2_RSF_lr3e4` differs only in `train.diffusion_nft.reference_coefficient` (c1, c1e2) or `train.methods.diffusion_nft.learning_rate` (lr2e4).
   - Arm vs same-seed `P2_RSF_base` differs only in LR and/or c_ref.
   - The seed resolves identically to the 26j controls (`train.lora.init_seed` + rollout salt, `ext/train_variant.py:443-447`).
   - The formal values are LR 1e-4 and c_ref 1e-4 (`configs/expr4.yaml:23, 56`).
6. **Bundle.**
   - `SHA256SUMS` sha = 4505c301…; 735 rows; every file hashes to its row; no unlisted file.
   - `expr4/` (723 files) is byte-identical to `git archive c5798f4 expr4`, minus `results` (55), `*.pdf` (3) and `*.png` (3).
   - The 12 launcher files equal `expr4_p23b_v2`.
   - Compared with the 26k bundle, it adds only the 11 commit files plus review documents, and changes one redacted review.
   - The "staged line-ending normalization": the index and worktree are clean at c5798f4 (all 11 files i/lf w/lf), so there is nothing uncommitted. The bundle equals the commit.
   - Deployed items keep their own pinned bundles: the live reviews pin w26f_v1 for the s42 controls.
7. **Controller and tooling.**
   - `controller_code_change` is false; `new/*` is byte-identical to `live/*`.
   - `p24.py`, the deploy and rollback scripts and `dryrun.sh` are byte-identical to 26k's.
   - I re-ran `dryrun.sh 26l` myself: "FAKE DEPLOY, DUPLICATE REFUSAL, AND ROLLBACK PASS".
   - The candidate folder was unchanged afterwards.
8. **Dataset.**
   - D100 dev EVD only; data LOCK pinned (9564152b…).
   - The bundler and `e4_spec_problem` refuse `final_eval*`.
   - No test-set data is used, and no GQ tolerance is loosened (see C4).
9. **Tests.**
   - Lab results: all 12 files rc 0, as listed in the request.
   - I re-ran `test_w26l_rsl.py` locally (CPU): 19 passed.
10. **Public-repo hygiene.** The 11 committed files contain no usernames, hostnames, IPs, home or cluster paths, or e-mail addresses. The commit author is the GitHub noreply address.

## Not verified

- The interim s42 numbers (FAD 26.1 etc.): they exist only on the cluster.
- The other 11 lab test files: I did not re-run them.
- The s43/s44 controls have not run yet. They are in the plan (priorities 220, 225, 229, 234) and ready.
