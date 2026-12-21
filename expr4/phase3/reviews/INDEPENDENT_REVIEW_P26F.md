DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 4a62b1e8bae19bd2835b5b7913d8932ae7e2b6cf090709389a9a4873a8a33ff4 (494 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review, wave 26f, 9 items after the B1 amendment (2026-12-21, delta review)

## History
- The first review of manifest e82d6a0f… was a REJECT, for one blocker, B1. `ema.use_for_eval` is never read in train_variant: validation uses `train.py:591` and EVD uses `ext/train_variant.py:1280`, and both evaluate the raw LoRA. As a result `P2_RSF_ema09_s42` would have reproduced the base arm.
- The author removed that arm (fix option a). Everything else in the first review passed, and this delta review re-checks it.

## Delta checks: all PASS
- **The blocker is resolved.**
  - `P2_RSF_ema09_s42.yaml` is gone from the worktree, the reviewed bundle, the spec's `order_add`, the generated plan and EXPECTED.
  - `grep ema09` finds nothing in any of them.
  - No item in the plan has a dependency outside the plan, and no item references ema09.
- **The 9 remaining items are unchanged.**
  - Each of the 9 YAMLs is byte-identical between the worktree and the reviewed bundle.
  - Each generated plan item has the same lane, priority, minutes, slurm request, queue flag, `after`, `after_ended`, argv and accept values that passed in the first review:
    - smoke: priority 150, 75 min;
    - base, pooled, lr3e4 and cref1e3: priorities 151–154, 150 min each;
    - ts39: 480 min; p8bstd: 1200 min;
    - XM-NFT: 153 min; XM-DDPO: 144 min.
- **The plan is correct.**
  - The first 365 generated items equal the live plan item for item, and the header is unchanged.
  - Exactly 9 items are appended. The hashes are live 32ce2f2e → generated 6bf6a7bc.
- **Code is unchanged.**
  - The bundle's train_variant.py is still sha f84a243a…, and train.py still matches the worktree (411e092a…).
  - `p24.py` and all of `new/*` are byte-identical to the 26e candidate (`cmp` and `diff -rq` both clean).
- **Ordering is unchanged.**
  - XM items still wait on `P3X_TEST_R{0,1,2}_s44`, none of which is in the ledger yet.
  - ts39 and p8bstd still wait on `P3X_TEST_STATS_s43/s44`.
  - p8bstd still depends on `P2_RSF_smoke`, which is new in this plan.
  - Every other dependency is PASS in `live/state.json`.
- **The smoke is still sufficient.** It is now the gate for p8bstd only: it tests the P > 1 batch-std path, saving and restoring the EMA state on resume, the counts, and the 15 GB VRAM limit. EMA evaluation is not claimed anywhere.
- **The amended prereg is correct.** It records why B1 happened, says EMA moves to the Rubric-port track, and states the queue-depth-2 bound ("up to two arms") and lane-1 compute of ≈ 9–13 h. My earlier p8bstd estimate (≈ 165 min, from 9.26 s per round on the 5070 Ti) falls inside its 165–400 range.
- **The new file is safe.** `phase3/docs/TEAMMATE_NOTICE_P3E_20261221.md` is a plain-text notice and consent request with no code. It contains no credentials, hostnames, IPs, accounts or e-mail addresses, and it does not touch any original Phase 3 file. The YAMLs and prereg are also clean.

## Carried over from the first review (all PASS)
- **Math.** c = 4.428e-3 and β = 9.03e-4 reproduce exactly from the regularization math doc and `ddpo.py:93`. The predictions are written before results. The rules are conservative: single seed, descriptive, and no claim that a factor is "the cause" unless both estimates agree.
- **Code, resume and counts.** P8 gives 4000 generated samples and 16000 backward calls. ts39 gives 19500 backward calls; base 2000/500; XM 3200/800. The checkpoints are [0, 50, 100, 125] or [0, 50, 100, 150, 200].
- **Dataset.** Evaluation uses D100 EVD and the train prompts in formal order. The test set is not used.

## NOTE (documentation only, none blocking)
- Prereg L27 still says "five short arms". With ema09 gone there are four (base, pooled, lr3e4, cref1e3) plus the smoke, and the L55 sum counts one arm too many. The bound and the timing are unaffected.
- Prereg L24 says the P > 1 path "has never run on the real model". Phase 3 has already run it at P = 4 through `p3_train`; what is new is the default M3 `_batch_rewards` and the 16 GB card. The wording errs on the conservative side.
- Notes from the first review still apply:
  - p8bstd is a budget change (8× the samples at the same 125 updates);
  - because the LR is constant, base_s42 at rounds 50/100 duplicates `P2_WS2_ctrl_weak_s42_u200` in expectation;
  - the XM-NFT prediction has no numeric threshold;
  - a `P3X_TEST_*_s44` retry added after XM starts would wait behind XM;
  - the spec and EXPECTED contain the cluster account in paths, as every earlier wave does, so keep them out of public commits.

## Not checked
- I did not recompute the 494-file manifest hash; it is taken from the author.
- Linux `apply_overrides` resolution and fingerprints are taken from the author's lab check.
- The dry run of the rebuilt plan was still running when I wrote this.
