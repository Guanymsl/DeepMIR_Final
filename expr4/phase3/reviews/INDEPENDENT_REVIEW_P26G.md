DISPOSITION: ADOPT
CHECKS: math=PASS code=PASS literature=PASS dataset=PASS safety=PASS resume=PASS
MANIFEST: 667769b2096c759c1d0f51164173e7980bc7c13e574cdd8e5ed3976cbfc200f0 (512 files)
REVIEWER: Claude-independent
AUTHOR: Claude
AUTHORIZATION: 2026-12-18 APPROVE WITH AMENDMENTS — Expr4 Phase 2
# Independent review: wave 26g, Adaptive Reference V2 (codex/expr4-phase3 at 7422570; plan 6bf6a7bc -> 1c68be13)

Scope: `git diff c902a87 c4f17dd` (17 files, +1153) plus `git diff c4f17dd 7422570`. The second diff touches the test only: a `W26G_PRIORITY` map, and the gated YAMLs still expect 150. The rebuilt bundle verifies: `sha256sum --check` passes, and all 500 `expr4/*` files match `git show 7422570:` byte for byte (after CRLF normalisation). `p24.py` and `new/` are byte-identical to the 26f candidate, and `new/` is byte-identical to `live/`. My local CPU run on 7422570: v2 + ctrl tests gave 97 passed (42 + 55).

## 1. Math and science: PASS (required amendment A1 below)
- Law (`adaptive_ref_v2.step`): e = (S-δ)/δ and u = clip(k_i·e_eff + k_p·(e_eff - e_prev), ±step_max). c' = clip(c·e^u, lo, hi), with lo 0.1 and hi 10. The first update has a zero derivative term (prev = e_eff). Signs match the legacy `pi`: when drift > δ, c rises (stronger reference pull). |Δlog c| ≤ step_max holds, because clipping to [lo, hi] can only shrink the step, and c0 ∈ [lo, hi] is validated.
- EMA: ema_1 = d_1, then ema_r = α·d_r + (1-α)·ema_{r-1}. It is updated before the `update_every` check, so it runs every round. The soft deadband is sign(e)·max(0, |e| - 0.25), and the stored previous error is e_eff, as IMPL documents. The lag arithmetic is right: EMA 2.33 rounds vs box 4.5.
- Trainer vs `replay`: d_round = `guards["refdev"][-1]`. `book()` appends it before `controller_step`. The box is `refdev[-window:]` with guard window 20, the same as `replay`. A non-finite D raises before V2 runs, which also covers a non-finite d_round. Unit tests check the trainer against replay.
- Constants: they come from the 25l/25n logs and are disclosed in §2, and the IMPL risk list says "not swept, no post-hoc tuning". The live plan and state contain no P2X_AR2 item, which is consistent with "written before any V2 result". I did not re-derive the §2 table from the raw logs.
- Claim scope is conservative (§1, §3, §7): a controller-behaviour screen, a single seed, APPROX bundles with floor and rate limit inseparable, and no DDPO, quality or cross-hardware claims.
- Gate (§5 vs `p2x_ar2_gate.py`): G3 is exact (round-200 val M3, complete sample_id pairing, mean diff ≥ -0.05). G1 and G2 are mechanical, but two places deviate from the frozen text:
  (a) G2 uses `dual_D` for every run. For arm B (`pi_ema_db`), `dual_D` is the EMA signal, while for the PI control it is the 10-round box mean. §5 asks for the window drift and the same statistic for both. The deviation is mostly conservative, because the EMA peaks higher than the box mean, but it is not exact.
  (b) The G1 upper-rail threshold is c ≥ hi·(1-1e-9), but §5 says c ≥ 0.999·hi.
  **A1 (required before any V2 arm result, and to be checked by the reviewer of the gated s43/s44 wave):** compute G2 as max over rounds 51–200 of the 10-round box mean of the logged `reference_deviation`, divided by δ, for the arm and for the PI control alike. Use 0.999·hi in G1. Log the change as a pre-result amendment. This does not block 26g: the gate is offline, runs only after results, and no deployed item executes it. The training logs hold everything needed.
- Descriptive nits: §2 says "3 of 4" runs with c in 0.01–0.04 hit the upper rail, but the table has 5 such runs if prop is counted. §2 also calls 0.25 "the upper edge of the bounded runs", yet lists 0.15–0.44; 0.25 matches s43's 0.252, not the edge. Neither changes a frozen number.

## 2. Code: PASS
- Legacy paths are unchanged. The V2 branch fires only when `controller` ∈ {pi_rl, pi_ema_db}. `AR_KEYS`, `AR_CONTROLLERS`, `controller_update` and `DUAL` are untouched, and V2 keys still raise "unknown" under the legacy controllers. GOLD fingerprint and train-block digests (computed by b1ba8eb) are tested for formal DDPO, formal NFT, legacy DDPO dual and 5 existing YAMLs. A test confirms the legacy path never imports the module. Log fields are identical: the V2 path returns the same `dual_D`, `dual_next`, `dual_error` and `dual_controller`. `adaptive_ref_v2.py` is not in `EXT_CODE`, so only V2 runs record it.
- No silent fallback. V2 specs resolve before any legacy validation, with strict keys, and are NFT-only. The `controller` key keeps `ar_ext` True, both trainer paths call `controller_step`, and that function branches on the resolved controller. `dual_controller` in the log records the controller name, which makes it auditable.
- Arms are effective. The PI control falls to c ≈ 0.01–0.03 by about round 80 (§2), so the 0.1 floor of arms A and B will bind. B also has the deadband, which cuts u from -0.04 to -0.0275 per round at e = -0.8.
- YAML `expected` (200/200/200/3200/800, checkpoints = val rounds 0..200 in steps of 50, EVD) equals `expected_counts`: R=200, P=1, G=4, 4 timesteps. `TV.plan` raises on any mismatch and is run for every YAML in `test_yaml_resolve_and_plan`. The three legacy control mappings are tested to be verbatim copies of the 25l/25n mappings, and c3 = {nft.reference_coefficient: 3.0}.
- Bundle pinning: `reviewed_run` runs each job from `reviewed/<job.reviewed.bundle>`, checks the manifest sha and every file, and `launch.py` keeps cwd inside that bundle. The `p24.py` header says existing items, reviews and bundles are never edited, and it refuses to proceed if the 26g bundle or reviews already exist. The `train_variant.py` digest change therefore reaches only the 7 new items. Deployed and pending items keep their own bundles.

## 3. Ordering and dependencies: PASS
- Lane 0 is the 5090 node and lane 1 the 5070 Ti node: separate nodes. QUEUE_DEPTH is 2 per lane in queue mode and max_active is 4, so lane-1 items cannot take a lane-0 slot. Lane-2 items are all held today. max_minutes is 1e6 against 22466 reserved, and the plan ends in 2099, so the budget and end-time checks do not interact.
- P3X RAWEMA/STATS (lane 1, prio 84) sorts ahead of 160–166. Worst case it waits for the remainder of one running job plus one waiting job: at most 2 × 77 min, latency only. In practice the 26f RSF items (prio 150–157) fill lane 1 ahead of 26g.
- Every `after` dependency exists in the live plan, and `live/state.json` shows PASS: XS_smoke_train 1629, X00_devset 1621, P2_WS2_rep_evd 1707, P2_WS2_clap_parity 1706, P2_WS2_hook_smoke 1718, P2_AR_hook_smoke 1730. The reused controls P2_WS2_strong_s42_u200 (1731) and ctrl_weak (1719) are also PASS. Arms A and B are `after` e4x_P2X_AR2_smoke.

## 4. Plan: PASS
- The 374-item prefix is identical, the top-level keys are unchanged, and exactly 7 items are appended with no duplicate IDs.
- Every new item is lane 1, kind expr4_stage, gate expr4, queue true, 6 CPUs / 40 GB. Python and env match e4x_P2_AR_WS2_pi_d12_s43 except the per-item ACESTEP_PROJECT_ROOT.
- Time limits: 8 comparable 200-round 5070 Ti items with the same 77-min limit all PASSed (P2_WS2_strong s42/s43/s44, ctrl_weak, P2_AR_WS2_pi d06/d24/d12 s43/s44). The smoke's 20 min matches P2_WS2_hook_smoke, which has the same 2×3-round + resume shape and PASSed (1718). The state holds no wall times, so this is evidence by precedent, not measurement.

## 5. Safety: PASS
I grepped every added line for usernames, hostnames, /shared or /home paths, IPs and credential words: no hits (only `@pytest` decorators). The cluster paths and hostnames appear only in generated plan tickets and controller code that already exist.

## NOTES (non-blocking)
- N1: Resume is covered: `ema_D` sits in `dual_ctl` → `ext_state` and is restored together with `guards`, and the smoke runs a resume test for both controllers. `load_state_dict` does not assert that `ema_D` is present, but no V2 run can hold a legacy-format checkpoint.
- N2: No EMA update happens on skipped rounds (multi-prompt `zero_signal: skip`). This is not applicable here (P=1).
- N3: The AR controls depend on P2_AR_hook_smoke, not on rep_evd or clap_parity. This copies the 25n precedent, and all of those items are PASS.
- N4: At the 26f limits, lane 1 has about 39 h of RSF work ahead of 26g, so the AR2 arms start late. That is the lead's priority call.
