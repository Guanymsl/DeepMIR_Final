PASS

Independent review of the corrected S6 check, diff 65e1cdf..53d2369 (branch codex/w33-g2fix). Line numbers: `expr4/ext/w33.py` at 53d2369.
No must-fix item. 3 minor, 7 notes.

## Must-fix
None.

## Minor
**M1. One cheap check before the only repetition is spent (false-FAIL side).** The right-state limit (1e-4) is in practice a bit-exactness test:
in a bf16 stack with an fp32 LoRA, a relative change of the LoRA weights of 1e-3 gives an output difference of 1.1 %, 1e-5 gives 0.6 % (my toy).
`call_context` (w33.py:503) records autocast on/off, its dtype and inference mode, nothing else. If ACE-Step changes another setting only while it
generates and restores it afterwards (TF32, float32 matmul precision, SDPA kernel choice), the repeat runs without it, `gap` becomes about 0.01 with
the LoRA on, and S6_unhooked_call_repeats, S6_low06 (and nothing for high06) FAIL with a correct gate. I think this is unlikely (S0, S1 and Base are exact), but I could not
exclude it: the ACE-Step source is not on this PC. Read-only check on the cluster checkout, about a minute:
`grep -rnE "allow_tf32|float32_matmul_precision|sdp_kernel|sdpa_kernel|deterministic|autocast" acestep/core/generation acestep/handler.py`.
Hits only at load time are harmless (the setting is then the same for the repeat).

**M2. "E1 must not be deployed" is only text.** `e1_condition` (w33.py:757-760) writes a note and `ok: false`; `run_e1_gate` (w33.py:818) does not
read it. Scenario: W33_CHECK_r2 is PASS with `e1_condition.ok = false`, G2 qualifies, the E1 gate passes, and E1 is deployed against §7.
Not a G2 problem. Before E1 is deployed, let its gate or launcher refuse unless `results.S6.e1_condition.ok` is true.

**M3. §7 "as `W33_CHECK_r2`" is ambiguous.** There is no such YAML, and the three G2 items name `W33_CHECK` in `requires_pass`
(checked by `ext/run_ext.py:337`, which reads `ext/W33_CHECK/STATUS.json`). It works only as in wave 26e: a controller item `_r2` with the
SAME `--exp W33_CHECK`. A separate experiment id would leave W33_CHECK at FAIL, and every G2 item would stop with "prerequisite(s) not a real PASS".
With the same `--exp`, the old STATUS.json goes to `status_history/`, but `s_checks.json` in the cluster folder is replaced; the first record
survives only in the kept copies (git, cluster `expr4_records/W33_CHECK_attempt1`). One clarifying sentence in the deployment record is enough. Also check there
that the G2 `after` entry points to the `_r2` item (I did not review the controller bundle).

## Notes
**N1. What S6 proves and what it does not (question 1, false PASS).** It does prove, for one prompt, that at k = 20 and k = 30 the sampler's output is
exactly that of the prescribed adapter state with a clean cache. It cannot see:
- a gate that is wrong only at k < 20 (both steps lie on the late side of t_c). Tried: a gate that is on from k = 10 instead of 20 gives gap 0 / 0, S6 passes;
  S3 catches it (`on_calls`, `t_on_max`);
- a gate wrong only at k = 21-29 or 31-49, or on other prompts. S3 covers it (all 50 calls, 40 clips), with the pinned gate sha256;
- an error shared by the gate and `adapters_disabled()`, since both use `lora_toggles()`. S2 (none = B0 state, exact) covers it.
The step choice is older than this commit. S3 relies on the gate's own record, but at k = 0 there is outside evidence in the first run:
the old-cache clips differ (0.0119 low06, 0.0134 high06), so the state at step 0 was not the later state.
Base has no other state (B = 0); it is rightly tested only on `gap`.

**N2. False FAIL, other paths checked.** All look safe:
- cache: S1 = 0 on 10 prompts, so a warm and a new cache give identical bits; the repeat always makes its own (w33.py:585);
- thread / autocast / inference mode: reproduced (w33.py:584). The check does not depend on the thread explanation: whatever the captured autocast state is, it is used;
- arguments: tensors are cloned at capture, so later in-place edits do not reach them. They are cloned after the forward; the decoder parts I have do not edit
  their inputs, and the exact Base match of run 1 agrees;
- dtype: the original bf16 / fp32 arguments are repeated, only the comparison is in fp32; batch is 1 and CFG 1 in both;
- positional arguments or no cache would raise; the sampler uses keywords and returned the same cache 50 / 50 times;
- API: `torch.is_autocast_enabled(device)` is already used by the policy code on the cluster.

**N3. Power on the real model.** Expected wrong-state gaps: low06 0.0205 / 0.0177 (the old numbers must recur, Base is identical in both paths);
high06 about 0.017 - 0.019. Worst case from the recorded numbers by the triangle inequality: 0.0089 / 0.0059. All above 5e-3.

**N4. Source of the 1 % (question 2).** NOT checked against the ACE-Step source: the local checkout holds only `docs/`.
It is consistent with the numbers: Base 0, high06 (off) 0, LoRA on 0.0098 - 0.0117 whatever the cache mode. S1 = 0 rules out the cache. My toy (24 layers, bf16,
fp32 LoRA) gives 0.0111 and 0.0115 for two LoRA sizes, 0 with the LoRA off; a new thread does not inherit autocast. But the size 1 % proves no particular
cause: any small change of the LoRA product gives about 1 %. §7 says "not yet confirmed", which is right.
`e1_condition` tests the part that matters (autocast is the whole difference; adapters on and off, limit 1e-4). The thread itself is only recorded (`context`).
Not failing G2 is right: neither `ext/gen.py`, `ext/score.py` nor the G2 path in w33.py calls `velocity()`.

**N5. Memory (question 3).** Negligible. Six captures are kept to the end (2 steps each, small input tensors, estimated < 40 MB in all); those of the
other clips are freed when the clip returns. The repeats are single decoder calls, no larger than the sampler's own. No change expected from 7.67 GB GPU / 3.25 GB RAM.

**N6. Consistency (question 4).** 1e-4 / 5e-3 agree in the YAML, w33.py:58, the tests and §7. Checks 152 clips; G2 3000 clips, 300 scale0125; no other
YAML changed, no other S0-S7 rule, seed, condition or decision rule changed. §7 discloses that the limits were chosen after the numbers were known, that no G2 clip or score
exists, one repetition only. Its numbers match the record. The committed first record is byte-identical to the cluster copy (s_checks.json 92058d36...,
STATUS.json 7fad8dc8...; compared with the sha256 list in your `keep1.raw`). Local `g2_analyze.py` has the sha256 named in §7.

**N7. `expr4/ext/lora_gate.py` (question 5)** is byte-identical: git blob c6c57deb2c... at both commits, sha256 7e6ff39d91... = the pinned reference.

## What I ran (scratch copy of 53d2369, CPU, one process at a time)
- `test_w33_g2.py`: 76 passed (two halves of 38). `test_w33_yaml.py`: 8 passed.
- 4 mutations of w33.py, all caught by the `test_s6*` tests: wrong/right state swapped for off-steps; arguments kept by reference;
  captured autocast ignored; e1_condition made to block G2. The file was restored (sha256 equal to the commit).
- A gate that is on too early (N1); the bf16 / fp32 toy and the thread test (`probe_autocast.py`).

## Not checked
- The ACE-Step source (thread, inference mode, transient settings); the real model, CUDA kernels, the cluster files, the controller bundle.
- "No G2 score exists" and the time stamps on the cluster: only the text and your captured output, not the cluster itself.
- The full test suite.
