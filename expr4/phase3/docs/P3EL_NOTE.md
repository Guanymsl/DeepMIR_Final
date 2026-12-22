# P3EL_R1_s42_u200: listening audio of P3E R1 seed 42 at u200 (wave 27a)

- **This is human-evaluation audio only.** It is not a test, not a selection and not a result of any pre-registered
  comparison.
- **Checkpoint fixed in advance by P3E_PREREG §7:** EMA at the final update u200 is primary, raw u200 is secondary. No other
  checkpoint is generated and nothing is chosen from this audio.
- **Data:** the public D100 dev set only (100 prompts, seed `seed_for("expr4x_gen", prompt_id, "0")`, CFG 1, 50 steps, 10 s).
  The confidential TEST set is never read.
- **No effect on any decision:** P3E, Phase 3 and V1C decisions do not read this item.
- **Same-card control:** ACE-Step 1.5 Base is generated in the same run on the same card (ws3), because generation is not
  bit-identical across cards. For the 12 listening prompts the item records (informational) whether each ws3 Base clip has
  the same sha256 as the ws2 Base clip of `ext/X01b_ctrl_5070`.
- **Order and dependencies (V1C_PREREG rev 3):** the first lane-2 item, after `P3E_R1_s42_S5` ENDED (critical path of the
  listening test); `V1C_TEST_BASE` and every later V1C item wait for it. The resolver refuses unless `P3E_R1_s42_S5` is STATUS PASS (not gate-skipped) with a complete,
  hash-checked round_200; a refusal ends the item FAIL and the lane continues.
- **Resources:** `--mem 16G`, 8 CPUs, one GPU, under the wave's software watchdog (V1C_PREREG §7: not a cgroup hard limit).
