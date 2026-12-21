# Numerical audit helpers (2026-12-20)

CPU-only material behind `ext/docs/NUMERICAL_AUDIT_2026-12-20.md`.

- `toy_bf16_linearity.py`: gradient linearity under bf16 autocast on a toy residual MLP with fp32 LoRA
  (combined backward of L_pol + c L_kl vs separate backwards summed in fp32). Output `toy_out.json`.
- `toy_amplify.py`: the same with larger policy gradients and opposed clips. Output `toy_amplify.json`
  (it does not reproduce the 10x amplification of the failing B3 cell).
- `logtable.py`: summaries of the logged `reference_deviation` per run (reads `training_log.csv` under `$EXPR4_EXT`).
  Output `refdev_logtable.md`.
- `bank_msefwd.py`: fixed-bank velocity MSE / KL per checkpoint from existing B3 outputs (`ddpo_checkpoint_step.json`).
  Output `bank_msefwd.out`.
