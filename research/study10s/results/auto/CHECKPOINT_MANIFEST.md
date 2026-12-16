# CHECKPOINT_MANIFEST — Track A (auto-generated 2026-12-16T13:23:04Z)

Weights are NOT in git. They sit in the run owner's private lab storage; see TAKEOVER_RUNBOOK §E for access.

| model | sha256 | updates | train GPU | train GPU-h | lr | G | LoRA | reward |
|---|---|---|---|---|---|---|---|---|
| Standard DiffusionNFT (A3) u160 | `53a84918bf17afae9e0425f081f9fd186f6cdaf5a468eebfc8771a4164538d0a` | 160 | NVIDIA GeForce RTX 5070 Ti | 0.42 | 0.0001 | 4 | r=8 α=8 q_proj/k_proj/v_proj/o_proj | team_m3_robust_rm |
| Standard DDPO (A1) u160 | `e57d4f7c43041d6c43c3e36b5df00ea237a1596f99d100c3317e82bb1a6d174a` | 160 | NVIDIA GeForce RTX 5070 Ti | 0.50 | 0.0006 | 4 | r=8 α=8 q_proj/k_proj/v_proj/o_proj | team_m3_robust_rm |
| Standard DDPO (A1) u640 | `de0c544a29e99620a3d9647ce6ad53f1182b840191db4f8379c1771fc32a9025` | 640 | NVIDIA GeForce RTX 5070 Ti | 2.06 | 0.0006 | 4 | r=8 α=8 q_proj/k_proj/v_proj/o_proj | team_m3_robust_rm |

Relative checkpoint path (under the Phase 22 results root) and full config: `CHECKPOINT_MANIFEST.json`.
