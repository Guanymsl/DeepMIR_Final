# Phase 3 s42: formal 100-prompt test (P3_TEST_STATS, PASS 2026-12-21 04:48Z)

The original teammate spec was run unchanged: R0/R1/R2, 50 updates, seed 42. The test set was used once, for this report only, and not for any selection; the checkpoints were chosen by validation beforehand. Deltas are paired means over 100 prompts versus B0 (Base). FAD is a point delta. GQ is the unchanged formal quality gate. Source: `ext/P3_TEST_STATS/p3_test_stats.json` on the lab share.

| Comparison vs B0 | ΔM3 | Δz_AB | ΔCLAP | ΔKL-PaSST | ΔFAD | GQ |
|---|---|---|---|---|---|---|
| R0 EMA u50 | +0.0054 | +0.0089 | −0.00002 | −0.0076 | +0.002 | PASS |
| R0 raw u50 | +0.0127 | +0.0218 | −0.00004 | +0.0041 | +0.064 | NONINF |
| R0 val-sel EMA u30 | +0.0016 | −0.0009 | +0.00054 | +0.0021 | +0.017 | NONINF |
| R1 EMA u50 | +0.0034 | +0.0046 | −0.00101 | −0.0048 | −0.000 | NONINF |
| R1 raw u50 | +0.0147 | +0.0324 | +0.00002 | −0.0010 | +0.066 | NONINF |
| R1 val-sel EMA u25 | +0.0021 | +0.0028 | +0.00124 | −0.0017 | −0.003 | NONINF |
| R2 EMA u50 | +0.0053 | +0.0071 | +0.00083 | −0.0024 | +0.010 | NONINF |
| R2 raw u50 | +0.0123 | +0.0189 | −0.00148 | +0.0013 | +0.067 | NONINF |
| R2 val-sel EMA u40 | +0.0026 | +0.0023 | +0.00202 | −0.0053 | +0.015 | NONINF |
| B1 | −0.0089 | −0.0790 | −0.01792 | −0.0158 | −0.054 | FAIL |
| B2 (formal NFT) | +0.3119 | −0.6123 | −0.11359 | +0.5226 | +5.893 | FAIL |
| B3 | +0.2070 | +0.2100 | +0.00707 | +0.0188 | +0.462 | FAIL |

**Reading:**
- All three reward definitions stay within about 0.015 M3 of Base after 50 updates (LoRA relative drift ≈ 2e-4). This matches the prereg's expected near-null at LR 4e-5 / c_ref 1 / 50 updates.
- Raw weights move slightly more than EMA (raw ΔM3 ≈ +0.012 to +0.015; EMA ≈ +0.003 to +0.005).
- Only R0 EMA u50 passes GQ as "improvement", and its effect size (+0.005 M3) is very small. It is a single seed; the s43/s44 replication (amendment A4) is running.
- No arm reproduces the large reward movement of B2/B3, and none shows their quality cost.
