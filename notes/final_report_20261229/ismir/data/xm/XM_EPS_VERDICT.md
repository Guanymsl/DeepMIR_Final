# XM DDPO eps 預註冊計分（自動產生）

- 預註冊：`notes/math_analysis_20261222/XM_EPS_PREREG.md` @ 2fab3da（blob f2aee87df608）
- 計分時間（UTC）：2026-12-23T00:47:06Z　標籤：【實證】
- **判定：H_KL_SUPPORTED**（H_KL 支持；H_eps 被否證）；規則 >= 2/3 seeds；計入 seed 數 3；final = True

| seed | status | d | R | Φ | P_eps | ρ | f10 | κ̄/κ̂ | 類別 |
|---|---|---|---|---|---|---|---|---|---|
| s42 | PASS | 20.459 | 1.0203 | 0.8020 | 0.8184 | 1.2468 | 0.2620 | 1.023 | H_KL_SUPPORTED |
| s43 | PASS | 21.988 | 1.1786 | 0.7926 | 0.8088 | 1.4572 | 0.2635 | 1.187 | UNCLASSIFIED |
| s44 | PASS | 20.333 | 1.0078 | 0.7811 | 0.7970 | 1.2645 | 0.3334 | 1.599 | H_KL_SUPPORTED |

次要檢查（不改變判定）：
- s42: (b) False; (c) 前提 False → None; (d) Φ False / f10 False / d False; (e) 只報告 True
- s43: (b) False; (c) 前提 True → False; (d) Φ False / f10 False / d False; (e) 只報告 True
- s44: (b) False; (c) 前提 True → False; (d) Φ True / f10 False / d False; (e) 只報告 False

量測路徑自我檢查（formal DDPO，與預註冊 ρ 比較）：
- s42: ρ = 0.9863（預註冊 0.987，差 0.0007）
- s43: ρ = 0.9696（預註冊 0.97，差 0.0004）
- s44: ρ = 0.9768（預註冊 0.977，差 0.0002）

註：kappa_hat uses the prereg's literal coefficient .181 (the raw MC consistency); q1_ladder.py's kappa0 is .1833 (= .181 / sqrt(.980)). (e) is report-only, so this does not affect any verdict. One-step-per-checkpoint statistics; Phi averages r50-r200 as written. test100 is not used.
