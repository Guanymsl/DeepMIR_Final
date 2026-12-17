# M2 時間信任域 NFT pilot:預先登記(REAL GPU;2026-12-14 23:25;寫於 launcher 審查與任何 M2 資料之前)

- **授權:** 使用者 2026-12-14 約 23:10 追加 600 GPU-min,並授權自主部署 M2 pilot,前提是通過數學、實作、單元測試與獨立審查。
  - 所有 GPU 工作仍走唯一 controller。
  - 0.05 guard 不變。
- **數學與假說:** TTR_M2_METHOD.md §1–§7。
- **程式:** bundle `fairness_ttr_m2_v1`,包含:
  - `ttr_m2_train.py`;
  - `launch.py`;
  - `fixdev_v2.py`(與已審查的 measurement_v1/fixdev.py 只差兩處：卡型參數、逐狀態逐秒輸出);
  - `test_ttr_m2.py`(本機 CPU 60 項全過;叢集結果補記於 §8)。

## 1. 設計(seed 46,RTX 5070 Ti,lane 2,一個 job)
| 臂 | 內容 | 來源 |
|---|---|---|
| A3 | 標準 NFT,lr 1e-5,640 次更新 | 重用 `monday_budget2560_A3_s46_lane1` |
| A6 | 未約束 Temporal NFT | 重用 `monday_budget2560_A6_s46_lane1` |
| PDA6 | 全域 reference 約束(dual_reference_v2,ε46 = 7.7e-4) | 重用 T3 的 `dm_pd_lane1_s46_PDA6`,launcher 先重新稽核 |
| **M2A6**(新) | M2 時間形狀的超額懲罰，其餘(控制器、ε、lr、seed、更新數、credit、RM)全部與 PDA6 相同 | 本 job 訓練 |

- 面板:24 個 development prompt、seed-46 生成種子,rubric_p0(c015f9d)。四臂在同一個 job、同一台節點上生成。
- **固定狀態量測(fixdev_v2):**
  - 量 A3、A6、PDA6、DMA6(若完成)、M2A6 的最終 checkpoint;
  - 128 個參考策略狀態，同 meas job 的建法;
  - 輸出每個狀態的逐秒偏離。
  - 這一項同時是 T3_TEMPORAL_PREREG 的 (F) 量測。§1 原本寫「需使用者同意」,23:10 的自主授權涵蓋它，成本約 10 GPU-min,已含在本 job 內。
- **預算:** 250 分鐘(訓練約 175–190 分鐘、面板約 30 分鐘、量測約 12 分鐘)。計入 fairness 上限 3165 + 600 = 3765。
- **第二個 seed(條件式，§5):** `ttr_m2_5090_s42` 已登記在同一個 bundle。
  - 設定:RTX 5090,ε42 = 1.5e-3,對照 PDA6 = `dm_pair_5090_s42_PDA6`,180 分鐘。
  - 只有 §5 的條件成立時才加進 plan。

## 2. 控制條件(都成立，M2A6 與 PDA6 的比較才算有控制)
- **C1:** 兩格的最終 20 次全域偏離都在 [0.5ε, 2ε] = [3.85e-4, 1.54e-3](launcher 的 `drift_match_success`)。
- **C2:** 全域偏離比 M2A6 / PDA6 在 [1/1.3, 1.3] 內，訓練紀錄的 final-20 與固定狀態的 D_fixed 兩者都要成立。
- **C3:** 兩格都通過 launcher 稽核與 0.05 guard,而且面板 24 對完整。
- 任一不成立時，比較記為「偏離混淆 / 未控制」,只做描述。
  - 若 M2A6 的偏離比 PDA6 低，改用 T3_TEMPORAL_PREREG §9 的「同 G 內插 T5」報告形狀差。
  - 不重跑、不調參。

## 3. 主要分析與門檻(事先固定)
Δ 一律指 M2A6 − PDA6,用同 job 面板的 prompt 配對 bootstrap(B = 10000,seed 20261214)。

- **H1 機制(固定狀態，配對狀態 bootstrap,128 個狀態):**
  - 「M2 降低集中度」:ΔT5 ≤ −0.05,且 CI 上界 < 0;
  - 「耦合使 M2 無效」:|ΔT5| < 0.05,且 CI 落在 ±0.10 內;
  - 其他:「部分」。
  - 同時報告 ΔS_pr、ΔHn、Δ(M2 / G)、主體與尾段的每秒偏離。
  - 模型預測區間：可分離模型預測 T5 ≈ 0.27(以 A6 s46@320 代理)到 PDA6 實測值之間(METHOD §3–§4)。
- **H2 RM 分配(描述性，方向事先預測):**
  - ΔRM_body24 > 0,ΔRM_tail6 < 0;
  - 全長 ΔRM 預計小於 0 或接近 0(效率 ≤ 1)。
- **H3 品質(主要):**
  - 主要指標:ΔPQ;
  - 次要:ΔCE、ΔCU、ΔCLAP、ΔMuQ 文字對齊、Δ取消淡出比例、Δ尾段靜音秒數、跨 prompt 多樣性;
  - PC 只描述。
- **「實質品質改善」(觸發第二個 seed)的定義,C1–C3 全部成立時才看:**
  - ΔPQ ≥ +0.10(點估計);
  - 而且 ΔCLAP ≥ −0.01、ΔMuQ ≥ −0.01;
  - 而且 ΔCE、ΔCU 都 ≥ −0.10。
  - 24 個 prompt 的 PQ CI 半寬約 0.2(T3 §6),所以單一 seed 只能當觸發條件，不能當結論。
- **對 NFT 與 A0 的比較(描述性):**
  - 也報告 M2A6 − A3(NFT)、M2A6 − A6;
  - 以及用 meas job 的真 A0 面板做 M2A6 − A0(跨 job,同卡型;標明「跨 job」)。
  - 「M2 優於 NFT / DDPO」必須等多 seed 與完整 benchmark,單一 seed 不宣稱。

## 4. 完整評估(CPU,不占 GPU 預算)
面板音訊在實驗室叢集上以 CPU 評估，不搬到本機：
- CLAP(LAION music checkpoint,HW3 協議);
- MuQ-MuLan;
- Audiobox 四軸;
- 跨 prompt 多樣性。
- **FAD-VGGish / FAD-MERT / FAD-CLAP:**
  - 對 A0 的分布漂移，每臂 24 首;
  - 對 MusicCaps 參考集的版本只描述(樣本太少);
  - 依 HW3_REUSE_PLAN 的授權範圍使用參考集。
- **MQAScore:** 需要 GPU(Music Flamingo),另案以評估型 job 申請。
- **KL-PaSST:** 依 EVALUATION_BLOCKERS B11,沒有合法的配對 reference 時不報;K1 與 K2 協議分開。

## 5. 決策樹(結果出來後照此執行，不改門檻)
| 條件 | 下一步 |
|---|---|
| C1–C3 成立，且 §3 的實質品質改善 | 加入 `ttr_m2_5090_s42`(180 分鐘),排在 lane 0 的 `dm_pair_5090_s42` 之後;兩個 seed 合併時用 prompt 聯合重抽(同 T3 §10) |
| C 成立 + H1「降低集中度」+ 品質沒有改善(ΔPQ < +0.10) | 記為負面結果：降低時間集中度不足以改善品質。停止 M2 分支;不跑 CVaR5(它也是改形狀);預算轉到更有辨識力的實驗 |
| C 成立 + H1「耦合使 M2 無效」 | 記為負面結果:Prop D 的耦合在真實模型成立。任何懲罰形狀(含 CVaR5)都受同一個限制，停止懲罰形狀分支，改評估 credit 端的時間約束 |
| H1「降低集中度」+ 部分改善，但取消淡出比例仍 ≥ PDA6 − 0.10 | 這是「M2 有缺陷」(壓縮不夠極端秒)→ 研究 CVaR5(METHOD §6;需要新 launcher 與審查) |
| 控制條件不成立 | 只描述;不自動加 seed |
| R0-body 依 FACTORIAL_PREREG 通過，且 M2 達到實質品質改善 | 設計 R0-body × M2 結合版(新 launcher,另行審查) |

## 6. 限制(事先承認)
- 單一 seed、24 個 prompt,檢定力低(T3 §6)。
- PDA6 由 lane 1 節點訓練,M2A6 在 lane 2 節點。兩者都是 RTX 5070 Ti。訓練不能逐位元重現(T3 §11、§12),但面板與量測都在本 job 的同一台節點完成。
- 控制器啟動前兩格相同(都等於 A6);差異只來自約束期，約為第 290–640 次更新(T3 §10 的重播)。
- reference 偏離是速度場的均方差，不是 KL。
- 自動指標沒有人類驗證。

## 7. 分析程式
- `ttr/ttr_m2_analysis.py` 會在資料出現前寫好，並把雜湊補記在這裡。
- 重用的函式:
  - `factorial_analysis.paired` / `div_contrast`;
  - `temporal_profile.metrics`;
  - 配對狀態 bootstrap(新寫)。

## 8. 審查與測試紀錄
(審查後補記)
