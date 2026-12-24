# THEORY:數學結果索引(10 秒正式專題與非時間延伸研究)

**用法：**這份只是索引。定理的完整敘述、假設與證明都在各自的檔案裡。

**標記:**
- [已知]:標準結果，附引用;
- [推導]:我們在這個設定下推導，但用的是既有工具，不宣稱是原創方法;
- [可能新]:沒有找到相同的敘述，但沒有完整查證文獻;
- [數值]:只有數值證據。

## Best-of-N(math/bon/)
| 結果 | 標記 | 檔案 |
|---|---|---|
| 從 K 個候選中取 N 個子集的精確期望(U-statistic 形式) | [已知] 組合恆等式 | THEORY_BON.md、code/bon10.py |
| 期望增益 R_N 的高斯參照與預測帶;尾部形狀對 R_N 的影響 | [已知] 極值理論 + [推導] 帶寬 | THEORY_BON.md |
| 選擇器分數對獨立指標的轉移 dq_N ≈ ρ·R_N(線性轉移)與 D1–D4 偵測規則 | [推導] | THEORY_BON.md、BON_PREDICTIONS_PREREG.md(已凍結) |
| 舊 RM 在 20 題器樂候選池上的檢驗 | 探索性，不是正式 BoN | REAL_POOL_OLDRM_EXPLORATORY.md §6 |

## Group advantage 估計器(math/estimators/、research_ext/study2)
| 結果 | 標記 | 檔案 |
|---|---|---|
| 現行 G = 4 advantage 的界與精確分布;±5 clamp 在 G ≤ 26 不可能觸發 | [推導] | ESTIMATORS.md、study2 RECORD P1 |
| ρ²(mean, A*) = (G − 1)/G,對任何雜訊分布成立 | [推導] | study2 RECORD P2 |
| 最佳縮放 c* ∝ E[σ^−α \| e];共軛先驗下收縮權重 w* = (G − 1)/(d0 + G − 1)(limma 型) | [已知] 經驗貝氏 + [推導] 在 policy gradient 中的形式 | study2 RECORD S2.1 |
| 「最佳變異數估計」不等於「最佳 policy gradient 估計」;最佳次方取決於 score 幾何與 γ | [推導] | study2 RECORD S2.1′、S2.2 |
| 以標準化目標而言，逐組 SD 勝過 pooled SD 若且唯若 d0 < G + 1 | [可能新] | study2 RECORD |

## Group size 與 adaptive G(research_ext/study1、study4)
| 結果 | 標記 | 檔案 |
|---|---|---|
| 固定每次更新的 rollout 數時 G* = 1 + √(V_w / V_b) | [推導](分層抽樣型配置) | study1 RECORD S1.1 |
| 一步改善的目標 Q = ⟨g, Eĝ⟩² / E‖ĝ‖² | [推導] | study4 RECORD S4.1 |
| LOO 估計器的最佳配置 (n_p − 1) ∝ σ_p(依 SD,不是變異數);用標準化 advantage 時固定 G 最佳 | [推導](Neyman 配置的變形) | study4 RECORD S4.2 |
| 依 pilot 決定配置的梯度偏誤 E[s²_N] / σ²;樣本分割去偏 | [推導] | study4 RECORD S4.3 |

## Reward 不確定性、參考約束、prompt 取樣(research_ext/study5–7)
| 結果 | 標記 | 檔案 |
|---|---|---|
| 群組標準化下，不確定性懲罰只透過組內變異起作用;對 advantage 統一降權會被 Adam 抵消 | [推導] | study5 RECORD |
| v2 / v3 參考約束控制器：無延遲的靜態 plant 下收斂，有延遲、落後或雜訊時振盪(含 anti-windup) | [推導] + [數值] | study6 RECORD |
| prompt 取樣的 importance weight 無偏性;權重截斷偏差的方向 | [已知] | study7 RECORD |

## DDPO 與 DiffusionNFT(math/ddpo_vs_nft/)
| 結果 | 標記 | 檔案 |
|---|---|---|
| 兩個實作目標函數的逐行轉寫，以及 AdamW 下的有效步長 | [推導] | DDPO_VS_NFT.md(獨立檢查 PASS) |
| 公平比較必須對齊的量(rollout 數、lr 各自篩選、GPU 秒數),以及不能直接比較的量(KL 對 velocity MSE) | 規格 | FAIR_COMPARISON_SPEC.md |

## 七個延伸研究的索引(research_ext/)

推導、證明、模擬程式、離線分析程式、結果 CSV/JSON 都在 `research/study10s/research_ext/`(總索引與隱私處理說明見 `research_ext/README.md`)。每個 Study 的 `RECORD.md` 含研究問題、文獻、推導與證明、結果與否定結果;`PREDICTIONS_PREREG.md` 是先於實驗的預測。尚未做的部分(含需要 M3 的第 10–11 節)與實作方法見 `STUDIES_REMAINING_WORK.md`。

| Study | 主題 | 位置 |
|---|---|---|
| 1 | group size G | `research_ext/study1_group_size/` |
| 2 | shrinkage / advantage 估計(G 任意) | `research_ext/study2_shrinkage_advantage/` |
| 3 | Best-of-N | `research_ext/study3_best_of_n/`(索引)→ 實體在 `math/bon/` |
| 4 | adaptive group size | `research_ext/study4_adaptive_group_size/` |
| 5 | reward 不確定性 | `research_ext/study5_reward_uncertainty/` |
| 6 | 自適應參考約束 | `research_ext/study6_adaptive_reference_constraint/` |
| 7 | prompt 取樣 | `research_ext/study7_prompt_sampling/` |

上表各節的「研究問題 → 檔案」對應:Group advantage 見 Study 2 與 `math/estimators/`;G 與配置見 Study 1、4;不確定性、參考約束、prompt 取樣見 Study 5、6、7。各 Study 的實資料數字來源(舊 RM 30 秒 log、或 10 秒 instrumental A0 池)在各自 RECORD 內逐項標註,不是 M3 正式訓練結果。

## 共同限制
- 實資料部分全部用舊 RM(30 秒 log 或 10 秒候選池),只作探索;正式驗證需要新版 RM。
- 第一輪實資料只用了 10 題器樂 prompt 與 filter v1,20 題 / splits v2 重跑進行中。
- 文獻查證只用網路搜尋確認存在;2026 年的論文只讀了摘要。
