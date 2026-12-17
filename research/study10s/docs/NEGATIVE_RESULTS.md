# NEGATIVE_RESULTS:負面結果、撤回的說法與已知問題

記錄不成立的假設、沒有重現的觀察、工程失敗與撤回的說法。

## Track A(10 秒)
| 項目 | 內容 | 位置 |
|---|---|---|
| BoN 的 P2 預測帶 | 器樂 10 題與 20 題的舊 RM R16 都低於預先登記的預測帶(20 題 R16 = 1.47 [1.34, 1.62]),上尾較輕。原 v1 面板(含人聲 prompt)時是「帶內」 | math/bon/REAL_POOL_OLDRM_EXPLORATORY.md §5–§6 |
| 舊 RM 選擇不轉移到文字對齊 | Best-of-16 對 CLAP-m −0.008 [−0.036, +0.020]、MuQ +0.019 [−0.039, +0.076] | 同上 |
| 撤回:「被選中的片段結尾較安靜」 | 10 題時 −3.2 dB,20 題時 +1.0 dB(n.s.),沒有重現 | 同上 §6 |
| 撤回:10 秒 MQAScore 用 480 首 | 計畫中的 480 首含 160 首已排除的要求人聲 prompt;更正為 320 首器樂池(MQA_POOL_AUDIT.md);10 秒 MQA 尚未執行 |
| 人聲自動檢查的靈敏度低 | 在 5% 誤報率下，召回率 PaSST 0.38、CLAP 0.27,兩者合併 0.50。「沒有偵測到人聲」不代表沒有人聲 | INSTRUMENTAL_COMPLIANCE.md §3 |
| filter v1 漏抓 | narration、duet、hymn、nursery rhyme、出聲數數、crowd;v2 已修正，影響 dev_screen(80 → 78)與 train(1335 → 1314) | INSTRUMENTAL_COMPLIANCE.md §5 |
| filter v2 已知弱點 | 審查者自編 38 句中錯 22 句(否定範圍跨子句、漏詞、hum 規則);對 train / dev 判定沒有影響;最終集開啟前要做 v3 | 同上 §6 |
| 撤回:filter「13 + 17 個測試案例通過」 | 這些測試沒有存檔，無法重驗;現在有 33 句的測試檔 | 同上 §2 |
| screen_rules v1 有 fail-open 路徑 | 缺 guard 時判合格、NaN delta 可能被選中、截斷的 run 判合格、缺欄位時旗標不觸發;v2 / v2.1 在任何篩選資料出現前修正 | train/TRAINING_PREP.md v2 修訂 |
| 10 秒每次更新的時間估計偏低 | TRAINING_PREP 估 6.5 s,但光生成 4 首就要約 5.9 s(4 × 1.484 s);要以 G-bench 實測為準 | research_ext/study1 |
| larger_clap_music 權重壞掉 | 改用 larger_clap_general,另列 | eval/ |
| **A3(NFT,lr 1e-4)u160 被 DEGENERATE 停止** | M3 +0.613 [+0.510, +0.729],但頻譜明顯下移：bw30 −1799 Hz(d_z −2.31)、centroid −723 Hz、rolloff85 −1604 Hz;多樣性比 0.82。依預先登記 N2,正式 u640 不啟動。原始規則與結果不修改 | results/track_a/U160_RESULTS.md |
| **DEGENERATE 絕對門檻的校準缺陷** | 規則「≥ 50% 的片段 bw30 < 4 kHz」是在沒有 A0 資料時寫的。A0 本身就有 51.9%,所以未訓練的模型也會觸發。A3 是 72.8%(+20.9 個百分點)。停止 A3 與相對指標的證據一致，但規則本身沒有測到原本想測的東西 | 同上;新版設計 NFT_MONITOR_V2_DESIGN.md |
| **撤回：當天提出的相對規則可讓 A3 繼續** | 「share(A3) − share(A0) > 0.20」算出 +0.209,**同樣會停止 A3**。說 A3 可依此規則繼續是邏輯錯誤，已撤回 | results/track_a/U160_RESULTS.md 決策段 |
| M3 獎勵低通(訓練中重現) | M3 驗收的 S5 已發現 4–6 kHz 低通得分較高(+0.20 / +0.25)。NFT 在 160 次更新內就找到這個方向 | M3_VALIDATION.md、U160_RESULTS.md |
| **A1(DDPO,lr 6e-4)u160 的 M3 增益不轉移** | M3 +0.085 [+0.013, +0.169],但 PQ −0.136、CU −0.256、CLAP −0.020、MuQ −0.029(CI 不含 0)。標記 OVEROPT_SUSPECT,依原規則繼續 | 同上 |
| A1 篩選時訓練 reward 下降 | lr 6e-4:前 20 次更新平均 −1.077,最後 20 次 −1.353;篩選面板 ΔM3 卻是 +0.099。只記錄，尚未解釋 | results/auto/BENCHMARK_10S_AUTO.md |
| 兩個臂的 lr 都選在網格邊緣 | A3 選 1e-4、A1 選 6e-4,都是網格最大值。依公平比較規格只報告，不擴大網格 | 同上 |
| Phase 21 梯度庫 FAIL | gradbank_v1_A / B 被 controller 的通用驗收判 FAIL:沒有交出要求的 checkpoint / trajectory / pairing 格式。資料是否可用尚未檢查 | EXPERIMENT_MATRIX.md |
| **BoN u640 生成項目啟動順序錯誤(工程)** | `t22bon_gen_a1_u640` 在正式重跑 PASS 時就啟動，但它需要的 u640 面板還沒完成，0.2 秒失敗(沒用到 GPU)。這是 phase22d 審查時記下的非阻擋項 d-2。原紀錄保留;phase 22e 加上「等面板 PASS」的閘門並以新 id 重試，PASS | results/PHASE22D_RESULTS.md |
| **A1 正式訓練在 u349 中止(工程)** | DDPO 的 rollout/recompute parity 檢查(上限 1e-2)在 per-element 差 0.0128 時中止;篩選時這個差就常到 6–8e-3,上限太緊。原 FAIL 結果保留;重跑以工程偏離記錄 | results/track_a/U160_RESULTS.md |
| 第一次 M3 smoke 與 A3 u160 評估 FAIL(工程) | launcher 沒寫 `trainer_pin_ok`(phase22b 修正);audiobox_aesthetics 在 HF 離線變數設定前就 import,MuQ 載入失敗(phase22c 修正)。重跑都 PASS | PHASE22_PIPELINE.md |

## 非時間延伸研究
| 研究 | 負面或不確定的結果 |
|---|---|
| Study 1 | 用梯度範數擬合 G*,只得到 G* ≥ 5 的下界，證據不足 [INCONCLUSIVE];不能宣稱正式 RL 的最佳 G |
| Study 2 | G = 4 時 EB / limma 類 shrinkage 相對現行估計器的 ESS 只有 1.08–1.18;G ≥ 16 時差距 < 3%;±5 advantage clamp 在 G ≤ 26 時數學上不可能觸發 |
| Study 4 | 在舊 RM 的異質度下，即使 oracle Neyman 配置也只多 ≤ 4%;所有可行的 adaptive 規則都不優於固定 G [NEGATIVE]。依 pilot 決定配置會產生梯度偏誤(0.70 / 1.30 倍),去偏要損失約 24% 的效率 |
| Study 5 | 舊 RM 的 MC-dropout 不確定性，組內變異只有分數組內變異的 0.017 倍;k ≤ 5 的 LCB 完全不改變 best-of-16 的選擇;用跨評估器分歧當懲罰，反而讓 PQ 下降 0.34;遇到共享誤差、重尾誤差或 σ 隨品質上升時，懲罰無效或有害 |
| Study 6 | 用 30 秒訓練 log 重播 v3 控制器：活躍期持續振盪(c 在 0.067–4.53 之間);PD3A6 / M23A6 結尾 20 步的 1.22ε 對 0.74ε 只是振盪中某個相位的快照(活躍期平均 1.16ε 對 1.21ε),C2 失敗可能是快照造成的 [HYPOTHESIS];閉環 log 無法辨識 plant 增益;加比例項的好處只在很小的增益範圍內成立 |
| Study 7 | 器樂 prompt 的分群結構很弱(silhouette 約 0.18);舊 RM 下用一組 G = 4 估計 prompt 難度的信度是 0(ICC −0.024),難度型與學習進度型取樣器會被雜訊驅動;easy-first 與 curriculum 有正回饋崩塌(模擬中 96.7% 的更新落在可被 hack 的那一群);T = 0.5 時有效樣本只剩約 5% |
| 估計器實資料 | 匯出的 log 包含 fork 續訓的 run,run 層級的 CI 可能偏樂觀，尚未去重 |
| Studies 1–7 的資料範圍 | 第一輪實資料只用了 10 題器樂 prompt 與 filter v1(train_instr 1335);20 題 / v2 重跑進行中，結果會另列，不覆蓋舊數字 |

## Track B(30 秒,seed 46;單一 seed,24 個 prompt)
| 項目 | 內容 |
|---|---|
| 「R0A6 勝過 DDPO」不成立 | ΔPQ −0.136 [−0.285, +0.017],未偵測到差異;CE −0.247 [−0.446, −0.062] 顯著較差 |
| DDPO 的代價 | DDPO 提高 Audiobox PQ / CE,但 MuQ 文字相似度、CLAP HW3 與 MuQ 多樣性下降 |
| R0A6 的文字對齊也有下降 | CLAP HW3 −0.041(相對 A0),CLAP-s 比 DDPO 低 0.030 |
| MQAScore 看不到 DDPO 的優勢 | A1 − A0 −0.015 [−0.093, +0.073](描述性，沒有預先登記) |
| A6 的 genre 子分數最低 | 0.21,其他臂 0.52–0.60 |
| 工程失敗 | 第一次 MQA 評估(job 1498)FAIL,r2 修正後 PASS;DDPO 跨 job 錨點檢查因 per-clip 檔沒有 wav_sha256 而回傳 0 對，改用 wav 雜湊直接比對 |
