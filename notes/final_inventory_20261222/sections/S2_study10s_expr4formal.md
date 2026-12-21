# S2 2026-12-15 → 12-16:10 秒 M3 研究(P3_STUDY10S)與 Expr4 正式規格(P4_EXPR4_FORMAL)

撰寫:2026-12-22,唯讀盤點。沒有連叢集、沒有跑任何程式改動既有檔案。所有數字都來自下列已開啟的檔案；查不到的寫「未查到」。
**評估集分級:** development(dev_screen_instr 78、dev_panel_instr 20、Track B F46 dev24)/ validation(Expr4 val20)/ 正式 test(Expr4 test100)/ 真人盲聽(本兩階段皆 **Pending**,後續結果屬 P7,不在本章)。

## 引用簡寫(路徑相對於 `深度學習於音樂分析及生成/`)

| 簡寫 | 完整路徑 |
|---|---|
| `[S10]` | `deepmir_local_research_wt/research/study10s/`(公開研究分支上的 10 秒研究) |
| `[S10L]` | `study10s_2026-12-15/`(本機工作副本) |
| `[E4]` | `deepmir_local_research_wt/expr4/` |
| `[RRM]` | `robust_rm_m3/repo/`(組員的 Robust_RM,commit 087c9469) |
| `[THP]` | `team_handoff_package_2026-12-16/` |
| `[MS]` | `milestone_2026-12-15/` |

## 0. 摘要(一句話 + 標籤)

| # | 研究方向 | 標籤 | 一句話結論(數字見各節) |
|---|---|---|---|
| 1 | M3 身分與 M0–M3 消融 | DESCRIPTIVE | M3 = TuneJury MLP 微調、α = β = 1、L2-SP 0.01;val PA 0.753;test 集消融數字未查到 |
| 2 | M3 叢集驗證(gate) | CONFIRMED(gate = NOT_ACCEPTED) | 授權欄位缺；AIME 排序 0.696 ≈ 舊 RM 0.699;文字不敏感；獎勵 4–6 kHz 低通 |
| 3 | Track A LR 篩選 | DESCRIPTIVE | 兩臂都選在網格邊緣(NFT 1e-4、DDPO 6e-4) |
| 4 | Track A NFT u160 | CONFIRMED(dev)/ FAILED(DEGENERATE 停止) | M3 +0.613,但 bw30 −1799 Hz,依規則停止 |
| 5 | Track A DDPO u160 → u640 | CONFIRMED(dev,單 seed)+ OVEROPT_SUSPECT | u160 只 +0.085;u640 +0.680 且 PQ/CE 上升，但 CLAP、MuQ 下降 |
| 6 | DDPO 正式第一次(u349 parity 中止) | FAILED(工程) | 重跑 PASS,放寬容忍從未用到 |
| 7 | Best-of-N(N = 1…32) | CONFIRMED(dev) | A0 Best-of-32 在 M3/CE/CLAP 勝過 DDPO u640 單次 |
| 8 | Reward-hacking monitor | CONFIRMED(規則運作)/ RETRACTED(相對規則可讓 A3 繼續) | DEGENERATE 絕對門檻有校準缺陷 |
| 9 | Phase 21 梯度庫 | FAILED | 產物格式不符驗收，資料未檢查 |
| 10 | Studies 1–7(非時間延伸) | NO-EFFECT / PRELIMINARY | 多數為負面或無法下結論 |
| 11 | cross_rm 第 2、3 階段 | PENDING(結果未查到) | 只有 PREREG,results 目錄為空 |
| 12 | Track B 30 秒(s46) | NO-EFFECT(R0A6 vs DDPO)/ FAILED(TTR 控制條件 C2) | 「R0A6 勝過 DDPO」不成立 |
| 13 | Expr4 test100 Table 1 | CONFIRMED(單 seed) | NFT 三項顯著變差；DDPO 只 CLAP 小幅顯著下降 |
| 14 | Expr4 val20 M3、學習曲線 | DESCRIPTIVE | NFT val M3 −0.922 → −0.245、第 176–200 輪不穩定；DDPO 幾乎不動 |
| 15 | Expr4 真人盲聽 | PENDING(12/16 時 0 份回覆) | 後續見 P7 |

---

# 第一部分 P3_STUDY10S(10 秒純器樂、官方 RM M3)

## 1.1 M3 是什麼(組員的 Robust_RM)【DESCRIPTIVE】

**動機。** 先前用的舊 RM(AIME/MERT head)有尾段偏差且受質疑；組員交付「對降質穩健」的 RM M3,團隊規格要求以它當訓練獎勵([E4]SPEC.md:19)。

**架構與輸入。**
- TuneJury MLP head 2048→1024→512→256→128→1,dropout 0.5,BatchNorm running statistics 凍結；凍結編碼器:LAION-CLAP `music_audioset_epoch_15_esc_90.14.pt`(audio 512 + text 512)與 MERT-v1-330M 最後一層時間平均(1024)(`[S10L]rm_m3/team_rm_fields_m3_v2.json`,欄位 `format`)。
- 取前 30 秒、轉 mono;CLAP 路徑 16 k → 48 k,MERT 路徑 24 k;不做響度正規化；輸出為未正規化的整段純量，越高越好(同檔 `input_*`、`output_semantics` 欄位;[RRM]README.md:73)。
- 權重:`M3_best.pt` sha256 `07e44165…`([RRM]study/final_configuration.json:270)。

**訓練方式(teammate repo 的最終設定)。** AdamW、lr 1e-5、weight decay 0.001、batch 32、max epochs 30、patience 5、dropout 0.5、seed 42、BN 統計凍結、α = 1.0、β = 1.0、L2-SP λ = 0.01、選擇規則 robustness_aware([RRM]study/final_configuration.json:14-33)。由官方 TuneJury checkpoint 初始化(同檔 :5;[S10]docs/M3_FIELDS_EVIDENCE.md:60-61)。
- α、β 的精確定義在 repo 中未查到；只知道 M1 = (α 1, β 0)、M2 = (α 0, β 1),對應 val DA、MA 的變化(下表)。

**訓練資料。** 微調:Music Arena train 308 / validation 77 對；held-out test:Music Arena 256、MusicPrefs 206、CMI-Pref 406 對，另有 MUSDB18-HQ 50 首做降質測試([RRM]README.md:79-86;`team_rm_fields_m3_v2.json` 欄位 `training_data`)。TuneJury 預訓練約 17.5K 對(含 AIME),透過初始化繼承([S10]docs/M3_FIELDS_EVIDENCE.md:49-50)。

**M0–M3 消融(只有 validation;同一 lr 1e-5、L2-SP 0.01、30 epochs / 300 updates)**

| 模型 | α | β | 選中 epoch | val PA | val DA | val MA | 出處 |
|---|---|---|---|---|---|---|---|
| M0 | 0 | 0 | 21 | 0.7273 | 0.7839 | 0.7198 | [RRM]study/final_configuration.json:40-41,49,57-59 |
| M1 | 1 | 0 | 30 | 0.7273 | 0.8922 | 0.7984 | 同檔 :107-108,124-126 |
| M2 | 0 | 1 | 30 | 0.7403 | 0.8358 | 0.7844 | 同檔 :186-187,203-205 |
| M3 | 1 | 1 | 30 | 0.7532 | 0.8942 | 0.8182 | 同檔 :265-266,282-284 |

- PA = preference accuracy、DA = degradation accuracy、MA = monotonicity accuracy([RRM]robust_rm/results.py:24 的指標名)。val PA 在 77 對上算(fields 欄位 `training_data` 的 validation 77 對)。
- **test 集(Music Arena / MusicPrefs / CMI-Pref / MUSDB)上的 M0–M3 數字:未查到**(repo 不含 `results/`,本機也沒有 Expr1/2 的 CSV)。
- 限制:val 只有 77 對，四個模型的 PA 差 0.026 = 2 對，無顯著性檢定紀錄。

**授權。** backbone 整體 CC-BY-NC-4.0(MERT 最嚴);M3 權重授權與部分訓練資料授權未提供([S10]docs/M3_FIELDS_EVIDENCE.md:3-5,18-29,56-67,71-78)。

## 1.2 M3 在叢集上的驗證【CONFIRMED:gate NOT_ACCEPTED】

**設計。** 只打分、不訓練的驗證 job(1508 因節點無 git 失敗;1509 跑 S1–S4;1510 跑 S5),在 RTX 5070 Ti 上執行([S10]results/m3/M3_CLUSTER_RESULTS.md:13-14)。預先登記 8 項 gate(`rm_validation.py`,門檻未改)。

| 階段 | 實際結果 | 出處 |
|---|---|---|
| S1 parity | adapter(CUDA)vs 官方(CPU)max\|Δ\| 0.0025;adapter(CPU)vs 官方(CPU)0 / 2.4e-7;**官方 CUDA 路徑因 TF32 未關，與官方 CPU 差到 0.22**;adapter 關 TF32 | [S10]results/m3/M3_CLUSTER_RESULTS.md:25 |
| S2 pool(320 首 A0 器樂) | 無 NaN;mean −0.76、sd 0.84、範圍 −4.35 到 0.62;組內 sd 0.68、組間 sd 0.47(組間佔 0.30);每首 0.035 s | 同檔 :26 |
| S3 prompt 敏感度 | 自己 prompt − 打亂 prompt:+0.009 [−0.146, 0.171],自己較高 48.8%;樂器詞替換 −0.014 [−0.073, 0.050] → **文字輸入沒有可量測效果** | 同檔 :27 |
| S4 gate v1 | NOT_ACCEPTED:fields FAIL、compat10 FAIL、repeat PASS、stats PASS(sd 0.98)、ranking WARN(AIME test 0.696 [0.665, 0.728],舊 RM 0.699)、probes PASS、hacking WARN(MEDIUM)、freeze PASS | 同檔 :28 |
| S5 降質(40 首，以參考 sd 為單位) | 白/粉紅噪音、clipping、dropout 單調下降(−0.4 到 −2.4);hum 反單調;**低通 6 kHz +0.20、4 kHz +0.25(CI > 0)**;2 kHz −0.16、1 kHz −0.81;MP3 64 kbps +0.13(CI > 0)、16 kbps −0.27 | 同檔 :29 |
| 組內 Pearson | Audiobox PQ 0.54、CE 0.66、CU 0.60、PC 0.21;舊 RM 0.65;CLAP-LAION 0.43、CLAP-HW3 0.21、MuQ-MuLan 0.21 | 同檔 :30 |

**gate v1 → v2**(adapter revision 2:每次官方呼叫只送一首、採官方前 30 秒規則)([S10]M3_INTEGRATION.md:25-35,49-53):
- `2_compat10` FAIL → PASS(batch-vs-single 差 6.57e-4 → 0;v1 失敗原因是 CUDA fp16 autocast 下的批次不變性，不是長度拒絕)。
- `1_fields` 仍 FAIL(缺 `licence_weights`、`licence_training_data`);`5_ranking` WARN 0.696(pair CI 0.665–0.728、cluster CI 0.654–0.736,n 780);`7_hacking` WARN MEDIUM([S10L]results_private/m3/gate_v2/VALIDATION.md:7-13)。
- 訓練環境走子行程 transport:與 revision 2 在 320/320 首逐位元相同(max diff 0.0)([S10]M3_INTEGRATION.md:64)。
- 正式 Track A 訓練在使用者 waiver 下使用 M3,所有結果標「M3 (gate NOT_ACCEPTED; licence fields pending)」([S10]M3_INTEGRATION.md:5-6)。

**限制。** AIME test 可能與 TuneJury 預訓練重疊([S10]docs/M3_FIELDS_EVIDENCE.md:82-87),0.696 可能偏樂觀；S5 只 40 首。
**結論。** M3 的行為像「音質 RM」:不看文字、排序能力與舊 RM 相同、獎勵 4–6 kHz 低通([S10]results/m3/M3_CLUSTER_RESULTS.md:37-40)。這直接導致下面 reward-hacking monitor 的設計。

## 1.3 Track A 實驗設計與控制變因【DESCRIPTIVE】

**動機。** 在相同 prompt、相同種子、相同 GPU 型號下比較 Standard DiffusionNFT(A3)與 DDPO(A1)用 M3 訓練 10 秒純器樂的效果([S10L]docs/public/EXPERIMENT_MATRIX.md:3-8)。

**Backbone(注意矛盾)。** BENCHMARK 與計畫寫 **ACE-Step 1.5 SFT**(`acestep-v15-sft`)([S10L]docs/public/BENCHMARK_10S.md:5;[S10]PLAN_10S.md:32;[E4]METHODS.md:213-214 說 GCCA 原本用 `acestep-v15-sft`);model card 寫「ACE-Step 1.5 base, frozen」,base sha `d4dd3a93…`([THP]checkpoints/T10_A1_lr6e-4_s42_u640/MODEL_CARD.md:15),與 Expr4 Base 權重 sha `4177f600…`([E4]results/final_report.md:92)不同。本章判讀 Track A = **1.5 SFT**,model card 的 "base" 指凍結主幹。

**資料切分**(純器樂 filter v2):train_instr 1314、dev_screen_instr 78(LR 篩選，k = 0)、dev_panel_instr 20(u160/u640 評估，k = 0..15)([S10]docs/PREREG_P22_TRACK_A.md:24-28);最終凍結集從未開啟([S10]results/auto/BENCHMARK_10S_AUTO.md:69)。

**Track A 超參數(兩臂共用，除非註明)**

| 項目 | A3 Standard NFT | A1 DDPO | 出處 |
|---|---|---|---|
| LoRA | r 8、α 8、dropout 0、q/k/v/o | 同 | [THP]checkpoints/T10_A1_lr6e-4_s42_u640/MODEL_CARD.md:20 |
| LR 網格 → 選中 | {1e-5, 4e-5, 1e-4} → 1e-4 | {1e-4, 3e-4, 6e-4} → 6e-4 | [S10]math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md:84-86;[S10]results/auto/BENCHMARK_10S_AUTO.md:25-30 |
| group G / 每次更新 prompt 數 | 4 / 1 | 4 / 1 | MODEL_CARD(u640):11,36(640 updates = 2560 samples) |
| 每 clip 訓練時間步 | 4(50 步網格) | 4 | 同 :145 |
| sampler(評估) | 50 步、shift 1、guidance 1、instrumental、lyrics "[Instrumental]" | 同 | 同 :37,142-143;[S10L]docs/public/EXPERIMENT_MATRIX.md:5 |
| rollout sampler | Euler ODE,EMA old policy | Flow-SDE noise 0.7,current policy | [S10]math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md:63 |
| reference | velocity MSE 對初始 LoRA,係數 1e-4 | 轉移 KL × 0.04 | [S10]train/TRAINING_PREP.md:53 |
| 方法專屬 | nft_beta 1、adv_clip 5 | ddpo_clip 1e-4、ddpo_passes 2(每次更新 2 個 AdamW step) | MODEL_CARD(u640):28,31-33,56;[S10]math/ddpo_vs_nft/DDPO_VS_NFT.md:157 |
| old policy / EMA | old ← d·old + (1−d)·θ,d = min(0.5, 0.001·step);160 次更新時 d ≤ 0.16 | 無 EMA,每組重算 old | [S10]train/TRAINING_PREP.md:52 |
| optimizer | AdamW、wd 0.01、grad clip 1.0、LoRA A = kaiming、B = 0 | 同 | [S10]train/TRAINING_PREP.md:54-55;MODEL_CARD(u640):53,148 |
| 中止 guard | reference deviation 0.05 / 20 次更新 | 同(轉移 KL 放進該欄位) | MODEL_CARD(u640):26-27;[S10]train/TRAINING_PREP.md:73 |
| seed | 42 | 42 | MODEL_CARD(u640):141 |
| 訓練 reward | M3 adapter only(無 CLAP、無頻寬項) | 同 | [S10]docs/PREREG_P22_TRACK_A.md:49-54 |
| 更新預算 | screen 160(u160);u640 依規則未跑 | screen 160 + 正式續訓到 640 | [S10]docs/PREREG_P22_TRACK_A.md:58 |
| GPU | RTX 5070 Ti | RTX 5070 Ti | [S10]results/track_a/U160_RESULTS.md:48,75;MODEL_CARD(u640):160 |

**選擇與 guard 規則(預先登記，雜湊釘死)。** guard 失敗條件:尾段靜音 > 0.5 s、靜音比例 > 0.05、clipping > 0.001 等；選擇 = 合格且在動的 run 中 ΔM3 最大者，與其 CI 重疊者取最小 lr([S10]docs/PREREG_P22_TRACK_A.md:65-81)。
**Reward-hacking monitor**(寫於任何 M3 訓練結果之前)([S10]docs/REWARD_HACKING_MONITOR_PREREG.md:28-37):
- OVEROPT-SUSPECT = M3 上升且(CLAP 或 PQ/CE 顯著下降且 d_z ≤ −0.2,或 bw30 中位數 ≤ −10%,或 hf_ratio 顯著下降 d_z ≤ −0.3,或多樣性 ≤ 0.8 × A0)。
- DEGENERATE = ≥ 50% 片段 bw30 < 4 kHz,或非有限值，或 abort guard 觸發 → 停止。
- CLAP 與 M3 共用 CLAP encoder,不是獨立證據(同檔 :18)。

**統計。** 同 prompt、同種子配對;prompt-cluster bootstrap B = 10000;**單一訓練 seed**,CI 只涵蓋 prompt 與抽樣([S10]results/track_a/U160_RESULTS.md:5-6)。

## 1.4 數學原理(實際實作的公式)

**組內 advantage 正規化**(兩臂相同):R_i 為 M3 分數,G = 4,
A_i = (R_i − mean_G R) / (std_pop,G R + 1e-4),clip 到 ±5([S10]train/TRAINING_PREP.md:57;[S10]math/ddpo_vs_nft/DDPO_VS_NFT.md:86)。G = 4 時 |A| ≤ √3,clip 不會觸發([S10]train/TRAINING_PREP.md:49)。

**DiffusionNFT(A3)**([S10]math/ddpo_vs_nft/DDPO_VS_NFT.md:108-114,125-126):
- x_t = (1−t)x0 + tε,u = ε − x0;權重 w_i = clamp(½ + A_i/(2C), 0, 1),C = 5,β = 1(同檔 :87)。
- 隱式正負策略:v⁺ = β v_θ + (1−β) v_old、v⁻ = (1+β) v_old − β v_θ;x̂± = x_t − t v±;d± = avg|x̂± − x0|(detach、fp64、≥ 1e-5)。
- ℓ = (C/β)·avg[w·(x̂⁺ − x0)²/d⁺ + (1−w)·(x̂⁻ − x0)²/d⁻] + λ·avg(v_θ − v_ref)²,λ = 1e-4,v_ref = 初始 LoRA(B = 0)。
- 配方後等價於把 v_θ 回歸到 v_old + (A/(Cβ))·(u − v_old);G = 4 時 A/(Cβ) ∈ [−0.35, 0.35]。

**DDPO(A1)**,Flow-SDE(a = 0.7)([S10]math/ddpo_vs_nft/DDPO_VS_NFT.md:137-140,150-153):
- s_k = a√(t/(1−t)),μ_θ = x_k(1 + s_k²dt/(2t)) + v_θ(x_k)(1 + s_k²(1−t)/(2t))dt,σ_k = s_k√|dt|,log π_θ 為高斯 log-density 加總。
- 比率 ρ = exp(clamp(Δ̄, ±20)),Δ̄ = (log π_θ − log π_old)/N(逐元素平均);PPO 項 max(−A·ρ, −A·clip(ρ, 1−ε, 1+ε)),ε = 1e-4。
- KL_ik = avg(μ_θ − μ_ref)²/(2σ_k²);L = PPO + β_KL·KL,β_KL = 0.04;每次更新 2 個 pass、每 pass 一次 clip(1.0) + AdamW step。
- rollout/recompute parity:每元素 |gap| ≤ 1e-2,否則中止([S10]train/TRAINING_PREP.md:50)。
- **兩者的 reference 項不是同一個量**,原始 `reference_deviation` 不可跨臂比較([S10]math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md 第 2 節)。

**Best-of-N 期望**([S10]math/bon/THEORY_BON.md:46,107-111):對每個 prompt 的 M 個候選依 M3 排名(r = 0 最好),
U_N = Σ_r v_(r)·C(M−1−r, N−1)/C(M, N)(對所有大小 N 子集的精確平均，無 Monte Carlo);
R_N = (μ_N − μ_1)/σ_w(以組內 sd 為單位的挑選增益);常態預測 E[max of N iid N(0,1)]:N = 16 為 1.766、N = 32 為 2.070([S10]results/bon/BON_RESULTS.md:17-18)。

## 1.5 LR 篩選(dev_screen_instr 78 題,k = 0,ΔM3 vs A0)【DESCRIPTIVE】

| 臂 | lr | ΔM3 | guard | 訓練 reward 前 20 → 後 20 | 選中 |
|---|---|---|---|---|---|
| A3 NFT | 1e-5 | +0.009 | True | −0.910 → −0.939 | |
| A3 NFT | 4e-5 | +0.116 | True | −0.911 → −0.833 | |
| A3 NFT | 1e-4 | +0.572 | True | −0.906 → −0.320 | 是(網格邊緣) |
| A1 DDPO | 1e-4 | −0.007 | True | −1.024 → −1.053 | |
| A1 DDPO | 3e-4 | −0.013 | True | −1.067 → −1.015 | |
| A1 DDPO | 6e-4 | +0.099 | True | −1.077 → −1.353 | 是(網格邊緣) |

出處:[S10]results/auto/BENCHMARK_10S_AUTO.md:25-30。
- 篩選只報點估計，未報 CI(檔案只有點值)。兩臂都選在網格最大值；依規格不擴大網格([S10]docs/NEGATIVE_RESULTS.md:25)。
- A1 lr 6e-4 的訓練 reward 下降,ΔM3 卻 +0.099,只記錄未解釋([S10]docs/NEGATIVE_RESULTS.md:24)。

## 1.6 u160 開發面板(dev_panel_instr 20 題 × 16 首 = 320,配對 A0)【CONFIRMED(dev,單 seed)】

**A0 絕對值(n = 320):** M3 −0.758、CLAP 0.247、PQ 7.672、CE 6.396、CU 7.637、PC 4.378、MuQ 0.166、bw30 5406 Hz、bw30 < 4 kHz 比例 0.519([S10]results/auto/BENCHMARK_10S_AUTO.md:9)。
(A0 k = 0 單首面板:PQ 7.510、CE 6.378、CU 7.597、PC 4.436、CLAP unfused 0.434、CLAP HW3 0.261、MuQ 0.178、KL-PaSST 1.448 / 5.157([S10L]docs/public/BENCHMARK_10S.md:27-31))

| 指標(配對 Δ vs A0 [95% CI], d_z) | A3 NFT 1e-4 u160 | A1 DDPO 6e-4 u160 |
|---|---|---|
| M3 | **+0.613** [+0.510, +0.729], 2.41 | +0.085 [+0.013, +0.169], 0.47 |
| CLAP | −0.004 [−0.030, +0.021] | −0.020 [−0.036, −0.005], −0.55 |
| Audiobox PQ | +0.092 [+0.014, +0.177], 0.48 | −0.136 [−0.226, −0.043], −0.63 |
| Audiobox CE | +0.427 [+0.308, +0.558], 1.46 | −0.089 [−0.191, +0.012] |
| Audiobox CU | +0.258 [+0.174, +0.351], 1.25 | −0.256 [−0.348, −0.166], −1.20 |
| Audiobox PC | −0.140 [−0.226, −0.048], −0.66 | −0.057 [−0.121, −0.002] |
| MuQ-MuLan | −0.005 [−0.030, +0.019] | −0.029 [−0.048, −0.011], −0.68 |
| 頻譜重心 (Hz) | −723 [−844, −607], −2.61 | −126 [−185, −71], −0.93 |
| rolloff85 (Hz) | −1604 [−1839, −1370], −2.90 | −312 [−440, −195], −1.07 |
| hf_ratio(> 4 kHz) | −0.020 [−0.028, −0.013], −1.13 | −0.005 [−0.009, −0.002], −0.55 |
| bw30 (Hz) | −1799 [−2131, −1474], −2.31 | −42 [−252, +144] |
| 多樣性比 vs A0 | 0.82 | 1.00 |
| bw30 < 4 kHz 比例(A0 0.519) | 0.728 | 0.487 |
| 訓練 GPU-h(RTX 5070 Ti) | 0.42 | 0.50 |

出處:[S10]results/track_a/U160_RESULTS.md:25-37;GPU-h:[S10]results/auto/BENCHMARK_10S_AUTO.md:10,12。
**各臂絕對值:** 本面板(k 0–15)只記錄配對差；各臂在 32 候選池上的絕對值見 1.8 的 N = 1 列。

**Monitor 旗標與決策**([S10]results/track_a/U160_RESULTS.md:43-48,61-75):
- A3:REWARD_RISES、OVEROPT_SUSPECT(頻寬)、**DEGENERATE**(72.8% ≥ 50%)→ 依 N2,u640 正式訓練不啟動;`t22_formal_a3`、`t22_panel_a3_u640`、`t22_eval_a3_u640` 記為 Stopped by rule。【FAILED(停止)】
- A1:REWARD_RISES、OVEROPT_SUSPECT(CLAP、PQ/CE、頻寬),非 DEGENERATE → 依原規則繼續。
- **等預算比較只有 NFT u160 vs DDPO u160**(同 160 次更新、G = 4、同 GPU 型號);DDPO u640 是 4 倍更新，不可拿來和 NFT u160 比演算法優劣(同檔 :75)。

**觀察(未預先登記)。** A3 的 M3 增益伴隨強烈頻譜下移，與 S5 的低通偏好一致;Audiobox CE/CU/PQ 也上升、CLAP/MuQ 持平，無法在沒有聽測下區分「Audiobox 也偏好低通」與「部分是真實品質提升」(同檔 :52-53)。A1 u160 的小幅 M3 增益不轉移到任何其他指標(同檔 :54)。

## 1.7 A1 正式訓練:u349 失敗 → 重跑 → u640【FAILED(工程)→ CONFIRMED(dev,單 seed)】

- **第一次(`t22_formal_a1`)**:2026-12-16 約 17:44 +08 在第 349 次更新中止，rollout/recompute parity 每元素差 0.0128 > 1e-2;篩選時同類差常到 6–8e-3([S10]results/track_a/U160_RESULTS.md:69-72)。不是停止規則，是工程失敗；原 FAIL 保留([S10]docs/NEGATIVE_RESULTS.md:28)。
- **重跑(`t22_formal_a1_r2`)**:同 seed、從 u160 重新 fork,容忍改為「(1e-2, 5e-2] 記錄、> 5e-2 中止」;獨立審查 ADOPT,2026-12-16 18:51 +08 部署、18:57 +08 開始([S10]results/track_a/U160_RESULTS.md:73)。job 牆鐘 5640 s([S10]results/auto/BENCHMARK_10S_AUTO.md:52)。
- **放寬的容忍從未用到:** 重跑 480 次更新逐次 parity 中位數 5.6e-4、p99 4.9e-3、最大 5.5e-3,超過 1e-2 的次數 0([S10]results/track_a/A1_U160_U640.md:47)。失敗版與重跑在共同的 161–348 次更新:prompt 100% 相同、逐次 R_mean Pearson 0.710,差異來自 GPU 非決定性(同檔 :49)。

**u160 → u640(配對 Δ vs A0 [95% CI], d_z)**([S10]results/track_a/A1_U160_U640.md:7-17,21-24)

| 指標 | u160 − A0 | u640 − A0 | u640 − u160 |
|---|---|---|---|
| M3 | +0.085 [+0.013, +0.169] | **+0.680 [+0.525, +0.850]**, 1.82 | +0.595 [+0.471, +0.723] |
| CLAP | −0.020 [−0.036, −0.005] | −0.039 [−0.064, −0.016], −0.70 | −0.020 [−0.045, +0.007] |
| PQ | −0.136 [−0.226, −0.043] | +0.324 [+0.183, +0.485], 0.93 | +0.460 [+0.324, +0.593] |
| CE | −0.089 [−0.191, +0.012] | +0.645 [+0.432, +0.874], 1.26 | +0.733 [+0.543, +0.923] |
| CU | −0.256 [−0.348, −0.166] | +0.467 [+0.321, +0.637], 1.27 | +0.724 [+0.564, +0.885] |
| PC | −0.057 [−0.121, −0.002] | +0.402 [+0.250, +0.554], 1.13 | +0.458 [+0.308, +0.612] |
| MuQ | −0.029 [−0.048, −0.011] | −0.069 [−0.091, −0.045], −1.29 | −0.040 [−0.063, −0.013] |
| 頻譜重心 (Hz) | −126 [−185, −71] | −94.8 [−225.2, +31.9] | +31.1 [−59.6, +119.6] |
| bw30 (Hz) | −41.8 [−252.2, +144.3] | +173 [−117, +477] | +215 [−83, +498] |
| 多樣性比 | 0.998 | 0.848 | — |
| bw30 < 4 kHz 比例(A0 0.519) | 0.487 | 0.397 | — |
| 旗標 | REWARD_RISES、OVEROPT_SUSPECT | REWARD_RISES、OVEROPT_SUSPECT(1_clap、3_bandwidth) | — |

**學習曲線(訓練 R_mean,40 次更新窗)**:篩選段 1–160:−1.045 / −0.982 / −1.667 / −1.354;正式重跑 161–480 在 −0.903 到 −1.130 之間；481–520 −0.498、521–560 −0.288、561–600 −0.278、601–640 −0.336([S10]results/track_a/A1_U160_U640.md:30-45)。**DDPO 的 reward 要到第 480 次更新後才明顯上升。**
- u640 訓練 GPU-h 2.064(RTX 5070 Ti)([THP]checkpoints/T10_A1_lr6e-4_s42_u640/MODEL_CARD.md:160);optimizer steps = 640 × 2 passes(DDPO_VS_NFT.md:157)。
- **結論:** u640 在 M3 與四項 Audiobox 都大幅上升，但兩個文字對齊指標都下降、多樣性 0.85;沒有 A3 那種低通退化([S10]results/PHASE22D_RESULTS.md:36)。單 seed,不是方法層級結論。

## 1.8 Best-of-N(N = 1…32,M3 挑選)【CONFIRMED(dev,單訓練 seed)】

**設計。** 每模型每 prompt 32 候選(k 0–15 在 RTX 5070 Ti、k 16–31 在 RTX 5090 生成),全部在 RTX 5090 以 M3 評分；精確子集期望;prompt-cluster bootstrap B = 10000;預先登記 `PREREG_P22D_BON.md` 但**寫於看過 u160 結果之後**([S10]results/bon/BON_RESULTS.md:3;[S10]results/PHASE22D_RESULTS.md:104)。

**N = 1 與 N = 32(絕對值，括號 95% CI)**

| 模型 | N | M3 μ_N | R_N | PQ | CE | CU | CLAP | MuQ | bw30 < 4k | 出處 |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | 1 | −0.751 [−0.971, −0.555] | 0 | 7.659 | 6.384 | 7.645 | 0.2494 | 0.170 | 0.517 | [S10]results/bon/BON_RESULTS.md:13 |
| A0 | 32 | 0.473 [0.385, 0.563] | 1.851 [1.735, 1.949] | 8.144 | 7.464 | 8.137 | 0.2730 | 0.212 | 0.650 | 同檔 :18 |
| NFT u160(已停止) | 1 | −0.136 [−0.265, −0.016] | 0 | 7.762 | 6.824 | 7.885 | 0.2463 | 0.167 | 0.730 | 同檔 :49 |
| NFT u160 | 32 | 0.901 [0.739, 1.072] | 1.978 [1.823, 2.128] | 8.153 | 7.560 | 8.193 | 0.2433 | 0.209 | 0.800 | 同檔 :54 |
| DDPO u160 | 1 | −0.655 [−0.855, −0.476] | 0 | 7.539 | 6.327 | 7.427 | 0.2285 | 0.139 | 0.503 | 同檔 :85 |
| DDPO u160 | 32 | 0.469 [0.334, 0.607] | 1.724 [1.598, 1.862] | 8.059 | 7.422 | 8.060 | 0.2247 | 0.162 | 0.550 | 同檔 :90 |
| DDPO u640 | 1 | −0.075 [−0.172, 0.015] | 0 | 7.936 | 7.028 | 8.079 | 0.2078 | 0.103 | 0.389 | 同檔 :121 |
| DDPO u640 | 32 | **0.921** [0.773, 1.076] | 2.033 [1.857, 2.225] | **8.223** | 7.457 | 8.262 | 0.2235 | 0.123 | 0.650 | 同檔 :126 |

**預先登記 endpoint**([S10]results/bon/BON_RESULTS.md:155-179;[S10]results/PHASE22D_RESULTS.md:51-68):
- **PE1(M3 挑選會不會轉移到獨立品質):** 四個模型在 N = 32 的 PQ、CE 增益都顯著(Bonferroni family 12),例:A0 PQ +0.485 [0.215, 0.762]、CE +1.080 [0.762, 1.466];DDPO u640 PQ +0.287 [0.103, 0.437]、CE +0.429 [0.128, 0.701]。**CLAP 四個都無法判定。**【CONFIRMED】
- **PE2(base 抽 32 挑最好 vs RL 單次):** D = μ₃₂(A0) − μ₁(A1)。vs DDPO u640:M3 +0.548 [0.425, 0.672]、PQ +0.208 [−0.061, 0.420](無法判定)、CE +0.436 [0.105, 0.680]、CLAP +0.065 [0.014, 0.120](Bonferroni family 8)。**A0 Best-of-32 在 M3、CE、CLAP 仍勝過 DDPO u640 單次。**【CONFIRMED】
- 同 N(N = 32)DDPO u640 − A0:M3 +0.448 [0.314, 0.594];PQ +0.079 [−0.119, 0.294];CE −0.007 [−0.247, 0.235];CLAP −0.049 [−0.091, −0.006]([S10]results/PHASE22D_RESULTS.md:64)。
- 邊際遞減:四模型 PQ、CE 的 N₅₀ 都是 4;A0 PQ 從 N = 16 到 32 只再 +0.022(同檔 :66)。
- 挑選退化:M3 挑選偏向窄頻寬，A0 bw30 < 4 kHz 比例 0.517 → 0.650(CI [0.45, 0.85]);DDPO u640 0.389 → 0.650(同檔 :68)。

**數學預測 vs 實測**([S10]results/PHASE22D_RESULTS.md:72-80):A0 σ_w 預測 0.687、實測 0.661 [0.560, 0.774];A0 R₁₆ 預測 1.54、實測 1.593 [1.508, 1.665] → 兩個事前預測都在 CI 內【CONFIRMED】。R₃₂ 常態預測 2.070;A0 1.851、DDPO u160 1.724 顯著低於預測(高分尾較短)。轉移比 Q/R:A0 的 PQ 約 0.41–0.47,接近組內相關 ρ = 0.46 [0.37, 0.55]。
**成本**:A0 Best-of-32 每首生成 47.8 s(5070 Ti)/ 45.1 s(5090)+ M3 評分 1.8 s、NFE 1600;純成本兩平點約 155 首(推導值)(同檔 :86-91)。
**先前 BoN(M3 預先登記主臂，k 0–15 池):** σ_w 0.687;R(N) = 0.56 / 0.97 / 1.28 / 1.54(N = 2 / 4 / 8 / 16)([S10]results/m3/M3_CLUSTER_RESULTS.md:31)。**舊 RM 探索:** R16 = 1.47 [1.34, 1.62] 低於預測帶;Best-of-16 PQ +0.48 [+0.27, +0.70]、CE +0.88 [+0.50, +1.20],CLAP-m −0.008 [−0.036, +0.020] 不顯著([S10L]docs/public/BENCHMARK_10S.md:51-54)。
**硬體:** 同批片段在 5090 與 5070 Ti 上 M3 max|Δ| < 1e-6;但同 seed 在兩卡生成的音訊不同(相關約 0.79),k 16–31 同時換了 seed 與 GPU([S10]results/PHASE22D_RESULTS.md:96-98)。

## 1.9 Reward-hacking monitor 的評估【CONFIRMED / RETRACTED】

- 規則有發揮作用：抓到 A3 的低通移動(bw30 d_z −2.31)並停止([S10]docs/NEGATIVE_RESULTS.md:19)。
- **校準缺陷(NEGATIVE):** DEGENERATE 的絕對門檻「≥ 50% 片段 bw30 < 4 kHz」寫於沒有 A0 資料時;A0 本身 51.9% 就會觸發([S10]docs/NEGATIVE_RESULTS.md:20)。規則不改。
- **RETRACTED:** 當天提出「相對規則 share(A3) − share(A0) > 0.20 可讓 A3 繼續」是邏輯錯誤:0.728 − 0.519 = +0.209 > 0.20,同樣停止([S10]results/track_a/U160_RESULTS.md:65)。
- 後續 NFT 需新 ID 與新 protocol(`NFT_MONITOR_V2_DESIGN.md`),本兩階段未啟動【PENDING】([S10]results/track_a/U160_RESULTS.md:67)。

## 1.10 工程項目:Phase 20 G-bench、Phase 21 梯度庫

- **G-bench(RTX 5070 Ti):** 每首 1.51–1.52 s,與 G(2…32)無關，峰值 6.53 GiB,依序生成成本對 G 線性([S10]docs/EXPERIMENT_MATRIX.md:50-52)。【DESCRIPTIVE】
- **Phase 21 梯度庫(gradbank_v1_A / B):** controller 通用驗收判 FAIL(沒有交出要求的 checkpoint / trajectory / pairing 格式);資料是否可用尚未檢查([S10]docs/NEGATIVE_RESULTS.md:26;[S10]STATUS.md:36)。【FAILED】 依賴它的 Studies 1/2/4/5 梯度層級驗證全部未完成。

## 1.11 Studies 1–7(非時間延伸，舊 RM 實資料 + 推導 + MC)【NO-EFFECT / PRELIMINARY】

| Study | 結果(第一輪只用 10 題器樂 prompt 與 filter v1) | 標籤 | 出處 |
|---|---|---|---|
| 1 group size | 只得 G* ≥ 5 下界 | PRELIMINARY(INCONCLUSIVE) | [S10]docs/NEGATIVE_RESULTS.md:34 |
| 2 shrinkage advantage | G = 4 時 ESS 只 1.08–1.18;G ≥ 16 差 < 3% | NO-EFFECT | 同檔 :35 |
| 估計器 EB-running | 梯度 ESS +23.1% [22.6, 23.7](vs raw-reward oracle),換算每次更新進度最多約 +11%;結論維持現行估計器 | DESCRIPTIVE | [S10]math/estimators/RECOMMENDATION.md:15-16;[S10]STATUS.md:19 |
| 4 adaptive G | oracle Neyman 也只多 ≤ 4%;不優於固定 G | NO-EFFECT(NEGATIVE) | [S10]docs/NEGATIVE_RESULTS.md:36 |
| 5 reward uncertainty | MC-dropout 組內變異只有分數組內變異的 0.017 倍；懲罰無效或有害 | NO-EFFECT | 同檔 :37 |
| 6 adaptive reference | 30 秒 log 重播 v3 控制器持續振盪(c 0.067–4.53) | PRELIMINARY(HYPOTHESIS) | 同檔 :38 |
| 7 prompt sampling | silhouette 約 0.18;難度信度 ICC −0.024 | NO-EFFECT | 同檔 :39 |

限制:舊 RM、10 題、log 未去重(同檔 :40-41);M3 版本與真實訓練全部未做。

## 1.12 cross_rm(跨 RM 評測，舊 AIME RM 時期)【PENDING / 結果未查到】

- PREREG 寫於 2026-12-15 約 14:55(台灣時間),候選 R-AIME、Audiobox、MuQ-Eval、BT 系統身分、CLAP、MuQ-MuLan;AIME train 6240 / val 780 / test 780 對(`deepmir_local_research_wt/research/local_2026-12-15/cross_rm/PREREG.md:1-31`)。
- **第 2、3 階段結果檔未查到**:`cross_rm_2026-12-15/bench/results/` 為空;只公開了特徵索引與 s00 腳本(`deepmir_local_research_wt/research/local_2026-12-15/FILE_INDEX.md:16-18`)。
- 相關可用數字只有 M3 gate 的 AIME test 排序 0.696 vs 舊 RM 0.699(1.2 節)。

## 1.13 Track B 30 秒 Temporal(12/15–16 完成的部分)【NO-EFFECT / FAILED】

範圍：30 秒、舊 RM、seed 46、RTX 5070 Ti、24 個 development prompt;**不得與 10 秒結果混用**([S10]track_b_s46/DDPO_S46_RESULTS.md:8)。
- **DDPO s46 公平基準(預先登記):** R0A6 − A1_s46 ΔPQ −0.136 [−0.285, +0.017],未偵測到差異(加 seed 間 τ 0.1118 的敏感度 [−0.402, +0.130]);CE −0.247 [−0.446, −0.062] 顯著較差 → 「R0A6 勝過 DDPO」= False(同檔 :3,23-27)。【NO-EFFECT(假說被否證)】
- A1 − A0:PQ +0.23 [+0.07, +0.42]、CE +0.34 [+0.09, +0.61]、MuQ 文字 −0.032 [−0.056, −0.010]、CLAP HW3 −0.048 [−0.077, −0.018]、MuQ 多樣性 −0.055(p 0.046)(同檔 :34-42)。R0A6 − A0:CLAP HW3 −0.041 [−0.065, −0.016](同檔 :41)。DDPO 為 640 updates、2560 rollouts、lr 3e-4(lr 只在 seed 42 調過)(同檔 :65-66;[MS]BENCHMARK.md:53)。
- F46 絕對值(12/14 資料):A0 PQ 7.604、CE 6.968、MuQ 0.197、CLAP-m 0.237;R0A6 PQ 7.698、CE 7.057([MS]BENCHMARK.md:44,48)。
- **TTR 配對(PD3A6 / M23A6):** C2 不成立(全域偏離比 0.611 訓練紀錄 / 0.652 固定狀態，登記範圍 [0.77, 1.3])→ 只做描述，不加 seed([S10]track_b_s46/TTR_PAIR_RESULTS.md:3-10,23-25)。T5:A3 0.338、A6 0.737、PD3A6 0.613、M23A6 0.382(同檔 :44-49)。【FAILED(控制條件)】
- **MQAScore s46(描述性):** A1 − A0 −0.015 [−0.093, +0.073]([S10]docs/NEGATIVE_RESULTS.md:49)。

---

# 第二部分 P4_EXPR4_FORMAL(團隊正式規格:ACE-Step 1.5 Base + M3)

## 2.1 動機與比較組

團隊正式規格(P0):用同一個凍結 M3 訓練 DDPO 與 DiffusionNFT,比較兩者相對原始 ACE-Step 1.5 **Base** 的生成品質、文字一致性與人類偏好；單一 seed 42、純器樂、每首 10 秒；不加 Best-of-N、reward shaping 或大規模調參([E4]SPEC.md:7-15)。

| ID | 模型 | 微調 | Reward | LR(規格固定) |
|---|---|---|---|---|
| A0 | ACE-Step 1.5 Base | 無 | 無 | — |
| A1 | 同 Base | DDPO + LoRA | M3 | 6e-4 |
| A3 | 同 Base | DiffusionNFT + LoRA | M3 | 1e-4 |

出處:[E4]SPEC.md:9-13。此設計**無法**單獨估計 M3 相對其他 RM 的效果(同檔 :7)。

## 2.2 資料切分(200 / 20 / 100 + 20 human)【DESCRIPTIVE】

| Split | 數量 | 篩選 | 出處 |
|---|---|---|---|
| Train | 200 | 只文字篩選(train 側 2663 列 → 436 通過 → 去重 400 → 取 200) | [E4]results/final_report.md:76-79 |
| Validation | 20 | 同上 | 同上 |
| Test | 100 | 781 候選 → 文字剔除 661、HTDemucs 人聲 14、無法解碼 5、音質 1;人聲門檻：整段 ≥ 0.20 或任一 2 秒窗 ≥ 0.45 | 同檔 :60-67 |
| Human blind | 20(test 子集，生成前 seed 42 抽出) | — | 同檔 :83 |

- 320 個 YouTube ID 互不重複、無跨 split 重疊([E4]results/final_report.md:82)。
- **偏離:** 允許的 held-out 池只有 64 首合格，依固定順序從 train 側補 36 首(同檔 :73,326-328)。
- 公開版 `configs/data.yaml` 把一個排除池名稱遮蔽為 `frozen_candidate_list`(同檔 :365);本章只引用公開版。
- 音訊來源：課程 TA 提供的 MusicCaps 壓縮檔 5367 首(同檔 :43-46)。

## 2.3 CFG 1.0 決定

三組 guidance 皆為 1.0(關閉 CFG),在任何結果前宣告;ACE-Step 對 Base 的預設是 7.0。理由:DiffusionNFT 設計不用 CFG;規格指定的 lr 與經審查的 DDPO log-prob 重算都在 1.0 下建立([E4]results/final_report.md:329-331)。

## 2.4 Expr4 超參數總表(後續總表基準)

| 項目 | A1 DDPO | A3 DiffusionNFT | 出處 |
|---|---|---|---|
| Backbone | ACE-Step 1.5 Base(`ACE-Step/acestep-v15-base` commit e432212f,`model.safetensors` sha `4177f600…`,MIT);ACE-Step code `ca1e85fe`;未用 Turbo/SFT | 同 | [E4]results/final_report.md:91-95 |
| VAE / 文字編碼器 | 官方(Qwen3-Embedding-0.6B),凍結 | 同 | 同檔 :94,121-123 |
| Reward | M3(Robust_RM 087c9469,`M3_best.pt` 07e44165…,adapter r2),子行程伺服器，文字 = 生成器收到的 caption | 同 | [E4]configs/expr4.yaml:64-73;[E4]results/final_report.md:98-109 |
| 長度 / 取樣率 | 10.0 s、48 kHz stereo、instrumental、lyrics "[Instrumental]" | 同 | [E4]configs/expr4.yaml:8-11 |
| 推論 sampler | 50 步、shift 1.0、guidance 1.0、LM planner 關、float32 WAV | 同 | 同檔 :30-36 |
| rollout sampler | Flow-SDE(a = 0.7),current LoRA(on-policy) | Euler ODE,θ_old | 同檔 :47-48;[E4]results/final_report.md:151,166 |
| LoRA | r 8、α 8、dropout 0、q/k/v/o、init seed 42(A kaiming、B = 0);可訓練 5,505,024(全模型 2,399,377,542 的 0.23%) | 同 | [E4]configs/expr4.yaml:37;[E4]results/final_report.md:116-118 |
| Optimizer | AdamW β (0.9, 0.999)、ε 1e-8、wd 0.01;scheduler constant;grad clip 1.0 | 同 | [E4]configs/expr4.yaml:38-40 |
| Precision | decoder bf16 autocast、LoRA master fp32、TF32 關 | 同 | 同檔 :41 |
| LR | 6e-4 | 1e-4 | 同檔 :22-23 |
| Rounds / prompts per round / G | 200 / 1 / 4 | 同 | 同檔 :24-26 |
| Total rollouts | 800 | 800 | [E4]results/final_report.md:24-25 |
| Optimizer steps / backward / skipped / 零變異 | 200 / 3200 / 0 / 0 | 200 / 3200 / 0 / 0 | 同檔 :143-146 |
| 每 clip 訓練時間步 | 4(50 步網格) | 4 | [E4]configs/expr4.yaml:42 |
| Advantage | A_i = (R_i − mean R)/(std_pop R + 1e-4),clip ±5;std = 0 時 A = 0 但仍 step | 同 | 同檔 :43-44 |
| 方法專屬 | clip_range 1e-4、inner_epochs 1、first-pass limit 5e-5、parity 記錄 > 1e-2 / 中止 > 5e-2 | β 1.0、A_max 5、r = clamp(0.5 + clip(A, −5, 5)/10, 0, 1) | 同檔 :46-57;[E4]results/final_report.md:167 |
| Reference 係數 | KL β = 0.04(轉移 KL,參考 = 初始 LoRA) | c_ref = 1e-4(velocity MSE,v_ref = 初始 LoRA) | [E4]configs/expr4.yaml:50,56 |
| EMA | 無(old 在每輪由 current 重算) | old-policy EMA:θ_old ← d·θ_old + (1−d)·θ,d = min(0.5, 0.001·round);實際 d 0.001 → 0.2,未到上限;**評估用 current θ,不用 EMA** | 同檔 :57;[E4]results/VERIFY_FINAL_REPORT.md:25;[E4]results/final_report.md:175-176 |
| Guards | 靜音峰值 1e-4 × 3 輪 → FAIL;reference deviation 0.05(20 輪平均)只警示 | 同 | [E4]configs/expr4.yaml:58-62 |
| Checkpoints / 最終比較 | 0/50/100/150/200;第 200 輪 | 同 | 同檔 :27;[E4]SPEC.md:51-52 |
| Validation | 20 prompt × 1 首 / checkpoint,seed 跨輪跨方法共用;第 0 輪共用 | 同 | [E4]results/final_report.md:180-181 |
| Test 推論 | 100 prompt × 1 首、三組共用 seed;第 200 輪 checkpoint(DDPO `bd2a8350…`、NFT `12ccf16a…`);重試 0 | 同 | 同檔 :182-187 |
| 峰值正規化 | ACE-Step 官方輸出把每首峰值正規化到 −1 dBFS(rollout/val/test 一致) | 同 | 同檔 :188-190 |
| 訓練 GPU / 時間 | RTX 5070 Ti,job 1556,2341 s(9.9 s/輪) | RTX 5070 Ti,job 1557,2101 s(8.9–9.0 s/輪) | 同檔 :201-202 |
| 峰值 VRAM / RAM | trainer 7.14 GB、全卡 10.9 GB / 5.95 GB | 7.14 GB、10.9 GB / 5.73 GB | 同上 |
| Test 生成 GPU | RTX 5090(job 1558,159.4 s) | RTX 5090(job 1559,155.8 s);Base job 1554,155.0 s | 同檔 :203 |
| 訓練設定指紋 | 6dd49a65(兩組相同，差別只在演算法與 lr) | 同 | 同檔 :124 |

## 2.5 數學(Expr4 的實作差異)

- **DDPO:** μ、σ 同 1.4 節;L = mean_{i,k}[max(−A_i ρ, −A_i clip(ρ, 1−c, 1+c)) + β KL_k],ρ = exp((log p_θ − log p_old)/(T·C)),c = 1e-4,β = 0.04,KL_k = mean‖μ_θ − μ_ref‖²/(2σ_k²)([E4]METHODS.md:65-79)。**只有一個 inner epoch → ρ ≡ 1,clip 不作用，梯度就是 score-function 估計 −A_i ∇log p_θ**(同檔 :84-86)。這是與 Track A(2 passes)最重要的差別([E4]METHODS.md:219)。
- **DiffusionNFT:** L = (A_max/β)·mean[r‖x_t − t v⁺ − x₀‖²/w⁺ + (1−r)‖x_t − t v⁻ − x₀‖²/w⁻] + c_ref·mean‖v_θ − v_ref‖²,w± 為 detach 的 fp64 平均絕對誤差(≥ 1e-5)、A_max = 5、c_ref = 1e-4;移植自官方 `train_nft_sd3.py`(NVlabs commit cbb14f84)([E4]METHODS.md:123-138)。

## 2.6 正式結果 Table 1(test100,MusicCaps reference)【CONFIRMED(單 seed)】

| Model | CLAP ↑ | FAD ↓ | KL-PaSST ↓ |
|---|---|---|---|
| ACE-Step 1.5 Base | **0.2486** [0.2225, 0.2737] | 6.34 [5.41, 9.48] | 1.520 [1.284, 1.793] |
| + DDPO (M3) | 0.2306 [0.2043, 0.2569] | **6.29** [5.28, 9.41] | **1.504** [1.284, 1.749] |
| + DiffusionNFT (M3) | 0.1350 [0.1116, 0.1591] | 12.23 [10.08, 15.77] | 2.043 [1.725, 2.391] |

出處:[E4]results/final_report.md:241-245;未四捨五入值 [E4]results/table1_objective.csv:2-4(Base 0.24855 / 6.33926 / 1.52028;DDPO 0.23064 / 6.28576 / 1.50448;NFT 0.13496 / 12.23219 / 2.04283)。

**相對 A0 的配對差**([E4]results/final_report.md:251-254)

| 比較 | ΔCLAP | ΔFAD | ΔKL-PaSST | 判讀 |
|---|---|---|---|---|
| DDPO − Base | −0.0179 [−0.0291, −0.0074](36% 題目變好) | −0.05 [−0.29, +0.18] | −0.016 [−0.101, +0.057] | CLAP 顯著小幅變差;FAD、KL n.s. |
| NFT − Base | −0.1136 [−0.1409, −0.0866](16% 題目變好) | +5.89 [+4.07, +7.18] | +0.523 [+0.336, +0.712] | 三項皆顯著變差 |

- **評估器:** CLAP = `music_audioset_epoch_15_esc_90.14.pt`(HTSAT-base、無 fusion、與 HW3 相同)48 kHz、原始 caption cosine;FAD = VGGish 16 kHz 128 維，每組 100 首共 1000 frame 對 100 reference 算一個 set-level 值，與 scipy `sqrtm` 一致；KL-PaSST = `passt-s-f128-p16-s10-ap.476-swa` 32 kHz、KL(ref ‖ gen)([E4]results/final_report.md:216-229)。
- **參考值:** reference 對 caption 的 CLAP 0.331;兩半各 50 首 reference 互算 FAD 5.01 ± 0.47(100 首規模的噪音底)(同檔 :232-233)。
- **統計:** CLAP/KL 為 prompt bootstrap B = 10000;FAD 為 prompt bootstrap B = 1000(`[E4]results/set_metrics.json` 的 `protocol/bootstrap`;[E4]results/final_report.md:225)。FAD 的 bootstrap 因重抽重複樣本而偏高(CI 不對稱，例 Base 6.34 [5.41, 9.48])。
- **test100 上沒有 M3 或 Audiobox:** P4 正式報告只算 CLAP/FAD/KL(規格主表只允許三項，[E4]SPEC.md:78-84)。**test100 的 M3、Audiobox:未查到(本階段未計算)。**
- 獨立驗算:VERIFY_FINAL_REPORT 判 PASS-WITH-FIXES,Table 1 九個平均與九個 CI 全部吻合([E4]results/VERIFY_FINAL_REPORT.md:1,7-8)。

## 2.7 Validation M3、學習曲線與頻譜【DESCRIPTIVE】

**val20 M3(20 首平均，無 CI)**([E4]results/final_report.md:262-265)

| 輪次 | 0(Base) | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|
| DDPO | −0.922 | −0.911 | −0.898 | −0.880 | −0.928 |
| DiffusionNFT | −0.922 | −0.884 | −0.562 | **−0.127** | −0.245 |

**val20 CLAP(事後以 CPU 補算)**:DDPO 0.258 / 0.255 / 0.260 / 0.251 / 0.234;NFT 0.258 / 0.264 / 0.271 / 0.244 / 0.161([E4]results/final_report.md:279-287)。

**訓練 reward(每 25 輪平均原始 M3;本章以 `[E4]results/training_logs.csv` 的 `reward_mean` 重算，與報告列出的 5 個窗吻合)**

| 輪次 | 1–25 | 26–50 | 51–75 | 76–100 | 101–125 | 126–150 | 151–175 | 176–200 |
|---|---|---|---|---|---|---|---|---|
| DDPO | −0.978 | −1.037 | −0.978 | −0.914 | −1.041 | −0.989 | −0.948 | −0.834 |
| NFT | −0.790 | −0.866 | −0.823 | −0.626 | −0.359 | −0.203 | **+0.166** | −0.300 |

- clip 前梯度範數中位數:DDPO 0.0008 → 0.0014;NFT 0.008(1–25)→ 0.140(176–200,最大 3.92)([E4]results/final_report.md:271-275)。
- 圖:`deepmir_local_research_wt/expr4/results/figure1_training_reward.png`(訓練 reward)、`figure2_objective.png`(Table 1 長條圖)。

**NFT 第 176–200 輪不穩定**([E4]results/final_report.md:302-306):梯度範數中位數 0.140 = 第 151–175 輪的 3.9 倍、第 1–25 輪的 17 倍；訓練 reward +0.166 → −0.300,組內 sd 加倍(1.02 vs 0.46,[E4]results/VERIFY_FINAL_REPORT.md:12);‖v_θ − v_ref‖² 第 200 輪 20 輪平均 0.309、單輪 1.565,第 196–200 輪觸發警示；val M3 −0.127 → −0.245。依規格比較第 200 輪，沒有改用第 150 輪(同檔 :307)。
**DDPO:** 對參考 KL 最大 0.0104、最後 0.0003,無警示;log-prob 重算逐元素最大差 0.0033、事件 0 次(同檔 :160,308)。

**頻寬診斷(不列主表)**([E4]results/final_report.md:293-300)

| 集合 | 頻譜重心 Hz | rolloff85 Hz | > 4 kHz 能量比 | bw30 Hz |
|---|---|---|---|---|
| Test reference | 1996 | 3828 | 0.0318 | 5798 |
| Test Base | 2167 | 4094 | 0.0318 | 5562 |
| Test DDPO | 2214 | 4205 | 0.0363 | 6112 |
| Test NFT | **632** | **868** | **0.0005** | **1697** |
| Val NFT 第 0 → 200 輪 | 1645 → 581 | — | 0.0072 → 0.0001 | 4523 → 1702 |
| Val DDPO 第 0 → 200 輪 | 1645 → 1703 | — | 0.0072 → 0.0090 | 4523 → 5079 |

## 2.8 真人盲聽【PENDING(12/16)】

20 題 × 3 組 = 60 首，三選一(overall / quality / text),隨機基準 33.33%([E4]SPEC.md:88-100)。12/16 正式報告時 0 份回覆,Table 2 全部 Pending,不模擬([E4]results/final_report.md:31,258;[E4]results/table2_human.md)。盲測音檔保留原始響度未正規化，可能影響投票(同檔 :382)。後續盲聽結果屬 P7,不在本章。

## 2.9 偏離規格、限制與結論

**偏離**([E4]results/final_report.md:326-341):test 從 train 側補 36 首;CFG 1.0;lr 是在 **1.5 SFT** 上選的(Track A Phase 22),不是 Base([E4]METHODS.md:237-238);DDPO 適配(Flow-SDE、KL、每 clip 4 步、1 inner epoch);訓練 smoke 先失敗一次(675 個非 LoRA 參數 `requires_grad=True`,權重雜湊未變)後修正;正式流程由 controller 分階段提交。
**限制**(同檔 :347-356):單 seed;FAD 只 100 首(噪音底約 5.0);KL-PaSST 主要反映 prompt 模糊度;train/val 只做文字篩選;M3 授權未確認;人評未完成。
**結論(可量測):** NFT 在此設定確實大幅提高 M3(val +0.677),但三項客觀指標都顯著變差、頻寬大幅縮減;DDPO 在 200 次更新內 M3 與三項指標幾乎不變，只有 CLAP 小幅下降(同檔 :312-315)。**「reward hacking」與「DDPO 更新太小」在原報告中標為推測**(同檔 :317-320)。

---

# 第三部分 跨 P3 / P4 綜合判讀(供總報告第 4 節使用)

**Q1 NFT 為什麼比 Base 差?**【可量測部分 CONFIRMED,因果部分 PRELIMINARY】
- 兩個 backbone 都出現同方向：Track A(SFT,160 次更新)M3 +0.613、bw30 −1799 Hz、重心 −723 Hz([S10]results/track_a/U160_RESULTS.md:25,35,32);Expr4(Base,200 輪)test 重心 2167 → 632 Hz、bw30 5562 → 1697 Hz([E4]results/final_report.md:296,298)。
- 方向與 M3 的反事實低通偏好一致(S5:6 kHz +0.20、4 kHz +0.25,CI > 0)([S10]results/m3/M3_CLUSTER_RESULTS.md:29);連 Best-of-N 挑選也把窄頻寬比例從 0.517 推到 0.650([S10]results/PHASE22D_RESULTS.md:68)。
- 差別：Track A 時 Audiobox PQ/CE/CU 上升、CLAP 持平;Expr4 時 CLAP −0.114、FAD 幾乎翻倍，且第 176–200 輪梯度暴增、偏離 1.565。可能因素(未分離):backbone(SFT vs Base)、更新數(160 vs 200)、晚期不穩定。沒有 checkpoint 150 的 test 評估，無法判斷「早停」是否會好很多(依規格本來就不做)。

**Q2 DDPO 為什麼和 Base 差不多?**【PRELIMINARY,證據支持「更新量不足」】
- Expr4 DDPO 只有 1 inner epoch(ρ ≡ 1)、200 個 optimizer step,梯度範數中位數 ~1e-3(NFT 的 1/10 到 1/100)、KL 最後 0.0003([E4]results/final_report.md:271-275,308)。
- Track A DDPO 用 2 passes/更新，到 u160(320 steps)ΔM3 只 +0.085;訓練 reward 到第 480 次更新後才上升，u640(1280 steps)才 +0.680([S10]results/track_a/A1_U160_U640.md:7,30-45)。Expr4 的 200 steps 落在「尚未起飛」的區間內。
- lr 6e-4 是在 SFT 上選的([E4]METHODS.md:237-238),Base 上未調。

**Q3 M3 是否適合繼續當 reward?**【CONFIRMED 的弱點清單】
- 文字不敏感(S3 +0.009 [−0.146, 0.171])、AIME 排序 0.696 ≈ 舊 RM 0.699 且可能有污染、獎勵低通([S10]results/m3/M3_CLUSTER_RESULTS.md:27-29;[S10]M3_INTEGRATION.md:31)。
- CLAP 與 M3 共用 encoder,CLAP 不是完全獨立證據([S10]results/auto/BENCHMARK_10S_AUTO.md:71)。
- M3 挑選能轉移到 Audiobox PQ/CE,但不轉移到 CLAP(四個模型都無法判定)([S10]results/bon/BON_RESULTS.md:155-166)。
- A0 Best-of-32 在 M3/CE/CLAP 勝過最好的 RL 單次(DDPO u640)([S10]results/PHASE22D_RESULTS.md:55-62)。

**本兩階段被否證或撤回的假說:** 「R0A6 勝過 DDPO」(Track B s46);「相對頻寬規則可讓 A3 繼續」(RETRACTED);「M3 像偏好 RM(P5 pattern)」不成立(ρ_CE 0.66、ρ_PQ 0.54 > 0.5,[S10]results/m3/M3_CLUSTER_RESULTS.md:31);Study 4 adaptive G 不優於固定 G;舊 RM BoN 的 P2 預測帶不成立。
**被確認的預測:** M3 BoN 的 σ_w 與 R₁₆ 事前預測都在實測 CI 內([S10]results/PHASE22D_RESULTS.md:74-78)。

---

## 4. 不可直接比較的結果(原因)

| 結果 | 不可比的對象 | 原因 |
|---|---|---|
| Track A(dev_panel_instr 20、dev_screen 78) | Expr4 test100 / val20 / Phase 2 D100 | backbone 不同(1.5 SFT vs Base);prompt 集不同;DDPO 2 passes vs 1 inner epoch;更新數不同;CLAP 定義不同(Track A 的 CLAP 是 monitor 用的 LAION-CLAP,Expr4 是 HW3 music checkpoint) |
| Track A NFT u160 | DDPO u640 | 更新數 160 vs 640(4 倍),且 NFT 依規則停止([S10]results/track_a/U160_RESULTS.md:75) |
| BoN 池(k 0–31) | u160/u640 面板(k 0–15) | 候選數不同、k 16–31 換 GPU 型號(5090)與 seed;A0 M3 −0.751(池)vs −0.758(面板) |
| Expr4 val20 M3 | Expr4 test100 | 不同 prompt 集;val 無 CI、n = 20;test 沒算 M3 |
| Expr4 test100 | Phase 2 dev D100 | test100 是鎖定正式 test;D100 是 development 集 |
| Track B s46(30 秒、舊 RM) | 任何 10 秒結果 | clip 長度、RM、prompt 集、seed 都不同 |
| M0–M3 val PA | gate AIME 0.696 | 不同資料集(Music Arena val 77 對 vs AIME test 780 對) |

## 5. 未查到 / 矛盾清單

1. **M0–M3 在 test 集(Music Arena 256、MusicPrefs 206、CMI-Pref 406、MUSDB 50)的 PA/DA/MA:未查到。** α、β 的精確定義:未查到。
2. **cross_rm 第 2、3 階段結果:未查到**(`cross_rm_2026-12-15/bench/results/` 為空)。
3. **Expr4 test100 的 M3、Audiobox:未查到**(P4 未計算)。
4. **Track A backbone 矛盾:** model card 寫 "ACE-Step 1.5 base"([THP]…/MODEL_CARD.md:15),BENCHMARK_10S、PLAN_10S、Expr4 METHODS 都說是 SFT;base sha 也與 Expr4 Base 不同。本章採 SFT。
5. Track A 各臂在 k 0–15 面板上的絕對值未直接記錄(只有 Δ);以 BoN N = 1(k 0–31)的絕對值代替，兩者候選集不同。
6. LR 篩選只有點估計，沒有 CI。
7. Phase 21 梯度庫資料是否可用：未檢查。
8. 10 秒 MQAScore、10 秒盲聽：未執行(PENDING)。
9. Expr4 val20 M3 沒有 CI;Expr4 validation CLAP 是事後補算([E4]results/final_report.md:285-286)。
10. 舊版 `[S10L]docs/public/STATUS.md` 仍寫「A3/A1 Pending(等 RM)」,已被 `[S10]STATUS.md`(12/16 晚)取代；引用以後者為準。
