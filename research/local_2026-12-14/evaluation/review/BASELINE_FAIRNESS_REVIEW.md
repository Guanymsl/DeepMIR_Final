# Baseline 公平性獨立審查(2026-12-14;供 Codex 排程)

審查日期 2026-12-14。範圍:A1 DDPO、A2 Temporal DDPO、A3 DiffusionNFT、A6 Temporal DiffusionNFT,及 A6_perm、固定 λ=0.25、λ 退火、A5/A7/A8。僅讀文件、設定與程式;未讀凍結確認集(候選清單第 301–600 個)、聽測素材與答案鍵;未執行訓練。

縮寫:TNFT = `TemporalDiffusionNFT/`;docs 即 `TNFT/docs/`。「未記錄」= 我讀到的文件與程式裡找不到,不代表沒做。

## 結論

**DDPO baseline 弱;A2(Temporal DDPO)實質上沒有被評估。**A1/A2 的正式 640 首比較只用 lr 1e-5,實測與 A0 無差(A1−A0 +0.0001,KL 1e-5 級)。之後補的 lr 篩選只有 A1、單一 seed、160 次更新(=640 首)、格點 {1e-5, 1e-4, 3e-4},最佳值落在格點邊界(3e-4),從未延長到 1280/2560。同時 A3 在 lr 1e-5 下到 2560 首才從 +0.005 升到 +0.26,所以「640 首的 DDPO 對 NFT」與「2560 首的 A3/A6 對 A0」不可比。結論「A6 優於 DDPO」目前不成立,只能說「A6 優於未訓練動的 DDPO」。A3 vs A6 的比較本身(同 lr、同步數、同 seed 配對)相對公平,但 lr 也沒有各自調過。

---

## 0. 12-14 優先序更新(依使用者指示)

**公平的 learning-rate tuning 優先於增加 A6 seed。** 理由:即使有 30 個 seed 證明 A6 > A3,只要 A3 是因為 lr 沒調好而輸,方法優勢仍可被質疑。各方法目前的 lr 狀態:
- A3、A6 都只用過 lr 1e-5,沒有各自調過;
- A1 只在 s42 上試過 3 個點,最佳值落在格點邊界;
- A2 修正版從未訓練。

Codex 排程順序:
1. §7 的公平 lr tuning(A1、A3、A6 同一套程序;A2 等 smoke 通過後加入);
2. §6 第 1、4 項(DDPO 延長、A2 修正版);
3. 之後才是更多 A6 seed、固定 λ、退火。

本機同時在合成環境跑同樣的「各方法各自取最佳 lr」對照,共 90 runs(`local_phase4_2026-12-14/results/p4lr/`)。標記為 **SYNTHETIC**,只用來預判,不能代替真實訓練。

## 1. 各方法實際設定

共同(所有方法):ACE-Step 1.5 SFT、30 秒、G=4、生成 50 步、LoRA r8/α8 q/k/v/o、AdamW wd 0.01、max_grad_norm 1.0、adv_clip 5、每樣本 4/50 個隨機訓練 timestep、同一 AIME RM。來源:`TNFT/configs/standard_nft.json`(全檔)、`TNFT/scripts/train.py:563-566,670-673`(timestep 子取樣)、`docs/WEEKEND_CAMPAIGN_2026-12-13.md` 第 1 行。

| 項目 | A1 DDPO | A2 Temporal DDPO | A3 NFT | A6 Temporal NFT | 證據 |
|---|---|---|---|---|---|
| 訓練取樣 | Flow SDE noise 0.7 | 同 A1 | stock Euler ODE | 同 A3 | `train.py:428`;`tnft/ddpo.py:35-43` |
| 評估取樣 | stock ODE(與訓練取樣不同) | 同 | ODE | ODE | `train.py:429` |
| 取樣步數 | 50 | 50 | 50 | 50 | `standard_nft.json` steps |
| 訓練 timestep/樣本 | 4(隨機,共 50) | 4 | 4 | 4 | `standard_nft.json` train_timesteps_per_sample |
| 每組 optimizer 步數 | **2**(ddpo_passes) | 2 | 1 | 1 | `tnft/ddpo.py:27` |
| lr(正式) | 1e-5 | 1e-5 | 1e-5 | 1e-5 | `standard_nft.json` learning_rate;`docs/PROGRESS_REPORT_2026-12-11.md:874` |
| lr sweep | 1e-4、3e-4(僅 A1、s42、160 updates) | **未做** | R0 全為 1e-5;Rubric 側 R1 1e-4、R2 3e-4 與 1e-4 只做 320 首、s42 | 同 A3(R1 A6 244 首、R2 A6 10 輪中止) | `docs/RESEARCH_PROGRESS_2026-12-12_1000.md:262-270`;`docs/AGENT_HANDOFF.md:40-41`;`docs/RESEARCH_PROGRESS_2026-12-12_2200.md:220` |
| 參考/KL 懲罰 | β_KL 0.04(transition KL) | 同 | reference_coefficient 1e-4(velocity MSE,非分布 KL) | 同 A3 | `tnft/ddpo.py:27,83`;`standard_nft.json` |
| clip | PPO ε=1e-4(first-pass 容許 log-ratio ≤ clip/2=5e-5) | 同,另每秒各自 clip | 無 PPO clip;靠 adv_clip 5 + 混合式 w | 同 | `tnft/ddpo.py:27,112-114` |
| old policy | 每組更新前重算 | 同 | type-1 decay min(0.001·step, 0.5) | 同 | `docs/REPAIR_2026-12-10.md:13`;`PRIOR_INDEX.md` §1.1 |
| temporal credit | 無(λ 在 ddpo 為 0) | `local_ddpo`/`segment_ddpo`;**舊 A2 有 B1/B2 bug(λ 沒乘、整段 mask)** | 無 | 雙重置中,λ=1 | `docs/PLAN_V2_2026-12-12.md:55`;`docs/PROGRESS_REPORT_2026-12-11.md:870` |
| 取樣數里程碑(首) | 640(160 updates)。lr 1e-4/3e-4 也僅 640 | 640 | 640 / 1280 / 2560(updates 160/320/640) | 同 | `scripts/research_matrix.py:formal`;`docs/RESEARCH_PROGRESS_2026-12-12_1000.md:200-210` |
| 訓練 seed 數 | lr 1e-5:3(42–44);lr 1e-4/3e-4:**1**(42) | lr 1e-5:3;修正版:**0** | 640:3;2560:約 7–12(依快照) | 同;2560 配對 A6_perm 7–9 | `research_matrix.py`;`docs/PHASE_B_QUALITY_PANEL_2026-12-13.md:7-41` |
| GPU 時間 | 11.8 s/update(5090)、17.5 s(5070 Ti);160 updates ≈ 0.54/0.8 h;lr 1e-4/3e-4 各 1894/1901 s | 未記錄(約同 A1) | 9.9 s/update(5090)、約 16 s(5070 Ti);640 首 ≈ 0.46 h;2560 首(480 updates 延長)4932 s | 同 A3(A6 s43/s44 延長 7855/7761 s,在 5070 Ti) | `docs/PROGRESS_REPORT_2026-12-11.md:329`;`docs/RESEARCH_PROGRESS_2026-12-12_1000.md:185-196`;`docs/TRAINING_EFFICIENCY_2026-12-13.md:7-10` |

附註:
- `summary.json` 的 gpu_hours 只是 training-loop wall time,不含載入與評估,不可當 allocated GPU-hours(`docs/FAILURE_ANALYSIS.md:15`)。Slurm accounting 未啟用(`docs/TRAINING_EFFICIENCY_2026-12-13.md:15`)。
- 官方 Flow-GRPO 設定(研究者自己的對照):lr 3e-4、LoRA r32/α64、noise 0.7、clip 1e-4、β_KL 0.04、每樣本訓練步數 9/10;本專案 DDPO 為 r8/α8、4/50 步,文件估計有效步長小官方約 60 倍(`docs/UNIFIED_CREDIT_2026-12-10.md:89,228,261`;`docs/PLAN_TO_MONDAY_2026-12-11.md:235`)。官方數值是作者轉述,我未對照原論文。
- 其他變體:
  - A6_perm:同 A6,但整組共用時間排列 π,640 → 2560,lr 1e-5(`docs/PHASE_B_QUALITY_PANEL_2026-12-13.md:8`)。
  - 固定 λ=0.25:s54 配對 A6 控制,「prepared, not submitted」(`EXPERIMENT_LEDGER.json` key `local_phase2_integration_2026_12_13.candidate_states.fixed_lambda025_s50`)。
  - λ 退火:s50 640→1280 switch(λ=0 自 update 160 起),單 seed,無主體改善(`EXPERIMENT_LEDGER.json` jobs.1448)。
  - A5:2560 首 s42,崩潰。A7:2560 首 3 seed,崩潰(validation −1.0)。A8:640 首 s42 pilot,單 seed(`docs/RESEARCH_PROGRESS_2026-12-12_1000.md:200-210`;`docs/AGENT_HANDOFF.md:44`)。

## 2. DDPO / Temporal DDPO 是否充分學習

| 檢查 | 結果 | 證據 |
|---|---|---|
| 訓練 reward 曲線仍上升? | **未記錄**。只找到 24 prompt validation 單點:lr 1e-5 +0.002、1e-4 +0.021、3e-4 +0.031;沒有 DDPO 逐步訓練 reward 趨勢或收斂判斷。正式 lr 1e-5:A1 與 A2 逐步 R 相關 0.9997,A1−A0 +0.0001,「等於 A0」 | `docs/RESEARCH_PROGRESS_2026-12-12_1000.md:262-270`;`docs/PROGRESS_REPORT_2026-12-11.md:624,649` |
| 是否只一組 lr? | 正式比較只有 1e-5。補測 1e-4、3e-4 僅 A1、s42、160 updates;**A2 完全沒補測**。最佳值在格點上緣(單調上升),尚未括住最佳值 | 同上;`scripts/weekend_worker.py:374` |
| 「有學到」的門檻 | 自設門檻 G3:KL ≥ 1e-3、clip 比例 5–30%。3e-4 為 KL 7.1e-4、clip 4.8%,判「部分通過」,仍低於自己的門檻 | `docs/RESEARCH_PROGRESS_2026-12-12_1000.md:36,264` |
| 取樣/timestep 子取樣是否造成劣勢? | 有可能。DDPO 為 SDE 取樣但以 ODE 評估;每樣本只訓練 4/50 個 timestep(官方 9/10);PPO ε=1e-4 配 first-pass 容許 5e-5,信賴區域極小。NFT 同樣 4/50,但 NFT 目標本身不需 SDE。文件未記錄「DDPO 訓練 timestep 數或 SDE 步數」的敏感度實驗 | `train.py:428-431`;`tnft/ddpo.py:100-115`;`docs/PLAN_TO_MONDAY_2026-12-11.md:235` |
| 長訓練? | **未做**。A3 在 lr 1e-5 於 640 首 +0.008/+0.000/−0.003,1280 首 +0.100/+0.021/+0.093,2560 首 +0.262/+0.217/+0.302(validation);A3 的起飛發生在 300–400 updates。DDPO lr 3e-4 只跑到 160 updates,無法知道是否同樣晚起飛或更快 | `docs/RESEARCH_PROGRESS_2026-12-12_1000.md:200-208`;`scripts/weekend_worker.py:381` 註解 |
| Temporal DDPO 修正版 | 已 commit(84af537,B1/B2/B5,155 測試),**從未做 GPU 訓練**;GPU smoke 被跳過(`skipped_until_valid_block_gate`);審查指出逐秒正負在全曲 first-pass parity 可互相抵銷,gate 尚未接 | `docs/RESEARCH_PROGRESS_2026-12-12_2200.md:309,955`;`scripts/weekend_worker.py:558`;`PRIOR_INDEX.md` 第 322 行 |
| 研究者自己的定性 | 「A1/A2 不能代表 Flow-GRPO 的能力,只能當步長不足的例子」;DDPO 是「次要線」 | `docs/PROGRESS_REPORT_2026-12-11.md:629,664`;`docs/RESEARCH_STATUS_2026-12-12_1700.md:117` |

## 3. 是否在相同樣本數 / 更新數 / GPU-hours 下比較

| 比較 | 樣本數 | 更新(組)數 | optimizer 步數 | GPU-hours(約) | 公平? |
|---|---|---|---|---|---|
| A1/A2(lr 1e-5)vs A3/A6,640 首 | 640 = 640 | 160 = 160 | A1 320 vs A3 160 | A1 0.54 h vs A3 0.46 h(5090),約 1.2 倍 | 樣本與組數相同,DDPO 多 2 倍 optimizer 步與 1.2 倍時間;但 lr 1e-5 下 DDPO 沒動,比較沒有鑑別力 |
| A1(lr 3e-4)vs A3/A6,640 首 | 640 = 640 | 160 = 160 | 同上 | 同上 | 僅 s42、僅 validation,不是 3-seed 正式比較 |
| A1 vs A3/A6,1280 首 | A1 **無** | — | — | — | 不可比 |
| A1 vs A3/A6,2560 首 | A1 **無** | — | — | A1 缺約 480 updates(5090 約 1.6 h,5070 Ti 約 2.4 h) | 不可比。2560 的 A6−A3 +0.04 vs A3−base +0.26,DDPO 尚欠一個量級的訓練量 |
| A3 vs A6,640/1280/2560 | 相同 | 相同 | 相同 | 相同(單位更新成本 A6≈A3,R0 5090 約 10 s) | 公平(同 lr、同 seed、同 prompt、同 GPU 配對);限制見第 5 節 |
| A6 vs A6_perm | 相同 | 相同 | 相同 | 同 | 公平;但 perm 比 A3 低 −0.09,不是 A3 的對等基準 |

證據:`scripts/research_matrix.py`(formal 640、updates=samples/G);`docs/TRAINING_EFFICIENCY_2026-12-13.md:7-10`;`docs/PROGRESS_REPORT_2026-12-11.md:329`;`docs/RESEARCH_PROGRESS_2026-12-12_1000.md:200-210`;`scripts/weekend_worker.py:25`(DDPO_COST=1.2)。

## 4. 獨立於訓練 reward 的品質評估覆蓋

| 方法 | 640 首 | 1280 首 | 2560 首 |
|---|---|---|---|
| A1(lr 1e-5) | held-out 300 prompt × 3 seed;Audiobox 四軸(A1−A0 皆 ±0.001);CLAP | 無 | 無 |
| A1(lr 1e-4/3e-4) | 僅 24 prompt validation;獨立品質評估**未記錄** | 無 | 無 |
| A2 | held-out(A2−A0 +0.0001);Audiobox/CLAP 未逐項查到 | 無 | 無 |
| A3 | held-out + Audiobox + CLAP | 部分:s42 CLAP/Audiobox 24 prompt 配對;1280 與 2560 cohort 分開 | development 300 prompt;Audiobox/MuQ/CLAP 只在 s42、s45 兩 seed 的重生音訊(每模型 40 首) |
| A6 | 同上 | 同上 | 同 A3;CLAP 中央 10 秒 A6−A3 12 seed 皆降(均差 −0.0164);Audiobox PQ A6−A3 −0.42/−0.38(兩 seed);MuQ s42 −0.045、s45 −0.026 |
| A6_perm | 無 | 無 | RM + 重生音訊(s45) |
| A5/A7/A8 | A7 640:Audiobox PQ 3/3 小降;A8 640 s42 validation +0.058 | 無 | A5/A7 崩潰,僅 RM |
| 聽測 | 素材完成,**未收資料**(只引用文件說法,未讀聽測素材) | — | — |

證據:`docs/PROGRESS_REPORT_2026-12-11.md:667-690`;`docs/PHASE_B_QUALITY_PANEL_2026-12-13.md:7-41`;`docs/AGENT_HANDOFF.md:49-52,100-104`;`docs/PHASE2_INTEGRATION_2026-12-13.md:11`;`docs/EVALUATION_EXTENSION.md:22,32`。訓練與評估 RM 同為 AIME;Audiobox/CLAP/MuQ 是獨立代理,皆非真人偏好。

## 5. 弱 baseline 風險清單(嚴重度由高到低)

| # | 風險 | 嚴重度 | 證據 | 對結論的影響 |
|---|---|---|---|---|
| 1 | DDPO 只在 640 首比較,lr 1e-5 下沒動(等於 A0);A3 同 lr 要到 1280–2560 首才起飛 | 致命 | `PROGRESS_REPORT_2026-12-11.md:629,649`;`RESEARCH_PROGRESS_2026-12-12_1000.md:200-208` | 任何「A6/A3 優於 DDPO」的表述不成立 |
| 2 | DDPO lr 篩選只有 3 點、單 seed、160 updates、最佳在格點邊界、未達自設 G3 門檻 | 高 | `RESEARCH_PROGRESS_2026-12-12_1000.md:36,262-270` | 不知道調好的 DDPO 能到哪 |
| 3 | A2(Temporal DDPO)正式版有已證實的 B1/B2 bug,修正版從未訓練 | 高 | `PLAN_V2_2026-12-12.md:55`;`weekend_worker.py:558` | 「時間 credit 在 DDPO 與 NFT 都有效」這類跨框架主張無資料 |
| 4 | 各方法 lr 不是各自調:A3/A6 全用 1e-5;Rubric R1/R2 只做 320 首 s42,A6 在較大 lr 中止 | 高 | `AGENT_HANDOFF.md:40-41`;`RESEARCH_PROGRESS_2026-12-12_1000.md:220`;`PROGRESS_REPORT_2026-12-11.md:612` | A6 的局部分量有效步長約 A3 的 6 倍以上(研究者命題 2),A6 > A3 可能部分來自步長;「A3 lr×4/×10」對照已寫入 blitz 但 blitz v2 取消、**未做** |
| 5 | DDPO 以 SDE 訓練、ODE 評估;4/50 timestep、PPO ε=1e-4;無敏感度實驗 | 中高 | `train.py:428-431`;`ddpo.py:27` | DDPO 可能被設定拖累,量級未知 |
| 6 | 2560 首的 A6−A3 效應小:全曲 +0.03 [+0.004, +0.058](12 seed,Holm 0.025),前 24 秒 −0.167、尾 6 秒 +0.822;Audiobox 與 CLAP 為負或中性 | 中(對 A3 vs A6 比較) | `PHASE_B_QUALITY_PANEL_2026-12-13.md:39-41`;`AGENT_HANDOFF.md:49-52` | 優勢是時間位置再分配(尾段),不是全面變好;獨立評估不支持品質提升 |
| 7 | 獨立評估覆蓋稀疏:2560 的 Audiobox/MuQ 只有 2 seed 重生音訊;1280 與 2560 cohort 不同;無真人聽測 | 中 | `PHASE2_INTEGRATION_2026-12-13.md:11`;`PHASE_B_QUALITY_PANEL_2026-12-13.md:56` | 無法排除 RM 尾段偏差被利用 |
| 8 | A6_perm 低於 A3(−0.09),只證明「對齊的時間結構勝過亂序結構」,不證明勝過 A3 的獨立增益 | 中 | `PHASE_B_QUALITY_PANEL_2026-12-13.md:14` | 對照解讀需謹慎 |
| 9 | 固定 λ=0.25、退火:一個 s50 pilot,尚未有多 seed 配對 | 中 | `EXPERIMENT_LEDGER.json` jobs.1448;`post10_2026_12_14` | 不能支持「退火修正尾段問題」 |
| 10 | GPU-hours 統計口徑不一(training loop wall time),跨卡型(5090 / 5070 Ti)速度差 1.6 倍,同 seed 固定同卡 | 低 | `FAILURE_ANALYSIS.md:15`;`TRAINING_EFFICIENCY_2026-12-13.md:7-10` | 同 seed 內可配對;不同 seed 的時間不可直接比 |
| 11 | 防誤讀:`EXPERIMENT_LEDGER.json` 的 post10 條件佇列含 GPU 預算 24 h,使用上限 2 個新 seed | 資訊 | `EXPERIMENT_LEDGER.json` key `post10_2026_12_14` | 補跑預算要與此競爭,需另行授權 |

## 6. 為公平比較,Codex 需補跑的最小正式訓練清單

單位成本(5090,R0):NFT/A6 10 s/update;DDPO 約 11.8–12 s/update;2560 首 = 640 updates。DDPO 5070 Ti 約 17.5 s。預估只含訓練 loop,不含 300 prompt 評估(5 模型約 55 分,見 `RESEARCH_PROGRESS_2026-12-12_1000.md:188`)。評估只用 development 集,不碰凍結確認集。

| 優先 | 項目 | 設定 | seed | 預估 GPU-h(訓練) | 理由 | 驗收條件 |
|---|---|---|---|---|---|---|
| 1 | A1 lr 3e-4 延長到 1280 → 2560 | 沿用 `ddpo_3e-4` 的 state.pt 續跑;同 prompt/seed 排程、timestep、生成 seed | s42 先行,再加 s43、s44 | 單 seed 約 1.6 h(續跑 480 updates);3 seed 約 4.8 h | 彌補致命風險 1:同樣本數下與 A3/A6 的 2560 首直接比較 | 逐里程碑(640/1280/2560)的 development 300 prompt 全曲 RM 配對差、同 seed 的 A3/A6;參考偏差與 ratio-outside 不越界;至少 2 seed |
| 2 | A1 lr 1e-3(或 ≥ 3e-4 的上緣點)160 updates | 其餘同 | s42 | 約 0.55 h | 找出調好的 lr,括住最佳點(3e-4 為格點邊界) | 至少一個 lr 的值低於、一個高於最佳點;記錄 validation、KL、clip 比例;不穩則給中止紀錄 |
| 3 | A3 與 A6 的 lr ×4(4e-5)160/320 updates 步長對照 | 同 R0 設定,只改 lr | s42(必要時 s43) | 各約 0.5–1 h(640–1280 首) | 把「A6 步長較大」與「時間 credit」分開(風險 4);blitz 已登記但未跑 | A3_lr4 與 A6 同預算配對;若 A3_lr4 ≈ A6,則 A6 優勢歸因於步長 |
| 4 | A2 修正版(local_ddpo)smoke → 640 → 延長 | 用 `84af537` 之後、含 valid-block gate 的版本;lr 取項目 2 的最佳值 | s42 先行 | smoke 約 0.1 h;640 首約 0.6 h;2560 首約 2.1 h | 風險 3:跨框架比較需要有能學的 Temporal DDPO | `λ=0` 時與 A1 逐位元一致(已有測試);GPU smoke 的 first-pass parity 通過;與 A1(同 lr)同 seed 配對 RM 差 |
| 5 | A1 DDPO 的 SDE/ODE 與 timestep 敏感度 | A1 在項目 1 的最佳 lr 下,timestep 4→8,或評估改用 SDE | s42 | 約 1 h | 風險 5:排除 DDPO 設定自身拖累 | 以相同樣本數、同 seed 報告差異;不增加新的統計檢定 |
| 6 | A6 固定 λ=0.25 與 λ 退火(多 seed 配對) | 依 ledger 已準備的設定,到 2560 首 | s51、s55(post10 已核准的上限) | 約 2.2 h/seed | 回答 A6 是否必須拖著尾段偏差;與 DDPO 公平性無關,但屬 A6 內部 baseline | 配平後前段 Audiobox PQ ≥ +0.02、CLAP 下界 ≥ −0.01(ledger 已定) |

排序依據(影響 / 成本):1、2 成本低、直接影響 DDPO 結論;4 次之;3 影響「A6 > A3」的因果解讀;5、6 最後。總計最小集合(1–4,s42 單 seed 起)約 4–5 GPU-h 即可判斷 DDPO 是否能追上;全 3 seed 約 8–10 GPU-h。

## 7. 公平 lr tuning 協議(預先登錄;Codex 執行)

**目標。** 比較「各方法在相同 tuning 預算下各自的最佳 lr」,同時給出完整的 lr–效果曲線。結論必須同時滿足兩個條件,缺一不可:
- 各自最佳 lr 下 A6 > A3;
- A6 的曲線在大部分格點上都高於 A3。

**格點與預算(每個方法相同)。**
- lr ∈ {1e-5, 3e-5, 1e-4, 3e-4, 1e-3}(對數等距)。
- 若最佳值落在格點邊界,向外補 1 點(×3);每個方法最多補 2 點,補點規則對所有方法一致。
- 每個方法的 tuning 預算相同:**相同的 lr 點數 × 相同的更新數 × 同一張卡型**,並記錄 GPU-h。

**兩階段(successive halving,事先固定)。**
1. **Stage 1**:每個 lr 跑 320 updates(1280 首),seed s42。
   - 不能只跑 160 updates:A3 在 lr 1e-5 要到 300–400 updates 才起飛,短期篩選會系統性偏好大 lr。
2. **Stage 2**:Stage 1 前 2 名延長到 640 updates(2560 首)。
   - 選擇用 Stage 2 的終點值;Stage 1 只負責淘汰。

**選擇資料與準則(避免 winner's curse)。**
- 選 lr 只用訓練用的 validation prompt(驗證切分,建議 ≥ 64 個)。**不用**正式報告的 development 300,也絕不碰第 301–600 個。
- 準則:validation 全曲 AIME R 最大,且同時滿足以下事先固定的約束;任一不滿足就淘汰該 lr:
  - 未崩潰:validation R 沒有出現比峰值低 0.1 以上的持續下跌;
  - 參考偏差與 ratio-outside 在既有門檻內;
  - Audiobox PQ 相對 A0 不低於 −0.1。
  - 這兩條約束是為了避免選到「靠 RM 漏洞衝分」的 lr。

**確認(與選擇分開)。**
- 每個方法在自己選出的 lr 下跑 3 個新 seed(s43–s45)到 2560 首,在 development 300 上評估:AIME、Audiobox 四軸、CLAP、MuQ、尾段訊號。
- 方法間比較用同 seed、同 prompt 的配對差。
- 同時報告「同 lr」與「各自最佳 lr」兩種比較,不只報對 A6 有利的那一種。

**步長混淆的額外對照。**
- 已有的 matched-strength(更新範數配平)控制繼續保留。
- 若「A3 各自最佳 lr」≈ A6,即判定 A6 的優勢主要來自有效步長,並如實報告。

**估計成本(5090,只算訓練 loop)。**
- 每個方法:Stage 1 為 5 × 320 × 約 10–12 s ≈ 4.4–5.3 h;Stage 2 為 2 × 320 × 10–12 s ≈ 1.8–2.1 h;確認為 3 × 640 × 10–12 s ≈ 5.3–6.4 h。合計約 11.5–14 h。
- A1、A3、A6 三個方法約 35–41 GPU-h;A2 smoke 通過後再加約 12 h。
- **最小版本**:Stage 1 只跑 {1e-5, 1e-4, 1e-3},Stage 2 取前 1 名,確認 2 個 seed。每個方法約 6 h,三個方法約 18 GPU-h。最小版本的結論須標註為「粗格點」。

**DDPO 特有。**
- A1、A2 的 lr 格點在 DDPO 這一族上移一格:{3e-5, …, 3e-3}。理由:作者轉述的官方設定為 3e-4,且本專案 LoRA 秩較小(r8)。
- PPO ε 與 β_KL 不在 lr tuning 範圍內;另列一項 2×2 敏感度(ε ∈ {1e-4, 1e-3} × β_KL ∈ {0.04, 0.01}),只在最佳 lr 下 s42 跑 640 首。

### 這份審查沒有做的事
- 未對照 Flow-GRPO / DiffusionNFT 原論文數值,「官方設定」是研究者文件的轉述。
- 未逐項查驗 A2 在 640 的 Audiobox/CLAP(只見 A1 列);也未確認 A1 lr 1e-4/3e-4 是否做過 300 prompt held-out(文件僅見 24 prompt validation)。
- 未檢視叢集上的原始 `train_log.jsonl`,故 DDPO 逐步訓練 reward 曲線寫「未記錄」。
- 未引用任何凍結確認集內容、聽測素材或答案鍵。
