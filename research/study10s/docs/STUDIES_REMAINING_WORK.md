# STUDIES_REMAINING_WORK:七項研究與 Combined 尚未完成的工作與實作方法

**狀態日期:**2026-12-16 晚。本文件只說「還沒做的事該怎麼做」,不含新結果。已完成的部分與數字以 `EXPERIMENT_MATRIX.md`、`THEORY.md` 與各研究的 `research_ext/studyN_*/RECORD.md` 為準;Study 3 的完成部分在 `../math/bon/`。

## 0. 先讀這五件事

1. **Phase 21 梯度庫失敗(gradbank_v1_A / B)。**controller 的驗收規則判 FAIL,原因是 "Custom run has no complete checkpoint, safe trajectory or development pairing":兩個項目沒有交出 controller 要求的 checkpoint / trajectory / pairing 產物格式。**梯度庫本身有沒有寫出可用資料,尚未檢查。**因此:
   - 任何需要梯度庫的步驟(投影誤差、梯度範數 / cosine / SNR、estimator × G × adaptive G × 不確定性的梯度層級比較)有兩條路:
     - **(路 A)**先檢查 gradbank_v1 的輸出(在擁有者本機與叢集,不在本 repo)是否完整;不完整就重新以 controller 要求的格式打包(checkpoint 完整、trajectory 安全、與 development 面板配對),走新的 controller 項目與獨立審查。修法列在 `../TAKEOVER_RUNBOOK.md` §C 第 7 項。
     - **(路 B,建議先做)**不依賴 controller 格式,寫一支自給自足的離線腳本:載入 A0 LoRA(lora_B = 0)與一個 u160 checkpoint,在固定的 dev_screen_instr 子集上對同一批 rollout 直接 backward,輸出每個 estimator 的梯度範數 / 彼此 cosine。腳本放 `research_ext/studyN_*/scripts/`,先在 RTX 5070 Ti 上跑小規模(估計 < 1 GPU 小時,**待實測**),結果標示「離線腳本,非 controller 項目」。
   - 本文件以下所有「梯度庫」步驟都遵守這條。
2. **目前沒有任何「NFT / DDPO + 方法 X」的真實訓練資料。**矩陣上這些格子都是 Pending,原因是每項都還沒打包成 controller 項目:需要新的實驗 ID、預先登記、獨立審查。
3. **原始 NFT 在 u160 因 N2(DEGENERATE)停止。**在 `NFT_MONITOR_V2_DESIGN.md` 的新監測協定被批准前,NFT 臂的新訓練只能走探索性路徑(新 ID、新結果目錄,與原始停止並列報告),不得改判原始 A3。這影響所有 NFT 欄的項目。
4. **公平比較規則**(`../math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md`):NFT 與 DDPO 同預算(各 160 次更新、G = 4、RTX 5070 Ti)、各自調自己的學習率、學習率選擇規則 `train/screen_rules.py`(v2.1)不得修改、比較時用 matched-strength(同漂移)而不是同 lr。DDPO u640 與 NFT u160 比較必須寫明預算差異。
5. **紅線。**不得開啟凍結集(`frozen_candidate_list`);訓練種子變異不能由 320 首推得(單種子);公開 repo 只放彙總與匿名序號;GPU 時間只在同型號內比較。

**共同的流程(每個新項目都要走)**

| 步驟 | 內容 |
|---|---|
| a | 寫預先登記(格式比照 `PREREG_P22_TRACK_A.md`:固定輸入 sha256、設定、檢定族與 α、停止規則、解讀限制),**在任何新資料出現前**寫定並記 sha256 |
| b | 獨立審查(fresh context 審查者,如實記錄) |
| c | 打包成 controller 項目(新 ID,例如 `x_<study>_<arm>_<變體>`;新結果目錄,不覆寫 `t22_*`) |
| d | 部署後只由 controller 執行;不得手動重跑已完成項目;失敗只能以新的 retry 項目補 |
| e | 結果由 `code/publish_bundle.sh` 發布,先過隱私掃描 |

**共用的訓練入口(已存在)。**`train/train10.py` 以模組匯入未修改的 trainer(`TemporalDiffusionNFT` 的 `scripts/train.py`,不在本 repo),`METHOD = {"A3": "standard", "A1": "ddpo"}`,設定檔 `train/configs/nft_10s.json`、`train/configs/ddpo_10s.json`。範例(實際由 controller 呼叫;本機單機驗證用):

```bash
python research/study10s/train/train10.py --arm A3 --lr 4e-5 --seed 42 --updates 160 \
    --tag x_demo_A3 --rm team --rm-freeze <FREEZE.json> --milestones 80 160
python research/study10s/code/gen10.py --arm x_demo_A3 --state <state.pt> --split dev_panel --k 16 --out <outdir>
python research/study10s/train/score_dir.py ...      # 以 M3 為任一 adapter 打分(參數待確認,見 --help)
python research/study10s/eval/eval10.py --clips <dir> --out <dir> --label PROVISIONAL
python research/study10s/eval/paired.py ...          # 配對差與 CI(參數待確認)
```

評估端固定:開發面板 20 題 × k = 0..15、LR 篩選 78 題、訓練 1314 題(`code/splits10.py` 驗證 sha256);主要指標 M3 reward,獨立指標 Audiobox PQ / CE / CU、CLAP、MuQ;頻譜退化以 `NFT_MONITOR_V2_DESIGN.md` 的 S1–S5 / C1 分類。

---

## Study 1:Group size G = 2…32

**已完成。**閉式 ρ²(G)、固定每次更新 rollout 數時 G* = 1 + √(V_w/V_b)、舊 RM 實資料的 G 曲線與 30 秒 log 的雜訊尺度(≥ 8 clips,G*_cur ≥ 5,標為 INCONCLUSIVE)、G-bench 推論成本(每首 1.51–1.52 s,G = 2…32 一樣;峰值 6.53 GiB;成本線性,無批次收益)。程式在 `research_ext/study1_group_size/`。

**未完成。**M3 的實 reward 離線重跑;梯度庫(Failed);真實訓練(NFT、DDPO)。

### 1-a. M3 離線重跑(CPU / 單卡評分,不需訓練)
- 前置:A0 池(16 首 × 20 題)已有 M3 分數(`results/` 的 A0 M3 逐首表;匿名序號)。
- 做法:把 `research_ext/study1_group_size/real_G_curve.py` 的 reward 欄位改成 M3 欄位後重跑(`--metric` 之類的參數是否存在待確認;若無,複製成 `real_G_curve_m3.py`,只改資料載入段)。
- 預先登記:凍結 G 網格 {2, 4, 8, 16}、估計器清單、bootstrap 設定(prompt 群集、B = 10000)、輸出欄位。
- 成功條件:M3 的 ρ²(G) 曲線與舊 RM 曲線同單調;V_w/V_b 的 CI 寬度夠決定 G* 落在 {2, 4, 8} 的哪一側。否則標 INCONCLUSIVE。
- 硬體:CPU,< 1 小時。

### 1-b. 真實訓練:固定 rollout 預算下比較 G
**NFT(A3)**
- 改什麼:`train10.py` 目前沒有 `--group-size`。新增一個旗標,寫入 `cfg["group_size"]`(設定檔已有此鍵,`nft_10s.json` = 4),並在 `check_config` 放寬 G 的檢查;`updates` 依 `U = N_tot / (B·G)` 反算,使每條臂 N_tot = 640 rollouts(G = 2 / 4 / 8 → U = 320 / 160 / 80)。**這是對 wrapper 的修改,屬工程變更,需審查**(trainer 本體不動)。
- 設定:G ∈ {2, 4, 8},同一個學習率(取 NFT 篩選結果選出的 lr),2 個種子(42 與另一個預先登記的種子),其餘同 `nft_10s.json`。
- 預先登記要凍結:N_tot、G 與 U 的對應、lr、種子、主要 / 次要端點、檢定族。主要端點:開發面板 M3 增益(matched rollouts);次要:梯度範數對 G 的擬合(Lemma S1.3)。
- 成功條件:G* 的方向與理論一致(G = 4 不劣於 G = 2、G = 8 的差異有明確 CI);不一致就記為理論與實驗不符。
- 硬體:RTX 5070 Ti ×1–2;約 6 次 × 20–25 分鐘(Study 1 RECORD §9b 的外推,待實測)。**NFT 受 N2 影響,需用探索性 ID 且與 v2 監測並列。**

**DDPO(A1)**
- 改法同上(`configs/ddpo_10s.json` 也有 `group_size`);先做 T3:G ∈ {2, 4, 8} 各 1 次更新,檢查 trajectory 儲存的 VRAM;若 G = 8 峰值 > 15 GiB,DDPO 上限定為 G = 4(RECORD §9a 的決策規則)。
- 其餘同 NFT;學習率用 DDPO 自己篩選出的 lr(`FAIR_COMPARISON_SPEC.md` §3)。
- 注意:DDPO 不記 reference deviation,用 transition KL 做 guard;比較時用 matched-strength,不要直接比 lr。

### 1-c. 已排定的小量測(可先做)
- T1(生成 batched 與 sequential 比較)、T2(訓練各階段計時)已由 G-bench 部分完成;未做的是 batched 路徑(`gen.sample(caption, seeds[:b])` 是否支援清單參數)。決策:batched/sequential 斜率比 < 0.7 才改寫成本模型。硬體 RTX 5070 Ti,約 10 分鐘。

---

## Study 2:Shrinkage advantage 與其他估計器

**已完成。**G = 4 閉式與界(±5 clamp 在 G ≤ 26 不觸發)、ρ²(mean, A*) = (G−1)/G、最佳縮放與 limma 型收縮權重 w* = (G−1)/(d0+G−1)、MC(校準、t5、左偏情境;EB 的配對 ESS 相對 current ≥ 0.97,G = 4 時 1.08–1.18)、舊 RM 實池;**建議維持現行估計器**(`../math/estimators/RECOMMENDATION.md`)。

**未完成。**M3 的實池重跑;梯度層級驗證(梯度庫 Failed);真實訓練。

### 2-a. M3 離線重跑
- 做法:對 A0 池的 M3 欄位重跑 `research_ext/study2_shrinkage_advantage/real_pool.py` 與 `weak_limit_geometry.py` 的 Part C。
- 要先看:M3 的 d0。RECOMMENDATION 的條件:凍結 d0 = 16 時 EB 勝 current(對標準化目標)僅在真實 d0 ≳ 3.2(`eb_margin_check.json`:d0 = 2.5 時 −8%,3 時 −1%,4 時 +4.9%,5 時 +8%)。
- 預先登記:d0 凍結規則(從 pool 擬合還是固定 16)、判定門檻。
- 硬體:CPU,< 1 小時。

### 2-b. 梯度層級驗證(需梯度庫或路 B 腳本)
- 目標:驗證 α_eff = γ(parallel)或 2γ + α − 2(orthogonal)的功率律,以及不同 estimator 下 ⟨g, E ĝ⟩² / E‖ĝ‖² 的實測比值(Study 2 的 ESS)。
- 做法(路 B):`research_ext/study2_shrinkage_advantage/` 已有 `mc_gradient.py`(合成)與 `advlib.py`(estimator 函式庫:current、grpo_ddof1、mean、loo、EB…);新寫 `scripts/real_gradient_ess.py`:對 dev_screen_instr 子集取 G = 4 的 rollout,用 `advlib.estimator_suite` 計算各 estimator 的 advantage,逐一 backward,記錄每個 estimator 的梯度向量範數與 cosine。
- 成功條件:實測 ESS 比與 MC 預測(1.08–1.18)的區間重疊,或明確記錄不一致。
- 硬體:RTX 5070 Ti,估計約 1 GPU 小時(待實測)。

### 2-c. 真實訓練(「no harm」檢查,不是優越性檢驗)
**NFT(A3)**
- 改檔:advantage 在 trainer 的 `tnft/credit.py`(`credit_weights(method='standard')`,第 53–60 行附近;趨勢見 `../math/ddpo_vs_nft/DDPO_VS_NFT.md` §2)。**依專案規則不改 trainer 本體**,所以做法是在 `train10.py` 以「monkeypatch 方式在記憶體中替換」,與現有 `install()` 的 RM 接法同型(`train10.py` 的 `install` / `tapped`);EB 的實作用 `research_ext/study2_shrinkage_advantage/advlib.py` 的 EB-running(d0 = 16,lagged running pooled variance,衰減 0.9)。需審查(對 trainer 的 monkeypatch)。
- 設定:G = 4,160 updates,current vs EB,3 個種子/臂 ≈ 6 次 × 19 分鐘 ≈ 115 GPU-min(Study 2 RECORD §9b,TRAINING_PREP 外推,待實測)。
- 預先登記:估計器程式 sha256(`estimators.py` 前綴 6971312010146e79 已在 RECOMMENDATION 的 PREREG-EST-10S-v1 文字中)、d0、種子、端點(開發面板 M3 增益)、「no harm」界(例如非劣界,數值要在看資料前定;**本文件不替你定數字**)、matched-deviation 比較(EB 漂移較快,見 RECOMMENDATION 風險)。
- 預期:效果 ≈ √1.23 ≈ +11% 以內;3 種子無法分辨(最小可檢出效應:4 對 47%、8 對 26%、20 對 15%、40 對 10%;**這組數字來自 30 秒舊 RM 的 power_check.json,不是 10 秒 M3**,只當量級參考)。因此只當「無傷」檢查。
- 硬體:RTX 5070 Ti。

**DDPO(A1)**
- advantage 呼叫同一個函式(`DDPO_CREDIT['ddpo'] = 'standard'`),所以同一個 monkeypatch 兩邊都生效。DDPO 的 Adam ε ≈ 步長 5%,常數縮放不完全中性;EB 的 RMS ≈ 1,影響小。
- 設定、種子、端點同 NFT;guard 用 transition KL。若預算不足,DDPO 只跑 1 個種子並標明為探索。

---

## Study 3:Best-of-N

**已完成。**order statistics 理論(`../math/bon/THEORY_BON.md`)、預先登記預測(`BON_PREDICTIONS_PREREG.md`)、A0 + M3 選曲 N ≤ 16(標準化增益 0.560 / 0.969 / 1.283 / 1.538 於 N = 2 / 4 / 8 / 16,來源 `../math/bon/bon_m3_primary_instr20.json`)、舊 RM 探索性池(`REAL_POOL_OLDRM_EXPLORATORY.md`)。**Running(phase22d):**把 A0、A3 u160、A1 u160、A1 u640 每題擴到 32 首(k = 16..31,RTX 5090 生成並逐首標記硬體),640 首在同一張卡上重評;預先登記 `PREREG_P22D_BON.md` 已部署(2026-12-16 18:51 +08)。

**未完成(依序)。**
1. 等 phase22d 的 `t22_bon*` 項目 PASS 後,**離線分析 N = 1..32**:延伸 `math/bon/apply_prereg_m3.py`(與 `code/bon10.py` 的 `bon_weights`,精確 N-subset 期望);輸出每臂 N = 1..32 的選曲期望、prompt 群集 bootstrap CI、winner's curse(選擇器分數 vs 獨立指標)、成本表。主要端點:PE1(12 個估計,Bonferroni α* = 0.05/12)、PE2(8 個估計,α* = 0.05/8)。判讀只依 `PREREG_P22D_BON.md`;**不得事後加端點當主要結果**。硬體 CPU,< 1 小時。
2. **BoN 與 NFT / DDPO 的整合表:**同一圖上並列「N 倍推論成本的 BoN」與「訓練後 N = 1」,橫軸用推論 + 訓練 GPU 分鐘(成本模型 `THEORY_BON.md` §4,G-bench 的每首 1.51–1.52 s)。純 CPU 彙整,不新增 GPU 實驗。
3. **選曲器換成獨立評估器的 BoN(MQAScore):**10 秒 MQAScore(320 首器樂池與各臂面板)是獨立 controller 項目,待打包與審查(`RESOURCE_BUDGET.md` 估計 20–40 GPU-min,1 張 RTX 5070 Ti)。用途:檢查 M3 選曲在不同評估器下是否轉移(winner's curse)。
4. **NFT / DDPO 分別的 BoN(「訓練後再選曲」):**phase22d 已含 A3 u160、A1 u160 / u640 的 32 首池,所以 NFT 與 DDPO 兩欄的資料收集已在跑;不需要新訓練。待做的是依預先登記分析(見 1)。

**成功條件:**依預先登記:PE1 的 α* CI > 0 才稱「轉移」,< 0 稱「負轉移」;12 個都報告。

---

## Study 4:Adaptive group size

**已完成。**結論:維持固定 G(NEGATIVE)。目標 Q = ⟨g, Eĝ⟩²/E‖ĝ‖²;LOO 的最佳配置 (n_p − 1) ∝ σ_p(依 SD);現行標準化 advantage 下固定 G 最佳;pilot 重用的偏誤 E[s²_N]/σ²(舊 RM 實資料 0.70–0.71 或 1.29–1.31);樣本分割去偏但損失約 24% Q;舊 RM d0 ≈ 21–40 時 oracle Neyman 對 LOO 只增 ≤ 4%。程式在 `research_ext/study4_adaptive_group_size/`(`alloc_sim.py`、`adaptive_bias_real.py`)。

**未完成。**M3 離線重跑;真實訓練(需要新的 trainer 路徑)。

### 4-a. M3 離線重跑(決定要不要往下做)
- 做法:對 M3 欄位重跑 `alloc_sim.py real_resampled` 與 `adaptive_bias_real.py part_pool`(參數名依腳本 `--help`,待確認)。
- **決策規則(Study 4 RECORD §9,先凍結再跑):**oracle Neyman 的 LOO 增益 < 1.05 → 關閉主題,不做訓練;增益 ≥ 1.10 → 才提出「歷史式(無偏)Neyman 配置 + LOO」的實作;1.05–1.10 之間未定義,**預先登記時必須補上處置**。
- 硬體:CPU,< 1 小時。

### 4-b. 真實訓練(只在 4-a 觸發 ≥ 1.10 時)
**NFT(A3)與 DDPO(A1)**
- 改什麼:trainer 目前每題固定 G;需要「同一次更新內各題不同 G」與明確 W1 / W2 權重的新路徑。**RECORD 明說:這需要改 `train.py` 核心**,與「不改 trainer」規則衝突,所以必須由研究負責人批准程式變更,並放進 `train10.py` 的 wrapper(以 monkeypatch)或獨立分支;審查項目要求單元測試(W1 對 batch 目標無偏、配置只用歷史 epoch 的 reward 以避免 pilot 偏誤)。
- 設定:LOO 型 estimator + 歷史式 Neyman 配置 vs 固定 G = 4、同 N_tot、W1 權重、2 個種子。
- 預先登記:配置規則的更新時機、權重、N_tot、端點(開發面板 M3 增益與梯度範數 SNR)、停止規則。
- 注意:現行標準化 estimator 下固定 G 已最佳(理論),所以 4-b 的臂必須是 LOO 型,而不是現行 estimator;比較要同時含「LOO 固定 G」對照,以分離 estimator 與配置的效果。
- 硬體:RTX 5070 Ti,每次約 20–25 分鐘(160 updates;待實測)。**DDPO 只在 NFT 有效果後再做。**

---

## Study 5:Reward uncertainty

**已完成。**群組標準化下不確定性只透過組內變異起作用;統一降權被 Adam 抵消;LCB 偏誤 −kσ 與 winner's curse(最佳 k 隨 n 增加,ranking-matched k 約為 bias-matched k 的 2 倍);合成情境 S5-A/B/C;舊 RM 的 MC-dropout(BatchNorm 凍結)σ̂ 在題內幾乎常數,不改變 best-of-16 選擇(k ≤ 5)[NEGATIVE];跨評估器分歧作懲罰會降低 PQ / CE [NEGATIVE]。程式在 `research_ext/study5_reward_uncertainty/scripts/`。

**未完成。**M3 的 σ̂ 建構與 Stage 0 量測;Stage 1 真實訓練;梯度庫(Failed)。

### 5-a. Stage 0(無訓練;CPU 或 < 1 GPU 小時)
- 做法:以 M3 為 RM 對 A0 的 10 秒池評分;建最便宜的 σ̂(M3 架構允許的話用 head ensemble on cached features,否則 TTA;**M3 的模型結構與可用性依 `../M3_INTEGRATION.md`,待確認**)。量測:(i) 題內 SD(σ̂)/ 題內 SD(r̂);(ii) 給定 r̂ 後 σ̂ 與 |誤差| 的偏 Spearman(對 Audiobox PQ / CE);(iii) 離線 best-of-n 用 r̂ − kσ̂ 與校準收縮。
- **閘門 G5-0(預先登記,已在研究文件中寫定):**(i) ≥ 0.05 且 (ii) 偏 ρ ≥ 0.1 且 permutation p < 0.05 才往下;否則記錄 null 並停止。
- 預先登記要補:M3 σ̂ 的具體方法、k 與 τ² 的校準規則(不得自由調 k)。
- 硬體:筆電 RTX 4050 或單張 RTX 5070 Ti;MC-dropout / TTA 的 T 與 n 先固定。

### 5-b. Stage 1 真實訓練(只有 G5-0 通過才做)
**NFT(A3)**
- 改什麼:reward adapter 層,而不是 trainer。`rm/` 的 adapter(`train10.py` 以 `reward_adapter` 接入)回傳 r̂ − 校準後 σ̂ 項;新增一個 adapter 子類別並把 sha256 寫進 resolved config(`train10.py` 已把 adapter sha256 納入 `cfg["wrapper"]`)。`rm/` 與 `train/` 為另一位維護者的資料夾,因此**由專人實作並審查**,本文件不指定行號。
- 設定:A3,640 updates,2 個種子,配對;標量 reward vs 校準收縮 reward。端點:held-out(Audiobox PQ / CE、CLAP、盲聽)與 proxy-minus-evaluator gap 隨訓練的軌跡。
- 成功條件:gap 縮小且 held-out 不劣;CI 觸及 0 則 INCONCLUSIVE。
- 硬體:RTX 5070 Ti,640 updates 約 1.5 小時/次(NFT_MONITOR_V2_DESIGN 對 NFT u640 的估計),4 次約 6 小時。

**DDPO(A1)**
- 只有 NFT 顯示效果才做;同 adapter,學習率用 DDPO 自己的值,1–2 個種子。

---

## Study 6:Adaptive reference constraint(只做全域)

**已完成。**線性化分析:積分律在 log c 上對此迴路不穩(一次更新延遲);v2 / v3 在靜態無延遲 plant 收斂,有延遲、落後或雜訊時振盪;合成 PID / log-PI 的 log-deviation SD 低於 v3(A6-like 0.24–0.32 vs 0.47;A3-like 0.12–0.16 vs 0.41;DDPO-like 0.21–0.26 vs 0.27);30 秒舊 log 重放(PD3A6 活動期 c 範圍 0.067–4.53,M23A6 0.112–3.79);閉環 log 無法辨識 plant 增益 [NEGATIVE]。程式在 `research_ext/study6_adaptive_reference_constraint/scripts/`。

**未完成。**10 秒 M3 plant 的量測;Stage 1 / 2 真實訓練。

### 6-a. Stage 0(量測,無需新控制器)
- 做法:用 10 秒 A3 的 u640 資料(同種子)量 NFT 的 deviation floor,設 ε,檢查 ε ≥ 3 × floor(D7)。**現在沒有 u640 的 NFT 資料(NFT 在 u160 停止)**,所以先決條件是探索性的 `x22_nft_cont_u640` 或 `x22_nft_lr4e5_u640`(`NFT_MONITOR_V2_DESIGN.md` §4;需研究負責人批准);否則 Stage 0 只能用 u160 的 floor,並標明限制。
- 硬體:CPU 分析;訓練資料來自 RTX 5070 Ti,u640 約 1.3–1.5 小時。

### 6-b. Stage 1 NFT(640 updates,2 個種子,配對)
- 臂:(a) v3 原樣;(b) log-PI 搭 v3 的啟動規則(k_p 0.5、k_i 0.05、c_s 3、W = 10);(c) 去耦合 v3 anchor(在 AdamW 之外對參數做收縮;trainer 若不能不改核心就捨棄)。
- 改什麼:控制器在 trainer 內(`dual_reference` 相關,見 Track B 的 `dm_pd_lane1_s46`,PDA6 的 controller 為 `dual_reference_v2`;**檔案位置在 TemporalDiffusionNFT,不在本 repo,待確認**)。新律以同樣掛法加入,並用 Study 6 的 `scripts/s6_lib.py` 的離散更新式為參考實作與單元測試對照(`tests/test_s6.py`)。
- 預先登記:ε、window、增益、啟動規則、主要指標(啟動後 +50 更新起的 log-deviation SD、band exits、overshoot、AdamW step RMS 相對 free run);**配對用「活動期」平均偏移,不用 final-20 快照(F6)**;次要:held-out M3、Audiobox 在 matched mean deviation 時。
- 成功條件:log-deviation SD 低於 v3,且 band exits 與 overshoot 降低;reward 不劣。
- 硬體:RTX 5070 Ti,640 updates,4 次 × 約 1.5 小時。

### 6-c. Stage 2 DDPO
- 只有 DDPO 有 deviation / KL proxy 時才做(`train10.py` 已有 `ddpo_kl_as_reference_deviation` 把 KL 當 reference deviation 記錄);v3 vs log-PI 各 1 個種子,**用自己的單位,不與 NFT 比絕對值**(DDPO 梯度只約 20 ε 每座標,Adam ε 約 5% 阻尼)。

---

## Study 7:Prompt sampling

**已完成。**IW 無偏性條件、AdamW 下 IW 的速度損失、hard-first / easy-first 的 IW 價格(T = 0.5 時 ESS 約 5%)、easy-first 與 easy→hard 的崩潰風險(MC-2:−1.91 真增益、96.7% 更新落在可被利用的群集)、合成 sampler 比較(stratified / variance / LP 與 uniform 差 ±0.03)、舊 RM 的 ICC −0.024 與 split-half 可靠度 0 [NEGATIVE]、PQ / CE / CLAP 可靠度 0.38–0.66、分層 k = 8 的 KL(p‖q) = 0.064。splits v2 對照未重跑。

**未完成。**splits v2 的離線重跑;Stage 0 M3 可靠度;Stage 1 真實訓練。

### 7-a. splits v2 離線重跑(CPU)
- 做法:`research_ext/study7_prompt_sampling/scripts/s7_prompt_data.py` 對 `study10s_instrumental_splits_v2`(1314 / 78 / 20)重算分類與群集統計;`s7_sim.py` 的 MC 參數若依賴 split 規模則重跑(是否依賴待確認)。輸出只放彙總與匿名序號。硬體 CPU,< 1 小時。

### 7-b. Stage 0:M3 可靠度閘門
- 做法:用 M3 對 A0 池評分,算 ICC 與一組 G = 4 的 OFF-1 split-half 可靠度。**閘門 G7-0:可靠度 < 0.3 → 捨棄 difficulty / variance / learning-progress sampler,只訓練 uniform vs stratified。**
- 預先登記:閘門數值已定(0.3);補:ICC 的估計式與群集數 k = 8 的 CLAP-text 群集版本(`s7_prompt_data.py`)。
- 硬體:CPU 或單卡,< 1 小時。

### 7-c. Stage 1 真實訓練
**NFT(A3)**
- 改什麼:prompt 取樣在 trainer 的 dataloader / sampler;`train10.py` 的 `ensure_train_instr_pool` 建 1314 題池。要加的是「按群集分層、不加權」的 sampler:在 wrapper 以 monkeypatch 取代 prompt 取樣函式(trainer 取樣函式名稱**待確認**),群集標籤檔(k = 8,匿名序號,私有檔)由 controller 項目攜帶。**hard-first 臂只在 G7-0 通過時做,且有 30% uniform floor、不加權。**
- 設定:A3,640 updates,配對種子,每格 3 個種子;臂:uniform、stratified、(hard-first)。
- 端點:開發面板 M3 與獨立指標(Audiobox PQ / CE、CLAP)的平均與最差 k = 8 群集;崩潰監測:有效群集數、最多群集占比、proxy-minus-Audiobox gap。
- 成功條件:stratified 的最差群集不劣於 uniform 且平均增益差在 ±0.03 內(依合成預測;**這是預測,不是門檻,門檻需預先登記**)。
- 硬體:RTX 5070 Ti,3 種子 × 2–3 臂 × 約 1.5 小時 = 9–13 小時。

**DDPO(A1)**
- 只做 uniform vs stratified,預算許可時;同 sampler 掛法,1–2 個種子。

---

## Combined(多方法合併)

**狀態:Blocked。**矩陣規定要先有個別方法的實證才能合併,目前沒有任何個別方法的真實訓練資料(Study 1–7 都是離線 / 合成)。

**前置條件。**
1. 至少兩項方法在 NFT 或 DDPO 上有配對的真實訓練結果,且各自方向為正或無傷;
2. NFT 監測 v2(`NFT_MONITOR_V2_DESIGN.md`)被批准,否則 NFT 的 Combined 無法通過原始 N2 停止規則;
3. 研究負責人決定要合併哪些方法。理論上相容的組合:Study 2(EB 估計器)+ Study 6(log-PI 全域約束)+ Study 7(stratified sampler);已知互相干擾的:Study 4(variable G)與標準化 estimator(固定 G 最佳)、Study 5 的 LCB 與 Study 2 的縮放(都改變 advantage 的組內變異)。

**做法(通過前置後)。**
- 因子設計用最小的 2×2 或加法式:只在要合併的方法間做配對種子比較;每個「合併」臂必須有「各單獨」臂作對照,才能分離交互作用。
- 預先登記要凍結:合併方法清單、各自的設定(沿用個別研究已預先登記的版本,不得重調)、matched-strength 規則、檢定族。
- NFT 與 DDPO 分開做、分開報告;預算以 RTX 5070 Ti 為單位;估計(每臂 u160 約 19 分鐘,u640 約 1.5 小時)× 臂數 × 種子數。
- 成功條件:合併臂在開發面板 M3 與獨立指標上優於 baseline 且不劣於最好的單獨臂,頻譜監測 v2 無 reward-hacking suspect。

---

## 附:資源與優先順序(依矩陣與預算,不新增數字)

| 優先 | 項目 | 硬體 | 備註 |
|---|---|---|---|
| 1 | Study 3 離線分析(等 phase22d) | CPU | 已有預先登記 |
| 2 | 各研究 M3 離線重跑(Study 1、2、4、5 Stage 0、7 Stage 0 / 7-a) | CPU / 單卡 | 不用訓練;決定哪些研究值得往下做 |
| 3 | 梯度庫(路 A 或路 B) | RTX 5070 Ti(約 150 GPU-min 以上,見 `RESOURCE_BUDGET.md`) | Phase 21 Failed;先檢查資料再決定 |
| 4 | NFT 監測 v2 與探索性 NFT | RTX 5070 Ti,u640 約 1.3–1.5 小時 | 需研究負責人批准 |
| 5 | 各研究真實訓練(依各閘門) | RTX 5070 Ti ×2 lane | 每項要預先登記、審查、controller 項目 |
| 6 | Combined | 同上 | 最後 |

**不確定之處(已標「待確認」者)**:`score_dir.py`、`paired.py`、各離線腳本的命令列參數;trainer 內的 prompt 取樣與 `dual_reference` 控制器的確切檔案與函式(在 TemporalDiffusionNFT,不在本 repo);M3 的 σ̂ 可行方法(見 `../M3_INTEGRATION.md`);耗時只引用已有文件的估計,凡未見於文件者以「待實測」標示。
