# Temporal DiffusionNFT 研究時間線(2026-12-10 至 2026-12-15)

> 範圍:ACE-Step 1.5 SFT + LoRA、AIME/MERT 1 Hz 逐秒 reward model(RM)、MusicCaps prompt 上的 Temporal DiffusionNFT 研究,從主線改成 Temporal DiffusionNFT 的 12/10 到今天 12/15(週二)14:00(台灣時間)。
>
> 寫法規則:
> - 只寫有文件或 commit 可查的事。查不到的標「無法查證」,彙整在第 8 節;結果還沒出來的標「待完成」。
> - 時間預設為台灣時間;標 UTC 的照原文。
> - 數字一律是絕對值,能附 95% 信賴區間(CI)的都附上。
> - 「來源」的寫法:
>   - 公開 repo 寫 commit hash + repo 內相對路徑;
>   - 研究分支 `claude/local-research-20261213`(draft PR #2)上的檔案標「研究分支」;
>   - 其餘寫「私有 repo commit <hash>」或「私有文件(未公開):<簡稱>」。
> - 執行者只用「使用者」「組員」「Codex」「Claude」四個稱呼。
> - 最終確認集一律稱 `frozen_candidate_list`。到今天為止它仍然凍結,沒有被任何評估使用。

## 0. 總覽表

| 日期 | 當時的主要假說 | 實際跑的實驗(GPU / CPU) | 關鍵結果(絕對數字) | 被否證或撤回 | 方向為什麼改變 | 主要執行者 |
|---|---|---|---|---|---|---|
| 12/10(四) | 逐秒 RM 的 temporal credit 能讓 DiffusionNFT 學得比整段 advantage 好;A7(clip-centred + 全域保留投影)是主方法 | sanity job 1310–1330;40 次更新 pilot;消融 38 run(job 1331–1333);8 方法 × 3 seed × 640 首正式比較(job 1334–1350);RM 定位 job 1351–1353;晚上修復評估鏈(job 1364–1387) | pilot ΔRM:Standard −0.00210、global-preserving −0.00526、direct additive −0.00347(都沒有增益);解析 toy 的 target error:Standard 0.046–0.080、正確 temporal 0.0055–0.0084、時間打亂 0.47–0.62 | 舊 `direct` 與雙重置中只差 1.2e-7,不能算獨立證據;stock guidance 7 的 pilot 不能當正式基線 | 40 次更新還在「起飛」之前,看不出差異;DDPO parity 檢查失敗,必須先修評估鏈;資料顯示 A7 的局部項有 78% 是組內共同的時間輪廓 | Codex(白天實作與排程);Claude(晚上修復與 credit 理論) |
| 12/11(五) | 雙重置中(A6)才是正確的 credit;clip-centred 的家族(A4/A5/A7)會在長訓練時不穩定(命題 9) | held-out 3 seed × 640 首;週末 2560 首長訓練(validation 24 prompt);13 seed fill;Audiobox CPU 重跑(job 1396–1400) | A6 − A0 = +0.0387 [+0.011, +0.067](3/3 seed);A6 − A5 = +0.0313 [+0.019, +0.044];2560 首:A3 +0.260、**A7 −1.070(崩潰)**、B1 +0.182 | 「A7 是主方法」被否證(長訓練崩潰);A1/A2 ≈ A0 只代表 DDPO 學習率太小,是 bug B5,不是方法結論 | 主方法改成 A6;決定停掉 fill、hold blitz v2、改跑 Phase A/B(A3 / A6 / A6_perm,2560 首,≥ 7 seed) | Claude(主執行);組員(程式碼稽核 B1–B10 與實驗優先順序) |
| 12/12(六) | A6 在 2560 首時贏過 A3;時間對齊是必要條件 | Phase A/B(job 1401–1403、1424、1429);Rubric R2 強基線;matched gradient pilot;A8 pilot;Audiobox / CLAP / 音訊重生 | 7 seed A6 − A3 = +0.0363 [−0.0073, +0.0798],p = 0.078;前 24 秒 −0.166(0/7);最後 6 秒 +0.845(7/7);A6 − A6_perm = +0.129(4/4);Audiobox PQ A6 − A3 −0.42 / −0.38(2 seed) | 「A6 優於 A3」不能再當方法主張:增益全部在結尾,而且 A6 學會「不收尾」;「A6 的尾段改善就是音樂品質改善」不被支持 | 改用主體 RM、Audiobox、盲聽作為主指標;提出 λ 退火 / 早停的假說;22:45 交接給 Codex | Claude(到 22:45);Codex(稽核,22:45 起接手) |
| 12/13(日) | λ 排程(切換 / 退火)可以保住尾段增益、同時不傷主體;尾段 RM 有偏差 | s50 在 640 首切換、評到 1280(job 1448);低 LR R2;matched six(job 1440/1445);Phase B 繼續收 seed;Claude 只在筆電做本機研究(overnight、Phase II、Phase III) | 12 seed A6 − A3 = +0.0312 [+0.0042, +0.0582],Holm 0.0254;A6 − perm(9 seed)+0.114,Holm 0.0078;switch − fixed A6:尾段 RM −0.543、前 24 秒 PQ −0.125 [−0.286, +0.015];本機:對噪音,尾段 RM 反而加分 +0.66 至 +1.25 | s50 switch 沒有帶來品質改善,不延長;Phase II 的「λ ≈ 0.5 最好」撤回;「Adam 放大局部偏差」被否證 | 問題重心從「credit 能不能讓 RM 上升」轉向「RM 尾段偏差 + A6 的更新幅度」 | Codex(正式執行者);Claude(本機,唯讀交付) |
| 12/14(一) | A6 的品質下降來自:(H1)尾段 reward 被利用;(H2)更新幅度大約 10 倍;(H-loc)局部梯度衝突 | 修好 after10 controller(phase 1–13);標準評估(job 1461/1462/1467);D1 / D1-ext / D1b 真實梯度;s46 因子實驗(R0-body);T3 drift matching(DMA6 / PDA6);量測 job 1486;長訓練配對 s43 / s44 | Phase B 20 seed A6 − A3 = +0.0261 [+0.0030, +0.0491],Holm 0.029;更新幅度 A6/A3 = 10.8× [8.9, 12.9];固定狀態 9.72× [8.70, 10.89],其中 78% 在最後 5 秒;s46 R0A6 − A6 的 PQ +0.56 | D1(n = 6)的尾段抵消與 SNR 主張被 D1-ext 撤回;「A6 是 control variate」被否證(局部項期望不為 0);H-loc 沒有得到支持(D1b) | 主線改成 M2 時間信任域;使用者 23:10 加 600 GPU 分鐘並授權 | Claude(controller、分析、審查流程);Codex(標準評估、A1 接續);使用者(預算與授權) |
| 12/15(二) | 時間信任域(只約束尾段偏離)可以保住 A6 的時間 credit,又不傷品質 | TTR 配對 PD3A6 / M23A6(job 1493 / 1494,執行中);DDPO s46(phase 15);4 seed 統合;學校 CPU 叢集離線研究 S1–S3;實驗室 CPU CLAP 2×2 | 4 seed 統合 A6 − A3 PQ −0.27 [−0.43, −0.10],τ = 0.11;s46 因子交互作用 I_PQ = +0.523 [+0.301, +0.751];DMA6 − A3 PQ −0.081 [−0.126, −0.036],回收 83%;DDPO lr 3e-4 − A0 PQ +0.18 [+0.04, +0.32](Holm 後不顯著) | M2 v1 被審查拒絕;位置基準 credit(S2-H)不被支持;Adam 恢復步數由 739 更正為約 1010 | 禮讓規則造成 GPU 閒置約 10 小時,使用者改成「先搶先贏」(phase 14);TTR 結果待完成 | Claude;使用者(資源決策) |

### 0.1 跨日主數字演進(Phase B,2560 首,300 個開發評估 prompt,以訓練 seed 為單位)

| 時間點 | 比較 | n(seed) | 平均差 | 95% CI | 檢定 | 來源 |
|---|---|---|---|---|---|---|
| 12/12 21:30 | A6 − A3 全曲 RM | 7 | +0.0363 | [−0.0073, +0.0798] | 精確 p = 0.078,Holm 0.156 | 公開 a46d1f0 `notes/temporal_nft_report_2026-12-12.md` §2.2 |
| 12/12 14:32 | A6 − A3 | 6 | +0.03625 | [−0.01788, +0.09039] | — | 私有文件(未公開):Codex 獨立稽核 |
| 12/12 晚(Claude 代 Codex 執行) | A6 − A3 | 9 | +0.028 | — | Holm 0.109 | 私有文件(未公開):研究狀態日誌 |
| 12/13 | A6 − A3 | 10 / 11 / 12 | +0.0276 / +0.0275 / +0.0312 | 12 seed:[+0.0042, +0.0582] | Holm 0.0762 / 0.0508 / 0.0254 | 私有文件(未公開):研究狀態日誌(Codex 條目) |
| 12/14 09:00 | A6 − A3 | 20 | +0.0261 | [+0.0030, +0.0491] | Holm 0.02913 | 私有文件(未公開):12/14 Codex 教授會議報告 |
| 12/12 21:30 | A6 − A6_perm | 4 | +0.1288 | [+0.0688, +0.1889] | 精確 p = 0.125 | 公開 a46d1f0 同上 |
| 12/13 | A6 − perm | 9 | +0.114 | — | Holm 0.0078 | 私有文件(未公開):研究狀態日誌 |
| 12/14 09:00 | A6 − perm | 17 | +0.1040 | [+0.0828, +0.1252] | Holm 0.00003 | 私有文件(未公開):12/14 Codex 教授會議報告 |
| 12/14 09:00 | A6 − A3 分段 | 20 | 前 24 秒 −0.1703;尾 6 秒 +0.8115;中央 10 秒 CLAP −0.0165 | — | 補充分析 | 同上 |

說明:全曲 RM 上的 A6 − A3 到 12 seed 才通過 Holm 校正,但這個差異是「尾段大增、主體下降」相減的結果(恆等式 ΔR = 0.8·ΔR(0–23 秒) + 0.2·ΔR(24–29 秒),逐 seed 精確成立)。所以從 12/12 起,這一行不再被當成方法優勢的證據。

---

## 1. 12/10(四):主線改成 Temporal DiffusionNFT

### 1.1 當時的假說
- 每首歌的 30 個逐秒 RM 分數裡有可用的時間 credit 資訊。把它加進 DiffusionNFT 的逐 frame 權重 w_f,應該比整段 advantage(A3)學得更好。
- 當時的主方法是 **A7**:clip-centred 局部項,再加上保留全域平均的投影。對照組是 **B1**(A7 的時間打亂)。來源:公開 30a556f `notes/temporal_nft.md` 的方法表。

### 1.2 設計的方法
- 方法矩陣 A0–A7 + B1:
  - A0 = base,不訓練;
  - A1 = DDPO(整段);
  - A2 = Temporal DDPO;
  - A3 = 標準 DiffusionNFT;
  - A4 = 未置中的 direct additive;
  - A5 = clip-centred;
  - A6 = 雙重置中;
  - A7 = clip-centred + 全域保留投影。
- 標準 NFT 改成 CFG-free(guidance = 1)。stock guidance 7 那一版的訓練速度不符合 matched sampling policy,只能當工程診斷。
- 晚上(Claude)寫了 credit 理論,並提出 **TH**:雙重置中 + 對 RM 5 秒視窗做 adjoint 5 點平滑 + 投影。
- 晚上也寫了統一 credit 推導。兩個重點:共用 σ 的逐秒 GRPO 等價於 C2(λ = 1);convex mixing 與 additive λ 是同一族。

### 1.3 真正跑的實驗
- **Sanity jobs 1310–1330**:
  - 30 秒 latent 為 [1, 750, 64];
  - 固定 seed 重複取樣,最大差為 0;
  - scalar NFT 與時間常數權重版本的 loss / 梯度 / AdamW 更新一致。
  - 1313–1315 在第一次 backward 失敗:activation checkpointing 重算時保存的 tensor 數不符(101 vs 90)。移除 checkpointing 後重跑(1319–1324)。這次失敗不是有效的訓練負結果。
- **CFG-free synthetic(4 個開發 validation prompt,單 seed)**。reward 是負 RMS target error,正值代表誤差變小:
  - standard +0.005519;
  - clip-centred +0.006591;
  - projected +0.001663;
  - permuted −0.001410。
  - 前兩者在 RTX 5090 節點、後兩者在 RTX 5070 Ti 節點跑,不跨硬體比較方法優劣。
- **40 次更新的 AIME pilot(10 個 caption)**,ΔRM:
  - Standard −0.00210;
  - global-preserving −0.00526;
  - direct additive −0.00347。
- **消融與正式比較**:
  - 消融 38 run(job 1331–1333);
  - 正式比較 8 方法 × 3 seed × 640 首(job 1334–1350)。結果在 12/11 揭曉。
- **RM 定位(job 1351–1353)**:648 個擾動,對比 0.20,hit@3 增益 0.36,通過 gate。
  - 加噪音反而會**提高**分數(AUROC 0.37),這是 RM 偏差的第一個訊號。
- **週末排程 job 1354–1363**:已登錄在叢集。最終處置見第 8 節(無法查證)。
- **晚上修復評估鏈(Claude)**:
  - DDPO parity 檢查停在 −9.95e-5,超過門檻 5e-5。
  - 修法:在訓練 layout 下重算 old log-prob,Holm 家族固定為 12 個比較,重建正式評估鏈(job 1364–1383)。
  - DDPO 記憶體修正(38b0e22):job 1364/1365/1368/1371 換成 1384–1387。
  - 用剩下的週末 GPU 時間加跑配對的 A3 / A7 / B1 fill seed,所有 seed 都要報告(私有 repo commit 7374a31)。
  - blitz v1 → v2:v2 加入 TH,分支 gate 是 A3 − A0 ≥ 0.02(job 1392–1395)。

### 1.4 結果
- **Credit 理論的資料檢查**:
  - 逐秒偏差的自相關 0.87 / 0.67 / 0.45 / 0.21 / 0(lag 1–5 秒),與 RM 的 5 秒視窗一致;
  - 組內變異的 78% 是同一 prompt 4 個樣本共同的時間輪廓,主要是「最後 6 秒大跌」;
  - 這部分的幅度是整段 advantage 的 2.7 倍。
- **解析 Gaussian-flow toy(400 次更新,3 seed)**,target error:
  - Standard 0.0461–0.0798;
  - 正確 temporal 0.0055–0.0084;
  - projected 0.0046–0.0085;
  - 時間打亂 0.4677–0.6223。
  - 這是 toy 結果,不能推論到 ACE-Step 的音質。
- 命題 1–7(toy model)。

### 1.5 被否證或撤回
- 舊 `direct` 在等長、全有效、共同 denominator 時,與雙重置中混合後代數等價,實測權重差只有 1.2e-7。所以另外新增未置中的 `direct_additive`(A4)。
- 以 stock guidance 7 跑的 job 1316–1318 與 r2 結果只是工程診斷,不是正式 Standard NFT 基線。

### 1.6 方向為什麼改變
- 40 次更新還在起飛之前,看不出方法差異,所以需要正式的 640 首比較與更長的訓練。
- DDPO parity 失敗,必須先修好評估鏈才能相信任何比較。
- 資料顯示 A7 的局部項大多是共同的結尾輪廓,而不是逐樣本的時間 credit。於是提出 TH 與 TH_perm 作為較乾淨的檢驗(後來沒有上 GPU,見 12/12)。

### 1.7 執行者
- Codex:白天的實作、sanity、pilot、正式比較與週末排程。依據是私有 repo commit 8468c38(11:45)到 85fe719(13:22),以及 Codex 撰寫的教授更新、實驗登錄與週末計畫文件。這些 commit 沒有 agent trailer,歸屬是推定,見第 8 節。
- Claude:晚上的修復與理論。私有 repo commit ffa2e30、7374a31、2a03851、38b0e22、13d2693、2e7c851、543a3af 都帶 Claude co-author trailer。
- 使用者:要求整理並公開。

### 1.8 來源
- 公開 30a556f `notes/temporal_nft.md`;公開 ac35aad `temporal_nft/`。
- 私有 repo commit 8468c38 … 85fe719、ffa2e30 … 543a3af。
- 私有文件(未公開):12/10 教授更新(Codex)、實驗登錄(Codex)、週末計畫(Codex)、評估鏈修復紀錄、credit 理論推導、統一 credit 推導、已驗證結果與失敗紀錄。

---

## 2. 12/11(五):A6 勝出、A7 長訓練崩潰

### 2.1 當時的假說
- 正確的 credit 應該是雙重置中(A6):每秒的組內總和為 0,每首的平均等於整段 advantage。
- clip-centred 家族的局部項期望不為 0(c̄ < 0),長訓練會不穩定。這是命題 9。

### 2.2 設計的方法
- **命題 8**:固定 λ 有偏,應該把 λ 退火。toy 結果(640 次更新):C0 0.91、固定 λ 0.83、退火 0.93。
- **命題 9**:c̄ < 0 時 NFT 逐秒不穩定(線性化論證)。12/12 修正為 9′,見下一天。
- **命題 10**:AdamW 下沒有步長混淆。
- **觀察 11**:起飛時間與 old-policy 衰減的時間重合。
- **PLAN_TO_MONDAY**:停掉 fill 1380–1382,hold blitz v2(1392–1395),改跑 Phase A/B。Phase A/B 是 A3 / A6 / A6_perm,2560 首,≥ 7 seed。
  - A6_perm 是新加的對照:A6 局部項的時間置換,每秒組內總和仍為 0。

### 2.3 真正跑的實驗
- **Held-out 正式比較**(3 seed × 640 首,8 方法)。
- **週末長訓練**:2560 首,validation 24 prompt;seed 42–44 的 A3 / A7 / B1。
- **Fill**:13 個 seed(範圍 45–62)× 640 首,A3 / A7 / B1。
- **梯度診斷**:局部項讓梯度變成約 2.2 倍。
- **Audiobox**:先在離線環境失敗(私有 repo commit eca6294),改在 CPU 重跑(job 1396–1398),報告 job 1399 / 1400。

### 2.4 結果
- **Held-out(640 首,3 seed)**:
  - A6 − A0 = +0.0387 [+0.011, +0.067],3/3 seed;bottom 10% +0.123;勝率 0.75。
  - A6 − A5 = +0.0313 [+0.019, +0.044]。
  - A7 − A0 +0.0103;A4 +0.0093;A7 − B1 +0.0077;A5 +0.0073;A3 − A0 +0.0048;A1 / A2 ≈ +0.0001。
  - Audiobox:
    - A6 − A0:PQ −0.002、PC +0.049、CE +0.025、CU +0.014;
    - A7 PQ −0.006(3/3 seed 為負)。
- **2560 首(validation)**:
  - A3 +0.260;
  - **A7 −1.070**,崩潰,CLAP −0.125;
  - B1 +0.182。
  - A7 的參考偏差在第 240–400 次更新間,每 80 次更新成長 17–19 倍。
- **Fill(13 seed,640 首)**:A7 +0.0103 > A3 +0.0045 > B1 +0.0020,13/13 seed 方向一致。
- **c̄(局部項平均)**:A4 / A5 尾段 −4.2 / −4.3;A6 ≈ 0。
- **成本**:160 次更新在 RTX 5090 節點 27–28 分鐘,在 RTX 5070 Ti 節點 43–44 分鐘。

### 2.5 被否證或撤回
- **「A7 是主方法」被否證**:640 首時略優,2560 首時崩潰。
- **A1 / A2 ≈ A0 不能當 Flow-GRPO 的結論**:組員的稽核 B5 指出 DDPO 學習率 1e-5 只有官方 3e-4 的 1/30。實測 KL ≤ 1.7e-4、clip 比例 0,模型根本沒在動。
- 組員稽核的 B1–B10 都經 Claude 逐項對照程式,判定屬實。對 A6 / A3 主比較沒有影響。

### 2.6 方向為什麼改變
- A6 是 held-out 上唯一明顯勝出的方法,而且 c̄ ≈ 0,命題 9 預測它長訓練會穩定。
- A7 崩潰說明 640 首還在起飛之前,所以主比較改成 2560 首、≥ 7 seed。
- 640 首時 A6 − A5 = +0.0313,但 A3 − A0 只有 +0.0048,所以需要長訓練才能分辨真正的強基線。
- 採納組員的優先順序建議:
  - 停 fill;
  - 砍掉重複組別;
  - 對照只留時間置換;
  - AWM 降為選配。
- 不採納「主表 640 首 × 3 seed」:640 首在起飛前,3 seed 檢定力不夠。

### 2.7 執行者
- Claude:held-out 分析、命題 8–10、計畫、公開報告。
- 組員:程式碼稽核 B1–B10 與實驗優先順序(兩份文件)。
- 使用者:同意改跑 Phase A/B。

### 2.8 來源
- 公開 5fbb48d `notes/temporal_nft_report_2026-12-11.md`(§0、§1、§6、§7、§8、§9)。
- 私有 repo commit eca6294、89da052(12/11 23:57,帶 Claude trailer)。
- 私有文件(未公開):到週一計畫、12/11 進度報告。

---

## 3. 12/12(六):A6 的增益全在結尾

### 3.1 當時的假說
- A6 在 2560 首時贏過 A3。
- 時間對齊是必要條件(相對 A6_perm)。
- Rubric 論文的設定(R2)是更強的基線。

### 3.2 設計的方法
- **Phase A/B worker**(私有 repo commit 89da052;job 1401–1403)。
  - Phase A 的決策 gate 是 G1–G5;
  - 另外加跑 old-policy 衰減 type-2 消融(G4)。
- **外部程式碼審查**(以公開 5fbb48d 為基準,共 8 點)的逐點回應,寫成 PLAN_V2:
  - **命題 9′**:NFT 逐元素梯度 = 拉回 old policy 的近端項 + credit × old policy 誤差。使用者發現原式的分母有誤,修正後用 sympy 驗證。
  - **命題 12**:A6(clip 前)正好是 A5 在「每首平均 = 整段 advantage、每秒組內和 = 0」這個仿射集合上的歐氏投影。
  - **A8** = 再加上 ±5 盒子限制的聯合投影,從 A5 或 A6 出發結果相同(差 5e-11)。
  - **凍結規則**:最終確認集 `frozen_candidate_list` 從未使用,維持凍結。
- **Rubric R0 / R1 / R2**(R2 對齊論文附錄):

  | 設定 | LR | LoRA | 參考項 | 每次更新的 prompt 數 | 每樣本 timestep | 正規化 |
  |---|---|---|---|---|---|---|
  | R0(現行) | 1e-5 | r8/α8 | 1e-4 | 1 | 4 | 組內 std |
  | R1(平衡) | 1e-4 | r16/α32 | 1e-4 | 1 | 8 | 組內 std |
  | R2(對齊論文) | 3e-4 | r32/α64 | 1e-3 | 8 | 39 | 組內置中、除以 batch 原始 std |

  R0 / R1 取樣 50 / 40 步,R2 取樣 40 步。R2 每次更新的 NFE 約是 R0 的 20 倍(1,280 + 3,744 vs 200 + 48)。這不是嚴格重現。
- **Codex 的進階數學**:
  - Adaptive λ:需要獨立的代理方向,否則在沒有訊號的情境也會出現假增益;
  - Body-preserving 條件:bᵀPt < 0;
  - Reliability:換 offset 重算後,約 50% / 37% 的差值變異仍保留;
  - Advantage clipping 飽和比例:A = 2 / 3 / 5 時為 12.05% / 2.91% / 0.43%。

### 3.3 真正跑的實驗
- Phase A:A6 / A5 延長到 2560 首、DDPO lr 1e-4 / 3e-4 篩選(lane 0 與 1/2)。
- Phase B:每個 seed 跑 A3 / A6 / A6_perm,2560 首,300 個開發評估 prompt。
- Lane 0 在安全邊界暫停(job 1424),重生 320 首 2560 首音訊,重新部署為 job 1429。
- R2-A3 / R2-A6 640。
- Matched gradient pilot。
- A8 pilot 640(單 seed)。
- 叢集 CPU 跑 Audiobox(全曲與分段)與 CLAP。
- 筆電 RTX 4050 跑 RM 邊界探針。

### 3.4 結果
- **Phase A(validation)**:
  - A6 − A3:1280 首 +0.097 / +0.162 / +0.174;2560 首 +0.061 / +0.063 / +0.045(三個 seed)。
  - 開發評估 2560 首平均 +0.042(p = 0.5)。
  - 尾段 24–29 秒:base −1.59、A3 −1.03、A6 +0.03。
  - **A5 在 2560 首崩潰**:參考偏差 2.25,validation −0.98,test −1.03。
  - DDPO lr 3e-4:validation +0.031、KL 7.1e-4,部分通過(G3)。
  - type-2 衰減被拒(G4)。
  - A6 的參考偏差在 2560 首時約是 A3 的 10 倍。
- **Phase B(7 seed,21:30 凍結)**:
  - A6 − A3 全曲 +0.0363 [−0.0073, +0.0798],p = 0.078;
  - 前 24 秒 −0.1658 [−0.1959, −0.1358](0/7);
  - 最後 6 秒 +0.8447 [+0.7357, +0.9536](7/7);
  - A6 − A6_perm +0.1288 [+0.0688, +0.1889](4/4);
  - A3 − base +0.2464 [+0.2101, +0.2826]。
  - 主體落後在 1280 → 2560 首之間才出現。640 首(4 seed)時前 24 秒 +0.018 [+0.004, +0.031]。
- **音訊重生**:A6 2560 首**完全不收尾**,其他模型約在 26.5–28 秒淡出。
- **Audiobox**:
  - A6 − A3 PQ −0.42 / −0.38(2 seed);A6 − base −0.25;
  - 只評前 24 秒時,PQ −0.30、CE 約 −0.58。
- **R2**:
  - R2-A3 在 224 首時訓練 reward +0.56,第 12 輪被參考偏差保護中止(0.0553);
  - R2-A6 第 10 輪中止(最近 5 輪參考偏差平均 0.139),訓練 reward 從 +0.40 掉到 −1.17;
  - Rubric 1280 沒有跑。
- **Matched gradient pilot 失敗**:CPU 上的梯度被指定給 CUDA 參數,第一次更新就出錯,沒有任何梯度數據。
- **A8 pilot(s42,validation 24 首,單 seed,沒有 CI)**:
  - R − base +0.058;同預算 A3 +0.008、A7 +0.009、B1 +0.006。
- **RM 邊界探針**:第 18–23 秒看得到結尾內容,約 20–25% 的 A6 主體差來自這個洩漏;平移 3–5 秒會讓逐秒分數改變約 0.2。
- **Codex 稽核(14:32 快照)**:
  - 6 seed A6 − A3 +0.03625 [−0.01788, +0.09039];主體 −0.167、尾段 +0.851;CLAP −0.01456;
  - A6 − A6_perm +0.146(n = 3);
  - 找到評估快取簽章 bug 與 Rubric gate bug。實際污染:無,22/22 個長程 label 吻合。
- **交接之後**(Claude 代 Codex 完成項目,私有 repo commit 3a7abdf):9 seed A6 − A3 +0.028(Holm 0.109);A6 − A6_perm 6 seed +0.113。

### 3.5 被否證或撤回
- **「A6 優於 A3」不再是方法主張**:在目前的 RM 下,它的意思是「A6 學會不收尾,避開 RM 對結尾的扣分」。
- **「A6 的尾段改善就是品質改善」不被支持**:Audiobox 與 CLAP 都沒有改善,Audiobox 反而退步。
- **命題 9 改為 9′**:原式分母有誤(使用者指出)。修正後的推論是:A7 − B1 的不穩定模態從第一個 80 次更新起就以固定倍率成長(每 80 次 ×15–27)。SGD 純量模型預測的 (1 − d) 減速沒有出現,這部分不成立。
- type-2 old-policy 衰減被拒。

### 3.6 方向為什麼改變
- 增益全部集中在 RM 對結尾靜音 / 淡出的重扣,而且伴隨獨立品質下降。
- 主指標改成主體 RM(0–23 秒)、Audiobox、盲聽;全曲 RM 只當訓練目標的紀錄。
- 提出 A6 早停 / λ 退火的假說,證據等級 F,需要使用者同意。
- Claude 的 token 用完,22:45 交接給 Codex(READY_FOR_HANDOFF)。Codex 在 22:57 依使用者指示取消 blitz v2(1392–1395)。

### 3.7 執行者
- Claude:主執行到 22:45。12:00–22:00 有多個平行 session:rubric、a8、grad-diag、eval-ext、math。
- Codex:唯讀稽核 → 22:45 接手。私有 repo commit 99d32cc(CUDA AdamW replay 修正)、a5b15f5(matched scalar / permutation),以及公開 7cf14bc。
- 使用者:發現命題 9 的分母錯誤;下令取消 blitz v2。

### 3.8 來源
- 公開 a46d1f0 `notes/temporal_nft_report_2026-12-12.md`(§1、§2、§3、§5、§7.4、§11);公開 7cf14bc。
- 私有 repo commit 89da052、84af537(temporal Flow-GRPO 修正)、ffa57ff(A8)、0f36df9(Rubric)、c74ddbd、0282711(交接)、99d32cc、a5b15f5、3a7abdf。
- 私有文件(未公開):外部審查回應 v2 計畫、Rubric 校準、研究狀態日誌、Claude→Codex 交接檔、交接狀態、Codex 獨立稽核與進階數學摘要、12/12 10:00 與 22:00 進度報告。

---

## 4. 12/13(日):λ 排程與 RM 尾段偏差

### 4.1 當時的假說
- 在 A6 尾段飽和之後把 λ 調小(切換或退火),可以保住尾段增益,又不傷主體。
- Codex 的教授更新另提:尾段 RM 有可量化的偏差,不是品質訊號。

### 4.2 設計的方法
- **λ 排程**:`lambda_schedule` {mode, knots},可安全重啟(私有 repo commit c015f9d,02:14;公開 b41bc70)。
- **s50 switch**:在 640 首時把 A6 切到 λ 較小的設定。
- **Bounded λ schedules 與 matched-strength controls**(公開 6f61977)。
- **Synthetic microbatch replay**(公開 1e55a97)。
- **Claude 本機 overnight**:建議退火 knots [[260, 1], [340, 0]]。採用 Codex 的 c015f9d 格式,Claude 自己的 patch 作廢。
- **Claude 本機 Phase II**:
  - 訓練 reward 的尾段權重 0.25(W1′:w* = 0.18–0.28);
  - λ 下限 0.25(學校 CPU 叢集 MC);
  - 位置正規化 P0;
  - Adam drift 推導(R2)。
- **Claude 本機 Phase III**:
  - pooled std(有效 λ 膨脹 κ = ν/(ν − 1));
  - `local_only` 尾段局部縮放;
  - 加權投影;
  - 不建議每批 adaptive λ。

### 4.3 真正跑的實驗
- **GPU(Codex 排程)**:
  - matched six(job 1440 / 1445);
  - 低 LR R2 A3 / A6(各 320 首);
  - R1 A6;
  - s50 switch(job 1448,640 → 1280);
  - Phase B 繼續收 seed(到 12 seed);
  - 9 seed 的 640 → 2560 首比較。
- **Claude 筆電(RTX 4050)與學校 CPU 叢集**:
  - 尾段 RM 反事實(白噪音、粉紅噪音、嗡聲);
  - MuQ 評估;
  - 合成環境;
  - MC。
  - 沒有碰實驗室 GPU、正式 ledger 或 `frozen_candidate_list`。

### 4.4 結果
- **Matched six**:對齊項的訊號 / 變異比 0.0370,其中 69.6% 來自單一組。
- **低 LR R2 通過**:參考偏差 A3 0.00219、A6 0.00500。
  - PQ A6 − A3:高 LR R2 時 −1.393,低 LR R2 時 −0.118。
  - R1 A6 被安全中止。
- **s50 switch(評到 1280 首)**:
  - switch − fixed A6:尾段 RM −0.543;前 24 秒 PQ −0.125 [−0.286, +0.015];
  - fixed A6 − A3:前 24 秒 PQ +0.195 [+0.025, +0.377]。
  - 判定不延長。
- **Phase B 進度**:
  - 10 seed +0.0276(Holm 0.0762);
  - 11 seed +0.0275(Holm 0.0508);
  - **12 seed +0.0312 [+0.0042, +0.0582](Holm 0.0254)**;
  - A6 − perm 9 seed +0.114(Holm 0.0078);
  - 中央 CLAP −0.0155,10/10 seed 為負;
  - 尾段權重的交叉點 0.1721:用較低的尾段權重重新加權時,A6 − A3 在這裡翻號。
- **9 seed、640 → 2560 首**:前段 RM 的變化,A3 +0.180,A6 −0.006。
- **Claude overnight(本機)**:
  - 尾段 RM 近似「有沒有聲音」偵測器:噪音也加分 +0.66 至 +1.25;
  - A6 − A3 主體差先升到 +0.084,最後是 −0.112;
  - 參考偏差成長 ×39–90;
  - dev_x4 觸發 8/8。
- **Claude Phase II**:
  - MuQ A6 − A3(2560 首,合併)−0.0354;
  - 尾段權重 0.25 讓可被利用的尾段分數下降 62%;
  - 獨立驗收抓到兩個數學錯誤(W1′ 交叉項、L1 的人為產物),已修正。
- **Claude Phase III**:
  - pooled std:群組 std 的 κ = 1.5,pooled(B = 8)為 1.0435;真實 reward 1,104 組,local 超額峰度 43 → 4–7,λ = 1 的飽和比例減半。
  - 合成:A3_pool 比 A3 高 0.005–0.008(SYNTHETIC);
  - 退火到 0 在無偏環境也會掉 0.007–0.025;下限 0.25 只掉 0.002–0.006(SYNTHETIC);
  - 每批 plug-in λ̂ 的 10–90% 區間橫跨 0.01–1,25–57% 卡在 1;
  - 「Adam 放大局部偏差」被否證:SGD ×2.64 > Adam ×1.66。

### 4.5 被否證或撤回
- s50 switch 沒有帶來品質改善,不延長。
- Phase II 的「L1:λ ≈ 0.5 最好」撤回(人為產物);W1′ 的最佳尾段權重由 0.30 改為 0.18–0.28。
- 「Adam 放大局部偏差」被否證。
- 每批 adaptive λ 不被支持:選不出 λ,而且偏向代理目標。

### 4.6 方向為什麼改變
- λ 排程的結果顯示,只調強度沒辦法同時保住尾段增益與主體品質。
- 本機證據顯示尾段 RM 會被「有聲音」直接滿足。問題重心從「credit 能不能讓 RM 上升」轉向「RM 尾段偏差 + A6 的更新幅度」,也就是 12/14 的 RM robustness 計畫。
- Codex 設了遠端 cron(23:06),之後交回 Claude 維護。

### 4.7 執行者
- Codex:正式執行者。私有 repo commit c015f9d … 0bba401(23:32)與公開 b41bc70、1e55a97、6f61977、49e201c 都沒有 Claude trailer,歸屬是推定,見第 8 節。
- Claude:只在本機做研究,交付唯讀文件。公開 47f2690(12:58,研究分支,draft PR #2)、cba6b54(23:08)。
- 使用者:指定研究分支。

### 4.8 來源
- 公開 b41bc70、1e55a97、6f61977;公開 49e201c `notes/temporal_nft_research_index.md`。
- 研究分支 47f2690:
  - `research/local_2026-12-13/overnight/OVERNIGHT_RESULTS.md`、`OVERNIGHT_LOCAL_RESEARCH_REPORT.md`;
  - `research/local_2026-12-13/phase2/LOCAL_PHASE2_RESULTS.md`、`phase2/math/MATH_PHASE2.md`、`phase2/math/P0_position_normalization.md`、`phase2/verification/PHASE2_INDEPENDENT_VERIFICATION.md`。
- 研究分支 cba6b54:
  - `research/local_2026-12-13/phase3/HANDOFF_P3_TO_CODEX.md`;
  - `phase3/results/POOLED_STD.md`、`phase3/results/SYNTH_RESULTS.md`、`phase3/results/mc/ADAPTIVE_LAMBDA.md`、`phase3/results/REAL_GRADIENTS.md`;
  - `phase3/patches/WEIGHTED_PROJECTION.md`、`phase3/patches/REWARD_TIME_WEIGHTS_V2.md`。
- 私有 repo commit c015f9d、2faead6(Phase II 整合)、0bba401。
- 私有文件(未公開):研究狀態日誌(Codex 條目)、λ 強度排程說明、s50 切換說明、matched gradient six、Phase B 尾段敏感度、低 token 運作紀錄、Codex 12/13 晚報。

---

## 5. 12/14(一):機制拆解(尾段 reward、更新幅度、局部梯度)

### 5.1 當時的假說
- **H1(尾段 reward 被利用)**:A6 的品質下降來自它利用 RM 對尾段的偏差。把尾段 reward 換成主體平均(R0-body),PQ 應該回來。
- **H2(更新幅度 / drift)**:A6 的參考偏差約是 A3 的 10 倍。把 drift 對齊,品質應該回來。
- **H-loc(局部梯度衝突)**:尾段 credit 的梯度和主體品質的梯度方向衝突。
- **P2**:A6 的局部項期望為 0,因此 A6 只是 A3 的 control variate。

### 5.2 設計的方法
- **RM robustness 理論**:
  - RB2:E[A6] = (1 − λ)E[A3] + λ·tr J;
  - RB3-V:相關 minimax;
  - RB4:minimax control variate;
  - RB5:噪聲相關;
  - RB6:演算法選擇;
  - RB7:重尾;
  - RB8:多樣性;
  - H-loc 檢定。
- **Phase IV**(12/14 00:00 交付):
  - C1 BLT:Band-Limited Temporal credit,帶寬隨 noise level 變化;
  - C2 BATC:Bias-Aware Temporal Credit;
  - C3 GDC:Geometry-Corrected Double Centering;
  - U1:二次型類中不存在 UMVQUE;
  - minimax CV。
- **R0-body 因子實驗**:2×2,{A3, A6} × {原始 reward, R0-body}。R0-body 是在 credit 之前,把第 25–30 秒的逐秒 reward 換成主體平均。
- **T3 drift matching**:
  - DMA6:降低 lr,讓 A6 的偏離等於 A3 的偏離 ε;
  - PDA6:用 dual 控制的參考係數(dual_reference_v2)。
- **TTR(時間信任域,M2)**:
  - PD3A6:p = 1,全域懲罰;
  - M23A6:p = 2,只約束時間偏離。
- **多目標離線分析**:R1 = MGDA;R2 = robust soft-min。
- **E5**:合成的 bias-amplification 檢驗。

### 5.3 真正跑的實驗
- **Controller 修復與擴充**(after10 controller,單一正式提交者,每 10 分鐘 cron):
  - phase 1–2:修好 USER 變數與整台 idle 判斷兩個 bug。job 1468–1470 因缺 USER 變數失敗,重試 1471(A1)與 1472(A2 smoke PASS,KL 0.00095)。
  - phase 3:加獨立審查 gate、預算 1650、DDPO LR 篩選。
  - phase 4–5:D1、D1-ext。
  - phase 6:長訓練配對 s43 / s44(RTX 5090 節點)。
  - phase 7:D1-ext 用 A6 2560 首的 checkpoint。
  - phase 8:因子實驗 + D1b。
  - phase 9:T3 s42。
  - phase 10:s46 複製(使用者 17:50 指示「用好用滿」)。
  - phase 11:量測 job 1486(真正的 A0 panel)。
  - phase 12:排位。
  - phase 13:12/15 00:05 部署 TTR 配對,上限 3765。
- **Codex 標準評估**:job 1461 / 1462 / 1467(FADtk);A1 接續;post-10 佇列;遠端關機交接(1450)。
- **長訓練配對**:s43 PASS;s44 為 job 1489。
- **D1b**:兩個 job 都 PASS。

### 5.4 結果
- **Phase B 20 seed(Codex,資料截止 12/14 07:30 / 09:00)**:
  - A6 − A3 +0.0261 [+0.0030, +0.0491](Holm 0.02913);
  - A6 − perm 17 seed +0.1040 [+0.0828, +0.1252](Holm 0.00003);
  - perm − A3 −0.0808 [−0.0984, −0.0631]。
- **標準化基準(2560 首)**:A6 多樣性 −30%;FD-MERT 13(其他 1–3);PQ −0.25。
- **RM_ROBUSTNESS**:A6 的「取消淡出」比例 88–93%。
- **UPDATE_SCALE**:A6 / A3 參考偏差 10.8× [8.9, 12.9]。
- **D1-ext**:
  - P2 不成立:局部項 L 的期望不為 0,所以 A6 不是 control variate;
  - 平均梯度的顯著性:A3 p = 0.19,A6 p = 0.003。
- **D1b**:PQ 與 RM 尾段的梯度 cosine 0.992,H-loc 沒有得到支持。
- **R1 MGDA**:無法估計或退化。**R2 soft-min**:負面。
- **E5 合成**:P1–P3 成立,E5-M 失敗。
- **開發 panel 總表(DEV_PANEL_ATLAS)**:
  - A1(DDPO lr 3e-4)− A3 PQ +0.28 [+0.15, +0.43];
  - A6 lr 4e-5 / 640 PQ −0.33;
  - 退火 2560 vs A6:R −0.006;
  - switch 2560 − A3:R −0.035。
- **量測 job 1486(固定狀態)**:
  - A6 / A3 = 9.72× [8.70, 10.89],其中 78% 在最後 5 秒;
  - A6 − A0 PQ:s42 −0.220 [−0.398, −0.035];s46 −0.470 [−0.769, −0.130];
  - A3 − A0 PQ:s42 −0.098 [−0.271, +0.080];s46 +0.007 [−0.134, +0.157]。
- **時間剖面**:尾 5 秒偏離指標 T5,A6 0.735、A3 0.346。
- **因子實驗 s46 job 1482**:R0A6 − A6 PQ +0.56。完整結果見 12/15。
- **長訓練配對 A6 − A3 PQ**:s43 −0.298 [−0.562, −0.062];s44 −0.176 [−0.473, +0.134]。

### 5.5 被否證或撤回
- D1(n = 6)的「尾段抵消」與「SNR 太高」的說法被 D1-ext 撤回。
- P2「A6 是 control variate」被否證。
- H-loc 沒有得到支持。
- MGDA 無法估計;soft-min 負面。
- Phase IV 的 W1、E4「沒有 UMVUE 的反例」、E8、E9、G1 都被 Codex 的獨立審查限縮或撤回。E4 改成只在二次型類證明沒有 UMVQUE(U1)。
- 合成的一階 pooling 最佳公式(E6-ρ*)被 MC 否證。
- M2 v1 被審查拒絕(REJECTED)。
- PDA6 s46 的 controller 過衝:c 從 15 衝到 138,凍結在 0.32ε,沒有對齊到目標偏離。

### 5.6 方向為什麼改變
- R0-body 讓 A6 的 PQ 回來(+0.56),而 D1b 沒有支持局部梯度衝突。所以問題主要在 reward 的尾段,以及 A6 在尾段的大幅偏離,不在 credit 的梯度方向本身。
- 主線改成 M2 時間信任域:只約束尾段 / 時間偏離,保留 A6 的時間 credit。
- 使用者 23:10 加了 600 GPU 分鐘,授權 M2 主線、自主加 seed 與停分支規則,並同意由獨立 Claude 審查放行。

### 5.7 執行者
- Claude:controller 修復與擴充、所有分析、預註冊與獨立審查流程。
- Codex:標準評估、A1 接續、post-10 佇列、遠端關機交接。
- 使用者:多次加預算(1650 → … → 3165 → 3765)、17:50 下令「用好用滿」、23:10 授權 M2。

### 5.8 來源
- 公開 be00f16:
  - `research/local_2026-12-14/evaluation/EVALUATION_PROTOCOL.md`、`evaluation/METRIC_RELIABILITY.md`、`evaluation/review/BASELINE_FAIRNESS_REVIEW.md`;
  - `research/local_2026-12-14/phase4/HANDOFF_P4_TO_CODEX.md`、`phase4/ORIGINAL_METHOD_CANDIDATES.md`、`phase4/NOVELTY_AUDIT.md`、`phase4/math/MATH_PHASE4.md`、`phase4/results/MC_MINIMAX_CV.md`;
  - `research/local_2026-12-14/rm_robustness/RM_ROBUSTNESS.md`;
  - `research/local_2026-12-14/CONTROLLER_MAINTENANCE_2026-12-14.md`。
- 公開 a696411:
  - `research/local_2026-12-14/AGENT_HANDOFF_2026-12-14.md`;
  - `evaluation/BENCHMARK_2560_RESULTS.md`;
  - `fairness_panel/DEV_PANEL_ATLAS.md`;
  - `real_gradient_d1/D1_RESULTS.md`、`real_gradient_d1/D1X_RESULTS.md`;
  - `rm_robustness/update_scale/UPDATE_SCALE.md`、`rm_robustness/update_scale/T3_PREREG.md`、`rm_robustness/FACTORIAL_PREREG.md`、`rm_robustness/E5_BA_PREREG.md`、`rm_robustness/RB3V_CORRELATED_MINIMAX.md` 至 `RB8_DIVERSITY.md`;
  - `rm_robustness/mo_offline/R1_RESULTS.md`。
- 公開 fa2d292(12/15 14:10 推送):`research/local_2026-12-14/real_gradient_d1/D1B_RESULTS.md` 與 `code/d1b_*.py`、`results/d1b_*.json`。
- 公開於 fa2d292 與本次里程碑 commit(`research/local_2026-12-14/rm_robustness/`):量測結果 `MEASUREMENT_RESULTS.md`、時間剖面 `TEMPORAL_PROFILE_RESULTS.md`、時間信任域 `TEMPORAL_TRUST_REGION.md`、TTR 方法與配對預註冊 `ttr/`;controller 變更紀錄只公開摘要 `research/local_2026-12-14/CONTROLLER_MAINTENANCE_2026-12-14.md`。
- 私有文件(未公開):12/14 12:00 報告、Codex 標準評估與基線說明、Codex 對 Phase IV 的獨立審查、controller 程式與完整變更紀錄、12/14 Codex 教授會議報告。

---

## 6. 12/15(二):時間信任域配對與統合

### 6.1 當時的假說
- 時間信任域(M23A6)只約束時間偏離,可以保住 A6 的時間 credit,又不傷 PQ。對照是全域懲罰的 PD3A6。
- DDPO(A1)在 PQ 上可能是強基線。

### 6.2 設計的方法
- TTR 配對:PD3A6(p = 1)vs M23A6(p = 2),controller v3。
- DDPO s46 預註冊。
- 4 seed 隨機效果統合(DerSimonian–Laird)。
- 學校 CPU 叢集預註冊 S1–S3:
  - S1:穩健的 clip 層級估計量;
  - S2:位置基準 credit;
  - S3:Adam toy。
- 實驗室 CPU:CLAP 2×2(兩種 CLAP × 兩條前處理)、結尾分析。
- 盲聽素材包。

### 6.3 真正跑的實驗
- **TTR**:job 1493(PD3A6)、1494(M23A6),12:47 起執行中。**結果待完成**。
- **DDPO s46**(phase 15,05:33Z 部署)。**結果待完成**。
- 本機與 CPU:
  - 細時間剖面(Audiobox);
  - 分窗 PQ;
  - 統合分析;
  - S1–S3;
  - CLAP 2×2。

### 6.4 結果
- **s46 因子實驗(完整)**:
  - 交互作用 I_PQ = +0.523 [+0.301, +0.751];
  - R0A6:PQ 7.70,RM 相對 A0 +0.41;
  - R0A3 − A3 PQ +0.041 [−0.058, +0.142];
  - R0A6 − A3 PQ +0.087 [−0.038, +0.227]。
- **T3 s46**:
  - DMA6 偏離 1.02ε,PQ − A3 −0.081 [−0.126, −0.036],判定「不確定」,回收 83% 的 PQ 差;
  - PDA6 沒有對齊到目標偏離(0.32ε),PQ − A3 −0.012 [−0.132, +0.107]。
- **Seed-42 基準**:
  - DDPO lr 3e-4 − A0 PQ +0.18 [+0.04, +0.32],Holm 後不顯著;
  - DDPO lr 6e-4(1280 首)− A3:PQ +0.326 [+0.177, +0.487],多樣性 −0.093 [−0.143, −0.043](p = 0.0013);
  - A6 − A0 PQ −0.22。
- **4 seed 統合**:A6 − A3 PQ −0.27 [−0.43, −0.10],τ = 0.11。各 seed:s42 −0.12、s43 −0.30、s44 −0.18、s46 −0.48。
- **細時間剖面**:RM 對淡出扣 −5.36 個主體 SD,Audiobox PQ 對淡出 +0.16。
- **分窗 PQ(s46)**:A6 在三個窗都較低,−0.42 / −0.37 / −0.63。
- **Adam 恢復步數**:更正為約 1010 次更新(13:00 版是 739)。
- **CPU 叢集 S1–S3**:
  - **S1(唯一的確認性檢定)**:成立。非 A6 類 arm 上,τ(body24, PQ) − τ(mean, PQ) = +0.061 [+0.010, +0.112]。
    - 但只靠 F46(+0.125);F42 是 −0.004。
    - 兩者的絕對 τ 都不能和 0 區分。
    - 探索性結果:mean 估計量在 3/4 個 seed 與 PQ 的方向相反;body24 / median / trim10 / posstd 4/4 同號;CVaR20 是 0/4。
  - **S2**:A6 雙重置中 credit 有 74% 的 L2 質量落在第 25–30 秒(均勻分布是 20%)。位置基準 credit 只降到 64%,與淡出的 |ρ| 沒有降低(+0.44 → +0.47),所以 S2-H 不支持。只有 R0-body 輸入能讓尾段 credit 依構造歸零。
  - **S3(toy)**:F(640) = 11.45 [11.44, 11.47];√F = 2 在第 1417 次更新;同總能量下,懲罰係數漸升只改變 +2.6%。
- **CLAP 2×2(實驗室 CPU)**:
  - 兩種 CLAP 在 clip 層級的 Pearson 相關約 0.72;
  - s46 A3 − A0 中央窗:叢集 music CLAP −0.038 [−0.061, −0.018],sidecar CLAP −0.009 [−0.025, +0.008];
  - 重現誤差:music 最大 |Δ| 約 3e-7。
- **盲聽素材包**:已備好,還沒有真人資料。
- **資源**:禮讓規則讓 GPU 閒置約 10 小時(18:26Z–04:47Z)。12:37 使用者決定「先搶先贏」(phase 14)。

### 6.5 被否證或撤回
- 位置基準 credit(S2-H)不被支持。
- 「DMA6 可以完全消除 PQ 差」不成立:回收 83%,CI 不含 0。
- PDA6 的 dual 控制在 s46 沒有收斂到目標。
- 13:00 版報告的兩個錯誤已修正:Adam 恢復步數 739(改為約 1010);第二種 CLAP 的名稱(見第 7 節)。

### 6.6 方向為什麼改變
- 4 seed 統合確認 A6 − A3 的 PQ 為負,而 R0-body 與 drift 對齊都能回收大部分。所以主線維持「時間信任域 + 處理尾段 reward」。
- GPU 閒置的教訓讓排程政策改為先搶先贏。
- TTR 結果出來之前,不對 M23A6 下結論。

### 6.7 執行者
- Claude:分析、報告、預註冊、controller phase 14–15。
- 使用者:資源政策決策(12:37)。

### 6.8 來源
- 公開 fa2d292(12/15 14:10 推送),位於 `research/local_2026-12-15/reports/`:
  - `EVENING_REPORT_2026-12-15_v2_1500.tex`(與同名 PDF);
  - `MEETING_BRIEF_2026-12-15.md`;
  - `RESOURCE_ALLOCATION_2026-12-15.md`。
- 同一 commit fa2d292 也公開了(位於 `research/local_2026-12-14/rm_robustness/`):s46 因子實驗完整結果 `FACTORIAL_RESULTS_S46_FULL.md`、量測 `MEASUREMENT_RESULTS.md`、T3 s46 結果 `update_scale/T3_S46_RESULTS.md`、細時間剖面 `benchmark/FINE_PROFILE_RESULTS.md`、DDPO s46 預註冊 `ddpo_s46/DDPO_S46_PREREG.md`、TTR 配對預註冊 `ttr/TTR_PAIR_PREREG.md`、CPU 叢集離線研究 `a12_research/RESULTS.md`、實驗室 CPU 分析 `lab_cpu_1215/RESULTS.md`。仍私有：controller 程式、launcher、試聽包、clip 清單。
  (原列「私有文件」一行由整合者於 14:15 依實際推送內容更新。)

---

## 7. 來源衝突與更正(新舊並列)

| # | 項目 | 較舊的說法(來源) | 較新的說法(來源) | 判斷 |
|---|---|---|---|---|
| 1 | s50 線性退火到 0.25(2560 首)的比較基準 | 「對 A3:RM −0.0062、CLAP +0.0054」(私有文件:12/14 早上 Codex 教授會議報告) | 同一組數字標為「− A6 2560」;逐臂表也支持 −A6(若是 −A3,應為 RM −0.010、CLAP 0.000)(公開 a696411 `fairness_panel/DEV_PANEL_ATLAS.md`) | 採較新的版本。疑似 panel 槽位名稱標錯:彙總表的處理臂一律叫「A6」,例如 A1 那一組也標成 A6 − A3 |
| 2 | DMA6 的 lr | T3 v1 5e-6 → rev 2 的 seed 42 為 6.3e-6(公開 a696411 `AGENT_HANDOFF_2026-12-14.md`) | s46 為 4.9e-6(12/15 晚報 v2) | 不是真的衝突:lr 依版本與 seed 校準,兩個值都對 |
| 3 | 第二種 CLAP 的名稱與數值 | 13:00 版把它叫 larger_clap_general | 15:00 版改成叢集上的 laion_clap music checkpoint;sidecar 是 clap-htsat-unfused | 採較新的名稱。另外兩種 CLAP 本來就不同:s46 A3 − A0 中央窗,music −0.038(顯著),sidecar −0.009(不顯著),兩個都報 |
| 4 | Adam 恢復步數 | 739(12/15 13:00 版) | 約 1010(12/15 15:00 版) | 採較新的版本 |
| 5 | Phase IV 的 W1 / E4 / E8 / E9 / G1 | Claude 自查判定成立(12/14 00:00) | Codex 獨立審查限縮或撤回;E4 改成 U1(二次型類沒有 UMVQUE),全體無偏估計量的 UMVUE 仍是開放問題 | 採較新的版本 |
| 6 | 真實梯度 D1(n = 6) | 尾段抵消、SNR 太高 | D1-ext 撤回;P2 不成立 | 採較新的版本 |
| 7 | Phase II 的 L1 / W1′ | λ ≈ 0.5 最好;w* = 0.30 | L1 撤回(人為產物);w* = 0.18–0.28 | 採較新的版本(獨立驗收後) |
| 8 | Phase IV 的 p4lr run 數 | docstring 寫 90 | 實際跑 60 | 以 60 為準 |
| 9 | A6 − A3 的 PQ | 12/12:−0.42 / −0.38(2 seed,重生 2560 首音訊,公開 a46d1f0 §5.1) | 12/15:各 seed s42 −0.12、s43 −0.30、s44 −0.18、s46 −0.48,統合 −0.27 | 方向一致,大小不同。12/12 那兩個數字對應哪兩個 seed、評估子集是否相同,在已讀的來源裡查不到(第 8 節)。以 12/15 的統合為準 |
| 10 | A6 / A3 的參考偏差倍數 | 9–27×(12/12,最後 40 次更新的 training log);約 10×(Phase A) | 10.8× [8.9, 12.9](UPDATE_SCALE);9.72× [8.70, 10.89](固定狀態量測) | 定義不同(訓練中最大值 / 平均值 / 固定狀態),不算衝突;引用時要寫出是哪一種定義 |
| 11 | 命題 9 | 原始線性化式 | 命題 9′(使用者指出分母錯誤,sympy 驗證) | 採較新的版本 |
| 12 | A6 更新方向的一致性 | 12/12:「A6 讓更新方向更一致」,支持(自身軌跡) | 12/14:整體 SNR 沒有增加;s45 A6 梯度重疊高於時間置換的組數,初始 5/6,2560 首後 2/6(Codex);Phase IV G1 晚期 checkpoint 也是 2/6 | 較新的結果限縮了舊說法:一致性的優勢到 2560 首時大致消失 |

---

## 8. 無法查證與待完成

### 8.1 無法查證(共 9 項)
1. **無法查證**:週末原排程 job 1354–1363 的最終處置(取消、被 1364–1383 取代、還是跑完)。已讀的修復紀錄只寫了 DDPO job 的替換。
2. **無法查證**:週末報告 job 1383 的實際產出內容。
3. **無法查證**:12/11–12/12 的 DDPO lr 1e-4(160 次更新)篩選的 validation 數字。已讀的來源只有 lr 3e-4 的 +0.031。
4. **無法查證**:12/13 Codex 訓練效率分析的具體數字(該文件未讀)。
5. **無法查證**:12/13 Codex 低 token 批次(15:27 / 18:13)的完整項目清單。
6. **無法查證**:12/12 報告中 Audiobox A6 − A3 PQ −0.42 / −0.38 對應的 seed 編號與評估子集。
7. **無法查證**:Phase IV 合成 50 runs(Phase III 完成後由脫離 session 的 waiter 自動執行)的最終數字。
8. **無法查證**:RB3-V、RB4、RB5、RB6、RB7、RB8 各自的數值結論(只確認了文件存在與主題,沒有逐一核對)。
9. **無法查證**:沒有 co-author trailer 的 commit 的 agent 歸屬,目前是依文件推定。包括私有 repo commit 8468c38 … 85fe719,判為 Codex;以及 12/12 22:45 之後的私有 / 公開 commit,判為 Codex。

### 8.2 待完成(不計入上述數字)
- TTR 配對 PD3A6 / M23A6(job 1493 / 1494)。
- DDPO s46(phase 15)。
- 盲聽,需要真人聽者。
- seed 42 的因子實驗(沒有跑)。
- 用 `frozen_candidate_list` 做最終確認(仍凍結)。
- 12/15 文件的獨立審查與公開同步。
- TH(C3)從未上 GPU:blitz v2 先 hold,12/12 22:57 取消。
