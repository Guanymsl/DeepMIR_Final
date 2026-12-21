# S1 早期研究階段盤點(P0_RM / P1_DDPO_LC / P2_TNFT;2026-11-28 → 12-14)

> 本章只根據已開啟的檔案撰寫，所有數字附出處 `路徑:行號`(路徑相對於專案根目錄 B)。找不到的寫「未查到」。逐列數據見 `tmp/inventory_20261222/sections/rows_early.csv`(155 列)。
> 證據標籤:CONFIRMED(多 seed 或多 run 一致，且有適當檢定)/ DESCRIPTIVE(單 run 或無檢定)/ PRELIMINARY(方向一致但 n 太小或只做過一次)/ FAILED / NO-EFFECT / PENDING / RETRACTED。

## 出處縮寫

| 縮寫 | 路徑 |
|---|---|
| ORR | `final_project/notes/overnight_report_raw.md` |
| OR | `final_project/notes/overnight_report.md` |
| RD | `final_project/README.md` |
| N3 | `final_project/notes/night3_report.md`;N3P = `final_project/notes/night3_data/pairs.txt` |
| LC | `final_project/notes/lc_report.md`;LCK = `final_project/notes/lc_data/reward_kl.csv`;LCP = `final_project/notes/lc_data/pairs.txt` |
| TSR | `final_project/notes/time_series_reward.md` |
| SSM | `final_project/notes/ssm_check.md` |
| TN | `final_project/notes/temporal_nft.md` |
| TN12 | `final_project/notes/temporal_nft_report_2026-12-12.md` |
| MF / RS / FA / LED | `TemporalDiffusionNFT/docs/` 底下的 `MATHEMATICAL_FORMULATION.md` / `RESULTS.md` / `FAILURE_ANALYSIS.md` / `EXPERIMENT_LEDGER.json` |
| TC11 | `TemporalDiffusionNFT/docs/TEMPORAL_CREDIT_REPORT_2026-12-11.md` |
| RP12 | `TemporalDiffusionNFT/docs/RESEARCH_PROGRESS_2026-12-12_1000.md` |
| BM | `local_eval_2026-12-14/BENCHMARK_2560_RESULTS.md` |
| ATL | `fairness_panel_2026-12-14/DEV_PANEL_ATLAS.md` |
| MB | `reports_2026-12-14/MEETING_BRIEF_2026-12-15.md` |
| MEAS / PROF / FAC / RMR | `rm_robustness_2026-12-14/` 底下的 `MEASUREMENT_RESULTS.md` / `TEMPORAL_PROFILE_RESULTS.md` / `FACTORIAL_RESULTS_S46_FULL.md` / `RM_ROBUSTNESS.md` |
| T3 / T3P | `rm_robustness_2026-12-14/update_scale/T3_S46_RESULTS.md` / `T3_PREREG.md` |
| ON13 / LP2 | `overnight_local_2026-12-13/OVERNIGHT_RESULTS.md` / `local_phase2_2026-12-13/LOCAL_PHASE2_RESULTS.md` |
| D1X / D1B | `real_gradient_d1_2026-12-14/D1X_RESULTS.md` / `D1B_RESULTS.md` |
| RET | `REPORT_2026-12-14_return.md` |

---

## 0. 範圍、資料切分，以及「為什麼不能和 Expr4 直接比」

**早期三個階段的結果都不能直接放進 Expr4 的 D100/test100 表格裡比較。** 原因有五:

| 面向 | P1_DDPO_LC(11/28–12/06) | P2_TNFT(12/10–12/14) | Expr4(之後) |
|---|---|---|---|
| Backbone | ACE-Step 1.5 **SFT** + LoRA(OR:20) | ACE-Step 1.5 **SFT** + LoRA(TN:34-46) | ACE-Step 1.5 **Base** |
| 訓練 reward | rm_ab / rm_dragon(MusicPrefs BT;RD:305-315) | AIME/MERT 1 Hz RM(TN:39) | M3(官方 RM) |
| 片長 | **10 s** 訓練與 test(ORR:47;TSR:21);30 s 只用在 80 對的試聽集(OR:22-23) | **30 s**(TN:34-46) | 10 s |
| 評估 prompt | MusicCaps test 553 首(ORR:47) | MusicCaps 衍生的 development 300 首／validation 24 首／panel 24 首(TN12:7-13) | D100 / test100 |
| 評分器 | rm_ab、rm_dragon、CLAP text、Audiobox 四軸(ORR:47-63) | AIME RM、Audiobox、MuQ、CLAP、FD-MERT(BM:23-54) | M3、CLAP、FAD、KL-PaSST、Audiobox |

- 早期階段**沒有任何 FAD、KL-PaSST、M3 數值**。STANDARD_EVAL 文件把 KL-PaSST 列為 blocker(`TemporalDiffusionNFT/docs/STANDARD_EVAL_AND_BASELINE_2026-12-14.md`)。
- BM 的 FD-MERT 是「相對 base 的分布漂移」,不是 FAD(BM:53)。
- **早期階段沒有真人盲聽結果。** P2 只準備好了盲聽素材(TN12:584-596)。P1 的 30 s 集合只用 RM 評分(OR:145-153)。
- **SCHEMA 與來源不一致：**SCHEMA 把 P1 寫成「30 s」,但來源顯示 P1 的訓練與 test 都是 10 s(ORR:47;TSR:21)。CSV 依來源填 10。

**資料切分的分級(SCHEMA 要求區分):**
- **P0:**5-fold prompt-disjoint CV,屬 RM validation(ORR:1-46)。
- **P1:**MusicCaps 切成 4416/552/553(OR:20)。
  - validation = 64 prompts × 2 seeds,用來看曲線與選 checkpoint(LC:318)。
  - **test553 = 553 prompts × 4 seeds = 2212 對**。訓練中從未見過，可視為該階段的**正式 test**(OR:22-23)。
  - 但 run 數少，CI 只反映生成隨機性(LC:432)。
- **P2:**
  - validation = 24 prompts(RP12:201-211)。
  - 「held-out 300」是 `final_eval_candidates` 前 300 首。12/12 已改稱 **development eval**,因為它已被用來選方法(TN12:7-13)。
  - 第 301–600 首為凍結確認集，在早期階段**從未使用**(LED)。
  - 所以 **P2 沒有正式 test 結果**。

---

## 1. P0_RM:MusicPrefs Reward Model

### 1.1 動機
需要一個能代表人類偏好的 reward。基準是「只看系統身分」的 Bradley–Terry(system_bt),CV 準確率 0.6231(ORR:11)。RM 若不超過它，就等於只學到「哪個系統比較好」。

### 1.2 數學與訓練
- **資料:**MusicPrefs 有 5040 段音訊(RD:47),配對總數 2515(`final_project/rm/extract_audiobox.py:28`)。標籤：a 勝 = 1,b 勝 = 0,平手 = 0.5;musicality 與 fidelity 取平均(`final_project/rm/train_rm.py:14-19`)。
- **BT 損失:**$r(x)=f_\theta(\phi(x))$,$P(a\succ b)=\sigma(r_a-r_b)$,用軟標籤的 BCE。
  - 選項 `--sys-offset`:$r=s_{\text{sys}}+f(x)$,另加 $10^{-3}\lVert s\rVert^2$。下游只用 $f$(`final_project/rm/train_rm.py:96-110,130-136`)。
  - 優化器 AdamW lr 1e-3,最多 2000 epochs,patience 100,hidden 256(`final_project/rm/train_rm.py:152-160`)。
- **DRAGON 式 kernel head(v3/v4):**
  - 頭部用 KRR,或 BT 加 RKHS 懲罰。
  - RBF kernel,bandwidth = median heuristic × {0.5,1,2,4}。
  - 10 s chunk,先對每個 chunk 評分再平均(`final_project/notes/paper_methods.md:137-184`)。
- **評估:**5-fold prompt-disjoint CV,在非平手配對上算準確率，取 3 個 seed 平均(ORR:1-46)。

### 1.3 結果(CV 準確率，3 seed 平均；絕對值)

| 版本 | 特徵 | rm(無 sys offset) | rm(有 offset,只用 f) | rm+sys | 相對 system_bt | 出處 |
|---|---|---|---|---|---|---|
| system_bt | 系統身分 | 0.6231 | — | — | 0 | ORR:11 |
| v1 | larger_clap_music + MLP | 0.5911 | 0.5707 | 0.6247 | −0.0320 / +0.0016 | ORR:13-14 |
| v2 emb | Audiobox embedding + MLP(**rm_ab**) | **0.7030** | 0.6988 | 0.7108 | +0.0800 / +0.0877 | ORR:20-21 |
| v2 pen | Audiobox 倒數第二層 | 0.6985 | 0.6715 | 0.7143 | +0.0754 / +0.0912 | ORR:22-23 |
| v2 scores | Audiobox 四軸分數 | 0.6455 | 0.6306 | 0.7079 | +0.0224 / +0.0847 | ORR:24-25 |
| v3 | larger_clap_music + kernel BT | 0.5848 | 0.5421 | 0.6211 | −0.0383 / −0.0020 | ORR:31-32 |
| v4 bt | larger_clap_general + kernel BT(**rm_dragon**) | **0.7238** | 0.6961 | 0.7209 | +0.1007 / +0.0978 | ORR:40-41 |
| v4 krr | larger_clap_general + KRR | 0.7076 | 0.6537 | 0.7130 | +0.0845 / +0.0899 | ORR:42-43 |
| AIME RM(隊友) | 凍結 MERT + MLP,1 Hz | AIME test 準確率 0.6987 | — | — | 不同資料集 | RS:8;TN:39 |

### 1.4 判讀
- **v2/v4 明顯超過 system_bt,約 +8 到 +10 個百分點(ORR:20,40)。** CONFIRMED,但有兩點保留：證據是 CV 而不是生成品質，檔案裡也沒有 CI。
- **v1/v3 是 RETRACTED。** `larger_clap_music` 的權重壞掉：文字塔停在隨機初始化,word-embedding std 0.0200,logit_scale 0.027,所有文字的 cosine 都是 0.999(`final_project/scripts/scorers.py:12-13`;RD:52)。
- **矛盾：**報告寫 rm_ab = 0.703,這是 `emb_sooff` 的數字。實際被 DDPO 載入的是 `emb_soon_s0/rm_head.pt`(RD:313),也就是有 sys-offset、只用 f 的版本,CV 準確率 0.6988(ORR:21)。差距只有 0.004,但出處要更正。
- **限制:**Audiobox CE/CU/PC/PQ 與 rm_ab 共用同一個 encoder,作為「獨立指標」時不是真的獨立(`final_project/scripts/scorers.py:15`;`final_project/notes/plan.md:14`)。

---

## 2. P1_DDPO_LC:DDPO 與 Local Credit(ACE-Step 1.5 SFT、10 s)

### 2.1 設定與數學
- **固定設定:**
  - ACE-Step 1.5 SFT + LoRA r16/α32,lr 3e-4(OR:20)。
  - 訓練用 20 步 SDE,noise a = 0.7,ratio clip ε = 1e-4,adv_clip 5。
  - 每個 epoch 8 prompts × G 8,做 2 次更新(N3:28)。
  - 評估用 50 步 ODE、10 s(ORR:47)。
  - **cfg:未查到。**
- **DDPO(Flow-GRPO 式)目標**(TSR:14-78):
  - $A_g=\mathrm{clip}\big((R_g-\bar R)/(s_R+10^{-4}),\pm c_A\big)$
  - $\rho_{t}=\pi_\theta/\pi_{\text{old}}$
  - $L=\frac{1}{GN}\sum\max(-A\rho,\,-A\,\mathrm{clip}(\rho,1\pm\varepsilon))+\beta\,\mathrm{KL}$
  - 其中 $\mathrm{KL}=\frac{1}{GN}\sum \overline{(\mu_\theta-\mu_{\text{ref}})^2}/(2\sigma_t^2)$,ref = 關掉 LoRA 的模型。
- **LC(local credit)**(TSR:14-78,84-103):
  - 視窗 5 s、hop 2.5 s,共 3 個視窗、K = 4 段(LC:17)。
  - 先在片內置中：$\tilde r_{g,k}=r_{g,k}-\mathrm{mean}_k r_{g,k}$。
  - 再在組內置中：$d_{g,k}=\tilde r_{g,k}-\mathrm{mean}_g\tilde r_{g,k}$。
  - 標準化並截斷：$a_{g,k}=\mathrm{clip}(d/(s_R+10^{-4}),\pm c_A)$。
  - 損失：$L=\frac1{GN}\sum[\max(-A\rho,-A\,\mathrm{clip}(\rho))-\lambda m\sum_k\frac{|F_k|}{T}a_{g,k}\rho_{t,k}]+\beta\mathrm{KL}$,其中 λ = 1、β = 0.04(TSR:14-78)。
  - 第二次置中只是「未證明的假說」(TSR:105-111)。
- **對照組:**
  - SH:把 credit 換成組內另一個樣本的。
  - TP:把自己的 4 段 credit 時間打亂。
  - CC:只做片內置中。
  - BC:視窗平均 reward,λ = 0(LC:191-201,256-277)。

### 2.2 夜間 2×2 實驗：有無 KL × batch 大小(11/28)
- **設計:**
  - A:無 KL,8×8。
  - A2:無 KL,32×8。
  - B:β = 0.04,8×8。
  - B1:B 換 seed 並換卡。
  - DA / DR:改用 rm_dragon 當 reward,DA 無 KL、DR 有 KL。
  - N2:noise 0.4。
  - 設計表在 OR:49-58。
- **控制變因:**同一份 test553、同樣 4 個生成 seed、同一張卡生成。
- **未控制:**B1 同時換了 seed 和 GPU(OR:91);DR 的 KL 與 batch 混在一起(OR:175-177)。

**Test553 結果(2212 對；base 絕對值 rm_ab 0.5266、rm_dragon 0.5690、PQ 7.5124、CLAP 0.2628,ORR:47-63)**

| run | 設定 | 更新次數 | Δrm_ab [95% CI] | Δrm_dragon | ΔPQ | ΔPC | Δrms dB | 標籤 | 出處 |
|---|---|---|---|---|---|---|---|---|---|
| A | 無 KL | 174 | −0.1071 [−0.1237, −0.0907] | −0.0992 | −0.2271 | +0.8368 | +1.1956 | 漂移 | ORR:571-585 |
| A2 | 無 KL,32×8 | 82 | −0.0610 | −0.0158 n.s. | −0.0098 n.s. | +0.4256 | +0.0789 | 變差 | ORR:552-567 |
| N2 | 無 KL,noise 0.4 | 82 | −0.5036 | −0.5173 | −0.4530 | +1.0654 | +0.6648 | 崩潰 | ORR:661-676 |
| DA | rm_dragon,無 KL | 94 | −0.1677 | −0.0338 | +0.1022 | +0.8929 | +0.3824 | 變差 | ORR:628-641 |
| **B** | β 0.04 | 120 | **+0.0524 [+0.0448, +0.0596]** | +0.0773 [+0.0649, +0.0897] | +0.0492 [+0.0328, +0.0663] | −0.0262 | +0.2030 | 變好 | ORR:609-625 |
| B1 | B 的 seed 1 | 120 | +0.0434 [+0.0375, +0.0493] | +0.0554 | +0.0475 | −0.0119 n.s. | −0.0871 | 變好 | ORR:590-606 |
| DR | rm_dragon,β 0.04,32×8 | 42 | +0.0191 | +0.0338 | +0.0347 | +0.0007 n.s. | +0.1247 | 變好 | ORR:644-657 |

- **D(A 設定 seed 1)FAILED:**`RuntimeError: generation failed: None`(OR:181)。
- **Sanity 檢查 PASS:**
  - S1 以「更小聲」為 reward,訓練響度 −18.59 → −20.25 dB(OR:138)。
  - S2 以 PQ 為 reward,val PQ +0.052(OR:139)。
- **判讀:**
  - **不加 KL 時，四個 run 全部在 test 上變差**(A、A2、N2、DA)。特徵是填滿靜音、變大聲、PC 上升:A 的 silence −0.1962,PC +0.8368(ORR:571-585)。CONFIRMED。
  - **加 KL(β 0.04)時，兩個 rm_ab run 在訓練 RM 和跨 RM(rm_dragon)上都變好**(B、B1)。CONFIRMED,但只看 pair 層級。
  - 換算成 Best-of-N 的等效 N:B 為 1.3 / 1.8(OR:69-77)。

### 2.3 Best-of-N 參考(推論時選擇，不訓練；絕對值)

| 選擇器 | N | rm_ab | rm_dragon | PQ | CLAP | 出處 |
|---|---|---|---|---|---|---|
| 無(base) | 1 | 0.5266 | 0.5690 | 7.5124 | 0.2628 | ORR:47-63 |
| rm_ab | 4 / 8 / 16 | 0.8032 / 0.9103 / 1.0009 | 0.7552 / 0.8144 / 0.8593 | 7.7652 / 7.8419 / 7.8974 | — / 0.2611 / 0.2583 | ORR:72-75 |
| rm_dragon | 16 | 0.7434 | 1.1877 | 7.8871 | 0.2718 | ORR:84 |
| PQ | 16 | 0.7295 | 0.8281 | 8.2519 | 0.2499 | ORR:114 |
| CLAP text | 16 | 0.5245 | 0.6178 | 7.5246 | 0.3670 | ORR:104 |

DESCRIPTIVE。用某個 RM 挑選時，另一個 RM 也會上升；但用 rm_ab 或 PQ 挑選都會讓 CLAP text 下降。

### 2.4 Night 3:β 掃描、seed / GPU 變異、長訓練、DK(11/29;27 個 job,0 個失敗，N3:30-39)

| run | 設定 | Δrm_ab | Δrm_dragon | ΔPQ | ΔPC | Δrms | 訓練 KL(最後 5 個) | 出處 |
|---|---|---|---|---|---|---|---|---|
| K01 | β 0.01 | +0.1219 | +0.1275 | +0.1193 | +0.0444 | +0.6784 | 0.0392 | N3P:7;LCK:13 |
| K10 | β 0.1 | +0.0551 | +0.0505 | +0.0486 | −0.0604 | +0.1325 | 0.0150 | N3P:8;LCK:12 |
| K30 | β 0.3 | +0.0153 | +0.0232 | +0.0200 | −0.0087 n.s. | +0.0756 | 0.0123 | N3P:9;LCK:11 |
| G1 | B 設定,seed 1,5070 Ti | +0.0610 | +0.0828 | +0.0381 | −0.0701 | +0.1898 | 0.0207 | N3P:10;LCK:4 |
| G2 | B 設定,seed 2 | +0.0381 | +0.0527 | +0.0287 | +0.0097 n.s. | +0.1275 | 0.0201 | N3P:11;LCK:5 |
| BL | B 延長到 120 ep | +0.1524 | +0.1625 | +0.1531 | −0.1378 | +0.2219 | 0.0169 | N3P:25-26;LCK:14 |
| L120 | B1 延長到 120 ep | +0.1169 | +0.1359 | +0.1356 | −0.0948 | +0.1584 | 0.0195 | N3P:12;LCK:15 |
| **L180** | B1 延長到 180 ep | **+0.1910** | +0.1837 | +0.1506 | −0.1940 | −0.0177 n.s. | 0.0200 | N3P:27-28;LCK:16 |
| DK | rm_dragon,β 0.04 | +0.0302 | +0.0843 | +0.1072 | +0.1335 | +0.3477 | — | N3P:13 |

- **β 越小，訓練 RM 漲得越多，但聲音也越大。**K01 在 30 s 集合上 rms +0.61 dB、CLAP −0.019(N3:60)。單 seed,DESCRIPTIVE。
- **run 之間的變異:**三個 5070 Ti run 的 SD 約 0.012,差距小於約 0.025 不可解讀(N3:64-74)。
  - 同為 β 0.04、只換 seed 時，分數落在 0.038–0.081(LC:428)。
  - 「G1 − B1 +0.0176*」反映的是 run 之間的變異，不是 GPU 效應(N3P:17)。
- **長訓練:**
  - L180 − L120 = +0.0741*(N3P:28)。
  - L180 在 rm_dragon 上約等於 Best-of-4,增幅 +0.186(N3:84-89)。
  - 在 30 s 集合上,L180 的 rm_ab 對 base 勝率 98.75%,rms −0.28 dB(N3:90)。
  - PC 一路下降:L180 為 −0.1940。
  - 單 run,PRELIMINARY,且尚未飽和。
- **DK:**加 KL 之後 rm_dragon 當 reward 也能用(DK − DA rm_ab +0.1980*)。但它沒有贏過用 rm_ab 當 reward 的 B(DK − B 的 rm_dragon +0.0069 n.s.)(N3P:22-24)。DESCRIPTIVE。

### 2.5 30 s 試聽集(40 prompts × 2 seeds = 80 對；只用 RM 評分，不是真人)
- 數據在 OR:147-153 與 N3:60,90(CSV 有 10 列)。
- **A 在 30 s 上的 rm_ab 是 +0.064*,方向和 10 s test 的 −0.1071(ORR:571-585)相反。**原因是 A 變大聲了(+1.014 dB*)(OR:147)。
- 這說明只靠 RM 評估短集合會誤導人。
- **真人試聽結果：未查到。**

### 2.6 Local Credit(12/01–12/05,五個階段)

**以 run 為單位的主要統計(5 個 seed 配對 t 檢定,6 個比較做 Holm 校正;LC:307-316)**

| 比較(Δrm_ab,test553) | 每個 seed(s0–s4) | 平均 | 為正 | p | Holm p | 標籤 |
|---|---|---|---|---|---|---|
| LC − DDPO | +0.025 / +0.102 / +0.070 / +0.050 / +0.066 | **+0.063** | 5/5 | 0.008 | **0.038** | CONFIRMED |
| LC − TP | +0.051 / +0.099 / +0.060 / +0.062 / +0.118 | +0.078 | 5/5 | 0.004 | 0.023 | CONFIRMED |
| LC − BC | +0.009 / +0.076 / +0.060 / +0.042 / +0.085 | +0.055 | 5/5 | 0.016 | 0.047 | CONFIRMED |
| LC − CC | −0.033 / +0.023 / +0.003 / +0.022 / +0.039 | +0.011 | 4/5 | 0.43 | 0.43 | NO-EFFECT(第二次置中無效) |
| CC − DDPO | +0.058 / +0.079 / +0.067 / +0.028 / +0.027 | +0.052 | 5/5 | 0.008 | 0.038 | CONFIRMED |
| LC − SH(3 個 seed) | +0.044 / +0.096 / +0.074 | +0.071 | 3/3 | 0.042 | 0.084 | PRELIMINARY |

- **校正家族之外(未校正):**
  - TP − DDPO −0.015,p 0.24。BC − DDPO +0.008,p 0.35。
  - 換成跨 RM 評分:LC − DDPO 的 rm_dragon +0.052,5/5,p 0.015(LC:316)。
- **各 run 的絕對 Δ:**
  - LCv2 s0–s4:+0.078 / +0.145 / +0.108 / +0.094 / +0.147(LC:112,116,120,258,259)。
  - 對應的 DDPO 為 B / B1 / G2 / G3 / G4(見 CSV)。
- **reward 與 KL 的取捨**(LC:409-419):
  - β 0.04 DDPO:KL 0.021,Δrm_ab +0.053。
  - LCv2:KL 0.024,Δrm_ab +0.115。
  - β 0.02 DDPO:KL 0.030,只有 +0.066。
  - 在相近的 KL 下 LC 拿到更多 reward。DESCRIPTIVE,因為 KL 不是被控制的變數。
- **120 epoch:**
  - LCv2:+0.202。DDPO(BL、L120、G2L):+0.127(LC:417-418)。
  - 三個 seed 配對的 LC − DDPO = +0.075(LC:368),p 0.11(LC:3)。NO-EFFECT/PRELIMINARY。
  - 最好的單一 run 是 LC1v2L,Δrm_ab +0.2413(LCK:24)。
- **λ 掃描(只有 seed 2):**λ 0.5 / 1 / 2 分別為 +0.065 / +0.108 / +0.119(LC:419)。PRELIMINARY。
- **機制 sanity(以「前半比後半大聲」為 reward,ep0 → 30)**(LC:58-60):
  - λ = 0:+0.34。
  - placebo:+0.21。
  - λ = 1:+2.15。
  - credit 必須對到自己的音訊才會有效果。CONFIRMED,但只是機制層級。
- **副作用:**
  - CC 的 PC 幾乎全為正,CC1 為 +0.296(LC:197)。
  - LC 長訓練後 PC 下降:LC1v2L −0.142(LC:351)。
  - 所有 run 的 CLAP 都小幅下降,約 −0.003 到 −0.010。
- **LC 的限制**(LC:430-436):
  - `*` 只反映生成時的變異。
  - rm_ab 是訓練 reward,其他評分器也不完全獨立。
  - SH 只有 3 個 seed。視窗大小沒有掃過，λ 只試了一個 seed。
  - LC0–LC2 用的是修正前的程式碼。

### 2.7 SSM 前置檢查(11/29,只做分析)
- **檢查 1 PASS(局部 reward 存在):**
  - 5 s 視窗下，片內 SD ÷ seed 間 SD = 0.79–0.90;2 s 視窗為 1.07–1.22(SSM:31)。
  - rm_ab 與 rm_dragon 的局部偏差相關 0.69–0.73(SSM:33)。
  - 局部偏差和響度的相關 0.48–0.56 / 0.69–0.75(SSM:35)。也就是說，局部 reward 有一部分只是響度。
- **檢查 2 FAIL:**用 raw cosine 估出的 Ŵ 幾乎是均勻的，CLAP 的 entropy 比 0.985(SSM:53)。
- **結論：**建議先做 LC,而不是 SSM(SSM:97-101)。

### 2.8 P1 小結

| 主張 | 標籤 |
|---|---|
| 不加 KL 的 DDPO 會漂移／崩潰(4/4 個 run 在 test 上變差) | CONFIRMED |
| β 0.04 DDPO 在 test553 上提升 rm_ab 與 rm_dragon(B、B1、G1–G4 共 6 個 run 全為正) | CONFIRMED(只限 RM 指標) |
| LC 優於 DDPO / TP / BC(5 個 seed,Holm < 0.05) | CONFIRMED(訓練 RM);跨 RM 為未校正 p 0.015 |
| 第二次置中(LC 對 CC)有用 | NO-EFFECT |
| LC 在 120 epoch 仍優於 DDPO | PRELIMINARY(p 0.11) |
| 真人偏好 | 未查到(早期沒有做) |

---

## 3. P2_TNFT:Temporal DiffusionNFT(ACE-Step 1.5 SFT、30 s、AIME RM)

### 3.1 動機與設定
- **為什麼轉向 NFT:**主線從 DDPO 改為 DiffusionNFT,把 LC 的時間 credit 移植到 NFT 的逐 frame 損失(TN:3-12)。
- **設定:**
  - ACE-Step 1.5 SFT + LoRA,30 s。latent 形狀 [1,750,64],每秒 25 frames(RS:5)。
  - G = 4。RM 為 AIME,輸出 1 Hz 分數，每秒取置中 5 s 視窗(TN:34-46)。
- **R0 主設定:**
  - lr 1e-5,LoRA r8/α8,c_ref 1e-4。
  - 每次更新 1 prompt × 4 首。採樣 50 步，訓練取 4 個 timestep,guidance 1(CFG-free)。
  - old-policy 衰減 min(0.001·step, 0.5),**沒有 adapter EMA**。
  - 640 首 = 160 次更新;2560 首 = 640 次更新(RP12:80-90;TN12:216-226)。

### 3.2 數學
- **Flow 與 NFT 損失**(MF:7-14;TN:50-98):
  - 前向過程：$x_t=(1-t)x_0+t\varepsilon$,$v=\varepsilon-x_0$。
  - 正負混合：$v^+=\beta v+(1-\beta)\mathrm{sg}(v_{\text{old}})$,$v^-=(1+\beta)\mathrm{sg}(v_{\text{old}})-\beta v$。
  - 逐 frame 誤差：$\ell^\pm_f=\mathrm{mean}_c(x^\pm_f-x_{0,f})^2/d^\pm$,其中 $d^\pm=\mathrm{sg}(\max(\mathrm{mean}|x^\pm-x_0|,10^{-5}))$。
  - 總損失：$L=\frac{a}{\beta}\,\mathrm{mean}[w_f\ell^+_f+(1-w_f)\ell^-_f]+c_{\text{ref}}\,\mathrm{mean}(v-v_{\text{ref}})^2$。
  - **參考項是 velocity MSE,不是 KL。**
- **Credit 權重:**
  - 全域 advantage:$A_g=(R_g-\bar R)/(s+10^{-4})$。
  - 轉成權重：$w=\mathrm{clip}(0.5+\mathrm{clip}(A,\pm a)/(2a),0,1)$,a = 5。
  - 時間版本：$A_{gk}=A_g+\lambda\ell_{gk}$(TN:50-98)。
- **各臂(TN:147-157;RP12:57-69):**
  - A0 = base。A1 = DDPO。A2 = LC-DDPO。
  - A3 = 標準 NFT(C0)。A4 = 直接相加。A5 = 片內置中。
  - **A6 = 雙重置中** $DC(X)=H_G X H_T$,是一個正交投影。
  - A7 = 片內置中 + 保持全域的投影。B1 = A7 + 時間打亂。A6_perm = A6 的局部項時間打亂。
  - A8 = 聯合投影。
  - 舊版 `direct` 與 `double_centered` 等價，權重差 1.2e-7(MF)。
- **命題(理論；標籤指的是理論是否被實驗支持):**
  - **命題 2/3:**局部項降低雜訊,λ = 1 已拿到約 94% 的降噪。NSR 在 λ 0 / 0.5 / 1 / 2 / 4.5 時為 1 / 0.104 / 0.059 / 0.045 / 0.043(TC11:209-226)。只在玩具模型上驗證，屬 DESCRIPTIVE。
  - **命題 4:**每秒共用的 credit 在 NFT/AWM 中是有偏的推力(TC11:228-239)。
  - **命題 8:**固定 λ 的偏差為 $\tfrac12(w\lambda)^2 g_l^\top(-H)^{-1}g_l$,所以建議 λ 退火(TC11:331-380)。實測退火無差異，見 §3.8。
  - **命題 9′:**成長率約為 γ|c̄|,與維度 d 無關(RP12:135-167)。
  - **命題 12:**A6 = P_A(A5),且 A8(A5) = A8(A6)(RP12:94-133)。

### 3.3 正確性與合成實驗(RS:5-13;TN:102-136)
- **固定 seed 的確定性：**stock sampling 重跑,latent 最大差為 0(RS:6)。
- **Analytic Gaussian flow,400 次更新的目標誤差(RS:9):**
  - standard 0.0461–0.0798。
  - temporal 0.0055–0.0084。
  - projected 0.0046–0.0085。
  - permuted 0.4677–0.6223。
  - DESCRIPTIVE(合成資料)。
- **工程失敗(FA:9;FA:7):**
  - jobs 1313–1315 因 activation checkpointing 失敗。
  - cfg7 pilot 用了 stock guidance 7,不能當 baseline。
- **注意：**`summary.json` 裡的 `gpu_hours` 其實只有訓練時間(FA:15)。

### 3.4 AIME pilot(40 次更新，1 個 seed,10 首 caption;TN:132-134)
三臂的 ΔRM 都 ≤ 0,屬 NO-EFFECT:
- Standard NFT:−0.00210。
- Global-preserving:−0.00526。
- Direct additive:−0.00347。

### 3.5 Phase A,640 首(12/11;原稱 held-out,**實為 development**;300 caption × 3 seeds)

| 比較 | ΔR | 各 seed | 95% t 區間(df 2) | win | 出處 |
|---|---|---|---|---|---|
| A6 − A0 | **+0.0387** | +0.037 / +0.028 / +0.051 | [+0.011, +0.067] | 0.75 | TC11:525 |
| A6 − A5 | +0.0313 | — | [+0.019, +0.044] | — | TC11:526 |
| A7 − A0 | +0.0103 | — | [−0.002, +0.022] | 0.67 | TC11:527 |
| A4 − A0 | +0.0093 | — | [−0.005, +0.023] | 0.63 | TC11:528 |
| A5 − A0 | +0.0073 | — | [−0.008, +0.023] | 0.59 | TC11:530 |
| A3 − A0 | +0.0048 | — | [+0.002, +0.008] | 0.63 | TC11:532 |
| A1 − A0 | +0.0001 | — | [−0.003, +0.003] | 0.49 | TC11:533 |
| A2 − A0 | +0.0001 | — | [−0.001, +0.001] | 0.51 | TC11:534 |

- **A0 在此集合上的絕對 R:未查到**(檔案只給差值)。
- **Audiobox(TC11:555-560):**
  - A6 − A0:PQ −0.002,PC +0.049,CE +0.025,CU +0.014。
  - A6 − A5:四軸都是 3/3 為正。
- **統計：**n = 3 時精確符號翻轉 p 的最小值是 0.25(TC11:20)。PRELIMINARY。
- **Bug 稽核 B5:**A1/A2 的 DDPO lr 寫死為 1e-5,只有官方 Flow-GRPO 3e-4 的 1/30(TC11:614-625)。A2 另有 λ 沒有生效的問題(B1/B2)。
  - **A1/A2 在 640 的「沒有動」不能當作 DDPO 的結論：**這部分比較 RETRACTED。

### 3.6 2560 首:Phase A/B(12/11–12/13)

**Development eval(300 prompts)與 validation(24 prompts)**

| 臂 | dev300 Δ vs base(各 seed) | 平均 | val24 Δ(s42 / s43 / s44) | 出處 |
|---|---|---|---|---|
| A3 | +0.302 / +0.248 / +0.237 / +0.222 / +0.288 / +0.243 / +0.185 | **+0.2464 [+0.2101, +0.2826]**,7/7,p 0.016 | +0.262 / +0.217 / +0.302 | TN12:103-124;RP12:207 |
| A6 | +0.288 / +0.268 / +0.358 / +0.263 / +0.274 / +0.279 / +0.250 | A6 − A3 **+0.0363 [−0.0073, +0.0798]**,5/7,p 0.078,Holm 0.156 | +0.323 / +0.279 / +0.348 | TN12:105-134;RP12:208 |
| A6_perm | A6 − A6_perm +0.128 / +0.166 / +0.077 / +0.144 | +0.1288 [+0.0688, +0.1889],4/4,p 0.125 | — | TN12:122 |
| A5 | −1.026(s42) | 崩潰 | −0.982 | RP12:209,226 |
| A7 | −1.027 / −1.077 / −1.103 | −1.069,崩潰 3/3 | −1.064 / −1.008 / −1.138 | RP12:210,225 |
| B1 | B1 − A3:−0.110 / −0.103 / −0.084 | −0.099 | +0.192 / +0.118 / +0.237 | RP12:211,224 |

- **A6 的時間分解(7 個 seed;TN12:119-125):**
  - 前 24 秒，A6 − A3:**−0.1658** [−0.1959, −0.1358],0/7。
  - 最後 6 秒，A6 − A3:**+0.8447** [+0.7357, +0.9536],7/7。
  - 前 24 秒，A6 − base:+0.0127 [−0.0163, +0.0417]。
- **檢定力：**約需 19 個 seed(TN12:136)。
- **學習曲線(TN12:144-147):**A6 − A3 在 640 / 1280 / 2560 為 +0.043 / +0.144 / +0.036(dev)。主體部分在 1280 → 2560 之間轉為落後；尾段在 +1.33 飽和(TN12:154)。
- **每 5 秒的絕對 R(3 seeds,0–4 … 25–29 s;RP12:239-242):**
  - base:+0.01 / +0.11 / +0.11 / +0.14 / +0.03 / **−1.59**
  - A3:+0.20 / +0.29 / +0.30 / +0.32 / +0.31 / −1.03
  - A6:+0.09 / +0.13 / +0.13 / +0.14 / +0.13 / **+0.03**
  - B1:+0.12 / +0.22 / +0.22 / +0.25 / +0.22 / −1.23
- **穩定性：**A5 的參考偏差 2.25,最大 3.26(RP12:257)。A6 的參考偏差約為 A3 的 10 倍(RP12:15-28)。
- **判讀：**
  - A3 對 base 在訓練 RM 上的提升是 CONFIRMED,但只在 dev 集。
  - A6 − A3 是 **NO-EFFECT**:整曲不顯著，增益全部來自最後 6 秒。
  - A5/A7 在 2560 崩潰:A7 是 CONFIRMED(3/3),A5 只有 1 個 seed,屬 DESCRIPTIVE。

### 3.7 尾段漏洞與 reward hacking(12/12–12/14)
- **RM 的尾段偏差:**
  - base 的最後 5 秒 R = −1.59(RP12:239)。
  - 加寬頻噪音到尾段,R 上升 +0.66 到 +1.25(ON13:11-26)。
  - 把 A6 在 27 s 硬切成靜音,R 為 −1.444(ON13:18)。
  - 擾動定位測試：clipping 的 AUROC 0.84,加噪音反而**升分**(AUROC 0.37)(TC11:579-594)。
- **A6 學到的是「不淡出」:**
  - 取消淡出的比例 92.5% / 87.5%,其他臂 ≤ 2.5%(RMR:20-22)。
  - 最後可聽聲音的時間：A6 為 29.95 / 29.96 s,base 為 27.03 / 26.51 s(TN12:441-447)。
- **重新生成音訊的獨立指標(40 prompts × s42/s45;BM:23-54):**

| 指標(Δ vs base) | A3 s42 / s45 | A6 s42 / s45 | 出處 |
|---|---|---|---|
| 訓練 RM 全曲 | +0.29 / +0.20 | +0.26 / +0.23 | BM:23 |
| RM 前 24 秒 | +0.21 / +0.12 | +0.03 / −0.06 | BM:24 |
| RM 最後 6 秒 | +0.62 / +0.53 | +1.18 / +1.41 | BM:25 |
| Audiobox PQ | **+0.17 / +0.13** | **−0.25 / −0.25** | BM:26 |
| MuQ 多樣性(絕對值；base 0.467 / 0.480) | 0.479 / 0.474 | **0.319 / 0.346**(A6 − A3 −0.160,p 0.0005) | BM:41-45 |
| FD-MERT 漂移 | 2.64 / 1.75 | 12.63 / 12.99 | BM:54 |

- **多個 seed 家族中，A6 − A3 的 PQ 都是負的：**
  - regen:−0.42 / −0.38(TN12:528-534)。
  - s46 panel:−0.477 [−0.711, −0.240](FAC:36-44)。
  - lr 4e-5:−0.33 [−0.51, −0.17](ATL:94)。
  - s42 panel 只有對 A0 的差:A6 − A0 為 −0.22(MB:85)。
- **判讀：**依操作定義屬 **reward hacking(CONFIRMED)**:RM 上升，獨立品質、多樣性與文字對齊下降(TN12:600-605)。

### 3.8 設定掃描與失敗
- **R2(對齊 Rubric 論文的設定:lr 3e-4,r32/α64,c_ref 1e-3,8×4,40 步):FAILED。**
  - A3 在第 12 輪被參考偏差守門中止。偏差 0.055,訓練 reward 峰值 +0.56,用了 1.39 GPU-h。
  - A6 在第 10 輪中止。偏差 0.139,訓練 reward 從 +0.40 掉到 −1.17,用了 1.16 GPU-h(TN12:186-199;LED:183-187)。
- **A8 pilot(s42,val24):**+0.058,同預算 A3 為 +0.008;bottom10 +0.145(TN12:84;LED:194-198)。PRELIMINARY,單 seed。
- **t16(每首 16 個訓練 timestep):**
  - 同樣首數時 A3 +0.032 / +0.037(t4:+0.008 / −0.003)。
  - 同樣計算量時只有 +0.009 / −0.004(RP12:90)。
  - DESCRIPTIVE。
- **old-policy type-2 衰減:**A3 +0.003 / +0.003,A6 +0.028 / +0.073,與 type-1 相同(RP12:278-283)。NO-EFFECT。
- **修正後 DDPO 的 lr 掃描(160 次更新，s42,val24):**
  - 1e-5:+0.002。
  - 1e-4:+0.021,KL 1.4e-4。
  - 3e-4:+0.031,KL 7.1e-4,clip 比例 4.8%(RP12:266-268)。
- **λ 退火與 switch(s50,dev24):**
  - 退火 2560 的 R −0.012,對固定 A6 為 −0.006 [−0.063, +0.051](ATL:28,46)。NO-EFFECT。
  - switch(160 次更新後設 λ = 0):對 A3 −0.035 [−0.051, −0.021],主體增益消失(ATL:29,47)。
  - Local Phase II 的合成資料顯示 λ 下限 0.25/0.5 能保住增益(LP2:327-329),但真實 run 沒有重現。
- **NFT 的 LR 掃描(640 首，s42):**
  - lr 4e-5:A6 − A3 的 R +0.026 n.s.,但 PQ −0.33 [−0.51, −0.17],尾段靜音 −1.25 s(ATL:38,94;RET:22)。
  - lr 2.5e-6:模型幾乎沒動，R −0.226 / −0.225(ATL:32;RET:23)。

### 3.9 12/13–12/14 診斷
- **尾段權重(Local Phase II):**
  - 在聚合方式中，尾段權重 0.25 排第一(LP2:247-261)。
  - W1′ 估出的最佳尾段權重是 0.18–0.28(LP2:388)。
  - 尾段權重 0.25 與 PQ 的 Spearman 為 0.53 / 0.33,一般平均為 0.50 / 0.25(ON13:54-55)。
  - DESCRIPTIVE。
- **真實梯度 Gram 診斷：**
  - D1(n = 6)高估了 snr,一個數量級，已部分 RETRACTED(D1X:44)。
  - D1-ext(n = 38)中,P4 與 P8 方向相反、不成立(D1X:23,27)。snr 隨 λ 單調上升：0.005 / 0.012 / 0.022 / 0.036(D1X:25)。
  - D1b:PQ 與 RM 的尾段 cosine 0.992(D1B:6)。同 prompt 內的 MuQ 多樣性 0.388 → 0.292(D1B:13)。
- **固定狀態量測(19 個配對 seed):**
  - A6/A3 的參考偏差比值 9.72 [8.70, 10.89](MEAS:16)。
  - 多出來的偏離有 78% 落在最後 5 秒(MEAS:3,22)。
  - T5 尾段占比:A6 0.735,A3 0.346(PROF:43-44)。
  - CONFIRMED,但這是機制量測，不是品質量測。
- **R0-body 2×2 因子實驗(s46,dev24;把尾段每秒 reward 換成主體平均;RMR:6):**

| 格 | PQ | CE | CU | PC | RM | 出處 |
|---|---|---|---|---|---|---|
| A0 | 7.60 | 6.97 | 7.64 | — | −0.238 | MB:13 |
| A3 | 7.612 | 7.117 | 7.714 | 5.479 | +0.084 | FAC:25 |
| A6 | 7.134 | 6.227 | 6.847 | 5.852 | −0.030 | FAC:26 |
| R0A3 | 7.652 | 6.980 | 7.684 | 5.272 | −0.109 | FAC:27 |
| **R0A6** | **7.698** | 7.057 | 7.770 | 5.249 | +0.174 | FAC:28 |

  - R0A6 − A6 的 PQ +0.564 [+0.291, +0.827]。交互作用 I(PQ) = +0.523 [+0.301, +0.751]。
  - R0A6 − A3 的 PQ +0.087 [−0.038, +0.227],n.s.(FAC:36-44)。
  - **PRELIMINARY:**只有單 seed,需要 s42 才能正式驗收，該項 PENDING。
- **T3 偏差匹配(s46):**
  - DMA6(降 lr,預註冊值 6.3e-6,T3P:83)對 A3 的 PQ −0.081 [−0.126, −0.036](T3:23-32)。它恢復了 A6 約 83% 的 PQ 損失。
  - PDA6 的偏差匹配失敗(0.32ε)。
  - 判定為「不確定」(T3:3-9,23-32)。PRELIMINARY。
- **同一 panel 上的 DDPO vs NFT(s42 家族，24 prompts,絕對值;MB:35-42):**

| 臂 | PQ | CE | CU | MuQ | CLAP-m | RM | 多樣性 |
|---|---|---|---|---|---|---|---|
| A0 | 7.48 | 6.83 | 7.39 | 0.212 | 0.490 | −0.225 | 0.470 |
| NFT A3 2560 | 7.38 | 7.09 | 7.46 | 0.229 | 0.500 | +0.038 | 0.508 |
| NFT A6 2560 | 7.26 | 6.72 | 7.07 | 0.146 | 0.453 | +0.099 | 0.325 |
| **DDPO lr 3e-4,2560** | **7.66** | 7.22 | 7.65 | 0.227 | 0.496 | −0.030 | 0.494 |
| DDPO lr 6e-4,1280 | 7.72 | 7.18 | 7.63 | 0.177 | 0.470 | −0.018 | 0.395 |

  - DDPO lr 3e-4 − A0 的 PQ +0.18 [+0.04, +0.32](MB:86)。A1 − A3 的 PQ +0.28(ATL:82-94)。
  - DDPO 的偏離在時間上是均勻的,T5 0.17(PROF:28)。
  - PRELIMINARY:單 seed、24 prompts。
  - **跨 seed 家族(s42 對 s46)不可比，因為生成 seed 不同(MB:66)。**

### 3.10 P2 小結

| 主張 | 標籤 |
|---|---|
| A6 在 640 首提升訓練 RM(+0.0387,3/3) | PRELIMINARY(dev 集,p 最小只到 0.25) |
| A6 − A3 在 2560 首整曲 | NO-EFFECT(p 0.078,Holm 0.156) |
| A6 的增益來自尾段，獨立品質下降(reward hacking) | CONFIRMED |
| A5/A7 在 2560 崩潰 | CONFIRMED(A7 3/3) |
| 早期 A1/A2 DDPO「不動」 | RETRACTED(lr bug B5) |
| R2(Rubric 設定) | FAILED(兩臂都中止) |
| R0-body 修復 A6 的 PQ | PRELIMINARY(單 seed;s42 PENDING) |
| 修正後 DDPO lr 3e-4 的 PQ 優於 A0 | PRELIMINARY(單 seed) |
| λ 退火 / switch / type-2 衰減 | NO-EFFECT |
| 真人盲聽 | 未查到結果(只準備了素材，TN12:584-596) |

---

## 4. 未查到、空白與矛盾

1. **SCHEMA 寫 P1 是 30 s,來源是 10 s**(ORR:47;TSR:21)。
2. **rm_ab 的準確率出處:**報告用 0.703(emb_sooff),實際部署的是 emb_soon_s0(0.6988)(RD:313;ORR:20-21)。
3. **12/11 的「held-out」已重新歸類為 development**(TN12:7-13)。凍結確認集 301–600 從未使用。
4. **P1 各 adapter 的絕對指標值未查到，只有 Δ。**base 的絕對值用 16 seeds,配對比較用 4 seeds,因此不能自行相加。P2 Phase A 的 A0 絕對 R 也未查到。
5. **長配對 s43/s44 的 PQ −0.30 / −0.18:**減數是哪一臂沒有寫明(MB:47),panel 大小也未查到。
6. **未查到的項目:**
   - P1 的 cfg。
   - P1 部分 LC run 的 GPU。
   - MusicPrefs 非平手配對的數量。
   - Audiobox zero-shot 準確率。
   - DMA6 在 s46 實際使用的 lr(只有預註冊值 6.3e-6,T3P:83)。
7. **total_rollouts 是推算值:**P1 的 total_rollouts 依 epochs × prompts × G 推算，表中標為 derived。例外是 B 的 3840,它直接出現在 val 表。
8. **早期階段完全沒有 FAD、KL-PaSST、M3、真人盲聽數據。**
