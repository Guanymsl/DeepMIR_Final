# 獨立審查：inventory_20261222 交付物

**結果:27 個 finding(high 4 / medium 13 / low 10),另有 style 清單 8 項。**

數字層面大多正確:G1–G4 主表、GPU 排程表、Q7 的 GPU-h 都用腳本重算過，沒有找到錯誤。問題集中在**結論層**:
- 衍生的「同一條線」是挑過的臂，用全部臂就不成立。
- P3E u100 的「品質沒有變差」只看點估計，不符合文件自己的 GQ 規則。
- Phase 3 u50 被寫成「否證」,與預註冊結果矛盾。

審查者是獨立 subagent,沒有參與撰寫。全程唯讀，沒有連線任何遠端機器，這個檔案是唯一新建的檔案。

縮寫:
- `SUM` = `build/FINAL_RESULTS_SUMMARY.md`
- `REP` = `build/COMPLETE_RESEARCH_REPORT.md`
- `PLAN` = `build/RESEARCH_CONVERGENCE_PLAN.md`
- `GPU` = `build/GPU_STATUS_AND_ETA.md`
- `CSV` = `build/ALL_EXPERIMENTS.csv`
- `MVB` = `build/report_latest/tables/master_vs_base.csv`
- `MLR` = `build/report_latest/tables/matched_lr.csv`
- `XG` = `build/report_latest/tables/cross_gpu.csv`
- `P3T` = `final_project/research_data_20261221/phase3/tables/`
- `P3E-PR` = `expr4_phase3_wt/expr4/phase3/docs/P3E_PREREG.md`
- `P3-PR` = `expr4_phase3_wt/expr4/phase3/docs/PHASE3_PREREG.md`
- `AUD` = `expr4_phase3_wt/expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md`

---

## HIGH(數字或結論錯誤)

### H1:「NFT 落在同一條線 ΔFAD ≈ 2.4–2.9 × ΔM3」是挑選後的結果，連同推論都不成立
- **位置:**
  - SUM:202(「只列 ΔM3 > 0 的臂」)
  - SUM:228–232(讀法)
  - SUM:367(Q6「c .3 → 3 都在 2.4–2.9 附近」)
  - REP:94(「NFT 各臂 ΔFAD ≈ 2.4–2.9 × ΔM3」)
  - PLAN:109
- **哪裡錯:** `build/tradeoff.py` 讀的是手寫的 20 個 key,不是「所有 ΔM3 > 0 的臂」。MVB 中 ΔM3 > 0、但沒有列出來的臂:

  | 臂 | ΔM3 | ΔFAD [CI] | GQ | 來源 |
  |---|---|---|---|---|
  | q4_lw_s43 | +0.351 | −0.216 [−0.787, +0.321] | FAIL | MVB:23 |
  | q4_ls_s43 | +0.188 | −0.094 | FAIL | MVB:24 |
  | q4_lw_s44 | +0.154 | −0.119 | NONINF | MVB:25 |
  | q4_ls_s44 | +0.085 | −0.136 | NONINF | MVB:26 |
  | ar_prop_s43 | — | +0.996 | — | MVB:34 |
  | ar_prop_s44 | — | +0.630 | — | MVB:35 |
  | c1_70_s44 | — | −0.214 | NONINF | MVB:20 |
  | u600_c3_70 | — | +0.294 | NONINF | MVB:46 |

  ar_prop_s43 的比值是 1.99,ar_prop_s44 是 1.05,c1_70_s44 是 −1.39。

  即使只看表內已列出的臂，2.4–2.9 的區間也不成立:
  - c1_90_s43:0.97
  - c1_90_s44:−1.59
  - q4_lw_s42:1.85
  - u600_c3_90:3.88
  - dose_3:5.39(SUM:367 說 c=3 也在 2.4–2.9 內)
- **連帶錯誤:**
  - SUM:232「唯一 NONINF 的 c=3」不對。同一張表裡 c1_90_s44 和 ar_pi_s42 也是 NONINF。
  - SUM:231「沒有找到『M3 上升、FAD 不變』的點」不對。c1_90_s44(+0.139 / −0.221,NONINF)和 q4 低 LR 的 s43 / s44 都是這種點。REP:116 自己也列了 4e-5 弱參考 +0.351(NONINF)。
- **正確說法:** s42 的強烈漂移臂(dose_03 / 06、ar_prop_s42、u600_c1、nft_s44)大約在 2.4–2.9。低 LR 和 c=1 的 s43 / s44 有 M3 上升、FAD 點估計下降的臂，但 FAD CI 都包含 0,而且多半是 dev 單點。

### H2:REP:15 把 R0(只用 M3)的 +0.121 算進「合成 reward」的範圍
- **位置:** REP:15,上一句是「合成 reward(M3+Audiobox)… ΔM3 +0.098 到 +0.121」。
- **正確值:** 合成 reward 的 s42 VAL20 raw u100 是:
  - R1:ΔM3 +0.098
  - R2:ΔM3 +0.086

  +0.121 是 R0(z(M3))的值。來源:`build/p3e_ck_s42.json`(用 `build/p3e_val_table.py` 重算，和 SUM G4 一致)。

### H3:「FAD / CLAP / KL 都沒有變差」只看點估計，不符合文件自己的 GQ 規則
- **位置:**
  - SUM:9(「FAD 與 KL 都沒有變差」)
  - REP:15
  - REP:197
- **哪裡錯:** GQ 不劣規則(SUM §0)要求 ΔCLAP 的 CI 下界 ≥ −0.01、ΔKL 的 CI 上界 ≤ +0.05。同一份 VAL20 表(SUM G4 / REP §5,來源 `build/p3e_ck_s42.json`)的數字:
  - R0 raw u100 的 ΔCLAP CI 下界 −0.0115 < −0.01
  - ΔKL-PaSST 的 CI 上界:R0 +0.294、R1 +0.158、R2 +0.187,三個都 > +0.05
  - FAD 只有 19 個 prompt、沒有 CI;Base 自己的 FAD CI 是 [7.89, 15.59]
- **正確說法:** 點估計沒有變差，但還沒有證明不劣。這是最佳候選的主要論點，嚴重度列 high。

### H4:Phase 3 u50 標成「否證 / NO-EFFECT」,與預註冊結果矛盾
- **位置:**
  - SUM:366(Q6「EMA u50 足以產生可測改善 → 否證」)
  - REP:149(「NO-EFFECT(預測中)」)
- **來源顯示的事實:**
  - R0 EMA u50 s42 在 test100 是 **GQ PASS**(P3T/table05_paired_deltas.md:48–59)。KL-PaSST −0.008 [−0.015, −0.001],AB z +0.009 [+0.001, +0.018],FAD 0.00 [−0.04, 0.04]。CSV:389 也記為 GQ PASS。
  - 依 A4 規則判為 replicated 的效果(`P3T/p3_three_seed_headline.md` 第 2–50 行):
    - R0 EMA 的 z_AB、KL-PaSST
    - R0 / R2 raw 的 M3
    - raw 的 FAD 變差，同樣判為 replicated
- **正確說法:** 效果可量測、有預註冊複製，但量級可以忽略(ΔM3 約 0.005)。SUM 全文都沒提到 R0 s42 test 的 GQ PASS。

---

## MEDIUM(誤導或缺漏)

### M1:s42 的 DDPO 代表只用 R04,β .04 因此被寫成「正負不一 / 隨 seed 翻轉」
- **位置:** SUM:287(第 6 點)、SUM:12、SUM:233(「隨 seed 翻轉」)
- **哪裡錯:** 同設定的 s42 還有兩個結果:
  - R02(5070 Ti 訓練):+0.072 [+0.032, +0.113](XG:30)
  - 正式 Expr4 a1 s42,也就是 test100 的 B1 checkpoint:+0.032(MLR:10)

  用其中任何一個代替 R04,β .04 五個 seed 的 ΔM3 都 ≥ 0。另外:
  - R04 在 AUD 被列為「R04 例外」,也被排除在 B3 診斷之外。
  - S3:420 有列出 R04 和 R02 兩者。
- **改法:** 至少註明 s42 有三個結果(−0.177 / +0.072 / +0.032)。XG:31 顯示 DDPO 的訓練 DiD 是 M3 −0.249 [−0.357, −0.150],R04 本身可能是卡別或混沌造成的離群值。

### M2:Q2 自相矛盾，SNR 機制寫成定論
- **位置:** SUM:267(「『步長太小』與『只是 KL 太強』都已被否證」)
- **矛盾的地方:**
  - SUM:298–300 說 KL 的貢獻要等 XM / REG 臂，「還不能分開歸因」。
  - S3:836 說 KL 強度這個維度「未定」。
  - 「否證 KL 太強」唯一的證據是 T13(β = 0 會崩縮)。T13 是 legacy runtime、LR 6e-4、單 seed,只能說明拿掉 KL 會崩，不能說明 KL 強度不是主因。
- **其他問題:**
  - SUM:276 自己承認沒有量測 SNR,但回答句把 SNR 當成結論。
  - legacy T14(16 timesteps)在 dev 是 ΔM3 +0.064 [+0.017, +0.111](legacy_ext_vs_base.csv,leg_T14),和「每輪 4 個 timestep 訊號太弱」的機制有關，文中沒有討論。

### M3:「原版 NFT 梯度範數 0.20–0.31」只挑了 s42 塌縮的 run
- **位置:** SUM:274
- **來源值:**
  - 0.2818 / 0.1997 / 0.305 只是 s42 的 1686、rep2、rep3。
  - 同表的 s43 / s44 是 0.026 / 0.025,c=1 是 0.010–0.013(MLR)。
  - AUD A2 給第 151–200 輪的值是 .024–.068。
- **影響:** 「DDPO 比 NFT 小 2–3 個數量級」被誇大。用代表性的值大約只差 1 個數量級。

### M4:劑量曲線的最弱端與單 seed FAD 門檻
- **位置:** SUM:257(「最弱的一端…連 M3 本身都下降了」)
- **哪裡錯:**
  - 最弱端只靠 nft_1686(−0.548,MLR:21)。同設定重跑是 +0.249 / +0.056(MLR:22–23),s43 / s44 是 +1.170 / +1.094(MLR:24–25)。
  - SUM:37 自己規定「單 seed 差異 < 4.4 FAD 時不當作方法效果」,但 Q1 / Q6 又拿約 1 FAD 的單 seed 差異當證據(例如 T43 vs formal、dose 間的差)。
- **正確說法:** 最弱端 M3 的方向不穩定(3 次重跑裡 1 次為負)。

### M5:三份文件對最佳候選的說法不一致，也偏離 Phase 3 的主 checkpoint 慣例
- **說法不一致:**
  - SUM:7–10 說最佳候選是「P3E raw u100」,以 R0 的數字開頭，並暗示 u100 會進 test100。
  - PLAN:15 / PLAN:27 說最佳候選是 **R1 raw u200**。
  - PLAN:25 說 raw u100 永遠不會進 test。
- **偏離慣例:**
  - P3-PR:102、P3-PR:111 規定 EMA 是 primary,raw 是「Also reported」(P3-PR:119)。
  - P3E-PR §7 先列 EMA,沒有改 PHASE3 的這條規則。
  - 把 raw 當 headline 是偏離預註冊，應該標「需使用者決定 / deviation」,目前三份文件都沒有標。

### M6:Q5「瓶頸是更新數」和 Q6「拉長訓練已否證」互相拉扯，也混用了不同資料集
- **位置:** SUM:355、REP:120 vs SUM:363、PLAN:97
- **哪裡錯:**
  - SUM:363 說 600 輪「否證」,PLAN:97 說「600 輪全部 FAIL」。但 u600_c3_70 是 NONINF(MVB:46),而且 600 輪臂都只有 dev 結果，沒有 test。
  - SUM:352–353 把 VAL20 的 u75 / u100(5070 Ti,20 個 prompt)和 test100 的 u50 直接放在一起比，這是兩個不同的評估集。
- **改法:** 兩個結論都要加範圍(「在 c=1 / c=3、單 seed、dev」),並說明兩者並不衝突的條件。

### M7:容量測試被寫成「單 seed」
- **位置:** SUM:350、SUM:392(Q7 #5)、PLAN:99
- **來源:** GPU 排程裡有 r32a64g 的 s42 / s43 / s44 三個 seed(5070 Ti 佇列 #11 / #29 / #48),s43 / s44 以 s42 PASS 為條件(GPU §4 約第 215 行)。
- **正確說法:** 規劃是 3 seed,條件式執行。

### M8:PLAN 內部對人評音檔的說法矛盾
- **位置:** PLAN:82 vs PLAN:60、PLAN:63
- **矛盾:**
  - PLAN:82 說人評音檔的 GPU 成本是「0(音檔已生成)」。
  - PLAN:63 說要新增生成項目(需使用者決定),或在「prompt 重疊」時重用 CK 驗證音檔。
  - CK 音檔是 VAL20,但 PLAN:60 要求用公開的 D100 dev prompt。
- **改法:** 三處要統一。成本不是 0,或至少要先確認 prompt 是否重疊。

### M9:PLAN 的 24 h 和 72 h 部分缺少必要欄位
- **位置:** PLAN 的 24 h 段、72 h 表
- **缺的欄位:** 使用者要求每項都有 GPU 成本、成功標準、停止條件。只有 48 h 表齊全。
  - 24 h 項目沒有逐項列出成本和停止條件。
  - 72 h 表只有「決定 / 理由」兩欄。

### M10:「GPU 型號差異 → 否證」說過頭了
- **位置:** SUM:364、S3:846
- **XG 裡顯著的 DiD:**
  - DDPO R04 / R02 訓練：M3 −0.249 [−0.357, −0.150](XG:31)
  - 正式 NFT 3 次平均:FAD +0.928 [+0.324, +1.537](XG:7)
  - R03 / R01:FAD −0.740 [−1.381, −0.156](XG:4)
  - 只做推論的 A1 DDPO:FAD +0.101 [+0.010, +0.187](XG:37,CI 不含 0,不是「≈ 0」)
  - AR-pi s44:M3 DiD +0.103
- **正確說法:** 推論層面的差異很小(但 FAD 仍顯著)。訓練層面有可量測的卡別 / 混沌差異，無法和 seed 噪音分開。

### M11:null 結果被貼上「否證」,單 seed 結果被標 CONFIRMED
- **否證用在 null 結果上:**
  - SUM:368:分層 TS − ctrl 是 ΔFAD +1.30 [−0.45, +3.52],不顯著，而且單 seed。T43 是 legacy runtime。這樣只能寫「不支持 / 無證據」。
  - SUM:366 同樣問題(見 H4)。
- **CONFIRMED 用在單 seed 上:** REP §0.3 定義 CONFIRMED = 多 seed,但下列都是單 seed:
  - REP:136(B3 test,單 seed)
  - REP:138(Rubric / official-like,單 seed)
  - REP:141(study10s,dev)
  - SUM G5:195

### M12:CSV 的 valsel 列 total_rollouts 錯誤
- **位置:** CSV:398–406(valsel EMA u10–u40)
- **哪裡錯:** total_rollouts 一律寫 800。
- **正確值:** 每次更新 16 個 rollouts × 更新數:u10 → 160、u20 → 320、u25 → 400、u30 → 480、u40 → 640(P3T/table01 的 4 × 4 / 更新)。

### M13:CSV 總表沒有「人評 n」欄
- **位置:** CSV 標頭
- **哪裡缺:** 使用者要求總表要有人評 n。目前只用另外的 HUM_* 列加 eval_n 表示，訓練列無法直接看出人評 n。
- **其他:** SUM G1 有「真人有效 n」欄，但值有問題(見 L7)。

---

## LOW(措辭 / 小錯)

- **L1:** SUM:365「對齊名目 LR」用的是 NFT 6e-4 對 DDPO 1e-4,其實沒有對齊。對齊的配對在 `matched_lr_cross_method.csv`:
  - 1e-4:DDPO − NFT 弱參考，M3 +0.556
  - 6e-4:NFT − R04,M3 −2.612

  結論不變。
- **L2:** v1 最好的 CLAP 是 0.1758(c=1 s44),不是 0.175(SUM:312、REP:106;來源 backbone_v1_vs_15.csv)。
- **L3:** 「約萬分之一 / ≤ .016 %」(REP:97)和來源不一致。來源是中位數比值 1.55e-4(約 1/6450),不是上界，「≤」用錯了。
- **L4:** GPU:4 寫 13:50,同檔的表格和 PLAN 都寫 12-23 13:49。
- **L5:** 路徑錯誤。GPU:308 的 `data/state_dump2.json`、`data/eta_v2.json` 和 SUM:172 的 `data/p3e_ck_s42.json`,實際都在 `build/` 下。
- **L6:** 有隱私風險。GPU §8 叫讀者執行 `build/dump_state.sh`。build/ 裡的 `dump_state.sh`、`extract_cfg.sh`、`p3e_ck.sh` 寫死了叢集帳號(`<account>`)的 home 和 shared 路徑。如果整個 build/ 對外分享，帳號名會外流。交付的 5 個檔案本身是乾淨的。
- **L7:** SUM G1 的「真人有效 n」不準:
  - R1 EMA s42 寫 0,但 R1 EMA u50 有放進 pick2,只是資料還沒分析。
  - B0 / B1 / B2 也在 pick1(1 人完成、未分析)。

  應該寫「未查到 / 未分析」,不要寫 0。
- **L8:** CSV 格式問題:
  - CSV:334 缺 lr 6e-4 和 c_ref 1。
  - CSV:340 的 ref_type 是「KL beta」,variant 卻是「constant MSE c 4.428e-3」。
  - status 的值(例如「PENDING (not_started (gate not_started))」)不符合 SCHEMA 的 enum。
  - eval_set 名稱不一致(「test100」和長名稱混用)。
- **L9:** CSV:198 的 P4 CI(FAD [+4.07, +7.18])和 P3T/table05 的 [4.15, 7.07] 是不同次 bootstrap,但備註說「同一批」。
- **L10:** REP 和 SUM 的標籤不一致:同一件事一處寫「已否證」、另一處寫「不支持」,例如 AR、「只加大 c」。

## Style(看起來怪，但說不出會怎麼壞)

- REP:79「尚無 hacking 跡象」,但同一列 centroid 仍下降 −57 / −42 Hz(R0 −80)。
- REP:82「單一 RM 加上弱煞車，**必定**會找到漏洞」,證據不足以支持「必定」。
- Q1 第 3 點把 CE 列在「全面變差」,但 CE 不顯著(CI [−0.597, 0.233])。B2 在 test 上的 M3 上升也不顯著([−0.004, 0.640])。
- PLAN 建議 `touch after10/HOLD`,這會暫停整個 controller,不只單一項目。這屬於排程變更，應該標「需使用者決定」(PLAN 有提但不明顯)。
- PLAN 用 VAL20 的「FAD 不上升超過 +0.5」當條件，在 n = 19 下這個門檻沒有統計意義。
- SUM:37 的 4.4 FAD 門檻只來自一組 s42 重跑(18.0 / 13.6 / 14.6),套用到所有臂太粗。
- SUM Q2 第 10 點只引 s43 600 輪。s44 600 輪(ΔM3 −0.170、ΔFAD +1.164,MVB:53)方向一致，可以一併列出來加強論點。
- 「CONFIRMED / 否證 / 不支持 / NO-EFFECT」四套標籤混用，建議統一成一張對照表。

---

## PASS(檢查過、沒問題)

- **SUM G1(SUM:48–69):** 所有 M3 / CE / PQ / CLAP / FAD / KL / centroid 和 P3T table04 / table04c 逐格一致，設定欄和 table01 一致。
- **SUM G2(SUM:77–111):**
  - 絕對值、Δ[CI]、GQ、卡別、seed、輪數，和 absolute_metrics.csv / MVB 逐格一致(腳本比對)。
  - 600 輪 DDPO s43 / s44、T11–T13、DDPO LR 掃描也一致。
- **SUM G3:** 和 backbone_v1_vs_15.csv 一致。
- **SUM G4 / REP §5:** 用 `build/p3e_val_table.py` 重跑，輸出完全相同。
- **B3 vs B0 test(P3T/table05):** +0.21 / +0.28 / +0.13 / CLAP +0.007 / FAD +0.46 [0.14, 0.73] / KL +0.02 / GQ FAIL,全部一致。
- **其他抽查過的數字:**
  - Q6 的合併值
  - Q1 的 X05 +0.304 [+0.217, +0.397]、X06 BoN、tilt −24.0、Q4 交互作用 +10.8 / +4.4 / +2.9、RSF +19.3
  - 漂移 .0316 / .0234 / .0130、DDPO .0029–.0034
  - G5 的 P0–P4 數字(和 S1 / S2 對照):0.6231 / 0.7030 / 0.7238、+0.063 / .038、+0.0387、+0.2464、A6 − A3 +0.0363、R0A6 PQ +0.564、u640 +0.680 / +0.324 / +0.645 / −0.039、BoN +0.548
- **GPU 排程表:**
  - 132 列的開始 / 結束 / 時長 / 優先序和 `build/eta_v2.json` 完全一致(0 處不符)。
  - 情境總量一致:36.2 / 28.4 GPU-h,結束 12-23 13:49 / 06:06,low 54.1,high 91.6,gates closed 43.1。
  - controller 計數和 `build/state_dump2.json` 一致:551 項;PASS 348 / FAIL 26 / REVIEW 4 / ATTEMPT 4 / 未開始 169。
  - **已消耗 5090 88.1 h、5070 Ti 29.8 h:** 用 state_dump2 的 started → updated 時間重算，一致(190 / 104 項)。
- **GPU 需求覆蓋:** 兩張卡分開列，有執行中的 %、佇列順序、條件項、預估起訖、剩餘 GPU-h、整體完工時間、失敗與待人工處理項，用台灣時間，實際紀錄和預估有區分。
- **Q7 GPU-h:** P3E 24.6、v1 DDPO 2.0、XM 3.5、Rubric port 8.0、REG 6.9、AR2 4.6、RSF 11.4、RSL 4.0,PLAN 的 4.5 / 9.1 / 2.5 / 5.8,全部重算一致。
- **排程變更規則:** 沒有擅自停止實驗或改排程，變更項都標了「需使用者決定」。PLAN 寫的 s45 / s46 要在解封前決定，和 P3E-PR §10 一致。
- **PLAN 48 h 表:** 有成本、最佳候選、成功標準、停止條件，成功標準不是只看 reward。
- **人評描述:** 和 S4 一致(最多 1 人、每對 4 題、Holm p = 1、pair1 NFT 3/4)。
- **隱私:**
  - 5 個交付物沒有帳號名、home 路徑、主機全名、email 或人名。
  - grep 到的「David」是誤判(Bradley–Terry–Davidson)。
  - 只出現 ws2 / ws3 這類短別名。
- **CSV:**
  - 標頭符合 SCHEMA,沒有重複 ID。
  - 抽查 15 列，除了 M12、L8、L9 以外都和來源一致。抽查的列是 334、256、231、340、402、419、422、91、41、139、122、164、158、198、446。
- **REP 的方向章節:** 抽查 S2 / S4,動機、數學、設計、對照、結果、意義、限制、結論都有。

## 未驗證

- 「9 個 gate NOT_QUALIFIED」:我只數到 8 個 gate FAIL,第 9 個可能是 t22_eval_a3_u160。
- KL τ = 31 輪、平台 .0019、0.229 η、EMA / raw 比值 0.207–0.238。
- legacy T45 / T10 的數字(只確認了 T14 和 T11–T13)。
- S1 / S3 方向章節是否每章都有 8 個要素(只抽查 S2 / S4)。
- `REPORT_ASSETS.md` 寫 gate P2_LR_rep_gate_nft_lr6e4_weak 是 PASS,但 state_dump2 記為 FAIL。MLR:27–28 又顯示 s43 / s44 複製 run 有結果(−4.353 / +0.207)。這不在交付物裡，沒有追查。
- CSV 訓練列有不少空的設定欄(lr 空 37 列、ema 空 85 列、total_rollouts 空 49 列),沒有逐列判斷是否合理。
