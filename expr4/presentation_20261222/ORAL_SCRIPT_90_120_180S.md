# 口頭報告稿：RL fine-tuning 部分（90 / 120 / 180 秒三版）

> **版本：** 12/21 第一版，數字快照同 [PRESENTATION_HANDOFF_20261221.md](PRESENTATION_HANDOFF_20261221.md)；18:00 凍結版若有不同，以凍結版為準。
> **18:00 快照 = commit `496c7c2`。** s44 與三 seed 彙整是之後追加的，標「18:00 快照後追加(s44 正式 test 12/21 18:18 完成)」。
> **建議：** 先練 **B（120 秒）**。組內時間被壓縮時改用 A，多給時間時改用 C。
>
> **圖檔路徑**（相對於課程資料夾 `深度學習於音樂分析及生成/`）：
> - `F/` = `tmp/report_latest_20261221_0531/figures/`：最新建置，本機檔。
> - GitHub 上的同名舊版在 `expr4_phase2_wt/notes/expr4_phase2_report/assets/figures/`（12/20 建置；`i_matched_lr.png` 舊版缺 25o 新格）。
> - 18:00 凍結版出來後，換成凍結版的同名圖。
>
> **計時方式：** 秒數是用以下速度估的，正式講之前請自己用碼表實測一次：
> - 中文：每秒約 3.5 字（報告語速）；
> - 英文術語：一個詞約 0.45 秒；
> - 數字：一個約 0.6 秒；
> - 句間停頓：約 0.4 秒。
>
> 講得較快（每秒約 4.5 字）時，各版會短約 20%，請放慢語速或在換頁時停一下，不要臨時加內容。

**三版共用的故事線：**
1. DDPO 與 DiffusionNFT 如何用 M3 微調 ACE-Step；
2. reward 與音樂品質有落差；
3. 控制實驗診斷原因；
4. regularization 與 reward ensemble 的改善嘗試；
5. 最新結果、限制與未來方向。

---

## 版本 A：90 秒（3 張投影片）

### A1｜M3 看似上升，品質確定變差（29 秒）

- **核心訊息：** 用 M3 微調後，NFT 的 M3 點估計上升（單 seed，CI 跨 0），確定的是三項獨立品質指標一起變差；DDPO 只有 CLAP 小幅下降。
- **圖：** `expr4_phase2_wt/expr4/results/figure2_objective.png`（Expr4 test set 的 CLAP / FAD / KL-PaSST 長條圖）。旁邊放一行數字。
- **必要數字：**
  - NFT 驗證集 M3 −0.92 → −0.25（點估計，20 首；第 0→200 輪 +0.677 [−0.017, +1.29]，CI 跨 0）；
  - test 對 Base：ΔFAD +5.89 [4.07, 7.18]、ΔCLAP −0.11、ΔKL-PaSST +0.52；
  - DDPO：ΔCLAP −0.018 [−0.029, −0.007]（小幅但顯著），M3、FAD 幾乎沒動。
- **圖註（小字）：** s42、事先固定第 200 輪、test 100 首；M3 只在 20 個驗證 prompt 上量。
- **口頭稿：**
  > 我負責 RL fine-tuning。我們用組上的 reward model M3，以 LoRA 微調 ACE-Step 1.5，比較 DDPO 和 DiffusionNFT。原始實驗中，NFT 的 M3 平均從負 0.92 升到負 0.25，但信賴區間跨 0；確定的是 CLAP、FAD、KL-PaSST 三項顯著變差，FAD 增加 5.9。DDPO 只有 CLAP 小幅下降。
- **英文術語：** reward model、LoRA、fine-tuning、DDPO、DiffusionNFT、CLAP、FAD、KL-PaSST。

### A2｜不只是 reward hacking（35 秒）

- **核心訊息：** 退化有三個成分：
  - reward 偏差；
  - optimization collapse；
  - reference 太弱：在 LR × reference 的 2×2 中，退化集中在高 LR × 弱 reference 那一格。
- **圖：** `F/e_b3_gradients.png`（B3 梯度比）。時間允許時，右邊加 `F/f_q4_interaction.png`，只放 FAD 那一列。
- **必要數字：**
  - 低通濾波讓 M3 加分（來源交互 +0.30）；
  - s42 七次訓練（含原始，另 6 次重跑）ΔM3 −0.55 ~ +0.25，但 ΔFAD 每次都 ≥ +6.6；
  - reference 梯度 ≤ policy 的 1.6e-4；
  - Q4 FAD 交互作用 +10.8 / +4.4 / +2.9，三個 seed 的 FAD CI 都不含 0（只測了 LR 4e-5/1e-4 × c 1e-4/1 的 2×2）。
- **口頭稿：**
  > 原因有三。第一，M3 有偏差：把音訊做低通濾波，M3 反而加分。第二，同一設定重跑，有時 M3 不升反降，品質照樣崩壞，這是 optimization collapse。第三，梯度分解顯示，正式的 reference 項只有 policy 梯度的萬分之 1.6，幾乎不起作用；在 2×2 實驗裡，退化集中在高學習率加弱 reference 那一格。
- **英文術語：** reward hacking、optimization collapse、gradient decomposition、reference、policy gradient、learning rate。

### A3｜改善嘗試與現況（26 秒）

- **核心訊息：** 加強正則只做到「不退化」；組員的 ensemble 在規格設定下接近 Base；實驗還在跑。
- **圖：** 直接做表格，取自 `expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md`（s42）與 `P3X_TEST_STATS_s43`（`p3_test_stats.json`，s43）、`P3X_TEST_STATS_s44`（s44，18:00 快照後追加(s44 正式 test 12/21 18:18 完成)）：R0/R1/R2 的 EMA u50 三列 × s42/s43/s44 三欄，加 B2 一列。三 seed 數字可直接取 `expr4_phase3_wt/expr4/phase3/tables/p3_three_seed_headline.md`。目前沒有現成圖檔。
- **必要數字：**
  - c = 1：ΔFAD −0.22 ~ +0.46；Phase 2 在 1.5 上沒有 NFT 臂 GQ PASS；
  - Phase 3 三組 |ΔM3| ≤ 0.015；R0 EMA u50 的 GQ PASS 是 s42 單一 seed 通過（ΔM3 +0.005），s43 沒有重現（9 個比較全為 NONINF，R0 EMA u50 ΔM3 +0.0003 [−0.0055, +0.0060]）；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 的 9 個比較全為 GQ NONINF，s42 的 R0 EMA PASS 在 s43、s44 都沒有重現（s44 R0 EMA u50 ΔM3 +0.0025 [−0.0031, +0.0077]）；
  - 盲聽尚未有正式分析。
- **口頭稿：**
  > 加強 reference，品質能回到 Base 附近，但 Phase 2 沒有 NFT 設定通過品質門檻。組員的 M3 加 Audiobox ensemble，50 次更新後三組都幾乎沒動；seed 42 唯一過門檻的一組，在 seed 43、44 都沒有重現。盲聽還沒有正式結果，實驗仍在進行。謝謝。
- **英文術語：** regularization、quality gate、ensemble、Audiobox、update、seed。

**A 版合計：29 + 35 + 26 = 90 秒。**

---

## 版本 B：120 秒（4 張投影片）

### B1｜設定：兩種演算法、同一個 reward（26 秒）

- **核心訊息：** 同一個 M3、同一個 Base 與 LoRA 起點，只換 RL 演算法；品質另外用三個獨立指標檢查。
- **圖：** 自製兩欄比較表（目前沒有現成圖檔）。

  | | DDPO | DiffusionNFT |
  |---|---|---|
  | 更新方式 | policy gradient（score function，需要 log-prob，用 Flow-SDE 取樣） | 在自己的樣本上做正/負方向 flow-matching 回歸（不需要 likelihood） |
  | reference 項 | β·KL（β = .04） | c_ref·‖v_θ − v_ref‖²（c_ref = 1e-4） |
  | LR | 6e-4 | 1e-4 |

- **必要數字：**
  - LoRA rank 8 / α 8，可訓練參數 0.23%；
  - 200 輪 × 4 首；
  - 指標：CLAP、FAD、KL-PaSST。
- **口頭稿：**
  > 我負責 RL fine-tuning。我們用組上的 reward model M3，以 LoRA 微調 ACE-Step 1.5，比較兩種演算法：DDPO 是 policy gradient 加上 KL 正則；DiffusionNFT 不需要 likelihood，在自己的樣本上做 flow-matching 回歸，另外有一個 velocity MSE 的 reference 項。品質用 CLAP、FAD、KL-PaSST 獨立檢查。
- **英文術語：** policy gradient、KL regularization、likelihood、flow matching、velocity MSE、reference。

### B2｜Reward 不等於音樂品質（29 秒）

- **核心訊息：** 品質退化每次都出現；M3 在 s42 只是點估計上升（CI 跨 0），在 s43/s44 顯著上升（reward hacking）。DDPO 只有 CLAP 小幅下降。
- **圖：**
  - 左：`expr4_phase2_wt/expr4/results/figure2_objective.png`；
  - 右：`F/c_spectrum_diff.png`（平均 log-mel 頻譜差）。
  - 右圖也可以換成 `final_project/deliverables_20261221/figures_presentation/mean_spectrum_D100_all_arms.png`。用這張時，圖上的說明要標「單一訓練 seed」。
- **必要數字：**
  - M3 −0.92 → −0.25（點估計，20 首驗證 prompt，CI 跨 0）；
  - ΔFAD +5.89、ΔCLAP −0.11、ΔKL +0.52；
  - 頻譜重心 2167 Hz → 632 Hz（test set）；
  - s43/s44（D100）：ΔM3 +1.17 / +1.09、ΔFAD +4.6 / +2.7。
- **口頭稿：**
  > 原始實驗，NFT 的 M3 平均從負 0.92 升到負 0.25，但信賴區間跨 0；確定的是三個獨立指標顯著變差，FAD 增加 5.9，頻譜重心從 2167 赫茲掉到 632，聲音變暗。換成 seed 43、44，M3 明顯上升，品質一樣變差。DDPO 只有 CLAP 小幅下降。
- **英文術語：** reward、spectral centroid、test set。

### B3｜控制實驗：三個成分（34 秒）

- **核心訊息：** RM 偏差、optimization collapse、太弱的 reference 搭配高 LR。三者都存在，退化本身每次都出現。
- **圖：** `F/e_b3_gradients.png`（主圖）。右下角放 `F/d_x05_replication.png` 縮圖（低通 × 來源交互作用）。
- **必要數字：**
  - 低通交互 M3 +0.304 [0.217, 0.397]，CLAP 方向相反；
  - s42 七次訓練（含原始，另 6 次重跑）ΔM3 −0.55 ~ +0.25，ΔFAD ≥ +6.6；
  - 梯度比 ≤ 1.6e-4；
  - Q4 FAD 交互 +10.8 / +4.4 / +2.9（只測 2×2；FAD 的三個 CI 都不含 0）。
- **口頭稿：**
  > 原因有三。第一，M3 有偏差：把音訊做低通濾波，M3 反而加分。第二，同一設定重跑，有時 M3 不升反降，品質照樣崩壞，這是 optimization collapse。第三，梯度分解顯示，正式的 reference 項只有 policy 梯度的萬分之 1.6，幾乎不起作用；在 2×2 實驗裡，退化集中在高學習率加弱 reference 那一格。
- **英文術語：** low-pass filter、optimization collapse、gradient decomposition、interaction。

### B4｜改善嘗試、最新結果與限制（31 秒）

- **核心訊息：**
  - 加強正則與 reward ensemble 都只做到「不退化」；
  - v1 上的結果值得追，但還不能歸因；
  - 盲聽尚未有正式分析。
- **圖：** 一張三列小表（目前沒有現成圖檔），各列分別取自：
  - c = 1：`tmp/report_latest_20261221_0531/tables/master_vs_base.md`；
  - Phase 3 R0/R1/R2 EMA u50：`expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md`（s42）、`P3X_TEST_STATS_s43`（s43）、`P3X_TEST_STATS_s44`（s44，18:00 快照後追加(s44 正式 test 12/21 18:18 完成)）；
  - v1 formal s42–s44：`tmp/report_latest_20261221_0531/tables/backbone_v1_vs_15.md`。
- **必要數字：**
  - c = 1：ΔM3 +0.14 ~ +0.30、ΔFAD −0.22 ~ +0.46；Phase 2 在 1.5 上沒有 NFT 臂 GQ PASS；
  - Phase 3：|ΔM3| ≤ 0.015；s43 九個比較全為 NONINF，s42 的 R0 EMA PASS 沒有重現；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 九個比較也全為 NONINF，s42 的 R0 EMA PASS 在 s43、s44 都沒有重現；
  - v1 正式設定 GQ 3/3 PASS（c=1 為 2/3；都相對 v1 Base）。
- **口頭稿：**
  > 加強 reference 能把品質拉回 Base 附近，但 Phase 2 沒有 NFT 設定通過門檻；組員的 M3 加 Audiobox ensemble，50 次更新後也幾乎沒動，seed 42 唯一過門檻的一組在 seed 43、44 都沒有重現。正式 NFT 換到 ACE-Step v1，三個 seed 都過門檻，但兩版差異太多，原因未定。盲聽和延長實驗仍在進行。謝謝。
- **英文術語：** quality gate、ensemble、backbone、ACE-Step v1。

**B 版合計：26 + 29 + 34 + 31 = 120 秒。**

---

## 版本 C：180 秒（5 張投影片）

### C1｜設定與研究問題（30 秒）

- **核心訊息：** 同一 reward、同一起點，只換演算法；研究問題是「M3 上升時，品質有沒有跟著變好」。
- **圖：** 同 B1 的兩欄比較表。
- **必要數字：** LoRA r8/α8（0.23% 參數）；DDPO β = .04、LR 6e-4；NFT c_ref = 1e-4、LR 1e-4；200 輪。
- **口頭稿：**
  > 我負責 RL fine-tuning。我們用組上的 reward model M3，以 LoRA 微調 ACE-Step 1.5，比較兩種演算法：DDPO 是 policy gradient 加上對 Base 的 KL 正則；DiffusionNFT 不需要 likelihood，在自己的樣本上做 flow-matching 回歸，另外有一個 velocity MSE 的 reference 項。我們想問：M3 上升時，音樂品質有沒有跟著變好？
- **英文術語：** RL fine-tuning、KL regularization、flow matching、velocity MSE。

### C2｜Reward 與品質的落差（35 秒）

- **核心訊息：** NFT 的 M3 點估計上升（CI 跨 0），確定的是三項品質一起變差、聲音變暗。之後所有結果都把 reward 和品質分開判斷。
- **圖：**
  - 左：`expr4_phase2_wt/expr4/results/figure2_objective.png`；
  - 右：`F/c_spectrogram_examples.png`（3 個固定 prompt 的 log-mel 頻譜）。圖上若有 prompt id（如 x_dev_…），放上投影片前裁掉或改成「例 1–3」。
  - 頻譜圖若太擠，改用 `F/c_spectrum_diff.png`。
- **必要數字：**
  - M3 −0.92 → −0.25（點估計，20 首驗證 prompt，CI 跨 0）；
  - ΔFAD +5.89、ΔCLAP −0.11、ΔKL +0.52；
  - 重心 2167 → 632 Hz；
  - GQ 定義寫在投影片底部一行。
- **口頭稿：**
  > 原始實驗事先固定看第 200 輪。NFT 的 M3 平均從負 0.92 升到負 0.25，但信賴區間跨 0；確定的是三個獨立指標顯著變差，FAD 增加 5.9，頻譜重心從 2167 赫茲掉到 632，聲音變暗；DDPO 只有 CLAP 小幅下降。所以之後我們都把 reward 和品質分開看，用一個事先定好、不放寬的品質門檻來判斷。
- **英文術語：** checkpoint、spectrogram、quality gate（GQ）。

### C3｜診斷：三個成分（40 秒）

- **核心訊息：** 退化有三個成分，而且品質退化每次都出現：
  - reward 偏差；
  - optimization collapse 與 reward hacking 並存；
  - 訓練隨機性很大。
- **圖：** 左右兩張：
  - 左：`F/d_x05_replication.png`（低通 × 來源交互作用）；
  - 右：`F/h_training_variability.png`（同設定重跑）。
- **必要數字：**
  - 4 kHz 低通、補回響度：M3 交互 +0.304 [0.217, 0.397]，68 題不重疊複驗；CLAP −0.055；
  - s42 七次訓練（含原始 1686，另 6 次重跑）ΔM3 −0.55 ~ +0.25、ΔFAD ≥ +6.6；
  - s43/s44 ΔM3 +1.17 / +1.09；
  - 重跑絕對 FAD 13.6–18.0。
- **口頭稿：**
  > 退化有三個成分。第一是 reward 偏差：生成音訊做低通濾波，M3 反而加分，CLAP 卻扣分，在新的 prompt 上也複現。第二，seed 42 同一設定一共訓練七次，品質每次都壞，但 M3 有時比 Base 還低，這是 optimization collapse；seed 43、44 才是典型的 reward hacking。第三，同設定重跑 FAD 可以差到 4 以上，所以單一 seed 的小差異我們不解讀。
- **英文術語：** reward bias、reward hacking、optimization collapse、seed variability、replication。

### C4｜機制與 regularization 嘗試（40 秒）

- **核心訊息：**
  - 正式 reference 幾乎不存在；
  - 加強它最多把模型留在 Base 附近；
  - 相同 LR 也不等於公平比較。
- **圖：**
  - 主圖：`F/e_b3_gradients.png`；
  - 右邊：`F/i_matched_lr.png`（matched LR）。
  - 若只能放一張，放 B3。
- **必要數字：**
  - 梯度比 ≤ 1.6e-4；
  - Q4 FAD 交互 +10.8 / +4.4 / +2.9（只測 2×2；FAD 的三個 CI 都不含 0）；
  - c = 1：ΔFAD −0.22 ~ +0.46；Phase 2 在 1.5 上沒有 NFT 臂 GQ PASS；
  - matched LR（s42、5090，皆單 seed）：同為 LR 1e-4，DDPO β=.04 ΔM3 +.008、ΔFAD +.007；NFT 弱 reference（正式 1686）ΔFAD +11.3；成對差 DDPO − NFT 弱 ΔFAD −11.3 [−13.7, −8.6]。
  - 同為 LR 6e-4：NFT 弱 − DDPO（R04）ΔFAD +11.07 [+9.03, +12.23]、ΔM3 −2.61。NFT 6e-4 臂只有單 seed，s43/s44 複驗 gate 因輸入檢查失敗而未決（26e 重試待跑），投影片上要標「單 seed」。
- **口頭稿：**
  > 機制上，我們載入真實 checkpoint 做梯度分解：正式 reference 的梯度只有 policy 的萬分之 1.6，幾乎不存在；三個 seed 的 2×2 裡，退化集中在高學習率加弱 reference 那一格。可是把 reference 加強，或改成 adaptive reference，最好也只是接近 Base，Phase 2 沒有 NFT 設定通過門檻。另外，相同學習率也不等於公平：同樣是 1e-4，DDPO 幾乎不動，NFT 已經退化。
- **英文術語：** gradient decomposition、AdamW、2×2 factorial、adaptive reference、matched learning rate。

### C5｜Reward ensemble、最新結果與未來（35 秒）

- **核心訊息：**
  - Audiobox 能補 M3 的低通偏差，但抓不到 hacking；
  - Phase 3 在組員規格下是 null（s42、s43 都貼近 Base；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 也是，9 個比較全為 GQ NONINF）；
  - v1 的正面結果待歸因；
  - 盲聽尚未有正式分析。
- **圖：**
  - `expr4_phase3_wt/expr4/phase3/figures/fig01_offline_corruption.png`（Stage 0：M3 與 Audiobox 對 corruption 的反應）；
  - 加一個 Phase 3 小表：R0/R1/R2 EMA u50 的 ΔM3 與 ΔFAD（s42、s43、s44 三欄；s44 欄為 18:00 快照後追加(s44 正式 test 12/21 18:18 完成)）。
- **必要數字：**
  - Stage 0：6 kHz 低通讓 Base 的 M3 +0.131、z_AB −0.517；hacking 樣本的 R1 仍 +0.99 / +1.11；
  - Phase 3：|ΔM3| ≤ 0.015、LoRA drift ≈ 2e-4；s43 九個比較全為 NONINF（R0 EMA u50 ΔM3 +0.0003 [−0.0055, +0.0060]）；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 九個比較也全為 NONINF（R0 EMA u50 ΔM3 +0.0025 [−0.0031, +0.0077]）；三 seed EMA u50 ΔM3 合併平均 R0 +0.0027 [三 seed 範圍 +0.0003, +0.0054]、R1 +0.0023、R2 +0.0042，都沒有 replicated；
  - 18:00 快照後追加(s44 正式 test 12/21 18:18 完成)，只備問答、不放進口頭稿：raw u50 三 seed 每組都在低通方向 replicated（ΔFAD +0.037 / +0.061 / +0.062、centroid −32.0 / −12.3 / −10.6 Hz），是 Phase 1/2 hacking 機制的方向，幅度約 Phase 2 的 1/100，遠在 FAD +0.50 界限內；EMA 把它藏住；組間 raw 比較沒有預註冊（exploratory）。口頭的「小於 0.015」成立於 EMA u50（三 seed 都 ≤ +0.0054）與 raw 三 seed 合併平均（≤ +0.0140）；s44 單一 seed 的 raw R0 +0.0163、R1 +0.0211 超過 0.015；
  - v1 正式設定 GQ 3/3 PASS（c=1 為 2/3）。
- **口頭稿：**
  > 最後是組員設計的 reward ensemble。離線測試中，Audiobox 會懲罰低通，補上 M3 的偏差，但抓不到 hacking 樣本。訓練 50 次更新後，三組 M3 差異都小於 0.015；seed 42 過門檻的那組，seed 43、44 都沒有重現。正式 NFT 換到 ACE-Step v1，三個 seed 都通過門檻，原因還在分析。盲聽尚無正式結果；組員已同意延長訓練，已經部署。謝謝。
- **英文術語：** Audiobox Aesthetics、mean ensemble、min ensemble、EMA、backbone。

**C 版合計：30 + 35 + 40 + 40 + 35 = 180 秒。**

---

## 口頭稿數字的來源

| 口頭說法 | 精確值 | 來源 |
|---|---|---|
| M3 平均從負 0.92 升到負 0.25，信賴區間跨 0 | 驗證集 20 首：−0.922 → −0.245；第 0→200 輪 +0.677 [−0.017, +1.29]（跨 0）；第 0→150 輪 +0.795 [+0.55, +1.03]（不是事先固定的評估點）；同一 checkpoint 在 D100 重評 ΔM3 +0.242 [−0.057, +0.530]（跨 0） | 報告第 4 章（`sections/S02_08.md`）← `expr4_phase2_wt/expr4/results/final_report.md` §7；`tables/master_vs_base.md` |
| FAD 增加 5.9、三項都變差 | test：ΔFAD +5.89 [4.07, 7.18]；ΔCLAP −0.1136 [−0.1409, −0.0866]；ΔKL +0.523 [0.336, 0.712] | 同上 |
| DDPO 只有 CLAP 小幅下降 | test：ΔCLAP −0.0179 [−0.0291, −0.0074]、ΔFAD −0.05 [−0.29, +0.18]；第 200 輪驗證 M3 變化 −0.006 [−0.205, +0.162] | 同上 |
| 2167 → 632 赫茲 | test set 頻譜重心 Base 2167 Hz → NFT 632 Hz | 同上 |
| 低通讓 M3 加分 | X05：4 kHz 低通、補回響度，M3 來源交互 +0.304 [+0.217, +0.397]，CLAP −0.055 [−0.081, −0.031]，68 題 | `tmp/report_latest_20261221_0531/REPORT_ASSETS.md` |
| 重跑時 M3 不升反降 | s42 七次訓練（含原始 1686，另 6 次重跑）ΔM3 −0.548 ~ +0.249，ΔFAD ≥ +6.626 | 報告第 6 章；`tables/master_vs_base.md` |
| seed 43、44 是 hacking | ΔM3 +1.170 / +1.094；ΔFAD +4.572 / +2.711 | 同上 |
| FAD 差到 4 以上 | 5090 同指紋重跑絕對 FAD 18.0 / 13.6 / 14.6 | REPORT_ASSETS（Training variability） |
| 萬分之 1.6 | c_ref = 1e-4：reference / policy 梯度比 ≤ 1.6e-4；一步位移影響 ≤ .28% | `RESEARCH_HANDOFF_LATEST.md` §3 |
| 退化集中在高 LR × 弱 reference 那一格 | Q4 FAD 交互作用 +10.810 / +4.406 / +2.915，FAD 的三個 CI 皆不含 0（s44 的 CLAP 交互 CI [−0.0451, −0.0003] 只是邊界，不要延伸到四項指標）；只測 LR 4e-5/1e-4 × c 1e-4/1 的 2×2，不能說成必要條件 | REPORT_ASSETS（Q4 interaction）；`tables/q4_factorial.md` |
| reference 加強只回到 Base 附近 | c = 1 在 5090 s42/43/44：ΔFAD +.464 / +.288 / −.221，ΔM3 +.196 / +.297 / +.139，GQ FAIL / FAIL / NONINF；Phase 2 的 GQ PASS 只有 4 個 DDPO 臂 | REPORT_ASSETS（Master table） |
| adaptive reference 也沒通過 | AR-pi s42 ΔM3 +.032（NONINF）；s43 / s44 ΔM3 +.478 / +.474，ΔFAD +.855 / +.164，皆 FAIL | 同上 |
| 同樣是 1e-4，DDPO 幾乎不動，NFT 已經退化 | s42、5090、單 seed：DDPO β=.04 LR 1e-4 ΔM3 +.008 [−.003, +.021]、ΔFAD +.007；NFT 弱 reference LR 1e-4（正式 1686）ΔFAD +11.306；成對差 DDPO − NFT 弱 ΔFAD −11.298 [−13.674, −8.576]。表頭註明：名目 LR 相同 ≠ 有效步長相同 | `tables/matched_lr.md`、`tables/matched_lr_cross_method.md` |
| Audiobox 懲罰低通 | Base 6 kHz 低通（響度補回）：M3 +0.131 [0.094, 0.169]，z_AB −0.517 [−0.600, −0.437] | `expr4_phase3_wt/expr4/phase3/docs/offline_report.md` §5.2 |
| 抓不到 hacking 樣本 | B2s43 / B2s44 的 R1 +0.986 / +1.112；Audiobox CE 隨 M3 上升 | 同上 §1、§5.3 |
| seed 42 唯一過門檻的一組，seed 43、44 都沒有重現 | s42 R0 EMA u50 ΔM3 +.0054，GQ PASS（單 seed）；s43 R0 EMA u50 ΔM3 +.0003 [−.0055, +.0060]，9 個比較全為 NONINF；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 R0 EMA u50 ΔM3 +.0025 [−.0031, +.0077]，9 個比較全為 NONINF | `P3_S42_TEST_RESULTS_20261221.md`；`P3X_TEST_STATS_s43`（`p3_test_stats.json`）；`P3X_TEST_STATS_s44` |
| 三組差異小於 0.015 | s42 R0/R1/R2 EMA u50 ΔM3 +.0054 / +.0034 / +.0053；raw +.0127 / +.0147 / +.0123；LoRA 相對 drift ≈ 2e-4。s43 EMA u50 +.0003 / +.0016 / +.0027；raw +.0129 / −.0041 / +.0081。18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 EMA u50 +.0025 / +.0020 / +.0045；raw +.0163 / +.0211 / +.0141（raw R0、R1 超過 .015）；三 seed 合併平均 EMA u50 +.0027 / +.0023 / +.0042、raw +.0140 / +.0106 / +.0115，都小於 .015 | `P3_S42_TEST_RESULTS_20261221.md`；`P3X_TEST_STATS_s43`；`P3X_TEST_STATS_s44`；`expr4_phase3_wt/expr4/phase3/tables/p3_three_seed_summary.csv` |
| v1 三個 seed 都通過 | v1 正式 NFT s42/43/44：ΔM3 +.748 / +.880 / +1.059，ΔFAD −.766 / −1.138 / −.860，GQ 皆 PASS；c=1 為 PASS / FAIL / PASS；v1 Base 絕對 FAD 8.88（1.5 Base 為 6.70） | `tables/backbone_v1_vs_15.md` |
| 盲聽尚無正式結果 | 12/20 晚：正式完成 0 份，統計 PENDING | `final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md` |

## 講稿用語規則

- 「顯著」只指 prompt 層 CI，而且只有單一訓練 seed。
- 「通過門檻」指 GQ PASS，包含至少一項獨立改善；「回到 Base 附近」不等於「改善」。
- Rubric 相關只說「近似」，不說「重現」或「否定」。
- 不提任何人類評分；展示音訊一律說「demonstration，非無偏統計樣本」。
- 展示音訊與頻譜案例在投影片上用中性名稱（案例 1、案例 2…），不顯示模型標籤、檔名或 prompt id（如 x_dev_…）。
- 「M3 上升」只對 s43/s44 成立（D100 ΔM3 CI 下界 > 0）。Phase 1 正式 NFT 第 200 輪只能說「點估計上升、CI 跨 0」。
- LR × reference 只說「在 2×2 中退化集中在高 LR × 弱 reference 那一格」，不說「必要條件」。
- （18:00 快照後追加(s44 正式 test 12/21 18:18 完成)）Phase 3 三 seed 只說「非劣、無獨立改善」，不說和 Base 一樣；不說 ensemble 能防止 hacking（raw 權重仍朝低通方向小幅移動，組間比較未預註冊）。
