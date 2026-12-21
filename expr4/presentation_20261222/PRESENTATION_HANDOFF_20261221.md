# 期末口頭報告交接入口：RL fine-tuning 部分（12/22，個人 2–3 分鐘）

> **版本：** 12/21 第一版。12/21 18:00 會再出一次凍結版快照；兩版數字若不同，以凍結版為準。
> **18:00 快照 = commit `496c7c2`；s44 正式 test 與三 seed 彙整是在它之後追加的**，文中標「18:00 快照後追加(s44 正式 test 12/21 18:18 完成)」。
> **數字快照：**
> - Phase 2：報告管線 12/21 13:31（台灣時間）的建置。
> - Phase 3：s42 正式 test，12/21 12:48（台灣時間）PASS；s43 正式 test（`P3X_TEST_STATS_s43`），12/21 18:00 快照納入；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 的 9 個比較全為 GQ NONINF，三 seed 彙整見 P3T3（第 8 節）。
>
> **規則：**
> - 每個數字都有來源檔，見第 8 節。
> - CI 一律是 prompt-paired bootstrap 95%，**不含訓練 seed 變異**。
> - 人類盲聽：**尚未有正式分析**。

---

## 0. 先讀什麼（建議順序，約 40 分鐘）

1. **本頁**（5 分鐘）：故事、必記數字、不能說的話。
2. [ORAL_SCRIPT_90_120_180S.md](ORAL_SCRIPT_90_120_180S.md)：先選 120 秒版，照稿練兩遍，再依組內時間改成 90 或 180 秒版。
3. [PRESENTATION_FIGURE_INDEX.md](PRESENTATION_FIGURE_INDEX.md)：投影片圖檔的實際路徑與一句話解讀。
4. [PRESENTATION_QA.md](PRESENTATION_QA.md)：老師可能問的題目，每題附證據等級。
5. [RESEARCH_PROGRESS_20261221.md](RESEARCH_PROGRESS_20261221.md)：完整研究歷程（需要細節時再讀）。
6. [EXPERIMENT_SUMMARY_20261221.csv](EXPERIMENT_SUMMARY_20261221.csv)：所有臂的數字總表，可查表用。
7. [FUTURE_RESEARCH_ROADMAP.md](FUTURE_RESEARCH_ROADMAP.md)：遠端還在跑、待審查、待授權的實驗。

---

## 1. 研究故事（5 句）

1. **方法：** 我們用團隊的 reward model **M3**，以 **LoRA** 對 **ACE-Step 1.5** 做 RL fine-tuning，比較兩種演算法：
   - **DDPO**：policy gradient，加對 Base 的 **KL regularization**，β = .04；
   - **DiffusionNFT**：不需要 likelihood，加 **velocity-MSE reference** 項，c_ref = 1e-4。
2. **原始結果（Phase 1）：**
   - NFT 的驗證集 M3 **點估計**從 −0.922 升到 −0.245，但只有單 seed、20 首，第 0→200 輪 +0.677 [−0.017, +1.29]，CI 跨 0；同一 checkpoint 在 D100 重評是 +0.242 [−0.057, +0.530]，也跨 0。
   - **確定的是品質退化：** CLAP、FAD、KL-PaSST 三項獨立指標全部顯著變差，test set ΔFAD +5.89 [4.07, 7.18]，聲音明顯變暗。
   - 同一設定換成 s43/s44，D100 ΔM3 +1.17 / +1.09（顯著），品質一樣退化，這才是典型的 reward hacking。
   - DDPO 的 M3、FAD 幾乎不動，CLAP 小幅但顯著下降（test ΔCLAP −0.018 [−0.029, −0.007]）。
3. **控制實驗（Phase 2）：** 退化**不只是 reward hacking**。
   - M3 確實有可利用的偏差（低通濾波會加分）。
   - 但同設定重跑也會出現 M3 不升反降、品質照樣崩壞的 **optimization collapse**。
   - 在 LR × reference 的 2×2（LR 4e-5/1e-4 × c 1e-4/1）中，退化集中在「**高 LR × 弱 reference**」那一格。FAD 交互作用在三個 seed 都 > 0；這只是 2×2 的結果，不能說成必要條件。
   - 正式 reference 項的梯度只有 policy 梯度的 1.6e-4 以下。
4. **兩條改善路線都只做到「不退化」，沒有做到「變好」：**
   - 加強 reference（c = 1、adaptive reference）能把模型留在 Base 附近，但 Phase 2 在 1.5 上沒有任何 NFT 臂通過品質門檻 **GQ**。
   - 組員設計的 **M3 + Audiobox ensemble**（Phase 3）在 LR 4e-5、c_ref 1、50 updates 下，三組都幾乎沒離開 Base（|ΔM3| ≤ 0.015）。s43 的 9 個比較全為 GQ NONINF（非劣、無改善），與預註冊的 null 一致。
   - 18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 的 9 個比較也全為 GQ NONINF。三 seed 下每組都「非劣、無獨立改善」。A4 規則：三個 seed 符號一致**且** s42 的 CI 不含 0，才叫 replicated。
     - EMA u50（主權重）ΔM3 合併平均：R0 +0.0027 [三 seed 範圍 +0.0003, +0.0054]、R1 +0.0023、R2 +0.0042；沒有一個 replicated。
     - raw u50：每組都在低通方向 replicated。ΔM3 R0 +0.0140、R2 +0.0115（R1 未 replicated：s43 −0.004）；Δz_AB 上升；ΔFAD +0.037 / +0.061 / +0.062；centroid −32.0 / −12.3 / −10.6 Hz（R0 / R1 / R2）。
     - 這是 Phase 1/2 hacking 機制的方向，幅度約 Phase 2 的 1/100，遠在 FAD +0.50 界限內；EMA 把它藏住了。組間的 raw 比較沒有預註冊，只算 exploratory。
5. **目前的 GQ PASS 都要附條件，人類盲聽尚未有正式分析，多 seed 與延長實驗仍在遠端進行：**
   - DDPO 少數臂的小幅改善；
   - ACE-Step **v1** 上的 NFT：正式設定 3 seeds 都 PASS（c=1 為 2/3），但只和 v1 自己的 Base 比，而且兩版骨幹有多項差異混雜；
   - Phase 3 R0 EMA u50：s42 單一 seed 通過（ΔM3 +0.005），s43 沒有重現（ΔM3 +0.0003 [−0.0055, +0.0060]，NONINF）；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s42 的 R0 EMA PASS 在 s43、s44 都沒有重現（s44 ΔM3 +0.0025 [−0.0031, +0.0077]，NONINF）。

---

## 2. 必記的 5 個數字

| # | 數字 | 意思 | 證據等級 | 來源 |
|---|---|---|---|---|
| 1 | **M3 −0.92 → −0.25；ΔFAD +5.89、ΔCLAP −0.11、ΔKL +0.52** | Phase 1 正式 NFT（s42，第 200 輪，Expr4 test 100 首；M3 用 20 個驗證 prompt）：M3 點估計上升但 CI 跨 0（+0.677 [−0.017, +1.29]）；三項品質一起變差 | 品質退化：已確認（單 seed，事先固定第 200 輪）；M3 上升：未達顯著，不算「reward 改善」 | 報告第 4 章；`expr4_phase2_wt/expr4/results/final_report.md` §7 |
| 2 | **≤ 1.6e-4（萬分之 1.6）** | 正式 reference（c_ref = 1e-4）的梯度相對 policy 梯度的上限；一步 AdamW 位移的影響 ≤ 0.28% | 已確認（B3，3 seeds，一步局部量測） | `RESEARCH_HANDOFF_LATEST.md` §3 |
| 3 | **FAD 交互作用 +10.8 / +4.4 / +2.9** | LR × reference 的 2×2（s42/s43/s44），FAD 的三個 CI 都不含 0：在這個 2×2 內，退化集中在「高 LR（1e-4）× 弱 reference（c 1e-4）」那一格 | 已確認（FAD 交互作用，預註冊 Q4，3 seeds）；只限這個 2×2，不是必要條件的證明 | `tmp/report_latest_20261221_0531/REPORT_ASSETS.md`（Q4 interaction） |
| 4 | **\|ΔM3\| ≤ 0.015；LoRA drift ≈ 2e-4** | Phase 3 三組 reward（R0/R1/R2）50 updates 後幾乎沒離開 Base | 已確認（s42、s43 正式 100-prompt test；s43 九個比較全為 NONINF）；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 九個比較也全為 NONINF，但 s44 raw u50 的 ΔM3 R0 +0.0163、R1 +0.0211 超過 0.015（EMA u50 三 seed 都 ≤ +0.0054） | `expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md`；三 seed：P3T3 |
| 5 | **v1：ΔM3 +0.75 / +0.88 / +1.06，ΔFAD −0.77 / −1.14 / −0.86，正式設定 GQ 3/3 PASS（c=1 為 2/3）** | 同一個正式 NFT 設定換到 ACE-Step v1（各自對 v1 Base） | 描述性：3 seeds 方向一致，但骨幹差異是一整包，原因未驗證 | `tmp/report_latest_20261221_0531/tables/backbone_v1_vs_15.md` |

**備用數字：**
- 同設定同卡重跑 FAD 可差到約 4.4（5090 絕對 FAD 18.0 / 13.6 / 14.6）：prompt CI 低估訓練變異。
- c = 1 時 ΔM3 +0.14 ~ +0.30、ΔFAD −0.22 ~ +0.46，最好只到 NONINF。

### 關於「正式 NFT s42 的 M3 −0.55 / −0.24」

很容易誤讀，先弄清楚：

- **這兩個數字是什麼：** 第 200 輪 checkpoint 在 **D100 開發集**上的 M3，減去同卡 Base 的成對差。D100 是 100 個沒參與訓練的 prompt，每個 prompt 生成 1 首。
- **不是訓練 reward：** 訓練 prompt 上的 reward 在約第 150–170 輪達高點後回落（`a_learning_curves.png`）。
- **兩張卡的數字：**
  - 5090：−0.548 [−0.923, −0.184]，顯著低於 Base；
  - 5070 Ti：−0.241 [−0.596, +0.099]，CI 跨 0。這是另一次獨立訓練（R01），不是同一個 checkpoint。
- **怎麼解讀：** 這正是 optimization collapse 的例子。品質大幅退化（ΔFAD +11.3 / +8.6），但 held-out M3 沒有上升。
- **同設定換 seed：** s43/s44 的 ΔM3 是 +1.17 / +1.09，屬於 reward hacking 型。
- **報告時的講法：** 「同一設定下 M3 是否上升依 run 而定，品質退化則每次都出現。」
- **不要講：** 「NFT 讓 M3 下降」。

---

## 3. 四個階段一行版

| 階段 | 問題 | 一句話結論 | 狀態 |
|---|---|---|---|
| **Phase 1**：DDPO vs DiffusionNFT 原始比較 | 同一 M3、同一起點，兩種演算法對品質的影響？ | NFT：M3 點估計上升（CI 跨 0），品質確定顯著退化；DDPO：M3、FAD 幾乎不動，CLAP 小幅下降 | 已完成（單 seed） |
| **Phase 2**：診斷 | 退化的原因？能不能拿到 reward 又不傷品質？ | RM 偏差、optimization collapse、訓練隨機性三者都存在；2×2 中退化集中在弱 reference × 高 LR；加強正則只做到不退化 | 大部分已完成；部分複驗仍在跑 |
| **Phase 3**：組員規格的 reward ensemble | M3 + Audiobox 能不能補 M3 的偏差？ | 離線：Audiobox 會懲罰低通，但抓不到 hacking 樣本；訓練：三組都近 Base（null）；s42 的 R0 EMA PASS 在 s43 沒有重現 | s42、s43 已完成；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 已完成（9 個比較全為 GQ NONINF），三 seed 彙整完成 |
| **Phase 3 Extension（P3E）** | 100/200 updates、R3 = Audiobox-only、多 seed、raw/EMA、matched effective update | 組員已同意 A–E；放在 wave 26j Part (B)（102 項），獨立審查中，約 18:00 部署；尚無結果。18:00 快照後更新：12/21 09:53Z（17:53 台灣）隨 wave 26j 部署；截至 12:00Z 尚無 P3E 結果 | 待審查 → 部署中 → 已部署（18:00 快照後更新） |

---

## 4. 五種「PASS」不要混用

| 用語 | 定義 | 例子 |
|---|---|---|
| **作業執行 PASS**（execution PASS） | Slurm job 跑完、輸出檔齊全 | ACE-Step v1 的 base、NFT formal / c=1 × s42/s43/s44 全部執行 PASS |
| **品質門檻 PASS**（GQ PASS） | 對同卡 Base：CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05，**且**至少一項獨立改善；只有非劣叫 NONINF | DDPO β=.04 s43/s44 為 PASS；AR-pi δ=6.06e-4 s42（5070 Ti）FAD 上界 +.512，差一點仍判 FAIL |
| **Reward 改善** | ΔM3 的 CI 下界 > 0 | 正式 NFT s43 ΔM3 +1.17，但 GQ FAIL。Phase 1 正式 NFT 第 200 輪（+0.677，CI 跨 0）**不算** |
| **獨立品質指標改善** | CLAP、FAD 或 KL-PaSST 的 CI 朝好方向排除 0 | DDPO β=.04 s43/s44 的 KL-PaSST 下降 |
| **真人偏好改善** | 正式盲聽統計顯示受試者偏好 | **目前沒有任何正式分析，不能說** |

---

## 5. 不要說的話（以及改成怎麼說）

| 不要說 | 為什麼 | 改成 |
|---|---|---|
| 「NFT 一般比 DDPO 差」 | 兩者 LR 不同（6e-4 vs 1e-4）；matched LR 只有單 seed；DDPO 延長到 600 輪也退化；v1 上 NFT 3/3 PASS | 「在這組正式設定、200 輪內，DDPO 比較穩，但多半是因為移動很小；β=.04 的 6 次 200 輪訓練只有 s43/s44 通過 GQ，其餘多因 CLAP 下界或 KL 上界些微未過而 FAIL，600 輪也退化」 |
| 「Phase 3 ensemble 改善了音樂」／「Audiobox 修好了 M3」 | 三組 \|ΔM3\| ≤ 0.015，近 Base；R0 EMA 的 GQ PASS 是 s42 單一 seed 通過（+0.005），s43 沒有重現；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 也沒有重現，三 seed 都是 NONINF | 「在組員規格下三組都沒離開 Base，ensemble 的效果還無法觀察」 |
| 「ensemble 擋住了 hacking」／「Phase 3 跟 Base 一樣」 | 18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：三 seed 的 raw u50 每組都朝低通方向小幅移動（centroid −32.0 / −12.3 / −10.6 Hz、ΔFAD +0.037 / +0.061 / +0.062）；組間 raw 比較沒有預註冊（exploratory）；也沒有預註冊 equivalence margin | 「三 seed 都非劣、無獨立改善；raw 權重已朝已知 hacking 方向小幅移動，約 Phase 2 的 1/100」 |
| 「NFT 的退化就是 reward hacking」 | s42 七次訓練（含原始，另 6 次重跑）有時 M3 不升反降，一樣退化；Rubric 近似 M3 −3.36 | 「hacking 與 optimization collapse 都有，退化本身每次都出現」 |
| 「加強 reference 就解決了」 | Phase 2 在 1.5 上沒有 NFT 臂通過 GQ（Phase 3 R0 EMA 的 PASS 只在 s42、ΔM3 +0.005，s43 沒有重現）；c=1 延長到 600 輪 ΔFAD +.86 | 「強 reference 只能把模型留在 Base 附近，不等於變好」 |
| 「DDPO 的 KL 是 NFT 的 400 倍」 | KL_k = w_k·MSE，β=.04 的等效係數網格平均 4.43e-3 ≈ 44 × c；而且係數比 ≠ 梯度比 ≠ 位移比 | 「換成同一單位約 44 倍，但這不等於約束強度 44 倍」 |
| 「我們重現／否定了 Rubric 論文」 | 4 個旋鈕同改、RM 與骨幹不同、論文沒報 FAD | 「Rubric-paper-like approximation 在我們設定下 collapse，不能定位單因，也不否定原論文」 |
| 「v1 比 1.5 好」或「NFT 在 v1 上有效」 | v1 Base 本身較差（FAD 8.88 vs 6.70）；架構、文字編碼器、shift、vocoder 一起不同；無人評 | 「同設定在 v1 上相對 v1 Base 通過 GQ，原因尚未分離」 |
| 「人類聽起來比較好／比較差」 | 盲聽尚未有正式分析 | 「盲聽平台已上線，正式分析尚未完成」 |
| 「DDPO 改善了 FAD」 | A1 在 D100 是 −0.42，在 test set −0.05（CI 跨 0），不一致 | 「DDPO 在 200 輪內 FAD 接近 Base，但 CLAP 常小幅下降、多數臂 GQ FAIL，600 輪也退化」 |
| 展示音訊說成「典型結果」 | 是人工挑選 | 「這是 demonstration，非無偏統計樣本」 |
| 「NFT 把 M3 拉高了」（指 Phase 1 正式 run） | 第 200 輪 M3 的 CI 跨 0（val +0.677 [−0.017, +1.29]；D100 +0.242 [−0.057, +0.530]） | 「M3 點估計上升、CI 跨 0；確定的是品質退化。M3 顯著上升的是 s43/s44（reward hacking）」 |
| 「退化的必要條件是高 LR + 弱 reference」 | 只測了 LR 4e-5/1e-4 × c 1e-4/1 的 2×2 | 「在這個 2×2 中，退化集中在高 LR × 弱 reference 那一格」 |
| 投影片上寫展示案例的檔名、prompt id 或模型標籤 | 盲聽仍在收集，檔名含模型類別與 prompt id 會洩漏答案 | 用中性名稱「案例 1、案例 2…」；不顯示檔名與 prompt id |

---

## 6. 英文術語速查

- **reward model（RM）／M3：** 團隊訓練的學習型偏好模型，當 reward。
- **reward hacking：** reward 上升、獨立品質下降。
- **optimization collapse：** 品質下降，reward 也沒上升。
- **KL regularization：** DDPO 對 Base 的 KL 懲罰，β = .04。
- **velocity MSE reference：** NFT 的 c_ref·‖v_θ − v_ref‖²。
- **B3 gradient decomposition：** 載入真實 checkpoint 與 AdamW 狀態，把一步更新拆成 policy 項和 reference 項。
- **GQ（quality gate）：** 預先固定、不放寬的品質門檻。
- **NONINF：** 非劣、沒有改善。
- **DiD：** difference-in-differences。
- **FAD：** Fréchet Audio Distance，VGGish 特徵，越低越好。
- **CLAP：** 文字與音訊的 cosine，越高越好。
- **KL-PaSST：** reference 與生成音訊在 527 類 AudioSet 標籤分布上的 KL，越低越好。
- **EMA：** 權重指數移動平均，Phase 3 decay .99。
- **LoRA：** rank 8、α 8，加在 DiT attention 的 q/k/v/o，可訓練參數 5,505,024（0.23%）。
- **Audiobox Aesthetics：** CE/PQ 組成 z_AB。
- **mean / min ensemble：** R1 = (z_M3 + z_AB)/2；R2 = min(z_M3, z_AB)。

---

## 7. 文件連結（同一資料夾）

- [RESEARCH_PROGRESS_20261221.md](RESEARCH_PROGRESS_20261221.md)
- [EXPERIMENT_SUMMARY_20261221.csv](EXPERIMENT_SUMMARY_20261221.csv)
- [PRESENTATION_FIGURE_INDEX.md](PRESENTATION_FIGURE_INDEX.md)
- [ORAL_SCRIPT_90_120_180S.md](ORAL_SCRIPT_90_120_180S.md)
- [PRESENTATION_QA.md](PRESENTATION_QA.md)
- [FUTURE_RESEARCH_ROADMAP.md](FUTURE_RESEARCH_ROADMAP.md)

---

## 8. 來源（相對於課程資料夾 `深度學習於音樂分析及生成/`）

| 代號 | 檔案 | 用途 |
|---|---|---|
| HO | `expr4_phase2_wt/notes/RESEARCH_HANDOFF_LATEST.md` | §3 主結果表、§16–§18 最新狀態 |
| RA | `tmp/report_latest_20261221_0531/REPORT_ASSETS.md`、`tables/*.md` | 最新數字（12/21 13:31 建置）。本機檔，GitHub 上的舊版在 `expr4_phase2_wt/notes/expr4_phase2_report/assets/` |
| REP | `expr4_phase2_wt/notes/expr4_phase2_report/sections/*.md` | 研究報告各章（12/20 版；v1、matched LR、Rubric LOO 以 RA 為準） |
| P3T | `expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md` | Phase 3 s42 正式 test |
| P3T43 | `P3X_TEST_STATS_s43`（`p3_test_stats.json`） | Phase 3 s43 正式 test（paired vs B0，100 TEST prompts） |
| P3T44 | `P3X_TEST_STATS_s44`（`p3_test_stats.json`；本機副本 `tmp/p3_stats_3seed/P3X_TEST_STATS_s44.json`） | Phase 3 s44 正式 test（paired vs B0，100 TEST prompts；val-selected 檢查點 R0 u40、R1 u20、R2 u20）；18:00 快照後追加 |
| P3T3 | `expr4_phase3_wt/expr4/phase3/docs/P3_THREE_SEED_RESULTS_20261221.md`、`expr4_phase3_wt/expr4/phase3/tables/p3_three_seed_summary.csv`、`p3_three_seed_headline.md` | 三 seed 彙整（A4 規則）；18:00 快照後追加 |
| P3S0 | `expr4_phase3_wt/expr4/phase3/docs/offline_report.md` | Stage 0 Audiobox 離線分析 |
| P3PRE | `expr4_phase3_wt/expr4/phase3/docs/PHASE3_PREREG.md`、`MATH_CHECKS_P3.md` | Phase 3 設定與預測 |
| BLS | `final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md` | 盲聽狀態：12/20 晚 0 份完成，無正式分析 |
