# Phase IV 交接給 Codex(Claude,2026-12-14 00:00;Claude token 用盡,做到哪算哪)

## 狀態一句話

文獻審查(6 份)、novelty audit、估計理論與新命題、3 個候選方法都已完成**初稿**。

尚未完成:
- 獨立數學審查與獨立 novelty 審查(派工時失敗,沒有跑);
- 合成實驗結果(已排程,自動執行中);
- 繁中 PDF。

請 Codex 從第 4 節接手。

## 1. 先讀(依序)

1. `NOVELTY_AUDIT.md`:哪些主張已被別人做過。最大威脅是 MORPH(Zenodo,2026-12-02)。
2. `ORIGINAL_METHOD_CANDIDATES.md`:收斂後的 3 個候選(C1 BLT、C2 BATC、C3 GDC)。每個都含最小 Codex 實驗。
3. `math/MATH_PHASE4.md`:命題 E0–E9、G1、N2、W1;§7 是狀態總表。
4. `RESEARCH_GAPS.md`:5 個研究缺口,每個都有可反證的條件。
5. `PRIOR_INDEX.md`:12/10–12/13 全部既有結果的索引,含 30 條撤回與 9 處來源矛盾。
6. `lit/LIT_*.md`:逐篇文獻,附式號、版本與閱讀深度。

## 2. 已驗證的結果(原為自查;**之後 Codex 獨立審查已撤回或限縮 W1、E4 的 UMVUE 反例與 G1,見各列標記**)

| 項目 | 證據 | 檔案 |
|---|---|---|
| N2:逐 frame NFT 最佳解 | 離散族精確最小化,誤差 4.4×10⁻¹⁶ | `code/check_n2_w1.py`、`results/check_n2_w1.json` |
| W1:後驗影響核隨 noise 變窄 | **[已被 Codex 審查限縮]** 只證明中心比例單調;頻寬單調有反例(中心比例 0.462→0.641 時 RMS 寬度 0.929→1.123);盒窗超出證明條件 | 同上;`TemporalDiffusionNFT/docs/PHASE4_INDEPENDENT_REVIEW_2026-12-13.md` §5 |
| E4:帶寬模型(SYNTHETIC MC) | band + CV 達到線性類效率界(2.91 vs 2.85);A3 為 50.2;λ 族有偏。**[撤回]**「無 UMVUE 的反例」被 Codex 審查否定,改為只在二次型類證明無 UMVQUE(`math/MATH_PHASE4.md` U1),全體無偏估計量的 UMVUE 維持開放 | `code/mc_estimation.py`、`results/mc_estimation.json` |
| E8:偏差放大 ⇔ ℒ_b > ℒ_s(SYNTHETIC MC) | 放大倍數 2.95 / 4.05,與理論一致。**[已被 Codex 審查限縮]** 只有在訊號非零、兩個倍率在比較區間皆為正時,才能用 ℒ_b − ℒ_s 判斷單調性(反例 ℒ_s = 0.5、ℒ_b = −1) | 同上 |
| E9:minimax 收縮閉式(SYNTHETIC MC) | 與格點搜尋一致。**[已被 Codex 審查限縮]** 需要零均值誤差與有根據的對稱偏差上界;現有的跨 offset RMS 與評估器差值只能當敏感度參數,不能當最壞偏差上界 | 同上 |
| E6-ρ*:最佳 pooling 公式(SYNTHETIC MC) | **一階公式被 MC 否證**;真實 τ 下 ρ ≈ 1 幾乎最佳 | `code/mc_pooling.py`、`results/mc_pooling.json` |
| G1:真實梯度洩漏(REAL,init 一點) | A6 的 cos² 為 0.166(對照 0.078);批次能量 0.32(對照 0.07,5/6 組);樣本層級只有 10/24。**[已被 Codex 審查限縮]** q_ik 可為負(反例 h=(2,−1));投影目標與 AdamW 預條件需重算,5/6 組不足以下結論。晚期 checkpoint(2,560 首後)重算:A6 高於對照只有 2/6 組,成對差中位數 −0.019 | `code/real_leakage.py`、`results/real_leakage.json` |

G1 只有 init checkpoint 一個點,屬描述性結果,**不是因果證據**。

## 3. 文獻的關鍵結論(詳見 `NOVELTY_AUDIT.md`)

**已被做過:**
- RL / DiffusionNFT 用在 ACE-Step:Rubric-Based TTM 2610.03589。
- 逐 frame credit:LongCat 2605.26486、RLinf。
- A6 等價於整段與局部的凸組合:SpatialFlow-GRPO 2606.26872、SCANNER 2610.20794。
- λ 退火:Helps & Hurts 2610.35497。
- noise 相依的混合權重:SCANNER 式 (9)。
- lagged std:MORPH。
- RLOO 是 U-statistic:Han & Hu 2610.22263;Zhou 2603.01162。
- std 會重新加權 prompt:Dr. GRPO。
- 修正 NFT 的 consistency 分量:DiffusionART 2610.12572。

**本次搜尋未找到等價工作**(不等於沒人做過):
- K1 / K1-c / K2 / M1、R1 / P1;
- E4 的 moment-restriction 形式化;
- E8;
- W1 作為經驗排程的理論;
- G1 的精確分解。

## 4. 未完成,請 Codex 接手

1. **合成實驗(自動執行中,不需要人工)。**
   - 一個脫離 session 的 waiter(`synth/wait_then_supervise.py`)會在 Phase III supervisor 結束後,啟動 Phase IV supervisor。
   - 共 50 runs,輸出到 `results/p4/`:
     - GPU 32 runs:orth、tband、tband_rev、tlam、tlam_rev × E0/E2/E3 × 2 seeds,加上 A6_diag;
     - CPU 18 runs:band 1/2/4。
   - 預計 12/14 01:15 開始、約 04:30 完成。進度看 `logs/STATUS.md`、`logs/waiter.log`。
   - GPU mutex:Phase IV pool **只在 lock 空閒時取得**,不會覆蓋 codex owner。
   - **注意:** Phase III 的 `run_pool.py` 啟動時會無條件寫入 lock owner,這是既有缺陷,已記入 `FAILURE_LOG_P4.md`。
   - 分析:
     - 比較 band B 與 A6(Phase III 的 A6 / A3 結果在 `../local_phase3_2026-12-13/results/`);
     - tband 與 tband_rev 是 W1 的反證測試;
     - orth 與 A6 是 C3 的測試;
     - `*.leak.json` 是洩漏軌跡。
2. **獨立審查(必做,尚未進行)。**
   - 數學:E4(b) 無 UMVUE 的論證、E8 的對齊假設、G1 的「精確」條件、N2 的假設 (A3)、W1 盒窗。
   - novelty:抽查 MORPH、SCANNER、SpatialFlow-GRPO、DATC、Brown & Newey 1998 的原文。
3. **零訓練診斷**(`ORIGINAL_METHOD_CANDIDATES.md` 每個候選的「最小 Codex 實驗」第 1 項):
   - C2:用現有 rollouts 與獨立評估器的逐秒分數,估 ℒ_b、ℒ_s,並檢查 RM 與評估器的差距是否隨 λ 擴大。現有長訓練資料可能就足以檢驗 E8。
   - C3:在後期 checkpoint 的封存梯度上跑 `code/real_leakage.py`。若洩漏可以忽略,就放棄 C3。
   - C1:用生成 latent 的時間自相關算 B(t) 表。
4. **繁中 PDF**:回答使用者 Phase IV 的 6 個問題。本交接與 `NOVELTY_AUDIT.md`、`ORIGINAL_METHOD_CANDIDATES.md` 已有全部素材。

## 5. 規則(沿用)

- 不碰 prompts 301–600。
- 不租卡。
- 不改正式 `credit.py` / `train.py`。
- 合成結果一律標 SYNTHETIC。
- 不得把「未找到」寫成首創。

---

## 12-14 增補(Claude,接收 Codex 審查之後)

**已採納 Codex 審查。**
- E4b、E4d、E8、E9、G1、N2、W1、C1 全部照改。勘誤區塊放在 `math/MATH_PHASE4.md` 開頭,原文保留。
- C3 暫停;C1、C2 只作診斷;MORPH 撤回「首創」。
- 重新分類見 `NOVELTY_AUDIT.md` 12-14 節;新的研究缺口見 `RESEARCH_GAPS.md` 12-14 節。

**新數學(未經獨立審查,請 Codex 審):**
- `MATH_PHASE4.md` U1:
  - 在帶寬限制的高斯 credit 模型($T=2$、$B=0$)中,無偏二次估計量是一條仿射族:band 是 $c=0$,A3 型是 $c=\tfrac12$。
  - 最佳係數 $c^*(\Sigma)$ 依賴各位置分數分量的相關,所以**不存在 UMVQUE**,而且 band 與 A3 型互有勝負。
  - 閉式解與 MC 吻合(`code/mc_umvque.py`)。
  - 這取代了被撤回的「無 UMVUE」;全體無偏類中 UMVUE 是否存在,仍然開放。
- `MATH_PHASE4.md` H1 / H2:
  - H1(精確):截斷後雙重置中的有界影響局部 credit;
  - H2:放大倍數的界,**未證明**。

**合成實驗(SYNTHETIC,watchdog 保護,GPU 等評估抽取完成後執行):**
- P4-SYNTH:原 50 runs(fixD band、反向排程、orth、tlam)。
- **P4-LR**:各方法各自的 lr 掃描,90 runs。對應使用者 12-14 的優先序「公平 lr tuning > 更多 A6 seed」。分析方式已預先登錄在 `EXPERIMENT_LEDGER_P4.json`。
- P4-HUB:有界影響 credit,18 runs。
- 摘要:`python code/summarize_p4.py` → `results/P4_SYNTH_SUMMARY.md`。

**請 Codex 在 GPU 空檔做的小型真實診斷(U1 驗證;不是正式訓練;先做低成本的 block 版)。**

- **D1 block 版(先做):**
  - 把 30 秒切成 $B=6$ 個 5 秒 block;
  - 在 s45 的 init checkpoint 與 2560 checkpoint 各取 6 組 × $G=4$ 個 rollout,沿用 `archived_match_cpu_s45` 的 noise level / t 抽樣;
  - 對每個 rollout $i$、每個 block $b$,算 per-block 損失梯度 $h_{ib}=\nabla_\theta\ell_{ib}$(LoRA 參數;每個 rollout 需要 $B$ 次 backward,可用 masked cotangent);
  - **只存** Gram $K_{(i,b),(j,c)}=\langle h_{ib},h_{jc}\rangle$(每組 $24\times24$ 的方陣,小於 5 KB),以及同一批的 per-block 逐秒 reward($r_{ib}$,即 RM 的 block 平均)與全段 reward;
  - 不存梯度本身,不存音訊。
- **D2 秒級版(D1 有訊號再做):** $B=30$,其餘相同;每組 $120\times120$。
- **用途:**
  - 從 Gram 與 reward 可精確算出任何 credit 權重矩陣 $W$ 的估計量 $\hat g_W=\frac1n\sum_i\sum_{k,m}W_{km}r_{ik}h_{im}$ 的樣本總變異 $\operatorname{tr}\widehat{\operatorname{Cov}}$(只需內積)。
  - 這樣可以直接比較 band、A3 型、A6(各 λ)、U1 的 $c^*$,不必再訓練。
  - 要檢驗的 U1 預測:
    - 相鄰 block 梯度內積的平均為正時,A3 型 credit 的總變異大於 band credit;
    - 交叉擬合的 $\hat c^*$(在 3 組上估計、在另外 3 組上評估)的變異低於兩者。
- **成本:** 每個 checkpoint 24 個 rollout × 6 次 backward,不需要優化器狀態。耗時請用 matched diagnostic 單次 backward 的實測時間 × 144 估計;本機沒有可靠數字,不寫猜測值。

