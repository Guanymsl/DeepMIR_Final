# PAPER_CORE_CONTRIBUTIONS：論文核心貢獻草稿（DeepMIR Expr4，2026-12-22）

**狀態：草稿（v3：已套用獨立審查 INDEPENDENT_REVIEW_PAPER.md Rev 1 的 34 項與 Rev 2 的 8 項修正，並整合 V1C 正式 test100 結果）。** 所有數字都從下列來源照抄，並附 `檔案:行號`。本文沒有連叢集、沒有改動任何 git repo。來源快照為 `expr4_phase3_wt`（分支 `codex/expr4-phase3`，HEAD `85baf2a`）；V1C 正式 test100 結果取自後續的 `7b1f731`，GQ 失敗原因與「未確認」措辭依 `dfb535f` 的更正版（V1CR）與其 JSON 節錄。快照之後才出現的其他結果（wave 27 主線、V1D／V1E、XM／REG、wave 28、真人）一律列在 §5「待完成」，不寫進貢獻的證據欄。

**來源縮寫**（路徑相對於 `expr4_phase3_wt/notes/`）

| 縮寫 | 檔案 |
|---|---|
| CRR | `final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md`（其 §0.4–0.6，CRR:58–121，優先於後文） |
| FRS | `final_inventory_20261222/FINAL_RESULTS_SUMMARY.md` |
| MR | `math_analysis_20261222/MATH_RESULTS.md`（審查結論 ADOPT WITH FIXES，修正已套用） |
| IRM | `math_analysis_20261222/INDEPENDENT_REVIEW_MATH.md` |
| LIT | `literature_20261222/LITERATURE_REVIEW.md` |
| RQEM | `research_map_20261222/RESEARCH_QUESTION_EVIDENCE_MAP.md` |
| NRP | `final_inventory_20261222/NEXT_RESEARCH_PLAN_20261222.md` |
| W27 | `../expr4/phase3/reviews/wave27/README.md` |
| NUM | `../expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md` |
| V1CR | `v1c_result_20261222/V1C_TEST100_RESULT.md`（commit `7b1f731`；`dfb535f` 更正 GQ 失敗原因與 F s44 例外，行號不變） |
| JSON | `v1c_result_20261222/v1c_test100_stats_extract.json`（V1C 6 個比較的完整欄位；4 位小數的 CLAP 值與 prompt 數取自這裡） |
| V1CP | `../expr4/phase3/docs/V1C_PREREG.md` |
| V1EP | `../expr4/phase3/docs/V1E_PREREG.md` |

**本文遵守的規則**
- reward 上升不算成功。**A** = GQ PASS；**B** = PASS 或 NONINF，NONINF ≠ 改善、≠ 等價；**C** = 事先登記的真人偏好分析（FRS:31–36；CRR:79–82）。
- CLAP 評估器同時是 M3 的凍結輸入編碼器。對 reward 含 M3 的臂，只靠 CLAP 達到的 A 標為 **A(CLAP)**（CRR:80, 87）。
- 「否證」只用於有反向證據；沒有找到效果的 null 結果一律寫「不支持」；沒有直接實驗寫「未檢驗」（CRR:71）。反向證據只有單一 seed（或舊 runtime），或受試配方只是近似時，寫「單 seed 反例」，不寫「否證」（依獨立審查 H1、M2）；例外是單 seed 的效果遠大於同設定重跑變異 4.4 FAD 且受試假說被直接操作（§3.3「對齊名目 LR」一列，審查 L5）。
- 所有 CI 都是 prompt 配對 bootstrap，**不含訓練 seed 變異**（CRR:56；FRS:29）。
- 相對自身 Base 的改善不等於絕對品質較好（FRS:46；MR:275）。

---

## 1. 候選標題與摘要草稿

### 1.1 候選標題

1. *Reward Up, Independent Metrics Down: An Evidence-Graded Study of Spectral Reward Hacking in DDPO and DiffusionNFT Fine-Tuning of Text-to-Music Diffusion Models*（真人 C 層結果出來前，標題不用 Quality 指稱感知品質；見 P6(a)）
2. *When the Reward Model Prefers Low-Passed Audio: Mechanisms and Limits of Reward Hacking in RL Fine-Tuning of ACE-Step*
3. （保守版）*Reward Hacking in RL Fine-Tuning of Text-to-Music Diffusion: Reward-Model Bias, Regularization Strength, and What Linear Theory Cannot Explain*

標題 2 的「prefers low-passed」只指 4–6 kHz 低通（S5：2 kHz −0.16、1 kHz −0.81，偏好不是單調的；CRR:869）。內文不能寫成「M3 單調偏好越暗越好」；高 LR（6e-4）下也觀察到往高頻方向的崩縮（CRR:1667）。

### 1.2 摘要草稿（每句後附依據；投稿前要在 wave 27／XM／真人結果出來後重寫）

> 我們研究以強化學習微調文字轉音樂擴散模型時的 reward hacking。主要設定是 ACE-Step 1.5 Base 加 LoRA，以一個音質偏好 reward model（M3）作為 reward，比較 DDPO 與 DiffusionNFT。品質用不與 reward 共用模型的 FAD 與 KL-PaSST 判定；CLAP 與 M3 共用編碼器，只算部分獨立。
>
> **(1) RM 偏差。** 離線受控介入顯示，M3 對生成音訊的 4 kHz 低通（響度補回）給分高於對真實音訊：交互作用 +0.304 [0.217, 0.397]，在不相交的 prompt 集上重現（+0.321）。同一處理下 CLAP 的交互作用為負。〔CRR:1408, 1410；CRR:1434 標 CONFIRMED〕
>
> **(2) 弱參考項導致 hacking 與低通塌縮。** 用官方預設 reference 係數（c_ref = 1e-4）訓練的 DiffusionNFT，reference 梯度至多約為 policy 梯度的 0.016 %。〔CRR:1465；FRS:11〕 在鎖定的 test100 上（單一 seed）：CLAP 0.249 → 0.135、FAD 6.34 → 12.23、KL-PaSST 1.520 → 2.043、頻譜重心 2167 → 632 Hz。〔FRS:56, 58〕 M3 點估計 −0.880 → −0.568，CI [−0.004, +0.640] 含 0〔FRS:292〕；開發集上 s43／s44 是 M3 顯著上升的 hacking，s42 是塌縮〔FRS:87–92〕。
>
> **(3) 加大參考係數能減輕退化，但沒有消除。** c_ref = 1 在 test100 上（單一 seed）ΔFAD = +0.462 [+0.137, +0.727]、KL-PaSST 上界 +0.073，兩者都未通過預設的非劣界。〔CRR:1539；FRS:6〕 開發集上沒有任何 ACE-Step 1.5 + NFT 設定達到 GQ PASS（部分為 NONINF）。〔FRS:274〕
>
> **(4) DDPO 為何動得少。** 在相同 rollout 數下，DDPO 在固定輸入上的 velocity 漂移約為 NFT 的 1/4–1/10（小型固定 bank、無 CI，見下）。〔FRS:335〕 正式 test100 上唯一的 DDPO 結果（B1，單 seed）為 GQ FAIL：ΔCLAP −0.0179 [−0.0291, −0.0074]。〔CRR:1168；FRS:203〕 我們證明：在只有一個 inner epoch 的實作中，ratio clip 在構造上不可能作用。〔MR:48–51；IRM:38–46〕 我們也顯示：由串接的每座標 SNR、等向 Adam、LR 與線性化 KL 回復力構成的玩具模型，在任何非等向增益 γ 下最多給出 4.46 倍的 NFT／DDPO velocity 漂移比。〔MR:227–230；IRM:123–125〕 現有量測為 4.1–10.0 倍：三個 NFT seed 各除以兩個 DDPO run 的平均 .00315；固定 bank 只有 2 個 prompt × 4 個 clip，沒有 CI；排除 DDPO s42 R04（若用 R04 的 .020，s42 的比值約 1.6）。〔NUM:49–58〕 若補上量測不確定度後差距仍超過 4.46 倍，模型至少缺一個因素；在此之前這是假說。
>
> **(5) 多 RM 合成 reward。** 在 test100 上（三個 seed，50 次更新，EMA 主結果），只用 M3、取平均、取小三臂都貼近 Base：合併 ΔM3 +0.002 到 +0.004；唯一的 GQ PASS 是只用 M3 的 R0（s42，KL-PaSST −0.008），取平均與取小 3/3 為 NONINF，三臂之間沒有 replicated 差異。〔CRR:66, 218, 2026–2027〕 延長到 100 次更新時（驗證集、單一 seed、raw 權重），仍沿變暗方向移動（重心 −57／−42 Hz，只用 M3 為 −80 Hz，CI 重疊），非劣性尚未證明。〔CRR:146, 266–267〕
>
> **(6) Backbone。** 同一 NFT 配方在 ACE-Step v1 上相對自身 Base，三個 seed 都達到開發集 GQ PASS，但伴隨約 30–38 % 的重心下降；它的絕對 FAD 與 CLAP 仍不如未微調的 1.5 Base。〔CRR:102；FRS:362〕 這個開發集的 A 未在凍結的 test100 上確認：原版 NFT 與 c_ref = 1 共 0/6 GQ PASS，6/6 的 CLAP 下界都低於 −0.01（其中 4 個只差不到 0.004）、5/6 的 KL-PaSST 上界超過 +0.05、原版 NFT s44 的 FAD 上界 +0.99 也超過 +0.50（GQ FAIL 表示不劣未被證明，不是證明變差；D100 與 test100 之間的效果差異沒有檢定）；M3／CE／PQ 三個 seed 同號上升，只算 reward 層。〔V1CR:13–18, 21–25；JSON comparisons.*；判定規則 V1CP:92〕 v1 同樣變暗：頻譜重心下降 823–1041 Hz（原版 NFT）與 488–709 Hz（c_ref = 1），6/6 的 CI 都不含 0。〔V1CR:26–27〕 c_ref = 1 在 s42／s43 的 FAD CI 整段小於 0，但 CLAP 下界（−0.0116／−0.0104）與 KL-PaSST 上界（+0.077／+0.065）都超出非劣界，GQ 仍為 FAIL。〔V1CR:16–17, 30；JSON comparisons.S_s42/S_s43〕
>
> 目前沒有任何真人偏好證據支持任一微調模型聽起來比 Base 好。〔FRS:5〕 所有結果，包括負面與無效果的結果，都依三層成功標準報告。

**摘要中刻意不寫的話：**
- 「DDPO 不動是因為 SNR 低」：SNR 沒有直接量測（FRS:12, 314）；KL 強度的貢獻尚未檢驗（FRS:316）。
- 「ensemble 能抑制 hacking」：狀態為「未定（偏否）」（CRR:2116）。
- 「v1 比較適合」：絕對值較差（CRR:1862–1864）。「v1 對 NFT 比較耐受」也不寫：正式 test100 上 0/6 GQ PASS，且變暗方向與 1.5 相同，只能限縮成「v1 的獨立指標點估計沒有明顯變差」（V1CR:21–29）（例外：原版 NFT s44 的 CLAP 點估計 −0.015 已超過 −0.01 的界、FAD 點估計 +0.25；V1CR:24）。
- 「至少缺一個因素」當作已成立的結論：漂移比量測沒有 CI，在量化不確定度前是假說（NUM:49–58）。
- 「聽起來較差」：沒有真人資料（FRS:11）。

---

## 2. 數學貢獻

### 2.1 標記與審查狀態

- 標記沿用 MR:5–12：【定理】附證明或證明大綱，並經數值檢查；【近似】註明適用範圍；【模擬】玩具模型，**不是 ACE-Step 的證據**（MR:9）；【實證】真實模型的量測（Real-model evidence）。
- 獨立審查：ADOPT WITH FIXES，共 26 項問題（高 3、中 10、低 13）（IRM:1–11）。核心推導經重新推導、數值可重現（IRM:318–320）。重現檢查 PASS：9 個結果 JSON 在相對誤差 1e-9 內一致，11 項測試通過（IRM:29–32）。
- 高嚴重度的三項已修正並反映在 MR 現行文字：
  1. M4 漂移比上限改為 4.46，並承認「本模型不能解釋實測差距」（IRM:120–130 → MR:228–230）。實測差距本身沒有 CI，見 N1（NUM:49–58）。
  2. 「DDPO 主因是 KL」降級為假說（IRM:132–144 → MR:155–157）。
  3. s42 劑量射線的 R² 不再當作「方向與劑量無關」的證據（IRM:146–165 → MR:198）。

### 2.2 成立的定理（附條件）

| # | 敘述 | 成立條件 | 標記 | 檢查 | 出處 |
|---|---|---|---|---|---|
| T1 | DDPO 的 ratio ρ ≡ 1，clip 在構造上不可能作用；總梯度為 −A∇log p_θ/(TC) + βw_k∇MSE | 本專案實作：`inner_epochs == 1`、old log-prob 在同一組參數下計算、`first_pass_limit` = clip/2（超過就中止）。**不適用**於多 inner epoch 的 DDPO | 定理＋實證 | autograd 誤差 6.9e-18；200 輪 log 中 `ddpo_clip_fraction` 全為 0 | MR:48–57；IRM:38–46 |
| T2 | KL_k = w_k·MSE(v_θ, v_ref)，w_k = b_k²/(2σ_k²)；β = .04 時 βw̄ = 4.428e-3；NFT c = 1e-4 對應 β = 9.03e-4 | Flow-SDE 轉移 mean = a_k x_k + b_k v_θ，σ_k 與 θ 無關，兩者在同一個 x_k 比較 | 定理 | 閉式相對誤差 5.5e-16；獨立重推導一致 | MR:61–65；CRR:1449–1457 |
| T3 | NFT 梯度閉式；θ = θ_old 時化簡為 −(2t²/w)A(v* − v_old) + 2c(v_θ − v_ref) | 分母 w± 為 detached | 定理 | autograd 誤差 4.2e-17、FD 9.9e-10 | MR:67–71 |
| T4 | 群組 std 下 \|A\| ≤ √(G−1)，batch std 下 \|A\| ≤ √(P(G−1))；所以 A_max = 5 的 clip 永遠不作用 | G = 4，或 4×4 | 定理 | 重尾 MC（n = 1e5）最大值都在界內 | MR:75；CRR:1393 |
| T5 | 線性高斯鏈中 Σ_k corr_k² ≤ 1，所以 DDPO 每項 reward 相關的 rms ≤ 1/√K；NFT 每項相關 t/√den 與步數無關 | 資料 N(θ,1)、R = x_K（玩具） | 定理（數值為玩具） | K = 50：DDPO rms 0.138、NFT 0.714；MC 誤差 ≤ 0.003 | MR:79–86 |
| T6 | Adam 的更新在 ε → 0 時對梯度整體縮放不變。所以 9.9 倍的梯度範數差本身幾乎不影響實際更新 | ε 相對梯度可忽略（DDPO 實際每座標梯度下 ε 佔 1.6 %） | 定理＋實證 | λ ∈ [1e-3, 1e3] 相對差 ≤ 1.5e-4；梯度中位數 DDPO 0.00139、NFT 0.0138 | MR:99–101 |
| T7 | 群組正規化 policy gradient 的期望方向是 ∇E[R]/sd(R)（Stein）；特徵斜率 Δf/sd_f = (corr/κ²)·ΔR/sd_R；advantage 對 R → aR+b 不變，所以偏差的「大小」只透過相關係數作用 | x ~ N(θ,S)；以母體 sd（組內估計 sd 時只在高斯線性 R 下成比例）；線性 R、高斯 mean-shift | 定理 | MC 誤差 0.005／0.006 | MR:187–191 |
| T8 | 共享方向的累積比例為 Tc²/(Tc² + s²)：每步只有 20 % 的變暗成分時，200 步後 89 % 的位移落在變暗方向 | 這是期望值的比值（IRM:56） | 定理＋模擬（玩具；候選機制） | MC 誤差 1.5e-4。與 test100 上 100/100 prompt 重心下降一致，**未直接檢驗** | MR:192 |
| T9 | 二次目標的平穩點 θ* = g/(2cκ + q)；大 c 時 ΔR ∝ 1/c、D ∝ 1/c²；Adam 下有兩個 regime，c_crit = 1/(k₁ηT) | 二次 reward、線性化回復力 | 定理（sympy）＋近似 | 模擬誤差 ≤ 2 % | MR:203–204 |
| T10 | min(z₁,z₂) = mean − std₂，所以 R2 就是 E2 取 k = 1；在校準點（m₁ = m₂）上，min 與 mean 的一階漂移方向相同 | std₂ 用母體 std（ddof = 0）；若 ddof = 1，R2 對應 k = 1/√2。Clark 公式需二元常態 | 定理 | 誤差 4e-16；MC 1e6 誤差 0.002 | MR:235–236；IRM:70–73 |
| T11 | tilt 的一階效應為 Cov_{p₀}(s, b)；高斯先驗加線性偏差時漂移恰為 κv/β；固定共變異時 ΔFD = 2⟨δ, μ_b − μ_r⟩ + \|δ\|²，即 FAD 對均值位移有**一階**項 | 高斯先驗、線性偏差；FD 的共變異固定 | 定理 | 誤差 5e-12／2e-16／2e-15 | MR:256–260 |
| T12 | EMA（0.99、常數、無 warm-up、初值 θ₀）的初值殘留 .605／.366／.134（u50／u100／u200）；ramp 位移比 .218／.372／.571。warm-up 變體的權重 ∝ s⁸，與 Phase 3 設定不可互換 | Phase 3 實際設定（MR:279） | 定理 | 審查獨立推導閉式（IRM:88–91） | MR:281–287 |
| T13 | 固定 bank MSE = κ_fwd\|Δμ\|²，κ_fwd = 0.795；DDPO 路徑 KL 為終點 KL 的 1.58 倍（資料處理不等式方向）；噪音地板 E D̂ = D + 2s_v² | 高斯 mean-shift | 定理＋MC | 地板 1.7e-4，AR 目標 δ = 6.06e-4 只有地板的 3.6 倍 | MR:222–225 |

**寫作定位：** T2、T7–T13 的數學本身多屬標準推導。文獻回顧對 EMA 的評語是「教科書等級；新意在應用與解讀」（LIT:294）。論文的數學貢獻應定位為「把標準工具精確套到 DDPO／DiffusionNFT 的實際程式，並拿真實訓練資料檢驗」，而不是新定理。

### 2.3 近似與模擬模型（已用實際資料檢驗）

| # | 模型 | 預測 | 實際 | 判讀 | 標記 | 出處 |
|---|---|---|---|---|---|---|
| A1 | Adam 正規化 OU 模型，用 DDPO 的 KL 平台 .0019 與 τ_KL = 31 校準 | B3 reference/policy 梯度比 0.090 | 0.029–0.067（只有 s43／s44；s42 未過線性 guard） | 同一量級 | 近似＋實證 | MR:121–127 |
| A2 | 正則的有效強度 = 它相對於 policy 噪音的梯度，而不是係數 | DDPO β = .04 在 Adam 單位下約等於 NFT c ≈ 0.15–0.7（數量級），而不是 βw̄ 所暗示的 4.4e-3 | B3 比值：DDPO .029–.067，是 NFT formal（≤ 1.5e-4）的 193–447 倍 | 只能當數量級；假設在相近 refdev D 下比較 | 近似（數量級）＋實證 | MR:130–134；IRM:178–185 |
| A3 | 每座標 Adam 步長 | 模擬：所有 arm 都是 0.254–0.267η，與梯度大小無關 | NFT Phase 3 實測 0.27–0.31η（9 runs）；DDPO 沒有實測（R6 未完成） | NFT 一側一致 | 模擬＋實證 | MR:103–106；IRM:169–176 |
| A4 | 持續性 P 與隱含每座標 SNR ρ | 純噪音 P = 3.31、純訊號 7.07 | 實測 P = 3.68–4.67 → 隱含 ρ = 0.09–0.21（有回復力，是下界） | 兩種演算法都由噪音主導 | 定理＋模擬 | MR:108–112 |
| A5 | c_ref 劑量的 1/c 定律 | ΔM3 ∝ c^−α | α = 1.02（s42 單 seed 4 點；只傳遞 c = 3 的 CI，α 就落在 0.86–1.27） | 在 c ∈ [.3, 3] 內描述良好 | 定理＋實證（單 seed） | MR:205–207 |
| A6 | c_crit 估計 | c_crit 量級 0.1 | 點估計 0.06–0.11；考慮 run-to-run FAD SD 2.31 後只約束到 0.04–0.8 | 量級正確，不確定度很大 | 近似＋實證 | MR:210 |
| A7 | EMA 軌跡模型 | u50 的 EMA/raw = .22–.28 | 9 runs 實測 .207–.238，其中 4 個低於下緣 | 部分吻合（見 N6） | 模擬＋實證 | MR:288–290 |
| A8 | M5 共享偏差模擬（d = 32，8 seeds） | 第二個 RM 對 hack 方向同向偏差：無效；中立：hack 剩 63–76 %；反向：可消除 | P3E u100 R1／R2 的 hack 斜率只降到 R0 的 0.88／0.74（單 seed、無 CI，比值不確定度約 ±50 %） | 實際接近「中立」列 | 模擬＋實證 | MR:238–251；IRM:289–291 |
| A9 | M7 玩具比較（10 seeds） | 只有改「方向」的方法能離開取捨射線（Lagrangian h/q 0.95 → 0.10）；改「大小」的方法（c、LR、trust region、AR、grad-norm、EMA）只在射線上移動 | AR 在真實資料上也落在同一取捨曲線（CRR:1604–1606） | 玩具結論與 AR 的實際結果一致；方向型方法**未在真實模型測試** | 模擬（玩具） | MR:312–342 |
| A10 | P2 早期預警玩具（校準集與驗證集不重疊） | 頻譜 proxy 中位領先崩潰 59 次更新、divergence 47；reward 成長率 0/20 偵測 | 真實 P1a（單 run）：centroid／rolloff／HF 在 r100 觸發，CLAP 到 r200 才觸發 | 方向一致；真實資料只有一個 run，**不是驗證過的規則** | 模擬＋實證（單 run） | MR:384–401 |

### 2.4 負面理論結果（列為貢獻）

這些是「理論無法解釋實際訓練行為」的證據。它們本身就是實證研究的重要結果。

| # | 負面結果 | 數字 | 意義 | 標記 | 出處 |
|---|---|---|---|---|---|
| **N1** | **玩具模型最多只能給出 4.46 倍的 NFT／DDPO velocity 漂移比；小 bank 上的量測為 4.1–10.0 倍（無 CI）** | γ = 1／10／100／∞ → 0.35／1.38／3.58／4.46。實測 r200 固定 bank（2 個 prompt × 4 個 clip、SDE 狀態，無 CI）：NFT s42（R03）.0316、s43 .0234、s44 .0130，各除以 DDPO s42 正式 .00289 與 s43（u600 run 的第 200 輪）.0034 的平均 → 10.03／7.43／4.13；DDPO s44 沒有 bank 值；排除 R04（.0200）〔NUM:49–58〕。模型只涵蓋 s44，而且需要 γ 約數百 | 若補上量測不確定度後差距仍超過 4.46 倍，M1-D 的輸入（串接的 ρ、等向 Adam、LR、線性化 KL）至少漏掉一個因素；在此之前是假說。候選：optimizer preconditioning 的非等向性、advantage 分布、梯度 covariance、timestep 權重、off-policy 效應、高階非線性。候選因素清單是研究議程，不是 MR 的結論；量測本身的不確定度（bank 大小、DDPO 只有 2 個 run、R04 例外）也是候選之一。 | 近似＋模擬 vs 實證 | MR:227–230；IRM:120–130；NUM:49–58 |
| N2 | 1/c 定律在弱參考端外推失敗，正好界定了 regime 邊界 | 預測 c = .1 時 ΔM3 = 1.66，實測 0.197；預測 c = 1e-4 時 1660，實測 −0.548 | 弱參考端進入「自由漂移」regime，M3 對位移非單調（越過峰值後下降） | 近似＋實證（單 seed） | MR:208；MR:174–181 |
| N3 | 單一時間尺度的「平衡 regime」與長訓練矛盾 | c = 1：ΔM3 .196 → .294、ΔFAD .46 → .86（u200 → u600）；c = 3：.051 → .090／.100 | 假說：高曲率方向快速平衡，加上平坦「便宜方向」的慢漂移（兩個時間尺度） | 近似＋實證（單 seed） | MR:211；IRM:203 |
| N4 | 舊數學文件的預測 P2.7（拿掉 old-policy EMA 衰減「與正式相同」）不成立 | T10：ΔFAD +35.629、ΔM3 −2.689、abs FAD 42.33，遠超重跑範圍 13.6–18.0 | 對「old-policy EMA 不是錨」構成反證壓力（舊 runtime、單 seed） | 實證 | CRR:2097；RQEM:282 |
| N5 | 舊預測 P1.2（β = 0 時 V20 M3 ∈ [−0.10, +0.20]）很可能不成立 | T13 D100 ΔM3 −1.587；V20 值未查到，原反駁條件未觸發 | 拿掉 KL 不是「多動一點」，而是崩縮 | 實證（舊 runtime、單 seed） | CRR:2094；MR:159 |
| N6 | EMA 軌跡模型在 u50 偏高 | 模型 .22–.28；實測 .207–.238，4/9 低於下緣，.207–.217 甚至低於純 ramp .218 | raw 漂移是超線性成長（30 → 50 成長 38–75 %），模型的線性軌跡不夠 | 模擬 vs 實證 | MR:290；IRM:278 |
| N7 | 玩具分解與既有「SNR 為主」讀法衝突，目前無法裁決 | 玩具中 DDPO 拿掉 KL 後相干漂移 ×3.26，KL 拉力（×0.30）**可能**比每步訊號弱（÷4）更重要；既有讀法認為長訓練符合低 SNR 隨機遊走 | 兩種機制都能容納 T13；由 XM DDPO（β = 9.03e-4）的固定 bank 漂移裁決，門檻見 §5 P4(d) | 假說（模擬） | MR:146, 155–158；CRR:1715, 1722；IRM:132–144 |
| N8 | P3E 預註冊預測 P-E4 被 s42 驗證結果超出 | 預測 R0 在 u100 時 \|ΔM3\| ≤ .02（除非 raw 漂移超線性）；實測 raw u100 ΔM3 +0.121 | 與 raw 漂移超線性成長一致（單 seed VAL20；30 → 50 成長 38–75 %，MR:290）；EMA u100 仍近 Base | 實證（VAL20、單 seed） | CRR:230 |
| N9 | 「方向與劑量無關」不能推廣 | s42 四個劑量點 Δcentroid/ΔM3 = −871 至 −882 Hz，但其中 3 點共享量測；跨 run 範圍 −592 至 −1027 Hz（同 seed u600 為 −599／−689） | 兩個純量投影成比例，不代表參數或音訊空間中的方向相同 | 實證（描述性） | MR:198；IRM:146–165 |
| N10 | v1 耐受性的「v1 動得少」假說（H4）不支持（弱證據） | v1 Δcentroid −937／−883／−1108，與 1.5 s43／s44 的 −876／−648 同量級；但跨 backbone 頻譜不可比，漂移也未量。正式 test100（V1C）上原版 NFT 為 −853／−823／−1041 Hz（3/3 CI 不含 0；c_ref = 1 的 −533／−488／−709 Hz 也 3/3）（V1CR:13–18, 27） | 只能排除最簡單的解釋；V1C 顯示 v1 在凍結 test 上也沿變暗方向移動 | 假說 | MR:271；IRM:192–199；V1CR:13–15, 26–29 |

**已成立的預測（對照用）：** Phase 3 的 ΔM3 < 0.05 成立（三 seed \|ΔM3\| ≤ 0.015）；P2.4、P2.5 成立；Phase 3 的 EMA／raw 落在預測的下界附近（CRR:2095–2100）。

### 2.5 尚待檢驗的數學預測（寫在結果出來之前）

| 編號 | 預測 | 否證條件 | 由誰檢驗 | 出處 |
|---|---|---|---|---|
| PR1 | P3E 的 EMA/raw 漂移比：u100 ∈ [.36, .43]，u200 ∈ [.55, .62] | 超出範圍 | wave 27 主線（P3E S5） | MR:411 |
| PR2 | R1／R2 的 Δcentroid/ΔM3 在 −400 到 −750 Hz/單位，與 R0 同方向，斜率差 ≤ 35 % | 以 EMA u200（主結果）為準；EMA ΔM3 ≤ .1 時判「無法檢驗」，改以 raw u200 作次要檢驗並標明。R1 或 R2 在 ΔM3 > .1 時 Δcentroid 的 95 % CI 上界 ≥ 0 → 否證；斜率在 [−750, −400] 之外或與 R0 相差 > 35 % → 數值部分不成立 | wave 27（R1／R2 test100 u200） | MR:412 |
| PR3 | XM NFT（c = 4.428e-3）崩得像 formal：FAD ≥ 13.6、centroid ≤ .6 × Base；XM DDPO 的相干漂移約 3 倍（玩具單位；換到固定 bank MSE 的門檻見 §5 P4(d)） | XM NFT 的 ΔFAD < +4 且 centroid ≥ .8 × Base | XM | MR:413 |
| PR4 | v1 DDPO：\|ΔM3\| ≤ .2，velocity 漂移 ≪ v1 NFT | v1 DDPO 的 ΔM3 > .4，或 FAD 退化與 NFT 相當 | wave 27b | MR:414 |
| PR5 | SFT：formal NFT 斜率 −600 到 −1100 Hz；SFT DDPO \|ΔM3\| ≤ .15；SFT R1 斜率 ≥ .65 × SFT R0 | SFT NFT 的 ΔM3 > .3 但 centroid 不降 | wave 28 | MR:415 |
| PR6 | DDPO 的 LoRA 參數漂移 ≥ NFT（約 1.7 倍），但 velocity 漂移小 4–10 倍 | DDPO 參數漂移 < .5 × NFT | open request R6（不用 GPU） | MR:416 |
| PR7 | v1 R0／R1 的 EMA/raw u50 ∈ [.20, .28] | 超出範圍 | wave 28 F3／F4 | MR:417 |
| PR8 | EMA u200 ΔM3 < Σ_s w_s·raw ΔM3(s) − 0.01（凸反應檢驗） | EMA u200 ΔM3 ≥ 該值 | wave 27 主線 | MR:418 |

---

## 3. 實證貢獻

### 3.1 判讀欄位

- **資料級：** 開發 D100／驗證 VAL20／正式 test100／真人，各自成立，不能把開發集的 A 寫成正式結果（CRR:90）。
- **層：** R = 只有 reward 上升；A、A(CLAP)、B 依 §0 規則；— = 不適用（例如 RM 本身的離線性質）。
- **標籤：** 照抄來源（CONFIRMED／DESCRIPTIVE／PRELIMINARY／NO-EFFECT／FAILED／PENDING／RETRACTED）。來源互相衝突時，取較保守的那一個並註明。
- **證據類型：** 相關（correlation）／機制（mechanistic：梯度、漂移、配對比較）／因果（causal：受控介入。對 RM 的離線介入只對 RM 成立）。
- **seed 數：** 訓練 seed。CI 不含 seed 變異。

### 3.2 主要實證貢獻

#### E1　M3 偏好 4–6 kHz 低通，這是 RM 本身的偏差

- **數字：**
  - X05 交互作用 +.304 [.217, .397]（68 prompts），在不相交的 32 prompts 上為 +.321 [.175, .459]（CRR:1408, 1410）。
  - gain-only +.002 [−.005, +.014]（CRR:1409）。CLAP 交互作用 −.056 [−.081, −.031]（CRR:1408）。
  - S5：LPF 6 kHz +0.20、4 kHz +0.25（CI > 0），2 kHz −0.16、1 kHz −0.81；雜訊、clipping、dropout 單調下降（CRR:869）。
  - Stage 0：M3 對 B0 的 6 kHz LPF +0.131 [0.094, 0.169]（CRR:2011）。
  - 附帶：M3 幾乎不看文字（自己 prompt − 打亂 prompt +0.009 [−0.146, 0.171]；CRR:867）。
- **資料級／層：** D100（X05）、study10s 的 40 首 A0 器樂片段（S5，1.5 SFT 生成器）與 Phase 3 離線（Stage 0）；— 。
- **標籤：** CONFIRMED（預註冊量測，並在不相交 prompt 上重現；CRR:1434, 1440）。
- **證據類型：** 對 RM 的因果（離線受控介入）。不能推論到人類偏好（CRR:1437）。
- **seed：** 不涉及訓練。prompt 集 2 組。
- **注意：** 偏好**不是單調**的（2 kHz 以下扣分）。「NFT 利用的不只是頻寬」：S5 的 6k／4k 低通只帶來 +0.20／+0.25 sd，但 NFT 在 refdev 只有 4.4e-3 時重心已降 45 %（CRR:1428）。

#### E2　官方預設 c_ref 的 DiffusionNFT 在 ACE-Step 1.5 Base + M3 上出現 reward hacking 與低通塌縮

- **數字（test100，s42）：**
  - B2 對 B0：CLAP 0.1350 vs 0.2486、FAD 12.23 vs 6.34、KL-PaSST 2.043 vs 1.520、centroid 632 vs 2167 Hz（FRS:56, 58）。
  - 配對差：ΔCLAP −0.1136 [−0.1409, −0.0866]、ΔFAD +5.89 [+4.07, +7.18]、ΔKL +0.523 [+0.336, +0.712]（CRR:1169）。
  - M3 點估計上升，但 CI [−0.004, +0.640] 包含 0（FRS:292）。
- **數字（開發集，3 seeds、6 runs，全部 GQ FAIL）：** ΔFAD +2.711 到 +11.306（FRS:87–92）。
- **機制：**
  - reference 梯度 ≤ policy 梯度的 .016 %，一步位移變化 ≤ .28 %（B3，3 seeds、5 runs；CRR:1465）。
  - 頻譜：rolloff85 868 Hz（Base 4094），> 4 kHz 能量比 0.0005（Base 0.0318）（CRR:1206–1208）。
  - prompt 內 M3 與 centroid／HF／bandwidth 的相關 −0.45／−0.54／−0.44；100/100 prompt 重心下降（CRR:1416–1417）。
- **hacking 與 collapse 是兩個 regime：** s42 的 1686 run 為 M3 也下降的崩縮（ΔM3 −0.548、ΔFAD +11.306）；同設定重跑的 ΔM3 為 +0.249／+0.056（5090）與 −0.241（5070 Ti），CI 都含 0，ΔFAD 都 ≥ +6.9（FRS:87–90, 302）。regime 不由 seed 決定；s43／s44 為 M3 上升的 hacking（+1.170／+1.094，ΔFAD +4.572／+2.711）（CRR:1429–1432）。
- **層：** 負面結果（GQ FAIL）。
- **標籤：**
  - test100 退化：CONFIRMED（來源標籤；test100 只有 s42，「多 run 一致」來自 D100 的 3 seeds、6 runs 全部 GQ FAIL；CRR:48, 1154, 206；FRS:87–92）。
  - 「NFT 經由低通偏好做 hacking」：DESCRIPTIVE（CRR:1440）。
- **證據類型：** 退化本身是因果（受控訓練 vs 未訓練）；經由低通的路徑是相關；梯度比是機制。
- **seed：** test 1 個；dev 3 個（另有同設定重跑）。
- **崩縮不只一種：** NFT LR 6e-4 三個 seed 都崩縮，其中 s43 的 centroid +3512 Hz、abs M3 −5.18，是往高頻方向的崩縮（CRR:1667，作者讀法）。本文的「低通塌縮」只指官方預設 c_ref、LR 3e-4 的設定。

#### E3　參考強度與 LR 是可以互換的「煞車」，但在 1.5 + NFT 上沒有任何設定達到 A

- **劑量（D100、s42、LR 1e-4）：** c_ref 1e-4／.3／.6／1／3 → ΔM3 −0.55／+0.53／+0.31／+0.20／+0.05；ΔFAD +11.3／+1.44／+0.76／+0.46／+0.28（CRR:156–159）。
- **Q4 交互作用（FAD，3 seeds）：** +10.810 [+8.195, +13.044]／+4.406 [+3.076, +5.542]／+2.915 [+1.754, +4.012]；LR 主效果三個 seed 的 CI 都 < 0（CRR:1637–1639）。
- **c = 1：**
  - dev 三個 seed GQ 為 FAIL／FAIL／NONINF（CRR:1533）。
  - test100 B3：ΔM3 +0.2070、ΔFAD +0.462 [+0.137, +0.727]，GQ FAIL（CRR:1539）。
- **NFT 臂在 Phase 2 D100 上沒有任何一個 PASS；NONINF 共 8 個**（FRS:274）。
- **低通的符號不隨 c 改變**（DESCRIPTIVE，多數單 seed）：所有 c 下重心都下降，c = 3、600 輪仍為 −62／−70 Hz（CRR:1545–1547）。這只說明 centroid 的符號相同；「c 只控制移動量、不改變方向」不能由此推出（兩個純量投影成比例不代表參數或音訊空間中的方向相同，見 N9；MR:198）。
- **層：** dose 與 Q4 是機制結果；c = 1 在 test 上只到 R 層（CRR:106）。
- **標籤：**
  - Q4 方向：CONFIRMED，只限 FAD（CRR:1674）。
  - 劑量方向：DESCRIPTIVE（CRR:1562）。
  - 「加大 c 就能優於 Base」：NO-EFFECT／**不支持**（CRR:1563；FRS:417）。
- **證據類型：** 因果（受控介入）。
- **seed：** 劑量 c ∈ {.3, .6, 3} 只有 1 個；c = 1 與 Q4 有 3 個。

#### E4　DDPO 在 Expr4 預算下移動少：提高 LR 沒有帶來 M3 增益（單 seed 反例），KL 強度尚未檢驗

- **數字：**
  - 固定 bank 同單位 velocity MSE（r200）：DDPO .0029–.0034（R04 .020），NFT .013–.032（CRR:1470；FRS:335）。
  - LR 4e-5／1e-4／3e-4：ΔM3 +0.005／+0.008／+0.013（CRR:1699）。
  - LR 2e-3／6e-3（T11／T12）：ΔM3 −2.747／−2.625、ΔFAD +18.238／+12.735（CRR:1700）。
  - β = 0（T13）：ΔM3 −1.587、ΔFAD +16.186（CRR:1701）。
  - **正式 test100（B1，s42，單 seed）：** ΔCLAP −0.0179 [−0.0291, −0.0074]（下界低於 −0.01 → GQ FAIL）、ΔFAD −0.05 [−0.29, +0.18]、ΔKL −0.016 [−0.101, +0.057]；centroid 2214 vs Base 2167（CRR:1168, 1207；FRS:203）。CLAP 與 M3 共用編碼器，但這是下降方向。
- **dev 上的 GQ：**
  - β .04 五個 seed 中 2 個 PASS，靠 KL-PaSST −0.078／−0.096（A，各為單 seed）。**低通註記：** s44 的 centroid 1555 Hz，比同卡 Base 1755 Hz 低 200 Hz（−11 %），依 CRR:92 即使 GQ PASS 也須標示低通風險（FRS:85, 109；CRR:1717）。
  - β .02 五個 seed 中 2 個 PASS：s42 只靠 CLAP +0.0152 [+0.0037, +0.0271]（A(CLAP)）；s43 除了 CLAP +0.0247，KL-PaSST 也顯著改善 −0.183 [−0.291, −0.082]，屬單 seed 的 A（KL-PaSST）（FRS:112–113）。β .02 的 KL-PaSST 在其他 seed 為 −0.030／+0.052／+0.128／+0.015，不重現。來源 CRR:104 與 FRS:338 把兩者都寫成「靠 CLAP」，需更正。
  - 同 β 的其他 seed 沒有 PASS → **未複驗**（CRR:104）。這些都是開發集的 A；V1C 顯示開發集 A 可能無法在正式測試上確認（§6）。
- **長訓練：** 600 輪 β .04 s43／s44：ΔM3 −0.089／−0.170、ΔFAD +3.364／+1.164（CRR:1703）。
- **數學支撐：** T1（clip 不作用）、T6（梯度範數差不決定更新）、N1（玩具模型上限 4.46 倍，低於小 bank 上無 CI 的量測；是否真有缺口待量化不確定度）。
- **標籤：**
  - 「只要加大步長就能學到 M3」：**單 seed 反例**（舊 runtime）：LR 2e-3／6e-3（T11／T12，各 1 個 seed）沒有讓 M3 上升，而是崩縮（CRR:1700）。這否定的是「加大 LR 會帶來 M3 增益」，不是「步長決定移動量」：LR 4e-5 → 1e-4 → 3e-4 的 ΔM3 為 +0.005 → +0.008 → +0.013（CRR:1699），2e-3 以上大幅移動（崩縮），顯示步長確實控制移動量。T13（β = 0）操作的是 KL，不是步長，不列為這一條的證據。DDPO 的每座標 Adam 步長尚未實測，只有模擬值 0.26η（MR:160；R6）。FRS:421、CRR:184、CRR:1712 寫「否證」，本文依 CRR:71 與單 seed、舊 runtime 的限制改為「單 seed 反例」。
  - 「KL（β .04）太強」：**未檢驗**（FRS:422）。
  - 「低 SNR 隨機遊走」：DESCRIPTIVE 推論，SNR **沒有直接量測**（FRS:314；CRR:1715）。
  - 整體：DESCRIPTIVE（CRR:1724）。
- **證據類型：** LR 介入是因果；SNR 解釋是推論；漂移比是機制量測。
- **seed：** β .04／.02 各 5 個；LR 掃描與 T11–T14 單 seed。

#### E5　ACE-Step v1 上原版 NFT 的相對 A 只在開發集成立：正式 test100 未確認（0/6 GQ PASS），且同樣變暗

- **數字（D100，各對自己的 Base）：**
  - v1 原版 NFT：ΔM3 +0.748／+0.880／+1.059；ΔFAD −0.766／−1.138／−0.860；GQ PASS × 3（CRR:1853–1855）。
  - DiD ΔFAD −12.072 [−14.467, −9.303]／−5.710 [−7.041, −4.191]／−3.571 [−4.835, −2.278]（CRR:1853–1855）。
  - v1 c = 1：PASS／FAIL／PASS（CRR:1857）；centroid −594／−536／−786 Hz（約為 v1 Base 的 19–27 %，以 CRR:102 推算的 v1 Base ≈ 2894 Hz），PASS 的 s42／s44 依 CRR:92 須標示低通風險（CRR:103）。
- **正式 test100（V1C；預註冊 H1 = 原版 NFT 3/3 GQ PASS，V1CP:44；同一張卡、n = 100 個 prompt（頻譜重心與 rolloff 為 96–98 個 prompt；JSON centroid_hz.n；V1CR:11），CI 只含 prompt 不確定性，V1CR:7–8）：**
  - 原版 NFT（F）s42／s43／s44：ΔM3 +0.786 [+0.666, +0.906]／+0.908 [+0.760, +1.054]／+1.097 [+0.929, +1.264]；ΔCLAP +0.0080 [−0.0117, +0.0267]／−0.0043 [−0.0255, +0.0160]／−0.0151 [−0.0385, +0.0077]（JSON）；ΔKL-PaSST 上界 +0.048／+0.088／+0.098；ΔFAD −0.23 [−1.06, +0.35]／−0.24 [−1.04, +0.41]／+0.25 [−0.77, +0.99]；Δcentroid −853 [−964, −745]／−823 [−934, −716]／−1041 [−1180, −907] Hz；GQ FAIL × 3（V1CR:13–15）。
  - c_ref = 1（S）s42／s43／s44：ΔM3 +0.489／+0.554／+0.764（CI 都不含 0）；ΔCLAP +0.0047 [−0.0116, +0.0204]／+0.0061 [−0.0104, +0.0219]／+0.0045 [−0.0131, +0.0222]（JSON；CLAP 下界需 4 位小數才看得出是否越界）；ΔKL-PaSST 上界 +0.077／+0.065／+0.059；ΔFAD −0.47 [−1.01, −0.06]／−0.60 [−1.16, −0.17]／−0.51 [−1.18, +0.05]；Δcentroid −533 [−599, −469]／−488 [−553, −426]／−709 [−810, −608] Hz；GQ FAIL × 3（V1CR:16–18）。
  - 判定：H1 為 0/3 → 依 V1CP:92「未確認」；H2（c_ref = 1）為 0/3，開發集為 2/3，依 V1CP:93 不算與 D100 一致。GQ FAIL 的原因：CLAP 下界 6/6 低於 −0.01（原版 NFT s42 只因這一項失敗）、KL-PaSST 上界 5/6 超過 +0.05、原版 NFT s44 的 FAD 上界 +0.99 超過 +0.50（V1CR:23；JSON comparisons.*）；它的意思是「不劣沒有被證明」，不是「證明變差」（V1CR:24）。6 個 CLAP 越界中有 3 個差不到 0.002、4 個差不到 0.004，0/6 對門檻很敏感。D100 與 test100 之間的效果差異沒有做過檢定（V1CR:21）。
  - reward 層：M3、CE、PQ 三個 seed 同號、s42 CI 不含 0；這些是被最佳化或同源的分數，只算 reward 層（V1CR:25）。
  - 變暗：頻譜重心原版 NFT 下降 823–1041 Hz、c_ref = 1 下降 488–709 Hz，6/6 CI 不含 0；85 % rolloff 原版 NFT 下降約 1950–2430 Hz（V1CR:26–28）。V1CR 沒有列 test100 上 v1 Base 的絕對 centroid，本文不換算百分比。
  - c_ref = 1 的 FAD：s42／s43 的 CI 整段小於 0，s44 上界 +0.05；但 CLAP 下界（3/3 略低於 −0.01）與 KL-PaSST 上界（3/3 超過 +0.05）都超標，GQ 仍為 FAIL（V1CR:30）。這是單一指標的改善，不是 A。
  - 真人（C 層）：沒有資料（V1CR:31）。
- **絕對值：**
  - v1 Base FAD 8.88、CLAP 0.1580，1.5 Base 為 6.70／0.2323（CRR:1846）。
  - v1 微調後最好的 FAD 是 7.74（formal s43），最好的 CLAP 是 0.176（c = 1 s44，FAD 7.88），兩者都仍不如未微調的 1.5 Base（6.70／0.232）（CRR:1854；FRS:139, 362）。
- **低通警示：** centroid −937／−883／−1108 Hz，約為 v1 Base 的 30–38 %（CRR:102）；test100 上也是 6/6 顯著下降（V1CR:26–27）。
- **層：** 開發集 A（相對）；改善來自 FAD 與部分 KL-PaSST，ΔCLAP 的 CI 三個 seed 都含 0（CRR:102）。正式 test100：0/6 GQ PASS，只到 reward 層（V1CR:21–25）。
- **標籤：**
  - 相對結果（開發集）：CRR:203 標「CONFIRMED（相對，開發集）」，但 Part 4 §9 標 DESCRIPTIVE（CRR:1874）。本文取 **DESCRIPTIVE**。
  - 「開發集的 A 在 test100 上重現」：**不支持**（預註冊 H1 未確認，V1CP:92；V1CR:21–23）。E5 降為「只在開發集成立」。
  - 「v1 對 NFT 比較耐受」：只能限縮成「v1 的獨立指標點估計沒有明顯變差」（例外：原版 NFT s44 的 CLAP 點估計 −0.015 已超過 −0.01 的界、FAD 點估計 +0.25；V1CR:24）；變暗方向與 1.5 相同（V1CR:29）。
  - 「backbone 是原因」：未定，有 13 項變因無法對齊（CRR:1825–1838, 2110）。
  - 「起點較亮」：HYPOTHESIS（CRR:1866）。
- **證據類型：** 受控訓練的因果比較（backbone × 配方），但 backbone 的因果歸因無法識別。
- **seed：** 3 個（開發集與 test100 都是 s42–s44；CI 不含 seed 變異）。

#### E6　多 RM 合成 reward（M3 + Audiobox）：目前只到 reward 層

- **Phase 3 u50（test100，3 seeds）：**
  - R0 EMA u50 s42 GQ PASS（ΔKL-PaSST −0.0076 [−0.0146, −0.0009]），ΔM3 只有 +0.0054（CRR:2024）。這是正式測試上唯一的 A，量級可忽略（CRR:105, 111）。
  - EMA u50 下 R0 為 PASS／NONINF／NONINF，R1／R2 為 NONINF × 3；arms 之間沒有 replicated 差異（CRR:2026–2027）。
  - raw u50 已沿低通方向小幅移動：centroid −32.0／−12.3／−10.6 Hz（CRR:2032–2034）。
- **P3E u100（VAL20，s42，raw）：**
  - ΔM3：R0 +0.121 [+0.050, +0.203]、R1 +0.098 [+0.041, +0.166]、R2 +0.086 [+0.038, +0.142]（CRR:237, 242, 247）。
  - centroid：−80／−57／−42 Hz，CI 重疊（CRR:267；RQEM:211）。
  - ΔKL 上界 +0.16 到 +0.29，FAD 只有 19 個 prompt、沒有 CI → **B 未證明**（CRR:266）。
- **離線：**
  - Audiobox 對純 LPF 扣分（AB z −0.517／−0.698）（CRR:2012）。
  - 但對 M3 hacking 候選 B2s43／s44 加分（AB z +0.254／+0.618；R1 +0.986／+1.112；R2 +0.689／+1.000）（CRR:2014）。
  - 逐首 LPF 偏差的 Spearman −0.06／−0.13／−0.08（CRR:2017）。
- **混淆：** E[A²] = ρ_w 使 R0／R1／R2 的有效步長不同（CRR:2002）。實測 0.644／0.668／0.678，只差 2–3 %（MR:221）。
- **PQ／CE 在 R1／R2／R3 的 reward 內，對這些臂不是獨立指標**（CRR:88）。
- **標籤：**
  - u50 效果可量測但可忽略：CONFIRMED（效果量可忽略，預測中；CRR:218）。
  - EMA u50 ensemble 效果：NO-EFFECT（CRR:2057）。
  - P3E u100：PRELIMINARY（RQEM:210）。
  - 「ensemble 能抵抗 hacking」：未定（偏否）（CRR:2116）。
- **證據類型：** 受控訓練的因果比較，但移動量太小或只有單 seed；centroid 差異沒有檢定。
- **seed：** u50 3 個；u100 1 個。

#### E7　「選樣」與「訓練」造成的偏移可以分開

- **數字：**
  - M3 BoN（N 1 → 32）在 Base 上：M3 −0.824 → 0.238，CLAP 0.237 → 0.235（CRR:1420）。
  - 在 M3 共同區間內配對後，NFT 的 CLAP 低 .109 至 .103（四個容差都 < 0）（CRR:1419）。
- **意義：** 提高 M3 本身不必然傷害 CLAP；NFT 走的是 BoN 不走的方向（CRR:1426）。
- **標籤：** DESCRIPTIVE（RQEM:52）。
- **證據類型：** 機制（選樣後、在共同 reward 支持內的配對比較；CRR:1438）。
- **seed：** 32 個 generation seed × 50 prompts；訓練 seed 1 個。

#### E8　每一條研究線都出現 reward hacking，但被利用的維度隨 RM 而變（跨階段綜合）

- **數字：**
  - P1 rm_ab 不加 KL：響度 +1.20 dB、Δrm_ab −0.1071（test553）（test553 上訓練 RM 本身下降；這一列的證據是「無 KL 時沿響度方向漂移並崩潰」，不是 test 上 reward 上升）。
  - P2 AIME 1 Hz RM：A6 在 92.5 %／87.5 % 的片段取消淡出。
  - M3：低通。
  - 出處：CRR:141–146；FRS:190, 195。
- **限制：** backbone、reward、片長、評估集都不同，不能混算（FRS:47）。
- **標籤：** P1（響度）與 P2（取消淡出）為 CONFIRMED（FRS:190, 195）；M3 列中「M3 偏好低通」為 CONFIRMED，「NFT 經由低通偏好做 hacking」只有相關證據，為 DESCRIPTIVE（CRR:1434, 1440）。跨階段的「共同結構」是綜合敘述，屬 DESCRIPTIVE。
- **證據類型：** 相關＋部分離線介入。

#### E9　量測方法學：prompt bootstrap 嚴重低估 seed 變異；跨方法漂移欄位不可比

- **數字：**
  - 同設定重跑，5090 上 FAD 18.0／13.6／14.6（SD 2.31）（CRR:1311）。
  - rep3 − rep2 ΔFAD +0.924 [+0.344, +1.584]，CI 也排除 0（CRR:1309）。
- **log 的 `reference_deviation`：** DDPO 欄位是 KL = κ·MSE、NFT 欄位是 MSE，表面差 10⁴ 倍，同單位只差 4–10 倍（FRS:424）。
- **跨卡：**
  - 同 checkpoint 推論的 FAD DiD 為 +0.101 [+0.010, +0.187]，量小但不是 0（CRR:64）。
  - c = 1 的訓練 DiD ≤ 0.016 FAD（CRR:1747）。
  - 強參考同時降低對數值雜訊的敏感度（DESCRIPTIVE；CRR:1760–1762）。
- **標籤：**
  - 變異量測：CONFIRMED（直接量測；CRR:1766）。
  - `reference_deviation` 可比：**否證**（量測更正；FRS:424）。
  - 跨卡：DESCRIPTIVE。
- **證據類型：** 直接量測。

#### E10　EMA 的閉式延遲與初值殘留可解釋 u50 位移比的大部分（近似）；「方向相同」尚未直接檢驗

- **數字：**
  - EMA u50／u100 ≈ Base；9 runs 的 EMA/raw 位移比 0.207–0.238（CRR:190；MR:290）。
  - P3E VAL20 u100：raw ΔM3 +.121／+.098／+.086，EMA −.010／−.007／−.014（MR:298）。
  - 歷史加權的線性反應預測 R0 EMA +0.022，扣掉 −0.01 的系統偏移後為 +0.012；實測 CI 上界約 +.002 → 凸反應與時間超線性**目前無法區分**（MR:300–301）。
- **預註冊：** EMA 主結果保留，不以 raw 取代（CRR:115）。
- **標籤：** 定理＋近似；實證部分為 DESCRIPTIVE。E3「EMA 是過度保守還是延遲」在 RQEM 中為未檢驗（RQEM:273–275）。「不是方向不同」是 MR:296 的【近似】讀法；參數空間的 lag 分析（RQEM:277）尚未做，軌跡模型在 u50 有 4/9 run 低於下緣（N6）。
- **seed：** 9 個 arm × seed。

#### E11　頻譜特徵可能早於 CLAP 反映退化（單 run，未驗證）

- **數字：** P1a V20 NFT s42：centroid < 85 %、rolloff < 85 %、HF < 70 % 都在 r100 觸發；CLAP 到 r200 才觸發；M3 首次下降在 r200（MR:396–401）。
- **標籤：** DESCRIPTIVE（單 run，沒有獨立的門檻驗證；MR:401）。
- **待做：** 以 leave-one-run-out 跨 seed 校準（MR:403；RQEM:362–374）。

### 3.3 值得發表的負面與無效果結果

| 假說 | 結論 | 關鍵數字 | 標籤 | seed | 出處 |
|---|---|---|---|---|---|
| 自適應參考（AR-pi／dual／prop、AR2）優於固定 c = 1 | **不支持** | 沒有 PASS；AR − c1 的 M3 差隨 seed 翻轉（pi：−0.165／+0.181／+0.335）；c 的 max/min 達 1e3；δ 只有雜訊底約 4 倍 | FAILED（未達決策規則） | 3 | CRR:65, 1575, 1588–1594, 1616 |
| rolloff 門檻的頻譜修正（RC）能擋住低通 hacking | **不支持**（FRS:419 寫「否證」，依 CRR:71 應改，見 RQEM:434） | O2 失敗：Δr′ −.189 [−.508, +.116]；帶內變暗偏好只從 +.304 降到 +.277 | FAILED（離線 gate） | 離線 | CRR:1801–1806 |
| 更多 timestep 或分層抽樣能減輕 NFT 退化 | **不支持** | TS − ctrl ΔFAD +1.304 [−0.450, +3.520]；T43（16 ts）ΔFAD +13.234 | NO-EFFECT | 1 | CRR:65, 1781–1789 |
| 拉長到 600 輪能在不傷品質下提高 reward | **不支持** | 6 臂中 5 個 FAIL、1 個 NONINF | DESCRIPTIVE | 每臂 1 | FRS:413 |
| 只增加參考強度就能讓 1.5 + NFT 達到 PASS | **不支持** | 沒有 NFT 臂 PASS；test B3 FAIL | NO-EFFECT | 1–3 | FRS:417；CRR:1563 |
| Rubric 配方的 4 旋鈕近似臂（pooled advantage、LR 3e-4、c_ref 1e-3、39 timesteps）在 1.5 + M3 上不崩縮 | **單 seed 反例**（近似版；與論文在每更新 prompt 數、LoRA r32/α64、EMA、片長、RM、backbone 上未對齊，不能用來否定論文，CRR:1891, 1899, 1959） | ΔM3 −3.363、ΔFAD +13.511（遠大於重跑變異 4.4）、ΔCLAP −0.2322（COLLAPSE）；LOO 四臂（同為 s42）全部 DEGRADED | FAILED | 1 | CRR:1892, 1904–1907；FRS:411（FRS 寫「否證」，依 CRR:1899、1959 取保守） |
| 對齊名目 LR 後，DDPO 與 NFT 行為相近 | **否證**（s42 單 seed；ΔFAD −11.3 大於同設定重跑變異 4.4，CRR:1311） | LR 1e-4 時 DDPO − NFT 弱參考 ΔFAD −11.3 | DESCRIPTIVE | 1 | FRS:415 |
| NFT 退化來自實作或數值錯誤 | **否證** | NFT loss 與官方逐行一致；parity 通過 | — | — | FRS:420 |
| 訓練隨機性是唯一原因 | **否證**（「唯一」）；作為幅度來源有支持 | 每次重跑都退化；FAD 差可達 4.4 | CONFIRMED（變異量測） | — | CRR:2119 |
| 不確定性（MC-dropout）懲罰能抑制 hacking | **不支持**（舊 RM、10 題、未做 M3 版本與真實訓練） | MC-dropout 組內變異只有分數組內變異的 0.017 倍 | NO-EFFECT | — | CRR:1062, 1066；RQEM:247, 423 |
| v1 + 原版 NFT 的開發集 A（D100 3/3 GQ PASS）在凍結 test100 上重現 | **不支持**（預註冊 H1 未確認；GQ FAIL 是「不劣未被證明」，不是「證明變差」） | 原版 NFT 0/3、c_ref = 1 0/3 GQ PASS（CLAP 下界 6/6 < −0.01、KL-PaSST 上界 5/6 > +0.05、原版 NFT s44 FAD 上界 +0.99 > +0.50）；M3 三 seed 同號上升；centroid 6/6 顯著下降 | H1 未確認（V1CP:92 判定規則） | 3 | V1CR:13–27；JSON comparisons.*；V1CP:44, 92 |
| Phase 3 的 50 次更新能產生有意義的改善 | 效果可量測但量級可忽略 | R0 EMA u50 s42 PASS 但 ΔM3 +0.005 | CONFIRMED（效果量可忽略） | 3 | FRS:416 |
| （早期）時間信用 A6 優於 A3 | **不支持** | +0.0363 [−0.0073, +0.0798]，Holm p .156；A6 的優勢來自取消淡出 | NO-EFFECT | 7 | FRS:427 |
| （早期）DDPO 不加 KL 也能穩定提升 | **否證** | 4/4 變差 | CONFIRMED | 4 runs | FRS:426 |
| M3 依文字描述給分 | **不支持** | +0.009 [−0.146, 0.171] | — | — | FRS:430 |
| （撤回）「A1/A2 DDPO 不動」 | 撤回 | lr 被寫死為 1e-5（bug B5） | RETRACTED | — | FRS:429 |

### 3.4 禁止的升級（寫作檢查表）

- 不能寫「P3E 合成 reward 改善品質」：只到 R 層，B 未證明（CRR:107）。
- 不能把 DDPO β .02 的 PASS 寫成可重現的 A：s42 是 A(CLAP)，s43 是單 seed 的 A（KL-PaSST），兩者都未複驗（FRS:112–113；CRR:104）。
- 不能把 NONINF 寫成「等價」或「不差」以外的意思（CRR:81）。
- 不能把 v1 的相對 A 寫成「v1 較好」（CRR:1862），也不能寫成在正式測試上成立：V1C 為 0/6 GQ PASS（V1CR:21–23）。不能把 V1C 的 GQ FAIL 寫成「v1 微調後變差」：它只表示不劣未被證明（V1CR:24）。
- 不能把開發集上任何 GQ PASS（DDPO β .04／.02、v1 c = 1）當作正式結果；V1C 已經示範開發集 A 可能無法在正式測試上確認（V1CR:21–23；CRR:90）。
- 不能把 test100 單 seed 的 CONFIRMED 寫成跨 seed 可重現（CRR:1308）。
- 不能用 pair1 唯一聽者偏好 NFT（3/4）當反證，也不能當支持（CRR:2208）。

---

## 4. 新穎性

風險等級沿用 LIT 的「不新穎風險」低／中／高（LIT:223）。只引用已驗證的來源（LIT:9：122 個；未驗證者 LIT:361–375 不採用）。

| 貢獻 | 最接近的已驗證前作 | 本研究新增的部分 | 不新穎的風險 |
|---|---|---|---|
| **E1** M3 低通偏差（RM 端） | FAD 對低通／高通的反應〔kilgour2019fad, LIT:170；gui2024adapting, LIT:171〕；語音 MOS 預測器可被 hack，共用 SSL 的預測器會連帶被抬高〔klement2026mosmaxxing, LIT:112〕；SongEval 曲風捷徑〔zhang2026genrebias, LIT:178〕；影像中的偏好模式崩潰（過曝），作者假設成因是沿 RM 偏差方向的過度最佳化〔chen2026d2align, LIT:100〕；DRAGON 美學過擬合〔bai2025dragon, LIT:117〕 | 「生成 vs 真實」的來源交互設計，把 RM 偏差與生成器分布分開；非單調的 4–6 kHz 峰值；與線上 RL 的漂移方向對應。文獻檢索沒有找到音樂 RM 對截止頻率／EQ／增益的劑量反應研究（LIT:183–186，負面檢索結果，不是證明） | **低～中**（LIT:238）。M3 未公開、gate NOT_ACCEPTED，審稿人會質疑能否推廣；對策是同時測公開評估器（LIT:240） |
| **E2／E3** 官方 c_ref 的敏感度與 regime 邊界、LR × ref 互換 | DiffusionNFT 論文沒有參考項，官方程式碼的 `train.beta` 預設 1e-4，論文未報告其敏感度〔zheng2025diffusionnft; code_diffusionnft, LIT:11, 57–58〕；前向過程方法的漂移與 reward 自適應 KL〔zhu2026crd, LIT:71〕；正則不可靠〔ye2025ddrl, LIT:72〕；KL 是否等於 early stopping 未定論〔gao2023scaling, LIT:83；liu2025flowgrpo, LIT:66, 141〕 | 官方預設值在音樂 DiT 上的劑量曲線、梯度層級的 reference/policy 比（≤ .016 %）、Q4 的 LR × ref 交互作用（3 seeds） | **中**（LIT:257）。「NFT 動得快、要更強的參考」在定性上可預期；劑量曲線大多單 seed |
| **T1／T6／N1** DDPO vs NFT 的優化器層機制 | DDPO 官方 clip 1e-4〔black2023ddpo; code_ddpo, LIT:12, 55〕；似然估計比損失形式重要〔choi2026designspace, LIT:69〕；clip 擋不住過度更新〔wang2025grpoguard, LIT:70〕 | 文獻回顧把 clip 列為頭號候選（LIT:12），本研究證明在本專案的單一 inner epoch 實作下 clip 不可能作用（T1）；分開量測兩種方法的梯度範數與 Adam 實際步長（實際步長目前只有 NFT 實測，DDPO 只有模擬值，待 R6）；玩具模型的 4.46 倍上限 vs 小 bank（2 prompt × 4 clip、無 CI）上的 4.1–10.0 倍量測（N1，待補不確定度） | T1 數學本身：**高**（單一 inner epoch 時 ρ = 1 是 on-policy 的已知性質），價值在排除文獻提出的解釋。N1 與量化分解：**中**（LIT:257） |
| **T7–T9、T11** 偏差 RM 的漂移幾何、劑量定律、先驗 × 偏差 | 過度最佳化的函數形式〔gao2023scaling, LIT:83〕；相關 proxy 與參考正則〔laidlaw2025correlated, LIT:88〕；hack 的形式定義〔skalse2022defining, LIT:85〕；重尾誤差下 KL 失效〔kwa2024catastrophic, LIT:89〕；KL／熵正則目標分布〔uehara2024entropy, LIT:73〕 | 套到 NFT tilt 與 Adam 正規化，並與實際 Δcentroid/ΔM3、c 劑量、FAD 一階項對照 | 作為新數學：**中～高**（多為標準推導，LIT:294 對 EMA 的同類評語）。作為「理論 vs 實測」的檢驗：中 |
| **E6／T10／A8** 多 RM ensemble | WCO／UWO、mean 不保守〔coste2024ensembles, LIT:126〕；共同錯誤無法靠 ensemble 消除〔eisenstein2024herding, LIT:127〕；成員相關性移動過度最佳化點〔moskovitz2023constrained, LIT:130〕；T2I ensemble 只部分有效〔hong2026understanding, LIT:99〕；五個 MOS 預測器聯合最佳化仍無感知改善〔klement2026mosmaxxing, LIT:112〕 | M3 與 Audiobox 在「純 LPF」上偏差反向，但在 policy 實際移動的鄰域內可能接近中立（A8；單 seed VAL20，斜率比不確定度約 ±50 %）；R2 = E2(k = 1) 的恆等式；P3E 的預註冊 3-seed test（待完成，§5 P1） | **高**（定性結論）／**中**（音樂域的聲學方向）（LIT:285）。min = mean − std 的恆等式本身無新意 |
| **E5** v1 vs 1.5 耐受性 | Rubric TTM 在 v1 上用 NFT 加小 KL 得到三指標同升〔wang2026rubric, LIT:120〕；兩代架構差異〔gong2025acestep, LIT:160；gong2026acestep15, LIT:161〕；policy 規模效應〔gao2023scaling〕、能力相變〔pan2022effects, LIT:86〕 | 同演算法、同 RM、同預算的跨 backbone 比較，加上 DiD 與絕對值並列；預註冊的凍結 test100 確認測試未能確認開發集的相對 A（0/6 GQ PASS；6 個 CLAP 下界中有 4 個只低於 −0.01 不到 0.004），v1 同樣變暗（V1CR:21–29）。這使 E5 從「v1 較耐受」降為「開發集的 A 未在正式測試上確認」；這是「未確認」，不是「test 上變差」，D100 與 test100 之間的效果差異也沒有檢定 | 新穎性**中**、因果性**高**（LIT:271）。另一混淆：1.5 本身已用 DiffusionNFT 做過 post-training，哪個公開權重包含此步驟不明（LIT:161, 393；MR:272 H5） |
| **E10** EMA 動態 | post-hoc EMA〔karras2024edm2, LIT:192〕；EMA 的隱性正則〔moralesbrotons2024ema, LIT:193〕；EMA 作重置或錨點〔noukhovitch2023elastic; rame2024warp, LIT:194〕；NFT 的 soft update（LIT:195） | 區分 RL 微調中 EMA 的三種角色；以閉式殘留、ramp 比與實測位移比檢驗「延遲 vs 保守」 | **中**（LIT:294）。數學是教科書等級 |
| **E11** 聲學早期預警 | 異常策略偵測〔pan2022effects〕；可證明 early stopping〔karwowski2023goodhart, LIT:87〕；RM 潛空間離群 InfoRM（LIT:133）；增益飽和即停 AdaScope（LIT:103） | 不依賴 RM 的便宜聲學領先指標；文獻檢索沒有找到音訊生成中驗證提前量的研究（LIT:217） | 概念：**低～中**（LIT:316）。但本研究目前只有單 run 證據，**貢獻尚未成立** |
| **§3.3** AR 振盪、RC 失敗等負面結果 | 對數空間比例 KL 控制器〔ziegler2019finetuning, LIT:140〕；乘子更新等同積分控制，會振盪與超調〔stooke2020pid, LIT:145〕 | 在音樂 DiT 上，以 on-policy refdev 回授的控制器振盪（δ 只有雜訊底約 4 倍）的量化說明 | **中～高**：振盪是 Stooke et al. 預期的現象；價值在負面結果的完整記錄 |
| **E9** seed 變異 vs prompt CI | LIT 未檢索這個主題 | 同設定重跑的 FAD 差可達 4.4，CI 仍排除 0 | **未評估**（不在文獻回顧範圍）。投稿前需另查 ML 可重現性文獻 |
| **E7** BoN vs 訓練的分離 | Gao 的 BoN 與 RL 函數形式（LIT:83） | 在 M3 匹配下比較 CLAP，分離 RM 偏差與訓練偏移 | **中**（概念接近 Gao 的 BoN／RL 對照） |

**先行研究已回答、論文中不另做實驗的問題**（LIT:342–353）：mean 與 min 何者保守、NFT 拿掉負分支、η 取捨、FAD 樣本數偏差、DDPO 不加 KL 會不會 hack。

---

## 5. 待完成的項目，以及什麼結果會推翻現有貢獻

ETA 是來源快照的估計，可能已過時（FRS:10, 349, 366；NRP:36–40）。wave 27 的子批次與部署時間見 W27:5–9；XM／REG 在 27p 被排到 priority 900–996，27h 加上 hold，27r／27b 解除（W27:5–9）。wave 28 在 RQEM 快照時尚未部署（RQEM:21），內容見 NRP:22–26。實際部署狀態以 controller 為準。

| # | 待完成項目 | 影響哪個貢獻 | 會加強的結果 | **會推翻（或降級）的結果，現在先寫定** |
|---|---|---|---|---|
| P1 | **Wave 27 主線：P3E S5（u200）＋ test100 R0–R3 × s42–s44。** EMA 為主結果、raw 為次要；頭條 R1 EMA u200 在 test 解封前已固定（FRS:440；CRR:115） | E6、E10；PR1、PR2、PR8 | R1／R2 在 ΔM3 > .1 時 centroid 下降、斜率落在 PR2 範圍內 → 加強「ensemble 不改變變暗方向」 | **(a)** 以 EMA u200 為準（EMA ΔM3 ≤ .1 時 PR2 判無法檢驗，改看 raw u200 並標明為次要）：R1 或 R2 在 ΔM3 > .1 時 Δcentroid 的 95 % CI 上界 ≥ 0 → PR2 否證，「ensemble 仍沿同一方向」的讀法推翻；斜率超出 [−750, −400] 或與 R0 相差 > 35 % → 降級為「同方向、幅度不同」（MR:412）。**(b)** R1 EMA u200 在 test100 的 ΔM3 三個 seed 同號且 s42 CI 不含 0（P3E prereg §10），且三個 seed 的 GQ 都是 PASS 或 NONINF → E6 由 R 層升為 B，頭條寫成「reward 上升，三項獨立指標在預設界內不劣」，不寫「改善」；只有 GQ PASS 且該指標（FAD 或 KL-PaSST）三 seed 複驗時才升為 A，只靠 CLAP 的標 A(CLAP)。只達到 12/22 的「≥ 2/3 seed」報告規則時，寫明它不是預註冊（CRR:91）。即使如此，若 centroid 下降 ≥ 10 %，依 CRR:92 仍須標示低通風險。**(c)** EMA/raw 超出 [.36, .43]／[.55, .62] → EMA 軌跡模型（A7、T12 的應用）否證（MR:411）（PR1 假設無回復力飽和；若 raw 漂移在 c_ref = 1 下飽和，超出帶寬不一定否證軌跡模型，MR:293）。**(d)** PR8 不成立 → 凸反應假說不支持 |
| P2 | **Wave 27a／27b：V1C test100（NFT 部分已完成並整合進 E5，V1CR）、V1C 的 v1 DDPO test（`V1C_TEST_DDPO_*`、`V1C_STATS_DDPO`，V1CP:86–88）、v1 DDPO（V1D）、V1E（v1 Mean ensemble）** | E5、E4、E6 | （V1C 已出結果：H1 未達成。）V1D 的 \|ΔM3\| ≤ .2 且 velocity 漂移 ≪ v1 NFT → PR4 成立，「DDPO 動得少」跨 backbone 成立 | **(a) 已觸發。** 原寫定的三級規則（V1CP:92）：3/3 PASS → E5 延伸到正式測試；2/3 → 「部分確認」；0–1/3 → E5 降為只在開發集成立；只靠 A(CLAP) 的確認依 V1CP:94 標示。實際結果：原版 NFT 0/3 GQ PASS（c_ref = 1 也是 0/3）→ H1「未確認」，E5 已降為「只在開發集成立」（V1CR:21–23）。**(b)** v1 DDPO ΔM3 > .4，或 FAD 退化與 NFT 相當 → PR4 否證，「DDPO 動得少」不是 backbone 不變的性質（MR:414）。**(c)** V1E 依 V1E_PREREG §6 判定「Mean Ensemble 在 v1 上優於單 reward NFT」（E_s42 vs F_s42 在 FAD 或 KL-PaSST 達 A 層，且該指標三 seed 複驗；V1EP:173–176）→ 削弱 E6 的「偏否」；只有 NONINF 時寫「不劣於單 reward NFT」，不改 E6（V1EP:180） |
| P3 | **Wave 28：1.5 SFT 的原版 NFT／R0／R1／DDPO × 3、F1／F2（Base 與 SFT 的 Mean）、F3／F4（v1 R0／R1）、SFT R2（最低優先）**（NRP:22–26） | E2 的跨 generator 普遍性、E5（同架構不同起點，部分隔離「初始分布 vs 架構」，RQEM:170）、E6、PR5、PR7 | SFT NFT 斜率落在 −600 到 −1100 Hz → 低通機制跨 generator 成立 | **(a)** SFT NFT 的 ΔM3 > .3 但 centroid 不降 → PR5 否證，低通不是 generator 不變的 hack 方向（MR:415）。**(b)** SFT DDPO \|ΔM3\| > .15 → 削弱 E4 的普遍性。**(c)** F3／F4 的 EMA/raw 超出 [.20, .28] → PR7 否證 |
| P4 | **XM（DDPO β 9.03e-4、NFT c 4.428e-3）與 REG（正則形狀 a–e）**（CRR:1966–1983） | E4、N1、N7、A2 | DDPO β 9.03e-4 仍 \|ΔM3\| ≤ .05 → 支持「估計量／LR」解釋（CRR:1971） | **(a)** DDPO β 9.03e-4 的 ΔM3 > +.05，而 NFT c 4.428e-3 明顯少動 → 「強度是主因」，推翻 CRR:12 結論 3 與 CRR:1722 的「主因更可能是 SNR」，N7 的 KL 讀法得到支持（CRR:1971；MR:157）。**(b)** XM NFT 的 ΔFAD < +4 且 centroid ≥ .8 × Base → PR3 否證，代表 c 在 1e-3 到 1e-2 的平台判讀（MR:175）有誤。**(c)** REG (b) − (a) 或 (e) − (d) 的 ΔFAD 或 ΔM3 配對差 CI 不含 0（D100，同卡）→ T2 的換算在係數上成立，但「平均係數」不足以描述正則強度。**(d)** N7 的裁決量：對 XM DDPO 的 r200 checkpoint 在同一個固定 bank 上量 velocity MSE（不用訓練），與 formal DDPO 的 .0029–.0034 同單位比較；MR 的「相干漂移 ×3」是玩具中的位移，換到 MSE 需用 M4.3 的同一換算（含 γ）。門檻固定為：√(MSE_XM／MSE_formal) ≥ 2 → 支持「KL 為主」、≤ 1.3 → 支持「SNR 為主」、其間 → 無定論；須在 XM 結果同步進 notes 前 commit。若 XM 在 commit 前已在叢集完成，須記錄門檻是否在任何人看過結果前寫定（本文未查證 XM 狀態）；ΔM3 依 CRR:1971 的 ±.05 規則另報。 |
| P5 | **CPU 劑量反應與頻譜分析（C2–C5）**（NRP:57–63） | E1（新穎性 D1）、E2 的低通路徑、E6 的偏差相關 | 完整的 LPF／HPF／EQ 斜率／增益／動態範圍曲線，加上 M3、CE、PQ、CLAP 的同組評分 → E1 成為「首個音樂 RM 劑量反應」的完整證據 | **(a)** X05 的來源交互作用在 test100／P3EL／V1C 音檔上不重現（CI 含 0）→ E1 降為 D100 特有。**(b)** Audiobox CE／PQ 在 policy 實際移動的、在讀資料前寫定的溫和處理範圍（固定為 LPF 截止 ≥ 6 kHz 或 centroid 降幅 ≤ 15 %，須在 C2–C5 結果同步進 notes 前 commit）內，CE／PQ 的 z 變化 CI 下界 > 0（即也偏好低通）→ 推翻 Stage 0「AB 對 LPF 反向」的讀法，A8 從「中立」移向「同向」。**(c)** run 內 centroid 與 ΔM3 以 BS.1770 響度為共變量的偏相關 CI 含 0（即控制響度後相關消失） → 削弱 E2 的低通路徑 |
| P6 | **真人盲聽（C 層）**：目前最多 1 位聽者，Holm p = 1（CRR:2160, 2201–2208） | 所有「品質」解讀 | 依事先登記的分析，聽者在 SAMPLE_MET（研究組 ≥ 20 位納入聽者、每對 ≥ 60 題；CRR:82）下偏好 Base 勝過原版 NFT → 自動指標的退化得到真人支持 | **(a)** 聽者顯著偏好原版 NFT（Holm p < .05）→ FAD／CLAP／KL 的退化不對應感知退化，E2 必須改寫為「指標分歧」而不是「品質退化」。**(b)** DDPO vs Base 被判為「差不多」（CI 在 0.5 ± 0.10 內）→ 與 E4 一致。注意可能破盲：NFT 原版 7/12 題結尾仍有聲音（CRR:2238） |
| P7 | **叢集已完成、本地未讀的結果**：RUB r32a64g（唯一的 LoRA 容量測試）、AR2 ctl、RSF s43、B3FP32 DDPO s42、P3E TEST50 R3（RQEM:463）；以及 open request R6（LoRA 參數漂移）（MR:427） | E4、N1、§3.3 | PR6 成立（DDPO 參數漂移 ≥ NFT，velocity 漂移小 4–10 倍）→ N1 缺的因素在「參數 → 函數」的非等向增益 | **(a)** DDPO 參數漂移 < .5 × NFT → PR6 否證，差距已在參數空間出現，N1 的候選要改向 SNR 或 off-policy 項（MR:416）。**(b)** r32a64g 與同卡 r8 對照的 ΔFAD 配對差 CI 不含 0，或 GQ 類別改變 → 「LoRA 容量不是瓶頸」需修正（目前為未檢驗，FRS:400） |
| P8 | **新方法 pilot（Lagrangian 頻譜約束 E1、FOA）**：確定 3.6 GPU-h、條件式最多 8.4 GPU-h，排在 wave 27／28 之後（MR:351–378） | 可能新增「方向型方法」的實證貢獻（A9 的真實模型檢驗） | 對同 seed、同時跑的 λ ≡ 0 control，以下同時成立：ΔM3 ≥ .2；在相同 ΔM3 下 ΔFAD 低 ≥ .35；CLAP 不低於 control −.01；centroid 不低於 D100 reference（MR:358–362） | 停止條件觸發（λ > 100、u200 時 ΔM3 < .1、centroid 過衝 +10 %）→ 記為負面結果（MR:363）。若頻譜改善但 CLAP／FAD 沒有改善 → 只是把 hacking 轉到其他方向，不算方法貢獻 |

**最關鍵的三項：** P1（P3E test100）、P4（XM）、P6（真人）。P2 的 V1C（NFT 部分）已同步並整合進 E5、§3.3、附錄 A；P2 剩下 V1C DDPO test、V1D、V1E。

---

## 6. 效度威脅

| 威脅 | 具體情況 | 受影響的貢獻 | 現有緩解 | 出處 |
|---|---|---|---|---|
| **單一 seed** | test100 的 B1／B2／B3 都只有 s42；c 劑量 .3／.6／3、c-sweep、T11–T14、Rubric 近似、TS 都是單 seed；P3E u100 只有 s42 | E2、E3、E4、E6、§3.3 | Q4、c = 1、DDPO β、v1、Phase 3 u50 有 3–5 個 seed；複驗規則「三 seed 同號且 s42 CI 不含 0」 | CRR:91, 1555；FRS:302 |
| **CI 不含 seed 變異** | 同設定重跑 FAD 可差 4.4；rep3 − rep2 CI 排除 0 | 所有單 seed 差異 | 塌縮區內差異 < 4.4 FAD 不當作方法效果 | CRR:56, 1305–1311；FRS:45 |
| **開發集 A 未必能在正式測試上確認** | v1 原版 NFT 在 D100 為 3/3 GQ PASS，凍結 test100 為 0/3（c_ref = 1：2/3 → 0/3）；D100 曾用於 v1 的決策（V1CP:40–42），開發集的 GQ 可能偏樂觀（假說；D100 與 test100 的效果差異沒有直接檢定，PASS → FAIL 本身不是顯著差異） | E4（DDPO β .04／.02 的開發集 PASS）、E5、所有只在 D100 的 A | 開發集 A 一律標資料級；以預註冊 test100 確認；GQ FAIL 只解讀為「不劣未被證明」 | V1CR:21–24；V1CP:40–42；CRR:90 |
| **卡別差異** | 5090 vs 5070 Ti 不是 bitwise 相同；DDPO 推論 FAD DiD +0.101 [+0.010, +0.187]；DDPO R04／R02 的 M3 DiD −0.249 [−0.357, −0.150]；NFT 3 次平均的 FAD DiD +0.928 [+0.324, +1.537]；訓練層的卡別差異與 seed／混沌無法分開 | E4（s42 三個結果符號不一）、E2 | 只讀「對同卡 Base 的差」與 DiD；c = 1 的 DiD ≈ 0 | CRR:64；FRS:44, 414 |
| **CLAP 與 M3 共用編碼器** | CLAP 評估器 `music_audioset_epoch_15_esc_90.14.pt` 同時是 M3 的凍結輸入編碼器 | E4 的 β .02 s42 PASS（A(CLAP)）、E5 的 ΔCLAP、所有 CLAP 改善 | 只靠 CLAP 的標 A(CLAP)；以 FAD／KL-PaSST 為主要獨立指標 | CRR:80, 87 |
| **Audiobox 不獨立** | R1／R2／R3 的 reward 含 CE 與 PQ；P1 的 rm_ab 與 Audiobox 共用 encoder | E6、E8 | 對這些臂不把 PQ／CE 當獨立證據 | CRR:88；FRS:36 |
| **FAD 的樣本數與效度** | test100 每組 100 首，reference 兩半互算 FAD 5.01 ± 0.47（噪音底）；FAD bootstrap 因重抽而偏高、CI 不對稱；VAL20 只有 19 首、無 CI；VGGish-FAD 與人評相關低（環境音 < 0.1、MusicPrefs 0.14） | E2–E6 的所有 FAD 結論 | 文獻建議改算 FAD∞、KAD、MAD（CPU，LIT:349）；VAL20 上不判 B | CRR:1172–1173, 90；LIT:173–174 |
| **test 集隔離** | test100 只在預註冊最終評估使用；Phase 2 不得使用；P3E 頭條在 test 解封前固定；V1C 用的 test100 從未參與 v1 的選擇。「≥ 2/3 seed」是 12/22 在解封前寫定的**報告規則，不是預註冊的一部分** | E6、E5 | test 不用來挑 checkpoint 或加 seed | CRR:91, 115–119；CRR:1295；V1CP:40–42 |
| **已揭露的預註冊偏離** | Expr4 test 從 train 側補 36 首；CFG 1.0；LR 在 1.5 SFT 上選，不是 Base；v1 生成 108 frame、尾端裁掉約 31 ms；RSL 設計是在看過 26f s42 點估計之後才寫；Q4 replicate gate 判 NOT_QUALIFIED；組員分支把未過 O2 的 RC 疊進 full recipe；W25K 原本依 DDPO β 的決策規則作廢、改為描述性；分析者看過 1 份 S1 摘要後才補 A3 顯示規則；聽測用 12 個 D100 prompt，不是規格的 20 個 | 各對應項 | 全部在來源文件中揭露 | CRR:1218, 1832, 1945, 1658, 1806, 1735, 2242, 2055 |
| **M3 的授權與可推廣性** | M3 gate NOT_ACCEPTED（fields FAIL）；排序準確率 0.696 可能因 AIME test 與 TuneJury 預訓練重疊而偏樂觀；M3 未公開 | E1 的推廣 | 以公開評估器（Audiobox、LAION-CLAP、TuneJury）作對照（LIT:240） | CRR:868, 874, 878 |
| **玩具模型不是 ACE-Step 證據** | M5、M7、P2、P0-B 分解的輸入是串接近似 | §2.3、N7 | 每個模擬都標【模擬】，並與實測對照 | MR:9, 139–141 |
| **跨 backbone 頻譜不可比** | v1 vocoder 上限約 16 kHz；13 項變因無法對齊 | E5、N10 | 只對自己的 Base 比較；絕對值只做描述 | CRR:1829, 1825–1838 |
| **1.5 已做過 NFT post-training（可能）** | ACE-Step 1.5 論文稱對 DiT 套用 DiffusionNFT；不清楚哪個公開權重包含此步驟 | E2、E5 | 待查權重來源（R9，文獻，不用 GPU） | LIT:161, 393；MR:272, 430 |
| **舊 runtime（legacy）** | c-sweep 的 T07–T09、T11–T13 是舊 runtime | E3、E4、N5 | 只作背景證據；方向與新 runtime 一致 | CRR:1557–1558；FRS:329 |
| **真人資料可能破盲** | NFT 原版 7/12、Rubric 10/12 題結尾 1 秒仍有聲音；S3 整組響度小約 3 dB | P6 | 協議已揭露 | CRR:2238 |
| **文件不一致** | 見附錄 A | 引用正確性 | 本文一律以 CRR §0.4–0.6 與 FRS 為準 | CRR:58–71 |

---

## 7. 論文大綱，以及每節需要的圖表

狀態欄：**有** = 來源中已有表或圖；**排程** = 已排程、會自動產生；**CPU** = 需要 CPU 分析（NRP:57–63）；**缺** = 尚無計畫。

| § | 章節 | 主張（對應貢獻） | 圖／表 | 來源或排程 | 狀態 |
|---|---|---|---|---|---|
| 1 | Introduction | reward 上升 ≠ 成功；音樂 RL 的 hacking 機制 | Fig. 1：DDPO vs NFT 訓練 reward 與 val M3 曲線，以及頻譜重心軌跡 | `figure1_training_reward.png`（CRR:1196）；val 表 CRR:1181–1184、1203–1210 | 有 |
| 2 | Related work | 擴散 RL、overoptimization、ensemble、音訊評估器偏差 | — | LIT §2（LIT:44–217） | 有 |
| 3 | Setup and evaluation protocol | 資料切分、GQ、三層成功標準、指標獨立性 | Tab. 1：資料切分（FRS:19–24）；Tab. 2：超參數（CRR:1117 起的 2.4 節、`ALL_EXPERIMENTS.csv`）；Tab. 3：GQ 與三層定義（CRR:77–93） | 同左 | 有 |
| 4 | Reward-model bias（E1） | M3 偏好 4–6 kHz 低通，CLAP 反向；M3 不看文字 | Fig. 2：S5 降質與 X05 交互作用；完整劑量曲線（LPF／HPF／EQ／增益）× M3／CE／PQ／CLAP | 已有 CRR:869, 1408–1413；完整曲線 C3 | 部分有；**CPU** |
| 5 | Reward hacking in training（E2、E7） | 原版 NFT 的 hacking 與 collapse 兩個 regime；BoN vs 訓練 | Tab. 4：test100 G1（FRS:52–79；`table04_final_test_metrics.csv`、`table04c_raw.csv`）；Tab. 5：頻寬診斷（CRR:1203–1210）；Fig. 3：BoN M3 vs CLAP 與 M3 匹配配對（CRR:1418–1421） | 同左 | 有（Fig. 3 需重畫） |
| 6 | Regularization strength（E3） | 劑量、Q4；c 改變移動量，centroid 的符號不隨 c 改變（方向是否相同未檢驗，N9）；高 LR 下也有往高頻的崩縮（CRR:1667） | Fig. 4：c_ref 劑量曲線與 Q4 交互作用（CRR:156–159, 1637–1639）；Fig. 5：52 臂 ΔM3 vs ΔFAD（FRS:214–267，`tradeoff.py`）＋ Pareto frontier（RQEM:242） | 表有；frontier 圖 **CPU** | 部分有 |
| 7 | Why DDPO barely moves（E4、T1–T6、A1–A4、N1、N7） | clip 不作用、梯度 ≠ 更新、4.46 倍上限 vs 小 bank 量測（無 CI）；正式 test100 DDPO B1 為 GQ FAIL | Tab. 6：KL↔MSE 換算與 B3 比值（CRR:1450–1471）；Fig. 6：模型漂移比 vs γ，對照 s42／s43／s44 實測（`math_analysis/results/m4_snr_kl.json`；IRM:123–124；NUM:49–58）；圖中標示 bank 大小、DDPO 分母來源與 R04 例外；Tab. 7：XM／REG（含 P4(d) 的固定 bank 漂移裁決） | 前兩者有；XM／REG **排程** | 部分有 |
| 8 | Theory of bias-driven drift（T7–T11、A5–A6、N2–N3、N9） | Stein 方向、共享方向累積、1/c 定律與其失效 | Fig. 7：劑量 α 擬合與外推失敗（MR:205–210）；Tab. 8：Δcentroid/ΔM3 跨 run（MR:194–198） | `math_analysis/results/*.json` | 有 |
| 9 | Multi-RM ensembles（E6、T10、A8） | u50 可忽略；u100 仍變暗；ensemble 的前提（反向偏差）在局部很弱 | Tab. 9：Phase 3 test100 與 P3E VAL20（FRS:60–77, 146–178；`p3e_val_table.py`）；Tab. 10：P3E test100 R0–R3 × 3 seeds（EMA 主、raw 次）；Fig. 8：M5 模擬 vs 實測斜率比 | 前者有；P3E test 與 `FIGS_P3E` **排程**（RQEM:213） | 部分有 |
| 10 | Backbones（E5、N10） | v1 的相對 A 只在開發集成立（test100 0/6 GQ PASS），絕對值較差，且同樣變暗；SFT 的同架構對照 | Tab. 11：v1 vs 1.5（FRS:125–140；`backbone_v1_vs_15.csv`）；Tab. 12：V1C／V1D／V1E test100；Tab. 13：SFT 矩陣 | 第一張有；Tab. 12 的 V1C NFT 部分有（V1CR:11–18；`v1c_test100_stats_extract.json`，V1CR:4）；V1C DDPO、V1D／V1E（`FIGS_V1C/V1D/V1E`）與 wave 28 **排程** | 部分有 |
| 11 | EMA dynamics（E10、T12、A7、N6） | 延遲加初值殘留可解釋 u50 位移比的大部分（近似）；「方向相同」未直接檢驗 | Fig. 9：閉式殘留／ramp 比 vs 實測 EMA/raw（MR:281–292；`training_stability.csv`）；PR1 檢驗 | u50 有；u100／u200 **排程**（P3E S5） | 部分有 |
| 12 | Negative and null results（§3.3） | 不支持／否證清單 | Tab. 14：假說狀態（FRS:409–431；CRR:2104–2124 依 CRR:65 改標） | 同左 | 有（需依附錄 A 改標） |
| 13 | Human evaluation | C 層目前沒有結果 | Tab. 15：盲聽（`table07_human_preference.md`，CRR:1375） | 收集中 | **缺**（需要更多聽者，不是 GPU 問題，RQEM:383） |
| 14 | Early warning（E11，可選） | 頻譜訊號是否領先 | Fig. 10：P1a 頻譜 vs CLAP 時序（MR:396–401）；跨 run 驗證 | 單 run 有；跨 run **CPU** | 部分有 |
| 15 | Threats to validity、Limitations | §6 | — | — | — |
| 16 | Conclusion and future work | 方向型方法（Lagrangian、FOA）；RM 端修正（E4 LPF 負例重訓） | — | MR:344–378, 437 | — |
| App. A | 玩具模型與重現 | M5／M7／P2 設定；`run_all` 約 2 分鐘、11 項測試 | — | MR:440–447；IRM:29–32 | 有 |
| App. B | 早期研究線（不可與主線混算） | P0–P3 | Tab. B1（FRS:187–203） | 同左 | 有 |

---

## 附錄 A　來源之間的不一致（寫作時要處理，不得各取所需）

1. **CRR:12 vs FRS:12。** CRR:12 寫「DDPO … 原因是梯度訊雜比低，不是步長太小」；FRS:12 與 FRS:314 寫 SNR 是「推論，沒有直接量測」，KL 強度未檢驗；MR:155–157 的玩具分解還與 SNR 讀法衝突。**本文採 FRS 的保守寫法。**
2. **假說標籤。** CRR §15 對 AR、timestep、梯度雜訊、RC 寫「已否證」（CRR:2113, 2114, 2120, 2121），FRS:419 對 RC 也寫否證。依 CRR:65、71 與 RQEM:434，一律改為**不支持**。CRR:2108（#1「加大 c 即可優於 Base」已否證）本文依 CRR:1563 取 NO-EFFECT／不支持；CRR:2112（#5 DDPO LR）與 CRR:2115（#8 Rubric 近似）本文改為「單 seed 反例」（見 E4、§3.3）。
3. **GPU 型號。** CRR:2122 寫「已否證（評估）」，已被 CRR:64 更正。
4. **Phase 3 u50。** CRR:2116 寫 near-null，已被 CRR:66 更正為「可量測但可忽略」。
5. **v1 的標籤。** CRR:203 為「CONFIRMED（相對，開發集）」，CRR:1874 為 DESCRIPTIVE。本文取 DESCRIPTIVE。
6. **「NFT 梯度範數 0.20–0.31」。** 這只是 s42 塌縮 run 的值；s43／s44 為 0.025，c = 1 為 0.009–0.013（CRR:68）。
7. **「ΔFAD ≈ 2.4–2.9 × ΔM3」。** 只在 seed 42 大致成立（CRR:69）。
8. **X05 有多個版本**：+.2598、+.321、+.304 [.217, .397]、+.304 [.216, .398]（CRR:2130–2134）。論文採 68 題的 +.304 [.217, .397]（CRR:1408，引 INC:58），並揭露其他版本。
9. **快照之後才完成的結果：** Rubric r32a64g／k40s3／ema09、AR2 ctl、V1C test、RSF s43 在 CRR 中仍標 NOT_STARTED 或 PENDING，但叢集狀態為已完成（RQEM:437–441）。引用前要先同步。V1C test（NFT 部分）已在 `7b1f731` 同步（V1CR），本文已整合；其餘仍未同步。
10. **Phase 3 的 B2 test 數字與 P1A 完全相同**，推測重用同一份輸出，未查證（CRR:2143）。論文中把它們寫成同一批生成，不是獨立複驗（FRS:206）。
11. **DDPO β .02 s43 的層（來源更正）。** CRR:104 與 FRS:338 把 β .02 的兩個 PASS 都寫成「靠 CLAP」（A(CLAP)）。FRS:113 顯示 ddpo_b02_s43 的 ΔKL-PaSST −0.183 [−0.291, −0.082]，是顯著改善，所以 s43 屬單 seed 的 **A（KL-PaSST）**；只有 s42（ΔKL −0.030 [−0.115, +0.049]，FRS:112）是 A(CLAP)。「未複驗」不變（其他 seed 的 KL-PaSST −0.030／+0.052／+0.128／+0.015，FRS:112, 114–116）。本文 E4、§3.4 已更正，來源文件需同步更正。
12. **「否證」降為「單 seed 反例」（來源更正）。** FRS:421、CRR:184、CRR:1712（DDPO「步長太小」否證）與 FRS:411（Rubric 近似否證）。前者的反向證據只有舊 runtime、各 1 個 seed 的 T11／T12，T13 操作的是 KL 不是步長，而且 LR 劑量顯示步長確實控制移動量（CRR:1699–1700）；後者的近似臂與論文在 6 個面向未對齊，CRR:1899、1959 明說不能用來否定論文。本文依 CRR:71 改為「單 seed 反例」。
13. **v1「唯一 3/3 GQ PASS」（V1C 更正）。** CRR:102、CRR:203、FRS:13 與 FRS:369 的「v1 + 原版 NFT 3/3 GQ PASS」（FRS:369 寫「目前唯一 3/3 seed GQ PASS 的組合」）只在開發集 D100 成立；凍結 test100 上 0/3（c_ref = 1 也 0/3），依 V1CP:92 判「未確認」（V1CR:21–23）。V1CR:34–35 要求報告、摘要、RQEM 的 P0-C 與本文貢獻 7（E5）都加上「正式 test100 沒有確認（0/3）」。本文 E5、摘要 (6)、§3.3、§3.4、§4、§6、§7 已更新。
14. **v1「最好的 FAD 與 CLAP」混用兩個模型。** FRS:362 與 CRR:173 的「FAD 7.74、CLAP 0.176」分別來自 formal s43（CLAP 0.1751，CRR:1854）與 c = 1 s44（FAD 7.88，FRS:139）。本文 E5 分開寫。
15. **NFT／DDPO 漂移比沒有不確定度。** CRR:1470、FRS:335 的「4–10 倍」建立在 2 prompt × 4 clip 的固定 bank 上，DDPO 分母只有 2 個 run 的平均（s44 沒有 bank 值），並排除 R04（含 R04 時 s42 約 1.6 倍），沒有 CI（NUM:49–58）。本文摘要 (4)、N1、§4、§7 Fig. 6 已加註；「缺一個因素」在不確定度量化前是假說。
16. **DDPO β .04 s44 與 v1 c = 1 的低通註記。** CRR:92 要求 centroid 下降 ≥ 10 % 時即使 GQ PASS 也要標示，但來源在 β .04 s44（1555 vs 1755 Hz，−11 %；FRS:85, 109）與 v1 c = 1 的 PASS seed（CRR:103）沒有標。本文 E4、E5 已補。
17. **V1C 的 GQ FAIL 原因（已在來源更正）。** `7b1f731` 版的 V1CR 把失敗歸因於 KL-PaSST（c_ref = 1）或「KL 或 CLAP」；JSON 顯示 CLAP 下界在 6/6 都低於 −0.01，是唯一全數失敗的條件，原版 NFT s44 的 FAD 上界也超界。`dfb535f` 已更正 V1CR（第 23、30 行，並在第 21 行改為「未確認」、第 24 行加上 F s44 例外），本文依更正版與 JSON 寫，不再列為待更正的來源錯誤。
