# 量測 job 預先登記:真正 A0 的配對面板 + 固定狀態 reference deviation(REAL;0 次參數更新)

寫於 2026-12-14 18:15,在任何量測資料存在之前。

## 1. 為什麼要做
回應 17:35 進度報告外部審查的兩點:
- **第 2 點:**「…使用固定共同狀態、固定noise及timestep建立reference deviation診斷面板，避免不同方法的rollout分布造成量測混淆。」
  - 訓練紀錄裡的 `reference_deviation` 是在各方法**自己**的 rollout 狀態上算的，所以不同方法的分布不同。
- **第 4 點:**「優先完成真正A0的共同benchmark。」
  - 既有面板沒有 A0,只有接近 base 的 `A1_smoke16`。

GPU 用量依使用者指示(12/14 約 17:50:「然後實驗室gpu還是空的 用好用滿」)。

## 2. 設計
- **一個 job:** `meas_a0_fixdev_lane1`,RTX 5070 Ti(lane 1),110 分鐘槽。
  - 不訓練任何東西(parameter_updates = 0)。
  - bundle `measurement_v1`:`launch.py`、`panel.py`、`fixdev.py`、`test_measure.py`;叢集 CPU 測試全過。
- **A0 的定義:** 未訓練的模型 = A3 對照的 adapter,把所有 LoRA B 設為 0。
  - 這時 ΔW = BA = 0,與 generator 自己的 reference LoRA(B = 0)功能相同;測試逐層確認 BA = 0。
- **第一部分：真正 A0 的配對面板(先跑)。**
  - 用既有、已審查的評估器(`phase2_followup.evaluate` → `rubric_p0`,快照 c015f9d628ef):24 個 development 驗證 prompt,生成種子 `eval_seed("validation", seed, prompt)`。
  - training seed 46 與 42 各一個面板，臂為 A3、A6(既有 2560 對照，在這張卡上重新生成)與 A0。
  - 每個面板在獨立的直譯器與 CUDA context 中執行。
- **第二部分：固定狀態 reference deviation(`fixdev.py`)。**
  - 狀態:reference_gradient 開發 pool 的前 8 個 prompt(順序與 D1 相同)× 每個 prompt 2 個 **reference policy(A0)** rollout × 8 個固定 sampler timestep(索引 3, 9, 15, 21, 28, 34, 40, 46)。共 128 個狀態。
  - noise 由 CPU 隨機數產生器依 `seed_for(TAG, prompt, k, j, "fixed_state")` 決定。
  - x_t = (1 − t)x_0 + t·noise,與訓練的構造相同。
  - 每個 checkpoint:D_fixed = 所有狀態上 `tnft.objective` 遮罩平均的 (v_θ − v_ref)² 的平均。
    - 這個遮罩平均與 `nft_loss` 的 `reference_deviation` 相同(測試以 50 組隨機遮罩驗證)。
    - 同時存未遮罩版、各 timestep 版與各秒版。
  - reference 自己必須給出 0(容忍 1e-6 = 最小偏離目標 7.7e-4 的 0.13%)。
  - rollout(x_0、cond、遮罩)存成叢集內部檔 `fixed_states.pt`,之後的 T3 / R0 格可以在**完全相同**的狀態上量。
- **checkpoint(共 67 個，若 R0A6 s46 已完成則 68 個):**
  - 20 個 seed 的 A3 / A6 2560 對照(seed 42–59、61、62);
  - 17 個 A6_perm 2560;
  - LR 篩選 4 個(lr 4e-5 與 2.5e-6 的 A3 / A6,640 樣本);
  - DDPO lr 1e-4 / 6e-4(1280)、A1 DDPO lr 3e-4(2560);
  - 4 個面板對照的 320 次更新 milestone;
  - R0A6 s46(若已完成)。

## 3. 預先登記的分析(不改任何既有門檻)
### A. A0 面板(主要，回應第 4 點)
- 各臂的絕對分數(平均，n = 24):R、最差秒、時間變異、CLAP 中段 10 s、rms、尾段靜音秒數，與 DEV_PANEL_ATLAS 同一套欄位與程式。
- 配對差 A3 − A0、A6 − A0、A6 − A3,各 seed 各自計算：平均與 95% CI(prompt bootstrap 10000 次)。
- 兩個 seed 合併：prompt 聯合重抽(兩個 seed 共用同一組 prompt)。
- 這是描述性的基準；不新增、不修改任何驗收門檻。

### B. 評估雜訊與卡型效應(描述性)
- **5070 Ti 評估非決定性:** seed 46 的 A3 / A6 在本 job 與 factorial 第一個 job 的面板中，用同卡型、同生成種子各生成一次。報告逐 prompt 差的平均與 SD,當作同卡評估雜訊的下限。
- **卡型效應:** seed 42 的 A3 / A6 在本 job(5070 Ti)與既有 5090 面板中，用同一組生成種子。報告逐 prompt 差。
  - 若差異大到超過 B 的同卡雜訊，跨卡比較就要加註，但不改變任何既有結論的判讀規則。

### C. 固定狀態 deviation(主要，回應第 2 點)
- **C1:** 每個 checkpoint 的 D_fixed(遮罩)、未遮罩版、各 timestep、各秒。
- **C2(A6 / A3 比值):** 20 個配對 seed 的 log(D_fixed(A6) / D_fixed(A3)),報告平均(換算成幾何平均比)與 seed bootstrap 95% CI;並列出同 seed 的訓練紀錄(rollout 狀態)final-20 比值。
  - 讀法:CI 下界 > 1 → 「固定狀態下 A6 的偏離仍較大，定性一致」;CI 含 1 或比值 < 1 → 「訓練紀錄的比值受 rollout 分布混淆」。
  - 兩種比值的量級差只報告，不設門檻。
- **C3:** 63 個最終 checkpoint 的 log D_fixed 與 log 訓練紀錄 final-20 的 Spearman ρ,附 bootstrap CI。
- **C4:** A6_perm 與 A6(17 個配對 seed)的 log 比值，同 C2 的 CI。
- **C5:** LR 篩選、DDPO、A1 的 D_fixed 表，以及 320 → 640 次更新的成長(描述性)。
- **C6:** A6 − A3 各秒剖面的差，報告最後 5 秒的占比(描述性)。

### D. 不變的事
- T3 的可用區間 [7.71e-4, 3.0e-3] 與 §3 / §9 門檻，都以訓練紀錄的統計量定義，**不因本量測改寫**。
- T3 / R0 格之後會在 `fixed_states.pt` 的同一批狀態上量，報告時兩種偏離並列。
- 只用 development pool(驗證 24 個 prompt 與 reference_gradient pool);不讀第 301–600 個 prompt,不碰正式確認集。
- 不改 ACE-Step、sampler、guidance 或任何推論期設定。

## 4. 預算
- 110 分鐘，計入 fairness 上限:3055 → 3165。
- 依據:使用者 12/14 約 17:50 的「然後實驗室gpu還是空的 用好用滿」。

## 5. 限制
- 128 個狀態只來自一個 pool、8 個 prompt;D_fixed 是 base 模型狀態上的函數空間偏離，和訓練統計量的定義不同。兩者都報告，不互相取代。
- decoder 前向是 bf16;5070 Ti 不能逐位元重現(由 B 量化)。
- 每個訓練設定在面板上只有 1–2 個 training seed;CI 只含 prompt 抽樣。

## 6. 分析程式鎖定(18:19;在任何量測資料存在之前)
- **C 部分:** `code/analyze_fixdev.py`,sha256 `cd8281f5b169f295858fd81a70671d99e26c101da445c09b9c272b49eeacc73f`。
  - 純 Python,bootstrap 10000 次,RNG 種子 20261214。
  - 輸出不含任何 clip / example / prompt 識別碼，也不含主機標籤。
  - 鎖定前只用合成輸入做過冒煙測試(假數字，不報告):C2 / C4 / C6 的計算與手算一致。
- **A、B 部分:** 沿用 `fairness_panel/code/panel_quality.py`(sha256 `32483b39acd71212329ab5d2f928ba2ce83424e9f96dbb99e3cca72819462a24`),只加新面板的 manifest,不改程式。
- **C2 / C4 的 seed 配對:** 依訓練 config 的 seed 配對，並交叉檢查 run 名稱中的 seed;重複或不一致就中止。

## 7. 依獨立審查修正(18:33;在任何量測資料存在之前)
- **審查結果:** 量測 bundle 由獨立 Claude agent 審查，結論 ADOPT,六項全 PASS,沒有 BLOCKER。它指出分析計畫有兩個 MAJOR,都在 bundle 之外，以下修正。bundle 本身不變。
- **M1(會當掉):** DDPO 與 A1 的 trainer 沒有記錄 `reference_deviation`(A1 3e-4 / 2560 與兩個 DDPO run 的 log 都沒有這個欄位)。v1 分析程式會在第一個 checkpoint 就當掉。
  - v2 把「訓練紀錄的偏離」當成可缺值:整個 run 都沒記錄就記為缺值;只記錄了部分更新則中止。
  - 因此 C3 的 n 是 60,不是 63;排除的 checkpoint 會列在輸出裡。
  - C2 / C4 的配對 run 若缺這個值就中止(A3 / A6 / A6_perm 都有記錄)。
- **M2(讀法過度):** v1 把「CI 含 1」讀成「訓練紀錄的比值受 rollout 分布混淆」,這太強了。
  - 訓練紀錄的統計量(on-policy 狀態)和 D_fixed(固定的 base 模型狀態)是**兩個不同的量**,不是同一個量的「有混淆版」和「無混淆版」。
  - 和 KL-to-reference 懲罰對應的是 on-policy 那一個。
  - **取代 §3C 的 C2 / C4 讀法，只有三種:**
    - CI 下界 > 1 → 「固定狀態下順序與 on-policy 統計量相同」;
    - CI 上界 < 1 → 「固定狀態與 on-policy 的順序不一致」;
    - 其他 → 「不確定」。
  - 另外報告固定狀態與 on-policy 的 log 比值差(依 seed 配對)的平均與 95% CI。
- **C6:** 每個 seed 各自算的最後 5 秒占比是比值，可能不穩定。另外報告比值的平均版(所有 seed 的最後 5 秒差總和 / 總差總和)及其 seed bootstrap CI。兩者都只是描述性結果。
- **C3:** 只是描述性結果(checkpoint 不是可交換的樣本);所有 CI 都以這 128 個狀態(8 個 prompt)為條件。
- **seed 數:** 審查認為配對 seed 有 19 個(缺 seed 44 的 A3)。我核對 run 清單，有 `weekend_budget2560_A3_s44_lane2`(640 次更新 / 2560 樣本),所以是 20 個;程式取兩者的交集，數目以輸出為準。
- **pool 說明更正:** `reference_gradient` 是 D1 診斷時就核准使用的另一個 500 prompt pool。它和訓練集、開發白名單都不重疊，也不是正式確認集(依 split 文件與 split 測試)。
  - 本 job 的 `eval_cohort` 欄位描述的是兩個配對面板(development 驗證 prompt);固定狀態部分用的是這個 D1 已核准的 pool。這裡照實記錄。
- **其他 MINOR(照實記錄，不改 bundle):**
  - `paired_training_seed` 填 46,但另有 seed 42 面板;
  - `full_checkpoint_verified` 代表所有輸入 checkpoint 在 GPU 工作前都核對完整;
  - 自我偏離檢查若失敗，兩個面板的 outcome 也會一起失敗(fail closed);
  - 110 分鐘槽偏寬鬆，實際 deadline 是 108 分鐘，最壞情況 105 分鐘。
- **重新鎖定:** `code/analyze_fixdev.py` v2,sha256 `583c435d3ec1b3ab9a7f7ff4558bb366e4299a8fbdf9495fe192e0fefd2429ae`。
  - v1(`cd8281f5…`)保留為 `code/analyze_fixdev_v1_superseded.py`。
  - v2 用同一組合成輸入做冒煙測試，其中一個 run 沒有記錄偏離:C3 正確排除該 run,C2 讀法與差值 CI 都正確輸出。
