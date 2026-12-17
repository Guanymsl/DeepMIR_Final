# D1b 設計：評估器端的時間耦合(區分 RM 偏差與品質)

> 狀態(16:27 更新):使用者 16:10 前已核准診斷上限 150 → 195;launcher 已由獨立 Claude agent 審查(ADOPT,7 個 MINOR,見下方 16:27 增補)。下文「只存分數，不存音訊」已被 16:10 增補取代。

## 為什麼需要
- D1 量的是 J^u:**整個 RM** 的視窗 × 區塊耦合，沿留一組外的 A3 方向。
- 它顯示尾段獎勵視窗強烈局部耦合(n = 6 時另外看到與主體生成反向耦合;**這一點已被 D1-ext 否證**,P4 方向相反，見 `D1X_RESULTS.md`),但無法回答這是 RM 偏差還是品質。
- 依 RB2 / H-loc,A6 會放大 RM 偏差，若且唯若偏差耦合比品質耦合更局部。
- 所以需要在**同一批樣本、同一批梯度向量**上，量獨立評估器的耦合 J^q,做直接比較。

## 估計量(梯度部分不需重算)
- J^q[k, b] = ⟨(1/G) Σ_i (q_ik − mean_i q_ik) d_ib, u_{−g}⟩,其中 q_ik 是樣本 i 在視窗 k 的獨立評估器分數。
- d_ib 與 u_{−g} 全部可以從既有的 D1 / D1-ext Gram 取得，不需要新的梯度。
- **比較項目:**
  1. Δ(J^u)/global(J^u) 與 Δ(J^q)/global(J^q):局部性比值;
  2. 兩者的尾段列;
  3. 兩者在 RB2 投影下的差。用 jackknife 估差值的 SE。
- **H-loc 的真實模型檢定:**「RM 的局部比值 > 評估器的局部比值」。
  - 若成立，A6 的 RM 分數上升有一部分是放大偏差，與 A6 在真實模型上 RM 升、獨立品質降的結果一致。
  - 若不成立，H-loc 在真實模型被否證，A6 的品質下降要另找解釋。
- **前提(必須寫明):** 以評估器當品質參考。評估器本身也有偏差，所以這只是「RM 相對評估器」的局部性比較。

## 資料
- D1 / D1-ext 沒有存音訊。D1b 用同一 checkpoint、同一 prompt、同一種子與 noise **重新生成**同一批樣本(只前向，不反傳)。
- 在 job 內完成兩件事:
  - (a) RM 逐秒分數：與 D1 存下的 r 比對，作為重生成的再現性檢查(相關係數與最大絕對差);
  - (b) 每 5 秒視窗的 Audiobox Aesthetics(PQ / CE / CU / PC)與 MuQ-MuLan 文字相似度。
- ~~只存分數，不存音訊。~~(已被 16:10 增補取代：音訊存在叢集，本機暫存評分後刪除。)使用 reference_gradient pool,不接觸評估集或保留集。
- 視窗化只是診斷用途，**不改變任何標準 metric 的定義**(標準版本照舊)。

## 算力估計(5070 Ti;需要使用者核准，會把 diagnostic 上限從 150 提高)

| checkpoint | 組數 | 估計 | 申請 slot |
|---|---|---|---|
| A3_2560 | 48(對齊 D1-ext) | 生成 192 段約 10–15 分鐘 + 評估器約 3 分鐘 | 25 分鐘 |
| init | 6(對齊 D1) | 約 5 分鐘 | 10 分鐘 |
| A6_2560 | 6(對齊 D1;A6_2560 的 D1 尚在排隊) | 約 5 分鐘 | 10 分鐘 |
| **合計** | | | **45 GPU-min(diagnostic 上限 150 → 195)** |

- 每組生成時間是由 D1 的每組 24 秒(含 160 次 backward)推估的上界，未實測。
- 執行前要先通過獨立審查，launcher 同樣要用固定 snapshot 與固定 import 路徑。

## 不做的事
- 不訓練 RM,不改正式 RM。
- 不把評估器分數當成訓練獎勵。

> 註(16:57):本文件上方原設計中與 16:10 / 16:27 增補衝突之處(只存分數、再現性比較方式、J^q 的預測與判讀)一律以增補為準。

## 2026-12-14 16:10 增補(部署前、任何 D1b 資料存在之前;使用者已核准診斷上限 150 → 195)
**執行方式改變(原因：叢集訓練環境沒有 Audiobox / MuQ):**
- 改成用 D1-ext launcher 在同一 checkpoint、同 prompt 順序、同種子重跑，並把生成的音訊存在叢集上(bundle `d1b_block_gram_audio_v1`)。梯度也一起重算，所以 J^q 用的是同一 job 內的 Gram,不依賴跨 job 的重現性。
- 評估器分數在本機 CPU 上算(與既有面板相同的抽取程式),算完刪除本機暫存音訊。音訊不公開。

| 項目 | checkpoint | lane | slot |
|---|---|---|---|
| d1b_gram_s45_A3_2560 | monday_budget2560_A3_s45_lane0 | 1(5070 Ti) | 30 min |
| d1b_gram_s45_A6_2560 | monday_budget2560_A6_s45_lane0 | 2(5070 Ti) | 25 min |

- 診斷預算:reserved 140 + 55 = 195 = 新上限。init checkpoint 不做。

**預先登記的分析(評估器分數取得前寫下):**
1. **再現性:** 新 job 的每組 RM 每秒獎勵與 D1-ext 同組比較，報告最大絕對差與相關係數;Gram 統計(A3 方向 snr、尾段占比)與 D1-ext 比較。
2. **J^q:** q ∈ {每 5 秒視窗的 Audiobox PQ、CE、CU、PC,MuQ-MuLan 文字相似度},視窗 = d1_core 的 6 個 5 秒區塊。
   - 依本文件 §估計量,用同一 job 的 hybrid Gram 算 J^q[k, b],組 jackknife SE。
   - 報告:
     - (a) 局部比值 Δ(J^q)/global(J^q) 對 Δ(J^u)/global(J^u),以及差的 z;
     - (b) 尾段視窗列 J^q[tail, ·] 的總和與 z;
     - (c) 尾段 RM 視窗的梯度方向與評估器尾段梯度方向的 cosine(各組平均，jackknife)。
3. **預測(A3_2560):**
   - RM 尾段耦合為正(D1-ext 已見);PQ 尾段耦合 ≤ 0 或不顯著;
   - (c) 的 cosine < 0.3。
   - 若 PQ 尾段耦合顯著為正且 cosine ≥ 0.5,則尾段梯度主要是有效訊號，「尾段偏向偏差」的解讀被否證。
4. **prompt 內 / prompt 間多樣性(使用者第 6 項):** 每組 4 首同 prompt 音訊。
   - 計算 MuQ 嵌入的 prompt 內平均成對距離與 prompt 間距離，比較 A3_2560 與 A6_2560(prompt bootstrap)。
   - 預測(RB8 v1.1 (d)):A6 的 prompt 內多樣性較低。
   - A6 − A3 的 prompt 間差異沒有預測方向。
- **限制:** 評估器只是另一個自動指標，不是真實品質;只有 seed 45 一個訓練 seed。

## 2026-12-14 16:27 增補(回應獨立審查 M2–M7 與公開前審查 MINOR 4;任何評估器分數存在前)
1. **再現性門檻(M7):**
   - 通過條件：共同組的組內 Gram 區塊相對 Frobenius 誤差 ≤ 0.05,且 RM 每秒獎勵最大絕對差 ≤ 0.01。
   - 這是同種子、同程式的**重跑**,不是新證據。RM 端統計(含「RM 尾段耦合為正」)只作一致性檢查;**只有評估器端結果算新證據**。
   - 未通過：D1b 的 J^q 仍報告，但標為「重跑不一致」,不做 H-loc 判斷。
2. **H-loc 可估性(M2):**
   - Δ 與 global 分開報告。
   - 只有當 J^u 與 J^q 的 |global| 都 > 2 SE 時，才報告比值與比值差的 z;否則 H-loc 記為「不可估」。
   - D1-ext 的 A3@2560 global z:確認組 38 組為 1.3,全部 44 組為 2.25(D1b 用全部組);J^u 是否可估要看 D1b 的實際值。
3. **定義(M3、公開審查 4):**
   - 「顯著」= 組 jackknife 的 |z| ≥ 2(雙尾)。
   - 「尾段耦合」= 尾段視窗列總和 J^q[tail, ·](row total),同時報告對角項 J^q[tail, tail]。
   - cosine = 單一 cosine:向量為各組平均後的 RM 尾段列 J^u[tail, ·] 與 J^q[tail, ·](長度 6),jackknife SE。
   - 分數在 prompt 內標準化後再算。
   - 另外報告兩個不需梯度的參考量:
     - RM 尾段分數與 PQ 尾段分數的 prompt 內相關(平均)；
     - 標準化的 RM − PQ 尾段差及其 z。
   - 使用所有 PASS 組(不只前 6 組)。
4. **判讀(補齊中間區域):**
   | PQ 尾段耦合 | cosine | 判讀 |
   |---|---|---|
   | ≤ 0 或 \|z\| < 2 | < 0.3 | 符合「尾段偏向偏差」(低檢定力時只算弱支持) |
   | 顯著為正 | ≥ 0.5 | 否證「尾段偏向偏差」 |
   | 其他組合(含 cosine 0.3–0.5,或顯著為正但 cosine < 0.5) | | **不確定**,不下結論 |

   其餘四個評估器(CE、CU、PC、MuQ)只描述，不用於否證。
5. **多樣性定義(M4):**
   - MuQ-MuLan 全長 clip 嵌入(與 `panel_quality.py` 相同),距離 = 1 − cosine。
   - prompt 內 = 同 prompt 4 首的平均成對距離;prompt 間 = 不同 prompt 樣本之間的平均距離。
   - A3 與 A6 只在兩者都完成的共同 prompt 上配對比較(種子相同，所以是配對)。
   - prompt bootstrap 10000 次;「較低」= 差的 95% CI 不含 0。
6. **檔案有效性(M5):** 只用 PASS run、組號小於 outcome 的 groups 數、而且 JSON sidecar 可正確解析的檔案。
7. **文字一致(M6):**
   - launch.py 註解「audio stays on the lab cluster」指的是正式存放位置。
   - 評分時會暫時複製到本機 CPU 暫存，算完刪除;不公開、不進 git。

## 2026-12-14 20:22 鎖定(D1b 兩個 job PASS 之後、任何評估器分數存在之前)
- **再現性門檻(16:27 增補第 1 項)已通過**(只用梯度檔與 RM 獎勵，不含評估器):
  - A3_2560:44 / 44 組共同，組內 Gram 相對 Frobenius 誤差最大 0.0027(中位數 0.00047),RM 每秒獎勵最大絕對差 0.0;
  - A6_2560:34 組(job 時限內完成 34 / 48 組)全部與 D1-ext 共同，最大 0.0077(中位數 0.0016),RM 差 0.0。
  - 結果檔 `results/d1b_repro_A3.json`、`results/d1b_repro_A6.json`。
- **分析程式鎖定(SHA256):**
  - `code/d1b_repro.py` c470e8c202c5ec538e4e65cc96c5d46452d1bc49620dc95a35707ac7eeed6f24(再現性檢查與精簡匯出，已執行)
  - `code/d1b_window_scores.py` c21b2e8416b227448a596f78cb9c8ecfe24a2b9c06a670e83b901b4c5aeee983(每 5 秒視窗 Audiobox CE/CU/PC/PQ 與 MuQ-MuLan 文字相似度、全長 MuQ 嵌入；本機 CPU,與既有面板同一抽取元件)
  - `code/d1b_jq.py` d7f3ad4a9142eb68f99cabec07d7b4c7b37abde68a411dc17bc722a4e6e4048b(J^q、H-loc 可估性、尾段列、cosine、無梯度參考量、判讀表、多樣性)
  - 依賴 `code/d1_analysis.py` 58fe31d4e722989d1487078aac00bd4923945ba232a2043ec4b5e005912f24a9(未修改)
- **實作細節(寫在此處，避免事後選擇):**
  - prompt 內標準化 = 對該組 4 個樣本 × 6 個視窗的分數一起 z-score;RM 也一樣標準化後當 J^u(未標準化版本 RM_raw 另列，作為與 D1-ext 的一致性對照)。
  - 判讀表的「PQ 尾段耦合」用標準化 PQ 的尾段列總和；cosine 用標準化 RM 與標準化 PQ 的組平均尾段列。
  - 標準化 RM − PQ 尾段差 = 各組 (z_RM 尾段視窗平均 − z_PQ 尾段視窗平均) 的組平均，組 jackknife SE。
  - prompt 間距離 = 每個共同 prompt 的樣本到其他共同 prompt 樣本的平均距離，再對 prompt 平均；bootstrap 重抽 prompt。
- **程式正確性測試(合成分數，不是評估器分數):** 令合成 PQ = RM 視窗平均時，J^PQ 與 J^RM 最大差 < 2e-10、cosine = 1、比值差 ≈ 0;RM_raw 的 J 與 `d1_analysis.py` 的 J_mean 相對差 4e-16,A3_2560 的 RM_raw global z = 2.25(與 D1-ext 記錄一致)。
- 若獨立審查在評估器分數分析前發現程式錯誤，修正與新雜湊會記在下一節，並保留本版。

## 2026-12-14 20:36 增補(回應 D1b 分析程式獨立審查；評估器分數仍在抽取中，尚未做任何分析)
- 獨立審查:`reviews/INDEPENDENT_REVIEW_D1B_ANALYSIS.md`(sha256 b5dc05e3…,reviewer = Claude-independent),**ADOPT**,0 個 MAJOR、11 個 MINOR,不影響任何數字或讀法。鎖定的程式不修改，雜湊同 20:22。
- **m7(H-loc 的符號規則):** 只有當 global(J^u) > 0 且 global(J^q) > 0(且兩者 |z| > 2)時，才把比值差當成局部性比較來解讀;若任一 global 顯著為負，記為「符號不一致」,只分開報告 Δ 與 global,不解讀成「RM 比較局部」或相反。
- **m10a(manifest 來源):**
  - 建立程式 `code/d1b_manifest_builder.sh`(sha256 dc4a46bb…,在叢集讀每個 clip 自己的 JSON sidecar:group、sample、每秒獎勵 `r` 都取自 sidecar,不是從 Gram 檔複製;caption 取自 reference_gradient prompt 檔的同一 example;prompt_key = example id 的 sha1 前 12 碼)。
  - 私有 manifest(含 caption,不公開)的 sha256 = 855cd04eb8c7d8042464040e2b253a6e9af34539d26e831de1a0ac3f935fbed5;312 列(A3_2560 176、A6_2560 136)。
  - 因此 d1b_jq 的「sidecar 獎勵 = Gram 檔獎勵」檢查確實驗證了 clip 與梯度向量的對應。
- **m10b:** `results/d1b_repro_*.json` 是 d1b_repro.py 原始輸出刪掉兩個結構清單欄位(`group_keys`、`file_keys`,只列檔案鍵名)後的版本;判定欄位與數值未改。
- **m6:** A6_2560 的判讀字串只是描述，預測與否證只適用於 A3_2560。
- **m8 / m9(記錄):** prompt 間距離的 bootstrap 是近似(每個 prompt 的值不隨重抽重算;此項沒有預測方向)。MuQ-MuLan 對 5 秒輸入會把視窗重複成 10 秒(muq 0.1.0 行為),只影響描述性的 MuQ 文字相似度。
