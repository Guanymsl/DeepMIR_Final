# MQAScore 評估計畫(HW3 協議，評估專用;2026-12-15,尚未部署)

**範圍:**
- 對已存在的生成面板計算 MQAScore。
- 不生成、不訓練(parameter_updates = 0)。
- 不改 HW3 的定義。
- 程式包:`controller_maintenance_2026-12-14/mqa_candidate/reviewed/mqascore_eval_v1/`。

## 1. 定義(沿用 HW3,不改)
### Tag 抽取
- **模型:** Qwen3-4B-Instruct-2507(rev `cdbee75f`)。
- **指令與 parser:** 官方 MQAScore(commit `0ba54014`)的指令 `instruction_llm_tag_extraction.txt` 與 parser `extract_json`。
- **解碼:** transformers greedy(`do_sample=False`、`max_new_tokens=1024`),bf16,`seed 0`。
- 每個 caption 抽出 8 類 tag。
- **與 HW3 唯一的差異:** 在叢集 CPU 上預先算好(HW3 用 GPU)。
- 24 個 caption 的 tag 固定一次，所有 arm 共用。
- 檔案 `tags_v1.json` 以 sha256(caption) 為鍵，不含 example id、ytid 或 caption 原文。

### 打分
- **模型:** Music Flamingo(`music-flamingo-hf`,rev `e560c332`)。
- 每個 tag 套用該類別的 Yes/No 問句模板。
- P(Yes) 的算法:
  - 取答案位置的 next-token log-softmax;
  - 分別對 Yes 與 No 的五種寫法取 logsumexp;
  - P(Yes) = σ(logsumexp(logp[Yes]) − logsumexp(logp[No]))。
- **音訊前處理:** librosa 單聲道 22050 Hz,補零或截斷到 30 秒(本面板剛好 30 秒),再交給 processor 轉成 16 kHz。
- 每次只問一題(batch 1)。

### 一致性保證
- vendored 程式、指令與 parser 與 HW3 的 `vendor/MQAScore` 逐位元相同(共 23 個檔案，有 sha256 清單)。
- 實際使用的 protocol 必須等於 HW3 `mqa_baseline_v1/protocol.json` 的雜湊。protocol 包含:
  - system prompt;
  - 8 個問句模板;
  - yes/no token id;
  - 音訊設定;
  - 模型 class。
- 套件版本必須等於 HW3 那次執行的 freeze(torch 2.11.0+cu128、transformers 5.20.1 等)。
- 這些都在 CPU 測試中驗證。

## 2. 類別與總分
- 8 類全部都打分:genre、instrument、mood_theme、rhythm_tempo、vocal、production_sound_quality、context、others。
- **使用者要的 5 類分開報告:** genre、instrument、mood(= `mood_theme`)、rhythm_tempo、context。
- **每類分數:**
  - 先算每個 clip 該類各 tag 的平均 P(Yes);
  - arm 分數 = 這些 clip 平均的平均，只算有該類 tag 的 clip;
  - 缺的類別不補 0。
  - 因為 tag 只由 caption 決定，同一個 prompt 在各 arm 的有效 clip 集合相同。
- **總分(HW3 主指標)`MQAScore_default_attributes`:**
  - 每個 clip 先把官方 DEFAULT 類別的所有 tag 合起來取平均 P(Yes);
  - 再對 clip 取平均。
  - DEFAULT 類別 = genre、instrument、mood_theme、vocal、context。
- **次指標 `MQAScore_all_attributes`:** 8 類所有 tag 合併平均。
- **注意:** HW3 的總分含 vocal、不含 rhythm_tempo,和要求的 5 類不同。
  - 依「不改定義」保留 HW3 的總分。
  - 每個 clip、每個 tag 的分數都有保存，需要時可以另外算「5 類合併平均」,但只能當補充指標並清楚標示。
- 聚合公式在測試中重現了 HW3 的 summary(0.630303…,誤差 < 1e-12)。

## 3. 面板與優先順序(固定)
1. **s46:** A0、A3、A6(meas)、R0A6、DMA6、PDA6、R0A3。
2. **s42:** A0、A3、A6(meas)、DDPO。
   - DDPO 是 `fair_a1_lr3e4_s42_2560` 的 A6 資料夾，內容是 A1,lr 3e-4。
3. **之後的 set:** `ttr3_*`(PD3A6、M23A6)、`fair_ddpo_s46_*`(A1)。
   - 用 glob 找;產生它的 job 有 PASS 結果才納入。
4. **同 set 內的對照組:** 例如 `fair_a1` 的 A3,它是 5090 生成，是 DDPO 的同卡對照。
   - 音檔位元相同的 clip(s46 各 set 的 A3/A6)直接沿用分數，不重算。

**面板檢查:**
- 每個 arm 24 wav + 24 json;
- example id 必須等於核准的 24 個開發 prompt;
- generation seed 必須等於同 seed 的 A0 參考面板;
- 產生它的 controller job 必須 PASS。

**Caption 來源:** 開發驗證池 `gradient_eval.json`,和 `~/claude_eval` 相同。**不讀** 301–600,也不讀 final candidate 清單。

## 4. 卡與時間估計
### 記憶體
- Music Flamingo 的 bf16 權重是 16.53 GB(15.40 GiB)。
- HW3 在 32 GB 卡上的峰值是 16,024 MiB。
- **結論:放不進 16 GB 的 RTX 5070 Ti。**
- **做法:** 只在 5070 Ti 上把語言模型最後 4 層(1.74 GiB)留在 CPU RAM,每次 forward 由 accelerate 搬到 GPU 上計算。
  - 執行裝置、dtype、kernel 都不變。
  - 估計峰值 14.35 GiB。
  - 每次 forward 要多搬 1.86 GB。
  - 在 RTX 5090 上直接用 HW3 原本的載入方式。
- **數值等價的驗證:** CPU 上用小模型測，offload 與常駐的 logits 差 = 0。
- **決定性檢查:** 第一個 clip 會打分兩次，差 ≤ 1e-6(與 HW3 smoke 相同)。

### 每 clip 時間
- **HW3 實測(5090):** 100 clip、733 題、扣掉載入 83 秒 → 約 0.096 s/題。
- **5070 Ti 推估:**
  - 算力約 5090 的 0.42 倍 → 約 0.23 s/題;
  - 加上 offload 傳輸 0.16–0.31 s → 0.4–0.55 s/題。
- **本次 caption 的 tag 數:** 平均 8.6 題/clip(範圍 2–20;HW3 為 7.3)。
- **中央估計:** 約 4.4 s/clip(3.8–5.1)。規劃用 8 s/clip(約 1.6–2 倍的安全係數)。

### 總時間
- 核心(tier 1–2):264 個不重複 clip。
  - 用規劃速率:啟動 10 分 + 35 分 + 收尾 3 分 ≈ 48 分;
  - 用中央估計:約 25–30 分。
- 目前存在的全部面板:288 個不重複 clip(核心 264 + `fair_a1` 的 A3 24;s46 同 set 對照位元相同，直接沿用),用規劃速率約 51 分。
- 之後加入 ttr3 / ddpo_s46(最多約 120 clip)仍 ≤ 約 67 分。
- **申請 100 分鐘(≤ 120)。**

### 跳過規則
- 每個 arm 開始前估計成本:成本 = 尚未打過分的 clip 數 × 速率。
  - 前 8 個 clip 用 8 s;之後用實測平均 × 1.25。
- 剩餘時間不夠(還要留 60 秒)就跳過這個 arm,改試下一個。
  - 下一個若全是重複 clip,成本為 0。
- 收尾保留 180 秒。
- **只有 tier 1 與 tier 2 全部完成才算 PASS。**

## 5. 輸出
- **每個 arm:** `$STAGE/outputs/<set>/mqa_<ARM>.json`。
  - 每個 clip:各類分數、各 tag 的 P(Yes) 與 log-likelihood、總分;
  - 每個 arm:總分與各類平均。
- **job artifact 資料夾:** 原始 jsonl、`status.json`,以及不含 id 的 `mqa_summary.json`。
- **controller 結果:** 只放聚合數字。

## 6. 統計計畫
- **配對方式:** 以 example_id + generation_seed 配對。同 seed 家族共用 24 個 prompt 與 generation seed,已驗證。
- **每個 prompt 的差值:** d_i = score(arm, i) − score(對照, i)。
- **Bootstrap:** 對 24 個 prompt 有放回抽樣,B = 10000,seed 20261214(與其他指標相同),取 95% 百分位 CI。
- 每類只用有該類 tag 的 prompt,並報告 n。
- **主要比較:** 同家族內 arm − A0、arm − A3、A6 − A3。
- **跨卡比較:** s42 DDPO 是 5090 生成、meas s42 是 5070 Ti 生成，所以另外報告 DDPO − 同 set A3(同卡)。
- **用途限制:**
  - 結果只作描述與輔助判讀。
  - 不用來調參或挑選方法;最終方法依 FACTORIAL_PREREG。
  - 不做多重比較校正，所以不宣稱顯著。

## 7. 限制
- **Tag 在 CPU 上抽取:** greedy 解碼可能和 GPU 結果不同。tag 已固定且所有 arm 共用，所以配對比較不受影響;但絕對值和 HW3 不能逐點比。
- **LALM 評審本身有偏誤:**
  - context 在 HW3 平均 0.91,接近天花板;
  - 器樂曲幾乎沒有 vocal tag;
  - 官方 repo 尚未驗證能重現論文數值。
- **樣本小:** 只有 24 個 prompt,CI 寬。各 prompt 的 tag 數不同，所以總分其實是以 prompt 為單位的平均。
- **時間解析度:** 30 秒整段一起評，看不出結尾(尾段 5 秒)的局部變化，不能代替時間面向的指標。
- **跨卡數值:** 5070 Ti(含 offload)和 5090 的打分可能有 ~1e-3 的差異。同一次 job、同一張卡打所有 arm 可以避開這個問題。
- **只量文字對齊:** MQAScore 不量音質，要和 Audiobox / FD 等指標並列解讀。
- **授權:** caption 是 MusicCaps(CC BY-SA 4.0)。對外只公開聚合數字與 CI,不公開 clip id、caption 或音訊。
