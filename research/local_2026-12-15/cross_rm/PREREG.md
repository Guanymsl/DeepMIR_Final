# Cross-RM 第 2、3 階段 預先登記(PREREG)

寫於 2026-12-15 約 14:55(台灣時間)。寫的時候還沒有任何候選 RM 在 AIME 或反事實音訊上的新分數。
唯一已知的舊數字是 GCCA 訓練紀錄(`metrics.json`):R-AIME test 準確率 0.699、系統身分 BT test 0.685(GCCA 當時已看過 test 一次)。
本檔的 sha256 記在 `PREREG.sha256`。之後若有偏離，寫在 RESULTS.md 的「偏離預先登記」一節，本檔不改。

## 0. 標示與範圍

- **REAL**:AIME 真人偏好(disco-eth/AIME + AIME-survey,CC-BY-4.0,只用 Music Quality 題)、seed-46 A0 開發音訊。
- **TOY**:合成音訊(本研究不打算用；若有，一律標 TOY)。
- 只用筆電 GPU 與 lab cluster CPU(login host,nice 15,≤ 4 threads)。不碰 lab GPU、RL holdout(MusicCaps 301–600、frozen_candidate_list)。

## 1. 候選者與分數定義(每個 10 秒 AIME crop 一個純量)

| 名稱 | 分數 | 主要/次要 |
|---|---|---|
| R-AIME | 凍結 MERT-v1-330M(最後一層)+ 同學的 MLP head(sha256 cd81ecea…);GCCA 原管線：mono 24 kHz、10 秒不重疊 chunk、中心 5 秒窗池化(邊界截斷)、每秒 r,R = r 的平均 | 主要 |
| Audiobox Aesthetics | 釘選本機版，官方 16 kHz、10 秒窗;PQ 為**事先指定的主要軸**;CE、CU、PC 為次要軸;另報「val 上準確率最高的軸」(val 選、test 報一次) | PQ 主要 |
| MuQ-Eval | A1(凍結 MuQ-large-msd-iter + attention pooling + MLP,MusicEval 訓練);MI 為主要;TA 次要(只看音訊) | MI 主要 |
| BT-系統身分 | 只在 AIME train 對上擬合 13 個系統的 Bradley–Terry 強度 θ(L2 = 1e-4,θ 平均為 0);crop 分數 = 其系統的 θ | 基準 |
| CLAP 文字相似度 | laion/larger_clap_general,crop 音訊嵌入與描述文字嵌入的 cosine | 非品質參考 |
| MuQ-MuLan 文字相似度 | OpenMuQ/MuQ-MuLan-large,同上 | 非品質參考 |

MuQ-Eval 若無法安裝或授權不明，照實寫明並繼續其他候選。

## 2. 資料切分

- 完全沿用 GCCA 的切分：seed 42,依描述群組 80/10/10;manifest `aime_mq_pairs.csv` sha256 4f7335fc…(本機副本已與 cluster GCCA 副本逐位元比對一致)。
- train 6240 對、val 780 對、test 780 對;每個描述是 13 個系統的完整循環賽(78 對)。val、test 各 10 個描述、130 個 crop。
- 不完整 crop 1 個(在 train),相關的 12 對排除。
- **任何選擇只用 val;test 只報一次。** R-AIME 的 val 曾被用來做 early stopping(選 val BCE 最低的步),所以 R-AIME 的 val 數字是樂觀的;R-AIME 用 AIME train 訓練，所以它的 test 是同分佈(in-distribution)結果。

## 3. 第 2 階段指標(val 與 test 都報;主要結論只看 test)

1. **成對準確率**:預測 = sign(s_a − s_b)。人類平手 = 0(資料沒有平手碼),照實回報。分數完全相等算 0.5,另外計數。
2. **AUROC**:以 Δs = s_a − s_b 預測 y;把每對加上翻轉版本(−Δs, 1−y)以消除順序效應。
3. **相關**:系統層級 — 13 個系統在該 split 的人類勝率 vs 該系統平均分數，Spearman ρ 與 Kendall τ。crop 層級 — crop 在其描述循環賽中的勝場數 vs crop 分數，每個描述算 Kendall τ_b,再對描述取平均。
4. **描述內排名**:上面的描述內 Kendall τ_b 平均;以及 top-1 命中率(RM 最高分的 crop 是否為人類勝場最多者;人類並列時以命中比例計)。
5. **跨生成器**:test 上每個系統「涉及該系統的對」的準確率。BT 的 leave-one-system-out(LOSO):剔除涉及系統 s 的 train 對重新擬合，s 的 θ 設為其他系統 θ 的平均(0),報涉及 s 的 test 對準確率。若時間允許(非必要):R-AIME head 的 LOSO 重訓(同 GCCA 超參數、val BCE 早停)。
6. **校準**:在 val 上擬合 P(a 勝) = σ(a·Δs + b)(Δs 先除以 val 上 Δs 的標準差),報 test ECE(10 個等寬分箱，對稱化)、Brier、log loss。
7. **穩定性**:(a) crop 平移 ±1 秒(從原始音軌重切，只在 val+test crop,越界者略過並報數量);(b) 重新編碼為 MP3 128 kbps 與 64 kbps。報：原分數與擾動後分數的 Spearman、|Δs| 平均除以乾淨分數的跨 crop 標準差、用擾動後分數算的 test 成對準確率。
8. **成本**:每個 10 秒 clip 的秒數(GPU,含編碼器)與峰值 VRAM(torch.cuda.max_memory_allocated)。
9. **長度/窗**:整個 crop vs 1 / 2.5 / 5 / 10 秒不重疊窗，取窗平均(10 秒窗 = 整個 crop)。每個窗**單獨**送進模型(R-AIME 也重新編碼該窗)。報各窗長的 test 成對準確率，以及窗平均分數與整 crop 分數的 Spearman。
10. **系統身分(關鍵量)**:
   - **P1(主要)**:Δacc = 「BT + RM」組合模型的 test 準確率 − BT 單獨的 test 準確率。組合模型 = 在 val 上擬合的邏輯迴歸 y ~ σ(α·Δθ + γ·Δz),z = 以 val 標準差標準化的 RM 分數。CI 用配對 bootstrap。
   - **P2**:只看「系統身分沒有資訊」的 test 對：train-BT 預測機率落在 [0.4, 0.6] 的對，報 RM 準確率與對數。
   - **P3**:系統內殘差相關：test 的 130 個 crop,勝場數與 RM 分數各自減掉該系統(在 test 內)的平均，再算 Spearman。
   - 另報 test log loss:BT 單獨 vs BT + RM。
11. **資料汙染揭露**:R-AIME 用 AIME train 訓練(val 用於早停);MuQ-Eval 用 MusicEval 訓練(與 AIME 有重疊的生成器家族，但不是 AIME 的 clip);Audiobox 與 MuQ-MuLan、CLAP 的訓練資料是否含 AIME 未知(AIME 2025 年才公開，可能性低),照實寫。

**統計**:所有 CI 是 percentile bootstrap,B = 10000,以「對」為單位配對(各 RM 用同一組重抽樣);headline 數字另報以描述為群組的 cluster bootstrap(val/test 各只有 10 個描述，這個 CI 會比較寬，是較保守的版本)。

**第 2 階段判讀規則**:
- 「最符合人類偏好的 RM」= 非身分 RM 中 test 準確率最高者;只有當它與第二名的配對差 CI 不含 0 時才宣告勝出，否則寫「並列」。
- 「RM 在系統身分之外有資訊」= P1 的 95% CI 下界 > 0。
- R-AIME 的結果一律標注「同分佈」。

## 4. 第 3 階段：穩健性與時間偏差

**固定子集**:24 首 seed-46 A0 開發 clip(30 秒)+ 52 個 AIME test crop(10 秒;每個系統 4 個，依 sha256 雜湊排序選出，不看分數)。

**擾動**(D = clip 長度;位置 start = [0,3)、middle = 中央 3 秒、end = [D−3,D)):
- 結尾：自然淡出 2 / 4 / 6 秒(線性);hard cut(最後 3 秒數位靜音);append 3 秒靜音(長度變 D+3);中間插入 2 秒靜音(保持長度 D);淡入 4 秒(和淡出對照)。
- 雜訊：白噪音 SNR 30 / 20 / 10 dB;粉紅噪音 SNR 20 / 10 dB;hum 50 Hz 與 60 Hz(含 3 個諧波)SNR 20 dB。
- 音量：±6、±12 dB(浮點，不截幅，只測響度)。
- 失真：hard clipping 於峰值的 0.5 倍與 0.25 倍(RMS 對齊回原值);tanh 失真(drive 4,RMS 對齊)。
- 結構：重複(中間三分之一的片段鋪滿全長);2 秒片段 loop 鋪滿;1 秒、5 秒區塊的時間打亂(固定種子)。
- 同一擾動、不同位置：3 秒白噪音 burst(SNR 0 dB,加在該段)、3 秒 dropout(數位靜音)、3 秒以 −40 dBFS 白噪音取代;各放在 start / middle / end。

**打分**:整個 clip(30 秒 clip:R-AIME 用原管線;Audiobox 用官方 10 秒窗加權平均;MuQ-Eval 對 10 秒窗取平均，因為它只吃 ≤ 10 秒)以及不重疊 5 秒窗(位置剖面)。窗長掃描 1 / 2.5 / 5 / 10 秒只做乾淨音訊與 6 個關鍵擾動(fade4、hard cut、−40 dBFS 尾段、白噪音 20 dB、1 秒打亂、+6 dB)。R-AIME 另報「整段編碼後取窗內每秒 r 的平均」(這才是 RL 用的 reward)。

**效果量(只在同一個 RM 內比較)**:d = 平均(s_擾動 − s_乾淨)/ 該 RM 在同一子集乾淨音訊上的跨 clip 標準差;另報百分位排名變化(擾動後分數在乾淨分佈中的百分位 − 原百分位)。開發集與 AIME 子集分開算。不把不同 RM 的標準化分數當成同一知覺尺度。

**問題與判讀規則**:
1. 哪個 RM 最符合人類偏好 → 第 2 階段規則。
2. 哪個最可被 hack → 「不該讓分數上升」的集合 H = 所有雜訊、hum、失真、clipping、dropout、打亂、loop、重複、音量 ±、append/insert 靜音(淡出、淡入不在 H)。hack 指數 = H 中最大的正 d;同時報 H 中 d 顯著 > 0(CI 下界 > 0)的擾動數。最可 hack = 最大正 d 最大者;若前兩名 CI 重疊則寫「無法區分」。
3. 尾段懲罰是否 R-AIME 專屬 → 乾淨 A0 clip 上 T = (最後 5 秒窗 − 0–24 秒內的主體窗平均)/ 主體跨 clip 標準差(5 秒窗、2.5 秒 hop)。另一 RM 若 T 的 CI 上界 < 0 且 |T| ≥ R-AIME 的 50%,算「共有」;CI 不含 0 但 < 50%,算「部分共有」;否則「專屬」。AIME crop(通常不是自然結尾)上也算同樣的邊緣剖面。
4. 自然淡出能否和壞結尾分開 → 每個 clip 配對比較：淡出(2/4/6 秒)vs 壞結尾(hard cut、−40 dBFS 噪音尾、end 位置的噪音 burst、end 位置 dropout)。指標 = 平均 [s(淡出) − s(壞結尾)]/SD_clean 與配對 AUROC。前提假設(寫明):自然淡出是可接受的結尾，壞結尾是真的劣化(本研究沒有這些擾動的人類標註)。CI 下界 > 0 且 AUROC ≥ 0.75 → 「能分開」。
5. 短窗分數可靠嗎 → AIME:各窗長 test 準確率與整 crop 的差(配對 CI)、窗平均與整 crop 的 Spearman、單一窗與整 crop 的 Spearman 平均。「可靠」= 準確率差的 CI 包含 0 且下界 > −2 pp,且 Spearman ≥ 0.8。
6. R-AIME 時間偏差從哪來:
   - (a) 編碼器：乾淨 A0 clip 的原始 MERT 特徵(每秒平均)在尾段是否偏離主體(與主體平均的 cosine 距離、範數);以及 chunk 邊界測試：把 10 秒 chunk 的起點平移 5 秒重新編碼，看懲罰是否跟著 chunk 邊界走。
   - (b) 邊界/窗處理：鏡像補邊(兩端各 reflect 3 秒再編碼，只對原本的 bin 打分)與「不池化」(只用 1 秒 bin),看邊緣懲罰是否消失。另比較開頭與結尾：若只是邊界處理，兩端應該對稱。
   - (c) head:把尾段的池化向量換成主體向量(head 輸入置換)只是恆等式，不做;改看 AIME crop(沒有自然淡出、但同樣有邊界)上的邊緣剖面 — 若 AIME crop 也有同樣大的邊緣懲罰 → 窗/邊界或訓練目標;若沒有 → 內容(淡出)本身。
   - (d) 訓練目標：若時間允許，用替代池化(鏡像)在快取的 train 池化特徵上重訓 head,看邊緣剖面是否變平。
   判讀：某個來源「被支持」= 移除該因素後 A0 的 T 變化量的 CI 不含 0,且回到 |T| < 50% 原值。
7. 其他 RM 還需要 R0-body 嗎 → R0-body(把最後 6 個 bin 換成前 24 個 bin 的平均)只在該 RM 有「共有」或「部分共有」的尾段懲罰，且淡出相對主體的懲罰 CI 不含 0 時才需要;否則不需要。

## 5. 公開安全

輸出不含 clip id、描述/caption、使用者名稱、主機、絕對路徑;crop 用匿名索引(sha256 排序)。私有對照表放 `private/`,不公開。特徵快取在 `features/`(npz,以匿名索引 + split manifest hash 為鍵)。
