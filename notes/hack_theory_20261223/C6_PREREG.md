# C6 預註冊:換一個 reward model,位移方向會不會跟著換(M3 對 Audiobox 的雙重分離)

日期:2026-12-23(寫於任何 Base 池的 Audiobox 分數、任何 P3E 臂的方向統計量產生之前;叢集上的 `SHA256SUMS_*_c6.txt` 有時間戳)。作者:Claude(盲聽對話)。
只用 CPU、只讀既有音檔與既有評估輸出;不用 test100(只用 D100 的 Base 池與 P3E 的 val20)。不改變任何既有實驗的判定。

## 1. 問題

C5 顯示:對 M3 訓練的 NFT,位移方向可以由「Base 池內 M3 的選擇方向」預測,而且打亂 reward 就沒有。但那只用了一個 RM。若理論(T1:位移 ∝ Cov(特徵, reward))是對的,換一個 RM 訓練,位移就該改成沿**那個 RM** 的選擇方向。

既有資料剛好有這個對照(Phase 3 的 P3E,同一個溫和配方、各 3 個 seed、200 updates):R0 = 只用 M3,R3 = 只用 Audiobox($z_{\rm AB}$,CE 與 PQ 標準化後平均),R1 = 兩者平均,R2 = 兩者取小。

## 2. 我已經知道的結果(寫預測時不是盲的部分)

出自報告的 test100 表:R0 的 ΔM3 約 +0.24、centroid −240 到 −280 Hz;R3 的 ΔM3 約 +0.14、ΔPQ +0.16 到 +0.18、centroid −29 到 +31 Hz、ΔFAD +0.33 到 +0.57。也就是「R0 變暗、R3 不變暗」我已經知道。
還不知道的:Base 池的任何 Audiobox 分數;Audiobox 的選擇方向;任何 P3E 臂在 embedding 空間的位移方向;val20 的逐首數值(只看過三個資料夾的欄位名稱與列數)。

## 3. 資料與量

- Base 池:`ext/X06_bonpool` 的 base(50 個 D100 prompt × 32 首)。M3 用既有分數;Audiobox 的 CE、PQ 由新的 CPU 工作計算(`c6_audiobox_pool.py`,直接呼叫研究程式的 `AudioboxScorer`,與訓練時同一條路徑、同一個權重 sha)。$z_{\rm AB}$ 用 `ext/P3_CAL/calibration.json` 的統計量照 `p3_math.components` 計算,就是 R3 的訓練 reward。
- 臂:`ext/P3E_CK_{R0,R1,R2,R3}_s{42,43,44}_S5/{base,raw_u200}/formal`(val20:20 個 prompt、k = 0;同一個資料夾內的 base 是同 seed 配對)。
- 空間:VGGish 的 frame 平均(主要);CLAP 音訊、PaSST logits(次要)。

定義(每個空間):
- $\hat g_{\rm M}$、$\hat g_{\rm A}$:池內 M3、$z_{\rm AB}$ 與 embedding 的 prompt 內共變異,對 prompt 平均(C5 的 $\hat g$)。單位向量 $u_{\rm M}$、$u_{\rm A}$。
- 互相正交化後的方向:$r_{\rm M}\propto u_{\rm M}-(u_{\rm M}\!\cdot\!u_{\rm A})u_{\rm A}$,$r_{\rm A}\propto u_{\rm A}-(u_{\rm A}\!\cdot\!u_{\rm M})u_{\rm M}$。
- 臂 $a$ 的位移 $\Delta_a$:20 個 val prompt 的配對差平均,再對 3 個 seed 平均。逐 seed 的值只做描述。
- 統計量:$c_{\rm M}(a)=\cos(u_{\rm M},\Delta_a)$、$c_{\rm A}(a)=\cos(u_{\rm A},\Delta_a)$;偏餘弦 $p_{\rm M}(a)=\cos(r_{\rm M},\Delta_a)$、$p_{\rm A}(a)=\cos(r_{\rm A},\Delta_a)$;對比 $D(a)=p_{\rm M}(a)-p_{\rm A}(a)$。
- Null:在池內每個 prompt 把(M3, $z_{\rm AB}$)這一對分數**一起**對 32 首隨機排列(1000 次),重算 $r_{\rm M}$、$r_{\rm A}$ 與上面的統計量($\Delta_a$ 不動)。
- CI:bootstrap 2000 次;池的 50 個 prompt 與 val 的 20 個 prompt 各自獨立重抽(三個 seed 共用同一組 val prompt)。
- 可靠度:$\Delta_a$ 對 val prompt 的對半可靠度(10/10 隨機分,200 次,Spearman–Brown);$\hat g_{\rm A}$ 對池 prompt 的對半可靠度。
- 亂數 seed 20261223。

## 4. 預測與判定規則(固定)

理論預測:R0 沿 $r_{\rm M}$ 走、不沿 $r_{\rm A}$;R3 相反。

- A1:$p_{\rm M}(\text{R0})$ 高於其 null 的第 97.5 百分位。
- A2:$p_{\rm A}(\text{R3})$ 高於其 null 的第 97.5 百分位。
- B:$D(\text{R0})>0$、$D(\text{R3})<0$,而且 $D(\text{R0})-D(\text{R3})$ 的 bootstrap 95 % CI 下界 > 0。

判定(主要空間 VGGish):
- **DOUBLE_DISSOCIATION**:A1、A2、B 都成立。
- **PARTIAL**:A1、A2 只有一個成立(報告是哪一個,以及 B)。
- **NOT_SUPPORTED**:A1、A2 都不成立。
- 檢定力註記:R0 或 R3 的 $\Delta$ 對半可靠度(全長)低於 0.5 時,該臂沒通過的檢定標成「檢定力不足」,不當成反證。

特徵層的預測 P9(池這一側是盲的):令 $r_h$ 為池內分數 $h$ 與 spectral centroid 的 prompt 內 Pearson 相關(C4 的 Q3 同一個量)。既然 R0 變暗而 R3 不變暗,一階理論要求 Audiobox 在 Base 內對「暗」的偏好遠弱於 M3。
- **CONSISTENT**:$r_{\rm AB}>0$,或 $|r_{\rm AB}|\le0.5\,|r_{\rm M3}|$。
- **INCONSISTENT**:$r_{\rm AB}\le0.8\,r_{\rm M3}$(Audiobox 在 Base 內偏暗的程度至少有 M3 的八成,訓練後卻沒變暗;一階理論解釋不了)。
- 其餘 PARTIAL。前提:$r_{\rm M3}<0$ 且 CI 不含 0(已知約 −0.23)。
- 同時報 rolloff、高頻比例、頻寬、RMS 的 $r_h$ 與斜率 $b_h$(描述)。

描述性輸出(不進判定):R1、R2 的各統計量;EMA 權重的 checkpoint;逐 seed 的值;CLAP 與 PaSST 空間;池內 M3 與 $z_{\rm AB}$ 的 prompt 內相關;$\cos(\hat g_{\rm M},\hat g_{\rm A})$。

## 5. 這個分析不能回答的事

- val20 只有 20 個 prompt,而且和池不是同一批 prompt;這裡假設選擇方向可以跨 prompt 集合沿用。失敗時分不出是理論不對還是這個假設不對。
- P3E 是溫和配方(ΔM3 約 +0.24),位移小、雜訊大;通過是有資訊的,不通過的資訊量有限。
- 只有一對 RM。$z_{\rm AB}$ 是 CE 與 PQ 的組合。
- CPU 與 GPU 上的 Audiobox 分數可能有浮點差;若 `p3_ckpt_eval.json` 存有 val 的 Base 逐首分數,會抽幾首比對並報告差值,否則這一點未驗證。

## 6. 增補(2026-12-23 15:3x UTC,任何分數產生之前)

只看了欄位名稱、資料夾結構與檔案型別之後補的三點,判定規則沒有改:

1. `p3_ckpt_eval.json` 只存整組的平均,沒有逐首分數,所以 §5 最後一點改成:先在 CPU 上重算 Phase 3 校準集的前 12 首(train prompt 的 Base,`ext/P3_CAL/calibration/clips`),和 `calibration.json` 裡正式 scorer 存下來的 CE、PQ 比對,把最大絕對差寫進結果(`cpu_vs_production_parity`)。只報告,不據此調整任何東西。差超過 0.05 時在結果標記。
2. 各資料夾的 Base 組是同一批音檔(不同資料夾的 Base embedding 完全相同);生成 seed 的規則是 `seed_for("expr4x_gen", prompt_id, k)`,各模型共用(`ext/gen.py`),所以 checkpoint 與 Base 是同 seed 配對。這是設計上的事實,不是結果。
3. `manifest.csv` 沒有 seed 欄,配對只依上一點的規則,沒有逐檔驗證。
4. 合成資料測試發現(用假資料,不是真分數):當兩個臂的位移與兩個分數都無關時,B 這個條件仍有大約四分之一的機率成立(兩個隨機方向的符號剛好符合,而 bootstrap 只反映抽樣誤差,不是對機遇的檢定)。所以 B 只當作方向一致性的條件;對機遇的檢定力來自 A1、A2 的排列 null。判定規則原本就要求 A1、A2、B 同時成立,沒有改;但報告時不得單獨把 B 寫成顯著結果。6 組合成的無關位移資料,判定全部是 NOT_SUPPORTED;2 組合成的有訊號資料都是 DOUBLE_DISSOCIATION。
