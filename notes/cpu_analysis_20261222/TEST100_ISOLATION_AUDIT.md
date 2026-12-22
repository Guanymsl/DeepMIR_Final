# test100 隔離稽核：wave 29 設計的每個數字與門檻從哪裡來(2026-12-22)

**結論：沒有找到由 test100 推出的 wave 29 門檻或數字。** 評估集、gate 程式、YAML、所有數值門檻都追溯到 D100、VAL20 / 訓練資料、DDPO checkpoint、白雜訊 Monte Carlo,或是沒有資料來源的整數邊界。有三項文件 / 流程上的發現(F1–F3)與兩項設計觀察(O1–O2),只報告，不修改任何 wave 29 檔案。

- **稽核者:** CPU 分析(與 wave 29 設計無關的另一條工作線)。獨立 subagent 已抽查時間線、祖先關係、gate 常數、YAML 與引用行號(都相符);它補出一項漏列的先驗，並更正 F2 的一個計數(fade2 63 個，原寫 66 個是含 v1 的全部 NFT arm)。實驗室 mtime 與 Phase 2 邊界的來源它無法核對。
- **規則(使用者 12/22):** 由 test100 算出的 CPU 分析只描述 / 診斷既有結果，不得用於新方法的調參、選擇或 gate 設計。
- **範圍:** `expr4/phase3/docs/W29_PILOT_PREREG.md`、`W29_PILOT_PREREG_AMENDMENT_1.md`、gate 程式 `expr4/ext/w29.py` 與 `w29_muq.py`、`expr4/ext/experiments/W29_*.yaml`(30 個)、設計來源 `notes/math_analysis_20261222/MATH_RESULTS.md`(§Pilot 設計、§Q3、M2、M7、M8)與 `notes/cpu_analysis_20261222/CPU_ANALYSIS_RESULTS.md`(K1–K10)。
- **方法:** git commit 時間(UTC)與祖先關係、逐檔 grep、把每個數字對回原始表格重算或查出處。

## 1. 時間線(UTC,git commit 時間;t6 為實驗室檔案的 mtime)

| 時間 | commit | 事件 |
|---|---|---|
| 12/17 04:55 | d7a566f | P1A 文件(`expr4/ext/docs/P1A_LEARNING_CURVE_AND_REWARD_HACKING.md`)。§3a 是 VAL20,§3b 是正式測試集(標「探索性，未用於任何選擇」) |
| 12/21 17:54 | af7afdd | 研究盤點 REPORT / SUMMARY(`notes/final_inventory_20261222/`) |
| 12/22 08:23 | 90aa44f | CPU 分析預註冊 |
| 08:48 | 7e20f9d | 數學線 M6–M7 與 MATH_RESULTS(含 §Pilot 設計);09:35 caa54b5 審查修正，09:36 a060f83 合併 |
| 09:57 | 6480643 | CPU D8:使用者要求的 hack 轉移表 |
| 10:20 | 6f97c34 | 數學 phase 2:XM / REG / V1D 預測(結果前) |
| 10:30 | c4e2836 | CPU K1–K9(cpu 分支) |
| 10:42 | 42fe42d | 數學 phase 2,新增 §Q3(math 分支)。c4e2836 與 6480643 **都不是**它的祖先;11:41 5da521e 合併 |
| 11:53 | ebff5b6 | CPU:test100 caption 改讀 data/test.csv |
| 11:59 | 025543b | CPU K10 與 t5 正式表 |
| 12:10 | 59ffe5a | CPU 分析合併進 phase3 |
| 12:12–12:16 | (實驗室) | t6 的中間檔:test100 干預音檔的 Audiobox 分數與特徵寫入共享儲存區(未 commit、未彙整;見 F3) |
| 13:12 | c55a46a | wave 29 預註冊、程式、YAML;13:15 914d182、13:30 0d22acf |
| 14:04 | a44df85 | amendment 1(讀法規則 R1 / R2) |
| 14:15 | (實驗室) | t6 的 test100 P0-A 結果(M3 分數、hypotheses 等)第一次存在 |

test100 的 P0-A 結果在 wave 29 預註冊之後 63 分鐘、amendment 1 之後 11 分鐘才出現。

## 2. 評估集與程式

- 預註冊第 9 行:「All evaluation is on the development set D100 ... test100 is not generated, scored or opened by any wave-29 item.」
- `w29.py`、`w29_muq.py` 中 "test" 這個字串出現 0 次;gate 經 `ext.devset` 讀 D100(`w29.py:596`)。
- 10 個評估 YAML(`W29_EV_*`)都是 `X00_devset`、`dev_n: 100`;30 個 W29 YAML 中沒有一個含 "test"。
- 獨立審查 `expr4/phase3/reviews/wave29/INDEPENDENT_REVIEW_P29.md` 也確認只用 D100。

## 3. 每個數字的來源

`w29.py` 的 `CRITERIA` 與 YAML 一一對應(YAML 不符時 item 會拒跑)。

| wave 29 數字 / 門檻 | 值 | 來源 | 由 test100 推出? |
|---|---|---|---|
| 主要終點：斜率改善 `slope_improvement` | 30 % | MATH §Pilot 設計 / §Q3(整數邊界，無資料來源) | 否 |
| `dm3_min` / `dm3_stop` | 0.2 / 0.1 | MATH §Pilot 設計(整數邊界) | 否 |
| `overshoot` | +10 % | MATH §Pilot 設計(整數邊界) | 否 |
| `design_fad_reduction` | 0.35 | MATH:「約等於 c=1 跨 seed 的 FAD SD」。c=1 200 輪 s42 / 43 / 44 的 ΔFAD +0.464 / +0.288 / −0.221 出自 REPORT 的「相對 Base 的 Δ(D100)」表(REPORT:1533);三者 SD = 0.356 | 否(D100) |
| `design_clap_margin` / `kl_margin` | 0.01 / 0.05 | 沿用 Phase 2 的 D100 GQ 邊界;文件註明未用測試集 | 否 |
| `r4_centroid_hz` | 1801.4 Hz | D100 reference(X05 ref:identity)重心平均，我重算相符(sd 1022.5)。同樣算法在 test100 reference 上是 1996.1 Hz,不是 wave 29 用的值 | 否(D100) |
| D100 Base 重心 | 1752–1755 Hz | D100 Base | 否 |
| VAL20 Base 重心 | 1645 Hz | VAL20(訓練 prompt 分布) | 否 |
| 「dose03 驗證重心約 −26 %」(只用來說明 η) | −26.3 % | VAL20 r200(1212.1 Hz)對 VAL20 Base | 否 |
| 「tilt −21.2」(MATH 的錨點理由，被 wave 29 修正) | −21.2 | D100(REPORT:1422,出處 RA:125) | 否 |
| ε、η、λ_0、λ_max、c | 0.05、0.5、0、100、0.3 | MATH §Pilot 設計 / §Q3 與 dose03 配方;wave 29 §3 寫明「rough prior, not measured」 | 否 |
| 「f 的組內 sd / mean(f_B) ≈ 0.2、M3 組內 sd ≈ 0.3」(只用來說明 η 的量級) | 0.2 / 0.3 | wave 29 §3 自己標為「rough prior, not measured」;**來源沒有追到** | 未追到;未用於任何門檻 |
| 「訓練 prompt 間重心相對 sd ≈ 0.4 / 輪」(只用來否決常數錨點) | ≈ 0.4 | wave 29 說是訓練 prompt 的逐輪散布;**我沒有追到它的計算** | 未追到;內容指訓練資料 |
| FOA 的 1/3 訊號損失 | 1 / 3 | 解析式 1 / (n − 1) 與單元測試的 Monte Carlo | 否 |
| NONINF:FAD / KL / AB | +1.0 / +0.05 / 0.10 | MATH §Q3(整數邊界，無資料來源) | 否 |
| 旗標:LUFS / crest / HF・rolloff / fade5 / 多樣性 | 1 LU / 1 dB / −5 % / 10 % / −10 % | MATH §Q3(整數邊界，無資料來源);軸的選擇見 F2 | 否 |
| `max_flags`(≥ 2 個旗標就停) | 1 | MATH §Q3 | 否 |
| `bootstrap_n` / α | 2000 / 0.05 | 慣例 | 否 |
| `ROUND1_ABS_G_MAX` | 0.02 | 配對檢查的工程容差(第 1 輪是 Base adapter,g 應約為 0) | 否 |
| `FADE_S` | 5 s | MATH §Q3「最後 5 s」 | 否 |
| probe:`c_n` | 1.035 | MATH:553–557 的白雜訊 Monte Carlo(c_n(200)) | 否 |
| probe:φ、逐 tensor 範數、PR 137–157 / 192 | — | DDPO s42 的 AdamW 狀態與 checkpoint | 否 |
| probe 讀法區間 | 0.8–1.25 / > 1.5 / < 0.67 | MATH §Q3(預先寫定的區間) | 否 |
| M7 / M2 的 prompt 內相關 | −0.45 / −0.54 / −0.44 | P1A:47,也就是 §3a 的 VAL20(20 首 × 9 個 checkpoint 狀態，扣除 prompt 平均) | 否(VAL20) |
| amendment 1 | α 0.05、B 2000、λ > 100 不會觸發的說明 | 沒有新的資料推得數字 | 否 |

## 4. 發現(只報告，不修改)

- **F1(文件，低):MATH_RESULTS M2 引用了一個測試集數字當作佐證。** `MATH_RESULTS.md:192` 寫「與正式 test 上 100/100 prompt 的 centroid 下降(P1A:54)一致，但未直接檢驗」。P1A:54 在 P1A §3b(正式測試集，標「探索性，未用於任何選擇」)。這句只是 M2 玩具定理的一致性說明;wave 29 沒有任何數字或門檻用到它。同檔 PR2(:412)在 test100 上計分，是預測的評估，不是設計輸入。
- **F2(文件，低):wave 29 列為設計來源的 CPU 文件同時含 D100 與 test100 的列。** wave 29 第 5 行與第 14 行引用 CPU K1–K10;當時(025543b)K3、K8、K10 含 test100 的描述數字(例如 K3 的 formal NFT test100:多樣性 −22.0 dB、fade2 +25.6 dB、LUFS +3.2、crest −5.8 dB)。這些數字沒有一個出現在 wave 29 文件、程式或 YAML 中。wave 29 用到的 hack 方向(變大聲、crest 下降、fade 消失、多樣性下降)在 D100 上都有同樣的支持(D100 的 105 個 1.5 NFT arm 中,CI 不含 0 的:LUFS 上升 68 個、crest 下降 89 個、fade2 上升 63 個、多樣性代理下降 103 個;CPU K3 / K16)。CPU 文件現已把所有 test100 列標成「〔test100:僅描述〕」。
  - §Q3 旗標的軸(響度、crest、HF、淡出、多樣性)沒有寫出資料來源。可追到的前例都不是 test100:REPORT / SUMMARY(12/21)中 P1 的響度上升(test553,較早階段的正式測試集，不是 Expr4 test100)、P2 temporal NFT 的淡出與 MuQ 多樣性(開發集)、使用者經主 session 轉達的指令(CPU D8,09:57Z,要求檢查 hack 是否轉移到響度、壓縮、淡出、多樣性)。D8 也不是 42fe42d 的祖先，所以從 D8 到 §Q3 的資訊流只能經由對話，沒有 git 紀錄。
- **F3(流程，低):test100 的中間檔在 wave 29 預註冊之前就已在實驗室共享儲存區。** t6 在 12:12–12:16Z 寫出 test100 干預音檔的 Audiobox 分數與特徵(M3 與 hypotheses 要到 14:15Z)。這些中間檔沒有 commit、沒有彙整;wave 29 沒有任何數字對應到 Audiobox 干預結果。列出只是為了完整。

## 5. 設計觀察(與 test100 無關;只報告，不修改)

- **O1:LUFS 與 crest 兩個旗標在 1.5 上會重複計算同一個位移。** ACE-Step 1.5 的輸出 peak 一律正規化到 −1 dBFS(`acestep/inference.py` 預設;實測 45,720 首 100 %),所以 Δcrest = −ΔRMS 恆成立。D100 的 1.5 NFT arm 間 corr(ΔRMS, Δcrest) = −1.000、corr(ΔLUFS, ΔRMS) = 0.97(CPU K11)。「≥ 2 個旗標就停」與 H_disp「4 軸中 ≥ 2 軸」都可能因為一次響度變化同時舉起 LUFS 與 crest 兩個旗標。若要改，只能在結果前以 dated amendment 處理;這裡不提建議門檻。
- **O2:FOA 預期訊號的參考值。** wave 29 / MATH 引用的 prompt 內 M3–重心相關 −0.45 來自 VAL20 的 checkpoint 狀態(含訓練造成的變異)。在 D100 X06 的 Base 池(50 個 prompt × 32 首，同一模型、只有生成 seed 不同)上，這個相關是 −0.23 [−0.29, −0.16](CPU K13)。FOA 的 `sc_foa_removed` 預期會比以 −0.45 推算的值更接近 1/3 的虛無值。這不影響任何門檻。

## 6. 沒有檢查的項目

- 實驗室上 wave 29 item 的執行紀錄(只查了 repo 中的設計與程式)。
- 「訓練 prompt 間重心相對 sd ≈ 0.4」與「組內 sd ≈ 0.2 / 0.3」兩個先驗的計算(§3 表中標為未追到)。
- 數學線 phase 2 其他段落中與 wave 29 無關的 test100 引用。
