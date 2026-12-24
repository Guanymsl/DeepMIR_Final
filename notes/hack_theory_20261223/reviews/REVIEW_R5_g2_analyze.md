14 個 finding(blocker 1 / major 3 / minor 10)

審查 R5,對象:`GPU_SPEC.md` v2.2(sha256 94fb3bfc…)、`g2_analyze.py`(b63a7212…)、`test_g2_analyze.py`、`sim_g2_rules.py/.out`。審查後 sha256 未變。重現程式與輸出在 `reviews/r5_tests/`。
模擬都是合成資料。「idio」是各臂獨立雜訊(作者用 .15 / .4;.05 是我多加的低雜訊情況)。

## Blocker

**F1. 劑量線第一段(λ 0 到 .25)的內插偏差會讓「單純縮小 LoRA」過 E1 線,也會過 H4 線。**
- 位置:GPU_SPEC.md:134(0.86–1.05)、154–174(成立線 0.8、偽陽性 ≤ 3 %)、235;g2_analyze.py:74–96、253–255。
- 條件:變暗隨 λ 是凸的(例如 λ²),而且 gate 配對到 λ* < .25。無雜訊、真值 σ = 1 時:λ = .10 / .15 / .20 得到 σ = .40 / .60 / .80;M3 同時是凹的(先拿到 reward、後變暗)則是 .37 / .57 / .78。0.86–1.05 只在作者與 R4 試過的落點成立。
- 這不是邊角情況:規格自己預測 low06 的 ρ_M3 是 .27(NFT)/ .45(tilt)(§2.5 的表,s² = 1)。M3 凹、變暗凸、ρ_M3 = .27 時 σ = .55(`node125.out`)。
- 模擬(真值 σ = 1、單一 checkpoint、每格 200 次,`sim_ext.out`),M3 凹 + 變暗凸:

| 真實 λ(ρ_M3) | idio .05:有選擇性 / E1 條件過 | idio .15 | idio .40 |
|---|---|---|---|
| .10(.19) | 65 % / 95 % | 12 % / 68 % | 3 % / 21 %(70 % 無法檢定) |
| .15(.28) | 40 % / 85 % | 10 % / 62 % | 1 % / 24 %(67 % 無法檢定) |
| .20(.36) | 5 % / 24 % | 2 % / 40 % | 3 % / 27 % |
| .30(.51) | 1 % / 1 % | 1 % / 20 % | 2 % / 28 % |

- 若三個 checkpoint 互相獨立,λ = .15 時 e1_go 誤為 true 的機率推算約 83 %(idio .05)/ 53 %(idio .15)。這是推算,沒有直接模擬三個 checkpoint。
- `sim_g2_rules.py` 看不到它:只有 λ = .30 / .45,也沒有「M3 凹 + 變暗凸」這個組合。所以「偽陽性 ≤ 3 %」不能外推。
- 限制:變暗是不是凸的,目前沒有實測;若是線性,偏差不存在(λ .15 的 E1 誤過率 0–2 %,idio .4 時 20 %)。
- 修法(要在 G2 生成前決定,因為牽涉要生成哪些臂):多一個節點 `scale0125`,λ = .15 時偏差從 .57 變 .88,λ = .10 從 .37 變 .79(λ ≤ .05 仍有偏差)。同時加一條:λ* 小於最小的內部節點時 σ 記「無法檢定」。只加後者、不加節點也擋得住,但理論預測的落點就會多半無法檢定。

## Major

**F2. checkpoint 或條件接錯資料夾時不會被發現,e1_go 可以誤為 true。**
- 位置:g2_analyze.py:337–382(只比對同一個 checkpoint 內的音檔;`model` 標籤讀進來但不核對)。
- 重現(`fuzz.out`;正確對照表的答案是 false,因為只有 ctl 有選擇性):weak_s43 指到 CTL 的資料夾 → `OK, e1_go true`;只有 weak_s43 的 low06 取自 CTL → 也是 true。
- 部署端 `run_e1_gate` 只看各 item 是否 PASS,item 填重複不會擋。同一 checkpoint 內 low06/low04、full/scale050、scale025/scale050 對調也都是 status OK(這次的例子 e1_go 仍是 false)。
- 修法:`model` 標籤要以 `@<條件>` 結尾;同一 checkpoint 各臂的 `@` 前綴要相同;不同 checkpoint 的前綴要不同;不同 checkpoint 的非 Base 音檔 sha256 不得相同。

**F3. USEFUL(b) 沒有容差,內插偏差就足以讓單純縮小的 gate 變成 USEFUL。**
- 位置:GPU_SPEC.md:178–186;g2_analyze.py:212–214。FAD 隨 λ 是凸的(平均位移的平方),弦在曲線上方,D_FAD 系統性為負。
- 模擬(low08 就是單純縮小,每格 60 次,`sim_useful.out`):λ = .65 時單一 checkpoint 的 USEFUL 率,idio .05 是 40–100 %,idio .15 是 10–55 %,idio .40 是 3–7 %。
- 規格完全沒有 USEFUL 的操作特性。修法:要求 D_FAD 的 CI 上界 < −(某個比例 × ΔFAD_dose),比例由合成資料定,並把偽陽性率寫進規格。

**F4. 測試沒有守住會決定 e1_go 與 USEFUL 的幾行。**
- 58 個變異殺掉 23 個、存活 35 個(`mutate.out`)。完整清單在下面。
- 最要緊的:拿掉 e1 條件裡的「可檢定」、E1 線 .7→.8、拿掉 gate ΔM3 的條件、拿掉 5 % 未定義上限、Base 不跟著重抽、CI 改 90 % 或 99 %;USEFUL 的 7 個變異(含「永遠 false」)全部存活。
- 現在的程式這幾行是對的(讀過);風險在 F1–F3 改版時改壞而測試照樣 PASS。

## Minor

- **F5. 分支 2「對 gate 是保守的」不成立**(GPU_SPEC.md:127)。真正的峰在節點之間時不保守:峰在 λ = .9、變暗 λ²、gate = 單純縮小 .85 → 對手是 full,σ = .72,D_FAD 約 −1.2,USEFUL 率 48 %(idio .05)、5 %(idio .15)。R4-4 只修好一部分。low08 才會碰到,不影響 e1_go。
- **F6. 音檔檢查會無聲失效**(g2_analyze.py:371–382)。一個臂只要有一個空白 sha256,或整欄不存在,該臂就跳過;`scale050` 與 `full` 完全相同仍是 status OK(三種情況都重現)。另外 E1 決策走的 `evd_map.json` 沒有 sha256,所以檔案雜湊檢查在真正的決策路徑上不會執行,輸出也沒說。修法:缺 sha256 就 ERROR。
- **F7. 選項不檢查**。`--boot 1`、`--boot 2` → OK 且 e1_go true(CI 退化);拼錯的 `--bot 5` 被忽略。修法:B < 1000 或未知選項 → ERROR。
- **F8. 「任何情況都有 JSON、exit 0」有例外**(g2_analyze.py main)。輸出寫不進去:沒有 JSON(exit 0);參數太少:exit 2、沒有 JSON;checkpoint 名或輸出路徑含非 ASCII 且 stdout 是 ASCII:最後的 print 丟 UnicodeEncodeError,exit 1。部署端遇到這些都判 false,所以方向安全。
- **F9. 只有兩個 checkpoint 的對照表也會 OK 且 e1_go true**。規格寫的是「加上另外兩個中至少一個」。修法:要求剛好 3 個,或在 reason 寫明缺哪個。
- **F10. 分母的符號只查 CI、不查點估計**(g2_analyze.py:200,`dose_c_pt != 0`)。點估計為正而 bootstrap CI 全負時 σ 是負的、E1 條件會過(人為構造得到 σ = −32、met = true)。真實資料幾乎不會發生。改成 `dose_c_pt < 0`。
- **F11. §4 的合成規則沒定義完**(GPU_SPEC.md:239–245)。R' 的分母 Δc(CTL_{r*}) 沒有可檢定條件;「取較弱的」在「成立」對「否證」、或 R' 無法檢定時沒有答案。
- **F12. USEFUL 沒有「無法檢定」**(GPU_SPEC.md:60 對 g2_analyze.py:212–214、282–284)。full 的 ΔM3 不可檢定時程式輸出 false,與「真的沒用」分不開,違反 §1 的計數規則。
- **F13. 執行時間餘裕不大**。實際大小(27 臂 × 100 × 10 × 128、2000 次)在本機有其他工作時 373 秒;只算 FAD 的推估:單執行緒 121 秒、4 執行緒 289 秒、預設執行緒 481 秒。部署端預設逾時 900 秒(逾時判 false)。建議設 `OPENBLAS_NUM_THREADS=1` 並把 `timeout_s` 調大。
- **F14. `_features.npz` 有重複鍵時取最後一筆**(load_arm)。同一 prompt 有兩個 cfg 時無聲用後者(重現:後者是垃圾值仍 OK)。只影響 FAD。改成重複就 ERROR。

## 風格(說不出會壞在哪)
- `overall` 的 `reason` 沒有列出各 checkpoint 的 σ 與 CI;看 gate 記錄時得再開 JSON。
- E1 用點估計、H4 用 CI,可能出現 e1_go true 但 H4「不確定」。這是規格明寫的選擇,不是錯。

## 存活的變異(35)
SEL .8→.75;E1 .7→.8;UNDEF .05→1;e1 `<=`→`<`;e1 不看可檢定;e1 改用 CI 上界;分支 2 並列取最後一個;拿掉 gate ΔM3 條件;拿掉 5 % 上限;full_m3_ok 恆真;Base 不重抽;CI 90 %;CI 99 %;USEFUL ρ .5→.8;USEFUL ρ .5→0;USEFUL b 恆真;USEFUL b 用點估計;USEFUL 且→或;USEFUL 恆 false;USEFUL 計數 1;H1 線;H1 不看 high06;H1 全部→任一;H1 相反計數 1;H2 用 CI 下界;H2 合成計數 1;H3 改成相交;H4b 線 1→0;H4b 相反線 1→9;same_audio .1→.5;不查重複 prompt;不查參考 prompt;不查各臂 prompt;boot 預設 200;忽略 seed。
任務點名的五種:0.8→1.0 被殺、分支 2 改回 full 被殺、關掉 same_audio 被殺;`<=`→`<` 存活(只在剛好等於 .7 時有差);可檢定條件中「劑量點變暗」被殺、其餘存活。

## 驗過且通過
- 原測試 PASS;未變異的副本也 PASS。
- H1–H4、H4b、USEFUL、計數規則、e1_go 的程式與規格文字一致(逐行讀;例外是 F12)。
- H4 四類互斥且窮盡(讀);e1_go 為 true 時 H4 不會是「否證」(三個 checkpoint,推理)。
- bootstrap 所有臂共用同一組重抽,Base 也重算(讀);FAD 的加權和與「攤平重抽 frame、ddof = 1」在 128 維下一致(點估計與 3 次重抽,差約 1e-9)。
- comparator:剛好落在節點、等於最大值、非單調、全負、並列(讀 + 變異測試)。
- 14 種壞輸入或壞選項都寫出 ERROR JSON、e1_go false、exit 0(`fuzz.out`;例外見 F6–F9、F14)。
- 用部署端真正的 `run_map`、`run_e1_gate` 接真腳本跑通;兩種對照表得到相同標籤;控制組名稱 `ctl_s42` 與部署端 YAML 一致。
- §2.5 表格與 §4 的滿足率都能從 `sim_g2_rules.out` 讀出,數字相符。§4 沒寫真值 .9 / .7 的滿足率。
- R4 的修正大致到位;R4-4 只修好一部分(F5),R4-8 的偏差範圍只在試過的落點成立(F1)。

## 未驗證
- 真實的 M3、centroid、FAD 隨 λ 的形狀(F1、F3 的嚴重程度取決於它);真實雜訊水準。
- 叢集上的執行時間、BLAS 與 stdout 編碼。
- E1 gate 的正式 YAML(還不存在),所以實際的 `args`、`timeout_s` 沒看到。
- 沒有重跑 `sim_g2_rules.py`,只核對既有輸出;三個 checkpoint 的 e1_go 誤判率是獨立假設下的推算。
- F1、F3 的修法只做了無雜訊計算(F1)或沒有測(F3)。
