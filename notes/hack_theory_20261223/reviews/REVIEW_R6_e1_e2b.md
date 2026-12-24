# 審查 R6:e1_analyze.py 與 e2b_analyze.py

結果:**14 個發現(1 blocker / 8 major / 5 minor)**。E1 在「沒有選擇性、變暗對 ΔM3 是凸的」時會給假 SUPPORTED;E2b 的程式忠實於凍結規則,但跨 head 規則會把「增益不同」讀成「head 不同」。

審查對象(sha256 前 8 碼):e1_analyze f6840b4a、test_e1 d41efdb8、e2b_analyze b3836085、test_e2b a8e2371f、g2_analyze e8b1b2c6、GPU_SPEC 1365a67f、E2B_PREDICTIONS 5d2dfc89。審查期間 GPU_SPEC.md 被改了 4 行(第 102、280、293、312 行,都是 G2 的文字),§3.3 與 §4 沒變;其餘檔案未變。
材料都在 `reviews/r6_tests/`。模擬每格 60–300 次、B = 400(正式是 2000),發生率的蒙地卡羅誤差約 ±5 個百分點。

## 模擬設定(E1)
對照沿訓練軌跡 ΔM3 = .6g、Δc = −470·g^p(p = 1 正比,p > 1 凸)。gated 臂的增益是 g,真正的「同增益變暗比」是 s(s = 1 = 沒有選擇性)。lin 節點 g = .25/.5/.75/1;conc(先快後慢)= .45/.7/.88/1。idio = 臂各自的逐 prompt 雜訊(相對對照 r200 的平均變化)。**真實的 p 與 idio 未知**:本機沒有對照 r050–r150 的數值。

## Blocker

**F1. E1:沒有選擇性時 LOW 會假 SUPPORTED。** `e1_analyze.py` R′ 的 comparator 與合成(`agree = l2 in (l1, "UNTESTABLE")`);GPU_SPEC §4「R′ 無法檢定 → 用 R 的標籤」。
真比值 = 1 時 LOW 的 SUPPORTED 率:

| 節點 | p | g | idio | 現行 | 其中 R′ 無法檢定 | 修法後 |
|---|---|---|---|---|---|---|
| conc | 2 | .25 | .05 | **84 %** | 0 | 0 |
| lin | 2 | .10 | .05 | 33 % | 0 | 0 |
| lin | 2 | .20 | .40 | 31 % | 31 | 0 |
| lin | 2 | .30 | .40 | 27 % | 26 | 0 |
| lin | 2 | .15 | .05 | 16 % | 0 | 0 |
| 任一 | 1.5 | .1–.35 | 全部 | 0–9 % | 0–3 | 0–1 |
| lin | 1 或 .7 | 全部 | 全部 | 0 % | 0 | 0 |

兩條路徑:(a) 增益低於 r050 節點時,R′ 用 Base 到 r050 的弦,凸曲線的弦高估對照變暗,R 與 R′ 一起偏低;(b) 對照在該增益的變暗太小,CI 含 0,R′ 無法檢定,規則直接採用有偏的 R。理論預測 LOW 的 ρ_M3 約 .27–.45,正好落在這個區域。HIGH 的鏡像錯誤(真比值 1 卻 FALSIFIED)最高 17 %(lin、p = 2、g = .20–.25、idio .4)。
修法(要在任何 E1 評估之前改規則並重新蓋時間戳):
1. R′ 改用 `G.sigma_rows` 的包絡:「小」的主張(LOW 成立、HIGH 否證)看 up 的 CI 上界,「大」的主張(LOW 否證、HIGH 成立)看 lo 的 CI 下界。
2. 增益低於 r050 或高於對照最大值 → R′ 無法檢定;未定義重抽 > 5 % 也是。
3. R′ 無法檢定 → 結論 UNCERTAIN,另記「只有斜率比」,不採 R 的標籤。R 與 R′ 同標籤才下結論。
修後:真比值 1 時 LOW 假 SUPPORTED ≤ 1 %、HIGH 假 FALSIFIED ≤ 1 %。
代價(真比值 LOW .37):g = .30、idio .15、p = 1 檢定力 99 → 77 %;g = .45 時 100 → 100 %;g 低於 r050 時一律沒有結論(原本 p = 1、g = .15、idio .15 是 73 %)。

## Major

**F2. E1:增益超過對照最大值時 HIGH 假 SUPPORTED。** comparator 分支 2 取對照最大節點,凸曲線下 R、R′ 同時被抬高。真比值 .4(應為否證):p = 1.5、g = 1.7 → 7–100 %;p = 2、g = 1.4 → 33–100 %;p = 2、g = 1.7 → 100 %。LOW 真比值 .4 在 p = 3 時假 FALSIFIED 40–100 %(p ≤ 2 時 ≤ 2 %)。修法:同 F1 第 2、3 點;修後兩者都是 0 %。

**F3. E2b 跨 head:比的是變暗總量,增益不同就會給錯標籤。** `e2b_analyze.py:215–223`,E2B_PREDICTIONS §3。
- M0 與 M3 每單位增益的行為完全相同、只有增益比不同:增益比 .6、p = 2 → DARKENS_LESS_THAN_M3 84–100 %;增益比 .6、p = 1.5 → 22–38 %;增益比 .45、p = 1 → 46 %。
- 反向:M0 每單位增益只有一半的變暗、增益比 1.4(總量比 .7)→ DARKENS_LIKE_M3 80–100 %。
- **凍結文字自相矛盾**:§3 的預測值是「.96 × 增益比」,增益比 < .52 時預測本身就低於 .5;§4 卻把 LESS_THAN_M3 讀成「否證上面的預測」。
- 訓練隨機性(每個 run 的 log-sd .28)不在 CI 內:真總量比 .5 時 LIKE 21 % / LESS 24 %(沒有隨機性時都是 0)。
修法(不動門檻與標籤):`hz_per_own_sd`(227–229 行)加 prompt bootstrap CI 與兩臂增益比;增益比的點估計不在 [.8, 1.25] 時輸出 `gain_confounded: true`;在讀任何 E2b 評估前補一份加時間戳的讀法,寫明有旗標時不得把 LESS_THAN_M3 寫成否證、也不得把 LIKE_M3 寫成「每單位增益相同」。[.8, 1.25] 是我建議的值。

**F4. E2b P7(ii):檢定力不足會變成「否證」。** 規則把「沒有顯著」記為 NOT_PASS,≥ 2 個就 FALSIFIED(`:192`、`:252`)。位移真的沿 ĝ 方向、但 run 自己的雜訊長度是訊號的 2 倍時,P7 FALSIFIED 43 / 68 / 83 %(embedding 特徵值衰減 i^−1 / −1.5 / −2);雜訊等長時 0 / 27 / 57 %。對照:C5 裡真 reward 的崩壞臂 s42 cos .24 也沒過。規則已凍結,只能限制讀法:加報 cos 的 prompt CI 與 null q975 的關係、分開輸出 P7(i) 與 P7(ii) 的合成,並註明「由 (ii) 造成的 FALSIFIED = 沒測到方向,不是方向相反」。

**F5. E2b P7(i):一致只看點估計的符號。** `:202–203`(忠實於規則)。真 Δcentroid = 0 時 ≥ 2 個 seed「一致」的機率 51 %,真 q = .1 時 84 %。§4 的讀法直接引用「P7(i) 一致」。修法:不改標籤,加報「Δcentroid 的 CI 上界 < 0」的 seed 數;少於 2 個時不得寫「變暗」。

**F6. E2b:接錯資料會得到完整的結論。** `run`/`seed_stats` 沒有任何身分檢查。實測(fuzz.out):
- 同一個 run 填三次 → 3 個可檢定 seed、三項全 SUPPORTED;arm 指到 M3 對照臂自己 → DARKENS_LIKE_M3;
- 沒學到東西的臂配上別的 run 的 head_scores → 應為 UNTESTABLE,實際 P7、P8 FALSIFIED、DARKENS_LESS_THAN_M3;
- 每個 seed 4 個 prompt → 三項全 SUPPORTED;seed 名是 1、2 也接受;head = "m3" 也接受。
修法:seeds 必須恰為 42/43/44;head 必須是 m0;prompt 必須恰為 D100(同 e1 讀 refs/test.csv);sha256 不可空白;臂、Base、對照臂之間與 seed 之間用 `G.same_fraction` 擋重複(Base 可以共用);head_scores 的 `m3` 欄與 per_clip 的 m3 逐首差 > .05 就報錯(C4 的最大差是 .007);重算的 b 與凍結的 −541 差 > 1 就報錯。

**F7. E1:接錯資料會得到錯標籤。** `run` 只比對臂與自己的 Base。實測:LOW 指到對照 r200 → FALSIFIED;LOW/HIGH 對調 → 兩個都 FALSIFIED;LOW 與 HIGH 指同一資料夾 → SUPPORTED + FALSIFIED;對照 r050/r200 對調、LOW r200 指到 r100、空白 sha256 都照常出結論;組名打成 "High" 會默默少一組。修法:所有非 Base 臂兩兩用 `G.same_fraction` 檢查;空白 sha256 報錯;model 標籤必須以 `:r050`…`:r200` 結尾且與節點相同,LOW/HIGH 標籤要含事先登記的 run 名;未知的 key 報錯。

**F8. 兩支都會接受無效的參數,E2b 的凍結門檻還能被對照表覆寫。** `--boot 1` 時 E1、E2b 仍給 SUPPORTED(CI 退化成一點);E2b `--perm 1` 亦然;`--bot 500`、`--prem 5` 被忽略。`e2b_analyze.py:267` 讀 `cross_head_line`,對照表寫 .05 就用 .05,而 meta.lines 仍寫 .5。修法:改用 g2 的嚴格 `options()` 做法(各自的選項表)、`BOOT_MIN = 1000`、perm ≥ 1000;刪掉對照表的 `cross_head_line`,值不是 .5 就報錯(測試 e2 一併改)。

**F9. 測試擋不住決定性的行。** 單行變異存活 E1 15/20、E2b 15/19(清單在最後)。包括:HIGH 的兩個判定改用錯的 CI 端、「R′ 無法檢定」的分支、結論改用 R′ 的標籤、各臂分開重抽、q 的上下限、null 97.5 改成 50、P7 完全不看 (ii)。修法:對 `label`、`seed_stats` 的標籤、`count`、`overall` 加直接餵 CI/標籤的單元測試,每條規則一個剛好在門檻兩側的例子,再加 F1、F2 的凸曲線案例。

## Minor

**F10. GPU_SPEC §4 有未完成與過時的文字。** 第 257 行 `@@SIM_E1@@` 未填(192 行也有一個,屬 §2)。第 260 行寫 R′ 的三個分支「與 §2.4 相同」,但 §2.4 的 v2.3 已改成低於最小節點、超過最大值都無法檢定。程式的「未定義重抽 ≤ 5 %」在 §4 與 E2B_PREDICTIONS §3 都沒寫。修法:補文字。

**F11. 補 s43/s44 的條件會被凸性誤觸發。** `e1_analyze.py:127` 只看 R 的點估計 ≤ .7。真比值 1:p = 2、g = .15–.45 時 96–100 %(idio ≤ .4);p = 1、g = .15、idio .4 時 19 %。只影響 GPU 花費,而且要使用者另外同意。修法:加上「R′ 可檢定且點估計 ≤ .7」。

**F12. P8 用點估計判「在範圍內」、用 CI 判「在範圍外」。** 忠實於凍結規則。真 q = .4 → SUPPORTED 25 %;真 q = 3.5 → 26 %;真 q = 0 → FALSIFIED 72 %、其餘不確定。修法:加報 CI 完全落在 [.5, 3] 內的 seed 數。

**F13. R′ 的點估計條件與負值。** `m_pt != 0` 應為 `m_pt < 0`(對照在該處變亮時也算可檢定);gated 臂變亮時 R < 0,會標成「<0.2 stronger than predicted」。修法:改條件;R < 0 另給一個 band。

**F14. 錯誤路徑。** E2b 寫檔不在 try 內:輸出路徑寫不進去時丟 PermissionError、rc = 1、沒有 JSON,也不是原子寫入。E1 同情況只印一行、rc = 0、沒有 JSON,呼叫端看不出失敗。修法:E2b 用 tmp + replace 並包 try;兩支寫檔失敗都回非零。

## 風格(不計入發現)
- DARKENS_LIKE_M3 的線是 .5,總量比 .6 也有 57–62 % 會中;文中應寫「至少一半」,不要寫「相當」。
- `duplicate_features` 有回傳,但兩支都沒有輸出或檢查。

## 已驗證且通過
- 三支原測試都 PASS(rc 0;12、24、10 秒)。
- E1:門檻 .7/.5、CI 方向、R 的三個可檢定條件、R 無法檢定 → UNTESTABLE、標籤不同 → UNCERTAIN,與 §4 一致。
- E1:正比(p = 1)且真比值 .37 時 LOW 的假 FALSIFIED 0 %;p ≤ 1 時假 SUPPORTED 0 %。
- E2b:P7、P8、跨 head、2/3 計數、不可檢定的 seed 不計、NO_PREDICTION,與 §3.3、E2B_PREDICTIONS §3 一致;真 q = 1 時 P8 SUPPORTED 98 %。
- P7(ii) 對與 reward 無關的位移:≥ 2 個 seed 過的機率 0–8 %(60 次,含 seed 之間共同漂移)。
- 會正確輸出 ERROR JSON:NaN、缺檔、`--boot` 沒給值、`--perm 0`、缺欄位、缺節點;`--boot 0` → UNTESTABLE。
- `c4_multihead.py` 的欄位與 key 和 `e2b_analyze.py` 的讀法相容(讀程式);`e2b_sources.py`、`e2b_score_run.sh` 沒發現問題(讀程式 + 原測試)。

## 未驗證
- 對照 `W29_CTL_s42` r050–r150 的真實軌跡(是否凸、r050 的增益)。它決定 F1、F2 實際多嚴重;在叢集上,建議先看(對照資料已存在,看它不會洩漏 E1 的結果)。
- 真實的逐 prompt 雜訊相關(idio)與 embedding 的有效維度;F4 的數字只表示量級。
- 建議修法只在模擬裡實作(`sim_e1.py` 的 fix 欄),沒有改成正式程式;F3、F6–F8 的修法沒有實作。
- 真實資料、叢集路徑、`e2b_score_run.sh` 的實際執行。
- G2 的判定規則(不在範圍內)。

## 存活變異
E1(15/20):R 的增益條件改看點估計;拿掉對照 ΔM3 條件;拿掉對照 Δc 條件;未定義上限 5 → 100 %;HIGH 線 .5 → .7;HIGH SUPPORTED 看上界;HIGH FALSIFIED 看下界;拿掉 R′ 的對照變暗條件;R′ 無法檢定 → UNCERTAIN;結論 = R′ 的標籤;more_seeds 不看可檢定;m3 與 centroid 分開重抽;忽略各組自己的 Base;拿掉 Base 的 prompt 檢查;分支 0 算有定義。
E2b(15/19):null 97.5 → 50;CONTRARY 不看 CI;Q_LO .5 → .9;Q_HI 3 → 1.5;OUT 看點估計;q 的 CI 不含池;b 的 CI 規則關閉;對照 Δc 條件關閉;LIKE 看上界;LESS 看下界;P7 否證不看 (ii);P7 成立不看 (ii);2/3 → 3/3;對照臂分開重抽;池重複鍵不擋。

## 檔案
`sim_e1.py`(null、alt)、`sim_e1_low.py`、`sim_e1_over.py`、`sim_e2b.py`(第一段被時限截斷,輸出 `sim_e2b_A.out`)、`sim_e2b_A2/B/C.py`、`fuzz.py`、`mutate.py`,各有同名 `.out`(sim_e1 的是 `sim_e1_null.out`、`sim_e1_alt.out`)。
