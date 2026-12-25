FAIL  BLOCKER 0 / MAJOR 5 / MINOR 18

獨立驗收 G1b 結果。標籤與主要數字全部正確;未過的原因是解讀過強、一個末位錯誤、一個未揭露的統計量。
檢查的版本:RESULTS_G1B.md sha256 279f5b27…2982;theory.tex sha256 511fb5e8…23fb。

## 發現(原文 → 替換)

1. **MAJOR** RESULTS_G1B.md:66 原文「因此,在 A1 與這三種候選權重的前提下,G2 的「96 % 來自 t > 0.6」有一大部分是「依 reward 選擇」本來就會出現的,不能單獨當成「訓練方法在高噪音段下手」的證據(這一句是事後的描述,不是登記的判讀)。」→ 改為「因此,在 A1 與這三種候選權重的前提下,即使換成去噪一致的「依 reward 重新加權」,大部分增益也會落在 t > 0.6;所以「增益集中在高噪音段」本身分不出兩種讀法,這也不表示 adapter 的集中就是由選擇造成的(這一句是事後的描述,不是登記的判讀)。」。理由:把 adapter 的 96 % 中的一大部分歸因給「選擇」,等於 BASE 讀法;第 7 節只在 SELECTION_CONSISTENT 下允許類似說法,WEIGHT_DEPENDENT 禁止方向性判讀。數字只支持反事實敘述。
2. **MAJOR** RESULTS_G1B.md:66 原文「**「依 reward 選擇」本身就會把大部分增益放在高噪音段。**」→ 改為「**若 A1 成立,去噪一致的「依 reward 重新加權」(三種候選權重)會把大部分增益放在 t > 0.6。**」。理由:粗體標題沒有 A1 與權重的條件,最容易被單獨引用。
3. **MAJOR** RESULTS_G1B.md:127 原文「所以「reward 增益集中在高噪音段」這個現象,不能單獨拿來區分訓練方法。」→ 改為「事後描述(不是登記的判讀;登記檔只在 SELECTION_CONSISTENT 下規定引用 L_min 那句):在這些條件下,「reward 增益集中在高噪音段」這個現象本身分不出 BASE 與 METHOD,也不支持其中任何一個。」。理由:放在「能說(量測)」之下,卻沒有標事後;第 66 行與 theory.tex 1146 行都有標。
4. **MAJOR** RESULTS_G1B.md:105 原文「只差 0.0136(小於 0.02)」→ 改為「只差 0.0137(小於 0.02)」。理由:0.8203376945 - 0.8066806 = 0.0136571;原值是用已四捨五入的數相減。幅度極小,不影響結論。
5. **MAJOR** RESULTS_G1B.md:59 原文「| R2_br | 0.9128 | [0.8814, 0.9387] | 0.9114 | [0.8846, 0.9357] |」→ 改為「(保留此列,其下加一列)| R2_cov | 1.1326 | [0.8104, 1.5069] | 1.0731 | [0.8801, 1.2772] |  並加一句:R2_cov 的點估計大於 1(R² 不可能大於 1),區間很寬,只說明它在這個樣本數下不精確。」。理由:第 4 節把 R2_cov 定義為 t = 0.6 的 R2 統計量,第 7 節要求「the R2 statistics at t = 0.6」一律報告;全文沒提這個不好看的值。(第 6 節 P2 只列三種,登記檔本身有歧義;至少要揭露。)
6. **MINOR** RESULTS_G1B.md:66 原文「會把約八成四以上的 reward 增益放在 t > 0.6」→ 改為「會把大部分 reward 增益放在 t > 0.6(三個 95 % 區間下界中最小的是 0.8387)」。理由:0.8387 不到八成四;而且區間下界不能寫成確定事實。
7. **MINOR** RESULTS_G1B.md:66 原文「48 個 prompt 的百分位區間實際涵蓋率略低(約 92–94 %)」→ 改為「48 個 prompt 的百分位區間在高斯模擬中的涵蓋率略低(約 92–94 %)」。理由:登記檔的數字來自 Gaussian simulation,不是這批資料的實際涵蓋率。
8. **MINOR** RESULTS_G1B.md:67 原文「都會給出同樣的結果」→ 改為「都可能給出同樣的結果」。理由:註記二 P1 特地把 N4 的 has 改弱為 can have。
9. **MINOR** RESULTS_G1B.md:119 原文「TVR 與 D 的點估計都偏離 1,但區間沒有整個落在 [0.80, 1.25] 之外」→ 改為「TVR 與 D 的點估計都高於容許帶的上端 1.25,但區間沒有整個落在 [0.80, 1.25] 之外」。理由:1.2633 與 1.3688 都已在帶外;只說「偏離 1」說輕了。
10. **MINOR** RESULTS_G1B.md:153 原文「reward 有界是假設,不是這次能驗證的事」→ 改為「恆等式是在「E[|f(x₀′)| w(r(x₀))] 與 E|f| 有限」的假設下使用;手上片段的分數有界,不能證明母體的動差有限」。理由:註記二 P3 的假設是動差有限,不是 reward 有界。
11. **MINOR** RESULTS_G1B.md:141 原文「VR(0.6) 本身只準到約 ±0.08。」→ 改為「VR(0.6) 本身只準到約 ±0.08(登記檔的預估;實際區間是 [0.8915, 1.1350],約 ±0.12),所以這個大小的收縮或擴張不能排除。」。理由:漏了限制 3 的後半句,且實際精度比預估差。
12. **MINOR** RESULTS_G1B.md:150 原文「(校正變異數的規則 38 %)。」→ 改為「(校正變異數的規則 38 %);在很大範圍的真實值下,預期的標籤都是 SELECTION_CONSISTENT。」。理由:漏了限制 12 的後半句。
13. **MINOR** RESULTS_G1B.md:132 原文「那個標籤(SELECTION_CONSISTENT)沒有出現」→ 改為「主要判定沒有得到那個標籤(SELECTION_CONSISTENT;它只出現在 t = 0.6 與 0.4 的次要比較)」。理由:與第 76、77 行矛盾。
14. **MINOR** RESULTS_G1B.md:135 原文「次要比較與 P2 的比較沒有多重比較控制」→ 改為「P1n、次要比較與 P2 的比較沒有多重比較控制」。理由:第 6 節明列 P1n。
15. **MINOR** RESULTS_G1B.md:6 原文「(當時叢集上沒有任何 G1b 資料夾)」→ 改為「(當時叢集的 ext/ 下沒有名稱含 G1B 的資料夾)」。理由:蓋章檔只這樣寫;同一檔列出 code/g1b 與 out/g1b_dry,原句字面上不成立。
16. **MINOR** RESULTS_G1B.md:7 原文「例外只有 adapter 份額的區間(G2 的蓋章值)與上面的時間、雜湊值。」→ 改為「例外是 adapter 份額的區間(G2 的蓋章值)、上面的時間與雜湊值、引自登記檔的百分比與門檻,以及事後另算的差值與最壞情況 z。」。理由:例外清單不完整;0.0136 就不是結果檔裡的數字。
17. **MINOR** RESULTS_G1B.md:110 原文「沒有缺區間。」→ 改為「旗標所需的區間沒有缺(描述性的 K_lo(0.4) 是 UNSTABLE,沒有區間)。」。理由:JSON 的 K_lo|0.4 沒有區間。
18. **MINOR** RESULTS_G1B.md:126 原文「Base 模型在 t = 0.6 已經決定大部分的 M3 分數」→ 改為「Base 模型在 t = 0.6 已經決定大部分 prompt 內的 M3 變異」。理由:統計量都是 prompt 內的;第 3 行「reward 與原本的相關」同樣宜加「prompt 內」。
19. **MINOR** RESULTS_G1B.md:3 原文「(METHOD)。**」→ 改為「(METHOD);這兩種讀法並不互斥。**」。理由:第 1 節:Two readings, not exclusive。
20. **MINOR** RESULTS_G1B.md:157 原文「@@VERIFY@@」→ 改為「(填入驗收紀錄)」。理由:佔位字串未填。
21. **MINOR** math/theory.tex:1130 原文「weights do not reject in the same direction, and」→ 改為「weights do not agree (only $\omega_4$ rejects under the primary rule), and」。理由:原句像是有方向相反的拒絕;P1 只有一個權重越過門檻。
22. **MINOR** math/theory.tex:1140 原文「and the pooled estimate is $0.8967$ $[0.8676,0.9211]$.」→ 改為「and the pooled estimate, which needs a calibrated branch sampler, is $0.8967$ $[0.8676,0.9211]$ (the diagnostics of the sampler, $D=1.3688$ $[0.8990,2.1288]$ and total variance ratio $1.2633$ $[0.9058,1.6829]$, are not precise enough to confirm this).」。理由:note 有這個但書,theory.tex 沒有;兩者強度不一致。
23. **MINOR** math/theory.tex:1156 原文「low gates carry the labels」→ 改為「low gates, which assume first-order additivity, carry the labels」。理由:漏了條件(限制 6)。

## 檢查了什麼

| 項目 | 數量 | 結果 |
|---|---|---|
| 表格數字(note 217、theory.tex 32),逐格對 JSON 的對應欄位 | 249 | 0 不符 |
| 內文小數(按名稱逐一對應,含門檻與層級) | 188 | 1 不符(第 4 項) |
| P1、P1n、R3_CHECK(z、zn 重算;VR 區間含 1,無後綴) | 3 | 全部相符 |
| 次要標籤 | 6 | 全部相符,無後綴 |
| P2 標籤(12 上界、4 + 2 下界、T4) | 19 | 全部相符 |
| 旗標(A1_ODE ×3、A1_SDE、T3_VIOLATED、Q_NOT_MONOTONE ×3) | 8 | 都不舉,相符 |
| C1、C2 | 2 | 通過,相符 |
| 事後最壞情況 z | 6 | -1.42、0.44、-1.71;-3.07、0.43、-3.18,相符;有標事後,且說明不改登記標籤 |
| 第 5 節的 M3 閘門常數對 g2_result.json | 12 | 相符 |
| 雜湊(note 引用 5 個;另核對登記檔、兩份註記、測試、欄位對照、g2_result) | 11 | 相符;pool 檔只對到蓋章檔與 JSON 的值 |

- 引自登記檔的百分比(9–23 %、92–94 %、15 %/38 %、15 % 偏小、92.5 %)都找得到出處;92–94 % 見上。
- 時間:蓋章 16:55:29、17:49:05(生成 RUNNING、per-clip 檔不存在)、17:56:07(生成 PASS、無分析輸出)、分析 17:57:51、結果 18:00:30,與蓋章檔、JSON、log 相符,順序正確。
- 去識別:note 沒有帳號、主機名、絕對路徑或人名。
- 可接受的解讀:第 3 行的 L_min(第 6 節規定隨標籤報告);theory.tex 1144–1148 行「not by itself evidence」(有 A1、權重條件並標事後);A1 在 t = 0.8 的敘述;R3「不是支持」;限制 14 的但書。
- 限制 1–14 與兩份註記都有重述;不完整或誤述的是限制 3、12 與註記二 P3(見上)。限制 2 的最壞情況寫在第 26 行。

## Not verified(未驗證)

- 生成的起訖時間 17:27:22–17:52:20 與生成端回報的雜湊、「0 首失敗」:只有對方回報;本機紀錄只佐證 17:49 仍在跑、17:56 已 PASS、960 首都有分數。
- 蓋章檔的時間是檔案自述,沒有外部時間戳;「沒有讀過任何分數」「只跑一次」只有自述與單一 log。
- 從 per-clip 資料重算估計值與 bootstrap:未做(以 JSON 為準)。「沒有手抄」:未驗證(產生程式依規定不看)。
- theory.tex 其他段落、U/L 界本身的推導:不在範圍。

## Follow-up

RESOLVED  未解決 BLOCKER 0 / MAJOR 0 / MINOR 7

版本:RESULTS_G1B.md 9ca4fb7e…b86f(162 行)、theory.tex cae34be5…8fab。原 23 項全部已處理;五項已知偏離都可接受。剩下的都是新文字的措辭:
1. **MINOR** RESULTS_G1B.md:160 「主要問題是三句判讀過強(把 adapter 的集中歸因給「選擇」)、一個末位數、R2_cov 沒有揭露」→「主要問題是三處判讀(一句把 adapter 的集中歸因給「選擇」、一個標題沒寫 A1 與權重的條件、一句沒標事後)、一個末位數、R2_cov 沒有揭露」。三處的問題不同,只有一句是歸因。
2. **MINOR** RESULTS_G1B.md:160 「(全新審查者;只看結果檔、登記檔、兩份註記與本檔,不看產生本檔的程式)」→「(全新審查者;看了結果檔、登記檔、兩份註記、蓋章檔與 log、G2 結果檔、數學稿的結果段落與本檔,不看產生本檔的程式)」。實際看的檔案比列出的多。
3. **MINOR** RESULTS_G1B.md:160 「249 個表格數字 0 個不符;188 個內文小數 1 個末位不符」→「本檔與數學稿結果段落合計,249 個表格數字 0 個不符;188 個內文小數 1 個末位不符」。兩個數目都含 theory.tex,不是只有本檔。
4. **MINOR** RESULTS_G1B.md:162 「G2 的常數沒有重驗」→「G2 的常數只核對了與 G2 結果檔相符,沒有從原始資料重算」。本審查核對過 12 個閘門常數。
5. **MINOR** RESULTS_G1B.md:68 「R² 三種估計在 0.8645–0.9128 之間」→「R² 的前三種估計在 0.8645–0.9128 之間(R2_cov 不精確,見上表)」。表中現在有四種,第四種在範圍外。第 53 行的「三種估計」同理改為「估計(前三種用於 P2 規則)」。
6. **MINOR** math/theory.tex:1239 「and three sentences of the note that attributed the adapter's concentration to selection were weakened.」→「one statistic of the pre-registration ($R^2_{\rm cov}$, point estimate above 1) had not been reported and was added, and three statements of the note were weakened (one attributed the adapter's concentration to selection, one lacked its conditions, one was not marked as post hoc).」。同第 1 項;另外漏了 R2_cov。
7. **MINOR** math/theory.tex:1235 「An independent implementation reproduced every number and label of the output on the audit data」→「An independent implementation, which took only the line that draws the bootstrap samples from the script, reproduced every number and label of the output on the audit data」。重算報告寫明這一行取自腳本;note 有揭露,theory.tex 沒有。

本次核對:表格數字 255(note 223、theory.tex 32)0 不符;內文小數 211 0 不符(其中 4 個 40-seed 端點對的是重算報告的文字);標籤與旗標重算全部相符;去識別無發現。
未驗證:重算報告的 40 個 seed 結果與第 161 行的數字只核對了與該報告的文字相符,沒有重跑;「第六輪的審查者」這個稱呼沒有查證。
