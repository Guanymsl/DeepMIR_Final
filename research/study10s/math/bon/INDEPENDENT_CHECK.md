# INDEPENDENT_CHECK

**Reviewer identity:** independent Claude agent, two separate runs. Each was a fresh general-purpose subagent with no access to the author's derivations or conversation, instructed to be strictly read-only (no files written, no remote hosts). The report of each run is reproduced verbatim below. The reports were written in Traditional Chinese.

| run | scope | files as reviewed | verdict |
|---|---|---|---|
| 1 | Re-derive the 3 core formulas from statements only (F1 nested estimator + Hoeffding variance + e_N; F2 proxy transfer + winner's curse + monotone-m condition; F3 heavy-tailed overoptimisation); spot-check the MC code | `bon_theory.py` (mtime 18:31), `test_bon_theory.py` (18:39), `code/bon10.py` | **PASS: 0 bugs**, 3 style |
| 2 | `real_bon_analysis.py` correctness; independent recomputation of key numbers; trace every number in REAL_DATA_BON.md and BON_PREDICTIONS_PREREG.md (≈430 numbers) to the JSON outputs | `real_bon_analysis.py`, `real_bon_results.json` (18:58), `bon_predictions.json` (18:45), the two .md drafts | **0 bugs**, 2 transcription errors, 4 overreaches, 7 style; code PASS |

Run 2 happened **before** the prereg was frozen, so all its findings were fixed in the frozen file. THEORY_BON.md as a document was read by neither run. Run 1 re-derived its three core results independently; run 2 excluded it.

---

## Run 1: verbatim report

> PASS:0 個 bug。三個公式都對(F1 CORRECT;F2、F3 CORRECT-WITH-CAVEAT,各有前提要寫明),作者 23 個測試全部通過,另外列 3 個 style。
>
> ## F1 有限池 nested estimator:CORRECT
> - 權重:在大小為 N 的子集裡,s 最高者就是 rank 最小者。rank r 會勝出的子集數 = 從 rank r+1..M−1 中選 N−1 個 = C(M−1−r, N−1),所以 w_r = C(M−1−r,N−1)/C(M,N) 等於「子集平均」。我獨立做了窮舉:M=9、200 個池、N=1..9、V≠S,最大誤差 8.9e-16;作者的 `expected_bon` 對窮舉(M=8、30 個池),最大誤差 2.7e-15。
> - 不偏:h(S) 對 N 個 (s,v) 是對稱函數,所以 U_N 是階數 N 的 U-statistic,E[U_N] = E[h] = θ_N(前提:同一 prompt 內的候選 iid)。
> - 變異數:就是標準的 Hoeffding(1948)公式。兩個 N-子集重疊 c 個的組數比例 = C(N,c)C(M−N,N−c)/C(M,N);c=0 時兩子集獨立,ζ_0=0。
> - N=M:只剩 c=M 一項,得 Var(U_M) = ζ_M = Var(h)。正確。
> - e_N(我自己用 quad 積分):e_2=0.564190(=1/√π)、e_4=1.029375、e_8=1.423600、e_16=1.765991。四位小數全部吻合。
> - 小註(不算錯):s 有 tie 時,`argsort(kind="stable")` 等於用 index 打破平手。因為候選可交換,仍然不偏;但 kernel 不再嚴格對稱。RM 分數是連續值,實務上不影響。
>
> ## F2 Proxy 與真品質:CORRECT-WITH-CAVEAT
> - (a) E[q_J] = Σ_j E[q_j 1{J=j}]。q_j 對 1{J=j} 和其他 r 取條件期望,得 1{J=j}·m(r_j),所以 E[q_J] = E[m(R_(N))]。前提:E|q|<∞,而且 r 連續(或 tie-break 與 q 獨立)。
> - (b) 同一組樣本下 R_(N+1) = max(R_(N), r_{N+1}) ≥ R_(N),m 非遞減時逐點成立 m(R_(N+1)) ≥ m(R_(N))。可積性:E|m(R_(N))| ≤ N·E|q|。「先升後降需要 m 在某處遞減」就是 (b) 的逆否命題。正確。
> - (c) 二元常態下 m 是線性的,m(r) = μ_q + ρσ_q(r−μ_r)/σ_r,而 E[R_(N)] = μ_r + σ_r e_N,所以 E[q_J] − μ_q = ρσ_q e_N。正確。
> - (d) 加性模型下 ρ = σ_q/σ_r,E[r_J − q_J] = σ_r e_N − (σ_q²/σ_r) e_N = (σ_e²/σ_r) e_N = σ_r(1−ρ²) e_N。
> - 但書:(d) 預設 E[e]=0,否則要再加上 μ_e。`winners_curse_additive` 也隱含這個假設,文件裡要寫明。
>
> ## F3 重尾雜訊 overoptimisation:CORRECT-WITH-CAVEAT(要寫明 s>0)
> - (a) 寫成 m(r) = ∫qφ(q)f_e(r−q)dq / ∫φ(q)f_e(r−q)dq,分子分母都除以 f_e(r)。t 密度是 regularly varying,所以 f_e(r−q)/f_e(r) → 1。
>   - Dominated convergence 的控制函數存在:由 r² ≤ 2(r−q)² + 2q² 可得 f_e(r−q)/f_e(r) ≤ (2 + 2q²/(νs²))^{(ν+1)/2},是 q 的多項式,乘上 (1+|q|)φ(q) 可積。對任意 ν>0 都成立。
>   - 漸近速度 m(r) ≈ (ν+1)/r。對照 `regression_fn_additive(100, t3)` = 0.0400,吻合。
> - (b) G(1) = E[q] = 0。
>   - G(2):寫成 G(2) = ½E[D·sign(D+E′)],其中 D = q1−q2,E′ = e1−e2 對稱、處處正密度、與 D 獨立。E[D·sign(D+E′) | D] = |D|(1 − 2P(E′ < −|D|)) > 0,所以 G(2) > 0。
>   - N→∞:m 連續(分子用 DCT 證連續,分母 f_R > 0)、是奇函數、在 ±∞ 趨近 0,所以 m 有界。R_(N) → ∞ a.s.,用 bounded convergence 得 G(N) → 0。
>   - 因此最大值在有限的 N* ≥ 2 取得。
> - 但書 1:「之後下降」只能證到 G(N) ≤ G(N*) 且最終嚴格小於,沒有證明單峰,N* 之後不一定單調下降。
> - 但書 2:N* 可能大到不實際。例如 t30、s=0.25 在 N=65536 時 G 還在上升(G=4.146)。所以 F3 本身不能拿來預測「峰值落在 N≤16」。
> - 附帶:由 Harris 不等式(q、e 獨立),對所有 N 都有 G(N) ≥ 0。
> - (c) 常態雜訊下 G(N) = ρ e_N,ρ = 1/√(1+s²) > 0,e_N 嚴格遞增,所以永不下降。正確。
>
> ## MC 程式抽查
> 審的是當時的版本:`bon_theory.py` mtime 18:31、`test_bon_theory.py` mtime 18:39。審查期間 `bon_predictions.json` 在 18:45 被別的程序寫入——我沒跑 `bon_predictions.py`。如果之後檔案又被改,需要重審。
>
> 函式檢查結果:
> - `hoeffding_var`:符合上面推導的公式;`if N−c ≤ M−N` 這個條件是多餘的(`math.comb` 本來就回 0),無害。
> - `zeta_mc`:兩子集的重疊確實是 c 個,c=N 時兩個子集相同。
> - `proxy_gauss_gain`、`winners_curse_additive`:與 F2(c)(d) 一致。
> - `gauss_e`:quad 積分 N·Φ^{N−1}·φ。
> - `true_gain_additive`:E[q_J] = ∫ g(r)·N·F_R^{N−1} dr 的寫法正確。
>
> 沒有循環論證:每個測試的期望值和 MC 值走的是不同計算路徑:
> - 期望值:quad、Gauss-Hermite + sinh 網格、或 itertools 窮舉。
> - MC 值:原始 argmax 模擬。
>
> 容差與 seed:
> - 所有隨機測試的 seed 都固定(7、3、11–27、20261215),`zeta_mc` 用的是測試傳進去的 rng。
> - 容差 5 SE 合理;T11 用 5% 相對容差,對應 MC SE 約 1%,也合理。
>
> 作者測試:用 `python -B` 跑(不寫 bytecode,資料夾裡確認沒有 `__pycache__`),23/23 PASS,總共約 25 秒。
>
> 我自己寫的 MC 與數值檢查(沒有 import 作者函式,最後一項除外):
> - F2(c):seed 777、n=1e6、N=8、ρ=0.6、σ_q=2、μ_q=1、σ_r=3、μ_r=−1 → MC 1.71091(SE 0.00176),公式 1.70832,差 1.5 SE。
> - F2(d):σ_q=1、σ_e=0.7、N=8。
>   - seed 777、n=1e6 → MC 0.57012(SE 0.00062),公式 0.57147,差 2.2 SE。
>   - 換 seed 778、n=3e6 重跑 → MC 0.57118(SE 0.00036),差 0.8 SE。
> - Hoeffding:M=6,非常態且非單調的 v = s − s²/2 + Exp(1),seed 4242、P=4e5。實測 Var(U) 除以公式值:N=2 為 1.0074、N=3 為 0.9929、N=6=M 為 1.0081。
> - 作者 quadrature 精度(這項有用作者函式):
>   - N(0, 0.25²) 雜訊對閉式 ρe_N,N 一路到 65536,最大誤差 1.6e-9。
>   - 對我獨立寫的 trapezoid 網格(t1/s0.25、t2/s0.5、t30/s0.25,N=2..65536),差 <5e-7。
>   - 所以 `bon_predictions.py` phase diagram 用的窄雜訊(s=0.25)設定沒有數值問題。
>
> Style(不是 bug):
> - S1 `test_bon_theory.py:98-105`:對 `bon_weights` 的窮舉驗證只做了 V=S。V≠S 時的重排路徑(argsort + take_along_axis)只有 T9 做統計檢查。我已補做窮舉,結果正確;建議補一個 V≠S 的窮舉測試。
> - S2 `test_bon_theory.py:209-212`:r0=8 那個 bin 只有 1690 個樣本,SE 約 0.025,容差約 ±0.12,而 m(8)=0.515。F3 依賴的 redescend 段落,MC 檢定力偏弱。
> - S3 `bon_theory.py:193-194`:常態雜訊在遠尾時,`regression_fn_additive` 因為 underflow 變成 0/0 回傳 NaN(例:σ_e=0.5、r=40)。目前沒有任何呼叫走到這條路徑,屬潛在問題。
>
> 未驗證:
> - `math\bon\` 底下的 .md(依指示沒讀)。
> - `bon_predictions.py`、`real_bon_analysis.py` 的邏輯。
> - T5–T8、T17–T21 的數學,只確認了測試有通過。

### Actions taken on run 1

No real errors were found. All caveats and style points were adopted.

**Caveats written into THEORY_BON.md**
- E e = 0 stated in T15.
- s > 0 stated in T16.
- No unimodality proof; N* can be huge; the N ≤ 16 peak is not predicted by T16 itself.
- G(N) > 0 for all N ≥ 2 added as T16(ii), with an association proof.

**Style fixes**
- S1: added `test_T9_weights_equal_subset_average_when_metric_differs_from_selector` (exhaustive enumeration, v ≠ s, M = 9).
- S2: the bin test now uses h = 0.25 and compares against the exact bin average, which has no bias. That gives about 5× more samples at r0 = 8.
- S3: `regression_fn_additive` now works in log space, and the test asserts finite values at r = 40 and r = 400.

**Retest:** 24/24 PASS (`python -B test_bon_theory.py`, about 28 s). `bon_predictions.py` uses `true_gain_additive`, which is unchanged, so its outputs did not need re-running.

---

## Run 2: verbatim report

> 6 個 finding(0 bug、2 抄錯、4 過度推論)+ 7 個 style。程式本身審查 PASS,四個關鍵數字獨立重算全部吻合。PREREG 引用的數字全部溯源正確;要在凍結前處理的是 P4 的 CI 標示(#1)。
>
> **Findings(最嚴重的先)**
> 1. [過度推論] BON_PREDICTIONS_PREREG.md:87-95(P4):表中 "Q_16 [CI]" 其實是 ρ 的 CI 乘上 e_16,沒有算進 P=20 pool 本身的抽樣雜訊(P3:ρ=0 時就有 ±0.42),也沒算 30s→10s 的轉移。C1 欄還是跨 arm 的 ρ,區間很窄(例如 PQ [0.294, 0.733]),讀者會當成觀測 Q_16 的預測區間。建議改標「ρ·e_16 的 CI,非預測區間」,或改用 P3 型的寬度。
> 2. [過度推論] REAL_DATA_BON.md:176-177:「BoN 會讓 PQ +0.23、CLAP −0.10」用的是跨 arm 的 C1 ρ。改用 iid 的 C4 ρ(0.141,CI −0.167~0.482)乘 0.765,得 +0.11(−0.13~+0.37);A3 的 −0.076 本身沒有 CI,而且落在這個區間內。所以「A3 轉移到 PQ 比 BoN 少」只在跨 arm ρ 下成立,用正確的 iid estimand 不成立。
> 3. [抄錯] REAL_DATA_BON.md:168:A6 的 N-equivalent CI 下界寫 1.6,應為 1.5(json 1.5468;是從 1.55 再四捨五入一次造成的)。
> 4. [抄錯] REAL_DATA_BON.md:148:A0 SD 三處進位錯,同樣是從 4 位小數表再進位一次:PQ 0.591→0.590(0.59049)、CE 0.878→0.877(0.87746)、CLAP 0.108→0.107(0.10746)。
> 5. [過度推論] REAL_DATA_BON.md:125:寫 C2/C3「point the same way」,但同段列出的 MuQ 是 −0.087 對 +0.063,符號相反。
> 6. [過度推論] REAL_DATA_BON.md:23、36:E σ⁴/(Eσ²)² = 1.169 和 CV 0.41,是假設高斯四階動差算出來的(script:102),和 R3 自己測到的 g2 = 0.70 矛盾。若改假設各 prompt 峰度相同,解出約 1.064,CV 約 0.25。方向偏保守:「at most 17%」仍成立,P1 的 gauss_hetero 與 gauss 幾乎相同,影響可忽略。建議註明是高斯假設下的值。
>
> **Style(看起來怪,但說不出會怎麼壞)**
> - S1 REAL:3:寫「prompt-cluster B=10000」,但 Spearman 的 CI 用 B=2500(script:313),R10 與 R11 用 2000(script:370/379/397)。
> - S2 REAL:35:寫「unbiased」;兩個無偏量的比值只是一致估計,不是無偏(n=75k,差異可忽略)。
> - S3 REAL:92、96:大群組增益的 SE 把每組當獨立(script:251),但這些組只來自 1–4 個 run;「c_16 介於 0.89–1.00 e_16」只靠 2 組 run(共 5 個 run)支撐。REAL:187 把這點列為「可轉移」,和 :191「shape 不可轉移」有張力。
> - S4 REAL:42:z = −23.7 與 KS p 假設 74,882 組彼此獨立;但 run-CI 也排除了 null,結論不受影響。
> - S5 PREREG:69:「R_16 ≈ 1.62–1.77」沒涵蓋 skew-normal 情境的中位數 1.605。
> - S6 PREREG:81:「|ρ|≳0.25 才分得出來」大約對應 50% 檢定力,80% 檢定力約需 ρ≈0.35。這是我從 json 分位數粗估的,未用 MC 驗證。
> - S7 REAL:103:「25 distinct models」其實是 25 組 (checkpoint×seed 群) clip。A0 算了兩次;meas 的 s42 與 s46 的 A3/A6 很可能是同一個 checkpoint。
>
> **程式審查(real_bon_analysis.py)逐點 PASS**
> - kstats:k2/k3/k4 公式正確。我另用未置中的冪和公式重寫,並抽 3000 列對照 scipy.stats.kstat,最大差 1e-15。
> - smoke/parity 排除:不分大小寫結果相同(5 run / 13 列)。run 名稱中沒有 test、debug、dry 等其他可疑名字。r0..r(G−1) 都是連續填值。
> - dedupe 合理:41 個 (set,arm) 併成 25 群,每一群內的 seed 與 arm 標籤都一致,指標差 ≤9.5e-7。不同群之間 oldRM 最大差至少 0.027,沒有誤併或漏併的模糊空間。
> - C1/C2/C3 去均值正確。去均值是在 prompt 內(C2 是巢狀在 prompt 內)做的,所以 bootstrap 不重算殘差也沒問題。
> - C4:A0 兩個 seed 組的差值、不加截距的相關,在可交換性下就是組內 iid 相關,estimand 正確。加截距的版本幾乎相同(PQ 0.146 對 0.141),平均差也小。
> - 兩種 bootstrap 都正確:multinomial 權重等同於有放回抽 cluster;RL 那段的 prompt 和 σ_A0 是配對重抽。
> - N-equivalent:e^{-1}(Δ/σ_A0) 就是「BoN-N 從 A0 出發的期望增益等於 RL 的平均增益」,定義正確。
> - 補充:bon_predictions.json(18:45)比 real_bon_results.json(18:58)舊,但它讀入的值全部相同(het、g1、C1/C4 的 ρ 與 CI、A0 SD、shape ratio、Eσ),沒有過期問題。
>
> **獨立重算對照(stdin 程式直接讀 CSV)**
> | 項目 | 獨立值 | json |
> |---|---|---|
> | (a) G=4 mean(s)/c4(4) | 0.339909/0.921318 = 0.368937 | 0.368937 |
> | (b) g1 / g2 | −0.403580 / 0.699082 | −0.403580 / 0.699082 |
> | (c) N=4 gain / Gauss / ratio | 0.368329 / 0.379775 / 0.969860 | 相同 |
> | (c') N=2、N=3 ratio | 0.998666 / 0.980679 | 相同 |
> | (d) C1 oldRM–PQ Pearson | 0.297116(10 個指標的 Pearson+Spearman 最大差 2e-16) | 0.297116 |
> | (d) C4 oldRM–PQ 差值相關 | 0.14115(9 個指標全部吻合) | 0.14115 |
> | 其他 | ICC 0.13887;τ² 0.022692;各階段 N=4 ratio 0.961/0.958/0.974/0.974;第 1 次更新 0.309 對 0.343;G32 N16 0.6751/0.7611;學生化最大/最小 1.09674/1.13752;RL N-eq 2.659/2.404 | 全部吻合 |
>
> **溯源涵蓋範圍**:約 430 個數字。REAL_DATA_BON 約 290 個,PREREG 約 140 個。PREREG 的 P1 表(含 hull)用程式逐格比對 bon_predictions.json;P3、P4 和 D1 的數值、c4(16)、T8 上限 2.694、e_N 全部正確。抄錯只有 #3 和 #4。THEORY_BON.md 不在這次範圍內,沒有檢查。全程唯讀,沒有寫入任何檔案,也沒有重跑兩支腳本。

### Actions taken on run 2

All fixes were made before the prereg was frozen (PREREG_HASH.txt, 19:10:50 +08:00).

| finding | action |
|---|---|
| 1 | P4 intervals relabelled "CI of ρ × e_16, NOT prediction intervals". The omitted error sources (pool noise ±0.42, 30 → 10 s) are stated. P4's pass/fail is reduced to signs: CE > 0, CLAP ≤ 0. |
| 2 | R11 now leads with the iid ρ: +0.11 (−0.13 to +0.37). It states that "A3 transfers less to PQ than BoN" is not established. H-RL2 in the prereg is marked weak, with its basis stated. |
| 3 | A6 N-eq CI corrected to 1.5–4.9. |
| 4 | A0 SDs corrected to 0.590 / 0.877 / 0.107. |
| 5 | The C2/C3 sentence corrected: MuQ flips sign. |
| 6 | Heterogeneity labelled as a Gaussian-moment (conservative) estimate, with the reviewer's common-kurtosis value 1.06 / CV 0.25 quoted. |
| S1 | Per-analysis B listed. |
| S2 | "unbiased" changed to "ratios of unbiased estimators, consistent". |
| S3 | Large-group SEs flagged as optimistic. "Rests on only 5 runs" added. The c_16 lesson was moved from "transfers" to HYPOTHESIS. |
| S4 | Independence caveat added for z and KS. |
| S5 | R_16 point range widened to 1.60–1.77. |
| S6 | Detectability wording made explicit: about 50 % at ρ ≈ 0.25. The reviewer's 80 % at ρ ≈ 0.35 is quoted as not MC-verified. |
| S7 | "25 distinct models" changed to "25 clip sets (checkpoint × seed group)", with the note on A0 and possibly shared checkpoints. |

**Not independently reviewed:**
- the THEORY_BON.md text as a whole;
- the math of T5–T8 and T17–T21 (covered only by passing MC tests);
- the logic of `bon_predictions.py` (its inputs were verified by run 2).
