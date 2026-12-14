# Phase II 驗收細節(獨立驗證,2026-12-13)

資料夾:<WORKSPACE>\local_phase2_2026-12-13\

## 1. 數字對帳(文件值 vs 原始值)

### §4(logs/r1_analysis.txt)
- §4.1 驗證 fold 表:9 條件 × 5 欄,全部和 log 第 19–27 行相同。
- 第 3 點 Spearman +0.85(+0.847)、安靜收尾 n=46 −1.61、持續 n=170 −0.42:相同。
- §4.2 表:8 列 × 7 欄,和 log 第 34–50 行(valid)與 calib 的 rhoPQ/rhoCE 相同。「尾段上限」= tailcap0.0。
- 62%:(0.144−0.054)/0.144 = 0.625;三分之一:0.138/0.406 = 0.34。對。
- §4.3 表:15 格,和 log 第 77–80 行相同。
- §4.5:能量 0.739/+0.145、自然淡出 −0.005~−0.011;MuQ γ=8、0.684、+0.190、−0.051、−0.034。相同。
- 3,360 = 336 段 × 10。對。
- 不一致(措辭):
  - RESULTS:226「校準 fold 方向完全一致」:fade27 整首 calib +0.001、valid −0.001(兩者 CI 都跨 0)。
  - RESULTS:272「約一半到三分之二來自尾段」:用只看前 24 秒算,(整首 − 前 24 秒)/整首 = R0 65%、s50 91%。0.47/0.64 只對應 tailw0.25 的縮小比例。
  - HANDOFF:19「縮小一半」:R0 47%、s50 64%。
  - RESULTS:288「完全相同」:+0.145/+0.146 vs +0.144(差異可忽略)。

### §5(logs/s1_analysis.txt)
- 相同:
  - @100 +0.285/+0.369/+0.277/+0.366;@600 +0.190/+0.273/+0.195/+0.238;
  - E 0.80/0.86/0.68/0.61;E 差 +0.057/+0.030;
  - 切換 −0.175[−0.254,−0.095]/−0.195;退火 −0.167/−0.177;floor |d| ≤ 0.002;
  - reset −0.347 vs −0.277;ref 1.0 −0.65、−0.110 vs −0.099、E 0.77 vs 0.86;
  - run 數 360/36/72/108(合計 576)。
- 不一致:
  - RESULTS:322 calib70「使 A6 尾段 +0.17 [+0.04,+0.31] / +0.33 [+0.08,+0.59]」= A6_calib70 相對 **A3**(log 第 48、66 行)。LEDGER:176 寫「vs A6」。
    - 相對 A6 的平均差(@600):高耦合 −0.256 − (−0.422) = +0.166,低耦合 −0.124 − (−0.380) = +0.256。@600 沒有配對 CI。
    - @1200 相對 A6 的配對差:+0.246[+0.211,+0.281]、+0.196[+0.140,+0.253]。
  - RESULTS:321「|d| < 0.02」:bias 1 時 A6_bodyw2 的 tail@600 相對 A6 為 −0.024(高耦合,−0.446 vs −0.422)、−0.080(低耦合,−0.460 vs −0.380)。其餘變體都 ≤ 0.012。
  - 6 個 seed 的 d_tail CI 寬 ±0.17–0.30。「沒有可測差異」代表檢定力不足,不能當成等價的證據。

### §6(logs/r2_offline.txt、r2_extrapolation.txt、results/adam_scaling_check.json)
- 8 列表格的 dev@10、dev@160、指數全部相同。
- 其餘相同:
  - 23×(0.02149/0.00095 = 22.6);7.6–10×(0.00373/0.00049、0.00943/0.00095);
  - 608–736、896–1344、288–332、244(= 61 × 4);
  - 梯度範數 24.7×/38.5×;dev 比值 0.817–0.930(原始 R2 兩臂);
  - κ 0.765–0.796、p05 0.277–0.360;飽和 1.38%/0.11%;
  - 1,248 = 8 × 4 × 39;32 = 4 × 8。
- 不一致:FAILURE_LOG.md:16 寫「0.82–1.08」。json 中,R2 兩臂為 0.817–0.930,全部臂為 0.784–1.081。兩種範圍都對不上。
- R0 A3/A6 的 dev 欄位數字相同,但指數不同:查 r2_offline.json,兩者早期 dev 本來就幾乎相同,指數是用 640 步擬合的,不是 bug。

### §7 與 MATH(logs/math_phase2.txt、results/w1_ar.json、r1_offset_invariance.txt)
- 和 log 相同:
  - L1 表 36 格、T_eff 2.7、最大特徵值佔 0.55;
  - L2 的 4.40/1.28/1.06/0.99 與 5.48/1.60/1.11/1.01;
  - W1 的 0.035、0.0722/dB、B 0.359、s² 0.079、φ 0.858、0.30;敏感度 0.10/0.16/0.24/0.38;
  - T1 表 8 格;R1 的 368 組、2.89e-15。
- 數學錯誤見下方第 4 節。

### HANDOFF「一、五件事」
- 每個數字都對得上原始檔(+0.12/+0.49/+0.14/82%/−0.001/−0.18/−0.41;62%、0.444→0.504、0.858、0.30、0.035、+0.17→+0.09、+0.22→+0.08;≤3e-15;7.6–10、608–736;ρ 公式、90%、40–100、2.7、0.877/0.839/0.835)。
- 問題在推導與解讀:W1′ 推導錯、L1 的解讀、第 4 項的因果措辭、「縮小一半」。

## 2. 測試(本次重跑)
| 測試 | 結果 |
|---|---|
| patches/test_reward_time_weights.py | PASS(7/7) |
| patches/test_position_shape.py | PASS(9/9) |
| patches/test_drift_trigger_monitor.py | PASS(33 run,19 觸發;u=41/137 續跑一致) |
| patches/check_lambda_schedule_knots.py | PASS(含 2000 組隨機 schedule;NOTE [[700,0]] 被接受) |
| scripts/r1_offset_invariance.py | PASS(368 組,最大 2.89e-15) |
| runner/test_runner.py | PASS(6 組,35 s) |
- 完整輸出:<VERIFIER_SCRATCH>\tests\
- 這些腳本會重寫自己的 results/*.txt(依指示允許)。

## 3. git apply --check(TNFT,HEAD 9ad3b1f,分支 temporal-nft)
- credit_position_shape.diff:工作樹 exit 0;`--cached`(index = HEAD,沒有 staged 內容)exit 0。
- reward_time_weights.diff:工作樹 exit 0;`--cached` exit 0。
- 注意:TNFT 工作樹有 Codex 尚未提交的 tnft/credit.py(+175 行)。兩個 patch 對 HEAD 與工作樹都能套用。
- patches/credit_HEAD_9ad3b1f.py 與 scripts/credit_ref.py 的 blob 都是 dc656c6,等於 HEAD:tnft/credit.py。
- train.py HEAD 的 train_log 中,'r' 記錄原始 reward(raw_rs/raw_r),R_mean 來自 global_reward。和 HANDOFF:60–61 的說法一致。

## 4. 數學驗證(python:<VERIFIER_SCRATCH>\w1check.py、l1check.py、w1s2.py)

**R1**:證明正確。任何權重和為 1 的線性 R 都成立。
- 數值測試只涵蓋 standard、dc-global、dc-position、joint 四種,沒有 batch_credit。MATH:21 與 :28 宣稱涵蓋 batch_credit。

**L1**:一般 Σ 公式與 iid 閉式重新推導都正確。Var(c_t) ∝ [1 + λ²(T−1)]/T。
- MC 檢查:G = 4、每組估 σ 時,iid 的合併相關不等於閉式(λ = 1 為 0.806,閉式為 1)。這符合文件「σ 固定」的假設說明。
- 問題:同一個「直接重播」指標在純 iid 下,λ = .25/.5/.75/1 為 0.794/0.810/0.809/0.806,也在 λ ≈ 0.5 達峰。
  - 所以「真實結構下 λ = 1 不是最佳」不是真實 reward 結構造成的,而是 1/σ_group 重尾加上跨組合併 Pearson 的估計量假象。
  - clip 到 A = 5 後,iid 仍是 0.929/0.928/0.915(λ = .5/.75/1),但 math_phase2.py:54 的重播沒有做 clip。MATH:89 卻用 clip 來解釋。
  - 重播只用了 gs[::3](368 組),不是 1,104 組。

**L2**:SGD 比值 [(1−λ)² + 2λ(1−λ) + λ²T]/[(1−λ) + λT] = [1 + λ²(T−1)]/[1 + λ(T−1)],正確。
- 最小值在 λ = (√T − 1)/(T − 1) = 0.1544,值 0.3088,和文件一致。
- Adam 的 √Var/Cov ∝ 1/ρ 推導屬啟發式,但自洽。

**W1(iid)**:f(w) 與 f′ = 0 推導正確,w* = s²/(s² + 6B)。暴力搜尋得 0.03546。

**W1′(錯)**:
- f(w) 漏了交叉項 2w·Cov(Σ_body e, Σ_tail e)。在同一個 AR(1) 模型下,第 23 秒與第 24 秒相鄰,這一項不為 0。
- 正確解:w* = (S_b − 4C)/(4(S_t + 36B) − C)。

| φ | 文件 | 含交叉項 |
|---|---|---|
| 0.5 | 0.096 | 0.085 |
| 0.8 | 0.235 | 0.160 |
| 0.858 | **0.304** | **0.178** |
| 0.9 | 0.376 | 0.184 |

- 另外,s² 與 φ 是用「去 clip 平均後的殘差」估的,在 AR(1) 下都向下偏誤(s² 約低估 0.62 倍)。只修正 s² 後,含交叉項的 w* ≈ 0.27。
- 結論:「0.30 與經驗 0.25 一致」是兩個方向相反的錯誤剛好抵消。比較穩健的說法是理論範圍約 0.18–0.27,對模型假設敏感。

**T1**:連續近似閉式 u* = W(k/(p+1))^{1/p} 正確,與 c 無關。
- 但 math_phase2.py:144–150 不是規則模擬,只是離散和代回閉式,而且沒有限制 u ≥ W。
  - p = 2、k = 2 → 33,p = 3、k = 2 → 32,都在 W = 40 的 warm-up 內觸發。因果規則會在 40 才觸發。
- 用 p = 2.26、W = 80、k = 4 代入,閉式預測 u ≈ 88。所以 T1 無法解釋控制組在 452–599 觸發的時間點,MATH:202「結構性的」證據不足。

## 5. 公開衛生
- 文字檔(含 cache/r1logs、_build/*.tex、state/、logs/)grep 12 個字串,大小寫不敏感:**0 命中**。
- 二進位檔:只有 LOCAL_PHASE2_REPORT.pdf(與 _build 複本)在壓縮串流中出現隨機位元組「<主機代稱,已遮蔽>」,判定為假陽性。
- PDF 的文字內容沒有解壓檢查。它由已檢查且乾淨的 _build/.tex 產生;圖檔沒有檢查。

## 6. 資料紀律
- scripts/、patches/、a12/、runner/ 都沒有讀取 frozen_candidate_list。「301」只出現在 assemble_report.py 的聲明字串;「600」只出現在更新次數。
- c2.py:26 `ALLOWED = DEV_IDS | VAL_IDS`:
  - DEV_IDS 來自 codex_independent_audit/takeover_2026-12-12/development_ids.json;
  - VAL_IDS 來自 gcca_experiment/data/manifests/prompts/gradient_eval.json 的 example_id(240 個);
  - registry() 遇到 ALLOWED 以外的 id 會 raise。
- 附註:overnight common.captions() 會讀整份 musiccaps_all.csv(超集合),只依 id 查詢。
- 未驗證:gradient_eval 與 frozen_candidate_list 第 301–600 個是否不相交(刻意沒有打開 frozen_candidate_list)。

## 7. 措辭
- HANDOFF:21 / RESULTS:361:「主因是步數少 8 倍 / 主要是因為步數少,不是每步更穩」是因果宣稱。但 RESULTS:338、:356 自己聲明「非因果」,而且 LR、α、rank、κ、參考項都同時不同。同樣看 160 首,R2 低 LR A6 的偏移反而是 R1 A6 的 1/23,只呈現每步這一面是選擇性框架。
- HANDOFF:28 / HANDOFF:91 / RESULTS:383 / MATH:88–90:「用真實 reward 結構重播,支持 λ = 0.5、λ = 1 不是最佳」,見第 4 節 L1。
- HANDOFF:18、RESULTS:385:「理論支持 w = 0.25(W1′ 得 0.30)」,見第 4 節 W1′。
- 其餘 [代理]/[合成]/[離線] 標示大致到位。§5 結論都在 [合成] 標頭下。
