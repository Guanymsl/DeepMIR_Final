# RESEARCH_HANDOFF_LATEST — Expr4 Phase 2(DeepMIR Final, Team AMBA)

最後更新：2026-12-20 約 20:30(台灣)。新 session 接手的唯一入口：讀完本頁即可續接，不需讀舊對話。
GitHub：`Guanymsl/DeepMIR_Final`,branch `codex/expr4-phase2`(本文件所在 commit 之後的 `git log` 為準)。
叢集上的完整版(含帳號路徑、主機名)：`<SHARED>/expr4_handoff/RESEARCH_HANDOFF_FULL.md`。公開 repo 不放帳號路徑；本頁以 `<SHARED>`(NAS 個人資料夾)、`<CTRL>`(controller 家目錄)、`<EXPR4_ROOT>` 代稱，實際值見叢集完整版或本機記憶。

## 0. 一句話狀態

遠端 cron controller 獨立運作，兩張 GPU 依預註冊自動接續(含 12/20 19:28 部署的 25r:lane 1 約到 12/21 07:20;lane 0 約到 12/21 09:00,若 25r gate 放行 s43/s44 複驗，最晚約到 12/21 21:30,台灣時間);報告素材由遠端 cron 自動重建，12/21 18:00 自動凍結快照。需要科學判斷的下一步全部標為 HOLD(§6)。筆電關機不影響已部署工作。

## 1. 遠端執行架構(筆電關機後仍運作)

| 元件 | 位置 | 觸發 | 暫停 |
| --- | --- | --- | --- |
| after10 controller(唯一正式提交者) | `<CTRL>/after10/`(`advance.py`、`gates.py`、`plan.json`、`state.json`) | crontab `7,17,…,57 * * * *` | `touch <CTRL>/after10/HOLD`(不要改 crontab) |
| Slurm | lane 0 = RTX 5090,lane 1 = RTX 5070 Ti(第三張卡 down) | controller 每 lane 1 running + 1 queued | — |
| 實驗輸出 | `<EXPR4_ROOT>/ext/<ID>/`(`STATUS.json`、`run/`、`run/evd/`) | job | — |
| 報告素材自動重建 | `<SHARED>/expr4_report_auto/`(README 在內;`out/LATEST`、`out/FREEZE_20261221_1800TW/`) | crontab `1,11,…,51 * * * *` → `driver.sh`(指紋變了才 sbatch 一個 `e4report` CPU job,2 CPU/8G/40 min) | `touch <SHARED>/expr4_report_auto/HOLD` |
| 本機檔案備份 | `<SHARED>/laptop_backup_20261220/*.tar`(wave 部署工具 25b–25r、報告 pipeline、reg-math、DDPO B3 原始碼、v1 study、Codex handoff、本 session scratch) | 一次性 | — |

- 登入只能從 WSL(`ssh 5090`,金鑰已設，BatchMode)。沒有 sacct:job 結束後看 `STATUS.json` 與 `state.json` 的 `jobs[<id>].state`(PASS/FAIL/ATTEMPT/無記錄)。
- 新工作只能用 p24 wave 工具 + 獨立審查報告部署(流程：複製 `tmp/expr4_phase2_wave25r/` → 改 spec → `p24.py build` → `dryrun.sh` → 獨立審查 → `deploy_p24_from_wsl.sh`;工具也在備份 tar 內)。不得手動 sbatch 研究 job;已有記錄的 item 不得重送;FAIL 的 item 要換新 ID 並重新審查。

## 2. GPU 佇列(2026-12-20 11:15Z = 19:15 台灣)

時間為台灣時間估計(5090 上 DDPO/NFT 200 輪約 45–55 分、v1 約 70 分；5070 Ti 約 ×1.1–1.3)。

| lane | Slurm / 項目 | 狀態 | 預估完成 |
| --- | --- | --- | --- |
| 0 | 1744 `P2_OFF_light_s42`(official-like light, 100u) | RUNNING r74/100 | 12/20 20:15 |
| 0 | 1745 `P2_AR_pi_d12_s43` → `pi_s44`、`dual_s43/s44`、`prop_s43/s44`(25n) | 1745 PENDING,其餘依序 | 12/21 01:45 |
| 0 | 25o matched LR:`P2_LR_hi_smoke` → `ddpo_lr1e4`、`nft_lr6e4_weak/strong`(需 smoke PASS)、`ddpo_lr4e5`(s42) | 等前面 | 12/21 05:30 |
| 0 | 25p v1:`P2_V1_smoke_5090` → `P2_V1_base_evd` → `P2_V1_nft_formal_s42`、`P2_V1_nft_strong_s42`(需兩張卡 smoke + base PASS) | 等前面 | 12/21 09:00 |
| 0 | 25r gate:`P2_LR_rep_gate_*` ×4 → 放行才跑 `P2_LR_*_s43/_s44`(最多 8) | 等前面 | ≤ 12/21 16:15 |
| 0 | 25r gate:`P2_V1_exp_gate_{formal,strong}` → 放行才跑 v1 s43/s44(最多 4) | 等前面 | ≤ 12/21 21:30(多半在凍結後) |
| 1 | 1747 `P2_WS2_strong_s44_u200` | RUNNING | 12/20 19:50 |
| 1 | 1749 `P2_AR_WS2_pi_d12_s44` | PENDING | 12/20 20:30 |
| 1 | `P2_V1_smoke_ws2` | 等前面 | 12/20 20:55 |
| 1 | 25q DDPO B3:`P2_B3_DDPO_smoke` → 9 個診斷(需 smoke PASS) | 等前面 | 12/20 23:00 |
| 1 | 25r Rubric LOO:`P2_RUBLOO_{lr1e4,groupstd,cref1e4,ts4}_s42` | 等 B3 smoke 結束 | 12/21 07:20 |
| 1 | `P2_DDPO_b02_s46`(25k) | 最後 | 12/21 08:00 |

Q4 600 輪 14 個 item 已被 gate 判 NOT_QUALIFIED,永不執行(預註冊停止)。

## 3. 已完成的主要結果(D100 開發集;95% CI = prompt-paired bootstrap,不含 training-seed 變異)

GQ(正式品質門檻，不可放寬):對同卡 Base,CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05,且至少一項獨立改善。訓練 seed 是複驗單位。

| 結果 | 數字 | 標籤 |
| --- | --- | --- |
| 正式 NFT(c=1e-4, LR 1e-4)s42,5090 / 5070 Ti | FAD +11.3 / +8.6,CLAP −.15 / −.14,KL +.89 / +.85,M3 −.55 / −.24 → GQ FAIL | CONFIRMED(跨卡重現品質退化) |
| 同設定同卡重跑 | 5090 rep3−rep2 FAD +.92 [.34,1.58];FAD 重跑全距 5090 13.6–18.0、5070 Ti 13.4–15.4 | CONFIRMED:prompt CI 低估訓練變異 |
| NFT B3(c=1e-4) | reference 梯度 ≤ policy 的 1.6e-4;一步 AdamW 位移影響 ≤ .28%;c=1:weak r200 約 26–39%,c=1 訓練的 run 5–9% | CONFIRMED(3 seeds,一步局部) |
| NFT c=1 s42/s43/s44(5090) | FAD +.46 / +.29 / −.22,M3 +.20 / +.30 / +.14 → GQ FAIL / FAIL / NONINF;s43 跨卡 FAD +.288 vs +.289、M3 +.297 vs +.294 | DESCRIPTIVE |
| NFT c=3 600 輪 | 5090 FAD +.35 FAIL;5070 Ti FAD +.29 NONINF | DESCRIPTIVE |
| Adaptive reference s42(pi / dual / prop, δ=1.2e-3,5090) | FAD +.03 / +.06 / +1.18,M3 +.03 / +.01 / +.44;pi/dual 震盪(c 先降到 .01–.04 再回彈 2–6),最終≈Base | DESCRIPTIVE:控制器震盪，不是增益 |
| AR-pi 劑量(5070 Ti)δ=6.06e-4 / 2.4e-3;AR-pi s43(5070 Ti) | M3 +.155(FAD 上界 +.51 → GQ FAIL)/ +.045;s43:FAD +.88 [+.11,+1.52] GQ FAIL | DESCRIPTIVE;+.51 是 near miss,仍判 FAIL |
| DDPO β=.04(新版 runtime)s43/s44 r200 | GQ PASS(品質改善來自 KL-PaSST);M3 +.105 / +.019 | CONFIRMED(2 seeds) |
| DDPO β=.02 − β=.04 | s42 M3 +.32、s43 ≈0、s44 −.07、s45 −.02;s44 品質反轉 | 不一致;β=.04 保留正式 baseline |
| Rubric-paper-like approx(5070 Ti, s42, 125u) | FAD +13.5、CLAP −.23、M3 −3.36 | optimization collapse;多旋鈕同改，不能定位單因、不能否定原論文(LOO 已部署) |
| Q4(LR × reference)s43/s44 長程 gate | 兩個 NOT_QUALIFIED → 600 輪不跑 | CONFIRMED(預註冊停止) |
| 分層 timestep(TS) | 無益(FAD +1.30,CI 跨 0),兩臂 GQ FAIL | DESCRIPTIVE |
| RC(spectral-support M3 correction κ=1) | offline gate O2 FAIL → 未上 GPU | FAILED(負面結果保留) |
| X05 低通×來源交互(68 題不重疊複驗) | M3 +.304 [.217,.397],CLAP −.056 | CONFIRMED(不可推廣為「所有 low-pass 都提高 M3」) |
| DDPO KL ↔ NFT MSE | KL_k = w_k·MSE(v_θ−v_ref),w_k = b_k²/(2σ_k²);β=.04 時 βw_k ∈ [1.63e-5, 6.20e-2],均勻平均 4.43e-3;NFT c=1e-4 = .0226×、c=1 = 226× | CONFIRMED(代數 + CPU);係數比 ≠ 梯度比 ≠ 位移比 |

完整表：遠端 `out/LATEST/REPORT_ASSETS.md`(GQ 計數 12/20 19:00:FAIL 41、NONINF 7、PASS 4,全部 PASS 都是 DDPO)。

## 4. 本 session(12/20 晚)的部署與變更

| 項目 | 狀態 | 參考 |
| --- | --- | --- |
| Wave 25q DDPO B3(10 個唯讀診斷，lane 1 priority 71–80) | 已部署 10:58Z(ADOPT,6/6 PASS),commit 5e320d7 | `ext/docs/PHASE2_DDPO_B3_PREREG.md`(含 A1 換卡、A2 審查條件 C1/C2) |
| Wave 25r A:matched-LR 複驗 gate(25o §5)與 v1 擴展 gate 的機械實作 + s43/s44 訓練 | **已部署** 11:28Z(見下) | `ext/docs/PHASE2_W25R_PREREG.md`、`ext/phase2_quality_gate.py`(新 mode `lr_replication`、`v1_expansion`) |
| Wave 25r B:Rubric approx leave-one-out ×4(lane 1 priority 81–84) | **已部署**(同上) | `ext/docs/PHASE2_W25R_RUB_LOO_PREREG.md` |
| 遠端報告自動重建 + 凍結快照 | 已上線(驗證 job 1750、1755 success;與本機數字逐列一致) | `<SHARED>/expr4_report_auto/README.md` |
| 嘉元 branch 審查 | ADOPT_AFTER_FIXES(math PASS、code FAIL、baseline 不變) | `notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md` |
| 報告草稿(root-cause 矩陣、120/180 秒稿、Q&A 20 題、投影片大綱、報告大綱) | 草稿，數字快照 12/20 17:59,未經獨立審查 | `notes/expr4_phase2_report_drafts/` |

**Wave 25r 已部署(2026-12-20T11:28:01Z,rc=0;使用者離線後，審查完成才部署)。** 獨立審查 ADOPT 6/6(`notes/expr4_phase2_reviews/INDEPENDENT_REVIEW_P25R.md`);部署紀錄、D1 檢查與 N2 見 `notes/expr4_phase2_reviews/DEPLOY_RECORD_P25R.md`。plan 0995e459 → 5f2d9d12,沒有改到任何現有 code hash;22 個 item 部署後都在 WAIT。

**審查條件 C1–C3 已在結果產生前以 prereg 修訂關閉**(W25R prereg §9 A1、RUB_LOO prereg §5 A1;只改文字，不改門檻和程式)。內容摘要:
- C1:RUB_LOO 第 3 節的分類有重疊。改成 COLLAPSE > DEGRADED(任一非劣性邊界失敗)> NONINF(邊界都守住、沒有獨立進步)> PASS(strict GQ)。
- C2:RUB_LOO 第 3 節要寫明 5070 Ti 同卡 Base EVD 用 `P2_WS2_recover_X01b`、bootstrap 用 default_rng(42) 4,000/1,000,以及分類用的是各 arm 的 r125 EVD。
- C3:W25R prereg 的 (i) 在第 2 節「歧義」補上 NFT weak/strong「同方法 LR 1e-4 格」採同列解讀及理由;(ii) 第 5 節把 gate_source_sha256 的位置改成 STATUS.result。
- 解讀時要注意(N4):NFT-weak 相鄰格(FAD 18.0)落在 5090 重跑區間 13.6–18.0 的上緣，所以 6e-4 若觸發複驗，只能寫成「依規則觸發」,不能當作 LR 有效應的證據。

**報告 registry 擴充已完成(12/20 約 19:40 台灣時間)。** 遠端報告管線現在會產出 25o/25p/25r 的表格(`matched_lr`、`matched_lr_cross_method`、`backbone_v1_vs_15`、`rubric_loo`,圖 `figures/i_matched_lr.png`)和 25q B3 stage(`b3_ddpo/`);各 item PASS 後會自動補進來。驗證：正式建置 job 1759 success、`stage_errors` 為空,GQ 計數 {FAIL 41, NONINF 8, PASS 4} 不變，舊表 22/24 個檔案逐位元相同(差異只在仍在跑的 AR_WS2_pi_s44 那一列);隔離測試 job 1757 包含刻意弄壞新 stage 的情形，建置仍 success,只把錯誤記進 RECEIPT。我另外查過：最新 RECEIPT 有 `new_waves`、沒有 `BLOCKED_*` 檔、crontab 原有各行都在、程式裡沒有憑證字串。driver、凍結/重試邏輯、GQ 門檻和 bootstrap 次數沒動。舊程式備份在 `<SHARED>/expr4_report_auto/code.bak.20261220T112419Z/`,出問題時換回即可。

- **設計選擇(預設保留，可改):** 為了讓舊表維持逐位元相同，新波次的 arm 不放進 `master_vs_base`、`absolute_metrics` 和舊的 GQ 計數，只出現在新表裡；它們的 GQ 計數在 `RECEIPT.new_waves`。要併進總表是一行修改，但總表會多出列。
- **v1 配對**:程式依同一 evaluator、同 100 個 D100 prompt、10 秒裁切判斷可配對，但 `P2_V1_base_evd` 還沒跑，尚未用真實資料確認。每次建置都會重新檢查；不可配對時該 arm 標 INVALID、只列描述性平均，建置不會失敗。

## 5. 已實作但未部署 / 未實作

1. **Matched regularization 變體**(DDPO velocity-MSE、NFT DDPO-weighted MSE、KL-as-weighted-MSE parity;`reg_match.py`、`reg_ckpt_diag.py`、`P2_REG_smoke`、`P2_REG_ckpt_diag`):已實作、CPU 測試過(DRAFT),在備份 tar 的 `tmp/expr4_reg_math/`。部署前要：合併到最新 commit、**不要**把 `reg_match.py` 無條件加進 `TRAINER_CODE["train_variant"]`(會改變所有新 run 的 trainer digest)、legacy fingerprint 檢查、獨立審查。
2. **嘉元 Rubric-aligned NFT**(`origin/feat/nft-rubric-alignment` 9954a3b):必修 F1 刪 `policy.py:203` 對唯讀 `decoder_dtype` 的賦值(fp32 必當);F2 `reset_policy`/`run_smoke` 只重設 LoRA 數值，r/α/steps/shift/precision 不生效也不報錯 → 要檢查或每個 variant 重建 policy;F3 解 `train_variant.py` 3 段衝突;F4 v1 backend 與新旋鈕互斥;F5 RC 版不進 bundle(RC κ=1 已未通過 O2);F6 解讀需同卡 40 步 shift 3 的 Base EVD、raw 與 EMA 都評估。之後才在隔離 bundle 跑 `P2_RUB_full_lr1e4_s42` 3 輪 smoke(bf16,5090)。審查推算：r32/α64 + Gaussian init 下 lr 1e-4 的每步位移約為已崩潰 approx 臂的 2.8–3.7 倍(lr 3e-4 約 8.5–11 倍),並不保守。我們的 trainer 目前要求 `prompts_per_round == 1`(`train_variant.py:551`),P8 需要程式改動。
3. **Adaptive Reference V2**(rate limit、hysteresis、min c、EMA drift、gradient-ratio、optimizer-aware):未實作。依據：25l/25n 的 pi/dual 震盪(c 降到 .01–.04 後回彈 2–6)。
4. **Reward correction v2 / 嘉元 reward guard**:未做;嘉元的 SpectralGuard 在合成實驗用了定義真實品質的隱藏通道(循環),PromptContrast 的合成勝利由 RM 建構方式保證，都不能當證據。
5. 完整 Rubric recipe、DDPO/Rubric on v1、AR 400 輪、多 seed 長程：未部署(見 §6 HOLD)。

## 6. 自動決策 vs HOLD

**由 controller 依預註冊規則自動接續(不需要人):**
- 25n AR s43/s44(已部署，無條件)。
- 25o:NFT 6e-4 兩臂只在 `P2_LR_hi_smoke` PASS 後執行。
- 25p:v1 NFT 兩臂只在兩張卡 v1 smoke 與 v1 Base EVD 都 PASS 後執行。
- 25q:DDPO B3 主 item 只在 smoke PASS 後執行;分析程式 `ext/analysis/p2_ddpo_b3.py` 的判準(E1–E3、A1)是機械的，報告 pipeline 會在 item 完成後自動跑。
- 25r:LR 複驗與 v1 seed 擴展由 gate 機械判定(PASS 放行，NOT_QUALIFIED → 下游永不啟動)。
- 報告素材：每次有新結果就重建;12/21 10:00Z 凍結快照(凍結後才完成的 arm 會被列為 `cutoff_excluded`)。

**HOLD(須研究者或新的 AI session 重新分析後決定):**
- 所有新結果的科學解讀與報告講法(草稿已備 A/B 兩種講法)。
- AR 400 輪晉級(25n §6:另立波次並審查)。
- v1 長程(只對多 seed 都通過 GQ 的組，另立波次)。
- Rubric LOO 之後的 s43 或組合消融。
- 嘉元 branch 的修正與真模型 smoke、Matched regularization 部署、Adaptive V2 設計。
- 盲聽結果(由另一個 session 負責;未取得前一律 PENDING)。

## 7. 實際 GPU 時數

Phase 2 已完成 item 實耗(STATUS started→updated 加總，12/20 18:40):35.2 GPU-h(5090 23.9、5070 Ti 11.2),63 個 item。已部署未完成的估計：lane 0 約 14–25 h(視 gate)、lane 1 約 12 h。原 96 GPU-h/56 runs 上限已由使用者 12/20 取消。

## 8. 報告時程

- 2026-12-21 18:00(台灣)報告資料凍結：只引用凍結前已驗證(STATUS PASS + 分析完成)的結果;凍結後 GPU 繼續跑但不進報告。
- 2026-12-22 期末報告(全組 5 分鐘，我的部分 2–3 分鐘)。草稿見 `notes/expr4_phase2_report_drafts/`。

## 9. 重新開機後怎麼接

1. `git -C expr4_phase2_wt fetch && git status && git log --oneline -5`;讀本文件。
2. controller:`wsl.exe -e bash -c 'ssh -o BatchMode=yes 5090 "squeue; python3 -c \"import json;s=json.load(open(\\\"<CTRL>/after10/state.json\\\"));print(s[\\\"timestamp\\\"])\""'`(或用叢集完整版裡的現成指令)。
3. 報告素材：`<SHARED>/expr4_report_auto/out/LATEST/REPORT_ASSETS.md`;凍結版 `out/FREEZE_20261221_1800TW/`;每次建置的 `RECEIPT.json`。
4. 處理 §6 HOLD;新 wave 照 §1 流程。
5. 本機 tmp/ 若遺失，從備份 tar 還原 wave 工具。

## 10. 盲聽 session 移交的分析待辦(12/20 11:30Z 確認)

盲聽 session 確認：它不再部署 wave、不再 submit/scancel 任何 Slurm job、不再動 plan.json 或 controller。它最後一次部署是 25p(08:25Z),之後沒有未記錄的部署。它的本機 waiter 已停。下列分析移交本 session(都不涉及部署):

1. **`P2_V1_smoke_ws2` 結果檢查**(job 1756):若失敗原因只是 VRAM,要先寫 prereg amendment 並重新審查，才能改卡或改設定。
2. **結果分析**:25n、25o、25p、`P2_OFF_light_s42`、`P2_DDPO_b02_s46`。
3. **`build_report.py` 重跑**(遠端報告管線每 10 分鐘自動重算;registry 擴充已完成，25o/25p/25q/25r 的 arm 在 item PASS 後自動進表，見 §5 下方說明)。
4. **P0 slides**。
5. **`reference_deviation` 差異已稽核(CPU 階段，見 `expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md`)**:不是 logging bug。「1.3–1.7 對 .006」比的是最後一輪、單一 prompt 的 on-policy 值;s43 在第 191 輪也到過 .66。固定 Base bank 上第 200 輪三個 seed 只差 1.35–2.4 倍。真實差異是 s42 從第 ~180 輪起持續的 on-policy 偏移。DDPO 的同名欄位是 KL,不能和 NFT 直接比。GPU 統一指標與 B3 機制重放見 wave 25s(`PHASE2_W25S_NUMERICS_PREREG.md`)。
6. 盲聽(網站、音訊、資料收集、統計)由盲聽 session 負責；狀態檔在 `final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md`(不含個別評分)。報告中盲聽欄位維持 PENDING,直到該檔給出結果。
7. 移交時的補充說明在 `tmp/RESEARCH_HANDOFF_ADDENDUM_20261220.md`。其中 `tmp/expr4_ddpo_b3` 已併入並部署為 25q(`5e320d7`);`tmp/expr4_reg_math`(68c88b3、92393d2)仍是 HOLD(見 §5 第 1 點)。

## 11. 12/20 21:00 台灣時間(12:59Z)進度

- 已 PASS:`P2_OFF_light_s42`、`P2_WS2_strong_s44_u200`、`P2_AR_pi_d12_s43`、`P2_AR_WS2_pi_d12_s44`、`P2_V1_smoke_ws2`(所以盲聽 session 擔心的 VRAM 失敗沒有發生)、`P2_B3_DDPO_smoke`,以及 B3 的 DDPO s42_formal、s43_u600、s44_u600、s45_b04、s46_b04 和 `P2_B3_BANK_nft_s42_R03`。
- **`P2_B3_DDPO_s42_R04` FAIL**(job 1762,RTX 5070 Ti):預註冊數值 guard `gradient_linearity` 未通過，max linearity error .107 > 容忍值 .05(B3 prereg 第 70 行)。依 25q Amendment A2/C1,這個 item 不進分析，照實列為 FAIL;**不重跑**,要重做須換新 ID、重新審查(HOLD)。影響：s42 的 R04 DDPO 對 NFT R03 bank 這一對少了 DDPO 端，其他 DDPO 點不受影響。
- 執行中:lane 0 `P2_AR_pi_d12_s44`(1764),後面排 `P2_AR_dual_d12_s43`;lane 1 `P2_B3_BANK_nft_s43`(1776),後面排 `_s44`,之後是 25r 的 Rubric LOO。
- 遠端報告管線最近一次建置 job 1775(12:51Z)success,沒有 BLOCKED。

## 12. 12/20 22:00 台灣時間(14:00Z):組員報告與數值稽核

- **組員用完整報告(進度版)：** `notes/expr4_phase2_report/EXPR4_PHASE2_RESEARCH_REPORT_20261220.md` 與同名 PDF。
  - 章節原稿在 `sections/`,用 `build_report.py` 組裝並轉 PDF(Edge headless)。
  - 圖表素材是 `assets/`,取自報告管線 12/20 13:31Z 的建置。
  - **12/21 18:00 要產出凍結版：** 先換成凍結快照的 assets,更新各章的 PENDING 項目，再重建。
- **盲聽相關：** 研究者專用的音訊診斷附錄只放本機 `final_project/deliverables_20261221/PRIVATE_KEY_DO_NOT_SHARE/RESEARCHER_ONLY_APPENDIX_AUDIO_20261220.md`。公開報告不寫逐方法的尾段聽感結果，因為那是 `web3` 的破盲線索。
- **報告管線程式副本：** `expr4/ext/report_pipeline/`(路徑改成 placeholder)。
- **數值稽核：** `expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md`。
- **wave 25s:** 程式由背景 agent 實作中，`num_*.py`、`ddpo_checkpoint_step.py`、`run_ext.py` 的修改都還沒提交。部署流程依序是：驗收 → build/dry-run → 獨立審查 → 部署。部署前要再確認 live plan sha;目前是 `5f2d9d12`。
- **14:00Z 佇列：**
  - lane 0:`P2_AR_dual_d12_s43` 執行中(1774);
  - lane 1:`P2_RUBLOO_lr1e4_s42` 執行中(1779)。
  - 兩個 B3 bank 都已結束。Phase 2 共 78 項結束,73 PASS、5 FAIL(詳見報告附錄 B)。

## 13. 關機前狀態(2026-12-20 14:25Z = 22:25 台灣)

**遠端獨立運作已實測(14:22Z):**
- crontab 有 controller(每 10 分鐘，需要 ENABLED 旗標)、報告管線(`1,11,…,51`)和 team export。
- controller 的 `state.json` 在 14:17Z 更新，報告管線在 14:01Z 建置。
- 正在跑：1783 AR dual s44、1779 Rubric LOO lr1e4。排隊:1785 AR prop s43、1781 Rubric LOO groupstd。AR dual s43 已結束。
- 磁碟:/shared 用了 11%,/home 用了 83%(剩 31G)。

**wave 25s 尚未部署(獨立審查還沒做):**
- 程式、YAML、測試已提交，見本 commit。新測試 63 個，背景 agent 跑全套是 548 passed、1 個已知失敗(handler list)。我另外重跑 25s+25r 測試，結果見 commit message。
- build／verify-items PASS:bundle manifest `8aaf50e6…`,4 個 item,新 plan `aad83f6748b0`,base plan `5f2d9d12`。dry-run PASS(14:25Z):fake deploy、拒絕重複部署、rollback 都通過；lane 1 的 gate 正確擋住 lane 0 的 fp32 item;既有 68 項的決策不變。審查報告 JSON 的 sha 前綴 `a5f308f149bf`。
- wave 目錄：本機 `tmp/expr4_phase2_wave25s/`,備份在 `<SHARED>/laptop_backup_20261220/w25s_wavedir_20261220T142322Z.tar` 與 `w25s_scratch_20261220T142322Z.tar`(scratch 含 `numaudit/W25S_IMPL_REPORT.md`、`FACTCHECK_REPORT.md`)。
- **接手步驟：**
  1. 重新抓 live,確認 plan sha 還是 `5f2d9d12`。若已改變(例如 controller 寫入)，重抓 live 後重新 build。
  2. 跑 `dryrun.sh 25s`。
  3. 派全新 agent 做獨立審查(T5 範本、6 行 header),寫 `INDEPENDENT_REVIEW_P25S.md`。
  4. ADOPT 才執行 `deploy_p24_from_wsl.sh p25_spec_25s.json <REPORT_SHA256>`。
  5. 寫 deploy record,commit、push。
- **審查必須確認的實作決定**(細節在本機 scratch `numaudit/W25S_IMPL_REPORT.md`,要點如下):
  - own-sample 用 `sample(old=True)`(訓練 rollout 路徑);
  - fp32 修正版只把分解／replay／manual step 改成 fp32,cohort rollout 與 M3 評分維持正式 bf16;
  - fingerprint 規則：以 META 對照各 run 自己的 fingerprint,正式 fingerprint 另由 STATUS 核對；
  - 修改 `phase2_quality_gate.py` 後，排隊中的 25r gate 會記錄新的 `gate_source_sha256`(只記錄、不比對；既有 mode 只新增 dispatch,沒有改)；
  - `run_ext.py` 屬於 CODE_FILES,所有 type 的 code_sha256 都會改變；但 trainer digest 不變，已 PASS 的項目不會重跑。
- **時限：** 要在凍結前拿到 lane 1 的結果，最晚 12/21 約 10:00(台灣)前部署，因為 lane 1 跑完 Rubric LOO(最晚 10:37)才會輪到 25s。

**凍結版報告(12/21 18:00 台灣):**
- 報告管線會在 10:00Z 自動凍結快照，但 Markdown／PDF 報告要開機後由 session 重建：
  1. 把 `assets/` 換成凍結快照；
  2. 更新 PENDING 章節(AR dual/prop、matched LR、v1、Rubric LOO、DDPO b02 s46、25s);
  3. 重跑 `build_report.py`、獨立核對、push。

**GPU 排程上限(台灣時間):**
- lane 0:AR prop s44 最晚 12/21 02:27 → matched LR s42 最晚 07:45 → v1 s42 最晚 12:45 → 各 gate 13:25 → 條件式複驗最晚約 12/22 06:30。
- lane 1:Rubric LOO 最晚 12/21 10:37 → DDPO b02 s46 最晚 11:49。之後就閒置(若 25s 部署，則是 25s 跑完後閒置)。

## 14. 12/21 00:20 台灣(16:20Z):25s 已部署、Phase 3 啟動

- **25s 已部署**(16:07:54Z,plan aad83f67):審查 ADOPT;條件寫在 `expr4/ext/docs/PHASE2_W25S_AMENDMENT_A1.md`;部署紀錄 `notes/expr4_phase2_reviews/DEPLOY_RECORD_P25S.md`。
- **報告**:59d014e 加入 AR dual/prop s43/s44、Rubric LOO 第一臂、六項 fact-check 修正。
- **Phase 3(組員規格,使用者定為新研究最高優先)**:
  - 位置:branch `codex/expr4-phase3`,worktree `expr4_phase3_wt`。
  - 已推送的文件(`expr4/phase3/docs/`):規格、數學檢查、預註冊與修訂 A1、延長設計(不部署)、排程 `SCHEDULE_20261221.md`。
  - 使用者決定:
    - Phase 3 test 排在 v1 之前；目標 12/21 15:40 前完成三組訓練、raw/EMA 比較與 test。
    - 時間不夠時，先完整做完三組公平比較。
    - 延長到 100/200 輪要等 50 輪結果和組員確認。
    - 18:00 凍結後 GPU 繼續跑。
  - 進行中(背景 agent,尚未部署):
    - 訓練程式：移植組員分支並修 F1–F4,加入 Audiobox、校正、raw/EMA、drift、梯度分解、checkpoint 評估 item。
    - Stage 0:在實驗室 CPU 做 corruption 與 M3/Audiobox 評分，本地 4050 只做 parity。
  - 部署流程：獨立審查 → p24 wave(新編號)→ lane 0 依序跑校正後的 S1→S2→S3→test(先 EMA u50 ×3 + B0)→ v1;lane 1 跑校正與 raw/EMA 分析。
- **關機前提**:Phase 3 wave 必須先審查並部署，Stage 0 必須完全在叢集上執行。否則不能說可以關機。

## 15. 12/21 01:20 台灣(17:20Z):Phase 3 wave 26a 已部署(可關機)

- **已部署**:2026-12-20T17:19:08Z。plan `aad83f67` → `58b19d2d569f3605`,bundle `expr4_phase3_w26a_v1`(manifest `717ec596…`),共 23 個 `e4x_P3_*` items。62 個既有 items 決策完全相同。獨立審查 ADOPT,0 blocker。實驗室 CPU 測試 58 passed、1 skipped,全部 rc 0。紀錄在 `codex/expr4-phase3` 分支 `05b6543` 的 `expr4/phase3/reviews/DEPLOY_RECORD_P26A.md`。
- **自動接續**(既有 after10 controller,不需本地 Claude):
  - lane 1:目前的 RUBLOO ts4 → 已排隊的 refdev_unified → P3_CAL → P3_VALREF → RAWEMA(各自等 S2/S3)。
  - lane 0:LR nft6e4 weak(執行中)→ strong → DDPO 4e-5 → P3 S1×3 → S2×3 → S3×3 → TEST_B0 → TEST_R0/R1/R2 → TEST_B123 → ACE-Step v1。
- **預估**:S1 約 05:40 台灣;S2 約 08:20;S3 約 11:20;100-prompt test 約 15:40(12/21);v1 約 20:40。S1 量到每輪秒數後要重算。
- **要盯的審查備註**:
  - N1:S2/S3 只檢查前一階段的 checkpoint,不檢查前一階段是否 PASS。
  - N3:S1 每輪若大於約 3.5 分,S2/S3 會逾時,需要審查過的 `_r2`。
- **剩下的本地依賴**(實驗本身沒有):
  - (a) Stage 0 已完成並 push(gate PASS;`expr4/phase3/docs/offline_report.md`)。正式 calibration 等 P3_CAL 跑完後，用 `run_job.sh aggregate --calibration calibration.json` 套用，不需重新評分。
  - (b) 結果同步 GitHub 與 12/21 18:00 凍結版報告:需要下個 session。
- 100/200-update extensions 未部署,要等 50-update validation 與組員、使用者確認。

## 16. 12/21 09:50 台灣(01:50Z):Phase 3 修復後重新啟動

- 12/20 23:45Z–12/21 01:47Z 兩張 GPU 空轉：原因是 P3_CAL 與 P3_VALREF 在 5070 Ti 載入不到只存在於 5090 主機 /home 的檔案。已改用共享路徑，並在 ws2 補上 HF cache 修復環境。修復批次 wave 26b 已部署(plan `9051bedb`,審查 ADOPT)。retry 1885、1886 皆 PASS,200 段 calibration 音訊直接重用。紀錄在 `codex/expr4-phase3` 分支 `1987bb1` 的 `expr4/phase3/reviews/DEPLOY_RECORD_P26B.md`。
- 01:47Z 起 5090 開始跑 S1:R0_S1 = 1887(執行中),R1_S1 = 1888,R2_S1 隨後。預估:S1 約 11:00 台灣，三組 u25 約 14:00,三組 u50 約 17:30,100-prompt test 約 22:00。實測速度出來後要重算。
- 新增監控:`<EXPR4_ROOT>/ext/phase3_monitor/BLOCKED_REPORT.md`,每 20 分鐘更新一次。
- 待查(Phase 2 完整性):4 個 matched-LR 複驗 gate FAIL,原因是 `_features.npz differs from accepted STATUS`(P2_DDPO_lr3e4、P2_Q4_modern_base_s42、P2_Q4_modern_highstrong_s42)。要查是什麼覆寫了已接受的 features 檔，不可放寬 gate。
- Phase 2 昨晚完成的重點(5090,D100,相對各自 backbone 的 Base):
  - ACE-Step v1 NFT formal s42/s43/s44:ΔM3 +0.75/+0.88/+1.06,ΔFAD −0.77/−1.14/−0.86,GQ 皆 PASS。1.5 上同設定則是 FAD 爆增。
  - v1 NFT c=1 s42/43/44:ΔM3 +0.45/+0.52/+0.70,ΔFAD −0.69/−0.91/−1.00,GQ 為 PASS/FAIL/PASS。
  - matched LR:DDPO 1e-4 與 4e-5 幾乎不動(ΔM3 ≈ +0.01);NFT 6e-4 weak 崩壞(ΔM3 −2.79、ΔFAD +10.6);NFT 6e-4 strong ΔM3 +0.24、ΔFAD +0.64(GQ FAIL)。
  - Rubric LOO:cref1e4 ΔM3 +1.96、ΔFAD +9.85;ts4 ΔM3 +1.00、ΔFAD +6.10,皆 GQ FAIL。
  - 25s 數值稽核三項 PASS。

## 17. 12/21 11:30–12:10 台灣(03:30–04:10Z):48 小時延伸，第一批部署

- **Wave 26d(已部署,03:28:36Z,plan `da6e89fa`):** Phase 3 A4 跨 seed 複現。
  - 範圍:s43、s44 各跑完整 R0/R1/R2 三組(S1→S2→S3,共 50 updates),之後在同一張卡上 test,與共用的 P3_TEST_B0 比較。
  - 5070 Ti 另跑 raw/EMA 分析與各 seed 的統計。
  - 排程:s43 等 seed-42 的 test 鏈結束才開始,s44 等 s43 的 test 結束才開始。
  - 審查 ADOPT。紀錄在 codex/expr4-phase3 的 f23d84d。
- **Wave 26e(已部署,03:54:38Z,plan `32ce2f2e`):** Phase 2 matched-LR 複驗 gate 的相容性 lineage。
  - 背景:三個 gate 因舊 STATUS 沒有登記 `_features.npz` 而 FAIL。新規則只適用這三個名稱，而且 key 必須是不存在(不是 hash 不同)。
  - 接受條件：檔案不晚於 STATUS 寫入，並且要能由它的 VGGish frames 重算出已簽署的 FAD(門檻 1e-4,未修改)。
  - `_r2` 重試的 gate 必須等 s44 三組 test 都結束才開始，不會插隊到 Phase 3 前面。這是第一輪審查 REJECT(B1)後的修正，第二輪 ADOPT。
  - 原 FAIL 紀錄保留。紀錄在 codex/expr4-phase3 的 b1ba8eb。
- **Phase 3 s42 validation(20 prompts;KL/FAD 用 19 首;與同卡 Base 比較):** 三組在 u5–u50 都幾乎沒有離開 Base。
  - |ΔM3| ≤ 0.02、|Δz_AB| ≤ 0.02、|ΔCLAP| ≤ 0.006、|ΔKL| ≤ 0.02、|ΔFAD| ≤ 0.11。
  - LoRA 相對 drift 約 2e-4。
  - R0 依 validation 選到 EMA u30。
  - 結論是近 Base:這組設定(LR 4e-5、c_ref 1、50 updates)在 u50 還沒有可量測的變化，這與 Phase 2 的 DDPO 情況相似。
  - 100/200-update 延長(A1)仍需組員同意，目前 HOLD。
- **仍需授權或實作:**
  - A1 延長、A3 R3 = z_Audiobox:需組員同意。
  - v1 DDPO:尚未實作。
  - v1 ensemble、C 的 regularization 對照、D 的 Rubric 單因素、E 的 adaptive reference V2:都需要新程式、prereg 與審查。

## 18. 2026-12-21 05:30Z:Phase 3 s42 完成;26f/26g 部署;P3E 待組員同意
- **Phase 3 s42:** 正式 100-prompt test 全部 PASS。R0/R1/R2 都接近 Base(|ΔM3| ≤ 0.015);只有 R0 EMA u50 的 GQ 判 PASS,效果 +0.005。結果見 phase3 分支的 `expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md`。s43/s44 複驗(A4)執行中。
- **26f(05:00Z):** 5070 Ti 跑 Rubric 單因素 `P2_RSF_*`(4 個短臂 + smoke,ts39/p8bstd 排在 P3X stats 之後);5090 跑 cross-matched regularization `P2_XM_*`(排在 P3X s44 test 之後)。EMA 臂因審查 blocker 移除:train_variant 不評估 EMA 權重。
- **26g(05:17:38Z):** Adaptive Reference V2(`pi_rl`、`pi_ema_db`),5070 Ti 7 項。gate 修正 A1 在任何結果出來之前完成。Live plan `1c68be13`(381 項)。
- **P3E(延長到 100/200、R3 Audiobox-only、多 seed、raw/EMA、matched update):** 已實作，在 `codex/x-p3ext` 303b0ea。**未部署，等組員同意**(`expr4/phase3/docs/TEAMMATE_NOTICE_P3E_20261221.md`)。另有機械閘 `ext/P3E_CONSENT/consent.json`。注意：26g 改了 `train_variant.py`;如果 P3E fork 的程式碼紀錄比對到它，會刻意拒絕，到時要由 lead 決定 `allow_code_diff`。
- **進行中的支線(未完成，各自的分支已推或會推):** `codex/x-reg`(matched-shape regularization)、`codex/x-v1ddpo`、`codex/x-rubric`(EMA evaluation 留待後續批次)。
- **排程:** phase3 分支 `expr4/phase3/docs/SCHEDULE_48H_20261221.md`。

## 19. 2026-12-21 12:30Z(20:30 台灣):26h–26j 已部署;Phase 3 三 seed 完成;P3E 執行中

- **部署:**

  | Wave | 部署時間(UTC) | 內容 | 審查紀錄 |
  | --- | --- | --- | --- |
  | 26h | 05:57Z | v1 DDPO | |
  | 26i | 06:16Z | REG matched-shape + Rubric port,16 項 | `phase3/reviews/DEPLOY_RECORD_P26I.md` |
  | 26j | 09:53:20Z | Part A:XM/RSF/Rubric 單因素 s43/s44 複驗 22 項(s42 臂 PASS 才跑，無指標條件);P3E 102 項 | `phase3/reviews/DEPLOY_RECORD_P26J.md`,含三份審查:wave ADOPT、P3E 第一版 REJECT → 修正 W26J-1 → delta ADOPT |

  - 26j 部署後 live plan 為 `d19b19a5`,525 項。
- **組員同意 P3E A–E:** 紀錄在 `phase3/docs/P3E_CONSENT_RECORD_20261221.md`;叢集 `<EXPR4_ROOT>/ext/P3E_CONSENT/consent.json`,09:34Z。
- **Phase 3 三 seed(A4 規則)完成:** `phase3/docs/P3_THREE_SEED_RESULTS_20261221.md`,表 `phase3/tables/p3_three_seed_*`。
  - 所有臂三個 seed 都「非劣、無獨立改善」;s42 的 R0 EMA PASS 沒有重現。
  - raw u50 三個 seed 都朝低通方向小幅移動(FAD +0.04–0.06,centroid 下降)。
- **P3E 進度(12:00Z):**
  - 9 個 R0–R2 fork 全 PASS:審查時唯一沒驗的 R1/R2 s43/s44 來源紀錄也沒問題。
  - `GATE_ENT_s42` OPEN;R3 s42/s43 S1–S3 PASS。
- **26f 初步(單 seed、描述性，尚待正式 bootstrap/GQ):** RSF 單加 LR 3e-4 就崩壞。
  - FAD 26.1 vs base 8.5,CLAP 0.059 vs 0.231。
  - approx − LOO_lr1e4 同號(FAD 20.3 vs 11.9)。
  - pooled、c_ref 1e-3 單加無害。
  - ts39/p8bstd 仍在跑。
- **簡報:** 18:00 快照 = `496c7c2`;s44 與三 seed 以「18:00 快照後追加」標示加入，在 `a2e4b93`(phase3 分支)。
- **進行中、尚未部署(預計合併成 26k,每項都要測試 + 獨立審查):**
  1. 26j Part B(AR2 §5 / REG §7 複驗 gate):`codex/w26j-partb-wip`。
  2. 報告管線登錄 26f–26j:`codex/report-26fj`。先在隔離目錄 `<SHARED>/report_registry_test_26fj` 試跑，通過審查後才換 live code。
  3. 盲聽 session 請求的 Phase 3 s42 checkpoint D100 evd(dev set,不碰 TEST):`codex/p3-evd`。lane 0 priority 900,只在沒有其他工作時跑。
- **GPU 儲備(12:00Z,plan 時限加總，實際約 50–70%):**
  - lane 0:無條件 45 項 81 h;另有 gate 條件 20 項 80 h(P3E S4/S5)。
  - lane 1:無條件 49 項 147 h;另有 gate 條件 20 項 34 h。
  - 舊的 blocked 項目(gate 已 FAIL)不計入。
- **入口:** 從本分支轉到 `codex/expr4-phase3`(整合分支，所有 wave 已合併)。部署工具在 `tmp/expr4_phase3_wave26j/phase24_candidate/`。

## 20. 2026-12-21 12:47Z(20:47 台灣):wave 26k 已部署

- **Plan:** `d19b19a5` → `fa4c2a84`,542 項。Bundle `expr4_phase3_w26k_v1`(manifest `8db39583`)。紀錄:`phase3/reviews/DEPLOY_RECORD_P26K.md`。
- **內容:**
  - REG §7 複驗 gate(lane 0,204–205)→ 8 個 s43/s44 複驗(206–213)。
  - AR2 §5 複驗 gate(lane 1,214–215)→ 4 個複驗(216–219)。
  - `P3D_EVD_s42`:Phase 3 s42 R0–R2 EMA/raw u50 的 D100 dev evd。lane 0、priority 900;同時是盲聽 session 的請求 R1。
- **審查:** Part B 程式審查 ADOPT、wave 審查 ADOPT。
- **gate 結束後要做的事:** 確認 `D100_GATE.json` / `AR2_GATE.json` 存在。沒有這個檔的 FAIL 是當掉，不是「沒有重現」;要另做 `_r2`(經審查)。
- **報告管線擴充(26f–26j 表):** `codex/report-26fj` 1e675f2,試建置 Slurm 2041 成功，既有表/圖逐 byte 相同。獨立審查中，**尚未安裝**。安裝步驟在 `tmp/report_registry_26fj/CHANGE_NOTES.md`(本機)。
- **公開 repo 衛生:** 兩份審查報告曾含叢集帳號路徑，已補 commit 遮掉(c57b346)。歷史中仍有，要清除需 force push(待使用者決定)。

## 21. 2026-12-21 13:35Z(21:35 台灣):26l 部署、報告管線擴充上線、Phase 3 規格核對

- **26l(13:22:17Z):** plan `c5e36596`,551 項。
  - 內容:LR 3e-4 + c_ref 1 / 1e-2、LR 2e-4,每臂 s42–s44,lane 1、priority 238–246,約 7.5 h,無條件執行。
  - 審查 ADOPT;分析規則以修正案 W26L-1 為準(13:30Z 寫成，早於任何 26l 結果)。
  - 紀錄:`phase3/reviews/DEPLOY_RECORD_P26L.md`。
- **報告管線 26f–26j 擴充(13:18Z 安裝):**
  - 審查 ADOPT after fixes;既有表/圖逐 byte 相同;build 2045 成功。
  - 新表:`rsf_single_factor`、`xm_cross_matched`、`ar2`、`reg_shape`、`rubric_port`、`w26j_replication`。
  - live code 備份在 `<SHARED>/expr4_report_auto/code.bak.20261221T131826Z`;rollback 步驟見 `ext/report_pipeline/reviews/CHANGE_NOTES.md`。
  - 26f 的 cause 規則只列條件，不貼原因標籤。
- **Phase 3 規格核對:** `phase3/docs/P3_SPEC_STATUS_AUDIT_20261221.md`。
  - GPU 工作全部完成。
  - 標準化表 01/03–06、圖 03–08、`final_report.md` 由分支 `codex/p3-deliverables` 產生中。
  - 真人評測尚未開始。
- **盲聽音檔 `P3D_EVD_s42`:** priority 900,預估 12/23 晚–12/25 才會跑。部署工具不能改既有項目的 priority,要提前需使用者決定。

## 22. 2026-12-21 14:30Z (22:30 Taiwan): P3D moved up (26m), Phase 3 deliverables, GitHub main integration

- **26m (13:40:04Z):** a reviewed priority-only wave.
  - `e4x_P3D_EVD_s42` priority 900 → 10; plan `afd14a24`; 551 items.
  - p24.py gained `priority_set`; refused once the item has a trace.
  - Record: `phase3/reviews/DEPLOY_RECORD_P26M.md`.
  - P3D started at about 14:22Z as Slurm 2046, right after P3E_R2_s42_S4. Nothing was interrupted.
- **New scheduling rule (user, 12/21):** schedule by overall completion time and the dependency graph, not by GPU utilization. Short jobs with a human dependency downstream (listening audio and similar) go first.
- **Website handoff:** tooling is in `final_project/deliverables_20261221/pair1_work/p3d_multi_reward/` (`collect_p3d.py`, `fetch_p3d.sh --collect`).
  - The fifth model is R1 EMA u50 only, on 12 public dev prompts.
  - The manifest has per-clip WAV sha256, the paired X01 Base sha256, and the generation settings.
  - The listening session has the fallback command and confirmed it does not use `expr4/blind_test.py`.
- **Phase 3 deliverables (merge 2414fa3):**
  - Tables 01–07 (table07 is a pending header), figures 03–08, `final_report.md`, and cross-checks (table05 = stats JSON on 720/720).
  - Copied to `final_project/research_data_20261221/phase3/`.
- **Test fix:** `test_v1_ddpo` `later` gains `P2_RSL_` (8833555). It was failing since 26l.
- **GitHub main:** `origin/main` fast-forwarded `a8f5284 → ea649bc` (P3 8833555 + `INTEGRATION_NOTES_20261221.md`). No force push, no branch deleted.
  - Independent review: ADOPT (`phase3/reviews/INDEPENDENT_REVIEW_MAIN_20261221.md`).
  - Not merged into main: the teammate's `feat/nft-rubric-alignment` and our `codex/expr4-phase2`.
  - PR #1 now shows as merged.
  - Residual risk: history still contains the old account path (cannot be removed without a force push).
- **Next:**
  1. P3D PASS → `fetch_p3d.sh --collect --primary-only` → verify → notify the listening session.
  2. Keep running 26l, P3E and REG/AR2 gates per the existing rules.
  3. Phase 3 human evaluation is still missing (fig09/table07).

### 22a. 2026-12-21 14:55Z: P3D delivered to the listening session

- `P3D_EVD_s42` PASS: Slurm 2046, started about 14:22Z, ended 14:39:38Z. The controller recorded it at 14:48Z.
- `fetch_p3d.sh --collect` re-verified all 72 WAVs: 12 in the fifth model, R1 EMA u50 (ckpt 029a1e5f…), and 60 optional controls.
  - Local copy: `final_project/deliverables_20261221/pair1_work/p3d_multi_reward/P3D_EVD_s42_delivery/`. That folder is git-excluded; the audio is not committed.
  - Remote copy: `<EXPR4_ROOT>/ext/P3D_EVD_s42_delivery/`.
  - SHA256SUMS: 5d6f7f65….
- On the 12 site prompts, M3 is −0.8838 vs Base −0.8835 (Δ −0.0003, 4/12 up). This is descriptive only.
- The listening session was notified and adds R1 as a new K=5 version, kept separate from the K=4 data.

## 23. 2026-12-21 18:10Z (12/22 02:10 Taiwan): full research inventory (read-only)

- **Deliverables:** `notes/final_inventory_20261222/` (commit af7afdd). Cluster copy: `<SHARED>/expr4_handoff/inventory_20261222/` (md5 of the tarball checked on both ends).
  - `COMPLETE_RESEARCH_REPORT.md`: the whole project 11/28 → 12/22. §0.4 lists the review corrections that override the chapter text.
  - `FINAL_RESULTS_SUMMARY.md`: comparable-model tables G1–G5 and answers Q1–Q7.
  - `GPU_STATUS_AND_ETA.md`: snapshot 17:07Z, simulated ETAs. All deployed work ends 12/23 13:49 Taiwan (point estimate; range 06:06 – 12/24 05:03).
  - `RESEARCH_CONVERGENCE_PLAN.md`: 24/48/72 h plan and the decisions left to the user.
  - `ALL_EXPERIMENTS.csv`: 454 rows.
- **Nothing on the cluster was changed** (no HOLD, no priority change, no new plan item).
- **Independent review:** 27 findings (4 high), all fixed before the commit (`review/REVIEW_FINDINGS.md`). The fixes themselves were not re-reviewed.
- **Decisions waiting on the user** (plan §6). The time-critical ones must be made **before P3E s42/s43 test unblinds (point estimate 12/22 17:39 Taiwan)**:
  1. Add s45/s46 for R1 or not.
  2. Headline checkpoint: EMA u200 (preregistered primary, the default) or raw u200 (a declared deviation).
- **Next for whoever continues:**
  1. After P3E S4/S5 validation for s43/s44, apply plan §1.
  2. After each seed's test items all end, rebuild the Phase 3 tables (the report pipeline does not include P3E).
  3. Freeze the listening data (pair1 / pick1 / pick2) as PRELIMINARY.

## 24. 2026-12-22 01:00Z (09:00 Taiwan): convergence decisions, three-layer criteria, third GPU (in progress)

- **User decisions (12/22):**
  - No R1 s45/s46.
  - P3E R0–R3 × s42–s44 × u200 as preregistered; EMA primary, raw secondary.
  - V1C: independent confirmation of the finished v1 NFT checkpoints on the frozen test100, on the third GPU, no retraining.
  - Reuse existing listening audio; generate only P3E R1 u200 (P3EL).
  - Keep v1 DDPO / XM / Rubric-LoRA and their gates.
  - No new AR / RSF / RSL directions or sweeps.
  - Test results never pick a checkpoint or add a seed.
- **Report revision:** commit 2a84be4 (pushed).
  - Report §0.5 has the three layers: reward ≠ success; A = GQ PASS, with CLAP-only marked A(CLAP) because CLAP shares the M3 encoder; B = non-inferior, and NONINF ≠ improvement; C = human, per the pair1 preregistered Holm rule.
  - Report §0.6 records the decisions above. Plan V2 is in `RESEARCH_CONVERGENCE_PLAN.md`.
  - Independent review `review/REVIEW_CRITERIA_20261222.md` came back ADOPT WITH FIXES, and the fixes were applied.
- **Third GPU (ws3, 5070 Ti, lane 2), wave 27a: NOT deployed at the time of writing.**
  - Slurm on this cluster does not enforce `--mem` (no cgroup memory limit).
  - The wave adds a per-job software watchdog: tree RSS sampled every 0.5 s (warning at 14 GiB, own job stopped at 16 GiB), GPU memory ≥ 85 % stops the own job, node MemAvailable < 6 GiB stops it. No retry.
  - Items: P3EL first (after `P3E_R1_s42_S5`), then V1C. Prereg `expr4/phase3/docs/V1C_PREREG.md` must be committed before the jobs start.
  - Build: branch `codex/w27-ws3`, tools in `tmp/expr4_phase3_wave27a/`.
  - If this section is not followed by a deploy record, the wave was not deployed. In that case ws3 stays idle and lanes 0/1 are unaffected.
- **Lanes 0/1** (08:31 Taiwan snapshot): P3E test results all in by 12/23 00:41 (range 12/22 21:27 – 12/23 09:24). Lane 0 ends 12/23 15:10, lane 1 ends 12/23 02:56.

## 25. 2026-12-22 12:30Z (20:30 Taiwan): waves 27a/27b/28 deployed; V1C test100; math, CPU and paper tracks

- **Deployed and running unattended on the lab controller** (survives laptop shutdown):
  - 27a 05:36:49Z, 27b 07:04:09Z (`expr4/phase3/reviews/wave27/`);
  - **28 11:57:51Z**, plan `02d82489…`: ACE-Step 1.5 SFT (original NFT, R0, R1, DDPO, R2 × s42–44), F1 Base MEANO, F2 SFT MEANO, F3/F4 v1 R0/R1 with the P3E recipe, same-card checks, MATRIX reports, listening audio. Record: `expr4/phase3/reviews/wave28/DEPLOY_RECORD_P28.md`. Review rev 1 REJECT (R0 would have been tested at u50), rev 2 ADOPT.
  - **ETA (TW):** main lane-0 work ends 12/23 08:44; SFT core 12/24 04:52; F1/F2 12/24 07:13/09:50; F3/F4 12/25 02:39; SFT R2 12/25 09:19; end of wave 28 12/25 09:57 (03:46–19:18). XM/REG/RUB fillers (900+) run after the wave-28 trainings.
  - **Operator watch items:** a barrier item ending REVIEW stalls all wave-28 trainings; a partner FAIL after u100 means R0/R1 tested at different updates (not flagged by the stats); V1_SMK_p3 and BASE_SMK_mo are first real runs of their paths.
- **V1C formal test100 (result in `notes/v1c_result_20261222/`):** the v1 dev-set A (3/3) is **not confirmed** on test100: 0/6 GQ PASS, CLAP lower bound below −0.01 in 6/6, KL upper bound above +0.05 in 5/6. M3/CE/PQ rise (reward layer only). v1 also darkens: centroid −823 to −1041 Hz (original NFT), −488 to −709 Hz (c=1). c=1 improves FAD on s42/s43.
- **Math track (`notes/math_analysis_20261222/`, two independent review rounds per phase):**
  - Phase 1 overclaims withdrawn: P0-B KL is a hypothesis; the s42 dose ray is descriptive; the M4 γ≳100 claim is gone.
  - Phase 2: the measured DDPO/NFT drift gap is 6.9× [2.5, 19.1] (log-Welch, 3 seeds; R04 sensitivity only). The Phase 1 M1-D mechanism (isotropic KL pull k = 26.9) is refuted by checkpoint data. Real AdamW state shows 40–43 % of 1.5 DDPO coordinates eps-limited (v1 DDPO 50–58 %, NFT ≤ 4.3 %); the no-fit L3b model matches DDPO d²/d_n² to a few percent. This eps account is post hoc.
  - **XM preregistration pushed before any XM result** (`XM_EPS_PREREG.md`, commit 2fab3da, on GitHub 11:41Z; XM dirs checked absent 11:31Z). Score XM against it when XM finishes; do not edit it.
  - V1D predictions are labelled 非乾淨預註冊.
- **CPU track (`notes/cpu_analysis_20261222/`):** P0-A on D100 done (M3 inverted-U in low-pass cutoff, lp6000 argmax; Audiobox penalizes the same filter; M3 also prefers quieter, darker, less compressed audio). NFT arms move in 14/14 displacement features (darker, louder, compressed, fade gone, lower diversity); ΔFAD tracks loudness/crest/HF, not ΔM3. test100 P0-A replication (CPU job t6) and a t7 refresh are still running on ws3 via a login-node watcher; outputs in `<SHARED>/expr4_cpu/out/`.
- **Paper:** `notes/paper_20261222/PAPER_CORE_CONTRIBUTIONS.md` v3 (two review rounds).
- **Not yet done:** wave 29 method pilots (Lagrangian spectral constraint etc.; budget 3.6 GPU-h certain + 8.4 conditional, placed after deployed work; prereg endpoints in MATH_RESULTS Q3). Local listening audio for new arms when it exists. The old commit f6170e0 still contains a local path (scrubbing needs a force push; not done).

## 26. 2026-12-22 15:00Z (23:00 Taiwan): wave 29 deployed; epsilon-mechanism directive (durable state for a session break)

- **Live (14:55Z):** plan `320a43de…` (waves 28 + 29), SHA256SUMS OK, no HOLD, cron running. Everything deployed runs unattended. No Claude session is needed for the controller.
  - Wave 29 (`expr4/phase3/reviews/wave29/DEPLOY_RECORD_P29.md`): 30 lane-1 items behind the core barrier, 0 delay to existing items. Prereg `W29_PILOT_PREREG.md` + `W29_PILOT_PREREG_AMENDMENT_1.md` (committed 14:04Z, before any wave-29 job).
  - V1E test100 (`notes/v1e_result_20261222/`): v1 Mean Ensemble 1/3 GQ PASS vs Base. Against single-reward NFT, FAD is better and darkening is smaller in 3/3 seeds (CIs exclude 0), but GQ fails on KL.
- **User directive (12/22 ~23:00 TW), verbatim intent:**
  - Keep the schedule; no larger training matrix.
  - Priority is the AdamW-epsilon / reward-hacking mechanism:
    1. offline eps sensitivity from checkpoint optimizer state;
    2. a unified model (eps, SNR, KL, timestep weighting, drift);
    3. why the eps-dominated DDPO coordinates sit in cross-attn v/k LoRA-A, and their output effect;
    4. low-cost JVP / VJP / finite differences for parameter drift → output drift;
    5. score XM against the pushed prereg (`notes/math_analysis_20261222/XM_EPS_PREREG.md`, 2fab3da) with no threshold change; only if indecisive, design a minimal eps × KL control (prereg + review + cost, queued after existing work);
    6. NFT multi-dimensional degradation (loudness / compression opposite to M3's preference: generator Jacobian, parameter sharing or optimization dynamics);
    7. wave 29 must test hack displacement (built in: flags + H_disp + amendment A3);
    8. an **automatic** check that R0/R1/R2 at different update counts are never treated as formal pairs;
    9. test100 CPU analysis is descriptive / diagnostic only, never for tuning, selection or gate design;
    10. lab CPU first; new GPU work needs necessity, prereg, independent review, cost, and goes after existing work.
  - Prepare for usage limits: durable handoff, push, remote auto-collection.
- **How to resume if this session ends:** read this section, then `git log codex/expr4-phase3`. The tracks being started now (math eps analysis, automatic pairing audit + XM scorer on the lab, CPU NFT-degradation analysis + test100 isolation audit) record their status in their own notes folders and commits. Anything not pushed is not done.

## 27. 2026-12-23 02:15Z (10:15 Taiwan): four lanes, XM verdict, P3E and W28B results, SFT guard bug, report

- **Live (02:11Z):** controller cron running, no HOLD. 5090: `SFT_R1_s42` training, `SFT_NFT_s43` queued behind it. ws2: `W29_EV_*` chain. ws3 and ws4 idle. Everything deployed runs without a Claude session. Estimated end of the 5090 queue: 12/25 early morning to noon Taiwan time.
- **Machines:**
  - Lanes: 0 = 5090, 1 = ws2, 2 = ws3, 3 = ws4. Slurm does not enforce memory; the watchdog launcher is a software guard, not a cgroup limit. ws3 and ws4 have only 27 GB of RAM.
  - **ws4 was given to the user for their own tasks (12/23). Do not queue anything on lane 3** unless the user says so. The user may also run short jobs on ws3. Never touch jobs that are not ours.
  - ws3 waits for 5090 trainings: its 28 remaining items are tests and listening audio of those checkpoints.
- **SFT stays on the 5090.** `expr4/phase3/docs/SFT_PREREG.md` fixes the training hardware. Moving the nine reruns needs an explicit user decision, a pushed deviation file, a MEANO memory smoke, and all-or-none per seed. The question was asked and answered; do not ask again.
- **SFT guard bug: fixed and deployed 2026-12-23T02:22:48Z** (wave 28fixb, codex/w28-sft 6745d01, plan 626142e6; see section 28).
  - `SFT_NFT_s42`, `SFT_NFT_s43`, `SFT_TEST_NFT_s42` and `CARD_TEST_B12` keep their FAIL records from the old guard. Reruns carry the suffix `_r2`; the card statistics to cite are `CARDFIX_STATS`.
- **Results** (P3E, the card check and W28B use frozen test100; XM and the math work do not):
  - **XM (prereg 2fab3da, 2-of-3 rule): H_KL_SUPPORTED** (s42 and s44; s43 UNCLASSIFIED). `notes/math_analysis_20261222/XM_EPS_VERDICT.md` on codex/math-analysis (0ab7152). The XM NFT arm is written up (5449d79, descriptive only).
  - Math Phase 3 (f2ef300): the claim "at most 4 % left for KL" is **retracted**. About 25 % of the squared-length shortfall is unexplained.
  - **P3E, 200 updates, 3 seeds:** EMA (primary) keeps the bounds in 9 of 12 runs, 8 NONINF and 1 PASS (R2 s44, not replicated). Raw (secondary) keeps them in 1 of 12. The FAD estimate is worse than Base in all 24. NONINF is not an improvement.
  - Card check (s42, R0 and R1 EMA): NONINF on both the 5090 and the 5070 Ti. R1's lower M3 vs R0 appears on the 5090 only.
  - **W28B, 1.5 Base, 3 seeds on the 5090:** NFT damage in CLAP, FAD, KL-PaSST and centroid replicates. NFT's M3 gain is not "replicated" by the rule, because the s42 CI includes 0. DDPO fails the gate in 3 of 3 on the CLAP lower bound. NFT with c_ref = 1 (s42) also fails.
- **Report (due 12/29; data freeze 12/27; review 12/28):**
  - `notes/final_report_20261229/ismir/` (78b9e98). Public copy: `report_ismir_anon.tex`. The version with names exists only on the user's PC and is git-ignored, because **this repository is public: never commit names or student IDs.**
  - `NUMBERS_SOURCE.md` maps 355 printed values to their files. Regenerate it with `tools/make_numbers_source.py` after any change, then `tools/make_anon.py`.
  - An independent re-check found every number correct and 12 wording or layout points; all 12 are applied. The page count was checked with a mock of the ISMIR style, not in Overleaf.
- **Other branches:** codex/w30i-ws4 1d4a4aa (fourth lane and the XM move), codex/auto-checks 3ae27ae (pairing audit, running on the lab; stop with `expr4_auto.sh stop`), codex/w28-sft 6745d01, codex/math-analysis 5449d79, codex/cpu-analysis 458a899.

## 28. 2026-12-23 04:00Z (12:00 Taiwan): wave 29 closed, SFT reruns training, report updated

- **Live (03:57Z):** controller cron running, no HOLD. 5090: `SFT_NFT_s42_r2` at round 122 of 200, past the point where the old guard stopped it (VRAM 8.0 GB, RSS 5.4 GB); `SFT_NFT_s43_r2` queued. ws3: SFT tests and listening audio of finished checkpoints (`SFT_TEST_R0_s42` PASS). ws2: only the cancelled wave-29 replication items are left. ws4: the user's own job. The evaluation stage of the first rerun had not been reached yet.
  - The `_r2` suffix is only in the plan and the result records (`results/e4x_SFT_NFT_s42_r2.json`). The output folder is still `ext/SFT_NFT_s42/`, and its `run_ext.log` keeps the old failure lines at the top.
- **Wave 29 is closed: both pilots FAIL the preregistered seed-42 gate.** D100, 1.5 Base, original NFT at c_ref = 0.3, 200 updates, 5070 Ti. Files: `notes/final_report_20261229/ismir/data/w29/`.
  - Lagrangian centroid constraint (LAG): dM3 +0.371 against +0.607 for the control; centroid -34 Hz against -470 Hz. Fails only Audiobox CU non-inferiority. Displacement hypothesis not supported.
  - Feature-orthogonalized advantage (FOA): dM3 +0.291; centroid +204 Hz (overshoot stop). Also fails KL-PaSST and Audiobox CU. Displacement hypothesis supported (loudness and end fade per unit of M3).
  - At matched M3 neither has lower FAD than the control (point estimates). No displacement flag was raised.
  - How to read it: single-seed negative evidence ("not supported"), not a refutation. The seed-43/44 items `W29_*_s43/s44` show FAIL "requires_pass" because the gate cancelled them. That is the planned outcome, not a bug. Do not rerun them.
- **Probe (`W29_PROBE`, measurement only):** DDPO's velocity drift is 16.9 times the mean of five random LoRA displacements with the same per-tensor norms (8 prompts, seed 42). DDPO's displacement therefore lies in output-sensitive directions. This alone does not separate the two KL hypotheses.
- **`CARDFIX_STATS` (test100, 5070 Ti, seed 42):** DDPO and original NFT fail on both cards; R0 and R1 EMA are NONINF on both. NFT's M3 CI includes 0 on the 5090 and just excludes it on the 5070 Ti.
- **XM NFT arm (D100, 5070 Ti, descriptive):** c_ref = 4.4e-3 fails the bounds in 3 of 3 seeds.
- **Report:** these results are in `report_ismir.tex` / `report_ismir_anon.tex` (six pages with references, plus the appendix). `NUMBERS_SOURCE.md` maps 381 printed values. Still PENDING: SFT, W28B MEANO, the listening study.
- **Next, in order:** fill the PENDING cells as records arrive; install the B' registry change in the report pipeline on the cluster (XM Base = the 5070 Ti one); independent review of the CPU commit 458a899 (the report uses its K1, K3 and K13 numbers); merge the branches. Data freeze 12/27, review 12/28, submit 12/29. No new training waves.
- **Report check (12/23):** a fresh-context reader compared the new passages with the JSON sources. No wrong number; twelve wording and disclosure defects, all fixed (pilots labelled as development-set, "stopped the darkening" removed, displacement stated per unit of M3, probe labelled measurement only, M3 added for c_ref 4.4e-3, pilot margins stated as relative to the control). Number checker: 385 rows. The pilots' Base clips have the same SHA-256 as the 5070 Ti Base used for the XM NFT arm (100 of 100). The tex shortens `\textfloatsep` and `\dbltextfloatsep` so that text plus references end on page 6; without those two lines the references run about 8 lines over.

## 29. 2026-12-23 08:00Z (16:00 Taiwan): SFT training half done, XM card fix, CPU number check

- **SFT training: 5 of 12 core runs PASS** (NFT s42 and s43, R0 s42 and s43, R1 s42; plus the calibration and smokes) and R1 s43 is running (round 42 of 200 at 07:48Z). The post-training evaluation stage, which had never run before, works. Tests on ws3 follow the trainings; the formal comparison is `SFT_STATS_CORE` only. Do not quote single SFT test files before it.
- **Measured run times:** R0 and R1 about 140 min each, NFT 38 min, a test item 4 to 7 min. Order on the 5090: R1 s43, NFT s44, R0 s44, R1 s44, DDPO x3, BASE_MEANO x3, W28B_TEST_MEANO x3, SFT_MEANO x3, V1 R0/R1 x6, SFT_R2 x3. ws3 is idle between trainings by design: its tests wait for the 5090.
- **SFT NFT s42 diverged in training (a result, not a fault).** Reference deviation rises from 0.012 (rounds 101-125) to 1.45 (rounds 176-200, max 3.21) and the batch reward falls from 0.01 to -0.89; no skipped update, no NaN. SFT NFT s43 does not (0.043, max 0.245). The five Base-initialised seed-42 runs of the same recipe (two card types) do the same later: only in rounds 176-200 (mean 0.22 to 0.40, max 1.23 to 1.68). One run per start point, so "earlier from the SFT start" is a description for seed 42 only. Keep the seed; do not rerun or replace it.
- **Report pipeline, XM comparison:** the XM arms ran on 5070 Ti GPUs (amendments 1 and 1b, before any XM record). The pipeline now uses the Base of each arm's own node and reports "XM - formal" raw and as a difference in differences. No number in the paper changes: its XM NFT table already used the own-node Base.
- **Report pipeline, live version since 08:24Z:** the DiD rows, the s42 sensitivity comparison (A3.3(iii)) and the bounds with the A5 rule are in the tables. Two independent reviews: ADOPT. The live build 20261223T082745Z has no stage error and its `stats.json` is byte-identical to the reviewed test build. Details, shas and rollback copies: `expr4/ext/report_pipeline/reviews/CHANGE_NOTES.md`. After any code change read the "stage errors" line: a build can end "success" with pending contrasts.
- **XM NFT s42 is `card-sensitive` on FAD and KL-PaSST** (pre-registered label). It does not show that the card is the cause: the three other formal NFT s42 runs on the 5090 also give the opposite sign. Never quote XM - formal as a method effect without the A5 rule.
- **CPU analysis:** branch `codex/cpu-analysis` (458a899) is merged here. A separate check of the paper's CPU-based numbers found no mismatch in any number it could recompute; not checked: the test100 centroids of DDPO and NFT s43/s44 and the numbers that do not come from the CPU analysis.
- **Paper:** 8 pages, main text and references within 6; the appendix starts on page 7. PENDING cells left: SFT, W28B MEANO, listening study. Contact emails and individual contributions are for the team to fill.

## 30. 2026-12-23 10:45Z (18:45 Taiwan): shuffled-reward control deployed (wave 31)

- **What:** three NFT runs on ws2 (lane 1), `SHUF_NFT_s42/s43/s44`. They repeat the finished `P2_RSF_base_s42/s43/s44`, except that the four M3 scores of each round are handed out in a random order. Question: does the quality loss need an informative reward? Approved by the project owner on 2026-12-23 for exactly this scope.
- **Rules:** `expr4/ext/docs/SHUFFLE_CONTROL_PREREG.md`, with amendment 1 (how to read the update size), pushed before any of the runs started. Labels: REWARD, TRAINING, BOTH, UNRESOLVED, with the suffix M3_ROSE. No further seeds, updates, modes or metrics after the results are read, and no test100 evaluation of these runs.
- **Deployment:** 10:35:18Z, bundle `expr4_w31_v1` (manifest fdc0f5bd, 1027 files), plan 6d14ff27, 697 existing items unchanged. Independent review: ADOPT (`expr4/phase3/reviews/wave31/`). The deployed `expr4` tree is the one in commit baf1d40; d8cd1d8 changes only the analysis script, its test and the preregistration. Rollback: `<CTRL>/after10/rollback-phase24-31-20261223T103518Z.sh`.
- **Started:** `SHUF_NFT_s42` is running on ws2 since about 10:37Z; at 10:41Z it had logged 24 rounds and the card used 10.4 GB. `SHUF_NFT_s43` is queued. Expected about 27 min and 10.9 GB per run, measured on the three finished runs.
- **Analysis runs by itself:** a waiter on the 5090 host starts the preregistered script on CPU when all three controller records exist and writes `<SHARED>/expr4_shuffle_analysis/result.json` (log: `waiter.log`). It gives up after 12 h and does not survive a reboot. By hand: `run.sh now <SHARED>/expr4_shuffle_analysis/result.json`. To stop it, create a file `STOP` in that folder. `selftest.json` there holds only the known runs.
- **Tests:** on the lab CPU with the deployed code, `test_reward_shuffle` 11 passed, `test_rubric_port` 52, `test_reg_match` 21, `test_ext_train_variant` 14 passed and 1 skipped (no recorded reference for that torch version). These tests need `GCCA_ROOT`; without it most of them are skipped.
- **Seeds 43 and 44 of the wave 29 pilots (LAG, FOA):** approved by the project owner at 11:20Z on 2026-12-23, see section 31.

## 31. 2026-12-23 12:30Z (20:30 Taiwan): control result REWARD; exploratory LAG/FOA seeds deployed (wave 32)

**Permuted-reward control (wave 31), finished, label REWARD.** Data: `notes/final_report_20261229/ismir/data/shuffle/shuffle_result.json`.

| | s42 | s43 | s44 |
|---|---|---|---|
| FAD, true - permuted scores | +2.29 [+1.18, +3.20] | +2.68 [+1.40, +3.69] | +1.58 [+0.70, +2.44] |
| FAD, permuted - Base | -0.55 | -0.07 | -0.68 |
| Displacement, permuted / true | 0.74 | 0.51 | 0.87 |

- Allowed claim: the FAD loss of original NFT needs an informative reward (125 updates, D100, this recipe). All three displacement ratios are below 0.9, so the control does not separate the direction of the update from its size. "Not supported" is not zero.
- The end of the clips became louder than Base in all three permuted runs (+0.020, +0.003, +0.114; supported by the rule), so the end-level shift must not be attributed to M3. At seed 44 the permuted run also shows M3 +0.138 and crest -0.66 dB; its used and true scores correlated at +0.048 by chance.
- An independent check of the report text found no wrong number; its wording corrections are applied.
- Closed: no further seeds, metrics, modes or test100 runs for this control.

**Wave 32 (LAG and FOA, seeds 43 and 44).**

- **Rules:** `expr4/phase3/docs/W29_PILOT_PREREG_AMENDMENT_2.md`, pushed in 9c26580 before the first job. The s42 gates failed, so the runs are exploratory: never "replicated", never "passed". The amendment lists what each sentence must name (failed bounds, fired stop rules, displacement).
- **Placement:** seed 43 on ws2 (lane 1), seed 44 on ws3 (lane 2) with its own Base evaluation. 19 items, priorities 971 to 980, below every SFT, v1 and MATRIX item. ws4 and the 5090 order are unchanged.
- **Deployment:** 12:16:24Z, bundle `expr4_w32_v1` (manifest 3c4edd5e, 1050 files), plan 166cfb0a, 700 existing items unchanged. Independent review: ADOPT (`expr4/phase3/reviews/wave32/`). The bundle holds the versions from before the review of the amendment and of four test files; no run executes or hashes them. Rollback: `<CTRL>/after10/rollback-phase24-32-20261223T121624Z.sh`.
- **Started:** `W32_BASEF_s43` (ws2) and `W32_EV_BASE_ws3` (ws3) at about 12:17Z; at 12:21Z both cards used about 7.3 GB.
- **Finished** at 15:31Z; results and wording are in section 32.

**Report:** control paragraph, appendix table and further details added; the FOA pilot now carries the required wording "spectral improvement by displacement". Main text and references still end on page 6. `tools/make_numbers_source.py` checks the new numbers.

**REG and Rubric full pilot (21 items, lane 0, priorities 930 to 963): no hold, on purpose.** The project owner postponed them on 2026-12-22 at 03:17Z (hold, wave 27h) and at 04:24Z asked for the lab GPUs not to sit idle; reviewed waves 27r and 27b released the holds and kept the lowest priorities. Later instructions of the same day kept the schedule and counted on the REG results. They therefore start by themselves on the 5090 once every higher-priority lane-0 item is done or waiting (expected on the morning of 12/25). They are not needed for the report.

## 32. 2026-12-23 15:40Z (23:40 Taiwan): LAG/FOA seeds 43 and 44 read; three mechanism experiments approved (wave 33)

**LAG and FOA, seeds 43 and 44 (wave 32), finished.** Data: `notes/final_report_20261229/ismir/data/w29/w32_gate_*.json`. Verdicts by the fixed rules: `tools/w32_exploratory.py` (same folder tree).

| Gate | s42 (preregistered) | s43 (exploratory) | s44 (exploratory) |
|---|---|---|---|
| LAG | FAIL: Audiobox CU | PASS | FAIL: KL-PaSST, Audiobox CU |
| FOA | FAIL: overshoot, KL-PaSST, Audiobox CU | FAIL: Audiobox CU | FAIL: KL-PaSST |

- R1, R2 and R3 are met for both pilots: at every seed the darkening is reduced and M3 still rises (41 to 77 % of the control's gain).
- Allowed sentence: "in an exploratory three-seed check, both reduced the darkening while M3 still rose", always with the failed checks, the seed-42 overshoot of FOA (centroid 1.12 times Base) and displacement (supported for FOA at s42 and s43, not for LAG).
- Not allowed: "replicated", "solves", "no quality loss", any claim that one pilot is better than the other, any p-value over three seeds. Closed: no further seeds, arms, metrics or test100 runs.
- The report text, the appendix table (label `tab:w32`) and the number checks are updated; main text and references end on page 6.

**Wave 33, approved by the project owner on 2026-12-23 at about 15:11Z. Scope is exactly this:**

- **G2** (no training): decode with the LoRA switched on only in part of the noise range, 8 conditions, three finished checkpoints, D100.  (Later extended to 9 conditions, see section 33.)
- **E1** (seed 42 only): NFT with the update restricted to low or high noise. It runs only if G2 meets the condition fixed in the specification.
- **E2b** (seeds 42, 43, 44): the wave 29 control recipe with the reward head M3 replaced by M0. It is deployed only after the prediction file is timestamped.
- ws2 and ws3 only, lowest priority, independent review before deployment. Not needed for the 12/29 report.
- **Not approved:** E1 at seeds 43 and 44, a second reward head for E2b, E2c, G1, the 5090, ws4, test100, and downloading the official TuneJury checkpoint.
- The specification (`GPU_SPEC.md`) and the analysis scripts belong to the reward-hacking conversation. Version 2.2 is being frozen: it changes decision rules only, not the G2 conditions, checkpoints or clip count. The E1 go/no-go rule will come as a numpy-only `g2_analyze.py` with a pinned sha256; do not freeze the older rule in `ext/w33.py`.
- Deploy in three parts, each with its own independent review: 33a = G2; 33c = the E1 gate and E1 (after `g2_analyze.py` is frozen); 33b = E2b (after the prediction file is timestamped).
- The code is on branch `codex/w33-mechanism` (being written and tested; nothing of wave 33 is deployed at the time of this entry). Deployment status goes below this line.

## 33. 2026-12-24 01:05Z (09:05 Taiwan): wave 28 SFT and mean-ensemble results read; G2 scope change

**Machine note.** Between 02:31 and 06:48 Taiwan time the local PC was restarted 18 times by Windows Update. This stopped local background work only; cluster jobs were not affected. Anything that has to finish overnight must run on the cluster, not on the PC.

**Wave 28, finished and PASS in the controller:** all 1.5 SFT runs except R2, `W28B_*_MEANO` and `MATRIX_core`. Data copied to `notes/final_report_20261229/ismir/data/w28b/` (`sft_stats_core.json`, `sft_stats_meano.json`, `stats_meano.json`; same hashes as the STATUS files on the cluster). Frozen test100, against the untrained generator on the same card, ranges over seeds 42 to 44:

| Generator, recipe | M3 | FAD | Centroid (Hz) | Seeds that keep the bounds |
|---|---|---|---|---|
| SFT, DDPO | -0.01 to +0.15 | -0.37 to +0.49 | -178 to +131 | 2/3 |
| SFT, NFT 1e-4 | -0.53 to +1.04 | +3.23 to +13.48 | -1396 to -1144 | 0/3 |
| SFT, mean ensemble 1e-4 | -2.03 to +0.86 | +4.19 to +13.87 | -1149 to -621 | 0/3 |
| SFT, R0 (EMA u200) | +0.13 to +0.14 | +0.03 to +0.17 | -168 to -139 | 3/3, all NONINF |
| SFT, R1 (EMA u200) | +0.11 to +0.12 | +0.11 to +0.22 | -80 to -66 | 3/3, all NONINF |
| 1.5 Base, mean ensemble 1e-4 | -0.15 to +0.97 | +2.98 to +8.76 | -1087 to -501 | 0/3 |

- SFT NFT seed 42 diverged late in training (see section 28 onward). It is a genuine run, kept and disclosed.
- NONINF is not an improvement. With raw weights only 1 of 6 SFT R0/R1 runs keeps the bounds.
- **Correction for writing.** `SFT_PREREG.md` lines 45-46 and 160 say that the learning rates "were chosen on 1.5 Base". `expr4/METHODS.md` line 237 records the origin: DDPO 6e-4 and NFT 1e-4 were selected on 1.5 SFT (Phase 22). The preregistration stays as published. The report says "tuned on 1.5 SFT" in the training paragraph and "both reuse the 1.5 Base settings unchanged" for v1 and SFT. No threshold or result depends on this.

**G2 scope.** On 2026-12-24 (about 00:40 Taiwan time), before any wave 33 item or score existed, the project owner approved one more condition: LoRA strength 0.125 (`scale0125`), exactly 300 more clips (100 per checkpoint), ws2 and ws3 only, no training. G2 is now Base + 9 conditions x 100 prompts x 3 checkpoints, plus a 152-clip check that must pass first.

- The analysis script moves to version 2.3. **Nobody reads a G2 score before version 2.3 is timestamped and its sha256 is known here.** Version 2.3 is stricter: if the reference condition keeps less M3 gain than LoRA x 0.125, the verdict is UNTESTABLE and E1 does not start by itself.
- E2b predictions are timestamped: `<SHARED>/hack_theory_20261223/code/E2B_PREDICTIONS.md`, sha256 `5d2dfc89a1db95367f1b327f1343f824a2304e063295b06a92da71b021534800`. Head M0, seeds 42, 43 and 44.
- Before any E1 or E2b evaluation is read, `e1_analyze.py` and `e2b_analyze.py` need an independent review.

## 34. 2026-12-24 01:25Z (09:25 Taiwan): wave 33a (G2) deployed; `W33_CHECK` FAILED at 01:31Z, G2 not started (see §35)

- **Deployed** 2026-12-24T01:25:14Z, bundle `expr4_w33a_v1`, manifest `d6edc404…f2a2` (1063 files), code `65e1cdf` on `codex/w33-mechanism` (public). Plan `166cfb0a…` -> `c5c39687…`; the decisions of all 88 open older items are unchanged. Independent review: `expr4/phase3/reviews/wave33a/`.
- **Tests.** 48 test files, 1147 passed, 6 skipped, 1 failed. The failure (`test_handlers_cover_contract`, a fixed handler list that was outdated before wave 33) does not touch G2.
- **Started** 01:27:16Z on ws2 (`W33_CHECK`); **FAIL** 01:31:41Z on `S6_low06_has_power` and `S6_high06_has_power` only. 264.84 s, 152 clips, 7.67 GB GPU, 3.25 GB RAM. The other W33 items stayed closed, as designed. Cause and repair: §35.
- **Order in time.** Rules public (`65e1cdf`) -> analysis script v2.3 timestamped 01:21:11Z (`g2_analyze.py` sha256 `e8b1b2c652aed9e678c432ee6efd3421dbed5be3d23f2bd75aaf3fa207814c97`, checked on the cluster) -> deployment. No W33 folder and no G2 score existed at the timestamp.
- **Items.** `W33_CHECK` (ws2, 152 clips) must pass first; then `W33_G2_CTL_s42` and `W33_G2_WEAK_s44` (ws2) and `W33_G2_WEAK_s43` (ws3), 1000 clips each; then `W33_G2_MAP` (CPU) writes `ext/W33_G2_MAP/g2_map.json`. Simulated time from start to table: about 1.5 h.
- **Runs without the PC and without Claude.** Everything above is on the cluster controller. Still depends on a Claude session: reading the result, and preparing E1 and E2b.
- **Rollback.** `after10/rollback-phase24-33a-20261224T012514Z.sh`; it refuses once `W33_CHECK` has been submitted, and `HOLD` must then be removed by hand.
- **By hand after `W33_CHECK`:** look at the S0 floor and the S6 tolerance; neither has a fixed cap.
- **Next.** E1 (33c) only if the script returns `e1_go` = true. A false value is a resource decision and is not evidence against truncated training. E2b (33b, head M0, seeds 42 to 44) is being written; it needs its own rules section and independent review. No E1 or E2b evaluation is read before the amended analysis scripts are timestamped.

## 35. 2026-12-24 02:30Z (10:30 Taiwan): why `W33_CHECK` failed, the corrected S6 check, and the one repetition (wave 33a2)

- **The gate was right, the yardstick was not.** S6 compared the sampler with `policy.velocity()`. With the LoRA on, the two differ by about 1 % (0.0098 to 0.0114; 0 for Base and with the LoRA off), and the tolerance was set to twice that difference (0.0227). That is larger than the whole effect of the LoRA in one step (0.017 to 0.021), so the two `has_power` checks could not pass. All other checks (S0 to S5, S7) passed.
- **Probable source of the 1 %.** ACE-Step runs `service_generate` in its own thread (`generate_music_execute.py:139`), and autocast is a per-thread state. The LoRA product is then fp32 in the sampler and bf16 in `velocity()`. The source has no autocast, TF32, matmul-precision or SDPA-kernel switch during generation (searched 02:29Z). Confirmed by the repetition (below). It is the same for all arms and does not change G2.
- **Corrected S6** (Amendment 1, `expr4/phase3/docs/W33_MECHANISM_PREREG.md` section 7; commit `53d2369` on `codex/w33-g2fix`): the sampler's own decoder call is repeated with the same arguments, the same calling context and a new cache. Right adapter state: relative difference at most 1e-4. Wrong state: at least 5e-3. The limits were chosen after the first numbers were known; this is disclosed. No G2 clip or score existed.
- **Exactly one repetition** (`W33_CHECK_r2`, same `--exp W33_CHECK`). If it does not pass, G2 does not run without a new decision of the project owner.
- **First attempt kept:** `<SHARED>/expr4_records/W33_CHECK_attempt1/` and `expr4/phase3/reviews/wave33a/W33_CHECK_attempt1/`.
- **Before E1 (33c):** `e1_condition.ok` must be true. Today this is only a note in the record: `run_e1_gate` does not read it, so the gate or the launcher must be made to refuse. The gate needs `timeout_s` of at least 5400.
- **Proposed, not approved, nothing written:** an arm trained on the Audiobox PC axis only (seeds 42 to 44, 200 updates, about 7.6 h on the 5090 after the V1 and SFT items). It needs the project owner's own approval, its own rules, code and independent review. The 12/29 report does not depend on it.
- **Deployed** 2026-12-24T02:52:59Z as wave 33a2: bundle `expr4_w33a2_v1`, manifest `bb917b2a…a85b` (1065 files), code `53d2369` (public before the repetition), plan `c5c39687…` -> `08f8fe9e…`, controller code unchanged. Reviews: `expr4/phase3/reviews/wave33a2/`. `W33_CHECK_r2` is only the name of the queue item; the results stay in `ext/W33_CHECK/`.
- **Tests on `53d2369`.** 48 files, 1157 passed, 6 skipped, 5 failed; none comes from this change. One needed `GCCA_ROOT` (passes with it), one fails only with 2 CPU threads, two are last-digit differences on Windows, one is the outdated handler list.
- **Repetition: PASS** 2026-12-24T03:01:33Z (267.66 s, 7.68 GB GPU, 3.22 GB RAM). S6: right state 0, wrong state 0.017 to 0.021. The sampler ran in the thread `service-generate` with autocast off, and the repeated call under bf16 equals `velocity()` in the records read here. The three G2 items open at the next controller tick (03:07Z).
- **Read next:** `results.S6.e1_condition` in `ext/W33_CHECK/s_checks.json`; then `ext/W33_G2_MAP/g2_map.json` when the three G2 items are done, with `g2_analyze.py` v2.3 only.
- **Rollback of 33a2:** the script `after10/rollback-phase24-33a2-20261224T025259Z.sh` refuses once `W33_CHECK_r2` has a record, which it now has. To stop G2, use `HOLD`.
- **E2b (33b) is not ready and not deployed.** Local commits on `codex/w33-mechanism` (`67a5347`, `0485981`, WIP `b3e6721`), not pushed. 39 of 49 test files ran; the only open failure is the outdated handler list. Next: merge `codex/w33-g2fix` (both have a section 7), full suite, three missing tests, build on plan `08f8fe9e…`, independent review. No training step with the M0 head has run on a GPU. Step list: `NEXT_33b.md` in the local wave 33b build folder.

## 36. 2026-12-24 06:45Z (14:45 Taiwan): G2 finished and read; E1 is not run

- **All four G2 items PASS** (`W33_G2_CTL_s42` 03:42Z, `W33_G2_WEAK_s43` 03:47Z, `W33_G2_WEAK_s44` 04:15Z, `W33_G2_MAP` 04:17Z). 3000 clips, 300 of them `scale0125`; peak 10.4 GB GPU and 9.3 GB RAM. `results.S6.e1_condition` is ok (0.0, limit 1e-4): the 1 % of §35 is only the precision setting.
- **Verdict of the time-stamped script v2.3** (`g2_analyze.py` sha256 `e8b1b2c6…4c97`; map `6b04e263…`; result `f5c30cc8…`, `<SHARED>/hack_theory_20261223/out/g2/g2_result.json`): **`e1_go` = false, so E1 is not run and there is no wave 33c.** This is a resource decision fixed beforehand. It is not evidence for or against truncated training.
- **Labels:** H1 supported; H2 not violated; H3 additive (centroid and M3); **H4 UNTESTABLE** in all three checkpoints, because `low06` keeps less M3 gain than the smallest dose (LoRA x 0.125); H4b uncertain; no gate is USEFUL.
- **What it says:** with a finished checkpoint, the LoRA in the steps with t > 0.6 alone keeps 96 to 102 % of the M3 gain and 95 to 98 % of the centroid shift. The steps with t <= 0.6 alone keep 4 to 10 % and 4 to 7 %. The table written before the run predicted 27 to 45 % of the reward for `low06`; that prediction is wrong.
- **Limits:** gating at inference only; one training seed per checkpoint; intervals cover prompts only. It does not show what training without those steps would learn.

Share of the full effect that is kept (95 % interval over prompts). FAD column: FAD minus that of the LoRA scaled to the same M3 gain. Last column: darkening relative to the scaled LoRA at the same M3 gain (1 = the same).

| Checkpoint | Condition | M3 gain kept | Centroid shift kept | FAD difference | Relative darkening |
|---|---|---|---|---|---|
| ctl_s42 | full | dM3 0.607 [0.514, 0.709] | dCentroid -470 [-562, -391] Hz | dFAD 2.02 [1.28, 2.51] | |
| ctl_s42 | low04 | 0.012 [0.005, 0.020] | 0.013 [0.011, 0.015] | 0.02 [-0.02, 0.05] | untestable |
| ctl_s42 | low06 | 0.044 [0.032, 0.059] | 0.040 [0.035, 0.046] | 0.08 [-0.01, 0.15] | untestable |
| ctl_s42 | low08 | 0.209 [0.158, 0.264] | 0.163 [0.139, 0.187] | 0.41 [0.12, 0.63] | 0.71 [0.59, 0.88] |
| ctl_s42 | high06 | 0.961 [0.950, 0.971] | 0.970 [0.965, 0.974] | -0.14 [-0.19, -0.07] | 1.00 [0.99, 1.01] |
| weak_s43 | full | dM3 1.174 [0.955, 1.382] | dCentroid -874 [-1030, -734] Hz | dFAD 4.43 [3.48, 5.08] | |
| weak_s43 | low04 | 0.030 [0.024, 0.038] | 0.028 [0.025, 0.033] | 0.12 [0.04, 0.19] | untestable |
| weak_s43 | low06 | 0.099 [0.083, 0.121] | 0.073 [0.064, 0.082] | 0.30 [0.10, 0.50] | untestable |
| weak_s43 | low08 | 0.351 [0.302, 0.419] | 0.224 [0.204, 0.247] | 0.71 [0.31, 1.13] | 0.74 [0.62, 0.88] |
| weak_s43 | high06 | 1.025 [0.968, 1.106] | 0.953 [0.945, 0.960] | 0.70 [-0.41, 1.33] | untestable |
| weak_s44 | full | dM3 1.098 [0.928, 1.263] | dCentroid -645 [-776, -525] Hz | dFAD 2.69 [1.73, 3.39] | |
| weak_s44 | low04 | 0.038 [0.031, 0.048] | 0.016 [0.014, 0.017] | 0.11 [0.01, 0.22] | untestable |
| weak_s44 | low06 | 0.095 [0.079, 0.116] | 0.056 [0.049, 0.062] | 0.34 [0.07, 0.59] | untestable |
| weak_s44 | low08 | 0.290 [0.246, 0.343] | 0.202 [0.180, 0.226] | 0.68 [0.31, 1.10] | 0.63 [0.52, 0.78] |
| weak_s44 | high06 | 0.970 [0.955, 0.986] | 0.981 [0.976, 0.985] | -0.29 [-0.42, -0.13] | 1.01 [1.00, 1.04] |

- **E2b (33b)** goes on: merge with the repair, full tests, independent review, deployment on ws2 and ws3. Its evaluations are not read before the E2b script v2.4 is time-stamped.

## 37. 2026-12-24 09:25Z (17:25 Taiwan): wave 33b (E2b, reward head M0) deployed and running

- **Deployed** 2026-12-24T09:12:31Z: bundle `expr4_w33b_v1`, manifest `fbdbfa0e…c3c6` (1074 files), code `2f77217` on `codex/w33-mechanism` (public before the first training step), plan `08f8fe9e…` -> `40311741…` (725 -> 731 items), controller code unchanged. The six items were not in the queue before; the 79 open items get the same decisions as before.
- **What it is:** the control recipe of waves 29 and 32 (NFT, 1.5 Base, 200 updates, no EMA) with the reward head M0 instead of M3. The head is the only difference. Seeds 42 and 43 on ws2, 44 on ws3; one evaluation each (D100, k = 0, 100 clips). Rules: section 8 of `expr4/phase3/docs/W33_MECHANISM_PREREG.md` on `codex/w33-mechanism`. No test100, no further seeds, no second head.
- **Reviews** (`expr4/phase3/reviews/wave33b/`): code PASS, bundle PASS, disposition ADOPT; no must-fix. Two tests could not fail (F1, F2); repaired after the deployment in `67a40a3`, tests only, and both now fail on copies without the check. The bundle still holds the old test file.
- **Started** 09:17:07Z (`W33_E2B_M0_s42`) and 09:17:37Z (`W33_E2B_M0_s44`). At 09:23Z: rounds 34 and 31 of 200; prompts and seeds equal to the control in every round; no skipped round, no generation retry; 9.5 and 8.9 s per round (controls 9.2 and 8.9); 5.5 and 5.4 GB RAM for the process tree and 10.9 GB on the card (controls 8.2, 6.4 and 10.9). The card monitor writes 0.0 in about every third row, in the controls too; the peaks are the usable value.
- **M0 score check** (12 clips on the CPU, before the deployment): the server's scores equal the independent implementation exactly for M0 and M3. **One of its own rules failed:** M0 and M3 had to differ by at least 0.01 on every clip and differ by 0.0084 on one. The rule was not changed and the check stays FAIL. It says nothing against the head in use. M0 under fp16 on the GPU was not compared with the CPU.
- **Reading:** only with the script v2.4, time-stamped 2026-12-24T07:39:00Z (`SHA256SUMS_20261224T073900Z_e2b_v24.txt`, sha256 `7f2db6fe…`), by the session that owns it, when all three evaluations have PASS. Nobody reads M3 or centroid of `W33_EV_E2B_M0_*` before that. Do not touch `per_clip.csv` or `_features.npz` of `X06_bonpool`, `W29_EV_BASE`, `W32_EV_BASE_ws3`, `W29_EV_CTL_s42`, `W32_EV_CTL_s43`, `W32_EV_CTL_s44`.
- **Rollback:** `after10/rollback-phase24-33b-20261224T091231Z.sh` refuses now that items have records; use `HOLD` to stop further items.
- **Proposed by the other session, not approved, nothing written: G1b** (960 clips from the untrained generator, branching at t = 1.0, 0.8, 0.6, 0.4). It needs the project owner's approval, a rule file, code and independent review. Known problem: with noise level sqrt(2) the SDE sampler has about twice the correct variance in the first steps (closed form, Gaussian case); with 0.7 the branch variance is too small.
- **Open for the report:** `V1_STATS_P3`, `SFT_STATS_R2`, `MATRIX_v1p3/full`, human ratings. The 12/29 report does not depend on E2b.

## 38. 2026-12-24 11:45Z (19:45 Taiwan): E2b finished and read; G1b approved

- **All six E2b items PASS** (`W33_E2B_M0_s42/43/44`, `W33_EV_E2B_M0_s42/43/44`). Card peaks 10.94, 10.94 and 10.91 GB, process RAM 5.77, 6.46 and 5.67 GB; no watchdog stop.
- **Verdict of the time-stamped script** (`e2b_analyze` v2.4, sha256 `281c4d1f…`; result `e2b_result.json`, sha256 `2187a87a669a3388b64cf823b0ae9d76933e1d38da591981a762250353e42b36`, compared by us on the cluster): P7 SUPPORTED, P8 SUPPORTED (weak form only), across heads `DARKENS_LIKE_M3`.

| | s42 | s43 | s44 |
|---|---|---|---|
| change of M0 (trained on) | +0.461 [0.380, 0.545] | +0.333 [0.276, 0.390] | +0.275 [0.220, 0.330] |
| change of the centroid, Hz | −749 [−877, −634] | −413 [−503, −340] | −309 [−386, −246] |
| change of M3 (not trained on) | +0.626 [0.511, 0.741] | +0.486 [0.406, 0.566] | +0.389 [0.317, 0.458] |
| slope ÷ pool slope (−541 Hz per unit) | 3.00 [1.90, 5.71] UNCLEAR | 2.29 [1.45, 4.32] IN_RANGE | 2.07 [1.30, 3.99] IN_RANGE |
| darkening ÷ darkening of the M3 control | 1.59 [1.52, 1.68] | 0.70 [0.68, 0.73] | 0.92 [0.88, 0.96] |

  Intervals are bootstraps over prompts and do not contain the variation between training seeds.
- **May be said:** the darkening is not special to the head M3. With another head of the same model as the reward, all three seeds get darker by a similar amount.
- **May not be said:** that the generator "follows the head it is trained on". M0 and M3 point almost the same way (cosine 0.970 [0.956, 0.978]), and M3 rises when M0 is trained. The rules said before the data that the direction test P7(ii) cannot tell the two apart. P8 holds in the weak form only: the point estimate of s42 is 3.0046, just above the limit 3, and no seed has its whole interval inside [0.5, 3].
- **Limit of the M0 score check:** as in §37 (one of 12 clips missed our own 0.01 rule; fp16 on the GPU was not compared with the CPU). The reading used M0 scores computed again on the CPU.
- **G1b was approved by the project owner on 2026-12-24** (untrained 1.5 Base only, inference only, 960 clips, no test100, no further seeds or models). Generation rules: section 9 of `expr4/phase3/docs/W33_MECHANISM_PREREG.md` on `codex/w33-mechanism`; reading rules: `G1B_PREREG.md`, time-stamped before the first branch clip exists. Still not approved: E1, E3, a second E2b head, E2c, G1.

## 39. 2026-12-24 17:35Z (2026-12-25 01:35 Taiwan): wave 33d (G1b) deployed and running

- **Approved by the project owner on 2026-12-24** and deployed on their word after the review. One item, `e4x_W33_G1B_BASE` (type `w33_g1b`): untrained ACE-Step 1.5 Base only, inference only, 960 clips, 38,400 network calls planned, no training, no test100.
- **Deployed 2026-12-24T17:17:31Z**, bundle `expr4_w33d_v1`, manifest sha256 `76ac3d98e34d13e1d913b21dcc173b199f5e0c80d9f90d399cf2e70e98ec785f` (1082 files), commit `546b247` on `codex/w33-mechanism`. Plan is now `af7708ef1530d08fd9474100f6b0c299e4dfce0eca6e548116df3a8014830243` (732 items). No controller code changed. Lane ws2, priority 992, limit 120 minutes, 16 GB requested. The decisions for the 71 other open items were the same before and after.
- **Review:** `expr4/phase3/reviews/wave33d/` (candidate, code review, tests, independent review of the bundle: ADOPT, nothing to fix). Not covered by that review: the live cluster, and G1b on a GPU.
- **Started 17:27:22Z on ws2.** The first check S1 (the branch code gives the same latent as the stock sampler, tolerance 1e-4) gave exactly 0.0 on both prompts, before any clip. First resource sample, after 4 minutes: process RAM 2.5 GiB, card 44 %, 58 GiB of host RAM free. The watchdog is as before (RAM warning 14 GiB, stop 16 GiB, card 85 %, host free 6 GiB); it is software, not a cgroup limit.
- **Rules were time-stamped before any branch clip:** `G1B_PREREG.md` v2.2, `g1b_analyze.py` and three more files, 2026-12-24T16:55:29Z. The running item checks their sha256 itself. They are in `expr4/phase3/docs/g1b/` on `codex/w33-mechanism`.
- **How to read it:** use `W33_G1B_BASE/g1b_per_clip.csv` only if the item is PASS (`mock_rm` and `limited` false, `failed` empty, 960 clips and 960 scores, 38,400 calls in `checks.json`). The formal analysis is one CPU job with the time-stamped script. G1b says something about the untrained model only.
- **To stop it:** `after10/HOLD` stops new starts. The rollback script of the bundle works only until the item has a record.
- **Does not need Claude:** the run, the recording of its result, and all other queued work. **Needs Claude or a person:** the CPU analysis of G1b, and filling the last report cells (v1 statistics, R2 on SFT, the full matrix, the listening study).

### What was put on GitHub on 2026-12-25, and what was not

- `codex/expr4-phase3`: this file, the wave 33d reviews, a masked copy of the theory folder (`notes/hack_theory_20261223/`, see its README), the HTML version of the Phase 2 report with its writing rules, and the unused E1 code (`notes/unused_e1/`).
- `add-code-and-release`: the listening-test scripts and their setup note, the seed-offset option of `scripts/gen_eval.py`, the 12/22 presentation folder, the 12/21 data tables, and the 12/17 inventory.
- **Left out on purpose:** the answer keys, seed offsets, loudness tables and admin access of the listening study (publishing them would unblind it); the report source with names; private mapping tables; original paths and time-stamp helpers; course material; audio and archives; empty or temporary files.
- **Not yet:** the theory text (`theory.tex`, `theory.pdf`, the paper section). It is still being reviewed and will be added when it is final.

## 40. 2026-12-24 18:05Z (2026-12-25 02:05 Taiwan): G1b generation finished (PASS); the analysis has started

- **`e4x_W33_G1B_BASE` is PASS** (17:27:22Z to 17:52:20Z, 25 minutes, ws2, Slurm 2706). Checked on the cluster after the end: `mock_rm` and `limited` false, `failed` empty, 960 clips and 960 scores as expected, 960 audio files, no silent clip, no non-finite value, 38,400 network calls as planned, S1 largest difference 0.0.
- **Rows:** 192 trunks, 576 deterministic completions (192 at each of t = 0.8, 0.6, 0.4), 192 stochastic completions at t = 0.6.
- **Memory:** process RAM at most 8.5 GiB, card at most 60.7 % (9.9 GB), at least 52.7 GiB of host RAM free, no watchdog event.
- **File for the analysis:** `W33_G1B_BASE/g1b_per_clip.csv`, sha256 `e2d9291c5f43ef9a3e3550d0a0fc66e1b27311cfd7d6352ac13eaf94fd878422`. This session checked its structure only and read no outcome.
- **Analysis:** started once by the session that owns the rules, as the CPU job `hackth-g1b` with the time-stamped script. No label is known at the time of writing.
- **Two notes were time-stamped after the rules and before the analysis** (reported by that session): `math/G1B_POSTSTAMP_NOTES.md` (17:49:05Z, sha256 `23ee05f9…`, before the item ended) and `math/G1B_POSTSTAMP_NOTES_2.md` (17:56:07Z, sha256 `f4c076b7…`, after the item ended). They change no rule, constant or label. They record that a late review found missing premises in the registered expectation R3, so the result must be quoted with weaker readings: a rejected R3 does not say which premise fails, and "the adapter moves its samples earlier" is only one of several explanations of a share above the selection value.
- **Report items, 17:58Z:** `V1_STATS_P3`, `MATRIX_v1p3`, `SFT_R2_s42`, `SFT_R2_s43`, `SFT_TEST_R2_s42` and `SFT_TEST_R2_s43` are PASS. `SFT_R2_s44` is running on the 5090; its test evaluation, `SFT_STATS_R2` and `MATRIX_full` follow without Claude.

## 41. 2026-12-24 18:30Z (2026-12-25 02:30 Taiwan): formal test of the P3E recipe on ACE-Step v1 read; report updated

- **Result (preregistered: SFT_PREREG F3, F4 and Q6 for R0 and R1; V1C_PREREG section 9 for DDPO).** `V1_STATS_P3` and `MATRIX_v1p3`, test100, each arm against untrained v1 on the same card, seeds 42/43/44:

| Arm | ΔM3 | ΔFAD | Δcentroid (Hz) | Gate by seed |
|---|---|---|---|---|
| R0, EMA (primary) | +0.152 / +0.145 / +0.150 | −0.346 / −0.230 / −0.321 | −200 / −169 / −200 | PASS / PASS / PASS |
| R1, EMA (primary) | +0.128 / +0.117 / +0.143 | −0.334 / −0.330 / −0.406 | −143 / −131 / −165 | PASS / PASS / PASS |
| R0, raw | +0.514 / +0.518 / +0.499 | −0.459 / −0.631 / −0.686 | −573 / −493 / −586 | FAIL / FAIL / PASS |
| R1, raw | +0.419 / +0.430 / +0.442 | −0.709 / −0.637 / −0.695 | −452 / −407 / −485 | FAIL / PASS / FAIL |
| DDPO | +0.004 / −0.065 / −0.021 | +0.09 / +0.51 / +0.96 | 0 / −58 / −10 | FAIL / FAIL / FAIL |

- **What it changes.** This is the only mitigation in the project that passes the gate in every test seed. The better FAD is replicated for both EMA arms. All four raw failures break the KL-PaSST bound. DDPO on v1 significantly worsens CLAP and KL-PaSST in 3/3 seeds and FAD in two (seeds 43 and 44).
- **Limits to state every time.** One generator only: after 200 updates the same two arms earn no PASS on 1.5 Base or 1.5 SFT, with EMA or raw weights. EMA weights move less, and this recipe also changes the learning rate and the number of rollouts, so no single component is credited. The M3 gain is small and the audio still gets darker. Automatic metrics only, no listener. R1 against R0 (EMA): less darkening is replicated (+57 / +37 / +35 Hz); M3, CLAP, FAD and KL-PaSST show no replicated difference.
- **Report:** abstract, the table of other generators (three new rows), the Mitigation III section and the conclusion are updated. Some details moved to the appendix to keep the body and references within six pages. Every new number has an assertion in `tools/make_numbers_source.py`, with the data in `ismir/data/v1p3/`.
- **Independent review:** a reviewer who had not made the edits recomputed every new number from the JSON files (all correct) and raised eight wording and checker points (one required, five recommended, two style). All eight are fixed. Afterwards nine deliberate errors in the text or the table were each caught by the checker. Not checked by the reviewer: the step from audio to JSON, and this section.
- **Still open in the report:** R2 on SFT (`SFT_R2_s44` was training at 18:08Z; its test, `SFT_STATS_R2` and `MATRIX_full` follow without Claude), the listening study, and the 12/27 freeze.
- **Note on Slurm:** a queued job may briefly show the reason `InvalidAccount`. This cluster has no accounting database, the reason went away by itself, and it blocked nothing.

## 42. 2026-12-24 21:00Z (2026-12-25 05:00 Taiwan): R2 on SFT read; report updated; what the 5090 still runs

- **Result (preregistered: SFT_PREREG Q7).** `SFT_STATS_R2` (PASS), test100, each arm against untrained 1.5 SFT on the same card, 200 updates, seeds 42/43/44:

| Arm | ΔM3 | ΔFAD | ΔKL-PaSST | Δcentroid (Hz) | Gate by seed |
|---|---|---|---|---|---|
| R2, EMA (primary) | +0.092 / +0.094 / +0.113 | +0.143 / +0.166 / +0.182 | −0.004 / −0.003 / −0.024 | −73 / −60 / −67 | NONINF / NONINF / NONINF |
| R2, raw | +0.208 / +0.186 / +0.199 | +0.362 / +0.470 / +0.401 | −0.035 / −0.016 / −0.046 | −192 / −96 / −71 | FAIL / FAIL / FAIL |

- **Reading.** With EMA weights R2 stays inside all quality bounds in 3/3 seeds, but it earns no PASS: no quality metric improves significantly. NONINF is not an improvement. All three raw failures break the FAD bound, and every raw FAD interval lies above zero. Against R0 (EMA) R2 darkens less (+94 / +109 / +71 Hz, all intervals above zero) and gains less M3 (−0.036 / −0.038 / −0.024, all intervals below zero). The main conclusion of the report does not change.
- **Against the ensembles:** with raw weights both have worse FAD than R0 on SFT, replicated: R1 +0.292 / +0.196 / +0.263, R2 +0.273 / +0.144 / +0.156 (the R2 interval of seed 43 includes zero). With EMA weights all six FAD intervals against R0 include zero. This is now stated in the appendix.
- **`MATRIX_full` (PASS):** 94 records, 88 comparisons against the arm's own base, 0 refused. Not copied into the repository.
- **Report:** the SFT paragraph, one row in the table of other generators, and one appendix paragraph. Body and references still end on page 6. Data in `ismir/data/w28b/sft_stats_r2.json`, assertions in `tools/make_numbers_source.py`.
- **Independent review:** a reviewer who had not made the edits recomputed every new number (all correct), compared the new data file with the hash the cluster recorded, re-read the wording changed after the v1 review, and saw twelve deliberate errors caught by the checker. One recommended and three style points; all four are applied. Afterwards only the checker was run (four more deliberate errors caught); nobody re-read the last edits. Not checked: raw audio and per-prompt scores, raw-weight numbers against a second source.
- **`P2X_REG_smoke` FAIL (2708), by its own preregistered rule.** The five short training runs passed all their checks. The failed check is the gradient parity of the checkpoint diagnostic: the gradient of the KL sum and of the weighted MSE sum differ by 0.43 % to 0.48 % (cosine 0.99999), and the preregistered limit is 0.1 %. The values themselves agree to 3e-7. The cause was not investigated. The limit is not changed after the fact, so the REG arms (items 931–936, 954–963) do not start.
- **`P2X_RUB_base4030_5090` FAIL (2722):** a code error after scoring (`dict(want)` on a value that is not a mapping, `rubric_variant.py` line 768 in the deployed bundle), not a result. `P2X_RUB_full_gate` needs this item, so it will not run either.
- **5090:** only `P2X_RUB_full_pilot25_s42` (2723) runs, 25 rounds at about 405 s each, then its own evaluation. After it no `e4x_` item left on lane 0 can start: each one waits for a gate that failed (checked item by item in the live plan at 20:49Z). Not needed for the 12/29 report. Nothing new was deployed.
- **Still open in the report:** the listening study, e-mail addresses and individual contributions (team), and the 12/27 freeze.

## 43. 2026-12-25 04:56Z (12:56 Taiwan): wave 33e (E3, Audiobox production complexity as the only reward) deployed

- **Question.** M3, the reward used so far, selects darker clips on Base, and NFT with M3 makes the music darker. Audiobox production complexity (PC) selects slightly brighter clips on Base. If the drift follows the direction in which the reward selects on Base, training on PC should make the music brighter. The rules say in advance that this experiment can support that reading better than it can refute it.
- **Approved by the project owner on 2026-12-25, about 10:35 Taiwan time,** with 「準備好就部署」. Scope: this one reward, seeds 42, 43 and 44, 200 updates, RTX 5090 only, val20. No test100, no other seeds, rewards or cards.
- **Rules were public before any training.** `E3_PREREG.md`, `e3_analyze.py` and 14 more files were time-stamped at 2026-12-25T04:24:38Z by the session that owns the rules. They are in `expr4/phase3/docs/e3/` on `codex/w33-mechanism` (commits `9b2f69a`, `47df02a`). The training side is section 10 of `W33_MECHANISM_PREREG.md`.
- **Deployed 2026-12-25T04:55:45Z:** 24 items, eight per seed (`P3E_RPC_s4x_S1` to `_S5`, `P3E_FORK_RPC_s4x`, `P3E_CK_RPC_s4x_S4` and `_S5`), all on the 5090, priorities 1000 to 1027, behind everything else. Bundle `expr4_w33e_v1`, manifest sha256 `b9ff9c2093b1e55f620bb32a81af9c7e2624317f757e952126c679c5681d2abc` (1126 files), commit `47df02a`. The plan is now `53492583b9e4a11df2302e61d25042a8631b6aa699b48e9c52b8543ee39d565c` (756 items). The controller code did not change, and the decisions for the 62 open older items are identical.
- **Same recipe as the control arm `P3E_R3`,** except the reward and the points listed in section 10. The controls `P3E_CK_R0` and `P3E_CK_R3` already exist and are not run again.
- **Review:** `expr4/phase3/reviews/wave33e/` (candidate, code review, tests, independent review: ADOPT, six notes, none blocking). Not covered: the live cluster, and this arm on a real GPU before its first stage.
- **Start:** the first stage, `P3E_RPC_s42_S1`, ran from 04:57:22Z to 05:02:12Z and is PASS (5 updates, 80 clips, nothing failed, no stop record), so the arm works on the real card. The matching control stages took 4.8 to 5.0 minutes. Seed 43 started at 05:02:23Z. The two spot checks of the card showed 10.9 and 12.8 GB in use (the limit is 27.2 GB), and the node had 115 GB of RAM available.
- **Expected end:** the simulation gives about 9 h 20 min from the deployment (about 22:45 Taiwan time on 12/25), and about 13 h 20 min if every stage takes 1.5 times as long. The seeds share one card, so seed 44 comes last.
- **Reading it: do not open any PC-arm evaluation score before all three seeds are finished or stopped.** Then the session that owns the rules runs the stamped script once: `python e3_analyze.py --ext <ext folder> --out RESULT.json`. A seed that hit a training stop rule is declared with `--stopped SEED=RECORD_FILE` and counts as not evaluable. It is not repeated or replaced, and its folder stays where it is.
- **If a stage fails,** the later stages of that seed stay blocked and nothing is repeated automatically. A technical failure (memory, disk, node, time limit, a stop by the launcher) may be repeated with the same seed, settings and code. That needs a new reviewed item, and it is decided and logged before anyone reads the scores of that seed.
- **Freeze is 12/27.** If E3 is not finished by then it is reported as "not finished". It is not part of the 12/29 report.
- **To stop it:** `after10/HOLD` stops new starts, not a running stage. The rollback script of the bundle works only until the first new item has a record.
- **Limits of the machine protection:** the launcher stops its own item at 48 GB of RAM (its request), at 85 % of the card, or when the node has less than 6 GiB free. It is a software watchdog, not a cgroup limit. The matching control runs peaked at 15.4 GB on the card and 9.0 GB of RAM.
- **Does not need Claude or this PC:** training, evaluation and the recording of results. **Needs Claude or a person:** the one analysis run, any repeat of a failed stage, and the text of the result.

### G1b: result, and the theory text is now public

- **Result (one formal run of the time-stamped script, 2026-12-24T17:57:51Z, done by the session that owns the rules).** Primary label P1 = `WEIGHT_DEPENDENT`, secondary P1n = `WEIGHT_DEPENDENT`, R3 check = `NOT_REJECTED`, no flag. **There is no directional conclusion: the audit did not separate the two readings.** It neither supports nor refutes "selection by reward alone explains why most of the gain comes from t > 0.6".
- **Numbers (untrained 1.5 Base, 48 prompts, 960 clips; 95 % prompt-bootstrap intervals).** Share of the reward gain that a denoising-consistent reweighting by reward would make above t = 0.6: linear 0.9073 [0.8435, 0.9708], exponential 0.9947 [0.8495, 1.0819], NFT selection function 0.8989 [0.8387, 0.9609]. Measured share of the trained adapter (G2): 0.9614 [0.9499, 0.9715]. Within-prompt correlation of the reward before and after regeneration from t = 0.6: 0.9032 [0.8742, 0.9267].
- **What may be said:** in the untrained model, the state at t = 0.6 already fixes most of the within-prompt M3 variation. That is a measurement, not a test of the two readings.
- **Limits:** the primary label is a borderline case (z = −1.976 against −1.96; 2 of 40 other bootstrap seeds give another label, also without a direction). The premise that Base is an exact flow model of its own output is only weakly checked. Full list: `notes/hack_theory_20261223/RESULTS_G1B.md`, section 7.
- **Public copy:** `notes/hack_theory_20261223/` now also holds `RESULTS_G1B.md`, `g1b_out/`, the final theory text (`math/theory.tex`, `math/theory.pdf`), the draft paper section, a plain-language summary in Chinese (`math/MATH_STATUS_ZH.md`) and three more reviews. It is not used in the 12/29 report.

## 44. 2026-12-26 (Taiwan): E3 finished and judged; result added to the report appendix

- **Result (one run of the time-stamped script, 2026-12-25T16:49Z, done by the session that owns the rules).** Label `BRIGHTENS`, **gain condition not met**. This note must stand next to the label every time it is used. Do not run the script again.
- **Main numbers** (raw weights at 200 updates minus Base, 20 validation prompts, seeds 42/43/44): spectral centroid +127 Hz [+16, +238], per seed +68/+133/+181. PC rose by +0.372 [+0.105, +0.638], which is +0.145 [−0.107, +0.398] more than in the M3-trained control R0, so not detectably more. The controls: R0 (M3) −169 Hz [−232, −106], R3 (Audiobox CE and PQ) +6 Hz [−46, +57]. EMA weights: also brighter (+66 Hz [+12, +120]), gain condition also not met.
- **What may be said:** the result supports the sign prediction (the audio drifts towards what the reward selects among Base clips) for this one reward; PC did not rise detectably more than in the M3-trained arm. **What may not be said:** that every reward follows this rule; that the audio got brighter because PC was optimized further; anything about sound quality (nobody rated these clips).
- **Limits:** one reward, one generator, three seeds, 20 validation prompts. PC was picked after looking at eight scorers on the Base pool. In simulation the rule calls 4 to 6 % of null effects brighter. The PC arm ran on the RTX 5090 and the controls on the RTX 5070 Ti; each arm is compared with its own Base. The experiment cannot separate "drift along the direction selected in Base" from "the scorer also prefers bright clips after training".
- **Run record, checked on the cluster at 2026-12-25T16:53Z:** all 24 items PASS on the first attempt, no stop record, no repeat, 7.65 h of run time in total, last item finished at about 13:19Z. The trainer had no code difference from the reviewed version in all three seeds.
- **Checked by this session:** the hashes of the four result files, the time-stamped rule files, and the numbers above against `e3_result.json`. Not recomputed here: the raw per-clip tables (the other session did that with `recheck_e3.py`), the embedding direction, the size ratio and the 100-update numbers.
- **Where it is:** `notes/hack_theory_20261223/RESULTS_E3.md` (Chinese) and `e3_out/`; one paragraph in the appendix "Further Details" of the report. The main text of the report is unchanged.
- **GPUs:** no further training is planned. E1 stays off, because its condition was not met.
