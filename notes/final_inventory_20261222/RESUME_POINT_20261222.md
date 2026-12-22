# 恢復點(2026-12-22 約 16:20 TW,筆電關機前)

**已部署、在實驗室自動執行(不需要筆電):**
- 現有 plan 是 `bf0c0746`(wave 27b)。
- 內容:P3E R0/R1/R2/R3 的剩餘部分、v1 DDPO 與 V1C 的 DDPO 評估、V1E(v1 Mean Ensemble)、P3EL_R2、FIGS,以及 ws2 的填空工作。
- 5090 目前在跑使用者自己的 csi-umi-q4,不能碰;我們的 lane-0 job 排在它後面。

**還沒部署、開機後要從這裡接續(本機工作，沒有任何東西上線):**

| 線 | 位置 | 狀態 |
|---|---|---|
| Wave 28 | worktree `expr4_w28_wt`(分支 `codex/w28-sft`)、`tmp/expr4_phase3_wave28/` | 部分程式還沒 commit;`sft.py`、`xgen.py` 和 4 個修改過的檔案;還沒做 ESTIMATE / 審查 / 部署 |
| CPU 分析 | worktree `expr4_cpu_wt`(分支 `codex/cpu-analysis`);叢集輸出在 `<SHARED>/expr4_cpu/` | 實驗室上若有以 nohup 啟動的 job,會繼續跑;先看輸出資料夾 |
| 數學 M1–M7 與 P 系列 | worktree `expr4_math_wt`(分支 `codex/math-analysis`) | 進行中 |
| 文獻 | `tmp/literature_20261222/` | 進行中 |
| 研究問題 ↔ 證據對應表 | `tmp/research_map_20261222/` | 進行中 |

- 規格:wave 28 的內容與規則見 `NEXT_RESEARCH_PLAN_20261222.md` §1。下一階段的研究方向是使用者 12/22 的指示 P0-A 到 P2,已寫進本機各線的任務說明。
- **重新開機後的順序:**
  1. 檢查各 worktree 的 git status 和 tmp 資料夾;
  2. Wave 28 從現有程式接續 → dry run → 獨立審查 → 部署(使用者已授權直接部署);
  3. 各分析線從已 commit 的部分接續;
  4. 新的 GPU pilot 排在現有排程之後。
- **5090 時程:**主線剩約 16 h,另加 csi-umi-q4 的時間。只要約 12 小時內恢復,wave 28 在 5090 上不會延後。
