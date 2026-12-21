# final_inventory_20261222/data:原始資料與重現方式

叢集路徑一律以 `${SHARED_ROOT}`(共享研究目錄)與 `${HOME}`(controller 所在)表示；快照檔中以 `<SHARED>` / `<HOME>` 遮蔽。

## 檔案

| 路徑 | 內容 | 來源 |
|---|---|---|
| `snapshot/state_dump2.json` | controller 狀態快照:plan 551 項、`state.json` 的 jobs / gates、`squeue`、執行中 log 尾端 | 2026-12-21T17:07Z(台灣 12/22 01:07),`scripts/dump_state.sh` |
| `snapshot/eta_v2.json` | 依賴感知的 lane 模擬：四個情境(點估計 / 樂觀 / 保守 / gate 全關)每項的開始、結束與分鐘數 | `scripts/sim_eta.py snapshot/state_dump2.json` |
| `snapshot/gpu_tables.md`、`gpu_blocked.md` | GPU_STATUS 的逐項表 | `scripts/render_gpu_tables.py` |
| `snapshot/cfg_all.json` | 289 個 ext 項目的解析後設定(基礎設定 + overrides) | `scripts/extract_cfg.sh` |
| `snapshot/yaml_est.json` | 規劃估計時間 `minutes_estimate` | 同上 |
| `snapshot/p3e_ck_s42.json` | P3E s42 的驗證輸出(R0–R2 u75 / u100、R3 u5–u50) | `scripts/p3e_ck.sh`,讀 `${SHARED_ROOT}/expr4/ext/P3E_CK_*` |
| `snapshot/p3e_val_table.md`、`tradeoff.md`、`master_tables.md` | `FINAL_RESULTS_SUMMARY.md` 中的表 | `scripts/p3e_val_table.py`、`tradeoff.py`、`build_master_tables.py` |
| `report_latest_20261221T165104Z/` | 叢集自動報告(build job 2082)的 tables、REPORT_ASSETS、RECEIPT | `${SHARED_ROOT}/expr4/expr4_report_auto/out/20261221T165104Z/`。圖檔未複製：較早版本在 `notes/expr4_phase2_report/assets/figures/`,最新版在叢集同一目錄的 `figures/` |
| `SCHEMA.md` | `ALL_EXPERIMENTS.csv` 欄位定義 | — |
| `scripts/*.md` | `FINAL_RESULTS_SUMMARY.md`(head + master_tables + g5 + qa)與 `COMPLETE_RESEARCH_REPORT.md`(report_head + 四章)的組裝來源 | `assemble_summary.py`、`assemble_report.py` |
| `scripts/fix_review.py`、`fix_plan.py` | 依獨立審查(`../review/REVIEW_FINDINGS.md`)所做的逐句更正(每處都斷言只出現一次) | — |
| `../sections/` | 四份分章盤點(S1–S4,附 `路徑:行號`)與各章的 CSV 列 | 盤點 agent |

Phase 3 test 表(table01–07)在 `expr4/phase3/tables/`。本盤點使用的副本 `final_project/research_data_20261221/phase3/tables/` 與它相同。

## 重現

1. **叢集快照(唯讀):** `bash scripts/dump_state.sh`。透過 `ssh <cluster> 'bash -s'` 執行，需要設定 `SHARED_ROOT`、`HOME`。輸出 JSON。
2. **ETA:** `python scripts/sim_eta.py state_dump2.json eta_v2.json`,然後 `python scripts/render_gpu_tables.py`。
3. **列與表:** 以一個資料夾為工作目錄，裡面放 `report_latest/`(= `report_latest_20261221T165104Z/`)、`p3e_ck_s42.json`、`cfg_all.json`,然後執行:
   - `python scripts/build_rows_phase23.py`
   - `python scripts/build_master_tables.py <phase3 tables 目錄>`
   - `python scripts/p3e_val_table.py`
   - `python scripts/tradeoff.py`
4. **合併:** `python scripts/merge_csv.py ALL_EXPERIMENTS.csv`(讀 `sections/rows_*.csv`);`assemble_summary.py` / `assemble_report.py` 組合文件。

所有叢集操作都是唯讀，不會改 controller 或 Slurm 排程。
