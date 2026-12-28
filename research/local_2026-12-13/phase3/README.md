# Local Research Phase III(2026-12-13,Claude;Codex 仍是正式唯一 executor)

**範圍。**
- 數學理論、獨立反證、本機 4050 小模型、CPU Monte Carlo。
- 不碰正式 GPU job、正式 ledger、執行中的 snapshot、保留集 prompts 301–600。
- 沒有付費算力。合成結果一律標為 SYNTHETIC。

**從 [`HANDOFF_P3_TO_CODEX.md`](HANDOFF_P3_TO_CODEX.md) 開始讀。**

## 目錄

| 路徑 | 內容 |
|---|---|
| `HANDOFF_P3_TO_CODEX.md` | 增量交接:3 個候選、數學、真實資料、合成、patch、驗收、限制 |
| `math/MATH_PHASE3.md` | 主推導:N1、K1–K4、K2/M1、R1/P1/S1、C1/C2、A1/A2/D1、§7 比較、§8 反例表;獨立審查的更正都已寫入 |
| `math/CLAIMS_P3.md` | 交給獨立 MC 驗收的命題清單 |
| `results/POOLED_STD.md` | pooled std 的公平比較數學(P1)、MC、真實 matched RMS、驗證設計 |
| `results/REAL_GRADIENTS.md` | 真實 LoRA 梯度三層尾段分解:定義、交叉項、檢定、限制 |
| `results/REAL_CREDIT_TAILS.md` | 真實紀錄 reward 的 credit 重尾,以及 prompt 尺度異質 τ |
| `results/SYNTH_RESULTS.md`、`SYNTH_TABLE.md`、`SYNTH_SCREEN1.md` | 合成結果(SYNTHETIC) |
| `results/mc/` | 獨立 MC 驗收(`MC_VERIFICATION.md`)、adaptive λ MC、pooled 理論 MC |
| `results/INDEPENDENT_REVIEW_P3.md` | 獨立審查報告;`review/` 為審查者的檢查程式 |
| `patches/` | weighted projection 與 reward_time_weights v2(含 `local_only`);都有測試與 diff,未套用 |
| `synth/` | 合成 flow-matching 測試床、GPU/CPU pool、supervisor、checkpoint 續跑、ETA |
| `RUNNER.md` | 背景運算持久化的做法與驗證 |
| `logs/STATUS.md`、`logs/ETA.md` | 同步當下的運算進度快照 |
| `FILE_INDEX.md` | 每個公開檔案的大小與 SHA-256 |
| `LOCAL_ONLY_P3.json` | 留在本機的檔案與雜湊 |

## 重現

**未公開的部分。** `vendor/` 是 Codex 的 `credit.py` / `objective.py` 唯讀釘選副本,沒有公開,其中一份是 Codex 未提交的工作樹;合成程式與部分 patch 會 import 它們。

| 檔案 | 來源 | sha256 |
|---|---|---|
| `vendor/credit_a702250.py` | TNFT a702250 的 `tnft/credit.py` | 見 `LOCAL_ONLY_P3.json` |
| `vendor/objective_a702250.py` | TNFT a702250 的 `tnft/objective.py` | 見 `LOCAL_ONLY_P3.json` |
| `vendor/credit_codex_worktree.py` | Codex 未提交的工作樹(含 `batch_credit_weights`、`RunningRewardStd`、`joint_projection`),12/13 18:2x 讀取 | 不公開(Codex 尚未提交) |

**步驟。**
1. 放回 vendor 檔案後,執行 `python synth/synth_flow.py --prepare --cache cache/synth_v1` 重建合成模型(base flow 與學習 RM),再用 `synth/run_pool.py` 或 `synth/supervisor.py` 跑設定檔。
2. 真實資料腳本(`scripts/real_*.py`)與部分審查腳本(`review/`)讀 Phase II 的 log loader(`../phase2/`)與 Codex 封存的梯度;後者是開發資料,不在這個樹裡。
