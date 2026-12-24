# A12 Monte Carlo(學校 CPU 叢集,只用 `short` partition)[合成 bandit]

使用者 12/13 11:2x 明確授權用 A12 做數學推導。限制:只用 CPU `short` partition,每任務 1 CPU / 500 MB / 20 分鐘,最多同時 16 個;沒有用 GPU partition;沒有操作實驗室 GPU 或 Codex 的 job。
A12 的系統 Python 3.12 沒有 NumPy,所以程式只用標準庫。

| job | 腳本 | 任務數 | 內容 |
|---|---|---|---|
| 867828 | `run_lambda_mc.sbatch`(REPS = 3) | 2 | smoke test:每任務約 3 秒,輸出正常 |
| 867830 | `run_lambda_mc.sbatch` | 132 | 命題 L2:獨立逐秒 bandit,11 個 λ × {Adam, SGD} × 3 seeds × {clip A = 5, 無 clip},每任務 300 重複 × 3,000 更新 |
| 867847 | `run_shared_mc.sbatch` | 132 | 命題 L2′:K ∈ {3, 8} 個共用參數(餘弦基底),11 個 λ × {Adam, SGD} × 3 seeds,每任務 200 重複 × 3,000 更新 |

**正確性檢查**:`mc_lambda_equilibrium.credit` 與 numpy 批次版逐元素相同(誤差 < 1e-9)。批次版已在 `scripts/math_phase2.py` 驗證等於 `credit_ref`(= repo credit.py)。

**彙整**:`python collect.py out ../results/a12_l2.json`;共用參數版使用 `collect_shared.py`。

**結果**(12:05 全部 COMPLETED,264/264):原始 JSON 與 Slurm log 在 `fetched/`;彙整在 `../results/a12_l2.json`、`../results/a12_l2_shared.json`、`../results/a12_tables.md`;解讀在 `../math/MATH_PHASE2.md`(L2b、L2′、L2c)。
