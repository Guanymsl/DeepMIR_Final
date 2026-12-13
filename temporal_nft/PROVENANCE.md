# 來源對照(PROVENANCE)

- 研究 repository commit:`c015f9d628ef638917f79de88bd92d063af85481`(本地研究 repo,無公開 remote)
- 同步時間:2026-12-13 02:15 台北標準時間
- 公開檔案數:64(`tnft/`、`configs/`、`scripts/`、`tests/`)
- 不公開的檔案與原因:
  - `scripts/deploy.py`:cluster deployment
  - `scripts/eval_extension.py`:held-out evaluation tools
  - `scripts/eval_extension_laptop.py`:held-out evaluation tools
  - `scripts/eval_extension_listen.py`:blind-listening set
  - `scripts/eval_extension_regen.py`:held-out regeneration
  - `scripts/eval_extension_signal.py`:held-out evaluation tools
  - `scripts/eval_extension_stats.py`:held-out evaluation tools
  - `scripts/holdout.py`:held-out evaluation seeds; private until blind listening ends
  - `scripts/launch_direct_control.py`:cluster scheduling
  - `scripts/launch_frozen_pilots.py`:cluster scheduling
  - `scripts/listening_study.py`:blind-listening answer keys
  - `scripts/pull_results.py`:cluster transfer
  - `scripts/pull_weekend_report.py`:cluster transfer
  - `scripts/recover_frozen.py`:cluster operations
  - `scripts/release_research.py`:cluster scheduling
  - `scripts/status.py`:cluster operations
  - `scripts/submit_cfg1.py`:cluster scheduling
  - `scripts/submit_research.py`:cluster scheduling
  - `scripts/weekend_eval.py`:evaluation seeds and signed cache; private until blind listening ends
  - `tests/test_eval_extension.py`:tests the private evaluation extension
  - `tests/test_rubric_eval_cache.py`:tests the private evaluation cache
  - `scripts/*.slurm`:cluster scheduling
- 公開版與研究版的差異：`scripts/research_matrix.py` 的叢集節點名稱換成 lane0–lane2;其餘逐位元相同。

- 公開版的測試：依賴不公開模組的測試無法在此執行;完整測試在研究 repo 與叢集 snapshot 上執行(數字見報告第 8 章)。

## 訓練效率驗證增量

- 2026-12-13 同步了研究 commit `f79484851da96e4880e075f1ccdcc17a3287742a` 的 `scripts/efficiency_replay.py`。腳本用合成輸入核對 NFT microbatch 的 loss、gradient、optimizer、old policy、RNG 與 checkpoint 恢復。正式 ACE-Step 吞吐仍待實測。

## Phase II 程式增量

- 2026-12-13 同步研究 commit `2faead6c14f547302bcf2a916b3b0e2611ed9fec` 的 λ 排程預算檢查，以及同一批輸入下比較不同 λ 的 Matched Gradient 控制和回歸測試。
