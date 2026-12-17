# 來源對照(PROVENANCE)

- 研究 repository commit:`d26670d716ee7cef1159a54ddb70ff00e295d206`(本地研究 repo,無公開 remote;`VERSION.json` 記錄它,工作樹乾淨)
- 同步時間:2026-12-16(上一次是 2026-12-13,commit `c015f9d628ef638917f79de88bd92d063af85481`)
- 公開檔案:`tnft/`、`configs/`、`scripts/`、`tests/`、`third_party/DiffusionNFT/`(授權與來源見該資料夾的 README)
- 不公開的檔案與原因:
  - `scripts/deploy.py`:cluster deployment
  - `scripts/eval_extension.py`:held-out evaluation tools
  - `scripts/eval_extension_laptop.py`:held-out evaluation tools
  - `scripts/eval_extension_listen.py`:blind-listening set
  - `scripts/eval_extension_regen.py`:held-out regeneration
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

## 2026-12-16 同步(Phase 22 的 10 秒研究需要)

- 更新(研究版較新):`tnft/credit.py`(加入 A8 批次 credit)、`scripts/train.py`、`scripts/gradient_diagnostics_v2.py`、`tests/test_gradient_diagnostics_v2.py`、`tests/test_joint_projection.py`、`tests/test_lambda_schedule.py`、`VERSION.json`。
- 新增:`scripts/a8_offline.py`、`scripts/benchmark_r2_microbatch.py`、`scripts/efficiency_log_audit.py`、`tests/test_batch_credit.py`、`tests/test_r2_microbatch_benchmark.py`。
- 新增 `scripts/eval_extension_signal.py`:純 numpy 的音訊診斷指標(靜音、淡出、削波、頻譜平坦度等),10 秒評估 `research/study10s/eval/eval10.py` 的 `signal` 指標需要它。檔案不含 held-out 種子、prompt 或結果,所以改為公開(之前列在不公開清單)。
- `configs/standard_nft.json` 是**逐位元**照研究版存放(`.gitattributes` 設 `-text`,位元組含 CRLF):`train10.py`、`gen10.py` 與 `pipeline/` 都以它的 sha256 為 pin,換行被改掉就會被拒絕。
- `VERSION.json` 改為納入版本控制(`.gitignore` 不再排除):訓練器會把它寫進每個 run 的 manifest,`pipeline/` 也會複製它。
- `scripts/research_matrix.py`:仍與研究版相同,只有叢集節點名稱換成 lane0–lane2。
- `third_party/DiffusionNFT/`:上游官方實作 `scripts/train_nft_sd3.py` 與 `LICENSE`(Apache-2.0,NVlabs/DiffusionNFT,commit `cbb14f84b8312b620390dfcbe2fab69c1383b104`),原檔未修改,只供對照;論文 HTML / 文字檔不重散布。本專案不 import 它,也沒有對它打 patch。
- 與 `research/study10s/train/train10.py` 的 `REVIEWED_SOURCES` 逐檔核對:9 個被 pin 的訓練器檔案 sha256 全部相同。
- 測試(2026-12-16,叢集 CPU Linux、Python 3.12.3、torch 2.10.0):`tests/` 401 passed、2 skipped、2 failed。兩個失敗在研究 repo 也一樣,不是同步造成:
  - `test_rubric_fork.py::test_snapshot_credit_revision_is_reviewed`:這個測試釘住的 `tnft/credit.py` 雜湊(30 秒 fork 審查的 OLD / NEW 兩版)落後於部署的版本(`66b747dd…`,Phase 22 已審查並 pin 在 `train10.py`)。要決定是把新版加入 fork 審查,還是維持舊測試。
  - `test_r2_microbatch_benchmark.py::test_ragged_real_benchmark_kernel_matches_independent_scalar_oracle`:單獨跑會過(2 passed),整個 suite 一起跑時 loss 差 1.8e-7(與測試順序有關,原因未深究,懷疑是先前的測試改了 torch 預設 dtype)。
  - Windows 上另有 4 個 `test_rubric_worker` 失敗(`os.killpg` 只有 POSIX 有),Linux 上全過。
