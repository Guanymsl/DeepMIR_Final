# HANDOFF_EVALUATION_TO_CODEX(2026-12-14)

**一句話。** 共用評估程式 `eval_std/` 已可在叢集執行,且通過本機驗收:單元測試、RM 對照、Audiobox 重現。**這只代表 pipeline 完成,不代表 benchmark 完成。**
- 本機只評估得到 2560 首、兩個 seed 的 40 prompt 重生音訊,以及 Codex 的配對集。
- 標準 FAD、CLAP score、KL-PaSST 與所有 300 prompt 正式集,都要在叢集上跑。

**依使用者 12-14 決定:**
- Tier S(fadtk、VGGish、PaSST、CLAP music)全部由 Codex 在叢集執行,不占筆電磁碟;
- 公平 lr tuning 優先於增加 A6 seed(見 `review/BASELINE_FAIRNESS_REVIEW.md` §0、§7)。

**發布狀態(12-14 上午,提前交接):**
- 依使用者要求,lr tuning 協定、評估依賴與 reference statistics 資訊先行公開。
- 1574 段的正式數字與獨立審查結果完成後,再增量更新 `BENCHMARK_RESULTS.csv` 與 `METRIC_RELIABILITY.md` §9。
- 在那之前,`BENCHMARK_RESULTS.csv` 若存在,只含狀態列,沒有新數字。

## 1. 請 Codex 依序做的事

| 優先 | 工作 | 產出 | 驗收 |
|---|---|---|---|
| 1 | **公平 lr tuning**(A1、A3、A6 同一套程序;A2 修正版 smoke 通過後加入) | 各方法的 lr–效果曲線,以及各自最佳 lr 下的 3 seed 確認 | 依 BASELINE_FAIRNESS_REVIEW §7 預先登錄的規則選 lr;同 lr 與各自最佳 lr 兩種比較都要報 |
| 2 | 檢查 `fadtk/stats/fma_pop.npz` 的鍵(§3) | 鍵清單,以及每個模型「有 / 無」統計量 | 只有用真實 reference 算的才叫 FAD |
| 3 | 叢集跑 `eval_std`:各 arm × 里程碑 × seed 的 development 300 prompt(§2) | `cache/` 與 `results/` | `validate_manifest.py` 回傳 0;RM 對照誤差 ≤ 0.003 |
| 4 | Tier S:fadtk FAD-CLAP-music、FAD∞、VGGish、FD-MERT(L12 與 L4);CLAP score(larger_clap_general 與 stable-audio-metrics 版本) | 每個 arm 的絕對值、Δ vs A0、n、seed 數 | 依 `EVALUATION_PROTOCOL.md` Tier S 原樣執行,不改定義 |
| 5 | 補生成(§4) | 缺的 WAV | 生成 seed 規則不變 |
| 6 | KL-PaSST | 不跑,維持 blocker B11 | 不得以非配對音訊替代 |

## 2. 在叢集執行 `eval_std`

所有路徑都由環境變數覆寫(`eval_std/core.py`);程式只寫入 `EVAL_CACHE`。

| 變數 | 指向 |
|---|---|
| `EVAL_BASE` | 研究根目錄(manifest 中 `path` 的相對基準) |
| `EVAL_TNFT` | TemporalDiffusionNFT(提供 `eval_extension_signal.py`) |
| `EVAL_GCCA`、`EVAL_RM_CODE` | RM 程式(`RewardScorer`)與 `audiobox_features.py` |
| `EVAL_AB_VENDOR`、`EVAL_AB_MODEL` | Audiobox vendor 程式碼與固定權重目錄 |
| `EVAL_CACHE` | embedding 快取(每 1000 段約 0.8 GB,主要是 MERT frame) |
| `EVAL_GPU_LOCK_DIR` | 只在筆電上使用(§6) |

步驟:
1. **建 manifest。**
   - 欄位:`uid,set,budget,arm,training_seed,example_id,generation_seed,transform,caption,path`。
   - `uid = sha1(f"{path}|{transform}")[:16]`(`core.uid`)。
   - 本機版 `build_manifest.py` 只認得本機目錄;叢集請用同樣欄位自行產生,`set` 名稱建議用 `dev300:<budget>:<arm>:s<seed>`。
   - **`arm`、`training_seed` 必須取自 checkpoint sidecar(實際載入的 LoRA 路徑),不可取自資料夾名稱。**
     - 本機在 12-14 發現 `R0_s50_switch_1280` 的資料夾名稱與內容不符:
       - `switch_vs_fixed_A6/A6` 實為 A6→A3 退火;
       - `switch_vs_fixed_A6/A3` 實為固定 A6;
       - `switch_vs_fixed_A3/A3` 實為固定 A3。
     - 用 sidecar 的 checkpoint 名稱重建後,uid 集合不變、標籤修正(`build_manifest.py` 的 `pair_arm`)。
     - 驗收方式:逐檔核對 sidecar 的 checkpoint 名稱(216 段已由獨立審查核對:`switch_vs_fixed_A6/A6` = `codex_s50_r0_a6_to_a3_1280`、`switch_vs_fixed_A6/A3` = `monday_budget2560_A6_s50`、`switch_vs_fixed_A3/A3` = `monday_budget2560_A3_s50`)。原本寫的「三組 RM 差值可加」是恆等式,偵測不到標錯,已作廢(m9)。
2. **驗證。** `python eval_std/validate_manifest.py manifest.csv --allowed-ids dev_ids.txt --check-audio`
   - `dev_ids.txt` 只放候選清單前 300 個 id。驗證器本身不讀候選清單,因此碰不到第 301–600 個。
3. **抽取。** `python eval_std/extract.py --manifest manifest.csv`(可續跑,已存在的 uid 會跳過)。
4. **報表。**
   - `python eval_std/report.py` 目前寫死本機的集合名稱。叢集版請沿用 `paired_block`、`fd_suff`、`kid_perm`、`fd_inf_clips` 這些函式,不要另寫一套。
   - 統計規則見 `METRIC_RELIABILITY.md` §10。
5. **測試。** `python tests/test_eval_std.py`,應印出 ALL PASS。

本機實測速度(RTX 4050 Laptop,每段 30 s;signal 為 CPU,與其他 CPU 工作同時跑):
- mert 0.5 s、audiobox 約 1 s、aime 約 0.5 s、signal 約 1.8 s;
- muq 於本日抽取完成後補記。

## 3. 依賴與權重規格(本機驗證過的版本)

**`eval_std` 環境。**
- Python 3.11.9、torch 2.7.1+cu126、torchaudio 2.7.1、transformers 4.56.1、huggingface_hub 0.34.4;
- numpy 2.2.6、scipy 1.16.1、soundfile 0.13.1、librosa 0.11.0、safetensors 0.8.0、muq 0.1.0。

| 評估器 | 權重 | 固定方式 | 授權 / 備註 |
|---|---|---|---|
| MERT | `m-a-p/MERT-v1-95M` | HF snapshot `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5` | `trust_remote_code`;存 layer 4/8/12 |
| MuQ-MuLan | `OpenMuQ/MuQ-MuLan-large` | revision `2e01c796b71dca71b45251384c04cd7b237c9020` | **CC-BY-NC**。huggingface_hub 0.34.4 下 `from_pretrained` 會失敗,程式自動改用手動載入(strict state_dict) |
| Audiobox Aesthetics | Codex 固定的本機副本 | `model.safetensors` 的 sha256 `a5a3c2412649cc2384ec525ffd5180ce6c4778f43bed6108e0a1303de04d014e` | 缺 `rich` 時程式會自動 shim |
| AIME RM | GCCA `rm_head.pt` | sha256 `cd81ecea103bab88f10d3e153bb6407dca6125f50696178e676dbc0399ecb2a2` | 即訓練 reward,**不是獨立評估器** |

**Tier S 需要獨立環境。** stable-audio-metrics 固定 torch 2.1.0 與 transformers 4.34.0,和 fadtk 1.1.0 的 `torch>=2.3` 衝突。

| 工具 | 版本 | 權重 |
|---|---|---|
| fadtk | 1.1.0(PyPI,2025-05-23;Python 3.10–3.13) | clap-laion-music:`music_audioset_epoch_15_esc_90.14.pt`(HF `lukewys/laion_clap`);VGGish:torch.hub `harritaylor/torchvggish`;MERT:`m-a-p/MERT-v1-95M`(**fadtk 沒有固定 revision,請記錄實際載入的 commit**) |
| stable-audio-metrics | main(MIT),只支援 GPU | `hear21passt` @ `3d4e7cf`;CLAP 用 630k-audioset-fusion |

**Reference。**
- fadtk 套件內附 `fadtk/stats/fma_pop.npz`(82,302,832 bytes,blob `dcb4a88`,2023-10-26)。
- 請先執行:
  ```
  python -c "import numpy as np, fadtk, pathlib; print(np.load(pathlib.Path(fadtk.__file__).parent/'stats'/'fma_pop.npz').files)"
  ```
- 有鍵的模型直接執行 `fadtk <model> fma_pop <eval_dir> [--inf]`;缺的模型才下載 FMA-Pop 音訊(4,839 首)。
- 統計量建立的時間早於目前的 HF 權重,請同時記錄載入權重的 sha256。若 fadtk 版本或權重與統計量建立時不同,在結果中註明。

**本機 FD-MERT 不是 fadtk FD-MERT。** 本機是三段 10 s 輸入、每 5 個 frame 取 1;fadtk 是整段 30 s 一次輸入、用全部 frame。逐項比較見 PROTOCOL Tier S 表。正式的 FD-MERT 一律用 fadtk 計算。

## 4. 最小生成需求

| 需求 | 規模 | 理由 |
|---|---|---|
| 各 arm(A0、A1、A2、A3、A6、A6_perm、固定 λ 0.25、退火、B1;之後是 RobustNorm 與新方法)× 里程碑 640 / 1280 / 2560 × **≥ 3 個訓練 seed** | development 300 prompt | 方法層級推論;n = 3 時 sign-flip 檢定的最小 p 為 0.25,因此正式結論需要更多 seed,或改用 prompt 層級的配對 |
| 40 個重生 prompt 各多生 1 個生成 seed | 每 arm 每 seed 40 首 | 同 prompt diversity(B9) |
| 配對集補上 caption(example_id、generation_seed 已可從 sidecar 讀到) | 現有 pair320 / pair1280 | MuQ / CLAP 文字相似度(B7) |

生成 seed 規則不變:`seed_for("formal_holdout", seed, example_id)`。重生 prompt 是 `seed_for("eval_ext_regen", id)` 最小的 40 個。

## 5. 本機已完成與未完成(2026-12-14)

| 項目 | 狀態 |
|---|---|
| 1,656 列 manifest(regen2560 320、反事實 1,120、pair1280 120、pair320 96;去重後 1,576 段) | 抽取中,watchdog 保護 |
| 反事實 14 種 × 80 首 base | 抽取中;敏感度表在 `results/COUNTERFACTUAL_SENSITIVITY.csv` |
| 統計可靠性:R1–R9 理論與合成驗證 | 完成(`METRIC_RELIABILITY.md`);真實 embedding 部分待抽取完成 |
| Tier S、CLAP score、KL-PaSST | 未做(叢集;KL 卡在 B11) |
| 人類偏好 | 無資料(B6) |

## 6. 筆電 GPU 共用 mutex

- 位置:`<EVAL_GPU_LOCK_DIR>/LAPTOP_GPU.mutex`,以 `O_CREAT|O_EXCL` 原子建立,內容為 owner、pid、since。
- 舊的 `LAPTOP_GPU_LOCK.json` 仍保留給相容程式讀取。
- Codex 的筆電腳本請改用 `eval_std/core.py` 的 `gpu_acquire(owner, note, log)` 與 `gpu_release(owner)`。不要只寫 JSON,那樣有競態(12-13 晚上發生過)。
- 規則:
  - 他人持有時等待;
  - 他人的 GPU 行程用量 > 300 MiB 時等待;
  - 持有者 pid 已死的 stale mutex 會自動清除;
  - 溫度 ≥ 85 °C 時暫停。

## 7. 背景執行的可靠性

- 12-13 晚上 01:08,系統從開始選單進入睡眠,直到 09:00 才喚醒;醒來時 Phase III supervisor 與 Phase IV waiter 都已不在,導致 Phase IV 0/50 未啟動。
- 現在的防護:
  - `ops/watchdog.py`:WMI 脫離 session 啟動;
  - 以 `SetThreadExecutionState` 阻擋**閒置**睡眠,不改任何電源設定,結束即釋放;
  - 每 120 s 檢查一次,服務死掉就脫離式重啟(每個服務最多 5 次);若舊 worker 還活著,不重啟,以免重複執行;
  - 寫 `ops/watchdog_heartbeat.json`。
- 各服務本身可續跑:
  - `extract.py` 跳過已快取的 uid;
  - supervisor 與 pool 跳過已完成的 output,run 從每個 eval 點存的 `.ckpt.pt` 續跑。
- **限制:**
  - 使用者手動睡眠或闔上螢幕仍會暫停一切;
  - 重開機/重新登入後的恢復:使用者 12-14 同意後,已註冊一般權限的排程工作 `DeepMIR_ResearchWatchdog`(登入時 + 每 30 分鐘,不喚醒、12-21 自動失效;停用見 `ops/uninstall_task.ps1`)。
