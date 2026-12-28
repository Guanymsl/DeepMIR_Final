# study10s 客觀評估套件(eval10)

**狀態(2026-12-16 更新):** 程式與合成訊號單元測試通過(12/12)。真實 10 秒結果已有。
- A0 面板與 BoN 候選池在 RTX 5070 Ti 上生成(job 1500):20 個 prompt × k 0–15,共 320 首。
- eval10、clap_hw3_10s、vocal_check 已在這 320 首上跑完;結果見 `../docs/BENCHMARK_10S.md`。
- 下文提到的 SMOKE 片段只用來測試管線，那些數字不是結果。

## 1. 老師指定的三項必測指標:**未確認**

檢查範圍:10 份 `lecture*.pdf`、`課本簡報/`、`課本.pdf`、HW3 規格 pptx 與 README、`final_project` 的 docs/notes/README 與 git log,以及 `study10s/docs`、`milestone_2026-12-15`、`slides_2026-12-15`。

- **沒有任何來源明確寫出「期末專題必須報告這三項指標」。**
- `lecture01_intro.pdf`(約第 26、32 頁)只有期末專題的時程與配分(「Final Project (40%)」),沒有列任何指標。
- 唯一由老師/助教列出「必做三項」的是 HW3 規格 pptx:
  - slide 4:「FAD, CLAP, KL (must do)」,另有「MQAScore (optional)」;
  - slide 6:「av-benchmark (FD-VGG, KL-passt, CLAP)」;CLAP 要用 `music_audioset_epoch_15_esc_90.14.pt`。
  - 但這是 HW3 作業的規定,沒有任何文件把它延伸到期末專題。
- 團隊自己的紀錄只寫「待確認」:
  - `study10s/docs/PLAN_10S.md` 第 7、79 行:「老師指定的三項必測指標名稱待確認」;
  - `final_project` commit 523e314:「the three required metrics are still pending」。
- 候選:**FD-VGGish / KL-PaSST / CLAP(HW3 checkpoint)**。這只是旁證推論(同一門課、同一種 text-to-music 任務、恰好三項),不是確認。
- **需要向老師或 12/15 meeting 的出席者確認。** 確認前,本套件不省略也不替換任何指標。

## 2. 用法
```
python smoke_build.py                      # 只用於管線測試:把 30 秒音訊裁成 10 秒 SMOKE 片段
python eval10.py --clips <gen10 輸出的 arm 資料夾> --out <dir> --label PROVISIONAL [--device cuda|cpu]
     [--metrics signal,audiobox,clap_unfused,muq,refaudio[,clap_general]]
     [--hw3-clap-csv f] [--mqascore-csv f] [--newrm-csv f]      # CSV 欄位:example_id,k,value
python paired.py --a A0/per_clip.csv --b A3/per_clip.csv --out paired.json   # 差值 = B − A
python -m unittest test_eval10 -v          # 合成訊號單元測試,只用 CPU
```

**輸入**
- gen10 產生的 `<example_id>_k<k>.wav`:48 kHz,長度必須剛好 10 秒,否則拒絕執行,不會自動補零;
- 對應的 `.json`。
- Caption 與 ytid 從 gcca prompt manifest(`gradient_eval`、`policy_train`)經 `splits10.load` 讀取。凍結的 final 集合會被拒絕。

**啟動前的檢查**:如果 JSON 帶有 `wav_sha256` / `prompt_sha256`(gen10 Phase 17b 起會寫),逐一核對,不符就停止。

**輸出**
- `per_clip.csv`:每首的原始值;
- `summary.json`:
  - 每項指標的 mean、SD(ddof=1)、n;
  - 集合層級指標:FD、diversity;
  - 每個評估器的 repo/revision/權重 sha256、套件版本,以及所有被重用原始碼的 sha256;
  - N/A 原因;
  - `label`。

**GPU 與快取**
- 用 `eval_std/core.gpu_acquire`(`LAPTOP_GPU_LOCK.json` + mutex)取鎖。被別人持有時每 60 秒重試,不會搶鎖。
- 只用 CPU 的 signal 會在取鎖之前先跑;鎖在 `finally` 裡釋放。
- 快取放在 `<out>/cache/`。只有在 wav sha256、評估器身分、caption sha256 三者都相符時才會重用,寫入是原子的。

## 3. 指標定義(全部重用既有評估器,沒有重寫)

| 欄位 | 定義 | 來源 |
|---|---|---|
| `sig_rms, sig_peak, sig_crest_db, sig_clipping_ratio(|x|≥0.999), sig_silence_fraction(50 ms 幀 RMS<1e-3), sig_trailing_silence_s, sig_trailing_silent_seconds_1s, sig_last_active_s, sig_flatness/hf/uhf_ratio_all` | 原定義不變 | `TNFT/scripts/eval_extension_signal.signal_metrics` |
| `sig_body_db_10s, sig_last1_db, sig_last1_rel_db_10s` | 10 秒專用版:body = [1, 9) s,last1 = [9, 10) s,rel = last1 − body(dB)。30 秒版的 body [5, 25) 在 10 秒 clip 上是空集合,所以不輸出那些鍵 | 同上的 `level_db` |
| `ab_CE/CU/PC/PQ` | Audiobox Aesthetics,16 kHz 單聲道,剛好 1 個 10 秒視窗 | `eval_std/extract.Audiobox` → `final_project/rm/audiobox_features.py` |
| `clap_laion_unfused` | (a) `laion/clap-htsat-unfused` @ 8fa0f1c(正式 gen10/holdout 用的同一份)。整段 10 秒 = 1 個 CLAP 視窗;caption 最多 77 token;L2 正規化後取 cosine | `gcca/evaluation/clap.ClapScorer` |
| `clap_hw3_music_audioset` | (b) HW3 指定的 `music_audioset_epoch_15_esc_90.14.pt`(laion_clap)。**本機 N/A**,原因見第 5 節;可用 `--hw3-clap-csv` 匯入 | HW3 `scripts/run_clap.py` 協定 |
| `clap_laion_larger_general` | 額外欄位,需自行加開。是 final_project `scorers.py` 用的 checkpoint;本機權重不完整,目前 N/A | 同 ClapScorer |
| `muq_mulan` | MuQ-MuLan-large @ 2e01c79。24 kHz,整段 10 秒的音訊嵌入與 caption 嵌入的 cosine | `eval_std/extract.Muq` 的 loader |
| `kl_passt_softmax` | KL(softmax(ref) ‖ softmax(gen)),527 個 AudioSet logits。ref = 同一個 ytid 的 MusicCaps 10 秒標註段 | `gcca refmetrics.kl_softmax_pairs` |
| `kl_passt_sigmoid_avbench` | 次要指標:av-benchmark 的 "kl_sigmoid"(只有正類那一項) | 同上 |
| `fd_vggish_whole10s`(summary) | **FD on n clips, not standard FAD.** VGGish(av-benchmark port)取每首 10 幀 × 128 維,所有幀合併後算 Fréchet distance。只用有參考音訊的 clip | `refmetrics.FeatureExtractor` + `fad` |
| `diversity_*`(summary) | 平均兩兩 cosine 距離。`across_prompts` = 在同一個 k 內比較不同 prompt,再對 k 取平均;`within_prompt` = 同一 prompt 不同 k 之間,再對 prompt 取平均。在 CLAP、MuQ、VGGish 幀平均三種嵌入上各算一次 | `eval_std/metrics.mean_pairwise_cos_dist` |
| `inference_s` | 直接讀 JSON 的 `generation_seconds`(gen10 Phase 17b)。這是 `gen.sample` 的牆鐘時間,第一首含暖機;不同 GPU 的數值不可互比 | gen10 |
| `mqascore` | 本機 N/A,可用 `--mqascore-csv` 匯入 | HW3/vendor/MQAScore |
| `newRM` | **空的佔位欄位**,等新的團隊 RM 交付 | — |
| `gen10_oldRM_mean, gen10_CLAP_center10s` | 照抄 gen10 JSON 的參考欄位。舊 RM 只作參考;gen10 的 CLAP 應該和 `clap_laion_unfused` 幾乎相同,可當交叉檢查 | gen10 |

**FD-VGGish 版本:**
- 標準版 `refmetrics` 取 20 秒曲目的 [5, 15) s,保持不變,本研究不使用。
- 本研究用 `whole_clip_10s_v1`:mono → 去 DC → 重取樣到 16 k / 32 k → 剛好 10 秒,不裁切。
- 參考集合:課程 MusicCaps 壓縮檔 `HW3/musiccaps-1.zip` 中,被評估 prompt 的 ytid 對應的 10 秒標註段,每個 prompt 一段。
  - zip 的 sha256 06784ceb… 與 gcca `eval.yaml` 的 pin 相符。
  - dev_panel 的 20 個 ytid 已逐一核對,全部都在壓縮檔內;
  - gcca manifest 記錄有 18 個 ytid 不在壓縮檔內;遇到這種 prompt,KL 留空,FD 也排除它,並把數量記在 summary。
- n = 20 時,128 維的共變異數是用約 200 幀估出來的,FD 偏高且很不穩定。**只能用於同一組 prompt 之間的相對比較。**

**KL-PaSST:**
- 協定相符的參考音訊存在。dev_panel 的 prompt 本身就是 MusicCaps caption,有 ytid,與 gcca 正式協定一樣用原 caption 的標註段配對。
- 所以 KL-PaSST 會計算,不是 N/A。

## 4. paired.py
- 對每個指標,取兩組在相同 (example_id, k) 上的差值 B − A。
- 先在每個 prompt 內對 k 取平均,再對 prompt 取平均。
- 信賴區間:以 prompt 為單位的配對 bootstrap(同一 prompt 的各個 k 一起被抽到),B = 10000,seed 0,95% percentile CI。
- 只出現在其中一組的列只計數,不補值;兩組 seed 不同的列會排除並計數;重複列直接報錯。
- 20 個 prompt 時,percentile CI 會略為偏窄。

## 5. N/A 與原因
- **CLAP(b),HW3 music checkpoint:**
  - `lukewys/laion_clap` @ b370834 的 `music_audioset_epoch_15_esc_90.14.pt` 有 2,352,471,003 bytes,超過約 2 GB 的下載上限,本機也沒有 `laion_clap` 套件;
  - HW3 README 記錄的 sha256 是 fae3e9c0…;
  - 請在叢集上依 `HW3/scripts/run_clap.py` 的協定計算,再用 `--hw3-clap-csv` 匯入。協定:去 DC、48 kHz、前 10 秒,對 10 秒 clip 就是整段。
- **`laion/larger_clap_music` 不能拿來代替(b),權重是壞的,本次重新驗證:**
  - 檢查對象:revision a0b4534,`pytorch_model.bin` sha256 5c289311…;
  - text tower 的 LayerNorm 權重全部剛好是 1.0,代表沒訓練過;
  - 6 句不相干的 caption,嵌入之間的 cosine ≥ 0.9993;
  - 8 首 smoke clip 的音訊嵌入兩兩 cosine 平均 0.968(對照組 clap-htsat-unfused 是 0.539);
  - 載入時沒有 missing key,所以問題出在發布的權重本身,不是 key 對不上;
  - 詳見 `larger_clap_music_check.json`。驗證用的 776 MB 檔案已刪除。
- **MQAScore:** `HW3/vendor/MQAScore` 有程式碼,但需要 Qwen3-Omni-30B 或 Music Flamingo 的權重(數十 GB、≥ 24 GB VRAM),本機沒有,RTX 4050 也跑不動。可用 `--mqascore-csv` 匯入叢集的結果。
- **`clap_laion_larger_general`(額外欄位):** 使用者 HF 快取裡只有 config/tokenizer,權重是一個 10 MB 的 `.incomplete` 檔(12/15 14:35,不是本次留下的)。
- **`newRM`:** 新的 RM 尚未交付。

## 6. 版本與 checksum(本次執行的實際值,完整清單在每份 `summary.json` 的 `provenance`)

| 評估器 | 權重 / 版本 | sha256 |
|---|---|---|
| Audiobox | `codex_independent_audit/.../audiobox_local/pinned_model/model.safetensors`,audiobox_aesthetics 0.0.4(vendored) | a5a3c241…d014e |
| CLAP (a) | laion/clap-htsat-unfused @ 8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a,pytorch_model.bin(存放在 `weights/hf/`) | 1cd3c601…3219bb |
| MuQ-MuLan | OpenMuQ/MuQ-MuLan-large @ 2e01c796b71dca71b45251384c04cd7b237c9020 | d42ae3f7…dd0444 |
| VGGish | vggish-10086976.pth(torchvggish v0.1 release,存放在 `weights/torch_hub/checkpoints/`) | 10086976…a561f4b(與 pin 相符) |
| PaSST | passt-s-f128-p16-s10-ap.476-swa.pt(PaSST release) | 302903fa…70c2c(與 pin 相符) |
| MusicCaps 參考 | HW3/musiccaps-1.zip | 06784ceb…241cc(與 gcca pin 相符) |
| timm 1.0.30、resampy 0.4.3 | `weights/site/`(`--target`、不裝相依套件,與 gcca third_party 的做法相同) | — |

**套件版本:** torch 2.7.1+cu126、transformers 4.56.1、muq 0.1.0、numpy 2.2.6。

**本次下載的檔案**(合計約 1.2 GB,都放在 `eval/weights/`):VGGish、PaSST、clap-htsat-unfused、timm、resampy。

## 7. 驗證
- `test_eval10.py`:12 項,全部 PASS,只用**合成**的正弦波、靜音、雜訊、尾端靜音、方波削波訊號。涵蓋:
  - 訊號統計的解析解;
  - FD 與 KL 的恆等性;
  - diversity 的極端情況;
  - paired bootstrap 能還原已知位移;
  - seed 不符與未配對列的處理;
  - 快取重用;
  - 未知的 metric 群組、sha256 不符、5 秒 clip 會被拒絕。
- **SMOKE 管線測試**(`smoke_build.py` + `smoke_run.sh`,輸出在 `smoke_out/`,label 為 `SMOKE_TEST_CROPPED_FROM_30S_NOT_RESULTS`):
  - 素材:listening pack seed 42 的 A0/A3 共 8 個 prompt;k0 = [0, 10) s,k1 = [10, 20) s 的**裁切**。不是 10 秒生成,也不是獨立樣本。
  - 在筆電 RTX 4050 上全部跑通,取鎖與釋鎖正常;重跑一次數值完全相同。
  - **這些數字不是結果,不能引用。**
- 獨立審查(另一個 agent 只讀審查):
  - 確認 Audiobox 順序、CLAP 視窗、MuQ、KL 方向、diversity、bootstrap 與 GPU 鎖都正確;
  - 指出 6 項問題(provenance 例外、快取鍵、FD 集合、非原子寫入、未知群組、來源 sha 不全),都已修正並補上測試。
- **還沒驗證:**
  - 真實 10 秒 gen10 輸出(資料夾還不存在);
  - `clap_laion_unfused` 與 gen10 `CLAP_center10s` 的交叉比對;
  - HW3 CLAP 與 MQAScore 的匯入路徑:只有 CSV 讀取這段程式,沒有用真實檔案跑過。
