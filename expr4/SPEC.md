# Expr4｜用 M3 微調 ACE-Step 1.5 的生成品質評估

你是接手全新 workspace 的 Claude。請直接依本文件從零實作、執行、除錯、驗證並交付完整實驗。沒有其他對話或本地程式可依賴。先讀完全文，再盤點硬體、網路、模型與資料。請一次完成所有能自動化的步驟，通過小規模測試後直接繼續正式實驗。若有真實阻礙，列出缺少的檔案、預期位置、錯誤和恢復指令，並繼續不受影響的工作。使用繁體中文回報，圖表與盲測介面使用英文。

## 1. 研究問題與比較組

比較使用同一個 frozen M3 reward model 訓練的 DDPO 與 DiffusionNFT，觀察兩者相對於原始 ACE-Step 1.5 的音樂生成品質、文字一致性及人類偏好。只做本次 Expr4，不重跑 Expr1–3。此設計可以比較演算法與原始生成模型，無法單獨估計 M3 相對其他 RM 的效果。

| ID | 生成模型 | 微調 | Reward | 初始 learning rate |
|---|---|---|---|---:|
| A0 | ACE-Step 1.5 Base | 無 | 無 | — |
| A1 | 同一 Base | DDPO + LoRA | M3 | 6e-4 |
| A3 | 同一 Base | DiffusionNFT + LoRA | M3 | 1e-4 |

兩組各自從相同 Base 和相同 LoRA 初始狀態出發，不能接續另一組的權重。全程純器樂、每首 10 秒、單一實驗 seed 42。不要加入其他組別、人工 corruption、Best-of-N、額外 reward shaping 或大規模調參。

## 2. 先確認依賴與實作來源

- M3 repo <https://github.com/Guanymsl/Robust_RM>。先 clone，讀 README、config、checkpoint loader、特徵抽取及推論流程。M3 是以 TuneJury 為基礎，結合人類偏好、原始與劣化排序、劣化程度排序的 Expr2 模型。以 repo 確認最終 M3 的版本、權重、backbone、取樣率、文字處理、分數方向及尺度。優先呼叫原始 inference code。不得假設 repo 含所有權重，不得用隨機初始化或其他 RM 替代。若需私人檔案，提供設定路徑或環境變數，勿將 token 寫進程式或報告。記錄權重來源與已知授權狀態，未確認者如實標註。
- ACE-Step <https://github.com/ace-step/ACE-Step-1.5>。使用官方 1.5 Base 權重及相容的生成流程，禁止改用 Turbo。確認 instrumental 設定、空歌詞處理和實際輸出長度。固定 VAE、文字編碼器與生成 backbone，只更新生成模型指定模組的 LoRA。M3 全程 eval 且無梯度。
- MusicCaps <https://huggingface.co/datasets/google/MusicCaps>。先確認資料欄位與可用的原始音訊來源。不可假設 metadata 已包含可播放音檔。
- 查閱 DDPO 原論文 Training Diffusion Models with Reinforcement Learning、DiffusionNFT 的原論文與作者實作，以及 ACE-Step 的 scheduler。請在 METHODS.md 附可核對的來源連結、commit、核心公式、實際修改與程式位置。這個 workspace 需要自行建立兩個 trainer，不假設 M3 repo 已提供它們。

DDPO 必須說明如何將 flow matching 轉為可計算 transition likelihood 的隨機 rollout，驗證 sampling 與 replay 的時間步、轉移均值、variance 和 log-prob 一致，保留 old policy 資訊，正確實作所選 DDPO 版本的 policy objective。不能直接為確定性 ODE 步驟假設任意 log-prob。DiffusionNFT 按原始方法實作 forward noising、reward 轉換、正負分支、policy 參照與更新方式，明確對應 ACE-Step 的時間參數和預測目標。不可用一般 reward-weighted MSE 或 supervised LoRA 冒充任一演算法。必要適配與尚未驗證之處均須記錄。

## 3. 純器樂與資料切分

先按來源去重，固定 seed 42，鎖定共 320 個互不重複的 prompts。分割前按照 YouTube ID 分組，排除重複 caption、跨 split 相同來源與可確認的重複音訊。只從符合條件的資料抽樣，不要把所有剩餘樣本拿去訓練。

| Split | Prompt 數 | 用途 |
|---|---:|---|
| Train | 200 | 線上生成並微調 |
| Validation | 20 | 監控訓練 |
| Test | 100 | 固定的客觀評估 |
| Human blind test | Test 中的 20 | 沿用同批輸出，不另外抽新資料 |

1. 結合 caption 與 aspect_list，保留明確純器樂描述，處理 no vocals、no voice 等否定語句。排除唱歌、說話、饒舌、合唱、哼唱、其他人聲、訪談、教學與非音樂主導內容。矛盾或不確定的描述保守排除。
2. 先按固定候選順序取得 100 個有效 test references，依來源時間戳截取正確 10 秒。檢查可解碼性、長度、靜音、重複與人聲。使用可驗證的人聲辨識或分離方法輔助，記錄模型、門檻及侷限。可疑樣本在鎖定前按候選順序替補。僅用合法可取得的音訊。若不足 100 筆，回報缺額，不能降低純器樂標準或假造 reference。
3. 其餘來源抽 20 個 validation、200 個 train。兩者可僅使用文字，註明依文字篩選的限制。保存原始 caption 與實際生成輸入。若官方 pipeline 會重寫 prompt，固定或快取重寫結果供各組共用。
4. 生成前從 Test 固定隨機抽 20 題盲測。存下 train.csv、val.csv、test.csv、human_test.csv、候選排除紀錄、dataset_statistics.json 及 dataset_filtering_report.md。保留 sample ID、來源 ID、時間、文字、reference 路徑和 split。驗證 200/20/100、盲測為 test 子集、組間無重疊。鎖定後不得依模型表現更換題目。

## 4. 訓練、驗證與成本

| 設定 | A1 與 A3 共用 |
|---|---|
| Training epochs | 1 |
| Rollout iterations | 200 |
| Prompts per iteration | 1 |
| Group size | 同一 prompt 生成 4 首，不同 seed |
| Optimizer updates 目標 | 200，每組 rollout 對應一次更新 |
| Checkpoint 與 validation | 0、50、100、150、200 |
| 最終比較 | 第 200 輪的固定 checkpoint |

各方法共用相同的 200 個 prompts、單次 shuffle 順序、配對的 seed 表、LoRA 架構及可共用的採樣設定。每個 prompt 只用一輪。每輪使用 M3 對 4 首計分，按演算法計算 loss，累積必要的 microbatch 梯度後更新。保存 raw reward 與實際傳入 loss 的轉換值。若組內 reward 無變異，防止除零並記錄處理方式。

盡可能做到每輪一次 optimizer.step()。若正確演算法確實需要多次內部更新，保持每組 200 輪、800 首的 rollout 預算，分開報告 rollout、backward、optimizer.step() 和跳過的次數。此時 checkpoint 編號按 rollout 輪次，勿把 200 輪誤報為 200 次 optimizer 更新。兩組生成數相同不代表算力相同。

依硬體和官方流程設定 LoRA rank、alpha、dropout、target modules、optimizer、scheduler、weight decay、gradient clipping、precision、累積步數、取樣步數、guidance 和演算法專屬參數。啟動前保存 resolved config，記錄可訓練參數量、實際 GPU、峰值 VRAM、wall time。兩組固定原訂 learning rate，若發生失敗，另存修正版本並記錄差異。

驗證使用固定 20 個 prompts，每題每次一首，跨模型與 checkpoint 配對 seed。先確認初始 LoRA 無效應，再共用 A0 的第 0 輪輸出。後續每 50 輪各驗證一次。監測 M3、CLAP、spectral centroid、高頻能量比例與有效頻寬，記錄頻譜計算方式。過去曾觀察到 M3 偏好部分低通音訊，請監控是否相對 A0 發生頻寬下降。這些診斷只用於分析，不加入 reward 或主要結果表。不能只憑頻寬減少就斷言聽感變差。

預算核對如下，不含 smoke test、重試和額外除錯。

| 階段 | 生成首數 |
|---|---:|
| A1 + A3 訓練 | 2 × 200 × 4 = 1,600 |
| 驗證 | 20 + 2 × 4 × 20 = 180 |
| 正式推論 | 3 × 100 = 300 |
| 盲測 | 沿用 60 首，新增 0 首 |
| 合計 | 2,080 |

保存 loss、reward mean/std、grad norm、learning rate、log-prob 一致性檢查及演算法診斷。發生 NaN、Inf、不可解碼、明顯崩潰或不一致時保留錯誤與最後有效 checkpoint，診斷後重試。不得靜默放寬檢查、事後挑最好 checkpoint 或以提前停止結果冒充第 200 輪。若有未完成組，標明狀態。

## 5. 最終推論與客觀評估

每個 test prompt 只生成一首，每組 100 首，共 300 首 WAV。每題使用不同、可重現的 seed，三組共享同題 seed、輸入、sampler、步數、guidance 及推論流程。使用原始 10 秒輸出，禁止挑歌、reranking、音質修復或按聽感重抽。模型自行產生人聲或音質問題時如實保留並標記。技術性失敗用相同 seed 重試。分別保存 outputs/baseline、outputs/ddpo、outputs/diffusion_nft 與 generation_manifest.csv。各 evaluator 依官方要求轉換格式，原始 WAV 保留。

主表僅使用以下三項。計分前檢查各組與 references 的 ID 完整一一對應，不得分組刪除不利樣本。

- CLAP ↑。固定適合 music-text 的 pretrained checkpoint，以音訊和原始 caption 的 normalized embeddings 計算 cosine similarity，保存逐首分數與 100 首平均，列明縮放方式。
- FAD ↓。固定標準 VGGish FAD 實作與 checkpoint，使用同一批 100 首 references 的 embedding 統計，分別與各組 100 首計算一次集合層級 Fréchet distance。快取 reference features，檢查 covariance 和數值穩定性。不可平均逐首距離。報告小樣本估計的限制。
- KL-PaSST ↓。使用 AudioCraft 或經驗證的 PaSST KL evaluator，比較每首生成音訊與對應 reference 的預測分布。依官方實作記錄 checkpoint、KL 方向、正規化、聚合方式與取樣率。報告平均，支援時保存逐首分數。

所有 evaluator frozen，禁止替代指標冒名或虛構數值。只在設定固定後做正式 test，不用 test 選超參數或 checkpoint。

## 6. 人工盲測

沿用預抽的 20 題 × 3 組，共 60 首。製作可在本機瀏覽器使用的英文盲測頁面，附本機啟動指令，無需外部服務。受試者看到原始 prompt 與三個匿名播放器 A、B、C，可重播、前後切題、保留進度及匯出 JSON 或 CSV。每題分別單選三項，提交時驗證完整性。

1. Which audio do you prefer overall?
2. Which audio has the best sound quality?
3. Which audio best matches the text description?

以固定 seed 隨機排列，每模型在 A/B/C 各位置出現 6 或 7 次。去除檔名與 metadata 的模型身分，公開資料和 JS 均不得包含答案、原始路徑或 checkpoint 名稱。把對應表保存在 public 目錄之外，僅提供 public 給受試者。確認每題各模型恰有一首、解盲能還原原模型。保留匿名 respondent ID 供重複回覆檢查。

- blind_test/public/index.html、questions.json、audio/q01/A.wav 等
- blind_test/private/answer_mapping.csv
- blind_test/responses/ 與 blind_test/README.md

支援匯入多人回答，驗證題號、版本與有效票，排除重複提交並回報。各維度分開統計各模型得票數除以總有效票數，顯示百分比與受試者人數。三選一隨機基準為 33.33%。沒有真實回覆時只產出 Pending 人評表及統計程式，不模擬回答，不阻塞其他步驟。

## 7. 工程與執行

Coding style 照舊，採簡潔、容易追蹤與除錯的研究程式風格。只需一個 CLI 入口 run.py。建議拆出 dataset.py、reward.py、train.py、inference.py、eval.py、blind_test.py、plot.py、algorithms/ 和 configs/。模組不必各自可執行。依賴衝突時可隔離環境，由同一入口調度。

先檢查 GPU、VRAM、磁碟、CUDA、PyTorch、套件與存取權。建立可重現的環境安裝方式。支援模型分階段載入、適當混合精度、gradient checkpointing、offload、特徵快取、進度及 ETA。長任務保留 log 並使用可持續執行的環境。定期保存 LoRA、optimizer、scheduler、RNG、prompt cursor、必要的 policy 狀態及設定指紋。恢復前驗證版本與設定相容，不重跑有效結果。不可因硬體限制偷偷縮減正式規模。

先以獨立暫存資料跑小型 end-to-end smoke test。確認 M3 分數合理、10 秒音訊正常、兩個 trainer 有有效梯度與 LoRA 權重變化、frozen 權重不變、checkpoint 可恢復、評估流程可執行、匿名對應正確。測試資料與正式結果隔離，正式訓練重新初始化。不要等人工確認才接續正式工作。

完成環境準備後，預設由第一條指令串起全部自動化流程，其餘僅供分階段執行、重跑或除錯。

~~~bash
python3 run.py
python3 run.py --stage prepare
python3 run.py --stage train --method ddpo
python3 run.py --stage train --method diffusion_nft
python3 run.py --stage inference
python3 run.py --stage eval
python3 run.py --stage blind_test
python3 run.py --stage plot
python3 run.py --stage human_eval
~~~

最後一條在取得人評後讀取回答，重新輸出人評表與人評圖，不觸發訓練。請實際驗證 CLI 和 resume 行為。

## 8. 表格、圖片與交付

輸出英文學術風格圖表，白底、一致字型與配色，清楚標示單位與方向。PNG 至少 300 DPI，另存 PDF。表格另存 CSV。確認渲染無裁切與重疊。最佳值依未四捨五入數值判定並加粗，缺值不能填零。

### Table 1 — Objective Evaluation on MusicCaps

| Model | CLAP ↑ | FAD ↓ | KL-PaSST ↓ |
|---|---:|---:|---:|
| ACE-Step 1.5 Base | | | |
| + DDPO (M3) | | | |
| + DiffusionNFT (M3) | | | |

### Table 2 — Human Blind Evaluation

| Model | Overall Preference ↑ | Audio Quality ↑ | Text Alignment ↑ |
|---|---:|---:|---:|
| ACE-Step 1.5 Base | Pending | Pending | Pending |
| + DDPO (M3) | Pending | Pending | Pending |
| + DiffusionNFT (M3) | Pending | Pending | Pending |

- Figure 1 — Training Reward Curves。橫軸為實際 rollout 輪次，縱軸為 Mean Raw M3 Reward。A1、A3 共用尺度，保留原曲線，可疊加平滑曲線。只畫已完成範圍。
- Figure 2 — Objective Evaluation。1 × 3 長條圖，分別為 CLAP、FAD、KL-PaSST，各含三個模型與實測值。
- Figure 3 — Human Preference Results。收到真實回答後繪製三個維度的分組長條圖，顯示 33.33% 基準。

results/ 下使用 table1_objective、table2_human、figure1_training_reward、figure2_objective、figure3_human 作為檔名主體。另存 per_sample_metrics.csv、training_logs.csv、spectral_diagnostics.csv、experiment_config.yaml、dataset_statistics.json、final_report.md。保存完整程式、環境鎖定檔、README.md、METHODS.md、資料切分、100 份 references、300 份生成 WAV、盲測包和兩組 checkpoints。

## 9. 完成後回報

最後請用繁體中文在 final_report.md 和回覆中明確說明實際使用的設定，不可只照抄本規格。列出實際資料量與篩選、所有模型版本與權重、M3 輸入與分數、兩個演算法的適配、LoRA 設定、訓練與推論超參數、實際 rollout 與更新數、GPU 時間及峰值記憶體、評估器設定、三項實測結果、相對 A0 的變化、頻寬或其他異常、偏離規格之處及原因。說明單一 seed 與 100 首 FAD 的侷限，區分可測量結果與推測。

逐項列出已完成、仍在執行、受阻及等待真實人評的工作。附主要輸出路徑、盲測啟動與收件方式、重現及恢復指令。未實測的項目明確標記，不宣稱已完成。現在開始執行。
