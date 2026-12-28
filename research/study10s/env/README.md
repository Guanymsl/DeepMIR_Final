# env:重現 10 秒研究需要的環境

本資料夾只放「怎麼把環境裝起來」的資訊,**沒有任何路徑、帳號或主機名稱**;私人路徑一律用環境變數(見 `../STANDALONE.md` 第 1 節)。
權重、音訊與 prompt 清單都不在 repo 裡。

| 檔案 | 內容 |
|---|---|
| `requirements_trainer.txt` | 訓練與生成環境(Python 3.12.3、torch 2.10.0+cu128)的完整凍結清單 |
| `requirements_m3.txt` | M3 評分環境(Python 3.11.18、torch 2.8.0)的 `pip freeze`,121 行 |
| `requirements_eval.txt` | 評估環境(同訓練環境 + audiobox_aesthetics 0.0.4)的套件清單,145 行 |
| `versions.json` | 三個環境的主要版本、CUDA / cuDNN / 驅動、使用過的 GPU |
| `models.json` | 需要的模型檔、repo commit、HF revision、sha256(權重本身不在 repo) |
| `setup_m3_env.sh` | 建 M3 環境並驗證每個雜湊的腳本(路徑由環境變數給) |

## 1. 三個 Python 環境

三個環境**不能合併**:M3 需要 torch 2.8 + transformers 4.51 + numpy 1.26;訓練需要 torch 2.10 + transformers 4.57 + numpy 2.3。
訓練器透過子行程呼叫 M3(`rm/m3_score_server.py`,stdin/stdout 傳輸),所以兩邊的 numpy / torch 不會互相影響。

| 環境 | Python | 用途 | 環境變數 | 清單 |
|---|---|---|---|---|
| trainer | 3.12.3 | `train10.py`、`gen10.py`、`temporal_nft/scripts/train.py`、`standalone.py`、`select_lr`、`bon32` | 直接用這個 python 執行 | `requirements_trainer.txt` |
| M3 | 3.11.18 | M3 評分伺服器、CLAP 評估 | `TEAM_RM_SERVER_PYTHON` | `requirements_m3.txt` |
| eval | 3.12.3 | Audiobox、MuQ-MuLan(`ev_models.py`) | `T22_ACESTEP_PYTHON` | `requirements_eval.txt` |

trainer 與 eval 其實是同一個 ACE-Step 1.5 環境,eval 只多裝 `audiobox_aesthetics==0.0.4`。

### 1.1 trainer 環境
```bash
# ACE-Step 1.5(固定 commit),用它自己的 lock 檔建環境
git clone https://github.com/ACE-Step/ACE-Step-1.5 ace-step && git -C ace-step checkout ca1e85fe9430179831e6bc6be790c332190a3866
cd ace-step && uv sync                     # 依該 commit 的 uv.lock;torch 2.10.0+cu128
# 額外套件(GCCA 專案的 requirements-extra.txt):
uv pip install pyyaml pandas pyarrow matplotlib pytest soundfile librosa scipy
# 檢查:python -c "import torch,transformers,peft;print(torch.__version__,transformers.__version__,peft.__version__)"
#   應為 2.10.0+cu128 4.57.6 0.18.1
```
`requirements_trainer.txt` 是上面這個環境的完整凍結(含 `ace-step==1.5.0`,那一行是 checkout 本身,不是 PyPI 版本,
要用 `uv pip install -e ace-step` 安裝)。想精確重現可以改用 `uv pip install -r requirements_trainer.txt`(先把 ace-step 那行換成 `-e ace-step`)。
- 需要 CUDA 12.8 的 wheel;驅動要支援 CUDA 12.8(研究用的是 595 系列)。
- GCCA 專案(`GCCA_ROOT`)是隊友的實驗專案,**不在這個 repo**,也沒有公開 URL;`temporal_nft/` 的訓練與 `gen10.py` 需要它的
  `src/gcca`(`GuidedPolicy` 等)、`configs/`、`scripts/prepare_musiccaps.py`。把它的 `src` 放進 `PYTHONPATH`,並設 `GCCA_ROOT`。
  其中 `third_party/ACE-Step-1.5` 與 `checkpoints/` 要指向上面的 ACE-Step checkout 與模型(第 2 節)。

### 1.2 M3 環境
```bash
export ROBUST_RM_HOME=$HOME/robust_rm_m3        # 任意空資料夾
export CLAP_SRC=/path/to/music_audioset_epoch_15_esc_90.14.pt    # LAION-CLAP 音樂 checkpoint(2.35 GB;雜湊見 models.json)
bash env/setup_m3_env.sh                         # clone Robust_RM@087c9469、建 venv、pip、prepare_models、驗證所有雜湊
export ROBUST_RM_REPO=$ROBUST_RM_HOME/repo TEAM_RM_SERVER_PYTHON=$ROBUST_RM_HOME/venv/bin/python
```
成功時 `$ROBUST_RM_HOME/SETUP_STATUS.json` 的 `status` 是 `PASS`,且 clap / mert / roberta 的前 16 碼分別是
`fae3e9c087f2909c` / `0c03774d821a6ad9` / `5bde1d28afb363d0`。M3 檢查點 `study/checkpoints/M3_best.pt` 隨官方 repo 一起 clone,
sha256 必須是 `07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa`。
- `requirements_m3.txt` 裡有一行 `python-dateutil==4.0.0`:這是研究環境實際裝到的版本,照原樣保留。
- 官方 repo 的授權與 M3 是否可再散布**尚未確認**(`../docs/M3_TRAINING_WAIVER_2026-12-16.md`),所以權重與 clone 都不放進本 repo。

### 1.3 eval 環境
trainer 環境加 `audiobox_aesthetics==0.0.4`。MuQ 用 M3 環境裝的 `muq==0.1.0`:`ev_models.py` 從 `T22_MUQ_VENDOR`(放有 `muq` 套件的資料夾,
例如 M3 venv 的 `site-packages`)匯入,權重快取在 `T22_MUQ_CACHE`。CLAP 評估用 M3 環境的 python 與同一個 CLAP checkpoint(`T22_CLAP_CKPT`)。

## 2. 模型與權重(清單與雜湊在 `models.json`)

| 項目 | 取得方式 | 放哪裡 / 環境變數 |
|---|---|---|
| ACE-Step 1.5 程式 | `git clone` + commit `ca1e85fe…` | GCCA 的 `third_party/ACE-Step-1.5` |
| `acestep-v15-sft`、VAE、Qwen3-Embedding-0.6B | Hugging Face `ACE-Step/acestep-v15-sft`、`ACE-Step/Ace-Step1.5`(依 ACE-Step README 的下載指令) | `ACESTEP_CHECKPOINTS_DIR`(GCCA 的 `checkpoints/`);用 `models.json` 的 sha256 核對 |
| M3 + CLAP + MERT + roberta | `setup_m3_env.sh` | `ROBUST_RM_REPO` |
| Audiobox Aesthetics | Hugging Face `facebook/audiobox-aesthetics` | `T22_AUDIOBOX_DIR`;`model.safetensors` sha256 見 `models.json` |
| MuQ-MuLan-large | Hugging Face `OpenMuQ/MuQ-MuLan-large` @ `2e01c796…`(依賴 `MuQ-large-msd-iter`、`xlm-roberta-base` 的固定 revision) | `T22_MUQ_CACHE` |
| 舊 AIME RM head(只有 30 秒賽道 B 用) | 團隊交接包,不公開 | GCCA 的 `outputs/checkpoints/rm/rm_head.pt`(sha256 前綴 `cd81ecea`) |

`HF_HOME` 可設成共用的快取資料夾。`laion/larger_clap_music` 的 main 分支權重是壞的(見 `../eval/larger_clap_music_check.json`),不要用。

## 3. 資料切分的重建

資料來源是 MusicCaps(CC-BY-SA-4.0),repo 不放任何 prompt 文字或 id,只放數量與雜湊。

1. 取得 `musiccaps-public.csv`:Hugging Face `google/MusicCaps` revision `0a51889b340037bb75a9a0858af2e4ece21f7f89`。
2. 在 GCCA 專案跑它的 `scripts/prepare_musiccaps.py --config configs/musiccaps.yaml`;會寫出 `data/manifests/prompts/*.json`
   (`policy_train`、`gradient_eval` 等,種子 42 固定)。
3. 在 repo 的 `research/study10s/` 底下重建並驗證三個 10 秒切分:
   ```bash
   export GCCA_ROOT=<GCCA 專案根目錄>
   python code/splits10.py $GCCA_ROOT          # 內建驗證:數量與 id 雜湊必須等於下表,否則直接報錯
   python code/test_splits10.py                # 同樣的檢查加上拒絕凍結集合的測試
   ```
4. `train_instr` 檔案會在第一次訓練時由 `train10.ensure_train_instr_pool` 從 `policy_train` 與 `code/instrumental_filter.py` 導出;
   導出檔的 sha256(LF)必須是 `5b66cee2…bace22`,否則拒絕開始。

| 切分 | 數量 | id 依序的 sha256(前 12 碼) |
|---|---|---|
| `dev_panel_instr` | 20 | `054ff506e154` |
| `dev_screen_instr` | 78 | `a41683cc915b` |
| `train_instr` | 1314 | `0999dc1c8184` |

完整雜湊在 `../results/SPLITS_MANIFEST_instr_v2_public.json`。凍結的最終測試集(`frozen_candidate_list` 的第 301–600 項)從未開啟,
所有程式碼遇到它都會拒絕;**不要重建它**。

## 4. 硬體

| GPU | 用途 | 記憶體 / 速度(實測) |
|---|---|---|
| RTX 5070 Ti(16 GB) | A3 / A1 訓練、k = 0..15 面板 | 訓練約 8.5 GiB 峰值;A3 約 9.0 s/update,A1 約 11.3 s/update |
| RTX 5090(32 GB) | Best-of-N k = 16..31、30 秒賽道 B | 同一個 seed 在不同型號 GPU 會產生不同軌跡,配對比較要同一型號 |
| 任一張有 CUDA 的 GPU(< 200 MiB) | `train/smoke/mock_e2e.py` 的 mock 端到端 | 6 GB 筆電卡即可 |

所有需要 GPU 的步驟都會檢查裝置名稱(`T22_DEVICE_NAME`,預設 `NVIDIA GeForce RTX 5070 Ti`);用別的卡要改這個變數,並承認軌跡不再逐位元可重現。

## 已知的外部相依(不在 repo)

- `BS1770_PATH`:`rm/reward_adapter.py` 的響度正規化會載入一個 ITU-R BS.1770 響度模組(預設路徑指向 repo 外)。沒有它時 `rm/test_reward_adapter.py` 有 1 項測試失敗;任何實作 BS.1770-4 integrated loudness 的模組(例如 `pyloudnorm`)都可替代，路徑用 `BS1770_PATH` 指定。
- GCCA 專案(組員的程式，未公開、無 URL):訓練與生成需要它，見 `research/study10s/STANDALONE.md`。
