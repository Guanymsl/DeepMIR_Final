# DeepMIR Final — Human Preference-Guided Text-to-Music Generation (Team AMBA)

用人類偏好資料訓練評分模型(reward model, RM),再用 RM 當獎勵、以 DDPO 微調 ACE-Step 1.5 的 LoRA,讓生成的音樂更符合人的喜好。

- **RM**:MusicPrefs 的兩兩偏好資料,做法照 DRAGON;encoder 凍結,只訓練小 head。
- **微調**:DDPO(Flow-GRPO 式,SDE 取樣),LoRA r16 / α32,prompt 來自 MusicCaps。
- **結果**:加 KL(β = 0.04)的 run 在 test 集(553 prompt × 4 seed = 2212 對)上顯著勝過原模型,不加 KL 的 run 全部變差。詳見 [notes/overnight_report.md](notes/overnight_report.md)。
- **後續實驗**:
  - KL 強度掃描與長訓練：見 [notes/night3_report.md](notes/night3_report.md)。
  - 片段級 credit 的前置檢查：見 [notes/ssm_check.md](notes/ssm_check.md)。
  - **local(clip 內逐段)credit**:3 個 seed 的 rm_ab 進步量平均 +0.108,標準 DDPO 是 +0.049(約 2.2 倍);沒拿來訓練的 RM 和 Audiobox CE/CU/PQ 也一起上升。之後用修正後的程式重跑 3 個 seed,並加上兩個對照:把 credit 打亂後跟標準 DDPO 差不多，正確對應時 3 個 seed 都比打亂高(平均 +0.071);只把整段獎勵換成視窗分數平均，只比標準 DDPO 高一點(平均 +0.017)。seed 還不夠多，也還沒有聽測。詳見 [notes/lc_report.md](notes/lc_report.md)。訓練程式是 `scripts/ddpo_temporal_train.py`,原本的 `ddpo_train.py` 沒有改。
  - **改用 Temporal DiffusionNFT(12/10 起的新主線)**:把每秒 reward 變成 DiffusionNFT 的逐 frame 權重。這個方法不需要 log-prob,可以直接用 ACE-Step 原本的 ODE 取樣。3 個 seed 的正式比較(640 首)中，只有雙重置中的 temporal credit 在 held-out 明顯勝出(比原模型 +0.039,3 個 seed 都為正)。週末的長訓練(2560 首)顯示標準 NFT 這時才開始真正學習(+0.26),而沒有做雙重置中的版本會崩潰。12/10–12/11 的完整進度報告(結果、全部數學推導、到週一的排程)見 [notes/temporal_nft_report_2026-12-11.md](notes/temporal_nft_report_2026-12-11.md)(同名 PDF)。程式在 `temporal_nft/`(訓練要另外接 GCCA 實驗的 RM 與生成程式，見該資料夾的 README)。詳見 [notes/temporal_nft.md](notes/temporal_nft.md)。
  - **10 秒研究(12/15 meeting 後的新方向)**:[research/study10s/](research/study10s/README.md),A0 / A3 標準 DiffusionNFT / A1 DDPO / Best-of-N 的計畫、切分、程式與進度;12/16 起含 A0 Baseline、器樂規則、M3 RM 驗收(NOT_ACCEPTED)、訓練 / 評估指南與 seed-46 DDPO 結果(先看 `STATUS.md`)。
- **研究里程碑(12/10–12/15 累積報告)**:[research/milestone/](research/milestone/README.md),含完整 PDF、逐日歷史、方法與數學、benchmark、負面結果、文獻定位、重現說明與匿名證據(CSV / JSON)。

> 這個 repo 只放**程式碼與報告**。模型權重、資料集、生成的音檔都很大,不進 git(見 `.gitignore`)。預訓練模型與資料集照「[安裝與下載](#安裝與下載)」從 HF 下載;**我們訓練好的 LoRA、RM、分數和試聽音檔**放在 GitHub Release,見「[下載我們訓練好的東西](#下載我們訓練好的東西不用重跑)」。想接著做實驗,看「[接續實驗](#接續實驗)」。

---

## 目錄結構

clone 下來的資料夾就是**專案根目錄**。程式預設把 `scripts/` 的上一層當根目錄,也可以用環境變數 `DEEPMIR_ROOT` 指定。

```
DeepMIR_Final/                ← 專案根目錄(= DEEPMIR_ROOT)
├── rm/                       RM:特徵抽取、訓練、Slurm 腳本              (git)
├── scripts/                  DDPO 訓練、生成評估、報告、MusicCaps 切分   (git)
├── notes/                    實驗報告、原始數字、圖、論文方法整理         (git)
├── temporal_nft/             Temporal DiffusionNFT 程式與測試             (git)
│
├── ACE-Step-1.5/             ACE-Step 程式碼 + uv venv                   (自己下載)
├── checkpoints/              ACE-Step 權重,約 14 GB                      (自己下載)
├── data/musicprefs/          MusicPrefs,約 5.3 GB                        (自己下載)
├── data/musiccaps/           MusicCaps caption CSV + 切分檔               (自己下載 / 產生)
├── .cache/hf/                Audiobox Aesthetics、CLAP 權重(HF cache)   (自己下載)
├── rm_runs/                  RM 的 embedding 和訓練好的 head             (執行後產生,或從 Release 下載)
├── runs/                     DDPO 的 LoRA checkpoint、生成音檔與分數     (執行後產生,或從 Release 下載)
├── release_assets/           從 Release 下載的壓縮檔(解開後可刪)        (自己下載)
└── report/                   make_report.py 的輸出                       (執行後產生)
```

## 需要下載的東西

| 項目 | 來源 | 放在 | 大小 |
|---|---|---|---|
| ACE-Step 1.5 程式碼 | GitHub `ACE-Step/ACE-Step-1.5`,commit `ca1e85f` | `ACE-Step-1.5/` | 小(venv 另計) |
| ACE-Step 權重(turbo、VAE、Qwen3-Embedding、LM、config) | HF `ACE-Step/Ace-Step1.5` | `checkpoints/` | 約 9.5 GB |
| ACE-Step SFT 模型(**DDPO 的 policy**) | HF `ACE-Step/acestep-v15-sft` | `checkpoints/acestep-v15-sft/` | 4.5 GB |
| MusicPrefs(5040 段音檔 + `human_preference.csv`) | HF dataset `i-need-sleep/musicprefs` | `data/musicprefs/` | 5.3 GB |
| MusicCaps captions | HF dataset `google/MusicCaps` 的 `musiccaps-public.csv` | `data/musiccaps/` | 3 MB |
| Audiobox Aesthetics | HF `facebook/audiobox-aesthetics`(只抓 safetensors) | HF cache | 0.4 GB |
| CLAP | HF `laion/larger_clap_general` | HF cache | 1.5 GB |

> ⚠️ **不要用 `laion/larger_clap_music`**:HF 上的這份權重是壞的(text tower 沒訓練、audio embedding 幾乎塌縮)。`rm/` 裡用到它的 v1 / v3 腳本只是留作紀錄,結論已作廢。

## 安裝與下載

需要 Linux + NVIDIA GPU(我們用 32 GB 與 16 GB 的卡)以及 [uv](https://docs.astral.sh/uv/)。

```bash
git clone https://github.com/Guanymsl/DeepMIR_Final.git
cd DeepMIR_Final
export DEEPMIR_ROOT=$PWD
export HF_HOME=$DEEPMIR_ROOT/.cache/hf

# 1. ACE-Step 1.5(固定在我們用的 commit)+ Python 3.12 環境
git clone https://github.com/ACE-Step/ACE-Step-1.5 ACE-Step-1.5
(cd ACE-Step-1.5 && git checkout ca1e85f && uv sync --python 3.12)
uv pip install --python ACE-Step-1.5/.venv/bin/python pyarrow audiobox_aesthetics
PY=$DEEPMIR_ROOT/ACE-Step-1.5/.venv/bin/python
HF=$DEEPMIR_ROOT/ACE-Step-1.5/.venv/bin/hf

# 2. 模型權重
$HF download ACE-Step/Ace-Step1.5 --local-dir checkpoints
$HF download ACE-Step/acestep-v15-sft --local-dir checkpoints/acestep-v15-sft
$HF download facebook/audiobox-aesthetics --include "*.json" "*.safetensors" "*.md"
$HF download laion/larger_clap_general

# 3. 資料集
$HF download i-need-sleep/musicprefs --repo-type dataset --local-dir data/musicprefs
mkdir -p data/musiccaps
curl -L -o data/musiccaps/musiccaps-public.csv \
  https://huggingface.co/datasets/google/MusicCaps/resolve/main/musiccaps-public.csv

# 4. MusicCaps 切分:train 4416 / val 552 / test 553(照 Rubric-Based Optimization §3.3.1,seed 0)
$PY scripts/make_musiccaps_split.py --csv data/musiccaps/musiccaps-public.csv \
  --out data/musiccaps/split_seed0.json --seed 0
```

我們測過的版本:Python 3.12.3、torch 2.10.0+cu128、transformers 4.57.6、peft 0.18.1、diffusers 0.37.1、audiobox_aesthetics 0.0.4。

### 每次執行前要設的環境變數

```bash
export DEEPMIR_ROOT=/path/to/DeepMIR_Final
export HF_HOME=$DEEPMIR_ROOT/.cache/hf
export HF_HUB_OFFLINE=1                          # 權重都下載好之後,執行時不連網
export PYTHONNOUSERSITE=1                        # 不吃到 ~/.local 的套件
export ACESTEP_CHECKPOINTS_DIR=$DEEPMIR_ROOT/checkpoints
PY=$DEEPMIR_ROOT/ACE-Step-1.5/.venv/bin/python
```

- 16 GB 的卡跑 DDPO 要再加 `ACESTEP_NO_VRAM_GUARD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,並用 `--micro 2`。
- 用 `rm_dragon` 當獎勵或即時評分時,要設 `DRAGON_HEAD=$DEEPMIR_ROOT/rm_runs/diag_dragon_gen/bt_sooff_s0/rm_dragon.pt`。

### 在 Slurm 上跑

`scripts/py.slurm` 是通用的包裝腳本,會設好上面的環境變數,再執行你給的指令(指令裡可以用 `$PY`、`$S`=scripts、`$B`=根目錄):

```bash
cd $DEEPMIR_ROOT/scripts
sbatch -J ddpo-B -t 03:45:00 py.slurm '$PY $S/ddpo_train.py --out $B/runs/ddpo/B_rmab_kl004 ...'
```

Slurm 腳本已經拿掉指定節點的設定,需要的話自己加 `--nodelist=<node>`;log 會寫在送出 `sbatch` 的資料夾(`<job 名稱>-<job id>.out`)。

### GPU 記憶體

- DDPO 訓練:我們用 32 GB 的卡跑;16 GB 的卡要加上面那行環境變數並用 `--micro 2`。
- 生成(`gen_eval.py`):smoke test 只載入 ACE-Step,單段 30 秒生成的峰值是 6.4 GiB(權重 5.9 GiB)。`gen_eval.py` 還會把 Audiobox(0.4 GB)和 CLAP(1.5 GB)放上 GPU,test 組又是一次生成 4 段,所以實際峰值會更高,**我們沒有量過**。8 GB 的卡也沒測過;就算跑得動,也可能要把 `--batch` 調小,而 `--batch` 和 base 不同時就不能和我們的 base_test 配對(見「[接續實驗](#接續實驗)」)。
- 重產報告(`make_report.py`、`b1_vs_b.py`、`pairs.py`、`lc_summary.py`)只用 CPU。

---

## 下載我們訓練好的東西(不用重跑)

訓練好的 LoRA、RM head、所有分數與 log、30 秒試聽音檔都放在 GitHub Release,不進 git。一共有三個 Release:

- [`artifacts-v1`](https://github.com/Guanymsl/DeepMIR_Final/releases/tag/artifacts-v1):base model、RM、前兩晚的 run(B、B1、DR、A、A2、N2、DA)。
- [`artifacts-v2`](https://github.com/Guanymsl/DeepMIR_Final/releases/tag/artifacts-v2):之後的第三晚實驗與 local credit 實驗。它是 v1 的追加,比較的對象(base、B、B1)和 RM head 都在 v1,所以要和 v1 一起下載。見下面的「[artifacts-v2](#artifacts-v2)」。
- [`artifacts-v3`](https://github.com/Guanymsl/DeepMIR_Final/releases/tag/artifacts-v3):local credit 第一、二階段的 run(LC0v2–LC2v2、SH0–SH2、BC0–BC2)。它是 v1、v2 的追加，要和它們一起下載。見下面的「[artifacts-v3](#artifacts-v3)」。

每個壓縮檔裡的路徑都從專案根目錄算起,在根目錄解開就會放到程式預期的位置。

**先看要做什麼,再決定下載哪些:**

| 想做的事 | 要下載 | 還需要 |
|---|---|---|
| 看數字、重產報告、畫新的圖 | `deepmir_results.tar.gz` + `deepmir_weights.tar` | 有 numpy、torch、matplotlib 的 Python;不用 GPU,也不用 ACE-Step 權重。weights 裡的 rm_dragon head 是用來從 embedding 重算 rm_dragon 的,少了它報告的 rm_dragon 欄會是空的 |
| 聽音檔、做 A/B 盲測 | `listen30_<run>.tar` | 無 |
| 用我們的 LoRA 生成、用我們的 RM 打分、拿新的 run 和原模型比較 | `deepmir_weights.tar` + `deepmir_results.tar.gz` | ACE-Step 與預訓練權重(「安裝與下載」第 1、2 步)。MusicCaps 切分檔和 base_test 的分數都在 results 裡,不用自己切、也不用重新生成 base |
| 從我們的 checkpoint 接著訓練 | 上面兩個 + `deepmir_resume_state.tar` | 同上 |
| 改 RM 的 head 或 loss | `deepmir_results.tar.gz` | 「安裝與下載」第 1 步的 Python 環境,加上 MusicPrefs 的 `human_preference.csv`(448 KB);不用下載 5.3 GB 的音檔 |
| 換 audio encoder 重做 RM | 無 | 完整的 MusicPrefs(「安裝與下載」第 3 步) |

**每個檔案的內容:**

| 檔案 | 大小 | 內容 |
|---|---|---|
| `deepmir_weights.tar` | 540 MB | 9 個 LoRA adapter(B、B1、DR、A、A2、N2、DA、S1、S2):`runs/ddpo/<run>/latest/adapter_model.safetensors` + `adapter_config.json`。rm_ab head:`rm_runs/diag_ab/emb_soon_s0/rm_head.pt`。rm_dragon head:`rm_runs/diag_dragon_gen/{bt,krr}_{sooff,soon}_s0/rm_dragon.pt`(DDPO 與 `DRAGON_HEAD` 用 `bt_sooff_s0`) |
| `deepmir_resume_state.tar` | 619 MB | 7 個主要 run(B、B1、DR、A、A2、N2、DA)的 optimizer 狀態:`runs/ddpo/<run>/latest/state.pt` |
| `deepmir_results.tar.gz` | 157 MB | 每個 DDPO run 的 `args.json`、`train_log.jsonl`、`eval_log.jsonl`、val embedding;每個生成組(`runs/eval/*_test`、`runs/eval/*30`)的 `scores.jsonl` 與 CLAP embedding;所有 RM 的 `cv_results.json`;MusicCaps 切分檔;MusicPrefs 的特徵檔 `rm_runs/emb_ab_emb.npz`、`emb_ab_scores.npz`、`emb_dragon_gen.npz` |
| `listen30_<run>.tar` | 每個約 225 MB | 30 秒試聽組(base、B、B1、DR、A、A2、N2、DA 各一個):40 prompt × 2 seed = 80 段 FLAC |
| `SHA256SUMS` | 1 KB | 上面每個檔案的 checksum |

```bash
cd $DEEPMIR_ROOT
mkdir -p release_assets && cd release_assets      # 已在 .gitignore
U=https://github.com/Guanymsl/DeepMIR_Final/releases/download/artifacts-v1
for f in SHA256SUMS deepmir_weights.tar deepmir_results.tar.gz; do curl -L -O "$U/$f"; done
#   需要的再加:deepmir_resume_state.tar、listen30_base.tar、listen30_B.tar ……
sha256sum -c --ignore-missing SHA256SUMS          # 每個下載的檔案都要顯示 OK
cd $DEEPMIR_ROOT
tar -xf  release_assets/deepmir_weights.tar
tar -xzf release_assets/deepmir_results.tar.gz
tar -xf  release_assets/deepmir_resume_state.tar  # 要接著訓練才需要
tar -xf  release_assets/listen30_B.tar            # 解到 runs/eval/B30/audio/
```

有裝 [gh](https://cli.github.com/) 的話也可以用 `gh release download artifacts-v1 -R Guanymsl/DeepMIR_Final -p SHA256SUMS -p 'deepmir_*'`。

注意:

- 我們用一份乾淨的 clone 加上 weights、results、resume_state 重跑過 `make_report.py` 和 `b1_vs_b.py`,數字和 `notes/` 裡的報告完全一致。唯一的差別是少了一行 `D_test: (missing or empty)`:D(A 換 seed 重跑)失敗了,沒有 adapter 也沒有 test 分數。
- 每個 run 只放最後的 checkpoint(`latest`),中間的 `ckpt_epXXXX` 沒有放。`*_test` 組只放分數和 embedding,沒有音檔。
- 報告裡提到的音檔是 `.wav`,下載到的是同名的 `.flac`。FLAC 是無損壓縮,解碼後和原本的 wav 逐樣本相同。
- 不同試聽組裡的同名檔案是同一個 prompt、同一個 seed,可以直接拿來配對做 A/B 盲測。
- `adapter_config.json` 的 `base_model_name_or_path` 改成相對路徑 `checkpoints/acestep-v15-sft`。載入時是把 adapter 套在已經載入的 decoder 上,這個欄位只是紀錄。

### artifacts-v2

[`artifacts-v2`](https://github.com/Guanymsl/DeepMIR_Final/releases/tag/artifacts-v2) 放的是 v1 之後訓練的 run:

| 代號 | 內容 | 報告 |
|---|---|---|
| K01 / K10 / K30 | KL β = 0.01 / 0.1 / 0.3,其餘和 B1 相同 | [notes/night3_report.md](notes/night3_report.md) |
| G1 / G2 | B 的設定換成 seed 1 / 2 | 同上 |
| BL | B 接著訓練到 120 epoch | 同上 |
| L120 / L180 | B1 接著訓練到 epoch 120 / 180(同一個 run `L1_rmab_kl004_s1_long`) | 同上 |
| DK | rm_dragon 當獎勵、KL β = 0.04 | 同上 |
| LC0 / LC1 / LC2 | local credit(λ = 1、視窗 5 s、hop 2.5 s),seed 0 / 1 / 2 | [notes/lc_report.md](notes/lc_report.md) |
| SAN_rms_lam0 / lam1 / shuf | 響度 sanity check(λ = 0、λ = 1、λ = 1 但 credit 打亂);只有訓練 log 和 adapter | 同上 |

| 檔案 | 大小 | 內容 |
|---|---|---|
| `deepmir_weights_v2.tar` | 661 MB | 上表 14 個 run 的 adapter(`runs/ddpo/<run>/latest/`),加上 L120 用的 `runs/ddpo/L1_rmab_kl004_s1_long/ckpt_ep0120/` |
| `deepmir_resume_state_v2.tar` | 972 MB | SAN 以外 11 個 run 的 optimizer 狀態 `latest/state.pt` |
| `deepmir_results_v2.tar.gz` | 48 MB | 每個 run 的 `args.json`、`train_log.jsonl`、`eval_log.jsonl`、val embedding;12 個生成組的 `runs/eval/<X>_test` 與 `runs/eval/<X>_30`(`args.json`、`scores.jsonl`、embedding)。X = BL、DK、G1、G2、K01、K10、K30、L120、L180、LC0、LC1、LC2 |
| `listen30_<X>.tar` | 每個約 225 MB | 上面 12 組的 30 秒試聽,各 80 段 FLAC,解開後在 `runs/eval/<X>_30/audio/`。v2 的資料夾名有底線(`L180_30`),v1 的沒有(`B30`) |
| `SHA256SUMS` | 1 KB | v2 每個檔案的 checksum |

v2 的 `SHA256SUMS` 和 v1 的同名,所以放在另一個資料夾:

```bash
cd $DEEPMIR_ROOT
mkdir -p release_assets/v2 && cd release_assets/v2
U2=https://github.com/Guanymsl/DeepMIR_Final/releases/download/artifacts-v2
for f in SHA256SUMS deepmir_weights_v2.tar deepmir_results_v2.tar.gz; do curl -L -O "$U2/$f"; done
#   需要的再加:deepmir_resume_state_v2.tar、listen30_L180.tar ……
sha256sum -c --ignore-missing SHA256SUMS
cd $DEEPMIR_ROOT
tar -xf  release_assets/v2/deepmir_weights_v2.tar
tar -xzf release_assets/v2/deepmir_results_v2.tar.gz
tar -xf  release_assets/v2/listen30_L180.tar       # 解到 runs/eval/L180_30/audio/
```

用 gh 的話:`gh release download artifacts-v2 -R Guanymsl/DeepMIR_Final -D release_assets/v2 -p SHA256SUMS -p 'deepmir_*'`。

重產第三晚和 local credit 的表格(v1、v2 的 weights 和 results 都要先解開;只用 CPU):

```bash
export CUDA_VISIBLE_DEVICES=
$PY scripts/make_report.py --root $DEEPMIR_ROOT --out report
# 第三晚(notes/night3_data/pairs.txt)
$PY scripts/pairs.py --report-json report/report.json --out report/pairs_n3.json \
  A:base D:base B:base B1:base DA:base DR:base K01:base K10:base K30:base G1:base G2:base \
  L120:base DK:base K01:B1 K10:B1 K30:B1 G1:B1 G1:B G2:B G2:G1 L120:B1 DK:B DK:DA DK:DR \
  BL:base BL:B L180:base L180:L120 L180:B1 L180:B BL:L120
# local credit(notes/lc_data/pairs.txt 與 lc_summary.txt)
$PY scripts/pairs.py --report-json report/report.json --out report/pairs_lc.json \
  LC0:base LC1:base LC2:base B:base B1:base G1:base G2:base LC0:B LC1:B1 LC1:G1 LC2:G2 LC2:B1
$PY scripts/lc_summary.py
```

`D:base` 會印出 `D - base: MISSING`(和 v1 一樣,D 沒有 test 分數)。`scripts/ssm_check.py`(片段級獎勵的前置檢查,見 [notes/ssm_check.md](notes/ssm_check.md))要 GPU 和 4 組 30 秒音檔:v1 的 `listen30_base.tar`、`listen30_B.tar`,v2 的 `listen30_L120.tar`、`listen30_K01.tar`。我們沒有用 Release 的檔案重跑過它。

### artifacts-v3

[`artifacts-v3`](https://github.com/Guanymsl/DeepMIR_Final/releases/tag/artifacts-v3) 放的是 local credit 第一、二階段的 run。三種 run 只差在下表的部分，其餘設定都相同:KL β = 0.04、60 epoch、視窗 5 s、hop 2.5 s,視窗分數都用 rm_ab 打。報告在 [notes/lc_report.md](notes/lc_report.md)。

| 代號 | 內容 | 資料夾 `runs/ddpo/…` |
|---|---|---|
| LC0v2 / LC1v2 / LC2v2 | local credit(λ = 1),用修正後的程式重跑,seed 0 / 1 / 2 | `LC0v2_rmab_kl004_lam1_s0`、`LC1v2_…_s1`、`LC2v2_…_s2` |
| SH0 / SH1 / SH2 | 和 LCv2 相同,但 local credit 整條換給同一個 prompt 的另一個樣本(打亂對照) | `SH0_rmab_kl004_lam1shuf_s0`、`SH1_…_s1`、`SH2_…_s2` |
| BC0 / BC1 / BC2 | 沒有 local credit(λ = 0),整段的獎勵改成 rm_ab 視窗分數的平均 | `BC0_rmab_winmean_lam0_s0`、`BC1_…_s1`、`BC2_…_s2` |

| 檔案 | 大小 | 內容 |
|---|---|---|
| `deepmir_weights_v3.tar` | 397 MB | 上表 9 個 run 的 adapter(`runs/ddpo/<run>/latest/`) |
| `deepmir_resume_state_v3.tar` | 795 MB | 9 個 run 的 optimizer 狀態 `latest/state.pt` |
| `deepmir_results_v3.tar.gz` | 34 MB | 每個 run 的 `args.json`、`train_log.jsonl`、`eval_log.jsonl`、val embedding;9 個生成組的 `runs/eval/<X>_test` 與 `runs/eval/<X>_30`(`args.json`、`scores.jsonl`、embedding)。X = LC0v2、LC1v2、LC2v2、SH0、SH1、SH2、BC0、BC1、BC2 |
| `listen30_<X>.tar` | 每個約 223 MB | 上面 9 組的 30 秒試聽,各 80 段 FLAC,解開後在 `runs/eval/<X>_30/audio/` |
| `SHA256SUMS` | 1 KB | v3 每個檔案的 checksum |

```bash
cd $DEEPMIR_ROOT
mkdir -p release_assets/v3 && cd release_assets/v3
U3=https://github.com/Guanymsl/DeepMIR_Final/releases/download/artifacts-v3
for f in SHA256SUMS deepmir_weights_v3.tar deepmir_results_v3.tar.gz; do curl -L -O "$U3/$f"; done
#   需要的再加:deepmir_resume_state_v3.tar、listen30_LC1v2.tar ……
sha256sum -c --ignore-missing SHA256SUMS
cd $DEEPMIR_ROOT
tar -xf  release_assets/v3/deepmir_weights_v3.tar
tar -xzf release_assets/v3/deepmir_results_v3.tar.gz
tar -xf  release_assets/v3/listen30_LC1v2.tar      # 解到 runs/eval/LC1v2_30/audio/
```

用 gh 的話:`gh release download artifacts-v3 -R Guanymsl/DeepMIR_Final -D release_assets/v3 -p SHA256SUMS -p 'deepmir_*'`。

重產 local credit 第一、二階段的表格(v1、v2、v3 的 weights 和 results 都要先解開;只用 CPU):

```bash
export CUDA_VISIBLE_DEVICES=
$PY scripts/make_report.py --root $DEEPMIR_ROOT --out report
# 第一階段(notes/lc_data/pairs_p1.txt)
$PY scripts/pairs.py --report-json report/report.json --out report/pairs_p1.json \
  LC1v2:base SH1:base B1:base LC1v2:SH1 SH1:B1 LC1v2:B1 LC1v2:LC1 LC1:base LC1v2:G1
# 第二階段(notes/lc_data/pairs_p2.txt 的配對比較)
$PY scripts/pairs.py --report-json report/report.json --out report/pairs_p2.json \
  LC0v2:base SH0:base BC0:base BC1:base LC2v2:base SH2:base BC2:base \
  LC0v2:SH0 LC0v2:BC0 LC0v2:B SH0:B BC0:B LC1v2:BC1 BC1:B1 BC1:SH1 \
  LC2v2:SH2 LC2v2:BC2 LC2v2:G2 SH2:G2 BC2:G2 LC0v2:LC0 LC2v2:LC2
# 第二階段的驗證集分數(pairs_p2.txt 最後的 [eval] 行)
for r in BC1 LC0v2 SH0 BC0 LC2v2 SH2 BC2; do echo $r
  $PY -c 'import json,sys
for d in map(json.loads, open(sys.argv[1])):
    if d["epoch"] in (0, 30, 60): print("[eval] ep=%d rm_ab=%+.4f clap_text=%+.4f" % (d["epoch"], d["rm_ab"], d["clap_text"]))' runs/ddpo/${r}_*/eval_log.jsonl
done
```

我們用一份乾淨的 clone 加上 v1、v2、v3 的 weights 和 results 重跑過 `make_report.py`、上面的 `pairs.py` 與驗證集指令，以及 artifacts-v2 一節第三晚與 local credit 的 `pairs.py` 指令，結果都和 `notes/` 裡的檔案完全一致。`lc_report.md` 裡 3 個 seed 的平均和 t 檢定是從 `report/pairs_p*.json` 的完整精度算的(DDPO 基線 B、G2 相對 base 的數字在 artifacts-v2 一節產生的 `report/pairs_lc.json`),沒有附 script。

---

## 怎麼跑

以下指令都在專案根目錄執行,環境變數已照上面設好。

### 0. 確認 ACE-Step 能生成(smoke test)

```bash
sbatch scripts/smoke.slurm     # SFT 50/20 步與 turbo 8 步,10 s / 30 s
```

### 1. 訓練 RM

**rm_ab(v2,DDPO 的主要獎勵)**:Audiobox Aesthetics embedding(10 s 窗平均)+ 2 層 MLP,BT loss,label = musicality 與 fidelity 的平均。

```bash
$PY rm/extract_audiobox.py --data-dir data/musicprefs --out-dir rm_runs
$PY rm/train_rm.py --emb rm_runs/emb_ab_emb.npz --csv data/musicprefs/human_preference.csv \
  --label mean --mode audio --hidden 256 --sys-offset --seed 0 --out rm_runs/diag_ab/emb_soon_s0
```

DDPO 讀的是 `rm_runs/diag_ab/emb_soon_s0/rm_head.pt`:訓練時加 per-system offset,用的時候只取 r。完整的 CV 診斷(3 種特徵 × 有無 offset × 3 seeds)在 `sbatch rm/run_rm_audiobox.slurm`。

**rm_dragon(v4)**:DRAGON 做法,`laion/larger_clap_general` 的 chunk embedding + kernel BT head(先對每個 chunk 評分再平均)。

```bash
$PY rm/extract_dragon.py --data-dir data/musicprefs --out rm_runs/emb_dragon_gen.npz --clap laion/larger_clap_general
$PY rm/train_rm_dragon.py --emb rm_runs/emb_dragon_gen.npz --csv data/musicprefs/human_preference.csv \
  --loss bt --label mean --seed 0 --lam-grid 0.0001,0.001,0.01,0.1,1,10 --out rm_runs/diag_dragon_gen/bt_sooff_s0
```

完整 grid(krr / bt × 有無 offset × 3 seeds)在 `sbatch rm/run_rm_dragon_gen.slurm`。

| RM | 5-fold、prompt 不重疊 CV 準確率 |
|---|---|
| 基準:只看是哪個系統生成的(system BT) | 0.623 |
| rm_ab | 0.703 |
| rm_dragon | 0.724 |

### 2. DDPO 微調

每個 epoch 8 個 prompt × 每 prompt 8 個樣本(G = 8),SDE 20 步,每 10 epoch 在固定的 64 個 val prompt × 2 seed 上評估。下面是報告裡主要 run 的完整指令;每個 run 實際用的參數也會存成 `runs/ddpo/<run>/args.json`。

```bash
# B:rm_ab + KL 0.04(主要結果)
$PY scripts/ddpo_train.py --out runs/ddpo/B_rmab_kl004 --hours 3.0 --prompts-per-epoch 8 --group 8 \
  --opt-steps-per-epoch 2 --kl-beta 0.04 --micro 2 --reward rm_ab \
  --eval-every 10 --eval-prompts 64 --eval-seeds 2 --save-every 10 --seed 0

# B1:B 的重跑(換 seed,固定 60 epoch)
$PY scripts/ddpo_train.py --out runs/ddpo/B1_rmab_kl004_s1 --hours 3.0 --max-epochs 60 --prompts-per-epoch 8 \
  --group 8 --opt-steps-per-epoch 2 --kl-beta 0.04 --micro 2 --reward rm_ab \
  --eval-every 10 --eval-prompts 64 --eval-seeds 2 --save-every 10 --seed 1

# DR:rm_dragon + KL 0.04,32 prompt/epoch(需要 DRAGON_HEAD)
DRAGON_HEAD=rm_runs/diag_dragon_gen/bt_sooff_s0/rm_dragon.pt \
$PY scripts/ddpo_train.py --out runs/ddpo/DR_dragon_b256_kl004 --hours 2.0 --prompts-per-epoch 32 --group 8 \
  --opt-steps-per-epoch 2 --kl-beta 0.04 --micro 4 --reward rm_dragon \
  --eval-every 5 --eval-prompts 64 --eval-seeds 2 --save-every 5 --seed 0

# A:對照組,和 B 只差在不加 KL
$PY scripts/ddpo_train.py --out runs/ddpo/A_rmab --hours 3.3 \
  --eval-every 10 --eval-prompts 64 --eval-seeds 2 --save-every 10 --seed 0

# DA:對照組,和 DR 換 RM 的那格(rm_dragon、不加 KL、8 prompt/epoch)
DRAGON_HEAD=rm_runs/diag_dragon_gen/bt_sooff_s0/rm_dragon.pt \
$PY scripts/ddpo_train.py --out runs/ddpo/DA_dragon_a --hours 2.0 --micro 2 --reward rm_dragon \
  --eval-every 10 --eval-prompts 64 --eval-seeds 2 --save-every 10 --seed 0
```

其他 run:A2 是 A 加上 `--prompts-per-epoch 32 --eval-every 5 --save-every 5 --hours 3.5`;N2 是 A2 再加 `--noise-level 0.4`。S1 / S2 是確認訓練程式推得動指定獎勵的 sanity run:`--reward=-rms_db` / `--reward PQ`,搭配 `--hours 0.5 --max-epochs 30 --prompts-per-epoch 4 --opt-steps-per-epoch 1 --eval-every 1000 --eval-prompts 8 --eval-seeds 1 --save-every 1000`。

checkpoint 是 PEFT adapter(safetensors,每個約 44 MB)加上 `state.pt`(optimizer 狀態),最後一個在 `runs/ddpo/<run>/latest/`。中斷後用同樣的指令重跑,會從 `latest` 接續。

### 3. 生成與評估

一律和原模型(base)同 prompt、同 seed 配對比較,所以 `--seeds` 和 `--batch` 要和 base 一樣。

```bash
# 原模型:test 全部 553 prompt × 16 seed(也拿來算 Best-of-N)
$PY scripts/gen_eval.py --split test --seeds 16 --batch 4 --keep-audio 10 --tag base --out runs/eval/base_test
# 微調後:553 prompt × 4 seed(和 base 的前 4 個 seed 配對)
$PY scripts/gen_eval.py --split test --seeds 4 --batch 4 --keep-audio 10 --tag B \
  --lora runs/ddpo/B_rmab_kl004/latest --out runs/eval/B_test
$PY scripts/gen_eval.py --split test --seeds 4 --batch 4 --keep-audio 10 --tag B1 \
  --lora runs/ddpo/B1_rmab_kl004_s1/latest --out runs/eval/B1_test   # b1_vs_b.py 會用到
# 其他 run 一樣,換 --tag、--lora、--out(例如 DR → runs/eval/DR_test)

# 30 秒試聽組:40 prompt × 2 seed。每組要有自己的 --out(同一個 --out 會被當成續跑,已有的片段直接跳過)
$PY scripts/gen_eval.py --split test --prompts 40 --seeds 2 --batch 2 --duration 30 --keep-audio 40 --tag base30 \
  --out runs/eval/base30
$PY scripts/gen_eval.py --split test --prompts 40 --seeds 2 --batch 2 --duration 30 --keep-audio 40 --tag B30 \
  --lora runs/ddpo/B_rmab_kl004/latest --out runs/eval/B30
```

每個片段都會用所有評分器打分:rm_ab、rm_dragon、clap_text(文字符合度)、Audiobox 四軸(PQ / CE / CU / PC)、響度、靜音比例。

### 4. 產生報告

```bash
CUDA_VISIBLE_DEVICES= $PY scripts/make_report.py --root $DEEPMIR_ROOT --out report   # 只用 CPU
CUDA_VISIBLE_DEVICES= $PY scripts/b1_vs_b.py                                        # B1 − B 配對比較
```

`make_report.py` 會讀 `rm_runs/` 和 `runs/` 裡所有找得到的結果,產生 RM 的 CV 表、Best-of-N、每個 run 的 val 曲線與 test 配對差異(bootstrap 95% CI)。還沒跑完的 run 會直接跳過。

---

## 接續實驗

以下假設已經照「[下載我們訓練好的東西](#下載我們訓練好的東西不用重跑)」解開需要的檔案。

### 命名規則

`make_report.py` 拿資料夾名稱第一個 `_` 之前的部分當 run 的代號,再用代號把訓練和評估對起來。新的 run 照下表取名;代號不要有底線,也不要和已有的 A、A2、B、B1、D、DA、DR、N2、S1、S2 重複。`S` 開頭的代號會被當成 sanity run,在報告裡分開列。

| 東西 | 資料夾 | 例子 |
|---|---|---|
| 訓練 | `runs/ddpo/<代號>_<說明>` | `runs/ddpo/E_rmab_kl01` |
| test 評估 | `runs/eval/<代號>_test` | `runs/eval/E_test` |
| 30 秒試聽組 | `runs/eval/<代號>30` 或 `runs/eval/<代號>_30` | `runs/eval/E30` |

### 從我們的 checkpoint 接著訓練

用第 2 步**同樣的指令、同一個 `--out`** 再跑一次。程式看到 `runs/ddpo/<run>/latest/state.pt`,就會載入 LoRA 和 optimizer,從存下的 epoch 繼續;log 接在原本的 `train_log.jsonl`、`eval_log.jsonl` 後面。

- `--hours` 是**這次執行**的時間上限,從重新啟動開始算;`--max-epochs` 是**總共**的 epoch 上限。B1 原本停在 `--max-epochs 60`,要繼續就得調大。
- `args.json` 會被這次的參數覆蓋。
- S1、S2 和 D 沒有 `state.pt`,不能接續。
- 不想動到原本的 run,就先複製一份,用新的代號接著練:

  ```bash
  cp -r runs/ddpo/B_rmab_kl004 runs/ddpo/F_fromB_kl004
  $PY scripts/ddpo_train.py --out runs/ddpo/F_fromB_kl004 ...   # 其餘參數照 B 的指令
  ```

### 評估新的 LoRA、和原模型比較

```bash
$PY scripts/gen_eval.py --split test --seeds 4 --batch 4 --keep-audio 10 --tag E \
  --lora runs/ddpo/E_rmab_kl01/latest --out runs/eval/E_test
CUDA_VISIBLE_DEVICES= $PY scripts/make_report.py --root $DEEPMIR_ROOT --out report
```

`make_report.py` 會自動把 `runs/eval/E_test` 和 results 裡的 `runs/eval/base_test` 配對:同 prompt、同 seed(k = 0..3),只算兩邊都有的片段。

- `--batch 4` 要和 base_test 一樣。bf16 的數值會隨 batch 的形狀改變,batch 不同的話,兩邊就不只差在 LoRA。
- 報告只配對 k = 0..3,所以 `--seeds 4` 就夠了。base_test 跑了 16 個 seed,多出來的是拿來算 Best-of-N 的。
- 我們的 `base_test` 和所有 `*_test` 都在同一種 16 GB 的卡(RTX 5070 Ti)上生成。換一種 GPU 也可能讓數值有些微差異,這個差異**我們沒有量過**。在別的卡上比較之前,先在那張卡上重跑一小段 base 當 null control:

  ```bash
  $PY scripts/gen_eval.py --split test --prompts 64 --seeds 4 --batch 4 --tag baseX --out runs/eval/baseX_test
  ```

  報告會把 `baseX` 當成一般的 test 組,多出一段 `baseX` 對 base 的配對差異,那就是「同一個模型、只換 GPU」的差異。那一段附帶的 Best-of-N 換算和 hack 警示不用看。差異接近 0,才能直接和我們的 base_test 比。如果差異明顯,就在同一張卡上把 base 和新的 run 都重跑,放在另一個 `DEEPMIR_ROOT`,不要和我們的結果混在一起。

### 換一個獎勵

`--reward` 可以填 `scripts/scorers.py` 裡 `KEYS` 的任何一個:rm_ab、rm_dragon、clap_text、PQ、CE、CU、PC、rms_db、peak、silence_frac。

- 前面加 `-` 表示越小越好,例如 S1 的 `--reward=-rms_db`。
- 用逗號可以組合多個獎勵,例如 `--reward rm_ab,clap_text`。每個獎勵先在同一組 G 個樣本內做 z-score,再取平均當 advantage。
- 要加新的評分器,就在 `Scorers.__call__` 裡算出新分數,並把名字加進 `KEYS`。訓練和 `gen_eval.py` 用的是同一份 `scorers.py`;要讓它出現在報告裡,還要加進 `make_report.py` 的 `METRICS` 和 `SHOW`。

### 改 RM

只換 head 或 loss 的話,不用下載 MusicPrefs 的音檔。results 裡已經有特徵檔,只要再抓標註檔:

```bash
# 下載要連網,所以這一行暫時關掉 HF_HUB_OFFLINE
HF_HUB_OFFLINE=0 $DEEPMIR_ROOT/ACE-Step-1.5/.venv/bin/hf download i-need-sleep/musicprefs human_preference.csv \
  --repo-type dataset --local-dir data/musicprefs
$PY rm/train_rm.py --emb rm_runs/emb_ab_emb.npz --csv data/musicprefs/human_preference.csv \
  --label mean --mode audio --hidden 256 --sys-offset --seed 0 --out rm_runs/new_ab/<名稱>
$PY rm/train_rm_dragon.py --emb rm_runs/emb_dragon_gen.npz --csv data/musicprefs/human_preference.csv \
  --loss bt --label mean --seed 0 --lam-grid 0.0001,0.001,0.01,0.1,1,10 --out rm_runs/new_dragon/<名稱>
```

新的 head 請放在新的資料夾(例如上面的 `rm_runs/new_ab/`、`rm_runs/new_dragon/`),**不要放進 `rm_runs/diag_ab/` 或 `rm_runs/diag_dragon_gen/`**:

- 用到既有的名字(例如 `bt_sooff_s0`)會直接覆蓋我們的 head。
- 報告的 rm_dragon 不看 `DRAGON_HEAD`。`make_report.py` 會在 `rm_runs/diag_dragon_gen/` 裡挑 CV 準確率最高、名字結尾是 `sooff`(rm_dragon)或 `soon`(rm_dragon_so)的設定來用。新的 head 放進那裡,只要 CV 比較高,就會不聲不響地換掉整份報告的 rm_dragon。

新的 head 怎麼接上去:

- 當 DDPO 的獎勵或在 `gen_eval.py` 裡即時打分:rm_dragon 設 `DRAGON_HEAD=rm_runs/new_dragon/<名稱>/rm_dragon.pt`;rm_ab 的路徑寫死在 `scripts/scorers.py` 的 `AB_HEAD`,要改那一行。
- 要讓報告用新的 rm_dragon head,得改 `make_report.py` 的 `pick_heads`。
- results 裡存的 rm_ab 分數都是舊 head 打的,`make_report.py` 只會用存下的 CLAP embedding 重算 rm_dragon。換了 rm_ab 的 head,要比較的生成組(包括 base)都得重新生成、重新打分,因為 test 組大部分的音檔沒有保留。重新生成時要用**新的 `--out`**(或另一個 `DEEPMIR_ROOT`):`gen_eval.py` 會跳過 `--out` 裡已經有的片段,用同一個 `--out` 什麼都不會重算。

---

## 主要結果(test 集,微調後 − 原模型,2212 對)

| run | 獎勵 | KL β | rm_ab | rm_dragon(勝率) | clap_text | PQ |
|---|---|---|---|---|---|---|
| **B** | rm_ab | 0.04 | **+0.052\*** | **+0.077\*(0.628)** | −0.006\* | **+0.049\*** |
| **B1** | rm_ab | 0.04 | **+0.043\*** | **+0.055\*(0.605)** | −0.005\* | **+0.048\*** |
| **DR** | rm_dragon | 0.04 | **+0.019\*** | **+0.034\*(0.587)** | −0.004\* | **+0.035\*** |
| A | rm_ab | 0 | −0.107\* | −0.099\*(0.386) | −0.020\* | −0.227\* |
| DA | rm_dragon | 0 | −0.168\* | −0.034\*(0.417) | −0.011\* | +0.102\* |

\* = 95% bootstrap 信賴區間不含 0。完整表格、val 曲線和限制見 [notes/overnight_report.md](notes/overnight_report.md) 與 [notes/overnight_report_raw.md](notes/overnight_report_raw.md);各論文的方法整理在 [notes/paper_methods.md](notes/paper_methods.md)。

## 檔案說明

| 檔案 | 用途 |
|---|---|
| `rm/audiobox_features.py`、`rm/extract_audiobox.py` | Audiobox Aesthetics 特徵(和官方 `AesPredictor` 誤差 6e-5) |
| `rm/dragon_features.py`、`rm/extract_dragon.py` | DRAGON 做法的 CLAP chunk embedding |
| `rm/train_rm.py` | MLP head + BT loss,prompt 分組 5-fold CV,`--sys-offset` 做系統偏差診斷 |
| `rm/train_rm_dragon.py` | DRAGON 的 kernel head(KRR / BT) |
| `rm/clap_features.py` | MLP head(`RewardHead`,rm_ab 也用它)和 v1 的 CLAP 特徵 |
| `rm/extract_embeddings.py`、`rm/reward.py` | v1(larger_clap_music)的舊流程,只留作紀錄 |
| `scripts/ddpo_train.py` | DDPO 訓練(SDE log-prob、group z-score advantage、PPO clip、KL) |
| `scripts/ddpo_temporal_train.py`、`scripts/credit_assignment.py`、`scripts/test_credit_assignment.py` | local credit 版的 DDPO 訓練、clip 內 credit 的計算,以及它的單元測試 |
| `scripts/gen_eval.py` | 用 base 或 LoRA 生成 test / val 片段並打分 |
| `scripts/scorers.py` | 所有評分器(訓練與評估共用) |
| `scripts/make_report.py`、`scripts/b1_vs_b.py` | 報告與配對比較 |
| `scripts/pairs.py`、`scripts/lc_summary.py` | 第三晚與 local credit 報告的配對比較、驗證曲線與 sanity check 表 |
| `scripts/ssm_check.py` | 片段級 credit 的前置檢查(GPU) |
| `scripts/make_musiccaps_split.py` | MusicCaps 切分 |
| `scripts/smoke_test.py`、`scripts/check_audiobox.py` | 環境與特徵的檢查 |
| `scripts/*.slurm`、`rm/*.slurm` | Slurm 腳本(需要先 `export DEEPMIR_ROOT`) |
| `temporal_nft/` | Temporal DiffusionNFT 的程式與測試(見該資料夾的 README) |

## 授權

- 這個 repo 和 Release 目前還沒有選授權(沒有 LICENSE 檔)。
- `temporal_nft/tnft/objective.py` 改寫自 NVlabs/DiffusionNFT(commit `cbb14f8`,Apache-2.0),改成逐 frame 權重。
- 資料集與預訓練模型的授權依各自的來源為準:ACE-Step 1.5 是 MIT,MusicCaps 是 CC-BY-SA 4.0。results 裡的切分檔 `data/musiccaps/split_seed0.json` 含有 MusicCaps 的 caption,這個檔案適用 CC-BY-SA 4.0。
- MusicPrefs 的 dataset card 沒有寫授權。Release 裡的 RM head 和 `rm_runs/emb_*.npz` 是從 MusicPrefs 訓練或抽出來的,使用前請自行確認 MusicPrefs 的授權。
