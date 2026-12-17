# Temporal DiffusionNFT(程式)

把 RM 的每秒 reward 變成 DiffusionNFT 的逐 frame 權重，用來微調 ACE-Step 1.5 SFT 的 LoRA。方法、數學、目前結果和實驗計畫都在 [../notes/temporal_nft.md](../notes/temporal_nft.md),這裡只講程式。

**現況：** 這份程式可以跑 CPU 測試(2026-12-16 在 Linux 上 `pytest tests`:401 passed、2 skipped、2 failed;兩個失敗是研究 repo 也有的既有問題,見 `PROVENANCE.md`;需要先設好 `GCCA_ROOT` 與 `PYTHONPATH`)。要跑訓練和評估，還需要 GCCA 實驗的程式和 RM,這兩樣**目前都不在這個 repo**(見下面「依賴」)。

## 依賴

NFT 程式重用 GCCA 實驗的生成、RM 和評估程式，透過環境變數 `GCCA_ROOT` 找到它:

| 用到的東西 | 位置(相對 `GCCA_ROOT`) |
|---|---|
| ACE-Step 生成介面 `GuidedPolicy` | `src/gcca/ace_step/policy.py` |
| 逐秒 RM `RewardScorer`(凍結 MERT + MLP) | `src/gcca/reward_model/scorer.py` |
| CLAP 評分、caption 有沒有提到人聲 | `src/gcca/evaluation/` |
| 讀 yaml 的小工具 `load_yaml` | `src/gcca/common.py` |
| 生成設定 | `configs/rollout.yaml`、`configs/guidance.yaml` |
| RM 權重(sha256 `cd81ecea…ecb2a2`) | `outputs/checkpoints/rm/rm_head.pt` |
| ACE-Step 程式與權重 | `third_party/ACE-Step-1.5`、`checkpoints/` |
| MusicCaps prompt 清單 | `data/manifests/prompts/*.json` |

- 有三個腳本會另外用到這個 repo,位置用 `DEEPMIR_ROOT` 指定:
  - 定位驗證(`scripts/localization.py`):讀 MusicCaps 切分和先前 DDPO／LC 的 30 秒音檔。
  - Audiobox 評分(`scripts/evaluate_audiobox.py`):用 `rm/` 的 Audiobox 程式。
  - RM 關卡(`scripts/preflight.py --task reward`):讀原版的 30 秒音檔。
- Python 環境用 GCCA 的 venv。

## 怎麼跑

```bash
export GCCA_ROOT=<GCCA 專案根目錄>
export PYTHONPATH=$PWD:$GCCA_ROOT/src        # 在 temporal_nft/ 底下執行
PY=$GCCA_ROOT/.venv/bin/python

$PY -m pytest tests -q                        # 27 項 CPU 測試，不需要 GPU
$PY scripts/synthetic.py --steps 400          # 解析 Gaussian flow 的 toy 檢查
$PY scripts/preflight.py --task nft --config configs/standard_nft.json --suite cfg1

# 40 次更新的 pilot(G=4,共 160 首)
$PY scripts/train.py --config configs/standard_nft.json --method standard          --reward aime --updates 40 --tag dev_standard_s42
$PY scripts/train.py --config configs/standard_nft.json --method global_preserving --reward aime --updates 40 --tag dev_projected_s42
```

- 輸出寫到 `results/<tag>/`(不進 git)。
- 每個 run 會存 `manifest.json`,內容是完整設定、程式與 checkpoint 的 hash、GPU 和取樣器定義。另外存 `state.pt`,內含 current／old LoRA、optimizer、RNG。中斷後可以接著跑，但程式版本不一致時會拒絕接續。
- `--method` 可選：
  - NFT:`standard`、`clip_centered`、`group_centered`、`direct_additive`、`double_centered`、`global_preserving`,以及舊的 `direct`(所有時間格都有效時和 `double_centered` 等價，只留著重現舊 run)。
  - DDPO 對照：`ddpo`、`local_ddpo`。
- `--placebo` 可選：`temporal_permutation`、`sample_shuffle`、`average`、`random_zero_mean`、`reverse`、`shift`。
- 正式設定是 `configs/standard_nft.json`(guidance = 1,CFG-free)。`configs/pilot.json`(guidance = 7)只用過工程診斷，不能當基線。

## 檔案

| 路徑 | 內容 |
|---|---|
| `tnft/objective.py` | NFT loss:正／負 implicit policy、adaptive denominator、逐 frame 權重、reference 項 |
| `tnft/credit.py` | 整段與時間局部 credit、各種置中方法、錯位對照、保留平均的投影、秒→frame 對應 |
| `tnft/reward.py` | 可替換的 reward 介面(AIME RM、synthetic RMS),含有效長度 mask |
| `tnft/reward_noise.py` | 離線 reward noise／錯位／平滑實驗 |
| `tnft/generator.py`、`tnft/ddpo.py` | ACE-Step 取樣介面;公平重跑用的 DDPO／LC-DDPO |
| `scripts/train.py` | 統一的 trainer(NFT 與 DDPO 共用) |
| `scripts/synthetic.py`、`scripts/preflight.py` | toy 檢查;取樣、RM、NFT 等價性的 GPU 關卡 |
| `scripts/research_matrix.py`、`research_worker.py`、`workflow.py` | 事先固定的消融／正式比較清單與執行 |
| `scripts/evaluate_validation.py`、`evaluate_audiobox.py` | 開發驗證集評分;Audiobox 評分 |
| `scripts/localization.py` | RM 時間定位驗證(局部擾動) |
| `scripts/robustness_offline.py`、`gradient_diagnostic.py` | Reward noise 離線比較;梯度診斷 |
| `scripts/weekend_worker.py`、`formal_gate.py`、`formal_report.py`、`weekend_report.py`、`blitz_report.py`、`learning_curves.py` | 週末延長與週末後那一輪的排程、關卡與彙整 |
| `scripts/reward_profile.py`、`reward_structure.py` | 由訓練紀錄離線分析每秒 reward 的結構(共有輪廓、相關、視窗)|
| `tests/` | 數學、等價性、投影、RM 介面、時間對齊、定位、reward noise 的測試 |

## 這裡沒有放的東西

- **Held-out 評估、週末評估和盲聽素材的程式**(`holdout.py`、`weekend_eval.py`、`listening_study.py`):盲聽收集結束後再補上。
  - 原因：這三個檔案定義了測試音檔的生成 seed。原版模型的權重是公開的，有了 seed,任何人都能重新生成原版的音檔，在「Temporal NFT vs 原版」的盲聽題裡認出哪首是原版。
  - 在補上之前，`formal_gate.py --task holdout` 和 `weekend_worker.py` 裡的評估步驟跑不起來。
  - `evaluate_audiobox.py`、`formal_report.py`、`learning_curves.py`、`weekend_report.py` 讀的是這兩個評估腳本的輸出，所以在補上之前也沒有輸入可用。
- **叢集排程、部署和取回結果的腳本**:裡面是個人帳號和主機設定，和 repo 根目錄的做法一樣不公開。
- **官方 DiffusionNFT 參考程式**:請直接看 NVlabs/DiffusionNFT(commit `cbb14f8`,Apache-2.0)。
- **結果、log、checkpoint**:太大，而且還在跑。正式結果出來後整理到 notes。

> **測試前提:**`pytest temporal_nft/tests` 需要 GCCA 專案在 `PYTHONPATH` 上，否則會在 collection 階段失敗。已知結果(Linux、Python 3.12、torch 2.10):401 passed / 2 skipped / 2 failed(`test_rubric_fork` 的舊 credit.py hash、`test_r2_microbatch_benchmark` 的順序相依誤差 1.8e-7);Windows 另有 4 項 `test_rubric_worker` 因 `os.killpg` 只在 POSIX 存在而失敗。
