# TRAINING_GUIDE:10 秒 A3(DiffusionNFT)/ A1(DDPO)訓練

> **不用 controller 重跑:**完整的指令表(A0、A3 / A1 訓練與續訓、面板、評分、評估、BoN)在 [STANDALONE.md](STANDALONE.md),環境與權重清單在 [env/](env/README.md)。`TNFT_ROOT` 預設就是 repo 的 `temporal_nft/`(已與審查過的訓練器逐位元相同,`train10.py` 會驗證)。

**現況(2026-12-16):**已有 10 秒 checkpoint:A3 NFT u160(依規則停止)、A1 DDPO u160,以及 A1 DDPO u640(正式重跑 PASS)。清單、sha256 與取得方式見 [MODEL_CHECKPOINTS.md](MODEL_CHECKPOINTS.md),結果見 `results/track_a/`。訓練 reward 是 M3,其 gate 仍是 NOT_ACCEPTED(授權欄位待補，見 `M3_VALIDATION.md`),所以結果都標「M3 (gate NOT_ACCEPTED)」。下面是流程。

## 1. 設定(固定)
- ACE-Step 1.5 base 固定，只訓練 LoRA(r 8、alpha 8、dropout 0,q / k / v / o)。
- 10 秒、50 steps、shift 1.0、guidance 1.0、`instrumental = true`、`lyrics = "[Instrumental]"`。
- group size 4、每個樣本 4 個訓練 timestep、整段 reward(時間 credit 關閉,`lambda_local = 0`)。
- 預設 160 次更新(篩選);正式延伸到 640 次(2560 個樣本，與 30 秒研究的公平預算相同)。
- 訓練 prompt:`train_instr` v2(1314 個器樂 prompt;id 雜湊 `0999dc1c…`)。
- 設定檔:`train/configs/nft_10s.json`(A3)、`train/configs/ddpo_10s.json`(A1)。`learning_rate` 是 null,必須由 `--lr` 指定。

## 2. 需要的東西(不在 repo 裡)
| 項目 | 指定方式 |
|---|---|
| TemporalDiffusionNFT checkout(訓練器、生成器) | `TNFT_ROOT`(或 `--tnft-root`) |
| gcca_experiment(prompt manifest、ACE-Step 環境) | `GCCA_ROOT` |
| ACE-Step 1.5 權重 | `ACESTEP_CHECKPOINTS_DIR` |
| 主線 RM 與其 `FREEZE.json` | `ROBUST_RM_REPO` + `--rm-freeze <FREEZE.json>` |
| GPU | 約 6–9 GiB(一張 RTX 5070 Ti 夠);筆電的 6 GB 卡放不下 |

`train10.py` 會檢查 `train.py` 與每個 `tnft/*.py` 的 sha256 是否等於審查過的版本;不同的訓練器需要重新審查。

## 3. 指令
```
# lr 篩選(每個 lr 一個 run;網格 A3:1e-5 / 4e-5 / 1e-4,A1:1e-4 / 3e-4 / 6e-4)
python train/train10.py --arm A3 --lr 4e-5 --rm team --rm-freeze <FREEZE.json> --seed 42 --milestones 80 160 --tag s10_A3_lr4e-5_s42
python train/train10.py --arm A1 --lr 3e-4 --rm team --rm-freeze <FREEZE.json> --seed 42 --milestones 80 160 --tag s10_A1_lr3e-4_s42

# 在 dev_screen_instr(78 題,k = 0)上生成(見下方說明),再用主線 RM 打分，與 A0 配對
python train/score_dir.py --dir <OUT>/<arm> --rm team --rm-freeze <FREEZE.json> --captions <captions.json> \
       --expect-split dev_screen_instr_v2 --out <scores.json>

# 選定的 lr 精確延伸到 640 次更新
python train/train10.py --arm A3 --lr <LR> --rm team --rm-freeze <FREEZE.json> --seed 42 --updates 640 \
       --tag s10_A3_lr<LR>_s42_u640 --fork-from s10_A3_lr<LR>_s42
```
- **生成 dev_screen_instr 的注意事項:**本 repo 的 `code/gen10.py` / `code/splits10.py` 只認得 v0 切分(`dev_panel` / `dev_screen`,含要求人聲的 prompt)。器樂 v2 切分是用 `code/instrumental_filter.py` 的判定導出;釘 v2 雜湊的生成 bundle 在 controller 那邊，還沒公開。`score_dir.py --expect-split dev_screen_instr_v2` 會核對資料夾的 prompt 集合雜湊(`6a6e9c02…`),集合不對就拒絕。
- 選 lr 的規則寫在 `train/screen_rules.py`(v2.1),在任何篩選資料出現前固定:
  - 缺 guard 結果、delta 有 NaN、長度不一致、少於預計更新數(INCOMPLETE)、缺 deviation / KL 欄位(MISSING_METRIC)→ 不合格(fail-closed);
  - NOT_MOVING 的 run 不會被選;
  - 與最佳 run 的配對 95% CI 含 0 的都算平手，取其中最小的 lr。
- A3 的門檻單位是 reference velocity-MSE,A1 是 DDPO reference transition KL,兩者不能換算(`math/ddpo_vs_nft/DDPO_VS_NFT.md` §6.1)。
- 舊 RM 或 mock 只能用來測管線:`--rm old_aime_reference --smoke`,tag 必須以 `SMOKE_` 開頭。腳本範例:`train/smoke/gpu_smoke_real.sh`。

## 4. 公平比較(A3 對 A1)
- 規格:`math/ddpo_vs_nft/FAIR_COMPARISON_SPEC.md`。相同 rollout 數、各自篩選 lr、同型號 GPU;同時報告「reward 對 rollout 數」與「reward 對 GPU 秒數」。
- 計算量(30 秒實測，舊 RM):DDPO 每次更新是 NFT 的 1.10 倍(5070 Ti)/ 1.17 倍(5090)秒,backward 與 AdamW 步數是 2 倍(`train/TRAINING_PREP.md` v2 修訂第 5 點,`math/ddpo_vs_nft/REAL_CHECK.md`)。
- 每個正式 checkpoint 都要套用 `docs/REWARD_HACKING_MONITOR_PREREG.md` 的旗標(文字對齊、Audiobox、頻寬、多樣性)。

## 5. Advantage 估計器
- 維持現行估計器(popSD + 1e-4,clamp ±5)。EB 類收縮只能當另外預先登記的研究，兩個方法要同樣套用(`math/estimators/RECOMMENDATION.md`)。

## 6. 測試
```
cd train && python -m pytest -q -p no:cacheprovider test_train_prep.py
```
- 只用 CPU,不需要模型權重。部分測試需要 `GCCA_ROOT` 指到有 prompt manifest 的 gcca_experiment(本次的測試結果見 `STATUS.md`)。
