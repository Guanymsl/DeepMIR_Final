# STANDALONE:不用遠端 controller 重跑 10 秒研究(A0 → 訓練 → 評估 → BoN)

本檔是「拿到 repo 就能在自己的機器上重跑」的完整指令表。遠端 controller(票據、Slurm、驗收紀錄)**不需要**:
`pipeline/standalone.py` 對每個子指令寫出 controller 原本會寫的票據,再在同一個行程裡呼叫真正的 job 程式
(`pipeline/launch.py`、`bon_launch.py`、`step.py`、`select_lr.py`、`evalx.py`),參數改成一般命令列參數。
環境怎麼裝見 `env/README.md`;模型、雜湊見 `env/models.json`。

**範圍與限制(先讀)**
- 這條路徑能重跑:A0 生成、A3 / A1 訓練(含續訓與 fork)、面板生成、M3 評分、完整客觀評估與配對統計、Best-of-N、30 秒 Temporal 訓練器。
- **做不到的**:controller 端的驗收(`run_job.py`、`gates.py`、`advance.py`)沒有公開;這裡只保留 job 自己的前置檢查
  (票據與 pin、M3 凍結、切分雜湊、裝置名稱、smoke 規則、DEGENERATE 規則)。換言之 job 會正確地拒絕開始或中止,
  但不會產生 controller 的「accepted」紀錄,也不會自動排下一個 job。
- GCCA 專案(隊友的實驗程式)不在 repo;訓練與生成需要它(`env/README.md` 1.1 節)。需要連它一起拿到,才能跑 GPU 部分。
- 舊 AIME RM 的權重(30 秒賽道 B)不公開;10 秒的 M3 要自己用 `env/setup_m3_env.sh` 取得,且 M3 的再散布授權尚未確認。
- 這份 repo 內沒有也不會有:音訊、權重、prompt 文字與 id、凍結的最終測試集(`frozen_candidate_list` 第 301–600 項,程式碼一律拒絕它)。
- 這台環境只能驗證到「靜態檢查 + dry-run + 合成資料 + CPU 測試 + mock 端到端」;真實 GPU 長跑(A3 / A1 的 160 / 640 次更新)沒有在本次整理中重跑,
  數字以 `results/` 與 `docs/BENCHMARK_10S.md` 的既有紀錄為準。

## 1. 環境變數(全部由你自己設;repo 不含任何私人路徑)

```bash
export GCCA_ROOT=<GCCA 專案根目錄>                       # prompt manifest、ACE-Step 介面、checkpoints/、third_party/ACE-Step-1.5
export PYTHONPATH=$GCCA_ROOT/src                          # gcca 套件
export ROBUST_RM_REPO=<Robust_RM checkout>                # setup_m3_env.sh 的輸出
export TEAM_RM_SERVER_PYTHON=<M3 venv 的 python>          # 子行程傳輸用
export T22_RESULTS=<結果根目錄,容量 > 50 GB>               # 或每個指令加 --results
export T22_DEVICE_NAME="NVIDIA GeForce RTX 5070 Ti"       # 預設值;換卡要改,軌跡也不再與原本逐位元相同
export T22_BON_DEVICE_NAME="NVIDIA GeForce RTX 5090"      # 只有 Best-of-N 的 k = 16..31 用到
# 只有 eval 子指令需要:
export T22_ACESTEP_PYTHON=<eval 環境的 python>            # = trainer 環境 + audiobox_aesthetics
export T22_AUDIOBOX_DIR=<audiobox 權重資料夾>
export T22_MUQ_VENDOR=<含 muq 套件的資料夾> T22_MUQ_CACHE=<MuQ-MuLan 權重快取>
export T22_CLAP_CKPT=<music_audioset_epoch_15_esc_90.14.pt>
# 選用:
export T22_TRAINER_SRC=<訓練器原始碼資料夾>               # 預設 = repo 的 temporal_nft/
export T22_ALLOW_PIN_DRIFT=1                              # 只在你刻意改了被 pin 的檔案時用;結果不再等同已審查版本
```
必須在 Linux(或 macOS)上跑:`gcca_view` 用符號連結(不改動你的 GCCA 資料夾,也不會連到凍結集合)。
`python pipeline/standalone.py -h` 列出全部子指令;每個子指令的 `-h` 有參數說明;全域旗標 `--dry-run` 只印出命令、不啟動任何東西。

先做靜態檢查(不需要 GPU,不載入模型):
```bash
cd research/study10s
python pipeline/standalone.py doctor        # M3 凍結、pin、切分雜湊、訓練器雜湊、環境變數;PASS 才往下
python pipeline/standalone.py plan --arm A3 # 印出該 arm 的完整指令順序(A1 同)
```

## 2. A0:未訓練基底模型的面板(k = 0..15)

```bash
python pipeline/standalone.py a0-panel                # dev_panel_instr(20 個 prompt)× k 0–15 = 320 首,10 秒,48 kHz 立體聲
python pipeline/standalone.py a0-screen               # A0 在 dev_screen_instr(78 題)的 k = 0 + M3 分數,學習率篩選的對照組
```
輸出:`$T22_RESULTS/study10s/A0_dev_panel_instr/A0/<example_id>_k<k>.wav`、同名 `.json`(含 `wav_sha256` / `prompt_sha256`)與 `repro.json`
(生成前先重生成前幾首與已存 WAV 比對)。生成時間依 GPU 而定,本次整理沒有重新量測。
生成的種子固定為 `seed_for("study10s", example_id, k)`。

## 3. 訓練:A3(標準 DiffusionNFT)與 A1(標準 DDPO)

固定設定(寫在 `train/configs/{nft,ddpo}_10s.json`,`train10.py` 會逐項核對):G = 4、LoRA r 8、alpha 8、dropout 0、q / k / v / o、
seed 42、10 秒、器樂(`instrumental = true`、`lyrics = "[Instrumental]"`)、50 steps、shift 1.0、guidance 1.0,時間 credit 關閉(`lambda_local = 0`)。
訓練 prompt 是 `train_instr`(1314 個器樂 prompt)。獎勵是 M3(子行程傳輸,微批次 1)。

### 3.1 照原本的預先登記流程(smoke → 篩選 → 選學習率 → u160 → 面板 → 評估 → 正式)
```bash
for ARM in A3 A1; do
  python pipeline/standalone.py smoke --arm $ARM          # M3 smoke:前向決定性、續訓一致、rewind、abort probe
done
python pipeline/standalone.py screen --arm A3 --lr 1e-5   # A3 的學習率格:1e-5、4e-5、1e-4;每個 160 次更新 + dev_screen k = 0 + M3 分數
python pipeline/standalone.py screen --arm A3 --lr 4e-5
python pipeline/standalone.py screen --arm A3 --lr 1e-4
python pipeline/standalone.py screen --arm A1 --lr 1e-4   # A1 的格:1e-4、3e-4、6e-4
python pipeline/standalone.py screen --arm A1 --lr 3e-4
python pipeline/standalone.py screen --arm A1 --lr 6e-4
python pipeline/standalone.py select-lr --arm A3          # 由已完成的三個 screen 決定性地選 lr(規則在 PREREG_P22_TRACK_A.md);寫 track_a/t22_selection/A3.json
python pipeline/standalone.py select-lr --arm A1
python pipeline/standalone.py panel --arm A3 --update 160 # 用選定的 checkpoint 生成 dev_panel k = 0..15
python pipeline/standalone.py eval  --arm A3 --update 160 # 完整客觀評估(見第 6 節),並與 A0 比較;若結果 DEGENERATE,該 arm 依預先登記規則停止
python pipeline/standalone.py formal --arm A3             # 由 u160 的狀態精確 fork 到 640 次更新(A1:加 --retry 為容忍 parity 的重試;--ignore-degenerate 必須在報告中揭露)
python pipeline/standalone.py panel --arm A3 --update 640
python pipeline/standalone.py eval  --arm A3 --update 640
```
研究實際選到的學習率:A3 = 1e-4、A1 = 6e-4(`results/auto/BENCHMARK_10S_AUTO.md`)。每個 job 會在輸出資料夾寫步驟紀錄(`steps/`);訓練 run 的資料夾含 `state.pt`、`summary.json`、`train_log.jsonl`、`manifest.json`;前一步的輸出不齊或雜湊不符時,下一步直接拒絕(退出碼 2)。時間:A3 約 9.0 s/update、A1 約 11.3 s/update(RTX 5070 Ti),
所以 u160 的純訓練約 24–30 分鐘、u640 約 1.6–2 小時(= 更新數 × s/update;另加每個 screen 的 k = 0 生成與評分)。`--hours` 設定 job 的截止時間(預設 48 小時;到期時訓練器在該輪結束後停止並寫 `deadline_stop.json`,可用 `--resume` 接續)。

### 3.2 自由指定的訓練(`train`):A3 lr 1e-4 與 A1 lr 6e-4,含續訓
```bash
python pipeline/standalone.py train --arm A3 --lr 1e-4 --updates 160 --tag my_a3 --milestones 80 160
python pipeline/standalone.py train --arm A1 --lr 6e-4 --updates 160 --tag my_a1 --milestones 80 160

# 中斷後從存下的訓練狀態續訓(同一個 --tag,設定、程式雜湊、GPU 型號必須與原 run 相同,否則訓練器拒絕):
python pipeline/standalone.py train --arm A3 --lr 1e-4 --updates 160 --tag my_a3 --resume

# 由已完成的 run(--fork-from 給的是先前 train 指令的 tag)延伸到 640(optimizer 軌跡不變,等同正式 fork;父 run 以符號連結唯讀使用,不會被改):
python pipeline/standalone.py train --arm A3 --lr 1e-4 --updates 640 --tag my_a3_u640 --fork-from my_a3
```
輸出在 `$T22_RESULTS/study10s/standalone/<tag>/tree/results/<tag>/`:`state.pt`(optimizer、舊權重、RNG;續訓用)、
`train_log.jsonl`(每次更新一列:loss、reward、`update_seconds`、`peak_vram_gib` 等)、`manifest.json`(設定與程式雜湊)、
`study10s_reward.json`(M3 的 sha 與 adapter 紀錄)、`milestones/update_NNNN.pt`(LoRA 權重,21.1 MiB)。
`--check-template` 會再核對與原本 job 相同的已解析設定(`pipeline/pins/resolved_templates.public.json`)。
`--arm` 只接受 A3 / A1;其他方法請用第 7 節的 30 秒訓練器。

## 4. 從 checkpoint 生成面板(`gen`)與 M3 評分(`score`)

```bash
# 面板:dev_panel_instr × k 0..15,從 checkpoint(state.pt 或 milestones/update_NNNN.pt)
python pipeline/standalone.py gen --arm A3 --state $T22_RESULTS/study10s/standalone/my_a3/tree/results/my_a3/state.pt \
       --split dev_panel_instr --k 16 --name my_a3_panel
# 只要前 3 個 prompt 的快速檢查:加 --max-prompts 3 --k 2

# M3 評分:子行程傳輸,凍結檢查(rm/FREEZE 的公開版在 pipeline/pins/FREEZE.public.json)
python pipeline/standalone.py score --dir $T22_RESULTS/study10s/my_a3_panel --split dev_panel_instr --out $T22_RESULTS/study10s/my_a3_panel_m3.json
```
`gen` 輸出格式與 A0 相同(第 2 節)。`score` 在 M3 子行程裡逐首評分(微批次 1),`--out` 是每首的 M3 分數表。
M3 的子行程由 `rm/reward_adapter.py` 啟動(`TEAM_RM_SERVER_PYTHON`),只傳 wav 與 caption,不載入訓練環境的 torch。

## 5. Best-of-N(k = 0..31)

```bash
python pipeline/standalone.py bon-gen   --tag a0           # k = 16..31 的候選(RTX 5090 上生成;k = 0..15 沿用面板)
python pipeline/standalone.py bon-gen   --tag a3_u160      # 其他 tag:a1_u160、a1_u640(A3 在 u160 即依規則停止,沒有 u640)
python pipeline/standalone.py bon-score --tag a0           # 32 個候選的 M3 分數 → track_a_bon/t22bon_score_<tag>/bon_scores.json
python pipeline/standalone.py bon-analyze --tags a0 a3_u160 a1_u160 a1_u640 --out bon32.json --B 10000
python analysis/render_bon32.py bon32.json out_dir         # BON_RESULTS.md + bon_curves.csv(只有彙總,不含 per-prompt 資訊)
```
`bon-analyze` 只用 CPU 與 numpy:精確的順序統計權重 `w_{M,N}(r) = C(M-1-r, N-1) / C(M, N)`(`code/bon10.py`,sha256 已 pin)、
N ∈ {1, 2, 4, 8, 16, 32}、以 prompt 為單位的 bootstrap(B = 10000,種子 20261216)。方法與預先登記:`docs/PREREG_P22D_BON.md`。

## 6. 完整客觀評估與配對統計

`standalone.py eval` 已經串好(第 3.1 節);也可以直接呼叫評估程式:
```bash
cd research/study10s
python eval/eval10.py --clips <面板資料夾> --out <輸出資料夾> --label MY_RUN --device cuda
#   指標:signal、audiobox(PQ / CE / CU / PC)、clap_unfused、muq、refaudio(FD-VGGish、KL-PaSST);另可加 --metrics ...,clap_general
python eval/clap_hw3_10s.py --clips <面板資料夾> --manifest <含 caption 的 json> --ckpt $T22_CLAP_CKPT --out <輸出資料夾> --device cpu
python eval/paired.py --a A0/per_clip.csv --b A3/per_clip.csv --out paired_A3_vs_A0.json --B 10000   # 差值 = B − A,prompt cluster bootstrap
```
`eval10.py` 的 Audiobox / MuQ / FD-VGGish / KL-PaSST 要用 `research/local_2026-12-14/evaluation/eval_std`(預設自動找到,可用 `EVAL_STD_ROOT` 覆蓋)與 GCCA 的 `refmetrics`;
`standalone.py eval` 走的是 `pipeline/ev_models.py`(兩個子行程環境,不經 eval_std),兩條路徑的指標定義相同。
輸入的每個 wav 必須剛好 10 秒、48 kHz、數值有限,否則拒絕執行(不會補零)。`eval10.py` 會核對 `.json` 的 `wav_sha256` / `prompt_sha256`。
`standalone.py eval` 另外算與 A0 的旗標(`DEGENERATE` 等,規則見 `docs/PREREG_P22_TRACK_A.md`),寫 `eval_metrics.json` 與 `eval_report.json`。
指標定義與已知問題(`laion/larger_clap_music` 權重壞掉,改用 M3 的 CLAP 或 `larger_clap_general`)見 `EVALUATION_GUIDE.md`、`eval/README.md`。
穩健性測試(音訊擾動、M3 的敏感度)見 `robustness/` 與 `M3_VALIDATION.md`。

## 7. 30 秒 Temporal 訓練器(賽道 B,舊 RM)

`temporal_nft/` 是 30 秒賽道的訓練器;10 秒的 A3 / A1 也是由它的 `scripts/train.py` 執行(`train10.py` 不改它任何一行,只在外面包一層)。
```bash
cd temporal_nft
export GCCA_ROOT=<GCCA 專案根目錄>; export PYTHONPATH=$PWD:$GCCA_ROOT/src
PY=<trainer 環境的 python>
$PY scripts/train.py --config configs/standard_nft.json --method standard        --reward aime --updates 40 --tag demo_a3    # A3
$PY scripts/train.py --config configs/standard_nft.json --method double_centered --reward aime --updates 40 --tag demo_a6    # A6
$PY scripts/train.py --config configs/standard_nft.json --method ddpo            --reward aime --updates 40 --tag demo_a1    # A1(DDPO)
$PY scripts/train.py ... --tag demo_a3 --resume                                  # 續訓
$PY scripts/train.py ... --tag demo_a3_640 --fork-from demo_a3 --updates 640     # 延伸
# 不需要 GPU / 權重的合成獎勵:--reward synthetic
```
`--method` 可選:standard、direct、direct_additive、clip_centered、group_centered、double_centered、global_preserving、ddpo、local_ddpo、segment_ddpo。
實驗矩陣由 `scripts/research_matrix.py` 產生(節點名稱在公開版改為 lane0–lane2);λ 退火、批次 credit(A8)等進階選項見 `../../notes/temporal_nft.md`、`temporal_nft/scripts/a8_offline.py` 與 `research_matrix.py`。
30 秒需要 8.6 GiB 以上的 GPU;賽道 B 的舊 RM 權重(AIME reward head)不公開,所以沒有它就只能用 `--reward synthetic` 驗證程式。
CPU 測試:`cd temporal_nft && PYTHONPATH=$PWD:$GCCA_ROOT/src pytest tests -q`(約 25 秒)。

## 8. 沒有 GPU 時能做的驗證

```bash
cd research/study10s
python pipeline/tests/test_standalone.py                  # 79 項檢查:登錄表、票據、pin、selector、拒絕規則、dry-run、隱私掃描(不需 torch)
python pipeline/analysis/test_bon32.py                    # BoN 統計(CPU)
python pipeline/tests/test_parity_patch_p22d.py /tmp/p22d_work   # A1 parity 容忍補丁(需要 torch + gcca;WORK_DIR 必須不存在)
python code/test_splits10.py; python code/test_bon10.py; python code/test_instrumental_filter.py
python -m pytest rm train eval robustness -q              # 見 env/README.md;部分測試需要 BS1770_PATH(rm/test_reward_adapter.py)
python train/smoke/mock_e2e.py --no-lock                  # mock 端到端:假的小 decoder + MockRM,真的訓練器程式(任一張 CUDA 卡,< 200 MiB);只是煙霧測試,不是結果
```
`train/smoke/mock_e2e.py` 檢查:A3 四次更新與「兩次 + 續訓兩次」逐位元相同、credit 關閉、A1 三次更新(parity、KL)、A1 的 abort guard。

## 9. 預期輸出與時間總表(RTX 5070 Ti)

| 步驟 | 主要輸出 | 時間(只有訓練有實測的 s/update;其餘本次沒有重新量測) |
|---|---|---|
| a0-panel | 320 個 wav + json + repro.json | 依 GPU |
| smoke(每 arm) | `smoke/<job>/` 的檢查報告,PASS / FAIL | 依 GPU |
| screen(每個 lr) | 160 次更新、checkpoint、dev_screen k = 0 的 78 首 + M3 分數 | 訓練 24–30 分鐘 + 生成與評分 |
| select-lr | `track_a/t22_selection/<ARM>.json` | 秒 |
| panel u160 / u640 | 320 個 wav | 依 GPU |
| eval | `eval_metrics.json`(每首的表)、`eval_report.json` | 依 GPU |
| formal(640 次更新) | `state.pt`、milestones | A3 約 1.6 小時;A1 約 2 小時 |
| bon-gen(每 tag,k = 16..31) | 320 個 wav | 依 GPU(RTX 5090) |
| bon-analyze | `bon32.json` | 秒 |

GPU 記憶體:訓練峰值約 8.5 GiB;生成與評分更少。同一個 job 不要同時在同一張卡上跑兩個。
