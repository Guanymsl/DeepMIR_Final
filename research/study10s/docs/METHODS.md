# METHODS:10 秒正式專題的方法

## 1. 模型與生成
- **模型:**ACE-Step 1.5 base 固定不動;A3 / A1 只訓練 LoRA(r8、alpha 8、dropout 0,作用在 q / k / v / o)。
- **推論設定:**沿用正式設定(50 steps、shift 1.0、guidance 1.0),只把長度改成 10 秒。
  - `instrumental = true`、`lyrics = "[Instrumental]"`;
  - 48 kHz 立體聲 WAV。
- **種子:**`seed_for("study10s", example_id, k)`,其中 seed_for(*items) = int(sha256(":".join(items))[:8], 16) mod (2³¹ − 1)。所有臂共用同一套種子。
- **候選池:**k = 0 是面板(Baseline),k = 0–15 是 BoN 候選池。
- **重現檢查:**生成 job 會重生成前幾首，並與已存的 WAV 比對(容差 1e−3)。
- **controller:**每個 GPU 項目都經過獨立審查，部署到單一 controller,由它排程;不另開 executor。

## 2. Prompt 與純器樂規則
- 來源是 gcca 的 prompt manifest。
  - 訓練用 policy_train;
  - development 用 gradient_eval,依 `seed_for("weekend_validation", id)` 排序後切成 dev_panel 與 dev_screen。
- 凍結的最終集(frozen_candidate_list 第 301–600 項)從未開啟;程式會拒絕讀取它。
- **instrumental_filter_v2:**決定性的語意規則，判斷 caption 是否要求人聲。
  - 否定語境(without vocals、no singing、instrumental version)不排除;
  - 不確定的人聲類描述一律排除;
  - 只排除，不改寫;
  - 依原順序補題。
- **切分(v2):**dev_panel_instr 20、dev_screen_instr 78、train_instr 1314。公開版只放雜湊與數量(SPLITS_MANIFEST_public.json)。
- **生成後的人聲檢查(`eval/vocal_check.py`):**
  - PaSST 的 AudioSet 人聲類機率，加上 CLAP 零樣本(「有人聲」對「無人聲」);
  - 門檻 = MusicCaps 器樂參考音訊的第 95 百分位(policy_train 列，各 150 首)。
  - 合規失敗只記錄，不刪除、不後處理、不針對特定模型重生成。

## 3. 評估
- **Audiobox Aesthetics:**PQ / CE / CU / PC。
- **CLAP:**
  - laion-unfused(文字對齊);
  - HW3 協定的 music checkpoint(music_audioset_epoch_15_esc_90.14.pt)。
- **MuQ-MuLan**(文字對齊)。
- **KL-PaSST:**相對有 MusicCaps 參考音訊的 prompt 計算;softmax 版與 av-benchmark 的 sigmoid 版都報。
- **FD-VGGish:**小 n,不是標準 FAD,只作描述。
- **訊號統計:**最後有聲時間、尾端靜音、last1_rel_db、clipping。
- **舊 AIME RM:**只當參考，不當訓練目標，也不當獨立證據。
- **新版 RM:**只作為 A3 / A1 的訓練目標與 BoN 的選擇器，報告時與獨立指標分開。
- **統計:**以 prompt 為單位的配對 bootstrap(B = 10000)95% CI;多個對比時標明是否預先登記。

## 4. 訓練(新版 RM 到達後)
- **包裝器:**`train/train10.py` 包住未修改的 TemporalDiffusionNFT `scripts/train.py`。
  - A3 = standard NFT、A1 = DDPO;
  - group 4、10 秒、credit 關閉(lambda_local 0);
  - 只接受通過 validation / freeze 的 MAIN RM;
  - 訓練 prompt = train_instr v2。
- **lr 篩選:**`train/screen_rules.py` v2.1,在任何篩選資料出現前寫定。
  - 在 dev_screen_instr 78 題上與 A0 配對;
  - fail-closed;
  - 平手時取最小 lr。
- **公平比較:**相同 rollout 數、各自篩選 lr,另報「reward 對 GPU 秒數」;A1 的 KL 與 A3 的 velocity MSE 不能直接比較(math/ddpo_vs_nft/)。
- **Best-of-N:**從同一個候選池用新版 RM 選擇;N 個候選子集的精確期望用 `code/bon10.py` 計算。

## 5. 非時間延伸研究
- 每個研究都依 12 步流程執行：問題、文獻、形式化、假設、推導、預測、MC、實資料離線、GPU 設計、正式驗證、理論與實驗比較、結論與負面結果。
- 預測與驗收條件在看結果前凍結(PREDICTIONS_PREREG.md + sha256)。
- 代理 reward(合成、mock、舊 RM、獨立指標)只用來探索，與正式 RL 結果分開，不當作正式效果。
