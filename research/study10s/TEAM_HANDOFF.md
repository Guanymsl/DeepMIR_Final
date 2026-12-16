# TEAM_HANDOFF:給組員的交接(10 秒研究，2026-12-16)

**先講結論:**
1. 10 秒的 A0 Baseline 與 Best-of-N 候選池已有實測結果，可以直接引用(`docs/BENCHMARK_10S.md`)。
2. 組員交付的 RM(Robust_RM M3)已接上並驗收，判定 **NOT_ACCEPTED**。不改模型就能補的有兩項(欄位、長度規則);實質問題是 M3 幾乎不看文字、會獎勵低通(`M3_VALIDATION.md`)。
3. 因此**還沒有任何正式的 10 秒 checkpoint**。A3(NFT)/ A1(DDPO)的訓練管線、lr 篩選規則與公平比較規格都已備妥，等 RM 決定後就能跑。
4. 30 秒 seed-46 的 DDPO 公平基準:「R0A6 勝過 DDPO」不成立(`track_b_s46/`)。

## 需要組員提供或決定的事
| 項目 | 為什麼需要 | 填在哪裡 |
|---|---|---|
| M3 權重、backbone、訓練資料的授權 | 驗收第 1 項 `1_fields` FAIL 的原因 | `rm_m3/team_rm_fields_m3.json`(目前是 `UNKNOWN`) |
| M3 訓練資料與本研究 prompt(MusicCaps caption)是否重疊 | 同上(`overlap_with_study_prompts`) | 同上 |
| 是否接受 M3 當主線 RM(加上文字對齊守門與頻寬檢查) | M3 不看文字、獎勵 4–6 kHz 低通;正式 RL 需要額外守門 | 由使用者決定;規則已寫在 `docs/REWARD_HACKING_MONITOR_PREREG.md` |
| 老師指定的三項必測指標 | 目前只能推測(FD-VGGish、KL-PaSST、CLAP HW3) | 確認後更新 `docs/BENCHMARK_10S.md` |

## 現在就能用的東西
- **A0 Baseline 數字:**`docs/BENCHMARK_10S.md` 表 (b);逐首匿名數據 `results/A0_instr20_perclip_anonymised.csv`。
- **器樂切分:**數量與 id 雜湊在 `results/SPLITS_MANIFEST_instr_v2_public.json`;有 gcca prompt manifest 的人可以用 `code/instrumental_filter.py` 重建並核對雜湊。
- **評估套件:**`EVALUATION_GUIDE.md`。
- **RM 介面與驗收:**`RM_INTEGRATION.md`。要接新的 RM,實作 `RewardAdapter`,跑 `rm/rm_validation.py`,通過後凍結。
- **訓練:**`TRAINING_GUIDE.md`(需要 TemporalDiffusionNFT、gcca_experiment、ACE-Step 權重)。
- **理論:**`docs/THEORY.md`(BoN、advantage 估計器、DDPO 對 NFT)。
- **負面結果與撤回的說法:**`docs/NEGATIVE_RESULTS.md`。

## 注意事項
- 10 秒(Track A)與 30 秒(Track B)的數字不能混用;排名只在同一張卡、同一個 seed 內比較。
- 舊 AIME RM 只當參考，不能當獨立證據。主線 RM 只作訓練目標與 BoN 選擇器。
- 凍結的最終測試集(第 301–600 項)從未開啟;程式會拒絕讀取。公開版程式用佔位名 `frozen_candidate_list`,所以 `code/instrumental_filter.py` 的雜湊和部署版不同(判斷邏輯相同);公開版 `train/train10.py` 兩個雜湊都接受。
- 公開資料只有彙總與匿名逐首表;prompt、caption、id、音檔、權重都不在 repo 裡。

## 本次沒有公開、留在本機的
- 私有結果與資料(含 id 的逐首表、M3 原始輸出、prompt manifest、音檔)。
- Studies 1–7 的紀錄(含 prompt 層級統計，待隱私整理)。
- 估計器研究用的大型匯出檔(`math/data/`,約 30 MB);`math/estimators/` 的程式需要它才能重跑實資料部分。
- controller 的部署 bundle、叢集與 WSL 腳本、執行 log。
