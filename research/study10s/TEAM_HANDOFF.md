# TEAM_HANDOFF:給組員的交接(10 秒研究，2026-12-16 晚更新)

## READY FOR TEAM COLLABORATION
- **Repository:**https://github.com/Guanymsl/DeepMIR_Final
- **分支:**`claude/local-research-20261213`
- **PR:**https://github.com/Guanymsl/DeepMIR_Final/pull/2(draft;不要 merge,除非全組同意)
- **Commit:**以分支 HEAD 為準(`git log -1`);本段寫成時的前一版是 f084491。
- **接手手冊:**`TAKEOVER_RUNBOOK.md`(A–G 節：概要、現況、下一步指令、已知問題、重現、故障處理、責任歸屬)。
- **最新數字:**`results/auto/BENCHMARK_10S_AUTO.md`、`results/auto/benchmark_10s.json`、`results/auto/CHECKPOINT_MANIFEST.md`。這些檔案在叢集上每小時自動重建，用 `code/publish_bundle.sh` 一個指令發布。**自動 push:MANUAL PUSH REQUIRED**(叢集沒有、也不應放 GitHub 憑證)。
- **交接階段:**
  - Stage 1 協作：READY。
  - Stage 2 研究交接：NOT READY,只差團隊可讀的模型 / 音檔存放處。
  - Stage 3 執行控制權：NOT READY,需要新負責人自己的叢集權限。
  - 各階段細節見 runbook。

**先講結論:**
1. **NFT(A3,lr 1e-4)u160 被預先登記的 DEGENERATE 規則停止，正式 u640 不跑。**
   - M3 +0.613 [+0.510, +0.729],但頻譜明顯下移：bw30 −1.8 kHz,d_z −2.31。這和 M3 會獎勵低通的驗收發現一致。
   - 原始規則與結果不改。
   - 規則本身的絕對門檻有校準缺陷:A0 本身就有 51.9% 的片段低於 4 kHz。
   - 當天提出的相對規則(share 差 > 0.20)一樣會停止 A3(+0.209),先前說可依此繼續是錯的，已撤回。
   - 詳見 `results/track_a/U160_RESULTS.md`、`docs/NEGATIVE_RESULTS.md`。
2. **DDPO(A1,lr 6e-4)u160 的 M3 增益不轉移到其他指標。**
   - M3 +0.085,但 PQ −0.14、CU −0.26、CLAP −0.020、MuQ −0.029。
   - 標 OVEROPT_SUSPECT,這是警告，不是停止條件，所以依原規則繼續。正式訓練第一次在第 349 次更新被數值檢查(parity 0.0128 > 1e-2)中止(工程失敗);重跑 u640 PASS:M3 +0.680、PQ +0.324、CE +0.645、CLAP −0.039、MuQ −0.069、多樣性 0.85。放寬的容忍範圍沒有被用到。見 `results/PHASE22D_RESULTS.md` §1。
3. **兩種 RL 在 u160 都沒有在獨立指標上帶來明確改善。**
   - A3 的 Audiobox CE / CU 上升，但和低通同時出現，要靠盲聽分辨。
   - 相對地,A0 + M3 Best-of-16 讓 PQ +0.59、CE +1.14、CU +0.57。
   - 「Best-of-N 有效、RL 退化」是目前最重要的研究問題。
   - N = 32 完整結果(四個模型):A0 Best-of-32 對 DDPO u640 單次生成仍是 M3 +0.548、CE +0.436、CLAP +0.065(PQ 打平);兩邊都做 Best-of-32 時，訓練只剩 M3 優勢(+0.448)。見 `results/PHASE22D_RESULTS.md` §2–4。
4. M3 關卡仍是 **NOT_ACCEPTED**,所有結果都帶這個標記。waiver 不等於第三方授權。
5. **不能直接比較的組合:**
   - NFT u160 對 DDPO u160 才是同預算比較;
   - DDPO u640 是 4 倍預算;
   - 10 秒與 30 秒的結論不混用。

## 組員現在就能開始的事(不需要停任何 GPU 工作)
- 報告與簡報：用 `results/auto/` 與 `results/track_a/U160_RESULTS.md` 的數字;理論在 `docs/THEORY.md`。
- 文獻查證：七項研究(`docs/EXPERIMENT_MATRIX.md`)。
- 數學研究：`math/`。
- 客觀評估與 benchmark 解讀:`EVALUATION_GUIDE.md`。
- 盲聽準備：設計評分表與統計;音檔取得方式見 runbook §E。
- 讀程式、找 bug:`train/`、`eval/`、`rm/`、`code/`。
- 請用自己的分支工作，不要修改正在運作的 controller。

## 需要 M3 作者(Robust_RM)提供的事
請看 `docs/TEAMMATE_REQUEST_M3.md`,要點:
| 項目 | 為什麼需要 | 備註 |
|---|---|---|
| M3 權重(`M3_best.pt`)的授權,以及是否可在公開 repo / 報告中再散布分數 | 關卡 `1_fields` 的 `licence_weights` | Robust_RM repo 沒有 LICENSE;M3 由 TuneJury(CC-BY-NC-4.0)初始化 |
| 訓練資料各來源的授權(MusicPrefs 卡片沒寫授權、SongEval 資料未查) | `licence_training_data` | 我們不會自行捏造 |
| (選擇性)TuneJury 預訓練是否含 AIME 測試對或 MusicCaps caption 當 prompt | 澄清 `5_ranking` 的汙染疑慮與 prompt 重疊缺口 | 我們已查 M3 自己的 prompt:0 筆重疊 |

若回覆顯示授權不允許我們的用途,受影響的訓練與結果撤回並記錄。另外還需要確認老師指定的三項必測指標(目前推測 FD-VGGish、KL-PaSST、CLAP HW3)。

**模型與音檔存放處(需要團隊決定):**u160 checkpoint 已複製到擁有者叢集空間裡的交接資料夾，附 SHA256SUMS。但該空間只有擁有者帳號能讀，需要團隊指定一個可共享、符合授權的位置(例如團隊雲端硬碟或私人 HF repo)。授權確認前不公開。

## 現在就能用的東西
- **A0 Baseline 數字:**`docs/BENCHMARK_10S.md` 表 (b);逐首匿名數據 `results/A0_instr20_perclip_anonymised.csv`。
- **器樂切分:**數量與 id 雜湊在 `results/SPLITS_MANIFEST_instr_v2_public.json`;有 gcca prompt manifest 的人可以用 `code/instrumental_filter.py` 重建並核對雜湊。
- **評估套件:**`EVALUATION_GUIDE.md`。
- **M3 整合、關卡 v1 / v2 數字、授權欄位證據:**`M3_INTEGRATION.md`、`docs/M3_FIELDS_EVIDENCE.md`。
- **預先登記(訓練結果出來前寫定):**`docs/PREREG_P22_TRACK_A.md`、`docs/SCREEN_GUARD_PREREG_2026-12-16.md`、`docs/REWARD_HACKING_MONITOR_PREREG.md`。
- **RM 介面與驗收:**`RM_INTEGRATION.md`。要接新的 RM,實作 `RewardAdapter`,跑 `rm/rm_validation.py`,通過後凍結。
- **訓練:**`TRAINING_GUIDE.md`(需要 TemporalDiffusionNFT、gcca_experiment、ACE-Step 權重)。
- **理論:**`docs/THEORY.md`(BoN、advantage 估計器、DDPO 對 NFT)。
- **負面結果與撤回的說法:**`docs/NEGATIVE_RESULTS.md`。
- **實驗狀態矩陣:**`docs/EXPERIMENT_MATRIX.md`(七項研究 × NFT / DDPO / ACE-Step,逐格標狀態)。
- **新版 NFT 監測與探索性實驗設計(未執行):**`docs/NFT_MONITOR_V2_DESIGN.md`。

## 注意事項
- 10 秒(Track A)與 30 秒(Track B)的數字不能混用;排名只在同一張卡、同一個 seed 內比較。
- 舊 AIME RM 只當參考，不能當獨立證據。主線 RM 只作訓練目標與 BoN 選擇器。
- 凍結的最終測試集(第 301–600 項)從未開啟;程式會拒絕讀取。公開版程式用佔位名 `frozen_candidate_list`,所以 `code/instrumental_filter.py` 的雜湊和部署版不同(判斷邏輯相同);公開版 `train/train10.py` 兩個雜湊都接受。
- 公開資料只有彙總與匿名逐首表;prompt、caption、id、音檔、權重都不在 repo 裡。

## 本次沒有公開、留在本機的
- 私有結果與資料(含 id 的逐首表、M3 原始輸出、prompt manifest、音檔)。
- Studies 1–7 的紀錄(含 prompt 層級統計，待隱私整理)。
- 估計器研究用的大型匯出檔(`math/data/`,約 30 MB);`math/estimators/` 的程式需要它才能重跑實資料部分。
- controller 的部署 bundle、叢集與本機啟動腳本、執行 log。
