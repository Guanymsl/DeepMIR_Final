# EVALUATION_BLOCKERS(2026-12-14)

| # | Blocker | 影響 | 誰能解 | 建議 |
|---|---|---|---|---|
| B1 | **沒有真實音樂 reference set。** 本機沒有 FMA-Pop | 標準 FAD 本機不能算;本機 FD 只能用 A0 當 reference 量「漂移」 | Codex(叢集) | **12-14 更新(依使用者決定,Tier S 全部在叢集跑):** fadtk 1.1.0 套件內附 `fadtk/stats/fma_pop.npz`(82 MB,2023-10-26)。Codex 先用 `np.load(...).files` 確認是否含 `clap-laion-music`、`vggish`、`MERT-v1-95M-*` 的鍵;有的模型直接用統計量,**不必下載 FMA-Pop 音訊**,缺的模型才下載(見 PROTOCOL Tier S) |
| B2 | **評估器未安裝:** fadtk、LAION-CLAP music checkpoint、VGGish、PaSST、stable-audio-metrics;本機也沒有快取 CLAP 權重 | Tier S 與 CLAP score 本機不能跑 | Codex(叢集) | **12-14 使用者決定:全部交由 Codex 在叢集安裝執行,不占筆電磁碟。** 版本與權重規格見 `HANDOFF_EVALUATION_TO_CODEX.md` |
| B3 | **WAV 只在叢集。** 包括 A1、A2、固定 λ、退火、640 / 1280 里程碑,以及每個 seed 300 首的正式集 | 本機只能評估 2560 首的兩個 seed(各 40 prompt)和 Codex 的 24 prompt 配對集 | Codex | 在叢集用同一份 `eval_std` 跑完整 manifest(見 `HANDOFF_EVALUATION_TO_CODEX.md`) |
| B4 | 缺 checkpoint 或從未訓練。**A2 Temporal DDPO 修正版(84af537)從未完成 GPU 訓練。** A1 只有 lr 1e-5、640 首(baseline 太弱) | DDPO 系列無法公平比較 | Codex | 見 `review/BASELINE_FAIRNESS_REVIEW.md` 的補跑清單 |
| B5 | **seed 數不足。** 本機 2560 首只有 s42、s45;正式 2560 首的獨立評估也只覆蓋這兩個 seed | 方法層級的推論需要 ≥ 3 個訓練 seed(n = 3 時符號翻轉最小 p = 0.25) | Codex | 2560 首的每個 arm 至少 3 個 seed,各 300 prompt |
| B6 | **沒有真人偏好資料** | 無法驗證任何自動指標與人的一致性 | 團隊(聽測) | 盲聽素材與分析程式已在 TNFT 中(`eval_extension_listen.py`) |
| B7 | 配對集(pair320 / pair1280)**沒有附 caption**(training seed、example_id、generation_seed 12-14 已從 sidecar 解析) | 這些集合算不了 MuQ / CLAP 的文字相似度 | Codex | 補上 manifest 欄位 |
| B8 | Rubric-Based TTM 的 CLAP checkpoint、取樣率與 seed 數**未公開** | 數字無法與該論文直接比較 | 文獻 / 作者 | 只比「同 prompt 集、同 checkpoint 下的相對差」 |
| B9 | 同 prompt 多生成 seed 的樣本不足 | 同 prompt diversity 只能用「跨訓練 seed」近似 | Codex | 40 個 prompt 各多生 1 個生成 seed |
| B10 | MuQ-MuLan 權重授權為 CC-BY-NC | 只能做研究用途,投稿時須註明 | — | 已記錄 |
| B11 | **KL-PaSST 沒有可合法取得的配對 reference。** stable-audio-metrics 要求每個 prompt 有同 `ytid` 的真實 MusicCaps 音訊(`ref/<ytid>.wav`)。MusicCaps 只釋出 CSV(caption、ytid、起訖秒數;HF 標示 CC-BY-SA-4.0,只涵蓋標註),**不發布音訊**;AudioSet 只發布 CSV 與 VGGish 特徵(標註為 CC BY 4.0),也不發布音訊。取得音訊只能從 YouTube 下載,受 YouTube 服務條款約束;查無官方或附明確授權的 MusicCaps 音訊鏡像 | KL-PaSST **不報**。團隊目前也沒有已取得 MusicCaps 音訊的紀錄 | 團隊或指導教授(授權判斷) | **保留 blocker,不任意替換**(例如不得改用 FMA 或其他非配對音訊充當 reference,因為那已經不是同一個指標)。若團隊日後取得合法來源,再依 stable-audio-metrics 原樣執行:配對 `ytid`,只用 `is_audioset_eval=True` 的子集,並同時報 audiocraft 方向不同的 KLD 以對照文獻 |
