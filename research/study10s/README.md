# 10 秒研究(2026-12-15 起)

依 12/15 meeting 結論，正式生成與訓練改為 10 秒。正式組別為 A0 Baseline、A3 標準 DiffusionNFT、A1 DDPO,外加 Best-of-N(N = 1/4/8/16)。Temporal Credit 等 30 秒延伸研究暫停，成果保留在 `research/local_2026-12-14/`、`research/milestone/`,沒有覆蓋。

- [`PLAN_10S.md`](PLAN_10S.md):研究計畫、實驗矩陣、prompt 切分、評估、新 RM 關卡、資源預算、待決事項。
- `code/`:切分與種子(`splits10.py`)、10 秒生成(`gen10.py`)、Best-of-N 精確期望分析(`bon10.py`)與測試。
- `SPLITS_MANIFEST_public.json`:各切分數量與 id 清單的 sha256(不含 id 本身)。

公開版把最終保留集的檔名換成佔位名 `frozen_candidate_list`;部署版程式用真實檔名阻擋讀取。

**進度(12/15 17:40):**
- 程式與測試完成。
- controller Phase 17 已備妥並通過獨立審查(把 30 秒 temporal 項目改為 HOLD,新增 A0 面板 + BoN 候選池，共 45 GPU-min)。
- 實驗室叢集暫時連不上，尚未部署。
- 新 RM 與老師指定的三項指標待確認。
