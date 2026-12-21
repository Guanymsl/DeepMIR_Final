# 研究里程碑:固定 ACE-Step 下的 Temporal Credit Diffusion RL(2026-12-10 → 12-15)

這個資料夾是 12/10 到 12/15 的**累積研究報告**,內容包含 Codex、Claude 與使用者三方的工作。前段讓人快速掌握重點，後段是完整技術細節，供研究者與 AI 獨立審查。今晚的實驗結果出來後會增量更新，文件開頭標示版本。

## 閱讀順序

| 文件 | 內容 | 適合誰 |
|---|---|---|
| [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md) | 研究問題、架構圖、方法演進、8 個主要發現、主表 | 所有人(10 分鐘) |
| [RESEARCH_MILESTONE_2026-12-10_to_2026-12-15.pdf](RESEARCH_MILESTONE_2026-12-10_to_2026-12-15.pdf) | 完整報告 PDF(Part I–VI) | 教授、組員 |
| [METHOD_EVOLUTION.md](METHOD_EVOLUTION.md) | 各代方法：為什麼出現、改了哪裡、成功或失敗 | 想懂脈絡的人 |
| [RESEARCH_TIMELINE.md](RESEARCH_TIMELINE.md) | 12/10–12/15 逐日歷史(假說、實驗、結果、方向調整、來源) | 審查者 |
| [METHODS.md](METHODS.md) | 20 項方法與數學推導，每項都標明證明 / 假說 / TOY / REAL | 研究者 |
| [BENCHMARK.md](BENCHMARK.md) | 全部 benchmark 與配對統計(依 seed 家族分開) | 研究者 |
| [NEGATIVE_RESULTS.md](NEGATIVE_RESULTS.md) | 所有被否定的假說、不確定的檢驗、工程失敗 | 審查者 |
| [LITERATURE.md](LITERATURE.md) | 文獻定位：已確認發現、可能原創方向、尚未證明的部分、論文還缺什麼 | 教授、審查者 |
| [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | repo 結構、方法對應檔案、評估器版本、統計方法、狀態清單 | 想重現的人 |
| [RESEARCH_MILESTONE.md](RESEARCH_MILESTONE.md) | 上述全部合併成一份 Markdown(方便機器讀) | AI 審查 |
| [evidence/](evidence/) | 匿名 CSV / JSON(逐曲評分、主表、對比、來源對照) | 獨立重算 |

## 一句話結論(interim)
- 逐秒 reward 的時間 credit(A6)本身會放大 RM 的尾段偏差，損傷音樂品質(4 個 seed 一致)。
- 訓練時把尾段 reward 換成主體平均(R0-body)可以修好它(seed 46 交互作用 +0.52 PQ)。
- 正式驗收還要 seed 42。
- 更好的約束方法(時間信任域)今晚出結果。

## 公開範圍
- **不公開:**音檔、模型權重、prompt 與 caption、clip id、叢集主機資訊、controller 程式、最終保留集。
- **保留集:**從未讀取。
- **逐曲資料:**只有匿名化後的版本(prompt 以不可逆雜湊代替)。
