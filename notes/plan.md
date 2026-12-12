# 實驗計畫:新增項目

2026-11-28 新增以下三項。

## 1. 交叉 RM 評估:用 A 訓練、用 B 評估

- DDPO 的 reward 只用一個 RM,另一個特徵完全不同的 RM 只拿來評估。
- 兩個候選 RM:
  - Audiobox v2:Audiobox Aesthetics 特徵加 MLP。
  - DRAGON v3:music CLAP 特徵加 kernel head。
- 判讀方式:
  - 訓練用 RM 的分數上升,但評估用 RM 不動或下降,就是 reward hacking。
  - 兩個 RM 的分數都上升,才算真的變好。
- 規則:用 Audiobox 系 RM 當 reward 時,Audiobox Aesthetics 不能當獨立評估指標。

## 2. Best-of-N baseline

- 做法:
  - 每個 test prompt 用 base ACE-Step 生成 N 首。
  - 挑訓練用 RM 分數最高的那首。
  - 完全不訓練。
- N 的範圍:{1, 4, 8, 16}。
- 產出:報「評估用 RM 的分數」對 N 的曲線。
- 用途:當作 RM 在不訓練的情況下能帶來多少改進的參考上限。DDPO 贏不了 Best-of-N 的話,訓練就沒有價值。
- 論文對應:組員整理的論文清單裡的推論時方法,包括 DITTO、Uehara 和 LiDAR。
- 成本:sft 30 s 一首約 1.7–3.3 秒(RTX 5070 Ti)。

## 3. MusicCaps 切分:照 Rubric-Based(arXiv 2610.03589v2 §3.3.1)

- 論文:5,521 條 caption 當 prompt,只切一次,所有實驗共用,比例為 4,416 / 552 / 553。
- 論文沒有公開切分清單或程式。
  - 這是 §3.3.1 本文的說法;附錄 A.7、A.11 沒逐字讀到。
  - 所以只能照比例重切,用固定 seed,無法做到逐條一致。
- Prompt 欄位:用 `caption`(論文寫 "expert-written captions")。
- 長度:30 s(論文 §4.5 的聽測片段長度)。
- 待確認:
  - MusicPrefs 的 120 個 prompt 是否來自 MusicCaps。如果是,要從 test 排除,避免 RM 評估受污染。
- 資料來源:HF `google/MusicCaps` 的 `musiccaps-public.csv`。
  - 約 2.9 MB,CC-BY-SA 4.0,不需要申請權限。
  - 已下載(見 README)。
