# 報告撰寫共同規則(給各章節撰寫者)

讀者：組員(懂深度學習、知道專案背景，但沒跟這幾天的實驗)。語言：繁體中文(台灣用語)，術語可附英文。

## 每一章的結構
1. **動機**:為什麼做這個方向，要回答什麼問題。
2. **方法與控制變因**:改了什麼、固定了什麼；config、seed、GPU、checkpoint/輪數、樣本數。
3. **結果**:表格或條列，數字一律附 95% CI(若來源有)與來源標記〔檔名 §節〕。
4. **研究意義**:可支持的結論 / 尚不能支持的結論(兩者都要寫)。
5. 若有圖：用 `![說明](assets/figures/xxx.png)` 或 `assets/b3_ddpo/xxx.png`,下一行 `> 圖 N:…` 寫 2–4 句中文解說(看什麼、結論、限制)。

## 每項主要結果附一個證據標籤(表格或一行)
`Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持`
- 狀態只用：已完成 / 執行中 / 待審查 / PENDING / FAIL(正式失敗)。
- GQ(品質門檻，對同卡 Base,95% CI):CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05,另需 ≥ 1 項獨立改善。+.51 仍是 FAIL。
- 證據等級：CONFIRMED / DESCRIPTIVE(單一 seed 或事後分析)/ HYPOTHESIS / PENDING。

## 研究誠信(必守)
- 只用下列來源中**實際寫出的數字**;找不到就寫「未查證」或「PENDING」,不得推算或編造。
- 單一 seed 結果不得寫成普遍結論；prompt bootstrap CI 不代表訓練 seed 變異。
- 未完成的實驗(NOT_STARTED、排隊中、執行中)只能寫成「排程中，結果 PENDING」。
- 不得宣稱所有問題都是 M3 造成。
- 不提盲聽的匿名代號與模型對照；不寫任何帳號、主機、IP、絕對路徑。
- 合成/模擬結果標示為「合成證據，不是真實模型證據」。

## 來源(相對於 repo 根目錄 expr4_phase2_wt/)
- 最新自動報告(12/20 13:31Z 建置):`notes/expr4_phase2_report/assets/REPORT_ASSETS.md`、`assets/tables/*.md`、`assets/figures/*.png`、`assets/b3_ddpo/*`
- Phase 2 結果與文件:`expr4/ext/docs/` 下的 PHASE2_RESULTS_2026-12-19.md、PHASE2_INCREMENT_2026-12-20.md、PHASE2_WS2_2026-12-20.md、P1A_LEARNING_CURVE_AND_REWARD_HACKING.md、EXPR4_EXTENSION_STATUS.md、EXPR4_EXTENSION_MATH.md、NFT_OFFICIAL_RUBRIC_AUDIT.md、PHASE2_Q4_SELECTION.md、各 PREREG(PREREG.md、PHASE2_AMENDMENT.md、PHASE2_W25*_PREREG.md、PHASE2_DDPO_B3_PREREG.md、PHASE2_V1_VS_15_PREREG.md、PHASE2_V1_IMPL.md)、NUMERICAL_AUDIT_2026-12-20.md
- 原始 Expr4:`expr4/METHODS.md`、`expr4/README*`、`expr4/results/`
- 報告草稿(已有很多帶來源的數字):`notes/expr4_phase2_report_drafts/`(ROOT_CAUSE_EVIDENCE_MATRIX.md、REPORT_DRAFT_OUTLINE.md、QA_20.md、SLIDES_OUTLINE.md)
- 組員分支審查:`notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md`
- 交接與排程:`notes/RESEARCH_HANDOFF_LATEST.md`

## 輸出
- 只寫自己負責的章節，章節標題用 `## N. 標題`(N 用指定編號)，檔案寫到 `notes/expr4_phase2_report/sections/`。
- 不改其他任何檔案；不做 git 操作；不連線叢集。
- 篇幅：每章約 0.5–1.5 頁；重點是解釋與意義，不是流水帳。
