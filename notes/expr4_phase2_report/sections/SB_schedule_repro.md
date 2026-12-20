## 附錄 B:實驗狀態與 GPU 排程(2026-12-20 15:37Z = 23:37 台灣時間)

**怎麼讀「狀態」：** controller 的 PASS 只表示「作業跑完，輸出檢查通過」，**不代表品質門檻(GQ)通過**。GQ 結果看各章的證據標籤與 `assets/tables/master_vs_base.md`。

### B.1 已完成
- **Phase 2 共 82 項作業已結束：** 77 項 PASS(作業完成),5 項 FAIL。13:51Z 之後新完成:AR dual s43、AR dual s44、AR prop s43、Rubric LOO lr1e4。
- 5 項 FAIL 都保留原始紀錄，依預註冊處理，不重跑也不改判：

| 作業 | 意義 |
|---|---|
| `P2_B3_NFT_exact_s42` | 第一版失敗，由 `P2_B3_NFT_exact_s42_v2` 取代(第 12 章) |
| `P2_Q4_low_u600_gate`、`P2_Q4_high_u600_gate` | Q4 延長到 600 輪的條件未觸發，依預註冊不延長，14 個 u600 項目不會執行 |
| `P2_WS2_recover_X01b` | 原始作業(job 1689)失敗，紀錄保留；之後用已核對的原 300 段 WAV 與原 M3 快取完成同規格評估，作為 5070 Ti 同卡 Base〔PHASE2_WS2_2026-12-20 §1〕 |
| `P2_B3_DDPO_s42_R04` | gradient linearity .107 > .05,正式 FAIL,依預註冊排除(第 26 章) |

### B.2 執行中與排隊中(兩條 lane,每條同時 1 個執行 + 1 個排隊)
ETA 是**上限**,依各作業的時間上限依序累加；實際通常較早。時間為台灣時間(UTC+8)。

| lane | 作業(依序) | 狀態 | 最晚完成 |
|---|---|---|---|
| 0(RTX 5090) | AR prop δ1.2e-3 s44 | 執行中 | 12/21 00:29 |
| 0 | Matched LR:smoke → DDPO 1e-4 → NFT 6e-4 weak → NFT 6e-4 strong → DDPO 4e-5(s42) | 排隊 | 12/21 05:47 |
| 0 | ACE-Step v1:smoke → Base EVD → NFT formal → NFT strong(s42) | 排隊 | 12/21 10:47 |
| 0 | Matched LR 複驗 gate(4 個)→ 條件觸發才跑 s43/s44 複驗(最多 8 個) | 依 gate | gate 12/21 11:27;複驗最晚 12/21 21:23(在凍結後) |
| 0 | v1 擴展 gate(2 個)→ 條件觸發才跑 s43/s44(最多 4 個) | 依 gate | 凍結後 |
| 1(RTX 5070 Ti) | Rubric LOO groupstd | 執行中 | 12/21 02:25 |
| 1 | Rubric LOO cref1e4 → ts4 | 排隊 | 12/21 07:55 |
| 1 | DDPO β=.02 s46 | 排隊 | 12/21 09:07(25s 部署後順延到約 11:32) |
| 1 | (wave 25s,獨立審查中)統一 drift 指標 → B3 機制重放 → gate | 未部署 | 部署後約 12/21 10:20 |
| 0 | (wave 25s)fp32 修正版 B3 | 未部署 | 凍結後 |

- **凍結時間：** 12/21 18:00(台灣)。
- **實際速度：** Rubric LOO lr1e4 只用了約 78 分鐘(上限 240),所以下表的上限通常明顯偏晚。
- **凍結前預計會有結果：** AR prop s44、matched LR s42 四格、v1 s42、Rubric LOO 其餘三臂、25s lane 1 項目(若部署)。
- **凍結後才完成，屆時標 PENDING:** matched LR 與 v1 的條件式複驗、25s fp32 項目。
- **自動化：** controller 每 10 分鐘推進一次，報告管線每 10 分鐘重建表格與圖。兩者都在叢集上執行，不依賴本機。

## 附錄 C:重現方式

**環境。**
- 程式在 `expr4/`;Phase 2 延伸在 `expr4/ext/`,每個實驗一個 YAML,放在 `expr4/ext/experiments/`。
- 私有資料根目錄 `$EXPR4_ROOT` 不進 git,內容是 checkpoint、音訊、D100 reference 特徵。
- 評估環境見 `expr4/README.md`(CLAP、VGGish/PaSST 權重都做 sha256 檢查，不會自動下載)。
- 精度：DiT 用 bf16 autocast,LoRA master 用 fp32,TF32 關閉；LoRA r=8、α=8、q/k/v/o。設定在 `expr4/configs/expr4.yaml`。

**跑一個實驗。**
```bash
cd expr4
python ext/run_ext.py --exp P2_Q4_high_strong_s43_u200 --root $EXPR4_ROOT   # 訓練 + D100 EVD,輸出 ext/<ID>/STATUS.json
python -m pytest tests -q                                                    # 單元測試(含各 wave 的 gate 測試)
```
- 實驗之間的相依與優先序在 `expr4/ext/experiments/ORDER.json`,由叢集上的 controller 依序執行。
- 預註冊文件在 `expr4/ext/docs/PHASE2_*_PREREG.md`。gate 程式是 `expr4/ext/phase2_quality_gate.py`。

**重建表格與圖。**
- `expr4/ext/report_pipeline/`(叢集 cron 版本的副本，路徑改成 placeholder):`code/build_report.py` 讀各實驗的 EVD,產生 `tables/` 與 `figures/`。
- 本報告用的輸出放在 `notes/expr4_phase2_report/assets/`(12/20 15:21Z 建置)。
- 所有 CI 都是 prompt-paired bootstrap(4,000 次；FAD 1,000 次)，**不包含訓練 seed 的變異**。

**已知的重現限制。**
- 同 GPU、同 seed 的生成可逐位元組重現。
- 跨 GPU(5090 對 5070 Ti)有小差異(第 9 章)。
- 同 seed 重新訓練不會逐位元組相同：FAD 差距最大約 4.4(第 10 章)。

## 附錄 D:GitHub 上的檔案位置(branch `codex/expr4-phase2`)

| 內容 | 位置 |
|---|---|
| 本報告(Markdown、PDF、圖表素材) | `notes/expr4_phase2_report/` |
| 實驗程式 | `expr4/`、`expr4/ext/*.py` |
| Configs | `expr4/configs/`、`expr4/ext/experiments/*.yaml`、`ORDER.json` |
| 數學推導 | `expr4/ext/docs/EXPR4_EXTENSION_MATH.md`、`expr4/ext/math/` |
| Pre-registration | `expr4/ext/docs/PREREG.md`、`PHASE2_AMENDMENT.md`、`PHASE2_*_PREREG.md` |
| 實驗結果與統計表 | `notes/expr4_phase2_report/assets/tables/`、`expr4/ext/docs/PHASE2_RESULTS_2026-12-19.md`、`PHASE2_INCREMENT_2026-12-20.md`、`PHASE2_WS2_2026-12-20.md` |
| 圖表 | `notes/expr4_phase2_report/assets/figures/`、`assets/b3_ddpo/` |
| 獨立審查紀錄 | `notes/expr4_phase2_reviews/` |
| Official DiffusionNFT 與 Rubric paper 對照 | `expr4/ext/docs/NFT_OFFICIAL_RUBRIC_AUDIT.md` |
| 嘉元 branch 審查 | `notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md` |
| 數值稽核 | `expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md`、`expr4/ext/analysis/numaudit_toy/` |
| 交接與排程 | `notes/RESEARCH_HANDOFF_LATEST.md`、本報告附錄 B |

**不放上 GitHub 的內容：** credentials、模型權重與 checkpoint、生成音訊、盲聽匿名對照表、受試者個別資料、研究者專用的音訊診斷附錄。
