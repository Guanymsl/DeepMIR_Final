# track_b_s46:30 秒 Temporal 研究(Track B)seed 46 的 DDPO 公平基準、TTR 配對與 MQAScore

**這裡是 30 秒 Track B 的結果，放在 study10s 底下只是為了一起交付。不得與 10 秒正式結果混用。**單一訓練 seed(46)、24 個 development prompt、舊 RM、RTX 5070 Ti。

| 檔案 | 內容 |
|---|---|
| `DDPO_S46_RESULTS.md` | DDPO(A1)seed 46 對 R0A6 的預先登記結果:ΔPQ(R0A6 − A1)= −0.136 [−0.285, +0.017],未偵測到差異，所以「R0A6 勝過 DDPO」不成立;CE −0.247 [−0.446, −0.062] 顯著較差 |
| `ddpo_s46_out.json` | 鎖定分析的原始輸出 |
| `ddpo_s46_crossjob.py`、`crossjob_and_logs.txt` | 探索性跨 job 比較(未預先登記) |
| `TTR_PAIR_RESULTS.md`、`REVIEW_TTR_PAIR_RESULTS.md` | 時間信任域配對(PD3A6 / M23A6):C2 不成立，依規則 1 只作描述;獨立審查 |
| `m2_pair_out.json` | TTR 配對鎖定分析輸出(含固定狀態 G / T5 / D_final20) |
| `MQA_EVAL_PLAN.md` | MQAScore 評估計畫(HW3 協定) |
| `mqa_eval_lane2_r2.json` | MQAScore 評估 job 的彙總(PASS) |
| `mqa_s46_paired.txt` | 13 個配對對比(描述性，沒有預先登記;B = 10000) |
| `mqa_s46_perclip_anon.json` | 逐首 MQAScore,只有 prompt 序號，沒有 id |

- 預先登記與分析程式在 `../../local_2026-12-14/rm_robustness/ddpo_s46/`(`DDPO_S46_PREREG.md`、`ddpo_s46_analysis.py`)與 `../../local_2026-12-14/rm_robustness/ttr/`(`TTR_PAIR_PREREG.md`、`ttr_pair_analysis.py`)。
- 主表數字整合在 `../../milestone/BENCHMARK.md`(F46 表與 §3.8)。
- 文件內提到的 `fact_r0_a6_*_s46` 等是面板(job)名稱;節點名稱已遮蔽。
