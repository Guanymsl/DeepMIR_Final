### G5 早期研究線(和 G1–G4 不可直接比較)

這些階段的 backbone、reward、片長、評估集與評估器都不同(理由見 §0)。只列每條線最關鍵的絕對值與差值。逐項出處在 `COMPLETE_RESEARCH_REPORT.md` 第 2–6 章與 `ALL_EXPERIMENTS.csv`(P0–P4 列)。

| 階段 | 設定 | 評估集(分級) | 關鍵結果(絕對值 → 差值) | 標籤 |
|---|---|---|---|---|
| P0 Reward Model | MusicPrefs BT 頭 | 5-fold prompt 不重疊 CV(validation),3 seed 平均 | 準確率:system_bt 0.6231、rm_ab 0.7030、rm_dragon 0.7238(無 CI);larger_clap_music 權重壞掉，結果撤回 | CONFIRMED / RETRACTED |
| P1 DDPO 不加 KL | 1.5 SFT、10 s、rm_ab | test553(553 × 4 seeds = 2212 對;該階段正式 test) | Base rm_ab 0.5266、PQ 7.5124 → run A Δrm_ab −0.1071 [−0.1237, −0.0907]、響度 +1.20 dB;N2 −0.5036(崩潰);4/4 變差 | CONFIRMED |
| P1 DDPO β .04 | 同上 | test553 | run B Δrm_ab +0.0524 [+0.0448, +0.0596]、跨 RM rm_dragon +0.0773;6/6 為正;最長 L180 +0.1910 | CONFIRMED(只有訓練用 RM 與同家族 RM) |
| P1 Local Credit | 同上，5 seeds | test553,Holm 校正 | LC − DDPO +0.063(Holm p .038);LC − TP +0.078(.023);LC − BC +0.055(.047);第二次置中無效(LC − CC +0.011,p .43);120 epoch 時 LC − DDPO +0.075(p .11) | CONFIRMED(訓練 RM) |
| P2 Temporal DiffusionNFT 640 | 1.5 SFT、30 s、AIME 1 Hz RM,3 seeds | development 300 | A6 − A0 ΔR +0.0387 [+0.011, +0.067] | PRELIMINARY |
| P2 2560 | 同上，7 seeds | development 300 | A3 − base +0.2464 [+0.2101, +0.2826](7/7);A6 − A3 +0.0363 [−0.0073, +0.0798],p .078、Holm .156;本體 −0.166(0/7)、尾段 +0.845(7/7) | CONFIRMED(A3)/ NO-EFFECT(A6 對 A3) |
| P2 A6 的 reward hacking | 同上 | development | 92.5 % / 87.5 % 的片段取消淡出;MuQ 多樣性 0.319 / 0.346(base 0.467 / 0.480);Audiobox PQ −0.25 / −0.25(A3 +0.17 / +0.13) | CONFIRMED |
| P2 失敗臂 | 同上 | development | A7 3/3 seed 崩潰(−1.069);A5 1/1 崩潰(−1.026);Rubric 設定 R2 兩臂被偏離 guard 中止 | FAILED |
| P2 R0-body 因子實驗 | s46 單 seed | panel | R0A6 PQ 7.698 vs A6 7.134(+0.564 [+0.291, +0.827]);「R0A6 勝過 DDPO」不成立(ΔPQ −0.136 [−0.285, +0.017]) | PRELIMINARY / NO-EFFECT |
| P2 修正 LR 的 DDPO | lr 3e-4、2560 樣本 | s42 panel 24 prompts | PQ 7.66 vs A0 7.48(+0.18 [+0.04, +0.32]);早期「A1/A2 DDPO 幾乎不動」因 lr 寫死 1e-5(bug B5)撤回 | PRELIMINARY / RETRACTED |
| P3 study10s:M3 驗證 | 官方 M3 | RM 驗證(val 77 對)與擾動測試 | M3 幾乎不看文字(自己 prompt − 打亂 prompt +0.009 [−0.146, 0.171]);AIME 排序 0.696(舊 RM 0.699);低通加分(6 kHz +0.20、4 kHz +0.25,CI > 0)→ gate NOT_ACCEPTED | CONFIRMED |
| P3 Track A NFT u160 | lr 1e-4、10 s | dev panel 20 × 16 | M3 +0.613 [+0.510, +0.729],但 bw30 −1799 Hz、72.8 % 片段落在 4 kHz 以下 → DEGENERATE(門檻有校準缺陷：未訓練 A0 已有 51.9 %) | DESCRIPTIVE(dev,單 seed) |
| P3 Track A DDPO u640 | lr 6e-4 | dev panel | M3 +0.680、PQ +0.324、CE +0.645,但 CLAP −0.039、MuQ −0.069;u160 時 M3 只 +0.085,第 480 次更新後才上升 | DESCRIPTIVE(dev,單 seed) |
| P3 Best-of-N | Base 32 選 1(用 M3 挑) | dev | 勝過 DDPO u640 單次生成:M3 +0.548、CE +0.436、CLAP +0.065 | CONFIRMED(dev) |
| P4 Expr4 正式 test100 | 1.5 Base、M3、單 seed | test100 | CLAP / FAD / KL:Base 0.2486 / 6.34 / 1.520;DDPO 0.2306 / 6.29 / 1.504(只有 CLAP 顯著變差 −0.0179 [−0.0291, −0.0074]);NFT 0.1350 / 12.23 / 2.043(三項都顯著變差) | CONFIRMED(單 seed) |

注意:
- P4 的 test100 絕對值與 G1 的 B0 / B1 / B2 相同，是同一批生成與評估，不是獨立複驗。差值的 CI 來自兩次不同的 bootstrap,所以小數點後略有差異(例:B2 ΔFAD 在 Expr4 正式報告為 +5.89 [+4.07, +7.18],在 Phase 3 table05 為 [+4.15, +7.07])。
- 10 秒研究 Track A 的 backbone 有文件矛盾:model card 寫 1.5 base,其他文件寫 1.5 SFT。本表依多數文件採 SFT。
