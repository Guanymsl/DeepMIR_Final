# 簡報圖表(本機副本，點開即可看)

每張圖的標題建議、資料來源與一句話解讀，請看 [PRESENTATION_FIGURE_INDEX.md](PRESENTATION_FIGURE_INDEX.md)。本頁只列出檔案位置。圖表數字快照時間為 2026-12-21 05:31Z。

## 主結果與診斷(Phase 1–2)
- [a_learning_curves.png](figures/report_latest/a_learning_curves.png):訓練曲線
- [c_spectrogram_examples.png](figures/report_latest/c_spectrogram_examples.png):頻譜圖比較
- [c_spectrum_diff.png](figures/report_latest/c_spectrum_diff.png):平均頻譜相對 Base 的差
- [e_b3_gradients.png](figures/report_latest/e_b3_gradients.png):NFT B3 梯度分解
- [f_q4_interaction.png](figures/report_latest/f_q4_interaction.png):LR × reference 的 2×2 交互作用
- [i_matched_lr.png](figures/report_latest/i_matched_lr.png):matched LR 比較
- [b_ar_controller.png](figures/report_latest/b_ar_controller.png):Adaptive Reference V1 控制器
- [h_training_variability.png](figures/report_latest/h_training_variability.png):同設定重跑的訓練變異
- [g_cross_gpu.png](figures/report_latest/g_cross_gpu.png):跨 GPU 重現
- [d_x05_probe.png](figures/report_latest/d_x05_probe.png)、[d_x05_replication.png](figures/report_latest/d_x05_replication.png):X05 低通 × 來源，M3 探測與不重疊複驗
- [d_x06_bon.png](figures/report_latest/d_x06_bon.png):X06
- [figure2_objective.png](figures/phase2/figure2_objective.png):Phase 2 報告圖 2

## DDPO B3
- [fig_b3_adamw_decomposition.png](figures/b3_ddpo/fig_b3_adamw_decomposition.png)
- [fig_b3_kl_vs_mse_constraint.png](figures/b3_ddpo/fig_b3_kl_vs_mse_constraint.png)
- [fig_b3_ratio_vs_checkpoint.png](figures/b3_ddpo/fig_b3_ratio_vs_checkpoint.png)
- [fig_b3_reference_cosine.png](figures/b3_ddpo/fig_b3_reference_cosine.png)
- [fig_b3_update_norm_vs_checkpoint.png](figures/b3_ddpo/fig_b3_update_norm_vs_checkpoint.png)
- 數值表：[ddpo_vs_nft_b3_table.md](figures/b3_ddpo/ddpo_vs_nft_b3_table.md)

## Phase 3(Stage 0 離線分析)
- [fig01_offline_corruption.png](figures/phase3/fig01_offline_corruption.png):M3 與 Audiobox 對音訊損壞的反應
- [fig02_offline_model_scores.png](figures/phase3/fig02_offline_model_scores.png):各模型的離線分數
- [fig08_spectral_diagnostics.png](figures/phase3/fig08_spectral_diagnostics.png):頻譜診斷
- Phase 3 R0/R1/R2 的正式 test 目前沒有現成的圖，請用 [RESEARCH_PROGRESS_20261221.md](RESEARCH_PROGRESS_20261221.md) 裡的表格做。

## 展示案例(demonstration,不是無偏樣本)
- [mean_spectrum_D100_all_arms.png](../deliverables_20261221/figures_presentation/mean_spectrum_D100_all_arms.png):D100 全部 100 首的平均頻譜，沒有挑選。
- 案例頻譜圖放在 `../deliverables_20261221/figures_presentation/`(case_A–E)。**盲聽仍在收集中**,放上投影片時請改成「案例 1、2…」,不要標模型名稱，也不要顯示檔名裡的 prompt 編號。

本資料夾是 GitHub(`codex/expr4-phase3` 的 `expr4/presentation_20261222/`)的本機副本;18:00 更新時會一起同步。
