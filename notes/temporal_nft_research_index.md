# Temporal DiffusionNFT 研究索引

## 報告與數學

- [研究概要及設定](temporal_nft.md)
- [12/11 研究報告與數學推導](temporal_nft_report_2026-12-11.md) · [PDF](temporal_nft_report_2026-12-11.pdf)
- [12/12 研究報告、Phase B 與數學附錄](temporal_nft_report_2026-12-12.md) · [PDF](temporal_nft_report_2026-12-12.pdf) · [圖表](temporal_nft_figs_2026-12-12)

## 程式與重現

- [程式入口與設定](../temporal_nft/README.md)
- [NFT loss](../temporal_nft/tnft/objective.py) · [逐段信用權重](../temporal_nft/tnft/credit.py) · [訓練與 λ schedule](../temporal_nft/scripts/train.py)
- [Matched Gradient](../temporal_nft/scripts/gradient_diagnostics_v2.py) · [Rubric R2 設定](../temporal_nft/configs/rubric_r2.json)
- [合成 microbatch 等價驗證](../temporal_nft/scripts/efficiency_replay.py) · [λ 排程回歸測試](../temporal_nft/tests/test_lambda_schedule.py)
- [公開版本與研究來源對照](../temporal_nft/PROVENANCE.md)

12/13 的公開增量包含 λ 預算檢查和同 rollout 的 λ 梯度比較。聲學代理需依報告中的資料來源、區段及訓練 seed 解讀。
