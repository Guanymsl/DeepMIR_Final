# math/data:`math/bon`、`math/estimators`、`math/ddpo_vs_nft` 腳本讀取的匿名資料(30 秒,舊 AIME RM)

- `group_rewards_real_oldRM.csv`:每次更新、每組的 reward(run、update、r0…r31)。
- `perclip_noids.csv`:逐首指標，`prompt_idx` 為匿名序號(原 id 對照表只在本機)。
- `trainlog_noids.csv`:逐次更新的訓練 log(R_mean、G、梯度範數、reference deviation 等)，沒有 prompt id。

全部通過私有 pattern 與 id/caption 掃描。run 名稱中的 `5090` 是控制器 job 名稱的一部分(已在原有公開文件出現)。
