# MODEL_CHECKPOINTS:模型 checkpoint 清單(權重不在本 repo)

本檔只列清單與雜湊;**權重、續訓狀態與評估音訊都不放進公開 repo**(獎勵模型的授權尚未確認,且檔案很大)。
取得方式:團隊交接包(team handoff package);擁有者經團隊儲存位置分享。收到後用交接包內的 `SHA256SUMS` 驗證,再比對下表的 sha256。

## 共通設定
- 基底模型:ACE-Step 1.5 base(凍結),只訓練 LoRA;LoRA 設定 r 8、alpha 8、q / k / v / o 投影層(下表 `LoRA` 欄)。
- 30 秒(賽道 B):舊獎勵模型(AIME reward head,sha256 `cd81ecea…`),Temporal DiffusionNFT 的各個臂。
- 10 秒(賽道 A):團隊的 M3 魯棒獎勵模型(驗收 gate 仍是 NOT_ACCEPTED;授權欄位待補),只有 A1(DDPO)與 A3(標準 DiffusionNFT)。
- 檔案格式:每個權重檔是 `torch.save` 的 dict(`record`、`updates`、`current`、`elapsed_seconds`、`generated_samples`);`current` 是 LoRA 張量。
  `final_update_XXXX.pt` 是從 `state.pt['current']` 抽出的同格式檔(原本只有 state.pt 才含最終權重);雜湊是抽出後的檔案的。
- 續訓需要 `state.pt`(含 optimizer、舊權重、RNG)。續訓時設定、程式碼雜湊、GPU 型號都必須與原 run 相同,否則訓練器拒絕。方法見 `STANDALONE.md`(`train --resume`)、`TRAINING_GUIDE.md` 與 `TAKEOVER_RUNBOOK.md`。
- 共 229 個 checkpoint:7 個 10 秒、222 個 30 秒;其中 76 個附有續訓狀態(分級 S);其餘為只含最終權重與紀錄的分級 W(同一批 seed 掃描,`state.pt` 仍留在叢集)。

## 賽道 A:10 秒(M3 獎勵)

全部 seed 42。A1 的學習率 6e-4 與 A3 的 1e-4 是 u160 的正式評估對象;其餘是學習率篩選用的 run。

| id | 方法 | seed | 更新數 | 學習率 | LoRA | 最終權重 sha256 | 大小 | 續訓狀態 | 評估狀態 |
|---|---|---|---|---|---|---|---|---|---|
| `T10_A1_lr1e-4_s42_u160` | Standard DDPO (A1) | 42 | 160 | 0.0001 | r8/α8/dropout 0/q+k+v+o | `81786736ef852e88c2df4565a225b0717f265ed84b51b2403ad9e56afb2ffc3b` | 21.1 MiB | 有(84.6 MiB) | 僅 LR 篩選(78 題篩選集) |
| `T10_A1_lr3e-4_s42_u160` | Standard DDPO (A1) | 42 | 160 | 0.0003 | r8/α8/dropout 0/q+k+v+o | `25b413339840cd0fbbcd7de68bed7aa47a5c2f2f15d93d6e2d24c06df945dc83` | 21.1 MiB | 有(84.6 MiB) | 僅 LR 篩選(78 題篩選集) |
| `T10_A1_lr6e-4_s42_u160` | Standard DDPO (A1) | 42 | 160 | 0.0006 | r8/α8/dropout 0/q+k+v+o | `e57d4f7c43041d6c43c3e36b5df00ea237a1596f99d100c3317e82bb1a6d174a` | 21.1 MiB | 有(84.6 MiB) | 正式 u160 評估已完成(見 `results/auto/BENCHMARK_10S_AUTO.md`) |
| `T10_A1_lr6e-4_s42_u640` | Standard DDPO (A1) u640 | 42 | 640 | 0.0006 | r8/α8/dropout 0/q+k+v+o | `de0c544a29e99620a3d9647ce6ad53f1182b840191db4f8379c1771fc32a9025` | 21.1 MiB | 有(84.6 MiB) | u640 面板與評估已跑完(評估音訊在交接包;結果尚未寫入公開的 BENCHMARK) |
| `T10_A3_lr1e-4_s42_u160` | Standard DiffusionNFT (A3) | 42 | 160 | 0.0001 | r8/α8/dropout 0/q+k+v+o | `53a84918bf17afae9e0425f081f9fd186f6cdaf5a468eebfc8771a4164538d0a` | 21.1 MiB | 有(84.6 MiB) | 正式 u160 評估已完成(見 `results/auto/BENCHMARK_10S_AUTO.md`) |
| `T10_A3_lr1e-5_s42_u160` | Standard DiffusionNFT (A3) | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `a51103f59f8cc3e42182385822a652681dadaa018b8b6e93a35c4bfbe108368a` | 21.1 MiB | 有(84.6 MiB) | 僅 LR 篩選(78 題篩選集) |
| `T10_A3_lr4e-5_s42_u160` | Standard DiffusionNFT (A3) | 42 | 160 | 4e-05 | r8/α8/dropout 0/q+k+v+o | `daf067378d8774bf1f69da09c68bbdc7255a897516c9ba4b9ec03ff32b493bac` | 21.1 MiB | 有(84.6 MiB) | 僅 LR 篩選(78 題篩選集) |

另外各 run 還有 u80 的中途權重(只在交接包內,不另列雜湊)。

## 賽道 B:30 秒(舊獎勵,Temporal DiffusionNFT)

方法欄是訓練設定檔裡的 `method` 欄位;臂名(A3、A6、A7、B1、R0A6、DMA6、PD3A6、M23A6 等)在 id 的結尾,定義見研究報告與 `track_b` 說明。
學習率欄是設定檔的值(`1e-05` 是預設)。

| id | 方法(config) | seed | 更新數 | 學習率 | LoRA | 最終權重 sha256 | 大小 | 續訓狀態 | 評估狀態 |
|---|---|---|---|---|---|---|---|---|---|
| `T30_codex_phase2_s50_linear_floor025_2560` | double_centered | 50 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `3fe59e1814bcd59f03974adc41e88158884a56c8c06a2b8eb1597c6383b5b697` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_codex_phase2_s50_switch_2560` | double_centered | 50 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `4dbf0195f03807f184692d851d69817b468a0da86e212897a85d06316b10b75d` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_codex_s50_r0_a6_to_a3_1280` | double_centered | 50 | 320 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `017ebfcf9121fa6e29d0d0084b857df7eeab31653dfd5eb6feb1b8815d069a0c` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_dm_lr_lane1_s46_DMA6` | double_centered | 46 | 640 | 4.9e-06 | r8/α8/dropout 0/q+k+v+o | `142438bd98912abe8d8d5847e7305104b36b998e79fb0f71f0857ebb1be68776` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_dm_pair_5090_s42_DMA6` | double_centered | 42 | 640 | 6.3e-06 | r8/α8/dropout 0/q+k+v+o | `1edc44f8ea710b9405a2b206329f9894f4029f6b61bb421740ab81ec2af4929a` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_dm_pair_5090_s42_PDA6` | double_centered | 42 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f9acead20d602fcab0aec5bd643d6cffec13654f172079be2dc958b7d35eccf6` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_dm_pd_lane1_s46_PDA6` | double_centered | 46 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `8a61d3374d018a5400e7c9db8d4eab6022d95213e8c272b59ef3e0c0c356f646` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fact_r0_a3_lane1_s46_R0A3` | standard | 46 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `43619b9cc86ff40267a4c4e93900c39e77bfd8344870a2bbb102cfb4609be54a` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fact_r0_a6_ws2_s46_R0A6` | double_centered | 46 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `4eb181a64b30be1f476fd5998898535e614da51f6d56500e4637ef16d4239c47` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fact_r0_pair_5090_s42_R0A3` | standard | 42 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `acf99dca4e9074de27ff3fe6edddeb5f3654d61d25c2d08a038d3bf7c6c33e9b` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fact_r0_pair_5090_s42_R0A6` | double_centered | 42 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `dc6b85778979ae2e78e86a9830b73999befeff221f9d06024c21862d99d5c9a0` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_a1_lr3e4_2560_s42` | ddpo | 42 | 640 | 0.0003 | r8/α8/dropout 0/q+k+v+o | `d05d4a2926e929786a817fd36dc763c445480ae7cd0fdc0452ab14197b64e884` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_fair_ddpo_lr1e4_1280_s42` | ddpo | 42 | 320 | 0.0001 | r8/α8/dropout 0/q+k+v+o | `d47016a1d2c3241b77c6672b76cd1520c5dee7a53c944b4c88cd9591c9614ce6` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_fair_ddpo_lr6e4_1280_s42` | ddpo | 42 | 320 | 0.0006 | r8/α8/dropout 0/q+k+v+o | `4e671a5f3e4791b4ed43a9a9b55a8d73b9d4a35075dc2a2ffc2a3cf8bf6418bd` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_fair_ddpo_s46_lane1_A1` | ddpo | 46 | 640 | 0.0003 | r8/α8/dropout 0/q+k+v+o | `a30ba0226b677aa442816c1d1d4733f39692ec5b469e5e1dd5abf75e6036c447` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_long_pair_5090_s43_A3` | standard | 43 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `baba75aa4c61501075f9cd79a246efe2c8be6b080018ab504a7cbee3d04938d0` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_long_pair_5090_s43_A6` | double_centered | 43 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `2b015431937113375ea91b7da45212b1a801ed9fa492b6a73e569395d85bfda1` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_long_pair_5090_s44_A3` | standard | 44 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9b53a9d774491fa2aec7b1842222a29726da1689b74630f60e7c8061385c03bc` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_long_pair_5090_s44_A6` | double_centered | 44 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c71ca7f0713ee7ac3add89b2344e471ae3818334908706f9cb7bde7a70f6af70` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_lr_nft_high_s42_retry1_A3` | standard | 42 | 160 | 4e-05 | r8/α8/dropout 0/q+k+v+o | `a50ad1513c45ae187baf61f544dc7cdfd7f112a155edc7c312ef809992de1671` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_lr_nft_high_s42_retry1_A6` | double_centered | 42 | 160 | 4e-05 | r8/α8/dropout 0/q+k+v+o | `0db2cf61ad82856b180da511566165554e25b9ea58c1f5a77070171206716fe6` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_lr_nft_low_s42_A3` | standard | 42 | 160 | 2.5e-06 | r8/α8/dropout 0/q+k+v+o | `75c43591fff93bc1a3ecb0ce023dd3f54fba6ae5ba26d220b929fbea5d183d1a` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_fair_lr_nft_low_s42_A6` | double_centered | 42 | 160 | 2.5e-06 | r8/α8/dropout 0/q+k+v+o | `ca8ac5b8995a5e56d3d8733b76bbe6b098bb95141f58747bd8766a5410957d81` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_formal_A1_s42_lane0` | ddpo | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9a5bfeebf465b002dbc6ad8094ccf324c168368d84e7f1b033bc39b91a5368ee` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A1_s43_lane1` | ddpo | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `5184e366ea622965e3f3b7d164bdadb0c09bb4b4313315d3fa22de32b2b028e0` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A1_s44_lane2` | ddpo | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `b3ae44c8cd5e37eeddc8aa603487608170c1120074d52fe073b160c4208d383b` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A2_s42_lane0` | local_ddpo | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c50440bb1d8a1ae863aa913d3665d532258a15bc5b6c6f0989faf57e1921a732` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A2_s43_lane1` | local_ddpo | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `7a1211405d6a1d853793a010ffe4c85e55dab5bb59a3d2fb612c7f4091d73c62` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A2_s44_lane2` | local_ddpo | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f9552a7c1aa192b95a572338b5d44e13cab2a3ad86af2579445edac2a0b8b6f3` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A3_s42_lane0` | standard | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f9aaf91c162c76ea9c90716ca9f82ae0afa6861f8dbba1e8e09724ae4946931d` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A3_s43_lane1` | standard | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `40826904cc0ee89e0a1a8c456e24231a45d3091bed4f22caf8dc449474fbc7ae` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A3_s44_lane2` | standard | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `38f3fed65b8729e588b37ddd09a67e66da22c822781162e802d8faefa698bfc0` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A4_s42_lane0` | direct_additive | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `3f7681f0ad8428e0a544660abda20f77ffb1bce7b3b7c3af93b2e3d022050592` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A4_s43_lane1` | direct_additive | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `202db6d49112ba66faa448d50a31f352e8f1ba1a3b4fd6f37fd2bd259b024f91` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A4_s44_lane2` | direct_additive | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `8f9e5c0701ef41827aa714b10e34731b0b55d8801926972c38e93432d1d484e8` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A5_s42_lane0` | clip_centered | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `5287873c2c2caa5d45597d047b6c3b503d6a427f113fb3f2e8486007c39f7e52` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A5_s43_lane1` | clip_centered | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `57eef0a1f282067eaddbcc664908ae77ae5d63ec04b4ea1271511ae143a7b665` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A5_s44_lane2` | clip_centered | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `b83f89cf7ec1b54dfc7e9a524b3a6e14d3d6653f803b3d4333dad6a73bd0bcab` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A6_s42_lane0` | double_centered | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `ee1e062ce04b5f1ff53c3388e0eb25b21577200093d4a521d97c845b3c2d8b6d` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A6_s43_lane1` | double_centered | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `442da76b77e08db2070baf122c509027a81f8e1b2cde900b2c4f86c07e54f4b7` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A6_s44_lane2` | double_centered | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `631019763c5adef695f69793c6dcc90ae2d0167707ebfe4434c90016aacd272b` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A7_s42_lane0` | global_preserving | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `dc850a990fb88b8bbd314278c66ffcc075fa685c36da7fa424c6d77250c33c79` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A7_s43_lane1` | global_preserving | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `d544f163ed8a9b57675531dacf5f2617aeaee522ad464e7937b6e4fea2765547` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_A7_s44_lane2` | global_preserving | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `51d5369b909f73e43bafb7e5d12d4c6e5edf2cc879ce6a0e27d51c29e2b685c9` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_B1_s42_lane0` | global_preserving/temporal_permutation | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `ebd418bdf1f1cc0b9e062392d6daede7899586621ce77ddb41917b6b35071c24` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_B1_s43_lane1` | global_preserving/temporal_permutation | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `b3e59f1eddf9e2c8a4f6e8bb5b80ce2d8c9abc18cb70783df7d4900ea3760551` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_formal_B1_s44_lane2` | global_preserving/temporal_permutation | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `bd9d6e2015b4d961aa7ed20f4ae9969d0c42e4539bfd62939f5458ccc5e45ec2` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_a8pilot_640_A8_s42_lane0` | double_centered | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9a14fde4b3e63cda75fa49ed3adb0db927814e4884fe83e4dd67c64bb6ae7f6d` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s45_lane0` | standard | 45 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c2fadc7484408f507056ae59dd3259883d304dc848b4e212fea9718436d1d960` | 21.1 MiB | 無 | 有延伸評估(40 個 dev prompt) |
| `T30_monday_budget2560_A3_s46_lane1` | standard | 46 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `288a2bdd00827a5bd45ab08c05bf824b679fc90aad2c0718b39d93300f0763d5` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s47_lane0` | standard | 47 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `32a60c646327ac6cfd127eb13df1db4cba0fdabb7ce59f362af350edde12207b` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s48_lane1` | standard | 48 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `6e21b85cfc2ae9fc640855e65247c68a0561b6197c57894d52a092e6cef6790d` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s49_lane2` | standard | 49 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9babedf25b9e273f410e426bff7914d8cdd4a8a2b74383524271400e8f334c1f` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s50_lane0` | standard | 50 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `1e26fbb5109aac71edee4e5b52a1cdf344311cf61ab39e4b5f7b6f2a581c2638` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s51_lane1` | standard | 51 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `2d7e60802b6669cefe17ca6f8c76dfa7adf2a306505287d654ff677a5e42a504` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s52_lane2` | standard | 52 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c0824d4075c60ee9344a99c39c960655f469e1177fc8b71a962a94495ebce78e` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s53_lane0` | standard | 53 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `1ea380ccd06f9d5cb38c3557a1e263c5d128202d83d6844e3ae3f552f5b9b148` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s54_lane1` | standard | 54 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `bce310f39e0d1a6eed77a19af7d6fddb2be6f8d178b7a391989a10acbe625ad9` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s55_lane2` | standard | 55 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `02740ac29a271243b13841c770e67469d3ad0660d0c52296c990ec314c367e1b` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s56_lane0` | standard | 56 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `89a066e8fa776899daf0ca685f345f3663a8c72fef2da12be4d438713143a814` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s57_lane1` | standard | 57 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f79be420cc2105267fb70cc569bbd3bdadad95b4dab868837ea7378029590b2a` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s58_lane2` | standard | 58 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `b79d50bd032bdf829e2525cb81834ae63db8b96118ef1c851a4d03b23f88bca5` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s59_lane0` | standard | 59 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `af91f32b234e448a0baab6db3e020bd5568f5930f4f99aa84408da1d423e15c3` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s61_lane2` | standard | 61 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `ec444da07ef661ec8f31834a093a451a92473e9c50cade5d4d1726fd7e9a79fa` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A3_s62_lane0` | standard | 62 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `76fd94a4b5a44001daa191bfa34155a202833b9b1591a53697e697cab5b69401` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A5_s42_lane0` | clip_centered | 42 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `a190d21d04379d3d74c526567b75807cb521c3c20487c607a5754aa30af5f147` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s45_lane0` | double_centered/temporal_permutation | 45 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `8191b848ae7f6577b0f211c3234349fb96bcc0f63187e511896ff0c38a35b881` | 21.1 MiB | 無 | 有延伸評估(40 個 dev prompt) |
| `T30_monday_budget2560_A6_perm_s46_lane1` | double_centered/temporal_permutation | 46 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `a2c164e63692914ab1ca4d190d351c0840c90789fe3f69702a70582b7192baf3` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s47_lane0` | double_centered/temporal_permutation | 47 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `326cd30bb8de82886bfe814976be46ee0fa2be1089b894c5f76095e7594eec84` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s48_lane1` | double_centered/temporal_permutation | 48 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f77db7a00784cc4712915959a5560dc9eaa68548cf534fd9ed7b9039385fc6d3` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s49_lane2` | double_centered/temporal_permutation | 49 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `b773143817f1ecca771e424ac66829d14e1291ff5b1c616cc63f056244a94ceb` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s50_lane0` | double_centered/temporal_permutation | 50 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c563942b2fff9670cd9ed95d4dca78ed992d227c44e8ea833d8fbce03fb25a3f` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s51_lane1` | double_centered/temporal_permutation | 51 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `b04af18af0507e99621fd00ee55541fd86b6e87178ae745bdfcf7f7963abfdac` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s52_lane2` | double_centered/temporal_permutation | 52 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `3027b64b319972b8c3065ffea6aa45cd9212de236a8f6881304b29d1d50d1f56` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s53_lane0` | double_centered/temporal_permutation | 53 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `2c17d91b2db706faba40dac0648253733bf8a38172a1fdcca17e429d7f8abe85` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s54_lane1` | double_centered/temporal_permutation | 54 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `7744625da8a49a7e50d1b882edeeb46ca64af4cf5308baf2a583478ac84c6c4c` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s55_lane2` | double_centered/temporal_permutation | 55 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `0bfced0812e4d188648a187bb87e012b7157e763d0f0d8e5b5bbf5a7d1054fd6` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s56_lane0` | double_centered/temporal_permutation | 56 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f94db5baa26ccc98b2f8c330b4c9a8cf7ca300c59c3b4df9b20682f205a26d00` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s57_lane1` | double_centered/temporal_permutation | 57 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `21207643e5198b8ebcc6ddfe81c05e9029fcef4e60bd6d5a04aa31e15597f1f4` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s58_lane2` | double_centered/temporal_permutation | 58 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `63ade1ab4206559cfb61740f34dba10ff1bce52125b211cf3d40d09e0719999b` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s59_lane0` | double_centered/temporal_permutation | 59 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `49c51f842f4d1bf0f3f779f50fa9bb46412d5ef9f3a3b3d05a3b3194fe8d6e09` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s61_lane2` | double_centered/temporal_permutation | 61 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `88dfd7d6944b35db21d7fc42dfdabac1d630a0d8ac57966885ddb3f6e5f89d25` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_perm_s62_lane0` | double_centered/temporal_permutation | 62 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `8b37a9fbf869b10ca7b04da1602c32b238c834e14970d9977850af0d074a4f87` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s42_lane0` | double_centered | 42 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `65e078e28eda76ea20a923cd4359ef4d83d1292ebf9084bd252a5cc1147406e2` | 21.1 MiB | 有(84.6 MiB) | 有延伸評估(40 個 dev prompt) |
| `T30_monday_budget2560_A6_s43_lane1` | double_centered | 43 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `cbaf0452babc99cd0313022c8a8ca2cdd101f506cbb3873600a519011ed28576` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s44_lane2` | double_centered | 44 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f6eb2ceaf0c256c9c469e537f9a95dea869ec6c814bb0f79edea7457188a8a52` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s45_lane0` | double_centered | 45 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `0696caf358eab3d6cbfb727d71bf53e1d950ec14719f7c496b322029b24976b1` | 21.1 MiB | 無 | 有延伸評估(40 個 dev prompt) |
| `T30_monday_budget2560_A6_s46_lane1` | double_centered | 46 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `fcb6f6aa7f53b56f10804d998602aacbcbaaf9240fc042aef155b9ee706a4dbe` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s47_lane0` | double_centered | 47 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `1d8ba132b1f4bf35119a213498e0fc5a2bdadcefa8c0727747213fa0ea5888d8` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s48_lane1` | double_centered | 48 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `173f32270ce9ecdb5172cb892ec67f0f74dd04d5a14392f6ccba37a934989997` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s49_lane2` | double_centered | 49 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `47a900482748b910effd5596af4854277706c455d83c196b97c696d6fabd9080` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s50_lane0` | double_centered | 50 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `694d5b6f8ee213e22c6219de0774651ab05a526aef57b5451998166e46fdd7e8` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s51_lane1` | double_centered | 51 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `fadd619528960c93daa8ceb14fa37cedf7f1351c9ea5eab76f3fcb74b1423324` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s52_lane2` | double_centered | 52 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `e38ec6d8df6711ed35c2b87ddc988fa18346300d5bb19cbca6cc9608ce600b87` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s53_lane0` | double_centered | 53 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `512303e54b9bcb764eaa7807f627cb9e80d46362f29486ce7239e8b748fe2e34` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s54_lane1` | double_centered | 54 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `2f0840befb75227b668d0f01bd8209e32aeff7f36bfe6bdc302ef96ca6ff2e11` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s55_lane2` | double_centered | 55 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `45edad4dbd68365140b03d5e2e06f0e9bca9b6ce60cbf398efc7b712a81f415a` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s56_lane0` | double_centered | 56 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c8dc79757a89c0604adb58a0603035f15a2cbc668199c37ea2f89d3abe15b0c1` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s57_lane1` | double_centered | 57 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `998c3f037ad5dc0f9857aa2fe3dec2108fbaada9b8c5502b84e0a69d812c95d9` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s58_lane2` | double_centered | 58 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `3919ed2feb6dea6d6c314e8eda6e329a1d0dcf1ab6f794123e47746a52ef73fa` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s59_lane0` | double_centered | 59 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `310781a90adba9fb1b4b891b3c3ea2ebdc4f41d4dcba167619b1d91dee342ba6` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s61_lane2` | double_centered | 61 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `7040723d2a76cdae55e6a3caca5a944f029e738c065cf86d5a7ceae8c0476cbc` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_budget2560_A6_s62_lane0` | double_centered | 62 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `789278b985b6dc21b5fd5e68e685279562b98528b40851fb294b55b2fd7f7295` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s45_lane0` | double_centered/temporal_permutation | 45 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `dc83ca79ef363d270bee8a504bc3df6ee33b46f49175bd7572623dd6a9f48aa9` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s46_lane1` | double_centered/temporal_permutation | 46 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c18c852f26c87bf441ac2f148783cb5faf8bb1e6f2a3fdc6345283f67145b8fc` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s47_lane0` | double_centered/temporal_permutation | 47 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `5c430721e20cafde923dbcb0072f8970b69af8f4d00dcba12c035f7778e3910a` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s48_lane1` | double_centered/temporal_permutation | 48 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `ea70bb627476d1ec8aabd49a64aae54433a100d0f95b4eb082795569f2dc1908` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s49_lane2` | double_centered/temporal_permutation | 49 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `51f627ae8a56ad6b8cc355697f1189b85500718f000b3a66b19fbda895e17362` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s50_lane0` | double_centered/temporal_permutation | 50 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `e8d453333f1c2a8cfed4b85af1380834d405a4c469dff8677482ee3f8fc6d47a` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s51_lane1` | double_centered/temporal_permutation | 51 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `3b0373b21f9aaf7cbf78d961f70c6ddc27a3b1a10ced966348119706dbcc2096` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s52_lane2` | double_centered/temporal_permutation | 52 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `95cd876503a58fb34b22cce315451283a9d228cccc36b455831520a200983b71` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s53_lane0` | double_centered/temporal_permutation | 53 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `0bc9d578ffee65348caa6d02c7213c853ab1c2a368fa5d4b6405af51b08e0b65` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s54_lane1` | double_centered/temporal_permutation | 54 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `92b58a7bd3c9d6a7bdcfd594ff0dd1af6549f2883c2b0e7048d6263ed59e6d4b` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s55_lane2` | double_centered/temporal_permutation | 55 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `cd990023074bc5ced7cd38411c6f8390bc5e128e39222e8ede936ee607e16dda` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s56_lane0` | double_centered/temporal_permutation | 56 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `06ea81e602fb203c81dfdf95700b9968854365c577761990f24fcd5b39767f75` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s57_lane1` | double_centered/temporal_permutation | 57 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `d95e4a19b26b54b829de95462766deb53b2cb7bf7a4f83f27f83925a7b67776d` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s58_lane2` | double_centered/temporal_permutation | 58 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `05fda6b6895c4e5aadba3c707739e283789f75a0f75812fe40ad6c6d438a2308` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s59_lane0` | double_centered/temporal_permutation | 59 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `4272235a46b2d9843ac819c6fa672648b63e120131d43730fc0391223ddf6c71` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s61_lane2` | double_centered/temporal_permutation | 61 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `94d4f3747e4e5186d79fa1754963453df7b36dd58eac07a29c1503f51cdabab7` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_perm_s62_lane0` | double_centered/temporal_permutation | 62 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `be9eef5c85d0fbca62fb0e7f44e5f83fe2fc5cc79fe5f1200ffbf3bfb3043d18` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s45_lane0` | double_centered | 45 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `20b5578bf467636c6225a5c9ed91e3f587630e6feef168b3ff45b88245f666e5` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s46_lane1` | double_centered | 46 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c8921be4cb2ad4f2ea59dfb1ab344cbd981fbc8bdda5c1c0818290a86d4cbef1` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s47_lane0` | double_centered | 47 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9b7f5175057713d7cca9b80d7a147e40433f845316aa103ecaaa6b35868c71df` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s48_lane1` | double_centered | 48 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `ae4f0b395d5543f74286144c50131650ba0507dc66ec310cc0f5f7b6dd57d613` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s49_lane2` | double_centered | 49 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `ed2e337f9e42bfd698c479ed82257fd541cc3d779f73633101d2307b56e9d00a` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s50_lane0` | double_centered | 50 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `448b89ba0232577df25e3b3edc12f1690e336033c4680db50be09fc2178ae03c` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s51_lane1` | double_centered | 51 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `a7d0c4fcb3402c466d1a4f93b3f39ada37ef52da8cfa295ee6f144a4ac027b05` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s52_lane2` | double_centered | 52 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `36ac0ec4f5dc68a4f54db9e774ebb12e6351639cdf5fcf03d2ff400f704f9fa0` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s53_lane0` | double_centered | 53 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9688a6ab665e1421e98f015add849ce12ebf21512edf7eaf8558f6c4cbfc8278` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s54_lane1` | double_centered | 54 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `0ebde1bce6b9bc27f62312368ef0ef452ec646b65d3eae2c4a8c09a1bd3f2e6f` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s55_lane2` | double_centered | 55 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f56d2b6c9d6bdf08d1491083a4dfbd076e562753aa2bb74eb632f46857172ec9` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s56_lane0` | double_centered | 56 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `25f92e6524fa8710d5f209f4ff5fed2851e26729bdea0bdee2ddd08860d6931f` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s57_lane1` | double_centered | 57 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `5b5389e5580849a54f47695d0cf3711c411407fe5b6e9e352610f3b0b3dbaee2` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s58_lane2` | double_centered | 58 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `cd16eb7ff44f897071f6a2036cbf2acba9e3bc0b1ef0b5b24912325d651eb1be` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s59_lane0` | double_centered | 59 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `249df89a89359d39b3b8e2fbb77e3b0e8893f2b25b251ce9983c7c72d648e8f4` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s61_lane2` | double_centered | 61 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `283073a9558d51c32198226af6b7a86f8a505f276bfe416d7d2d56f2d26c79df` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_confirm640_A6_s62_lane0` | double_centered | 62 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `8d9395b5415684ebb9be6823ab0ca93de9a0d3606ae052f2d97437d86cc66ff8` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_ddpo_lr1e-4_A1_s42_lane0` | ddpo | 42 | 160 | 0.0001 | r8/α8/dropout 0/q+k+v+o | `53055ce9e0d786468260acd406ccd494d70e0d88b74772c19f90c871bbb765f2` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_ddpo_lr3e-4_A1_s42_lane0` | ddpo | 42 | 160 | 0.0003 | r8/α8/dropout 0/q+k+v+o | `e9d903936edc44f414df75f940ff1aedc6f1e02d4f704bef5aab438828e72d5f` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_decay2_640_A3_s43_lane1` | standard | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `52e919d5a7142bd2586447efe09df2cc715676b39934e613f299604266c36bbb` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_decay2_640_A3_s44_lane2` | standard | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f235712339ca9cb4b190d3d79898470d8a667a0804031a6847085a3faa67bc8d` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_decay2_640_A6_s43_lane1` | double_centered | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `3329a28357d6913d46bee3f8805cac6254d4bb6248dbe1ef9b149e37dcdbad23` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_monday_decay2_640_A6_s44_lane2` | double_centered | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c47dc35535c64be8e6d0f4b239b087e7467fb25896b7597e42e5d22be1b105c1` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_ttr3_m2_lane1_s46_M23A6` | double_centered | 46 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `36f4ccf9200cf6d8556e975f9aa46314ed7e1ca8fba778a6d498acb038b7f752` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_ttr3_pd_lane2_s46_PD3A6` | double_centered | 46 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f76c9039043398a14cad6021c54ba8d6e2d1b16d269e5802aae5d3a24f046d68` | 21.1 MiB | 有(84.6 MiB) | 有 dev-24 評估音訊 |
| `T30_weekend_budget2560_A3_s42_lane0` | standard | 42 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `1b18951eb530dca0a027b695befc1b9a81c5afe86bae5c523b0c584872c98214` | 21.1 MiB | 有(84.6 MiB) | 有延伸評估(40 個 dev prompt) |
| `T30_weekend_budget2560_A3_s43_lane1` | standard | 43 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `7c91b9f8a9ea86f6f5a9c1f6ca9fa65b3e68a8870c872ab4674616c38a8aff6d` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_budget2560_A3_s44_lane2` | standard | 44 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `dbfcd7925638da3aa4798e6f297d28f1ec713c5f67c8a85725b599fa7ab16850` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_budget2560_A7_s42_lane0` | global_preserving | 42 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `6965295dc214c7454f91a81d965f5a1d26150670078b9ad0d82eba81ecc545d5` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_budget2560_A7_s43_lane1` | global_preserving | 43 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c2d5fb549a9ba838b594626630c5ce1740a0fa84558b6356fa217ce5e3576c8f` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_budget2560_A7_s44_lane2` | global_preserving | 44 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `44b741c2d64db7d5e3518a16e2f872615c37e079277558e6e2486e34140e7986` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_budget2560_B1_s42_lane0` | global_preserving/temporal_permutation | 42 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `dbccc1d156944954ea1d3731cc0125d194093396e95b028adfb71f4d9f4df20c` | 21.1 MiB | 有(84.6 MiB) | 有延伸評估(40 個 dev prompt) |
| `T30_weekend_budget2560_B1_s43_lane1` | global_preserving/temporal_permutation | 43 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f634a6894bd910f1c7ff71987327774ad59568580c0110d43c749c2975415e9b` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_budget2560_B1_s44_lane2` | global_preserving/temporal_permutation | 44 | 640 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `02cd80168b57b2d2fd7ea0d047e833aa5a351aebedb8d7f0a1f641d78312e0e7` | 21.1 MiB | 有(84.6 MiB) | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_coarse_multiscale_A7_s43_lane1` | global_preserving | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `03766f45afdac2ab8aa601a898a3aa2d55cd552fa348501c65a3fa5124e62f33` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s45_lane0` | standard | 45 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `591a1dcacddc1765c5eb1736e75ed824772805144a4c023f71cbb369f679bd69` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s46_lane1` | standard | 46 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c719fcbd669b148461ba12bbe0d05182f7a7308a438d0484482a3533ec1c4534` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s47_lane0` | standard | 47 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `498f0611fbff5a663ab71140c322384a5a282a39a3844afabb55fd0f282bc0f1` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s48_lane1` | standard | 48 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `44f420061cf0b0b3f0a202a302a7ec6de36960f1bd42bee72d3f6a1af79566bf` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s49_lane2` | standard | 49 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `0deb3ccdb3684b437bf59d232e7eec705379d41693507ff60a462b1e1ff71dd5` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s50_lane0` | standard | 50 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `61f95a07744afa7e6a1c2190510834b5282b93f4e018d87de8275253fc8b616b` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s51_lane1` | standard | 51 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `2173ac4d9878c43251601c7c397449a6242a8eba8cfeb5c1da15e8b0dc3bdd53` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s52_lane2` | standard | 52 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `629787dea67a1a7da2c31c1258cbc6ce88069c8e24ffe153df18f06f64133d15` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s53_lane0` | standard | 53 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `49ce39bbd74e262e4df652888f615162f3ca9663e30b5f3b10d984426b65b464` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s54_lane1` | standard | 54 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `552723e5d4120a294b3af0b92539c5a5eaef6415d5a6cd40b4e1f6cf5ec47833` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s55_lane2` | standard | 55 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `62838677c56247c46e12c19797ae7a328bdfb154200d10684fc2667ddb26f75c` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s56_lane0` | standard | 56 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `69d29d22b6fb70dfc4ddca3124bc8d218ee5ddc646b036e87033e98bf5b91735` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s57_lane1` | standard | 57 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `84c76a810fbdc944b03f104d3bddee8b3eb8cdebb95316dc53da327beda3a96e` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s58_lane2` | standard | 58 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `709f519d338eb2e0e3a3fd12a63c0f7e59bbf85993a404135324944405285f36` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s59_lane0` | standard | 59 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `e0549469bcf28ab73ac2f467d2633a01bf4edbcf2acbaf4b08b922a4b639f9b2` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s61_lane2` | standard | 61 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `13e147cfea2ec7ab7cebe79b51ff242358564301257b1236a6b1ab47d0ee3054` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s62_lane0` | standard | 62 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `698634452af4e03124b2e5c83651a88a7250ee3cb9f728cc379465ed372218e3` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s65_lane0` | standard | 65 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `ea11f0db8075747d508783c4990c3756c376bc4d7523331f0abf2d84704e3a94` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s68_lane0` | standard | 68 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `a0e0e8a33549cf6889182dc52b082ba9ad1af5568add93f593f8f74b78f13db2` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A3_s71_lane0` | standard | 71 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `2c0517d2de184acda0e558b5fac5716c86946be0c2cfb83d8a4fb3ce1982a4aa` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s45_lane0` | global_preserving | 45 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `a8a2f37daa3bf3db9da47fa0c6b413d85e79d7f017ad70380332e63575241a97` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s46_lane1` | global_preserving | 46 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9abc9710b2effa64d4c69066f61ffb5a433de75dc2158e4db6b93a657a42dcfa` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s47_lane0` | global_preserving | 47 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `7714a97192424b0a16ff2d15d3a798a78dfccee20b376f2e7b2be4ae196b5f41` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s48_lane1` | global_preserving | 48 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `cc42fdcd4688586bbe6b8b13c37ba44b3016848150aee9391d55a2b10b5fdbb6` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s49_lane2` | global_preserving | 49 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `7583af7cc4c3633352089e33cae89a13b86a44e9bb5db4753e4a55b56807582c` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s50_lane0` | global_preserving | 50 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `4b7eeea8e4f046022489bbb5716c8c375e22cd543b96717dc87f25bfba0ffbf8` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s51_lane1` | global_preserving | 51 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `1d1fe37fcf3480395145c47cdf638c9fc6e5f183fa78e288544b8ffe1dfd4c8a` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s52_lane2` | global_preserving | 52 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `11c4ef6389d5e9f1d0f092e73dcb9507bd3bf6996c0f8157315aa7f67e9b71e5` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s53_lane0` | global_preserving | 53 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `67513b6900d78df2d4845f086fc7e7edca0bd4736d026b48d2831b2a7801a3c5` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s54_lane1` | global_preserving | 54 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `aefff463b25ea6b4449de1875479b3646abab0a0c767f18810d4a79805a1b277` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s55_lane2` | global_preserving | 55 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `22a1b540ca09cc10bf839d8ae22c2ac443b1a13612a7a59f9b26fc71329c21f4` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s56_lane0` | global_preserving | 56 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `08262e36d68c5063fdc132cf16bd739f42eebad5115f62a096090f847537c1d2` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s57_lane1` | global_preserving | 57 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `b7e2596d1a71085fd614463816276307e6696855c997a05af4db193d519e8c62` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s58_lane2` | global_preserving | 58 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f7bfdcf5e95ca90a53e631dbffd312676033a708697f421f1e7ca58b0a2f1097` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s59_lane0` | global_preserving | 59 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `81daa022c728877093b74b948db62c190cb353feccca8edcf989e59cbfa4dc80` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s61_lane2` | global_preserving | 61 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `1f09adb6f9737c54fbb44e0e3695c3e0627cf329dd8292c48ef1dcf97cfe25aa` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s62_lane0` | global_preserving | 62 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `16e82e9e4e7e69824461c6cf827a07922df4d646a7e98f88ee5ca5ea8da74691` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s65_lane0` | global_preserving | 65 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `4ecba7c4ce50b4bc9c14a5c0b43cf9cc102256dd96228350850b18aee63f4040` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s68_lane0` | global_preserving | 68 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `dc55fb743d47d76b51aa7aa06969e5135d6539a77eebfabf3bffbbe31dc09673` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_A7_s71_lane0` | global_preserving | 71 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9ba31f3fa2697306e13aafabb222d93359349a041cde04aa8b3725acb86f4896` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s45_lane0` | global_preserving/temporal_permutation | 45 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `1c4283a855037b9dd963c0bd16cb3d8ab55df8914361a51da6582fd3de432527` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s46_lane1` | global_preserving/temporal_permutation | 46 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `d7dc616cb90f6cf66bd436eb1f3d41830855f42537c133ad0680f12f1c7bf0c5` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s47_lane0` | global_preserving/temporal_permutation | 47 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `500bb0c416cd1fc42f984075e32e6a07425420045dbea7974b719052a653d532` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s48_lane1` | global_preserving/temporal_permutation | 48 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `17e4f7287f1b3f5c2316be067922ec32f8914f7fcdc9048660170e5b799a3cee` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s49_lane2` | global_preserving/temporal_permutation | 49 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `23f71af102be6fb889ed2bd9e2039275e54cac47f9ffafb902cb1eadef630d57` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s50_lane0` | global_preserving/temporal_permutation | 50 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `d4cd7d96634b50bb9388eebea4094dcad66e043f526fbd13eacc30a06d25448c` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s51_lane1` | global_preserving/temporal_permutation | 51 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `6cb9357bf909fdf21341f299a0477428a158cd237373943dcd1fe6d8ecdeb08d` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s52_lane2` | global_preserving/temporal_permutation | 52 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `07a106256f520aeee634e0be4e980c13553670832b879e1967c4d4ba3536603c` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s53_lane0` | global_preserving/temporal_permutation | 53 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `9633b99df9ae9d2fd14f50dd4bcbdaa94702f32f5e816f6845035503ba459d89` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s54_lane1` | global_preserving/temporal_permutation | 54 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `38ecf968b57798f76c8664488f05fc41067d0e0cf9c5b1afff6c3a999e7347ad` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s55_lane2` | global_preserving/temporal_permutation | 55 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `5c3df28fb0d77716021731f827b3e08f0af08ef118025681cec3e29763a24025` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s56_lane0` | global_preserving/temporal_permutation | 56 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c17eecb1810f3aa1514891d99e2411f2c1ea63289ca1d5e31c3ee1e145847481` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s57_lane1` | global_preserving/temporal_permutation | 57 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c351198ba2ed3ee10e8f04efa58986d0910c1b805d2c9efc8454e197d833eac7` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s58_lane2` | global_preserving/temporal_permutation | 58 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `c01687f27557e30b09d263e023189877f2890862bef53ade9d7c84757521ca33` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s59_lane0` | global_preserving/temporal_permutation | 59 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `5f1b44c83074162258689dc57b57890ae2489f15de7161c82b9c8aa26c1c0711` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s62_lane0` | global_preserving/temporal_permutation | 62 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `e7773584fdda55680e00113f385ab1fee13098c45b0b23378cf829da9306134f` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s65_lane0` | global_preserving/temporal_permutation | 65 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `86f864cba4e88492e87f1b6a6c0c9f2b60e5c39521a43754056b7185e666d1c7` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s68_lane0` | global_preserving/temporal_permutation | 68 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f5931f7d16d3bdf7a35c580f6c90c4354d29727778f8a3bed1e6faad726e482b` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_confirm640_B1_s71_lane0` | global_preserving/temporal_permutation | 71 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `60b498ed78724cd1713a676596171afc1d93e9266ca1d14a412dc09a47ecfa59` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_noise_half_sd_A5_s43_lane1` | clip_centered | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `f9a1a9309ec05af999aa22008a07e574e3734887bce850edd1dd59842395b61f` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_noise_half_sd_A7_s43_lane1` | global_preserving | 43 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `1f9fe918ec96fad595f7ffabbae52839bbb8023660790d3d42d4126425f9912e` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_t16_A3_s42_lane0` | standard | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `27da20594ce482aeb68a5a9dee6e87f1ef2bb0b5ccf76518afa3b4d85876d0ae` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_t16_A3_s44_lane2` | standard | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `4a767f8def9bd99d9203b77b5fec7d2f384c9890ee7905e4813a8dbd285cdc62` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_t16_A7_s42_lane0` | global_preserving | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `da53523a354b8e319d1c1a2302872ac56b157ca5718ce84a92b82948b02e6b33` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_t16_A7_s44_lane2` | global_preserving | 44 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `95941503519745194628eb7e65f40ff86313fabffab8d9966dd433e3b5172e64` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_t8_A3_s42_lane0` | standard | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `adaa8b7a3d8687a4d99fbd6f64504e6df523bfbd3d90c69019dc50a234f566b3` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |
| `T30_weekend_t8_A7_s42_lane0` | global_preserving | 42 | 160 | 1e-05 | r8/α8/dropout 0/q+k+v+o | `3aeb60c091febaf950535024e6ea53f4ef206231fb0e93bdfdbcbc9b2df5d30c` | 21.1 MiB | 無 | 無獨立評估音訊(僅訓練期驗證與報告層級評估) |

## 交接包內的補充項目

- 10 秒 A1 u640 的面板音訊、評估報告與 Best-of-N 候選池(審查過的重試版)已收進交接包;`refresh_package.sh` 可再補後續完成的項目。
- 第一次啟動的 A1 u640 Best-of-N 候選池因啟動太早而失敗,只當證據保留,不當作候選池。

## 刻意不收的項目

- 61 個 run:40 次更新以內的篩選、前導、合成、煙霧測試(瑣碎中間產物)
- 3 個 run:rubric 獎勵的前導 run(不是主獎勵,報告未當作模型引用)
- 凍結的 hold-out 從未被開啟或使用;交接包也不含它的任何東西。
