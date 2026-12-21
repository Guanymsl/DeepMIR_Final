| (早期)DDPO 不加 KL 也能穩定提升 reward | **否證** | P1:4/4 個不加 KL 的 run 在 test553 變差(run A Δrm_ab −0.1071;N2 −0.5036 崩潰) |
| (早期)時間信用分配 A6 優於均勻分配 A3 | **不支持** | 2560 樣本、7 seeds:A6 − A3 +0.0363 [−0.0073, +0.0798],Holm p .156。A6 的優勢集中在尾段(+0.845),來自取消淡出的 reward hacking |
| (早期)LC 的第二次置中是必要的 | **不支持** | LC − CC +0.011,p .43 |
| (早期)DDPO 在 Temporal NFT 框架下幾乎不動 | **撤回** | 原因是 lr 被寫死為 1e-5(官方值的 1/30,bug B5);修正後 lr 3e-4 的 PQ +0.18 [+0.04, +0.32] |
| M3 會依文字描述給分 | **不支持**(差值 CI 含 0;配合 M3 gate NOT_ACCEPTED) | 自己 prompt − 打亂 prompt +0.009 [−0.146, 0.171](M3 gate NOT_ACCEPTED) |
| larger_clap_music 可當 RM 特徵 | **撤回** | 權重壞掉，改用 larger_clap_general |