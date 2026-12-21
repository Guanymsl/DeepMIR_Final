import sys
def rep(path, pairs):
    s=open(path,encoding='utf8').read()
    for a,b in pairs:
        n=s.count(a)
        if n!=1: sys.exit(f'{path}: count={n} for: {a[:80]}')
        s=s.replace(a,b)
    open(path,'w',encoding='utf8').write(s); print('ok',path,len(pairs))

# ---------- summary_head ----------
rep('summary_head.md',[
("""3. **目前最有希望的是 Phase 3 延長(P3E)的 raw 權重 u100。** 條件:4 prompts × 4 rollouts、LR 4e-5、c_ref 1、EMA .99。
   - 在 VAL20(s42,5070 Ti)上：R0 ΔM3 +0.121 [+0.050, +0.203];R1(M3 + Audiobox 平均)ΔM3 +0.098、ΔCLAP +0.008、ΔPQ +0.087。
   - FAD 與 KL 都沒有變差。
   - 但只有單一 seed、只有驗證集；s43/s44 與 test100 還在跑，點估計 12/23 02:02(台灣)全部出來。""",
"""3. **目前最有希望的是 Phase 3 延長(P3E)的合成 reward(R1 = M3 與 Audiobox 平均、R2 = 取小)。** 條件:4 prompts × 4 rollouts、LR 4e-5、c_ref 1、EMA .99。
   - 在 VAL20(s42,5070 Ti)上,raw 權重 u100 開始移動:R1 ΔM3 +0.098 [+0.041, +0.166]、ΔPQ +0.087、ΔCLAP +0.008;R2 ΔM3 +0.086、ΔCLAP +0.010。對照組 R0(只用 M3)ΔM3 +0.121,低通也最多。EMA u100 仍近 Base。
   - **點估計上 CLAP / KL / FAD 都沒有變差，但依 GQ 規則還不能證明不劣:** ΔKL 的 CI 上界 +0.16 到 +0.29(門檻 +0.05);R0 的 ΔCLAP 下界 −0.0115(門檻 −0.01);VAL20 的 FAD 只有 19 個 prompt、沒有 CI。
   - 只有單一 seed、只有驗證集。test100 依預註冊評估最終 update(u200)的 EMA(主結果)與 raw(次要);raw u100 不上 test。s43/s44 與 test100 的點估計在 12/23 02:02(台灣)全部出來。"""),
("""5. **DDPO 和 Base 聽起來差不多，是因為在 800 個 rollouts 內它移動得少、方向也不一致。** 同單位的漂移約為原版 NFT 的 1/4–1/10;KL 持續往回拉；單一 inner epoch 下 ratio clip 不起作用。""",
"""5. **DDPO 和 Base 聽起來差不多，是因為在 800 個 rollouts 內它移動得少。** ΔM3 點估計多為小正值(+0.02 到 +0.14),只有 s42 的一次重跑(R04)為 −0.177。同單位的漂移約為原版 NFT 的 1/4–1/10;KL 持續往回拉；單一 inner epoch 下 ratio clip 不起作用。「每輪梯度訊號弱」是目前最一致的解釋，但沒有直接量測;KL 強度的貢獻還沒有檢驗(XM 排程中)。"""),
("""| 同一張卡上的單一 seed 差異 | 原版 NFT s42 同設定重跑 3 次,FAD 為 18.0 / 13.6 / 14.6 | 單 seed 差異 < 4.4 FAD 時不當作方法效果 |""",
"""| 同一張卡上的單一 seed 差異 | 弱參考(塌縮區)的原版 NFT s42 同設定重跑 3 次,FAD 為 18.0 / 13.6 / 14.6;強參考區(c ≥ .3)沒有同卡重跑資料，只有跨卡重現(c=1 s42 ΔFAD +0.464 vs +0.448) | 塌縮區內差異 < 4.4 FAD 不當作方法效果；強參考區的單 seed 差異只當描述 |"""),
("""| R0–R2 的 EMA u50 與 raw u50 | 同一次訓練的兩組權重 | 主要結果是 EMA u50(預註冊);raw 是次要 |""",
"""| R0–R2 的 EMA 與 raw | 同一次訓練的兩組權重 | PHASE3 預註冊:EMA 是主結果(primary),raw 是「also reported」;P3E 沿用(test 評估最終 update 的 EMA 與 raw) |"""),
])

# ---------- summary_qa ----------
rep('summary_qa.md',[
("`build/tradeoff.py` 從 `master_vs_base.csv` 計算。只列 ΔM3 > 0 的臂。",
 "`data/scripts/tradeoff.py` 從 `master_vs_base.csv` 計算。列出**所有** ΔM3 點估計 > 0 的臂(52 個),沒有其他篩選。比值只用點估計；ΔM3 接近 0 時比值會爆大，沒有意義。"),
("""- **NFT 系列幾乎落在同一條線上**:ΔFAD ≈ 2.4–2.9 × ΔM3。包括 c_ref .3 / .6 / 1、AR-prop、600 輪 c=1、低 LR。
- 換句話說，只靠調參考強度或 LR,是沿著這條線前後移動，沒有找到「M3 上升、FAD 不變」的點。
- 唯一 NONINF 的 c=3 是因為 ΔM3 只有 +0.05。
- DDPO 臂的 ΔFAD/ΔM3 ≤ 1,有的甚至 < 0,方向比較乾淨(不是低通),但 ΔM3 只有 0.07–0.14,而且隨 seed 翻轉。""",
"""- **seed 42 的 NFT 臂大致落在 ΔFAD ≈ 2.2–2.9 × ΔM3:** dose .3 / .6、c=1(兩張卡)、低 LR 強參考、AR-prop、600 輪 c=1。在 s42 上，調參考強度或 LR 主要是沿這個比例前後移動。
- **這不是所有 seed 都成立的「一條線」。** s43 / s44 的 c=1、低 LR、AR 臂比值多在 −1.6 到 +1.8,其中 c1_90_s44、c1_70_s44、q4_lw_s44、q4_ls_s44 是「M3 上升、FAD 點估計下降」(GQ NONINF)。但這些臂的 FAD CI 都包含 0,而且都是單次 dev 評估。
- NONINF 的臂共 8 個:c=1 s44(兩張卡)、低 LR s44 兩臂、AR-pi s42、AR-dual s42、dose 3、600 輪 c=3(5070 Ti)。**沒有任何 NFT 臂達到 PASS。**
- 塌縮區的臂(原版 s42 重跑、ts_70)ΔM3 接近 0、FAD 大幅上升，比值 28–140,代表它們不是在「換取」M3。
- DDPO 臂的比值 ≤ 1,多數 < 0:FAD 點估計下降，方向不是低通。ΔM3 為 +0.013 到 +0.141。GQ PASS 的 4 臂(β .04 s43 / s44、β .02 s42 / s43)主要靠 KL-PaSST 或 CLAP 改善。"""),
("   - B3 checkpoint 診斷：原版 c_ref 1e-4 的 reference 梯度只有 policy 梯度的約萬分之一。",
 "   - B3 checkpoint 診斷：原版 c_ref 1e-4 的 reference 梯度最多約為 policy 梯度的 .016 %(中位數約 1.55e-4,`b3_ddpo/ddpo_vs_nft_b3_table.csv`)。"),
("3. **獨立指標全面變差(test100,B2 對 B0)。** CLAP 0.135 vs 0.249;FAD 12.23 vs 6.34;KL-PaSST 2.043 vs 1.520;Audiobox PQ 6.70 vs 7.46、CE 5.97 vs 6.15。只有 M3 上升(−0.568 vs −0.880)。這是典型的 reward hacking 型態。",
 "3. **獨立指標顯著變差(test100,B2 對 B0)。** CLAP 0.135 vs 0.249;FAD 12.23 vs 6.34;KL-PaSST 2.043 vs 1.520;Audiobox PQ 6.70 vs 7.46。CE 5.97 vs 6.15 的差不顯著(CI [−0.597, +0.233])。M3 點估計上升(−0.568 vs −0.880),但 CI [−0.004, +0.640] 剛好包含 0。這是典型的 reward hacking 型態。"),
("   對應 ΔM3 −0.55 / +0.53 / +0.31 / +0.20 / +0.05。最弱的一端已經越過塌縮點：連 M3 本身都下降了(過度漂移)。",
 "   對應 ΔM3 −0.55 / +0.53 / +0.31 / +0.20 / +0.05。最弱一端的 M3 方向不穩定：同設定 s42 重跑 3 次為 −0.548 / +0.249 / +0.056,s43 / s44 為 +1.170 / +1.094;FAD 則每次都大幅上升(+6.9 到 +11.3)。c ≥ .3 的四個點都是單 seed。"),
("""**回答:DDPO 的梯度估計訊雜比太低。Adam 讓它每步都在動，但方向彼此抵消，800 個 rollouts 內沒有累積出一致的 reward 方向;KL(β .04)再把它往初始 LoRA 拉。「步長太小」與「只是 KL 太強」都已被否證。**""",
"""**回答:DDPO 在 800 個 rollouts 內移動得少(同單位漂移約為原版 NFT 的 1/4–1/10),而且沒有沿一致的 reward 方向累積。目前最一致的解釋是「每輪梯度訊號弱(1 prompt × 4 clips × 4 timesteps),Adam 正規化後每步都在動但方向雜訊大」,加上 KL(β .04)往回拉。這個訊雜比解釋是推論，沒有直接量測。**
- 「步長太小」已否證：提高 LR 會崩縮，不會學到 M3。
- 「KL 強度是主因」**還沒有檢驗**:β = 0 會崩縮(T13)只說明 KL 是必要的回復力，不說明 β .04 是否過強。直接檢驗是 XM(DDPO β 9.03e-4)與 REG 臂，排程中。"""),
("   - 每次更新只有 1 個 prompt × 4 個 clip × 4 個 timestep。梯度範數中位數約 1e-3;原版 NFT 為 0.20–0.31(`matched_lr.csv`)。",
 "   - 每次更新只有 1 個 prompt × 4 個 clip × 4 個 timestep。DDPO 梯度範數中位數 0.0009–0.0017(LR 4e-5 到 6e-4);NFT 在 c=1 為 0.009–0.013、原版弱參考 s43 / s44 為 0.025,s42 的塌縮 run 為 0.20–0.31(`matched_lr.csv`,最後 20 輪)。代表性差距約 1 個數量級。"),
("""   - T11–T13 是舊 runtime 的 legacy 臂，只作背景證據；但方向和新 runtime 的 LR 掃描一致。""",
"""   - T11–T13 是舊 runtime 的 legacy 臂、單 seed,只作背景證據；但方向和新 runtime 的 LR 掃描一致。
   - 相關的 legacy 臂 T14(每個 clip 16 個 timestep)ΔM3 +0.064 [+0.017, +0.111],但 KL 不通過。這和「每輪訊號弱」的解釋一致(訊號變多就開始移動),但只有單 seed。"""),
("""6. **開發集 5 個 seed(β .04)。** ΔM3 = −0.177、+0.105、+0.019、+0.084、+0.033,正負不一。GQ PASS 2/5(s43、s44)。PASS 的主因是 KL 改善(−0.078、−0.096),不是 reward 明顯上升。""",
"""6. **開發集 5 個 seed(β .04)。** s43–s46 的 ΔM3 = +0.105、+0.019、+0.084、+0.033。s42 有三個結果:R04(5090 重跑)−0.177、R02(5070 Ti 重跑)+0.072 [+0.032, +0.113]、正式 Expr4 checkpoint(B1)+0.032。除了 R04,點估計都是小正值；R04 在數值稽核中也被列為例外。GQ PASS 2/5(s43、s44),主因是 KL 改善(−0.078、−0.096),不是 reward 明顯上升。"""),
("7. **β .02。** ΔM3 = +0.141、+0.101、−0.050、+0.061、+0.072;GQ PASS 2/5(s42、s43,CLAP +0.015 / +0.025)。再減弱 KL 有一點效果，但仍隨 seed 翻轉。",
 "7. **β .02。** ΔM3 = +0.141、+0.101、−0.050、+0.061、+0.072;GQ PASS 2/5(s42、s43,CLAP +0.015 / +0.025)。β .02 − β .04 的差在 5 個 seed 間符號不一，看不出減弱 KL 的一致效果。"),
("10. **在本設定下拉長訓練會變壞，不會變好。** DDPO β .04 s43 600 輪:ΔM3 −0.089、ΔFAD +3.36 [+2.08, +4.49]、ΔCLAP −0.057。累積的漂移沒有沿 reward 方向，符合「方向雜訊主導」的解讀。",
 "10. **在本設定下拉長訓練會變壞，不會變好(單 seed、dev)。** DDPO β .04 600 輪:s43 ΔM3 −0.089、ΔFAD +3.36 [+2.08, +4.49]、ΔCLAP −0.057;s44 ΔM3 −0.170 [−0.331, −0.016]、ΔFAD +1.16 [+0.46, +1.88]。累積的漂移沒有沿 reward 方向，符合「方向雜訊主導」的解讀。"),
("2. **絕對。** v1 Base 本身比 1.5 Base 差:M3 −1.372 vs −0.828;CLAP 0.158 vs 0.232;FAD 8.88 vs 6.70。微調後 v1 最好的 FAD 7.74、CLAP 0.175,",
 "2. **絕對。** v1 Base 本身比 1.5 Base 差:M3 −1.372 vs −0.828;CLAP 0.158 vs 0.232;FAD 8.88 vs 6.70。微調後 v1 最好的 FAD 7.74、CLAP 0.176,"),
("""2. **P3E 驗證(s42,VAL20,u100 raw)。** 只用 M3 的 R0 給出最大的 ΔM3(+0.121),但 centroid 下降最多(1645 → 1565 Hz)。
   - 加入 Audiobox 的 R1(平均)與 R2(取小)ΔM3 稍小(+0.098 / +0.086),但 CLAP(+0.008 / +0.010)、PQ(+0.087 / +0.069)較好，centroid 下降較少(1588 / 1603 Hz)。
   - 單一 seed、CI 重疊，這只是方向性證據。""",
"""2. **P3E 驗證(s42,VAL20,u100 raw)。** 只用 M3 的 R0 給出最大的 ΔM3(+0.121),但 centroid 下降最多(1645 → 1565 Hz)。
   - 加入 Audiobox 的 R1(平均)與 R2(取小)ΔM3 稍小(+0.098 / +0.086),但 CLAP(+0.008 / +0.010)、PQ(+0.087 / +0.069)點估計較好，centroid 下降較少(1588 / 1603 Hz)。
   - 單一 seed、CI 重疊，這只是方向性證據。三臂的 ΔKL 上界都 > +0.05,依 GQ 規則還不能說不劣。"""),
("""**回答：目前的證據指向「更新強度 × 參考正則」的交互作用是主瓶頸;LoRA 容量尚未直接測試，不能排除，也沒有證據支持。**""",
"""**回答：目前的證據指向「更新強度 × 參考正則」的交互作用是主瓶頸;LoRA 容量尚未直接測試，不能排除，也沒有證據支持。在強參考、低 LR 的條件下，限制因素是更新次數。**"""),
("""4. **唯一直接的容量測試是 `RUB_r32a64g`(LoRA r32 / α64),尚未執行**(5070 Ti 排程中)。即使跑完，也只是單 seed 描述性證據。
5. P3E 顯示：在強參考(c_ref 1)、低 LR(4e-5)、較大 batch(16 rollouts/更新)下，移動要到 u75–u100 才出現：
   - raw ΔM3 u75 +0.040 → u100 +0.121;
   - test100 上 raw u50 的 ΔM3 只有 +0.013。
   
   **在品質保護較好的條件下，瓶頸是更新次數(預算)。**""",
"""4. **唯一直接的容量測試是 `RUB_r32a64g`(LoRA r32 / α64),尚未執行**(5070 Ti 排程中)。規劃為 s42 / s43 / s44 三個 seed,s43 / s44 要等 s42 PASS 才跑(條件式)。
5. P3E 顯示：在強參考(c_ref 1)、低 LR(4e-5)、較大 batch(16 rollouts/更新)下，移動要到 u75–u100 才出現：
   - VAL20(s42,R0 raw):ΔM3 u75 +0.040 → u100 +0.121;
   - 另一個集合 test100(不能和 VAL20 直接相比):Phase 3 的 R0 raw u50 ΔM3 只有 +0.013。
   
   **在這個條件下，限制因素是更新次數(預算)。** 這和 Q6「600 輪不支持」不衝突：那些 600 輪臂是 LR 1e-4、每次更新 4 個 rollouts,而且只有 dev 單 seed。"""),
("| 拉長訓練(600 輪)能在不傷品質下提高 reward | **否證**(在測過的設定中) | NFT c=1 600r ΔFAD +0.86;c=3 600r ΔFAD +0.35(FAIL);DDPO 600r ΔFAD +3.36;低/高 LR 的 Q4 600 輪 gate 判 NOT_QUALIFIED |",
 "| 拉長訓練(600 輪)能在不傷品質下提高 reward | **不支持**(LR 1e-4、G4、dev 單 seed) | 6 個 600 輪臂中 5 個 FAIL、1 個 NONINF:NFT c=1 ΔFAD +0.86 / +0.80(兩張卡);c=3 +0.35(FAIL)/ +0.29(5070 Ti,NONINF);DDPO s43 / s44 ΔFAD +3.36 / +1.16。低 / 高 LR 的 Q4 600 輪 gate 判 NOT_QUALIFIED,沒有跑。沒有 test100 |"),
("| GPU 型號差異造成結果差異 | **否證**(對訓練後 checkpoint 的評估) | c=1 的 DiD ≈ 0;只做推論的 DiD ≈ 0。但原版 NFT 的訓練本身混沌(同設定 FAD 13.6–18.0) |",
 "| GPU 型號差異造成結果差異 | **推論層面很小、訓練層面無法排除** | 推論:同一 checkpoint 在兩張卡上生成,DDPO 的 FAD DiD +0.101 [+0.010, +0.187],量級小但 CI 不含 0。訓練:c=1 的 DiD ≈ 0(s42 FAD +0.016);但 DDPO R04 / R02 的 M3 DiD −0.249 [−0.357, −0.150]、原版 NFT 3 次平均的 FAD DiD +0.928 [+0.324, +1.537]。訓練層面的卡別差異和 seed / 混沌無法分開 |"),
("| 對齊名目 LR 後 DDPO 與 NFT 行為相近 | **否證** | NFT LR 6e-4 弱參考 ΔM3 −2.79(塌縮);DDPO LR 1e-4 ΔM3 +0.008(不動) |",
 "| 對齊名目 LR 後 DDPO 與 NFT 行為相近 | **否證**(s42) | `matched_lr_cross_method.csv`:LR 1e-4 時 DDPO − NFT 弱參考 ΔM3 +0.556、ΔFAD −11.3(NFT 塌縮),DDPO − NFT c=1 ΔM3 −0.188;LR 6e-4 時 NFT 弱參考 − DDPO(R04)ΔM3 −2.612、ΔFAD +11.07 |"),
("| Phase 3 的 50 次更新(EMA u50)足以產生可測的改善 | **否證** | R0–R2 三個 seed 的 EMA u50 在 test100 上 ≈ Base(合併 ΔM3 +0.002–+0.004);raw u50 的 ΔM3 +0.011–+0.014,但 ΔFAD +0.04–+0.06 |",
 "| Phase 3 的 50 次更新(EMA u50)能產生有意義的改善 | **效果可量測、但量級可忽略** | test100:R0 EMA u50 s42 為 GQ PASS(KL-PaSST −0.008 [−0.015, −0.001]、z_AB +0.009 [+0.001, +0.018]、FAD 0.00 [−0.04, +0.04]),但 ΔM3 只有 +0.005。依 A4 規則判為 replicated 的效果:R0 EMA 的 z_AB 與 KL-PaSST;raw u50 的 M3(R0、R2)與 z_AB(R0–R2);raw u50 的 FAD 變差(R0、R1,+0.04 到 +0.06)也判為 replicated。合併 ΔM3:EMA +0.002 到 +0.004、raw +0.011 到 +0.014 |"),
("| 只增加參考強度就能得到 GQ PASS 的 1.5 + NFT | **不支持** | c .3 → 3 的劑量曲線都在 ΔFAD ≈ 2.4–2.9 × ΔM3 附近 |",
 "| 只增加參考強度就能得到 GQ PASS 的 1.5 + NFT | **不支持** | 沒有任何 NFT 臂達到 PASS;s42 劑量曲線 c .3 / .6 / 1 的 ΔFAD / ΔM3 為 2.7 / 2.5 / 2.4,c=3 為 5.4(ΔM3 只有 +0.05,NONINF)。c=1 在 s44 為 NONINF |"),
("| 更多 timestep 或分層抽樣能減輕 NFT 退化 | **否證**(單 seed) | T43(16 ts)ΔFAD +13.2;分層 TS − ctrl ΔFAD +1.30 [−0.45, +3.52] |",
 "| 更多 timestep 或分層抽樣能減輕 NFT 退化 | **不支持**(單 seed,沒有改善的證據) | T43(16 ts,legacy runtime,塌縮區)ΔFAD +13.2;分層 TS − ctrl ΔFAD +1.30 [−0.45, +3.52],不顯著 |"),
("| DDPO 不動是因為步長太小 | **否證** | LR ×3.3–10(T11 / T12)與 β = 0(T13)都崩縮,M3 沒有上升 |",
 "| DDPO 不動是因為步長太小 | **否證** | LR ×3.3–10(T11 / T12,legacy runtime)與 β = 0(T13)都崩縮,M3 沒有上升;新 runtime 的 LR 4e-5 → 3e-4 也只有 ΔM3 +0.005 到 +0.013 |\n| DDPO 不動是因為 KL(β .04)太強 | **未檢驗** | β = 0 崩縮只說明 KL 必要;β .02 − β .04 的差隨 seed 改變;直接檢驗 XM(β 9.03e-4)排程中 |"),
("| 4 | XM(cross-matched 參考強度)s42–s44 | 3.5 | 回答 Q2「clip vs KL」的歸因 |",
 "| 4 | XM(cross-matched 參考強度)s42–s44 | 3.5 | 回答 Q2「KL 強度是不是主因」(clip 在單一 inner epoch 下不起作用，不需要檢驗) |"),
("| 5 | Rubric port(含 LoRA r32 / α64) | 8.0 | 唯一的容量測試(Q5),但單 seed |",
 "| 5 | Rubric port(含 LoRA r32 / α64) | 8.0 | 唯一的容量測試(Q5);r32 規劃 3 seeds,s43 / s44 以 s42 PASS 為條件 |"),
])

# ---------- report_head ----------
rep('report_head.md',[
("""5. **最後的正面候選是 Phase 3 延長(P3E)的合成 reward(M3 + Audiobox)。**
   - s42 驗證集 u100 raw:ΔM3 +0.098 到 +0.121,FAD / CLAP / KL 都沒有變差。
   - 三個 seed 的 test100 點估計在 12/23 02:02(台灣)出齊。""",
"""5. **最後的正面候選是 Phase 3 延長(P3E)的合成 reward(M3 + Audiobox)。**
   - s42 驗證集 u100 raw:R1(平均)ΔM3 +0.098、R2(取小)+0.086。只用 M3 的對照組 R0 是 +0.121,低通也最多。
   - CLAP / KL / FAD 的點估計沒有變差，但依 GQ 規則還不能證明不劣(ΔKL 上界 +0.16 到 +0.29;FAD 只有 19 個 prompt)。
   - 三個 seed 的 test100(u200 的 EMA 主結果與 raw 次要結果)點估計在 12/23 02:02(台灣)出齊。"""),
("| P6 | M3 + Audiobox | 尚無 hacking 跡象 | P3E u100:R1 / R2 的 centroid 下降比 R0 少(−57 / −42 vs −80 Hz) | 合成 reward(單 seed,待複驗) |",
 "| P6 | M3 + Audiobox | 輕微低通，尚無崩縮跡象 | P3E u100:R1 / R2 的 centroid 仍下降，但比 R0 少(−57 / −42 vs −80 Hz) | 合成 reward(單 seed,待複驗) |"),
("- 單一 RM 加上弱煞車，必定會找到該 RM 的漏洞。",
 "- 在所有測過的組合中，單一 RM 加上弱煞車都找到了該 RM 的漏洞。"),
("- **衍生關係。** NFT 各臂的 ΔFAD ≈ 2.4–2.9 × ΔM3(`FINAL_RESULTS_SUMMARY.md` 衍生表)。LR 與 c_ref 是可以互相替代的煞車:Q4 的 FAD 交互作用三個 seed 分別為 +10.8 / +4.4 / +2.9。",
 "- **衍生關係。** seed 42 的 NFT 臂大致落在 ΔFAD ≈ 2.2–2.9 × ΔM3;s43 / s44 有「M3 上升、FAD 點估計下降」的臂(GQ NONINF,FAD CI 含 0),所以這不是跨 seed 的固定比例(`FINAL_RESULTS_SUMMARY.md` 衍生表，共 52 臂)。LR 與 c_ref 是可以互相替代的煞車:Q4 的 FAD 交互作用三個 seed 分別為 +10.8 / +4.4 / +2.9。"),
("  - B3 量測：原版 NFT 的 reference 梯度 ≤ policy 梯度的 .016 %。",
 "  - B3 量測：原版 NFT 的 reference 梯度最多約為 policy 梯度的 .016 %(三個 seed、五個 run;中位數約 1.55e-4)。"),
("  - v1 微調後最好的 FAD 7.74、CLAP 0.175,仍不如未微調的 1.5 Base。",
 "  - v1 微調後最好的 FAD 7.74、CLAP 0.176,仍不如未微調的 1.5 Base。"),
("| **LoRA rank / α** | Expr4 全部 r8 / α8(q/k/v/o)。Rubric 移植的 r32 / α64 單因子尚未執行 |",
 "| **LoRA rank / α** | Expr4 全部 r8 / α8(q/k/v/o)。Rubric 移植的 r32 / α64 單因子尚未執行(規劃 3 seeds,s43 / s44 條件式) |"),
("| **更新次數** | 50、100、125、200、600 | NFT c=1 600 輪 ΔFAD +0.86;c=3 600 輪 +0.35;DDPO 600 輪 +3.36 / +1.16;Phase 3 u50 ≈ Base;P3E u100 開始移動 | 更長不會更好(在測過的設定中);強煞車下的瓶頸是更新數 |",
 "| **更新次數** | 50、100、125、200、600 | NFT c=1 600 輪 ΔFAD +0.86;c=3 600 輪 +0.35(5070 Ti 為 +0.29,NONINF);DDPO 600 輪 +3.36 / +1.16;Phase 3 u50 效果可量測但可忽略;P3E u100 開始移動 | 在 LR 1e-4、G4 下更長不會更好(dev 單 seed);在 c=1、LR 4e-5、16 rollouts / 更新下，限制因素是更新數 |"),
("| **Timestep 數 / 抽樣** | 每個 clip 4(預設)、8(T45)、16(T43、T14)、39(Rubric)、分層(TS) | T43 ΔFAD +13.2;T45 ΔFAD +5.89、ΔM3 +0.621;TS − ctrl ΔFAD +1.30 [−0.45, +3.52](NO-EFFECT);Rubric 單因子 39 ts ΔFAD +8.8;DDPO 16 ts(T14)ΔM3 +0.064,但 KL FAIL | 更多 timestep 反而更差；分層無效；「梯度雜訊是主因」部分否證 |",
 "| **Timestep 數 / 抽樣** | 每個 clip 4(預設)、8(T45)、16(T43、T14)、39(Rubric)、分層(TS) | T43 ΔFAD +13.2;T45 ΔFAD +5.89、ΔM3 +0.621;TS − ctrl ΔFAD +1.30 [−0.45, +3.52](NO-EFFECT);Rubric 單因子 39 ts ΔFAD +8.8;DDPO 16 ts(T14)ΔM3 +0.064 [+0.017, +0.111],但 KL FAIL | 對 NFT:更多 timestep 沒有改善、分層無效(單 seed,多為 legacy)。對 DDPO:更多 timestep 開始移動 M3,與「每輪訊號弱」一致 |"),
("| 最接近 | NFT c=1(B3)在 test100 | M3 +0.21、PQ +0.13、CE +0.28,但 FAD +0.46(GQ FAIL) | CONFIRMED(單 seed test) |",
 "| 最接近 | NFT c=1(B3)在 test100 | M3 +0.21、PQ +0.13、CE +0.28,但 FAD +0.46(GQ FAIL) | DESCRIPTIVE(單 seed test,prompt CI) |"),
("| 失敗 | Rubric 近似 / official-like light | ΔFAD +13.5 / +9.45 | CONFIRMED(單 seed) |",
 "| 失敗 | Rubric 近似 / official-like light | ΔFAD +13.5 / +9.45 | DESCRIPTIVE(單 seed) |"),
("| 失敗 | study10s Track A NFT u160 | DEGENERATE | CONFIRMED(dev) |",
 "| 失敗 | study10s Track A NFT u160 | DEGENERATE | DESCRIPTIVE(dev,單 seed) |"),
("| 失敗 | DDPO / NFT 長訓練(600 輪) | FAD 上升 | DESCRIPTIVE |",
 "| 失敗 | DDPO / NFT 長訓練(600 輪) | 6 臂中 5 個 FAIL、1 個 NONINF | DESCRIPTIVE(dev 單 seed) |"),
("| 無效 | Timestep 分層 | ΔFAD +1.30 [−0.45, +3.52] | NO-EFFECT |",
 "| 無效 | Timestep 分層 | ΔFAD +1.30 [−0.45, +3.52] | NO-EFFECT(單 seed) |"),
("| 無效 | Phase 3 R0–R2 u50(EMA) | test100 ΔM3 +0.002–+0.004 | NO-EFFECT(預測中) |",
 "| 可量測但可忽略 | Phase 3 R0–R2 u50(EMA) | test100 合併 ΔM3 +0.002 到 +0.004;R0 s42 GQ PASS(KL-PaSST −0.008);R0 EMA 的 z_AB、KL-PaSST 判為 replicated | CONFIRMED(效果量可忽略，預測中) |"),
("- **解讀(單 seed,描述性):** raw 權重從 u75 到 u100 開始移動，同時 CE / PQ 上升,CLAP 沒有下降,KL-PaSST 與 VAL20 FAD 沒有變差。",
 "- **解讀(單 seed,描述性):** raw 權重從 u75 到 u100 開始移動，同時 CE / PQ 上升。CLAP、KL-PaSST、VAL20 FAD 的點估計沒有變差，但依 GQ 規則還不能證明不劣：三臂的 ΔKL 上界 +0.16 到 +0.29(門檻 +0.05),R0 的 ΔCLAP 下界 −0.0115(門檻 −0.01),FAD 只有 19 個 prompt、沒有 CI。"),
])
