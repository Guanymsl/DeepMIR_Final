# 老師可能提問：28 題（RL fine-tuning 部分）

> **版本：** 12/21 第一版，數字快照同 [PRESENTATION_HANDOFF_20261221.md](PRESENTATION_HANDOFF_20261221.md)；18:00 凍結版若有不同，以凍結版為準。
> **18:00 快照 = commit `496c7c2`。** s44 與三 seed 彙整是之後追加的，標「18:00 快照後追加(s44 正式 test 12/21 18:18 完成)」。
>
> **證據等級：**
> - 〔已確認〕：有預註冊、多 seed 或代數／程式事實支持；
> - 〔可能解釋〕：有描述性證據，但沒有分離出原因；
> - 〔未驗證〕：假說，或實驗還沒跑完。
>
> 所有 CI 都是 prompt-paired bootstrap 95%，不含訓練 seed 變異。
>
> **回答原則：** 先答案，再一句證據，再一句限制。
>
> **來源代號：**
> - REP：`expr4_phase2_wt/notes/expr4_phase2_report/sections/`（研究報告各章）；
> - RA：`tmp/report_latest_20261221_0531/REPORT_ASSETS.md` 與 `tables/`；
> - HO：`expr4_phase2_wt/notes/RESEARCH_HANDOFF_LATEST.md`；
> - P3T：`expr4_phase3_wt/expr4/phase3/docs/P3_S42_TEST_RESULTS_20261221.md`；
> - P3T43：Phase 3 s43 正式 test 統計 `P3X_TEST_STATS_s43`（`p3_test_stats.json`，paired vs B0，100 TEST prompts，18:00 快照）；
> - P3T44：Phase 3 s44 正式 test 統計 `P3X_TEST_STATS_s44`（本機副本 `tmp/p3_stats_3seed/P3X_TEST_STATS_s44.json`；18:00 快照後追加）；
> - P3T3：三 seed 彙整 `expr4_phase3_wt/expr4/phase3/docs/P3_THREE_SEED_RESULTS_20261221.md` 與 `phase3/tables/p3_three_seed_summary.csv`（A4 規則；18:00 快照後追加）；
> - P3S0：同資料夾的 `offline_report.md`；
> - P3M：同資料夾的 `MATH_CHECKS_P3.md`；
> - BLS：`final_project/deliverables_20261221/BLIND_LISTENING_STATUS.md`。
>
> 以上路徑都相對於課程資料夾。

---

## A. 演算法與數學

**Q1. DiffusionNFT 和 DDPO 在數學上差在哪？**

- **DDPO：** 用 Flow-SDE 取樣，取得每一步的高斯轉移機率，梯度是 score-function 形式的 −A·∇log p_θ，再加 β·KL（β = .04）把模型拉向 Base。只有一個 inner epoch，所以 PPO clip 實際上不起作用。
- **DiffusionNFT：** 完全不用 likelihood。它用 old policy 以 Euler ODE 取樣，在前向加噪的狀態上做回歸：高 reward 的樣本要重建得更好，低 reward 的樣本則把 v_θ 推離（隱式負策略 v⁻ = 2v_old − v_θ），另外加 c_ref·‖v_θ − v_ref‖²（c_ref = 1e-4）。
- 〔已確認：我們的 NFT 目標函式與官方 NVlabs 程式 `cbb14f84` 逐行一致〕〔REP 第 3、21 章〕

**Q2. 為什麼 DDPO 要改用 Flow-SDE？**

- ACE-Step 1.5 是 rectified flow，預設的 Euler ODE 是確定性的，沒有 log-prob 可用。
- 所以照 Flow-GRPO 改用 Flow-SDE（噪音係數 a = 0.7），把每步轉移寫成高斯分布來算 log p。
- 正式訓練中重算 log-prob 的最大差是 3.3e-3，0 次超過中止門檻。〔已確認〕〔REP 第 3 章〕

**Q3. DDPO 的 KL regularization 怎麼算？它真的有作用嗎？**

- **定義：** KL_k = mean‖μ_θ − μ_ref‖² / (2σ_k²)。reference 是初始 LoRA，也就是 Base。
- **有作用：** DDPO 的 B3 梯度分解顯示，KL 項在一步更新中是主動、回復性的，一階項為負，代表往 Base 拉回。它和 policy 梯度的比值是 3e-2–8e-2，比 NFT 正式 reference 的 3e-6–1.6e-4 高兩到四個數量級。〔已確認（描述性），s43/s44〕
- **但不主導：** KL 對一步位移的影響隨 seed 與 checkpoint 而變（DDPO B3 表 `b3_ddpo/ddpo_vs_nft_b3_table.md`）。
  - **位移變化**（disp change @formal）：
    - 主要 seed s43/s44 在第 200 輪（on-policy）是 1.5% / 1.0%；
    - 所有 seed、第 50–200 輪的中位數範圍是 0.4%–4.0%；
    - 最大值是 s42 on-policy 第 200 輪：中位數 4.0%，單一 prompt 最高 7.0%。s42 只是輔助 item，主 item R04 FAIL；
    - s45 第 200 輪低於 1%。
  - **KL 在步長中相對 policy 的比例**（reg/pol in step）：1.4%–8.1%，最大同樣是 s42 on-policy 第 200 輪。
  - 不論看哪個量，一步更新都仍由 AdamW 的歷史 moment（約 0.9）主導。
- 所以「DDPO 因為 KL 才穩定」〔未驗證〕。〔RA，DDPO B3；REP 第 13 章〕

**Q4. Velocity MSE reference 和 KL 有什麼關係？可以直接比 β 和 c_ref 嗎？**

- **代數關係：** 因為 μ 對 v 是線性的，DDPO 的 KL 恰好是加權的 velocity MSE：KL_k = w_k·MSE(v_θ − v_ref)，其中 w_k = b_k²/(2σ_k²)。〔已確認：代數 + CPU，相對差 ≤ 4e-6〕
- **換成同一單位：** β = .04 時 β·w_k 介於 1.63e-5 和 6.20e-2 之間，均勻平均 4.43e-3。NFT c_ref = 1e-4 只有它的 .0226 倍（約 1/44），c_ref = 1 則是 226 倍。
- **不能直接比：** 不能讀成「約束強 44 倍」。兩者作用的狀態分布不同（SDE 狀態 vs 自己樣本的前向加噪狀態），而且有 AdamW 正規化和 LR 差異。係數比 ≠ 梯度比 ≠ 位移比。〔HO §3；REP 第 3、14 章〕

**Q5. c_ref = 1e-4 是不是設錯了？reference 係數是否過弱？**

- **沒有設錯：** 官方程式的 `train.beta` 也是 1e-4。這個參考項只出現在官方程式碼，論文正文與 Algorithm 1 都沒有。
- **但在我們的設定下等於不存在：** B3 用真實 checkpoint 與 AdamW 狀態量測，reference 梯度 ≤ policy 的 1.6e-4，一步位移影響 ≤ 0.28%。〔已確認，3 seeds、一步局部量測〕
- **劑量反應：** s42 上 c = 0.3 / 0.6 / 1 / 3 時，ΔM3 是 +.53 / +.31 / +.20 / +.05，ΔFAD 是 +1.44 / +.76 / +.46 / +.28。reference 越強，reward 和退化都越少。〔描述性，單 seed；數字見 REP 第 5 章 (c) 表，出自 `tables/master_vs_base.md`〕〔REP 第 5、12、21 章〕

**Q6. 為什麼 DDPO 用 LR 6e-4、NFT 用 1e-4？用相同 LR 才公平嗎？**

- **原始 LR 的來源：** 兩個 LR 都是依規格在 ACE-Step 1.5 **SFT** 上選的，在 Base 上沒有重調。所以原始比較同時改了演算法和 LR，不能單獨歸因於演算法。〔已確認〕
- **Matched LR（s42，5090，皆單 seed）：** 以下都是相同名目 LR 下的成對差，取自 `matched_lr_cross_method.md`。
  - **LR 4e-5：** DDPO − NFT 弱 reference ΔM3 −.18 [−.22, −.13]、ΔFAD −.29 [−.62, +.11]。兩者都接近 Base，NFT 多拿一點 M3。
  - **LR 1e-4：** DDPO − NFT 弱 reference（正式 1686）ΔFAD −11.3 [−13.7, −8.6]、ΔCLAP +.15。DDPO 本身 ΔM3 +.008，幾乎不動；NFT 已大幅退化。
  - **LR 6e-4：**
    - NFT 弱 − DDPO（R04）：ΔFAD +11.07 [+9.03, +12.23]、ΔM3 −2.61；
    - NFT c = 1 − DDPO（R04）：ΔFAD +1.10 [+.38, +1.69]、ΔM3 +.42。
  - NFT 6e-4 兩臂都只有 s42 一個 seed，而且它們的 s43/s44 複驗 gate 因輸入檢查失敗而未決。
- **結論：** 在每個相同的名目 LR 下，DDPO 都比 NFT 移動得少。表頭也註明「名目 LR 相同 ≠ 有效步長相同」，所以把 LR 對齊並不會讓比較變公平。
- **兩種 loss 的梯度尺度與訊噪比不同**〔可能解釋〕：有效步長差異的來源還沒有分離。
- **限制：** 〔描述性，單 seed〕。
  - 三個 NFT/DDPO 格的 s43/s44 複驗 gate，因 features 檔 lineage 輸入檢查失敗而未決；wave 26e 已部署重試，待執行。
  - DDPO 4e-5 的 gate 判 NOT_QUALIFIED，不再複驗。〔RA，`matched_lr.md`、`matched_lr_cross_method.md`；HO §17〕

**Q7. LoRA 怎麼設？會不會是 LoRA 容量的問題？**

- **設定：**
  - rank 8、α 8，加在 DiT attention 的 q/k/v/o；
  - 可訓練參數 5,505,024，佔全模型 0.23%；
  - A 用 kaiming 初始化、B = 0，所以初始策略就等於 Base；
  - Base 權重凍結，訓練前後雜湊相同。〔已確認〕
- **容量不是改變的瓶頸：** 同一個 LoRA 已足以讓 FAD 惡化 +11，所以不是「動不了」。
- **大 LoRA 未測：** Rubric 論文用的 r32/α64 會不會有不同行為〔未驗證〕，完整移植的支線還在實作。〔REP 第 2 章；HO §18〕

**Q8. Timestep 怎麼取？換取法有沒有用？**

- **取法：** 每首在 50 步中取 4 個 timestep 訓練，Phase 1/2/3 都一樣。
- **分層 timestep：** 對照差 FAD +1.30（CI 跨 0），兩臂都 GQ FAIL，看不出益處。〔描述性〕
- **Rubric LOO：** 把 timestep 從 39 改回 4，ΔM3 +1.00、ΔFAD +6.10，仍是 DEGRADED。〔描述性，單 seed〕
- **單因素臂：** 只改 timestep 數的 `P2_RSF_ts39_s42` 已部署（wave 26f），結果待出。〔HO §3、§18；RA，`rubric_loo.md`〕

**Q9. 有用 EMA 嗎？EMA 會不會把效果藏起來？**

- **Phase 1/2：** 沒有 EMA，評估的是目前權重。
- **Phase 3 的 EMA：** decay .99。第 50 步時，EMA 權重仍有 0.99⁵⁰ = 0.605 落在初始值上〔P3M〕。
- **Phase 3 s42 test：**
  - raw 權重比 EMA 動得多一點：raw ΔM3 +.012 ~ +.015、ΔFAD 約 +.06；EMA ΔM3 +.003 ~ +.005。
  - 兩者都接近 Base，所以 null 不只是 EMA 稀釋造成的。〔已確認，s42〕〔P3T〕
- **Phase 3 s43 test：** raw u50 ΔM3 −.004 ~ +.013（CI 全跨 0），EMA u50 +.0003 ~ +.0027；9 個比較全為 NONINF。raw 一樣只多動一點，結論同 s42。〔已確認，s43〕〔P3T43〕
- **18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：三 seed 彙整（A4）。** raw u50 每組都在低通方向 replicated：ΔM3 R0 +0.0140、R2 +0.0115（R1 未 replicated：s43 −0.004）；Δz_AB 上升；ΔFAD +0.037 / +0.061 / +0.062；centroid −32.0 / −12.3 / −10.6 Hz。EMA u50 沒有任何 replicated 的 centroid 或 FAD 變化，也就是 EMA 把它藏住了。這是 Phase 1/2 hacking 機制的方向，幅度約 Phase 2 的 1/100，遠在 FAD +0.50 界限內。〔描述性，3 seeds，A4 符號一致〕〔P3T3〕
- **限制：** Phase 2 trainer 不評估 EMA 權重，所以 26f 的 EMA 臂在審查時被移除，留待後續批次。〔HO §18〕

---

## B. Reward model 與 reward hacking

**Q10. M3 是什麼？它可信嗎？**

- **M3 是什麼：** 團隊訓練的學習型偏好模型（Robust_RM），當 RL 的 reward。
- **有可利用的偏差：**
  - 生成音訊做 4 kHz 低通、補回響度後，M3 的來源交互作用 +0.304 [0.217, 0.397]（68 題不重疊複驗），CLAP 方向相反；
  - 在 Base 類音訊上，6 kHz 低通讓 M3 +0.131 [0.094, 0.169]。〔已確認〕
- **幾乎不看文字：** 自身 prompt 和打亂後 prompt 的 M3 差 +0.009 [−0.146, 0.171]。〔描述性〕
- **與人類偏好的關係：** M3 是否符合人類偏好〔未驗證〕，因為盲聽尚未有正式分析。〔RA，X05；P3S0 §5.2；REP 第 5 章〕

**Q11. 什麼是 reward hacking？你們怎麼和 optimization collapse 區分？**

- **判準（先看品質，再看 M3）：**
  1. 品質任一項的 CI 越過 GQ 的非劣界，就算退化；
  2. ΔM3 的 CI 下界 > 0 才算「M3 上升」；
  3. 退化 + M3 上升 = reward hacking；退化 + M3 未上升 = optimization collapse。
- **例子：**
  - 正式 NFT s43/s44 是 hacking：ΔM3 +1.17 / +1.09，ΔFAD +4.6 / +2.7；
  - s42 同設定共七次訓練（含原始 1686，另 6 次重跑）是 collapse：ΔM3 −0.55 ~ +0.25，但 ΔFAD ≥ +6.6。
- **限制：** 〔描述性〕。分類準則是報告事後訂的操作定義。「先 hacking、後 collapse 是同一條軌跡的兩階段」〔未驗證〕，只有一條完整軌跡。〔REP 第 6 章〕

**Q12. RM 是唯一的問題嗎？**

- **不是。** 品質退化在 M3 下降時也會發生：
  - s42 的同設定訓練（七次中，ΔM3 的 CI 都沒有整段 > 0）；
  - Rubric 近似臂（M3 −3.36）；
  - matched LR 的 NFT 弱 reference 6e-4（M3 −2.79；單 seed，複驗 gate 未決）。
- **最佳化設定很關鍵：** 在 Q4 的 2×2（LR 4e-5/1e-4 × c 1e-4/1）中，退化集中在高 LR × 弱 reference 那一格；只降 LR 或只加強 reference，FAD 變化都在 −.22 到 +.46 之間。〔已確認，3 seeds〕這只限這個 2×2，不能說成必要條件。
- **M3 偏差也確實存在**（Q10），所以兩者都要處理。
- **未驗證：** 換成沒有偏差的 reward 是否仍會 collapse，還沒檢驗。〔REP 第 1、6 章〕

**Q13. 為什麼 NFT 會讓聲音變暗？**

- **觀察到的事實：** test set 頻譜重心 2167 Hz → 632 Hz，4 kHz 以上能量比 0.0318 → 0.0005。〔已確認〕
- **相關證據：**
  - M3 在 Base 類音訊上偏好低通；
  - 同一 prompt 內，M3 與頻譜重心的相關是 −0.45 [−0.67, −0.20]。〔描述性〕
- **假說：** M3 的頻譜偏好加上幾乎無效的 reference，讓「變暗」成為一個便宜的方向。〔未驗證〕
- **反例：** Rubric 近似臂的 collapse 並不變暗（重心 2015 Hz vs Base 1752 Hz），所以變暗不能解釋全部退化。〔REP 第 4–6 章〕

---

## C. 評估、統計與公平性

**Q14. FAD、CLAP、KL-PaSST 各代表什麼？有什麼限制？**

- **FAD：**
  - 生成音訊與 100 首 reference 的 VGGish 特徵分布距離，越低越好；
  - 只有 100 首；reference 兩半互算就有 5.01 ± 0.47 的噪音底。
- **CLAP：**
  - 音訊與文字的 cosine，越高越好；
  - M3 的輸入含同一個 CLAP checkpoint 的 audio embedding，所以不完全獨立。
- **KL-PaSST：**
  - KL(reference‖generated)，在 527 類 AudioSet 標籤上算，越低越好；
  - 絕對值主要反映 caption 的模糊程度。
- 三者都是 proxy，都不等於人類聽感。〔已確認：方法事實〕〔REP 第 2、5 章〕

**Q15. 品質門檻 GQ 怎麼定？為什麼差 0.01 也算 FAIL？**

- **定義（都對同卡 Base）：**
  - NONINF：CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05；
  - PASS：NONINF，再加至少一項獨立改善（CLAP 下界 > 0、FAD 上界 < 0 或 KL 上界 < 0）。
- **規則：** 門檻在結果前固定、永不放寬。例如 AR-pi δ = 6.06e-4（5070 Ti）的 FAD 上界 +.512，仍判 FAIL。〔已確認〕
- **限制：** GQ 的 CI 不含訓練 seed 變異，所以單一臂 PASS 也要看是否在多 seed 重現。〔RA；HO §3〕

**Q16. 人類盲聽結果呢？**

- **尚未有正式分析。**
- **平台：** 已上線並通過驗收。課堂正式版只比 Base、DDPO β = .04、Original NFT 三組，每人做全部 12 組（BLS「改成 3 個方法」一節）。
- **進度：** 截至 12/20 晚，正式完成作答 0 份，統計 PENDING。
- **我們的做法：** 不引用、也不模擬任何人類評分。個別評分與匿名對照表不公開。投影片裡的音訊是人工挑選的 demonstration，不是無偏統計樣本；投影片上只用中性名稱（案例 1、案例 2…），不顯示模型標籤、檔名或 prompt id。〔BLS〕

**Q17. 只有一個 seed 可信嗎？seed 變異多大？**

- **變異很大：** 同設定、同卡重跑的絕對 FAD，5090 是 18.0 / 13.6 / 14.6，5070 Ti 是 15.4 / 13.4 / 14.8。prompt CI 會低估訓練變異，所以單一 seed、差距小於約 4.4 FAD 的臂間差異，我們不解讀。〔已確認〕
- **已多 seed 重現的主張：**
  - 正式 NFT 在 1.5 上退化：共 9 次訓練，全部 GQ FAIL。s42 七次，分布在兩張卡；s43、s44 只在 5090 上跑。
  - Q4 的 FAD 交互作用（3 seeds）；
  - v1 結果（3 seeds）。
- **不一致：** DDPO β = .02 vs .04 在各 seed 間不一致。
- **seed 數：** Phase 3 目前有 s42、s43 兩個 seed 的正式 test；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 也已完成，三 seed 依 A4 規則彙整：三個 seed 符號一致**且** s42 的 CI 不含 0，才叫 replicated。這是符號一致性的說法，不是 seed 層級的顯著性檢定。〔RA；REP 第 10 章；P3T43；P3T3〕

**Q18. 會不會是 GPU 或程式 bug？**

- **證據反對：**
  - NFT loss 與官方逐行一致；
  - KL↔MSE 代數在 CPU 上精確成立；
  - 同一 checkpoint 在兩張卡上推論，ΔFAD 的 DiD 只有 +0.007 [−0.104, +0.122]；
  - 退化在兩張 GPU、新舊 runtime 都重現。〔已確認〕
- **reference_deviation 的差距：** 「s42 是 1.47、s43/s44 是 .006」已稽核，不是 logging bug。那是最後一輪、單一 prompt 的 on-policy 值；在固定輸入上，三個 seed 只差 1.35–2.4 倍。
- **GPU 非決定性：** 確實存在，但它影響的是 run 間的幅度，不是退化方向。〔RA，Cross-GPU；REP 第 9、26 章〕

**Q19. DDPO 比 NFT 好嗎？這是公平比較嗎？**

- **在正式設定、200 輪內：**
  - DDPO 比較穩，但主要是因為移動很小；
  - β = .04 的 6 次 200 輪訓練只有 s43/s44 通過 GQ，其餘四次（R04、R02、s45、s46）多因 CLAP 下界或 KL 上界些微未過而 FAIL；
  - Phase 2 總表的 4 個 GQ PASS 都是 DDPO（β = .04 s43/s44、β = .02 s42/s43），ΔM3 只有 +.02 ~ +.14。〔已確認〕
- **不是公平的「演算法本身」比較：**
  - 演算法與 LR 同時改變；
  - DDPO 延長到 600 輪也退化（s43 ΔFAD +3.36、s44 +1.16）；
  - 舊 runtime 的 DDPO 在 LR 2e-3 或 β = 0 時崩潰；
  - 在 ACE-Step v1 上，正式 NFT 3/3 seeds 通過 GQ（c = 1 為 2/3）。
- 所以「DDPO 一般比 NFT 好」〔未驗證〕。〔RA；REP 第 4、6 章〕

**Q20. DDPO 為什麼相對穩定？**

- **它移動很小：**〔已確認〕
  - Phase 1 第 200 輪驗證 M3 變化 −0.006 [−0.205, +0.162]；
  - matched LR 1e-4 / 4e-5 的 ΔM3 約 +.01。
- **KL 有作用但不主導：** B3 中 KL 是回復性的，但對一步位移的影響只有約 0.4%–4%（主要 seed s43/s44 在第 200 輪為 1.5% / 1.0%，見 Q3）。〔描述性〕
- **參數遠、函數近：** 第 200 輪 DDPO 的 LoRA 參數距離（17.5）比 NFT（5.7–8.4）大，輸出函數卻更接近 Base（固定輸入上的 velocity MSE：DDPO .0029–.0034，R04 例外為 .020；NFT .013–.032）。
- **可能的解釋：** 4 個 rollout 的 score-function 估計雜訊大，更新在函數空間裡互相抵消。〔可能解釋〕
- **未驗證：** 「因為 KL 才穩定」。cross-matched regularization（26f `P2_XM_*`）已部署，排隊中，待出。〔REP 第 4、13 章；RA，`matched_lr.md`〕

---

## D. 正則化與改善嘗試

**Q21. 加強 regularization 是真的改善品質，還是只讓模型接近 Base？**

- **主要是接近 Base。**
  - **c = 1（3 seeds × 2 GPUs）：** ΔM3 +.14 ~ +.30、ΔFAD −.22 ~ +.46，最好只到 NONINF；
  - **延長到 600 輪：** ΔFAD +.86，FAIL。強 reference 是延緩退化，不是消除退化。〔描述性〕
- **為什麼最多只能回到 Base：** reference 錨定的是 Base，所以邏輯上最多拉回 Base。
- **獨立改善只出現在：** DDPO 的小幅更新（KL-PaSST 下降）和 v1。
- **Phase 3 R0 EMA：** s42 單一 seed 判 GQ PASS，但 ΔM3 只有 +.005，實質上就是 Base；s43 沒有重現（ΔM3 +.0003 [−.0055, +.0060]，NONINF）；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s42 的 R0 EMA PASS 在 s43、s44 都沒有重現（s44 ΔM3 +0.0025 [−0.0031, +0.0077]，NONINF）。〔RA；P3T；P3T43；P3T44〕

**Q22. Adaptive Reference 有效嗎？**

- **V1（pi / dual / prop，目標 drift δ = 1.2e-3）：沒有任何臂通過 GQ，控制器明顯震盪**（c 的 max/min 從 2 到約 1,000）。〔描述性〕
  - pi s42 幾乎留在 Base：ΔM3 +.032；
  - pi s43/s44 的 ΔM3 +.48 / +.47，但 FAD 比 c = 1 差，例如 s43 +.57 [+.18, +.93]。
- **V2：** `pi_rl`、`pi_ema_db` 兩個變體已在 wave 26g 部署到 5070 Ti，結果待出。〔未驗證〕
- **新穎性：** 想法類似 PPO 的 adaptive KL，我們不宣稱它是新方法。〔RA，AR；HO §18；REP 第 17–18 章〕

**Q23. Rubric 論文報告 NFT 有效，為什麼你們的 Rubric 設定崩潰？**

- **我們做的是近似，不是重現。** 在 1.5 + M3 上同時改了 4 個旋鈕：pooled advantage、LR 3e-4、c_ref 1e-3、每首 39 個 timestep。125 次更新後 FAD +13.5、CLAP −.23、M3 −3.36，屬於 collapse。〔描述性，單 seed〕
- **和原論文還差很多：**
  - RM：M3 vs ALM rubric；
  - 骨幹：1.5 vs v1 3.5B；
  - 每次更新 1 個 prompt vs 8 個；
  - LoRA：r8/α8 vs r32/α64；
  - 沒有 EMA；
  - 10 s vs 30 s；
  - 論文沒有報告 FAD/KL，最主要的劣化指標無法比較。
- **論文自己也記錄了失敗模式：** 長訓練會劣化。
- **結論：** 我們的結果不否定原論文。〔REP 第 22 章〕

**Q24. Rubric leave-one-out 告訴我們什麼？**

- **做法：** 每次只把一個旋鈕改回正式值。
- **結果（全部是 DEGRADED，沒有一個 COLLAPSE）：**
  - LR 3e-4 → 1e-4：ΔM3 +.35、ΔFAD +5.13；
  - pooled → group std：ΔM3 +1.39、ΔFAD +11.41；
  - c_ref 1e-3 → 1e-4：ΔM3 +1.96、ΔFAD +9.85；
  - timestep 39 → 4：ΔM3 +1.00、ΔFAD +6.10。
- **解讀：** collapse（ΔM3 < −1）需要多個旋鈕同時成立。改回任一個都能避開 collapse，但沒有一個讓品質非劣。〔描述性，單 seed，5070 Ti〕
- **後續：** 正向的單因素實驗（26f `P2_RSF_*`）已部署，待出。〔RA，`rubric_loo.md`〕

---

## E. ACE-Step 版本與 Phase 3

**Q25. ACE-Step v1 和 1.5 有可信的差異嗎？**

- **v1 結果：** 同一個正式 NFT 設定，各自對 v1 Base：
  - ΔM3 +.75 / +.88 / +1.06，ΔFAD −.77 / −1.14 / −.86，GQ 3/3 PASS；
  - c = 1 時 GQ 為 PASS / FAIL / PASS。
- **骨幹效應的方向一致：** 跨骨幹 DiD（v1 的 Δ − 1.5 的 Δ），正式設定的 FAD 是 −12.1 / −5.7 / −3.6，CI 都不含 0。〔描述性，3 seeds 方向一致〕
- **但不能說「v1 更好」：**
  - v1 Base 本身較差：絕對 FAD 8.88 vs 6.70、M3 −1.372 vs −0.828；
  - v1 NFT 的絕對 FAD（7.74–8.11）仍高於 1.5 Base；
  - v1 上頻譜重心一樣下降（formal 三個 seed 為 −883 到 −1108 Hz）。
- **差異是一整包：** 3.5B linear-attention DiT、UMT5 文字編碼器、shift 3、約 16 kHz vocoder、LoRA 大小不同、尾端裁切 31 ms。哪個因素造成〔未驗證〕。
- **還沒有的資料：** v1 上的 DDPO 對照已部署（wave 26h，05:57Z）但還沒有結果，也沒有人評。〔RA，`backbone_v1_vs_15.md`；REP 第 24 章〕

**Q26. Phase 3 為什麼沒有效果、下一步是什麼？**

- **設定（組員規格）：**
  - 三組 reward：R0 = z_M3、R1 = (z_M3 + z_AB)/2、R2 = min(z_M3, z_AB)；
  - LR 4e-5、c_ref 1、50 updates、EMA .99、每次更新 4 prompt × 4 首；
  - 在這個 advantage map 下，R0 在數學上等於原始 M3，是 recipe 對照。
- **s42 正式 test：** 三組 |ΔM3| ≤ .015，LoRA 相對 drift ≈ 2e-4。模型幾乎沒動，reward 定義的差異根本沒有機會表現。這和預註冊的 near-null 預測一致。〔已確認，s42〕
- **s43 正式 test（paired vs B0，100 TEST prompts）：** 9 個比較全為 GQ NONINF（非劣、無改善）。〔已確認，s43〕〔P3T43〕
  - EMA u50 ΔM3：R0 +.0003 [−.0055, +.0060]、R1 +.0016 [−.0039, +.0072]、R2 +.0027 [−.0028, +.0085]；ΔFAD +.028 / +.009 / +.019；
  - raw u50 ΔM3：R0 +.0129 [−.0087, +.0336]、R1 −.0041 [−.0302, +.0172]、R2 +.0081 [−.0030, +.0192]；
  - 唯一 CI 排除 0 的是 R2 raw 的 Δz_AB +.0204 [+.0055, +.0357]，但 R2 = min 本身含 Audiobox，z_AB 對 R2 不是獨立指標，不算改善；
  - **s42 的「R0 EMA u50 GQ PASS（ΔM3 +.0054）」在 s43 沒有重現。** 18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：三 seed 結論見下一點。
- **18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 正式 test 與三 seed 彙整（A4 規則）**〔P3T44；P3T3〕
  - s44：9 個比較全為 GQ NONINF；EMA u50 ΔM3 R0 +0.0025 [−0.0031, +0.0077]、R1 +0.0020 [−0.0035, +0.0076]、R2 +0.0045 [−0.0006, +0.0100]；ΔFAD −0.003 / +0.010 / +0.010；
  - **s42 的 R0 EMA PASS 在 s43、s44 都沒有重現。** 三 seed 下每組都「非劣、無獨立改善」；
  - A4：三個 seed 符號一致**且** s42 的 CI 不含 0，才叫 replicated。EMA u50 ΔM3 合併平均 R0 +0.0027 [三 seed 範圍 +0.0003, +0.0054]、R1 +0.0023、R2 +0.0042，都沒有 replicated；
  - raw u50 每組都在低通方向 replicated：ΔM3 R0 +0.0140、R2 +0.0115（R1 未 replicated：s43 −0.004）；Δz_AB 上升；ΔFAD +0.037 / +0.061 / +0.062；centroid −32.0 / −12.3 / −10.6 Hz。這是 Phase 1/2 hacking 機制的方向，幅度約 Phase 2 的 1/100，遠在 FAD +0.50 界限內；EMA 把它藏住了；
  - 組間的 raw 比較（例如 R0 的 centroid 降幅較大）沒有預註冊，只算 exploratory；不能說 ensemble 能防止 hacking。〔描述性，3 seeds〕
- **可能原因：**〔可能解釋〕
  - 總移動量只有 Phase 2 c = 1 的約 1/10。這是組員通知稿 `expr4_phase3_wt/expr4/phase3/docs/TEAMMATE_NOTICE_P3E_20261221.md` §1 的估算，不是正式量測；
  - LR 4e-5 × c_ref 1 相當於 Q4 中「低 LR × 強 reference」那一格，但 batch 設定不同；
  - 只有 50 個 optimizer step；
  - EMA 稀釋（但 s42、s43 的 raw 權重也只多動一點）。
- **一句話：** 在這個預算（LR 4e-5、c_ref 1、50 updates）下，Phase 3 停在 Base，與預註冊的 null 一致；不是 ensemble 失敗，而是訓練量不足以讓 reward 定義的差異出現。〔可能解釋〕
- **下一步（P3E，組員已同意 A–E）：** 延長到 100/200 updates、R3 = Audiobox-only 對照、多 seed、raw/EMA 檢查點評估、matched effective update。放在 wave 26j Part (B)（102 項），獨立審查中，約 18:00（台灣）部署，**尚無結果**。18:00 快照後更新：12/21 09:53Z（17:53 台灣）已隨 wave 26j 部署；截至 12:00Z，9 個 R0–R2 fork 全 PASS、GATE_ENT_s42 OPEN、R3 s42/s43 S1–S3 PASS，**仍無 P3E 結果**。〔未驗證〕〔P3T；P3M；HO §17–18〕

**Q27. Audiobox 真的能補償 M3 的偏差嗎？**

- **部分可以，而且目前只有離線證據。** Stage 0 用既有音檔測試，gate PASS：
  - Audiobox 會懲罰噪音（SNR 10 dB：PQ −2.588 [−2.726, −2.444]）與 MP3 32 kbps（PQ −0.697 [−0.815, −0.588]）〔P3S0 §1 gate 表〕。
- **能補的：**
  - 在 Base 類音訊上，6 kHz 低通讓 M3 +0.131，但 z_AB −0.517；R1/R2 把這個加分變成扣分；
  - 對 collapse 樣本（正式 NFT s42），Audiobox 看得出來（z_AB −0.709 [−1.083, −0.353]），M3 看不出來（+0.242，CI 跨 0）。
- **補不了的：** 兩個 hacking 樣本（s43/s44），Audiobox 的 CE 跟著 M3 上升，R1 仍是 +0.99 / +1.11。〔已確認，離線〕
- **訓練中的效果**〔未驗證〕：Phase 3 模型幾乎沒動。〔P3S0 §1、§5〕

---

## F. 總結題

**Q28. 為什麼不挑 M3 最高的第 150 輪 checkpoint？這個研究的貢獻是什麼？**

- **為什麼不挑第 150 輪：**
  - 評估點在結果前就固定為第 200 輪，事後挑最好的等於 cherry-picking；
  - 第 150 輪驗證 M3 +0.795 [+0.55, +1.03]，第 200 輪 +0.677 [−0.017, +1.29]；
  - Phase 3 也一樣：test 前就用 validation 選好 checkpoint，test 只用一次。〔已確認〕
- **貢獻（誠實版）：**
  - 在音樂 flow model 上，用獨立品質門檻做 DDPO vs NFT 的受控比較；
  - 把 NFT 退化拆成 RM 偏差、optimization collapse、訓練隨機性；
  - 用真模型梯度分解說明正式 reference 無效；
  - 推導 KL 與 velocity MSE 的換算。
- **還不能說：**
  - 找到修好 NFT 的方法；
  - DDPO 一般比較好；
  - 任何人類偏好結論。
- **下一步：** 見 [FUTURE_RESEARCH_ROADMAP.md](FUTURE_RESEARCH_ROADMAP.md)。
  - **已部署：** Phase 3 s43/s44（s43 已出：全 NONINF；18:00 快照後追加(s44 正式 test 12/21 18:18 完成)：s44 已出，全 NONINF，三 seed 彙整完成）、Adaptive Reference V2、Rubric 單因素、cross-matched regularization、26h（v1 DDPO）、26i（matched-shape regularization + Rubric 完整移植，16 項）；
  - **獨立審查中、約 18:00 部署：** 26j——(A) XM、RSF、Rubric 單因素臂的 s43/s44 複驗（不依結果決定，22 項）；(B) P3E（組員已同意，102 項：100/200 updates、R3 Audiobox-only、多 seed、raw/EMA、matched effective update）；
  - **18:00 快照後更新：** 26j 已於 12/21 09:53Z 部署（Part A 22 項 + P3E 102 項）；
  - **實作中、未部署：** AR2/REG 的預註冊複驗 gate（26j Part B；18:00 快照後：仍在實作／審查）。〔HO §17–18〕
