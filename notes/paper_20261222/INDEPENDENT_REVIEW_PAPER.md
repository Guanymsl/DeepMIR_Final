DISPOSITION: ADOPT WITH FIXES (Rev 2, 2026-12-22; replaces Rev 1. It covers draft v2, 479 lines, with V1C integrated)

| # | Rev 2 check | Result | New issues (high / medium / low) |
|---|---|---|---|
| R1 | The 34 Rev 1 issues | PASS | 34 fixed, 0 not fixed, 0 fixed incorrectly |
| R2 | New V1C statements vs `V1C_TEST100_RESULT.md` and `v1c_test100_stats_extract.json` | FAIL | 4 (0 / 1 / 3) |
| R3 | New overclaims (abstract, §3.3–3.4, §4, §6) | FAIL | 2 (0 / 1 / 1) |
| R4 | Overturn conditions (leftover from Rev 1 wording) | FAIL | 1 (0 / 0 / 1) |
| R5 | Hygiene | FAIL | 1 (0 / 0 / 1) |
| | **Total new** | | **8 (0 / 2 / 6)** |

Details are in the "Rev 2" section at the end. The Rev 1 text below is kept unchanged. Its line numbers refer to the 453-line v1 draft.

---

# Rev 1 (original review of the 453-line draft)

Rev 1 disposition: ADOPT WITH FIXES

| # | Check | Result | Issues (high / medium / low) |
|---|---|---|---|
| 1 | Numbers and citations | FAIL | 5 (1 / 1 / 3) |
| 2 | Evidence labels | FAIL | 12 (1 / 6 / 5) |
| 3 | Novelty claims | FAIL | 3 (0 / 1 / 2) |
| 4 | Pending items and overturn conditions | FAIL | 5 (0 / 3 / 2) |
| 5 | Internal consistency | FAIL | 9 (0 / 3 / 6) |
| 6 | Hygiene | PASS | 0 |
| | **Total** | | **34 (2 / 14 / 18)** |

Each issue is counted once, under its main check. Line numbers refer to `PAPER_CORE_CONTRIBUTIONS.md` as reviewed (453 lines). The draft was not edited. No cluster or repo was touched.

---

## A. What was verified (no issue)

- **Sources.** All in `expr4_phase3_wt` at HEAD 85baf2a: CRR, FRS, MR, IRM, LIT, references.bib, RQEM. I also opened NRP, W27 `README.md`, `V1C_PREREG.md`, `V1E_PREREG.md` and `expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md` (NUM), which CRR:1470 cites for the drift numbers.
- **Citations checked: about 150**, across every section, against the cited file:line. This includes every number in the abstract, every row of the §2.2–2.5 tables and every number in §3.2–3.3. Almost every number matches its source. The exceptions are the label errors and the omissions listed below. Spot results:
  - Abstract: CRR:1408/1410/1434/1465/1539; FRS:5/11/56/58/274/335; MR:228–230; IRM:123–125; CRR:102; FRS:362. All match.
  - §2.2 T1–T13: MR:48–57, 61–65, 67–71, 75, 79–86, 99–101, 187–192, 203–204, 222–225, 235–236, 256–260, 281–287. All numbers and errors match.
  - §2.3 A1–A10 and §2.4 N1–N10: all values match MR, IRM, CRR:230 and CRR:2094–2100.
  - §2.5 PR1–PR8 match MR:411–418. They abridge it: PR2 drops "斜率差 ≤35%", and PR4 drops the slope range.
  - E1–E11 and §3.3: CRR:156–159, 869, 1168–1169, 1206–1208, 1309–1311, 1408–1440, 1465–1470, 1533–1563, 1588–1616, 1637–1674, 1699–1724, 1747–1766, 1781–1806, 1846–1874, 1892–1907, 2011–2034. Also FRS:87–92, 112–113, 203, 274, 292, 302, 409–431. All match.
  - §6 and §7: CRR:64, 82, 91, 115–119, 1172–1173, 1218, 1832, 1945, 1658, 1735, 2055, 2238, 2242. Also LIT:173–174 and MR:440–447. All match.
- **Bibliography.** All 37 bib keys cited in §4 exist exactly once in `references.bib` (122 entries, matching LIT:9). No unverified source from LIT:361–375 is used.
- **Math labels.** These keep their MR labels after the review fixes: T1–T7, T9–T13, A1–A10, N1–N10. The three high-severity IRM fixes are reflected as the draft says: MR:228–230, MR:155–157 and MR:198.
- **Relative vs absolute.** E5, abstract (6), §3.4 and §6 consistently keep improvement relative to the model's own Base separate from absolute quality. I found no place that presents a relative result as absolute quality.
- **Hygiene (check 6).** I grepped for home or shared paths, local user paths, app-data paths, `@`, emails, URLs, cluster host or node names, account names, team or person names, and token or password strings. Nothing was found.

---

## B. Issues

### HIGH

**H1. [Check 2] 「步長太小」否證 does not meet the bar for refuted.** Lines 205 and 219.
- **Old runtime, single seed.** The reverse evidence is T11 and T12: LR 2e-3 and 6e-3, legacy runtime, one seed each (CRR:1700).
- **T13 is not a step-size manipulation.** T13 sets β = 0, so it removes the KL term. The draft still lists "T11–T13" as step-size evidence.
- **The logic does not reach the stated hypothesis.** Collapse at a high LR shows that a larger LR does *not* give M3 gains. It does not show that step size fails to control how far DDPO moves.
  - The LR dose itself points the other way. LR 4e-5 → 1e-4 → 3e-4 gives ΔM3 +0.005 → +0.008 → +0.013 (CRR:1699). At 6e-4 the result is a small positive ΔM3. At 2e-3 and above the model moves a lot (it collapses).
  - The DDPO per-coordinate Adam step was never measured. Only the simulated 0.26η exists, and MR:160 says so explicitly ("DDPO 這一側尚未實測", R6).
- **It sits in a headline.** The E4 title ("步長不是瓶頸") presents the claim as a contribution.
- **Replace line 205** with:
  `#### E4　DDPO 在 Expr4 預算下移動少：提高 LR 沒有帶來 M3 增益（單 seed 反例），KL 強度尚未檢驗`
- **Replace line 219** with:
  `  - 「只要加大步長就能學到 M3」：**單 seed 反例**（舊 runtime）：LR 2e-3／6e-3（T11／T12，各 1 個 seed）沒有讓 M3 上升，而是崩縮（CRR:1700）。這否定的是「加大 LR 會帶來 M3 增益」，不是「步長決定移動量」：LR 4e-5 → 1e-4 → 3e-4 的 ΔM3 為 +0.005 → +0.008 → +0.013（CRR:1699），2e-3 以上大幅移動（崩縮），顯示步長確實控制移動量。T13（β = 0）操作的是 KL，不是步長，不列為這一條的證據。DDPO 的每座標 Adam 步長尚未實測，只有模擬值 0.26η（MR:160；R6）。FRS:421、CRR:184、CRR:1712 寫「否證」，本文依 CRR:71 與單 seed、舊 runtime 的限制改為「單 seed 反例」。`

**H2. [Check 1] The N1 "measured 4.1–10.0×" is not robust enough to support 「所以至少還缺一個因素」 as an established result.** Lines 47, 115 and 427 (Fig. 6).

NUM:49–58 (the source behind CRR:1470) shows how the measured ratios were built:
- **Bank.** The fixed bank has only 2 prompts × 4 clips (SDE states), and no CI is reported.
- **NFT side.** The s42 NFT value .0316 comes from rerun R03, not from 1686.
- **DDPO side.** Only two DDPO bank values exist: s42 formal .00289, and s43 .0034, which is the u600 run at its round 200. DDPO s44 has no bank value. 10.03 / 7.43 / 4.13 equal each NFT seed divided by the mean of those two DDPO values (.00315). So "三個 seed" are NFT seeds only; the DDPO side is not seed-paired.
- **R04.** DDPO s42 R04 (.0200) is excluded. With R04, the s42 ratio is about 1.6, which lies inside the model's range.

N1 is the draft's lead negative theory result (abstract (4), §2.4 in bold). The conclusion must carry this measurement uncertainty.

- **Add to the source table** (after line 16):
  `| NUM | ../expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md |`
- **Replace the last two sentences of line 47** (from 「我們也顯示」 to 「所以至少還缺一個因素。」) with:
  `我們也顯示：由串接的每座標 SNR、等向 Adam、LR 與線性化 KL 回復力構成的玩具模型，在任何非等向增益 γ 下最多給出 4.46 倍的 NFT／DDPO velocity 漂移比。〔MR:227–230；IRM:123–125〕 現有量測為 4.1–10.0 倍：三個 NFT seed 各除以兩個 DDPO run 的平均 .00315；固定 bank 只有 2 個 prompt × 4 個 clip，沒有 CI；排除 DDPO s42 R04（若用 R04 的 .020，s42 的比值約 1.6）。〔NUM:49–58〕 若補上量測不確定度後差距仍超過 4.46 倍，模型至少缺一個因素；在此之前這是假說。`
- **Replace the 「數字」 cell of N1 (line 115)** with:
  `γ = 1／10／100／∞ → 0.35／1.38／3.58／4.46。實測 r200 固定 bank（2 個 prompt × 4 個 clip、SDE 狀態，無 CI）：NFT s42（R03）.0316、s43 .0234、s44 .0130，各除以 DDPO s42 正式 .00289 與 s43（u600 run 的第 200 輪）.0034 的平均 → 10.03／7.43／4.13；DDPO s44 沒有 bank 值；排除 R04（.0200）〔NUM:49–58〕。模型只涵蓋 s44，而且需要 γ 約數百`
- **Append to the 「意義」 cell of N1:**
  `候選因素清單是研究議程，不是 MR 的結論；量測本身的不確定度（bank 大小、DDPO 只有 2 個 run、R04 例外）也是候選之一。`
- **Line 427, Fig. 6 cell:** append `；圖中標示 bank 大小、DDPO 分母來源與 R04 例外`.

### MEDIUM

**M1. [Check 1] E4 omits the only formal-test DDPO result.** Lines 207–211, and abstract (4) at line 47.
- B1 (test100, s42) has ΔCLAP −0.0179 [−0.0291, −0.0074]. The lower bound is below −0.01, so B1 is GQ FAIL. FAD and KL are n.s. (CRR:1168; FRS:203).
- E4 reports only D100 results. That leaves out the one test100 DDPO result, and it is negative.
- **Insert after line 211:**
  `  - **正式 test100（B1，s42，單 seed）：** ΔCLAP −0.0179 [−0.0291, −0.0074]（下界低於 −0.01 → GQ FAIL）、ΔFAD −0.05 [−0.29, +0.18]、ΔKL −0.016 [−0.101, +0.057]；centroid 2214 vs Base 2167（CRR:1168, 1207；FRS:203）。CLAP 與 M3 共用編碼器，但這是下降方向。`

**M2. [Check 2] The Rubric approximation is labelled 否證.** Line 330.
- The hypothesis tested in the table is 「Rubric 論文配方（近似版）可直接移植」, but the approximation is not the paper's recipe. It changes 4 knobs. It is misaligned with the paper on prompts per update (1 vs 8/48), LoRA (r8 vs r32/α64), EMA, clip length, RM and backbone (CRR:1891).
- CRR:1899 says explicitly that LOO 「不是論文的重現，也不是否證」. CRR:1959 says 「這些結果不能用來否定論文」.
- The draft's own rule (line 149) is to take the conservative label when sources conflict. FRS:411 says 否證, so the conflict is real and the conservative label applies.
- The collapse is large: ΔFAD +13.5, far beyond the 4.4 rerun range. So 「單 seed 反例」 is the right strength.
- **Replace line 330** with:
  `| Rubric 配方的 4 旋鈕近似臂（pooled advantage、LR 3e-4、c_ref 1e-3、39 timesteps）在 1.5 + M3 上不崩縮 | **單 seed 反例**（近似版；與論文在每更新 prompt 數、LoRA r32/α64、EMA、片長、RM、backbone 上未對齊，不能用來否定論文，CRR:1891, 1899, 1959） | ΔM3 −3.363、ΔFAD +13.511（遠大於重跑變異 4.4）、ΔCLAP −0.2322（COLLAPSE）；LOO 四臂（同為 s42）全部 DEGRADED | FAILED | 1 | CRR:1892, 1904–1907；FRS:411（FRS 寫「否證」，依 CRR:1899、1959 取保守） |`

**M3. [Check 2] DDPO β .02 s43 is mislabelled A(CLAP).** Lines 214 and 344.
- FRS:113 shows ddpo_b02_s43 with ΔKL-PaSST −0.183 [−0.291, −0.082]. That is a significant KL-PaSST improvement, so the PASS is layer **A** (KL-PaSST), not A(CLAP).
- Only s42 (ΔKL −0.030 [−0.115, +0.049]) is A(CLAP).
- The draft copies a source error: CRR:104 and FRS:338 both write 「靠 CLAP」.
- "Not replicated" still holds. The β .02 KL-PaSST deltas in the other seeds are −0.030 / +0.052 / +0.128 / +0.015.
- **Replace line 214** with:
  `  - β .02 五個 seed 中 2 個 PASS：s42 只靠 CLAP +0.0152 [+0.0037, +0.0271]（A(CLAP)）；s43 除了 CLAP +0.0247，KL-PaSST 也顯著改善 −0.183 [−0.291, −0.082]，屬單 seed 的 A（KL-PaSST）（FRS:112–113）。β .02 的 KL-PaSST 在其他 seed 為 −0.030／+0.052／+0.128／+0.015，不重現。來源 CRR:104 與 FRS:338 把兩者都寫成「靠 CLAP」，需更正。`
- **Replace line 344** with:
  `- 不能把 DDPO β .02 的 PASS 寫成可重現的 A：s42 是 A(CLAP)，s43 是單 seed 的 A（KL-PaSST），兩者都未複驗（FRS:112–113；CRR:104）。`

**M4. [Check 2] Low-pass rule CRR:92 is not applied to two PASS arms.** Lines 213 and 231.
- CRR:92 requires a low-pass flag whenever centroid falls ≥ 10 %, even with GQ PASS.
- DDPO β .04 s44 (PASS, A): centroid 1555 vs Base 1755, a drop of 200 Hz (−11 %) (FRS:85, 109; CRR:1717).
- v1 c = 1, s42 and s44 (both PASS): centroid −594 / −786 Hz, about 21 % / 27 % of v1 Base (CRR:103; v1 Base ≈ 2894 Hz per CRR:102).
- **Replace line 213** with:
  `  - β .04 五個 seed 中 2 個 PASS，靠 KL-PaSST −0.078／−0.096（A，各為單 seed）。**低通註記：** s44 的 centroid 1555 Hz，比同卡 Base 1755 Hz 低 200 Hz（−11 %），依 CRR:92 即使 GQ PASS 也須標示低通風險（FRS:85, 109；CRR:1717）。`
- **Replace line 231** with:
  `  - v1 c = 1：PASS／FAIL／PASS（CRR:1857）；centroid −594／−536／−786 Hz（約為 v1 Base 的 19–27 %，以 CRR:102 推算的 v1 Base ≈ 2894 Hz），PASS 的 s42／s44 依 CRR:92 須標示低通風險（CRR:103）。`

**M5. [Check 2] E8 upgrades a DESCRIPTIVE causal link to CONFIRMED.** Line 286.
- Line 286 says 「各列分別為 CONFIRMED」.
- For the M3 row, only the RM bias is CONFIRMED. 「NFT 經由低通偏好做 hacking」 is DESCRIPTIVE (CRR:1434, 1440).
- **Replace line 286** with:
  `- **標籤：** P1（響度）與 P2（取消淡出）為 CONFIRMED（FRS:190, 195）；M3 列中「M3 偏好低通」為 CONFIRMED，「NFT 經由低通偏好做 hacking」只有相關證據，為 DESCRIPTIVE（CRR:1434, 1440）。跨階段的「共同結構」是綜合敘述，屬 DESCRIPTIVE。`

**M6. [Check 2] The E10 heading asserts more than the evidence supports.** Lines 305 and 312.
- 「不是方向不同」 is MR:296's 【近似】 reading.
- RQEM:273–275 marks 「EMA 是過度保守還是延遲」 as 未檢驗. The parameter-space lag analysis (RQEM:277) has not been done.
- The trajectory model also under-fits u50: 4 of 9 runs fall below the band (N6).
- **Replace line 305** with:
  `#### E10　EMA 的閉式延遲與初值殘留可解釋 u50 位移比的大部分（近似）；「方向相同」尚未直接檢驗`
- **Append to line 312:**
  `「不是方向不同」是 MR:296 的【近似】讀法；參數空間的 lag 分析（RQEM:277）尚未做，軌跡模型在 u50 有 4/9 run 低於下緣（N6）。`

**M7. [Check 2] Candidate title 1 asserts "Quality Down" with no C-layer data.** Line 31.
- The draft's own P6(a) (line 385) says E2 must become 「指標分歧」 if listeners prefer NFT. The title presupposes the opposite outcome.
- Under CRR:75–82, 「品質」 must name the layer it refers to.
- **Replace line 31** with:
  `1. *Reward Up, Independent Metrics Down: An Evidence-Graded Study of Spectral Reward Hacking in DDPO and DiffusionNFT Fine-Tuning of Text-to-Music Diffusion Models*（真人 C 層結果出來前，標題不用 Quality 指稱感知品質；見 P6(a)）`

**M8. [Check 3] The T1/T6/N1 novelty row overstates what was measured.** Line 360.
- 「分開量測梯度、Adam 步長與 velocity 漂移」: Adam steps were measured only on the NFT side (A3, line 100). DDPO has only a simulated value (MR:160).
- The N1 comparison needs the caveat from H2.
- **Replace the 「本研究新增的部分」 cell of line 360** with:
  `文獻回顧把 clip 列為頭號候選（LIT:12），本研究證明在本專案的單一 inner epoch 實作下 clip 不可能作用（T1）；分開量測兩種方法的梯度範數與 Adam 實際步長（實際步長目前只有 NFT 實測，DDPO 只有模擬值，待 R6）；玩具模型的 4.46 倍上限 vs 小 bank（2 prompt × 4 clip、無 CI）上的 4.1–10.0 倍量測（N1，待補不確定度）`

**M9. [Check 4] PR2 / P1(a) can come out untestable, and its falsifier is weaker than its prediction.** Lines 133 and 380.
- **Which weights.** The primary result is EMA u200. EMA u100 ΔM3 was ≈ 0 (MR:298), so the premise 「ΔM3 > .1」 may never be met. The draft does not say which weights PR2 uses, or what follows if ΔM3 ≤ .1.
- **Range vs sign.** The prediction is a slope range of −400 to −750 with a slope difference ≤ 35 % (MR:412). The falsifier tests only the sign.
- **No test rule.** 「不降」 has no CI rule.
- **Replace the 「否證條件」 cell of line 133** with:
  `以 EMA u200（主結果）為準；EMA ΔM3 ≤ .1 時判「無法檢驗」，改以 raw u200 作次要檢驗並標明。R1 或 R2 在 ΔM3 > .1 時 Δcentroid 的 95 % CI 上界 ≥ 0 → 否證；斜率在 [−750, −400] 之外或與 R0 相差 > 35 % → 數值部分不成立`
- **Replace P1 (a) in line 380** with:
  `**(a)** 以 EMA u200 為準（EMA ΔM3 ≤ .1 時 PR2 判無法檢驗，改看 raw u200 並標明為次要）：R1 或 R2 在 ΔM3 > .1 時 Δcentroid 的 95 % CI 上界 ≥ 0 → PR2 否證，「ensemble 仍沿同一方向」的讀法推翻；斜率超出 [−750, −400] 或與 R0 相差 > 35 % → 降級為「同方向、幅度不同」（MR:412）。`

**M10. [Check 4] P1(b) promotes a B result to a 「正面結果」 and leaves the seed count ambiguous.** Line 380.
- B is "not worse", not "improved" (CRR:81, 93). 「論文頭條要改寫成正面結果」 contradicts that rule.
- 「GQ 為 PASS／NONINF」 does not say in how many seeds.
- **Replace P1 (b) in line 380** with:
  `**(b)** R1 EMA u200 在 test100 的 ΔM3 三個 seed 同號且 s42 CI 不含 0（P3E prereg §10），且三個 seed 的 GQ 都是 PASS 或 NONINF → E6 由 R 層升為 B，頭條寫成「reward 上升，三項獨立指標在預設界內不劣」，不寫「改善」；只有 GQ PASS 且該指標（FAD 或 KL-PaSST）三 seed 複驗時才升為 A，只靠 CLAP 的標 A(CLAP)。只達到 12/22 的「≥ 2/3 seed」報告規則時，寫明它不是預註冊（CRR:91）。`

**M11. [Check 4] The XM adjudication of N7 has no quantitative criterion in a matching unit.** Lines 121, 134 and 383.
- MR:157 says only 「若漂移約變為 3 倍，支持 KL 說；若仍小，支持 SNR 說」.
- The ×3 is a toy coherent displacement, while the real drift metric is a velocity MSE. The draft gives neither a threshold nor a unit.
- P4(a) uses the ΔM3 > +.05 rule from CRR:1971. That rule tests reward movement, not the drift the toy predicts.
- **Append to P4 (line 383)** as a new item:
  `**(d)** N7 的裁決量：對 XM DDPO 的 r200 checkpoint 在同一個固定 bank 上量 velocity MSE（不用訓練），與 formal DDPO 的 .0029–.0034 同單位比較；MR 的「相干漂移 ×3」是玩具中的位移，換到 MSE 需用 M4.3 的同一換算（含 γ）。門檻在讀取 XM 結果前寫定並 commit，例如 √(MSE_XM／MSE_formal) ≥ 2 → 支持「KL 為主」、≤ 1.3 → 支持「SNR 為主」、其間 → 無定論；ΔM3 依 CRR:1971 的 ±.05 規則另報。`
- **In line 121, 「意義」 cell:** replace 「由 XM DDPO（β = 9.03e-4）裁決」 with 「由 XM DDPO（β = 9.03e-4）的固定 bank 漂移裁決，門檻見 §5 P4(d)」.

**M12. [Check 5] Abstract (5) attributes the "measurable" effect to mean/min and leaves out the key null.** Line 49.
- CRR:66's measurable effect is mainly R0, the M3-only arm: the only GQ PASS is R0 EMA u50 s42.
- R1 and R2 are NONINF in all 3 seeds, and 「arms 之間沒有任何 replicated 差異」 (CRR:2026–2027).
- **Replace the first sentence of line 49** with:
  `> **(5) 多 RM 合成 reward。** 在 test100 上（三個 seed，50 次更新，EMA 主結果），只用 M3、取平均、取小三臂都貼近 Base：合併 ΔM3 +0.002 到 +0.004；唯一的 GQ PASS 是只用 M3 的 R0（s42，KL-PaSST −0.008），取平均與取小 3/3 為 NONINF，三臂之間沒有 replicated 差異。〔CRR:66, 218, 2026–2027〕`

**M13. [Check 5] E3 「c 控制移動量而不是方向」 contradicts N9 and carries no label.** Line 196.
- The evidence is only that the sign of Δcentroid is the same for every c. CRR:1545 labels this 「我的綜合，DESCRIPTIVE」.
- N9 (line 123, MR:198) says proportional scalar projections do not establish the same direction.
- **Replace line 196** with:
  `- **低通的符號不隨 c 改變**（DESCRIPTIVE，多數單 seed）：所有 c 下重心都下降，c = 3、600 輪仍為 −62／−70 Hz（CRR:1545–1547）。這只說明 centroid 的符號相同；「c 只控制移動量、不改變方向」不能由此推出（兩個純量投影成比例不代表參數或音訊空間中的方向相同，見 N9；MR:198）。`

**M14. [Check 5] Low-pass is presented as the only collapse mode.** Lines 35, 43 and 169 (E2), and §6.
- CRR:1667 (the author's reading): all three NFT LR 6e-4 seeds collapse. s43 has centroid +3512 Hz and abs M3 −5.18, so it collapses toward high frequencies, not low.
- Title 2, abstract (2) and E2 treat 低通塌縮 as the general failure mode, and the draft never mentions the high-frequency case.
- **Insert after line 185 (E2):**
  `- **崩縮不只一種：** NFT LR 6e-4 三個 seed 都崩縮，其中 s43 的 centroid +3512 Hz、abs M3 −5.18，是往高頻方向的崩縮（CRR:1667，作者讀法）。本文的「低通塌縮」只指官方預設 c_ref、LR 3e-4 的設定。`
- **Append to the line-35 note on title 2:**
  `；高 LR（6e-4）下也觀察到往高頻方向的崩縮（CRR:1667）。`

### LOW

**L1. [Check 1] E1's data level omits the S5 source.** Line 163.
- S5 is the 40-clip study10s A0 pool from the 1.5 SFT generator (CRR:866–869). It is neither D100 nor Phase 3.
- **Replace** 「D100 與 Phase 3 離線」 with 「D100（X05）、study10s 的 40 首 A0 器樂片段（S5，1.5 SFT 生成器）與 Phase 3 離線（Stage 0）」.

**L2. [Check 1] Abstract (3) does not say the c = 1 test result is single-seed, and omits the KL-PaSST failure.** Line 45.
- **Replace** 「c_ref = 1 在 test100 上 ΔFAD = +0.462 [+0.137, +0.727]，未通過預設的非劣界。」 with 「c_ref = 1 在 test100 上（單一 seed）ΔFAD = +0.462 [+0.137, +0.727]、KL-PaSST 上界 +0.073，兩者都未通過預設的非劣界。〔CRR:1539；FRS:6〕」.

**L3. [Check 2] T8 label drift.** Line 85.
- MR:192 labels this 【定理＋模擬】 and calls it a 「候選機制（玩具定理）」.
- **Replace** 「定理（候選機制）」 with 「定理＋模擬（玩具；候選機制）」.

**L4. [Check 2] The MC-dropout row hides its context.** Line 334.
- The evidence comes from the old RM and 10 prompts. CRR:1066 says 「M3 版本與真實訓練全部未做」.
- **Replace the row** with:
  `| 不確定性（MC-dropout）懲罰能抑制 hacking | **不支持**（舊 RM、10 題、未做 M3 版本與真實訓練） | MC-dropout 組內變異只有分數組內變異的 0.017 倍 | NO-EFFECT | — | CRR:1062, 1066；RQEM:247, 423 |`

**L5. [Check 2] The matched-LR 否證 should state why one seed suffices.** Line 331.
- **Replace** 「**否證**（s42）」 with 「**否證**（s42 單 seed；ΔFAD −11.3 大於同設定重跑變異 4.4，CRR:1311）」.

**L6. [Check 2] 「CONFIRMED（單 seed）」 conflicts with CRR:48's definition.** Line 183.
- CRR:48 defines CONFIRMED as 多 seed／多 run 一致.
- **Replace** with 「test100 退化：CONFIRMED（來源標籤；test100 只有 s42，「多 run 一致」來自 D100 的 3 seeds、6 runs 全部 GQ FAIL；CRR:48, 1154, 206；FRS:87–92）」.

**L7. [Check 3] The E6 novelty cell presents a weak and a pending item as contributions.** Line 362.
- **Replace** 「但在 policy 實際移動的鄰域內接近中立（A8）」 with 「但在 policy 實際移動的鄰域內可能接近中立（A8；單 seed VAL20，斜率比不確定度約 ±50 %）」.
- **Replace** 「P3E 的預註冊 3-seed test」 with 「P3E 的預註冊 3-seed test（待完成，§5 P1）」.

**L8. [Check 4] Several overturn conditions are not operational.** Lines 381–386.
- **P2(a):** use the three-level rule in V1CP:92: 「3/3 PASS → E5 延伸到正式測試；2/3 → 「部分確認」；0–1/3 → E5 降為只在開發集成立；只靠 A(CLAP) 的確認依 V1CP:94 標示」.
- **P2(c):** replace with 「V1E 依 V1E_PREREG §6 判定「Mean Ensemble 在 v1 上優於單 reward NFT」（E_s42 vs F_s42 在 FAD 或 KL-PaSST 達 A 層，且該指標三 seed 複驗）→ 削弱 E6 的「偏否」；只有 NONINF 時寫「不劣於單 reward NFT」，不改 E6」.
- **P4(c):** replace 「結果不同」 with 「REG (b) − (a) 或 (e) − (d) 的 ΔFAD 或 ΔM3 配對差 CI 不含 0（D100，同卡）」.
- **P5(b):** replace 「溫和範圍」 with 「在讀資料前寫定的溫和處理範圍（例如 LPF 截止 ≥ 6 kHz 或 centroid 降幅 ≤ 15 %）內，CE／PQ 的 z 變化 CI 下界 > 0」.
- **P5(c):** replace 「相關消失」 with 「以 BS.1770 響度為共變量的偏相關 CI 含 0」.
- **P7(b):** replace 「明顯改變結果」 with 「r32a64g 與同卡 r8 對照的 ΔFAD 配對差 CI 不含 0，或 GQ 類別改變」.

**L9. [Check 4] P1(c) leaves out PR1's stated assumption.** Line 380.
- MR:293: if the raw drift saturates under c_ref = 1, the ratio can leave the band for reasons the model ignores.
- **Append to (c):** 「（PR1 假設無回復力飽和；若 raw 漂移在 c_ref = 1 下飽和，超出帶寬不一定否證軌跡模型，MR:293）」.

**L10. [Check 5] Abstract (2) uses a "hacking" heading over test100 numbers that do not show a significant reward gain.** Line 43.
- **Append** after the test100 numbers: 「M3 點估計 −0.880 → −0.568，CI [−0.004, +0.640] 含 0〔FRS:292〕；開發集上 s43／s44 是 M3 顯著上升的 hacking，s42 是塌縮〔FRS:87–92〕。」

**L11. [Check 5] E2 ties the collapse regime to seed 42.** Line 180.
- The s42 reruns have ΔM3 +0.249 / +0.056 / −0.241, with every CI containing 0, and ΔFAD ≥ +6.9 in all of them (FRS:87–90, 302).
- **Replace** 「s42 為 M3 也下降的崩縮（ΔM3 −0.548、ΔFAD +11.306）」 with 「s42 的 1686 run 為 M3 也下降的崩縮（ΔM3 −0.548、ΔFAD +11.306）；同設定重跑的 ΔM3 為 +0.249／+0.056（5090）與 −0.241（5070 Ti），CI 都含 0，ΔFAD 都 ≥ +6.9（FRS:87–90, 302）。regime 不由 seed 決定」.

**L12. [Check 5] Appendix A item 2 does not handle all of CRR §15's 「已否證」 labels.** Line 445.
- CRR:2108 (#1), 2112 (#5) and 2115 (#8) are left out.
- **Append:** 「CRR:2108（#1「加大 c 即可優於 Base」已否證）本文依 CRR:1563 取 NO-EFFECT／不支持；CRR:2112（#5 DDPO LR）與 CRR:2115（#8 Rubric 近似）本文改為「單 seed 反例」（見 E4、§3.3）。」

**L13. [Check 5] Paper text refers to the user's instructions.** Line 111.
- **Replace** 「依使用者指示，它們本身就是實證研究的重要結果。」 with 「它們本身就是實證研究的重要結果。」

**L14. [Check 5] The E8 P1 example does not show reward going up.** Line 281.
- On test553 the trained RM falls (Δrm_ab −0.1071) (CRR:143).
- **Append** to that bullet: 「（test553 上訓練 RM 本身下降；這一列的證據是「無 KL 時沿響度方向漂移並崩潰」，不是 test 上 reward 上升）」.

**L15. [Check 1] P8's success criterion leaves out two of MR's conditions.** Line 387.
- MR:358–362 require 「同時成立」 for all its conditions, including ΔM3 ≥ .2 (MR:359) and centroid not below the D100 reference centroid (MR:361). The draft gives only the ΔFAD and CLAP conditions.
- **Replace** the success cell with: 「對同 seed、同時跑的 λ ≡ 0 control，以下同時成立：ΔM3 ≥ .2；在相同 ΔM3 下 ΔFAD 低 ≥ .35；CLAP 不低於 control −.01；centroid 不低於 D100 reference（MR:358–362）」.

**L16. [Check 2] N8 states as fact what a single seed only suggests.** Line 122.
- **Replace** 「raw 漂移確實超線性」 with 「與 raw 漂移超線性成長一致（單 seed VAL20；30 → 50 成長 38–75 %，MR:290）」.

**L17. [Check 3] The E1 novelty row turns D²-Align's hypothesis into a finding.** Line 358.
- LIT:100 says the D²-Align authors only *hypothesize* that the collapse comes from over-optimizing along the RM's bias direction.
- **Replace** 「影像中沿 RM 偏差方向崩潰（過曝）〔chen2026d2align, LIT:100〕」 with 「影像中的偏好模式崩潰（過曝），作者假設成因是沿 RM 偏差方向的過度最佳化〔chen2026d2align, LIT:100〕」.

**L18. [Check 5] E5 takes the "best" FAD and CLAP from two different models.** Line 234.
- FAD 7.74 comes from formal s43 (CLAP 0.1751; CRR:1854). CLAP 0.176 comes from c = 1 s44 (0.1758, FAD 7.88; FRS:139). The source (FRS:362, CRR:173) merges the two.
- **Replace** with 「v1 微調後最好的 FAD 是 7.74（formal s43），最好的 CLAP 是 0.176（c = 1 s44，FAD 7.88），兩者都仍不如未微調的 1.5 Base（6.70／0.232）（CRR:1854；FRS:139, 362）」.

---

## C. Summary for the author

- The numbers are transcribed carefully. Of about 150 citations checked, I found no wrong value. The problems are labels, framing and what is left out.
- Fix before publishing:
  1. **H1:** downgrade 「步長太小」否證 to a single-seed counterexample, and retitle E4.
  2. **H2:** state how the 4.1–10.0× drift ratios were measured (2-prompt bank, DDPO denominator from 2 runs, R04 excluded, no CI), and present 「缺一個因素」 as conditional.
- **Medium fixes:**
  - Rubric 否證 → 單 seed 反例.
  - Correct the β .02 s43 layer (A, not A(CLAP)). The source CRR:104 and FRS:338 need the same correction.
  - Apply the CRR:92 low-pass flag to DDPO β .04 s44 and v1 c = 1.
  - Make the PR2 / P1(b) / XM overturn rules testable.
  - Fix the attribution in abstract (5) and the "magnitude not direction" contradiction in E3.
  - Mention the high-frequency collapse mode (M14).

---

# Rev 2 (delta re-review of draft v2, 479 lines)

**Scope.**
- I re-read the full v2 draft.
- I checked every new V1C statement against `notes/v1c_result_20261222/V1C_TEST100_RESULT.md` (V1CR, 35 lines) and against `v1c_test100_stats_extract.json` (JSON, all 6 comparisons, every field the draft uses).
- I checked the newly cited V1CP:40–45 and 92–94, and V1EP:173–180. I also checked FRS:13 and 369, and CRR:203.
- Commit `7b1f731` exists in `expr4_phase3_wt` and contains the V1C folder. I only read the git log; nothing was changed.
- I did not edit the draft, and I did not touch the cluster or any repo.
- Line numbers below refer to the 479-line v2 draft.

## R1. Closure of the 34 Rev 1 issues: all 34 fixed

Every replacement is present, and the wording matches the proposed text or is a faithful extension of it. I found no fix applied incorrectly.

| Rev 1 | Status | Where in v2 |
|---|---|---|
| H1 step size 否證 → 單 seed 反例 | Fixed | 211, 226; rule added at 25 |
| H2 caveats on the N1 measurement | Fixed | 17 (NUM), 51, 63, 120, 224, 379, 447, A15 (478) |
| M1 B1 test100 DDPO | Fixed | 218; also in abstract 51 |
| M2 Rubric → 單 seed 反例 | Fixed | 347, A12 (475) |
| M3 β .02 s43 is layer A (KL-PaSST) | Fixed | 221, 362, A11 (474) |
| M4 CRR:92 low-pass flags | Fixed | 220, 238, A16 (479) |
| M5 E8 label | Fixed | 303 |
| M6 E10 heading and lag | Fixed | 322, 329, 451 |
| M7 title 1 | Fixed | 35 |
| M8 T1/T6/N1 novelty | Fixed | 379 |
| M9 PR2 / P1(a) | Fixed | 138, 399 |
| M10 P1(b) | Fixed | 399 |
| M11 XM adjudication of N7 | Fixed (see R4 for the leftover "例如") | 126, 139, 402 (P4(d)) |
| M12 abstract (5) | Fixed | 53 |
| M13 E3 magnitude vs direction | Fixed | 202, 446 |
| M14 high-frequency collapse | Fixed | 39, 192, 446 |
| L1 S5 data level | Fixed | 168 |
| L2 abstract (3) | Fixed | 49 |
| L3 T8 label | Fixed | 90 |
| L4 MC-dropout | Fixed | 351 |
| L5 matched-LR | Fixed | 348 |
| L6 CONFIRMED (single seed) | Fixed | 188 |
| L7 E6 novelty | Fixed | 381 |
| L8 operational conditions | Fixed (see R4 for P5(b) "例如") | 400, 402, 403, 405 |
| L9 P1(c) saturation | Fixed | 399 |
| L10 abstract (2) | Fixed | 47 |
| L11 regime vs seed | Fixed | 185 |
| L12 appendix A item 2 | Fixed | 465 |
| L13 「依使用者指示」 | Fixed | 116 |
| L14 E8 P1 example | Fixed | 298 |
| L15 P8 criteria | Fixed | 406 |
| L16 N8 | Fixed | 127 |
| L17 D²-Align | Fixed | 377 |
| L18 E5 best FAD/CLAP | Fixed | 249, A14 (477) |

## R2. The new V1C statements

**Verified correct.**
- All 6 rows of ΔM3, ΔCLAP (3 decimals), KL-PaSST upper bound, ΔFAD and Δcentroid in lines 240–241 match V1CR:13–18 and the JSON.
- The rolloff range 1950–2430 Hz matches JSON values of −1977 / −1954 / −2430.
- M3, CE and PQ have the same sign in every seed, and their CIs exclude 0 (JSON).
- The H1 and H2 rules match V1CP:44–45 and 92–93. The 0/3 + 0/3 count matches the JSON `replication.*.gq_pass = 0`.
- The c_ref = 1 FAD improvement in s42/s43 matches the JSON `improvement: true`.
- V1EP:173–180 and FRS:13, 369 support what the draft says about them.
- The draft correctly does not convert centroid drops into percentages (244), and it consistently says GQ FAIL ≠ "proved worse" (55, 242, 352, 364).

**V2-M1 (Medium). The stated reasons for GQ FAIL are incomplete, and they put the cause on the wrong criterion.** Lines 55, 241, 242, 245 and 352. The same error is in the source, V1CR:23 and V1CR:30.

From the JSON (`comparisons.*.clap.ci95`, `kl_passt.ci95`, `fad_delta.ci95`):

| | CLAP lower (≥ −0.01) | KL-PaSST upper (≤ +0.05) | FAD upper (≤ +0.50) | Fails on |
|---|---|---|---|---|
| F s42 | **−0.0117** | +0.048 | +0.35 | CLAP only |
| F s43 | **−0.0255** | **+0.088** | +0.41 | CLAP, KL |
| F s44 | **−0.0385** | **+0.098** | **+0.99** | CLAP, KL, FAD |
| S s42 | **−0.0116** | **+0.077** | −0.06 | CLAP, KL |
| S s43 | **−0.0104** | **+0.065** | −0.17 | CLAP, KL |
| S s44 | **−0.0131** | **+0.059** | +0.05 | CLAP, KL |

- **CLAP fails in all 6.** CLAP lower bound is the only criterion that fails in every comparison. F s42 fails on CLAP alone.
- **The c_ref = 1 sentence is wrong.** In abstract (6) and line 245, 「但 KL-PaSST 上界超標，GQ 仍為 FAIL」 omits that CLAP also fails in all three S seeds.
- **Rounding hides one failure.** At 3 decimals, line 241 prints S s43 as [−0.010, +0.022], which reads as passing.
- **FAD is missing from the reasons.** F s44's FAD upper bound (+0.99) is not mentioned anywhere.
- **Most CLAP misses are tiny.** Three of the six CLAP misses are by less than 0.002, and four are by less than 0.004. A reader needs this to understand how fragile the 0/6 is.

**Replacements:**
- **Line 55**, replace 「原因是 KL-PaSST 上界超過 +0.05 或 CLAP 下界低於 −0.01（GQ FAIL 表示不劣未被證明，不是證明變差）」 with:
  「6/6 的 CLAP 下界都低於 −0.01（其中 4 個只差不到 0.004）、5/6 的 KL-PaSST 上界超過 +0.05、原版 NFT s44 的 FAD 上界 +0.99 也超過 +0.50（GQ FAIL 表示不劣未被證明，不是證明變差）」.
- **Line 55**, replace 「c_ref = 1 在 s42／s43 的 FAD CI 整段小於 0，但 KL-PaSST 上界超標，GQ 仍為 FAIL。〔V1CR:16–17, 30〕」 with:
  「c_ref = 1 在 s42／s43 的 FAD CI 整段小於 0，但 CLAP 下界（−0.0116／−0.0104）與 KL-PaSST 上界（+0.077／+0.065）都超出非劣界，GQ 仍為 FAIL。〔V1CR:16–17；JSON comparisons.S_s42/S_s43〕」.
- **Line 240**, ΔCLAP → 「+0.0080 [−0.0117, +0.0267]／−0.0043 [−0.0255, +0.0160]／−0.0151 [−0.0385, +0.0077]」.
- **Line 241**, ΔCLAP → 「+0.0047 [−0.0116, +0.0204]／+0.0061 [−0.0104, +0.0219]／+0.0045 [−0.0131, +0.0222]」. Add 「（CLAP 下界需 4 位小數才看得出是否越界）」.
- **Line 242**, replace the reason sentence with:
  「GQ FAIL 的原因：CLAP 下界 6/6 低於 −0.01（原版 NFT s42 只因這一項失敗）、KL-PaSST 上界 5/6 超過 +0.05、原版 NFT s44 的 FAD 上界 +0.99 超過 +0.50（JSON comparisons.*）；它的意思是「不劣沒有被證明」，不是「證明變差」（V1CR:24）。」
- **Line 245**, replace 「但 KL-PaSST 上界超標」 with 「但 CLAP 下界（3/3 略低於 −0.01）與 KL-PaSST 上界（3/3 超過 +0.05）都超標」.
- **Line 352**, replace 「（KL-PaSST 上界 > +0.05 或 CLAP 下界 < −0.01）」 with 「（CLAP 下界 6/6 < −0.01、KL-PaSST 上界 5/6 > +0.05、原版 NFT s44 FAD 上界 +0.99 > +0.50）」.
- **Add appendix A item 17:**
  「17. **V1C 的 GQ FAIL 原因（來源更正）。** V1CR:23 與 V1CR:30 把失敗歸因於 KL-PaSST（c_ref = 1）或「KL 或 CLAP」，但 JSON 顯示 CLAP 下界在 6/6 都低於 −0.01，是唯一全數失敗的條件，原版 NFT s44 的 FAD 上界也超界。本文依 JSON 改寫，來源需同步更正。」

**V2-L1 (Low). The n differs by metric.** Line 239.
- 「n = 100 個 prompt」 holds for M3, CLAP, KL-PaSST and FAD. In the JSON, centroid and rolloff use n = 96–98 prompts.
- **Append:** 「（頻譜重心與 rolloff 為 96–98 個 prompt；JSON centroid_hz.n）」.

**V2-L2 (Low). N10 gives a 6/6 count after listing only the 3 original-recipe values.** Line 129.
- **Replace** 「正式 test100（V1C）上原版 NFT 為 −853／−823／−1041 Hz，6/6 CI 不含 0」 with 「正式 test100（V1C）上原版 NFT 為 −853／−823／−1041 Hz（3/3 CI 不含 0；c_ref = 1 的 −533／−488／−709 Hz 也 3/3）」.

**V2-L3 (Low). The claim that test100 was never used for v1 selection has no citation.** Line 423.
- 「V1C 用的 test100 從未參與 v1 的選擇」 is supported by V1CP:40–42 ("prompts that took no part in any v1 decision"), but the draft does not cite it.
- **Add** 「V1CP:40–42」 to the 出處 cell.

## R3. New overclaims

**V2-M2 (Medium). "Not confirmed" becomes "does not transfer" in three places.** Lines 382 (§4 E5 row), 418 (§6 title) and 365 (§3.4).
- What V1C actually shows is that the pre-registered H1 was not confirmed (V1CP:92). The non-inferiority bounds were missed, in four of six cases by CLAP margins under 0.004.
- No one tested the D100-vs-test100 difference in effect. Going from PASS on D100 to FAIL on test100 is not, by itself, a significant difference.
- D100 effects were also modest: ΔCLAP CIs included 0 in all seeds (CRR:102).
- 「開發集 → test 不轉移」 and 「開發集 A 不轉移到正式測試」 present an untested difference as a finding, and generalize from one recipe on one backbone. The explanation 「D100 曾用於 v1 的決策，開發集的 GQ 可能偏樂觀」 is a hypothesis.
- **Line 382**, replace 「預註冊的凍結 test100 確認測試顯示開發集的相對 A 未重現（0/6），v1 同樣變暗（V1CR:21–29）。這使 E5 從「v1 較耐受」變成「開發集 → test 不轉移」的負面證據」 with:
  「預註冊的凍結 test100 確認測試未能確認開發集的相對 A（0/6 GQ PASS；6 個 CLAP 下界中有 4 個只低於 −0.01 不到 0.004），v1 同樣變暗（V1CR:21–29）。這使 E5 從「v1 較耐受」降為「開發集的 A 未在正式測試上確認」；這是「未確認」，不是「test 上變差」，D100 與 test100 之間的效果差異也沒有檢定」.
- **Line 418**:
  - Title cell → 「**開發集 A 未必能在正式測試上確認**」.
  - Replace 「D100 曾用於 v1 的決策，開發集的 GQ 可能偏樂觀」 with 「D100 曾用於 v1 的決策（V1CP:40–42），開發集的 GQ 可能偏樂觀（假說；D100 與 test100 的效果差異沒有直接檢定，PASS → FAIL 本身不是顯著差異）」.
- **Line 365**, replace 「V1C 已經示範開發集 A 可以不轉移」 with 「V1C 已經示範開發集 A 可能無法在正式測試上確認」.

**V2-L4 (Low). 「v1 的獨立指標點估計沒有明顯變差」 needs one exception.** Lines 62 and 255 (copied from V1CR:29).
- For F s44, the CLAP point estimate is −0.0151, already beyond the −0.01 margin, and the FAD point estimate is +0.25.
- **Append to both lines:** 「（例外：原版 NFT s44 的 CLAP 點估計 −0.015 已超過 −0.01 的界、FAD 點估計 +0.25）」.

## R4. Overturn conditions: a leftover from Rev 1 wording

**V2-L5 (Low). The thresholds in P4(d) and P5(b) are still marked 「例如」, so they do not bind.** Lines 402 and 403.
- Both conditions say the thresholds are fixed before the data are read, then give them only as examples. My own Rev 1 replacement text (M11, L8) used 「例如」, so the leftover comes from my wording.
- A condition written as an example cannot falsify anything.
- **Fix:** delete 「例如」 and state the values as binding: √(MSE_XM／MSE_formal) ≥ 2 / ≤ 1.3 for P4(d); LPF cutoff ≥ 6 kHz or centroid drop ≤ 15 % for P5(b). Commit them before XM or C2–C5 results are synced into the notes. If XM has already finished on the cluster, record whether the thresholds were committed before anyone looked at the results.

## R5. Hygiene

**V2-L6 (Low). A cluster node label appears in the draft.** Line 239: 「同卡 ws3」.
- **Replace** with 「同一張卡」.
- V1CR:7 has the same label. The source note should be cleaned the same way before any public copy.
- Otherwise, a grep for home or shared paths, local user paths, app-data paths, `@`, emails, URLs, host or account names, person names and token or password strings found nothing.

## Rev 2 summary

- The fix pass is complete and accurate: 34/34.
- The V1C integration copies the numbers correctly and keeps GQ FAIL ≠ worse, but it has two problems that should be fixed before publishing:
  1. **V2-M1.** It blames GQ FAIL on KL-PaSST, when the JSON shows CLAP lower bound fails in 6/6, F s42 fails on CLAP alone, and F s44 also fails FAD.
  2. **V2-M2.** It turns "not confirmed" into "dev A does not transfer" in §4, §6 and §3.4.
- The six low-severity items are small edits.
