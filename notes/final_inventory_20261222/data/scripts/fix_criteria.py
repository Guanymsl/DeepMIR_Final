"""12/22 revision v2: three-layer success criteria (user directive item 6) + independent review fixes
(review_criteria/REVIEW_CRITERIA.md H1-H2, M1-M11, L1-L10). Run on the .bak_pre_criteria sources, then re-assemble."""
import shutil
import sys

for f in ('report_head.md', 'summary_head.md', 'summary_qa.md', 'master_tables.md'):
    shutil.copy(f + '.bak_pre_criteria', f)


def rep(path, pairs):
    s = open(path, encoding='utf8').read()
    for a, b in pairs:
        n = s.count(a)
        if n != 1:
            sys.exit(f'{path}: count={n} for: {a[:80]}')
        s = s.replace(a, b)
    open(path, 'w', encoding='utf8').write(s)
    print('ok', path, len(pairs))


CRITERIA = """### 0.5 成功標準修正(2026-12-22,優先於全文)

全文中的「成功」「正面」「改善」「最接近」「聽起來」「品質」等字眼，一律依本節的分層解讀。各層分開判定、分開報告，不能互相替代。

| 層 | 名稱 | 判定方式(對同一張卡、同一 backbone 的 Base,prompt 配對差) | 可以寫 | 不能寫 |
|---|---|---|---|---|
| — | **reward 上升**(不算成功層) | 被最佳化的分數上升：M3、z_AB(= (z_CE + z_PQ) / 2 再標準化，見 `p3_math.py`)、早期的 rm_ab / rm_dragon / AIME | 「reward 上升」「訓練 RM 分數上升」 | 品質提升、音質提升、更好聽 |
| A | **客觀指標改善** | GQ PASS:三個不劣界全部通過(CLAP 下界 ≥ −0.01、FAD 上界 ≤ +0.50、KL-PaSST 上界 ≤ +0.05),**且**至少一項顯著改善(CLAP 下界 > 0、FAD 上界 < 0 或 KL-PaSST 上界 < 0)。對 reward 含 M3 的臂，只靠 CLAP 達到的標為 **A(CLAP)**(規則 1) | 「〈指標名〉改善，其餘兩項在預設界內不劣」,寫明是哪一項 | 「人聽起來更好」 |
| B | **品質不劣** | 三個不劣界全部通過(GQ PASS 或 NONINF)。**NONINF = 不劣但沒有改善** | 「在 CLAP / FAD / KL-PaSST 上不劣(預設界內)」 | 「改善」「等價」「品質提升」 |
| C | **真人偏好** | 依各問卷事先登記的分析(pair1:`analyze_pairs.py`):聽者層級 Wilcoxon,Holm 校正 p < .05 才判方向；不顯著且聽者 95% CI 落在 0.5 ± 0.10 內判「差不多」;其餘「無定論」。未達 SAMPLE_MET(≥ 20 位納入聽者、每對 ≥ 60 題)一律標 PRELIMINARY | 「聽者偏好 / 差不多」 | 用 A 或 B 代替 C |

補充規則:
1. **獨立指標 = 與該臂訓練 reward 不共用模型的指標。**
   - FAD(VGGish)與 KL-PaSST(PaSST)和所有臂的 reward 都不共用模型。
   - CLAP 評估器(LAION-CLAP `music_audioset_epoch_15_esc_90.14.pt`)同時是 M3 的凍結輸入編碼器(第 3 部分已註明「CLAP 與 M3 共用 encoder」)。所以對 reward 含 M3 的臂,CLAP 只算**部分獨立**(同一表徵、不同讀出)。只靠 CLAP 達到的 A 標為 A(CLAP),證據強度低於 FAD / KL-PaSST 改善。
   - Audiobox 的 CE / PQ 在 P3E R1 / R2 / R3 的 reward 內(z_AB),對這些臂**不是**獨立指標;CU / PC 未被最佳化，但與 CE / PQ 同源。P1 的 rm_ab 和 Audiobox 共用 encoder。對只用 M3 的臂,Audiobox 未被最佳化，但仍是學習式預測器，不能代替真人。
   - MuQ 多樣性與頻譜(centroid / rolloff)是監測量，不進 GQ。
2. **資料級分開。** 開發集(D100)、驗證集(VAL20)、正式測試(test100)、真人各自成立，不能把開發集的 A 寫成正式結果。VAL20 的 FAD 只有 19 個 prompt、沒有 CI,所以 VAL20 上無法判定 B。
3. **複驗(P3E prereg §10):**三個 seed 同號，且 s42 的 CI 不含 0。所有 CI 都只含 prompt 變異，不含訓練 seed 變異。計畫中「≥ 2/3 seed」的成立門檻是 12/22 在 test 解封前寫定的**報告規則，不是預註冊的一部分**(`RESEARCH_CONVERGENCE_PLAN.md` §1)。
4. **低通監測。** centroid / rolloff 對 Base 下降 < 5 %:不註記;5–10 %:註記數值;≥ 10 %:即使 GQ PASS 也要在結果旁標示低通風險。
5. **「成功」的強度排序:**C(真人偏好)> A(FAD / KL-PaSST)且複驗 > A 單 seed > A(CLAP)> B(只有不劣)> 只有 reward 上升。只有 reward 上升或只有 B 的結果，不得寫成「改善」。沒有 reward 移動時，到達 B 本身沒有資訊量：例如正式測試上 Phase 3 其餘 u50 checkpoint 多為 NONINF,但 reward 幾乎沒動。

**依此分層，第 0–5 部分的主要結果改讀為:**

| 結果(原文標籤) | 資料級 | reward 上升 | A 客觀指標改善 | B 品質不劣 | C 真人 | 備註 |
|---|---|---|---|---|---|---|
| P1 DDPO 加 KL(§4「成功」) | test553 | 是(Δrm_ab +0.0524 [+0.0448, +0.0596],6/6) | 未做 GQ;只有非獨立(Audiobox 與 rm_ab 同 encoder)或部分獨立的指標 | 未做 GQ | 無 | |
| P1 Local Credit 優於 DDPO(§4「成功」) | test553 | 是(訓練 RM,Holm p .038) | 未做 GQ | 未做 GQ | 無 | |
| P2 均勻信用 A3 優於 base(§4「成功」) | 開發 | 是(+0.2464,7/7) | 未做 GQ(PQ +0.17 / +0.13 只是學習式預測器) | 未做 GQ | 無 | |
| v1 原版 NFT 對 v1 Base(§4「成功(相對)」) | 開發 D100 | 是(ΔM3 +0.748 / +0.880 / +1.059) | **是，3/3 seed GQ PASS**。改善來自 FAD(上界 −0.070 / −0.424 / −0.073)與 s42 / s44 的 KL-PaSST;ΔCLAP 的 CI 三個 seed 都含 0 | 是 | 無 | **低通警示：**centroid −937 / −883 / −1108 Hz,約為 v1 Base 的 30–38 %(v1 Base ≈ 1755 + 1139 Hz,由 1.5 Base 絕對值加配對差推算);正式測試待 V1C(§0.6) |
| v1 NFT c=1 對 v1 Base | 開發 D100 | 是(+0.447 / +0.520 / +0.699) | 2/3 GQ PASS;s43 FAIL(ΔCLAP 下界 −0.0118 < −0.01,且 ΔKL 上界 +0.074 > +0.05) | 2/3 | 無 | centroid −594 / −536 / −786 Hz |
| DDPO β .04 s43 / s44、β .02 s42 / s43(§4「小幅成功」) | 開發 D100 | 小(ΔM3 ≤ +0.141) | 4 臂 PASS:β .04 靠 KL-PaSST(−0.078 / −0.096);β .02 靠 CLAP(+0.0152 / +0.0247),屬 **A(CLAP)**。同 β 的其他 seed 沒有 PASS → **未複驗** | 同左 4 臂 | 無 | |
| R0 EMA u50 s42(Phase 3) | 正式測試 | 可忽略(ΔM3 +0.005) | GQ PASS(KL-PaSST −0.008 [−0.015, −0.001]),量級可忽略 | 是 | 無 | 正式測試上唯一的 A |
| NFT c=1(B3)(§4「最接近」) | 正式測試 | 是(M3 +0.21) | 否:GQ FAIL(FAD +0.46 [+0.14, +0.73] 上界超過 +0.5;KL-PaSST 上界 +0.073 也超過 +0.05) | 否 | 無 | 只到 reward 層 |
| P3E R1 raw u100 s42 | 驗證 VAL20 | 是(ΔM3 +0.098 [+0.041, +0.166]) | 未判定(ΔCLAP +0.008 [−0.004, +0.020] 含 0;PQ 在 reward 內，不算) | **未證明**(ΔKL 上界超過 +0.05;FAD 無 CI) | 無 | |

結論：截至本版，**沒有任何結果到達 C**。
- 到達 A 且三個 seed 一致的只有 v1 原版 NFT,而且只在開發集，並伴隨強烈低通。
- 正式測試上到達 A 的只有 R0 EMA u50 s42,量級可忽略。

### 0.6 12/22 起的收斂決定(使用者指示)

- 不新增 R1 s45 / s46。P3E R0–R3 × 3 seeds × u200 照預註冊完成,EMA 為主結果、raw 為次要結果。test 結果不用來挑 checkpoint 或加 seed。
- **V1C:v1 已完成 NFT checkpoint 的獨立確認測試。**
  - 在凍結的 test100(從未參與任何 v1 的選擇)上評估 v1 Base、v1 NFT formal s42–s44、v1 NFT c=1 s42–s44(r200,不重訓)。
  - 在第三張 GPU(RTX 5070 Ti,ws3)上同卡生成。
  - 判定規則、seed、卡別與備援寫在 `expr4/phase3/docs/V1C_PREREG.md`,在任何 V1C job 提交之前 commit。
- 保留已部署的 v1 DDPO、XM、Rubric / LoRA 容量實驗與其 gate。不再新增 AR、RSF、RSL 等延伸方向或新的 hyperparameter sweep。已排入但尚未開始的 RSF s44 與 RSL 是否取消，列為待決事項，預設不變更排程(`RESEARCH_CONVERGENCE_PLAN.md` §6)。
- 盲聽音檔優先重用既有檔案(12 個公開 D100 prompt;見 `RESEARCH_CONVERGENCE_PLAN.md` §4)。

"""

rep('report_head.md', [
    ("4. **ACE-Step v1 對原版 NFT 配方較耐受，但絕對品質不如 1.5 Base。**",
     "4. **ACE-Step v1 對原版 NFT 配方較耐受(開發集 D100、相對 v1 Base 的 A 層，伴隨強烈低通；正式測試待 V1C),但絕對 FAD / CLAP 不如 1.5 Base。**"),
    ("5. **最後的正面候選是 Phase 3 延長(P3E)的合成 reward(M3 + Audiobox)。**",
     "5. **最後的主候選是 Phase 3 延長(P3E)的合成 reward(M3 + Audiobox)。目前只有驗證集上「reward 上升」的證據；客觀指標不劣尚未證明，沒有真人資料。**"),
    ("   - 三個 seed 的 test100(u200 的 EMA 主結果與 raw 次要結果)點估計在 12/23 02:02(台灣)出齊。",
     "   - 三個 seed 的 test100(u200 的 EMA 主結果與 raw 次要結果)點估計在 12/23 00:41(台灣)出齊(12/22 08:31 快照;樂觀 12/22 21:27、保守 12/23 09:24)。"),
    ("**標籤規則:** 「否證」只用在有反向證據的情況(例如提高 LR 反而崩縮);「不支持」用在沒有找到效果的 null 結果;「未檢驗」用在還沒有直接實驗的情況。\n",
     "**標籤規則:** 「否證」只用在有反向證據的情況(例如提高 LR 反而崩縮);「不支持」用在沒有找到效果的 null 結果;「未檢驗」用在還沒有直接實驗的情況。\n\n" + CRITERIA),
    ("- 「reward 上升」從來不是充分的成功證據。在每一個階段，都需要獨立指標(PQ / CLAP / FAD / KL-PaSST / MuQ 多樣性 / 頻譜)才能分辨真改善與 hacking。",
     "- 「reward 上升」從來不是充分的成功證據。在每一個階段，都需要獨立指標(FAD / KL-PaSST;CLAP 對含 M3 的臂只算部分獨立；加上 MuQ 多樣性與頻譜監測)才能分辨真改善與 hacking。Audiobox PQ 只有在不屬於該臂 reward 時才算未被最佳化(P3E R1–R3 的 reward 含 CE 與 PQ);分層規則見 §0.5。"),
    ("c = 1 的 test100 FAIL(FAD 上界 .727) | 有支持(劑量);「只加大 c 就能優於 Base」不支持(沒有 NFT 臂 PASS) |",
     "c = 1 的 test100 FAIL(FAD 上界 .727,KL-PaSST 上界 .073) | 有支持(劑量);「只加大 c 就能優於 Base」不支持(Phase 2 D100 上沒有 NFT 臂 PASS) |"),
    ("## 4. 成功、失敗、無效與未完成總表\n",
     "## 4. 成功、失敗、無效與未完成總表\n\n> 本表「成功」欄沿用盤點原文。依 §0.5:P1 / P2 的「成功」只到 reward 層級;v1 與 DDPO 的 GQ PASS 只到開發集的 A 層(DDPO β .02 是 A(CLAP));沒有任何一列到達真人層。\n"),
    ("| 成功(相對) | v1 原版 NFT 對 v1 Base | 3/3 GQ PASS | CONFIRMED(相對);絕對品質仍較差 |",
     "| 成功(相對) | v1 原版 NFT 對 v1 Base | 3/3 GQ PASS(改善來自 FAD / KL-PaSST;centroid 下降約 30–38 %) | CONFIRMED(相對，開發集);絕對 FAD / CLAP 仍較差;正式測試待 V1C |"),
    ("| 最接近 | NFT c=1(B3)在 test100 | M3 +0.21、PQ +0.13、CE +0.28,但 FAD +0.46(GQ FAIL) | DESCRIPTIVE(單 seed test,prompt CI) |",
     "| reward 上升最大(GQ FAIL) | NFT c=1(B3)在 test100 | M3 +0.21、PQ +0.13、CE +0.28,但 FAD +0.46(上界 .727)、KL-PaSST 上界 .073(GQ FAIL) | DESCRIPTIVE(單 seed test,prompt CI);只到 reward 層 |"),
    ("| **未完成** | P3E(S4 / S5 / test100,R0–R3 × 3 seeds) | 點估計 12/23 02:02 | PENDING |",
     "| **未完成** | P3E(S4 / S5 / test100,R0–R3 × 3 seeds) | 點估計 12/23 00:41(12/22 08:31 快照) | PENDING |"),
])

rep('summary_head.md', [
    ("2. **鎖定測試集上最接近正面的是 NFT c_ref = 1(B3)。** 相對 Base:M3 +0.21、CE +0.28、PQ +0.13、CLAP +0.007,但 FAD 差 +0.46,KL 差 +0.02。",
     "2. **鎖定測試集上 reward 增幅最大的是 NFT c_ref = 1(B3),但它只到 reward 層：GQ FAIL(FAD +0.46 [+0.14, +0.73] 與 KL-PaSST 上界 +0.073 都超界)。** 相對 Base:M3 +0.21、CE +0.28、PQ +0.13、CLAP +0.007、KL +0.02。正式測試上唯一 GQ PASS 的是 R0 EMA u50 s42(KL-PaSST −0.008 [−0.015, −0.001]),量級可忽略。"),
    ("s43/s44 與 test100 的點估計在 12/23 02:02(台灣)全部出來。",
     "s43/s44 與 test100 的點估計在 12/23 00:41(台灣)全部出來(12/22 08:31 快照;樂觀 12/22 21:27、保守 12/23 09:24)。"),
    ("4. **原版 DiffusionNFT 聽起來比 Base 差，是 reward hacking 加上低通塌縮。**",
     "4. **原版 DiffusionNFT 在 test100 的 CLAP、FAD、KL-PaSST 上都顯著比 Base 差，型態是 reward hacking 加上低通塌縮。**「聽起來較差」只是研究端的非盲聽觀察，沒有真人資料支持。"),
    ("5. **DDPO 和 Base 聽起來差不多，是因為在 800 個 rollouts 內它移動得少。**",
     "5. **DDPO 在自動指標上接近 Base,是因為在 800 個 rollouts 內它移動得少。**"),
    ("6. **ACE-Step v1 對原版 NFT 配方比 1.5 耐受**(相對自己的 Base,3/3 seed GQ PASS),",
     "6. **ACE-Step v1 對原版 NFT 配方比 1.5 耐受**(相對自己的 Base,3/3 seed GQ PASS;開發集 D100、A 層，伴隨 centroid 下降約 30–38 % 的低通警示；正式測試待 V1C),"),
    ("- CI 是 prompt 配對 bootstrap,**不含訓練 seed 變異**。\n",
     "- CI 是 prompt 配對 bootstrap,**不含訓練 seed 變異**。\n\n"
     "**成功標準(三層，12/22 修正;完整定義與逐項改讀在 `COMPLETE_RESEARCH_REPORT.md` §0.5):**\n"
     "- **reward 上升不是成功。** M3、z_AB(Audiobox CE + PQ)、早期 rm_ab 等被最佳化的分數上升，只能寫「reward 上升」,不能寫成品質或音質提升。\n"
     "- **A 客觀指標改善 = GQ PASS**(不劣三界全過，且 CLAP / FAD / KL-PaSST 至少一項顯著改善)。CLAP 和 M3 共用編碼器，只靠 CLAP 的標 A(CLAP)。\n"
     "- **B 品質不劣 = 三界全過(PASS 或 NONINF)。NONINF 不等於改善。**\n"
     "- **C 真人偏好**:只有事先登記的盲聽分析(Holm 校正 p < .05)能支持「聽起來更好」。目前沒有任何結果到達 C。\n"
     "- 獨立指標必須不和該臂的 reward 共用模型:FAD 與 KL-PaSST 對所有臂獨立;P3E R1 / R2 / R3 的 reward 含 CE 與 PQ,對它們 PQ 不是獨立證據。\n"
     "- 下文 Q1 / Q2 沿用組員原題的「聽起來」,但只回答自動指標上的差異。\n"),
    ("3. **目前最有希望的是 Phase 3 延長(P3E)的合成 reward(R1 = M3 與 Audiobox 平均、R2 = 取小)。**",
     "3. **目前的主候選是 Phase 3 延長(P3E)的合成 reward(R1 = M3 與 Audiobox 平均、R2 = 取小);證據只到「驗證集 reward 上升」,B(不劣)尚未證明。**"),
])

rep('summary_qa.md', [
    ("**沒有任何 NFT 臂達到 PASS。**", "**Phase 2 D100 上沒有任何 NFT 臂達到 PASS。**"),
    ("### Q1 為什麼 DiffusionNFT 聽起來比 Base 差?\n",
     "### Q1 為什麼 DiffusionNFT 聽起來比 Base 差?\n\n> 本節只回答自動指標上的差異；聽感未經盲聽驗證(§0 C 層)。\n"),
    ("### Q2 為什麼 DDPO 聽起來和 Base 差不多?\n",
     "### Q2 為什麼 DDPO 聽起來和 Base 差不多?\n\n> 本節只回答自動指標上的差異；聽感未經盲聽驗證(§0 C 層)。\n"),
    ("**回答：相對自己的 Base:是;絕對品質：否。**",
     "**回答：相對自己的 Base,在開發集上是(A 層，伴隨強烈低通；正式測試待 V1C);絕對 FAD / CLAP:否。**"),
    ("- 如果目標是「對自己的 Base 有可重現的正面效果」,v1 + 原版 NFT 是目前唯一 3/3 seed GQ PASS 的組合。",
     "- 如果目標是「對自己的 Base 有可重現的正面效果」,v1 + 原版 NFT 是目前唯一 3/3 seed GQ PASS 的組合(A 層，只限開發集;正式測試由 V1C 在凍結的 test100 上確認;沒有真人資料)。"),
    ("- 如果目標是「產出聽起來最好的音樂」,1.5 Base 仍是較高的起點。",
     "- 如果目標是「自動指標上絕對最好的輸出」,1.5 Base 仍是較高的起點(聽感未經盲聽驗證)。"),
    ("但 CLAP(+0.008 / +0.010)、PQ(+0.087 / +0.069)點估計較好，centroid 下降較少(1588 / 1603 Hz)。",
     "CLAP 點估計 +0.008 / +0.010(部分獨立，CI 含 0),PQ +0.087 / +0.069(在 R1 / R2 的 reward 內，不算獨立證據),centroid 下降較少(1588 / 1603 Hz)。"),
    ("| 只增加參考強度就能得到 GQ PASS 的 1.5 + NFT | **不支持** | 沒有任何 NFT 臂達到 PASS;",
     "| 只增加參考強度就能得到 GQ PASS 的 1.5 + NFT | **不支持** | Phase 2 D100 上沒有任何 NFT 臂達到 PASS;"),
    ("- 以 FAD、CLAP、KL-PaSST 的 GQ 加真人偏好作為成功標準，不以 M3 本身作為成功標準。",
     "- 成功標準分三層(`COMPLETE_RESEARCH_REPORT.md` §0.5):A 客觀指標改善(GQ PASS;只靠 CLAP 的標 A(CLAP))、B 品質不劣(PASS 或 NONINF;NONINF 不等於改善)、C 真人偏好。M3 或 z_AB 上升本身不是成功。"),
    ("| 唯一的正面候選；預註冊的 test100 與 3 seed 複驗都在這裡 |",
     "| 唯一預註冊的主候選(目前只有 reward 層證據);預註冊的 test100 與 3 seed 複驗都在這裡 |"),
    ("| 2 | **真人盲聽**:P3E 最佳臂 vs Base、B3 vs Base |",
     "| 2 | **真人盲聽**:P3E R1 EMA u200(頭條在 test 解封前已固定)vs 同卡 Base、B3 vs Base |"),
    ("若要讓 1–2 更早完成，需要使用者決定是否暫停或調後 5–7(見 `RESEARCH_CONVERGENCE_PLAN.md`)。",
     "12/22 的收斂決定已取代這段建議，見 `RESEARCH_CONVERGENCE_PLAN.md` §0 與 §6。"),
])

rep('master_tables.md', [
    ("M3/CE/PQ 是訓練用或相關 reward;CLAP/FAD/KL-PaSST 是獨立品質指標。",
     "M3/CE/PQ 是訓練用或相關 reward;FAD/KL-PaSST 是獨立指標;CLAP 和 M3 共用編碼器，只算部分獨立(`COMPLETE_RESEARCH_REPORT.md` §0.5)。"),
])
