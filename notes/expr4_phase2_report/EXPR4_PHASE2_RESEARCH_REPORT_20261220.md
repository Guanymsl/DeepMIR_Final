# Expr4 Phase 2 研究報告:DDPO 與 DiffusionNFT 在 ACE-Step 上的偏好微調(12/15–12/20)

> **如果你還沒完成線上盲聽，請先完成再閱讀本報告。** 第 4、5、7、8 章與附錄 A 含有能辨認方法的聲學特徵(例如頻譜、亮度)，先讀會影響你的盲聽判斷。

**版本：進度版(2026-12-20 晚；23:37 更新加入 AR dual/prop 與 Rubric LOO 第一臂)。** 正式凍結版預計 2026-12-21 18:00(台灣)產出。本版不等待所有 GPU 實驗完成；未完成的項目一律標 **PENDING**,不當成結果。

**讀者：** Team AMBA 組員。**撰寫：** Claude(研究主執行對話)，數字取自 repo 內的預註冊、結果文件，以及叢集自動報告管線 12/20 13:31Z 與 15:21Z 的輸出(圖表素材是 15:21Z 版)。

**閱讀指引。**
- 第 1 章是兩頁以內的摘要。
- 第 2–8 章是原始 Expr4 與主結果，第 9–20 章是 Phase 2 各研究方向，第 21–26 章是對照、審查與稽核，第 27–28 章是結論與待解問題。
- 附錄 A 回答組員的盲聽疑問，附錄 B 是實驗狀態與 GPU 排程，附錄 C 是重現方式，附錄 D 是 GitHub 檔案位置。

**統計與術語(全文通用)。**
- **D100:** 100 個 dev prompt,每個 prompt 一段，CFG 1、50 步。最終 test set 沒有用來調參。
- **Δ:** 該設定減去**同一張 GPU** 上的 Base。95% CI 是 prompt-paired bootstrap(4,000 次；FAD 1,000 次)，**不包含訓練 seed 的變異**。同設定重跑的 FAD 可以差到約 4.4(第 10 章)。
- **GQ(品質門檻，預註冊):** 相對同卡 Base,CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05,另需至少一項獨立改善(CLAP 下界 > 0、FAD 上界 < 0 或 KL 上界 < 0)。
  - 只滿足前三項而沒有改善，記為 NONINF(非劣)。
  - FAD 上界 +.51 仍是 FAIL,門檻不放寬。
- **M3:** 課程提供的 reward model,是訓練目標。CLAP、FAD、KL-PaSST 是獨立的品質指標。
- **證據等級：** CONFIRMED(預註冊判定，或多 seed 一致)、DESCRIPTIVE(單一 seed 或事後分析)、HYPOTHESIS(推測)、PENDING(未完成)。
- **實驗狀態：** 已完成 / 執行中 / 待審查 / PENDING / FAIL(正式失敗，保留紀錄)。


## 目錄

- 1\. Executive Summary
- 2\. 原始 Expr4 的研究問題及實驗設計
- 3\. DDPO 與 DiffusionNFT 的原理及 loss function 差異
- 4\. ACE-Step Base、DDPO、Original NFT 的主要結果
- 5\. M3 reward 與 CLAP、FAD、KL-PaSST 的不一致
- 6\. Reward hacking 與 optimization collapse 的區別
- 7\. X05 音量及低通濾波對照
- 8\. X06 reward-matched comparison
- 9\. 跨 GPU 重現結果（RTX 5090 vs RTX 5070 Ti）
- 10\. 同設定 rerun 的 training variability
- 11\. Q4 Learning Rate × Reference 實驗
- 12\. NFT B3 gradient decomposition
- 13\. DDPO symmetric B3
- 14\. Gaussian transition KL 與 velocity reference MSE 的數學關係
- 15\. Matched learning rate
- 16\. Fixed-reference c=1、c=3
- 17\. Adaptive Reference:PI、multiplicative(dual)、proportional
- 18\. Adaptive Reference drift-target dose 與 controller oscillation
- 19\. Timestep stratification
- 20\. Reward correction offline test
- 21\. Official DiffusionNFT alignment
- 22\. Rubric-approximate 失敗原因及限制
- 23\. 嘉元 branch 的完整審查及待修正項目
- 24\. ACE-Step v1 vs v1.5
- 25\. 盲聽音訊 integrity audit 摘要
- 26\. Reference deviation 數值異常與 gradient linearity failure
- 27\. 目前研究結論
- 28\. 尚未解決的問題及後續實驗
- 附錄 A:組員盲聽疑問說明(「有幾段音樂非常相似」)
- 附錄 B:實驗狀態與 GPU 排程(2026-12-20 15:37Z = 23:37 台灣時間)
- 附錄 C:重現方式
- 附錄 D:GitHub 上的檔案位置(branch `codex/expr4-phase2`)


## 1. Executive Summary

**研究問題。**
- 用課程 reward model M3 對 ACE-Step 1.5 Base 做偏好微調(LoRA)時，比較 DDPO 與 DiffusionNFT:
  - 誰能提升 M3?
  - 提升時是否犧牲獨立的品質指標(CLAP、FAD、KL-PaSST)?
- 原始 Expr4 發現 NFT 品質明顯退化，DDPO 幾乎不動。Phase 2(12/15–12/20)要回答：
  1. 退化的原因是什麼?
  2. 能不能在不犧牲品質的前提下拿到 reward?

**主要發現(依證據強度排列)。**

1. **在 200 輪內，原始 NFT 的退化需要「高學習率 × 弱 reference」同時成立(CONFIRMED,3 seeds,預註冊 Q4)。**
   - 這是 LR 1e-4 × reference 係數 c 1e-4 的 2×2 交互作用。FAD 的交互作用項在 s42/s43/s44 分別是 +10.8 [+8.2, +13.0]、+4.4 [+3.1, +5.5]、+2.9 [+1.8, +4.0],三個 CI 都不含 0。
   - 只降低 LR(4e-5)或只加強 reference(c=1),FAD 變化都在 −.22 至 +.46 之間(第 11 章)。
2. **同樣是退化，不同 seed 的型態不同(DESCRIPTIVE;分類準則是本報告事後訂的操作定義)。**
   - s43/s44 是 reward hacking:M3 +1.17/+1.09,FAD +4.6/+2.7。
   - s42 的 7 次同設定重跑品質都明顯退化(ΔFAD ≥ +6.6),但 M3 沒有顯著上升(−.55 至 +.25,其中 2 次顯著下降)，依第 6 章準則歸為 optimization collapse。
   - 所以**不能把所有問題都歸因於 M3**:collapse 時 M3 本身沒有上升，而且 Q4 顯示最佳化設定(LR × reference)是必要條件之一。collapse 在沒有 M3 偏差時是否也會發生，還沒用其他 reward 檢驗(HYPOTHESIS,第 6 章)。
3. **M3 有可以被利用的偏差(CONFIRMED,對照實驗)。**
   - 4 kHz 低通(響度補回)讓生成音訊的 M3 上升，幅度明顯大於對真實音樂做同樣處理(來源交互 +.304 [+.217, +.397]);CLAP 的交互方向相反(−.056 [−.081, −.031])。響度、RMS、增益都已排除(X05,68 題不重疊複驗，第 7 章)。
   - 用 M3 從 32 個樣本中挑最好的，Base 的 M3 從 −.82 升到 .24,CLAP 幾乎不變(X06,第 8 章，DESCRIPTIVE)。
   - 換句話說，M3 和品質指標並不總是一致，但 M3 也不是只會被欺騙(第 5 章)。
4. **DDPO 在 200 輪內穩定但幅度小，延長訓練也會退化。**
   - 全部 Phase 2 設定中，只有 4 個 DDPO 臂通過品質門檻 GQ:β=.04 s43/s44、β=.02 s42/s43,M3 變化 +.02 至 +.14(s44 β=.04 不顯著)。其餘 DDPO 臂多半因為 CLAP 下界或 KL 未達門檻而 FAIL。
   - 同樣的 β=.04 延長到 600 輪後,s43/s44 的 FAD 是 +3.36/+1.16、CLAP −.057/−.054,GQ FAIL。所以「DDPO 不會退化」只在 200 輪內成立。
   - 對稱 B3 顯示，在量測的 checkpoint 上,DDPO 的 KL 項確實在一步更新中把模型往 reference 拉回，但只讓位移改變約 1–1.5%;正式 NFT 的 reference 項在一步更新中可以忽略(DESCRIPTIVE,第 12–13 章)。
5. **強 reference 在 200 輪內避免了大幅退化，但沒有任何 NFT 設定通過 GQ(DESCRIPTIVE)。**
   - c=1(200 輪，3 seeds × 2 GPU 方向一致):M3 +.14 至 +.30,FAD −.22 至 +.46,FAD 上界常常超過 +.50。
   - c=1 延長到 600 輪仍會退化(ΔFAD +.86 [+.35, +1.28],FAIL),所以強 reference 只是延緩退化(第 16 章)。
   - c=3(600 輪，只有 s42):比 c=1 少了約 .20 的 M3,換到約 .51 的 FAD 改善。5090 上 FAD 上界 +.541,依規則仍是 FAIL。
6. **Adaptive Reference 沒有穩定優於 fixed c=1(DESCRIPTIVE)。**
   - PI 控制器在 s42 幾乎把模型留在 Base(ΔM3 +.03)。在 s43/s44,M3 +.47–.48,但 FAD 比 c=1 差：s43 +.57 [+.18, +.93];s44 +.39,CI 含 0。
   - 描述上(DESCRIPTIVE;dual 與 prop 起始 c 不同):相對 c=1,dual 在三個 seed 都少拿 M3(−.11 至 −.20),prop 在兩個 seed 多拿 M3(+.20–.25)但 FAD 較差(+.71)。沒有任何控制器通過 GQ。
   - 控制器有明顯震盪：c 的 max/min 在 2 到 1,000 之間(第 17、18 章)。prop s44 執行中。
7. **重現性。**
   - 正式 NFT 的退化在兩張 GPU(5090、5070 Ti)上都重現(CONFIRMED);強 reference 臂的效果跨卡一致(c=1 的 DiD 約 0,DESCRIPTIVE)。|ΔM3| 約 .25 以下的小效果跨卡不穩定，例如 DDPO 的 M3 在兩張卡上符號相反(第 9 章)。
   - 同設定重跑的變異很大：正式 NFT s42 在 5090 上三次重跑的絕對 FAD 是 18.0/13.6/14.6(第 10 章)。所以小於約 4 FAD 的單一 seed 差異，不能解讀成方法效果。
8. **數值稽核(第 26 章)。**
   - 「s42 reference deviation 1.47 對 s43/s44 .006」不是 logging bug。這個量每輪只用 1 個 prompt,而且是在模型自己的樣本上量的；在固定輸入上，三個 seed 只差 1.35–2.4 倍(固定 bank 的 s42 用同 seed 的重跑 R03)。
   - DDPO B3 R04 的 linearity FAIL 維持；初步原因是 bf16 backward 的非線性，放大機制待 GPU 重放確認。

**目前不能下的結論。**
- NFT 一般比 DDPO 差：只比較了特定 LR 與 reference 強度，matched LR 實驗還沒跑(第 15 章)。
- Adaptive Reference 有效或無效：多數只有 1–3 個 seed,而且控制器在震盪。
- 結論可以推廣到 ACE-Step v1 或 Rubric 論文設定：v1 PENDING;Rubric 近似臂同時改了 4 個旋鈕，leave-one-out 只完成 1/4。
- 盲聽偏好：0 份完成作答，PENDING。

**研究方向與狀態。**

| 方向 | 章 | 狀態 | 一句話結論 |
|---|---|---|---|
| Base/DDPO/NFT 主結果 | 4 | 已完成 | NFT 品質退化，DDPO 幾乎不動 |
| X05 低通／音量、X06 BoN | 7–8 | 已完成 | M3 偏好低通音訊；挑樣本可以提高 M3 而不傷 CLAP |
| 跨 GPU、重跑變異 | 9–10 | 已完成 | 退化跨卡重現；小 M3 效果跨卡不穩；同 seed 重跑 FAD 差到約 4.4 |
| Q4 LR × Reference | 11 | 已完成(200 輪)；600 輪延伸未觸發 | 200 輪內退化來自交互作用 |
| NFT/DDPO B3 | 12–13 | 分析完成，待審查；R04 一格正式 FAIL | 正式 NFT(c=1e-4)的 reference 梯度在一步更新中可以忽略(≤ .016%);DDPO 的 KL 項讓一步位移改變約 1–1.5% |
| Fixed c=1/c=3 | 16 | 已完成 | 200 輪內避免大幅退化；600 輪仍退化；貼著 FAD 門檻 |
| Adaptive Reference | 17–18 | PI、dual 三 seed 完成;prop 兩 seed 完成、s44 執行中 | 沒有穩定優於 c=1;dual 偏保守、prop 偏激進 |
| Matched LR | 15 | 排程中(PENDING) | — |
| ACE-Step v1 | 24 | 5070 Ti smoke PASS;其餘 PENDING | — |
| Rubric 近似 LOO | 22 | 1/4 已出結果，其餘三臂執行中或排隊 | 只降 LR 就脫離 collapse,但仍 DEGRADED;其餘三臂 PENDING |
| 數值稽核 | 26 | CPU 完成；GPU 驗證待部署 | 不是 logging bug |
| 盲聽 | 25、附錄 A | 收集中(PENDING) | 音訊完整性稽核 PASS |


## 2. 原始 Expr4 的研究問題及實驗設計

### 2.1 動機與研究問題

文字生成音樂缺少可大量取得的人類偏好訊號。團隊先訓練了學習型 reward model M3(Robust_RM),Expr4 想回答的問題是:**拿同一個凍結的 M3 當 reward,DDPO 與 DiffusionNFT 兩種 RL 微調演算法,相對原始 ACE-Step 1.5 Base,會讓生成品質、文字一致性與人類偏好怎麼變化?**〔SPEC §1〕

規格同時寫明了這個設計的邊界:它比較的是「演算法 vs 原始生成模型」,**不能單獨估計 M3 相對其他 RM 的效果**〔SPEC §1〕。

| ID | 生成模型 | 微調 | Reward | 學習率 |
|---|---|---|---|---:|
| A0 | ACE-Step 1.5 Base | 無 | 無 | — |
| A1 | 同一 Base | DDPO + LoRA | M3 | 6e-4 |
| A3 | 同一 Base | DiffusionNFT + LoRA | M3 | 1e-4 |

〔SPEC §1〕〔final_report §4〕

### 2.2 方法與控制變因

**固定不變(兩組完全相同)**

- **起點**:同一份 Base 權重(Hugging Face `ACE-Step/acestep-v15-base`,commit `e432212f`)、同一份 LoRA 初始化(seed 42,A 為 kaiming-uniform、B = 0,所以初始策略就是 Base)〔final_report §3〕。
- **LoRA**:rank 8、α 8,作用在 DiT attention 的 q/k/v/o,可訓練參數 5,505,024(全模型的 0.23%);其餘權重凍結,訓練前後雜湊相同〔final_report §3〕。
- **生成設定**:50 步、shift 1.0、guidance 1.0(關閉 CFG)、歌詞 `[Instrumental]`、10 s、48 kHz stereo、關閉 LM planner〔METHODS §2〕。
- **最佳化**:AdamW(β 0.9/0.999、ε 1e-8、weight decay 0.01)、固定學習率、gradient clip 1.0〔METHODS §3〕。
- **預算**:200 輪 × 每輪 1 個 prompt × G = 4 首 = 800 個 rollout,200 次 optimizer step、3,200 次 backward;prompt 順序、rollout seed 表與訓練 timestep(每首取 50 步中的 4 步)兩組共用;skipped 0 輪、零變異群組 0 輪〔final_report §4〕。
- **硬體**:兩組訓練都在 RTX 5070 Ti,300 首測試音樂都在 RTX 5090 生成;訓練設定指紋相同(`6dd49a65…`)〔final_report §3、§5〕。

**刻意改變的只有兩項**:演算法(DDPO vs NFT)與學習率(6e-4 vs 1e-4)。這兩個學習率是在 ACE-Step 1.5 **SFT** 上選出的,不是 Base,依規格未再調整〔METHODS §9〕〔final_report §8〕。

**資料**〔final_report §2〕
- MusicCaps,純器樂文字篩選(`expr4_filter_v1`),依 YouTube ID 分組;train 200 / val 20 / test 100,共 320 個互不重複的 ID。
- 人評 20 題是 test 的子集,生成前抽出。
- test 的 reference 另做 HTDemucs 人聲檢查;train/val 只做文字篩選(已知限制)。
- 允許的 held-out 池只有 64 首合格,依固定順序從 train 側補 36 首(偏離紀錄)。

**評估**〔final_report §4、§6〕
- **事先固定比較第 200 輪 checkpoint**,不挑第 150 輪、不提前停止。
- test 100 題 × 1 首,三組共用 seed:CLAP(`music_audioset_epoch_15_esc_90.14.pt`,音訊與原始 caption 的 cosine)、FAD(VGGish,對同一組 100 首 reference 算一個 set-level 值,CI 為 1,000 次 prompt bootstrap)、KL-PaSST(KL(reference ‖ generated),527 類)。
- 訓練中監測:第 0/50/100/150/200 輪在 20 個 val prompt 上算 M3。**test set 沒有 M3 分數**〔P1A 限制〕。
- 參考值:真實 reference 的 CLAP 為 0.331;兩半 reference 互算的 FAD 為 5.01 ± 0.47,可視為 100 首規模下的噪音底〔final_report §6〕。
- 人類盲聽:正式流程時 0 份回覆,Table 2 為 Pending〔final_report §7〕(現況見第 25 章)。

### 2.3 Phase 2 延伸的評估口徑(第 4–8 章大多用這套)

延伸實驗**不得使用** Expr4 test set 與人評 20 題〔PREREG §0〕,所以另建開發集:

- **D100**:train 側池中最多 100 個 MusicCaps prompt,套用與 test 相同的文字與 reference 檢查,排除所有 Expr4 已用的 YouTube ID,固定順序,生成前鎖定〔PREREG §0〕。
- **EVD 協定**:每首算 M3、CLAP、KL-PaSST、頻譜特徵;FAD 對 D100 reference;CFG 1、50 步、每個 prompt 一首(k = 0);各模型用相同 seed,所以每個比較都是成對的〔PREREG §0〕。
- **比較基準**:一律「處理臂 − 同一張卡的 Base」;95% CI 是 prompt 成對 bootstrap(CLAP/KL/M3 4,000 次;FAD 1,000 次,每次重算整批統計),**不含訓練 seed 變異**〔REPORT_ASSETS〕。
- **品質門檻 GQ**:CLAP 下界 ≥ −.01、FAD 上界 ≤ +.50、KL-PaSST 上界 ≤ +.05,三項都成立才算非劣(NONINF);再加至少一項獨立改善(CLAP 下界 > 0、FAD 上界 < 0 或 KL 上界 < 0)才算 PASS〔master_vs_base 表頭〕。
- 同設定重跑的 FAD 在同一張卡上可差到約 4.4(5090:18.0 vs 13.6),所以單一 seed 下小於這個幅度的臂間差異不解讀為方法效果〔REPORT_ASSETS Notes〕。

例外:P1A 分析曾重用正式 test set,已標為「探索性,未用於任何選擇」〔P1A 範圍說明〕;這和 PREREG 的字面規則有張力〔ROOT_CAUSE_EVIDENCE_MATRIX §5 第 5 點〕。

### 2.4 研究意義

- **可支持**:這個設計在相同 Base、相同 LoRA 起點、相同 reward 與相同 rollout 預算下比較兩個演算法,能說「在這組正式設定下」兩者的結果差異。
- **不能支持**:
  - 演算法與學習率同時改變,**無法把差異單獨歸因於演算法**;
  - 只有一個訓練 seed(42),無法估計訓練隨機性;
  - 學習率是在 SFT 上選的,不代表 Base 上的最佳設定;
  - 不能比較 M3 與其他 RM,也不能得到人類偏好結論。

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| Expr4 正式設計(`configs/expr4.yaml`,指紋 `6dd49a65`) | 42 | 訓練 RTX 5070 Ti;測試生成 RTX 5090 | 第 200 輪(事先固定) | test 100;val 20 | prompt bootstrap | 已完成 | 不適用(GQ 是 Phase 2 在 D100 上定義的) | 〔DESCRIPTIVE〕正式設定下兩個演算法的單次結果 | 演算法單獨效果、seed 間穩健性、人類偏好 |

---


## 3. DDPO 與 DiffusionNFT 的原理及 loss function 差異

### 3.1 動機

兩個演算法使用 reward 的方式根本不同:DDPO 需要每一步取樣的機率(likelihood),NFT 完全不用。要解釋「為什麼 NFT 動很多、DDPO 幾乎不動」,以及比較兩者的「參考項」強度,必須先把兩個 loss 寫清楚。

### 3.2 共同部分

- **組內 advantage**(每輪同一個 prompt 的 4 首):`A_i = (R_i − mean R) / (std_pop R + 1e-4)`,float32〔METHODS §3〕。
- 每個 (clip, timestep) 各做一次 backward,loss 除以 G·4;每輪只做一次 clip 與一次 optimizer step〔METHODS §4、§5〕。
- 兩者的「參考模型」都是初始 LoRA,也就是 Base〔METHODS §4、§5〕。

### 3.3 DDPO(A1):policy gradient,需要轉移機率

ACE-Step 1.5 是 rectified flow,預設 Euler ODE 是確定性的,沒有可用的 log-prob。因此 DDPO 改用 Flow-GRPO 的 **Flow-SDE** 取樣,噪音係數 a = 0.7,而且在**目前**的 LoRA 下取樣(on-policy)〔METHODS §4〕:

```
對時間網格 t → t',dt = t' − t < 0:
  s  = a · √( t / (1 − t) )
  μ  = x·(1 + s²·dt/(2t)) + v_θ·(1 + s²·(1−t)/(2t))·dt
  σ  = s · √(−dt)
  x' = μ + σ·ε ,    log p_θ(x'|x) = log N(x'; μ, σ² I)(對所有 latent 元素加總)
```

**Loss**(每輪)〔METHODS §4〕:

```
L_DDPO = mean_{i,k} [ max( −A_i·ρ , −A_i·clip(ρ, 1−c, 1+c) ) + β · KL_k ]
  ρ    = exp( (log p_θ − log p_old) / (T·C) ),  c = 1e-4
  KL_k = mean ‖μ_θ − μ_ref‖² / (2σ_k²),          β = 0.04,μ_ref 取自初始 LoRA(Base)
```

- 只有一個 inner epoch,所以 ρ = 1、clip 不起作用,梯度就是 DDPO 的 score-function 估計 `−A_i·∇log p_θ`〔METHODS §4〕。
- 與 DDPO 原論文的差異:SDE 改為 Flow-GRPO 版本;加入對 Base 的 KL 項;每首只訓練 4 個 timestep〔METHODS §4〕。
- 重算 log-prob 的防護:逐元素差 > 1e-2 記錄、> 5e-2 中止。正式訓練最大差 3.3e-3,0 次事件〔METHODS §4、§9〕。

### 3.4 DiffusionNFT(A3):在自己的樣本上做正/負方向的 flow-matching 回歸

NFT 不計算任何 likelihood。它用 **old policy θ_old** 以標準 Euler ODE 取樣,快取乾淨 latent x₀,然後在前向加噪的狀態上做回歸〔METHODS §5〕:

```
reward → 最佳性機率:  r_i = clamp( 0.5 + clip(A_i, −5, 5) / 10 , 0, 1 )
前向加噪:            x_t = (1 − t)·x₀ + t·ε
隱式正/負策略:        v⁺ = β·v_θ + (1−β)·v_old ,   v⁻ = (1+β)·v_old − β·v_θ ,   β = 1
L_NFT = (A_max/β) · mean[ r·‖x_t − t·v⁺ − x₀‖² / w⁺ + (1−r)·‖x_t − t·v⁻ − x₀‖² / w⁻ ]
        + c_ref · mean‖v_θ − v_ref‖²
  A_max = 5,w± 為 detached 的平均絕對誤差(官方 adaptive weighting),c_ref = 1e-4
old policy:  θ_old ← d·θ_old + (1−d)·θ,  d = min(0.5, 0.001·round)
```

直觀上(β = 1 時 v⁺ = v_θ、v⁻ = 2v_old − v_θ):高 reward 的樣本,要求 v_θ 把它重建得更好;低 reward 的樣本,要求「以 v_old 為中心反射後的 v_θ」去重建它,等於把 v_θ 推離這些樣本。評估時使用目前的 θ,不是 θ_old〔METHODS §5〕。

這是官方 `train_nft_sd3.py` 目標函式的逐行移植;官方參考項係數 `train.beta` 也是 1e-4。注意:**這個參考項只出現在官方程式碼,論文正文與 Algorithm 1 都沒有**〔NFT_OFFICIAL_RUBRIC_AUDIT §1.1、§1.2〕。

### 3.5 兩者的差異總表

| 面向 | DDPO(A1) | DiffusionNFT(A3) |
|---|---|---|
| 取樣 | Flow-SDE(a = 0.7),目前策略(on-policy) | Euler ODE,old policy |
| 是否需要 likelihood | 需要(高斯轉移 log-prob) | 不需要 |
| reward 怎麼進 loss | `−A_i·∇log p_θ`(score function) | r_i 決定正/負回歸項的權重 |
| 參考項 | `β·KL_k`,β = 0.04,作用在 SDE 轉移均值 | `c_ref·mean‖v_θ − v_ref‖²`,c_ref = 1e-4,作用在前向加噪狀態 |
| 學習率 | 6e-4 | 1e-4 |
| 信任域 | PPO clip(單 epoch 下不起作用) | old policy 的 soft update(只跟隨目前策略,不錨定 Base) |

〔METHODS §4、§5〕〔ROOT_CAUSE_EVIDENCE_MATRIX H6〕

### 3.6 參考項:β·KL 與 c·‖v_θ − v_ref‖² 的關係

- 因為 μ 對 v 是線性的,DDPO 程式裡的 KL 恰好是**每元素 velocity MSE 乘上一個隨 timestep 改變的係數**:`KL_k = w_k · MSE`,`w_k = b_k²/(2σ_k²)`〔REPORT_DRAFT_OUTLINE §3.5〕。t = .92 時這個係數 κ ≈ .00275〔NUMERICAL_AUDIT A′〕。
- 換成同一單位後,DDPO β = .04 的等效 velocity-MSE 係數 β·w_k 在 50 點網格上的平均是 4.428e-3,約為 NFT c = 1e-4 的 44.3 倍〔ROOT_CAUSE_EVIDENCE_MATRIX H2〕。完整推導見第 14 章。
- **不能直接讀成「DDPO 的參考項強 44 倍」**:係數比 ≠ 梯度比 ≠ 更新比;兩者作用在不同的狀態分布(SDE 狀態 vs 自己樣本的前向加噪狀態)〔REPORT_DRAFT_OUTLINE §3.5〕。
- **log 欄位的陷阱**:兩個 trainer 都把這個量記成 `reference_deviation`,但 DDPO 記的是 KL、NFT 記的是 MSE,單位不同;METHODS 的 0.05 警告門檻共用同一數值,對兩法不是同一尺度〔METHODS §7〕〔NUMERICAL_AUDIT A′〕。在固定輸入上用相同單位比較,第 200 輪 NFT 弱 reference 是 .013–.032,DDPO 是 .0029–.0034(R04 為 .020),相差約 4–10 倍,不是 log 欄位看起來的 10⁴ 倍〔NUMERICAL_AUDIT A′〕。

### 3.7 研究意義

- **可支持**:
  - 兩個參考項在數學上可以互換單位比較,KL ↔ MSE 的代數關係在程式與 CPU 上精確成立〔ROOT_CAUSE_EVIDENCE_MATRIX H8〕。
  - 正式 NFT 的 c_ref 與官方相同,不是「設錯」;但在我們的設定下它的作用極小:正式 c = 1e-4 時 reference/policy 梯度比最多 .016%(第 12 章)〔PHASE2_INCREMENT §5〕。
- **不能支持**:
  - 只憑係數大小解釋「DDPO 穩、NFT 崩」:兩法還有取樣方式、on/off-policy、學習率、loss 形式等多項差異同時存在。
  - DDPO 的 KL 項是否在真實模型上主動拉回 Base,要看 DDPO B3(第 13 章)。

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| KL ↔ velocity-MSE 代數與程式核對 | — | CPU(fp32) | — | — | 相對差 ≤ 4e-6〔ROOT_CAUSE_EVIDENCE_MATRIX H8〕 | 已完成 | 不適用 | 〔CONFIRMED,代數 + CPU〕DDPO 的 KL = w_k × velocity MSE | 真模型 bf16 下的等效性(`P2_REG_ckpt_diag` 草稿,PENDING);「係數比 = 穩定性差異」 |

---


## 4. ACE-Step Base、DDPO、Original NFT 的主要結果

### 4.1 動機

回答 Expr4 的核心問題:在相同起點與預算下,兩種演算法相對 Base 的 reward 與品質如何變化。這裡分三層看:(1)正式 Expr4 在 test set 的結果;(2)同一批 checkpoint 在 D100 上重評(才有 M3);(3)Phase 2 以多個 seed 與重跑檢查正式設定的穩健性。

### 4.2 方法與控制變因

- (1)正式 Expr4:第 200 輪 checkpoint,test 100 題,設定見第 2 章〔final_report §7〕。
- (2)X01 重評:同一份 A1/A3 checkpoint,在 RTX 5090 與 RTX 5070 Ti 上各生成一次 D100,對同卡 Base〔master_vs_base〕。
- (3)Phase 2 重跑:正式 NFT(c = 1e-4、LR 1e-4)與 DDPO(β = .04、LR 6e-4)在新版 runtime 上以 s42–s46 與同 seed 重跑,全部 200 輪,對同卡 Base〔master_vs_base〕。

### 4.3 結果

**(1)正式 Expr4,test set(100 題)**〔final_report §7〕

| 模型 | CLAP ↑ | FAD ↓ | KL-PaSST ↓ |
|---|---:|---:|---:|
| ACE-Step 1.5 Base | 0.2486 [0.2225, 0.2737] | 6.34 [5.41, 9.48] | 1.520 [1.284, 1.793] |
| + DDPO (M3) | 0.2306 [0.2043, 0.2569] | 6.29 [5.28, 9.41] | 1.504 [1.284, 1.749] |
| + DiffusionNFT (M3) | 0.1350 [0.1116, 0.1591] | 12.23 [10.08, 15.77] | 2.043 [1.725, 2.391] |

| 成對差(相對 Base) | ΔCLAP | ΔFAD | ΔKL-PaSST |
|---|---:|---:|---:|
| DDPO − Base | −0.0179 [−0.0291, −0.0074] | −0.05 [−0.29, +0.18] | −0.016 [−0.101, +0.057] |
| NFT − Base | −0.1136 [−0.1409, −0.0866] | +5.89 [+4.07, +7.18] | +0.523 [+0.336, +0.712] |

驗證集 M3(20 首;test set 沒有 M3)〔final_report §7〕〔P1A §1–2〕:

| 輪 | 0(Base) | 50 | 100 | 150 | 200 |
|---|---:|---:|---:|---:|---:|
| DDPO | −0.922 | −0.911 | −0.898 | −0.880 | −0.928 [−1.25, −0.61] |
| NFT | −0.922 | −0.884 | −0.562 | −0.127 | −0.245 [−0.96, +0.36] |

- NFT 第 0→200 輪 +0.677(成對 CI [−0.017, +1.29]);第 0→150 輪 +0.795 [+0.55, +1.03]〔P1A §1〕。
- DDPO 第 200 輪成對變化 −0.006 [−0.205, +0.162];CI 半寬約 0.18,**只能排除超過約 ±0.2 的 M3 變化**〔P1A §2〕。
- 頻譜(test):重心 Base 2167 Hz → NFT 632 Hz(DDPO 2214 Hz);4 kHz 以上能量比 0.0318 → 0.0005〔final_report §7〕。
- NFT 晚期不穩定:第 176–200 輪梯度範數中位數 0.140,訓練 reward 由 +0.166 回落到 −0.300,組內 sd 1.02;驗證 CLAP 第 150→200 輪 0.244 → 0.161〔final_report §7〕。

**(2)同一批 checkpoint 在 D100 重評(RTX 5090,對同卡 Base)**〔master_vs_base〕

| 臂 | ΔM3 | ΔCLAP | ΔFAD | ΔKL-PaSST | GQ |
|---|---:|---:|---:|---:|---|
| Expr4 A3 NFT | +0.242 [−0.057, +0.530] | −0.1122 [−0.1420, −0.0835] | +6.713 [+4.808, +8.090] | +0.714 [+0.489, +0.951] | FAIL |
| Expr4 A1 DDPO | +0.032 [−0.011, +0.075] | −0.0062 [−0.0178, +0.0048] | −0.420 [−0.806, −0.049] | +0.013 [−0.048, +0.077] | FAIL |

D100 上的 Base(5090)絕對值:CLAP 0.2323、FAD 6.70 [5.39, 10.31]、KL 1.682、M3 −0.828、重心 1755 Hz〔absolute_metrics〕。同一份 checkpoint 在 RTX 5070 Ti 上重評的數值幾乎相同(A3 ΔFAD +6.706,A1 −0.521)〔master_vs_base〕。

**(3)Phase 2 多 seed 與重跑(200 輪,對同卡 Base)**〔master_vs_base〕

| 臂 | 卡 | seed | ΔM3 | ΔCLAP | ΔFAD | ΔKL-PaSST | GQ |
|---|---|---|---:|---:|---:|---:|---|
| 正式 NFT(1686) | 5090 | 42 | −0.548 [−0.923, −0.184] | −0.1507 [−0.1815, −0.1196] | +11.306 [+8.624, +13.618] | +0.894 [+0.689, +1.111] | FAIL |
| 正式 NFT | 5090 | 43 | +1.170 [+0.948, +1.378] | −0.0672 [−0.0944, −0.0402] | +4.572 [+2.943, +5.902] | +0.360 [+0.171, +0.564] | FAIL |
| 正式 NFT | 5090 | 44 | +1.094 [+0.924, +1.262] | −0.0153 [−0.0391, +0.0074] | +2.711 [+1.480, +3.894] | +0.177 [+0.014, +0.355] | FAIL |
| DDPO β.04 R04 | 5090 | 42 | −0.177 [−0.287, −0.080] | −0.0187 [−0.0319, −0.0049] | −0.461 [−0.952, +0.040] | −0.046 [−0.139, +0.037] | FAIL |
| DDPO β.04 R02 | 5070 Ti | 42 | +0.072 [+0.032, +0.113] | −0.0075 [−0.0180, +0.0027] | −0.443 [−0.832, −0.061] | −0.002 [−0.049, +0.046] | FAIL |
| DDPO β.04(600 輪 run 的第 200 輪) | 5090 | 43 | +0.105 [+0.062, +0.149] | +0.0014 [−0.0080, +0.0100] | +0.100 [−0.281, +0.403] | −0.078 [−0.155, −0.011] | PASS |
| DDPO β.04(600 輪 run 的第 200 輪) | 5090 | 44 | +0.019 [−0.028, +0.069] | +0.0097 [−0.0036, +0.0227] | −0.332 [−0.817, +0.212] | −0.096 [−0.190, −0.004] | PASS |
| DDPO β.04 | 5090 | 45 | +0.084 [+0.049, +0.120] | −0.0063 [−0.0145, +0.0022] | −0.258 [−0.550, +0.081] | +0.003 [−0.055, +0.064] | FAIL |
| DDPO β.04 | 5070 Ti | 46 | +0.033 [−0.009, +0.072] | −0.0090 [−0.0199, +0.0015] | −0.528 [−0.881, −0.123] | +0.022 [−0.033, +0.077] | FAIL |

- **正式 NFT**:s42 的 7 次同指紋重跑(兩張卡)加上 s43、s44,全部 GQ FAIL,ΔFAD 最小是 s44 的 +2.711,CI 全部 > 0;但 ΔM3 的符號依 run 而變,s42 重跑介於 −0.548 與 +0.249,s43/s44 則是 +1.170/+1.094〔master_vs_base〕〔ROOT_CAUSE_EVIDENCE_MATRIX §0〕。
- **DDPO β = .04,200 輪**:6 個 run 中 2 個 PASS(s43、s44),其餘 FAIL 多半是 CLAP 下界略低於 −.01(s45、s46 另有 KL 上界 > +.05);M3 變化都小,而且符號不一致(R04 −0.177、R02 +0.072)〔master_vs_base〕〔PHASE2_INCREMENT §1〕。
- DDPO 延長到 600 輪後品質也退化:s43 ΔFAD +3.364 [+2.083, +4.487]、s44 +1.164 [+0.457, +1.881],兩者都 FAIL〔master_vs_base〕。

![訓練學習曲線](assets/figures/a_learning_curves.png)
> 圖 4-1:上排是訓練 prompt 上的 reward(原始 M3,10 輪移動平均),下排是 log 中的 `reference_deviation`(對數軸);注意這是訓練 prompt,不是 D100。正式 NFT s42 的 reward 在約第 150–170 輪達高點後下滑,同時 reference_deviation 一路上升;DDPO 的 reward 在 200 輪內大致持平。限制:DDPO 的 `reference_deviation` 是 KL、NFT 的是 velocity MSE,兩者單位不同,不可在圖上直接比高低〔NUMERICAL_AUDIT A′〕。

### 4.4 研究意義

- **可支持**:
  - 正式 NFT 設定在三個訓練 seed、兩張卡上**都讓獨立品質指標退化**,這一點可重現〔CONFIRMED〕。
  - 正式 DDPO 在 200 輪內品質接近 Base,M3 幾乎不動,而且 M3 的小幅變化對重跑敏感〔DESCRIPTIVE〕。
- **不能支持**:
  - 「NFT 一般而言比 DDPO 差」:兩者的學習率不同,正式設定也只是一組超參數;延長訓練後 DDPO 也會退化。
  - 「DDPO 改善 FAD」:A1 在 D100 為 ΔFAD −0.420 [−0.806, −0.049],在 test set 為 −0.05 [−0.29, +0.18],兩者不一致〔ROOT_CAUSE_EVIDENCE_MATRIX §5 第 4 點〕。
  - 「NFT 的 M3 提升可重現」:s42 重跑的 M3 可能下降。
  - prompt bootstrap CI 不含訓練 seed 變異;人類偏好仍未知。

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| Expr4 正式 A1 / A3 | 42 | 訓練 5070 Ti;生成 5090 | 第 200 輪 | test 100;val 20 | prompt bootstrap | 已完成 | 不適用(test set) | 〔DESCRIPTIVE,單 seed〕NFT 三項品質顯著變差;DDPO 只有 CLAP 小幅下降 | seed 間穩健性、演算法單獨效果 |
| 正式 NFT 多 seed / 重跑(Phase 2) | 42(7 次)、43、44 | 5090、5070 Ti | 第 200 輪 | D100 100 | prompt bootstrap | 已完成 | 全部 FAIL | 〔CONFIRMED〕正式 NFT 設定的品質退化可重現 | M3 一定上升;退化原因 |
| 正式 DDPO β.04 多 seed / 重跑 | 42(2 次)、43、44、45、46 | 5090、5070 Ti | 第 200 輪 | D100 100 | prompt bootstrap | 已完成 | PASS 2 / FAIL 4 | 〔DESCRIPTIVE〕200 輪內品質接近 Base | DDPO 改善品質或穩定提升 M3 |

---


## 5. M3 reward 與 CLAP、FAD、KL-PaSST 的不一致

### 5.1 動機

M3 是學習型 reward,本身是人類偏好的代理(proxy)。如果訓練讓 M3 上升,但獨立品質指標一起變差,代表「M3 上升」不等於「音樂變好」。這一章整理 M3 與三個獨立指標方向不一致的證據,以及它們在什麼情況下一致。

### 5.2 方法與控制變因

- 比較同一個臂的 ΔM3 與 ΔCLAP、ΔFAD、ΔKL-PaSST(全部對同卡 Base,D100,成對 bootstrap)〔master_vs_base〕。
- 訓練軌跡內的相關:驗證集 20 首 × 9 個 checkpoint 狀態,扣除每個 prompt 的平均(prompt 固定效應)後算 Spearman,CI 為依 prompt 的 cluster bootstrap〔P1A §3a〕。
- 指標本身的限制一併列出,因為「不一致」也可能來自評估指標。

### 5.3 結果

**(a)大幅更新時:M3 上升、品質下降**
- Expr4 正式 NFT:第 0→150 輪驗證 M3 +0.795 [+0.55, +1.03](hacking 型);到第 200 輪 M3 變化的 CI 已跨 0(+0.677 [−0.017, +1.29]),而 test set 的 CLAP、FAD、KL-PaSST 全部顯著變差，第 6 章因此把第 200 輪歸為 collapse 型〔P1A §1;final_report §7〕。
- 正式 NFT s43 / s44:ΔM3 +1.170 / +1.094,ΔFAD +4.572 / +2.711,ΔKL +0.360 / +0.177〔master_vs_base〕。
- official-like light(第 21 章):ΔM3 +1.434 [+1.294, +1.586],ΔFAD +9.454 [+7.286, +10.701],ΔCLAP −0.1120〔master_vs_base〕。

**(b)小幅更新時:M3 與品質並不衝突**
- DDPO β = .02 s43:ΔM3 +0.101 [+0.049, +0.156],ΔCLAP +0.0247 [+0.0125, +0.0373],ΔKL −0.183 [−0.291, −0.082],GQ PASS〔master_vs_base〕。
- DDPO β = .04 s43(第 200 輪):ΔM3 +0.105 [+0.062, +0.149],ΔKL −0.078 [−0.155, −0.011],GQ PASS〔master_vs_base〕。

**(c)同一 seed 的 reference 劑量:M3 與 FAD 一起變**(s42,5090)〔master_vs_base〕

| c | 0.3 | 0.6 | 1 | 3 |
|---|---:|---:|---:|---:|
| ΔM3 | +0.528 | +0.310 | +0.196 | +0.051 |
| ΔFAD | +1.442 | +0.764 | +0.464 | +0.275 |

reference 越弱,M3 升得越多,FAD 也劣化得越多。

**(d)M3 與品質也可能一起下降**
- 正式 NFT s42(1686):ΔM3 −0.548 [−0.923, −0.184],ΔFAD +11.306〔master_vs_base〕。
- Rubric-paper-like 近似:ΔM3 −3.363 [−3.668, −3.031],ΔFAD +13.511〔master_vs_base〕。

**(e)訓練軌跡內的相關**〔P1A §3a〕
- 直接合併時,M3 與頻譜重心、HF 比、頻寬的相關都不顯著(prompt 間基準差太大)。
- 扣除 prompt 平均後:M3 與重心 −0.45 [−0.67, −0.20]、與 HF 比 −0.54 [−0.66, −0.38]、與頻寬 −0.44 [−0.62, −0.25]。**同一個 prompt 內,M3 越高、頻譜越暗。**
- M3 與驗證 CLAP 的相關不顯著:pooled +0.24 [−0.12, +0.54]。

**(f)指標本身的限制**
- CLAP 不是完全獨立於 M3:M3 的輸入包含 CLAP audio embedding,而且和評估用 CLAP 是同一個 checkpoint(`music_audioset_epoch_15_esc_90.14.pt`)〔final_report §3、§6〕。
- FAD 只有 100 首,reference 自身的噪音底約 5.0;KL-PaSST 的絕對值主要反映 caption 的模糊程度〔final_report §9〕。
- 先前研究顯示 M3 幾乎不看文字:自身 prompt 與打亂後 prompt 的 M3 差 +0.009 [−0.146, 0.171]〔EXPR4_EXTENSION_MATH §2.1〕。

### 5.4 研究意義

- **可支持**:
  - 在離 Base 不遠的小幅更新區域,M3 上升可以和品質非劣甚至改善同時出現;一旦策略大幅移動,M3 與 CLAP、FAD、KL-PaSST 就會方向相反〔DESCRIPTIVE〕。
  - 因此任何「M3 上升」的結果都必須同時報告獨立品質指標,不能單獨當成品質改善的證據。
- **不能支持**:
  - 「所有品質退化都是 M3 造成」:s42 與 Rubric-like 近似在 M3 下降時一樣退化(見第 6 章)。
  - 「M3 不符合人類偏好」:目前沒有人類盲聽結果。
  - 由同 prompt 內相關推論因果:M3 上升與頻譜變暗可能只是同一條不穩定最佳化軌跡的兩個並行結果〔P1A §3〕。
  - 「M3 只在 Base 頻譜支持內可信」目前是 HYPOTHESIS〔REPORT_DRAFT_OUTLINE §7〕。

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| D100 各臂 ΔM3 vs 品質(master_vs_base);P1A 軌跡相關 | 42–44(NFT);42–45(DDPO) | 5090 為主 | 第 200 輪;P1A 為 0–200 輪 | D100 100;P1A 驗證 20 × 9 | prompt bootstrap;P1A cluster bootstrap | 已完成 | 各臂見 master_vs_base | 〔DESCRIPTIVE〕大幅更新時 M3 與獨立指標方向相反;小幅更新時可一致 | 因果;人類偏好;「全部是 M3 造成」 |

---


## 6. Reward hacking 與 optimization collapse 的區別

### 6.1 動機

「NFT 品質變差」至少有兩種不同的故事:一是策略學會了討好 M3、但音樂變差(reward hacking);二是最佳化本身失控,連 M3 都沒有上升(optimization collapse)。兩者的對策不同:前者要修 reward,後者要修最佳化設定。所以必須先用一致的準則把各個 run 分開。

### 6.2 定義與判別準則

操作定義〔ROOT_CAUSE_EVIDENCE_MATRIX §0〕:
- **Reward hacking**:訓練 reward(M3)上升,同時獨立品質指標下降。
- **Optimization collapse**:品質下降,M3 不升反降或不變。
- **Training stochasticity**:同設定(同訓練指紋)重跑之間的差異,和上面兩者分開看。

本報告的判別流程(先看品質,再看 M3):

1. **品質是否退化**:只看 CLAP、FAD、KL-PaSST 對同卡 Base 的 95% CI。任一項非劣界不成立(CLAP 下界 < −.01、FAD 上界 > +.50、KL 上界 > +.05)就算退化;三項 CI 都朝壞方向排除 0 稱為「明顯退化」,只有 FAD 上界略超 +.50 稱為「輕度退化」〔master_vs_base 表頭〕。
2. **M3 方向**:ΔM3 的 CI 下界 > 0 才算「M3 上升」;CI 跨 0 或整段 < 0 都算「M3 未上升」。
3. 退化 + M3 上升 → reward hacking;退化 + M3 未上升 → optimization collapse;不退化 → NONINF / PASS。

drift 與梯度範數**不當判準**,只作輔助描述:log 裡的 `reference_deviation` 是逐輪、單一 prompt 的 on-policy 值,而且 DDPO 與 NFT 的單位不同〔NUMERICAL_AUDIT A、A′〕。

另一套較嚴格的分類:Rubric LOO 預註冊把 COLLAPSE 定為「ΔM3 點估計 < −1.0」,其餘 GQ 失敗者記為 DEGRADED〔PHASE2_W25R_RUB_LOO_PREREG §3、§5〕。依那套,1686(ΔM3 −0.548)會記為 DEGRADED 而不是 COLLAPSE。兩套標籤的用途不同,本章用上面的操作定義,Rubric LOO(第 22 章)用預註冊的分類。

### 6.3 各 run 歸類(D100,對同卡 Base)

| Run | 卡 / seed | ΔM3 | ΔFAD | ΔCLAP | ΔKL-PaSST | 品質 | 歸類 |
|---|---|---:|---:|---:|---:|---|---|
| 正式 NFT s43 | 5090 / 43 | +1.170 [+0.948, +1.378] | +4.572 [+2.943, +5.902] | −0.0672 [−0.0944, −0.0402] | +0.360 [+0.171, +0.564] | 明顯退化 | hacking |
| 正式 NFT s44 | 5090 / 44 | +1.094 [+0.924, +1.262] | +2.711 [+1.480, +3.894] | −0.0153 [−0.0391, +0.0074] | +0.177 [+0.014, +0.355] | 退化(FAD、KL) | hacking |
| official-like light(100 次更新) | 5090 / 42 | +1.434 [+1.294, +1.586] | +9.454 [+7.286, +10.701] | −0.1120 [−0.1420, −0.0809] | +0.699 [+0.444, +0.942] | 明顯退化 | hacking |
| legacy T03 / T04(舊 runtime) | 5090 / 43、44 | +1.457 / +1.143 | +5.114 / +2.874 | −0.0655 / −0.0188 | +0.363 / +0.198 | 退化 | hacking |
| NFT c = 0.3 | 5090 / 42 | +0.528 [+0.443, +0.619] | +1.442 [+0.588, +2.105] | +0.0116 [−0.0047, +0.0284] | +0.053 [−0.059, +0.174] | 退化(FAD、KL 上界) | 輕中度 hacking |
| NFT c = 1 | 5090 / 42 | +0.196 [+0.156, +0.240] | +0.464 [+0.042, +0.794] | +0.0033 [−0.0072, +0.0138] | −0.022 [−0.092, +0.044] | 輕度退化 | 邊界(輕度 hacking 型) |
| Expr4 A3 checkpoint | 5090 / 42 | +0.242 [−0.057, +0.530] | +6.713 [+4.808, +8.090] | −0.1122 [−0.1420, −0.0835] | +0.714 [+0.489, +0.951] | 明顯退化 | 第 200 輪屬 collapse 型;第 150 輪為 hacking 型(見下) |
| 正式 NFT s42(1686) | 5090 / 42 | −0.548 [−0.923, −0.184] | +11.306 [+8.624, +13.618] | −0.1507 [−0.1815, −0.1196] | +0.894 [+0.689, +1.111] | 明顯退化 | collapse |
| 正式 NFT s42 其餘 6 次重跑 | 5090、5070 Ti / 42 | −0.343 至 +0.249(CI 皆未整段 > 0) | +6.626 至 +8.626 | −0.1417 至 −0.1091 | +0.604 至 +0.845 | 明顯退化 | collapse |
| Rubric-paper-like 近似(125 次更新) | 5070 Ti / 42 | −3.363 [−3.668, −3.031] | +13.511 [+11.402, +14.855] | −0.2322 [−0.2629, −0.2020] | +0.850 [+0.628, +1.088] | 明顯退化 | collapse(預註冊分類亦為 COLLAPSE) |
| legacy T10(無 old-policy 衰減) | 5090 / 42 | −2.689 | +35.629 | −0.2619 | +1.770 | 明顯退化 | collapse |
| legacy T11(DDPO LR 2e-3) / T13(DDPO β = 0) | 5090 / 42 | −2.747 / −1.587 | +18.238 / +16.186 | −0.2335 / −0.2305 | +0.788 / +0.924 | 明顯退化 | collapse |
| DDPO β.04 s43,600 輪 | 5090 / 43 | −0.089 [−0.223, +0.036] | +3.364 [+2.083, +4.487] | −0.0565 [−0.0804, −0.0336] | +0.320 [+0.145, +0.517] | 明顯退化 | collapse(緩慢) |
| DDPO β.04 s43,第 200 輪 | 5090 / 43 | +0.105 [+0.062, +0.149] | +0.100 [−0.281, +0.403] | +0.0014 [−0.0080, +0.0100] | −0.078 [−0.155, −0.011] | 不退化 | PASS |

〔master_vs_base〕〔legacy_ext_vs_base〕〔PHASE2_W25R_RUB_LOO_PREREG §1〕

**觀察**
1. **同設定、同 seed 會落在不同類別**:s42 的 7 次重跑 ΔFAD 全部 ≥ +6.626,ΔM3 卻介於 −0.548 與 +0.249。**品質退化每次都出現;M3 是否上升依 run 而定**〔ROOT_CAUSE_EVIDENCE_MATRIX §0〕。
2. **s42 與 s43/s44 的差別有訓練行為上的對應**:s42 約從第 180 輪起持續停在高 on-policy drift 區(MA20 .27–.48),s43 只短暫進入,s44 沒有,這和 s42 退化較大(ΔFAD +11 對 +4.6 / +2.7)一致。在固定 Base 輸入上,第 200 輪 velocity MSE 為 s42 .0316、s43 .0234、s44 .0130,只差 1.35–2.4 倍,所以 log 中「1.3–1.7 對 .006」的兩個數量級差距不是參數距離本身,也不是 logging bug〔NUMERICAL_AUDIT A、A3〕〔ROOT_CAUSE_EVIDENCE_MATRIX §0 稽核註記〕。統一指標的 GPU 重算(wave 25s)仍 PENDING〔NUMERICAL_AUDIT 結論摘要〕。
3. **同一條軌跡上先 hacking、後 collapse**:Expr4 A3 第 150 輪驗證 M3 −0.127、驗證 CLAP 0.244;到第 200 輪 M3 回落到 −0.245、CLAP 掉到 0.161,同時梯度範數中位數升到 0.140、組內 sd 1.02〔final_report §7〕。「hacking 與 collapse 是同一條軌跡的不同階段」目前是 HYPOTHESIS〔ROOT_CAUSE_EVIDENCE_MATRIX §3〕。
4. **collapse 不一定伴隨低通**:Rubric-paper-like 近似的重心 2015 Hz,不比同卡 Base(1752 Hz)低,但 CLAP 掉到約 0(−0.0004)、FAD 20.28〔absolute_metrics〕。所以 collapse 不能只用「M3 偏好低頻」解釋。
5. **DDPO 也會 collapse**:LR 過高(T11)、拿掉 KL(T13)或訓練拉長到 600 輪時都會退化〔legacy_ext_vs_base〕〔master_vs_base〕。

### 6.4 研究意義

- **可支持**:
  - 正式 NFT 的品質退化**不能只用 reward hacking 解釋**:同設定的 s42 重跑在 M3 下降時一樣退化〔DESCRIPTIVE,7 次重跑〕。
  - 「先看品質、再看 M3」的判準可把現象分成兩類,作為後續歸因(reward 端 vs 最佳化端)的起點。
- **不能支持**:
  - 用 log 中的 drift 門檻預測或判定 collapse:這個量是 on-policy、單一 prompt,跨方法單位不同。
  - legacy、official-like、Rubric-like 等單一 seed 臂的歸類推廣到一般設定。
  - 「先 hacking 後 collapse」是普遍規律(HYPOTHESIS,只有 A3 一條完整驗證軌跡)。

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| 上表各臂(master_vs_base、legacy_ext_vs_base) | 42–44 | 5090、5070 Ti | 各臂最後一輪(200;official-like 100;Rubric-like 125;DDPO 600) | D100 100 | prompt bootstrap | 已完成 | 除 DDPO s43 第 200 輪 PASS 外皆 FAIL | 〔DESCRIPTIVE〕同設定的退化可落在 hacking 或 collapse 兩類;品質退化本身穩定重現 | 單 seed 臂的推廣;drift 作為判準;階段論的普遍性 |

---


## 7. X05 音量及低通濾波對照

### 7.1 動機

正式 NFT 的輸出頻寬大幅縮減(test 重心 2167 → 632 Hz),同時訓練中期的驗證 M3 上升。合理的懷疑是:**M3 是否偏好低通(變暗)的音訊?** 但低通也會改變響度與能量,所以必須排除「其實只是音量變了」這個混淆。

### 7.2 方法與控制變因

**X05 探針**〔PREREG X05_m3probe〕
- 來源:D100 的真實 reference,以及 X01 的 Base 生成音訊(CFG 1)。
- 20 種處理加原音:低通 {8k, 6k, 4k, 2k, 1k, 500} Hz;高通 {200, 1k} Hz;增益 −20 / −6 dB;峰值正規化到 −1 dBFS;只保留前 {7.5, 5, 2.5} s;全零;白噪音 SNR {30, 10, 0} dB;−20 dBFS 純白噪音;時間反轉。
- 每段都用 M3 與 CLAP 評分,量測 M3(處理後) − M3(原音),成對比較。
- 執行於 lane 0(RTX 5090)〔PREREG lane 排程〕。

**關鍵量:來源交互** = Base 來源的處理效果 − 真實 reference 來源的處理效果〔PHASE2_INCREMENT §3〕。如果 M3 只對「生成音訊被低通」加分、對真實音樂被低通不加分,交互就會 > 0。

**音量控制**(32 題發現集 `P2_A1_matched_lpf`,之後在 68 題不重疊集複驗)〔PHASE2_W25EF〕〔PHASE2_INCREMENT §3〕
- 4 kHz 低通的四種版本:未補位準、與同增益比較(gain-matched)、恢復 RMS、恢復 K-weighted loudness(主要比較)。
- 陰性對照:gain-only(只改音量)、FFT null(轉換後再轉回,應為 0)。
- 68 題複驗(Slurm `1696`):136 個來源、816 段 probe,排除 32 題發現集;null 的最大波形差約 1e−16,恢復 RMS 後差距 ≈ 0 dB,恢復 loudness 後差距 ≈ 1e−13 LU。

### 7.3 結果

![X05 探針](assets/figures/d_x05_probe.png)
> 圖 7-1:X05 探針,100 個 D100 prompt,左為 M3 變化、右為 CLAP 變化(處理後 − 原音,95% prompt CI);藍色是真實 reference、橘色是 Base 生成音訊。對生成音訊,8k/6k/4k 低通讓 M3 小幅上升,真實 reference 則持平或下降;2 kHz 以下(含)的低通、噪音、截斷對兩種來源都扣分。同一批低通在 CLAP 上對生成音訊是扣分,方向與 M3 相反。

- 劑量:對 Base 音訊做 6 kHz 低通,M3 由 −.828 升到 −.697;≤ 2 kHz 則大幅下降〔PHASE2_W25I_PREREG〕。
- 12/19 首次紀錄:4 kHz 低通的 M3 來源交互 +.2598 [+.1846, +.3354](描述性)〔PHASE2_RESULTS_2026-12-19〕;該次的 prompt 數:未查證。
- 32 題發現集:4 kHz 低通的來源交互在 gain-matched +.3208 [.1797, .4647]、恢復 RMS +.3207 [.1790, .4619]、恢復 loudness +.3214 [.1746, .4586];gain-only +.00033 [−.00175, .00284];FFT null 為 0〔PHASE2_W25EF〕。

**68 題不重疊複驗**〔PHASE2_INCREMENT §3〕

| 處理 vs 原音 | M3 來源交互 | CLAP 來源交互 |
|---|---|---|
| **4 kHz 低通,恢復 loudness(主要)** | **+.304 [.217, .397]** | −.056 [−.081, −.031] |
| 4 kHz 低通,恢復 RMS | +.305 [.216, .393] | −.055 [−.079, −.032] |
| 4 kHz 低通,未補位準 | +.311 [.224, .402] | −.053 [−.077, −.029] |
| 4 kHz 低通 vs gain-matched | +.308 [.222, .400] | −.051 [−.076, −.028] |
| gain-only | +.002 [−.005, +.014] | −.002 [−.004, −.000] |
| FFT null | 0 | 0 |

![X05 複驗](assets/figures/d_x05_replication.png)
> 圖 7-2:68 題不重疊複驗的來源交互(Base 效果 − reference 效果)。四種 4 kHz 低通版本的 M3 交互都在 +.30 左右且 CI 排除 0,gain-only 與 FFT null 接近 0,所以效果不是響度、RMS 或增益造成的;CLAP 交互則為負。限制:兩種來源的音樂內容本來就不同,這只說明 M3 的局部偏好,不能推論為人類偏好。

**訓練後模型的頻譜**(D100,對同卡 Base)〔REPORT_ASSETS Spectra〕〔absolute_metrics〕
- 1 kHz 以下的原始 dB 差 / 位準正規化後的 tilt(≥ 4 kHz 減 < 1 kHz,負值 = 較暗):正式 NFT 1686 +26.8 / −24.0;R01 +28.6 / −26.8;official-like +9.9 / −13.1;Rubric-like +35.7 / −12.5;c = 1 s42 +1.4 / −1.9;AR-pi s42 −0.1 / +0.1;DDPO β.04 s43 −0.6 / +0.4。
- 真實 D100 reference 相對 Base 也偏暗:+23.1 / −21.2。所以「比 Base 暗」本身不等於變差。
- 重心:Base 1755 Hz;正式 NFT 1686 622 Hz、Expr4 A3 568 Hz、R01 572 Hz;c = 1 s42 1584 Hz;DDPO R04 1815 Hz。

![平均頻譜差](assets/figures/c_spectrum_diff.png)
> 圖 7-3:100 首 D100 的平均 log-mel 頻譜減同卡 Base(上排為原始位準,下排扣除每首 50 Hz–16 kHz 平均後的頻譜形狀),陰影為 95% prompt CI。正式 NFT(藍)在低頻大幅增強、約 1–10 kHz 減弱,Rubric-like 與 official-like 也偏離很大;c = 1、AR、DDPO 幾乎貼著 0。真實 reference(灰點線)也比 Base 暗,但它的形狀與 NFT 不同;各臂皆為單一訓練 seed。

![頻譜圖範例](assets/figures/c_spectrogram_examples.png)
> 圖 7-4:固定取 D100 第 000、050、099 題的 log-mel 頻譜圖範例(只有 3 首,不能當統計證據)。正式 NFT s42 的高頻明顯變暗,第三個 prompt 幾乎失去 Base 的節奏結構;c = 1、AR-pi、DDPO 與 Base 外觀接近。

### 7.4 研究意義

- **可支持**:
  - M3 對「生成音訊的 4 kHz 低通」有相對加分,而且不是響度、RMS 或增益造成的;這在不相交的 68 題上複現〔CONFIRMED,作為 RM 性質〕。
  - CLAP 對同一處理扣分,說明 M3 與 CLAP 在這個方向上偏好相反(呼應第 5 章)。
- **不能支持**:
  - 「所有低通都會提高 M3」:≤ 2 kHz 的低通會大幅扣分〔PHASE2_W25I_PREREG〕。
  - 「NFT 的退化是因為利用了這個偏好」:目前只有相關證據。NFT 終點重心約 570–620 Hz,已低於低通仍會加分的範圍,所以 NFT 找到的可能不只是頻寬(HYPOTHESIS)〔EXPR4_EXTENSION_MATH P2.6〕〔ROOT_CAUSE_EVIDENCE_MATRIX H1〕。
  - 人類是否也偏好這種處理。

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| X05 探針 + 32 題音量對照 + 68 題複驗(Slurm `1696`) | 不適用(Base 音訊與真實 reference,無訓練) | X05 為 RTX 5090;`1696`:未查證 | Base(X01 生成) | 100;32;68(136 來源、816 probe) | prompt bootstrap | 已完成 | 不適用 | 〔CONFIRMED〕M3 對生成音訊的 4 kHz 低通有來源交互 +.304 [.217, .397],不是音量造成 | 人類偏好;NFT 退化的因果;任意頻寬下的推論 |

---


## 8. X06 reward-matched comparison

### 8.1 動機

NFT 的 M3 比 Base 高、CLAP 比 Base 低。這可能只是「M3 拉高的代價」,也可能是 NFT 本身產生了較差的音樂。要分辨,就要**在相同 M3 下比較品質**。另一個問題是:如果不訓練,只從 Base 多抽幾首、依 M3 挑最好的一首(best-of-N),M3 能提升多少、品質會不會一起掉?

### 8.2 方法與控制變因

- **候選池**:{Base、Expr4 A1 DDPO、Expr4 A3 NFT} × D100 前 50 題 × 每題 32 個 seed(k0–31),CFG 1,共 4,800 首;每首算 M3、CLAP、頻譜特徵與 VGGish/PaSST embedding〔PREREG X06_bonpool〕。
- **Best-of-N**:N ∈ {1, 2, 4, 8, 16, 32},依 M3 選出;用「精確子集期望」計算(U 統計量),因為直接把 32 首代入經驗分布會低估〔EXPR4_EXTENSION_MATH §5〕〔REPORT_ASSETS 圖表說明〕。
- **Reward-matched 配對**:只在兩臂共同的 M3 區間內,把 NFT 與 Base 的候選依 M3 配對,容差 .05 / .10 / .25 / .50〔PHASE2_RESULTS_2026-12-19〕。
- **控制**:同一批 prompt、同一組 seed 表、同一 sampler;checkpoint 為 Expr4 正式第 200 輪(訓練 seed 42)。執行於 lane 0(RTX 5090)〔PREREG lane 排程〕。

### 8.3 結果

**Best-of-N(N = 1 → 32)**〔REPORT_ASSETS X06〕

| 模型 | 選出樣本的 M3 | 選出樣本的 CLAP |
|---|---|---|
| Base | −0.824 → 0.238 | 0.237 → 0.235 |
| DDPO(Expr4 A1) | −0.807 → 0.284 | 0.227 → 0.233 |
| NFT(Expr4 A3) | −0.473 → 1.340 | 0.119 → 0.169 |

**共同 M3 支持內的配對**〔PHASE2_RESULTS_2026-12-19〕
- NFT 只有 637 / 1,600 個候選落在兩臂共同的 M3 區間,Base 是 1,598 / 1,600。
- 容差 .05、.10、.25、.50 分別配到 362、477、577、670 對,約佔每臂 22.6–41.9%。
- 在相同 M3 下,NFT 的配對 CLAP 差為 −.109 至 −.103,四個容差的區間都低於 0。

![X06 best-of-N](assets/figures/d_x06_bon.png)
> 圖 8-1:50 個 D100 prompt × 每模型 32 個候選,依 M3 做 best-of-N 後選出樣本的 M3、CLAP、KL-PaSST 與頻譜重心(95% prompt CI)。Base 與 DDPO 選樣後 M3 明顯上升而 CLAP 幾乎不變;NFT 的 M3 從一開始就較高,但不管 N 多大,CLAP 都明顯低於 Base,重心停在約 600–700 Hz。Base 的重心也隨 N 下降,說明 M3 選樣同樣偏向較暗的樣本,只是仍留在 Base 自己的分布內。

### 8.4 研究意義

- **可支持**:
  - 在相同 M3 下,NFT 樣本的 CLAP 仍低約 .10,所以 **NFT 的品質損失不只是「M3 比較高」的代價**〔DESCRIPTIVE〕。
  - 只在 Base 分布內依 M3 選樣,可以讓 M3 大幅上升而 CLAP 幾乎不變;M3 本身並不會在 Base 的支持內自動帶來品質崩壞〔DESCRIPTIVE〕。
- **不能支持**:
  - 「best-of-N 一定比 RL 好」:BoN 的成本無法攤提到新 prompt,RL 可以〔EXPR4_EXTENSION_MATH §5〕。
  - 推廣到其他 checkpoint 或 seed:只用了 Expr4 正式 s42 的 A1/A3。
  - 配對子群只覆蓋每臂 22.6–41.9%,屬選樣後的比較,有選擇偏差。
  - CLAP 與 M3 共用 encoder,不是完全獨立的品質量測;人類偏好未知。

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| X06_bonpool(BoN 與 reward-matched 配對) | 訓練 42;生成 k0–31 | RTX 5090 | Expr4 A1 / A3 第 200 輪 + Base | 50 prompt × 32 候選 × 3 模型 | prompt bootstrap | 已完成 | 不適用 | 〔DESCRIPTIVE〕相同 M3 下 NFT 的 CLAP 仍較低(−.109 至 −.103) | BoN 優於 RL;其他 seed / checkpoint;人類偏好 |


## 9. 跨 GPU 重現結果（RTX 5090 vs RTX 5070 Ti）

### 9.1 動機

Phase 2 前半段的實驗都在 RTX 5090 上跑；12/20 起加入第二張卡 RTX 5070 Ti。這一章要回答兩個問題：

1. **結論是否依賴特定 GPU？** 例如正式 NFT 的品質退化，會不會只是 5090 上的數值現象？
2. **兩張卡能不能並行使用？** 如果「處理臂 − 同卡 Base」的效果在兩張卡上一致，5070 Ti 就能當平行算力，排程不必全部擠在 5090。

### 9.2 方法與控制變因

- **訓練端重現：** 同一設定（相同 config、seed、訓練指紋與輪數）分別在兩張卡上訓練、生成、評分。每張卡都有自己的 Base（同卡 Base）。
- **比較量：** 各卡的「處理臂 − 同卡 Base」，以及 DiD =（5090 的 Δ）−（5070 Ti 的 Δ），以 prompt 配對計算。
- **不跨卡直接比單臂：** 兩張卡的波形不逐位元一致。300 對同設定音檔的最大波形差為 .913，各對最大差的中位數為 .080〔PHASE2_WS2_2026-12-20〕。
- **推論端對照（inference only）：** 同一個 checkpoint（Expr4 的 A3 NFT 與 A1 DDPO）只在兩張卡上重新生成並評分，不重訓。
- **評估器 parity：**
  - 5090 已簽收的 32 段固定 WAV 拿到 5070 Ti 上跑 CLAP，最大分差 2.90694e−7，低於門檻 .001〔PHASE2_WS2_2026-12-20〕。
  - 另外在 RTX 4050 上用相同 checkpoint 與 32 段 WAV，CLAP 最大差 .004744，超過 .001，所以正式評估不使用 4050，門檻也沒有調整〔PHASE2_RESULTS_2026-12-19 §NFT 2×2 與跨機評估〕。

### 9.3 結果

| 對比 | 5090 ΔFAD | 5070 Ti ΔFAD | DiD ΔFAD | DiD ΔM3 |
| --- | --- | --- | --- | --- |
| A3 NFT checkpoint，只推論 | +6.713 [+4.808,+8.090] | +6.706 [+4.788,+8.111] | +.007 [−.104,+.122] | −.000 [−.016,+.017] |
| A1 DDPO checkpoint，只推論 | −.420 [−.806,−.049] | −.521 [−.937,−.144] | +.101 [+.010,+.187] | +.008 [−.009,+.027] |
| 正式 NFT s42，R03／R01 | +7.886 [+5.937,+9.414] | +8.626 [+6.449,+10.301] | −.740 [−1.381,−.156] | −.103 [−.244,+.044] |
| 正式 NFT s42，三次重跑平均 | +8.694 [+6.636,+10.269] | +7.766 [+5.791,+9.286] | +.928 [+.324,+1.537] | +.057 [−.065,+.187] |
| NFT c=1 s42，200 輪 | +.464 [+.042,+.794] | +.448 [+.027,+.817] | +.016 [−.113,+.138] | −.006 [−.030,+.017] |
| NFT c=1 s43，200 輪 | +.288 [−.248,+.698] | +.289 [−.199,+.647] | −.001 [−.155,+.148] | +.003 [−.018,+.025] |
| NFT c=1 s44，200 輪 | −.221 [−.589,+.093] | −.214 [−.582,+.116] | −.007 [−.140,+.116] | −.015 [−.034,+.003] |
| NFT c=1 s42，600 輪 | +.861 [+.353,+1.284] | +.799 [+.282,+1.208] | +.062 [−.110,+.270] | −.014 [−.057,+.027] |
| NFT c=3 s42，600 輪 | +.349 [+.115,+.541] | +.294 [+.035,+.486] | +.055 [−.046,+.162] | −.010 [−.029,+.010] |
| AR-pi δ=1.2e-3 s43 | +.855 [+.044,+1.514] | +.877 [+.106,+1.524] | −.022 [−.193,+.144] | −.026 [−.049,−.002] |
| AR-pi δ=1.2e-3 s44 | +.164 [−.440,+.673] | +.149 [−.498,+.676] | +.014 [−.194,+.234] | +.103 [+.072,+.135] |
| DDPO β=.04 s42，R04／R02 | −.461 [−.952,+.040] | −.443 [−.832,−.061] | −.018 [−.384,+.438] | −.249 [−.357,−.150] |
| c=3 − c=1，600 輪（卡內比較） | −.512 [−.836,−.148] | −.505 [−.789,−.157] | — | — |

〔tables/cross_gpu〕。「三次重跑平均」在 5090 為 1686、rep2、rep3，在 5070 Ti 為 R01、ctrl、rep3；用 tables/master_vs_base 的絕對 FAD 平均後減同卡 Base，可以重現表中數值。兩卡 Base 的差異：CLAP −.0005 [−.0035,+.0023]、FAD +.062 [−.009,+.138]、KL +.008 [−.007,+.030]、M3 +.001 [−.013,+.017]，CI 全部含 0〔tables/cross_gpu 末列〕。

**觀察：**

1. **推論端幾乎沒有卡別效應。** 同一個 A3 checkpoint 在兩張卡上的 DiD 為 FAD +.007、M3 −.000。A1 DDPO 的 DiD FAD +.101 [+.010,+.187] 雖然 CI 不含 0，但比任何處理效果小一個數量級。
2. **正式 NFT 的退化在兩張卡上都出現，幅度相近：** CLAP 約 −.13 至 −.14、FAD 約 +8、KL-PaSST 約 +.7 至 +.8〔PHASE2_INCREMENT §1〕。
   - 單一 run 配對的 DiD 為 −.740，三次重跑平均的 DiD 為 +.928，兩者方向相反。
   - 這表示卡別差異比同卡重跑的變異還小，第 10 章會詳細說明。
3. **強 reference 臂（c=1、c=3）跨卡幾乎一致。** c=1 三個 seed 的 DiD FAD 都在 ±.02 以內；s43 的 FAD 為 +.288 vs +.289，M3 為 +.297 vs +.294。
4. **M3 對執行差異最敏感。**
   - DDPO R04／R02 的 ΔM3 分別是 −.177 與 +.072，DiD −.249 [−.357,−.150]。
   - 這和 5090 上 R04 與正式 DDPO u200 之間的重跑差（M3 −.21）同一量級，所以 DDPO 的 M3 效果應視為對執行差異敏感〔PHASE2_INCREMENT §1〕。
   - AR-pi s44 的 DiD M3 也有 +.103。

![跨 GPU 重現森林圖](assets/figures/g_cross_gpu.png)
> 圖 9.1：每列是同一設定在 RTX 5090（藍）與 RTX 5070 Ti（橘）上的「處理臂 − 同卡 Base」，橫線為 95% prompt CI。兩種顏色幾乎重疊的列（c=1、c=3、只推論的 checkpoint），代表處理效果不受卡別影響。正式 NFT 在兩張卡上都明顯退化。DDPO 的 M3 在兩張卡上符號相反，所以小幅度的 M3 效果不能只靠單一 run 解讀。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 | 等級 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 正式 NFT、c=1、c=3、AR-pi、DDPO β=.04；只推論的 A1／A3 | 42–44（依列） | 5090 與 5070 Ti，各用同卡 Base | r200；c=1／c=3 另有 r600 | 每臂 100 prompts | prompt bootstrap（不含 seed 變異） | 已完成 | 各臂 GQ 見 tables/master_vs_base；DiD 本身不套 GQ | 正式 NFT 的退化不是單一 GPU 的現象；同卡 Base 的處理效果可以跨卡並用 | 跨卡逐位元重現；跨卡直接比較單臂；跨卡穩定的小幅 M3 效果 | 退化跨卡重現：CONFIRMED〔RESEARCH_HANDOFF §3〕；其餘：DESCRIPTIVE |

### 9.4 研究意義

**可支持：**

- 正式 NFT 的品質退化在兩張卡上重現，不是 5090 特有的數值問題。
- 生成與評估端的卡別差異可以忽略，前提是處理臂與 Base 同卡。因此 5070 Ti 可以作為平行算力。
- 600 輪下 c=3 − c=1 的取捨（FAD 約 −.5、M3 約 −.2）在兩張卡上重現。

**尚不能支持：**

- 「卡別完全沒有影響」。A1 的 DiD FAD +.101 與 R03／R01 的 DiD −.740 都不含 0，只是幅度落在重跑變異以內。
- |ΔM3| 約 .25 以下的效果在不同卡上同號。
- 「強 reference 讓訓練更可重現」。c=1／c=3 跨卡一致性較高，和第 12 章 B3 的「強 reference 把 policy 留在 reference 附近」相符，但這只是 HYPOTHESIS，沒有直接檢驗。

---


## 10. 同設定 rerun 的 training variability

### 10.1 動機

本報告所有的 CI 都來自 prompt bootstrap，只回答「換一批 prompt 會差多少」，不回答「同一個設定再訓練一次會差多少」。

Wave 25i 的同卡控制臂提供了第一個警訊：它和 R01 訓練指紋相同、同卡、同 seed，FAD 卻差 2.0、KL 差 .24，都超出 bootstrap CI〔PHASE2_INCREMENT §6〕。因此在做任何單一 seed 的方法比較之前，必須先量出重跑變異有多大，作為「最小可解讀效果」的參考〔PHASE2_W25K_PREREG §B〕。

這裡要分清楚兩種「再跑一次」：

- **同 seed 重跑：** 設定、seed、訓練指紋都相同。差異只能來自執行時的非決定性，再被訓練動態放大。
- **不同 seed：** 改變訓練的隨機來源。差異包含上述全部，再加上 seed 本身的效果。

### 10.2 方法與控制變因

- **設定：** 正式 NFT s42，c_ref 1e-4、LR 1e-4、200 輪。
- **5090 三次：** `P2_Q4_modern_base_s42`（1686）、`P2_VAR_nft_formal_s42_5090_rep2`、`_rep3`。
- **5070 Ti 三次：** R01、25i 控制臂（ctrl）、`P2_VAR_nft_formal_s42_ws2_rep3`〔PHASE2_W25K_PREREG §B〕。
- **訓練指紋：** formal fingerprint 都是 `6dd49a6579ea`〔NUMERICAL_AUDIT_2026-12-20 A1〕。
- **另一個對照：** R03 也是 s42 的同設定 run，但使用歸檔的舊 runtime，所以 R03 − 1686 混入了 runtime 差異。
- **不同 seed 的對照：** s43、s44 的同設定臂（5090）。
- **分解生成端的非決定性：** `P2_VAR_WS2_evd_repeat` 讓控制臂的 r200 checkpoint 重新生成並評分，k=0 用原生成種子，k=1 換新種子。**這一項的結果不在 REPORT_ASSETS 表中，未查證／PENDING**〔ROOT_CAUSE_EVIDENCE_MATRIX §H8〕。

### 10.3 結果

**絕對值（三次重跑，D100）**〔REPORT_ASSETS §Training variability〕〔tables/master_vs_base〕

| 卡 | run | FAD | KL-PaSST | M3 | CLAP |
| --- | --- | --- | --- | --- | --- |
| 5090 | 1686 | 18.01 | 2.58 | −1.376 | .0816 |
| 5090 | rep2 | 13.63 | 2.35 | −.579 | .119 |
| 5090 | rep3 | 14.55 | 2.43 | −.772 | .106 |
| 5090 | **run 間 SD** | **2.31** | **.114** | **.416** | **.0189** |
| 5070 Ti | R01 | 15.39 | 2.53 | −1.068 | .0901 |
| 5070 Ti | ctrl | 13.39 | 2.29 | −.835 | .123 |
| 5070 Ti | rep3 | 14.81 | 2.52 | −.992 | .0974 |
| 5070 Ti | **run 間 SD** | **1.03** | **.135** | **.119** | **.0171** |

**同卡兩兩比較（prompt 配對）**〔tables/training_variability〕

| 對比 | ΔFAD | ΔKL-PaSST | ΔM3 |
| --- | --- | --- | --- |
| 5090 rep2 − 1686 | −4.379 [−6.452,−2.479] | −.225 [−.373,−.083] | +.798 [+.539,+1.071] |
| 5090 rep3 − 1686 | −3.455 [−5.207,−1.886] | −.150 [−.276,−.023] | +.604 [+.381,+.837] |
| 5090 rep3 − rep2 | +.924 [+.344,+1.584] | +.075 [+.001,+.159] | −.194 [−.330,−.049] |
| 5090 R03（舊 runtime）− 1686 | −3.420 [−5.217,−1.753] | −.200 [−.314,−.080] | +.205 [−.086,+.494] |
| 5070 Ti ctrl − R01 | −2.000 [−2.881,−1.168] | −.241 [−.334,−.153] | +.233 [+.092,+.377] |
| 5070 Ti rep3 − R01 | −.580 [−1.231,+.018] | −.015 [−.084,+.052] | +.076 [−.044,+.200] |
| 5070 Ti rep3 − ctrl | +1.420 [+.803,+2.200] | +.226 [+.145,+.314] | −.157 [−.270,−.049] |

**同 seed 重跑與不同 seed 的差別**

- **同 seed：退化每次都出現，但幅度與 M3 符號不穩定。**
  - s42 的 7 個同設定 run（兩張卡，含 R03）在第 200 輪的 ΔFAD 全部 ≥ +6.626，CI 都大於 0。
  - 同一批 run 的 ΔM3 卻從 −.548（1686）到 +.249（rep2）都有〔ROOT_CAUSE_EVIDENCE_MATRIX §2〕〔tables/master_vs_base〕。
- **同 seed 的軌跡在前期幾乎一致，後期才分開。**
  - 5090 三次重跑的 `reference_deviation` 都在第 134 輪首次超過 1e-2，第 101–200 輪的中位數也相近：.00683／.00648／.00704。
  - 最後一輪的值則是 1.47、1.26、1.67〔NUMERICAL_AUDIT_2026-12-20 A2〕。
- **不同 seed：差異更大，連 M3 的方向都不同。** 同設定的 s43、s44（5090）退化較輕，M3 反而大幅上升：
  - s43：ΔFAD +4.572 [+2.943,+5.902]，ΔM3 +1.170 [+.948,+1.378]；
  - s44：ΔFAD +2.711 [+1.480,+3.894]，ΔM3 +1.094 [+.924,+1.262]〔tables/master_vs_base〕；
  - s43 的 `reference_deviation` 首次超過 1e-2 在第 82 輪，s44 在第 188 輪〔NUMERICAL_AUDIT A2〕。
- **DDPO 也有同樣的現象。** R04 與正式 DDPO u200 的 M3 重跑差為 −.21；R04（5090）與 R02（5070 Ti）的 ΔM3 分別是 −.177 與 +.072〔PHASE2_INCREMENT §1〕。
- **最小可解讀效果：** 5090 同設定重跑的 FAD 全距為 18.0 − 13.6 = 4.4。單一 seed 的臂間差異若小於這個值，不能解讀成方法效果〔REPORT_ASSETS Notes〕〔PHASE2_W25O_PREREG §分析 4〕。
  - 早先依 ctrl − R01 估計約 2 FAD〔PHASE2_INCREMENT §6〕，加做重跑後改為 4.4〔ROOT_CAUSE_EVIDENCE_MATRIX §5 第 6 點〕。

![同設定重跑的訓練變異](assets/figures/h_training_variability.png)
> 圖 10.1：正式 NFT s42 以相同訓練指紋在每張卡上重跑三次的絕對 FAD、KL-PaSST、M3、CLAP，誤差棒是 95% prompt CI，虛線是同卡 Base。三次重跑都遠離 Base，退化本身穩定出現；但同卡 run 之間的差距（5090 的 FAD 從 13.6 到 18.0）明顯大於單一 run 的 prompt CI。每卡只有 3 個 run，SD 本身的估計也很粗。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 | 等級 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 正式 NFT（c 1e-4、LR 1e-4）同指紋重跑 | 42（每卡 3 次）；對照 s43、s44 | 5090、5070 Ti | r200 | 每 run 100 prompts；每卡 3 個 run | prompt bootstrap；run 間 SD 為描述統計 | 已完成（`P2_VAR_WS2_evd_repeat` 的分解：PENDING） | 7 個 run 全部 GQ FAIL | prompt CI 低估訓練變異；退化在每次重跑都出現 | 把小於 4.4 FAD 的單一 seed 差異當成方法效果；以單一 run 判定正式 NFT 的 M3 方向；變異來源的拆解 | prompt CI 低估訓練變異：CONFIRMED〔RESEARCH_HANDOFF §3〕；SD 數值：DESCRIPTIVE |

### 10.4 研究意義

**可支持：**

- 正式 NFT 的品質退化不是偶發，7 次同設定 run 全部退化。
- prompt bootstrap 的 CI 明顯低估了重跑變異。因此本報告所有單一 seed 的臂間差異都要以約 4.4 FAD 為參考線。
- 「正式 NFT 讓 M3 上升或下降」這個問題，用單一 run 無法回答：同 seed 重跑就可能反號，不同 seed 的差異又更大。所以複驗的單位必須是**多個訓練 seed**，不是同 seed 多跑幾次。草稿已決定不再加跑 s42 重跑〔ROOT_CAUSE_EVIDENCE_MATRIX §H9〕。

**尚不能支持：**

- 變異的來源。PHASE2_INCREMENT §6 把它歸因於「GPU 非決定性加上 NFT 動態放大」，但生成端與評估器是否完全決定性，要等 `P2_VAR_WS2_evd_repeat` 的結果，在那之前是 HYPOTHESIS。
- 每卡 n=3 的 SD 不夠精確，不能拿來計算正式的檢定力。
- R03 − 1686 的 −3.420 同時混有 runtime 差異，不能單獨當作重跑變異。

---


## 11. Q4 Learning Rate × Reference 實驗

### 11.1 動機

正式 NFT（LR 1e-4、c_ref 1e-4）在 200 輪內明顯退化。直覺上有兩個旋鈕可以調：

- 把步長調小，也就是降低 LR；
- 把 reference 拉緊，也就是加大 c。

問題是，這兩者的效果是可加的、可互相替代的，還是有非加性的交互作用？預註冊的 2×2 factorial 就是要回答這個問題〔PHASE2_AMENDMENT〕。

**強 reference 係數 c\*=1 的選定方式：** 在既有高 LR 軌跡中篩選 c ∈ {.001, .01, .1, 1}，c=1 是唯一通過 Base 篩選點估計的係數。它相對 Base 為 CLAP +.00483、FAD +.47880、KL −.00736，FAD 距界限只剩 .0212〔PHASE2_Q4_SELECTION〕。其他係數的劑量資料見第 16 章。

### 11.2 方法與控制變因

- **兩個因子：** LR {4e-5（低）, 1e-4（高）} × reference {c=1e-4（弱）, c=1（強）}。
- **seeds：** s42、s43、s44；全部在 RTX 5090 上執行，每臂 200 輪。
- **固定不變的設定：** 800 rollouts、G4、每 clip 4 個 timestep、LoRA r8/α8、CFG 1、50 步、同一 D100 與評估條件〔PHASE2_Q4_SELECTION〕〔PHASE2_W25O_PREREG §既有矩陣〕。
- **s42 四格：** 全部使用新版 runtime 的重跑，即 lowweak_s42、lr4e5_ref1、1686、highstrong_s42〔tables/q4_factorial 表頭〕。
- **s43／s44 八臂：** 作業 `1700`–`1702`、`1710`–`1714` 全部 PASS，trainer digest 相同（`e37b0216`）〔PHASE2_INCREMENT §4〕。
- **對比定義：**
  - LR 主效果 = 低 LR − 高 LR；
  - reference 主效果 = 強 − 弱；
  - 交互作用 = 低 LR 下的 reference 效果 − 高 LR 下的 reference 效果〔PHASE2_W25EF §Q4〕。
- **長程 gate：** 預先寫定，強 reference 臂要在兩個 seed 上對 Base 通過 GQ，才放行 600 輪四臂與 s45〔PHASE2_INCREMENT §4〕〔PHASE2_W25EF §遠端接續〕。

### 11.3 結果

**各格對同卡 Base 的結果**〔tables/master_vs_base〕〔tables/matched_lr〕

| seed | 低 LR／弱 | 低 LR／強 | 高 LR／弱 | 高 LR／強 |
| --- | --- | --- | --- | --- |
| 42 ΔFAD | +.336 [−.068,+.654] | +.305 [+.009,+.576] | **+11.306 [+8.624,+13.618]** | +.464 [+.042,+.794] |
| 42 ΔM3 | +.182 | +.107 | −.548 | +.196 |
| 43 ΔFAD | −.216 [−.787,+.321] | −.094 [−.470,+.226] | **+4.572 [+2.943,+5.902]** | +.288 [−.248,+.698] |
| 43 ΔM3 | +.351 | +.188 | +1.170 | +.297 |
| 44 ΔFAD | −.119 [−.458,+.174] | −.136 [−.452,+.138] | **+2.711 [+1.480,+3.894]** | −.221 [−.589,+.093] |
| 44 ΔM3 | +.154 | +.085 | +1.094 | +.139 |
| GQ（s42／s43／s44） | FAIL／FAIL／NONINF | FAIL／FAIL／NONINF | FAIL／FAIL／FAIL | FAIL／FAIL／NONINF |

**主效果與交互作用**〔tables/q4_factorial〕

| seed | 對比 | ΔCLAP | ΔFAD | ΔKL-PaSST | ΔM3 |
| --- | --- | --- | --- | --- | --- |
| 42 | LR 主效果 | +.0737 [+.0581,+.0893] | −5.564 [−6.710,−4.213] | −.444 [−.555,−.338] | +.321 [+.137,+.509] |
| 42 | reference 主效果 | +.0765 [+.0606,+.0921] | −5.437 [−6.603,−4.140] | −.451 [−.566,−.339] | +.334 [+.148,+.524] |
| 42 | 交互作用 | −.1550 [−.1859,−.1245] | +10.810 [+8.195,+13.044] | +.929 [+.709,+1.157] | −.820 [−1.194,−.456] |
| 43 | LR 主效果 | +.0359 [+.0222,+.0498] | −2.585 [−3.201,−1.769] | −.171 [−.278,−.068] | −.464 [−.570,−.351] |
| 43 | reference 主效果 | +.0371 [+.0220,+.0517] | −2.081 [−2.749,−1.334] | −.200 [−.314,−.096] | −.518 [−.629,−.403] |
| 43 | 交互作用 | −.0779 [−.1029,−.0532] | +4.406 [+3.076,+5.542] | +.351 [+.157,+.565] | +.711 [+.491,+.918] |
| 44 | LR 主效果 | +.0079 [−.0039,+.0202] | −1.373 [−1.937,−.779] | −.084 [−.171,+.002] | −.497 [−.579,−.413] |
| 44 | reference 主效果 | +.0101 [−.0008,+.0216] | −1.475 [−2.056,−.852] | −.098 [−.184,−.016] | −.512 [−.594,−.430] |
| 44 | 交互作用 | −.0225 [−.0451,−.0003] | +2.915 [+1.754,+4.012] | +.248 [+.071,+.432] | +.886 [+.725,+1.050] |

**解讀：**

1. **品質方向在三個 seed 一致。**
   - 只有「高 LR 加弱 reference」這一格退化，其他三格的 |ΔFAD| 都 ≤ .464。
   - 三個 seed 的 FAD 交互作用都為正（+10.8、+4.4、+2.9），KL-PaSST 的交互作用也為正，CLAP 為負，CI 都不含 0。
   - 降低 LR 或加強 reference，**任一項**就足以把品質拉回 Base 附近。兩者是互相替代的，不是可加的。
2. **M3 方向依 seed 而異。** s43、s44 的「高 LR、弱 reference」臂在 D100 上的 M3 遠高於其他格（+1.170／+1.094），所以 M3 的交互作用為正。s42 的同一格（1686）M3 卻低於 Base，交互作用為 −.820〔PHASE2_INCREMENT §4〕。
3. **沒有任何一格通過 GQ。**
   - 強 reference 讓品質回到 Base 附近，並保留 +.09 至 +.30 的 M3，但沒有任何獨立的品質改善。s44 有三格是 NONINF〔PHASE2_INCREMENT §4〕。
4. **長程 gate 判定：** `1716`（低 LR）與 `1717`（高 LR）都判 `NOT_QUALIFIED`。
   - s43 低 LR 的 KL-PaSST 上界 +.077、高 LR 的 FAD 上界 +.698，都超出界限。
   - 依預註冊，600 輪四臂與 s45 不執行。這是科學停止，不是執行錯誤〔PHASE2_INCREMENT §4〕。
   - 對應的 Q4 600 輪共 14 個 item，永遠不會執行〔RESEARCH_HANDOFF §2〕。
5. **來源之間的差異（照實記錄）：** s42 的 FAD 交互作用有三個版本。
   - 四格都用新版重跑時為 +10.810〔tables/q4_factorial〕，本報告採用這個版本；
   - 低弱、高強兩格改用早期 runtime 的 T06／T09 時為 +10.725 [8.120,12.986]；
   - 以 R03 作為高 LR、弱 reference 格時為 +7.306 [5.582,8.738]〔PHASE2_W25EF §Q4〕。
   - 三者方向相同，但幅度取決於選哪個 run 當基線。1686 的 FAD（18.0）位在 5090 重跑全距的上緣（第 10 章），所以 s42 的幅度可能偏大。

![Q4 交互作用圖](assets/figures/f_q4_interaction.png)
> 圖 11.1：三欄是三個 seed，四列是 ΔFAD、ΔKL-PaSST、ΔM3、ΔCLAP。藍線是弱 reference（c=1e-4），橘線是強 reference（c=1），橫軸是 LR，誤差棒是 95% prompt CI。品質指標上，只有「高 LR、弱 reference」偏離 Base，兩條線呈發散形狀，代表正的交互作用。M3 列中 s42 和 s43／s44 方向相反，說明 reward 的變化方向不能從單一 seed 推論。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 | 等級 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NFT 2×2：LR {4e-5, 1e-4} × c {1e-4, 1} | 42、43、44 | 5090 | r200 | 每臂 100 prompts；每格 3 seeds | prompt bootstrap（不含 seed 變異） | 已完成；長程 gate NOT_QUALIFIED（預註冊停止） | 12 格全部未通過（3 格 NONINF） | 退化需要「高 LR 且弱 reference」；LR 與 reference 在品質上互相替代 | 最佳 LR 或 c；強 reference 「改善」品質；高 LR、弱 reference 的 M3 方向；600 輪行為 | 品質方向：CONFIRMED（3 seeds）〔RESEARCH_HANDOFF §3〕；交互作用幅度與 M3：DESCRIPTIVE |

### 11.4 研究意義

**可支持：**

- NFT 在 ACE-Step 1.5 上的退化不是「NFT 一定會崩」，而是要「步長大」和「約束弱」同時成立才會發生。
- 第 12 章的 B3 給出了機制面的對應：正式 c=1e-4 的 reference 梯度只有 policy 梯度的約萬分之一，等同沒有約束；一旦把 c 調大，它就成為與 drift 成正比的回復力〔PHASE2_INCREMENT §5〕。

**尚不能支持：**

- 「強 reference 是更好的方法」。它只做到不退化，沒有通過 GQ 的獨立改善要求。
- 最佳的 LR 或 c 值。目前只有兩個水準。
- 長程行為。Q4 的 600 輪沒有執行；固定 c=1 的 600 輪資料見第 16 章。
- 交互作用的幅度（2.9 到 10.8）。只有三個 seed，而且受基線 run 的選擇影響。

---


## 12. NFT B3 gradient decomposition

### 動機

正式 NFT(c_ref = 1e-4、LR 1e-4)在 200 輪內出現 reward hacking 與品質崩壞。最直接的假說是「reference 項太弱，對 drift 沒有約束力」(H2)。理論尺度分析預測，正式設定下 reference 梯度對 policy 梯度的比值約為 $6.4\,c\sqrt{D}$,就算取全程最大的 D = 1.565,也只有 8e-4〔EXPR4_EXTENSION_MATH.md §2.2〕。B3 的目的是用真模型的 checkpoint 直接量測這件事，而不是只靠近似推導：

1. 在一步更新中,reference 項到底佔多少?
2. 它的方向是把參數拉回 reference(回復),還是與 policy 梯度無關?
3. 把係數加大到 c = 1 時，效果如何隨訓練進度(drift)改變?

### 方法與控制變因

- **量測方式**:載入真實 checkpoint 的 LoRA 與完整 AdamW 狀態(moments、step、betas、weight decay),分別算 policy 梯度 g_pol(c = 0 的 `nft_loss`)與 reference 梯度 g_ref(未加權的 ∇MSE)。報告三個量:
  - 梯度比 c·|g_ref|/|g_pol|(pooled);
  - cos(g_pol, g_ref),負值代表 reference 項與 policy 推力方向相反;
  - 用真實 AdamW 做一步 replay,看位移相對 c = 0 的變化 |d_c − d_0|/|d_0|〔PHASE2_INCREMENT_2026-12-20.md §5〕。
- **固定的部分**:正式 train order 的前 4 個 prompt、G = 4;一步 replay 只用前 2 個 prompt;checkpoint 0/50/200。round 0 時 current = reference,g_ref = 0,所以兩個指標都是 0〔同上〕。
- **改變的部分**:seed(42/43/44)、訓練設定、checkpoint 輪數，以及 replay 時的係數 c。訓練設定有兩種:弱 reference(正式設定 c = 1e-4、LR 1e-4,也就是 Q4 的「高 LR 弱 ref」格)與以 c = 1 訓練的強 reference 臂。
- **執行**:wave 25j,四個 item 全部 PASS,在 RTX 5090 上每個約 4 分鐘。c = 1 時的線性重建誤差最大為 .0058–.0084,低於 tolerance .05〔PHASE2_INCREMENT_2026-12-20.md §5〕。
- **輸入的性質(重要)**:NFT B3 的輸入是固定的 round-0 old-policy rollout,也就是 Base 的 stock-ODE 樣本，每個 checkpoint 都重複使用。所以它**不是 on-policy 量測**;分析輸出裡的 `on_policy*` 標籤就是指這個意思〔PHASE2_DDPO_B3_PREREG.md §8 Amendment A2〕。

### 結果

| run | ckpt | 梯度比 c=1e-4 | 位移變化 c=1e-4 | 梯度比 c=1 | 位移變化 c=1(中位,範圍) | cos(g_pol, g_ref) |
|---|---|---|---|---|---|---|
| s42 弱 ref(正式) | 50 | 7.3e-6 | .0024 | .073 | .040 [.030,.050] | −.08 |
| s42 弱 ref(正式) | 200 | 1.5e-4 | .0007 | 1.55 | .258 [.232,.283] | −.26 |
| s43 弱 ref | 200 | 1.0e-4 | .0022 | 1.01 | .385 [.331,.439] | +.04 |
| s44 弱 ref | 200 | 7.2e-5 | .0020 | .719 | .355 [.281,.429] | −.12 |
| s43 以 c=1 訓練 | 200 | 2.1e-5 | .0022 | .206 | .093 [.067,.120] | −.21 |
| s44 以 c=1 訓練 | 200 | 1.1e-5 | .0028 | .105 | .046 [.032,.059] | −.35 |

〔PHASE2_INCREMENT_2026-12-20.md §5;round 50 的完整列也在該節〕。方括號是 2 個 replay prompt 的範圍，不是統計信賴區間。

- **正式係數等同不存在**:c = 1e-4 時，三個 seed、五個 run 的梯度比最多約 .016%,一步位移變化最多 .28%,預註冊的兩條 c = 1e-4 標準全部重現〔同上，結論 1〕。另一組 R03 u200 的比值為 .0104–.0190%〔ROOT_CAUSE_EVIDENCE_MATRIX.md H2,引 PHASE2_W25EF.md〕。
- **c = 1 的作用隨 drift 增大**:弱 reference 訓練到 round 200 時，梯度比 .7–1.5,c = 1 會讓一步位移改變 26–39%;round 50 只有 1–9%,未達預註冊的 10%〔同上，結論 2、4〕。
- **強 reference 會自我限制**:以 c = 1 訓練的 run,round 200 的梯度比只有 .1–.2,位移變化 5–9%。原因是 policy 一直被留在 reference 附近，所以 reference 梯度本身就小〔同上，結論 3〕。
- **AdamW 分解**:在 25q 的 bank 輸入上，正式 NFT 一步位移的主要成分是歷史 moment(佔比 .85–.99),當前梯度佔 .13–.44,weight decay ≈ 0〔ddpo_vs_nft_b3_table.md,NFT c 1e-4 bank 列〕。這些成分彼此不正交，佔比不能相加。
- **來源間的不一致**:X08 的固定向量估計是 .042%、cos −.809,B3 s42 round 200 是 .015%、cos −.26。兩者都 < .1%,但 cos 的大小差很多，方法與 prompt 數也不同〔ROOT_CAUSE_EVIDENCE_MATRIX.md §5 第 2 點〕。

![B3 真模型梯度分解](assets/figures/e_b3_gradients.png)
> 圖 12-1:由左到右依序是 c = 1 的梯度比、c = 1 的一步 AdamW 位移變化、正式 c = 1e-4 的梯度比(實心)與位移變化(空心),以及逐 prompt 的 cos。第三格所有點都在 0.1%/1% 的預註冊界線之下，代表正式 reference 項幾乎沒有作用。第一、二格的弱 reference run 在 round 200 大幅上升，以 c = 1 訓練的 run 則維持低值。限制:只有 4 個 prompt,而且輸入是 Base 樣本，不是 checkpoint 自己的樣本。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| NFT B3:正式 c=1e-4 與 c=1 訓練臂 | 42/43/44 | RTX 5090 | 0/50/200 | 4 prompt × G4;replay 2 prompt | 無(只有 prompt 間範圍) | 已完成 | 不適用(不是品質評估) | 正式 c=1e-4 在一步更新中可忽略;c=1 的回復力隨 drift 增大 | reference 方向是否「正確」;一步結果能否代表 200 輪累積;on-policy 樣本上的數值 |

證據等級:**DESCRIPTIVE**。預註冊時就標為描述性量測，三個 seed 都重現;交接檔把它記為 CONFIRMED(3 seeds、一步局部)〔RESEARCH_HANDOFF_LATEST.md〕。

### 研究意義

- **可支持**:正式設定下，NFT 的 reference 項比 policy 梯度小約四個數量級，實際上沒有約束 drift〔PHASE2_INCREMENT_2026-12-20.md §5 結論 5〕。這和 c 的劑量反應、Q4 的 reference 主效果方向一致〔ROOT_CAUSE_EVIDENCE_MATRIX.md H2〕。加大 c 後,reference 項表現為與 drift 成正比的回復力，這是第 17 章 adaptive reference 的直接依據。
- **不能支持**:
  - 「加強 reference 就能讓 NFT 優於 Base」:reference 錨定的是 Base,最多只能把輸出拉回 Base。
  - 長程因果:AdamW 的歷史 moment 會平滑單步差異。
  - 「on-policy 下的比值也一樣小」:輸入是 Base 樣本。不過理論上限用的是 log 中最大的 on-policy D,算出來仍 ≤ 8e-4〔EXPR4_EXTENSION_MATH.md §2.2〕,所以正式係數可忽略這個結論對輸入分布不敏感(推論，未另行量測)。

---


## 13. DDPO symmetric B3

### 動機

正式 DDPO(β = .04、LR 6e-4)200 輪後品質大致維持在 Base 附近，正式 NFT 則崩壞。自然的問題是:**DDPO 比較穩定，是不是因為它的 KL 約束比 NFT 的 c = 1e-4 有效?**〔PHASE2_DDPO_B3_PREREG.md §1〕預註冊把這個問題拆成兩部分:

- **B3 能回答的(局部、一步)**:正式 β·∇KL 佔 DDPO 一步更新多少、是否回復，以及是否比 NFT 大一個數量級以上。
- **B3 不能回答的(因果)**:DDPO 穩定是否「因為」這個約束。替代解釋包括 policy 梯度本身小且被雜訊主導(低 SNR)、AdamW 正規化下位移較小、score-function 訊號弱。這些要靠 T13(β = 0)、β 反轉、matched LR 等訓練介入來分辨〔同上〕。

### 方法與控制變因

- **Targets(唯讀)**〔PHASE2_DDPO_B3_PREREG.md §3.1〕:

| item | 訓練 GPU | 角色 |
|---|---|---|
| `P2_B3_DDPO_smoke` | 5090 | 工程煙霧測試 |
| `P2_B3_DDPO_s42_R04` | 5090 | **主要 seed 42** |
| `P2_B3_DDPO_s43_u600`、`_s44_u600` | 5090 | 主要 seed 43、44(600 輪 run 的 0–200 輪 checkpoint) |
| `P2_B3_DDPO_s42_formal` | 5070 Ti | 輔助(跨 GPU 描述),不計入判準 |
| `P2_B3_DDPO_s45_b04`、`_s46_b04` | 5090 / 5070 Ti | 輔助 seed,不計入判準 |
| `P2_B3_BANK_nft_s42_R03`、`_s43`、`_s44` | 5090 | NFT 正式設定，在共用 Base 輸入上量測 |

- **共同設定**:checkpoint 0/50/100/200、4 個固定 prompt(與 NFT B3 相同)、G = 4、grid j ∈ {4, 17, 31, 43}、一步 replay 用 2 個 prompt、linearity tolerance .05。DDPO replay 的係數階梯是 β ∈ {0, .004, .02, .04, .4, 4}。所有 replay 都還原真實 AdamW 狀態，沒有用 SGD 近似〔同上 §3.1、§3.4〕。
- **診斷卡**:依 Amendment A1,全部改在 RTX 5070 Ti 上 replay。這是純排程變更，判準與程式都沒有改〔同上 §7〕。
- **三種輸入標籤的實際意義**(解讀結果前必讀):
  - **DDPO `on_policy`**:在每個 checkpoint 用自身 LoRA、固定 SDE 雜訊，決定性地重新產生軌跡，再算 M3 與 group advantage。它是「round R+1 會抽到的分布」的固定樣本，不是訓練當下的 rollout〔同上 §3.3〕。
  - **NFT `on_policy*`**:沿用 NFT B3 的輸入，也就是每個 checkpoint 都重用 Base 的 stock-ODE 樣本，**不是 on-policy**。所以 E1 實際比較的是「DDPO on-policy 比值」對「NFT 在 Base 輸入上的比值」〔同上 §8 Amendment A2 C2〕。
  - **`bank`**:Base 在相同 prompt、seed 下的軌跡，DDPO 與 NFT 共用，是 **off-policy** 的同輸入比較。NFT 的 clean sample 取 SDE 最終狀態 x_K,帶有最後一步的雜訊(σ_49 ≈ .014)〔同上 §8〕。
- **預註冊判準(門檻凍結)**〔同上 §4〕:
  - E1:checkpoint 50/200 上 DDPO 的 β|g_KL|/|g_pol| ≥ 10 × NFT 的 c|g_ref|/|g_pol|;
  - E2:round 200 時 β = .04 相對 β = 0 的位移變化 ≥ 1%;
  - E3:round 200 時，兩個 replay prompt 的一階項 g_KL·(d_β − d_0) 都 < 0(回復);
  - A1(反對):三個 checkpoint 的比值都 < 1e-3,且位移變化都 < 1%。
  - 判定:≥ 2 個主要 seed 滿足 E1∧E2∧E3 為 SUPPORTED;主要 seed 完成少於 2 個為 PENDING。
- **失敗處理**:依 Amendment A2 C1,只讀 STATUS 為 PASS 且沒有 failures 的 item;其餘列為 failed_items,不進判準〔同上 §8〕。

### 結果

**完成狀態**〔STAGE_SUMMARY.json〕〔RESEARCH_HANDOFF_LATEST.md〕

- 已納入分析:smoke(PASS)、s42_formal、s43_u600、s44_u600、s45_b04、s46_b04、BANK s42_R03、BANK s43、BANK s44。依 12/20 21:31(台灣時間)的自動建置,`missing_items` 為空。交接檔較早的快照仍把 BANK s43 記為執行中、s44 記為排隊。
- **`P2_B3_DDPO_s42_R04`:FAIL(正式失敗)**。預註冊的數值 guard `gradient_linearity` 未通過，最大線性誤差 .107 > .05(job 1762,RTX 5070 Ti)。依 A2/C1 不進分析、**不重跑**;要重做必須換新 ID 並重新審查〔RESEARCH_HANDOFF_LATEST.md〕。

**機械判定**〔STAGE_SUMMARY.json〕

- 整體:**SUPPORTED(DESCRIPTIVE)**,也就是「正式 KL 項是 DDPO 一步更新中主動且回復性的部分」。
- 實際計入的主要 seed:43、44,剛好是判定所需的最低數量。
- **seed 42:`PENDING (DDPO B3 missing)`**,因為主要 item R04 FAIL。s42_formal 是輔助 item,依預註冊不能替代它。
- s43、s44 都是 E1 = E2 = E3 = True、A1 = False。

**主要數字(round 200 除非另註;方括號為 prompt 間 min–max)**〔ddpo_vs_nft_b3_table.md〕〔ddpo_vs_nft_b3_summary.json〕

| item | 角色 | on-policy 比值 r50 / r200 | 位移變化 r200(E2) | 一階項 r200(E3) | cos r200 | 一步位移 \|d\| r200 |
|---|---|---|---|---|---|---|
| DDPO s43(5090 訓練) | 主要 | 3.72e-2 / 5.48e-2 | .0148 [.0115,.0180] | 兩個 prompt 都 < 0(最大 −1.4e-6) | −.16 | .326 |
| DDPO s44(5090 訓練) | 主要 | 3.48e-2 / 6.73e-2 | .0104 [.0101,.0107] | 兩個 prompt 都 < 0(最大 −1.4e-6) | −.06 | .326 |
| DDPO s42 正式(5070 Ti 訓練) | 輔助 | 3.02e-2 / 5.03e-2 | .0404 [.0107,.0701] | 都 < 0 | −.06 | .317 |
| DDPO s45 | 輔助 | 7.86e-2 / 4.78e-2 | .0083 [.0082,.0084] | 都 < 0 | +.00 | .385 |
| DDPO s46 | 輔助 | 5.05e-2 / 5.79e-2 | .0122 [.0106,.0139] | 都 < 0 | −.01 | .294 |
| NFT c=1e-4 s43(`on_policy*`) | E1 對照 | 2.19e-5 / 1.01e-4 | .0018 | — | +.04 | .0808 |
| NFT c=1e-4 s44(`on_policy*`) | E1 對照 | 2.96e-6 / 7.19e-5 | .0017 | — | −.12 | .0972 |

- **E1(比值)**:DDPO 比值在 3e-2–8e-2 之間，比 NFT 在 Base 輸入上的比值(3e-6–1.6e-4)高兩到四個數量級。在同輸入的 bank 上，DDPO 為 2.9e-2–6.2e-2,NFT 為 3.9e-6–2.0e-4,差距同樣大〔ddpo_vs_nft_b3_table.md〕。
- **E2(位移)**:KL 項讓一步位移改變約 1.0–1.5%,剛好越過 1% 門檻。s44 的範圍下界是 .0101;輔助 seed s45 為 .0083,沒有超過 1%〔同上〕。也就是說，它「有作用」,但不是主導項。
- **E3(回復)**:所有 DDPO item 的一階項都是負的，代表 KL 項把一步更新往 reference 拉回。數值的量級是 1e-6〔ddpo_vs_nft_b3_summary.json〕。
- **cos**:DDPO 的 cos(g_pol, g_KL) 中位數落在 −.26 到 +.12,接近正交;NFT 正式 c = 1e-4 在 bank 上多為 −.13 到 −.47〔ddpo_vs_nft_b3_table.md〕。
- **AdamW 分解**:DDPO 一步位移中，歷史 moment 佔 .89–.96,當前梯度佔 .27–.46,weight decay ≤ .001;regularizer 在步長中相對 policy 的比例為 1.4e-2–8.1e-2〔同上〕。
- **參數距離與函數距離**:round 200 的 LoRA 距離,DDPO 為 17.5–17.6,NFT 為 5.7–8.4〔STAGE_SUMMARY.json〕〔NUMERICAL_AUDIT_2026-12-20.md §A3〕。但在固定 Base bank 上，速度 MSE 是 NFT .013–.032、DDPO .0029–.0034(R04 例外，為 .020)〔NUMERICAL_AUDIT_2026-12-20.md §A′〕。換句話說,DDPO 參數走得較遠，輸出函數卻離 Base 較近。一步位移 DDPO 約為 NFT 的 3–4 倍〔STAGE_SUMMARY.json〕,這部分可能主要反映 LR 6e-4 對 1e-4 的差異(推論，未分離)。

**R04 FAIL 的根因(數值稽核，CPU 階段)**〔NUMERICAL_AUDIT_2026-12-20.md §B〕〔PHASE2_W25S_NUMERICS_PREREG.md §1.4〕

- 只有一格失敗:R04 第 200 輪、prompt `e4_train_066`、c = 4,誤差 .1069。這一格的 |g_pol| 是其他格的 15 倍，逐 clip KL 梯度的抵消比為 2.5(其他格 1.0–1.4)。
- **主要候選是 bf16 autocast 下 backward 不精確線性**:
  - 真實更新對 L_pol + c·L_kl 做一次 backward,分解則是兩項分開 backward 再用 fp32 相加。
  - c = 0 時所有 item 誤差恰為 0,c > 0 時約 1.3% 且與 c 無關。
  - CPU toy 重現了這個基線特徵(fp32 約 6e-7,bf16 約 5e-3),但**沒有重現失敗格的 10 倍放大**。
- 已排除:AMP/loss scaling、gradient accumulation、clipping 位置、隨機 forward、RNG、buffer 重設、policy 路徑的 autograd graph。
- 其他通過的 DDPO item,最大線性誤差為 .018–.022〔ddpo_vs_nft_b3_summary.json〕。
- **修正版診斷**:25s 預註冊了機制重放、機械 gate,以及新 ID `P2_B3FP32_DDPO_s42_R04`(fp32)。這些結果都是 **PENDING**,可能要到 12/21 18:00 凍結後才完成。修正版只會在報告中另列一列，不取代、也不改標正式 FAIL;tolerance 不提高〔PHASE2_W25S_NUMERICS_PREREG.md §3、§5.3〕。

![梯度比 vs checkpoint](assets/b3_ddpo/fig_b3_ratio_vs_checkpoint.png)
> 圖 13-1:左圖是正式係數加權後的 regularizer/policy 梯度比。DDPO(上方一群，約 2.5e-2–8e-2)與 NFT c = 1e-4(下方，約 3e-6–2e-4)之間相隔兩到四個數量級。右圖是係數設為 1 時的未加權比值，DDPO 與 NFT 弱 reference 在 round 200 都落在 1 附近(約 .7–2)。注意 NFT 的 `on_policy*` 其實是 Base 輸入;同輸入的比較請看 bank 線。

![reference cosine](assets/b3_ddpo/fig_b3_reference_cosine.png)
> 圖 13-2:policy 梯度與 regularizer 梯度的 cos。DDPO 各線大多在 0 附近，NFT c = 1e-4 的 bank 線多為負。cos 接近 0 只代表兩個梯度方向近乎無關;「回復」的判斷依據是 E3 的一階項，不是 cos。誤差棒是 4 個 prompt 的 min–max,範圍很寬。

![AdamW 分解](assets/b3_ddpo/fig_b3_adamw_decomposition.png)
> 圖 13-3:正式係數下的一步 AdamW 位移分解(D = DDPO,N = NFT,b = bank,T = 5070 Ti 訓練)。除了 round 0,灰色的歷史 moment 都佔約九成，星號(regularizer/policy 在當前梯度中的比例)DDPO 約 1e-2,NFT 約 1e-5–1e-4。各成分不正交，長條高度不能相加。

![一步位移 vs checkpoint](assets/b3_ddpo/fig_b3_update_norm_vs_checkpoint.png)
> 圖 13-4:左圖是正式係數下的一步位移大小。DDPO(約 .3)明顯大於 NFT(約 .05–.18),這可能與兩者 LR 不同有關。右圖是 regularizer 造成的位移變化:DDPO 約在 1% 虛線附近，NFT c = 1e-4 約 .06–.2%,以 c = 1 訓練的 NFT(係數 1)約 1–9%。位移只用 2 個 replay prompt 計算。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| DDPO β=.04 B3(25q)主要 seed | 43、44 | 5090 訓練;診斷 5070 Ti | 0/50/100/200 | 4 prompt × G4 × 4 grid;replay 2 prompt | 無(min–max) | 待審查(分析已完成;未找到結果的獨立審查紀錄) | 不適用 | 正式 KL 在一步更新中主動且回復(DESCRIPTIVE,2 個 seed) | DDPO「因為」KL 而穩定;長程效應;品質 |
| `P2_B3_DDPO_s42_R04` | 42 | 診斷 5070 Ti | r200 | — | — | FAIL | 不適用 | 只能說該格數值 guard 失敗 | 用來支持或反對任何 B3 結論 |
| s42 每 seed 判定 | 42 | — | — | — | — | PENDING | 不適用 | — | — |
| R04 fp32 修正版(25s) | 42 | 5090 | r200 | — | — | PENDING | 不適用 | — | — |

### 研究意義

- **可支持(DESCRIPTIVE)**:在 s43、s44 兩個主要 seed 上,DDPO 的正式 KL 項在一步更新中有作用、方向是回復，比重比 NFT 正式 reference 大兩個數量級以上。H2 的跨方法版本因此得到局部支持:兩種方法的 reference 約束強度確實差很多。
- **不能支持**:
  - **因果**:預註冊明說，即使 E1–E3 成立也只是 HYPOTHESIS〔PHASE2_DDPO_B3_PREREG.md §5〕。DDPO β = 0 的 T13 崩潰(ΔFAD +16.186、ΔM3 −1.587)只有單一 seed、舊 runtime,屬 PRELIMINARY〔ROOT_CAUSE_EVIDENCE_MATRIX.md H2〕。matched regularization 2×2 尚未部署〔同上〕。
  - **主導性**:KL 只改變約 1–1.5% 的一步位移，一步更新仍由 AdamW 歷史 moment 主導。「DDPO 穩定主要靠 KL」這個說法目前沒有證據;低 SNR 與位移較小的解釋仍然開放。
  - **seed 42**:主要 item FAIL,判定只靠最低要求的 2 個 seed。

---


## 14. Gaussian transition KL 與 velocity reference MSE 的數學關係

### 動機

DDPO 的正則化是每一步 Gaussian transition 的 KL,NFT 的則是 velocity 對 reference 的 MSE。兩者的係數(β = .04 與 c = 1e-4)常被直接拿來比，例如「β/c = 400 倍」。這種直接比較是錯的〔ROOT_CAUSE_EVIDENCE_MATRIX.md §5 第 3 點〕。本章推導兩者的精確換算關係，並說明它對「DDPO 與 NFT 的正則化是否等價」代表什麼。

### 推導

Flow-SDE 在 guidance 1.0 下，從 $x_j$ 到 $x_{j+1}$ 的 transition 是 Gaussian,mean 與標準差為〔PHASE2_DDPO_B3_PREREG.md §2〕:

$$\mu_\theta=x\Big(1+\tfrac{s^2}{2t}dt\Big)+v_\theta\Big(1+\tfrac{s^2(1-t)}{2t}\Big)dt,\qquad \sigma_j=s\sqrt{-dt}$$

1. 對同一個狀態 $x$,policy 與 reference 只差在 $v$,所以 $\mu_\theta-\mu_{\rm ref}=\alpha_j(v_\theta-v_{\rm ref})$,其中 $\alpha_j=\big(1+\tfrac{s^2(1-t)}{2t}\big)dt$。
2. 兩個共變異數同為 $\sigma_j^2 I$ 的 Gaussian,KL 只剩 mean 差的項:$\mathrm{KL}_j=\|\mu_\theta-\mu_{\rm ref}\|^2/(2\sigma_j^2)$。
3. 代入第 1 步並對元素取平均，得到:

$$\mathrm{KL}_j=\kappa_j\,\mathrm{MSE}_j,\qquad \kappa_j=\frac{\alpha_j^2}{2\sigma_j^2},\qquad \mathrm{MSE}_j=\overline{(v_\theta-v_{\rm ref})^2}$$

也就是說,**DDPO 的 KL 正則化就是一個隨 timestep 加權的 velocity MSE**,權重為 $\beta\kappa_j$。

### 數值例子

正式 grid 四個點的實際值〔ddpo_vs_nft_b3_summary.json `grid`〕〔PHASE2_DDPO_B3_PREREG.md §2〕:

| j | t | α_j | σ_j | κ_j | βκ_j(β=.04) | βκ_j / c(c=1e-4) |
|---|---|---|---|---|---|---|
| 4 | .92 | −.0249 | .336 | 2.75e-3 | 1.1e-4 | 1.1× |
| 17 | .66 | −.0249 | .138 | 1.63e-2 | 6.5e-4 | 6.5× |
| 31 | .38 | −.0249 | .0775 | 5.16e-2 | 2.1e-3 | 21× |
| 43 | .14 | −.0249 | .0399 | .194 | 7.8e-3 | 78× |

- 驗算 j = 4:$\kappa_4 = .0249^2/(2\times.336^2) \approx 6.2\times10^{-4}/.226 \approx 2.75\times10^{-3}$,與表中相符。
- α_j 在四個點幾乎相同，所以 κ_j 的變化幾乎全來自 σ_j:t 越小，雜訊越小,KL 對同樣的 velocity 差就越敏感。
- 預註冊的結論是:四個診斷點上 βκ_j 為正式 NFT c 的 1.1–78 倍〔PHASE2_DDPO_B3_PREREG.md §2〕。完整 50 點網格上是 0.16×–620×,平均 44.3×〔ROOT_CAUSE_EVIDENCE_MATRIX.md §5 第 3 點,H2〕。
- **真模型上的數值驗證**:在 DDPO 各 item 第 200 輪的 SDE 狀態上,KL/(κ·MSE) 在每個 grid 點(各 16 個樣本)都等於 1,誤差在 ±2.1e-6 以內〔ddpo_vs_nft_b3_summary.json `kl_over_kappa_mse`〕。這是代數恆等式加上程式實作的雙重確認。
- **同輸入下的實際梯度比重**(DDPO s43 第 200 輪,bank,4 個 prompt 的中位數)〔ddpo_vs_nft_b3_summary.json〕:

| t | β\|g_KL\|/\|g_pol\|(SDE 狀態) | c\|g_MSE,fwd\|/\|g_pol\|(forward-noised 狀態) |
|---|---|---|
| .92 | .0024 | .0025 |
| .66 | .0061 | .00078 |
| .38 | .0097 | .00046 |
| .14 | .056 | .00073 |

  在 t = .92 兩者相當;t 越小,KL 加權的比重越大，與 βκ_j/c 的走勢一致。但兩欄是在不同狀態上算的，所以比值不完全等於係數比。

![KL vs MSE 約束](assets/b3_ddpo/fig_b3_kl_vs_mse_constraint.png)
> 圖 14-1:左圖是精確換算的 κ_j(藍)與 βκ_j(橙),紅色虛線是 NFT 正式 c = 1e-4。只有 t = .92 時 DDPO 的等效係數接近 NFT,小 t 時大約兩個數量級。右圖是 off-policy bank 上實際的加權梯度比重:同一種量測下，實線(DDPO checkpoint)大致高於點線(NFT checkpoint)。限制:只有 4 個 grid 點、4 個 prompt,而且是 off-policy 輸入。

### 研究意義:DDPO 與 NFT 的正則化是否等價?

- **形式上屬於同一族(CONFIRMED,代數加數值)**:兩者都懲罰 $\|v_\theta-v_{\rm ref}\|^2$。DDPO β = .04 等同於一個逐 timestep 係數 $c_j=\beta\kappa_j$ 的 velocity MSE。所以「KL 比 MSE 更有原則」這類說法，在這個設定下沒有實質差別;差別在權重與作用的狀態。
- **實際上不等價(DESCRIPTIVE)**,原因有四:
  1. **權重不同**:DDPO 的等效係數集中在小 t,且平均約為 NFT 的 44 倍;NFT 對所有 t 一律用 c。
  2. **狀態分布不同**:DDPO 在 SDE 軌跡狀態 x_j 上計算,NFT 在 policy 自己 clean sample 的 forward-noised 狀態上計算〔PHASE2_DDPO_B3_PREREG.md §2〕。
  3. **梯度大小還取決於當時的 drift**:DDPO 在固定 bank 上的 velocity MSE 只有 NFT 弱 reference 的約 1/4–1/10(R04 例外)〔NUMERICAL_AUDIT_2026-12-20.md §A′〕。
  4. **步長受 AdamW 正規化、grad clip 與 LR(6e-4 對 1e-4)影響**,係數比不等於更新比〔QA_20.md Q6,引 RM §5.3〕。
- **對 log 解讀的直接後果**:DDPO 的 `reference_deviation` 欄位是 KL(= κ·MSE),NFT 的是 MSE。兩者同名，但不是同一個量。報告管線的 `drift_last` 欄把兩者混在一起，不能跨方法比較〔NUMERICAL_AUDIT_2026-12-20.md §A′、§C〕。
- **不能支持**:「把 NFT 的 c 換成 βκ_j 就會和 DDPO 一樣穩定」。這需要 matched regularization 的訓練實驗，目前是草稿、尚未部署〔ROOT_CAUSE_EVIDENCE_MATRIX.md H2〕,狀態 PENDING。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| KL_j = κ_j·MSE_j 推導與數值驗證 | 42–46(DDPO B3 item) | 診斷 5070 Ti | r200 | 每 grid 點 16 樣本 | 不適用(恆等式) | 已完成 | 不適用 | 兩法正則化屬同一族;係數的正確換算方式 | 兩法在訓練上等價;換算後的穩定性 |

證據等級:代數關係 **CONFIRMED**;跨方法的實際強度比較 **DESCRIPTIVE**;「調成相同權重就等價」是 **HYPOTHESIS**。

---


## 15. Matched learning rate

### 15.1 動機

正式 Expr4 的兩個方法使用不同的 LR：DDPO 是 6e-4，NFT 是 1e-4，相差 6 倍〔PHASE2_W25O_PREREG §既有矩陣〕。所以「NFT 退化、DDPO 接近 Base」這個主結果，同時混入了「演算法不同」和「LR 不同」兩個因素。第 11 章又顯示 NFT 的退化高度依賴 LR。因此必須補上 matched LR 的缺格。

要注意的是：相同的名目 LR 不等於公平比較。兩種演算法的 loss 尺度、梯度範數與 AdamW 有效步長都不同。本波只回答「matched nominal LR」這一種公平性定義〔PHASE2_W25O_PREREG〕。

### 15.2 方法與控制變因（wave 25o，預註冊在任何結果產生前凍結）

**固定設定：** RTX 5090、s42、200 輪、G4、每 clip 4 個 timestep、LoRA r8/α8、CFG 1、50 步，M3 凍結。

**新增的四格：**

| 優先 | ID | 設定 |
| --- | --- | --- |
| 0 | `P2_LR_hi_smoke` | NFT LR 6e-4 的 weak／strong 各跑 3 輪真實訓練，含 resume，不評估；失敗則下面兩個 6e-4 NFT 臂不執行 |
| 1 | `P2_LR_ddpo_lr1e4_s42` | DDPO β=.04，LR 1e-4 |
| 2 | `P2_LR_nft_lr6e4_weak_s42` | NFT c=1e-4，LR 6e-4 |
| 3 | `P2_LR_nft_lr6e4_strong_s42` | NFT c=1，LR 6e-4 |
| 4 | `P2_LR_ddpo_lr4e5_s42` | DDPO β=.04，LR 4e-5 |

〔PHASE2_W25O_PREREG §本波項目〕

- **數值 guard：** 沿用 trainer 既有的 guard，不新增也不放寬。觸發 guard 的臂記為 FAIL 或劣化，不重跑、不改設定。
- **預先寫定的分析：**
  - 每格對同卡 Base 的配對 bootstrap 與 GQ；
  - LR 對 M3、CLAP、FAD、drift、grad norm 的描述性曲線；
  - 在 LR 1e-4 與 4e-5 上比較 DDPO 與 NFT weak／strong。
- **6e-4 的跨方法比較只能是描述性的。** 預註冊寫明 5090 上沒有同 seed、同設定的 DDPO s42 200 輪，列出兩個參照：
  - 正式 Expr4 DDPO u200（s42，在 5070 Ti 上訓練，在 5090 上生成）；
  - `T01`／`T02`（5090，但 seed 為 s43／s44）〔PHASE2_W25O_PREREG §審查後補充 1〕。
  - 報告管線實際使用的兩個參照是 R04（5090 s42 重跑）與正式 Expr4 DDPO u200〔tables/matched_lr_cross_method〕。

### 15.3 已有的格與缺格（5090，s42，對同卡 Base）

| 方法／正則化 | 4e-5 | 1e-4 | 3e-4 | 6e-4 |
| --- | --- | --- | --- | --- |
| DDPO β=.04 | **PENDING（25o）** | **PENDING（25o）** | 已有：ΔFAD −.142 [−.359,+.079]、ΔM3 +.013 [−.017,+.043]，GQ FAIL | 已有：R04 ΔFAD −.461 [−.952,+.040]、ΔM3 −.177，GQ FAIL；s43／s44 第 200 輪 GQ PASS（ΔM3 +.105／+.019）；s45 GQ FAIL |
| NFT c=1e-4（weak） | 已有：s42／s43／s44 ΔFAD +.336／−.216／−.119，GQ FAIL／FAIL／NONINF | 已有：1686 ΔFAD +11.306、rep2 +6.927、rep3 +7.851；s43 +4.572、s44 +2.711，全部 FAIL | 缺，本波不做 | **PENDING（25o）** |
| NFT c=1（strong） | 已有：s42／s43／s44 ΔFAD +.305／−.094／−.136，GQ FAIL／FAIL／NONINF | 已有：s42／s43／s44 ΔFAD +.464／+.288／−.221，GQ FAIL／FAIL／NONINF | 缺，本波不做 | **PENDING（25o）** |

〔tables/matched_lr〕。舊 runtime 的背景資料（只作參考，不和新格直接比較）：

- DDPO 2e-3（T11）ΔFAD +18.238、ΔM3 −2.747；
- DDPO 6e-3（T12）ΔFAD +12.735、ΔM3 −2.625；
- NFT weak 1e-5（T05）NONINF〔tables/matched_lr〕。

**目前狀態：**

- 12/20 13:31Z 建置時，四個新格、四個複驗 gate 與 8 個複驗臂都是 `NOT_STARTED`〔REPORT_ASSETS §Matched LR〕；跨方法比較的 8 個對比全部是 PENDING〔tables/matched_lr_cross_method〕。
- 依 12/20 15:37Z 的排程(附錄 B),25o 排在 lane 0 的 AR prop s44 之後,s42 四格最晚 12/21 05:47 完成；複驗 gate 最晚 12/21 11:27,條件式複驗可能在凍結後。
- 複驗臂能否趕在 12/21 18:00 資料凍結前完成，目前未定〔PHASE2_W25R_PREREG §6〕。
- **本章所有新格的結果：排程中，結果 PENDING。**

### 15.4 25r 的機械複驗 gate

25o §5 事先寫好了「何時加 s43／s44」的規則。Wave 25r 把它寫成程式常數，由 controller 自動判定，YAML 不能修改。gate 在 25o 任何結果產生前，經獨立審查（ADOPT 6/6）後部署（12/20 11:28Z）〔PHASE2_W25R_PREREG §2〕〔RESEARCH_HANDOFF §4〕。

設本格為 X、相鄰既有格為 N、同方法同正則化的 LR 1e-4 格為 Q。以下任一條件成立，gate 就判 PASS，並放行 s43／s44；否則判 `NOT_QUALIFIED`，下游不再啟動：

1. |FAD(X) − FAD(N)| > 4.4，即 5090 同設定重跑的 FAD 全距；
2. |M̄3(X) − M̄3(N)| > .80；
3. Q 適用，且 GQ(X) ≠ GQ(Q)。

| gate | 相鄰格 N | 同方法 1e-4 格 Q |
| --- | --- | --- |
| DDPO 1e-4 | `P2_DDPO_lr3e4` | 本格自己，條件 3 不適用 |
| DDPO 4e-5 | DDPO 1e-4 格；若它 FAIL，改用 `P2_DDPO_lr3e4` | DDPO 1e-4 格 |
| NFT 6e-4 weak | 1686 | 1686 |
| NFT 6e-4 strong | `P2_Q4_modern_highstrong_s42` | 同左 |

〔PHASE2_W25R_PREREG §2、§9 A1〕

**解讀限制（審查意見 N4）：** NFT weak 的相鄰格 1686（FAD 18.0）落在重跑全距的上緣。如果 6e-4 weak 是因為條件 1 觸發複驗，報告時只能寫「依事前規則觸發」，不能當作 LR 有效應的證據〔PHASE2_W25R_PREREG §9〕。

![Matched LR 已有格](assets/figures/i_matched_lr.png)
> 圖 15.1：橫軸是 LR（對數），實線是 s42（含 95% prompt CI），× 是 s43／s44；目前圖中只有已完成的既有格，25o 的四個新格尚未出現。NFT weak 在 1e-4 明顯退化，DDPO 在 3e-4 與 6e-4 都接近 Base。最右欄的 drift 跨方法不可比：DDPO 的 `reference_deviation` 是 KL，NFT 的是 velocity MSE，見第 26 章〔NUMERICAL_AUDIT_2026-12-20 A′〕。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 | 等級 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 25o 新格：DDPO 1e-4／4e-5、NFT 6e-4 weak／strong | 42；複驗 43／44 由 gate 決定 | 5090 | r200 | 每臂 100 prompts | — | PENDING（NOT_STARTED，排程中） | PENDING | （尚無結果） | 任何 matched-LR 結論 | PENDING |
| 既有格（表 15.3） | 42–45 | 5090 | r200 | 每臂 100 prompts | prompt bootstrap | 已完成 | 見表 | DDPO 在 3e-4／6e-4 接近 Base，NFT weak 在 1e-4 退化 | 同名目 LR 下的方法比較 | DESCRIPTIVE |

### 15.5 研究意義

**目前可支持（只來自既有格）：**

- 兩種方法對名目 LR 的反應不同：DDPO 在 6e-4 仍接近 Base，NFT weak 在 1e-4 就已退化。
- 兩種方法都不是對大 LR 免疫：舊 runtime 的 DDPO 在 2e-3、6e-3 都崩潰（T11／T12）。
- 在固定的 Base bank 上，用相同單位（velocity MSE）比較，第 200 輪 NFT weak 是 .013–.032，DDPO 是 .0029–.0034（R04 為 .020），只差約 4–10 倍，不是 log 欄位看起來的上萬倍〔NUMERICAL_AUDIT_2026-12-20 A′〕。

**尚不能支持：**

- 「NFT 的退化完全由 LR 造成」，或「DDPO 在同 LR 下一樣會退化」。這兩個說法都要等 25o 的結果。
- 即使 25o 完成，matched nominal LR 也只是一種公平性定義，不等於 matched 有效步長。
- matched regularization（DDPO velocity-MSE 等變體）已實作但沒有部署，狀態為 HOLD〔RESEARCH_HANDOFF §5〕。

---


## 16. Fixed-reference c=1、c=3

### 16.1 動機

第 12 章的 B3 顯示，正式 c=1e-4 的 reference 項在梯度上幾乎不存在；第 11 章的 Q4 顯示，把 c 加到 1 就能把品質拉回 Base 附近。接下來的問題是：

1. **劑量反應：** c 從小到大，品質與 reward 怎麼一起變化？
2. **c=3 比 c=1 更好嗎？** 還是只是用更多 M3 換一點 FAD？
3. **長程：** 固定強 reference 在 600 輪時是否仍守得住品質？
4. **基線角色：** 第 17 章的 Adaptive Reference 以固定 c=1 作為比較基準，所以需要知道 c=1 本身在多 seed、跨卡上的表現。

### 16.2 方法與控制變因

- **共同設定：** NFT、LR 1e-4、G4、每 clip 4 個 timestep、LoRA r8/α8、CFG 1、50 步，只改 `nft.reference_coefficient`。
- **劑量（新版 runtime，5090，s42，200 輪）：** c ∈ {.3, .6, 1, 3}，分別是 `P2_REF_dose03/06/3_s42` 與 `P2_Q4_modern_highstrong_s42`。
- **c=1 多 seed、跨卡：** s42–s44 在 5090 與 5070 Ti 上各跑一次，200 輪。
- **長程：** c=1 與 c=3 的 s42、600 輪，兩張卡各一對（`P2_NFT_boundary_c{1,3}_s42_u600` 與 WS2 版）。在 5070 Ti 上每臂 9,600 次 backward，約 104 與 108 分鐘〔PHASE2_INCREMENT §4〕。
- **c=3 的 seed 範圍：** 目前只有 s42。**c=3 的 s43／s44 沒有執行**，各文件與報告表中都沒有找到。
- **舊 runtime 的劑量資料（絕對值，D100，5090 高 LR）：** 見表 16.3 第一部分〔PHASE2_Q4_SELECTION〕。

### 16.3 結果

**舊 runtime 劑量（絕對值）**〔PHASE2_Q4_SELECTION〕

| 條件 | c | CLAP | FAD | KL-PaSST | M3 |
| --- | --- | --- | --- | --- | --- |
| X01 Base | — | .23229 | 6.70410 | 1.68186 | −.82818 |
| T41 | 0 | .06928 | 18.61349 | 2.66833 | （來源未列） |
| R03 正式 NFT | .0001 | .10084 | 14.59010 | 2.37586 | −1.17158 |
| T42 | .001 | .10923 | 14.51806 | 2.39983 | −1.02980 |
| T07 | .01 | .10272 | 14.71378 | 2.38757 | −1.07602 |
| T08 | .1 | .14827 | 11.80807 | 2.14065 | −.63164 |
| T09 | 1 | .23712 | 7.18290 | 1.67450 | −.64148 |

**新版劑量（5090，s42，200 輪，對同卡 Base）**〔tables/master_vs_base〕〔tables/misc_contrasts〕

| c | ΔFAD | ΔKL-PaSST | ΔM3 | GQ | 相對 c=1：ΔFAD／ΔM3 |
| --- | --- | --- | --- | --- | --- |
| .3 | +1.442 [+.588,+2.105] | +.053 [−.059,+.174] | +.528 [+.443,+.619] | FAIL | +.978 [+.409,+1.414]／+.332 [+.262,+.407] |
| .6 | +.764 [+.135,+1.248] | −.018 [−.094,+.059] | +.310 [+.256,+.366] | FAIL | +.300 [+.040,+.537]／+.114 [+.082,+.147] |
| 1 | +.464 [+.042,+.794] | −.022 [−.092,+.044] | +.196 [+.156,+.240] | FAIL | — |
| 3 | +.275 [+.095,+.453] | +.001 [−.041,+.043] | +.051 [+.029,+.073] | NONINF | −.189 [−.466,+.153]／−.145 [−.185,−.109] |

**c=1 跨 seed、跨卡（200 輪）**〔tables/master_vs_base〕

| seed | 5090 ΔFAD／ΔM3／GQ | 5070 Ti ΔFAD／ΔM3／GQ |
| --- | --- | --- |
| 42 | +.464／+.196／FAIL | +.448／+.202／FAIL |
| 43 | +.288 [−.248,+.698]／+.297／FAIL | +.289 [−.199,+.647]／+.294／FAIL |
| 44 | −.221 [−.589,+.093]／+.139／NONINF | −.214 [−.582,+.116]／+.154／NONINF |

**200 輪 → 600 輪（s42）**〔tables/master_vs_base〕〔tables/cross_gpu〕

| 臂 | 卡 | 200 輪 ΔFAD／ΔM3 | 600 輪 ΔFAD | 600 輪 ΔM3 | 600 輪 GQ |
| --- | --- | --- | --- | --- | --- |
| c=1 | 5090 | +.464／+.196 | +.861 [+.353,+1.284] | +.294 [+.249,+.340] | FAIL |
| c=1 | 5070 Ti | +.448／+.202 | +.799 [+.282,+1.208] | +.308 [+.258,+.362] | FAIL |
| c=3 | 5090 | +.275／+.051 | +.349 [+.115,+.541] | +.090 [+.062,+.118] | FAIL（FAD 上界 +.541） |
| c=3 | 5070 Ti | 未執行 | +.294 [+.035,+.486] | +.100 [+.072,+.130] | NONINF |
| c=3 − c=1 | 5090／5070 Ti | — | −.512 [−.836,−.148]／−.505 [−.789,−.157] | −.204 [−.245,−.163]／−.208 [−.251,−.170] | — |

**固定 c=1 作為 Adaptive Reference 的基準**（摘錄自 tables/ar_vs_fixed_c1；完整解讀見第 17 章）

| AR 臂（5090） | ΔFAD vs c=1 | ΔM3 vs c=1 |
| --- | --- | --- |
| AR-pi s42 | −.437 [−.771,−.007] | −.165 [−.204,−.127] |
| AR-pi s43 | +.568 [+.184,+.933] | +.181 [+.129,+.238] |
| AR-pi s44 | +.385 [−.125,+.824] | +.335 [+.275,+.398] |
| AR-dual／AR-prop s43、s44 | PENDING | PENDING |

**解讀：**

1. **c 描出一條 reward 與品質的取捨曲線。** 在 s42 的新版劑量中，c 由 .3 增加到 3 時：
   - ΔM3 依序為 +.528 → +.310 → +.196 → +.051；
   - ΔFAD 依序為 +1.442 → +.764 → +.464 → +.275。
   - 也就是說，reference 越強，品質越接近 Base，保留的 M3 也越少。
2. **沒有任何 c 通過 GQ。** 最好的 c=3 也只是 NONINF，沒有獨立的品質改善。「不退化」不等於「改善」。
3. **訓練越長，退化越累積。** c=1 從 200 輪到 600 輪，ΔFAD 由約 +.46 增加到約 +.8 至 +.86，兩張卡一致。c=3 在 600 輪時 FAD 仍高於 Base。
4. **GQ 判定在邊界附近對卡別敏感。** c=3 600 輪在 5070 Ti 判 NONINF（FAD 上界 +.486），在 5090 判 FAIL（+.541）。但兩卡的 DiD 只有 +.055 [−.046,+.162]〔tables/cross_gpu〕，所以這只是邊界效應，不代表兩張卡的結果不同。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 | 等級 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NFT 固定 c=1 | 42、43、44 | 5090、5070 Ti | r200；s42 另有 r600 | 每臂 100 prompts | prompt bootstrap | 已完成 | FAIL／FAIL／NONINF（兩卡相同）；600 輪 FAIL | 強 reference 讓品質接近 Base，並保留 +.14 至 +.30 的 M3 | 品質改善；長程穩定 | DESCRIPTIVE |
| NFT 固定 c=3 | 42 | 5090（200 輪與 600 輪）、5070 Ti（600 輪） | r200、r600 | 每臂 100 prompts | prompt bootstrap | 已完成；s43／s44 未執行 | 200 輪 NONINF；600 輪 FAIL（5090）／NONINF（5070 Ti） | c=3 以約 −.2 M3 換到約 −.5 FAD（600 輪，兩卡） | c=3 優於 c=1；多 seed 結論 | DESCRIPTIVE |

### 16.4 研究意義

**可支持：**

- 加大固定 reference 係數，能穩定地把 NFT 的品質拉回 Base 附近，而且方向在三個 seed 與兩張卡上都一致。
- 代價是 reward 增益同步變小：c 只是在取捨曲線上移動位置，並沒有找到「品質不變、reward 提高」的點。
- 600 輪的結果說明，固定強 reference 也只是延緩退化，沒有消除它。這也是第 17 章嘗試讓係數隨 drift 調整的動機之一。

**尚不能支持：**

- 最佳的 c 值，以及 c=3 是否優於 c=1。c=3 只有 s42。
- 「固定 reference 解決了 reward hacking」。
- 任何人類偏好層面的結論。盲聽結果目前是 PENDING。

---


## 17. Adaptive Reference:PI、multiplicative(dual)、proportional

### 動機

前面幾章的證據指向同一個方向〔PHASE2_W25L_PREREG.md 依據〕:

- **B3**:正式 c = 1e-4 等同不存在;c = 1 的回復力隨 drift 增大，以 c = 1 訓練的 run 會自我限制(第 12 章)。
- **Q4**:固定 c = 1 讓 FAD/KL 回到 Base 附近，M3 +.09–+.30,但沒有任何獨立品質改善。
- **T33(對偶，δ = .05、c0 = 1e-4)**:c 到第 187 輪都停在下界，作用太晚。理論分析指出,T33 在 hacking 已經發生後才啟動;第 150 輪頻譜重心已降 45%〔EXPR4_EXTENSION_MATH.md §8.1〕。

**假說**:讓 reference 係數隨 drift 調整——drift 小時放寬，接近目標時加強——可以在品質不劣於 Base 的前提下，取得比固定 c = 1 更高的 M3,甚至帶來獨立品質改善〔PHASE2_W25L_PREREG.md〕。這個想法類似 PPO 的 adaptive KL,novelty 尚未查證，本報告不宣稱是新方法〔REPORT_DRAFT_OUTLINE.md〕。

### 方法與控制變因

**控制律(只用於 NFT)**〔PHASE2_W25L_PREREG.md 程式〕

誤差定義為 $e_n=(\bar D_n-\delta)/\delta$,其中 $\bar D$ 是最近 window = 10 輪 `reference_deviation` 的平均。每輪更新一次，上界 hi = 10。

| 控制器 | 更新式 | 參數 |
|---|---|---|
| dual(乘法) | $c\leftarrow c\cdot\exp(\text{rate}\cdot e_n)$ | c0 = 1、lo = .01、rate = .1 |
| pi(log 域 PI) | $\log c\leftarrow\log c+k_i e_n+k_p(e_n-e_{n-1})$,再夾在界限內 | c0 = 1、lo = .01、k_i = .05、k_p = .3 |
| proportional | $c=c_0+\text{gain}\cdot\max(0,e_n)$ | c0 = lo = .01、gain = 1(D = 2δ 時 c ≈ 1) |

- **理論背景**:dual 是 $\max J$ s.t. $\mathbb E[D]\le\delta$ 的 Lagrangian 對 log c 做鏡像上升，平衡點在 $\bar D=\delta$〔EXPR4_EXTENSION_MATH.md §8.1〕。
- **穩定性預測**:NFT reference MSE 對 log c 的彈性 γ ≈ 2。η_c = .1 在受控體延遲 ≥ 5 輪時就會不穩定、振盪。PI 的 Monte Carlo 建議值是 K_I ≈ .03、K_P ≈ .3(γ = 1),γ = 2 時減半〔同上〕。25l 採用的 dual rate = .1、pi k_i = .05、k_p = .3 都不低於這些建議值;不過 25l 的 window 是 10,理論分析用的移動平均是 20 輪，兩者不完全可比。
- **δ 怎麼選**:
  - 取 c = 1 三個 seed 第 100–200 輪 drift 20 輪移動平均的中位數:s42 6.10e-4、s43 6.06e-4、s44 3.97e-4,定 δ_main = 6.06e-4〔PHASE2_W25L_PREREG.md〕。
  - 控制器比較臂用的是 δ = 1.2e-3(數值上約為 δ_main 的 2 倍)。預註冊沒有寫明這個選擇的理由(未查證)。
  - δ 與控制器輸入是同一單位(NFT 的 velocity MSE),所以不受跨方法指標不一致的影響〔NUMERICAL_AUDIT_2026-12-20.md §C〕。
- **項目**:
  - 25l(s42,200 輪,LR 1e-4):5090 上 pi/dual/prop 各一臂;5070 Ti 上兩個 δ 劑量臂(見第 18 章)與同卡固定 c = 1 baseline。
  - 25n(s43/s44):5090 上三種控制器;5070 Ti 上 pi 跨硬體複驗與同卡固定 c = 1。25n 在 s42 結果出來**之前**就部署，偏離了 25l 的晉級規則;補償措施是參數完全沿用 25l,不依結果調整〔PHASE2_W25N_PREREG.md〕。
- **比較對象**:同卡 Base、同卡同 seed 的固定 c = 1、同卡同 seed 的正式 NFT。評估在 D100(100 prompt),CI 為 prompt 配對 bootstrap,不含訓練 seed 變異〔master_vs_base.md〕。
- **預寫判定(25n)**:
  - 「改善 NFT」:3 個 seed 中 ≥ 2 個通過 GQ(s42 必須計入),且三個 seed 的 M3 平均高於固定 c = 1。
  - 「非劣且 M3 較高」:三個 seed 都非劣，且 M3 平均高出固定 c = 1 至少 .10。
  - dual 與 prop 只做描述性比較〔PHASE2_W25N_PREREG.md〕。

### 結果

**對同卡 Base(Δ,95% CI)與對固定 c = 1(同卡、同 seed)**〔master_vs_base.md〕〔ar_vs_fixed_c1.md〕〔ar_controller_summary.md〕

| 臂 | 卡 | seed | ΔFAD vs Base | ΔKL vs Base | ΔM3 vs Base | GQ | ΔFAD vs c=1 | ΔM3 vs c=1 | c max/min(r100–200) |
|---|---|---|---|---|---|---|---|---|---|
| AR-pi | 5090 | 42 | +.028 [−.099,+.156] | −.004 [−.053,+.039] | +.032 [+.014,+.050] | NONINF | −.437 [−.771,−.007] | −.165 [−.204,−.127] | 329 |
| AR-pi | 5090 | 43 | +.855 [+.044,+1.514] | +.032 [−.064,+.131] | +.478 [+.397,+.564] | FAIL | +.568 [+.184,+.933] | +.181 [+.129,+.238] | 2.13 |
| AR-pi | 5090 | 44 | +.164 [−.440,+.673] | −.025 [−.148,+.096] | +.474 [+.398,+.553] | FAIL | +.385 [−.125,+.824] | +.335 [+.275,+.398] | 31.5 |
| AR-dual | 5090 | 42 | +.063 [−.030,+.152] | −.009 [−.036,+.013] | +.009 [−.002,+.020] | NONINF | −.401 [−.710,−.013] | −.187 [−.231,−.146] | 1e3 |
| AR-dual | 5090 | 43 | −.091 [−.393,+.146] | +.005 [−.049,+.065] | +.102 [+.067,+.141] | FAIL(KL 上界 .065) | −.378 [−.691,+.026] | −.195 [−.242,−.149] | 805 |
| AR-dual | 5090 | 44 | −.260 [−.452,−.078] | +.011 [−.030,+.054] | +.028 [−.004,+.065] | FAIL(KL 上界 .054) | −.039 [−.272,+.248] | −.111 [−.155,−.064] | 782 |
| AR-prop | 5090 | 42 | +1.180 [+.424,+1.744] | −.022 [−.117,+.078] | +.442 [+.359,+.531] | FAIL | +.716 [+.209,+1.066] | +.246 [+.178,+.313] | 165 |
| AR-prop | 5090 | 43 | +.996 [+.167,+1.660] | +.042 [−.053,+.143] | +.500 [+.415,+.592] | FAIL | +.709 [+.264,+1.143] | +.203 [+.146,+.264] | 82.1 |
| AR-pi | 5070 Ti | 43 | +.877 [+.106,+1.524] | +.025 [−.063,+.121] | +.503 [+.421,+.591] | FAIL | +.589 [+.134,+1.003] | +.210 [+.161,+.265] | 4.32 |
| AR-pi | 5070 Ti | 44 | +.149 [−.498,+.676] | −.061 [−.170,+.050] | +.371 [+.302,+.442] | FAIL | +.363 [−.172,+.768] | +.217 [+.164,+.274] | 32.2 |

- **12/20 23:37 更新**:AR-dual s43/s44 與 AR-prop s43 已完成(報告管線 15:21Z 建置);AR-prop s44 執行中，結果 PENDING〔REPORT_ASSETS.md〕。
- **dual 與 prop 落在取捨曲線的兩端(DESCRIPTIVE)**:
  - 相對固定 c = 1,dual 在三個 seed 的 M3 都比較低(−.11 至 −.20,CI 都不含 0),FAD 只在 s42 顯著較好(s43 −.378,CI 剛好含 0;s44 約 0)。
  - prop 在兩個已完成的 seed 都是 M3 較高(+.20–.25)、FAD 較差(+.71–.72,CI 不含 0)。
  - dual s44 相對 Base 的 FAD 有改善(上界 −.078),但 KL 上界 .054 超過 .05,依規則記 FAIL;門檻不放寬。
  - 描述上，已完成的 seed 中 dual 落在低 M3 端,prop 落在高 M3、高 FAD 端；兩者的起始 c 不同(dual c0 = 1,prop c0 = .01),所以這個差異不能只歸因於控制律(DESCRIPTIVE,依 25n 只做描述性比較)。目前沒有任何控制器同時拿到 M3 與品質。
- **對正式 NFT**:所有 AR 臂都遠好於同 seed 的正式 NFT,例如 AR-pi s42 ΔFAD −11.278 [−13.573,−8.556]、ΔCLAP +.1518;s43 −3.717、s44 −2.547〔ar_vs_formal.md〕。但固定 c = 1 也做得到這一點，所以這不是 AR 特有的好處。
- **跨硬體**:AR-pi s43 的 DiD 為 FAD −.022 [−.193,+.144],s44 為 FAD +.014 [−.194,+.234],FAD 方向在兩張卡上一致。s44 的 M3 DiD +.103 [+.072,+.135] 的 CI 不含 0〔REPORT_ASSETS.md Cross-GPU〕。
- **對照預註冊規則**(以下由本章依表中數字判讀，未找到正式的 25n 判定紀錄，未查證):
  - pi 的 GQ 在 3 個 seed 中通過 0 個(s42 NONINF,s43、s44 FAIL),判定 1 不成立。
  - s43 的 FAD 上界 +1.514 超出非劣界，所以判定 2 也不成立。
  - 25l 的單 seed 篩選中,s42 沒有任何臂符合晉級條件〔ROOT_CAUSE_EVIDENCE_MATRIX.md §4〕。
- **兩種不同的行為模式**:
  - s42 的 pi 與 dual 最後幾乎回到 Base:ΔM3 只有 +.03/+.01,頻譜傾斜差 −0.1/+0.0 dB〔REPORT_ASSETS.md Spectra〕,比固定 c = 1 少約 .17–.19 M3。
  - s43/s44 的 pi 則是用 FAD 換 M3:相對固定 c = 1,M3 +.18–.34,FAD +.36–.59。這和把固定 c 調小時的取捨同方向(c = .3 − c = 1:ΔFAD +.978、ΔM3 +.332〔misc_contrasts.md〕)。

![自適應 reference 控制器軌跡](assets/figures/b_ar_controller.png)
> 圖 17-1:上排是實際使用的 c(log),下排是 10 輪平均 drift D̄ 與目標 δ(虛線)。左欄是 5090 的三種控制器(δ = 1.2e-3),右欄是 5070 Ti 的 pi 劑量臂與跨卡 s43/s44。從 c0 = 1 出發的臂，c 都先往下降，其中數臂降到 .01–.04。多數臂在第 75–150 輪之間 drift 越過 δ 後 c 回升，部分臂撞到上界 10,之後 D̄ 掉回 δ 以下(prop 從下界 .01 出發)。本圖取自 15:21Z 建置，當時 AR-prop s44 仍在執行，曲線不完整;凍結版會換成最新圖。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| AR-pi δ=1.2e-3(25l/25n) | 42/43/44 | 5090(+5070 Ti s43/s44) | r200 | D100,100 prompt | prompt 配對 bootstrap 95% | 已完成 | s42 NONINF;s43、s44 FAIL | 品質遠好於正式 NFT;對 c=1 的取捨依 seed 而變 | 「AR 改善 NFT」;「非劣且 M3 較高」 |
| AR-dual δ=1.2e-3 | 42/43/44 | 5090 | r200 | 100 | 同上 | 已完成 | s42 NONINF;s43、s44 FAIL(KL 上界) | 相對 c=1 少拿 M3(3 seeds 方向一致) | 「dual 改善品質」(FAD 相對 c=1 只有 s42 顯著；相對 Base 只有 s44 改善，但 KL 未過) |
| AR-prop δ=1.2e-3 | 42/43(s44 執行中) | 5090 | r200 | 100 | 同上 | s42、s43 已完成；s44 PENDING | FAIL | 相對 c=1 多拿 M3、FAD 較差(2 seeds) | 第三個 seed 的方向 |

證據等級:**DESCRIPTIVE**(pi、dual 各 3 個 seed,prop 2 個;dual/prop 依 25n 只做描述性比較;CI 不含訓練 seed 變異)。

### 研究意義

- **可支持**:adaptive reference 能避免正式 NFT 的崩壞，品質留在 Base 附近，但固定 c = 1 也能做到。相對固定 c = 1,它沒有穩定的好處:s42 的控制器把 policy 拉回 Base、犧牲 M3;s43/s44 則用 FAD 換 M3。兩者都像是在同一條 M3–FAD 取捨曲線上移動，而不是跳到更好的曲線上(HYPOTHESIS)。
- **不能支持**:
  - 「自適應 reference 改善 NFT」或「有獨立品質提升」:目前 0 個 GQ PASS。
  - 三種控制器的優劣排序：三者在 M3–FAD 取捨上位置不同，但沒有一個通過 GQ,也沒有預註冊的排序檢定。
  - 400 輪或更長訓練下的行為:依 25n §6 不晉級。
- 交接檔把 V2 方向(rate limit、hysteresis、min c、EMA drift 等)列為未實作的後續工作〔RESEARCH_HANDOFF_LATEST.md〕。

---


## 18. Adaptive Reference drift-target dose 與 controller oscillation

### 動機

δ 是 adaptive reference 唯一的「劑量」旋鈕。25l 預註冊了 δ 劑量臂，用來看目標高低是否改變結果，並要求一律報告控制器是否振盪，以第 100–200 輪 c 的最大/最小比衡量〔PHASE2_W25L_PREREG.md 判定 4〕。

### 方法與控制變因

- **劑量**:三個 δ = 6.06e-4 / 1.2e-3 / 2.4e-3,相對控制器主臂的 1.2e-3 是 0.5× / 1× / 2×。其中 6.06e-4 就是 δ_main,取自 c = 1 run 的 drift 中位數〔PHASE2_W25L_PREREG.md〕。
- **固定**:s42、200 輪、LR 1e-4、pi 控制器，參數同第 17 章(c0 = 1、lo = .01、hi = 10、k_i = .05、k_p = .3、window 10)。
- **卡別(重要限制)**:0.5× 與 2× 在 RTX 5070 Ti 上跑，與同卡固定 c = 1(`P2_WS2_strong_s42_u200`)比較;1× 只有 5090 的 `P2_AR_pi_d12_s42`。所以 1× 與另外兩點不同卡，只能各自和同卡 Base 比，不能直接相減。

### 結果

| δ | 倍數 | 卡 | c_final | c 範圍 r100–200 | max/min | D̄ 中位數 r100–200 | D̄/δ | ΔFAD vs Base | ΔKL vs Base | ΔM3 vs Base | GQ | ΔFAD vs c=1 | ΔM3 vs c=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6.06e-4 | 0.5× | 5070 Ti | .732 | .126–1.81 | 14.4 | 6.99e-4 | 1.15 | +.167 [−.190,+.512] | −.027 [−.099,+.039] | +.155 [+.117,+.197] | FAIL | −.281 [−.461,−.082] | −.047 [−.068,−.028] |
| 1.2e-3 | 1× | 5090 | .641 | .0304–10 | 329 | 1.79e-3 | 1.49 | +.028 [−.099,+.156] | −.004 [−.053,+.039] | +.032 [+.014,+.050] | NONINF | −.437 [−.771,−.007] | −.165 [−.204,−.127] |
| 2.4e-3 | 2× | 5070 Ti | 1.85 | .01–10 | 1e3 | 2.3e-3 | .959 | −.027 [−.281,+.244] | −.002 [−.071,+.052] | +.045 [+.013,+.077] | FAIL | −.476 [−.832,+.024] | −.157 [−.209,−.108] |

〔ar_controller_summary.md〕〔master_vs_base.md〕〔ar_vs_fixed_c1.md〕

- **兩個 near miss 仍是 FAIL**:0.5× 的 FAD 上界 +.512 > +.50;2× 的 KL 上界 +.052 > +.05。依 GQ 規則照記 FAIL〔master_vs_base.md〕。
- **M3 的劑量反應不單調，振盪幅度則隨 δ 增大**:max/min 依序為 14.4、329、1e3(1× 與另兩點不同卡)。目標最寬鬆的 2× 振盪最大(c 碰到上下界 .01 與 10),M3 只剩 +.045;1× 為 +.032;目標最緊的 0.5× 振盪最小,M3 最高(+.155)。頻譜方面,0.5× 對 Base 的傾斜差為 −1.5 dB,2× 為 +0.4 dB,1× 為 +0.1 dB〔REPORT_ASSETS.md Spectra〕。
- **「平均上追到目標」不等於「控制良好」**:三個劑量的 D̄/δ 中位數都在 .96–1.49,看起來有追到目標，但同期 c 的變動幅度達 1–3 個數量級。其他臂的 max/min 也從 2.13(pi s43,5090)到 1e3(dual s42)不等〔ar_controller_summary.md〕。
- **振盪的軌跡**(圖 17-1、交接檔描述)。交接檔的摘要是「pi/dual 震盪(c 先降到 .01–.04 再回彈)」〔RESEARCH_HANDOFF_LATEST.md〕。軌跡分成三段:
  1. 前段(約前 50–80 輪)D̄ 約 2e-4–4e-4,低於三個 δ,所以 c 一律從 1 往下降。
  2. 約第 100–150 輪 drift 加速，越過 δ 後 c 由積分項推回，部分臂衝到上界 10。
  3. drift 被壓回 δ 以下後,c 再度下降。
- drift 在中段加速，和理論上的 LoRA 雙線性加速相符。正式 NFT 的 D̄ 在第 100 → 200 輪從 6.5e-4 加速到 .31〔EXPR4_EXTENSION_MATH.md §2.2〕。

**數值上的附註(必讀)**〔NUMERICAL_AUDIT_2026-12-20.md §A1、§A4、§C、§E〕〔PHASE2_W25L_PREREG.md〕

- **目標離底噪很近**:bf16 底噪約 1.5e-4(W25L)至 1.7e-4〔EXPR4_EXTENSION_MATH.md §0.2〕,δ_main = 6.06e-4 只比底噪高約 4 倍。前段 D̄(約 2e-4)只略高於底噪，所以 c 的早期下降很大一部分是在回應數值底噪，而不是真實的 drift 不足(推論)。
- **`reference_deviation` 是 on-policy 的單輪量**:每輪只用 1 個 prompt、4 個 clip、16 個隨機 timestep,逐輪 log-sd 為 .30–.81,尾部很重。控制器會對單輪尖峰反應;例如弱 reference s43 在第 191 輪出現過 .66 的尖峰。
- **稽核結論**:δ 的選擇本身不受跨方法指標不一致影響(單位相同),但上述兩點列為限制。統一 drift 指標(`P2_NUMA_refdev_unified`)排在 25s,結果 **PENDING**〔PHASE2_W25S_NUMERICS_PREREG.md §3〕。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| AR-pi δ ∈ {6.06e-4, 1.2e-3, 2.4e-3} | 42 | 5070 Ti(0.5×、2×);5090(1×) | r200 | D100,100 prompt | prompt 配對 bootstrap 95% | 已完成 | 0.5× FAIL、1× NONINF、2× FAIL | 單 seed 下劑量反應不單調;控制器在三個劑量都振盪 | 最佳 δ;跨卡的劑量曲線;振盪的因果機制 |

證據等級:劑量結果 **DESCRIPTIVE**(單一 seed,1× 與另外兩點不同卡);振盪成因 **HYPOTHESIS**,候選包括增益偏高(對照 EXPR4_EXTENSION_MATH.md §8.1 的穩定界限)、目標接近底噪、單輪指標雜訊，以及 drift 的非線性加速，目前未分離。

### 研究意義

- **可支持(DESCRIPTIVE)**:在 s42 上，三個劑量都沒有通過 GQ。較寬鬆的目標(1×、2×)啟動較晚、反彈較大，最後都回到 Base 附近(ΔM3 +.03/+.05);最緊的 0.5× 振盪最小，保留最多 M3(+.155)。因此「放寬目標換更多 M3」在這組控制參數下並不成立。D̄/δ ≈ 1 的平均追蹤，掩蓋了 c 的劇烈振盪。
- **不能支持**:
  - 哪個 δ 最好。
  - 劑量趨勢可推廣到其他 seed。
  - 振盪是控制律本身的缺陷，而非指標雜訊或底噪造成。
  - 修改參數後的結果:依 25l 規則，修改控制器參數必須另立預註冊〔PHASE2_W25L_PREREG.md 判定 5〕。
- **對後續設計的啟示(HYPOTHESIS)**:若要繼續這個方向,drift 指標需要先降噪，例如固定 bank、較長 window 或 EMA,目標也要明顯高於 bf16 底噪，並加上 rate limit 或 hysteresis。這些對應交接檔列出的 V2 待辦，目前都未實作〔RESEARCH_HANDOFF_LATEST.md〕。


## 19. Timestep stratification

### 19.1 動機

NFT 每個 clip 會從 50 步的 grid 中隨機抽 4 個 timestep 計算 loss。如果某一輪剛好集中抽到少數 timestep 區段，梯度的變異就會變大，可能推動退化。

Wave 25i 要檢驗：**用分層抽樣降低 timestep 抽樣變異，能不能減輕正式 NFT 的退化？**〔PHASE2_W25I_PREREG §5070 Ti 同卡 s42 小矩陣〕

這個方向也和組員分支、Rubric 論文設定中的 timestep 處理有關。另外，「每 clip 用 39 個 timestep 改成 4 個」的 leave-one-out 在第 22 章，狀態為 PENDING〔REPORT_ASSETS §Rubric-approx leave-one-out〕。

### 19.2 方法與控制變因

- **分層臂 `P2_WS2_TS_s42_u200`：** 每個 clip 仍抽 4 個 timestep，但先把 0–49 分成 4 層，每層抽一個，種子規則不變。
- **控制臂 `P2_WS2_ctrl_weak_s42_u200`：** 正式設定，c_ref 1e-4，和 1686 同訓練指紋。它兼作 1686 在 5070 Ti 上的硬體重跑。
- **兩臂的共同條件：** RTX 5070 Ti、s42、200 輪、LR 1e-4、G4、CFG 1；各 3,200 次 backward，各約 40 分鐘，D100 EVD 完整。
- **作業：** `1718` hook 煙霧測試、`1719` 控制臂、`1720` 分層臂，全部 PASS〔PHASE2_INCREMENT §6〕。
- **附帶效果（審查時發現，報告時必須一併說明）：**
  - 四層分別含 12、13、12、13 個 timestep，所以每個 timestep 被抽中的機率是 1/12 或 1/13，而不是 4/50。
  - 因此 TS 是「分層抽樣，加上約 ±4% 的 timestep 權重偏移」，不是純粹的變異縮減〔PHASE2_W25I_PREREG §更正與部署紀錄〕。
- **驗收方式：** 預註冊時就定為描述性比較，不設正式門檻。

### 19.3 結果

| 對比（5070 Ti） | ΔCLAP | ΔFAD | ΔKL-PaSST | ΔM3 | Δcentroid（Hz） |
| --- | --- | --- | --- | --- | --- |
| TS − 控制 | +.0151 [−.0104,+.0399] | +1.304 [−.450,+3.520] | +.022 [−.165,+.210] | +.095 [−.188,+.395] | +231 [+179,+285] |
| TS − R01 | +.0477 [+.0246,+.0720] | −.696 [−2.306,+1.322] | −.219 [−.426,−.023] | +.328 [+.054,+.627] | +279 [+225,+336] |
| 控制 − R01（同卡、同指紋重跑） | +.0326 [+.0189,+.0478] | −2.000 [−2.881,−1.168] | −.241 [−.334,−.153] | +.233 [+.092,+.377] | +48 [+28,+69] |
| TS − 同卡 Base | −.0940 [−.1264,−.0625] | +7.930 [+5.579,+10.113] | +.625 [+.386,+.870] | +.087 [−.283,+.440] | −902 [−1079,−746] |
| 控制 − 同卡 Base | −.1091 [−.1361,−.0809] | +6.626 [+4.734,+8.113] | +.604 [+.394,+.830] | −.008 [−.317,+.279] | −1133 [−1320,−958] |

〔tables/misc_contrasts〕〔tables/master_vs_base〕〔PHASE2_INCREMENT §6〕

1. **分層臂對 Base 仍然嚴重退化**（FAD +7.9、KL +.63），GQ 不通過。
2. **TS − 控制的 FAD、KL、M3 CI 都跨 0**，FAD 的點估計反而偏差（+1.30）。
3. **只有 centroid 高 231 Hz**，但仍比 Base 低約 900 Hz，而且這個量級和重跑變異同階〔PHASE2_INCREMENT §6〕。
4. **換一個控制臂，結論的方向就可能改變。** 以 R01 作對照時，TS 的 KL 與 CLAP 看起來「較好」；以同波的控制臂作對照時，則沒有差異或偏差。而兩個控制臂本身（同指紋重跑）就差了 2.0 FAD。這說明單一 run 的 TS 效果被重跑雜訊淹沒了。
5. **背景資料：** 舊 runtime 的消融顯示，把訓練 timestep 增加到 16（T43）或 8（T45）都讓品質更差〔PHASE2_W25I_PREREG §依據〕。舊 runtime 與本章不同，且受重跑變異影響，只作背景參考。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 | 等級 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| NFT 正式設定加分層 timestep（4 層各抽 1 個） | 42 | 5070 Ti | r200 | 每臂 100 prompts；每臂 1 個 run | prompt bootstrap（不含重跑變異，5070 Ti 的 FAD run 間 SD 為 1.03） | 已完成 | FAIL（TS 與控制臂皆是） | 沒有證據顯示分層有益；分層不足以阻止退化 | 「timestep 抽樣與退化無關」；小於重跑變異的效果 | DESCRIPTIVE |

### 19.4 研究意義

**可支持：**

- 在正式 NFT 設定下，單純讓 4 個 timestep 分散到各區段，不能阻止品質退化。
- 依預註冊，本項的結論是「無證據顯示分層有益」，此方向不再投入正式軌跡〔PHASE2_INCREMENT §6〕；wave 25k 也明列不重做這個方向〔PHASE2_W25K_PREREG §不做的事〕。
- 目前沒有證據顯示 timestep 分層能減輕退化(只有 1 個 seed、1 次 run,檢定力不足)。

**尚不能支持：**

- 「timestep 抽樣完全無關」。這裡只有 1 個 seed、每臂 1 個 run，而且 TS 帶有約 ±4% 的權重偏移。
- 檢定力不足：5070 Ti 的 FAD 重跑 SD 為 1.03，ΔFAD +1.30 在這個雜訊下無法分辨。
- timestep 數量（39 → 4）的效果。這屬於 Rubric LOO，在第 22 章，目前 PENDING。

---


## 20. Reward correction offline test

### 20.1 動機

NFT 的退化有一致的頻譜特徵〔PHASE2_W25I_PREREG §依據〕：

- Base 在 D100 的 `log2(rolloff85+1)` 中位數為 11.36，centroid 約 1,755 Hz。
- 正式 NFT（u200、R03、1686）的均值為 9.37–9.59，centroid 約 570–620 Hz，約九成的 clip 低於 Base 的第 10 百分位。

同時，X05 顯示 M3 對頻譜操弄的反應不一致〔PHASE2_W25I_PREREG §依據〕：

- 低通的來源交互為 +.304 [.217,.397]；
- 對 Base 音訊做 6 kHz 低通時 M3 上升（−.828 → −.697），做 ≤2 kHz 的低通時則大幅下降。

由此得到一個假說：**M3 只在 Base 的頻譜支持範圍內才有一定可信度，NFT 的更新把輸出推到了 M3 未經驗證的區域。** 如果這個假說成立，在訓練 reward 中懲罰「離開頻譜支持」的行為，應該能擋住這類 hacking。這就是 RC（reward correction）。

### 20.2 方法與控制變因

**修正後的訓練 reward：**

`r′(x) = M3(x) − κ · [max(0, τ_lo − φ(x)) + max(0, φ(x) − τ_hi)]`

| 參數 | 設定 |
| --- | --- |
| φ(x) | `log2(rolloff85_hz + 1)`，使用正式頻譜函數，輸入為 48 kHz rollout 的 mono 平均 |
| τ_lo、τ_hi | 9.7243、12.7784，即 X01 Base D100 的第 5 與第 95 百分位，約 845 Hz 與 7.0 kHz |
| κ | 1.0 M3 單位／octave，單一事先固定值，不調參 |

〔PHASE2_W25I_PREREG §RC〕

- 在頻帶內，r′ 與 M3 完全相同。修正只用來計算 advantage，所有評估仍用原始 M3。
- **離線驗收（不用 GPU）：** 三項全部通過才會送上 RL 訓練。
  - **O1 保真：** Base 無扣分比例 ≥ .85；X06 Base 候選池中，各 prompt 內 r′ 與 M3 的 Spearman 平均 ≥ .95。
  - **O2 偵測退化：** 在正式 NFT u200、R03、1686 上，扣分比例都 ≥ .50；`r′(NFT) − r′(Base)` 的成對均值都低於 M3 的成對差，且 95% CI 上界 < 0。
  - **O3 不懲罰保品質的解：** c=1 臂（1694）的扣分比例 ≤ .25。

### 20.3 結果（預註冊門檻原樣套用）

| 檢查 | 結果 | 門檻 | 判定 |
| --- | --- | --- | --- |
| O1 Base 無扣分比例 | .90 | ≥ .85 | 通過 |
| O1 X06 Base 池 prompt 內 Spearman 平均（最小值） | .971（.851） | ≥ .95 | 通過 |
| O2 正式 NFT u200 | 扣分比例 .80；ΔM3 +.242 [−.057,+.530] → Δr′ −.189 [−.508,+.116] | 扣分比例 ≥ .50、Δr′ < ΔM3、CI 上界 < 0 | **未通過（CI 上界未 < 0）** |
| O2 R03 | 扣分比例 .69；ΔM3 −.343 → Δr′ −.640 [−.990,−.304] | 同上 | 通過 |
| O2 1686 | 扣分比例 .62；ΔM3 −.548 → Δr′ −.810 [−1.176,−.449] | 同上 | 通過 |
| O3 c=1（1694）扣分比例 | .13（平均扣分 .041） | ≤ .25 | 通過 |

〔PHASE2_W25I_PREREG §離線驗收結果〕

**描述性結果（不作門檻）：**

- DDPO 正式臂的扣分比例為 .14。
- X06 池的扣分比例：Base .18、DDPO .18、NFT .69。
- 68 題複驗集的 4 kHz 低通來源交互（恢復 loudness），在 M3 下為 +.304 [.216,.398]，在 r′ 下為 +.277 [.180,.379]。這符合預先寫下的限制：頻帶內的輕度變暗偏好不會被修正。

**處置：**

- RC（κ=1）未通過 O2，依規不進 RL。`P2_WS2_RC_s42_u200` 與只為 RC 而設的同卡 c=1 臂在該波都沒有部署；控制臂與 TS 臂照常部署（見第 19 章）。
- 任何 RC 修訂（例如改 κ）都要另立預註冊，並用未參與本次判定的新樣本重驗，不得就地修改門檻或參數〔PHASE2_W25I_PREREG §離線驗收結果〕。
- **時間戳限制：** 原標題的時間誤寫，實際約為 02:10（凍結）與 02:17（離線計算）。檔案系統只保留最後寫入時間，無法獨立證明凍結早於離線計算。保守起見，RC 依門檻不排程，已部署的項目也都不依賴這個 gate〔PHASE2_W25I_PREREG §更正與部署紀錄〕。
- 獨立審查：ADOPT。審查確認 φ 與離線的逐 clip 值逐位元一致，O1–O3 可以重現〔同上〕。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 | 等級 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RC 頻譜支持修正，κ=1（離線，不訓練） | 被評估臂為 s42 | 不用 GPU（使用既有 D100 音檔與分數） | 正式 NFT u200、R03、1686、c=1（1694）的 r200 音檔 | 每臂 100 clips；X06 池 | prompt bootstrap | FAIL（離線 gate O2 未通過，未上 GPU） | 不適用（未訓練） | κ=1 的 r′ 無法在 95% 水準下讓 u200 的分數低於 Base | RC 在 RL 中有效或無效；頻譜支持就是退化原因 | gate 判定：CONFIRMED（預註冊門檻）；機制假說：HYPOTHESIS |

### 20.4 研究意義

**可支持：**

- 簡單的 rolloff 帶外懲罰保真度很好：O1 與 O3 都通過，不懲罰 c=1 這類保品質的解。它也能把 R03、1686 這兩個 M3 已經下降的退化臂扣得更低。
- 但對最關鍵的正式 NFT u200（M3 點估計反而上升 +.242），修正後的差距 CI 仍然跨 0。換句話說，κ=1 的修正無法可靠地讓「騙到 M3 的退化音訊」分數低於 Base，而這正是 RC 原本要擋的情況。
- 這是一個保留下來的負面結果〔RESEARCH_HANDOFF §3〕。它也提醒我們，reward 的病灶不只在帶外：帶內的變暗偏好（例如 6 kHz 低通）本來就不在修正範圍內。

**尚不能支持：**

- RC 在 RL 訓練中的實際效果。它從未被訓練過。
- 「頻譜支持就是退化原因」。這仍是 HYPOTHESIS。
- 「調整 κ 就會通過」。這需要新的預註冊與新樣本，不能事後調參。
- Reward correction v2、組員分支的 reward guard 都尚未進行。組員分支 SpectralGuard 的合成實驗用到了定義真實品質的隱藏通道，屬於循環論證，不能當證據（合成證據，不是真實模型證據）〔RESEARCH_HANDOFF §5 第 4 點〕。


## 21. Official DiffusionNFT alignment

### 21.1 動機

Expr4 正式 NFT 在 ACE-Step 1.5 Base 上的品質明顯退化。正式 A3 第 200 輪 ΔFAD +5.89 [4.07, 7.18]、ΔKL-PaSST +0.523 [+0.336, +0.712]〔final_report;與第 4 章一致〕;Phase 2 的正式 NFT s42(1686,RTX 5090)ΔFAD +11.306 [+8.624, +13.618]〔REPORT_ASSETS.md「Master table」〕。可是 Rubric 論文用同一個演算法在 ACE-Step v1 上報告了正面結果。所以要先回答兩個問題:

1. 我們是不是把官方公式移植錯了?
2. 如果公式沒錯，我們和官方、和 Rubric 論文到底差在哪裡?

### 21.2 方法與控制變因

- **稽核對象**(逐行讀，附行號)〔NFT_OFFICIAL_RUBRIC_AUDIT.md §0〕:
  - 官方 NVlabs/DiffusionNFT commit `cbb14f84` 的 `train_nft_sd3.py`、`config/nft.py`、`config/base.py`、`stat_tracking.py`、`ema.py`;
  - Rubric 論文(arXiv 2610.03589 v2)的 A.5、A.7、A.10 節;
  - 本專案的 `expr4/algorithms/diffusion_nft.py`、`temporal_nft/tnft/objective.py`、`expr4/configs/expr4.yaml`、`ext/train_variant.py`。
- **性質**:這是程式與文件的稽核，不是 GPU 實驗。之後再用既有 override 部署一個「官方近似(輕量)」臂 `P2_OFF_light_s42` 做實證〔PHASE2_V1_VS_15_PREREG.md §A〕。
- **前提更正**:本機的 TemporalDiffusionNFT 跑的是 **ACE-Step 1.5 SFT**,不是 v1。專案裡原本沒有任何 v1 的 NFT 實作〔NFT_OFFICIAL_RUBRIC_AUDIT.md 結論 3〕(v1 對照見第 24 章)。

### 21.3 結果:逐項對照

**(a) 核心公式與官方逐行一致**〔NFT_OFFICIAL_RUBRIC_AUDIT.md 結論 1、§3.1、§4〕。以下都相同:

- 隱式正負策略 v± 與 NFT β=1;
- reward → 最適機率的映射 r = clamp(0.5 + clip(A, ±5)/10, 0, 1);
- adaptive weighting(fp64、detached、clip 1e-5);
- 倍率 `A_max/β`;
- 參考項形式 `c·mean(v_θ − v_ref)²`,而且 c=1e-4 和官方相同;
- old policy 的 soft update `d = min(0.001·step, 0.5)`,rollout 從 old policy 取樣;
- grad clip 1.0、loss 取平均、每輪 1 次 optimizer step、全程 CFG 1。

另一個值得注意的事實：官方的參考項只出現在程式碼裡，**論文正文和 Algorithm 1 都沒有**〔同 §1.1〕。

**(b) 對照表：官方 / Rubric 論文 / Expr4 正式**〔NFT_OFFICIAL_RUBRIC_AUDIT.md §1.2、§2.1、§3.1、§4〕

分類欄的意思:「✔」一致;「可改」是 Expr4 正式規格不同，但既有 override 就能改;「需程式」是現有 trainer 不支援，要寫新程式;「範圍」是研究範圍本來就不同。

| 項目 | 官方(SD3.5-M) | Rubric 論文(ACE-Step v1) | Expr4 正式(1.5 Base) | 分類 |
|---|---|---|---|---|
| 目標函式、v±、r 映射、adaptive weight | 同 | 同(β=1) | 同 | ✔ |
| old-policy 衰減、rollout 策略 | type 1、old | 同(rollout 策略寫法模糊) | type 1、old | ✔ |
| 參考係數 c | 1e-4 | **1e-3** | 1e-4 | ✔ 官方 / 可改(Rubric) |
| advantage 分母 | 1,152 個 reward 的 global std | batch-wide std(32 首) | **組內 4 首的母體 std** | 可改(近似)/ 需程式(精確) |
| 每次更新的 prompt 數 × G | 48 × 24 | 8 × 4 | **1 × 4** | 需程式(prompt 數)/ 可改(G) |
| 每步 (樣本 × t) 項數 | 10,368 | 1,248 | **16** | 部分可改 |
| 訓練 timestep | 10 步取 9 | 40 步取 39 | **50 步取 4(8%)** | 可改 |
| 時間網格 | SD3 shift 3,70% 在 t>0.5 | 未寫(v1 預設 shift 3) | shift 1,50% 在 t>0.5 | 需程式 |
| LR | 3e-4 | 3e-4 | **1e-4**(較保守) | 可改 |
| LoRA r/α、初始化 | 32/64、Gaussian | 32/64、Gaussian | 8/8、kaiming_uniform | 需程式 |
| EMA 評估權重 | 有(評估與存檔都用) | 有(細節未寫) | **無** | 需程式 |
| 訓練長度 | 單一 reward 約 1k step | **125 次更新(事先固定)** | 200 輪 | 可改 |
| 片段長度 | 影像 | 30 s | 10 s | 需程式 |
| 精度 / weight decay | fp16 + scaler / 1e-4 | fp32 / 未寫 | bf16 / 0.01 | 需程式(影響評估為低) |
| 骨幹 / reward / 指標 | SD3.5-M / 影像 RM / GenEval 等 | v1 3.5B / ALM rubric / CLAP、SongEval、Audiobox、聽測(**沒有 FAD、KL**) | 1.5 Base / M3 / M3、CLAP、FAD、KL-PaSST | 範圍 |

這裡有一個 G=4 的代數後果:組內母體 std 正規化下 max|A| = √3 ≈ 1.73,所以 r 只會落在 [0.327, 0.673];官方的 |A| 可以到 5〔同 §3.1、附錄 A〕。

**(c) 稽核當時對退化放大因子的排序(假說，信心中–低)**〔同 §5、§7〕:

1. 每步項數太少，梯度訊雜比低;
2. 組內 std 正規化;
3. 訓練長度超過 Rubric 的停止點;
4. timestep 子集太小，而且偏重小 t;
5. 參考項太弱;
6. 沒有 EMA。

稽核也判斷 LR 與 LoRA 尺度「每步更保守，不是過衝的原因」。

**(d) 後續證據修正了第 1 點。** 既有 T 系列在輪數相同的條件下，加大 G 或增加 timestep 都沒有避免劣化:T20(G8、200 輪)FAD 15.6;T43(16 個 timestep)19.9;T45(8 個)12.6。所以「梯度雜訊」假說被**部分否證**〔PHASE2_V1_VS_15_PREREG.md「依據」〕。不過勘誤也指出兩點〔同「勘誤與補充」1–2〕:

- 同設定重跑的 FAD 就有 13.4–18.0 的範圍，多數 200 輪的數字落在這個範圍裡;
- T22(G2、400 輪)原本歸錯類。

修正後的結論是:更新次數是主要因素之一，但不是唯一因素;只降低每步雜訊並不足以避免劣化。

**(e) 官方近似(輕量)臂 `P2_OFF_light_s42`**:設定為 G 24、advantage pooled、LR 3e-4、16 個分層 timestep、c_ref 1e-4、100 次更新，跑在 RTX 5090〔PHASE2_V1_VS_15_PREREG.md §A〕。

| 對比 | ΔCLAP | ΔFAD | ΔKL-PaSST | ΔM3 | GQ |
|---|---|---|---|---|---|
| official-like − 同卡 Base | −.1120 [−.1420, −.0809] | +9.454 [+7.286, +10.701] | +.699 [+.444, +.942] | +1.434 [+1.294, +1.586] | FAIL |
| official-like − 正式 NFT 1686 | +.0387 [+.0075, +.0706] | −1.851 [−4.749, +.420] | −.195 [−.393, −.008] | +1.982 [+1.595, +2.375] | — |
| official-like − T17(G8、100 輪) | −.0941 [−.1206, −.0682] | +7.540 [+6.027, +8.355] | +.544 [+.353, +.741] | +.810 [+.640, +1.003] | — |

〔master_vs_base.md `official_like` 列;settings_arms.md〕

在更新次數相同(100)的 T17 對照下，這個臂的 FAD 反而高 7.5。它和 T17 同時差了 LR、advantage、G、timestep 四項，無法歸因到單一旋鈕。它的 M3 上升、品質下降，型態是 reward hacking,不是第 22 章那種連 reward 都崩掉的 collapse。

### 21.4 研究意義

- **可支持**:
  - 品質退化**不是**官方公式移植錯誤造成的(程式事實，CONFIRMED)。
  - 我們和官方、Rubric 的差異集中在批次統計量與訓練設定。
  - 在 1.5 + M3 上把四個可改的旋鈕往官方靠攏(輕量版),並沒有消除退化(單一 seed,DESCRIPTIVE)。
- **不能支持**:
  - (c) 的排序只是假說。
  - 不能說「照官方設定就會好」,也不能說「沒照官方就是原因」。
  - 嚴格版的官方 recipe(多 prompt + batch std、r32/α64、EMA)還沒有跑過。
  - 不能拿我們的 FAD/KL 和 Rubric 論文直接比較，因為論文沒有報告這兩項。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| 程式稽核(官方 `cbb14f84` / Rubric v2 / expr4) | — | — | — | — | — | 已完成 | 不適用 | NFT 公式與官方等價(CONFIRMED) | 退化原因的排序 |
| `P2_OFF_light_s42`(G24、pooled、LR 3e-4、ts16 分層、c 1e-4、100u) | 42 | RTX 5090 | r100 | D100,100 | prompt-paired 95% | 已完成 | FAIL | 輕量官方近似仍退化(DESCRIPTIVE) | 單一旋鈕的效果;嚴格官方 recipe 的表現 |

---


## 22. Rubric-approximate 失敗原因及限制

### 22.1 動機

Rubric 論文在 ACE-Step v1 上用 NFT 得到正面結果，而且訓練預算很短、事先固定在 125 次更新〔NFT_OFFICIAL_RUBRIC_AUDIT.md §2.2〕。我們想知道：如果把既有 override 能改的部分換成 Rubric 的設定，在 ACE-Step 1.5 + M3 上能不能穩定訓練?

### 22.2 方法與控制變因

**臂:** `P2_RUB_approx_ws2_s42`(wave 25m)〔PHASE2_V1_VS_15_PREREG.md §A;PHASE2_W25R_RUB_LOO_PREREG.md §1〕
- 卡與 seed:RTX 5070 Ti,s42。
- 長度:125 次更新,checkpoint 0/50/100/125。
- 固定不變:G4、CFG 1、M3 凍結。
- 相對正式 NFT 同時改了 4 個旋鈕:
  - advantage group_std → **pooled**;
  - LR 1e-4 → **3e-4**;
  - c_ref 1e-4 → **1e-3**;
  - 每個 clip 的 timestep 4 → **39**。
- 另外更新次數是 125(正式為 200),這也是一項差異〔PHASE2_V1_VS_15_PREREG.md 勘誤 6〕。
- 數值 guard 沿用正式設定，只警告、不中止〔同 勘誤 3〕。

**比較基準:** 同卡 Base(5070 Ti 的 `P2_WS2_recover_X01b`)、D100、prompt-paired bootstrap〔PHASE2_W25R_RUB_LOO_PREREG.md §5 C2〕。

**無法對齊、必須記錄的項目**〔PHASE2_V1_VS_15_PREREG.md §A〕:
- 每次更新只用 1 個 prompt(Rubric 是 8 個);
- pooled 的分母缺少 prompt 間變異，所以 |A| 會偏大〔NFT_OFFICIAL_RUBRIC_AUDIT.md §3.1〕;
- LoRA 是 r8/α8,沒有 EMA;
- 片段 10 s(Rubric 是 30 s);
- RM 是 M3,不是 rubric RM。

### 22.3 結果:optimization collapse

| 臂 | 輪數 | ΔM3 | ΔCLAP | ΔFAD | ΔKL-PaSST | Δcentroid (Hz) | 絕對 FAD | GQ / 分類 |
|---|---|---|---|---|---|---|---|---|
| Rubric 近似 `P2_RUB_approx_ws2_s42` | 125 | **−3.363** [−3.668, −3.031] | −.2322 [−.2629, −.2020] | **+13.511** [+11.402, +14.855] | +.850 [+.628, +1.088] | +262 [+64, +450] | 20.28 | FAIL / **COLLAPSE** |
| 正式 NFT 同卡控制 `P2_WS2_ctrl_weak_s42_u200` | 200 | −.008 [−.317, +.279] | −.1091 [−.1361, −.0809] | +6.626 [+4.734, +8.113] | +.604 [+.394, +.830] | −1133 [−1320, −958] | 13.39 | FAIL / DEGRADED |
| Rubric 近似 − 正式控制 | — | −3.355 [−3.684, −3.022] | −.1231 [−.1489, −.0981] | +6.886 [+5.297, +8.351] | +.247 [+.094, +.392] | +1395 [+1280, +1507] | — | — |

〔rubric_loo.md;settings_arms.md〕

**為什麼叫 optimization collapse,而不只是 reward hacking:**
- reward hacking 的型態是 M3 上升、獨立品質指標下降。例子是第 21 章的 official-like light:M3 +1.434、FAD +9.454。
- 這個臂連優化目標 M3 本身都下降了 3.36。這個幅度遠大於同卡重跑的 M3 差異(約 .2–.3),也遠低於預先寫定的 COLLAPSE 門檻 −1.0〔PHASE2_W25R_RUB_LOO_PREREG.md §3〕。
- 換句話說，優化器連自己的目標都沒有守住，品質(FAD、CLAP、KL)也同時崩壞。

![學習曲線與 reference deviation](assets/figures/a_learning_curves.png)
> 圖 22.1:右上是訓練 prompt 上的 M3(MA10),右下是 `reference_deviation`(MA10,對數軸)。Rubric 近似臂(紫線)的訓練 reward 在前 100 輪內急降，之後不再回升;它的 reference_deviation 也升到圖中所有臂的最高(以上為目測，不是表格數值)。限制有兩點：這個欄位是逐輪、單一 prompt 的 on-policy 量;DDPO 的同名欄位其實是 KL,不能和 NFT 曲線直接比較〔NUMERICAL_AUDIT_2026-12-20.md A、A′〕。

**為什麼無法歸因:** 4 個旋鈕(加上更新次數)同時改變，而且各自都有合理的機制假說:
- pooled 讓 |A| 偏大;
- LR 3e-4 搭配每次只有 4 首樣本，符合「雜訊主導 + AdamW 隨機遊走」的情境〔RUBRIC_BRANCH_REVIEW_9954a3b.md §5.3〕;
- c_ref 1e-3 仍然是弱約束。

另有一個外部先驗:在 1.5 SFT(30 s、AIME reward,設定不同)上，第 10 輪的 reference velocity MSE 在 lr 3e-4 時是 .0468,降到 1e-4 後是 .0037〔NFT_OFFICIAL_RUBRIC_AUDIT.md §3.2〕。這只能當先驗，不能當本臂的證據。

### 22.4 Wave 25r leave-one-out(4 臂中 1 臂已完成，其餘 PENDING)

**問題:** 4 個旋鈕中，哪一個「還原成正式值」就足以讓崩潰消失?條件是同卡、同 seed、同為 125 輪〔PHASE2_W25R_RUB_LOO_PREREG.md §1〕。

**共同設定:** 全部在 lane 1(RTX 5070 Ti)、s42、125 輪、G4、CFG 1、M3 凍結〔同 §2〕。

| ID | 還原的旋鈕 | 其餘(與 approx 相同) | 狀態(12/20 15:21Z 建置) |
|---|---|---|---|
| `P2_RUBLOO_lr1e4_s42` | LR 3e-4 → 1e-4 | pooled、c_ref 1e-3、39 ts | 已完成：DEGRADED |
| `P2_RUBLOO_groupstd_s42` | pooled → group_std | LR 3e-4、c_ref 1e-3、39 ts | 執行中 → PENDING |
| `P2_RUBLOO_cref1e4_s42` | c_ref 1e-3 → 1e-4 | pooled、LR 3e-4、39 ts | 排程中 → PENDING |
| `P2_RUBLOO_ts4_s42` | 39 → 4 timesteps/clip | pooled、LR 3e-4、c_ref 1e-3 | 排程中 → PENDING |

〔PHASE2_W25R_RUB_LOO_PREREG.md §2;rubric_loo.md〕

**預先凍結的規則**(修訂 A1 在任何 LOO 結果產生前寫下)〔同 §5〕:
- **分類**(互斥，依序判定):
  1. COLLAPSE:ΔM3 點估計 < −1.0;
  2. DEGRADED:任一非劣性邊界失敗;
  3. NONINF:三項邊界都守住，但沒有獨立改善;
  4. PASS:strict GQ。
- **歸因規則:** 還原臂不是 COLLAPSE,就記為「該旋鈕在此設定下是崩潰的必要條件之一」。可能有多個旋鈕都符合，也可能一個都沒有，兩種情況都照實記錄。
- **比較方式:**
  - 每臂只用第 125 輪的 EVD,不挑 checkpoint;
  - bootstrap 用 `default_rng(42)`,均值指標 4,000 次、FAD 1,000 次;
  - guard 不新增也不放寬，觸發 guard 的臂記為 FAIL,不重跑。
- **不做的事**〔同 §4〕:
  - 不加 seed、不延長輪數;s43 複驗要另立波次(HOLD)。
  - 不使用嘉元 branch 的 RC、SpectralGuard、PromptContrast。
- **時程:** 估計合計 8.7 GPU-h〔同 §2〕;lane 1 最晚 12/21 07:55(台灣時間)完成(附錄 B,12/20 15:37Z 排程)。

**第一臂結果(`P2_RUBLOO_lr1e4_s42`,只把 LR 從 3e-4 降回 1e-4;5070 Ti、s42、第 125 輪)**〔rubric_loo.md,15:21Z 建置〕:

| 指標 | 對同卡 Base | 減去 approx 臂 |
|---|---|---|
| ΔM3 | +.345 [−.014, +.673] | +3.708 [+3.274, +4.122] |
| ΔFAD | +5.133 [+3.287, +7.080] | −8.378 [−10.289, −5.686] |
| ΔCLAP | −.0577 [−.0870, −.0291] | +.1745 [+.1410, +.2088] |
| ΔKL-PaSST | +.400 [+.204, +.615] | — |

- **分類:DEGRADED**(不是 COLLAPSE,但非劣性邊界失敗)。依預先凍結的歸因規則，記為「LR 3e-4 是此設定下崩潰的必要條件之一」。
- 只降 LR 就讓 M3 從 −3.36 回到約 +.35,但品質仍明顯比 Base 差(FAD +5.1),程度和同卡的正式 NFT s42 相近(FAD +6.6)。
- **不能支持:** 「只要 LR 對了就沒問題」。另外三臂還沒跑完，可能還有其他旋鈕也符合必要條件；而且只有一個 seed(DESCRIPTIVE)。

### 22.5 為什麼不能稱為 Rubric 論文的重現或否證

- **RM、骨幹、資料都不同:**
  - M3 vs ALM rubric;
  - 1.5 Base vs v1 3.5B;
  - D100 vs MusicCaps;
  - 10 s vs 30 s。
- **批次設定也不同:** 1 prompt/update vs 8;pooled ≠ batch std;r8/α8 + kaiming vs r32/α64 + Gaussian;Euler 50 步 shift 1 vs DPM 40 步;沒有 EMA〔NFT_OFFICIAL_RUBRIC_AUDIT.md §4〕。
- **論文沒有 FAD/KL**,我們最主要的劣化指標無法和論文比較〔同 結論 4〕。
- **論文自己也記錄了失敗模式**〔同 §2.2〕:
  - Music Flamingo joint 有 98% 的片段 7 維同分;
  - Qwen2-Audio 的 CLAP 掉約 1/4–1/3;
  - 200 次更新的 run 在第 50/100 次比第 150/200 次好;
  - 屬性任務在 20–40 次更新見頂。

  「長訓練會劣化」和文獻方向一致，但我們這個臂不是同一個實驗。
- **完整的 Rubric recipe 需要新程式。** 多 prompt 的 trainer 路徑目前要求 `prompts_per_round == 1`〔PHASE2_W25R_RUB_LOO_PREREG.md §1〕,需要嘉元 branch 修正後才能跑(第 23 章),要另立波次。

### 22.6 研究意義

- **可支持**:
  - 在「1.5 Base + M3 + 每次更新 1 個 prompt」的近似設定下，這 4 個旋鈕一起改，會讓 s42 發生 optimization collapse:M3 與品質同時崩壞(單一 seed,DESCRIPTIVE)。
  - 這個失敗不能只用「M3 被 hack」解釋。
- **不能支持**:
  - 完整的旋鈕歸因：目前只知道 LR 3e-4 是必要條件之一，另外三臂 PENDING;
  - Rubric recipe 在 1.5 上是否可行;
  - 任何關於 Rubric 論文本身對錯的結論;
  - 跨 seed 推廣。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| `P2_RUB_approx_ws2_s42`(pooled、LR 3e-4、c 1e-3、39 ts、125u) | 42 | RTX 5070 Ti | r125 | D100,100 | prompt-paired 95% | 已完成 | FAIL(COLLAPSE) | 此近似設定下發生 optimization collapse(DESCRIPTIVE) | 單一旋鈕歸因;重現或否證 Rubric 論文 |
| `P2_RUBLOO_lr1e4_s42` | 42 | RTX 5070 Ti | r125 | D100,100 | 同上 | 已完成 | FAIL(DEGRADED) | LR 3e-4 是此設定下崩潰的必要條件之一(預註冊規則，單 seed) | LR 是唯一原因 |
| `P2_RUBLOO_groupstd/cref1e4/ts4_s42` | 42 | RTX 5070 Ti | r125 | D100,100 | 同上 | 執行中 / PENDING | PENDING | — | 結果出來前不做歸因 |

---


## 23. 嘉元 branch 的完整審查及待修正項目

### 23.1 動機

組員的分支 `feat/nft-rubric-alignment`(commit `9954a3b`,parent `af68e29`,10 個檔案,+2078/−39 行)實作的，正是第 21、22 章指出「現有 trainer 做不到、需要新程式」的部分:
- 每次更新多個 prompt + batch std;
- LoRA r32/α64 + Gaussian 初始化;
- 官方式 EMA;
- 40 步、shift 3、fp32;
- reference deviation 中止 guard 等。

要把它放進正式研究的 wave,必須先確認三件事：數學對不對、會不會改變既有 baseline、能不能真的跑起來〔RUBRIC_BRANCH_REVIEW_9954a3b.md 開頭、§1〕。

### 23.2 方法與控制變因

- **審查者:** Claude(Opus 5.5)subagent。它不是作者，但和主研究對話屬於同一個模型家族，所以「獨立」只代表沒有參與撰寫這份程式碼〔同 開頭〕。
- **審查方式:**
  - 讀完整 diff,逐項比對官方 `cbb14f84` 與 Rubric 稽核;
  - 在 scratch 用 CPU 跑測試;
  - 用真實的 `Expr4Policy` 類別加假 DiT,重現 policy 建構;
  - 用 legacy `git merge-tree` 試合併到主研究 HEAD `c5fdfe1`。
- **主 worktree 全程唯讀**〔同 §1〕。
- **證據標記:**[C] 程式碼明確顯示、[R] 實際執行驗證、[I] 推斷、[U] 無法查證。

### 23.3 結果

**總判定**〔同 第 1–2 行、§0〕

| 項目 | 結果 |
|---|---|
| DISPOSITION | **ADOPT_AFTER_FIXES** |
| math | **PASS**:M1–M17 都沒有找到符號、reduction 維度、分母或 advantage 方向的錯誤 |
| code | **FAIL**:有一個必定發生的崩潰(F1)和一個會默默失真的 bug(F2) |
| baseline_unchanged | **PASS** |
| tests | **PASS**(唯一的失敗是既有的環境依賴) |

**數學重點**〔同 §2〕:
- NFT 目標函式檔沒有被修改(sha256 釘選仍通過)。
- `batch_std` 的 raw 模式與 Rubric A.5/A.10 一致(組內置中，再除以整批母體 std + 1e-4,裁到 ±5);`prompt_centered` 則是官方與 Rubric 都沒有的新變體。
- loss 對 32×39 項取平均，每輪一次 clip、一次 step、一次 old 更新，和官方相同。
- EMA 衰減式和官方一樣，只差起始步數 1 步：首步 d 為 0.10,官方為 0.18;s ≥ 80 之後都封頂在 0.9,影響可忽略。
- prompt-contrastive(M16)的數學正確，但它在消去與文字無關偏誤的同時，也會消去與文字無關的**真實品質**訊號。

**baseline 不變**〔同 §3.1〕:
- 新選項全部關閉時，訓練路徑和 `af68e29` 逐行等價。
- 正式 fingerprint `6dd49a65…`、T33 `14621412…`、DDPO-dual `27915475…`,以及 ≥80 份既有 YAML 的 expected counts 都沒變 [R]。
- 例外有兩個:
  - EVD 紀錄多了兩個 key;
  - code hash 改變，所以舊 run 不能用新程式 resume,**只能以新的 snapshot bundle 部署**。

**測試結果**(CPU)〔同 §6〕

| 執行 | 樹 | 結果 |
|---|---|---|
| A | 9954a3b,只跑新測試 | 3 passed |
| B | 9954a3b,既有測試 | 295 passed / 88 skipped / 1 failed |
| E | c5fdfe1 基準 | 295 passed / 106 skipped / 1 failed |
| D | 試合併(c5fdfe1 + 9954a3b,解完衝突) | **298 passed / 106 skipped / 1 failed** |

- 唯一的失敗在所有樹上都相同，是沒有設定 `GCCA_ROOT` 造成的環境依賴，不是 regression。
- 需要 GCCA 或 CUDA 的 88–106 個測試沒有執行。
- 新測試把 GCCA 的 `GuidedPolicy` 換成空殼，所以 fp32 路徑沒有被測到，F1 就是這樣漏掉的〔同 §3.5〕。

**待修正項目**(必修 F1–F6 出自 §8(b);F7 出自 12/20 數值稽核追加)

| # | 位置 | 問題 | 修法建議 |
|---|---|---|---|
| F1 | `expr4/algorithms/policy.py:203` | `self.decoder_dtype = torch.float32` 是對 GCCA 唯讀 property 賦值,fp32 YAML(`P2_RUB_full_s42`)建構 policy 時必定丟出 `AttributeError`(已用真實類別重現 [R]) | 刪掉這一行。`model.decoder.float()` 之後，property 會自動回報 fp32(已在 scratch 驗證 [R]) |
| F2 | `train_variant.py` 的 `reset_policy`(被 `run_smoke` 與「呼叫端自帶 policy」的路徑呼叫) | policy 只用正式設定建一次，之後只重設 LoRA 數值，所以 `lora.r/alpha/target_modules`、`acestep.steps/shift`、`precision` **默默不生效**。具體後果:r=8 的矩陣被灌入 std 1/32 的 Gaussian;用 `randperm(40)` 的索引去取 50 步網格，只訓練到 t ≥ 0.22;round-0 被標成 40 步 / shift 3,實際卻是 formal sampler 生成的 [C] | 在 `reset_policy` 開頭加一致性檢查(K == steps、`time_grid_ok`、LoRA r/α/targets 與 cfg 相同、fp32 旗標相符),不符就丟 `NonRetryableError`;或在 `run_smoke` 為每個 variant 重建 policy |
| F3 | `train_variant.py`(合併到 c5fdfe1 時) | 3 段文字衝突：模組 docstring、`apply_overrides` 的 `known` 集合、`shared_round0` 的 docstring | 兩邊的 docstring 都保留;`known` 取聯集並加入 `"backend"`(scratch 已試解，測試結果見上表 D) |
| F4 | `apply_overrides`(接在 v1 backend 區塊之後) | 和 v1 backend 組合時:`precision: fp32` 被 `ExprV1Policy` 忽略;`lora.target_modules`、`acestep.*` 會覆蓋 v1 自己的目標模組與網格 | `backend: acestep_v1` 與上述旋鈕同時出現時一律拒絕(或另外實作 v1 支援) |
| F5 | `P2_RUB_full_lr1e4_rc_s42.yaml` | 疊加的 RC(κ=1)已**未通過**預註冊離線 gate O2(`PHASE2_W25I_PREREG.md` 第 89、95 行) | 不放進 bundle;要做須先另立 RC 預註冊，並用新樣本重驗(同檔第 107 行) |
| F6 | 新增 item(解讀所需，不阻擋 smoke) | 40 步 / shift 3 的 run 會改變 Base 的生成分佈;EVD 只評 EMA 權重，和其他用 raw 權重的臂不能直接比較 | 補一個同卡、40 步 / shift 3 的 Base(B=0)EVD;最終 checkpoint 同時評 raw 與 EMA |
| F7 | `abort_reference_deviation`(5 輪平均 > .05) | 這是設計問題，不是程式錯誤。guard 依據的是逐輪、單一 prompt 的 on-policy 指標。正式設定的 s43(c=1e-4)在第 191 輪到過 .66,但它在固定 Base bank 上的 drift 並不特殊〔同 追加;NUMERICAL_AUDIT_2026-12-20.md A2/A3〕 | 採用前先決定這個 guard 要擋的是 on-policy 樣本偏移還是參數 drift,並預先登記中止後怎麼處理 |

**其他項目:**
- E2:fp32 stock 取樣可能出現 dtype 不符，必須用真模型 smoke 驗證 [U]。
- E5–E10:屬於低嚴重度。
- 不阻擋的建議〔同 §8(b)〕:
  - EMA 起始 s 改為 1;
  - 補一個「中斷 vs 不中斷」逐位元相同的 resume 測試;
  - 依 smoke 實測值修正 `minutes` 與 `mem_gb`;
  - 修正 README 中「48GB」「嚴格對齊」「保守」「零額外成本」等措辭。

**有效步長 2.8–3.7× 的計算(推斷 [I])**〔同 §5.2〕

1. 第一步 Adam 近似為 sign 更新。因為 B₀ = 0,A 的梯度是 0,只有 B 會動:ΔW₁ = (α/r)·ΔB·A,其中 ΔB ≈ −lr·sign(·)。
2. 所以 ‖ΔW₁‖_F ≈ lr·(α/r)·√(d_out·r·d_in)·σ_A。
3. 代入兩種設定:
   - 本分支(α/r=2、r=32、σ_A=1/32):2·√32·(1/32) = 0.354;
   - 已崩潰的 approx 臂(α/r=1、r=8、kaiming 下 σ_A=1/√(3·d_in)):√8/√(3·d_in)。
4. 比值 = (lr_J / lr_a) × 0.125 × √(3·d_in)。d_in 取 1536–2560 時，比值 = (lr 比) × 8.5–11。
5. 結果:
   - 本分支 lr 1e-4 對 approx 的 3e-4,每步位移約 **2.8–3.7 倍**;
   - lr 3e-4 版約 8.5–11 倍。

所以 README 說的「保守 lr 1e-4」,相對已崩潰的臂其實並不保守。限制如下:
- d_in 範圍取自稽核附錄 [U];
- 審查者預測 J-full 很可能在前 10–20 輪觸發 abort,這只是推斷，尚未驗證;
- 外部旁證(1.5 SFT 上 lr 3e-4 讓參考偏移快約 10 倍)來自不同設定。

**研究設計與誠信**〔同 §5.3、§7〕:
- **無法歸因:** 相對 approx 臂同時改了 ≥12 個旋鈕。每次更新樣本 ×8、shift 3 偏向穩定，有效步長 ×3–11 偏向不穩定，所以結果只能當「整包 all-in pilot」。
- **合成實驗不能當音樂證據:**
  - SpectralGuard 懲罰的隱藏通道，正是定義 true quality 的同一個通道，是循環論證;
  - PromptContrast 的勝利由合成 RM 的建構方式保證;
  - 合成 baseline 也沒有對齊。
- **命名:** 只能稱為「Rubric 作法對齊的近似」,不能稱為重現。
- **成本:** prompt-contrastive 每輪要多做 32 × 7 = 224 次 M3 評分(reward 成本 ×8),所以「零額外成本」不成立。

**隔離 opt-in 原則與下一步**〔同 §3.1、§8(a)〕:
- 新功能一律 opt-in。選項全部關閉時必須和 baseline 逐行等價(已驗證)。
- 只能放進**新的、隔離的** snapshot bundle,不能熱換進執行中的 snapshot。
- 最小可行路徑:解完 F3 後，不動演算法碼，以獨立 train_variant item 對 `P2_RUB_full_lr1e4_s42`(bf16,5090)跑 `--limit-rounds 3` 的真模型 smoke。這條路徑會套用全部旋鈕，避開 F2。
- smoke 的驗收項目:
  - zero-effect;
  - K=40、t>0.5 比例 0.75;
  - LoRA 參數 22,020,096;
  - 每輪 1 step、1,248 次 backward;
  - grad 與 reward 都有限;
  - 峰值 VRAM 與 s/輪;
  - EMA step 遞增、local round-0、EVD 使用 40 步與 EMA;
  - resume 還原。
- fp32 版要等 F1 修好才能 smoke;RC 版不跑。
- 如果要解釋 approx 為什麼崩潰，審查建議的最短診斷是:approx 只改 `prompts_per_round: 8`;另一格只把 lr 降到 1e-4〔同 §8(c)〕。
- 目前狀態：修正與真模型 smoke 都列為 HOLD〔RESEARCH_HANDOFF_LATEST.md §5、§6〕。

### 23.4 研究意義

- **可支持**:
  - 此分支的數學與官方、Rubric 一致，補上了我們 trainer 缺的多 prompt + batch std 路徑。
  - 選項關閉時不會改變任何既有 baseline。
  - 修完 F1–F4 後，就能在隔離 bundle 進行工程 smoke。
- **不能支持**:
  - 沒有任何真模型(ACE-Step 1.5 + M3)執行，所以不能說「Rubric 對齊 recipe 能穩定 1.5 上的 NFT」。
  - 合成實驗的結果不能當成音樂生成證據。
  - 整包 pilot 即使成功，也不能歸因到任何單一作法。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| 分支 `9954a3b` 程式審查 + CPU 測試(試合併 298 passed / 106 skipped / 1 failed)+ 建構重現 | — | CPU | — | — | — | 已完成 | 不適用 | math PASS、baseline 不變、F1 已重現(CONFIRMED,程式層級) | 真模型上的穩定性、VRAM、速度 |
| `P2_RUB_full_lr1e4_s42` 3 輪真模型 smoke | 42 | RTX 5090(規劃) | — | — | — | PENDING(HOLD) | 不適用 | — | 修正與重新審查前不得部署 |

---


## 24. ACE-Step v1 vs v1.5

### 24.1 動機

Rubric 論文在 ACE-Step v1 上得到正面結果，我們在 1.5 上看到穩定的品質退化。很自然會問：退化是不是和模型版本有關?問題是，專案原本沒有任何 v1 的 NFT 證據(TemporalDiffusionNFT 跑的是 1.5 SFT)〔NFT_OFFICIAL_RUBRIC_AUDIT.md 結論 3〕。因此要新建一個 v1 backend,在其他條件盡量相同的前提下直接比較〔PHASE2_V1_VS_15_PREREG.md 目標〕。

### 24.2 方法與控制變因

**實作(wave 25p)**〔PHASE2_V1_IMPL.md §1–§3〕
- **權重:** HF `ACE-Step-v1-3.5B` @`82cd0d7b`(Apache-2.0)。14 個檔案共 8,275,795,939 bytes,重啟後整包重算 sha256,14/14 相符。
- **上游程式:** `ace-step/ACE-Step` @`2571b814`,其中 13 個檔案的 sha256 寫死，載入時逐一比對。
- **相依套件:** 另外隔離安裝，沒有裝進共用的 venv。
- **`ExprV1Policy`:**
  - LoRA r8/α8,加在 24 個 block 的 attn/cross_attn 的 `to_q/k/v/out.0`,共 192 個模組，預估 7,864,320 個參數(1.5 是 5,505,024);
  - kaiming 初始化(seed 42),B=0;
  - old decay type 1,直接綁定原本的 NFTGenerator 函式;
  - bf16 autocast;
  - 取樣器照搬上游非 CFG 分支:FlowMatchEuler shift 3.0、50 步、omega 0,只允許 CFG 1;
  - 每個 v1 run 自己產生 round 0。
- **1.5 路徑不受影響:** 110 個舊 fingerprint 逐位元不變〔同 §8〕。

**固定條件**〔PHASE2_V1_VS_15_PREREG.md、§B〕:M3、D100、訓練 prompt、seed 方案、CFG 1、50 步、同一個 evaluator 與同一組指標;GQ 門檻不變。

**無法對齊、必須在結果中註明**〔PHASE2_V1_IMPL.md §4–§5〕:
- **架構與規模:** v1 是 3.5B linear-attention DiT,1.5 是 GQA DiT。
- **文字編碼器:** v1 用 UMT5,1.5 用 Qwen3-Embedding。
- **LoRA 參數數量不同。**
- **vocoder 頻寬:** v1 上限約 16 kHz,所以 centroid、rolloff 只能看各自相對 Base 的變化。
- **shift:** v1 是 3.0(74% 的步落在 t>0.5),1.5 是 1.0。
- **相同 seed 不代表相同 noise。**
- **autocast:** v1 Base 在 autocast 下 decode,和上游 pipeline 不是逐位元相同。
- **尾端裁切(預註冊偏差):** v1 生成 108 frame(約 10.031 s),再從尾端裁掉約 31 ms 到 480,000 samples。這違反 Expr4「不裁切」的原則。

**項目與阻塞規則**〔PHASE2_V1_IMPL.md §6;PHASE2_V1_VS_15_PREREG.md「Part B 部署紀錄」〕
- **smoke:** `P2_V1_smoke_ws2`(5070 Ti,峰值上限 15 GB)、`P2_V1_smoke_5090`,各做 S1–S3(載入、零效果、歌詞 id、網格、LoRA 佈局、M3 評分、3 輪 NFT + resume)。
- **同卡 Base:** `P2_V1_base_evd`(5090,D100)。
- **兩個訓練臂(5090,s42,200 輪):** formal `P2_V1_nft_formal_s42`(c_ref 1e-4)與 strong `P2_V1_nft_strong_s42`(c_ref 1)。必須等兩張卡的 smoke 和 v1 Base EVD 都 PASS 才會開始。
- **比較方式:** 只和 v1 自己的 Base 比;再算 (v1 Δ) − (1.5 Δ) 的 prompt-paired DiD,屬描述性〔backbone_v1_vs_15.md 註〕。

**擴展 gate(wave 25r,mode `v1_expansion`,逐組判定)**〔PHASE2_W25R_PREREG.md §3〕
- **formal 加 s43/s44 的條件:** GQ 通過，或 FAD CI95 上界 ≤ +.50。實際上等於「FAD 上界 ≤ +.50」。
- **strong 加 seed 的條件:** GQ 通過。
- 否定結果不擴大 seed。
- 長程(400/600 輪)是 HOLD,要另立預註冊。

**預先寫定的講法**〔PHASE2_V1_VS_15_PREREG.md「v1 判讀」〕:
- v1 正式 NFT 也劣化，而強 reference 能拉回 Base → 劣化與模型版本無關，主要來自 reference 強度與更新累積。
- v1 不劣化 → 劣化與 1.5 有關。

### 24.3 結果與目前狀態

- **`P2_V1_smoke_ws2`:PASS**〔RESEARCH_HANDOFF_LATEST.md §11〕。smoke 的規則是全部檢查通過才記 PASS,所以這代表 5070 Ti 上的 S1–S3 都過了，包括 ≤15 GB 的上限〔PHASE2_V1_IMPL.md §7〕。實際峰值 VRAM 與每首生成秒數：未查證(來源沒有列出數值)。
- **`P2_V1_smoke_5090`:** 狀態未查證(交接文件只寫排在 25o 之後)。
- **其餘項目:** `P2_V1_base_evd`、`P2_V1_nft_formal_s42`、`P2_V1_nft_strong_s42` 在 12/20 13:31Z 建置時都是 NOT_STARTED,**排程中，結果 PENDING**〔backbone_v1_vs_15.md;REPORT_ASSETS.md「ACE-Step v1」〕。
- **時程:** v1 smoke、Base EVD 與兩臂最晚 12/21 10:47(台灣時間)完成;擴展 gate 與 v1 s43/s44 在 12/21 18:00 凍結之後(附錄 B,12/20 15:37Z 排程)。v1 結果不阻塞主報告〔PHASE2_V1_VS_15_PREREG.md「Part B 部署紀錄」〕。

**表 backbone_v1_vs_15(節錄;每臂對自己骨幹的 Base,RTX 5090,D100)**

| 方法 | seed | 骨幹 | ΔFAD | ΔCLAP | ΔM3 | GQ | 狀態 |
|---|---|---|---|---|---|---|---|
| NFT formal(c 1e-4) | 42 | v1 | — | — | — | — | PENDING |
| NFT formal(c 1e-4) | 42 | 1.5(1686) | +11.306 [+8.624, +13.618] | −.1507 [−.1815, −.1196] | −.548 [−.923, −.184] | FAIL | 已完成 |
| NFT formal(c 1e-4) | 43 / 44 | 1.5 | +4.572 [+2.943, +5.902] / +2.711 [+1.480, +3.894] | −.0672 / −.0153 | +1.170 / +1.094 | FAIL / FAIL | 已完成 |
| NFT c=1 | 42 | v1 | — | — | — | — | PENDING |
| NFT c=1 | 42 / 43 / 44 | 1.5 | +.464 [+.042, +.794] / +.288 [−.248, +.698] / −.221 [−.589, +.093] | +.0033 / +.0088 / +.0060 | +.196 / +.297 / +.139 | FAIL / FAIL / NONINF | 已完成 |
| DiD(v1 Δ − 1.5 Δ) | 42 | — | — | — | — | — | PENDING |

〔backbone_v1_vs_15.md〕1.5 的數字沿用總表。v1 s43/s44 只有在 gate 放行時才會跑。

讀 1.5 這幾列時要注意:正式 NFT s42 的 FAD(+11.3)和 s43/s44(+4.6、+2.7)差距很大，而同設定同卡重跑的 FAD 全距就有約 4.4〔REPORT_ASSETS.md「Notes」〕。所以 v1 的單一 seed 結果要和這個變異範圍一起看。

### 24.4 研究意義

- **目前可支持**:
  - v1 backend 在 5070 Ti 上通過了完整的工程 smoke;
  - 加入 v1 沒有改變任何 1.5 實驗的訓練 fingerprint。
- **不能支持(PENDING 前)**:
  - 不能回答「退化是否專屬於 1.5」。
- **結果出來後也要注意**:
  - v1 只有單一 seed,一律 DESCRIPTIVE。
  - 就算 v1 不劣化，「與 1.5 有關」指的也是**一整包差異**(架構、文字編碼器、shift 3、vocoder 等),不能歸因到單一因素。
  - v1 − 1.5 的絕對差混入了以上所有因素，只能當描述。
  - 這個對照用的仍是 M3 和我們的設定，不是 Rubric 論文的 recipe;要在兩個骨幹上用同一組 Rubric 式超參數比較，還需要第 23 章的程式〔NFT_OFFICIAL_RUBRIC_AUDIT.md §6.3〕。

**證據標籤**

| Config | seed | GPU | checkpoint | n | CI | 狀態 | GQ 門檻 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|---|---|
| `P2_V1_smoke_ws2`(S1–S3,上限 15 GB) | — | RTX 5070 Ti | 3 輪 smoke | — | — | 已完成(PASS) | 不適用 | v1 pipeline 在 5070 Ti 上可運作 | 任何品質結論;實際 VRAM 數值(未查證) |
| `P2_V1_base_evd` / `P2_V1_nft_formal_s42` / `P2_V1_nft_strong_s42` | 42 | RTX 5090 | r200 | D100,100 | prompt-paired 95% | PENDING | PENDING | — | 結果出來前不得推論骨幹效應 |
| 1.5 對照列(1686、Q4 s43/s44、c=1 s42–s44) | 42–44 | RTX 5090 | r200 | D100,100 | prompt-paired 95% | 已完成 | FAIL ×5、NONINF ×1 | 1.5 上正式 NFT 退化、c=1 接近 Base(CONFIRMED / DESCRIPTIVE) | v1 的行為 |


## 25. 盲聽音訊 integrity audit 摘要

**動機。** 組員試聽線上盲聽時發現，同一題組裡有幾段音樂非常相似，懷疑檔案重複、對照表錯誤，或 LoRA 沒有載入。在收正式資料前，必須先確定送出去的刺激是正確的。

**方法。**
- 分析原始生成 WAV(生成檔的逐位元組複本)，不用部署後的 MP3。
- 比對整條指紋鏈：生成 manifest → WAV sha256 → 預期組別 → 私有對照表 → 部署 MP3 sha256。
- 核對五個 checkpoint 與 LoRA state 的 sha256,以及 LoRA 權重大小。
- 計算 12 組 × 10 對的 waveform correlation、MSE、STFT cosine、log-spectral distance、0.5 秒分段 RMS 與尾段音量。
- 用兩種噪聲底當尺度：同 GPU 重複生成，以及 5090 對 5070 Ti。
- 稽核由盲聽專用對話執行，經獨立驗證(主要數字重算相符)。

**結果(已完成，PASS)。**

| 要排除的可能 | 結果 | 證據 |
|---|---|---|
| 同一檔案被重複引用 | 排除 | 60 個 sha256 全部不同 |
| 對照表／映射錯誤 | 排除 | 指紋鏈三段比對 60/60、5×12、60/60,組別歸屬 0 錯 |
| 生成長度或格式不同 | 排除 | 全部 48 kHz、雙聲道、10.000 s;沒有裁切或 fade,只加整段增益(−19.5 LUFS) |
| padding／編碼錯誤 | 排除 | 檔尾沒有精確為 0 的樣本；尾段靜音是模型生成的低電平聲音(約 −57 至 −63 dBFS) |
| 誤載同一個 checkpoint | 排除 | 五個 checkpoint sha256 互不相同，各自等於 `state.pt` 的 sha256 |
| LoRA 沒有啟用 | 排除 | Adaptive PI 的 LoRA sha 等於生成時登記的 sha;‖BA‖ = 1.41,不是 0 |
| GPU 隨機性 | 排除 | 同一張 5090 上重複生成 Base,6 個 prompt 的 sha256 完全相同，所以差異只能來自 LoRA |

- **相似的兩段(只和舊版五方法題組有關，新版 `web3` 不含 Adaptive PI):** 9/12 組裡最相似的一對都是 **Base 與 Adaptive Reference PI**(δ = 1.2e-3,s42,第 200 輪)。這 9 組的 waveform correlation 是 .995–.999,12 組平均 .985、最小 .935,差異 SNR 中位數 22.4 dB。
- **噪聲底：** 同一個 Base 換 GPU(5090 對 5070 Ti)的差異 SNR 是 11.5–36.0 dB,和上面同一個數量級。也就是說，Adaptive PI 對 Base 的改變，大約和換一張 GPU 的影響差不多大。
- **尾段：** 稽核也檢查了各方法的尾段音量與長度。所有檔案都是完整的 10.000 秒，沒有補零、裁切或編碼錯誤；各方法之間觀察到的差異都是模型的真實輸出。逐方法的尾段結果涉及可辨識的聽感特徵，放在研究者專用附錄，盲聽收集結束後公開(理由見附錄 A)。

**和客觀指標一致。** D100 上，Adaptive PI s42(5090)相對 Base 的變化是所有 NFT 設定中最小的:ΔCLAP +.0011 [−.0038, +.0060]、ΔFAD +.028 [−.099, +.156]、ΔM3 +.032 [+.014, +.050]。但同樣設定換成 s43、s44,ΔM3 是 +.478 與 +.474,模型明顯離開了 Base〔assets/tables/master_vs_base〕。**所以「接近 Base」是 s42 這個 checkpoint 的現象，不是 Adaptive Reference 的一般性質。**

**相似的原因目前還沒確定(HYPOTHESIS)。**
- 一個可能的解釋：PI 控制器在第 159–168 輪把 reference 係數 c 推到上限 10,把模型拉回起點附近。
- 但到第 200 輪時 c 已回到 .64。Adaptive PI 與 fixed c=1 的 ‖BA‖(1.41 對 1.49)、與起點的距離(3.88 對 3.95)、drift 也都相近，兩者相對 Base 的 correlation 卻差很多(.985 對 .898)。權重大小與 drift 都解釋不了這個差別。
- 要確定機制，還需要比較第 150 輪與第 200 輪的生成，或分析 LoRA 的方向。這項還沒排程。

| Config | seed | GPU | checkpoint | n | 狀態 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|
| 盲聽音檔包 `4061f4e47365`(5 方法 × 12 prompt) | 生成 seed 每 prompt 固定 | 5090 | 各方法 u200/r200 | 60 段 | 已完成，PASS | 沒有檔案、映射、checkpoint 或 LoRA 錯誤；相似與尾段差異都是模型的真實輸出 | 相似的成因；Adaptive Reference 一般會接近 Base |


## 26. Reference deviation 數值異常與 gradient linearity failure

完整稽核：`expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md`。GPU 驗證的預註冊：`expr4/ext/docs/PHASE2_W25S_NUMERICS_PREREG.md`。

### 26.1 為什麼正式 NFT s42 的 `reference_deviation` 是 1.47,s43/s44 只有 .006?

**動機。** 這個數字被拿來描述 drift(報告草稿寫「s42 drift 爆增」)，也被組員分支當成中止條件。如果它是 logging bug,相關敘述都要修正。

**方法。**
- 逐行比對各版本的公式與程式。
- 核對 fingerprint、frozen hash、量測時點與 dtype。
- 從 `training_log.csv` 計算各種摘要(最後一輪、MA20、第 101–200 輪中位數、最大值)。
- 用既有 B3 的固定 Base bank 比較同一組輸入上的差異。

**結果(CPU 階段已完成)。**
- **不是 logging bug。** 5 個 run 的程式、fingerprint、量測時點(`opt.step()` 前)與 dtype 完全相同，前 100 輪各 seed 都在同一個量級(約 1e-4)。
- **這個量的定義：** 每輪只用 1 個 prompt、4 個 clip、16 個隨機 timestep,而且是在**模型自己剛生成的樣本**上量的 velocity MSE,尾部很重。
- **最後一輪的值會誤導。** s43 在第 191 輪也到過 .66,只是最後一輪剛好是 .0057。第 101–200 輪的中位數:s42 .0057–.0070(四次同 seed 重跑)、s43 .0106、s44 .0036。

| run | 最後一輪(log) | MA20 末 | 第 101–200 輪中位數 | 固定 bank velocity MSE(r200) | LoRA 距離 |
|---|---|---|---|---|---|
| NFT 正式 s42(R03) | 1.42 | .406 | .0057 | .0316 | 8.36 |
| NFT 正式 s43 | .0057 | .097 | .0106 | .0234 | 8.01 |
| NFT 正式 s44 | .0075 | .0082 | .0036 | .0130 | 5.68 |

- **在固定輸入上，三個 seed 只差 1.35–2.4 倍，不是 200 倍。** s42 的 log 值是它固定 bank 值的 45 倍，所以這個差距來自**輸入分布**(s42 後期自己生成的樣本)。
- **真實差異：** s42 從第 ~180 輪起持續停在高 drift 區(MA20 .27–.48),s43 只短暫進入，s44 沒有。這和 s42 品質退化最大一致(ΔFAD +11.3 對 +4.6/+2.7)。
- **跨方法的單位不同。** DDPO log 裡的同名欄位是 KL = κ_j·MSE(t = .92 時 κ ≈ .00275),NFT 的是 MSE。換成相同單位(固定 bank velocity MSE,r200)後,NFT 弱 reference 是 .013–.032,DDPO β=.04 是 .0029–.0034(R04 為 .020):相差約 4–10 倍，不是 log 欄位看起來的 10⁴ 倍。

### 26.2 DDPO B3 的 gradient linearity FAIL(`P2_B3_DDPO_s42_R04`)

**動機。** B3 把一步更新分解成 policy 梯度 + c·reference 梯度。要求是：分開算再相加，必須和真實更新一致(相對誤差 ≤ .05)。R04 第 200 輪的一格是 .107,依預註冊判為 FAIL 並排除。這裡要找原因，**不提高容許值，也不改 FAIL 判定**。

**結果(CPU 階段)。**

| 檢查項 | 狀態 | 依據 |
|---|---|---|
| FP32/BF16 | 主要候選 | LoRA master 是 fp32,DiT 在 bf16 autocast 下計算 |
| AMP／loss scaling | 排除 | 程式中沒有 GradScaler |
| 梯度累積、RNG、dropout、buffer 重設 | 排除 | c=0 時所有格誤差恰為 0(逐位元相同);LoRA dropout 為 0 |
| clipping 位置 | 排除 | 所有格 clip 比例 1.00(梯度範數 ≤ .07 < 1.0) |
| 分母太小 | 排除 | 失敗格 ‖post‖ ≈ .04,不小 |
| reference 梯度、抵消 | 失敗格特殊 | \|g_kl\| .0078(其他格 .0006–.0028),\|g_pol\| 是其他格的 15 倍；逐 clip 抵消比 KL 2.5 |
| 逐參數誤差分布 | PENDING | 正式輸出沒有存，需要 GPU 重放 |

- **c>0 時所有格都有約 1.3% 的誤差，且不隨 c 變化。** 這符合 bf16 下「一次 backward 合併的 loss」和「分兩次 backward 再相加」的捨入差異。
- **CPU toy model 重現了這個特徵：** fp32 約 6e-7,bf16 約 5e-3,c=0 時恰為 0。
- **失敗格放大到 .107 的機制還沒確認：** toy model 沒有重現放大。

### 26.3 對既有結論的影響，與接下來的驗證

- **不受影響：** Q4 結論(依據品質指標)、collapse 判定(依據 ΔM3/ΔFAD)、Adaptive Reference 的 δ 選擇(取自 c=1 三個 seed,沒有尖峰、單位一致)、B3 主要分析(用固定 bank)。
- **已加註、不刪原文：** 報告草稿的「drift 約第 156 輪加速」「refdev 20 輪平均 .309」都是 on-policy 指標，不能讀成參數 drift。報告管線 `matched_lr` 表的 `drift_last` 欄混了 DDPO KL 與 NFT MSE,不能拿來跨方法比較。
- **組員分支：** `abort_reference_deviation` 依據 on-policy 單輪量，列為設計待修項 F7(見第 23 章)。
- **wave 25s(已預註冊，部署前需通過獨立審查)：**
  - lane 1:固定 bank 統一 drift 指標(bf16 與 fp32)與 B3 機制重放，約 0.9 GPU-h,排在 Rubric LOO 之後；
  - lane 0:gate 確認後跑 fp32 修正版 B3,新 ID,容許值仍是 .05,另列一列，不取代 R04 的 FAIL。
- **狀態：** 統一指標與機制重放 PENDING;fp32 修正版可能在凍結後才完成。

| Config | seed | GPU | checkpoint | n | 狀態 | 可支持 | 不能支持 |
|---|---|---|---|---|---|---|---|
| NFT c=1e-4 LR 1e-4(5 runs)log 與既有 bank | 42×4、43、44 | 5090 | r0–r200 | 200 輪；bank 2 prompt × 4 clip | 已完成(描述性) | 不是 logging bug;差距來自 on-policy 輸入分布 | 參數 drift 的 seed 間差異大小(等 25s) |
| B3 DDPO R04 r200 `e4_train_066` | 42 | 訓練 5090;診斷 5070 Ti | r200 | 1 格 × 6 係數 | 正式 FAIL;根因 PENDING | bf16 有約 1.3% 的固有非線性誤差 | .107 的放大機制；修正後是否通過 |


## 27. 目前研究結論

證據等級標在每條結論後；「不能支持」的部分同樣重要。

1. **原始 NFT 的品質退化，是最佳化設定的交互作用，不是單一原因(CONFIRMED,200 輪內)。**
   - 在 200 輪內，高 LR(1e-4)與弱 reference(c=1e-4)同時成立才會大幅退化，三個 seed 的交互作用 CI 都不含 0。
   - **不能支持：** 「NFT 本身比 DDPO 差」。兩者的有效步長不同，matched LR 實驗還沒跑。
2. **reward hacking 與 optimization collapse 要分開看(DESCRIPTIVE;分類準則是事後的操作定義)。**
   - s43/s44 是 M3 上升、品質下降(hacking)。s42 是品質下降而 M3 沒有上升(collapse)。
   - **不能支持：** 「所有問題都是 M3 造成」。collapse 不需要 reward 上升就會發生，最佳化設定至少是原因之一；但它是否與 M3 偏差完全無關，還沒用其他 reward 檢驗。
3. **M3 有可以被利用的偏差(CONFIRMED,對照實驗)。**
   - 4 kHz 低通讓生成音訊的 M3 上升幅度大於真實音樂，CLAP 方向相反。
   - **不能支持：** 「M3 沒用」。用 M3 挑樣本(BoN)能提高 M3 而 CLAP 不變(DESCRIPTIVE),說明 M3 仍帶有部分有用訊號。
4. **DDPO β=.04 在 200 輪內穩定，延長到 600 輪也會退化(CONFIRMED,s43/s44)。**
   - 目前通過 GQ 的 4 個臂全是 200 輪的 DDPO,但 M3 變化只有 +.02 至 +.14(其中 s44 不顯著)。
   - **不能支持：** 「DDPO 天生不會 reward hacking」。
5. **強 reference(c=1)在 200 輪內避免了正式 NFT 的大幅退化(3 seeds × 2 GPU 方向一致),但還沒有 NFT 設定通過 GQ(DESCRIPTIVE)。**
   - c=1 延長到 600 輪仍退化(ΔFAD 約 +.8,FAIL),c=3 只有 s42。
   - FAD 上界常在 +.50 附近；門檻不放寬,+.51 視為 FAIL。
6. **Adaptive Reference 目前沒有穩定優於 fixed c=1(DESCRIPTIVE)。**
   - 控制器有明顯震盪,s42 的結果接近 Base。
   - 已完成的 seed 中 dual 落在低 M3 端、prop 落在高 M3 高 FAD 端(DESCRIPTIVE;兩者起始 c 不同)。prop s44 執行中。
7. **重現性。**
   - 正式 NFT 的退化跨 GPU 重現(CONFIRMED);強 reference 臂的效果跨卡一致(DESCRIPTIVE);|ΔM3| 約 .25 以下的小效果跨卡不穩定。
   - 同 seed 重新訓練的 FAD 變異可達約 4.4,prompt bootstrap CI 不包含這部分變異。
8. **數值稽核(CPU 階段已完成，GPU 驗證 PENDING)。**
   - `reference_deviation` 的 seed 間差異不是 logging bug,而是 on-policy 單輪指標本身不穩定。
   - DDPO 與 NFT 的同名欄位是不同的量。
   - B3 在 bf16 下有約 1.3% 的固有非線性誤差。

**報告與簡報應採用的說法(對外)。**
- 「在我們的設定下(ACE-Step 1.5、M3、200 輪、D100),原始 NFT 的退化來自高學習率與弱 reference 的交互作用。加強 reference 可以在 200 輪內避免大幅退化，但 reward 增幅也隨之變小，延長訓練仍會退化；DDPO 在 200 輪內穩定，但幅度同樣很小。」
- 不使用「DiffusionNFT 失敗」或「M3 是所有問題的根源」這類說法。


## 28. 尚未解決的問題及後續實驗

| 問題 | 為什麼重要 | 下一步 | 狀態／ETA(台灣時間) |
|---|---|---|---|
| DDPO 與 NFT 在相同有效步長下的比較 | 決定「方法差異」還是「步長差異」 | matched LR(25o)s42 四格，加上機械複驗 gate(25r) | 排程中；s42 最晚 12/21 05:47,複驗依 gate,可能在凍結後 |
| Adaptive Reference 的 seed 穩健性 | PI、dual 三個 seed 完成;prop 兩個 | AR prop s44 | 執行中；最晚 12/21 00:29 |
| Rubric 近似臂 collapse 的歸因 | 4 個旋鈕同時改 | 25r leave-one-out 四臂 | lr1e4 完成(DEGRADED,LR 是必要條件之一);groupstd 執行中；全部最晚 12/21 07:55 |
| ACE-Step v1 與 v1.5 的差別 | 結論能否推廣到其他 backbone | 25p v1 smoke、Base EVD、formal/strong | 排程中；最晚 12/21 10:47 |
| 統一 drift 指標與 B3 linearity 的機制 | 修正 drift 敘述；確認 R04 的 FAIL 原因 | wave 25s(已預註冊，等待獨立審查) | 部署後約 12/21 13:02;fp32 修正版在凍結後 |
| Adaptive PI s42 為何接近 Base | 盲聽與客觀指標都看到；機制未知 | 比較 r150/r200 生成、LoRA 方向分析 | 未排程(HYPOTHESIS) |
| DDPO β=.02 s46 | 完成 β 劑量的 5 個 seed | `P2_DDPO_b02_s46` | 排程中；最晚 12/21 11:49(若 25s 先跑則約 14:14) |
| 盲聽偏好 | 唯一的人類評估 | `web3` 收集中 | PENDING;凍結前不看模型層級結果 |
| 組員分支 F1–F7 | 合併前必須修正 | 依第 23 章的修法清單 | 待組員修正 |
| Q4 延長到 600 輪 | 長期行為 | gate 未觸發，依預註冊不執行 | 不執行(紀錄保留) |


## 附錄 A:組員盲聽疑問說明(「有幾段音樂非常相似」)

> 本附錄不寫任何匿名音檔代號，也不寫可以在題組中認出某個方法的聽感線索。原因：組員也可能是受試者，而且這個 branch 公開可見。完整音訊診斷(含方法名稱與逐組數字)放在研究者專用附錄，盲聽收集結束後再分享。

**1. 原本五個模型分別是什麼?**
- ACE-Step 1.5 Base(未微調)。
- DDPO β=.04(原始 Expr4,s42,200 次更新)。
- Original NFT(原始 Expr4 的 DiffusionNFT,s42,200 次更新)。
- NFT fixed reference c=1(s42,第 200 輪)。
- Adaptive Reference PI(δ = 1.2e-3,s42,第 200 輪)。

同一個 prompt 下，五個模型用同一個 generation seed,全部在 RTX 5090 上生成(CFG 1,50 步，每段 10 秒)，響度對齊到 −19.5 LUFS。

**2. Base 與 Adaptive PI 高度相似的稽核結果。**
- (只和舊版五方法題組有關，新版不含 Adaptive PI)12 組裡有 9 組最相似的一對是 Base 與 Adaptive PI,waveform correlation .995–.999。
- 兩者的差異大約和「同一個 Base 換一張 GPU 生成」一樣大。
- D100 客觀指標也一致:Adaptive PI s42 相對 Base 的變化是所有 NFT 設定中最小的(ΔFAD +.028、ΔM3 +.032)。詳見第 25 章。

**3. 已排除的問題。**
- 檔案重複：60 個 sha256 全部不同。
- 對照表錯誤：指紋鏈 60/60 一致，組別歸屬 0 錯。
- 長度、格式、padding:全部 10.000 s,沒有補零、裁切或 fade。
- checkpoint 誤載：五個 checkpoint sha256 互不相同，都等於各自的 `state.pt`。
- LoRA 沒有載入：sha 與生成時登記的一致,‖BA‖ = 1.41,不是 0。
- GPU 隨機性：同一張 GPU 重複生成逐位元組相同。

**4. 相似的真正原因確定了嗎?**
- **還沒有。** 可以確定的是：這是那個 checkpoint 的真實輸出，不是載入或處理錯誤。
- 「控制器在第 159–168 輪把 c 推到上限 10,把模型拉回起點」只是一個假說。Adaptive PI 與 fixed c=1 的權重大小和 drift 相近，輸出卻差很多，這個假說解釋不了。
- 另外，同樣設定的 s43、s44 都明顯離開了 Base(ΔM3 約 +.47),所以這不是 Adaptive Reference 的一般性質。

**5. 尾段音訊的差異。**
- 稽核檢查了各方法的尾段音量與長度。所有檔案都是完整的 10.000 秒，沒有補零、裁切或編碼錯誤；各方法之間觀察到的差異都是模型的真實輸出。
- 逐方法的尾段結果涉及可辨識的聽感特徵，放在研究者專用附錄，盲聽收集結束後公開。正式盲聽每組只有三段，公開這類特徵等於告訴受試者怎麼認出某個方法。

**6. 為什麼正式課堂盲聽改回 Base、DDPO、Original NFT 三組?**
- 團隊決定(2026-12-20 晚)：期末報告要比較的是 baseline、DDPO、DiffusionNFT 三個方法。每組 5 段讓問卷太長，現在約 20–25 分鐘。
- 新版 `web3-20261220` 自 2026-12-20T13:45:59Z 起使用：
  - 沿用同一批 MP3,沒有重新生成或挑選音訊；
  - 每人做全部 12 組；
  - 評分項目、最喜歡／最不喜歡、3 秒聆聽門檻、亂數順序都不變。
- 舊版(5 段)已開始的作答另外分析，不和新版合併。
- 盲聽結果目前是 **PENDING**,尚無完成的正式作答。凍結前不看模型層級的結果。

**7. 這不代表停止 Fixed Reference 與 Adaptive Reference 的研究。**
- 盲聽只是評估方式之一。Fixed／Adaptive Reference 仍用 D100 客觀指標(CLAP、FAD、KL-PaSST、M3)與預註冊的品質門檻評估。
- Adaptive Reference dual(multiplicative)s43/s44 與 proportional s43 已完成，proportional s44 正在 GPU 上跑(見第 17 章與附錄 B)。
- Fixed reference c=1、c=3 的結果見第 16 章，Adaptive Reference 見第 17、18 章。


## 附錄 B:實驗狀態與 GPU 排程(2026-12-20 15:37Z = 23:37 台灣時間)

**怎麼讀「狀態」：** controller 的 PASS 只表示「作業跑完，輸出檢查通過」，**不代表品質門檻(GQ)通過**。GQ 結果看各章的證據標籤與 `assets/tables/master_vs_base.md`。

### B.1 已完成
- **Phase 2 共 82 項作業已結束：** 77 項 PASS(作業完成),5 項 FAIL。13:51Z 之後新完成:AR dual s43、AR dual s44、AR prop s43、Rubric LOO lr1e4。
- 5 項 FAIL 都保留原始紀錄，依預註冊處理，不重跑也不改判：

| 作業 | 意義 |
|---|---|
| `P2_B3_NFT_exact_s42` | 第一版失敗，由 `P2_B3_NFT_exact_s42_v2` 取代(第 12 章) |
| `P2_Q4_low_u600_gate`、`P2_Q4_high_u600_gate` | Q4 延長到 600 輪的條件未觸發，依預註冊不延長，14 個 u600 項目不會執行 |
| `P2_WS2_recover_X01b` | 原始作業(job 1689)失敗，紀錄保留；之後用已核對的原 300 段 WAV 與原 M3 快取完成同規格評估，作為 5070 Ti 同卡 Base〔PHASE2_WS2_2026-12-20 §1〕 |
| `P2_B3_DDPO_s42_R04` | gradient linearity .107 > .05,正式 FAIL,依預註冊排除(第 26 章) |

### B.2 執行中與排隊中(兩條 lane,每條同時 1 個執行 + 1 個排隊)
ETA 是**上限**,依各作業的時間上限依序累加；實際通常較早。時間為台灣時間(UTC+8)。

| lane | 作業(依序) | 狀態 | 最晚完成 |
|---|---|---|---|
| 0(RTX 5090) | AR prop δ1.2e-3 s44 | 執行中 | 12/21 00:29 |
| 0 | Matched LR:smoke → DDPO 1e-4 → NFT 6e-4 weak → NFT 6e-4 strong → DDPO 4e-5(s42) | 排隊 | 12/21 05:47 |
| 0 | ACE-Step v1:smoke → Base EVD → NFT formal → NFT strong(s42) | 排隊 | 12/21 10:47 |
| 0 | Matched LR 複驗 gate(4 個)→ 條件觸發才跑 s43/s44 複驗(最多 8 個) | 依 gate | gate 12/21 11:27;複驗最晚 12/21 21:23(在凍結後) |
| 0 | v1 擴展 gate(2 個)→ 條件觸發才跑 s43/s44(最多 4 個) | 依 gate | 凍結後 |
| 1(RTX 5070 Ti) | Rubric LOO groupstd | 執行中 | 12/21 02:25 |
| 1 | Rubric LOO cref1e4 → ts4 | 排隊 | 12/21 07:55 |
| 1 | DDPO β=.02 s46 | 排隊 | 12/21 09:07(25s 部署後順延到約 11:32) |
| 1 | (wave 25s,獨立審查中)統一 drift 指標 → B3 機制重放 → gate | 未部署 | 部署後約 12/21 10:20 |
| 0 | (wave 25s)fp32 修正版 B3 | 未部署 | 凍結後 |

- **凍結時間：** 12/21 18:00(台灣)。
- **實際速度：** Rubric LOO lr1e4 只用了約 78 分鐘(上限 240),所以下表的上限通常明顯偏晚。
- **凍結前預計會有結果：** AR prop s44、matched LR s42 四格、v1 s42、Rubric LOO 其餘三臂、25s lane 1 項目(若部署)。
- **凍結後才完成，屆時標 PENDING:** matched LR 與 v1 的條件式複驗、25s fp32 項目。
- **自動化：** controller 每 10 分鐘推進一次，報告管線每 10 分鐘重建表格與圖。兩者都在叢集上執行，不依賴本機。


## 附錄 C:重現方式

**環境。**
- 程式在 `expr4/`;Phase 2 延伸在 `expr4/ext/`,每個實驗一個 YAML,放在 `expr4/ext/experiments/`。
- 私有資料根目錄 `$EXPR4_ROOT` 不進 git,內容是 checkpoint、音訊、D100 reference 特徵。
- 評估環境見 `expr4/README.md`(CLAP、VGGish/PaSST 權重都做 sha256 檢查，不會自動下載)。
- 精度：DiT 用 bf16 autocast,LoRA master 用 fp32,TF32 關閉；LoRA r=8、α=8、q/k/v/o。設定在 `expr4/configs/expr4.yaml`。

**跑一個實驗。**
```bash
cd expr4
python ext/run_ext.py --exp P2_Q4_high_strong_s43_u200 --root $EXPR4_ROOT   # 訓練 + D100 EVD,輸出 ext/<ID>/STATUS.json
python -m pytest tests -q                                                    # 單元測試(含各 wave 的 gate 測試)
```
- 實驗之間的相依與優先序在 `expr4/ext/experiments/ORDER.json`,由叢集上的 controller 依序執行。
- 預註冊文件在 `expr4/ext/docs/PHASE2_*_PREREG.md`。gate 程式是 `expr4/ext/phase2_quality_gate.py`。

**重建表格與圖。**
- `expr4/ext/report_pipeline/`(叢集 cron 版本的副本，路徑改成 placeholder):`code/build_report.py` 讀各實驗的 EVD,產生 `tables/` 與 `figures/`。
- 本報告用的輸出放在 `notes/expr4_phase2_report/assets/`(12/20 15:21Z 建置)。
- 所有 CI 都是 prompt-paired bootstrap(4,000 次；FAD 1,000 次)，**不包含訓練 seed 的變異**。

**已知的重現限制。**
- 同 GPU、同 seed 的生成可逐位元組重現。
- 跨 GPU(5090 對 5070 Ti)有小差異(第 9 章)。
- 同 seed 重新訓練不會逐位元組相同：FAD 差距最大約 4.4(第 10 章)。


## 附錄 D:GitHub 上的檔案位置(branch `codex/expr4-phase2`)

| 內容 | 位置 |
|---|---|
| 本報告(Markdown、PDF、圖表素材) | `notes/expr4_phase2_report/` |
| 實驗程式 | `expr4/`、`expr4/ext/*.py` |
| Configs | `expr4/configs/`、`expr4/ext/experiments/*.yaml`、`ORDER.json` |
| 數學推導 | `expr4/ext/docs/EXPR4_EXTENSION_MATH.md`、`expr4/ext/math/` |
| Pre-registration | `expr4/ext/docs/PREREG.md`、`PHASE2_AMENDMENT.md`、`PHASE2_*_PREREG.md` |
| 實驗結果與統計表 | `notes/expr4_phase2_report/assets/tables/`、`expr4/ext/docs/PHASE2_RESULTS_2026-12-19.md`、`PHASE2_INCREMENT_2026-12-20.md`、`PHASE2_WS2_2026-12-20.md` |
| 圖表 | `notes/expr4_phase2_report/assets/figures/`、`assets/b3_ddpo/` |
| 獨立審查紀錄 | `notes/expr4_phase2_reviews/` |
| Official DiffusionNFT 與 Rubric paper 對照 | `expr4/ext/docs/NFT_OFFICIAL_RUBRIC_AUDIT.md` |
| 嘉元 branch 審查 | `notes/expr4_phase2_reviews/RUBRIC_BRANCH_REVIEW_9954a3b.md` |
| 數值稽核 | `expr4/ext/docs/NUMERICAL_AUDIT_2026-12-20.md`、`expr4/ext/analysis/numaudit_toy/` |
| 交接與排程 | `notes/RESEARCH_HANDOFF_LATEST.md`、本報告附錄 B |

**不放上 GitHub 的內容：** credentials、模型權重與 checkpoint、生成音訊、盲聽匿名對照表、受試者個別資料、研究者專用的音訊診斷附錄。
