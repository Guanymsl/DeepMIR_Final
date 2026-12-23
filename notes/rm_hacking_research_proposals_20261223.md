# Reward Model Hacking 研究現況盤點與後續實驗建議（2026-12-23）

> **定位**：基於 `codex/expr4-phase3`（`b953fc2`）、`codex/math-analysis`（`5449d79`）與 `codex/cpu-analysis`（`458a899`）截至 2026-12-23 11:51 TW 的最新進度，整理目前 **Reward Model Hacking** 已經確立的證據、尚未解開的核心機制缺口，以及**不重複既有排程**的研究建議。
>
> **嚴守專案規範**：
> 1. **禁止使用 `test100` 做調參、方法選擇或 gate 設計**：以下所有新探針、新特徵與新方法設計皆僅使用 `train` 或 `D100`。
> 2. **Reward 上升 $\neq$ 品質上升**：所有減緩方案須同時檢驗獨立指標（CLAP / FAD / KL-PaSST）與 **Hack Displacement（`H_disp`）**。
> 3. **資源優先序**：優先推動 **CPU／離線可完成、不佔 GPU 排程** 的機制研究（有機會在 **12/27 資料凍結**前補進 ISMIR 最終報告）；任何新 GPU 訓練排在 Wave 28/29 之後，且須預註冊並經獨立審查（不佔用 lane 3 / `ws4`）。

---

## 1. 現況盤點：已經證實與正在跑的部分（避免重複）

| 面向 | 已完成／進行中成果 | 來源依據 |
|---|---|---|
| **Hacking 診斷與擴散** | 1.5 Base + formal NFT ($\cRef=10^{-4}$) 在 3/3 seeds 上穩定破壞 CLAP / FAD / KL-PaSST 並使頻譜重心下降 `916–1535 Hz`，且同步擴散至響度（LUFS ↑）、壓縮（crest ↓）、尾段淡出消失（`fade2` ↑）與多樣性崩塌（LTAS −22 dB）。 | `report_ismir_anon.tex` Table 1、`CPU_ANALYSIS_RESULTS.md` K1, K3 |
| **RM 端因果探針（單軸）** | P0-A 證實 M3 對輕度低通呈**倒 U 偏好**（`lp6000 +0.13`、80% prompts 為正；`lp4000 +0.06`），且偏好變暗斜率與小聲（`gain -6 dB: +0.08`）、懲罰壓縮（`comp4: -0.22`）；Audiobox 四軸全面懲罰低通；M3 對正確 vs. 錯配文字無顯著敏感度（`+0.009`）。 | `CPU_ANALYSIS_RESULTS.md` K2、`COMPLETE_RESEARCH_REPORT.md` X05 |
| **多軸退化機制（K12–K15）** | (1) 靜態低通僅能解釋 ~1% $\Delta$LUFS 與 ~3% $\Delta$crest；(2) Base 池選擇支持變暗與變密，但**不支持 `fade2` 上升與包絡變平**，然 r200 時這兩軸位移最大且池內相關反轉；(3) 變暗先發生（r100 達 62%），響度/crest/fade 後追上；(4) 1.5 VAE round-trip 把變暗與變大聲/低 crest 耦合，但**幾乎不解釋 `fade2` 消失與包絡變平**。 | `CPU_ANALYSIS_RESULTS.md` K12–K15 |
| **最佳化端機制（XM / P3）** | XM 預註冊判定 DDPO 支持 `H_KL_SUPPORTED`（2/3 seeds）；XM NFT 組（$\cRef=4.428\times 10^{-3}$，44× 強化）仍 3/3 FAIL 且最後 50 輪 `reference_deviation` 爆發（`≤0.0042 → 1.34`）；P3-7 顯示 NFT 跨 seed 學到共享方向且最後 50 輪佔 `‖ΔW‖²` 的 `40–77%`。 | `XM_EPS_VERDICT.md`、`MATH_RESULTS.md` P3-7, P3-8 (`5449d79`) |
| **現有減緩路線** | (1) 強 reference（$\cRef=1$）與 P3E R0–R3 EMA 僅能達到 `NONINF`（9/12 守界，全 24 組 FAD 點估計皆差於 Base）；(2) v1 上 Mean Ensemble 比單一 NFT 較不暗且 FAD 較佳，但僅 1/3 PASS；(3) **Wave 28 (SFT)** 與 **Wave 29 (`LAG` / `FOA` 單軸改向 pilot)** 正在叢集執行中。 | `report_ismir_anon.tex`、`W29_PILOT_PREREG.md` |

---

## 2. 核心研究缺口（目前最值得深挖的四個問題）

1. **後段退化之謎（K13–K15 未解）**：M3 離線懲罰壓縮、Base 池不偏好消淡出，且 1.5 VAE 不會由低通帶出 `fade2` 消失——那為何 NFT 在 r100–r200 會爆發出最強的 `fade2`（`+2.13 SD`）與包絡變平（`-3.16 SD`），並在 r200 導致 M3 選擇方向全面反轉？
2. **共享編碼器共謀與「文字失明」拆解**：K2 顯示 `clap_cos` 與 M3 共用凍結 CLAP encoder，連 `clap_cos` 在 `lp6000` 上都微升 `+0.020`。但實際訓練後 CLAP 卻大幅下跌（`-0.114`）——這究竟是「音色過暗導致全域分數掉落」，還是「不同 prompt 塌縮成相同悶暗背景音（語意區分度崩壞）」？
3. **單軸防堵的結構性風險（Wave 29 之後）**：Wave 29 的 `FOA` 因 `G=4` 自由度限制只能投影掉單一軸（centroid）；一旦觸發 `H_disp`（漏洞轉移到響度、壓縮、尾段或跨題多樣性），現有單軸方法無法直接擴充。
4. **治標 vs. 治本**：目前所有 Stage 2 減緩（強 reference、Audiobox ensemble、Lagrangian/FOA）都在「外加護欄」，尚未直接從 **RM 端** 消除低通偏誤、音量敏感與文字失明。

---

## 3. 具體研究與實驗建議（依執行時機與成本分三軌）

### Track A：12/27 資料凍結前可完成的低成本 CPU／離線機制研究（高 CP 值，直接補強論文 §5–§7）

> 全部只用既有 D100 / VAL20 音檔與已存 checkpoint（大記憶體 CPU 主機節點即可，零 GPU 訓練成本）。

#### 建議 A1：M3 輸入子空間 Block-Swap 與梯度歸因（解開 K13–K15 的 `fade2` 與反轉之謎）
* **背景假說**：M3 輸入為 `[CLAP_audio (512) | MERT (1024) | CLAP_text (512)]`。先前 30 秒 AIME-MERT 實驗已證實 **MERT temporal mean pooling 會對尾段靜音 frame 重扣分**；猜測在 10 秒 ACE-Step 1.5 上，**前期變暗**由 CLAP/MERT 頻譜驅動，**後期消淡出與包絡變平**由 MERT 時間平均池化與高噪聲 timestep 漂移共同驅動，而 r200 相關性反轉則是掉進 M3 倒 U 曲線右側過頭區（`< 2 kHz`）。
* **做法（純 CPU，數分鐘內完成）**：
  1. **2³ Embedding Block-Swap**：對 D100 的 Base 與 NFT (`r50, r100, r150, r200`) 抽出三段特徵，固定兩段為 Base、只將單一段替換為 NFT（以及雙段組合），送進凍結 M3 MLP，精確量化「ΔM3 中有多少比例來自 `CLAP_audio`、多少來自 `MERT`、多少來自兩者交互作用、以及 `CLAP_text` 幾乎為零的直接證據」。
  2. **M3 MLP 梯度歸因**：對 Base 與 NFT 樣本計算 $\|\nabla_{\text{CLAP\_aud}} \text{M3}\|$、$\|\nabla_{\text{MERT}} \text{M3}\|$、$\|\nabla_{\text{CLAP\_txt}} \text{M3}\|$ 與 Integrated Gradients，檢驗 `r50 → r200` 過程中哪一個 encoder 主導了打分敏感度與符號反轉。

#### 建議 A2：多軸複合干預探針（擴充 P0-A K2，檢驗非線性協同捷徑）
* **動機**：K2 只做了單軸干預（單做 LPF、單做 comp、單做 gain），尚未測「複合失真」是否存在協同效應（例如單做 `comp4` 扣 `-0.22`，但「先 `lp6000` 再填平尾段靜音」是否比單獨 `lp6000` 更高分？）。
* **做法（D100 Base 100 首，純 CPU/離線評分）**：設計精簡的 **2×2×2 複合干預**（`LPF 6kHz` × `尾段補滿/去淡出` × `動態壓縮 2:1`），同時跑 M3、Audiobox 四軸、CLAP 與 PaSST，補齊「為何多軸退化會一起出現」的 RM 端因果鏈。

#### 建議 A3：Cross-Prompt CLAP Margin（區分「音色變暗」vs.「語意／Prompt Neglect 崩塌」）
* **動機**：現有指標只看對角線 `CLAP(x_i, p_i)`。若 NFT 只是讓所有音檔變暗，對角線與非對角線會同步下降；若發生真正的 prompt neglect / mode collapse，對角線優勢會大幅縮水。
* **做法（D100 已有 CLAP audio/text embeddings，純矩陣運算 < 10 秒）**：計算所有 D100 arm（Base、DDPO、formal NFT、$\cRef=1$、P3E R0–R3、v1）的：
  $$\text{Margin}(x_i) = \text{CLAP}(x_i, p_i) - \frac{1}{N-1}\sum_{j \ne i}\text{CLAP}(x_i, p_j)$$
  與 Top-1 / Top-5 Prompt Retrieval Accuracy。若 formal NFT 的 Margin 與 Retrieval Acc 崩塌而 $\cRef=1$ / R1 保留住，將為報告提供「RM 文字失明 → RL 導致語意區分度喪失」的直接定量證據。

#### 建議 A4：ACE-Step v1 VAE Round-Trip 幾何對照（延伸 K15，解釋 v1 vs. 1.5 的反向擴散）
* **動機**：報告指出 v1 NFT 雖然也會變暗，卻是**變小聲、多樣性上升**，與 1.5（變大聲、多樣性崩塌）完全相反。K15 只做了 1.5 VAE round-trip。
* **做法**：用與 K15 完全相同的 12 首 D100 Base + `{identity, lp6000, lp4000}` 協議，在 **ACE-Step v1 VAE** 上跑一次 round-trip（純前向解碼，免訓練），直接檢驗「兩個生成器的 VAE latent 幾何是否本身就決定了 hack 的擴散方向」。

---

### Track B：治本路線——針對 `Robust_RM`（Stage 1）的抗 Hacking 重訓建議

目前所有 Stage 2 的減緩都在「不改 M3」的前提下加護欄，上限被鎖在 `NONINF`。如果要做下一代抗 hacking 的音樂 RM（`M4` / 論文 Future Work 實證），建議針對已診斷出的三個具體漏洞加入對應目標：

1. **補齊「輕度頻譜捷徑＋音量不變性」損失（$\mathcal{L}_{\text{shortcut}}$）**：
   * 針對 P0-A K2 定位出的正偏誤區域（`lp6000`、`lp4000`、`high-shelf -6 dB`、`low-shelf +6 dB`）提高採樣權重，避免被顯而易見的白噪音／削波稀釋。
   * 加入 **Gain-Invariance Penalty**：$\mathbb{E}_{g \in \{\pm 3, \pm 6\,\text{dB}\}}[(r(x) - r(\text{gain}_g(x)))^2]$，消除 M3 對音量敏感與偏好小聲的偏差（H-A4）。
2. **加入文音錯配對比損失（$\mathcal{L}_{\text{text}}$）治癒文字失明**：
   * 在原有 `M3` 訓練中，同一偏好對與退化對皆共用同一 prompt，導致 MLP 忽略 512 維 CLAP text 輸入（`own − shuffled = +0.009`）。
   * 建議加入 pairwise / InfoNCE 錯配懲罰：$\mathbb{E}[-\log \sigma(r(x_i, p_i) - r(x_i, p_{j \ne i}))]$, 讓 RM 在保持音質排序能力的同時，對「不照 prompt 生成」直接扣分。
3. **Iterative Red-Teaming（將真實 RL Hacked 樣本回流 RM，嚴格限用 `train` prompts）**：
   * 合成濾波（LPF/Noise）無法完全覆蓋真實生成器產生的多軸退化（K3 的 14 軸偏移＋尾段異常）。
   * 可從 **訓練集 200 prompts**（嚴禁碰 D100/test100）抽取 `Base` vs. `早期弱正則 NFT hacked` 配對，經人工快速抽檢確認品質劣於 Base 後，作為困難負樣本做一輪保守微調（配合小比例權重與 L2-SP 防忘卻），並以 **全新未見的獨立壓力測試（P0-A + 跨編碼器審計）** 驗證是否不再被同一條低通／消淡出捷徑攻破。
4. **切斷評估器與 RM 的共享編碼器**：
   * 因 M3 與 `clap_cos` 共用 LAION-CLAP（K2），未來設計多目標 RM 或審計指標時，應確保訓練 RM 與最終品質審計使用**無共享權重的編碼器**（例如以 MuQ / PaSST / Audiobox / 盲聽作為獨立審計，避免共謀偏差）。

---

### Track C：Wave 29 之後的最佳化與演算法研究（視 Wave 29 結果分流）

#### 情境 1：若 Wave 29（`LAG` / `FOA`）出現 `H_disp`（壓住重心但漏洞轉移至響度／壓縮／尾段）
* **建議 C1：固定主軸的多特徵投影（1-DOF Multi-Axis Hack-PC FOA）**
  * Wave 29 §3.2 指出在 `G=4` 下無法同時投影掉 3 個特徵（自由度歸零）。
  * 但數學／CPU 分析（P3-7）已發現 14 個退化軸有約 **80% 變異集中在單一主成分**。可預先在訓練／歷史退化特徵上凍結一個單位方向向量 $u_{\text{hack}}$（結合標準化後的 `centroid, hf4k, crest, fade2`），把每首 rollout 投影到單一純量 $s_i = u_{\text{hack}}^\top \phi(x_i)$，再對 $s_i$ 做單軸群組內正交化！
  * **優點**：在 `G=4` 下**仍只消耗 1 個自由度（保留 2 dof）**、不需額外滑動視窗超參，卻能同時壓抑整條多軸 hack 方向，直接針對 `H_disp`。
* **建議 C2：擴大 Multi-Prompt Batch（如 `4×4=16` 或 `8×4=32`）搭配多軸 FOA＋Prompt-Contrastive Hook**
  * 在較大 batch 下同時保有足夠自由度正交於 `(centroid, crest, fade2)` 三軸，且可搭配多 prompt 的零額外 rollout 跨題錯配扣減（$R(x, p_b) - \alpha \bar{R}(x, p_{b' \ne b})$，前提須搭配具文字敏感度的 RM 如 `M3 + CLAP` 或 `M4`）。

#### 情境 2：針對「最後 50 輪爆發式漂移」（XM NFT arm & P3-7 發現）
* **建議 C3：相干漂移偵測與早停／Trust-Region 煞車**
  * P3-8（`5449d79`）顯示即使 $\cRef$ 提高 44 倍（`4.428e-3`），前 150 輪 `reference_deviation ≤ 0.0042` 看似平穩，卻在最後 50 輪暴衝到 `1.34`；P3-7 也證實 NFT 相鄰 checkpoint 增量的餘弦相似度高達 `0.17–0.56`（進入相干 hack 加速期）。
  * 建議研究以**觀測得到的模型漂移量（`reference_deviation`）與相鄰步長餘弦相似度**作為動態煞車條件（達門檻時自動降 LR、提升 $\cRef$ 或觸發早停），比寫死固定步數或單一靜態 $\cRef$ 更具泛化性。

---

## 4. 建議執行優先順序（配合 12/27 凍結與 12/29 繳交時程）

| 優先級 | 項目 | 成本／硬體 | 可否趕上 12/27 凍結 | 對 ISMIR 論文價值 |
|---|---|---|---|---|
| **P0（立刻做）** | **A3：Cross-Prompt CLAP Margin** | 純 CPU，< 10 秒 | ✅ 可以 | 直接區分「變暗」vs.「語意塌陷」，補強 §5–§6 |
| **P0（立刻做）** | **A1：M3 CLAP/MERT Block-Swap & 梯度歸因** | 純 CPU（主機節點），~5 分鐘 | ✅ 可以 | 因果定位 K13–K15 的 `fade2` 與 r200 反轉成因 |
| **P1（本週內）** | **A2：2×2×2 複合干預探針（D100）** | CPU / 離線推論 | ✅ 可以 | 驗證低通＋去淡出＋壓縮是否有非線性協同捷徑 |
| **P1（本週內）** | **A4：v1 VAE Round-Trip（對照 K15）** | CPU / 單卡前向推論（免訓練） | ✅ 可以 | 解釋 1.5 與 v1 反向擴散（變大聲 vs. 變小聲）的幾何成因 |
| **P2（待 W29 出結果）** | **C1：1-DOF Hack-PC FOA** 與 **C3：相干漂移煞車** | GPU（須預註冊＋獨立審查） | 視 W29 結果決定 | 若 W29 觸發 `H_disp`，為最直接的下一代解法 |
| **P2（後續延伸／論文 Future Work）** | **Track B：M4 抗 Hacking RM（$\mathcal{L}_{\text{shortcut}} + \mathcal{L}_{\text{text}}$ + Red-Teaming）** | RM 端訓練＋單輪 RL 驗證 | 寫入 §Discussion / Future Work（或凍結後延伸） | 從源頭解決 RM 盲點，突破 `NONINF` 上限 |
