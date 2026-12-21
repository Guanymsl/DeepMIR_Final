# Phase 2 — DDPO B3 預註冊：DDPO 與 NFT 的 reference constraint 一步梯度分解

撰寫時間：2026-12-20（台灣時間），GPU 結果產出前凍結。
- 程式：`ext/ddpo_checkpoint_step.py`
- 分析：`ext/analysis/p2_ddpo_b3.py`
- 測試：`tests/test_ddpo_checkpoint_step.py`

本文件中所有 B3 結果的標籤都是 **DESCRIPTIVE**。

## 1. 問題

**「DDPO 是否因為具有更有效的 reference constraint 而比 NFT 穩定？」**

既有觀察：
- 正式 DDPO（β=.04，LR 6e-4）200 rounds 後品質大致維持在 Base 附近，M3 幾乎不動。
- 正式 NFT（c=1e-4，LR 1e-4）出現 reward hacking 與品質劣化。
- NFT B3（`PHASE2_INCREMENT_2026-12-20.md` §5）顯示，NFT 正式 c=1e-4 在三個 seed 上梯度比都 ≤ 1.6e-4，一步位移變化 ≤ .28%，等同不存在。

DDPO 這一側從未以同一方法量測。本預註冊把問題拆成 B3 能回答的部分與不能回答的部分：

- **B3 能回答（局部、一步）：** 在 DDPO 自己的 checkpoint 與輸入上，正式 β·∇KL 佔一步更新的多少；它是否把參數往 reference 拉回；是否比 NFT 正式 c·∇MSE 的佔比大一個數量級以上。
- **B3 不能回答（因果）：** DDPO 穩定是否「因為」這個約束。可能的替代解釋有三：
  - DDPO 的 policy 梯度本身很小、雜訊主導（`EXPR4_EXTENSION_MATH.md` 低 SNR 解釋）；
  - LR 與 AdamW 正規化下的位移較小；
  - score-function 估計量只看注入雜訊，訊號較弱。

  要分辨這些，必須用訓練介入：T13（β=0）、wave 25k 的 β 反轉、matched LR／matched drift 比較。B3 不取代這些介入。

不預設答案。B3 可能顯示：
- DDPO 的 KL 項也近乎無作用。這時 DDPO 的穩定來自其他原因。
- KL 項是主動且回復性的。這只支持「約束有作用」，仍不證明因果。

## 2. 數學對應（已在程式與測試中驗證，不是 GPU 結果）

Flow-SDE transition 在 guidance 1.0 下：

$$\mu_\theta=x\Big(1+\tfrac{s^2}{2t}dt\Big)+v_\theta\Big(1+\tfrac{s^2(1-t)}{2t}\Big)dt,\qquad \sigma_j=s\sqrt{-dt}$$

由此得到：

$$\mu_\theta-\mu_{\rm ref}=\alpha_j(v_\theta-v_{\rm ref}),\qquad \mathrm{KL}_j=\frac{\|\mu_\theta-\mu_{\rm ref}\|^2}{2\sigma_j^2}=\kappa_j\,\mathrm{MSE}_j,\qquad \kappa_j=\frac{\alpha_j^2}{2\sigma_j^2}$$

- 正式 grid j ∈ {4, 17, 31, 43}（t = .92, .66, .38, .14）下，κ_j ≈ 2.8e-3、1.6e-2、5.2e-2、.194。
- 因此 β κ_j ≈ 1.1e-4 – 7.8e-3，也就是正式 NFT c=1e-4 的 1.1–78 倍。
- **這只是係數層級的換算**，有兩點限制：
  - DDPO 的 MSE 在 SDE 狀態 x_j 上計算，NFT 的 MSE 在 forward-noised 狀態上計算，兩者分布不同；
  - 實際梯度大小還取決於當時 ‖v_θ − v_ref‖ 的大小。DDPO 的 drift 較小，因此 g_reg 也較小。

  所以「係數較大」不能直接等同於「約束較有效」，這正是 B3 要量測的。

## 3. 設計

### 3.1 Targets（唯讀，checkpoint 皆含完整 AdamW 狀態）

| item | target | seed | 訓練 GPU | 診斷 lane | minutes（估計／上限） |
| --- | --- | --- | --- | --- | --- |
| `P2_B3_DDPO_smoke` | `ext/R04_ddpo_rep5090/runs/ddpo`，ckpt 0/50，1 prompt | 42 | 5090 | 0 | 5／15 |
| `P2_B3_DDPO_s42_R04` | 同上，正式設定的 5090 複製 | 42 | 5090 | 0 | 10／30 |
| `P2_B3_DDPO_s42_formal` | `runs/ddpo`（官方正式 run） | 42 | 5070 Ti | 1 | 13／39 |
| `P2_B3_DDPO_s43_u600` | `P2_DDPO_formal_s43_u600`（ckpt 0–200） | 43 | 5090 | 0 | 10／30 |
| `P2_B3_DDPO_s44_u600` | `P2_DDPO_formal_s44_u600` | 44 | 5090 | 0 | 10／30 |
| `P2_B3_DDPO_s45_b04` | `P2_DDPO_b04_s45`（wave 25k，等它完成） | 45 | 5090 | 0 | 10／30 |
| `P2_B3_DDPO_s46_b04` | `P2_DDPO_b04_s46` | 46 | 5070 Ti | 1 | 13／39 |
| `P2_B3_BANK_nft_s42_R03` | `ext/R03_nft_rep5090/runs/diffusion_nft` | 42 | 5090 | 0 | 7／21 |
| `P2_B3_BANK_nft_s43` | `P2_Q4_high_weak_s43_u200`（正式 NFT 設定換 seed） | 43 | 5090 | 0 | 7／21 |
| `P2_B3_BANK_nft_s44` | `P2_Q4_high_weak_s44_u200` | 44 | 5090 | 0 | 7／21 |

- **共同設定：**
  - checkpoint 0、50、100、200；4 個固定 prompt（正式 train order 前 4 個，即 NFT B3 的 prompt），一步 replay 只做前 2 個；
  - G=4；grid [4, 17, 31, 43]；linearity tolerance .05；mem 40 GB；6 CPU；不用 CLAP。
- **相依：** 除 smoke 外，所有 item 都 `after` 各自的訓練 run 與 `P2_B3_DDPO_smoke`。
- **總估計：** 約 1.6 GPU-hours（實際）；controller 上限合計約 4.6 小時。
- **禁用資料：** 不使用凍結 holdout `final_eval_candidates`，prompt 只取自 train split。

### 3.2 Provenance

- 每個 checkpoint 的 code map 必須同時滿足三點：
  1. 雜湊等於 YAML 釘住的 `trainer_code_sha256`。正式 run 為 a3c18d30…，u600 為 5fd0a242…，b04 為 a4f6de9c…，Q4 為 71d328fa…。
  2. 檔案集合等於該 trainer 的 runtime record。
  3. replay 會執行的檔案等於 runtime，或屬於已審查的等價版本。等價版本是正式 run 的 `ddpo.py`／`diffusion_nft.py`，與現行版本只差 `loss_scale` hook，預設 1.0 為恆等。
- 只有 orchestration 檔（`train.py`、`ext/*.py`）與另一方法的 update 檔可以不同。差異逐檔寫入輸出。
- extension target 只接受 seed、rounds、prompt_order、LR、該方法自身係數等「純」覆寫。帶 ExtTrainer hook 的 run 一律拒絕：adaptive reference、prompt／timestep sampling、advantage estimator、reward correction、backend、old decay。
- 其餘檢查沿用 NFT B3 的 `checked_checkpoint`：PASS 與 sha256、fingerprint、data lock、reference adapter、LoRA sha256。

### 3.3 輸入

- **on-policy（只用於 DDPO）：**
  - 在每個 checkpoint 以自身 LoRA 決定性地重新產生 Flow-SDE 軌跡，使用 NFT B3 的 rollout seed，因此 SDE 雜訊相同；
  - 再做 M3 評分，並計算正式 group advantage；
  - 這些不是訓練當時儲存的 rollout（訓練不儲存 transition），而是「round R+1 會抽到的分布」的固定樣本；
  - round 0 的 adapter 等於 reference（以 sha256 驗證），因此直接重用 bank。
- **bank（OFF-POLICY）：**
  - reference adapter（B=0，即 Base）在相同 prompt 與 seed 下的軌跡，只產生一次，DDPO 與 NFT 的 checkpoint 共用；
  - DDPO 取 transition (x_j, x_{j+1})；NFT 取最終 latent 作為 clean sample，forward noise 使用 NFT B3 的 noise key；
  - **對訓練過的 checkpoint，這不是 on-policy 梯度，任何結論都不得把它當成 on-policy 解讀**；
  - DDPO 在 bank 上做的是以真實 moments 的手動 AdamW 一步。真實的 `ddpo_update` 會依設計在 rollout parity guard 停下。

### 3.4 量測（每個 checkpoint × prompt × grid index）

- **梯度：**
  - g_pol：DDPO 為實作中的 clipped-ratio PPO surrogate（`ppo_loss`，clip 1e-4，單一 inner epoch，ratio=1）；NFT 為 c=0 的 `nft_loss`。
  - g_reg：DDPO 為未加權 ∇KL；NFT 為未加權 ∇MSE_fwd。
  - 另外記錄：在 SDE 狀態上的 ∇MSE_sde，以及（bank）∇MSE_fwd，用於 KL 與 MSE 的直接比較。
- **範數與幾何：**
  - |g_pol|、|g_reg|、c|g_reg|、|g_total|；
  - 比值 c|g_reg|/|g_pol|；cos(g_pol, g_reg)；
  - 逐 timestep 分布與 KL/(κ MSE) 的數值比。
- **一步 replay：**
  - 從 checkpoint 還原 LoRA 與真實 AdamW 狀態（moments、step、betas、eps、weight decay，從不用 SGD）；
  - DDPO 以真實 `ddpo_update` replay β ∈ {0, .004, .02, .04, .4, 4}；NFT bank 以真實 `nft_update` replay c ∈ {0, 1e-4, 1e-3, 1e-2, .1, 1}；
  - 記錄：clip 前後範數與 clip scale；|d_c|；|d_c − d_0|/|d_0|；一階項 g_reg·(d_c − d_0)；
  - AdamW 解析分解：weight decay、歷史 moment、當前梯度（再拆成 policy 與 regularizer 兩部分）、fresh-moment 反事實；
  - 解析分解與真實 step 的誤差。
- **PASS（工程閘門，不是科學結論）：**
  - counts 等於 expected；
  - 每個真實 replay 在**每個係數**下，重建誤差 ‖s·raw − post‖/‖post‖ 與 clip 前範數誤差都 ≤ .05；
  - AdamW 解析誤差 ≤ 1e-3；
  - 正式係數下，手動 AdamW 步與真實步的差異 ≤ .05；
  - 無 replay guard。

## 4. 預註冊的描述性判準

主要 seed 為 42（R04，5090）、43、44，三者都在 5090 上訓練。輔助資料：
- s42 正式 run（5070 Ti 訓練）用於跨 GPU 描述；
- s45、s46 為額外 seed；
- 這兩類都不進入判準計數。

NFT 比較組為既有 NFT B3：`P2_B3_NFT_exact_s42_v2`、`P2_B3_xseed_s43_weak`、`P2_B3_xseed_s44_weak`，皆為 c=1e-4，ckpt 0/50/200。

所有統計量都是 prompt 中位數。

**支持證據**（同一 seed 須同時滿足 E1–E3）：
- **E1：** 在 NFT B3 也有的 checkpoint（50、200）上，DDPO on-policy 的 β|g_KL|/|g_pol| ≥ 10 × NFT on-policy 的 c|g_ref|/|g_pol|。
- **E2：** DDPO round 200，β=.04 相對 β=0 的一步位移變化 |d_β − d_0|/|d_0| ≥ 1%。
- **E3：** DDPO round 200，兩個 replay prompt 的 g_KL·(d_β − d_0) 都 < 0，代表 KL 項使一步更新往 reference 回復。

**反對證據：**
- **A1：** 在 50、100、200 三個 checkpoint 上，DDPO 的 β|g_KL|/|g_pol| 都 < 1e-3，且位移變化都 < 1%。這代表 DDPO 的正式 KL 項與 NFT 的 c=1e-4 一樣近乎無作用。

**判定：**
- ≥ 2 個主要 seed 滿足 E1∧E2∧E3：「正式 KL 項是 DDPO 一步更新中主動且回復性的部分」**SUPPORTED（DESCRIPTIVE）**。
- ≥ 2 個主要 seed 滿足 A1：**NOT SUPPORTED（DESCRIPTIVE）**。此時 DDPO 的穩定應歸因於其他機制（低 SNR、位移較小等），由訓練介入檢驗。
- 其他情況：**INCONCLUSIVE**。
- 少於 2 個主要 seed 完成：**PENDING**。

判定由 `ext/analysis/p2_ddpo_b3.py::criteria` 機械計算，門檻不得事後修改。若門檻設計有問題，照實記錄並另開新的預註冊，不改寫本節。

**次要描述（不判定）：**
- AdamW 分解：歷史 moment 與當前梯度的佔比、weight decay 佔比、fresh-moment 反事實的 cos；
- 逐 timestep 的 β κ_j 與 c 比較，以及 bank 上同一輸入的 β|g_KL| 對 c|g_MSE,fwd|；
- cos(g_pol, g_reg) 的符號與大小隨 checkpoint 的變化；
- s42 5090 與 5070 Ti 兩個 run 的差異（跨 GPU 重現性）。

## 5. 仍屬 HYPOTHESIS 的部分

1. **因果：** 「DDPO 比 NFT 穩定是因為 reference constraint 更有效」。
   - 即使 E1–E3 成立，仍只是 HYPOTHESIS，需要 T13（β=0）與 β 反轉訓練結果支持。
   - 若 T13 在 200 rounds 也穩定，這個假說就被削弱。
2. **一步到長程：** 一步局部幾何能否代表 200 rounds 的累積效應。AdamW 的歷史 moment 會平滑單步差異，所以一步結果不能外推為軌跡結果。
3. **KL 與 MSE 的換算：** 係數換算 β κ_j 只在同一狀態分布下精確。兩法實際作用在不同分布（SDE 狀態 vs forward-noised 狀態）上，bank 比較也只是 off-policy 的近似。
4. **代表性：** 4 個 prompt、G=4、4 個 grid index、每 checkpoint 2 個 replay prompt，屬於小樣本描述，不做顯著性檢定，也不推論到全部 prompt 分布。
5. **品質與人類偏好：** B3 不量測音樂品質或人類偏好，任何品質結論都需另外的評估。

## 6. 執行與回收

- 先跑 smoke。smoke PASS 後其餘 item 才會由 controller 依 `after` 接續；s45 另外等 `P2_DDPO_b04_s45` 完成。
- 任一 item FAIL：照實記錄失敗原因，不換 seed、不換 checkpoint。provenance 失敗時，修正程式須重新審查才能重跑。
- 回收後執行 `python ext/analysis/p2_ddpo_b3.py <結果根目錄> <輸出目錄>`，產出：
  - `ddpo_vs_nft_b3_table.{csv,md}`、`ddpo_vs_nft_b3_summary.json`（含判定）；
  - 五張圖（PNG＋PDF）：比值 vs checkpoint、一步位移 vs checkpoint、reference cosine、AdamW 分解、KL vs MSE 實際約束。
- 所有圖表都標註 DESCRIPTIVE、資料來源、GPU、seed、prompt 數與 error bar 定義（prompt 間 min–max）。

## 7. Amendment A1(2026-12-20 約 19:10 台灣時間，任何 DDPO B3 GPU 結果產出前；hardware-only)

- **變更：** §3.1 表中原排在 lane 0（RTX 5090）的 8 個 item（smoke、s42_R04、s43_u600、s44_u600、s45_b04、三個 BANK）改到 lane 1（RTX 5070 Ti），估計時間 ×1.3、controller 上限 = ceil(3 × 估計)：smoke 7／21、DDPO 13／39、BANK 9／27 分鐘。s42_formal、s46_b04 原本就在 lane 1，不變。
- **原因（純排程）：** lane 0 已排滿約 14 小時的 Priority-A 訓練（AR s43/s44、matched LR、ACE-Step v1），且 lane 0 在 122 之前已無可用 priority；lane 1 只剩約 4 小時工作。不改的話 DDPO B3 要到 12/21 中午後才開始，可能趕不上 12/21 18:00 報告凍結。
- **不變：** checkpoint、prompt、seed、grid、係數 ladder、PASS 工程閘門、§4 判準與門檻、分析程式全部不變。
- **影響與限制：** 5090 訓練的 checkpoint 改在 5070 Ti 上做 replay，只增加跨卡浮點差異（真實 `ddpo_update` 也在同一張診斷卡上執行，PASS 閘門比較的是同卡的重建誤差，不是和訓練當時的步比較）。報告時須標註「診斷卡 = 5070 Ti」。若 5070 Ti 發生 VRAM 不足，smoke 會 FAIL，其餘 item 依相依關係不會啟動（不浪費 GPU）；之後改回 lane 0 需要新 ID 與新審查。

## 8. Amendment A2(2026-12-20 約 19:40 台灣時間，wave 25q 已部署、任何 DDPO B3 結果產出前；回應獨立審查 C1／C2，門檻不變)

- **C1（分析程式的失敗處理）：** `ext/ddpo_checkpoint_step.py` 在判定 FAIL 之前就會寫出 `ddpo_checkpoint_step.json`。分析程式 `p2_ddpo_b3.py` 原本沒有檢查 PASS，且 A1 把缺值當成 0（＝「無作用」），失敗的 item 可能被算成 NOT SUPPORTED。修正：只讀 `ext/<ID>/STATUS.json` 為 PASS 且 JSON 無 `failures` 的 item；其餘列為 `failed_items`（FAILED），不進判準。E1、A1 遇到缺值時判為「未定」（None），不再預設為 0。§4 的門檻與判準邏輯不變。
- **C2（NFT 對照組的輸入不是 on-policy）：** 既有 NFT B3（`P2_B3_NFT_exact_s42_v2`、`P2_B3_xseed_s43_weak`、`P2_B3_xseed_s44_weak`）的輸入是固定的 round-0 old-policy rollout，也就是 Base 的 stock-ODE 樣本，在每個 checkpoint 重用（`nft_checkpoint_step.py` 約第 300、317 行）。§4 E1 把它稱為「NFT on-policy」是錯的。**E1 的門檻與定義凍結不改**，但解讀改為：E1 比較的是「DDPO on-policy 比值」與「NFT 在 Base 輸入上的比值」。同一輸入下的比較以 BANK item（DDPO 與 NFT 共用 Base 軌跡）為準。分析輸出的 `on_policy*` 標籤即指這個意思。
- **其他（審查非阻塞註記）：** BANK 的 NFT clean sample 是 SDE 最終狀態 x_K（帶最後一步雜訊 σ49 ≈ .014），不是 NFT B3 的 stock-ODE 樣本；報告時須註明。所有結果標 DESCRIPTIVE，診斷卡 = RTX 5070 Ti。
