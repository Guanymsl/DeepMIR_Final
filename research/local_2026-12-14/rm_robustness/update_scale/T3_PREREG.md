# T3 位移匹配實驗：預先登記(REAL GPU;2026-12-14 17:02;寫於 launcher 完成、審查與任何 T3 資料之前)

- **授權:** 使用者 2026-12-14 約 17:00 同意追加 260 GPU-min(fairness 上限 2130 → 2390)。
- **問題:** A6 的品質損失是「更新過度」(H-over)還是「方向有害」(H-dir)?(UPDATE_SCALE §3–§4)
- **關鍵事實:**
  - 訓練目標本來就是 $\mathcal L=\mathcal L_{\text{policy}}+c\cdot D$,D 就是紀錄裡的 reference deviation(目前策略與參考策略的速度場均方差，可微)。
  - 但正式設定的 c = 1e-4,相對於 policy loss 幾乎沒有作用(c·D 約 1e-7 量級;policy loss 的大小未在此引用來源)。
  - 所以「參考正則」不需要新的損失項，只要讓 c 依約束自動調整。

## 1. 設計(seed 42,RTX 5090,一個 job 內訓練兩格，再生成四臂配對面板)
> 註:本節的 DMA6 lr(5e-6)、其依據與控制器版本(v1)已由 §7 取代(DMA6 lr 6.3e-6、dual_reference_v2)。
| 臂 | 內容 | 目的 |
|---|---|---|
| A3(對照，重用) | weekend_budget2560_A3_s42_lane0,lr 1e-5;final-20 偏離 1.54e-3 | 目標偏離量 |
| A6(對照，重用) | monday_budget2560_A6_s42_lane0,lr 1e-5;final-20 8.57e-3 | 未匹配的 A6 |
| **DMA6**(新) | A6(double_centered),**lr 5e-6**,640 次更新 | 以降低步長做位移匹配 |
| **PDA6**(新) | A6,lr 1e-5,640 次更新，**c 由 dual 控制器調整** | 以參考約束做位移匹配(約束式 NFT) |

- **DMA6 的 lr 依據:** 既有 A6 在 lr 1e-5、第 300–320 次更新的偏離平均約 1.0e-3,與 A3 的最終值相當。若 AdamW 的累積位移約與 lr × 步數成正比，lr 5e-6 × 640 次 ≈ lr 1e-5 × 320 次。這是一階近似，不保證。
- **PDA6 的控制器(`dual_reference_v1`):**
  - 每次更新後：
    - $\hat D_t$ = 最近 10 次更新的偏離平均;
    - $c\leftarrow \mathrm{clip}\big(c\cdot\exp(k\cdot\mathrm{clip}(\hat D_t/\varepsilon-1,-0.2,0.2)),\,c_{\min},c_{\max}\big)$。
  - 參數:ε = 1.5e-3(A3 s42 對照的 final-20),k = 1,c_init = c_min = 1e-4(= 正式值),c_max = 1e4。
  - 偏離小於 ε 時 c 停在正式值，所以前段訓練與 A6 相同;超過時 c 才指數上升(每次最多 ×1.22)。
  - 這是對數空間的 dual ascent(與 RLHF 的 adaptive KL controller 同類;文獻待核對)。
- **其他:** 與對照相同的訓練 snapshot(89da0524e3a9)、設定、seed 與卡型;面板評估程式同 factorial(rubric_p0,c015f9d);24 個 development prompt。
- **只有一個 seed**(預算限制),所有結論都是 seed 42 的描述加 prompt bootstrap CI。

## 2. 位移匹配是否成功(先決條件)
> 註:PDA6 的區間已由 §7 改為 [0.5ε, 2ε],並加上偏離比規則。
- **DMA6 成功:** final-20 偏離在 [0.5ε, 2ε] = [7.5e-4, 3.0e-3]。
- **PDA6 成功:** final-20 偏離 ≤ 2ε = 3.0e-3。
- 未成功的格仍報告，但不用來區分 H-over / H-dir,只記為「匹配失敗」與其實際偏離。

## 3. 預測與判讀(分析程式：沿用 `factorial_analysis/factorial_analysis.py` 的配對 bootstrap 與多樣性函式;對比名稱見 §4)
令 X ∈ {DMA6, PDA6} 中匹配成功者。
| 判讀 | 條件(X 對 A3) |
|---|---|
| **支持 H-over**(問題是更新量) | PQ(X) − PQ(A3) ≥ −0.05,且 CI 下界 > −0.15 |
| **支持 H-dir**(方向有害) | PQ(X) − PQ(A3) < −0.10,且 CI 上界 < 0 |
| 不確定 | 其他 |

**次要(描述性):**
- PQ(X) − PQ(A6);RM 全長 / 主體 / 尾段相對 A3 的差(約束後是否仍保有 RM 增益);
- 多樣性 X − A3;取消淡出比例;CE / CU / PC / MuQ。
- PDA6 的 c 軌跡(何時開始約束、最大值)。

**方法層級的讀法:**
- 若 PDA6 支持 H-over,而且 RM 增益仍 > A3:**約束式 NFT** 是一個可報告的方法改良，接下來要在第二個 seed 確認(需另案預算)。
- 若支持 H-dir:A6 的時間 credit 方向本身有害，偏差修正(R0-body 一類)才是正確方向，約束不夠。

## 4. 執行與分析程式
- launcher bundle:`reviewed/fairness_driftmatch_v1`,送審版 manifest sha256 `fda1d6bc95813a56b59c59edf4b7a8277c86fcbefd0732048fb4a91599af2f4c`(若審查要求修改，修改後的雜湊補記於下方，並註明改了什麼)。
- **執行順序與跳過規則:** 一個 260 分鐘的 job 內先訓練 PDA6、再訓練 DMA6。每一格開始前檢查剩餘時間;不夠完成該格加配對評估就跳過，記在 outcome 的 `skipped_arms`(照實報告，不重跑、不另外加預算)。時間估計:每次更新 10.3 × 1.07 秒，兩格加評估共 255.1 分鐘(實測 5090 新 run 10.20–10.32 秒/更新)。
- **PDA6 的稽核:** 控制器每次更新看到的偏離量必須與訓練紀錄完全相同，c 的軌跡必須能由紀錄重算出來，否則 job 判失敗。
- **launcher 測試(叢集 CPU,17:09 前完成):** `test_dual_ref.py` 全部通過(包含用 snapshot 真正的 nft_loss 驗證:損失差 = Δc × 紀錄的偏離量;較大的 c 產生指向參考策略的梯度)、`test_driftmatch.py` 全部通過(對照組設定一致;目標值 = A3 對照的 final-20 偏離 1.5422e-3)。
- 分析:
  - 面板 manifest 的 set = `dm_s42`,臂 A3 / A6 / DMA6 / PDA6;
  - 用 `factorial_analysis.py` 的 `paired` 與 `div_contrast` 函式計算 DMA6 − A3、PDA6 − A3、DMA6 − A6、PDA6 − A6;
  - 偏離比值用 `factorial_drift.py`(名稱 DMA6_s42、PDA6_s42)。
  - 實際呼叫腳本 `t3_analysis.py` 會在資料存在前寫好並在此記雜湊。

## 5. 限制
- 單一 seed;對照是從 640 樣本 run 接續訓練(fork)而來，新格從頭訓練;A3 s42 對照用不同 train.py 版本(與 factorial 相同的限制)。
- reference deviation 是速度場在 rollout 狀態上的均方差，不是 KL,也不是參數距離。
- 自動指標，沒有人工聽測。

## 6. 檢定力揭露(17:16;資料出來之前)
- 24 個 prompt、一首 / prompt 的 PQ 差，CI 半寬約 0.2。
- 依 §3 的判準，支持 H-over 實際上需要差 ≳ +0.05,支持 H-dir 需要差 ≲ −0.2。所以**最可能的結果是「不確定」**。
- 即使不確定，T3 仍然提供:
  - (1) 約束式 NFT 能否把 A6 的偏離控制在 A3 的水準(§2 的匹配是否成功，這不靠面板);
  - (2) 匹配後 RM 增益還剩多少;
  - (3) 匹配後取消淡出比例是否下降(H2 型指標，效果大時 24 個 prompt 足以看出)。
- 若要更高的檢定力，需要每個 prompt 多首或更多 prompt,屬於另案(需新預算)。

## 7. 設計修訂 2(2026-12-14 17:33;獨立審查 REJECT 之後、任何 T3 資料之前)
- **審查結果:** 第一輪獨立 Claude 審查(`INDEPENDENT_REVIEW_DRIFTMATCH.md`)判 REJECT。math=FAIL,其他五項 PASS。兩個 MAJOR 都是設計問題，程式本身沒問題。
- **M1(DMA6 的 lr 依據錯):**
  - §1 用的是 20 個 seed 的平均軌跡;seed 42 自己的 A6 在第 300–320 次更新只有 8.1e-4。
  - 改用 seed 42 的資料:A6 對照(lr 1e-5)的 20 次更新窗平均在第 **389** 次更新第一次達到 ε。同一 seed 的 lr 4e-5 篩選在第 105 次達到(lr × 步數 3.9e-3 vs 4.2e-3,近似成立)。
  - 所以 **DMA6 lr 改為 6.3e-6**(6.3e-6 × 約 630 ≈ 4.0e-3)。§1 的 5e-6 與「第 300–320 次約 1.0e-3」作廢。
- **M2(PDA6 沒有下限):**
  - **PDA6 的成功區間改為 [0.5ε, 2ε]**,與 DMA6 相同。
  - 每個對比都同時報告偏離比 X / A3(A3 對照 final-20 = 1.5422e-3)。比值在 [0.5, 2] 以外的對比標為「偏離混淆」,不用來判 H-over / H-dir。
- **控制器改為 `dual_reference_v2`(anti-windup):** 當窗平均與最新一次更新分別落在 ε 的兩側時,c 保持不變。這樣窗平均的延遲不會讓 c 在偏離已經下降後繼續上升(審查 m1;降低過度約束)。
  - 已知限制(審查 M2 的機制):c 的暫時高峰會留在 AdamW 的二階動差裡，之後幾百次更新的步長變小，可能造成偏離不足。這屬於「Adam 下的懲罰法」本身的特性，照實報告 c 的軌跡。
- **兩格結論不一致時(審查 m2):**
  - 兩格都匹配且讀法相同 → 採用該讀法;
  - 讀法不同 → 「不確定(兩種匹配方式結論不一致)」,兩者都報告;
  - 只有一格匹配 → 只用該格，並註明。
- **方法層級的讀法更正(第六輪公開前審查 MINOR 8):** 「約束式 NFT 是可報告的改良」要求 PDA6 的 **主體(0–24 秒)RM 增益** > A3,而不是全長 RM(全長可能含尾段偏差)。
- **其他:**
  - 每次更新的損失呼叫數必須正好是 group_size × timesteps = 16;
  - `tnft/objective.py` 固定(ca4c737f4e96);
  - 所有目的地在第一格之前就檢查;
  - resume / fork / stop 參數的縮寫與 =value 形式也拒絕;
  - outcome 加 `all_arms_completed` 與 `all_arms_drift_matched`(PASS 只表示訓練、稽核、評估完成，匹配與否由分析判定)。
- **ε:** 預先宣告的目標 ε = 1.5e-3(A3 對照的 1.5422e-3 取兩位有效數字);§2 與本節的區間都以 1.5e-3 計。
- **文獻(審查 m4):** 控制器與以下方法同類:
  - Ziegler et al. 2019 的 adaptive KL controller(對數誤差的比例控制，剪裁 ±0.2,增益 0.1;這裡每次更新 k = 1,較積極);
  - 約束 RL 的 Lagrangian 方法(RCPO,Tessler et al. 2019;PID Lagrangian,Stooke et al. 2020);
  - 約束式 RLHF(Safe RLHF,Dai et al. 2024;Moskovitz et al. 2024)。
  - 我們沒有宣稱控制器本身是新的;可能的貢獻是把它用在 diffusion NFT 的參考偏離上，並以獨立品質評估檢驗。
- **新 bundle:** manifest sha256 `db0412a242070ec737cb91b3577598bfa4c6ad4d4780cc67054cfac6c001a7ca`(第一輪送審版 fda1d6bc… 保留為紀錄)。叢集 CPU 測試兩個檔案都全部通過(45 項)。
  - 包含「DMA6 lr = 1e-5 × 389 / 630 ≈ 6.17e-6,在 6.3e-6 的 5% 以內」。
  - 時間需求仍為 255.1 / 260 分鐘。

## 8. 補充說明(17:36)
- §4 的 bundle 雜湊與測試結果是 17:09 加上的，晚於標題的 17:02;§7 是審查後的修訂。三者都在任何 T3 資料之前。
- 沒有先做 lr 篩選：DMA6 的 lr 由既有 seed 42 軌跡推得(§7);匹配是否成功由 §2 / §7 的區間判定。
- PDA6 / DMA6 對 A3 的偏離比由 launcher 的 outcome(`arm_summaries`)與面板分析計算，不用 factorial_drift.py。

## 9. 重審結果與分析規則補充(17:39)
- **第二輪獨立 Claude 審查(`INDEPENDENT_REVIEW_DRIFTMATCH_R2.md`):ADOPT**,math / code / literature / dataset / safety / resume 全部 PASS,只有 MINOR。審查者以 400 組隨機序列(256,000 列)測試控制器重播，結果完全一致。
- **兩個條件都要成立(審查 n3):** 一格要用於 H-over / H-dir 判讀，final-20 偏離必須同時在 [0.5ε, 2ε](ε = 1.5e-3)與偏離比 X / A3 ∈ [0.5, 2](A3 = 1.5422e-3)之內，合起來是 [7.71e-4, 3.0e-3]。outcome 的 `drift_match_success` 只檢查前者，所以分析要兩個都套用。
- **偏離比 < 1 時(審查 n4):** 即使在區間內,X 的偏離比 A3 小也會讓 H-over 的支持變弱，判讀時一併報告。PDA6 另外報告 c 的軌跡、開始約束的更新次數，以及約束前後的 gradient_norm。
- **用語(審查 n1、n5):** launch.py 第 6 行的 docstring 與一則錯誤訊息仍寫 `dual_reference_v1`,但實際行為是 v2(CONTROLLER 名稱與程式都是 v2)。bundle 已被雜湊固定，所以不改，以此說明為準。Ziegler et al. 2019 的控制器是對「相對誤差」做比例控制(在對數空間更新係數);本文與 docstring 中的「對數誤差」應讀為此義。

## 10. 第二個 training seed(seed 46)的複製實驗(17:58;在任何 T3 資料存在之前)
- **原因:**
  - 17:35 進度報告的外部審查指出：一個 seed、24 個 prompt 可能不足以區分 H-over 與 H-dir。
  - 使用者同時指示把實驗室空著的 GPU 用滿(12/14 約 17:50:「然後實驗室gpu還是空的 用好用滿」)。
- **設計:**
  - seed 46,在 seed-46 對照組所用的 RTX 5070 Ti 卡型上執行，對照組重用 `monday_budget2560_A3_s46_lane1` / `monday_budget2560_A6_s46_lane1`。
  - 兩個 job,各訓練一格:
    - `dm_pd_lane1_s46`(PDA6);
    - `dm_lr_lane1_s46`(DMA6)。
  - 每個 job 各自生成三臂配對面板(A3、A6、新格)。用同一組 24 個開發 prompt 與 seed-46 的生成種子。
  - launcher bundle `fairness_driftmatch_v2`,manifest sha256 `5ad996f9fe51b97335ba3b90f2b94e89d2a30452be8760761118ac32f8661d87`:
    - `dual_ref_train.py` 與 v1 逐位元相同;
    - 改動:每個 job 一格、目標值依登記項目設定，另外檢查 PDA6 checkpoint 記錄的控制器規格;
    - 叢集 CPU 測試全過。
- **目標值與學習率(都由既有 seed-46 對照的紀錄算出，不看任何 T3 結果):**
  - ε46 = 7.7e-4,即 seed-46 A3 對照最後 20 次更新的平均偏離 7.7068e-4。
    - 它約是 seed 42 的一半(1.54e-3),所以每個 seed 都匹配到同 seed 的 A3。
  - DMA6 的 lr = 4.9e-6:seed-46 A6 對照的 20 次更新視窗平均，在 lr 1e-5 下於第 311 次更新首次達到 ε46,1e-5 × 311 / 630 = 4.94e-6。
    - seed 46 沒有 lr 4e-5 的篩選，所以「學習率 × 步數」近似線性的依據只有 seed 42 的兩點;DMA6 落在區間外的風險照實記錄。
  - PDA6 用 dual_reference_v2,目標 ε46。在 seed-46 A6 對照的偏離序列上重播，c 會在第 290 次更新首次離開 c_min。
- **成功區間:**
  - 匹配區間是 [0.5ε46, 2ε46] = [3.85e-4, 1.54e-3]。
  - 偏離比規則 X / A3_s46 ∈ [0.5, 2] 給出幾乎相同的區間，兩個條件都要成立(§9)。
- **判讀:**
  - **每個 seed 各自判讀:** 依 §3、§7、§9 的門檻，門檻不變。
  - **兩個 seed 的合併判讀:** 只用兩個 seed 都可用的格。
    - 主要:依 seed 分層的配對 bootstrap(48 組 seed × prompt),Δ = PQ(X) − PQ(A3)。套用 §3 的同一組門檻(H-over:Δ ≥ −0.05 且 CI 下界 > −0.15;H-dir:Δ < −0.10 且 CI 上界 < 0)。
    - 但兩個 seed 的單獨判讀若方向相反(一個 H-over、一個 H-dir),合併判讀一律記為「不確定」。
    - 只有一個 seed 可用時，只報告該 seed 的判讀，並註明「單一 seed」。
- **約束式 NFT 的宣稱範圍(外部審查第 5 點):**
  - dual_reference_v2 是既有自適應約束最佳化思想的應用(§7 文獻)。
  - 我們不宣稱它嚴格滿足約束，也不宣稱它收斂;只報告實際的偏離軌跡與 c 軌跡。
- **預估時程:**
  - dm_pd 約 20:50 – 00:30;
  - dm_lr 約在其後 3.7 小時;
  - 都排在 5070 Ti lane 1 的 D1b A3 之後。
- **更正(18:01):** 依獨立公平性稽核(見下),兩個 bundle 的說明文字已改正(只改 docstring,程式未變)。§10 引用的 manifest 雜湊改為:
  - `fairness_driftmatch_v2`:`e75ea86cfbd9fb440fb516f99276278d52d5cc4f03f1b100e18561f1a99c0675`
  - 改正後在叢集重跑測試，全部通過。
- **§10 分析修正(18:14;依 phase-10 獨立審查;在任何 T3 資料存在之前):**
  - **合併 bootstrap 改為 prompt 聯合重抽(取代上面「依 seed 分層」的寫法):** 兩個 seed 用的是同一組 24 個 prompt,prompt 效應可能跨 seed 相關。分層重抽會讓 CI 過窄。
    - 每次重抽 24 個 prompt(放回);抽到的 prompt 同時帶入兩個 seed 的配對差。
    - Δ = 兩個 seed、所抽 prompt 的配對差平均;門檻仍是 §3 的那組。
  - **§7 的 PDA6 / DMA6 不一致規則也適用於合併判讀:** 合併後兩格判讀不一致時，依 §7 記錄，不挑一格當結論。
  - **比較對象:** 每個新格只和同一個 job 面板裡重新生成的 A3(與 A6)配對比較，不和其他 job 的面板混用。
    - seed 42 在 5090 上可逐位元重現，同 job 與舊面板的 A3 應相同，這也一併檢查;
    - seed 46 在 5070 Ti 上不能逐位元重現，只用同 job 的 A3。
  - **對稱但書:** §9 寫了「偏離比 < 1 削弱 H-over」。對稱地，偏離比 X / A3 > 1 削弱 H-dir 的讀法:品質下降可能只是更新尺度較大。兩種但書都照實寫進報告。
  - **DMA6 的區間風險(審查估計):** 依 seed-46 對照曲線,DMA6 可能落在約 1.2 – 1.6 ε46,而不像 seed 42 那樣約等於 ε。這仍在 [0.5ε46, 2ε46] 內，但離上界較近;若超出，依 §9 記為「未匹配」。

## 11. 對照組公平性與免費的逐位元檢查(18:01;在任何 T3 資料存在之前)
- **獨立公平性稽核(獨立 Claude agent):結論是「大致公平，有但書」(FAIR WITH CAVEATS)。**
  - **續跑方式:** 四個重用的對照都是先從頭訓練 160 次更新，在第 160 次 fork 一次，再接著跑完第 161–640 次;不是從 1280 接到 2560。
  - **fork 還原的狀態:** LoRA、old policy、AdamW(含 step,未重設)與 python / numpy / torch / CUDA 四個隨機數狀態都還原。沒有學習率排程。prompt 順序與 rollout、timestep、noise 的種子都由 seed 與絕對更新次數決定。
  - **程式版本:**
    - A3 s42 對照：第 1–160 次用 12f754,其後用 85fe719;
    - A6 s42 對照：第 1–160 次用 12f754,其後用 89da052;
    - A3 s46 對照：第 1–160 次用 85fe719,其後用 89da052;
    - A6 s46 對照：全程用 89da052。
    - train.py 的差異只有流程、milestone、guard 與 log 欄位;credit / objective / generator 在每一段都相同。
    - 在 RTX 5090 上，三個 train.py 版本的 40 次更新軌跡在 4 個臂上逐位元相同。
  - **硬體決定性:** RTX 5070 Ti 不能逐位元重現，同程式的兩次訓練從第 2 次更新就分岔。這會增加 seed 46 比較的變異，但不是偏差。
- **預先登記的實作檢查(seed 42,RTX 5090):**
  - c 停在 c_min 時,PDA6 的訓練與 A6 完全相同。在 A6 s42 對照的 log 上重播控制器,c 於第 381 次更新後才第一次上升。
  - 因此 PDA6 的 log 第 1 – (c 首次上升的前一次)列，在 `r`、`loss`、`reference_deviation`、`gradient_norm`、`prompt_id` 上必須與 `monday_budget2560_A6_s42_lane0` 逐位元相同(最大絕對差 = 0)。
  - 判讀:
    - 相同 → 新格與重用對照的實作與訓練歷史等價(fork 與版本差異的疑慮一併排除;A3 s42 的 fork 用同一段還原程式);
    - 不同 → 記為實作差異，並在報告中把對照比較標為「實作不等價」,但不改 §3 的判讀門檻。
  - seed 46 在 5070 Ti 上無法做逐位元檢查。

## 12. 2026-12-14 20:41 執行位置變更(只改放置；在任何 T3 資料存在之前決定)
- `dm_lr_lane1_s46`(DMA6,seed 46)從 lane 1 改到 lane 2 執行。兩個 lane 都是 RTX 5070 Ti,id 保留歷史標籤「lane1」。
  - 原因：使用者要求把閒置 GPU 用滿;lane 2 整晚閒置。只改排程位置，不改預算、程式、設定、prompt、種子、對照或分析。
  - 決定時 PDA6(`dm_pd_lane1_s46`)剛在 lane 1 開始，兩者都還沒有任何資料。
- 依 §1 與 §10,本實驗只要求與 seed-46 對照組相同的**卡型**(RTX 5070 Ti),不要求同一台節點。
- 影響(如實記錄):
  - DMA6 在與對照組不同的 5070 Ti 上訓練。它的面板比較(與同 job 生成的 A3 / A6 列)仍在同一台節點內完成。
  - PDA6 − DMA6 的直接比較現在跨兩台節點。量測 job 已經顯示，同卡型的評估生成可逐位元重現，跨卡型(5070 Ti 對 5090)的 R 逐 prompt SD 約 0.02;兩台同型號節點之間的差異預期不超過這個量級，但沒有直接量過。
  - 5070 Ti 的訓練本來就不能逐位元重現(§11),換節點不會增加這方面的問題。
  - 每次更新的時間：歷史訓練紀錄中,lane 2 的中位數為 15.72 秒,lane 1 為 15.90 秒;本 job 的時限臨界點約為 18.8 秒。
- 部署紀錄：controller phase 12(`controller_maintenance_2026-12-14/phase12_candidate/`)。獨立審查 ADOPT WITH FIXES,修正已處理。

## 13. 分析程式補寫與揭露(2026-12-15 12:46;資料已部分可見)
- **揭露:** §4 承諾在資料存在前寫好 `t3_analysis.py` 並記雜湊，**沒有做到**。
  - 本程式寫於 12/15 約 12:45,當時已讀過叢集 CPU 評估摘要(其中有 seed 46 的 DMA6 − A3 PQ)。
  - 12/14 23:55 的 `T3_S46_INTERIM.md` 已有 sidecar 的 RM / CLAP。
- **限制研究者自由度的做法:**
  - 只 import 鎖定的 `factorial_analysis.py` v3(`9d53c660…`,執行時檢查雜湊)的 feats、emb、paired、div_contrast;
  - 門檻常數逐字照 §2、§3、§7、§9、§10;
  - 每個新格只和同 job 面板重新生成的 A3 / A6 配對(§10 分析修正);
  - 偏離取訓練紀錄最後 20 次 `reference_deviation` 的平均。
- **程式:** `update_scale/t3_analysis.py`,sha256 `f1d03d334b431de15e2b488cf6e2fc17b66473e598d07f36aa036fef1ae48cfd`(執行前記錄)。
- **特徵:** 兩個 seed-46 job 的面板在筆電重新擷取特徵(與 factorial 相同的 eval_std 快取流程)。
  - 叢集評估與筆電擷取在 72 首上的差 < 1e-5(`eval_cluster/results/verification.json`)。
