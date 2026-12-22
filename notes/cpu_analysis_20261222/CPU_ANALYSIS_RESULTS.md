# Expr4 CPU 分析結果(2026-12-22)

## 關鍵發現

每則都標了證據等級:[量測]、[相關](不是因果)、[機制-干預](對 RM 輸入做受控干預)、[假說]、[探索性 OOS](只報樣本外)。
所有 Δ 都是同一組 prompt、同一張卡上，與自己的 Base 比較。「reward 上升」不等於「品質上升」。

- **K1 [相關,C5,D100,128 cells]:ΔM3 不追蹤獨立品質。**
  - ΔM3 與 ΔFAD 無關:ρ = −0.04 [−0.25, +0.20],q = 0.67(不支持兩者有關)。
  - ΔFAD 與聲學特徵的關係很強:
    - ΔLUFS:ρ = +0.81 [+0.69, +0.91]
    - Δcrest:ρ = −0.89 [−0.93, −0.84]
    - Δ(>4 kHz 能量比):ρ = −0.79 [−0.88, −0.67]
    - Δfade2(尾 2 秒相對電平):ρ = +0.70 [+0.55, +0.80]
    - Δ頻譜重心:ρ = −0.65 [−0.80, −0.49]
    - ΔCLAP:ρ = −0.77 [−0.86, −0.64]
  - 只看 1.5 與只看 NFT 時方向相同。DDPO(25 cells)的 ΔFAD 與這些特徵都沒有可辨識的相關。
- **K2 [機制-干預,P0-A,D100 Base 100 首 × 30 條件]:Audiobox 四軸都不偏好低通。**
  - lp4000:ΔPQ −0.70 [−0.84, −0.58]、ΔCE −0.34 [−0.43, −0.25];CU、PC 同向。所以 H-A2 **支持**。
  - PQ/CU 偏好較小音量(gain −6:ΔPQ +0.13)、懲罰壓縮(comp4:ΔPQ −0.27)。PC 則隨壓縮上升(comp4 +0.23)。
  - **M3 部分(H-A1 / H-A3 / H-A4)待 d100_m3 全量完成後填入，見 §P0-A。** 前 10 首的暫時數字只用來檢查程式，不作結論。
- **K3 [量測,hack 轉移,D100 133 個 arm 對各自 Base]:NFT 的退化不只是「變暗」。**
  - 106 個 NFT arm 的 CI 不含 0 的特徵數中位數為 14 個(共 14 個)。最常見的組合是一起出現:
    - > 6 kHz / > 4 kHz 能量下降(99 / 98 個 arm)、rolloff 與重心下降(97 個);
    - RMS 上升、crest 下降(各 84 個;峰值固定在 −1 dBFS,所以等於變得更密、更壓縮);
    - 尾段 fade 消失(fade2 上升，61 個);
    - 跨 prompt 的 LTAS 形狀散布(多樣性代理)下降(98 個;D100 中位數 −6.3 dB)。
  - test100 上 formal NFT(P3 B2):多樣性代理 −22.1 dB [−26.3, −17.8]、fade2 +25.6 dB、LUFS +3.2、重心 −1540 Hz。
  - 27 個 DDPO arm 移動較小(中位數 9 個特徵)，而且方向不同：變小聲、crest 上升、包絡 SD 下降、fade2 上升。
- **K4 [相關,P1-A,VAL20 checkpoint clip 5480 首]:自然變異下的相關，與干預方向相反。**
  - M3 與 > 4 kHz 能量比是正相關:ρ = +0.29 [+0.26, +0.31](近似 CI;clip 共用 prompt,不獨立)。
  - 這和 K2 預期的「去掉高頻 → M3 上升」方向相反。M3 的低通偏好是局部反事實的敏感度，在跨 clip 相關中看不到。
  - [假說] 跨 clip 的正相關可能來自 prompt/類型混淆。
  - M3 與其他 RM 正相關但不高:PQ +0.43、CLAP +0.42、CE +0.32。
- **K5 [量測,P1-A,P3E VAL20,raw 對 Base,每點 2–3 seed,同號比例全部 3/3 或 2/2]:變暗程度跟著 reward 中 M3 的權重走。**
  - u100 的 Δ重心:R0(只用 M3)−142 Hz、R1(mean)−66 Hz、R2(min)−55 Hz、R3(只用 Audiobox)+3 Hz。
  - 同一點的 ΔM3:+0.13、+0.10、+0.10、+0.03。
  - u200:R0 −169 Hz / ΔM3 +0.19;R1 −116 Hz / ΔM3 +0.17,同時 ΔPQ +0.18(R0 只有 +0.08)。
  - 只是描述，沒有檢定。test100 的結果不參與任何選擇。
- **K6 [量測 + 算術,P1-B]:EMA(0.99)在 u ≤ 100 幾乎還停在 Base。**
  - EMA − Base:ΔM3 約 −0.01、Δ重心在 −12 到 +1 Hz 之間;同一時間 raw 已經移動(見 K5)。
  - 到 u200,EMA 大約走了 raw 位移的一半(R0:Δ重心 −94 vs −169 Hz)。
  - 若 EMA 從 Base 權重起算，初始權重殘留為 0.99^u:u50 是 0.61、u100 是 0.37、u200 是 0.13。這與觀察到的延遲一致。
  - 這是相容性，不是因果證明。EMA 仍是預註冊的主結果。
- **K7 [探索性 OOS,P2,118 個 run,66 個配方，留一配方(LOGO)]:早期頻譜特徵有預測力，但跨群轉移未證實。**
  - SEVERE(ΔFAD > 2,44/118)的單特徵 AUROC:
    - round 50 驗證 clip 的 Δ重心:0.81 [0.70, 0.91]
    - Δrolloff85:0.79 [0.68, 0.91]
    - u50 reference deviation:0.78 [0.65, 0.90]
    - round 50 ΔM3:0.77 [0.67, 0.87]
    - reward 斜率:0.56 [0.44, 0.67](約為隨機)
  - 以 P2 擬合、在舊 T 系列 + v1(30 個 run)驗證時，所有特徵的 CI 都含 0.5,所以跨群轉移不支持。
  - DEGRADED(93/118)的類別嚴重不平衡,AUROC 0.55–0.73。
  - f8(ΔM3 − ΔCLAP)無法計算，因為驗證輪沒有 CLAP。
- **K8 [量測 + 假說,P0-C]:v1 與 1.5 的 Base 起點差很多，訓練後的位移也不同。**
  - 同卡 D100 Base,v1 − 1.5:
    - 重心 +1139 Hz [+787, +1490]、LUFS −4.3、包絡 SD −12.5 dB;
    - fade2 +33.5 dB(1.5 Base 結尾大多有很深的 fade 或靜音,v1 沒有);
    - M3 −0.54、CLAP −0.074。
  - 兩者在 M3 訓練下都變暗(v1 NFT:重心 −540 到 −1110 Hz;1.5 formal NFT:−650 到 −1180 Hz)，但結果不同:
    - v1 同時變小聲,ΔFAD 為負(−0.7 到 −1.1),GQ 多為 PASS;
    - 1.5 變大聲(+1.1 到 +2.8 LUFS),ΔFAD 為 +2.7 到 +11.3,FAIL。
  - [假說] 同一個「變暗」壓力，起點比參考分布亮的 generator(v1)會受益，起點已經接近的(1.5)則會受害。
  - 架構、vocoder、文字編碼器、shift 都是混淆因素，無法分離。
- **K9 [量測]:自算特徵與正式評估一致。** 重心、rolloff85、hf4k 與 per_clip 記錄值的最大差分別是 0.0017 Hz、0.09 Hz、3e-9(55,481 列)。

**狀態。** C1、C2、C4、C5、P1-A、P1-B、P0-C、P2 的數字由 commit 914a83b 的程式算出：在本機讀取實驗室 08:28Z 的 clip 快照與 features 計算。實驗室的 t5 會用同一份程式重跑同一批輸出，寫到 `<SHARED>/expr4_cpu/out/analysis/`。P0-A 的 M3 在實驗室 job 2229 中。

## 執行條件

- **執行位置:** 實驗室 ws3 節點，僅用 CPU 的 Slurm job(`--cpus-per-task=4 --mem=6G`,無 `--gres`)。
- **資源限制:**
  - 4 執行緒，`nice 19`、`ionice -c3`、`ulimit -v`;
  - guard 停止條件：樹狀 RSS > 6 GiB(節點有 GPU job 時 4 GiB,M3 階段 5 GiB),或節點 MemAvailable < 10 GiB。
- **Job 紀錄:**
  - 2217/2218:測試與計時;
  - 2220:曲線、clip、特徵;
  - 2229:manifest 重跑 → P0-A。
  - 2229 結束後由登入節點上的 `chain_after.sh` 送出 t5(clips、pairs、pairs_val、analysis、p2)。chain_after.sh 是 nice 19 的睡眠迴圈，每 5 分鐘呼叫一次 squeue,不會留下 pending job。
- **計分速度:**
  - M3 在 CPU 4 執行緒上約 2.3–2.4 s/clip,峰值 4.47 GiB;
  - Audiobox 約 0.35 s/clip,峰值 1.25 GiB。

## C1 盤點

- `results/RUN_MANIFEST.csv`:394 個 ext 項目。365 PASS、12 FAIL、9 RUNNING、8 無 STATUS。
- 卡別：5090 有 231 個、5070 Ti 有 155 個。
- 路徑皆相對於 `<EXPR4_ROOT>`。

## C2 頻譜與響度

- **資料量:** 37,700 首 tier-1 clip、13,620 首驗證輪 clip,零錯誤。
- **配對比較:** d100 133 組;test100 47 組;val20 351 組;valtraj 280 組;valround 529 組。
- **缺項:** 38 組 d100 沒有音檔，因為 registry 中的 arm 為 NOT_STARTED 或 GATED(XM、REG、部分 LR/RSF/AR2、RUB full)。它們在 `c2_pairs_wide` 列為 missing arm(偏離紀錄 D3)。
- **完整表格:** `results/moves_elsewhere.csv`,包含每個 arm 的 14 個特徵與多樣性代理的 Δ 與 CI。

## C4 訓練曲線

- **資料量:** 174 份 training log、30,810 個 update 列。整理在 `results/curve_summary.csv`。
- **未記錄的量:** NFT run 沒有 DDPO 專屬的 KL / clip fraction。
- **不可直接比較:** DDPO 的 reference_deviation 就是它的 KL,NFT 的則是 MSE 型的量，兩者不能直接比較。
- **reward 尺度:** reward 的尺度因 reward 定義(M3、R1、R2 的 z 分數)而異，只能在同一種定義內比較。
- **前 25 % updates 的 grad norm 中位數:** DDPO 為 1.2e-3,NFT 為 8.2e-3。這是梯度大小，不是 AdamW 實際的參數更新量。

## C5 相關與交互作用

- **表格:** `results/c5_spearman.csv`(4 個分層 × 45 對，主要 15 對做 BH)。
- **交互作用:** `results/c5_interactions.csv`(generator × 方法 × 卡 × 群)。只做描述，不檢定。

## P0-A RM 對受控失真的劑量反應

- **完整表格:** `results/p0a_d100_*.csv`,含 dose、hypotheses、lp_argmax、spearman、genre、cpu_vs_prod、direction、rm_agreement。
- **Audiobox(完成):** 如 K2 所述。
  - 所有 lp 條件的 Δ 都 ≤ 0,所以 argmax 是 lp12000,並且已標記「全部為負」。
- **M3 與 clap_cos:** 待補(job 2229,預計約 11:50Z 完成全量)。
- **test100 複驗:** 預計約 14:15Z 完成。

## P1-A 多個 RM 是否抑制 hacking

- **表格:**
  - `results/p1a_rm_corr_val_clips.csv`(逐 clip)與 `results/p1a_rm_corr_val_promptmean.csv`(逐 prompt,n = 20,CI 很寬);
  - `results/p1a_rm_comovement_val.csv`;
  - `results/p1a_pareto_d100.csv`;
  - `results/p1a_r0123_val20.csv`。
- **Pareto 前緣(ΔM3 對 ΔFAD):** 7 個 arm。其中只有 v1 NFT 的 ΔFAD 為負。
  - 注意 v1 是相對 v1 Base,1.5 是相對 1.5 Base,兩邊不能比較絕對品質。

## P1-B EMA

- **表格:** `results/p1b_ema_raw_val20.csv`,含 EMA − Base、raw − Base、EMA − raw,以及每個 seed 的同號比例。

## P2 早期預警

- **表格:** `results/p2_runs.csv`(標籤與特徵)與 `results/p2_early_warning.csv`(單特徵、跨群、2 特徵 logistic 共 28 組，全部列出，不做挑選)。
- **標籤交叉檢查:** DEGRADED 標籤與報告表的 GQ 欄完全一致(118/118)。

## P0-C v1 vs 1.5

- **表格:** `results/p0c_base_distributions.csv`、`results/p0c_d100_shift_v1_vs_15.csv`、`results/p0c_training_v1_vs_15.csv`。
- **test100 Base 的比較跨卡:** v1 在 5070 Ti、1.5 在 5090,只能描述。

## 偏離紀錄

見 `ANALYSIS_PREREG.md` §11 的 D1–D8。
