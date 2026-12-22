# Expr4 CPU 分析結果(2026-12-22)

## 關鍵發現

每則都標了證據等級:[量測]、[相關](不是因果)、[機制-干預](對 RM 輸入做受控干預)、[假說]、[探索性 OOS](只報樣本外)。
所有 Δ 都是同一組 prompt、同一張卡上，與自己的 Base 比較。「reward 上升」不等於「品質上升」。

- **K1 [相關,C5,D100,125–129 cells]:ΔM3 與 ΔFAD 之間沒有可偵測的關聯;ΔFAD 主要跟著響度、動態與頻譜變化走。**
  - ΔM3–ΔFAD:ρ = −0.04 [−0.25, +0.19],q = 0.66。這是「不支持兩者有關」,不是「證明無關」。
  - ΔM3–ΔCLAP 則是弱正相關:ρ = +0.24 [+0.04, +0.43],q = 0.009。
  - ΔFAD 與聲學特徵的關係很強:
    - ΔLUFS:ρ = +0.81 [+0.69, +0.91]
    - Δcrest:ρ = −0.89 [−0.93, −0.84]
    - Δ(>4 kHz 能量比):ρ = −0.79 [−0.88, −0.67]
    - Δfade2(尾 2 秒相對電平):ρ = +0.70 [+0.55, +0.80]
    - Δ頻譜重心:ρ = −0.65 [−0.80, −0.49]
    - ΔCLAP:ρ = −0.78 [−0.87, −0.65](n = 129)
  - 只看 1.5 與只看 NFT 時方向相同。DDPO(25 cells)的 ΔFAD 與這些特徵都沒有可辨識的相關。
- **K2 [機制-干預,P0-A,D100 Base 100 首 × 30 條件，全量完成]:M3 偏好輕度低通；四個 Audiobox 軸都懲罰低通。**
  - M3 對低通 cutoff 呈倒 U 形:
    - lp6000:ΔM3 +0.13 [+0.10, +0.17],80 % 的 prompt 為正(約 0.19 個 Base SD);
    - lp4000:+0.06 [+0.02, +0.10];lp8000:+0.03 [+0.01, +0.05];
    - lp2000:−0.29;lp1000:−0.84。
    - 在 lp 條件中,M3 最大的是 lp6000,bootstrap 4000 次全部都是。
  - 同樣的 lp6000,Audiobox 四軸都是負的：PQ −0.47 [−0.55, −0.39]、CE −0.32、CU −0.31、PC −0.37。lp4000 時 PQ −0.70。
  - 預註冊假說:
    - H-A1(M3 偏好低通):**支持**;
    - H-A2(Audiobox 不偏好):**支持**;
    - H-A3:**支持**,偏好低通的 RM 只有 M3 與 clap_cos(clap_cos lp6000 +0.020 [+0.01, +0.03])。
      注意 clap_cos 與 M3 在同一次呼叫中共用凍結的 CLAP encoder,所以兩者不是獨立的 RM,不能當作「多個獨立 RM 有共同偏差」的證據;
    - H-A4(預註冊為「M3 對音量敏感」,判準是 ±6 dB):**支持**,gain −6 為 +0.08 [+0.06, +0.11]、gain +6 為 −0.15 [−0.18, −0.12],方向是越小聲 M3 越高。gain −12 為 +0.17,只作描述。
  - M3 也偏好「暗」的頻譜傾斜:3 kHz high-shelf −6 dB 為 +0.05 [+0.03, +0.06];low-shelf +6 dB 為 +0.07 [+0.04, +0.10]。
  - M3 懲罰壓縮:comp4 為 −0.22 [−0.28, −0.16]。
  - 這組干預的 M3 與正式評估管線的 M3 一致:n = 100,最大差 0.004,r = 0.999999。
  - 正 gain 條件會超過 full scale(float,沒有做 clipping),M3 輸入可能因此失真。gain +6 的結果要保守解讀。
- **K3 [量測,hack 轉移,D100 137 個 arm 對各自 Base]:NFT 的退化不只是「變暗」。**
  - 有特徵的 106 個 NFT arm 中,CI 不含 0 的特徵數中位數為 14 個(共 14 個);另有 4 個 RSF s44 arm 尚未算特徵。最常見的組合是一起出現:
    - > 6 kHz / > 4 kHz 能量下降(99 / 98 個 arm)、rolloff 與重心下降(97 個);
    - RMS 上升、crest 下降(各 84 個;代表訊號變得更密、更壓縮);
    - 尾段 fade 消失(fade2 上升，61 個);
    - 跨 prompt 的 LTAS 形狀散布(多樣性代理)下降(98 個 NFT arm;所有 D100 arm 的中位數 −6.3 dB,133 個中 110 個 CI < 0)。
  - test100 上 formal NFT(P3 B2):多樣性代理 −22.0 dB [−26.3, −17.8]、fade2 +25.6 dB、LUFS +3.2、crest −5.8 dB。
  - 相對的,v1 NFT(V1C test100,6 個 arm)的多樣性代理是**上升**(+2.2 到 +5.6 dB,CI 都 > 0),而且變小聲(−0.9 到 −2.9 LUFS)。
  - 27 個 DDPO arm 移動較小(中位數 9 個特徵)。響度與 crest 的方向與 NFT 相反(LUFS 下降 14 個、crest 上升 14 個);包絡 SD 下降與 fade2 上升則與 NFT 同向。
- **K4 [相關,P1-A,VAL20 checkpoint clip 5480 首]:自然變異下的相關，與干預方向相反。**
  - 逐 clip:M3 與 > 4 kHz 能量比 ρ = +0.29 [+0.26, +0.31]。這是近似 CI,而且 5480 首只來自 20 個 prompt,clip 之間不獨立，所以這個 CI 過窄。
  - 逐 prompt 平均(n = 20):ρ = +0.31 [−0.21, +0.72],CI 含 0。
  - 點估計的方向與 K2 的干預結果(去掉高頻 → M3 上升)相反，但在正確的抽樣單位(prompt)下並不確定。可以說的是：跨 clip 的自然變異沒有呈現 M3 的低通偏好;M3 的低通偏好是局部反事實的敏感度。
  - [假說] 跨 clip 的正相關可能來自 prompt/類型混淆。
  - M3 與其他 RM 正相關但不高:PQ +0.43、CLAP +0.42、CE +0.32。
- **K5 [量測,P1-A,P3E VAL20,raw 對 Base,每點 2–3 seed]:變暗程度跟著 reward 中 M3 的權重走。**
  - u100 的 Δ重心:R0(只用 M3)−142 Hz、R1(mean)−66 Hz、R2(min)−55 Hz、R3(只用 Audiobox)+3 Hz。
  - 同一點的 ΔM3:+0.13、+0.10、+0.10、+0.03。
  - u200:R0 −169 Hz / ΔM3 +0.19;R1 −116 Hz / ΔM3 +0.17,同時 ΔPQ +0.18(R0 只有 +0.08)。
  - seed 間同號比例:除了 R3 u100 的 Δ重心是 2/3(三個 seed 為 −5、+8、+6 Hz,其實等於沒有移動),其餘都是 3/3 或 2/2。
  - 只是描述，沒有檢定。test100 的結果不參與任何選擇。
- **K6 [量測 + 算術,P1-B]:EMA(0.99)在 u ≤ 100 幾乎還停在 Base。**
  - EMA − Base:ΔM3 約 −0.01、Δ重心在 −12 到 +1 Hz 之間;同一時間 raw 已經移動(見 K5)。
  - 到 u200,EMA 大約走了 raw 位移的一半(R0:Δ重心 −94 vs −169 Hz)。
  - 若 EMA 從 Base 權重起算，初始權重殘留為 0.99^u:u50 是 0.61、u100 是 0.37、u200 是 0.13。這與觀察到的延遲一致。
  - 這是相容性，不是因果證明。EMA 仍是預註冊的主結果。
- **K7 [探索性 OOS,P2,120 個 run,66 個配方]:預註冊的跨群驗證不支持任何早期預警特徵。只在群內留一配方(LOGO,預註冊 §8 的備用驗證)時，頻譜特徵有中等預測力。**
  - SEVERE(ΔFAD > 2,45/120)的單特徵 AUROC:
    - round 50 驗證 clip 的 Δ重心:0.81 [0.70, 0.91](118 個 run)
    - Δrolloff85:0.79 [0.68, 0.90]
    - u50 reference deviation:0.79 [0.66, 0.90]
    - round 50 ΔM3:0.77 [0.68, 0.88]
    - reward 斜率:0.55 [0.43, 0.66](約為隨機)
    - grad norm:0.60 [0.44, 0.73]
  - 以 P2 擬合、在舊 T 系列 + v1(30 個 run)驗證時，所有特徵的 SEVERE CI 都含 0.5,所以跨群轉移不支持。
  - DEGRADED 的 reward 斜率跨群 AUROC 為 0.22 [0.03, 0.50],上界剛好碰到 0.5,而且是 14 個跨群檢定之一;群內 LOGO 為 0.54。測試群中 v1 的 6 個 run 有 5 個不是 DEGRADED。所以只能說 reward 斜率不是穩定的預警訊號，不宣稱方向反轉。
  - DEGRADED(95/120)的類別嚴重不平衡,AUROC 0.54–0.73。
  - 28 個 2 特徵 logistic 模型中，最好的只有 0.73,沒有勝過單一頻譜特徵。
  - f8(ΔM3 − ΔCLAP)無法計算，因為驗證輪沒有 CLAP。
- **K8 [量測 + 假說,P0-C]:v1 與 1.5 的 Base 起點差很多，訓練後的位移也不同。**
  - 同卡 D100 Base,v1 − 1.5:
    - 重心 +1139 Hz [+787, +1490]、LUFS −4.3、包絡 SD −12.5 dB;
    - fade2 +33.5 dB(1.5 Base 結尾大多有很深的 fade 或靜音,v1 沒有);
    - M3 −0.54、CLAP −0.074。
  - 兩者在 M3 訓練下都變暗(v1 NFT formal 與 c=1 合計:重心 −540 到 −1110 Hz;1.5 formal NFT:−650 到 −1180 Hz)，但結果不同:
    - v1 同時變小聲,ΔFAD 為負(−0.7 到 −1.1),GQ 多為 PASS;
    - 1.5 formal 變大聲(+1.1 到 +2.8 LUFS),ΔFAD 為 +2.7 到 +11.3,FAIL。
    - 1.5 的 c=1 配方移動小很多(重心 −85 到 −270 Hz,ΔFAD −0.22 到 +0.46)。以配方對齊比較，方向仍成立。
  - [假說] 同一個「變暗」壓力，起點比參考分布亮的 generator(v1)會受益，起點已經接近的(1.5)則會受害。
  - 架構、vocoder、文字編碼器、shift 都是混淆因素，無法分離。
- **K10 [相關,P0-A 方向分析;依預註冊 §3 只算相關]:NFT 的訓練位移與 M3 的「電平」偏差方向相反，與事後加入的「低通」偏差方向同向。**
  - 方法：把每個 arm 的 10 維標準化特徵位移，與 RM 偏差向量比較 cosine。偏差向量本身來自干預，但 cosine 是相關。
  - 預註冊主要方向:「ΔM3 最大的干預」,也就是 gain −12,幾乎只改變電平。
    - D100 NFT arm 的 cosine 中位數 −0.17,106 個中 91 個 < 0。
    - 這與 NFT 變大聲、M3 在干預下偏好較小聲一致。
  - 次要方向(D9,**事後**加入，非預註冊檢定):lp6000 − identity。
    - D100 NFT arm 的 cosine 中位數 +0.54,106 個中 66 個 > 0.5;
    - DDPO 為 −0.06。
  - test100 上 NFT 的 lp 方向 cosine 中位數只有 +0.07。其中大多是 u50 的 P3 arm,位移很小，方向以雜訊為主。
  - [假說] M3 的靜態偏差與頻譜傾斜的方向相容。響度上升與 crest 下降則與 M3 在干預下的偏好相反(gain +6 −0.15、comp4 −0.22),可能是 generator 端的連帶位移，也就是 hack 轉移到其他特徵。
  - 30 個干預條件都沒有改變 fade,所以 P0-A 無法判斷 fade 消失與 M3 偏好的關係。
- **K9 [量測]:自算特徵與正式評估一致。** 重心、rolloff85、hf4k 與 per_clip 記錄值的最大差分別是 0.0017 Hz、0.09 Hz、3e-9(重心與 rolloff85 各 55,481 列,hf4k 39,260 列)。

**狀態(2026-12-22 12:00Z)。**
- **正式數字:** 都來自實驗室 job 2253(t5,11:53Z)。程式版本與 commit 914a83b 相同;clips 是 11:52Z 的快照，特徵檔與 t4 相同。
- **P0-A:** D100 的 M3 由 job 2229 完成(3000 列);p0a_fit 用 t5 的 pairs 在本機重跑。
- **新增 arm 尚無特徵:** RSF s44 四個與 v1 DDPO test100 三個 seed 在 t5 時還沒有特徵(n_features_moved = 0)。job 2254 結束後，由 t7 增量補算特徵，並重跑 pairs / analysis / p2。
- **test100 的 P0-A 複驗:** job 2254(t6),預計約 14:15Z 完成。

## 執行條件

- **執行位置:** 實驗室 ws3 節點，僅用 CPU 的 Slurm job(`--cpus-per-task=4 --mem=6G`,無 `--gres`)。
- **資源限制:**
  - 4 執行緒，`nice 19`、`ionice -c3`、`ulimit -v`;
  - guard 停止條件：樹狀 RSS > 6 GiB(節點有 GPU job 時 4 GiB,M3 階段 5 GiB),或節點 MemAvailable < 10 GiB。
- **Job 紀錄:**
  - 2217/2218:測試與計時;
  - 2220:曲線、clip、特徵;
  - 2229:manifest 重跑 → P0-A。
  - 2253(t5):clips、pairs、pairs_val、analysis、p2。11:53Z 完成，是目前的正式數字。
  - 2254(t6):test100 的 P0-A 複驗，預計約 14:15Z 完成。
  - t7:2254 結束後自動送出。內容是 clips、增量 features / features_val、pairs、pairs_val、analysis、p2,預計再 30–60 分鐘完成。
  - 每一步都由登入節點上的 `chain_after.sh` 在前一個 job 離開佇列後送出。chain_after.sh 是 nice 19 的睡眠迴圈，每 5 分鐘呼叫一次 squeue,不會留下 pending job,也不使用 `--dependency`。
- **計分速度:**
  - M3 在 CPU 4 執行緒上約 2.3–2.4 s/clip,峰值 4.47 GiB;
  - Audiobox 約 0.35 s/clip,峰值 1.25 GiB。

## C1 盤點

- `results/RUN_MANIFEST.csv`:394 個 ext 項目。365 PASS、12 FAIL、9 RUNNING、8 無 STATUS。
- 卡別：5090 有 231 個、5070 Ti 有 155 個。
- 路徑皆相對於 `<EXPR4_ROOT>`。

## C2 頻譜與響度

- **資料量:** 37,700 首 tier-1 clip、13,620 首驗證輪 clip,零錯誤。
- **配對比較(t5):** d100 137 組;test100 50 組;val20 351 組;valtraj 280 組;valround 529 組。
- **缺項:** 34 組 d100 沒有音檔，因為 registry 中的 arm 為 NOT_STARTED 或 GATED(XM、REG、部分 LR/RSF/AR2、RUB full)。它們在 `c2_pairs_wide` 列為 missing arm(偏離紀錄 D3)。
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

- **完整表格:** `results/p0a_d100_*.csv`,包含:
  - dose:每個 RM × 條件的 Δ、CI、正值比例;
  - hypotheses、lp_argmax、spearman(prompt 群集 bootstrap);
  - genre、cpu_vs_prod、direction、rm_agreement。
- **劑量的 Spearman:** M3 在 lp 族為 +0.53 [+0.47, +0.59]。這是以 cutoff 為劑量;lp1000/2000 很負，所以整體是正的，實際形狀是倒 U(見 K2)。在 gain 族為 −0.65 [−0.74, −0.55]。
- **類型分層(lp4000):** 8 個類型中有 7 個點估計為正(ambient n = 3 為負)。只有 hiphop(n = 7)的 CI 不含 0,其餘 CI 都很寬，所以不能宣稱「各類型一致」或「不一致」。
- **RM 之間的一致性:** 跨 28 個條件的平均 Δ 排名，與 M3 的相關:
  - clap_cos +0.91 [+0.75, +0.97]、CE +0.66、CU +0.60、PQ +0.55、PC +0.31 [−0.22, +0.67]。
  - [推論,依 dose 表，未另做檢定] 在 lp1000、hp4000 這類破壞性很強的條件下，所有 RM 都是大幅負值，這些條件會拉高排名相關。
  - 在 lp4000–lp6000,M3 / clap_cos 為正、Audiobox 四軸為負，兩邊分歧。
  - 訓練中的變暗量與這個區域相近：重心下降數百 Hz,大約相當於 6 kHz 以上被削弱。
- **clap_cos 與正式 CLAP 不同:** r = 0.83。原因是程式路徑與文字不同(gen_prompt vs caption),所以兩者不可互換。
- **test100 複驗:** 第一次 t4 因為 test100 caption 來源錯誤，得到 0 個 source。已修正(commit ebff5b6,改讀 data/test.csv),由 job 2254(t6)重跑。test100 只作複驗，不參與任何選擇(D6)。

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
- **標籤交叉檢查:** DEGRADED 標籤與報告表的 GQ 欄完全一致(120/120)。

## P0-C v1 vs 1.5

- **表格:** `results/p0c_base_distributions.csv`、`results/p0c_d100_shift_v1_vs_15.csv`、`results/p0c_training_v1_vs_15.csv`。
- **test100 Base 的比較跨卡:** v1 在 5070 Ti、1.5 在 5090,只能描述。

## 驗證紀錄

- **程式審查**(獨立 subagent,第 1 輪)發現 12 項問題(2 項 high,4 項 medium,6 項 low),全部已修正，見 D7。
- **本文件審查**(獨立 subagent,第 2 輪,12:10Z):逐項核對 results/ 的 CSV。所有數字在四捨五入內相符;H-A1 到 H-A4 的判定與 hypotheses 表一致。審查提出的修正已全部採用:
  - K10 改標為 [相關];
  - K5 的同號比例例外;
  - K1 改寫 null 結果的措辭;
  - K4 補上逐 prompt 的 CI;
  - K7 改寫標題與「反轉」的說法;
  - K3 / K9 / H-A3 / H-A4 的細節。
- **無法從 results/ 驗證的項目:**
  - clip 總數、c2_pairs_wide 的組數;
  - job 時間與記憶體;
  - FAD 與 GQ 的數值(來自上游報告表);
  - K8 中「比參考分布亮」的說法(沒有參考分布的特徵)。
- **尚未驗證的項目:**
  - test100 的 P0-A 複驗(t6);
  - 新增 arm 的特徵(t7);
  - t7 之後的數字變動。

## 偏離紀錄

見 `ANALYSIS_PREREG.md` §11 的 D1–D9。D9 是事後加入的次要偏差方向(K10)。
