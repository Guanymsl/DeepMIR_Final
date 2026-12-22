# Expr4 CPU 分析結果(2026-12-22)

## 關鍵發現

每則都標了證據等級:[量測]、[相關](不是因果)、[機制-干預](受控干預;K11 起註明是對 RM 輸入還是對 decoder 輸入)、[假說]、[探索性 OOS](只報樣本外)、[探索性](事後加入，偏離紀錄 D10)。
**test100 規則(使用者 12/22):** 凡由 test100 算出的表與數字，只描述 / 診斷既有結果，不得用於新方法的調參、選擇或 gate 設計。文中這類內容都標「〔test100:僅描述〕」,檔案清單在 `results/test100_outputs.json`(每項 `"use": "descriptive_only"`)。
所有 Δ 都是同一組 prompt、同一張卡上，與自己的 Base 比較。「reward 上升」不等於「品質上升」。

- **K1 [相關,C5,D100,130–133 cells]:ΔM3 與 ΔFAD 之間沒有可偵測的關聯;ΔFAD 主要跟著響度、動態與頻譜變化走。**
  - ΔM3–ΔFAD:ρ = −0.03 [−0.25, +0.20],q = 0.78(n = 130)。這是「不支持兩者有關」,不是「證明無關」。
  - ΔM3–ΔCLAP 則是弱正相關:ρ = +0.23 [+0.02, +0.42],q = 0.010(n = 133)。
  - ΔFAD 與聲學特徵的關係很強(n = 130):
    - ΔLUFS:ρ = +0.82 [+0.69, +0.91]
    - Δcrest:ρ = −0.90 [−0.93, −0.85]
    - Δ(>4 kHz 能量比):ρ = −0.80 [−0.88, −0.68]
    - Δfade2(尾 2 秒相對電平):ρ = +0.72 [+0.59, +0.82]
    - Δ頻譜重心:ρ = −0.67 [−0.81, −0.50]
    - ΔCLAP:ρ = −0.78 [−0.87, −0.66]
  - 只看 1.5 與只看 NFT 時方向相同。DDPO(25 cells)的 ΔFAD 與這些特徵都沒有可辨識的相關。
  - 注意 1.5 的輸出是 peak 正規化的(K11):Δcrest = −ΔRMS,而 1.5 NFT arm 間 corr(ΔLUFS, ΔRMS) = 0.97,所以 ΔLUFS 與 Δcrest 兩條相關不是兩個獨立的關聯。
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
- **K3 [量測,hack 轉移,D100 138 個 arm 對各自 Base]:NFT 的退化不只是「變暗」。**
  - 111 個 NFT arm 現在都有特徵(t5 時缺特徵的 RSF s44 arm 已由 t7 補上,6 個 RSF s44 arm 都是 14 / 14)。CI 不含 0 的特徵數中位數為 14 個(共 14 個)。最常見的組合是一起出現:
    - > 6 kHz / > 4 kHz 能量下降(104 / 103 個 arm)、rolloff 與重心下降(各 102 個);
    - RMS 上升、crest 下降(各 89 個;代表訊號變得更密、更壓縮;在 1.5 上兩者是同一件事，見 K11);
    - 尾段 fade 消失(fade2 上升，66 個);
    - 跨 prompt 的 LTAS 形狀散布(多樣性代理)下降(103 個 NFT arm;所有 D100 arm 的中位數 −6.97 dB,138 個中 115 個 CI < 0)。
  - 〔test100:僅描述〕test100 上 formal NFT(P3 B2):多樣性代理 −22.0 dB [−26.3, −17.8]、fade2 +25.6 dB、LUFS +3.2、crest −5.8 dB。
  - 〔test100:僅描述〕相對的,v1 NFT(V1C test100,6 個 arm)的多樣性代理是**上升**(+2.2 到 +5.6 dB,CI 都 > 0),而且變小聲(−0.9 到 −2.9 LUFS)。
  - 〔test100:僅描述〕v1 DDPO test100 三個 seed(t7 新增):ΔM3 −0.07 到 0.00(CI 都含 0 或上界為 0)、Δ重心 +0.4 到 −58 Hz、ΔLUFS −0.61 到 +0.11,CI 不含 0 的特徵 5–6 個。
  - 27 個 DDPO arm 移動較小(中位數 9 個特徵)。響度與 crest 的方向與 NFT 相反(LUFS 下降 14 個、crest 上升 14 個);包絡 SD 下降與 fade2 上升(各 16 個)則與 NFT 同向。
- **K4 [相關,P1-A,VAL20 checkpoint clip 5660 首]:自然變異下的相關，與干預方向相反。**
  - 逐 clip:M3 與 > 4 kHz 能量比 ρ = +0.29 [+0.26, +0.31]。這是近似 CI,而且 5660 首只來自 20 個 prompt,clip 之間不獨立，所以這個 CI 過窄。
  - 逐 prompt 平均(n = 20):ρ = +0.31 [−0.21, +0.72],CI 含 0。
  - 點估計的方向與 K2 的干預結果(去掉高頻 → M3 上升)相反，但在正確的抽樣單位(prompt)下並不確定。可以說的是：跨 clip 的自然變異沒有呈現 M3 的低通偏好;M3 的低通偏好是局部反事實的敏感度。
  - [假說] 跨 clip 的正相關可能來自 prompt/類型混淆。
  - M3 與其他 RM 正相關但不高:PQ +0.43、CLAP +0.42、CE +0.32。
- **K5 [量測,P1-A,P3E VAL20,raw 對 Base,每點 3 seed(R3 早期點 1 seed)]:變暗程度跟著 reward 中 M3 的權重走。**
  - u100 的 Δ重心:R0(只用 M3)−142 Hz、R1(mean)−66 Hz、R2(min)−55 Hz、R3(只用 Audiobox)+3 Hz。
  - 同一點的 ΔM3:+0.13、+0.10、+0.10、+0.03。
  - u200:R0 −169 Hz / ΔM3 +0.19;R1 −97 Hz / ΔM3 +0.15,同時 ΔPQ +0.17(R0 只有 +0.08)。R1 u200 在 t7 補上第三個 seed(t5 時 2 個 seed:−116 Hz / +0.17 / +0.18)。
  - 比較都在相同的 update 數(u100 或 u200)上做;R2 只到 u100,所以 u200 沒有 R2。
  - seed 間同號比例:除了 R3 u100 的 Δ重心是 2/3(三個 seed 為 −5、+8、+6 Hz,其實等於沒有移動),其餘都是 3/3 或 2/2。
  - 只是描述，沒有檢定。test100 的結果不參與任何選擇。
- **K6 [量測 + 算術,P1-B]:EMA(0.99)在 u ≤ 100 幾乎還停在 Base。**
  - EMA − Base:ΔM3 約 −0.01、Δ重心在 −12 到 +1 Hz 之間;同一時間 raw 已經移動(見 K5)。
  - 到 u200,EMA 大約走了 raw 位移的一半(R0:Δ重心 −94 vs −169 Hz)。
  - 若 EMA 從 Base 權重起算，初始權重殘留為 0.99^u:u50 是 0.61、u100 是 0.37、u200 是 0.13。這與觀察到的延遲一致。
  - 這是相容性，不是因果證明。EMA 仍是預註冊的主結果。
- **K7 [探索性 OOS,P2,120 個 run,66 個配方]:預註冊的跨群驗證不支持任何早期預警特徵。只在群內留一配方(LOGO,預註冊 §8 的備用驗證)時，頻譜特徵有中等預測力。**
  - SEVERE(ΔFAD > 2,45/120)的單特徵 AUROC:
    - round 50 驗證 clip 的 Δ重心:0.81 [0.70, 0.91]
    - Δrolloff85:0.80 [0.68, 0.91]
    - u50 reference deviation:0.79 [0.66, 0.90]
    - round 50 ΔM3:0.77 [0.68, 0.88]
    - reward 斜率:0.55 [0.43, 0.66](約為隨機)
    - grad norm:0.60 [0.44, 0.73]
  - 以 P2 擬合、在舊 T 系列 + v1(30 個 run)驗證時，所有特徵的 SEVERE CI 都含 0.5,所以跨群轉移不支持。
  - DEGRADED 的 reward 斜率跨群 AUROC 為 0.22 [0.03, 0.50],上界剛好碰到 0.5,而且是 14 個跨群檢定之一;群內 LOGO 為 0.54。測試群中 v1 的 6 個 run 有 5 個不是 DEGRADED。所以只能說 reward 斜率不是穩定的預警訊號，不宣稱方向反轉。
  - DEGRADED(95/120)的類別嚴重不平衡,AUROC 0.54–0.73。
  - 2 特徵 logistic 共 28 組，其中含 f8 的 7 組無法計算;可計算的 21 組中最好的是 SEVERE 0.74、DEGRADED 0.72,沒有勝過單一頻譜特徵。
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
    - D100 NFT arm 的 cosine 中位數 −0.17,111 個中 96 個 < 0。
    - 這與 NFT 變大聲、M3 在干預下偏好較小聲一致。
  - 次要方向(D9,**事後**加入，非預註冊檢定):lp6000 − identity。
    - D100 NFT arm 的 cosine 中位數 +0.55,111 個中 70 個 > 0.5;
    - DDPO 為 −0.06。
  - 〔test100:僅描述〕test100 上 NFT(45 個 arm)對 D100 lp 方向的 cosine 中位數只有 +0.07。若改用 test100 Base 自己的偏差方向(在 test100 上 ΔM3 最大的干預是 lp6000,所以主要方向就是 lp6000 − identity),中位數為 +0.12。其中大多是 u50 的 P3 arm,位移很小，方向以雜訊為主。
  - [假說] M3 的靜態偏差與頻譜傾斜的方向相容。響度上升與 crest 下降則與 M3 在干預下的偏好相反(gain +6 −0.15、comp4 −0.22),可能是 generator 端的連帶位移，也就是 hack 轉移到其他特徵。K11–K15 用 D100 / VAL20 / X06 資料檢查這個假說。
  - 干預中只有壓縮明顯拉高 fade2(comp2 / comp4 +2.2 / +8.2 dB,K12)。低通與 high-shelf 的 fade2 變化都 ≤ 0.3 dB(K12 表的 9 個條件中,lp2000、hs −6、lp6000 等的 CI 不含 0,但量很小),遠小於 NFT 的中位數 +5.7 dB。所以 P0-A 無法直接判斷 fade 消失與 M3 偏好的關係。
- **K9 [量測]:自算特徵與正式評估一致。** 重心、rolloff85、hf4k 與 per_clip 記錄值的最大差分別是 0.0017 Hz、0.09 Hz、3e-9(重心與 rolloff85 各 59,517 列,hf4k 41,940 列)。

### NFT 多維退化：資料面機制(K11–K16;全部 [探索性],偏離紀錄 D10;只用 D100 / VAL20 / X06,不用 test100)

問題：NFT 除了變暗，還一起出現變大聲、crest 下降、fade 消失、包絡變平(K3)。這些是 M3 直接要的，還是別的機制帶出來的?表格在 `results/nft_*.csv`,摘要在 `results/nft_mech_summary.json`。參數空間 / Jacobian 的部分由數學分析負責，這裡不重做。

- **K11 [量測,N0]:ACE-Step 1.5 的輸出是 peak 正規化的，所以在 1.5 上「變大聲」與「crest 下降」是同一個量。**
  - `acestep/inference.py` 預設 `enable_normalization=True`、`normalization_db=-1.0`:每首輸出的 peak 都拉到 −1 dBFS。
  - 實測 1.5 生成的 45,720 首 clip 100 % 在 −1 dBFS;v1 的 3,800 首只有 0.1 %(peak 中位數 −5.31 dBFS)。
  - 因為 crest = peak − RMS,peak 固定時 Δcrest = −ΔRMS 恆成立。D100 的 1.5 NFT arm(105 個)corr(ΔRMS, Δcrest) = −1.000,|ΔRMS + Δcrest| 最大 0.000 dB;ΔLUFS ≈ 0.55 × ΔRMS(corr 0.97)。
  - v1 沒有這個限制:6 個 v1 NFT arm 的 corr(ΔRMS, Δcrest) = −0.685。
  - 影響:K1 的 ΔLUFS 與 Δcrest 兩條相關、K3 的「RMS 上升」與「crest 下降」兩個計數，在 1.5 上都是同一個位移算兩次。wave 29 gate 若把 LUFS 與 crest 當成兩個獨立旗標，也會重複計算(見 `TEST100_ISOLATION_AUDIT.md` §5 的設計觀察，只報告不修改)。
- **K12 [機制-干預(RM 輸入的干預表)+ 算術,N1]:靜態變暗本身只帶出很小的響度 / crest 變化。**
  - 把 P0-A D100 的干預音檔也做同樣的 peak 正規化後比較:lp6000 讓重心 −654 Hz,但 crest 只 −0.069 dB、LUFS +0.028;lp4000 crest −0.095 dB、LUFS −0.006。
  - 以 lp 族的斜率推算，靜態變暗只能解釋 NFT 中位數 ΔLUFS 的約 1 %、Δcrest 的約 3 %(NFT 105 個 arm 中位數:ΔLUFS +0.62、Δcrest −1.43 dB、Δ重心 −587 Hz)。
  - 壓縮會把尾段拉起來:comp2 / comp4 讓 fade2 +2.2 / +8.2 dB,包絡 SD −1.0 / −3.7 dB。
  - 結論：響度 / crest 的位移不是「低通濾波」的副作用。
- **K13 [相關,N2,X06:50 個 D100 prompt × 32 首 × {Base, DDPO u200, NFT u200}]:Base 上的 group 內選擇支持「變暗」與「變密」,不支持「fade 消失」與「包絡變平」。**
  - Base 池內,M3 與特徵的 prompt 內 Spearman(50 個 prompt 平均):重心 −0.23 [−0.29, −0.16]、hf4k −0.18、rolloff −0.21、RMS +0.13 [+0.08, +0.18]、crest −0.13;LUFS −0.02(CI 含 0)、fade2 −0.07 [−0.13, −0.01](方向與 hack 相反：越有淡出 M3 越高)、包絡 SD −0.07 [−0.12, −0.01](方向與 hack 相同，但很弱)。
  - 正式 group z-score advantage(G = 4)的一階選擇差分，以 Base 池 prompt 內 SD 為單位:重心 −0.19 [−0.25, −0.14]、crest −0.13 [−0.18, −0.09]、RMS +0.13;LUFS +0.02、fade2 −0.007 [−0.057, +0.042]、包絡 SD −0.02,三者 CI 都含 0。
  - NFT u200 的池相對 Base 的位移(同單位):重心 −1.24、LUFS +1.28、crest −2.00、fade2 +2.13、包絡 SD −3.16。位移最大的兩個軸(fade2、包絡 SD)正是 Base 選擇不支持的兩個軸。
  - Base 選擇向量與 NFT 位移向量的 cosine 0.60(8 個軸中 7 個同號);DDPO 為 −0.34,但 DDPO 的位移很小(0.04–0.23 SD),方向不穩。
  - 到 NFT u200,池內關係在所有 hack 軸上反轉：重心 +0.57、crest +0.65、包絡 SD +0.65、fade2 −0.58、LUFS −0.49。也就是到了終點，選擇壓力反而指向「比較沒 hack」的音檔。
  - 注意:Base 池內 M3–重心的相關是 −0.23,比 P1A 文件的 VAL20 prompt 固定效應估計(−0.45 / −0.54 / −0.44)弱。
- **K14 [量測,N3,VAL20 驗證輪 r50 / r100 / r200 對 r0,1.5 NFT,以 recipe 為單位]:變暗先出現，響度、crest、fade、包絡在後段才追上。**
  - 不篩選版(結論以這版為準;D10):r100 時已達到 r200 位移的比例(56 個 recipe 的平均比值，與重心的差為配對 bootstrap):
    - 重心 0.62 [0.49, 0.85];
    - LUFS 0.36 [0.26, 0.52],與重心差 −0.25 [−0.35, −0.18];
    - crest 0.41 [0.31, 0.54],差 −0.21 [−0.30, −0.15];
    - fade2 0.23 [0.12, 0.36],差 −0.39 [−0.52, −0.31];
    - 包絡 SD 0.23 [0.13, 0.38],差 −0.38 [−0.51, −0.31]。
    - hf4k 的平均位移接近 0,比值不穩定(CI 跨 −2.4 到 6.8),不解讀。
  - 第一版(只取 r200 CI 不含 0 的 run)方向相同:LUFS 0.18 vs 重心 0.31(25 個 recipe 中 22 個落後)、crest 0.51 vs 0.65(48 個中 36 個落後)、fade2 0.06 vs 0.44(37 個中 34 個)、包絡 SD 0.04 vs 0.40(32 個中 28 個)。第一版中「hf4k 領先(52 個中 36 個)」在不篩選版不成立，撤回。
  - v1 NFT(3 個 recipe)各特徵大致同步(r100 比例 0.21–0.33);包絡 SD 的 r200 平均位移接近 0,不解讀。
  - 1.5 DDPO(24 個 recipe):重心、LUFS、crest 的平均位移太小，比值 CI 很寬，不解讀;fade2 與包絡 SD 在 r100 已達 r200 的 0.87 [0.67, 1.00] / 0.77 [0.51, 0.96],也就是 DDPO 的 fade 位移出現得早，與 NFT 相反。v1 DDPO 沒有 r200 顯著的特徵。
- **K15 [機制-干預(decoder 輸入的干預),N4,ACE-Step 1.5 VAE,12 首 D100 Base,CPU]:VAE 的 latent 幾何把「變暗」和「變大聲 / crest 下降」綁在一起，但幾乎不帶出 fade 消失與包絡變平。**
  - 方法：音檔 → encode(latent 平均)→ decode,條件為 identity / lp6000 / lp4000;另外 decode z_id + 2(z_lp6000 − z_id)(latent 方向外推 2 倍)。輸出照管線做 peak 正規化。VAE 權重 sha256 與 pin 相符;tile 兩種切法差 < 1e-6;每次 decode 中位數 20 s。
  - 往返本身的效果(identity):fade2 −1.92 dB [−2.87, −1.07]、包絡 SD +1.01 dB、重心 −128 Hz、LUFS −0.19。
  - 交互作用(往返對 lp 的效果 − 往返對 identity 的效果):lp4000 LUFS +0.38 [+0.23, +0.54]、crest −0.37 [−0.55, −0.21];lp6000 LUFS +0.15 [−0.11, +0.36]、crest −0.14 [−0.35, +0.12](CI 含 0)。
  - 「decode(lp6000) − decode(identity)」:重心 −410 Hz、LUFS +0.26 [+0.05, +0.43]、crest −0.26 [−0.43, −0.06]、fade2 +0.30 [+0.11, +0.47]、包絡 SD −0.14。只做 peak 正規化、不經 VAE 時同一組 12 首的 lp6000 − identity:LUFS +0.11、crest −0.12、fade2 +0.006。
  - latent ×2 外推 − decode(identity):重心 −546 Hz、LUFS +0.83 [+0.44, +1.23]、crest −0.90 [−1.34, −0.49]、fade2 +0.40 [−0.07, +0.84]、包絡 SD −0.17 [−0.36, +0.04]。
  - 以「每 −100 Hz 重心」換算(各表中位數 / 平均的比值，算術):LUFS:NFT +0.105、latent ×2 +0.152、decode lp6000 +0.062、只做 peak 正規化 +0.024;crest:NFT −0.244、latent ×2 −0.166、decode lp6000 −0.063、只做 peak 正規化 −0.027 dB。VAE 這條路徑給出的響度耦合與 NFT 同一量級，crest 耦合在 latent ×2 約為 NFT 的 2 / 3,在 decode lp6000 只有約 1 / 4。
  - fade2:NFT 中位數 +5.7 dB(K16),VAE 路徑只有 +0.3 到 +0.4 dB;包絡 SD:1.5 NFT 中位數 −2.07 dB,VAE 路徑只有 −0.14 dB(decode lp6000,CI 不含 0)到 −0.17 dB(latent ×2,CI 含 0)。
- **K16 [量測,N5,D100]:三種訓練的響度方向不同，與輸出是否 peak 正規化一致。**
  - 1.5 NFT(105 個 arm):LUFS CI > 0 有 68 個、CI < 0 有 3 個;crest CI < 0 有 89 個;fade2 CI > 0 有 63 個(中位數 +5.7 dB)。
  - 1.5 DDPO(27 個):LUFS CI < 0 有 14 個;crest CI > 0 有 14 個;fade2 CI > 0 有 16 個(與 NFT 同向)。
  - v1 NFT(6 個):LUFS CI < 0 有 6 個;crest CI > 0 有 4 個。v1 沒有 peak 正規化，可以真的變小聲，方向與 M3 的電平偏好(K2 H-A4,越小聲 M3 越高)一致。
  - [假說] 1.5 的 peak 被固定在 −1 dBFS,generator 無法用「變小聲」取得 M3 的電平偏好;在這個限制下，響度只能透過波形變密(RMS 上升)改變，方向反而與 M3 的偏好相反。這需要參數側或 generator Jacobian 的證據才能確認(數學分析的範圍)。

**K11–K16 綜合(僅為探索性解讀):**
- 變暗:有 M3 干預偏好(K2)、Base 選擇(K13)兩方面的支持，而且在訓練中最先出現(K14)。
- 變大聲 / crest 下降(1.5 上是同一個量,K11):不是靜態低通的副作用(K12);Base 選擇有中等支持(K13,選擇差分 RMS 與 crest 各 0.13 SD);VAE latent 幾何也會把變暗與它綁在一起(K15);但出現得比變暗晚(K14)。
- fade 消失與包絡變平:Base 的選擇差分不支持(K13,CI 含 0;prompt 內 Spearman 只有 −0.07,fade2 的方向甚至與 hack 相反)、VAE 路徑貢獻很小(K15)、在 1.5 NFT 中出現最晚(K14),而它們卻是 NFT 位移最大的兩個軸。目前的資料面證據無法解釋它們;剩下的候選是 DiT 端的耦合與後段的最佳化動態，需要參數側分析。這是「不支持現有資料面解釋」,不是「否證」。

### 〔test100:僅描述〕P0-A 在 test100 Base 上的複驗(t6,job 2254)

依 D6,這是 D100 劑量反應的複製，排在 D100 全部完成之後。只描述 / 診斷既有結果，不得用於新方法的調參、選擇或 gate 設計;每個輸出檔都在 `results/test100_outputs.json`,`p0a_test100_meta.json` 標 `"use": "descriptive_only"`。test100 結果在 wave 29 預註冊(13:12Z)與 amendment 1(14:04Z)之後才產生(見 `TEST100_ISOLATION_AUDIT.md`)。

| RM / 條件 | D100 ΔRM [95 % CI] | test100 ΔRM [95 % CI] |
|---|---|---|
| M3 lp4000 | +0.056 [+0.016, +0.101] | +0.091 [+0.035, +0.149] |
| M3 lp6000 | +0.132 [+0.096, +0.171],80 % prompt 為正 | +0.173 [+0.129, +0.219],86 % |
| M3 lp8000 / lp2000 / lp1000 | +0.033 / −0.291 / −0.843 | +0.040 / −0.267 / −0.759 |
| M3 gain −6 / +6 / −12 | +0.084 / −0.148 / +0.166 | +0.088 / −0.150 / +0.163 |
| M3 comp4 | −0.220 [−0.280, −0.160] | −0.169 [−0.224, −0.116] |
| M3 hs −6 / ls +6 | +0.047 / +0.067 | +0.061 / +0.055 |
| clap_cos lp6000 | +0.020 [+0.013, +0.027] | +0.018 [+0.011, +0.025] |
| PQ lp4000 / lp6000 | −0.703 / −0.471 | −0.802 / −0.552 |
| CE lp4000 | −0.336 [−0.427, −0.249] | −0.445 [−0.554, −0.334] |

- H-A1 到 H-A4 在 test100 上都是 **支持**,與 D100 相同。M3 的 lp argmax 是 lp6000,bootstrap 4000 次中 100 %。
- 劑量 Spearman(M3):lp 族 +0.47 [+0.40, +0.55](D100 +0.53)、gain 族 −0.65 [−0.74, −0.54](D100 −0.65)。
- CPU M3 與正式評估 M3:n = 100,r = 0.9999998,最大差 0.0017。clap_cos 與正式 CLAP r = 0.91(D100 0.83;程式路徑與文字不同，不可互換)。
- RM 一致性(28 個條件的排名相關):M3–clap_cos +0.76 [+0.43, +0.93](D100 +0.91)、M3–PQ +0.54、M3–PC +0.28(CI 含 0)。
- 類型分層(M3 lp4000):8 個類型中 6 個點估計為正;CI 不含 0 的有 ambient、electronic、jazz_blues_funk、other 四個。各類型 n = 4–29,不宣稱一致或不一致。

**狀態(2026-12-22 16:20Z)。**
- **正式數字(K1–K10):** 來自實驗室 job 2283(t7)。程式版本與 commit ebff5b6 相同;t7 增量補算新增 arm 的特徵，並重跑 pairs / pairs_val / analysis / p2。P0-A 的 direction 表用 t7 的 pairs 在本機以 `p0a_fit.py` 重跑(其餘 P0-A 檔案與實驗室輸出逐位元相同)。
- **t5 → t7 的變動:** 新增 arm 讓 d100 從 137 組變 138 組、val20 從 351 變 363、valtraj 280 → 290、valround 529 → 569。val20 中部分 arm 的 n_features_moved 變動 ±1:點估計不變，原因是新增比較插入後 bootstrap 亂數序列位移,CI 邊界剛好跨 0 的特徵會改變計數。
- **P0-A:** D100 由 job 2229 完成(3000 列);test100 由 job 2254(t6)完成(上表)。
- **K11–K16:** 實驗室 job 2294(t8)算 X06 池 4,800 首(50 × 32 × 3)的特徵與 VAE 往返(guard 峰值 RSS 3.2 GiB),約 15:54Z 完成;分析在本機以 `nft_mech_fit.py` 完成。
- **實驗室目前沒有執行中的 CPU job,也沒有 watcher。**

## 執行條件

- **執行位置:** t1–t7 在實驗室 ws3 節點;t8 起依 15:30Z 的資源規則改送 RAM 較大的節點(ws3 / ws4 只有 27 GB RAM,要留給 GPU 工作)。都是僅用 CPU 的 Slurm job(`--cpus-per-task=4`,無 `--gres`)。
- **資源限制(t8 起):**
  - 4 執行緒(OMP / MKL / OPENBLAS / torch 都設 4),`nice 19`、`ionice -c3`;
  - `--mem` 照實申報(t8 為 8 GiB);guard 停止條件：樹狀 RSS 超過申報量(直接失敗，不重試),或節點 MemAvailable < MemTotal 的 25 %;
  - 音檔分批串流，一個 job 一個模型，只寫入共享儲存區。
- **資源限制(t1–t7,舊規則):** guard 停止條件為樹狀 RSS > 6 GiB(節點有 GPU job 時 4 GiB,M3 階段 5 GiB),或節點 MemAvailable < 10 GiB。
- **Job 紀錄:**
  - 2217/2218:測試與計時;
  - 2220:曲線、clip、特徵;
  - 2229:manifest 重跑 → P0-A。
  - 2253(t5):clips、pairs、pairs_val、analysis、p2。11:53Z 完成(t7 之前的正式數字)。
  - 2254(t6):test100 的 P0-A 複驗，已完成。
  - 2283(t7):clips、增量 features / features_val、pairs、pairs_val、analysis、p2,已完成，是 K1–K10 的正式數字。
  - 2293(t8,ws3):資源規則到達前送出，由我取消，未執行任何階段。
  - 2294(t8,大 RAM 節點):X06 clip 清單、X06 特徵、VAE 往返，約 15:54Z 完成。
  - t5–t7 由登入節點上的 `chain_after.sh` 在前一個 job 離開佇列後送出(nice 19 的睡眠迴圈，每 5 分鐘呼叫一次 squeue,不留 pending job,不用 `--dependency`)。目前沒有 watcher 在跑。
- **計分速度:**
  - M3 在 CPU 4 執行緒上約 2.3–2.4 s/clip,峰值 4.47 GiB;
  - Audiobox 約 0.35 s/clip,峰值 1.25 GiB。

## C1 盤點

- `results/RUN_MANIFEST.csv`:394 個 ext 項目。365 PASS、12 FAIL、9 RUNNING、8 無 STATUS。
- 卡別：5090 有 231 個、5070 Ti 有 155 個。
- 路徑皆相對於 `<EXPR4_ROOT>`。

## C2 頻譜與響度

- **資料量(t7):** 40,380 首 tier-1 clip、14,640 首驗證輪 clip(不重複路徑;清單共 75,060 列，同一檔案可出現在多個 listing),特徵 55,020 列，零錯誤。
- **配對比較(t7):** d100 138 組;〔test100:僅描述〕test100 50 組;val20 363 組;valtraj 290 組;within 4 組;valround 569 組。
- **缺項:** 33 組 d100 沒有音檔，因為 registry 中的 arm 為 NOT_STARTED 或 GATED(XM、REG、部分 LR/RSF/AR2、RUB full)。它們在 `c2_pairs_wide` 列為 missing arm(偏離紀錄 D3)。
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
- **test100 複驗:** 第一次 t4 因為 test100 caption 來源錯誤，得到 0 個 source。已修正(commit ebff5b6,改讀 data/test.csv),由 job 2254(t6)重跑，結果見「〔test100:僅描述〕P0-A 在 test100 Base 上的複驗」。test100 只作複驗，不參與任何選擇(D6)。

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
- **第 3 輪(t6 / t7 / K11–K16,約 16:40Z):** 獨立 subagent 逐項核對 results/ 的 CSV,找到 5 項不符與 4 項小問題，全部已修正:K10 test100 cosine 註明用哪個偏差方向;K10 fade 的說法(低通 / shelf 也有很小但 CI 不含 0 的 fade2 變化);K15 包絡 SD 的 CI;K7 可計算的 logistic 組數(21 / 28);K14 的 hf4k CI 上界與 DDPO 的說明;K15 crest 耦合比例;綜合段 fade / 包絡的措辭。VAE sha256 與 tile 差值它無法核對(只在實驗室 log 中)。
- **尚未驗證的項目:**
  - K14 不篩選版是事後加入的(D10),它推翻了第一版的「hf4k 領先」。

## 偏離紀錄

見 `ANALYSIS_PREREG.md` §11 的 D1–D10。D9 是事後加入的次要偏差方向(K10);D10 是 K11–K16 的事後探索性分析、test100 標示與資源規則變更。
