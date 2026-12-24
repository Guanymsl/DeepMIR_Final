# REVIEW R1:數學、規格、參考實作(獨立審查,2026-12-23)

**結論:12 個 finding(1 blocker,其前提待查原始碼;4 major;7 minor)。數學 PASS,`lora_gate.py` 切換邏輯 PASS,但整合到 stock sampler 前要先解決 F1。**

審查者沒有參與撰寫。沒有連遠端、沒有跑真模型。未修改任何被審查的檔案。

| 面向 | 結論 |
|---|---|
| 1 數學 | PASS(30 格重算吻合;T2 與 `objective.py` 一致) |
| 2 預測與規則 | 4 個 major、4 個 minor |
| 3 規格 vs 程式 | 1 個 blocker(前提待查)、1 個 minor;時間格與 reference penalty 相符;stock sampler 內部部分無法查證 |
| 4 `lora_gate.py` | 切換/復原/取整正確;測試有缺口(F11、F12) |

## 1. 數學

### 1.1 T4 與 §2.4 的表
推導:$t_c$ 處偏移 $-(1-t_c)\delta$,經 ODE 線性傳播因子 $s/\sigma_{t_c}$ 收縮,得 $\phi=1-q/\sqrt{1+q^2}$。正確。

程式 `reviews/r1_recompute.py`:(A) 對保留比例積分;(B) 直接積分帶 gate 的線性 ODE $\dot\delta=a(t)\delta+e(t)\mathbf 1[t\le t_c]$;(C) 同一 ODE 用 sampler 的 50 步 Euler。每格為「重算值(重算 − 規格)」;A 與 B 的差在所有格 < 1e-12。

| s² | tilt .4 | tilt .6 | tilt .8 | NFT .4 | NFT .6 | NFT .8 |
|---|---|---|---|---|---|---|
| 0.3 | .3652 (−.0048) | .6570 (−.0030) | .8643 (+.0043) | .1878 (−.0022) | .4473 (−.0027) | .7239 (+.0039) |
| 1 | .1679 (−.0021) | .4453 (−.0047) | .7575 (−.0025) | .0730 (+.0030) | .2730 (+.0030) | .6072 (−.0028) |
| 3 | .0667 (−.0033) | .2441 (+.0041) | .6026 (+.0026) | .0248 (−.0052) | .1335 (+.0035) | .4600 (.0000) |
| 4.5 | .0460 (−.0040) | .1835 (+.0035) | .5315 (+.0015) | .0162 (−.0038) | .0961 (−.0039) | .3974 (−.0026) |
| 10 | .0215 (+.0015) | .0965 (−.0035) | .3798 (−.0002) | .0069 (−.0031) | .0464 (−.0036) | .2718 (+.0018) |

最大差 .0052,都是捨入。唯一末位不同:s²=3、NFT .4 是 .0248,應寫 .02 而非 .03(不影響任何判定)。50 步 Euler 與表最大差 .011,離散化不改結論。

### 1.2 T2 與 `temporal_nft/tnft/objective.py`(手推)
相符:$d^\pm\to t\,a_t$,$t^2/(t a_t)\cdot\mathrm{Cov}(A,u|x_t)$ 給 $e=-\mathrm{Cov}(A,x_0|x_t)/(c_{\rm ref}a_t)$;`adv_clip/beta` 與 $(2w-1)=A/$adv_clip 相消。成立條件:穩態 $v_{old}=v_\theta$、on-policy、高維、advantage 未截斷(G=4 時 $|A|\le\sqrt3<5$,恆成立)。組內標準化只多一個與 $t$ 無關的常數。「$t=.92$ 是 $t=.14$ 的約 7 倍」重算為 6.96。

## 2. Findings

### F1 [blocker,前提未驗證] Cross-attention KV cache 可能讓 gate 失效
- 位置:`gpu/lora_gate.py:85-92`;GPU_SPEC §2.1、§2.2(L31、L53–56)、§4(L110)。
- 已確認:stock sampler 以 `use_cache=True` 呼叫(`expr4/ext/docs/CFG_PATH.md:47`);LoRA 掛在 cross-attention 的 k_proj/v_proj(`gcca_experiment/outputs/metrics/diagnostics/learning.json` 有 `cross_attn.k_proj`);decoder 介面收 transformers 的 `EncoderDecoderCache`(`tnft/generator.py` 的 `velocity()`)。該類別的標準用法是 cross K/V 只算第一次,之後重用(transformers 4.56.1 的 `BartAttention` 即如此)。
- 未驗證:ACE-Step 自己的 attention 是否這樣用、cache 是否跨步共用。該原始碼不在本機。
- 失敗情境:若是,k=0 的開關狀態決定 50 步的 cross-attention K/V。low* 全程用 Base 的 K/V;high06 的「關閉」步仍帶 LoRA 的 K/V。偏差方向正好偏向 H1 成立。E1 的 rollout 用快取而 loss 不用(`use_cache=False`),兩者策略不一致。
- S1–S3 抓不到(全開/全關時 cache 都一致)。假 decoder 模擬(`reviews/r1_extra_gate.py`):S1/S2 差 0、`check_generation` 通過,但保留比例 low06 .16(正確 .59)、high06 .80(正確 .42)。數值只示意,不代表真模型大小。
- 修法:先在叢集讀 `modeling_acestep_v15_base.py` 的 attention。若有快取,開關翻轉時清掉 cross cache(含 `is_updated`)或整段停用快取。不論結果,新增 S5:在翻轉後的步(如 low06 的 k=20 與 k=30)把 stock 的速度與同一 $x_t$、fresh cache 的 `velocity()` 比對。

### F2 [major] $t_c$ 選法與凍結的 P4 衝突
- 位置:GPU_SPEC L112–114。
- 規則取「最大」的合格 $t_c$,會偏向 0.8。用理論自己的表,變暗模態 s²=4.5 對 M3 模態 s²=1 的比值:$t_c$=.4 → .27/.22,.6 → .41/.35,**.8 → .70/.65**(tilt/NFT)。
- 失敗情境:選到 0.8 時,理論完全正確也會落在 P4 的 0.2–0.5 之外,並壓在 0.7 的否證/補 seed 門檻上。
- 修法:$t_c$ 上限定為 0.6,或在看 G2 資料之前就寫好各 $t_c$ 的 P4 區間。

### F3 [major] USEFUL 沒有劑量對照
- 位置:GPU_SPEC §2.5(L81)、§2.1 條件表。
- 失敗情境:任何單純縮小 LoRA 效果的操作(LoRA 乘 0.6、提早停)都會讓 ΔFAD 與 ΔM3 一起下降並可能通過,於是把「少做一點」寫成「noise-level 緩解」。(b) 的第一支不與 full 比較,full 自己若 ΔFAD 上界 ≤ .5 也會是 USEFUL。
- 修法:加 2–3 個全步數 LoRA scale 的條件(如 0.5、0.75),或用既有 r050–r150 checkpoint 的軌跡,在相同 ΔM3 下比 ΔFAD 與變暗。gate 必須優於這條線。

### F4 [major] E1 同時改了訓練密度,LOW 與 HIGH 也不對等
- 位置:GPU_SPEC L110–111;`expr4/train.py:347-350`(50 格中不重複抽 4 格)。
- 失敗情境:$t_c$=.8 時 LOW 有 40 步可抽、HIGH 只有 10 步,仍各抽 4 個。每個有效步的訓練量是對照的 1.25 倍與 5 倍。斜率差可能來自推得多遠,而不是 noise level。
- 修法:報告在相同 ΔM3 下的比較(用 r050–r200 軌跡),並把每步密度寫進限制;或按步數比例抽樣。

### F5 [major] E1 / P7 / P8 的比值沒有分母保護
- 位置:GPU_SPEC L104–105、L113。§2.3 的分母規則只適用 $\rho$。
- 失敗情境:LOW 的 ΔM3 ≈ 0.05 時斜率比可為任意值甚至變號,P4 仍會被判成立或否證。Δs_h ≤ 0 時 P7/P8 也沒有定義。
- 修法:ΔM3(或 Δs_h)的 CI 下界 ≤ 0 或點估計 < 0.2 時判「無法檢定」;斜率比要附 prompt 配對 bootstrap CI。

### F6 [minor] H1 通過不支持模態變異理論,且有未命名區間
- 位置:L74。NFT 欄每一列的 $\rho$(low06) 都 ≤ .45,任何 s² 都預測通過;已知的「漂移 84–88% 在 t=.92」本身就幾乎蘊含它。它能排除的是平均分佈的 null(s²=1 時約 .61)。介於「成立」與「否證」的結果沒有名稱。
- 修法:結論限於「變暗主要由高噪音步產生」;中間情況寫「不確定」。

### F7 [minor] H2 判準過寬、H3 只看點估計
- 位置:L75–76。同一批 prompt 的配對資料用「CI 不重疊」,真的反序也常判不出來;應用配對差的 CI。H3 落在 [0.7,1.3] 不能證明處於小位移區(可能互相抵消),也要報 CI。

### F8 [minor] G2 不能支撐 E1 需要的 HIGH 預測
- 位置:L41、L113。G2 只量 high06;若 $t_c$ 選 .4 或 .8,「由 G2 數字算出的」HIGH 區間缺資料。修法:加 high04/high08,或限定 $t_c$=.6。另外選 $t_c$ 的三個 checkpoint 有兩個是 $c_{ref}=10^{-4}$,E1 用 0.3,應要求 `W29_CTL_s42` 本身滿足條件。

### F9 [minor] P7 / P8 的否證不完整
- 位置:L104–105。P7 宣稱涵蓋五個特徵,只有 centroid 有否證條件;P8 沒有否證條件,而 M3 已知比值約 1.0–1.6,0.5–3 倍很難不中。修法:其他特徵標為描述性;P8 補上否證線。

### F10 [minor] S1/S2 沒有「不掛 hook 重跑兩次」的基準
- 位置:L53–54。專案 smoke 設定註明兩次完整生成的波形差只記錄、不作門檻(kernel 非決定性);5070 Ti 上是否逐位元一致未驗證。
- 失敗情境:S1 不為 0 時無法分辨是 gate 的錯或 kernel。修法:加 no-hook 對 no-hook;S1/S2 門檻設為不大於它。

### F11 [minor] E1 沒有現成的 timestep 限制,規格未列為新程式
- 位置:L110;`expr4/ext/train_variant.py:165, 599-606` 的 `timestep_sampling` 只有 `uniform | stratified`。
- 失敗情境:只掛 gate、未改抽樣時,抽到被關閉的步:目前速度沒有梯度,`backward()` 直接報錯(會大聲失敗,不會默默算錯)。修法:列為待寫程式,並同步更新 timestep 紀錄的檢查。

### F12 [minor] `test_lora_gate.py` 沒測到最重要的主張
- 測試 PASS,但 gate 中段輸出只檢查「與 full、base 不同」,沒有對獨立的逐段切換參考值;也沒有 KV cache、`inference_mode`、生成中途例外的情境。因此 F1 類錯誤會通過。
- 我補測:無 cache 時 low04/06/08、high06 與獨立參考值差 0;`inference_mode` 可切換;例外後 adapter 開啟、requires_grad 復原、hook 移除。

## 3. 規格 vs 程式逐項
| 項目 | 結果 |
|---|---|
| 時間格 $t_k=1-k/50$、shift 1、Euler | 相符(METHODS.md §2、`time_grid`、CFG_PATH.md) |
| CFG 1 每步一次 decoder 呼叫 | 相符(CFG_PATH.md;`dit_expect` 也在檢查) |
| `timestep` 為 keyword、尺度 0–1、decoder dtype | 訓練的 `velocity()` 已確認;stock sampler 內**無法查證**(原始碼不在本機)。若不符,gate 會報錯而非算錯 |
| LoRA 開關 | `lora_toggles()` 相符;真 PEFT 行為**無法查證**(本機未安裝) |
| NFT timestep 抽樣 | 50 格均勻、不重複、每首 4 個,相符 |
| reference penalty | 只在抽到的同一個 $t$ 計算;用 `reference_state`(B=0),不是 `adapters_disabled()`,所以 gate 開著也不會破壞它 |
| 存 latent | `last_clean` 存在(float32 CPU),可行 |

## 4. `lora_gate.py` 其餘檢查
- bf16 取整誤差最大 .094 步,容許 .25、判界 .5:安全。
- 同一批混合開/關的 timestep 會報錯:正確。訓練時每次只有一個 $t$,不受影響。
- `generate_one` 重試時需另外呼叫 `gate.reset()`,否則 `check_generation` 報錯(大聲失敗)。

## 5. 風格(說不出會怎麼壞)
- docstring 寫 `t <= 0.XX`,實際是 XX/10(low06 → 0.6)。
- gate 作用中會蓋過 `adapters_disabled()`;目前 E1 的 loss 路徑沒用到,建議在 docstring 註明。
- k=50(t=0)會被接受。
- §2.4 s²=3、NFT .4 的 .03 應為 .02。
- THEORY 寫 V3 誤差「1–2%」,`verify_results.json` 在 t=.38、c=30 是 3.6%(t=.14 為 7–11%)。
- T1「各演算法只差噪音、期望方向相同」與 T2 隨 $t$ 變的溫度不一致,建議限定範圍。

## 6. 驗過與沒驗過
- 驗過:30 格重算(兩種獨立方法 + Euler)、T2/T4 手推、原測試、額外 gate 情境、本機訓練程式。
- 沒驗過:F1 的 ACE-Step 原始碼、真 PEFT、真模型、GPU 決定性、成本估計;`verify_theory.py` 只讀了結果、沒有重跑。
