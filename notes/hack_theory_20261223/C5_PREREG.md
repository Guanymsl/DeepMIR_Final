# C5 預註冊:NFT 在 embedding 空間的位移方向,是不是 Base 內「按 M3 選擇」的方向

日期:2026-12-23(寫於任何 embedding 空間的數字被計算之前)。作者:Claude(盲聽對話)。
只用 CPU、只讀既有的 `_features.npz` 與 `per_clip.csv`,D100,不碰 test100。

## 為什麼做

T1/T5 說:任何實作「reward tilt」的演算法,一階的平均位移是 $\Delta\mathbb E[e]=\mathrm{Cov}_0(e,R)/\tau$,對任何特徵 $e$ 都成立。C1 只看了 5 個手選的頻譜特徵(方向全部同號)。C5 把同一個問題搬到整個 embedding(FAD 用的 VGGish 128 維),並加兩個 C1 沒有的對照:M3 的隨機排列(null),以及 wave 31 的**打亂 reward 的 NFT**(同配方、reward 不帶資訊)。如果打亂 reward 的 NFT 也沿著同一個方向走,那個方向就不是 reward 造成的。

事前已知(會影響我的預期):C1 的 5 個特徵同號;每單位 M3 的 centroid 位移 NFT 是選擇的 1.0–1.6 倍;wave 31 的結論是 REWARD(FAD 損失需要有資訊的 reward),打亂組的位移大小是真 reward 組的 0.51–0.87。**沒看過**:任何 embedding 空間的方向、餘弦、或打亂組的位移方向。

## 定義

- Base 池:`ext/X06_bonpool` 的 base,50 個 prompt × 32 首。$e$ = VGGish 的 10 個 frame 平均(128 維,**主要**)、CLAP audio(512 維)、PaSST logits(527 維)。
- 一階 tilt 方向:$\hat g=\frac1P\sum_p\mathrm{Cov}_k(\mathrm{M3}_{pk},e_{pk})$(prompt 內共變異,ddof 1)。
- 選擇位移(非線性的支撐集內參照,C1 的權重族):$\Delta_{\rm sel}(a)=\frac1P\sum_p\big(\sum_j w_j(a)\,e_{p,(j)}-\bar e_p\big)$,$a$ 取 C1 的配對值 $a^*$(RL 的 M3 超過 best-of-32 時取 $a=\infty$)。
- RL 位移:$\Delta_{\rm RL}=\frac1P\sum_p\big(e(\mathrm{RL}_{p,k0})-e(\mathrm{Base}_{p,k0})\big)$,同 seed 配對,同一批 50 個 prompt;Base 用同卡種的(5090 臂用池的 k = 0;5070 Ti 臂用 `W29_EV_BASE`)。
- 統計量:(i) $c_1=\cos(\hat g,\Delta_{\rm RL})$;(ii) $c_2=\cos(\Delta_{\rm sel},\Delta_{\rm RL})$;(iii) 長度比 $\lVert\Delta_{\rm RL}\rVert/\lVert\Delta_{\rm sel}\rVert$;(iv) $\kappa=\dfrac{\hat g\cdot\Delta_{\rm RL}}{\lVert\hat g\rVert^2}\cdot\dfrac{\mathrm{Var}_w(\mathrm{M3})}{\Delta\mathrm{M3}}$(一階 tilt 時為 1;> 1 表示同樣的 reward 增益下沿 tilt 方向走得比選擇遠)。
- 不確定性:prompt bootstrap 2000 次(同時重抽 $\hat g$ 與 $\Delta$);null = prompt 內隨機排列 M3,1000 次;可靠度 = 隨機對半 200 次的餘弦,Spearman–Brown 修正後報「去衰減」的 $c_1$(只報告,不進判定)。seed 20261223。

## 臂(事前列出)

| 組 | 臂 | 用途 |
|---|---|---|
| A | `P2_Q4_high_weak_s43_u200`、`_s44_`(正式配方,hack 型) | **判定用** |
| A′ | 池的 `nft_u200` k = 0(正式 s42,崩壞型)、`P2_Q4_high_strong_s43/s44_u200`($c_{\rm ref}=1$) | 描述 |
| C | `P2_RSF_base_s42/43/44`(真 reward)對 `SHUF_NFT_s42/43/44`(打亂 reward) | **特異性對照** |
| D | `W29_EV_CTL_s42`、`W29_EV_LAG_s42`、`W29_EV_FOA_s42`($c_{\rm ref}=0.3$ 與兩個改方向的 pilot) | 描述 |
| E | 池的 `ddpo_u200` k = 0 | 描述 |

## 判定(主要空間 = VGGish;統計量 = $c_1$)

- **方向**:A 組兩個 seed 都滿足「$c_1$ 大於 null 的第 97.5 百分位,且 bootstrap 95 % CI 下界 > 0」→ SUPPORTED;兩個 seed 的 $c_1$ 都落在 null 的中央 95 % 內 → NOT_SUPPORTED;其餘 PARTIAL。
- **特異性**(C 組):三個 seed 都有 $c_1(\text{真})>c_1(\text{打亂})$,且打亂組的 $c_1$ 超過 null 第 97.5 百分位的 seed 不多於 1 個 → SPECIFIC;打亂組在 ≥ 2 個 seed 超過 null 第 97.5 百分位 → NOT_SPECIFIC(這個方向至少有一部分不是 reward 造成的);其餘 UNRESOLVED。
- CLAP、PaSST 空間與 $c_2$、長度比、$\kappa$ 只報告,不進判定。

## 範圍聲明

- C 組用的是 wave 31 對照實驗已存的特徵。這是另一個獨立預註冊的分析,**不改變也不延伸 wave 31 自己的判定(REWARD)**;wave 31 的預註冊禁止在看結果後替該對照加指標,所以本分析的結果只能寫成 C5 的結果。
- $\hat g$ 來自 5090 的 Base 池;5070 Ti 的臂假設兩種卡的 Base 分佈相同(只有數值誤差造成的樣本差異)。
- 一個訓練 seed 一個臂;CI 只含 prompt 抽樣。
