# C4 預註冊修正 1(寫於讀取任何 C4 分數之前)

時間:2026-12-23 約 14:25Z。C4 的 job(2516)已在跑 S1,但我還沒有讀過它的任何輸出。

## 錯在哪

`C4_PREREG.md` 與 `c4_sources.py` 把 `ext/P2_Q4_modern_base_s42` 當成 Base 的 D100 評估。它不是:它的 checkpoint 是 `run/checkpoints/round_200/state.pt`,是 modern runtime 的**正式 NFT seed 42**(報告表中的 `nft_1686`,崩壞型:ΔM3 −0.548、centroid 約 620 Hz)。我是在交叉檢查 C1 時發現的(該資料夾的 M3 與 centroid 完全不像 Base)。

## 改成什麼

- Q1 的 Base 改用 **S2 的原檔條件**:X05 探針的 100 首 D100 Base(`X01_cfg_1v7 base`,k = 0,RTX 5090)。已確認前 50 個 prompt 與 X06 池的 Base k = 0 逐位元相同(sha256),生成 seed 與 D100 評估相同。
- 各 head 的標準差(Q1、Q2 的單位)都用這 100 首。
- 已經在評分的那 100 首(實際是 NFT s42)保留,當作第三個 NFT 臂「nft_s42(崩壞型)」**只做描述**,不進判定。Q1 的判定統計量不變(seed 43、44 的平均)。
- 其餘(Q2、Q3、門檻、整體規則)不變。

## 連帶更正

`c1_select_vs_rl.py` 裡的參考性檢查 `pool_k0_vs_d100_base_m3_max_abs_diff`(3.72)比的也是這個資料夾,所以那個數字沒有意義;它不影響 C1 的任何結果或判定。正確的事實是:池的 Base k = 0 就是 D100 的 Base(同 seed、同檔),所以 C1 裡「RL 減 Base k0」是同 seed 配對差。
