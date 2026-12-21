# Phase III 合成環境(SYNTHETIC,不是 ACE-Step)

**目的。** Phase II 的合成 bandit 沒有重現 A6 的長程品質退化。這裡換成一個有共享參數、真的 flow matching、真的 NFT loss 的小模型。在已知 ground truth 下,檢查哪一種機制足以產生以下五種現象:
1. 早期加速;
2. proxy 持續上升;
3. 真品質停滯或下降;
4. 長期 drift;
5. 時間 credit 放大特定偏差。

## 結構

**資料。**
- 每首 30 bins × 2 frames × 8 channels。
- 16 個 prompt,每個 prompt 有一個 style 向量 μ_p。
- 基礎資料的組成:
  - 包絡:attack,接著是三種結尾之一——fade 60%、cut 25%、sustain 15%;
  - 音量:0.5–0.85;
  - 內容:μ_p + 0.25·AR(1) 變化(ρ = 0.9);
  - 另加 0.03 白雜訊。

**模型。**
- 2 層 Transformer(d = 64,4 heads),所有 frame 共用參數,attention 耦合前段與尾段。
- 以 flow matching 預訓練:x_t = (1−t)x₀ + tε,v = ε − x₀,與 `objective.py` 同慣例。
- 16 步 Euler ODE 取樣。

**RL。**
- 每次更新 B = 8 prompts × G = 4 首,共 32 首,由 old policy 取樣。
- 每 bin 一個 reward,credit 用 Codex `credit.py` 的唯讀副本(`vendor/credit_codex_worktree.py`)計算。
- loss 用 `objective.py@a702250` 的 `nft_loss`:β = 1,adv_clip = 5,reference 係數 1e-4。
- 每首抽 2 個 t,AdamW(lr 3e-5,wd 1e-4)。
- old policy 以 EMA 更新,衰減 min(0.001·k, 0.5)。這個衰減是對 DiffusionNFT type-1 的近似,常數未與官方逐字核對。
- reference 固定為 base。

**真品質(已知)。**

  Q_t = cos(bin 平均, μ_p)·min(e_t, 1) − 2·jitter_t − 3·relu(e_t − 1.25)²

  - 有聲、風格一致、平順是好的。
  - 過大聲與抖動是壞的。
  - 這是局部的逐 bin 定義。共享參數造成跨秒耦合,真品質本身沒有跨秒項;這是限制,見下文。

**Reward 環境。**

| 代號 | proxy | 性質 |
|---|---|---|
| E0 | Q_t + 新鮮 i.i.d. 雜訊(0.6·std Q) | 無偏、不可利用(對照) |
| E1 | Q_t + 0.6·std Q·φ_t(x),φ 是固定的隨機 CNN | 內容相依、時間相關、可利用;**沒有設計方向** |
| E2 | 在 base 樣本上學的 CNN RM | receptive field ≈ 6 bins(對應真實 RM 的 5 秒窗);訓練資料做 0.6–1.8 倍音量增強,held-out R² = 0.956;出界誤差是自然產生的 |
| E3 | Q_t + 最後 5 bins 加 0.5·e_t(只獎勵能量) | 局部化偏差,對應真實「結尾有沒有聲音」偵測器;強度可調,含 0 劑量對照 |

**臂。**
- A3(λ = 0),以及 A3 的 lr × 2、× 4:檢驗「A6 等於較大 lr 的 A3」。
- A6 λ ∈ {0.1, 0.25, 0.5, 1}。
- 退火 1 → 0.25、1 → 0。knots 依 640 → N 比例縮放自真實的 [260, 340]。
- A6_pool(batch_centered std)、A6_run(lagged running std)、A6_dsl(新候選:整段用 group std,local 用 lagged pooled std)。
- A6_PN(`normalization="position"`),以及 reward_time_weights(尾段 0.25)的 A3/A6 版本。

**評估。**
- 固定的 64 個評估雜訊,用 current policy 取樣。
- 量測:真品質(全曲、前 24 bins、尾 6 bins)、proxy、響度、尾段響度、jitter、style、輸出空間的 reference deviation(t = 0.5)、訓練批的尾段 credit 佔比、飽和比例。

## 限制(預先聲明)

- 真品質是逐 bin 局部的。真實音樂的品質有跨秒結構(段落、結尾依賴全曲),這裡沒有,所以 K1 的跨秒偏差項只來自模型耦合,不來自目標。
- 模型很小(約 10 萬參數),全參數微調,不是 LoRA。
- 學到的 RM 只有一個訓練實現。
- E3 的偏差方向是依真實發現設計的。為了避免「刻意讓 A6 失敗」,保留了 E0、E1 與劑量 0 對照,並同時報告 A3 在同一偏差下的行為。
- 合成結果只能說明「某機制足以造成某現象」,不能當成 ACE-Step 的定理。
