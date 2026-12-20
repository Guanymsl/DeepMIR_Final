## 附錄 A:組員盲聽疑問說明(「有幾段音樂非常相似」)

> 本附錄不寫任何匿名音檔代號，也不寫可以在題組中認出某個方法的聽感線索。原因：組員也可能是受試者，而且這個 branch 公開可見。完整音訊診斷(含方法名稱與逐組數字)放在研究者專用附錄，盲聽收集結束後再分享。

**1. 原本五個模型分別是什麼?**
- ACE-Step 1.5 Base(未微調)。
- DDPO β=.04(原始 Expr4,s42,200 次更新)。
- Original NFT(原始 Expr4 的 DiffusionNFT,s42,200 次更新)。
- NFT fixed reference c=1(s42,第 200 輪)。
- Adaptive Reference PI(δ = 1.2e-3,s42,第 200 輪)。

同一個 prompt 下，五個模型用同一個 generation seed,全部在 RTX 5090 上生成(CFG 1,50 步，每段 10 秒)，響度對齊到 −19.5 LUFS。

**2. Base 與 Adaptive PI 高度相似的稽核結果。**
- (只和舊版五方法題組有關，新版不含 Adaptive PI)12 組裡有 9 組最相似的一對是 Base 與 Adaptive PI,waveform correlation .995–.999。
- 兩者的差異大約和「同一個 Base 換一張 GPU 生成」一樣大。
- D100 客觀指標也一致:Adaptive PI s42 相對 Base 的變化是所有 NFT 設定中最小的(ΔFAD +.028、ΔM3 +.032)。詳見第 25 章。

**3. 已排除的問題。**
- 檔案重複：60 個 sha256 全部不同。
- 對照表錯誤：指紋鏈 60/60 一致，組別歸屬 0 錯。
- 長度、格式、padding:全部 10.000 s,沒有補零、裁切或 fade。
- checkpoint 誤載：五個 checkpoint sha256 互不相同，都等於各自的 `state.pt`。
- LoRA 沒有載入：sha 與生成時登記的一致,‖BA‖ = 1.41,不是 0。
- GPU 隨機性：同一張 GPU 重複生成逐位元組相同。

**4. 相似的真正原因確定了嗎?**
- **還沒有。** 可以確定的是：這是那個 checkpoint 的真實輸出，不是載入或處理錯誤。
- 「控制器在第 159–168 輪把 c 推到上限 10,把模型拉回起點」只是一個假說。Adaptive PI 與 fixed c=1 的權重大小和 drift 相近，輸出卻差很多，這個假說解釋不了。
- 另外，同樣設定的 s43、s44 都明顯離開了 Base(ΔM3 約 +.47),所以這不是 Adaptive Reference 的一般性質。

**5. 尾段音訊的差異。**
- 稽核檢查了各方法的尾段音量與長度。所有檔案都是完整的 10.000 秒，沒有補零、裁切或編碼錯誤；各方法之間觀察到的差異都是模型的真實輸出。
- 逐方法的尾段結果涉及可辨識的聽感特徵，放在研究者專用附錄，盲聽收集結束後公開。正式盲聽每組只有三段，公開這類特徵等於告訴受試者怎麼認出某個方法。

**6. 為什麼正式課堂盲聽改回 Base、DDPO、Original NFT 三組?**
- 團隊決定(2026-12-20 晚)：期末報告要比較的是 baseline、DDPO、DiffusionNFT 三個方法。每組 5 段讓問卷太長，現在約 20–25 分鐘。
- 新版 `web3-20261220` 自 2026-12-20T13:45:59Z 起使用：
  - 沿用同一批 MP3,沒有重新生成或挑選音訊；
  - 每人做全部 12 組；
  - 評分項目、最喜歡／最不喜歡、3 秒聆聽門檻、亂數順序都不變。
- 舊版(5 段)已開始的作答另外分析，不和新版合併。
- 盲聽結果目前是 **PENDING**,尚無完成的正式作答。凍結前不看模型層級的結果。

**7. 這不代表停止 Fixed Reference 與 Adaptive Reference 的研究。**
- 盲聽只是評估方式之一。Fixed／Adaptive Reference 仍用 D100 客觀指標(CLAP、FAD、KL-PaSST、M3)與預註冊的品質門檻評估。
- Adaptive Reference dual(multiplicative)s43/s44 與 proportional s43 已完成，proportional s44 正在 GPU 上跑(見第 17 章與附錄 B)。
- Fixed reference c=1、c=3 的結果見第 16 章，Adaptive Reference 見第 17、18 章。
