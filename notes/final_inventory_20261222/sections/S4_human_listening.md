# S4 真人盲聽結果（P7_HUMAN）

出處前綴：`D/` = `final_project/deliverables_20261221/`；`PROT` = `D/BLIND_LISTENING_PROTOCOL.md`；`HAND` = `D/pair1_work/HANDOFF_PAIR1_20261221.md`；`RPT_PAIR` = `D/human_eval_report/REPORT.md`；`RPT_PICK` = `D/human_eval_report_pick/pick1-20261221/REPORT.md`。

## 0. 一句話結論（PRELIMINARY）

**截至報告檔時間（pair1 與 pick1 報告均產生於 2026-12-21T14:00Z，早於 16:00Z；`RPT_PAIR:5`、`RPT_PICK:5`），沒有任何一版問卷有可用於推論的真人結果。** 唯一有分析數字的是 pair1：1 位聽者、12 題，S1 三個比較對各 4 題，全部 n.s. 且無 CI（`RPT_PAIR:40-48`）。因此真人偏好不能用來支持或否定「DiffusionNFT 聽感比 Base 差」，報告中此問題只能引用自動指標與研究端的聽感觀察，不能引用本章。
晚於 14:00Z 的狀態只有 handoff 的文字（15:06Z 時 pick1 真人完成 1、進行中 2；`PROT:181`），**沒有對應的分析報告**，pick2 沒有任何報告檔（`D/human_eval_report_pick/` 只有 pick1-20261221）。

## 1. 時間線與狀態總表

| 版本 | 上線（UTC） | 設計 | 有效受試者 / 有效作答 | 資料狀態 | 標示 |
|---|---|---|---|---|---|
| web2-20261220 | 2026-12-20（分段 6 組、完整 12 組，每組 5 段） | 5 模型 | 0 份完成；1 份真人作答中（3/6 組，12/20 13:37Z 後沒動） | 停用，保留不分析 | NO DATA |
| web3-20261220 | 2026-12-20T13:45:59Z | 3 模型 × 12 組 | 0 份完成（截至 12/21 09:11Z） | 未凍結 | PENDING |
| pair1-20261221 | 2026-12-21T10:01:28Z | 配對 A/B，S1–S4 | 1 位聽者 / 1 session / 12 題 | 未凍結；13:06Z 起停收新輪 | PRELIMINARY |
| pick1-20261221 | 2026-12-21T13:06:33Z | K=4 選最喜歡 | 報告：0 位 / 0 題；15:06Z handoff：完成 1、進行中 2（無分析） | 未凍結 | PENDING |
| pick2-20261221 | 2026-12-21T15:06:57Z | K=5 選最喜歡 | 未查到（無報告、無數字） | 未凍結 | PENDING |
| offline20-20261221 | 2026-12-21（離線 zip） | 20 題 × 3 段 | 未查到（答案檔為私有，未開啟） | 無凍結紀錄 | PENDING |

出處：web2/web3 `PROT:42-86`、`HAND:5`；pair1 `PROT:88-108`、`HAND:69-71`；pick1 `PROT:146-167`（部署行）、`HAND:89-95`；pick2 `PROT:169-181`、`HAND:102-105`；offline `PROT:183-191`、`HAND:106`。
資料凍結：全部都沒有凍結紀錄；protocol 規定正式分析要加 `--final` 並寫明凍結時間與 SHA-256，凍結前一律是暫時性結果（`PROT:252`、`RPT_PAIR:3`）。

## 2. 各版設計

共同刺激（`PROT:5-25`）：prompt 取自 D100 dev 集（MusicCaps），12 個，用固定 seed 抽樣、6 個曲風層各 2 個；每段 10.000 s；響度 −19.5 LUFS、true peak ≤ −1 dBTP，無濾波；線上為 256 kbps MP3；匿名 8 碼檔名，對照表只在私有資料夾（本章不引用）。同一 prompt 下各方法使用同一 generation seed。

- **web2（5 模型）**：Base、DDPO β=.04、Original NFT、NFT fixed c=1、Adaptive Reference PI；每段四項評分 1–5（音質、音樂性、符合描述、整體喜好）加每組最喜歡／最不喜歡各一；分段版每人 6 組（A/B 集，伺服器依代號分配）（`PROT:27-62`）。
- **web3（3 模型）**：同批 MP3 只留 Base、DDPO β=.04、Original NFT；每人做全部 12 組、約 20–25 分鐘；改版因組員指出報告只比較三個方法（`PROT:64-86`）。分析計畫：每位聽者對 Base 的 Wilcoxon，Holm 校正（每項評分 2 個比較、四項共 8 個）（`PROT:236-248`）。納入條件：完成、評完 ≥90% 被分配音檔、同代號只算最早一份（`PROT:240-244`）。
- **pair1（A/B）**：一輪 = 一個研究組的一個 block、12 題，每題 A／平手／B 五問（整體偏好 ov 為主要，其餘探索性）；每段至少聽 6 秒。S1 = Base/DDPO/NFT 原版（3 對）；S2 = NFT c=1 對 Base 與對 NFT 原版；S3 = ACE-Step v1 Base/NFT 原版/NFT c=1（s42 r200）；S4 = Rubric-paper-like 近似（125u，5070 Ti，非論文重現）對同卡 Base 與 NFT 125u 對照（`PROT:88-108`、`RPT_PAIR:88-104`）。偏好分數 =（x 勝 + 0.5×平手）/n，0.5 = 無差別（`RPT_PAIR:27`）。
- **pick1（K=4）**：Base、DDPO β=.04（Expr4 formal u200）、DiffusionNFT 原版（Expr4 formal u200）、Rubric-paper-like 近似（125u，5070 Ti 生成）；每題 4 段（A–D）只問最喜歡的一段，必選；一輪 5 題；機會水準 1/4（`RPT_PICK:5,40-48`、`PROT:146-160`）。12 個 prompt、12 個 block，每 prompt 恰出現在 5 個 block（`PROT:146-160`）。
- **pick2（K=5）**：在 pick1 四模型加上 Phase 3 R1 EMA u50（mean z_M3/z_AB，5090，12 個公開 prompt，同 seed）；機會水準 1/5；`too_fast` 門檻 150 秒；pick1/pick2 分開分析不合併（`PROT:169-181`）。
- **offline20（3 模型）**：Base、DDPO β=.04、NFT 原版；12 個網站 prompt 加 8 個新 prompt；回傳 20 個數字（1–3）；機會水準 1/3；同一份 zip 給所有人（`PROT:183-191`）。

## 3. 納入／排除規則

- 一般（`PROT:219-222,231-235`）：排除測試資料（代號 `TEST-` 開頭或 `?test=1`，`is_test=1`）；`too_fast`（web 版原為短於 3 秒 × 段數）與 `heard_exceeds_elapsed`（聽的總秒數超過經過時間 5 秒以上）預設排除，`no_server_start` 只記錄；同代號只算最早一份。
- pair1（A1，`PROT:112-119`）：`too_fast` = 伺服器開始到提交短於 2×6 秒×12 題 = 144 秒；`--include-flagged` 為敏感度分析；每位聽者每研究組另做只用第一輪的敏感度分析。報告門檻：研究組 ≥20 位納入聽者且每對 ≥60 題 → SAMPLE_MET，否則 PRELIMINARY（`RPT_PAIR:9`）。Holm 的家族、旗標顯示與 CI 規則見 A3（`PROT:138-145`）；納入聽者 <5 位不顯示 CI。
- pick1（`PROT:146-160`、`RPT_PICK:9-10`）：`too_fast` = 4×6×5 = 120 秒；門檻 ≥30 位納入聽者且 ≥150 題才 SAMPLE_MET；之前一律 PRELIMINARY。
- 實際排除數：pair1 與 pick1 在 14:00Z 都是 0 個測試被略過、0 個 too_fast、0 個 heard_exceeds_elapsed（`RPT_PAIR:161-172` 的排除表、`RPT_PICK:9`）。測試 session 在後台是另計：pair1 共 5 個 session，1 個真人完成、4 個測試完成（`RPT_PAIR:152-159`）；pick1 為 1 個進行中、6 個測試完成（`RPT_PICK:33-38`）。（測試 session 已在後台狀態表另列，不計入納入數。）

## 4. 結果

### 4.1 pair1 S1（唯一有數字的一組；PRELIMINARY，1 位聽者）

快照時間 2026-12-21T14:00:23Z（`RPT_PAIR:5`）。聽者 1 人、session 1、12 題，每個配對 4 題；聽者 CI、交叉 CI 皆 n/a（<5 位聽者）（`RPT_PAIR:40-48`）。

| x vs y | n | x勝 / 平手 / y勝 | 偏好分數 | 淨偏好 | 聽者 Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|
| DDPO β=.04 vs Base | 4 | 2 / 1 / 1 | 0.62 | +0.25 | 1.000 | 1.000 |
| NFT 原版 vs Base | 4 | 3 / 0 / 1 | 0.75 | +0.50 | 1.000 | 1.000 |
| NFT 原版 vs DDPO | 4 | 3 / 0 / 1 | 0.75 | +0.50 | 1.000 | 1.000 |

出處 `RPT_PAIR:46-48`（效果量 `:54-56`）。次要問題（音質、音樂性、符合描述、噪音與瑕疵）每格也只有 4 題，例如 DDPO vs Base 的音質與符合描述都是 4 題全平手；NFT 原版對 DDPO 的「符合描述」為 1 勝 / 0 平 / 3 敗（偏好分數 0.25）（`RPT_PAIR:62-78`）。Bradley–Terry–Davidson（ov）對 Base 的預期偏好分數：DDPO 0.59、NFT 原版 0.78，均無 CI（`RPT_PAIR:82-86`）。
解讀：每格只有 4 題、1 位聽者，p 值全為 1.000；**不能據此說 NFT 比 Base 好，也不能說比 Base 差**。唯一的真人作答時長約 798 秒（`RPT_PAIR:183`），比預估的 8–10 分鐘長（`PROT:125`）。

S2、S3、S4：納入資料 0（`RPT_PAIR:88-104`），沒有真人結果（包含 ACE-Step v1 與 Rubric）。S5（reward-hacking 組）從未部署（`PROT:136`）。

### 4.2 真人對照 RM（探索性，不可當結論）

報告含 M3/CLAP/KL-PaSST 的 ΔRM 與真人 unit 分數的一致性表（`RPT_PAIR:106-146`），但因 S1 只有 1 位聽者、每格 4 個 unit，真人方向全部是「不確定」，旗標為 pending 或「–」。例：S1 NFT 原版 vs Base，M3 ΔRM 為 +0.86（10/2 個 prompt 偏 NFT），CLAP 為 −0.184、KL-PaSST（反向）為 −0.483，與真人 0.75 並列，只有 4 個 unit（`RPT_PAIR:117-119`）。這與 reward hacking 敘事（M3 升、其他指標降）方向相同，但真人端無統計力，**不能當真人佐證**。S3、S4 的 ΔRM 列真人欄位全為「沒有資料」（`RPT_PAIR:129-146`）。

### 4.3 pick1（K=4）

報告納入分析的 session 為 0，所以不計算任何統計、不畫圖，各模型被選比例 **未查到（尚無）**（`RPT_PICK:12-14,31`）。納入聽者 0（門檻 30）、納入題數 0（門檻 150）→ PRELIMINARY（`RPT_PICK:31`）。報告後的狀態只見於 handoff：部署 pick2 當下 pick1 真人完成 1、進行中 2（`PROT:181`）。

### 4.4 pick2（K=5）與 offline20

沒有報告檔、沒有任何選擇率：**未查到**。含 Phase 3 R1 的真人結果還沒有。

### 4.5 web2 / web3

web2 唯一真人作答未完成（3/6 組），不提供續答、不納入 pair1 分析（`PROT:123`）；web3 在 12/21 09:11Z 為 0 份完成（`HAND:5`）。早期 `final_project/notes/listening_setup.md` 是未上線的 pilot（「還沒公開」，`final_project/notes/listening_setup.md:3`），不產生資料，也不引用。

## 5. 哪些模型還沒有真人結果

- 完全沒有（任何版本都 0）：DiffusionNFT + Rubric 近似、Phase 3 R1 EMA u50（pick2 才首次出現）、ACE-Step v1 系列（S3 0 題）、NFT c=1（S2 0 題）、Adaptive Reference PI（只在 web2 設計，無完成作答）、Temporal reward（30 秒、不同 backbone、prompt 來自凍結集，從未納入；`PROT:97`）、Phase 3 R0/R2（使用者規定正式 TEST 集保密，不上網站；`PROT:124`、`PROT:169-173`）、v1 DDPO（未部署，`PROT:97`）。
- 只有 1 位聽者的初步數字：Base、DDPO、NFT 原版（pair1 S1，每對 4 題）。

## 6. 限制

1. 樣本：目前最多 1 位聽者；SAMPLE_MET 門檻 pair1 為 ≥20 位且每對 ≥60 題，pick 為 ≥30 位且 ≥150 題（`RPT_PAIR:9`、`RPT_PICK:10`）。
2. 版本不可合併：web2（5 段）、web3（3 段）、pair1（A/B）、pick1（K=4）、pick2（K=5）、offline20 的選項數與機會水準不同（`PROT:78`、`PROT:176`、`PROT:189`）。
3. R1 ≈ Base：審查實測 R1 與 Base 差值中位數約 −32 dB，12 個 prompt 中 11 個相關 ≥0.999，兩者會互相分票，因此 DDPO/NFT/Rubric 對 Base 的主要結果以 pick1 為準；另預先登記 Base+R1 合併分析（A4 更正：其他模型的被選比例 − 合併組被選比例 ÷ 2）與排除 pick1 回頭者的敏感度分析（`PROT:177-179`）。
4. 可能破盲的線索：NFT 原版與 Rubric 近似結尾 1 秒仍有聲音（NFT 7/12、Rubric 10/12），其他方法多半淡出；S3 整組響度 −22.5 LUFS，比其他組小約 3 dB；Rubric 在 5070 Ti 生成（`PROT:104`、`PROT:167`、`PROT:254-258`）。
5. 兩個近乎相同的配對（S1 DDPO vs Base 平均相關 .93、S2 c=1 vs Base .90）預期多數選「差不多」，解讀為「聽不出差別」，不算失敗（`PROT:104`、`PROT:118`）。
6. 10 秒片段、12 個固定公開 prompt（dev 集，不是正式保留集）、無注意力檢查、聆聽時間為客戶端回報（`PROT:260-261`）。離線版另無聆聽時間記錄、題序與位置對所有人相同（`PROT:191`）。
7. 授權：M3 權重授權欄位仍為 NOT_ACCEPTED，使用者轉述課程內與課程外分享皆「已同意」（`PROT:282-283`）；網站不散布 M3 權重或分數。
8. 分析者看過 1 份 S1 摘要後才補 A3 規則（旗標與顯示規則，不依方向）（`PROT:138-145`）。

## 7. 查不到的項目

- pick1 於 14:00Z 之後的真人納入數與各模型被選比例；pick2 全部；offline20 的回覆人數與選擇率；web3 完成份數（12/21 09:11Z 之後）；pair1 於 14:00Z 之後的新作答。
- 原因：沒有 14:00Z 之後的報告檔；私有答案/快照檔依任務規定未開啟；也不連網查線上資料庫。
- 引用本章前建議由持有平台的對話在凍結後重新執行 `update_human_eval.py` 並更新時間戳。
