# 10 秒正式專題：純器樂(Instrumental-only)規則與合規檢查(v1.1;初稿 23:14,23:47 依獨立審查修正)

**結論:prompt 篩選已完成(train/dev,現行 filter v2);dev 面板 20 題中有 10 題要求人聲，已排除並依固定規則補上 10 題。補題 160 首已生成(job 1502,PASS)並完成評估。20 題器樂 prompt 的 320 首中，PaSST 標記 0 首，CLAP 標記 14 首(4.4%,與校準時約 5% 的誤報率相當);k = 0 的 Baseline 片段中 CLAP 標記 2 / 20。這些標記尚未人工聆聽確認。**

## 1. Prompt 規則(instrumental_filter_v1)
- 程式:v1 為 `code/instrumental_filter_v1.py`,sha256 `bd3c0172c8057faa…`;現行 v2 為 `code/instrumental_filter.py`,sha256 `f9a83b7c…`(見 §5)。全文雜湊見 `data_private/instrumental/dec_*.json` 與 `v2/dec_*.json` 的 code_sha256。這是決定性規則，所有 split 共用同一份程式。
- 判斷：caption 只要有一處「未被否定」的人聲描述，就判為要求人聲並排除。不改寫 prompt。
  - 人聲描述包括:singing / vocals / voice / choir / chant / rap / speech、talking、chatter、narration / 人聲 humming / lyrics / a cappella / yodel / beatbox / scat / falsetto / 喊叫、尖叫、歡呼、笑聲、耳語 / 人聲類效果(talk box、vocoder、auto-tune、vocal chops)。
  - 否定判斷：同一句內，提及前 5 個字內出現 no / without / not / never / none / lack / n't,或 absence of / devoid of / free of / instead of / in place of 這類片語；或提及後接 absent / missing / not present。
  - 因此「no vocals」「without vocals」「instead of vocals」這類否定語境都判為器樂，不會被誤排除。
  - 「instrumental」本身不構成否定。MusicCaps 的 "playback instrumental" 是指伴奏，同一則 caption 仍可能有人聲。
  - 「the hum of <樂器>」這類樂器嗡聲、電器嗡聲判為非人聲；不確定的人聲類描述一律判為人聲(保守)。
- 人工稽核(由我逐條閱讀被標記的句段，只看句段，不看 id):
  - 所有含否定或不確定提及的 caption 都檢查過(最後版本共 201 則)。
  - 找到並修正 2 個規則錯誤:
    - 單字 "place" / "free" 被當成否定詞，造成 1 則 caption 被誤判為器樂。改為只認完整片語(in place of、free of)。
    - 「the hum of <樂器>」被當成人聲。
  - 另把 vocoder / auto-tune 加入人聲類。這一條導致 dev 補題中原本選上的一題被排除。
  - 已知的保守誤排除：把合成器音色描述成 voice 的 caption,以及比喻用的語音類詞彙。不影響器樂合規，只少用少數 prompt。
  - 修正前後的決策差異:gradient_eval 1 則、policy_train 2 則。
- **單元測試:**
  - 早先的 13 + 17 個案例只在當時的 session 內執行，沒有存成檔案，獨立審查無法重驗，因此撤回這個說法。
  - 現在的測試檔是 `code/test_instrumental_filter.py`,共 33 個人工構造的句子(20 個人聲、13 個器樂，含否定語境與 v2 新增的詞),v2 全部通過。
  - 原 dev 面板 20 題的判斷與我人工判讀一致(10/10 排除、10/10 保留)。
  - 201 則人工稽核也是我做的，沒有獨立重驗。

## 2. 新的 split(`study10s_instrumental_splits_v1`)
| split | 原數量 | 器樂數量 | 規則 | id 清單 sha256 |
|---|---|---|---|---|
| train_instr | 2663 | 1335 | policy_train 中的非人聲 prompt,原順序 | 見私有 manifest |
| dev_panel_instr | 20 | 20 | gradient_eval 依 seed_for("weekend_validation", id) 排序後，前 20 個非人聲 prompt | 054ff506e154c39a… |
| dev_screen_instr | 220 | 80 | gradient_eval 其餘非人聲 prompt | 見私有 manifest |

- dev 面板(位置從 0 起算):保留 10 題(原第 2、5、6、8、10、11、13、15、17、19 位),排除 10 題(要求人聲)。補上的 10 題取自排序第 21、23、24、26、33、34、35、37、42、48 位。
- 生成種子規則不變:seed_for("study10s", example_id, k)。所以保留題目的既有音檔(job 1500)直接沿用，不重新生成。
- 生成設定不變:instrumental = true、lyrics = "[Instrumental]"(configs/standard_nft.json)。所有正式比較模型(A0 / A3 / A1 / Best-of-N)都用同一組 prompt、同樣的 instrumental conditioning 與同樣的生成種子。
- **最終測試集:**仍凍結、未開啟。規則已預先固定:
  - 日後經使用者授權開啟時，對 frozen_candidate_list 第 301–600 項執行同一份 filter(**現行版本 instrumental_filter_v2,sha256 f9a83b7c…,見 §5;v1 已被取代**)。
  - **取全部**判為非人聲的項目，依原順序，沒有數量上限 N,也不從其他 split 補題。
  - 器樂項目的數量在開啟時記錄。若少於 50 個，照樣全部使用，並在報告中註明檢定力較低;不另外補足。
  - 不做人工增減。稽核只能記錄，不能改變決策。
  - 曾有一次部分接觸(記在私有的保留集存取紀錄):一個審查子 agent 讀過一份同時含 final pool 列的參考音訊清單的表頭與各狀態計數，沒有讀第 301–600 項的內容;沒有任何 final pool 資料進入評估、調參或報告。

## 3. 生成音檔的自動人聲檢查(`eval/vocal_check.py`)
- 偵測器 D1(PaSST AudioSet,27 個人聲類別的最大 sigmoid)與 D2(CLAP unfused zero-shot,「有人聲」減「無人聲」的文字相似度差)。
  - Demucs 已安裝，但權重不在本機，下載需要使用者同意，所以沒有使用 source separation。
- 校準：只用 policy_train 的 MusicCaps 參考音訊(HW3 musiccaps-1.zip),以 caption 規則當標籤(標籤本身有雜訊)。人聲 150 首、器樂 150 首，固定順序抽樣。
  - 門檻 = 器樂參考的 95 百分位，先凍結(calibration.sha256 `455a8d0e…`),之後才對生成音檔評分。

| 偵測器 | AUC | 門檻 | TPR(門檻下) | FPR |
|---|---|---|---|---|
| PaSST | 0.898 | 0.216 | 0.38 | 0.053 |
| CLAP zero-shot | 0.800 | 0.077 | 0.27 | 0.053 |
| 任一 | — | — | 0.50 | 0.10 |

- **誤判風險(如實記錄):**在 MusicCaps 上，自動檢查大約會漏掉一半的人聲音檔，另有約 10% 的器樂音檔被誤標。標籤雜訊(caption 只簡短提到人聲、人聲在背景)會讓 TPR 偏低，但真實漏檢率無法只靠這些資料確定。所以自動檢查只是篩選；被標記的音檔要排入盲聽前的人工確認，不能用自動結果宣稱「已確認無人聲」。

### 結果(A0 面板與候選池，生成於 RTX 5070 Ti;job 1500 為原面板，job 1502 為補題)
| prompt 類別 | 音檔數 | PaSST 標記 | CLAP 標記 | 任一 | k = 0(Baseline)任一 | 中位數 s_voice / s_clap |
|---|---|---|---|---|---|---|
| 器樂 prompt,原保留的 10 題(job 1500) | 160 | 0 | 9 | 9(5.6%) | 2 / 10 | 0.029 / −0.066 |
| 器樂 prompt,補題 10 題(job 1502) | 160 | 0 | 5 | 5(3.1%) | 0 / 10 | 0.028 / −0.045 |
| 器樂 prompt 合計 20 題 | 320 | 0 | 14 | 14(4.4%) | 2 / 20 | — |
| 要求人聲的 prompt(已排除) | 160 | 3 | 2 | 5(3.1%) | 0 / 10 | 0.030 / −0.057 |

- 補題的 5 個標記集中在 3 題(2、2、1 首),同樣只有 CLAP 標記;PaSST 分數最高 0.185,低於門檻。
- 器樂 prompt 的 9 個標記集中在 3 題(4、4、1 首)。全部只有 CLAP 標記，PaSST 分數都低於門檻(最高 0.137)。推測是 CLAP 對持續音色的誤報，但沒有人工確認之前，記為「疑似合規失敗」。
- 要求人聲的 prompt 在 lyrics = "[Instrumental]" 下，自動偵測到人聲的比例也很低(5/160)。描述性結果：在這組設定下,ACE-Step 很少依 caption 唱出人聲。受自動偵測靈敏度限制，不能據此斷言。
- 依規則：沒有任何音檔被刪除、修改或重新生成。已排除 prompt 的 160 首封存保留，不用於正式分析。
- 往後所有模型(A3 / A1 / Best-of-N)的面板都套用同一份 vocal_check(相同門檻)。合規失敗一律記錄，不針對特定模型重新生成，避免選擇偏差。

## 4. 對既有結果的影響
- **10 秒 Baseline 以 20 題器樂面板為準(k = 0;描述):**
  - PQ 7.510、CE 6.378、CU 7.597、PC 4.436;
  - CLAP unfused 0.434、CLAP HW3 0.261、MuQ 0.178;
  - KL-PaSST softmax 1.448、sigmoid 5.157;
  - 舊 RM −0.780;
  - 推論 1.51 秒/首;最後有聲 7.05 秒、尾端靜音 0.96 秒。
  - 只有 10 題時的值(PQ 7.455、CE 6.252、CU 7.468、PC 4.165、CLAP unfused 0.459、CLAP HW3 0.266、MuQ 0.205)保留作紀錄。
- **Best-of-N 舊 RM 探索性分析在 20 題器樂面板上重跑**(`math/bon/bon_oldrm_exploratory_instr20.json`,REAL_POOL_OLDRM_EXPLORATORY.md §6):
  - 轉移結論：可以轉移到 Audiobox 四軸，不能轉移到 CLAP / MuQ;
  - 但 P2 的帶內條件在器樂子集上不成立(上尾較輕);
  - 10 題時「結尾較安靜」的觀察沒有重現，已撤回。
- 30 秒 Temporal 研究(Track B)不受影響，也不套用本規則(兩軌不混用)。

## 5. instrumental_filter_v2(2026-12-15 約 23:10;取代 v1)
- **起因:**Phase 19 的獨立審查(independent Claude agent,M1)指出 v1 漏抓一些需要人聲的描述。
  - 漏抓的類型:narrates / narrated、duet、hymn、nursery rhyme、counting aloud;文件提到的 crowd 規則在 v1 程式中不存在。
  - 審查只看過 train / dev 的 caption。凍結的最終集仍未開啟。
- **v2 新增的詞:**
  - 一定算人聲:narrates / narrated、recitation、preaching、sermon、commentary、interview、podcast。
  - 不確定類，依規則同樣算人聲:duet、hymn、nursery rhyme / rhyme、counting aloud / count-in、crowd、vocables、mantra、mumbling、babbling、whoop。
  - v1 原檔保留為 `code/instrumental_filter_v1.py`。
  - v2 sha256 為 `f9a83b7caf35ddf456b05a747ac3c52d3e83038860d6a2a1fdf34b7df134a3e6`。叢集副本逐位元相同(作者在叢集上核對;獨立審查未在本機重驗)。
- **影響(`study10s_instrumental_splits_v2`,私有 manifest 在 `data_private/instrumental/v2/`):**

| split | v1 | v2 | 說明 |
|---|---|---|---|
| dev_panel_instr | 20 | 20 | **不變**,id 雜湊仍為 054ff506…。已生成的 A0 結果、聆聽面板與 Phase 19 填補都不受影響 |
| dev_screen_instr | 80 | 78 | 移除 2 個(分別屬於 v2 新增的 crowd 類與 hymn 類)。id 雜湊 a41683cc… |
| train_instr | 1335 | 1314 | 移除 21 個。id 雜湊 0999dc1c… |

- **v2 的已知保守誤刪**(寧可誤刪，不放行人聲;不改規則、不人工加回):
  - train 中有 1 個只因 duet 一詞被排除的器樂 caption;
  - 1 個只因 interview 類詞彙被排除的配樂 caption;
  - 約 10 個只提到 crowd 類聲音的 caption(群眾聲屬於人聲類聲音，依規則歸為不確定 → 排除)。
- **訓練包裝器已改釘 v2:**`train10.py` 使用 `study10s_train_instr_v2`(1314 個)、filter sha f9a83b7c、id 雜湊 0999dc1c。測試 12/12 通過。
- **Phase 19 已部署的 bundle 仍釘 v1。**它只使用 dev_panel_instr_new,而這組在 v2 下不變。
  - bundle 也提供 v1 的 dev_screen_instr 生成:**不得使用**。
  - 篩選 / 訓練前要出新的 bundle,改釘 v2 雜湊。
- **最終集規則的更新:**v1 → v2 的改動只依據 train / dev 稽核，在最終集開啟前完成，因此仍是「預先固定、獨立」的規則。
  - 日後若還要改版，也只能依據 train / dev 稽核，並在開啟前記錄。
  - 開啟後規則凍結，不再改動。

## 6. 已知弱點與待辦(獨立審查 #10,2026-12-15)
- 審查者自編 38 句，v2 錯了 22 句，其中 16 句是「需要人聲卻判成器樂」。原因分三類:
  1. 否定詞的作用範圍會跨過逗號或子句;
  2. 漏了一些詞，例如 vox、says、soprano / aria;
  3. hum 規則有缺口。
- **對現有 train / dev 判定沒有影響:**審查者用近似方法檢查，結果是 0 則;dev 面板也已人工確認。風險只在尚未開啟的最終集。
- **待辦(最終集開啟前必須完成):**做 instrumental_filter_v3 修正上述三類問題，並驗證：
  - v3 在 gradient_eval(240)與 policy_train(2663)上的判定與 v2 逐則相同;如果不同，要重新釘雜湊並記錄;
  - 審查者的 38 句與 test_instrumental_filter.py 全部通過。
- 狀態:**尚未完成。**v3 完成前，最終集規則仍指向 v2。
