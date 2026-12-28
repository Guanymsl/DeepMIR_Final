# M3_VALIDATION:團隊 RM(Robust_RM M3)的驗收結果(2026-12-16)

> **更新(2026-12-16 下午):**本文件是 adapter revision 1 的驗收。`2_compat10` 的 FAIL 原因後來查明是批次不變性,不是長度拒絕;revision 2 修好後 gate_v2 的 `2_compat10` 為 PASS,但整體仍是 NOT_ACCEPTED(`1_fields` 缺兩個授權欄位)。細節見 `M3_INTEGRATION.md`。

**結論:預先登記的驗收關卡判定為 NOT_ACCEPTED。**所以還沒有用 M3 做任何正式訓練或正式 Best-of-N。
- 不通過的兩項：`1_fields`(文件欄位缺漏)與 `2_compat10`(adapter 只接受剛好 10.0 秒的輸入)。
- 兩項都不需要改模型就能補上，但另有實質問題:M3 幾乎不看文字，而且會獎勵輕度低通濾波。這需要使用者決定。

## 驗收對象
- Robust_RM commit `087c9469983385c6066f32139e672bbfa43f5a62`,`M3_best.pt` sha256 `07e44165321f00bb3d8dfe221d4ee342739929268a2a42504bde9294c9a070aa`。
- adapter:`rm/reward_adapter.py` 的 `TeamRM`(label `MAIN`),驗收時用的是 **revision 1**(長度 `reject`、整批 encode)。它只包官方物件(`score.scorer`、官方 encoder 與 head),不加任何前處理。本次快照的預設已是 revision 2(見 `RM_INTEGRATION.md`),本機還沒有它的關卡結果。
- 程式:`rm_m3/m3_run.py`(S1–S5)、`rm_m3/post_m3.py`(相關係數 + BoN 主要臂)、`rm/rm_validation.py`(關卡)。欄位檔:`rm_m3/team_rm_fields_m3.json`。
- 執行環境：實驗室的一張 RTX 5070 Ti,只打分(不訓練、不生成、不碰保留集)。筆電因為磁碟滿了而放棄。torch 2.8.0+cu128、transformers 4.51.3;S5 另裝 conda-forge ffmpeg 5.1。
- 原始輸出含 prompt id,留在本機私有資料夾;本文件只列彙總數字。

## 結果
| 階段 | 結果 |
|---|---|
| S1 一致性 | adapter(CUDA)對官方(CPU):最大 \|Δ\| 0.0025。adapter(CPU)對官方(CPU):0 / 2.4e−7。官方 CUDA 路徑因為開著 TF32,與官方 CPU 最多差 0.22;adapter 關掉 TF32。**所以要用 adapter,不要直接呼叫 `score.score_audio(device="cuda")`。** batch size 1 / 4 / 8 / 16 結果一致 |
| S2 候選池(320 首) | 沒有 NaN。平均 −0.76、sd 0.84、範圍 −4.35 到 0.62。prompt 內 sd 0.68、prompt 間 sd 0.47(prompt 間占 0.30)。重複打分最大 \|Δ\| 0。每首 0.035 s,峰值 2.5 GB |
| S3 文字敏感度 | 自己的 prompt 減錯配 prompt:+0.009 [−0.146, 0.171],自己較高的比例 48.8%。換掉樂器詞:−0.014 [−0.073, 0.050]。**文字輸入沒有可測的效果** |
| S4 關卡 | **NOT_ACCEPTED。** fields FAIL(缺 `licence_weights`、`licence_backbone`、`licence_training_data`、`overlap_with_study_prompts`);compat10 FAIL(9.9 s、10.1 s、30 s 被嚴格的 10.0 s adapter 拒絕);repeat PASS;stats PASS(sd 0.98);ranking WARN(AIME test 準確率 0.696 [0.665, 0.728],舊 RM 0.699);probes PASS;hacking WARN(風險 MEDIUM,來自排序能力弱);freeze PASS |
| S5 劣化(40 首,d 以參考 sd 為單位) | 白 / 粉紅噪音、clipping、dropout:單調降分(−0.4 到 −2.4)。hum:有懲罰但方向相反(30 時 −0.33 → 5 時 −0.16)。**低通 6 kHz +0.20、4 kHz +0.25(CI > 0)**;2 kHz −0.16、1 kHz −0.81。MP3 64 kbps +0.13(CI > 0);16 kbps −0.27 |
| 相關(prompt 內 Pearson) | Audiobox PQ 0.54、CE 0.66、CU 0.60、PC 0.21;舊 RM 0.65;CLAP-LAION 0.43、CLAP-HW3 0.21、MuQ-MuLan 0.21 |
| BoN(預先登記的主要臂,`math/bon/apply_prereg_m3.py`) | σ_w 0.687;R(N) = 0.56 / 0.97 / 1.28 / 1.54(N = 2 / 4 / 8 / 16)。R16 在預測帶內，低於高斯參照 1.766。P5「像偏好」的型態不成立(ρ_CE 0.66、ρ_PQ 0.54 都高於 0.5)。輸出:`math/bon/bon_m3_primary_instr20.json` |

## 為什麼判 NOT_ACCEPTED,以及怎麼處理
- **不改模型就能補的:**
  - `1_fields`:需要組員提供授權與 prompt 重疊的欄位(填進 `rm_m3/team_rm_fields_m3.json`,目前是 `UNKNOWN`)。
  - `2_compat10`:這是 adapter 的設計選擇。ACE-Step 一律輸出剛好 10.0 秒;若改成宣告式的 crop/pad(像舊 adapter 的 `crop_or_pad_end`)就會通過。改了要重新凍結。
- **實質問題(需要使用者決定):**
  - M3 的行為像音質 RM:不看文字、排序能力和舊 RM 相同、會獎勵 4–6 kHz 低通。
  - 若要用 M3 做正式 RL,必須同時有文字對齊守門(CLAP)與頻寬檢查。檢查規則已在任何 M3 訓練結果出現前寫定:`docs/REWARD_HACKING_MONITOR_PREREG.md`。

## 來源
- 彙總數字:本機私有檔 `study10s_2026-12-15/results_private/m3/M3_CLUSTER_RESULTS.md`(只複製彙總值，沒有 id)。
- BoN 主要臂:`math/bon/bon_m3_primary_instr20.json`(本次公開)。
