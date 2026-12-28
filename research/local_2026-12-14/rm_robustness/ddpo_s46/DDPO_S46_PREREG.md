# DDPO seed-46 公平基準(fair_ddpo_s46_lane1):預先登記(2026-12-15 約 13:15 台灣時間;寫於這個 job 的任何資料之前)

狀態：launcher 已寫好、尚未經獨立審查、尚未部署。寫這份文件時，叢集上沒有 `fair_ddpo_s46_lane1_A1` 的訓練紀錄，也沒有 `outputs/fair_ddpo_s46_lane1` 的任何音訊或分數。

## 1. 目的
- 新方法 R0A6(temporal-credit NFT + R0-body 獎勵聚合)只在訓練 seed 46 上訓練過(RTX 5070 Ti,`fact_r0_a6_*_s46_R0A6`)。
- 調過學習率的 DDPO 基準 A1(lr 3e-4,640 次更新 × 4 樣本 = 2560)只在 seed 42 上訓練過(RTX 5090,`fair_a1_lr3e4_2560_s42`)。
- 生成種子是訓練 seed 的函數，兩者無法逐 prompt 配對。本實驗在 seed 46 補訓 A1,使「R0A6 對 DDPO」可以在同一組生成種子上配對比較。

## 2. 設計
- **訓練(A1_s46):** seed-42 A1 的設定，只改 seed(42 → 46)與卡(5090 → 5070 Ti)。
  - 程式：`eval_std_20261214/a1_continue_code_v1`(commit 89da0524e3a9,guarded `train.py` a36c1853,`tnft/ddpo.py` c75bc12f),manifest 雜湊 d4e8a077 釘住，原樣執行 `--method ddpo`。
  - 設定：`fair_a1_lr3e4_2560_s42` 紀錄的 config,唯一差異是 seed(測試逐鍵比對)。lr 3e-4 常數 AdamW(無排程)、group 4、每樣本 4/50 個 timestep、ddpo_passes 2、ddpo_clip 1e-4、ddpo_kl_beta 0.04、policy_train prompts。
  - 從零訓練 640 次更新。guard:訓練器內建 transition-KL 20 次更新平均 > 0.05 即中止，launcher 再稽核一次。
  - milestones 160 / 320 / 480;不跑 validation prompts。
- **面板(同一 job、同一張 5070 Ti、同一個評估器):** `panel.py`(與 `fairness_ttr_pair_v1` 逐位元相同)→ `rubric_p0`,評估 snapshot c015f9d628ef,24 個 development 驗證 prompt,生成種子 `eval_seed("validation", 46, prompt)`。這組種子與既有所有 seed-46 面板相同(已測：`meas_a0_fixdev_lane1_s46`、`fact_r0_a6_*_s46` 的 6 個臂資料夾 24/24 一致)。
  - 臂(皆以 SHA-256 釘住):
    - A3 = `monday_budget2560_A3_s46_lane1`;
    - A6 = `monday_budget2560_A6_s46_lane1`;
    - A0 = `artifacts/meas_a0_fixdev_lane1/A0_s46.pt`(A3 adapter、所有 LoRA B = 0,即未訓練模型);
    - R0A6 = `fact_r0_a6_*_s46_R0A6`;
    - A1 = 本 job 新訓練。
  - **與原構想的偏差:** 原構想是 4 臂(A1_s46、A0、A3、R0A6)。`rubric_p0.evaluate` 強制需要 A3 與 A6 兩個臂。若把 A1 放進「A6」資料夾(seed-42 續訓的做法),CPU 評分器以資料夾名稱標臂，會把 A1 誤標成 A6。所以加入真正的 A6 對照作第 5 臂(多約 80 秒 GPU)。A6 只作描述，不參與任何決策規則。
- 分數來源：既有 CPU 評分器(`~/claude_eval`),集合名稱 `fair_ddpo_s46_lane1`。逐 clip 檔 `results/perclip/fair_ddpo_s46_lane1.perclip.json`。

## 3. 與 seed-42 A1 的差異(誠實記錄)
- seed-42 A1 = 160 次更新的 parent(`monday_ddpo_lr3e-4_A1_s42_lane0`,640 樣本)以 `--fork-from` 續訓到 640 次更新。
  - **更正:** 這不是 1280 + 1280 樣本;1280 只是續訓中途的 milestone。
- 續訓與一次跑完等價的依據:
  - fork 還原 LoRA、old policy、AdamW(含 step)與四個 RNG 狀態;
  - 訓練器沒有 LR 排程(seed-42 A1 第 640 步的 lr 仍是 3e-4);
  - prompt、rollout、timestep 種子只取決於 seed 與絕對更新編號;
  - 續訓的前 160 列 log 與 parent 完全相同。
- parent 用 `train.py` 5cffae50(沒有訓練中止)。續訓與本 job 用 a36c1853,它只多了 KL fail-stop。依據:5090 上 a36c1853 從零跑的 lr 1e-4,前 160 次更新的 R_mean、grad norm、KL 與 5cffae50 的封存 run 逐值相同。
- 卡不同:5070 Ti 不是逐位元決定性的(同程式 run 從第 2 次更新開始分歧)。這是額外變異，不是偏差。所有 seed-46 臂都在 5070 Ti 上訓練與生成。
- milestones(160/320/480 對 320/640)與紀錄欄位(gpu、elapsed)不同，不影響訓練。
- DDPO 的學習率只在 seed 42 篩選過(1e-4 / 3e-4 / 6e-4),這裡原樣套用到 seed 46,不重新調。

## 4. 主要對比
- **ΔPQ = PQ(R0A6) − PQ(A1_s46)**,Audiobox Aesthetics PQ(評分器的 local eval_std 定義)。
- 以 (example_id, generation_seed) 配對 24 個 prompt。prompt bootstrap(有放回重抽 prompt),B = 10000,95% percentile 區間。RNG 種子 = (20261214, sha256(對比名稱))。

## 5. 次要指標(同樣的配對 bootstrap;多樣性另加置換檢定)
- Audiobox CE、CU、PC。
- MuQ 文字相似度(`MuQ_text_sim`)。
- CLAP:sidecar `CLAP_center10s` 為主,`CLAP_windows` 為輔。
- MuQ 多樣性：跨 prompt 平均成對 cosine 距離。差異用 bootstrap CI,另做配對 label-swap 置換檢定(B = 10000)並報 p 值。
- 取消淡出率:`last1_rel_db > −10 dB` 的比例。
- RM body / tail:sidecar 逐秒 RM,body = 第 0–23 秒平均,tail = 第 24–29 秒平均。RM 就是被最佳化的獎勵，只作描述。
- 次要指標不做多重比較校正。除了 §6 的否決規則以外，一律只作描述。

## 6. 決策規則(寫死，看資料前不改)
- **「R0A6 在品質上較佳」** 若且唯若 ΔPQ 的 95% CI 下界 > 0。
- **「DDPO 較佳」** 若且唯若 ΔPQ 的 95% CI 上界 < 0。
- 其他情況：**「未偵測到差異」**。不作等價宣稱。
- **整體宣稱「R0A6 勝過 DDPO」** 需要同時滿足兩件事:
  - 「R0A6 在品質上較佳」成立;
  - CE、CU、MuQ 文字相似度、MuQ 多樣性都沒有顯著變差。「顯著變差」= R0A6 − A1_s46 的 95% CI 上界 < 0;多樣性以 bootstrap CI 為準，置換 p 值並列報告。
- 若 A1_s46 訓練被 KL guard 中止或逾時:不作比較，記錄為「DDPO A1 在 seed 46 未完成」。沒有新的審查就不重跑。

## 7. 附帶報告(描述，不作決策)
- A1_s46 − A0 與 R0A6 − A0:同樣的 bootstrap,所有 §4–§5 指標。
- 對 A3 的差異(評分器預設輸出)與 A6 臂：只作描述。

## 8. 不合併
- seed-42 A1(5090,`fair_a1_lr3e4_s42_2560` 面板)**不與**本結果合併。它是不同卡、不同生成種子，也沒有 seed-42 的 R0A6 可配對。

## 9. 限制
- 單一訓練 seed、24 個 prompt:PQ 差異的 CI 半寬預期約 0.2,只能偵測大效果。
- A1_s46 的卡(5070 Ti)與 seed-42 A1(5090)不同;DDPO 的 lr 只在 seed 42 調過。
- 兩種方法用各自的學習率與更新規則(NFT lr 1e-5 對 DDPO lr 3e-4),比較的是「各自調好的方法在相同 rollout 預算(2560 樣本)下」的結果，不是相同步長。
- RM 是被最佳化的獎勵,RM body/tail 不是獨立品質證據;自動指標沒有人類驗證。
- 只用 development 驗證 prompt。不碰保留集、不碰 prompts 301–600 或凍結的最終候選清單。

## 10. 執行
- controller item `fair_ddpo_s46_lane1`:lane 1,seed 46,230 分鐘，priority 20,gate `fair_ddpo_s46`;fairness 上限維持 3765。
- 預估：訓練約 192 分鐘(5070 Ti 上同設定 DDPO 實測每次更新 17.98 秒，含 checkpoint)+ 面板約 7 分鐘 + 啟動，合計約 201 分鐘。
- 面板產生後，由使用者在 `~/claude_eval/code/extra_sets.txt` 加入 glob `fair_ddpo_s46_lane1`,再執行 `run_all.sh`。
- R0A6 − A1_s46 的分析程式要在讀取任何分數之前寫好並鎖定雜湊，雜湊補記在本檔附錄。附錄只能新增，不能改寫 §1–§9。

## 附錄 A(2026-12-15 約 13:45 台灣時間新增;寫於部署前，A1_s46 尚無任何資料;§1–§9 未改動)
- **A1 其他失敗模式(回應獨立審查 m3):**下列任一情況，結果記為「未量測」,不作 §6 的判讀，重跑需要新的審查:
  - job 因上限、lane 占用或 resource guard 讓位而沒有執行(記為「未執行」);
  - 面板未完成(R0A6 或 A1 少於 24 首);
  - 本面板重新生成的 A3 / A6 與既有 seed-46 面板在 24 對上的 Audiobox PQ 差超過 0.01(表示生成不一致)。
- **A2 分析程式(回應 m2):**`ddpo_s46_analysis.py`,sha256 `7d3a8413cde90d4f0dd89739beebdc0714980321dcb144cdcb4bbc21c9685a15`。於部署前寫好並鎖定。為了確認程式能跑，曾在一個模擬面板上執行(既有資料，把 DMA6 標成 A1;不是 DDPO 的資料);模擬輸出只用於檢查程式，與既有 T3 結果一致(A1−A3 = DMA6−A3 = −0.081),不作任何結論。
- **A3 附帶敏感度(只描述，不進決策):**把 4 個 seed 的 A6 − A3 PQ seed 間標準差 τ = 0.1118 加到 ΔPQ 的 prompt-bootstrap 標準誤，報告加寬後的區間。這是借用的假設，不是量測。
