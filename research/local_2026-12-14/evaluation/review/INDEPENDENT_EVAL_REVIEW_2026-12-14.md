# 獨立審查:eval_std 評估 pipeline 與 METRIC_RELIABILITY(2026-12-14)

## 0. 結論

**15 個 finding:0 critical、4 major、11 minor。另有 11 條 style 意見。**

- **pipeline 不等於 benchmark。** 目前還沒有任何 benchmark 數字:`report.py` 還沒跑,抽取也還在進行。下表中有 4 項會讓**日後**產出的數字或結論出錯,必須在跑 report 之前處理:
  1. **M1** `FDinf_clips` 被標成 "corrected",但 reference 端的偏差完全沒處理;
  2. **M4** 配對只用 `example_id` 當鍵(潛在問題,一加第二個生成 seed 就會觸發);
  3. **M2** GPU 互斥的「他人 > 300 MiB」條件在這台筆電上永遠不成立;
  4. **M3** 叢集上找不到 owner 檔時,`extract.py` 會無限等待。
- **METRIC_RELIABILITY 的數學大致正確。** 判定見 §2:
  - R1、R2(B₁ 公式)、R3(對角項偏差式與方向性)、R5、R7 的上界:**VERIFIED**;
  - R4:**部分錯誤**,fadtk 式 FAD∞ 的機制說錯了(m1);
  - R6:**不完整**,同一批 prompt 在各 seed 重複使用時,漏了一項變異(m11)。
- **資料完整性(現有 manifest):PASS。**
  - 1,656 列,1,576 個 uid,uid 全部可由 `path|transform` 重算;
  - `(set, uid)` 無重複,`example_id` 與 `training_seed` 沒有空值;
  - 配對集 216 段的 sidecar checkpoint 名稱與 `pair_arm` 推得的標籤一致;
  - 所有配對都是同一 prompt、同一生成 seed;
  - A0 的 s42 與 s45 生成 seed 全部不同,所以 noise floor 的虛無對成立。
- **命名誠實性:PASS。**
  - 無真實 reference 的 FD/KID 都標為 drift;
  - AIME 標為訓練 reward;
  - `build_benchmark` 不會把正式格子誤標為 done。
- **`python tests/test_eval_std.py`:ALL PASS。** 審查期間測試檔被改過,舊版(70 行)與新版(82 行)各跑一次,都通過,約 6 秒。
  - 注意:這台筆電能通過,部分原因正是 M2(見 M2 說明)。

**審查期間檔案有變動。** `eval_std/core.py`、`tests/test_eval_std.py`(10:26)、`ops/watchdog.py`(10:27)、`HANDOFF_EVALUATION_TO_CODEX.md`(10:29)在審查中被修改。

- 以下行號一律對應 10:33 時的版本。
- 正在執行的 extract(pid 6944,09:26 啟動)跑的仍是舊版 `core.py`。

**驗證限制。**

- 全部只在 CPU 上做:讀碼、推導、numpy Monte Carlo(腳本在 session scratchpad,`mc_review.py` 與 `perm_size.py`)。
- 沒用 GPU,沒碰既有行程。
- 沒讀 cache/*.npz 的內容,也沒讀候選 prompt 清單。
- 沒上網,所以涉及 fadtk、stable-audio-metrics 原始碼行為的敘述一律標「未驗證」。

---

## 1. Findings(依嚴重度)

### Major

**M1. `FDinf_clips` 名為 "corrected",實際只外插 eval 端;reference 端(同樣只有 40 或 24 首的 A0)的有限樣本偏差全部留在截距裡。**

- **位置:**
  - `eval_std/report.py:89-100`(`fd_inf_clips` 的 reference = 全部 SB)、`:186-189`(variant 標籤 "corrected");
  - `METRIC_RELIABILITY.md:111-113, 190, 198`;
  - `EVALUATION_PROTOCOL.md:83`。
- **失敗情境:**
  - 本機 drift 的 reference 是同 seed 的 A0,clip 數與受評 arm 相同(regen 40、pair 24)。
  - plug-in 偏差約有一半來自 reference 端,外插 eval 端完全碰不到它。
  - 結果是 noise floor(A0 s42 vs s45,真值 0)的 `FDinf_clips` 會明顯大於 0;各 arm 的「修正後」drift 仍系統性偏高,讀者卻會以為它無偏。
  - 另外,當 n_c 小於 Σ_B 的有效維度時,FD 對 1/n_c 不是線性,所以即使 reference 很大,也只能去掉一部分 eval 端偏差。pair 集的子集大小只有 6–24 首。
- **MC 驗證**(隨機效果 frame,P=Q,每格 30–60 次重複,數字為均值 ± SE):

  | 設定 | plug-in | fadtk 式 | `FDinf_clips` | `FDbc_clips` |
  |---|---|---|---|---|
  | d=16、m=40、n_c=40,ref 40 首 | 0.449±0.012 | 0.450 | **0.265±0.015**(殘留 59%) | 0.076±0.011 |
  | d=16,ref 2000 首 | 0.217 | 0.218 | 0.020±0.009 | — |
  | d=64、m=20、n_c=40,ref 40 首 | 1.314±0.019 | 1.312 | **0.816±0.020**(殘留 62%) | 0.345±0.019(殘留 26%) |
  | d=64,ref 2000 首 | 0.671 | 0.668 | 0.155±0.011(殘留 23%) | — |

- **嚴重度:major**(會讓「修正版」數字與其解讀出錯)。
- **建議:**
  - 兩端同時以相同 n 子抽樣後再外插(`fd_curve_clips` 已經是同 n、同 prompt 子集),或把名稱改成 "eval-side only";
  - 在文件中寫明:以 A0 為 reference 時,唯一可信的校準是 noise floor。

**M2. 「他人 GPU 行程 > 300 MiB 就等待」在這台筆電上永遠不會觸發。**

- **位置:**
  - `eval_std/core.py:186-195`(`float(p[1])` 遇到 ValueError 就被吞掉),在 `:207` 與 `:231` 使用;
  - `HANDOFF_EVALUATION_TO_CODEX.md:122`;
  - `LAPTOP_GPU_LOCK.json` 的 rule 欄位寫了同一條規則。
- **實測:**
  - WDDM 驅動下,`nvidia-smi --query-compute-apps=pid,used_memory` 回傳 `22648, [N/A]` 與 `6944, [N/A]`;
  - `core.other_gpu_mib()` 回傳 `0.0`。
- **失敗情境:**
  - 任何不走 mutex 的 GPU 工作都看不見,例如 Codex 依文件規則直接開 GPU 程式而不改 JSON。
  - 結果是兩個工作同時用 GPU,可能 OOM、變慢,或造成溫度問題。
  - Phase IV 的 `run_pool.gpu_ok` 用的是同一種判斷(`mem.isdigit()`),同樣失效。
- **測試不是封閉的。** `tests/test_eval_std.py:46, 73` 以 `poll=0` 呼叫 `gpu_acquire`。
  - 若在能回報記憶體的機器上、且有其他 GPU 工作超過 300 MiB,這兩行會無限空轉。
  - 本機能通過,正是因為 [N/A] 讓這條檢查失效。
- **嚴重度:major**(互斥協議所依賴的條件之一不存在)。

**M3. 找不到 owner 檔時,`gpu_acquire` 會無限等待;而 `extract.py` 在 `--device cuda`(預設值)時一律取鎖,叢集上也一樣。**

- **位置:**
  - `eval_std/core.py:171-175`(讀不到檔就回傳 `"unreadable"`)、`:231-234`;
  - `eval_std/extract.py:165-167`;
  - `HANDOFF_EVALUATION_TO_CODEX.md:38`(寫著「`EVAL_GPU_LOCK_DIR` 只在筆電上使用」)與 `:54`(步驟 3 直接執行 `extract.py`)。
- **實測:** 把 `EVAL_GPU_LOCK_DIR` 指向空目錄後:
  - `_json()` 回傳 `{'owner': 'unreadable'}`;
  - `gpu_should_yield()` 回傳 `True`。
- **失敗情境:**
  - Codex 在叢集照 handoff 步驟 3 執行;`EVAL_BASE` 下沒有 `LAPTOP_GPU_LOCK.json`。
  - 程式每分鐘記一行 "GPU busy (owner=unreadable); waiting",永遠不開始。
  - 共用 GPU 節點若看得到其他使用者超過 300 MiB 的行程,也會卡住。這點**未驗證**,要看 cgroup 的可見範圍。
- **嚴重度:major**(handoff 的主要步驟跑不起來)。
- **建議:** 非筆電環境不要取鎖(例如加 `--no-gpu-lock`,或只在 `EVAL_GPU_LOCK_DIR` 有設定時才取鎖)。

**M4.(潛在)配對只以 `example_id` 為鍵,忽略 `generation_seed`;validator 也不檢查重複與空值。**

- **位置:**
  - `eval_std/report.py:214-216`(`by[(set, seed, arm)][example_id] = uid`,後寫的蓋掉先寫的)、`:168`、`:233-234`;
  - `eval_std/validate_manifest.py:33-43`(只檢查 `(set, uid)` 重複;`:42` 對空的 `example_id` 直接放行)。
- **失敗情境:**
  - HANDOFF §4(`:100`)要求為 40 個 prompt 各加生一個生成 seed(B9)。
  - 叢集 manifest 若把它們放在同一個 `(set, training_seed, arm)` 下,dict 會默默丟掉一半資料。
  - 兩個 arm 留下的生成 seed 可能不同,例如 A6 留下 gen2、A0 留下 gen1。這就違反 PROTOCOL §3.1「同 prompt、同生成 seed」的配對,而且不會報錯。
  - 若 `example_id` 為空,所有這類列會塌成同一個鍵。
  - 本機 `build_manifest` 對 regen 有 `assert example_id == stem`,檔案若放在同一個資料夾會報錯;叢集路徑沒有這層保護。
- **現況:** 0 個重複的 `(set, seed, arm, transform, example_id)`,0 個空 id,所有配對都同生成 seed,所以目前的資料是 PASS。
- **嚴重度:major(潛在)**。
- **建議:**
  - 鍵改為 `(example_id, generation_seed)`;
  - validator 拒絕空 id 與上述重複。

### Minor

**m1. R4 對 fadtk 式 FAD∞ 機制的描述錯誤。**

- **位置:** `METRIC_RELIABILITY.md:105-110`。
- **問題:** 文件說外插「只消掉 m→∞ 的部分」、估的是「固定 n_c、frame 無限多」時的 FD。實際上,從固定的 frame 池**有放回**重抽,再對 1/n 外插,截距等於整池的 plug-in FD。它沒有消掉原樣本的任何偏差,frame 層級的部分也沒有。
- **MC 驗證:**

  | 設定 | plug-in | fadtk 式截距 | 參照值 |
  |---|---|---|---|
  | iid frame(d=32、600 frame、無 clip 效果、ref 極大) | 0.0435 | 0.0422 | eval 端 B₁ = 0.0423 |
  | 隨機效果設定 | 0.449 / 1.314 | 0.450 / 1.312 | — |

- **影響:** 實務結論(clip 層級偏差仍在)不受影響,但機制說錯了,會讓人以為 fadtk FAD∞ 至少修掉了一部分。
- 「fadtk 實際是有放回抽樣」這一點**未驗證**(沒上網)。若 fadtk 其實是無放回,錯的就是 PROTOCOL Tier S 表(`EVALUATION_PROTOCOL.md:32`)。

**m2. MuQ 的 `full` 不是整段 embedding。**

- **位置:**
  - `eval_std/extract.py:10-11, 101-102`;
  - `METRIC_RELIABILITY.md:180`(R8);
  - `report.py:263-264`。
- **原因:** 已安裝的 `muq`(`muq_mulan.py:258-270`)把任何輸入切成 10 s clip。HF config 為 `sr=24000`、`clip_secs=10`。每個 clip 的 latent 先做 l2norm 再取平均。
- **結果:**
  - `full == mean(win)`,三段完全相同;
  - 因此恆有 `sim_full = mean(sim_win) / ‖mean(win)‖`。
- **影響:**
  - `window_effects.json` 中 full 與 win 的差,只反映三個視窗 embedding 的分散程度,不是「整段 vs 切窗」;
  - R8 的框架套在 MuQ 上不成立;
  - 每段多做了一次 GPU 推論。

**m3. KID 的小數位數被截掉。**

- **位置:** `report.py:162`(`row()` 把所有 float 四捨五入到 6 位小數)、`:311`(反事實 KID 同樣處理)。
- **問題:**
  - MuQ embedding 是(近)單位向量、d=512,三次核 KID 的量級很小。MC:明顯的多樣性崩縮下 KID = 7.4e-5。
  - 6 位小數只剩 1–2 位有效數字;sham 變換或小幅漂移會顯示為 0.000000。
- p 值不受影響。

**m4. 反事實 CI 的重抽單位錯誤。**

- **位置:** `report.py:284-306`(`:301` 的 `boot_ci`)。
- **問題:** 80 段 = 40 個 prompt × 同一 base 模型的 2 個生成 seed。bootstrap 卻把它們當成 80 個獨立單位,CI 會偏窄。
- **建議:** 改以 prompt 為重抽單位。

**m5. pair320 其實是 rubric R2 / 低 lr 的訓練,卻被標成一般的 A3 / A6。**

- **位置:** `build_manifest.py:59-68`;`build_benchmark.py:56-68`。
- **來源 checkpoint(sidecar):**
  - `monday_rubricR2_640_{A3,A6}_s42_lane0/milestones/update_0010.pt`;
  - `codex_rubric_p0_320_r2lr_{A3,A6}_s42/state.pt`。
- **問題:**
  - BENCHMARK 中這些列是 arm=A3/A6、budget=320,與 R0 的 A3/A6 共用同一個 arm 代號;
  - 只有 `set` 字串帶有 "R2"、"lower_lr";
  - 任何依 `(arm, budget)` 或 arm 彙整的分析,都會混入不同的 reward rubric 與 lr。

**m6. 缺資料時,指標默默消失。**

- **位置:**
  - `report.py:171-173`:任一 clip 缺某指標就整個 `continue`,而且指標清單只取第一個 clip;
  - `report.py:223-227`:A0 用 `nanmean`,但 `n_clips` 報的是總數;
  - `build_benchmark.py:56-68`:不會為本機子集補上狀態列。
- **失敗情境:** 叢集快取只抽了一部分時,報表直接少掉 Audiobox / AIME 等列,看不出來。
  - 本機 floor 段會因為 `emb()` 回傳 None 而當掉,所以本機是 fail-loud。

**m7. mutex 的競態與死鎖。**

- **位置:** `core.py:237-244`、`:241`、`:160-163`、`:226-230`。
- **(a)stale 檢查到刪除之間的 TOCTOU:**
  1. P1、P2 都判定舊 mutex 的 pid 已死;
  2. P1 刪掉舊 mutex,建立自己的;
  3. P2 依先前的判斷刪掉 P1 剛建的 mutex,再建立自己的;
  4. 結果兩個行程同時持有 GPU。中間夾著一次 `tasklist` 子行程,時間窗約百毫秒。
- **(b)except 分支會當掉:** 若 mutex 在 `FileExistsError` 與 `read_text()` 之間被釋放,`MUTEX.stat()` 會丟出未捕捉的 `FileNotFoundError`,extract 直接崩潰。
- **(c)pid 重用:** 持有者死後 pid 被別的行程重用(重開機後尤其可能),mutex 就永遠不會被判定為 stale,也沒有年齡上限。
  - 等待中的行程每 60 s 寫一行 log,所以 watchdog 的心跳檢查看不出它卡住。
- **(d)新加的 `_stale_claude_owner` 回收:** 寫 JSON 不是原子操作。若 Codex 恰好同時寫入,它的佔用可能被覆寫成 "released"(lost update)。
- 以上都是低機率事件,後果是同時使用 GPU 或卡住,不會改變數字。

**m8. watchdog(新版)。**

- **位置:** `ops/watchdog.py:41-54, 57-70, 133-135`;`ops/services.json:15-20`。
- **(a)完成判斷會誤判。** 判斷依據是共用、附加寫入的 `logs/extract.log`,看最後一行是否以 "all done" 結尾。任何其他正常結束的 `extract.py`(smoke、只跑部分 extractor、手動測試)都會寫出同一行,主工作即使中途死掉也會被判定為完成,從此不再重啟。
- **(b)pid 重用。** 重開機後,`extract.pid`、`supervisor.pid`、`watchdog.pid` 裡的舊 pid 可能被其他行程佔用。結果是服務永不重啟,或 watchdog 一啟動就以為自己已在執行而退出。這是重開機續跑之後才變得實際的風險。
- **(c)guard 只比對反斜線路徑。** guard 是 `eval_std\extract.py`;但 PROTOCOL §5 的指令用正斜線啟動,這時抓不到 orphan,可能重複啟動。重複的行程會被 mutex 串行化,實害有限。
- **(d)崩潰原因會遺失。** 脫離式子行程沒有捕捉 stdout/stderr,`extract.py` 也不記錄例外。重啟次數會被默默用掉。
- **(e)兩個 watchdog 可能同時啟動。** 手動啟動與排程同時發生時,兩者都可能通過 pidfile 檢查;`IgnoreNew` 只管排程器自己啟動的實例。
- 舊版的「重啟次數用完後仍永遠阻擋睡眠」已在新版修正(`:179-184`)。

**m9. HANDOFF 的「驗收方式」沒有檢驗力。**

- **位置:** `HANDOFF_EVALUATION_TO_CODEX.md:51`。
- **問題:** 「三組 RM 差值可加」是恆等式:同一批 prompt 上,(a−c) = (a−b) + (b−c) 對任何標籤都成立,偵測不到標錯。
- **標籤本身是對的:** 我逐檔核對了 216 段的 sidecar checkpoint 名稱:
  - `switch_vs_fixed_A6/A6` = `codex_s50_r0_a6_to_a3_1280`;
  - `switch_vs_fixed_A6/A3` = `monday_budget2560_A6_s50`;
  - `switch_vs_fixed_A3/A3` = `monday_budget2560_A3_s50`。
- 結論正確,但文件寫的驗證方法無效,應改成「依 sidecar checkpoint 名稱核對」。

**m10. 文件過時或不一致。**

- **持久性系統設定與 HANDOFF 不符:**
  - `HANDOFF:139` 寫「重開機後不會自動恢復……尚未取得同意」;
  - 但實際查詢結果:排程工作 `DeepMIR_ResearchWatchdog` 已註冊,狀態 Running(user 層級,每 30 分鐘 + 登入時觸發);
  - 這屬於持久性系統設定。**請使用者確認是否同意**;若已同意,請更新 HANDOFF。
- **BLOCKERS B7**(`:11`)仍說配對集沒有 training seed,但現在已從 sidecar 解析。
- **`HANDOFF:101`** 要求替配對集補上 `example_id` 與 `generation_seed`,但 sidecar 已有這兩個鍵,只缺 caption。
- **MC 種子不一致:** `METRIC_RELIABILITY.md:6` 寫「種子 0」,`mc_reliability.py:15` 實際是 `default_rng(1)`。

**m11. R6 的變異分解不完整。**

- **位置:** `METRIC_RELIABILITY.md:147-156`。
- **問題:** 各 seed 用的是同一批 prompt(regen 的 40 個在 s42 與 s45 完全相同,dev300 也一樣),因此 prompt × 方法的交互效果 $b_p$ 在各 seed 間共用:

  $$\mathrm{Var}(\hat\Delta)=\sigma^2_{\rm seed}/S+\sigma^2_{b}/P+\sigma^2_{e}/(SP)$$

  文件把 $\sigma^2_b$ 併入 $/(SP)$,低估了它。
- **影響:**
  - 「逐 seed 報、不合併 CI」的結論不變;
  - 但 seed 層級的 sign-flip 是以這批 prompt 為條件的推論,不能推廣到新的 prompt,應該寫明。

---

## 2. 數學逐條判定

| 項目 | 判定 | 方式與數字 |
|---|---|---|
| R1 平均項精確偏差 | **VERIFIED** | 推導:x̄、ȳ 獨立時 $E\|\bar x-\bar y\|^2=\|\Delta\mu\|^2+\mathrm{tr}\Sigma_x/n_x+\mathrm{tr}\Sigma_y/n_y$,為精確式,與分布形狀無關。 |
| R2 Wishart 變異數 | **VERIFIED** | 標準結果:ddof=1 時 $\mathrm{Var}(S_{ij})=(\sigma_{ij}^2+\sigma_{ii}\sigma_{jj})/(n-1)$,在特徵基底下即文件的式子。 |
| R2 BW² 二次式 $g(\Delta)$ | **VERIFIED** | 數值檢驗(d=6,λ 從 3 到 0.05):<br>• ε=1e-2 時 BW²/ε² = 21.18,ε=1e-3 時 = 18.675,收斂到 $g(E_1-E_2)$ = 18.486;<br>• 非對角基底下(旋轉後):11.896 對 11.850。<br>文件稱之為 "Hessian",嚴格說是二階泰勒項(½·Hessian 二次型),見 style s1。 |
| R2 $B_1$ 與 κ | **VERIFIED** | 推導逐項成立;等向閉式 κ=σ²d(d+1)/4 驗算(d=10、σ²=2):55 = 55。<br>獨立 MC(種子 20261214,與作者不同):d ∈ {8, 32, 64} × 譜 {1/i, flat, exp} × n ∈ {2d, 4d, 16d} 共 27 格,每格 300–1000 次。<br>相對誤差最大 1.8%(d=8、n=16、exp,SE 1.1%),其餘都在 ±1.5% 內、約 2 SE 以內。<br>作者表格的數字與 json 一致。 |
| R3 對角項偏差 $\sqrt{a_ib_i}/(2(n-1))$ | **VERIFIED** | 1-D MC(a=0.7、b=1、n=40、40 萬次):0.0107283;公式 0.0107264。 |
| R3 κ 對 λ 單調 | **VERIFIED** | $\partial_{\lambda_i}\frac{\lambda_i\lambda_j}{\lambda_i+\lambda_j}=\frac{\lambda_j^2}{(\lambda_i+\lambda_j)^2}>0$。 |
| R3 方向性(崩縮者被排前) | **VERIFIED**(措辭略過頭) | 1000 次 MC,d=32,n=40,E[FD_B]−E[FD_A] 與誤排機率:<br>• c=0.9:−0.059±0.006,誤排 0.62–0.66;<br>• c=0.7:−0.104±0.005,誤排 0.74–0.75;<br>• c=0.5:−0.019±0.006,誤排 0.54–0.55(勉強成立)。<br>n=100、300 的結果與作者表格在 MC 誤差內相符。<br>「獨立 reference 較保守」成立:共用 reference 時 n=40 的誤排率略高(0.66、0.75)。<br>措辭:「n≤300 時 KID 近乎丟銅板」過頭。n=300、c=0.5 時 KID 誤排率 0.13(作者表 0.20),n=100、c=0.5 時為 0.29–0.31。 |
| R4 隨機效果:frame 平均的共變異數 | **VERIFIED**(有前提) | 代數成立,但假設 clip 內各 frame 的 $w_{ij}$ 互相獨立。MERT frame 有自相關,實際的 $\Sigma_W/(n_cm)$ 項會更大。 |
| R4「fadtk FAD∞ 只消掉 m→∞ 部分」 | **WRONG** | 見 m1。有放回外插的截距等於整池 plug-in(iid frame MC:0.0422 對 0.0435)。 |
| R4「`FDinf_clips` 為修正版」 | **WRONG / 不完整** | 見 M1。reference 端偏差保留約 59–62%;n_c 小於有效維度時外插也不是線性。 |
| R5 bootstrap 覆蓋失效 | **VERIFIED** | MC:d=32,n=40 與 n=100,各 60 次、每次 200 個 bootstrap;95% percentile CI 涵蓋真值 0 的比例皆為 0/60,與作者的 0/100 一致。 |
| R6 變異分解 | **PARTIALLY WRONG** | 見 m11。推導顯示 prompt 在各 seed 間交叉重複使用時,少了 $\sigma_b^2/P$ 項。 |
| R7 KL 上界 | **VERIFIED**(數學);**UNVERIFIED**(外部定義) | 因為 $p_i\le1$、$q_i+\epsilon\ge\epsilon$,得 $\mathrm{KL}\le-\sum p_i\log(q_i+\epsilon)\le\log(1/\epsilon)=13.82$;下界約為 $-\log(1+527\epsilon)$。<br>stable-audio-metrics 與 audiocraft 的方向、視窗、ε 細節沒上網核對。 |
| R8 | 無數學主張 | MuQ 部分的框架錯誤,見 m2。 |
| R9 | PASS | 只陳述沒有資料。 |

### 統計實作逐項

| 項目 | 判定 | 說明 |
|---|---|---|
| `frechet` 的 trace sqrt | **VERIFIED** | • AB 與 BA 的非零特徵值相同,所以奇異時也成立;<br>• 測試中與 scipy `sqrtm` 一致;<br>• d=768、特徵值從 1e2 到 1e-6 的病態矩陣,與對稱 `eigh` 算法相差 ≤ 1.1e-8,虛部為 0。 |
| ddof | **VERIFIED** | `stats`、`fd_suff`、fadtk 式都用 ddof=1。 |
| KID | **VERIFIED** | U-statistic 無偏,核為 $(x\cdot y/d+1)^3$(Bińkowski)。 |
| 配對置換的交換單位 | **VERIFIED** | 同 prompt 內整段 clip(全部 frame)在 arm 與 reference 之間互換。<br>H0 下的檢定大小(d=8、24 對、prompt 效果共用,B=99):<br>• 兩次獨立跑,各 600 次模擬:α=.05 時拒絕率 0.038、0.052;<br>• 第一次 300 次模擬得 0.093,合計 82/1500 = 0.055,視為抽樣波動;<br>• `kid_perm` 拒絕率 0.067(300 次)。 |
| `boot_ci`、`sign_flip_p` | **VERIFIED** | 百分位 bootstrap 對平均值適用;sign-flip 為精確雙尾,n=3 時最小 p = 0.25。 |
| `fd_curve_clips` | **VERIFIED** | 兩端同 n、同 prompt 子集,與文件描述一致。 |
| `fd_bc_clips` | **VERIFIED**(定義一致) | 2D − mean(D*),兩端都以 clip 重抽,與文件定義相同。<br>但它本身也不是無偏:MC 殘留 17%(d=16)、26%(d=64),見 style s6。 |

---

## 3. Style 意見(說不出會怎麼壞,或只是表述問題)

- **s1.** R2 把二次式稱為 Hessian,式子本身正確。
- **s2.** `mc_reliability.py` docstring 的編號(R4 = KID、R5 含 paired difference)與文件不一致;paired difference 的部分沒有實作。
- **s3.** 快取鍵只用 `path|transform`,不含 extractor 版本與檔案內容雜湊。
  - 原地重生的 WAV 或改過的 extractor 會默默沿用舊特徵。
  - 每個 extractor 各有 2 筆 smoke 期快取(1 段 base、1 段 white_snr20),產生於 09:18–09:23,早於 `extract.py` 的 mtime(09:26)。這兩筆是否由不同版本的程式碼產生:**未驗證**。
- **s4.** `extract.py` 在純 CPU 的 signal 階段(約 47 分鐘)也持有 GPU mutex,會擋住 Phase IV。
- **s5.** `fd_inf_frames_fadtk_style` 的 min_n=500,小於 MERT 的 d=768。線性擬合包含了 n<d(共變異數秩不足)的點。這是承襲 fadtk 的做法。
- **s6.** `FDbc_clips` 在 n_c ≲ d 時同樣有殘留偏差。文件應明說:以 A0 為 reference 時,三種「修正版」都不是無偏,noise floor 才是校準基準。
- **s7.** `pair_arm` 沒有 assert sidecar 的 `example_id` 等於 wav 檔名(目前 216/216 成立)。
- **s8.** `paired_block` 只從第一個 clip 取得指標清單。
- **s9.** AIME「非獨立評估器」的註記只出現在 `BENCHMARK_RESULTS.csv`,`BENCHMARK_RESULTS_local.csv` 與 `COUNTERFACTUAL_SENSITIVITY.csv` 沒有。
- **s10.** 這台筆電是 S0 Modern Standby(`powercfg /a`)。
  - `SetThreadExecutionState(ES_SYSTEM_REQUIRED)` 能否擋住「關螢幕即進入待命」:**未驗證**。
  - 建議以系統管理員權限跑 `powercfg /requests` 確認,或改用 `PowerSetRequest(PowerRequestExecutionRequired)`。
- **s11.** MuQ 是(近)單位向量、d=512,三次核 KID 約等於 $(3/d)\|\Delta\mu\|^2$。
  - MC:兩者比值 1.01,即 KID 幾乎就是平均 embedding 距離。
  - 因此 R3 的 KID 合成結果(未正規化、d=32)不能直接套用到 KID-MuQ。

---

## 4. 資料完整性逐項(現有 manifest,只輸出彙總數)

| 檢查 | 結果 |
|---|---|
| 列數 / 去重後 uid | 1,656 / 1,576(cf 的 orig 列與 regen base 共用 80 個) |
| uid 重算不符 | 0 |
| `(set, uid)` 重複 | 0 |
| 空的 `example_id` / `training_seed` | 0 / 0 |
| `(set, seed, arm, transform, example_id)` 重複 | 0 |
| regen 各 arm 對 A0 | 6 組,每組 40/40 共同 prompt、40/40 同生成 seed、路徑都不同 |
| A0、A3、A6 的 s42 對 s45 | 40/40 共同 prompt,生成 seed 相同 0/40,所以虛無對成立 |
| 配對集 sidecar `example_id` 等於檔名 | 216/216 |
| 配對集各對同 id、同生成 seed | 每組 24/24 |
| 舊版(資料夾標籤)與新版 manifest 的 uid 集合 | 完全相同,所以 09:26 啟動的抽取涵蓋目前所有 uid |
| cf 每種變換的列數 | 14 種 × 80 |
