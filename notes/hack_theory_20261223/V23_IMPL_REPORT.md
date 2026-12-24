# v2.3 實作報告(g2_analyze、測試、模擬、GPU_SPEC)

規則來源:`V23_DECISIONS.md`。審查來源:`reviews/REVIEW_R5_g2_analyze.md`。寫作時沒有任何 G2 / E1 / E2b 分數。

## 1. 改動的檔案

| 檔案 | sha256 |
|---|---|
| `g2_analyze.py` | `e8b1b2c652aed9e678c432ee6efd3421dbed5be3d23f2bd75aaf3fa207814c97` |
| `test_g2_analyze.py` | `6397232aa537faae8ee53c84c11a9111d6b1e2c3cb2e0614bbf8de44223102b4` |
| `sim_g2_rules.py` | `999747ca699f2a627aceb3f5077bba9beb07ef7a0316b32118c7ade3dfbaee98` |
| `sim_g2_rules.out` | `93e4ba4b412412af25ef51d0f4bfc359124f82cfa94d817e9e720b2988df978b` |
| `GPU_SPEC.md` | `2b515ef471455ac9efbcd39136d062d4e39ebfd2e0fe3a302eb18ed683a88472` |

`e1_analyze.py`、`e2b_analyze.py` 與其測試沒有改(`g2_analyze` 的共用函式介面相容;`comparator` 對 5 個節點仍用等距的 λ)。
工作腳本在 `v23_work/`(修補腳本、改過路徑的變異腳本、變異輸出)。

## 2. 決策清單對照

| 決策 | 程式 | 測試(`test_g2_analyze.py`) |
|---|---|---|
| B1 六個節點 | `NODES`、`LAM`、`resolve` | 端到端:缺條件 → ERROR |
| B2 配對點 | `comparator` | 第 1 節、變異 `ge -> gt`、`last crossing` |
| B3 u0–u3 | `sigma_rows` | 3b;變異 u1 / u2 / u3 off 全被擋 |
| B4 兩種內插 | `sigma_rows` | 冪次線上 σ_up = 1;σ_up ≥ σ_lin ≥ σ_lo |
| B5 可檢定 | `analyse` | 3c:每個條件單獨造成無法檢定 |
| C1、C2 | `analyse` 的標籤 | 3c 的分界線與兩種內插分歧的例子 |
| C3 | `e1_criterion`、`overall` | 0.7 剛好通過、0.71 不通過;三個 checkpoint 的組合 |
| C4 | `dominance`、`useful`、`overall` | D_dom 各分支、標籤三種、計數、`dose_fad_monotone` |
| D1–D6 | `resolve`、`check_tags`、`same_audio*`、`load_arm` + `run`、`check_g2_map`、`options` | 端到端的 ERROR 路徑;`--g2-map` 通過與不符 |
| D7–D9 | 檔頭 `setdefault`、`say`、`main`、`describe` | 子行程測試(執行緒、編碼、寫不出去、exit code、reason) |

E3 的凸劑量線:λ = 0.15、0.3、0.65、0.85 的單純縮小 gate 都不是 SELECTIVE、不滿足 E1 條件、不是 USEFUL。

## 3. 變異檢查(`v23_work/mutate.py`,輸出 `mutate.out`、`mutate_rerun.out`)

- R5 的 35 個存活變異:存活 0(包含 e1 的 `<=`→`<`,由剛好 0.7 的邊界測試擋住)。改寫過的行,變異改指到 v2.3 的對應行,語意相同;沒有「套用不上」而略過的。
- 共跑 109 個變異(R5 腳本的加上約 50 個針對新規則的)+ 1 個未變異的對照。第一輪存活 2 個:
  1. `n dom branch2 next`(T 超過所有節點時多比了峰值右邊的節點):真的漏洞,補了一個測試,重跑後被擋住。測試檔在其他變異跑完之後只多了這一行。
  2. `n pow guard c_a`(冪次內插拿掉 c_a < 0 的檢查):等價變異。c_a ≥ 0 而 c_b < 0 時對數沒有定義,後面的 `isfinite` 與 `c_pow < 0` 會擋下,結果相同。
- 最後存活:1(等價變異)。

R5 存活變異逐一的結果(名稱同 `reviews/r5_tests/mutate.out`):

| 變異 | v2.3 |
|---|---|
| `SEL .8->.75` | 殺掉 |
| `E1 .7->.8` | 殺掉 |
| `UNDEF .05->1` | 殺掉 |
| `e1 <= -> <` | 殺掉 |
| `e1 ignores testable` | 殺掉 |
| `e1 uses CI upper` | 殺掉 |
| `branch2 last tie` | 殺掉 |
| `sigma: drop gate_m3_ok` | 殺掉 |
| `sigma: drop und` | 殺掉 |
| `full_m3_ok true` | 殺掉 |
| `base not resampled` | 殺掉 |
| `CI 90%` | 殺掉 |
| `CI 99%` | 殺掉 |
| `useful rho .5->.8` | 殺掉 |
| `useful rho .5->0` | 殺掉 |
| `useful b always` | 殺掉 |
| `useful b point` | 殺掉 |
| `useful = a or b` | 殺掉 |
| `useful never` | 殺掉 |
| `useful count 1` | 殺掉 |
| `H1 line` | 殺掉 |
| `H1 ignores high06` | 殺掉 |
| `H1 all->any` | 殺掉 |
| `H1 contrary by 1` | 殺掉 |
| `H2 by point/any upper` | 殺掉 |
| `H2 overall 1` | 殺掉 |
| `H3 intersect` | 殺掉 |
| `H4b swapped` | 殺掉 |
| `H4b contradicted` | 殺掉 |
| `same_audio .5` | 殺掉 |
| `dup prompt off` | 殺掉 |
| `prompt set off` | 殺掉 |
| `arm prompts off` | 殺掉 |
| `boot default` | 殺掉 |
| `seed ignored` | 殺掉 |

## 4. 模擬(`sim_g2_rules.py` → `sim_g2_rules.out`)

每格 200 次、B = 1000;三個 checkpoint 的格子每格 100 次。以下是百分比,每欄三段 = 各臂獨立雜訊 0.05 / 0.15 / 0.40,每段 = 6 種劑量形狀的最小–最大。

| 情況 | 判「有選擇性」 | 判「沒有選擇性」 | 無法檢定 | 滿足 E1 條件 |
|---|---|---|---|---|
| 假 gate,λ = 0.10 | 0 / 0 / 0–0.5 | 0 / 0 / 0 | 100 / 99–100 / 97.5–100 | 0 / 0–0.5 / 0–2 |
| 假 gate,λ = 0.15 | 0–4 / 0–1.5 / 0–0.5 | 0–94.5 / 0–5.5 / 0 | 0–86 / 50–98.5 / 84–100 | 0–21.5 / 0.5–11.5 / 0–8 |
| 假 gate,λ = 0.20 | 0–2.5 / 0–2 / 0–1 | 0–99.5 / 0–36.5 / 0–2 | 0–24.5 / 0.5–86 / 46.5–99 | 0–38.5 / 0–26 / 1–13 |
| 假 gate,λ = 0.30 | 0 / 0–1.5 / 0–3 | 0–100 / 0–68 / 0–16.5 | 0 / 0–33 / 3.5–86.5 | 0–13 / 0–29 / 4–27.5 |
| 假 gate,λ = 0.45 | 0 / 0 / 0–2.5 | 13–100 / 6–94 / 1–30 | 0 / 0 / 0–23.5 | 0 / 0–10 / 0.5–29.5 |
| 假 gate,λ = 0.65 | 0 / 0 / 0–0.5 | 77.5–100 / 17–100 / 7–56.5 | 0 / 0 / 0–3 | 0 / 0 / 0–14.5 |
| 假 gate,λ = 0.85 | 0 / 0 / 0 | 99.5–100 / 29.5–100 / 12.5–72 | 0 / 0–1 / 11–49.5 | 0 / 0 / 0–1 |
| σ = 0.4,ρ = 0.27 | 0–100 / 0–100 / 0–31.5 | 0 / 0 / 0 | 0–100 / 0–100 / 20.5–100 | 0–100 / 0–100 / 0–76 |
| σ = 0.4,ρ = 0.45 | 20.5–100 / 5–100 / 2–81 | 0 / 0 / 0 | 0–1.5 / 0–69 / 0–90.5 | 81–100 / 24.5–100 / 8–99 |
| σ = 0.4,ρ = 0.70 | 100 / 70.5–100 / 19.5–98 | 0 / 0 / 0 | 0 / 0 / 0–7 | 100 / 98–100 / 75.5–100 |
| σ = 0.5,ρ = 0.27 | 0–100 / 0–89.5 / 0–20 | 0 / 0 / 0 | 0–100 / 0–100 / 17–100 | 0–100 / 0–99.5 / 0–70.5 |
| σ = 0.5,ρ = 0.45 | 19.5–100 / 4.5–100 / 2.5–57 | 0 / 0 / 0 | 0–3.5 / 0–62.5 / 0–89 | 73–100 / 28.5–100 / 10–93 |
| σ = 0.5,ρ = 0.70 | 100 / 47.5–100 / 12.5–85 | 0 / 0 / 0 | 0 / 0 / 0–8.5 | 100 / 91.5–100 / 72.5–99 |
| σ = 0.7,ρ = 0.27 | 0–86 / 0–18 / 0–6 | 0–0.5 / 0–0.5 / 0 | 0–100 / 0–100 / 18–100 | 0–50 / 0–56 / 0–41.5 |
| σ = 0.7,ρ = 0.45 | 3.5–100 / 5.5–46 / 2.5–10 | 0 / 0–1.5 / 0–2 | 0–2.5 / 0–59 / 0–87 | 49.5–55.5 / 36–54.5 / 10.5–53 |
| σ = 0.7,ρ = 0.70 | 49.5–100 / 7.5–86.5 / 4–16.5 | 0 / 0 / 0–1 | 0 / 0 / 0–8.5 | 45–54.5 / 48–55.5 / 42–54 |
| σ = 0.9,ρ = 0.27 | 0–2 / 0–3.5 / 0–1.5 | 0–93.5 / 0–25 / 0–4 | 0–100 / 0–100 / 22–100 | 0–28 / 0–28.5 / 0–23 |
| σ = 0.9,ρ = 0.45 | 0 / 0–2 / 0–3 | 1.5–100 / 0–46.5 / 0–7.5 | 0–4.5 / 0–59 / 0–87.5 | 0–29.5 / 0–25.5 / 3.5–39.5 |
| σ = 0.9,ρ = 0.70 | 0 / 0–1.5 / 0–1 | 3–100 / 2.5–78 / 2–22.5 | 0 / 0 / 0–7 | 0 / 0–7 / 2–31.5 |

| 三個 checkpoint | `e1_go` | H4 成立 |
|---|---|---|
| 假 gate,λ = 0.15 | 0–8 / 0–5 / 0–2 | 0 / 0 / 0–1 |
| 假 gate,λ = 0.30 | 0–5 / 0–22 / 0–16 | 0 / 0–1 / 0–1 |
| σ = 0.4,ρ = 0.27 | 0–100 / 0–100 / 0–80 | 0–100 / 0–100 / 0–34 |
| σ = 0.4,ρ = 0.45 | 73–100 / 21–100 / 4–100 | 11–100 / 1–100 / 0–92 |

假 gate 的 USEFUL 誤判率(λ = 0.65、0.85,共 36 格):全部 0 %。

程式印出的驗收數字(原文):

```
acceptance numbers
fake gates, idio 0.05: max SELECTIVE rate 0.040 (q 0.6, p 3, lam_g 0.15)
fake gates, idio 0.15: max SELECTIVE rate 0.020 (q 1.0, p 3, lam_g 0.20)
fake gates, idio 0.40: max SELECTIVE rate 0.030 (q 1.0, p 3, lam_g 0.30)
fake gates, max SELECTIVE rate per shape: q1.0 p1 0.005, q1.0 p2 0.010, q1.0 p3 0.030, q0.6 p1 0.005, q0.6 p2 0.015, q0.6 p3 0.040
fake gates, idio 0.05: max E1 met rate 0.385 (q 0.6, p 3, lam_g 0.20)
fake gates, idio 0.15: max E1 met rate 0.290 (q 1.0, p 3, lam_g 0.30)
fake gates, idio 0.40: max E1 met rate 0.295 (q 0.6, p 3, lam_g 0.45)
fake gates, max E1 met rate per shape: q1.0 p1 0.125, q1.0 p2 0.275, q1.0 p3 0.350, q0.6 p1 0.130, q0.6 p2 0.260, q0.6 p3 0.385
true sigma .4, rho all: SELECTIVE 0.000/0.553/1.000, E1 met 0.000/0.709/1.000, UNTESTABLE 0.000/0.260/1.000 (min/mean/max)
true sigma .4, rho 0.27: SELECTIVE 0.000/0.220/1.000, E1 met 0.000/0.343/1.000, UNTESTABLE 0.000/0.629/1.000 (min/mean/max)
true sigma .4, rho 0.45: SELECTIVE 0.020/0.586/1.000, E1 met 0.080/0.809/1.000, UNTESTABLE 0.000/0.147/0.905 (min/mean/max)
true sigma .4, rho 0.70: SELECTIVE 0.195/0.854/1.000, E1 met 0.755/0.975/1.000, UNTESTABLE 0.000/0.004/0.070 (min/mean/max)
fake gates, USEFUL rate at lam .65 / .85: max 0.000 / 0.000
three checkpoints, fake gates: max e1_go 0.22, max H4 SUPPORTED 0.01
three checkpoints, true sigma .4, rho 0.27: e1_go 0.000/0.316/1.000, H4 SUPPORTED 0.000/0.208/1.000 (min/mean/max)
three checkpoints, true sigma .4, rho 0.45: e1_go 0.040/0.780/1.000, H4 SUPPORTED 0.000/0.571/1.000 (min/mean/max)
```

**要請架構者看的一點**:E1 條件只看 σ_up 的點估計 ≤ 0.7,所以單純縮小的 gate 也會通過:單一 checkpoint 最高 38.5 %(λ = 0.20、q = 0.6、p = 3、雜訊 0.05),三個 checkpoint 的 `e1_go` 最高 22 %(只模擬 λ = 0.15、0.30;λ = 0.20 沒有依規格模擬三個 checkpoint)。H4 的誤判很低(三個 checkpoint 最高 1 %)。我沒有因此改任何規則。

模擬為了速度用等值的 `ci_fast`、`tables_fast` 取代 `g2_analyze` 的 CI 與重抽權重計算;每次執行開頭 `self_check()` 會在 18 格上逐項核對與原函式相同(相對誤差 1e-6),不同就停。判定規則本身直接呼叫 `g2_analyze.analyse` 與 `overall`。

## 5. 解讀與偏離(都取較保守的一邊)

1. u1 照字面:T 剛好等於 `scale0125` 的 ΔM3 也算第一段(a = Base),無法檢定。
2. B5 的「c_lin 的 CI 只用有定義的重抽」:u3 已經把 c_lin ≥ 0 的重抽拿掉,照字面做這個條件幾乎必過。實作改用所有算得出 c_lin 的重抽(保留 u3,只排除 u0–u2),比較嚴。
3. D_dom 沒有定義(T ≤ 0)的重抽:CI 用有定義的重抽,點估計也必須有定義;不另設 5 % 上限,但輸出 `undefined_fraction`。條件 (a) 已限制 T ≤ 0 的比例。
4. `file_hashes_verified` 只有在每個檔案都和一個記錄值比對過才是 true(來自 `--g2-map` 或主對照表);`--g2-map` 裡缺任何一個 sha256 → ERROR。
5. D1:多出來的條件、`--e1-control` 不在表裡,都改成 ERROR。
6. D6:選項缺值、選項重複、`--boot` < 1、多餘的位置參數也是 ERROR;前兩個參數以 `--` 開頭視為參數不足(印用法、exit 2)。
7. 冪次內插算不出有限值或 ≥ 0 時,退回直線值。
8. D4 對檔案裡任何 model 的重複鍵(k = 0)都檢查;由 `g2_analyze.run` 丟錯,`load_arm` 只回報,所以 e1 / e2b 的行為不變。
9. 輸出欄位改名:`useful` 變成有 `label` 的物件;合成的 `candidate_mitigation` 變成 `useful_gates[g].label`。讀舊欄位的下游要改。
10. FAD 缺值時 `dose_fad_monotone` 是 null。
11. JSON 寫不出去時,同路徑的舊檔會留在原處(原本就這樣)。

## 6. 規格不一致的處理

依架構者 12/24 的指示,已改成與 v2.3 一致:§2.1 與 §6 表格的 9 種條件(時數未重估,生成量約增加 11%)、§7 第 2 項的四個縮小條件、§8 的四個內部點與「$\sigma_{\rm up}$ 的 CI 上界」。

沒有改(列出供決定):

- §4 的 $R'$「三個分支與 §2.4 相同」:依指示先不動。§2.4 的 σ 已取消分支 2;`e1_analyze.py` 仍照該句括號裡的做法。
- §2.1「縮小會被默默還原,三個條件全部等於 `full`」:這是描述舊問題的句子,現在縮小條件是四個。

## 7. 測試狀態

- 重開機後,三個測試檔各連跑 2 次,全部 "all checks passed"。之前 `test_g2_analyze.py` 另外同時跑 6 份,也全過。
- 01:5x 有一次 `test_g2_analyze.py` 出現 AssertionError。原因不是程式也不是亂數:那次我在外面套了 `timeout 110`,機器忙、超過時限,`timeout` 殺掉測試正在呼叫的 `g2_analyze.py` 子行程,於是 `call()` 的 `assert p.returncode == 0` 失敗,而且 stderr 是空的。用 `timeout 15` 可以重現同一個 traceback。
- 沒有改程式,也沒有放寬任何斷言。跑這個測試時不要套短的時限(閒置約 1 分鐘,忙碌時可達數分鐘)。
- 模擬完整跑了三次:兩次在加上檔頭與續跑功能之前,一次是定稿版(6 個 worker)。三次的表格與摘要逐位元相同。
- 定稿版 `sim_g2_rules.py` 比前兩次多了:檔頭印兩個 sha256;每完成一格就寫進 `v23_work/sim_cells.jsonl`,中斷後可續跑(程式的 sha256、R、R3 不同就不沿用)。抽樣、雜訊、規則都沒動。

## 8. 未驗證

- 真實 G2 資料與 `W33_G2_MAP` 實際產生的 `g2_map.json`:未驗證(只用合成檔案測過)。
- 全量大小(3 × 10 臂、128 維、2000 次)的執行時間:未驗證(依指示不在本機跑)。
- 變異檢查沒有在最後整套重跑:完整一輪之後,`g2_analyze.py` 沒有再改,測試檔只多一行斷言;重跑的是對照與那一個存活變異。
- 沒有獨立的第二人審查這一版。
