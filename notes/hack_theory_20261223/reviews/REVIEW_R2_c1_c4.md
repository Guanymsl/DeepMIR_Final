16 個 finding(0 blocker、6 major、10 minor;最嚴重的先)

審查日期 2026-12-23。範圍:C1、C4 的程式與預註冊。沒有連遠端、沒有提交工作、沒有改被審查的檔案。
測試腳本與 log 在 `reviews/r2_tests/`(`t_c1`、`t_c4`、`t_submit.log`、`t_multihead.log`)。

## 五個項目的結論

| 項目 | 結論 | 證據 |
|---|---|---|
| 1 C1 | 程式照 docstring 做,標籤 MIXED 重推一致;但標籤不穩,且沒有做到「同 M3」比較 | 由 c1.json 重算;函式用合成資料執行 |
| 2 c4_analyze | 判定規則實作正確(唯一出入是 m1 的條文寫法) | 27 個合成案例實跑 |
| 3 c4_multihead | 串接順序、eval、`wn` PASS;resume 有 3 個小漏洞 | 前三項讀碼;resume 用 stub 實跑 |
| 4 submit_cpu | 不會取消別人的工作;有 3 條留下 PENDING 的路徑 | 假的 squeue/sbatch/scontrol/scancel 實跑 |
| 5 C4 邏輯 | M0 不是乾淨的對照,§1 與設定檔不符 | 讀 final_configuration.json |

## Major

**M1. C1 的 MIXED 由 Monte Carlo 雜訊決定**(`c1_select_vs_rl.py:228, 281`;`out/c1.json`)
s44 的 ratio = 0.50087,門檻 0.5。null FAD 只要 > 6.9360 就變 NOT_FALSIFIED;實際抽到 6.9339,標準誤 0.0305,差距只有 0.07 個標準誤。
同檔其他 6 個 null 估計中 2 個(6.9604、6.9615)會翻標籤。以 7 個估計的平均為中心,換 seed 的翻轉機率約 0.38。
修法:draws 加到幾千以上,並寫明 s44「在門檻上」。

**M2. 標籤取決於 ratio 的寫法**(`c1_select_vs_rl.py:23, 247`;`THEORY.md:86`)
THEORY 的 P1 原文比的是 FAD 損失本身;C1 改成每單位 M3 的斜率(docstring 有寫明,但是在看過部分表格數字之後定的)。

| 寫法 | s43 | s44 | 標籤 |
|---|---|---|---|
| 照程式(FAD 對 k0、M3 對池平均) | .270 | .501 | MIXED |
| RL 兩項都對 k0 | .282 | .524 | MIXED |
| RL 兩項都對 null | .279 | .529 | MIXED |
| 選擇與 RL 全部對 k0 | .305 | .555 | MIXED |
| 原始損失比,對 k0 | .235 | .468 | NOT_FALSIFIED |
| 原始損失比,對 null | .243 | .494 | NOT_FALSIFIED |

沒有任何寫法得到 FALSIFIED。s44 的 CI 是 [0.31, 1.71],分不出 0.5 的哪一邊。

**M3. 兩個判定臂都沒有配對到同一 M3**(`c1_select_vs_rl.py:135-137`;`c1.json` matched=false)
RL 的 M3(.396、.312)都高於 best-of-32(.238),所以 a*=inf,「同 M3 水準」的比較沒有發生。
斜率正規化假設 FAD 對 M3 是線性,但選擇曲線是凸的:局部斜率由 0.04(a 1→2)升到 4.4(a 64→inf),平均只有 1.15。外推到 RL 的 M3 時,選擇的代價被低估,偏向 NOT_FALSIFIED。
結論只能寫「在 best-of-32 能到的範圍內」,不能寫「同 M3 下」。

**M4. squeue 一次失敗就把 PENDING 的工作當成已結束**(`submit_cpu.sh:56-57`)
`|| true` 讓失敗變成空字串,接著印 FINISHED 並 exit 0。stub 實跑:rc=0,工作仍是 PENDING,沒有 scancel。後果正是腳本要避免的:GPU controller 讓路。
修法:squeue 成功且為空才算結束。

**M5. 75 秒迴圈中腳本被中斷會留下 PENDING**(`submit_cpu.sh:51-60`)
沒有 trap。stub 中送 TERM:工作留在 PENDING,沒有 scancel。實際情況是 SSH 斷線或上層 timeout。
修法:sbatch 之後設 `trap` 處理 EXIT/INT/TERM/HUP,確認 RUNNING 後才解除。

**M6. M0 不是「只有偏好損失」的乾淨對照,§1 有事實錯誤**(`C4_PREREG.md` §1;`study/final_configuration.json`)
§1 說 M0–M3 都是 300 次更新、「差別只在兩個 robustness 項」。設定檔中 M0 選用的是第 21 epoch、**210** 次更新(相對 L2 1.08 %),M3 是第 30 epoch、300 次(1.42 %);挑選準則是 `robustness_aware`,M0 按原始準則會是第 29 epoch。
後果:ρ<1 可能只是 M0 少訓練 30 %;M0 也已間接用到劣化資料。「M0_best.pt 就是 selected 那個」未驗證。
修法:更正 §1 並列為限制;INDUCED 不能直接歸因於 robustness 項。

## Minor

- **m1**(`C4_PREREG.md` §4;`c4_analyze.py:105`):條文「不是預期符號**且** CI 不含 0 → N/A」與程式「符號對且 CI 不含 0,否則 N/A」不同。合成案例 M3 符號對但 CI 含 0:程式給 N/A、整體 MIXED;照條文字面是 INHERITED。程式比較合理,應在讀分數前用修正案改條文。
- **m2**(`c4_analyze.py:153, 166`):S3 整個 prompt 缺掉時不報錯,用 49 個 prompt 照樣出整體判定(實跑 INHERITED)。S1 重複列則由最後一列覆蓋(實跑 ρ 1.00 變 1.14)。應檢查 50×16、100×3 的列數。
- **m3**(`c4_multihead.py:105-110`):第一筆寫出前被砍,留下 0 byte 的 CSV;續跑不寫 header,第一筆資料變成欄名(stub 重現:11 列、12 個向量)。後續分析會因缺欄中止,不會默默算錯。
- **m4**(`c4_multihead.py:80-83, 92-104`):續跑之間出現 `tunejury.pt`,新列多一欄但 header 是舊的,`clap_cos` 裝到 tunejury 分數、`ref_m3` 裝到 clap_cos(stub 重現,rc=0)。m0–m3 不受影響。另外 §5 說下載後「幾秒就能補上」,但已完成的 CSV 重跑不會補算,需要另寫腳本。
- **m5**(`c4_multihead.py:95-96`):CSV 最後一列被截斷但向量完整時不會被發現(stub 重現)。因為先寫向量、CSV 每列都 flush,發生機率低。
- **m6**(`submit_cpu.sh:25-26, 31, 60`):送出前 squeue 失敗會被當成沒人在等而照樣送出(stub 重現);scancel 失敗也會留下 PENDING(stub 重現,rc=1)。保留量只在送出時檢查,工作可晚最多 75 秒才啟動,期間別人的工作可能先佔用(未驗證)。
- **m7**(`c1_select_vs_rl.py:23, 247`):同一個比值中,FAD_RL 對 k0、dM3_RL 對池平均(k0 的 M3 低 0.053)。docstring 沒定義 dM3_RL。本次不改標籤。
- **m8**(`THEORY.md:86` 對 C1):THEORY 的 P1 還包含 KL-PaSST 與 14 個特徵;C1 的規則只用 FAD 與 centroid。CI 只含 prompt 抽樣,不含訓練 seed 的變異。
- **m9**(`C4_PREREG.md` §3 Q2):低通是 M1–M3 的訓練劣化,8000 與 6000 Hz 都在訓練範圍內,robustness 項會把 lp6000 的分數往下壓,所以 Q2 事前就很難得到 INDUCED,ρ≥0.7 的診斷力弱(ρ=2 也記 INHERITED)。lp6000 又是在同一批音檔上看到 M3 的高點後選的。
- **m10**(`C4_PREREG.md` §5):沒有「同樣訓練、只換 seed」的 head 當雜訊底線。§5 承認 optimizer's curse,但規則仍允許單憑低 ρ 記 INDUCED。

## 已檢查、沒有問題

- C1:權重和為 1;level(4) = 0.9961,模擬 4 取最大 = 0.9963;`match_a` 在範圍內、上、下都正確;FAD 與 `expr4/eval.py` 相同(相對差約 1e-15,含重複 prompt)。best-of-32 與 Base 的表格重現檢查全部通過。centroid 同號成立。
- **修正案 1 對 3.72 的解釋成立**:本機設定檔與 registry 都顯示 `P2_Q4_modern_base_s42` 是正式 NFT s42。該值不進 `checks.ok`,也不進任何結果,C1 數字不受影響。「池 k0 與 D100 Base 逐位元相同」的 sha256 在遠端,未驗證。
- c4_analyze:M0 效果為 M3 的 .5/1/0/−1 倍得到 PARTIAL/INHERITED/INDUCED/INDUCED,ρ 完全還原;.71/.69、.31/.29 落在門檻正確一側。各 head 不同尺度與平移不影響結果;Q3 負號處理正確;被誤標的 S1 base 列確實不進 Q1。
- M3 效果為 0 或反號:N/A。分母近 0 時 ρ 點值會到 1e16,但標籤已是 N/A,只有報表難看。
- 缺 S1、identity、S3 單列或 NaN:中止。缺 lp6000 或 NaN:整體 PENDING。
- multihead:順序為 CLAP 音訊、MERT、CLAP 文字,與 `TeamRM._score` 相同;`load_head` 有 eval;1e-4 檢查能抓到順序錯誤。中途被砍再續跑,向量檔與不中斷時逐位元相同。
- submit:已配置 8 顆可送、9 顆拒絕(16 顆節點);scontrol 失敗會拒絕;scancel 只用自己 sbatch 回傳的 jid。

## 風格(不算 finding)

- `c4_run.sh:21` 最後的 full 分析失敗時,腳本仍以 rc 0 結束(最後一行是 echo);看 `.rc_` 檔會誤以為成功。

## 沒做的

- 沒有真實 VGGish 特徵與 C4 分數,所以沒有重跑 C1 的 FAD,也沒有用新 seed 實測 M1 的翻轉(0.38 是常態近似)。
- multihead 用假的編碼器與 head 測試;真實 adapter 只讀碼。Slurm 行為(backfill、requeue、CPU 進位)未驗證。
