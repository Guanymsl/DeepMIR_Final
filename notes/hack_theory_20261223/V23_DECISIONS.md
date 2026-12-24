# v2.3 決策清單(架構者寫給實作者;對應審查 R5 的 F1–F14)

寫於 2026-12-23 約 16:55Z,任何 G2 音檔或分數產生之前(叢集上還沒有 W33 資料夾)。
這份檔案是 v2.3 的規則來源:`GPU_SPEC.md` 與 `g2_analyze.py` 要照它改。記號沿用 `GPU_SPEC.md` v2.2 的 §2.4–§2.6。
沒有列在這裡的規則一律不變(H1、H2、H3、計數規則、bootstrap 做法、E1 的 0.7 線、H4 的 0.8 線)。

## A. 生成端(已與研究對話確認,使用者 12/23 16:4xZ 在研究對話同意)

A1. 新增劑量條件 `scale0125`(LoRA × 0.125),三個 checkpoint 都生成,放在同一個 G2 item 內、共用該 item 的 Base。
    每個 checkpoint = Base + 9 種條件 = 1000 首;三個共 3000 首,另有檢查用的 152 首。對照表每個 checkpoint 10 個資料夾。
A2. S7 的分工:`W33_CHECK` 維持三個 scale(152 首不變)。`scale0125` 的檢查在三個 G2 item 內做、不多生成:
    (i) `lora_B` 的範數比 = 0.125(相對誤差 ≤ 1e-5)、`lora_A` 不變;(ii) 每首記錄套用後 state 的 sha256;
    (iii) 生成後用前 10 題,與 `scale025`、`scale050`、`scale075`、`full`、以及同 item 的 Base 比相對 RMS。
    與四個較大倍率的比對:`W33_G2_CTL_s42` 用 v2.2 的門檻(≥ 1e-2,10 題至少 9 題);兩個 weak item 只記錄數字,音檔完全相同才判 FAIL。
    與 Base 的比對:三個 item 都只記錄數字、不設門檻(12.5 % 的效果若真的很小,那是結果不是錯誤;「沒掛上 LoRA」由 (i)、(ii) 擋住)。
    數字記在各 item 的 `checks.json`。

## B. 劑量線與 σ(F1、F5、F10)

B1. 劑量線節點(必要,少一個就 ERROR):λ = 0, 0.125, 0.25, 0.5, 0.75, 1 = `base`, `scale0125`, `scale025`, `scale050`, `scale075`, `full`。
B2. gate g 的配對點照舊由 T = ΔM3(g) 決定(第一次達到 T 的最小 λ,線段內線性內插)。令跨過 T 的線段是節點 a → b(y_a < T ≤ y_b)。
B3. σ 沒有定義的情況(每次重抽各自判斷;點估計也一樣):
    (u0) T ≤ 0;
    (u1) 配對點落在第一段(a = Base):低於最小的實測劑量點,沒有實測資料可以內插;
    (u2) T 大於所有劑量節點的 ΔM3:gate 拿到的 reward 比任何實測倍率都多,沒有對手;
    (u3) 線性內插的對手值 c_lin ≥ 0(配對到的劑量點沒有變暗)。
    v2.2 的「分支 2 取 ΔM3 最大的節點當 σ 的對手」取消(F5:真正的峰在節點之間時並不保守)。
B4. 節點之間有兩種內插(a、b 都是實測劑量點):
    - 直線:c_lin = c_a + w (c_b − c_a),w = (T − y_a)/(y_b − y_a)。
    - 冪次:只在 y_a > 0、c_a < 0、c_b < 0 時有定義。γ = ln(c_b/c_a) / ln(y_b/y_a),c_pow = c_b (T/y_b)^γ(通過兩個端點)。
    s_lin = Δc(g)/c_lin;s_pow = Δc(g)/c_pow(沒定義時 s_pow = s_lin)。
    σ_up = max(s_lin, s_pow),σ_lo = min(s_lin, s_pow)。另報 σ_lin = s_lin(v2.2 的定義,只做描述)。
    理由:變暗對 reward 若是凸的(γ > 1),直線會高估對手的變暗、低估 σ;冪次內插對任何 c ∝ y^γ 的曲線是精確的。
    「σ 小」的主張用 σ_up,「σ 大」的主張用 σ_lo,兩個方向都取對主張不利的那個。
B5. 可檢定(全部要滿足;否則該 gate 的 σ 與依賴它的標籤記「無法檢定」,並在 `why_untestable` 列出原因):
    - ΔM3(g) 的 CI 下界 > 0;
    - 點估計有定義(不是 u0–u3),而且 c_lin 的點估計 < 0(F10:查符號,不是查「不等於 0」);
    - c_lin 的 CI 上界 < 0(只用有定義的重抽);
    - 沒有定義的重抽(u0–u3 合計)≤ 5 %。輸出要分別給 u0、u1、u2、u3 的比例。
    CI = 有定義的重抽的 percentile(2.5、97.5)。

## C. 標籤(F1、F12)

C1. H4(每個 checkpoint,看 `low06`):
    - 有選擇性 SELECTIVE:σ_up 的 CI 上界 < 0.8;
    - 沒有選擇性 NOT_SELECTIVE:σ_lo 的 CI 下界 > 0.8(其中 σ_up 的 CI 上界 < 1 的另標 NOT_SELECTIVE_SMALL_DIFFERENCE);
    - 不確定 UNCERTAIN:其餘;無法檢定 UNTESTABLE:B5 不滿足。
    合成規則不變(≥ 2 個 SELECTIVE → SUPPORTED;≥ 2 個 NOT_SELECTIVE* → FALSIFIED;可檢定少於 2 個 → UNTESTABLE)。
C2. H4b(看 `high06`):σ_lo 的 CI 下界 > 1 → AS_PREDICTED;σ_up 的 CI 上界 < 1 → CONTRADICTED。
C3. E1 的單一 checkpoint 條件:`low06` 可檢定,且 **σ_up 的點估計 ≤ 0.7**。
    `e1_go` = 控制組 checkpoint 滿足,而且另外兩個中至少一個滿足(不變)。
C4. USEFUL(F3、F5、F12)改成「贏過實測的縮小臂」,不再用內插:
    (a) 不變:ΔM3(g) 的 CI 下界 > 0,且 ρ_M3(g) 的點估計 ≥ 0.5。
    (b) D_dom(g) = ΔFAD(g) − min(ΔFAD(a), ΔFAD(b)) 的 CI 上界 < 0。a、b 是跨過 T 的線段兩端(每次重抽重新決定;
        a 可以是 Base,ΔFAD(Base) = 0);T 大於所有節點時只比 ΔM3 最大的那個節點(並列取 λ 最小);T ≤ 0 時沒有定義。
        意思:gate 的 reward 不比節點 a 少,FAD 卻比它相鄰的兩個實測縮小臂都低。對單純縮小的 gate,只要 FAD 沿劑量線不遞減,
        D_dom ≥ 0,不會誤判。
    標籤:ΔM3(full) 的 CI 下界 ≤ 0 → UNTESTABLE;否則 (a) 且 (b) → USEFUL;其餘 NOT_USEFUL。
    合成:同一個 g 在 ≥ 2 個 checkpoint USEFUL → 候選緩解;可檢定少於 2 個 → UNTESTABLE。
    v2.2 的 D_FAD(內插)保留在輸出裡,改名 `D_FAD_interp`,只做描述。另輸出 `dose_fad_monotone`(劑量節點的 ΔFAD 點估計是否不遞減)。

## D. 輸入檢查(F2、F6、F9、F14)與介面(F7、F8、F13)

D1. 對照表必須剛好 3 個 checkpoint,其中一個是 `--e1-control` 指定的名稱;每個 checkpoint 必須剛好有 Base + 9 種條件。
D2. `model` 標籤:Base 必須是 `base`;非 Base 臂必須以 `@<條件名>` 結尾;同一 checkpoint 各臂的 `@` 之前相同;不同 checkpoint 之間不同。
D3. 音檔 sha256:每個臂的每一首都要有非空的 sha256,否則 ERROR(不再跳過)。同一 checkpoint 內任兩個臂(含 Base)相同的比例 > 10 % → ERROR(不變)。
    不同 checkpoint 的非 Base 臂之間相同的比例 > 10 % → ERROR(Base 與 Base 相同是允許的)。
D4. `_features.npz` 裡同一個(model、prompt、k = 0)出現兩次 → ERROR。
D5. 新選項 `--g2-map PATH`(選用):讀 `W33_G2_MAP` 的 `g2_map.json`,核對每個 checkpoint、每個條件的資料夾與主對照表一致,
    而且 `per_clip.csv`、`_features.npz` 的 sha256 等於該檔記錄的值;不符 → ERROR。輸出 `file_hashes_verified`(true / false)。
D6. 選項:不認得的選項 → ERROR。`--boot` < 1000:照算,但頂層 `e1_go` 一律 false、`reason` 開頭寫明原因,另給 `e1_go_computed`(測試用)。
D7. 在 import numpy 之前把 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 用 setdefault 設成 2。
D8. `main` 的所有 print 都不能因編碼丟例外(用 ASCII 安全的輸出);JSON 寫不出去時印原因、exit 0。參數不足時維持印用法、exit 2。
D9. 頂層 `reason` 要列出每個 checkpoint 的 `low06`:可檢定與否、σ_up 的點估計與 CI、是否滿足 E1 條件。

## E. 測試(F4)

E1. 更新既有測試以符合新規則。
E2. `reviews/REVIEW_R5_g2_analyze.md` 列的 35 個存活變異,除了 e1 的 `<=`→`<`(只在剛好等於 0.7 時有差,補一個邊界測試即可)之外,
    新測試都要能擋住。`reviews/r5_tests/` 有審查者的變異腳本:**唯讀**,複製到自己的工作資料夾再用,回報存活數。
E3. 新規則各自要有測試:u1、u2、u3 各自造成無法檢定;凸的劑量線下單純縮小的 gate(λ = 0.15、0.3、0.65、0.85)不會被判 SELECTIVE、
    不滿足 E1 條件、不是 USEFUL;σ_up ≥ σ_lin ≥ σ_lo(Δc(g) < 0 時);c ∝ y^γ 的無雜訊劑量線上 σ_up 對單純縮小的 gate 等於 1;
    D1–D6 每一條的 ERROR 路徑;`--g2-map` 的通過與不符。
E4. `test_e1_analyze.py`、`test_e2b_analyze.py` 必須照樣通過(這兩個腳本 import `g2_analyze`;它們的規則不准改,呼叫介面變了就改呼叫處)。

## F. 模擬(取代 v2.2 的操作特性表)

`sim_g2_rules.py` 改寫後重跑,輸出 `sim_g2_rules.out`(純文字表格)。每格 200 次、單一 checkpoint;另外對標 ★ 的格子直接模擬三個獨立 checkpoint 的 `e1_go` 與 H4 合成標籤(每格 100 次)。
- 劑量曲線形狀:M3 ∝ λ^q,q ∈ {1, 0.6};變暗 ∝ λ^p,p ∈ {1, 2, 3};FAD ∝ λ²。各臂獨立雜訊 idio ∈ {0.05, 0.15, 0.40}(定義沿用現有腳本)。
- 假 gate(真值 σ = 1,就是單純縮小):λ ∈ {0.10, 0.15★, 0.20, 0.30★, 0.45, 0.65, 0.85}。
- 真 gate:與劑量配對點相比變暗只有 σ_true ∈ {0.4★, 0.5, 0.7, 0.9} 倍,reward 落點 ρ_M3 ∈ {0.27★, 0.45★, 0.70}。
- 每格報:SELECTIVE、NOT_SELECTIVE、UNCERTAIN、UNTESTABLE 的比例,E1 條件滿足率;假 gate 另報 USEFUL 率(λ = 0.65、0.85)。
驗收用的數字:假 gate 的 SELECTIVE 率與 E1 條件滿足率(各形狀、各雜訊的最大值);σ_true = 0.4 的 SELECTIVE 率與 E1 條件滿足率(範圍)。
這些數字不設通過門檻,照實回報;我看了再決定規則要不要再調。

## G. 規格文字(`GPU_SPEC.md` → v2.3)

G1. 標題與版本、「v2.3 相對 v2.2 的改動」清單(R5-1 … R5-14,各一行)。
G2. §2.1 條件表加 `scale0125`、首數(A1);§2.3 的 S7 加 A2;§2.4 照 B 改寫;§2.5 的 H4 / H4b 照 C1–C2,操作特性表換成 F 的新數字,
    「0.86–1.05」那句刪掉;§2.6 照 C4;§4 的做不做條件照 C3,並補上 F11:R′ 可檢定還要求「配對到的對照變暗的 CI 上界 < 0」;
    R 與 R′ 都可檢定而標籤不同 → 結論記「不確定」並註明不一致;R′ 無法檢定 → 用 R 的標籤;R 無法檢定 → 無法檢定
    (這就是 `e1_analyze.py` 現在的行為,不用改程式)。
G3. §7 加 D1–D6;§8 加兩條限制:(i) σ 的可信範圍是「實測劑量點之間、曲線介於直線與冪次之間」,落在範圍外就沒有結論;
    (ii) USEFUL 的比較假設 FAD 沿劑量線不遞減,`dose_fad_monotone` 為 false 時要一起報。
G4. 審查紀錄那一行加 R5(1 blocker / 3 major / 10 minor)與「v2.3 的核對見 `reviews/REVIEW_R5b_v23.md`(不存在表示尚未完成)」。
