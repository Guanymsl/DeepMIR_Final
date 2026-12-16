# 既有成果索引 PRIOR_INDEX(Phase IV 前置)

用途:讓後續研究者不必重讀歷史、不重推已證公式、不重跑已完成實驗;**保留全部負面結果、撤回主張與被反證假說**。本索引只彙整,不裁決;每列皆附來源。

## 0. 讀法與限制

- 路徑相對於「專案資料夾」資料夾。縮寫:**REPORT** = `local_phase4_2026-12-14/lit/src/REPORT_67p.txt`(67 頁彙整報告,引用格式 `REPORT:L<行>`);**MP3** = `local_phase3_2026-12-13/math/MATH_PHASE3.md`;**MCV** = `local_phase3_2026-12-13/results/mc/MC_VERIFICATION.md`;**IR3** = `local_phase3_2026-12-13/results/INDEPENDENT_REVIEW_P3.md`;**FL2** = `local_phase2_2026-12-13/FAILURE_LOG.md`;**ONR** = `overnight_local_2026-12-13/OVERNIGHT_RESULTS.md`;**TNFT** = `TemporalDiffusionNFT/docs/`;**CAUD** = `codex_independent_audit/`。
- REPORT_67p.txt 非 UTF-8、數學符號多半亂碼、部分表格欄位在文字擷取時錯位。凡我依上下文重排欄位處皆標「(推斷)」;精確公式以 MD 原始檔(MP3、MCV、TNFT/MATHEMATICAL_FORMULATION.md)為準。
- 「文件說」與「(推斷)」分開:無「(推斷)」標記的敘述皆為來源文字的轉述。
- 證據標籤:SYNTHETIC = 合成 toy/MC(非 ACE-Step);REAL reward 離線重播 = 真實 RM 分數矩陣但模型未重訓;REAL 梯度 = 真實 ACE-Step 模型 backward;REAL ACE-Step = 真實訓練與評估。MATH_V3 證據等級:A 恆等式、B 特定假設下定理、C 簡化模型、D CPU 數值、E 既有 GPU 觀察、F 假說。
- **保留集**:最終確認集(凍結)內容未讀、未引用;文件中僅有「未使用」的聲明。
- **本索引未逐檔讀完的來源(覆蓋缺口,需要時請回原檔)**:CAUD 的 `CODEX_INDEPENDENT_AUDIT_PHASE2*`、`phase2_*` 範本、`advanced_2026-12-12/*`、`local_audio_checks_2026-12-12/*`、`takeover_2026-12-12/*`、`CODEX_TO_CLAUDE_HANDOFF_PHASE1*`(僅讀 `CODEX_TO_CLAUDE_HANDOFF.md` 與 PHASE2 audit 的摘要段落);`local_phase2_2026-12-13/math/MATH_PHASE2.md`(內容大致鏡射於 REPORT 命題表);`overnight_local_2026-12-13/` 的 HANDOFF/REPORT/RUN_PLAN/STATUS;`local_phase3_2026-12-13/results/` 的 POOLED_STD、SYNTH_SCREEN1、screen1_E0、a1/c1/s1 table、REAL_GRADIENTS(僅讀前 30 行);TNFT 的 PROGRESS_REPORT、PLAN_*、INPUT_REQUEST、AGENT_HANDOFF、PHASE_B_* 僅以 grep/摘錄讀取。MATH_V3 僅讀目錄與更正紀錄。

## 1. 方法定義(精確公式依 TNFT/MATHEMATICAL_FORMULATION.md,下稱 MF)

### 1.1 NFT 基礎與全域 credit
| 項目 | 定義(文件原式,記號略改為純文字) | 來源 |
|---|---|---|
| Flow 約定 | xt=(1−t)x0+t·eps;velocity=eps−x0;x0_hat=xt−t·v。30 秒 latent 實測 [1,750,64],每秒 25 frames | MF:L3,L42 |
| 隱式混合 | v_pos=β v+(1−β) sg(v_old);v_neg=(1+β) sg(v_old)−β v;x_pos=xt−t v_pos;x_neg=xt−t v_neg;d_pos=sg(max(mean|x_pos−x0|,1e-5)) | MF:L7-L10 |
| NFT loss | L=(adv_clip/β)·mean_{樣本,有效frame}(w·l_pos+(1−w)·l_neg)+reference_coefficient·mean((v−v_ref)²);l_pos=mean_ch((x_pos−x0)²)/d_pos。β(混合比例)與 reference coefficient 是兩個不同參數;reference deviation 是 velocity MSE,不是生成分布 KL | MF:L5,L12-L16 |
| on-policy 梯度 | ∇θL=2β Σ_f q_f (2w_f−1)(v_old,f−v_f)ᵀ ∂v_θ,f/∂θ;選 w_f 即選每 frame advantage a_f=2w_f−1 | TNFT/CREDIT_THEORY_2026-12-10.md:L11-L15;REPORT:L3447-L3480(引理 N1:on-policy 一階 NFT=credit 加權 flow matching,β 消失) |
| 全域 advantage | G=4 首/prompt,各 30 個 1 Hz RM 分數;R_g=mean_k r_gk;A_global=(R_g−mean_group R)/(population_std_group(R)+1e-4);w_global=clip(.5+clip(A_global,±adv_clip)/(2·adv_clip),0,1);adv_clip=L=5 | MF:L20-L22 |
| 混合與映射 | A_gk=A_global+λ·local_gk;candidate=.5+A_gk/(2·adv_clip) | MF:L34 |
| RM 性質 | AIME 為 MERT 為底的逐秒 RM,每分數為 centered 5 秒 pooling,不是只看 1 秒 | MF:L44 |
| old policy | type-1 decay=min(step·0.001,0.5),每個 group update 後更新(與官方 epoch 更新不同) | MF:L46;TNFT/LITERATURE_REVIEW.md:L8 |

### 1.2 臂 A0–A8 與對照(MF 與 INPUT_REQUEST 的臂表;A6/A7/A8 的細節以 REPORT 與 MF 合併)
| 臂 | 定義 | local credit(λ=1 時) | 保證每首全域平均不變? | 來源 |
|---|---|---|---|---|
| A0 | 預訓練 ACE-Step(未微調) | — | — | TNFT/INPUT_REQUEST.md:L464-L472 |
| A1 | 標準 DDPO | — | — | 同上;REPORT:L649-L653 |
| A2 | Local Credit DDPO(`local_ddpo`,用雙重置中) | 雙重置中 | 是(文件說) | TNFT/CREDIT_THEORY_2026-12-10.md:L62;TNFT/PLAN_V2_2026-12-12.md:L55(B1/B2 兩個缺陷,見 §4) |
| A3 | 標準 DiffusionNFT:每首共用 w,local=0(只用整段 advantage) | 0(等價 λ=0) | 是 | MF:L26;REPORT:L695 |
| A4 | Direct Temporal NFT:direct=每位置 group-relative reward,使用 global denom | (r_gk−mean_group R)/denom 型;不保證每首全局平均 | 否 | MF:L29 |
| A5 | clip_centered:local_gk=(r_gk−R_g)/denom(只扣每首自己的平均) | 每首置中 | clip 前是,clip 後否 | MF:L27;TNFT/PLAN_V2_2026-12-12.md:L199 |
| A6 | double_centered:先 clip centering,再扣同位置跨樣本平均,最後恢復每首有效 frame-weighted local mean=0。λ=1 為正式設定 | 雙重置中 | clip 前是,clip 後否(最大偏差 1.94/10.0) | MF:L31;REPORT:L3764-L3779 |
| A7 | global_preserving:沿用 clip_centered local,僅把最終 clipping 換成 constrained projection(bounded mean preservation) | 同 A5 但投影 | 是(box 內) | MF:L32;TNFT/PLAN_V2_2026-12-12.md:L200 |
| A8 | `mapping=joint`:A6 的雙重置中 credit 加上聯合 box+列/行零和約束的投影(對偶區塊座標上升=Dykstra);R2 版為 batch-wide | 有界雙零和投影 | 是(可行時) | REPORT:L3646-L3659;TNFT/A8_BATCH_AUDIT_2026-12-13.md:L1-L19 |
| B1 | A7 的置換安慰劑(每次更新隨機搬動同一時間輪廓,期望為 0) | 置換 | — | TNFT/PLAN_TO_MONDAY_2026-12-11.md:L144,L176 |
| A6_perm | A6 的 shared temporal permutation(整組共用 π,clip 前置換) | 置換 | clip 後保持飽和比例/每首平均與 A6 相同 | REPORT:L3666-L3689 |
| TH(12/10 推導) | 雙重置中+5 點移動平均(RM 視窗 adjoint)+λ=1+保留平均投影;`double_centered`+`smoothing=moving_average`+`mapping=projection`;「是要用實驗檢驗的假說,不是已證明的最優解」 | | | TNFT/CREDIT_THEORY_2026-12-10.md:L5,L34 |
| 臂名衝突 | MF 的 direct/direct_additive 與 A4 對應;INPUT_REQUEST 臂表只到 A7;A8 為後加 | | | (推斷)見 §9 |

### 1.3 演算元與等價關係
| 名稱 | 精確定義 | 等價/性質 | 來源 |
|---|---|---|---|
| direct(legacy) | 混合後 advantage 直接=每位置 group-relative reward(仍用 global denom) | **在等長、全有效、共同分母下與 double_centered 代數等價**;λ=1 實測權重差約 1.2e-7;因此 r3 的 direct vs double 不是兩個獨立方法 | MF:L29,L36;TNFT/FAILURE_ANALYSIS.md:L3;TNFT/EXPERIMENT_REGISTRY.md:L28 |
| direct_additive | naive local=(r_gk−mean_group R)/denom 再加到 A_global;不做 clip centering,故可能改變 global contribution。為真正獨立的「未置中」對照 | 與 direct 不同;原 run 保留不回寫 | MF:L30,L36 |
| 雙重置中(double centering) | 對 reward 矩陣 X(G×T)取 P=H_G X H_T(H=I−11ᵀ/n);正交投影、對稱、冪等;G=4,T=30 時秩 87/120;零空間 {a1ᵀ+1bᵀ}。K0 恆等式:a_i+ℓ_it=(r_it−r̄_t)/(s+ε),**只在等長/row-independent mass 成立,ragged mask 不成立** | credit-space 正交只有 PH=HP 才保證梯度空間正交(Codex 反例) | REPORT:L3639-L3645;MCV:L10;CAUD/CODEX_INDEPENDENT_AUDIT_2026-12-12.md §1 |
| global_preserving projection | 解 min Σ q_k(w_k−candidate_k)² s.t. 0≤w≤1、Σ q_k w_k=w_global;KKT:w_k=clip(candidate_k−τ,0,1),fp64 bisection 解 τ;零質量位置排除。「保留平均不代表保留梯度」 | 與 A8 不同:A8≠P_B∘P_S,≠P_{S∩B}(A7)(最大差 10.0/7.1/6.4) | MF:L38;REPORT:L3764-L3779 |
| 有界零和投影 P_S | S={a:|a_i|≤L,Σa_i=0};P_S(c)=clip(c−τ,±L) | 可行、唯一(嚴格凸) | REPORT:L3618-L3624 |
| A8 joint(box+行列約束) | 同一組內 credit c_it=a_i+λℓ_it 須滿足每首 mass 加權列均值=a_i、每欄(位置)和為零且 |c|≤L;可行性:|a|/(σ+ε)≤√(B(G−1))(B=8,G=4 時 4.899<5);不等長 mask/不連通 support/|a|>5 時可能不可行或「strict_interior_unavailable」 | 實作拒絕時應稱「未使用 joint projection」 | TNFT/A8_BATCH_AUDIT_2026-12-13.md:L7-L19;CAUD 審查 §8.4 |
| 逐秒位置正規化 PN / PNstable | normalization="position"(vendor):r̄_t^q=Σ q r/D_t,σ_t²=Σ q(r−r̄_t)²/D_t,ℓ=P(P(ℓ⁰)·(s+ε)/(σ_t+ε))(先投影再縮放再投影,順序不可互換)。PNstable=position_shape:平滑逐秒變異、下限 0.25×mean、雙重置中、重縮放回原 RMS | 離線重播:PN 的 RMS 只有 A6 的 0.73×;完整 mask 但各曲 temporal mass 不同時欄和殘差 0.595 | local_phase3_2026-12-13/patches/WEIGHTED_PROJECTION.md:L45-L47;REPORT:L2318-L2321,L2849-L2853 |
| weighted_projection(Phase III 候選) | min Σ q_it(ℓ_it−ℓ⁰_it)² s.t. 列:Σ_t q_it ℓ_it=0;行:Σ_i q_it ℓ_it=0;解 ℓ=ℓ⁰−μ_i−ν_t(signless Laplacian 系統);可行⟺max|a_i|≤L;若 q 與列無關則化約為 double centering | 未套用;28/28 測試 | WEIGHTED_PROJECTION.md:L5-L17,L30-L43 |
| 標準差版本 | group std(population,G=4);pooled/batch_centered std(B=8,含當組);lagged running std(EMA 0.9/0.1,落後一組);shrinkage(歷史與當組 variance 各半);floor(歷史 STD 的 0.5 倍下限);DSL(整段 advantage 用當組 s、local 用 lagged pooled std) | pooled:κ=ν/(ν−1)=1.0435(B=8,G=4,ν=24);group:κ=(G−1)/(G−2)=1.5;整段 RMS 恆 1 | REPORT:L2961-L3025;TNFT/PHASE3_INCREMENT_2026-12-13.md:L9-L16 |
| local_only | 只用 local credit(不含全域 advantage a_i) | | REPORT(Phase II/III 變體列;確切定義於 MP3 或 patch,**未逐檔核對**)(推斷) |
| aggregation_only / scaled / weighted | 時間聚合改變 reward 權重(尾段權重 w:全曲=Σ_t w_t r_t),見 reward_time_weights patch | w=0.25 為候選 | local_phase2_2026-12-13/patches/reward_time_weights.py;REPORT:L2511-L2547 |
| 退火(annealing/lambda_schedule) | Codex commit c015f9d(HEAD 9ad3b1f);zero-based 累計 updates;step/linear 模式;knots 例 [[260,1],[340,0]](線性:u=300→0.5,u=339→0.0125,u=340→0)與 [[260,1],[340,0.25]]。切換不重置 AdamW moments | 第一 knot 超過 run 預算會被接受但永不生效 | REPORT:L2404-L2428 |
| A6 恆等式 | c_it=(1−λ)a_i+λ(r_it−r̄_t)/σ(K0 範圍內) | λ=0 → A3;λ=1 → 純位置置中 | REPORT:L3931-L4012;MCV:L10 |
| λ 與其他名稱 | strength / lambda_local / λ 同指 local 權重 | | (推斷)見 §9 |

### 1.4 訓練預設配置(Rubric 檔位)
| 檔位 | 設定 | 來源 |
|---|---|---|
| R0 | LR 1e-5,LoRA r8/α8,每 update 1×4,50 sampling steps,4 個 forward timesteps | REPORT:L1418-L1695(Rubric 章);MF:L48 |
| R1 | LR 1e-4,r16/α32,40 steps,8 timesteps | 同上 |
| R2 | LR 3e-4(低LR變體 1e-4),r32/α64,8×4 per update,39 timesteps,reference coefficient 1e-3,batch std,保護門檻:參考偏差最近 5 輪平均>0.05 即中止 | 同上;TNFT/AGENT_HANDOFF.md:L38-L58 |

## 2. 已證/已驗數學結果(原始編號)

(以下列自 REPORT_67p.txt;報告內符號在文字版因字型遺失而亂碼,公式以可讀部分/文字敘述為準,精確符號見 §1 對 MD 原始檔的引用)
| 編號 | 陳述(文件說) | 成立條件 | 狀態 | 獨立驗收 | 來源 |
|---|---|---|---|---|---|
| 命題 1.1(NFT 完整 backward 梯度)【A】 | ∇ℒ = (1/N)·(2β²…)[…]+參考項;「backward 不是這個 loss 的真梯度」(分母隨 θ 重算後差分與 backward 明顯不同) | 分母 detached、固定 | 證明;nft_gradient.py 驗證:autograd 與公式差 7e-17,分母固定的中央差分差 3e-10,遮罩 frame 梯度 0 | 腳本 PASS;MATH_V3 §12 有 subagent 審查(第1–3節) | REPORT:L3390-L3445 |
| 推論 1.2 | (1) on-policy 回到命題 9;(2) 沿 v−v_old 方向「沒有近端力」(|…|<1 時梯度精確等於 on-policy 梯度,差 2e-16);(3) 一階展開含斜投影 Π(Π²=Π);原 PLAN_V2 §2.1「近端項永遠把模型拉回 old policy」更正為只拉回不沿 ε 的分量 | 單次 backward | 證明【A】;動態意義【C】 | — | REPORT:L3447-L3480,L3857-L3862 |
| 命題 2.1 | 同 rollout/timestep/噪聲下 ℒ_arm1−ℒ_arm2 = (1/N)ΣΔa… ;每首平均不變 ⇏ loss 不變(差 −3.85e-3)、⇏ 梯度不變(‖Δg‖/‖g‖=0.65,cos=+0.26)、⇏ AdamW 更新不變(0.27);期望梯度相同 ⇏ 期望 AdamW 更新相同(第一步差 44%,MC se 1.3%;有歷史狀態 1.1%);clip 與投影破壞 λ 線性(飽和後二階差 3.9e-4) | 固定 policy/rollout | 證明 + 反例數值(temporal_decomposition.py,【D】) | — | REPORT:L3482-L3519 |
| 命題 3.1(batch-wide 正規化上界) | (1) σ_raw² = σ_cent² + Var(prompt 均值),σ_raw ≥ σ_cent;(2) |a| < √(B(G−1))(證明用 Cauchy–Schwarz,ε>0 嚴格);B=8,G=4 → 4.899<5,A8 可行點在盒內(Slater);B ≥ 9 才可能不可行;可達(4.8982 vs 4.8990);(3) 尺度:prompt b 的 advantage rms 與 σ_b/σ_raw 成正比;(4) λ 有效尺度比與分母無關;(5) λ=0 與同分母 A3 逐位元相同 | 母體 std,ε=1e-4 | 證明【A】;【C】batch 大小 | — | REPORT:L3536-L3580 |
| 命題 4.1(A8 之前的有界零和投影 P_S) | S={a: |a_i|≤L, Σa_i=0};可行(0∈S)、唯一(嚴格凸)、KKT:P_S(c)=clip(c−τ,±L),τ 為單調方程根;500 隨機例通過 | — | 證明【B】+數值 | — | REPORT:L3618-L3624 |
| 命題 5(12/10)已更正 | 「A5→A7→A6→A8 是一串投影」不成立:只有 clip 前的仿射部分可串;A8 ≠ P_B∘P_S,≠ P_{S∩B}(A7)(最大差 10.0/7.1/6.4);A6 clip 後仍滿足每首平均/逐秒零和?否(最大偏差 1.94/10.0) | — | 證明+數值 | — | REPORT:L3764-L3779,L3863-L3865 |
| 雙重置中=正交投影(10:00 報告 3.1)+ Frobenius 檢查 | 對稱、冪等、秩 87/120;零空間 {a1ᵀ+1bᵀ};與 credit_weights A5/A6 一致 1e-10 | 完整 mask | 證明+數值(dc_projection.py) | — | REPORT:L3639-L3645 |
| A8 獨立驗證(a8_theory.py) | 對偶區塊座標上升=Dykstra=tnft.credit.joint_projection(ffa57ff);LP KKT 證書 40/40;強對偶差 2e-8;A8(A5)=A8(A6) 4e-10;冪等;置換等變 1e-14;200 飽和樣例迭代中位 14、最多 251;不可行例:有效長度不等、遮罩不連通、|a|>5 | — | 【A/B/D】 | — | REPORT:L3646-L3659 |
| 「零和 credit ≠ 零和梯度」 | Σ_i c_i = 0 只消共同誤差 ē,剩 Σ c_i ẽ_i ≠ 0;更新矩陣不定時譜半徑 1.386>1,「A8 不保證穩定」 | Jacobian 不同、credit 符號持續 | 【A/C】數值例 | — | REPORT:L3660-L3664 |
| 命題 6.1(置換 A6_perm) | clip 前 E_π[ℓ^π]=0,期望梯度=A3;整組共用 π(clip 前置換)則飽和比例、clip 後每首平均、逐秒殘差分布與 A6 完全相同、逐秒總和仍 0;每首各自 π 則逐秒總和不為 0(例 30.9)。**反例**:clip 之後「均勻置換 ⇒ 期望梯度=標準 NFT」不成立(例中相對差 0.40,期望逐秒組內總和 −0.54);實際 A3 2560 紀錄:|E[clip]−…| 平均 0.05,p99 1.07,41% 的組有飽和;B1−A3 在 dev 為 −0.10 | clip 前 / clip 後 | 證明+反例(【A】,數值【D】,真實資料【E】) | — | REPORT:L3666-L3689 |
| 命題 7.1(命題 9′ 的延伸;eigenvalue) | 模型 d'=d−η(…)−…;Schur 穩定 ⇔ 0<(1−d)… 且 |…|<1(Jury,20,000 隨機點與譜半徑一致);ā<0 ⇒ 有實根>1;二階項 sympy;參考正則 κ>η|ā| 才穩定(κ_ref=1e-4 差約 4 個數量級);heavy-ball 動量速率放大 1/(1−μ);d 時程:type1(現行)19.2→17.4(每80更新偏差平方倍率)、type2 固定 19.45、d=0 為 1.48→1.00(有界)、old 凍結 | 模型 | 對此模型證明【A】;時變 d【C,數值乘積】 | — | REPORT:L3691-L3735 |
| 命題 9′ 資料比對(E+C) | A7−B1 超額參考偏差 3 seeds:前4區間 log 倍率對 d 斜率 −0.70±0.60,修正模型預測約 −0.2;舊近似預測 −3.93,被 5.4 標準誤排除;400 次後線性成長預測 2.03/1.69… 實測 1.8/1.7…;限制:d 與更新次數完全共變;「A5 崩潰只支持、不證明這個假說」;預測(可檢驗):A5 用 type-2 衰減超過約 210 次更新指數成長應停止 | — | 假說/一階近似 | — | REPORT:L3746-L3761,L3734-L3735 |
| 命題 9(12/10)與「A3/A6 結尾機制」(第 9 節模型)【C】 | r_it=q_i+b·1[t∈T]+e_i+…;A6 vs A3 對結尾參數的 score-function 推力比 1+λ(…)=6(MC 5.95 對 6.00),整段分量推力兩者相同;A3 訊噪比 √(G−1)·…(稀釋);條件:Cov(DC(r)…, 自己的結尾)≠0,若組內結尾差異純為 RM 噪聲則任何組別無對比訊號,只有非零共同 credit(A4/A5)能推動結尾,即命題 9 的不穩定機制。資料:A6 結尾推力為主體 4.7 倍,A3 1.7 倍(A6/A3 比 4.8) | 模型 C;資料 E | 模型/假說 | — | REPORT:L3781-L3840 |
| 命題 10(12/11) | 「AdamW 下沒有步長混淆」→ 更正:只在單步、固定梯度尺度下成立;跨步 Adam 獎勵方向一致性 | — | 已修正 | — | REPORT:L3866-L3870,L1767-L1770 |
| 命題 R1(12/13 Phase II)逐秒常數位移校正無效 | 對任何只依位置 t、與樣本無關的 b_t,r_it→r_it+b_t,standard / double_centered(global/position) / joint(A8) / R2 batch_credit 的 credit 完全不變;逐秒縮放(尾段權重)與依樣本校正則會改變 | running std 不在範圍 | 證明;368 組最大差 2.9e-15;batch_credit 60 batches 1.4e-15;尾段×0.25 造成權重差 0.25–0.60 | 有獨立驗收(見 MATH_PHASE2/P3) | REPORT:L3884-L3928 |
| 命題 L1(對齊度 ρ(λ)) | c_it=(1−λ)a_i+λ(r_it−r̄_t)/σ;iid:ρ(λ)=…;T=30:ρ(0)=0.183,ρ(0.25)=0.898,ρ(0.5)=0.985,ρ(1)=1;一般 Σ 公式;反例:各秒完全相關則 ρ≡1;真實 T_eff=2.7(最大特徵值佔 0.55),Σ 公式 λ=0 前段 0.776,直接重播 λ=0.25 0.835 vs λ=1 0.839 | iid/Σ | 證明+數值(1,104→368 組) | 「已依獨立驗收修正」 | REPORT:L3931-L4012 |
| 命題 L2(固定 LR Adam 平衡誤差 ∝ 1/ρ(λ)) | OU 線性化;V∝lr/ρ(λ);SGD V∝Var/Cov 呈 U 形(T=30 最小約 λ≈0.15,值 0.31) | 每秒獨立二次 bandit | 推導+合成數值:Adam 形狀符合、量級偏小(4.42 vs 5.48,且無 clip 更小,「原因未定」) | — | REPORT:L4014-L4072,L4143-L4150 |
| 命題 L2c | 全域優勢 a 自正規化(|a|≤√(G−1)),局部項 ℓ=D/σ̂ 不是;G=4 時 E[1/σ̂²]=3/E[σ̂²](數值 2.98);無 clip 時 λ=1 的 SGD 平衡誤差約 λ=0 的 3.2 倍(模擬)| 高斯 | 推導+MC | — | REPORT:L4152-L4169 |
| 命題 L2′(共用參數) | 啟發式:Adam 比值 V(λ)/V(1)仍為 1/ρ(λ)(模擬差<4%);SGD λ=0 在共用基底下吃虧較小(0.88/0.99 vs 1.50) | 正交餘弦基底 K<T | 啟發式+合成數值;反例:基底不正交或各秒雜訊不同時不成立 | — | REPORT:L4183-L4207 |
| 命題 W1 / W1′(最佳尾段權重) | iid:w*=s²/(s²+6B);W1′ 含交叉項:w*=(S_b−4C)/[4(S_t+36B)−C](括號依 local_phase2 FAILURE_LOG 的更正式;報告文字版括號亂碼,先前抄成 (S_b−4C)/(4(S_t+36B))−C 是錯的;以 S_b=18.33,S_t=2.17,C=1.98,B=0.359 代入得 0.178 吻合);估計 B=0.359,s²=0.079,φ=0.858:iid 0.035、AR(1)含交叉項 0.178、去均值偏誤修正 0.277(φ=0.8/0.9/0.95 → 0.248/0.287/0.251);「第一版漏交叉項得 0.304/0.30,已更正」;範圍 0.18–0.28,經驗 0.25 在範圍內,「只能算同一量級」;重算 w*=0.178267(格點吻合) | 共同品質+尾段能量偏差模型 | 推導+數值;依獨立驗收修正 | 是 | REPORT:L4209-L4286,L2830 |
| 命題 T1(漂移規則觸發點) | dev=c·u^p,規則 dev>k·mean(dev[0,W)) → u*=W(k/(p+1))^{1/p},與 c 無關;「只給定性結論,不能預測真實觸發時間」(A3 p=2.26 代入 u*≈88,對照組實際在 452–599 才觸發);第一版稱「結構性」證據不足(已依驗收修正) | 純冪次 | 推導+離散檢驗(差異來自離散 warm-up) | 是 | REPORT:L4288-L4332 |
| 引理 N1 | on-policy(v=v_o)一階 NFT = credit 加權 flow matching,β 消失 | 未飽和 | 證明(依 objective_a702250.py) | — | REPORT:L4334-L4354 |
| 命題 K1 | μ_λ=(G−1)/G·[(1−λ)Σ_u q_uΓ_ut…+λΓ_tt]=(1−λ)μ_0+λD;(a)λ=0 時 μ_0∝∇E[R];(b)逐秒局部(Γ_ut=0,u≠t)則 D=Tμ_0,μ_λ=(1+λ(T−1))μ_0:方向不變只放大;(c)**不可辨識性反例**:排列模型下 reward 聯合分布相同但 D=0,故任何只用 reward 的統計量(相關、有效維度、ρ(λ))都無法決定 λ,必須測梯度層級 Γ;(d)A6 相對 ∇E[R] 的差=λ(D−μ_0) | i.i.d.、固定 σ、無 clipping | 證明 | MC_VERIFICATION 有獨立 MC(待 §2.B 對照) | REPORT:L4358-L4380 |
| 命題 K2(單步最佳 λ) | λ*=(bc−ad)/(ae−bd)型駐點(原式亂碼);ρ(λ)=(a+λb)²/M(λ) 的全域最大值;「最佳上升步」充要條件 ae−bd>0;更正(獨立 MC):ρ 是平方不分方向,反例 (a,b,c,d,e)=(0.1,1,1,0.5,1) 時 λ*=−2.375 但 a+λb<0;限步長時在 [0,1] 最優為 1;「一步最佳」應用曲率度量:精確凹二次上一步最佳 λ=0.205(曲率 0.204,單位度量 0.194);特例(a)局部+白雜訊+時間方向不相關 λ*=1;(b)純全域潛變數 b=0,λ*=−d/e,若 d≈0 則 λ*=0;(c)proxy 偏差:λ*_R ≥ λ*_Q 當局部化偏差,「用 proxy 估的 adaptive λ 會偏向利用偏差」;初稿第4步已刪(獨立審查) | 小步 SGD、損失度量 | 證明+條件 | 是(獨立審查+MC) | REPORT:L4382-L4429 |
| 命題 M1(minimax λ) | J(λ,ε)=[g_Rᵀμ_λ−ε‖μ_λ‖_{W⁻¹}]/√M(λ);若偏差暴露比隨 λ 遞增則 λ_rob(ε) 對 ε 單調不增(Topkis);「ε 足夠大時 λ_rob=0」還需 b̃′(0)>0,反例 b̃=λ² 時 λ_rob=1/(2ε)>0(獨立審查);反例:偏差為全域潛變數(整首+20 dB 白雜訊)時降 λ 沒有保護 | 偏差集中少數秒而真訊號分散 | 證明,條件明列 | 是(獨立審查) | REPORT:L4431-L4444 |
| 命題 K3 | Σ_t q_tℓ_it=0 ⇒ 時間共同方向 h̄_i 對 local 梯度無貢獻;local 槓桿約∝√(1−ρ_S) | 共享參數 | 證明 | — | REPORT:L4448-L4461 |
| 命題 K4 | 全域潛變數下 D=μ_0,μ_λ=μ_0 ∀λ(λ 無期望效果);局部性比 ℒ=⟨D,μ_0⟩/‖μ_0‖²(ℒ=1 全域、=T 完全局部,K1-c 排列模型給 ℒ=0,不限於 [1,T]);跨 prompt cross-fit 不可行(init 不同 prompt A3 梯度平均成對 cos −0.025,分母≤0) | — | 證明 | — | REPORT:L4505-L4523 |
| 命題 R1(G 小時隨機 group std;與上方 R1(位移不變)同名不同義) | (i)|a_i|≤√(G−1);(ii)E[a_i z_i]=√(2/G)Γ(G/2)/Γ((G−1)/2);(iii)獨立 local 分子放大 E[s̄/s]…;(iv)有效 λ 膨脹 κ_G=(G−1)/(G−2)(G=4 為 1.5;初稿誤寫 G/(G−2)=2,被高斯 null 訊號斜率 1.39–1.44 抓到錯誤);(v)E[ℓ²/s²]=G/(G−3);四階矩 G≤5 無限;(vi)ℓ/s=√(G/(G−1))·t_{G−1}(G=4 為 t3,超額峰度 ∞) | 高斯 i.i.d. | 證明 | 是(高斯 null+MC) | REPORT:L4525-L4560 |
| 命題 P1(pooled std) | 見 §6.A 表;κ=ν/(ν−1),group:(G−1)/(G−2)=1.5,pooled B(G−1)/(B(G−1)−1)=1.0435;整段 RMS 恆 1;local RMS² 倍數 n/(ν−2);local 超額峰度 6/(ν−4)(pooled B=8,G=4 為 0.3);公平比較 pooled 的 λ 要乘 κ_group/κ_pool=1.44 | 同質高斯(第4節放寬) | 證明+MC(20 萬批) | MC 驗證 | REPORT:L2961-L3025,L4562-L4571 |
| 命題 S1(穩健尺度) | 與當組 R 獨立的尺度(lagged running std、其他 prompt pooled)κ=1;pooled B=8 dof=24 殘留相依約 2%;pooled 整段 advantage 仍有界(界 √(B(G−1))=4.9<L),running 無界;SNR 代價:τ=1 時 pooled 8.99、running 7.40、group 19.50(獨立 MC),同質時 running 22.5>pooled 20.5>group 19.4;DSL(整段用當組 s、local 用 lagged pooled)κ=1/1.064≈0.94(「不是 1;獨立審查更正」) | — | 證明+MC | 是 | REPORT:L4573-L4590 |
| 命題 C1(Stein) | E[clip(X,−L,L)Y]=P(|X|<L)Cov(X,Y);clip 映射把期望梯度乘 κ_clip=2Φ(L/σ_c)−1;獨立 MC 限定:t3 reward 雜訊下方向仍均勻但係數 P(|c|<L) 非 2Φ(例 0.897 vs 0.852);隨機 s 下兩公式都不對 | 聯合高斯、固定尺度 | 證明 | MC 限定 | REPORT:L4594-L4604 |
| 命題 C2 | 各秒 c_t 變異數不同時 κ_t=2Φ(L/σ_t)−1,截斷優先削弱高變異秒(尾段),「clipping 自動降低尾段有效 λ」;G=4 隨機 s 下 c 非高斯需 MC 校正 | 每秒內聯合高斯 | 證明(固定尺度) | — | REPORT:L4606-L4613 |
| 命題 A1(Adam 把 SNR 轉為步長) | 穩態 E[Δθ]≈−lr·m/√(m²+σ_g²);純雜訊座標隨機漫步 n 步位移≈lr√n(不是 0.23 lr√n,獨立審查更正) | β2→1、小 lr | 已知結果整理+推論 | 是 | REPORT:L4617-L4622 |
| 命題 A2(局部化放大器) | K1/K3 推論:local 通道把局部化成分的 SNR 放大約 ℒ_b 倍;**「Adam 會額外放大」已被獨立 MC 否證**(相同期望步長下 λ 0→1 尾段偏差利用倍數 SGD ×2.64(乾淨 ×4.92)、Adam ×1.66(×2.41)),只在一個模型/一個 lr/一種「相同步長」定義下成立;真實梯度 A2 只有 credit 層級支持 | — | 部分否證 | MC | REPORT:L4624-L4636 |
| 命題 D1(參考正則平衡位移) | Δ_eq≈−H_ref⁻¹ m_b/(2κ_ref);初稿量綱錯(m_b/(2κ_ref)),獨立審查後修正;AdamW weight decay 回復項未納入;κ_ref=1e-4 很小,640 次更新內遠未到平衡 | — | 推導,**「未經獨立驗證」**(原文) | 未 | REPORT:L4638-L4649 |
| 非零下限比較(§7) | 第一階段 g_Q 強,第二階段偏差 δ 不衰減;ω(λ)=λ(ℒ−1)/(1+λ(ℒ−1))(初稿 λℒ/(1−λ+λℒ) 已換掉);ℒ=6 時 ω(0.25)=0.56、ω(0.1)=0.33、ω(1)=0.83;名目 0.25 在固定尺度下約 0.375;「偏差速度 ∝ ω」沒有推導,只是排序用近似;白雜訊局部模型 SNR²(0.25)/SNR²(1)=0.81 | 兩階段近似 | 啟發式 | — | REPORT:L4652-L4667 |
| Phase II 非零下限候補(報告 L2879-L2890) | 固定 λ=0.25(1.83h)與 λ 1→0.25 退火 knots [260,1],[340,0.25](1.37h);既有 switch 1280→2560 約 0.92h | — | 計畫/估計 | — | REPORT:L2873-L2890 |

#### §2.B 獨立 Monte Carlo 驗收判定(MC_VERIFICATION.md,全部本機 CPU;合成 MC,不是 ACE-Step)
| Claim | 判定 | 關鍵數字 | 來源 |
|---|---|---|---|
| K0 恆等式 a_i+ℓ_it=(r_it−r̄_t)/(s+ε) | PASS(範圍:等長 row-independent mass);**ragged mask 不成立**(max 4.4、median 0.85) | numpy port vs vendored 1.1e-10(400 組);非均勻 q:3.6e-14 | MC_VERIFICATION.md:L10 |
| K1 梯度核分解 | PASS(固定 σ);換成隨機群 s 時「不再只差一個純量」:G=4 λ=0 比值 1.064–1.070、λ=1 1.577–1.588 | 40 個 χ² 中 2/40 p<0.05;locality MC 比值 30.03 vs 公式 30 | MC_VERIFICATION.md:L11,L53 |
| K1「只靠獎勵無法辨識」 | PASS(構造性反例,環狀 AR(1)) | λ=1 期望梯度 ‖·‖=10.91 vs 0 | MC_VERIFICATION.md:L12 |
| R1(iv) 原版 κ_G=G/(G−2) | **FAIL**(恆等式成立但不是有效 λ 膨脹) | 斜率法 G=4:1.5006±0.0008(對原版 z=−592) | MC_VERIFICATION.md:L16-L17 |
| R1(iv) 修正版 κ_G=(G−1)/(G−2) | PASS | G=4 1.5006;G=8 1.1665;G=16 1.0714;G=32 1.0334 | MC_VERIFICATION.md:L17,L40-L48 |
| R1(i)(ii)(iii)(v)(vi) | PASS | |a|≤√(G−1) 8e6 組 0 次違反;E[σ⁴/s⁴] G=4 發散(Hill 尾指數 2.97–2.99) | MC_VERIFICATION.md:L13-L19 |
| C1-a Stein | PASS(X 零均值 Gaussian);X 為 t3 時不成立 | \|z\|≤0.9 | MC_VERIFICATION.md:L20 |
| C1-b | PASS(固定尺度、Gaussian、各 bin 同變異數) | κ̂ 0.9927/0.8560/0.6804 | MC_VERIFICATION.md:L21 |
| C1-c 方向無關(一般情形) | PARTIAL:需各 bin credit 變異相同;尾段噪音×3 時夾角 2.8–8.3° | | MC_VERIFICATION.md:L22 |
| C1-d 隨機 s(G=4) | 公式**不成立**:κ̂ 0.829/0.599/0.449 vs 2Φ 0.851/0.550/0.384 vs P(|c|<L) 0.910/0.707/0.547 | | MC_VERIFICATION.md:L23 |
| C1-e t3 獎勵噪音 | 方向不受影響,但係數是 P(|c|<L)(λ=1:0.8970 vs 2Φ 0.8519) | | MC_VERIFICATION.md:L24 |
| S1-1 | PASS(κ_eff);用 E[σ/ŝ] 衡量則 FAIL(主要是 ddof-0 偏差 √(G/(G−1))=1.155,「不能當 λ 膨脹指標」) | κ_eff (a)1.493 (b)1.043 (c)1.000 | MC_VERIFICATION.md:L25 |
| S1-2 | PASS(峰度變有限;異質時變大:τ=1 (b)23.7、(c)185) | | MC_VERIFICATION.md:L26 |
| S1-3 | PARTIAL/部分 FAIL:(b) 仍有界(4.899<L)、(c) 無界;但 λ=1 時整體 clip 比例反而下降 | P(|a|>L) (c) 4.8e-6→7.2e-3(τ=1) | MC_VERIFICATION.md:L27 |
| S1-4 梯度 SNR(新發現) | 同質:(c) 22.53 > (b) 20.52 > (a) 19.42;異質 τ=1:(a)19.50、(b)8.99、(c)7.40 | | MC_VERIFICATION.md:L28 |
| K2 公式 | PASS(代數);PARTIAL(「最佳一步」解讀):24/24 公式=細網格 argmax;只有 ae−bd>0 才是上升方向;應用曲率度量(精確凹二次最佳 λ=0.205;曲率度量 0.204;單位度量 0.194);λ*_R 與 λ*_Q 不同(固定σ B=8:0.324 vs 0.194;隨機 s:0.059 vs 0.048);λ* 強烈取決於 batch 大小(B=1/8/32 → 0.369/0.194/0.060);「0.5 時 E[Q] 對 θ 不是凹函數,一步最佳步長會無界」 | | MC_VERIFICATION.md:L29,L56-L61 |
| A1-a Adam 穩態步長 | PASS | SNR 0.01/0.1/1/10 → 0.0102/0.1004/0.7067/0.99503 | MC_VERIFICATION.md:L30 |
| A1-b「Adam 放大局部化偏差」 | **FAIL(本模型)**:λ=1 相對 λ=0 超額尾段漂移 Adam ×1.66/×2.41、SGD ×2.64/×4.92;證據「支持『λ 本身(K1 期望值效應)就會把更新導向局部化的偏差』」,限制:一模型、一組 lr、一種對齊步長 | | MC_VERIFICATION.md:L31,L70-L75 |

**補:Codex 獨立數學附錄(CAUD/CODEX_MATHEMATICAL_APPENDIX_2026-12-12.md,A1–A12 為該附錄章節,非臂名)**:A1 自正規化 delta-method 二階偏差;A2 含自身 vs 留一(LOO)平均差 (G−1)/G 的精確尺度;A3 邊界偏差不可辨識與 mask 反例;A4 時間 Gram/投影;A5 每步重算 adaptive denominator 的更新場非保守(curl≠0,reference anchor 不足消除);A6 最終權重三項 placebo 分解 g(W)−g(G)=K(W−W^π)+K(W^π−M)+K(M−G);A7 稀疏 score;A8 anchor/AdamW toy Jury 條件;A9 小分母逆矩門檻 p<G−1;A10 數值表;A11 檢定力(≈22/28 paired seeds 對 80%/90%,SD .05158 情境,SD .08 約 49)。狀態:A/B 為數學、C toy、D CPU(其文件自述)。獨立驗證:該附錄即 Codex 對 Claude 工作的獨立稽核;其自身無第三方複驗。(CAUD/CODEX_INDEPENDENT_AUDIT_2026-12-12.md §1;CODEX_TO_CLAUDE_HANDOFF.md「新數學成果」段)

**補:CAUD 稽核的 CPU 反例(CODEX_INDEPENDENT_AUDIT_PHASE2_2026-12-12.md §1,§6)**:(a)A8 的 credit-space 最優解在 gradient space 可離原訊號更遠(2×2 反例:梯度距離平方 180→133.71);(b)tail 差不能只歸因整秒靜音:兩版皆無整秒尾靜音的 824/1,800 配對 A6 仍 +.832 尾段 RM(描述性分層);(c)lagged EMA:ρ=.9 ESS=19,variance ratio .05232(理論 .05263);真 variance 1→9 時第一個 lagged 更新分母造成約 3 倍暫時放大;(d)固定開發分數重播飽和率 group/raw/centered=2.336%/.243%/.787%;(e)Gaussian 共享參數例:真梯度(1.160,.390)、對半切極限(1.090,.075),global/local split/influence-aware MSE .61614/.26754/.35565。

## 3. 真實 ACE-Step 實驗結果(推論單位=訓練 seed,除非另註;評估器見各列)

### §3.A 正式配對結果(截點 12/13 21:50,300 個開發 prompts,推論單位=訓練 seed)
| 比較 | n(seeds) | 指標 | 平均差 [95% t CI] | p | 來源 |
|---|---|---|---|---|---|
| A6−A3 @2560 | 17 | 全曲 AIME RM | +0.03222 [+0.01093,+0.05352] | sign-flip 0.00523, Holm 0.00523 | REPORT:L156-L161 |
| A6−A3 | 17 | 前18秒 RM | −0.15189 [−0.16608,−0.13771] | 0.00002 | REPORT:L162 |
| A6−A3 | 17 | 前24秒 RM | −0.16440 [−0.17918,−0.14962] | 0.00002 | REPORT:L163 |
| A6−A3 | 17 | 尾6秒 RM | +0.81872 [+0.75859,+0.87885] | 0.00002 | REPORT:L167 |
| A6−A3 | 17 | 中央10秒 CLAP(larger_clap_general) | −0.01570 [−0.01866,−0.01274] | 0.00002 | REPORT:L169 |
| A6−A3 | 17 | 三窗平均 CLAP | +0.00040 [−0.00238,+0.00318] | 0.75998 | REPORT:L171 |
| A6−A3 | 17 | 尾端靜音(秒) | −0.96686 [−1.04206,−0.89167] | 0.00002 | REPORT:L173 |
| A6−A3 | 17 | 響度 RMS dBFS | +1.50947 [+1.33400,+1.68493] | 0.00002 | REPORT:L175 |
| A6−A3 | 17 | 後10%均值 | −0.08667 [−0.13294,−0.04041] | 0.00133 | REPORT:L179 |
| A6−排列(A6_perm) | 13 | 全曲 RM | +0.10878 [+0.08596,+0.13159] | 0.00024, Holm 0.00049 | REPORT:L181-L185 |
| A6−排列 | 13 | 前24秒 / 尾6秒 RM | −0.11952 / +1.02195 | 0.00024 | REPORT:L189,L191 |
| A6−排列 | 13 | 中央10秒 CLAP / 三窗 CLAP | −0.01833 / +0.00096(CI 跨零) | 0.00024 / 0.53223 | REPORT:L193-L195 |
| 排列−A3 | 13 | 全曲 RM | −0.07853 [−0.10133,−0.05572] | 0.00024 | REPORT:L205-L209 |
| 排列−A3 | 13 | 尾6秒 RM | −0.20910 | 0.00024 | REPORT:L215 |
- 「正式結果」註記:每個 seed 用同一批 300 prompts+生成種子;兩個主要全曲比較才做 Holm,其餘為機制/探索指標;「每個模型的 prompt 內抽樣變異不能取代 seed 間變異」(REPORT:L252-L254)。
- 摘要頁 L14-L23 的表在文字擷取時欄位錯位(摘要列出「尾6秒 RM −0.1644」「三窗 CLAP +0.8187」),與 L159-L170 的正式表(前24秒 −0.1644、尾6秒 +0.8187)不一致;(推斷)這是 PDF 轉文字的版面錯位,以 L159-L170 為準。
- 時間排列對照於截點只有 13 seeds(A6 vs A3 有 17)。s59 A6/A3 已納入,排列未納入(REPORT:L25-L26)。

### §3.B 早期 640/1280/2560 短程結果與預算成長(12/10–12/13)
| 項目 | 臂/比較 | 預算,seeds,評估器 | 結果 | 來源 |
|---|---|---|---|---|
| 640首 held-out(160 updates, LR 1e-5, r8) | A6−A0 | 3 seeds(42/43/44),300 caption,AIME RM | +0.0387 [+0.011,+0.067](t,df=2);bottom10% +0.123;尾靜音 −0.077s;勝率 0.75 | REPORT:L661-L663 |
| 同上 | A6−A5 | 同上 | +0.0313 [+0.019,+0.044],3/3 同號 | REPORT:L664 |
| 同上 | A7−A0 / A4−A0 / A5−A0 / A3−A0 / A1−A0 / A2−A0 | 同上 | +0.0103 / +0.0093 [−0.002,+0.022] / +0.0073 / +0.0048 / +0.0001 / +0.0001 | REPORT:L665-L672 |
| 同上 | A7−B1 | 同上 | +0.0077 [−0.005,+0.023],3/3 為正;A7−A3 +0.0055 [0.000,+0.015] | REPORT:L667,L669 |
| 640首 fill(13 新 seeds 45–62) | A7−A3 | 13 seeds | +0.006,13/13 同號,sign-flip p≈0.0002;A3−B1 13/13;R:A3 +0.0045,A7 +0.0103,B1 +0.0020 | REPORT:L782-L792 |
| Audiobox 640首(3 seeds) | A6−A0 | PQ −0.002;PC +0.049;CE +0.025;CU +0.014(後三者3/3正) | REPORT:L705 |
| Audiobox 640首(eval 線,3 seeds×300) | A6−A3 | PQ −0.002,CE +0.023,CU +0.012,PC +0.045 | REPORT:L1076-L1078 |
| 長訓練(validation,24 prompts,seeds 42/43/44) | A3 | 640:+0.002;1280:+0.071;2560:+0.260(+0.262/+0.217/+0.302);2560 CLAP −0.008 | REPORT:L796-L803 |
| 同上 | A7 | 640:+0.013;1280:+0.048;2560 bottom10% −1.070(−1.064/−1.008/−1.138)、CLAP −0.125(表格版面錯位,需對照原表) | REPORT:L796-L805 |
| 同上 | B1 | 640:+0.001;1280:+0.046;2560:+0.182(+0.192/+0.118/+0.237);bottom10% +0.35 | REPORT:L798-L801 |
| t16(16 timestep/樣本) | A3 / A7 | 640首 +0.034 / +0.060;同運算時間 t16≈t4(A3 +0.003、A7 +0.008) | REPORT:L808-L810 |
| 640首 diversity | A6 | embedding 多樣性 −0.005(A3 −0.001);CLAP 文字符合 −0.0004 | REPORT:L698;L1108 |
| 640首訓練軌跡(seed42) | A7 | 與參考偏差:80→640 updates 由 1.6e-4 放大至 ~2.4e0 級(第240–400次每80步放大約17–19倍);R 開始跌之前偏差已暴增,可作早期警報 | REPORT:L814-L840 |
| 梯度診斷(固定初始模型,8 prompts) | C0/A7型/B1型 | 樣本梯度共變異trace 5.5e-5 / 1.23e-4 / 1.20e-4;局部項使梯度約 2.2 倍;置換後幅度不變 | REPORT:L753-L763 |
| RM 定位(擾動,40 prompts×3首=648擾動) | — | 整體 contrast 0.20,hit@3 增益 0.36;削波 hit@1 0.48/hit@3 0.73/AUROC 0.84(峰值誤差3.0s,半高寬4.1s);斷音區內降 0.80;加噪聲區內分數上升(contrast −0.16,AUROC 0.37);sham/整體音量/淡出皆 0 | REPORT:L736-L751 |
| 逐秒增益位置(對A0,seed42/43/44) | A3 / A7 | 最後6秒占總增益 52%/59%/46%;51%/52%/42%(A6尚未納入) | REPORT:L724-L731 |

### §3.C 2560 首重生音訊、聲學與獨立評估(s42、s45,每 label 40 個 dev prompts)
| 項目 | 結果 | 來源 |
|---|---|---|
| 重生音訊 | 8 label(s42: base/A3/A6/B1;s45: base/A3/A6/A6_perm),n=40,共 320 首;RM 重算與原值最大差 0.0057–0.0083(s42)、0–0.0065(s45) | REPORT:L879-L890 |
| 最後有聲時間 | A6 ≈29.95/29.96 s(尾靜音≥0.5s 比例 0%/3%),A3 27.98/27.51,base 27.03/26.51,B1 27.68,A6_perm 26.85;A6−A3 +1.98s(s42,40/40為正)、+2.46s(s45) | REPORT:L896-L925 |
| A6 主體音量 | 比 A3 大 1.6dB(s42,93%)/2.4dB(s45,95%),比 base 約 +3.0dB;尾段 flatness、>8kHz 比例與主體同量級,非噪聲填補;所有模型 clipping 0 | REPORT:L938-L940,L930-L937 |
| 全曲=0.8×主體+0.2×尾段 | 逐 seed 精確成立;7 seeds:A6−A3 主體 −0.166(0/7)、尾段 +0.845(7/7);重生 40 首:主體 −0.183/−0.189,尾段 +0.56/+0.88;A6−A6_perm 尾段 +1.17(40/40) | REPORT:L945-L955 |
| Audiobox(2560,2 seeds×40) | A6−A3 PQ −0.42±0.07/−0.38±0.09;CE −0.55/−0.52;CU −0.71/−0.57;PC +0.33/+0.40。A6−base PQ −0.25/−0.25;A3−base 四軸皆正;A6−A6_perm(s45) PQ −0.32 | REPORT:L1039-L1048 |
| Audiobox 分段 | 只評前24秒 A6−A3 PQ −0.30/−0.30、CE −0.57/−0.59(退步在主體);24–30秒 CE +0.37/+0.57 但 PQ −0.63/−0.57、PC +1.55/+1.88(6秒短於10秒視窗,僅參考) | REPORT:L1059-L1074 |
| CLAP(larger_clap_general) | A6−A3 中段10秒 s42 −0.008±0.009、s45 −0.024±0.014;三窗 +0.007/−0.004;eval 線 s42–45 中段 −0.016(0/4 為正) | REPORT:L1085-L1097 |
| 盲聽 | 素材就緒(48對,5題),真實聽測結果:沒有(「需要招募聽者」) | REPORT:L1111-L1128 |
| Phase B 快照 07:38(10 seeds,A6−A3) | +0.0276 [−0.0045,+0.0597],Holm p 0.0762(未過);A6−A6_perm(7 seeds)+0.1104 [+0.0702,+0.1507],Holm 0.0313 | REPORT:L1146-L1156 |
| 共同三臂 7 seeds | A6−A3 +0.0215 [−0.0108,+0.0537];A6_perm−A3 −0.0890 [−0.1286,−0.0494];排列臂低於標準A3,故 A6−排列「不能用作對 A3 的效應估計」 | REPORT:L1160-L1164 |
| 08:38 快照 | A6−A3 12 seeds +0.03117 [+0.00417,+0.05817] Holm 0.02539;A6−排列 9 seeds +0.11399 Holm 0.00781;限 9 個共同三臂時 A6−A3 +0.02758 [0.00111,0.05404] Holm 0.05469(未過 0.05);前24秒 −0.16663/尾6秒 +0.82238;中央CLAP 12 seeds 皆降 −0.01640 | REPORT:L1202-L1209 |
| 640→2560 配對(9 seeds,A6−A3) | 全曲 +0.0466→+0.0276(變化 −0.0190 [−0.0504,+0.0124]);前24秒 −0.1859 [−0.2092,−0.1625];尾6秒 +0.6486 [+0.5627,+0.7344];中央CLAP −0.01674 [−0.02104,−0.01245];三窗CLAP −0.00262(跨零);尾靜音 −0.819 [−0.946,−0.692]。(表格欄位在擷取時錯位,數值對應為推斷) | REPORT:L1217-L1234 |
| 各臂自身 2560−640 | A3 全曲 +0.2556 [+0.2193,+0.2920],A6 +0.2367 [+0.1979,+0.2754];A3 前24秒 +0.1800 [+0.1579,+0.2022],A6 前24秒 −0.0059 [−0.0393,+0.0276](跨零);尾6秒 A3 +0.5581,A6 +1.2067;中央CLAP A3 −0.00248,A6 −0.01922。結論:前段RM相對落差主要來自 A3 在前段進步 | REPORT:L1242-L1256 |
| prompt 切半(9 seeds) | 前24秒 −0.1778/−0.1939;尾6秒 +0.6454/+0.6517;中央CLAP −0.01094/−0.02254;三窗CLAP 方向在兩半相反(+0.00167 / −0.00691)。逐prompt 中央CLAP 與前段RM增量 Pearson 平均 +0.120 | REPORT:L1258-L1285 |
| 尾段權重敏感度(R0 Phase B,10 seeds,02:08) | 尾權重 w=0.20(原等權):+0.0276 [−0.0045,+0.0597],7/10 正;w=0.25:+0.0770 [+0.0426,+0.1114],10/10 正;零交點 0.1721,Fieller [0.1421,0.2047];08:38 的 12 seeds 交點 0.1685,Fieller [0.1433,0.1956]。標為探索性,非預先指定 | REPORT:L1287-L1317,L1208-L1209 |

### §3.D 軌跡/梯度/切換等真實 ACE-Step 診斷(單 seed 或少 seed,多為診斷)
| 項目 | 結果 | n / 條件 | 來源 |
|---|---|---|---|
| 有效 LoRA 位移 ‖ΔW‖=‖BA‖_F | @640樣本:A3 0.151、A6 0.309(各6 seeds)、A6_perm 0.128、B1 0.136;@2560:A3 0.580、A6 1.340、A6_perm 0.425、B1 0.469 | 自身軌跡 E;A6_perm 僅 1 seed(「只是指示性」) | REPORT:L1740-L1744,L1825-L1851 |
| 輸出空間偏差 ‖v−v_ref‖² | 640樣本:A3 1.4–1.7e-4、A6 1.5–1.7e-4(相同);2560樣本時 A6 約 11 倍 | 同上 | REPORT:L1742-L1744 |
| 相鄰增量 cosine(早期) | A6 0.74(9值,3 seeds)、A3 0.29(9值)、A6_perm 0.22(3值,1 seed);位移成長指數 p:A6 0.83–1.10、A3 0.57–0.59、A6_perm 0.53 | E,s45/46/49 | REPORT:L1746-L1750 |
| 跨 seed ΔW cosine @2560 | A6–A6 0.229(15對,0.222–0.234)、A3–A3 0.075、B1–B1 0.047(3對)、A3–A6_perm 0.057 | E | REPORT:L1752-L1755 |
| AdamW \|m̂\|/√v̂ 均值 @2560 | A6 0.44、A3 0.27、A6_perm 0.24、B1 0.28;純雜訊底線約 0.18(機制解讀為 C:平穩高斯逐座標模型,非證明) | 6 seeds | REPORT:L1756-L1761 |
| 梯度裁切 | A3/A6/A6_perm/B1 梯度範數中位 0.006–0.039(max_grad_norm=1),裁切比例 0;A5/A7 在 1280 樣本後裁切比例 0.88–1.0、梯度範數 3–12,「對應崩潰」 | 訓練 log | REPORT:L1762-L1765 |
| 六組配對梯度(s45 A6 @2560 checkpoint,6 個 prompt group) | 對齊差 g(A6)−g(置換平均)平方範數 6.025e-5、信號/變異 0.0370;排列平均−純量 1.095e-5;列均值差 3.990e-16;對齊梯度平方能量 69.6% 集中於單一組;A3 的信號/變異 0.01043 → A6 0.00907(未支持 SNR 上升);A6 與 A3 raw gradient cosine 0.98627–0.99972,AdamW 位移 cosine 0.99777–0.99998;六組中四組局部與全局梯度內積為負 | 1 checkpoint、1 訓練 seed;REAL 梯度 | REPORT:L1907-L1951 |
| s50 A6→A3 硬切換(640 首即切換 λ:1→0,1280 首) | 切換−固定A6:全曲 RM −0.112 [−0.184,−0.036]、前24秒 −0.004 [−0.061,+0.053]、尾6秒 −0.543 [−0.800,−0.314];固定A6−固定A3:全曲 +0.129 [+0.044,+0.211]、尾6秒 +0.608;切換−固定A3:全曲 +0.018 [−0.013,+0.044]、前24秒 +0.006、尾6秒 +0.065。Audiobox PQ 全曲 切換−固定A6 −0.078 [−0.226,+0.041];前24秒切換−固定A3 +0.045/+0.070/+0.073,固定A6−固定A3 +0.124/+0.195/+0.203。結論:切換未改善前段,尾段增益大幅縮小;「暫緩將640首即切換推廣到更多seeds」 | 單一訓練 seed s50,24 prompts,8192 次 bootstrap,未作多重比較校正 | REPORT:L1955-L2021(表欄位在擷取時錯位,數值對應為推斷) |
| s50 訓練安全 | 640→1280 最大20輪平均 reference MSE:固定A3 0.000258、固定A6 0.001508、切換 0.000407;門檻 0.05 | s50 | REPORT:L1968-L1973 |
| A8 批次投影 CPU 稽核(R2 日誌 40 rounds=320 groups) | FP32/FP16 皆無 fallback;FP32 下 24/320 組 mixture weight 因映射差改變 >1e-5(最大 0.129);FP32 轉型後最大列/欄殘差 3.32e-7/8.94e-7,FP16 1.40e-3/7.32e-3;41 項+16 項測試通過;可行性上界 \|a\|/(σ+ε) ≤ √(B(G−1)),B=8,G=4 時 4.899<5 | 未納入正式訓練 | REPORT:L2027-L2087 |
| A8 s42/640 回放 | 以 A6 的 160 份固定矩陣回放:66 輪超過 box 門檻,整體飽和率約 3.51%,最大單項 credit 修正 7.507;A8 的 160 份輸入套 clip 後 65 輪飽和(3.61%);無 joint fallback;第一輪梯度範數 0.00720985/0.00721223。現有紀錄「無法分開 weight 轉型、trainer 版本與其他數值差異」 | s42,R0 | REPORT:L2092-L2108 |

### §3.E Phase II 真實音訊分析(MuQ、RM 反事實、尾段權重)
| 項目 | 結果 | n / 條件 | 來源 |
|---|---|---|---|
| MuQ-MuLan 文字對齊(代理指標;full/first24/center10/tail) | 2560 A6−A3:s42 full −0.0448 [−0.078,−0.014];s45 −0.0260 [−0.062,+0.010];合併 n=80 −0.0354 [−0.060,−0.012](合併顯著,s45 單獨不顯著);差距在 tail 窗最大但 tail−pretail −0.015 不顯著;LUFS −16 後合併 full −0.0321;1280(R0、s50 三臂)與 320(R2)里程碑無可測差異。vocal prompt(各24個):s42 −0.0771 [−0.120,−0.037]、s45 −0.0360;non-vocal ≈ 0(表格欄位錯位,數值對應為推斷) | 2 seeds×40 prompts,bootstrap by prompt | REPORT:L2166-L2250 |
| MuQ 相關 | 與 RM ≈0(2560 ρ=−0.04,n=320);與 CLAP s50 ρ=+0.34(p=0.004);與 Audiobox(2560)PQ +0.117、CE +0.183、PC +0.139、CU +0.035。MuQ「是第三個獨立代理,和 RM 幾乎正交」,「不是真人品質的真值」 | — | REPORT:L2252-L2271 |
| RM 反事實(驗證 fold n=216,來自 24 個 prompt;**合成修改音訊餵 RM,不是生成模型**) | 條件−原始(整首 RM):fade27 −0.001;fade24 −0.015;cut27 −0.181 [−0.200,−0.161];end24_fade1s −0.412;white_snr20 +0.142 [+0.123,+0.163](82% 段落變高)。尾 6 秒:粉紅 +0.119、60Hz 嗡聲 +0.493(報告表欄位錯位,其餘 fill_* 列數值此處不抄) | n=216 | REPORT:L2491-L2501,L1404-L1413 |
| 「收尾比主體安靜多少」與「RM 尾段落差」 | Spearman +0.85(n=216);安靜收尾(<−15 dB,n=46)尾段落差 −1.61,持續到底(n=170)−0.42;結論:尾段RM 大部分在偵測「還有沒有持續的聲音」 | n=216 | REPORT:L2497-L2501 |
| 尾段權重 w=0.25(離線聚合) | exploit(白/粉/嗡聲 P(>原始))0.739→0.671;expl_dz +0.144→+0.054(減少約 62%/63%);仍保留約三分之一的截斷/長靜音懲罰(−0.138);與 Audiobox PQ Spearman 0.444→0.504(校準 fold);w=0:幾乎消除利用但失去截斷偵測 | 驗證+校準 fold | REPORT:L2511-L2547,L1411-L1413 |
| 以尾段權重重算 A6−A3(單位:原始分數 SD) | R0 1280:整首 +0.17 [+0.07,+0.27] → w0.25 +0.09 [+0.01,+0.17] → w0 +0.06 [−0.02,+0.13];s50 1280:+0.22 → … → +0.02;R2 低LR A6−A3 劣勢在只看前段時變大。結論:1280 時 A6 優勢「R0 的 65%、s50 的 91% 來自尾段」,w=0.25 時優勢縮小 47%(R0)/64%(s50) | 單 seed×24 prompts | REPORT:L2548-L2566 |
| 命題 R1 數值檢驗 | 每秒減常數的位置校正對所有 repo credit 方法與配對評估為空操作;368 組最大差 2.9e-15 | 數值 | REPORT:L2570-L2573 |

### §3.F 非真實(離線重播,reward 矩陣為真實,但模型未重訓)
| 項目 | 結果 | 來源 |
|---|---|---|
| P0 位置正規化離線重播(1,104 個 4×30 reward 群組:2560 首 A3/A6/A6_perm s42–s52 + R2 batch;候選先把每組 RMS 對齊 A6) | PN 的 RMS 只有 A6 的 0.73×;對齊 RMS 後飽和只從 0.0225→0.0163,昨晚 E4「0.023→0.001」是尺度效應;PN_repo 破壞 q 加權列約束(0.45×RMS)但 repo 版本事後 q 加權列中心化在完整 mask 下等於精確重投影,部分 mask 欄約束違反達 39–520;tail 能量比例 A6 0.50/0.40 → PN_repo 0.332/0.303;PNstable(5-bin 平滑、下限 0.25×平均、雙中心化、縮放回原 RMS):tail 0.362/0.321、方向不一致 2.2%、kurtosis max 3.66;R2 平均 κ=0.80 | REPORT:L2273-L2346 |
| λ 觸發器 leave-one-seed-out(405 組設定) | 10 折全選 α0.9、warm-up40、k2、persist25、dev&gap0.3;held-out A6 10/10 落在 peak−200~peak(靜態基準 9/10);|lead−100| 自適應 43.6、靜態 54.8;對照 A3/A6_perm 8/16 觸發(無早於 400);E9 規則 A3 觸發9次、A6_perm s47 於599、A5_s42 226、A7 203–219、B1_s42 628;結論「自適應只比靜態 knot 略好」,每 seed 峰值在 278–425,「先只記錄、不動作」 | REPORT:L2372-L2403 |
| Codex lambda_schedule(c015f9d,HEAD 9ad3b1f)審查 | ALL PASSED(含 2,000 組隨機 schedule);[[260,1],[340,0]] 線性:u=300→0.5,u=339→0.0125,u=340→0;發現(小):首 knot ≥ run 預算(如 [[700,0]] 於 640 更新的 run)會被接受但永不生效,建議 parse 時驗證;切換時不重置 AdamW moments(設計選擇) | REPORT:L2404-L2428 |
| 能量條件化校正與 MuQ ensemble | 負面結果:exploit 0.739→0.739(+0.145/+0.146 vs +0.144),「只看能量的校正無法區分等能量的噪音與等能量的音樂」 | REPORT:L2576-L2590 |

### §3.G 夜間本機研究(overnight_local_2026-12-13;證據等級 R=真實 RM/真實音訊、E=訓練 log 離線重放、T=toy+真 AdamW、S=合成)
| 項目 | 結果 | n / 條件 | 來源 |
|---|---|---|---|
| E1 RM 壓力測試(R,7,086 次評分) | 白噪音 SNR30 dB(base)尾6秒 +1.131 [+0.948,+1.329];粉紅 SNR20 +1.249;60Hz 嗡聲 −20 dB +1.010;尾段換成 12–18 秒(RMS 對齊,base)+1.194;A6 同處理 +0.075(跨零);27s 硬切靜音 A6 −1.444 vs base −0.241;1s dropout(12s 處)body24 −0.182;sham 極性反轉 −0.007(「Polarity is not a sham for this RM」);結論「尾段 RM 大致是『30 s 前是否還有持續聲音』的偵測器」;1 秒靜音影響範圍 lag0–2 平均 |Δ| 0.74,lag3 0.15,lag5 0.08 | 每 (seed,arm) 20 個 prompt(impulse 10 個);bootstrap 95% CI | OVERNIGHT_RESULTS.md:L6-L32 |
| E2b Audiobox(讀既有叢集分數) | 2560 A6−A3(各 seed 40 對):0–24s PQ s42 −0.300 [−0.425,−0.177]、s45 −0.295 [−0.483,−0.119];24–30s PQ −0.625/−0.572、CE +0.370/+0.573;full PQ −0.422/−0.383;A6−A6_perm(s45)0–24s PQ −0.216 [−0.421,−0.018];「獨立模型確認 A6@2560 的 body 也變差了」 | 2 seeds×40 | OVERNIGHT_RESULTS.md:L34-L47 |
| E10 既有 CLAP(seed 42) | A6@2560−A3@2560 中央10秒 −0.044 [−0.074,−0.019];A6@1280−A6@2560 +0.033 [+0.012,+0.055];三窗平均無差異 | s42,24 prompts | OVERNIGHT_RESULTS.md:L49,L136-L143 |
| E10 驗證分數 | A6@1280−A3@1280 R +0.097 [+0.041,+0.157]、尾6秒 +0.352、body24 +0.034 [−0.011,+0.076];A6@2560−A3@2560 R +0.061 [−0.129,+0.220]、body24 −0.114、尾6秒 +0.762;A3@2560−A3@1280 R +0.161 body +0.114 | s42,24 prompts | OVERNIGHT_RESULTS.md:L138-L143 |
| E3 獎勵聚合(2-fold,校準自另一 seed) | 平均(現行):與 Audiobox PQ Spearman 0.50/0.25,整段白噪音 SNR10 使 A3 ΔR +0.090/+0.138(獎勵加雜訊);尾段權重 0.25:0.53/0.33,−0.009/−0.008;只用 0–24s 0.53/0.35;CVaR 最低30% 0.30/0.08 且 ΔR +0.392/+0.575(更差);5 秒平滑取 min 0.16/−0.02,ΔR +0.662/+0.922(更差);限制:24 秒切點是看過同一批音訊決定、Audiobox 非人類評分 | s42/s45 | OVERNIGHT_RESULTS.md:L51-L63 |
| E4 credit 離線重放(1,104 個 4×30 group,λ=1) | 尾6秒占 credit 能量(早/晚):A6 0.463/0.409、A6_perm 0.201/0.212、A8 joint 0.483/0.417、A6+position 0.311/0.281、A6+移動平均 0.478/0.435、A5 0.502/0.461、A7 0.626/0.542、group_centered 0.409/0.332;飽和率 A6 0.023/0.016、A5 0.105/0.097(A7)等;尾段 6s 只占 20% 時間卻拿 41–46% A6 temporal credit 能量(組內殘差 SD 尾 0.63 vs body 0.39) | 離線 | OVERNIGHT_RESULTS.md:L65-L77 |
| E5 Body Gate(toy 200 試驗×60 步,真 AdamW) | 兩種 gate(pcgrad_raw、disp_gate)都落在「加大 body 權重 β」Pareto 前緣上或其內側(disp_gate β=0.3 被 plain β=1 支配);toy 不能推論到音樂模型 | T | OVERNIGHT_RESULTS.md:L79-L95 |
| E5 退火觸發 | tail−body gap EMA≥0 在 640 次更新內從未觸發;改為「EMA gap 比 update-40 值上升 0.3」:A6 在第 185/282 次更新觸發,A3_s46 在第 588 次;門檻看過同一批 run 後決定(樣本內) | E | OVERNIGHT_RESULTS.md:L80 |
| E5 Adaptive λ(S) | 真實信號 0 時樣本內增益 +0.117(n=4)/+0.008(n=64),新資料一律為負(−0.463/−0.016);信號 0.3 時交叉擬合新資料增益 n=4/8/16/32/64 為 −0.40/−0.13/−0.01/+0.04/+0.07;λ 估計 SD(n=4)0.62 | S | OVERNIGHT_RESULTS.md:L95 |
| E6 credit 可靠度 | DC 殘差 test-retest:body24 0.929/0.950、tail6 0.982/0.987;尾段占 DC 能量 0.737/0.756;列平均(global)相關 0.981/0.983 | 同 prompt 4 模型、chunk offset 0/2/3/7/8 s | OVERNIGHT_RESULTS.md:L97-L101 |
| E6 A8 邊界 | adv_clip=5,G=4,等長 mask:fallback 0%,平均 2.4 次迭代;A=1.5:54%;A=1:100%(√3=1.732);不等長 mask:99.5–100% fallback;R2 整批32列:A=2 有 67%,A=3 有 8%,A=5 為 0% | 離線 | OVERNIGHT_RESULTS.md:L102-L106 |
| E8 訓練獎勵軌跡(10 配對 seeds) | A6−A3 body24(每格 320 樣本):+0.001,+0.008,+0.034,+0.068,+0.084(峰值,1600 樣本),+0.059,−0.040,−0.112(最後一格,CI [−0.137,−0.083]);正 seed 數 9,10,10,10,10,9,2,0;tail6 單調升至 +0.993 再 +0.903;整段 R 峰值 +0.226(1920 樣本)後降至 +0.091。A6−A6_perm(6 seeds)body 峰值 +0.103(1280–1600),最後一格 −0.066(0/6 為正);A6_perm−A3 body −0.054 全程略負;A7−A3(3 seeds)1600 樣本後崩潰,最後一格 body −0.795 | E | OVERNIGHT_RESULTS.md:L108-L125 |
| reference deviation(最後80次平均,相對前80次倍數) | A6 6.7e-3–1.3e-2(39–90×,10 個);A3 4.5e-4–1.3e-3(3–8×);A6_perm 2.1e-4–5.8e-4(1–4×);梯度範數 A6 0.034–0.052(2.8–5.0×)、A3 0.016–0.021、A6_perm 0.013–0.018 | E | OVERNIGHT_RESULTS.md:L124-L125 |
| E9 在線觸發(門檻由 s45/s46 定,其餘 8 seeds 測試) | body 優勢峰值(80 次更新移動平均)第 278–425 次(中位 390),轉負第 440–561 次(中位 484);dev×4 觸發 8/8、早於峰值 7;gap+0.3 觸發 8/8、早於峰值 8,但對照組(A3/A6_perm 共16)10 個 run 誤觸發、最早**第 110 次**;梯度範數×2 對照 15 個 run 誤觸發、最早 239 | E | OVERNIGHT_RESULTS.md:L127-L134 |

### §3.H 其他 Phase B/交接結果(TNFT 文件)
| 項目 | 結果 | 條件 | 來源 |
|---|---|---|---|
| Codex 6-seed 稽核快照(12/12) | A6−A3 全曲 +0.03625 [−0.01788,+0.09039],exact p=0.15625;前24秒 −0.16742;後6秒 +0.85093;A6−A6_perm(Phase B,n=3)+0.14608(exact p=0.25);同批 A6−A3 +0.03055 | n=6 / n=3 | CAUD/CODEX_TO_CLAUDE_HANDOFF.md「可以直接引用的結果」 |
| 7 seeds 2560 | A6−A3 全曲 +0.036 [−0.007,+0.080],p=0.078;前24秒 −0.166(0/7);最後6秒 +0.845(7/7);A6−A6_perm(4 seeds)+0.129 [+0.069,+0.189] 4/4,p=0.125,Holm 0.156;A6_perm−A3 −0.097 | 7/4 seeds | TNFT/AGENT_HANDOFF.md:L36-L38 |
| R2 安全中止 | R2-A3 第 12 輪(參考偏差 5 輪均 0.0553>0.05);R2-A6 第 10 輪(均 0.139,逐輪 0/0.0004/0.002/0.007/0.018/0.019/0.025/0.040/0.126/0.486;R_mean 第 7 輪 +0.40→第 10 輪 −1.17;梯度範數 0.008→0.30)。Rubric 1280 未跑(兩臂 gate FAIL)。「門檻沒有改」 | s42,640 | TNFT/AGENT_HANDOFF.md:L38-L58 |
| A8 pilot 640(s42) | validation(24首)R−base +0.058;同預算 A3 +0.008、A7 +0.009、B1 +0.006、t16 A3 +0.032、t16 A7 +0.059;bottom10 +0.145(A3 +0.005);「單一 seed,沒有信賴區間;沒有 640 的 A6 validation 可比」 | 單 seed | TNFT/AGENT_HANDOFF.md:L44 |
| 筆電音訊分析 | A6 最後有聲 29.95 s(其他 26.5–28.0 s);尾段 RMS −17 dBFS(A3 −32 到 −36);主體比 A3 大聲 1.6–2.4 dB | | TNFT/AGENT_HANDOFF.md:L45 |
| 早期 GPU 工程檢查 | 30 秒 latent [1,750,64];固定 seed stock sampling 重複誤差 0;scalar NFT 等價測試通過;AIME RM preference accuracy 0.6987;Analytic Gaussian flow toy 400 updates:standard 目標誤差 0.0461–0.0798,correct temporal 0.0055–0.0084,projected 0.0046–0.0085,permuted 0.4677–0.6223(SYNTHETIC);ACE-Step synthetic RMS reward 4 prompts 單 seed 差:standard +0.005519、clip-centered +0.006591、projected +0.001663、permuted −0.001410(「幅度小、單seed、未做顯著檢定」,硬體不同不宜跨比) | | TNFT/RESULTS.md:L5-L11 |
| 12/13 Phase III 增量(Codex 重算) | 1,104 組:原作者 8 組 pooling 後 Early 超額峰度 43.75→3.87、Late 41.96→7.06;s45 init 六組真梯度尾 24–30 秒平方能量佔比中位:A6 local 57.35%、global 11.14%、置換 local 27.75%;A6 對置換六組同方向,單尾 p=.015625、雙尾 .03125;擬長程候選只保留「local-only shrinkage STD」 | REAL reward 重播/REAL 梯度 | TNFT/PHASE3_INCREMENT_2026-12-13.md:L7-L35 |
| 固定 checkpoint 六組配對梯度 | 見 §3.D「六組配對梯度」;跨組二階矩估計式 ‖E v‖²^=Σ_{i≠j}G_ij/(n(n−1))、trCov^=(Σ G_ii−Σ G_ij/n)/(n−1);對齊差 6.025e-5(信號/變異 0.0370,留一範圍 0.0072–0.0506);排列平均−純量 1.095e-5(0.00127);三項重建殘差 2.71e-20 | s45 checkpoint,6 groups | TNFT/MATCHED_GRADIENT_SIX_2026-12-13.md:L1-L31 |

## 4. 負面結果、失敗與崩潰(含已知/疑似機制)

### §4.A 真實 ACE-Step 與工程(依報告)
- 【A6 不收尾/RM 偏差】A6 音樂持續到 30 秒截斷點(尾段只比主體低 0.4–0.6 dB),其他臂在約 26.5–28 秒淡出;只有時間對齊的 A6 學會不收尾,B1/A6_perm 不會。RM 對「結尾有聲」強偏好:補零 −2.74、反射 −0.56、重複前段 +0.10、原始 −1.49 [尾段平均r]。(REPORT:L920-L941,L1356-L1371)
- 【獨立品質(2560)】Audiobox 在兩個 seed 判 A6 比 A3 與 base 差(PQ −0.42/−0.38;A6−base −0.25/−0.25),僅 PC 上升;報告稱「今天最重要的負面結果」;符合 reward hacking 操作定義(優化目標上升、獨立品質下降),但 Audiobox 亦為學習模型、只有 2 seeds、無真人盲聽。(REPORT:L1020-L1034,L1130-L1142)
- 【A6 前段退步】A6−A3 前24秒 RM −0.164(17 seeds,幾乎每 seed 為負)、中央CLAP −0.0157;前段差從第0秒即開始(每5秒區段 −0.11/−0.16/−0.17/−0.18/−0.18);約 20–25% 來自後視窗洩漏、75–80% 在單評前24秒時仍在。(REPORT:L1352-L1354;L976-L980)
- 【A7 長訓練崩潰】A7 與參考的偏差在第240–400次更新每80步放大約17–19倍;2560 首 bottom10% −1.070、CLAP −0.125(見 §3.B;表格有欄位錯位)。報告:「A7 在長訓練崩潰,再加640首 seed 沒有價值」。(REPORT:L790-L792,L837-L840,L796-L805)
- 【A5 崩潰】已於後續列確認:見下方「A5/A7 梯度崩潰」與 PLAN_TO_MONDAY_2026-12-11.md:L191(「A5 在 2560 首也會崩…A5 沒有投影,所以可以排除『投影造成崩潰』」,為當時的預測/計畫;報告 L790-L840、L1762-L1765 為實測)。
- 【DDPO 兩臂(A1/A2)】640首、LR1e-5 下等於 A0(KL 1e-5 級),不是 Flow-GRPO 的結論,只是「步長不足」的例子。(REPORT:L649-L653,L696)
- 【標準 NFT(A3)】640首幾乎沒動(+0.005),步長不足。(REPORT:L695)
- 【Rubric R2 原始兩臂】原 R2(LR 3e-4)A6 第10輪觸發安全中止(reference MSE 0.4862,grad norm 0.2965);低LR 1e-4 後兩臂均低於 0.05 門檻;「現有觀測未支持『裁切飽和是原始R2崩潰的主因』」。R1 A6 在第61輪中止,缺同預算資料。(REPORT:L1544-L1548,L1575-L1587)
- 【R2 LR/音質】原 R2 A6−A3(s42,24對):全曲 RM −0.583、Audiobox PQ −1.393;低LR 後 RM −0.106 [−0.236,+0.002]、PQ −0.118 [−0.300,+0.068];低LR 下「尚未觀察到 A6 的 PQ 或 CLAP 優勢」,不足以宣布等效;暫緩延長 R2 多 seed。(REPORT:L1599-L1631)
- 【初版 Matched Gradient】CPU/CUDA 梯度 assignment 的 device bug,matched pilot 失敗,後續已修並以真模型重跑。(REPORT:L110-L113,L1718)
- 【toy 結果】寬耦合(±4秒)時所有 5 秒視窗 temporal credit 輸 C0(0.41 vs 0.15–0.32),且輸給自己的置換/平移對照;固定 λ 160 次贏 C0、640 次輸 C0(命題 8)。SYNTHETIC。(REPORT:L520-L522,L593-L597)

### §4.B 真實 ACE-Step:崩潰與 A6 長程
- 【A6 硬切換無效(s50)】640首後 λ 由 1 切為 0:前24秒 RM 未改善、尾6秒增益由固定A6的 +0.608 大幅縮小;Audiobox 與 CLAP 無前段改善;暫緩推廣到更多 seeds。(REPORT:L1955-L2021)
- 【A5/A7 梯度崩潰】A5/A7 在 1280 樣本之後梯度裁切比例 0.88–1.0、梯度範數 3–12;A7 跨 seed cosine 0.59 是「崩潰模式的共同方向」,速度偏差到 2560 樣本為 2、裁切比例 1.0。機制(文件說):未雙重置中使共有輪廓(結尾 −4.2 級)進入全域,造成 11–15% 飽和、梯度放大。(REPORT:L1765,L1850,L846-L853,L857-L870)
- 【A8 joint solver 反例】兩首有效時間互斥時 LP 可行但目前 solver 退回(記為 infeasible);「報告 fallback 時應稱『未使用 joint projection』」。(REPORT:L2044-L2066)
- 【A6 SNR】六組真梯度 SNR 由 A3 0.01043 降至 A6 0.00907,「證據目前不足以支持整體梯度 SNR 上升、長程改善或獨立品質提升」。(REPORT:L1943-L1951)
- 【A6−A3 1280首配對審查】A6 的主效應(全曲、尾段)在 640 首最高(全曲 +0.0466)、2560 首降為 +0.0276;前24秒 RM 與中央 CLAP 相對 A3 的下降發生在 640 到 2560 之間(確切時點未定,需中間里程碑)。(REPORT:L1217-L1234)

### §4.C 評估/RM/合成
- 【MuQ 文字對齊下降】2560 A6<A3(合併 −0.0354,顯著),集中於含人聲 prompt;1280/320 無可測差異。(REPORT:L2238-L2250)
- 【RM 可被利用】白噪音 20 dB SNR 使整首 RM +0.142(82% 段落變高);粉紅/嗡聲使尾6秒 +0.119/+0.493;突然截斷 −0.181、長尾靜音 −0.412;「RL 有可能學到加噪聲」(早期擾動實驗:加噪聲區內分數上升)。(REPORT:L1404-L1413,L2494-L2496,L742-L745)
- 【能量條件化 RM 校正無效】(REPORT:L2576-L2590)
- 【觸發器】自適應 λ 觸發只比靜態 knot 略好;對照 A3 也有 8/16 觸發(不宣稱對照組不會觸發);k=2 時 2 個對照在 400 前觸發。(REPORT:L2379-L2395)
- 【Toy:寬耦合】寬(±4秒)耦合下沒有任何 temporal credit 贏 C0(退火最接近:C3 0.46、C2dc 0.38 對 C0 0.50)。SYNTHETIC。(REPORT:L612-L615)
- 【選擇性 credit(selective)】每個覆蓋率都是「依 dc 選」<「隨機選」(25%:0.68 vs 0.74);最差3秒平均分數 SEL −0.785、RND −0.787、C0 −0.812,「沒有顯示選擇性對最差片段有額外好處」。SYNTHETIC。(REPORT:L529-L531)
- 【尾段 reward 完全丟掉】合成實驗 §5 顯示「訓練時完全丟掉尾段 reward 會讓尾段失控」(w=0 不可行)。(REPORT:L2544-L2545)

### §4.D 補:候選方法與 patch 的失敗反例
- 【MuQ tail ensemble】γ=8(格點上界),exploit 機率 0.739→0.684 但 expl_dz +0.144→+0.190、截斷偵測 −0.406→−0.051、自然淡出 −0.014→−0.034;「4 項指標 3 項變差,不建議作為訓練 reward 校正」。(REPORT:L2592-L2609)
- 【合成 body weight×2 / PN / A8 / Body Gate】與 A6 無顯著差異(檢定力不足,不代表等價)。(REPORT:L2644-L2648)
- 【合成:切到 λ=0】前段增益 40–100 次更新內消失;退火到 0 在無偏環境也掉。(REPORT:L2660-L2663,L3273)
- 【λ 觸發器】R2 低 LR 640 首 A6 中止風險高(外推 608–736 首中止,回測 R1 A6 預測 288–332 實際 244,擬合偏晚);R2 尚無實際中止結果。(REPORT:L2729-L2733,L2839-L2841)
- 【R2 超二次成長】原 R2 指數 3.0–3.85 超過平穩 Adam 上界 2;梯度範數 10 輪內成長 24–39 倍但 Adam 模擬 dev 比值只 0.82–0.93,「不能解釋超二次成長(命題 A2)」,原因未定。(REPORT:L2734-L2738)
- 【PNstable 異質 mass】完整 mask 但各曲目使用不同 temporal mass 時欄和殘差達 0.595;partial mask 拒絕無法涵蓋;保持離線候選。(REPORT:L2849-L2853)
- 【時間 reward 加權 patch】異質長度/mask 下,即使 raw 每秒都是 1,含尾段樣本得 0.85、尾段全缺樣本得 1.00(分母 30 vs 25.5)。(REPORT:L2855-L2861)
- 【clip-centered/direct-additive 共同 offset 不變性失敗】固定反例 mixture weight 差達 0.678。(REPORT:L2864-L2867)
- 【weighted projection 反例】λ=1 近零全域尺度時 clipping 可改變映射後列平均;|a|=L 的 box 數學可行但程式在嚴格內點之外 fallback;eps=0 常數 reward 可生非有限權重。(REPORT:L2953-L2957)
- 【screen 1 合成】沒有重現「proxy 升、真品質停滯或下降」;不能下「A6 不會放大偏差」結論。(REPORT:L3273-L3274,L3364-L3366)

### §4.E 夜間與審查階段
- 【A6 body 優勢先升後降(E8)】A6−A3 的 body24 優勢在 1600 樣本達 +0.084(10/10 seeds 為正),至 2560 變 −0.112(0/10 為正);整段 R 峰值 +0.226 後降至 +0.091;「A6 的長程優勢不單調」。(OVERNIGHT_RESULTS.md:L108-L125)
- 【gap 觸發誤報】tail−body gap +0.3 觸發在對照組 10/16 run 誤觸發,最早第 110 次;梯度範數×2 觸發在 15/16 對照誤觸發。(OVERNIGHT_RESULTS.md:L130-L134)
- 【CVaR/min 聚合更差】CVaR 最低 30% 與 5 秒平滑後取 min 與 Audiobox 一致性降低且 ΔR(白噪音)升至 +0.392~+0.922,「比現行平均更差」。(OVERNIGHT_RESULTS.md:L51-L63)
- 【Body Gate 無優勢】被「加大 body 權重 β」Pareto 支配。(OVERNIGHT_RESULTS.md:L94)
- 【MuQ blocked → 後解】E2 MuQ-MuLan 在夜間 BLOCKED(缺 tokenizer、未經同意不下載);後於 Phase II 以官方 tokenizer 完成(見 §3.E)。(OVERNIGHT_RESULTS.md:L48;REPORT:L2166-L2173)
- 【夜間 FAILURE_LOG 12 項】含 E1 RNG 非可重現(PYTHONHASHSEED)、Audiobox/LAION-CLAP 本機未安裝、E5 Body-Gate 指標寫錯重算、post-E1 chain 自我匹配而空等 9 小時、E1 resume 重複列、獨立檢查抓到敘述錯誤(「RM 看不到 body 退化」錯、deviation 範圍僅 s45/s46、λ patch 與 Codex c015f9d 重複而作廢)。(overnight_local_2026-12-13/FAILURE_LOG.md:L5-L48)
- 【Phase II FAILURE_LOG】R1 日誌外推回測偏晚、合成模型沒重現 A6 長期劣化、Adam v̂ 落後假說被削弱(原始 R2 比值 0.82–0.93)、W1′ 漏交叉項、L1「λ≈0.5 最高」撤回、措辭過度推論(R2「主因是步數少」、calib70 基準寫錯、「尾段差<0.02」、尾段佔比「一半到三分之二」、T1「結構性」)。(local_phase2_2026-12-13/FAILURE_LOG.md:L13-L20)
- 【Phase III 獨立審查 19 項】1 高(K2 缺符號條件)、10 中、8 低,全部已修;見 §5。(INDEPENDENT_REVIEW_P3.md:L12-L30)

### §4.F 工程/程式缺陷(CAUD 稽核;非訓練結果)
- 【評估 cache 簽章缺口(P0)】`weekend_eval.py` 的完整與部分 cache 可跨 adapter 以相同 label 混用;CPU fixture 重現「完整輸出回舊 A、部分輸出一半 A 一半 B 而 header 標 B」。既有分數是否受影響「按凍結快照證據判讀」;已存 46 個開發標籤中 22/22 長程標籤與訓練 summary 吻合,但未存 partial JSONL 與 adapter 簽章。(CAUD/CODEX_INDEPENDENT_AUDIT_PHASE2_2026-12-12.md §8,§8.1;CODEX_TO_CLAUDE_HANDOFF.md「優先修正」1)
- 【Rubric gate 缺值放行(P1)】`weekend_worker.py` 的 `rubric_ok(None)` 回 true,缺 validation 時仍可延長;A6_perm 是看過 validation 才擴充的適應性 pilot,只能在共同預算比較。建議 pass/fail/missing 三態。(同上 §8,§8.2)
- 【log/checkpoint 非單一交易(P1)】Phase I「硬中止會留下未 commit 的完整重複列」判斷過廣,已更正:現行程式會清除步數高於 checkpoint 的完整尾列;破損 JSON、已 commit 步數內重複列([1,2,2,3]→留 [1,2,2])、state replace 與 milestone 之間硬中止仍有缺口。(同上 §8.3)
- 【DDPO parity gate 只看全曲(P1)】逐秒 log ratio (+.001,−.001)、credit (+1,−1) 時全曲 ratio=1,gate 不攔但兩個局部 surrogate 於 clip .0001 皆被 clip;未確認 GPU 正式 run 觸發;現行 Phase B R0 NFT job 不走 DDPO。(同上 §8.4)
- 【A8 fallback 語意(P2)】可行但缺嚴格內點的案例(邊界可行、support 不連通)被 solver 退回並記為 infeasible;FP32 pre-cast 殘差 5.05e-11 對比 post-cast 反推欄和殘差最大 2.98e-7。(同上 §8.4;TNFT/A8_BATCH_AUDIT_2026-12-13.md:L11-L25)
- 【Matched gradient pilot 第一次失敗】`adamw_update` 把 CPU 梯度指派給 CUDA tensor(device bug),12:22:30 UTC 失敗;後以真模型重跑(六組配對梯度)。(TNFT/AGENT_HANDOFF.md:L58-L66;REPORT:L110-L113)
- 【guidance=7 工程短跑、synthetic jobs 1313–1315】不是有效訓練負結果:HF activation checkpointing 與 ACE-Step decoder 不相容(101 vs 90 saved tensors);`pilot.json` guidance=7 不是原論文 CFG-free policy,只作工程診斷。(TNFT/FAILURE_ANALYSIS.md:L7-L9)
- 【RM 不是可靠 1 秒定位標註】靜音與結尾淡出對 RM 分數影響強,centered 5 秒 pooling 與 MERT 上下文讓局部擾動影響鄰近甚至較遠位置。(TNFT/FAILURE_ANALYSIS.md:L13)
- 【peak normalization 與 gpu_hours 定義】stock generator 預設 peak normalization 改變振幅類 reward 的最佳化問題;summary.json 的 gpu_hours 實為 training loop wall time,不得當完整 GPU-hours 發表。(TNFT/FAILURE_ANALYSIS.md:L14-L15)
- 【cfg1 projected run 拒絕 resume】來源版本由 98dda6d 變為 d26670d 被正確拒絕,以原 commit 快照重建恢復。(TNFT/FAILURE_ANALYSIS.md:L5)

## 5. 撤回的主張與被反證的假說

| 編號 | 被撤回/被反證的主張 | 誰、為何、結果 | 狀態 | 來源 |
|---|---|---|---|---|
| R-01 | 「洩漏對 A6 有利」(附錄C:裁到24秒洩漏方向有利 A6) | Claude(報告作者 session)於 12/13 20:00 實測更正:只評前24秒時 A6 前段分數提高 0.10、A3/base/A6_perm 只提高 0.04–0.07,A6 的結尾內容反而拉低第18–23秒分數;A6−A3 前段差約 20–25% 來自洩漏 | 撤回 | REPORT:L1342-L1350,L967-L982 |
| R-02 | 命題 T1 之「λ≈0.5 最高」(直接重播) | 「已撤回:iid 資料上同樣出現,是統計量假象」 | 撤回 | REPORT:L2757-L2759 |
| R-03 | 「A2:梯度層級放大器證據」(初版用 L1 credit 佔比 0.34 對照梯度能量 L2 0.57) | 兩者度量不同,「這個說法撤回」 | 撤回 | REPORT:L3121-L3122 |
| R-04 | cross-fit 局部性比 ℒ̂ = 0.013/−0.041 | 在該資料不可估(跨 prompt A3 內積總和為負,分母 ≤0),「撤回」 | 撤回 | REPORT:L3252-L3253 |
| R-05 | 第一版 AR(1) 最佳尾段權重 0.30(漏交叉項) | 已更正:AR(1) (φ=0.858) 含交叉項 0.18,再修正 s² 去均值偏誤為 0.28(iid 給 0.035,與實測不符);W1 重算 w*=0.178267 | 更正 | REPORT:L2766-L2769,L2830 |
| R-06 | 昨晚 E4「PN 飽和 0.023→0.001」 | 是尺度效應(PN RMS 只有 A6 的 0.73×);對齊 RMS 後只從 0.0225 降至 0.0163 | 更正 | REPORT:L2318-L2321 |
| R-07 | 命題 10「AdamW 消掉步長混淆;步長相同、方向不同」 | 只在輸出空間、640 樣本成立;參數空間不成立(ΔW 2.0×);2560 樣本輸出空間 A6 約 11 倍;建議修正為「只在單步、固定梯度尺度下成立」 | 修正(建議) | REPORT:L1740-L1744,L1767-L1770 |
| R-08 | 「A6 降低梯度變異數/提高 SNR」 | 未被量測,「不能寫成結論」;六組真梯度顯示信號/變異 A3 0.01043→A6 0.00907 | 未成立 | REPORT:L1735,L1943-L1951 |
| R-09 | 「裁切飽和是原始 R2 崩潰主因」 | 「現有觀測未支持」 | 未成立 | REPORT:L1546-L1548 |
| R-10 | 先前高斯 null 訊號斜率 1.39–1.44 疑似錯誤 | 其實是 κ_group/κ_pool=1.5/1.0435=1.4375,「不是錯誤」 | 澄清 | REPORT:L3006-L3007 |
| R-11 | 盲聽說明檔「兩段都是純器樂」 | 與清單(含人聲 prompt)不符,已修正 | 更正 | REPORT:L1126-L1127 |
| R-12 | 「A6 的 RM 增益來自真品質」類說法 | 2560 時 Audiobox/CLAP/MuQ/主體 AIME 皆不支持;符合 reward hacking 的操作定義(優化目標上升、獨立指標下降),但未經盲聽 | 未獲獨立證實 | REPORT:L1130-L1142 |
| R-13 | A7 短程優勢(640 首 +0.006,13/13 seed) | 長訓練崩潰;「再加640首 seed 沒有價值」 | 被長程反證 | REPORT:L790-L792 |
| R-14 | K2「最佳 λ* 駐點=最佳上升步」(缺符號條件) | Phase III 獨立審查(IR3,1 項「高」嚴重度,已修):ρ=(a+λb)²/M 是平方、不分方向;只有 ae−bd>0 才是上升方向;反例 (a,b,c,d,e)=(0.1,1,1,0.5,1) 時 λ*=−2.375 但 a+λb<0;「一步最佳」改用曲率度量(0.205) | 更正 | IR3:L12-L30;MCV:L29,L56-L61;REPORT:L4380-L4430 |
| R-15 | M1「ε 足夠大時 λ_rob=0」 | 還需 b̃′(0)>0;反例 b̃=λ² 時 λ_rob=1/(2ε)>0 | 更正(加條件) | REPORT:L4431-L4444;IR3 |
| R-16 | D1 參考正則平衡位移 Δ_eq≈m_b/(2κ_ref)(初稿) | 量綱錯,改為 −H_ref⁻¹ m_b/(2κ_ref);仍標「未經獨立驗證」;AdamW weight decay 項未納入 | 更正,未驗證 | REPORT:L4638-L4649 |
| R-17 | 初稿 R1(iv) κ_G=G/(G−2)=2 | 被高斯 null 訊號斜率 1.39–1.44 抓到;獨立 MC 對原版 z=−592 FAIL;正確 κ_G=(G−1)/(G−2)=1.5(G=4) | 更正 | REPORT:L4525-L4560;MCV:L16-L17 |
| R-18 | A2「Adam 會額外放大局部化偏差」 | 獨立 MC 否證(本模型:SGD ×2.64(乾淨 ×4.92)>Adam ×1.66(×2.41));只剩 K1 期望值效應(λ 本身把更新導向局部化偏差)的支持 | 反證(本模型) | MCV:L31,L70-L75;REPORT:L4624-L4636 |
| R-19 | A1「純雜訊座標 n 步位移≈0.23 lr√n」 | 獨立審查更正:位移≈lr√n | 更正 | REPORT:L4617-L4622 |
| R-20 | W1「最佳尾段權重 0.30」(第一版) | 漏交叉項;含交叉項 0.178,去均值偏誤修正後 0.277(見 R-05) | 更正 | FL2(W1′ 條);REPORT:L2830 |
| R-21 | 命題 5(12/10)「A5→A7→A6→A8 是一串投影」 | 只有 clip 前仿射部分可串;A8≠P_B∘P_S,≠P_{S∩B}(A7) | 更正 | REPORT:L3764-L3779,L3863-L3865 |
| R-22 | PLAN_V2 §2.1「近端項永遠把模型拉回 old policy」 | 更正:只拉回不沿 ε 的分量;沿 v−v_old 方向沒有近端力 | 更正 | REPORT:L3857-L3862 |
| R-23 | 「clip 之後均勻置換⇒期望梯度=標準 NFT」 | 反例(相對差 0.40);實際 A3 2560 紀錄 |E[clip]−…| 平均 0.05、p99 1.07、41% 的組有飽和;B1−A3 dev −0.10 | 反證 | REPORT:L3666-L3689 |
| R-24 | 命題 T1「結構性」證據 | 不足,已依驗收改「只給定性結論」;A3 p=2.26 代入 u*≈88 對照實際 452–599 才觸發 | 弱化 | REPORT:L4288-L4332 |
| R-25 | 「RM 看不到 body 退化」「E5 Body-Gate 指標」等夜間敘述 | 夜間獨立檢查抓到敘述錯誤/指標寫錯,已重算;其「λ patch」被 Codex c015f9d 取代、patch 作廢 | 撤回/取代 | ONR;overnight_local_2026-12-13/FAILURE_LOG.md |
| R-26 | Phase I 判斷「硬中止會留下未 commit 的完整重複列」 | Codex 更正:現行程式會依 checkpoint step0 過濾尾列(見 §4.F) | 更正 | CAUD/CODEX_INDEPENDENT_AUDIT_PHASE2_2026-12-12.md §8.3 |
| R-27 | Phase I「2/3 seeds regress」(Codex 稽核記錄) | 該陳述指「worst 10% 的兩種定義」:兩種定義給相反符號(+1.1890 vs −0.1061),不能直接當作整體 regress | 限縮 | CAUD/CODEX_INDEPENDENT_AUDIT_2026-12-12.md §4(摘要) |
| R-28 | 「PN 是改善 A6 飽和的方案」 | 見 R-06;且 PNstable 在各曲 temporal mass 不同時破壞欄和 | 未成立 | REPORT:L2318-L2321,L2849-L2853 |
| R-29 | 真人品質結論 | **從未被撤回,而是從未存在**:盲聽素材已備(48 對)但未收資料 | 未驗證 | REPORT:L1111-L1128 |
| R-30 | 12/10 CREDIT_THEORY 的 TH 推導(假設 A 局部性、λ=1+5 點平滑) | 文件自述「是假說,不是已證明的最優解」;後續 BLITZ 以 TH 為主,後續報告以 A6 為正式臂,TH 的 5 點平滑 adjoint 在報告中未見 GPU 勝出紀錄((推斷):未找到 TH 結果,可能因 BLITZ 未完成) | 未驗證 | TNFT/CREDIT_THEORY_2026-12-10.md:L5,L38;TNFT/BLITZ_2026-12-13.md:L1-L23 |

**「來源矛盾」(不裁決;我只列兩邊說法)**
| # | 矛盾 | 來源 |
|---|---|---|
| X-1 | 來源矛盾:REAL_CREDIT_TAILS.md 說 pooled std 使全域 advantage「不再有界(max 2.9–3.8)」;MCV 與 MP3 §S1 說 pooled 整段 advantage 仍有界(界 √(B(G−1))=4.899<L) | local_phase3_2026-12-13/results/REAL_CREDIT_TAILS.md:L41-L42;MCV:L27 |
| X-2 | 來源矛盾:REAL_CREDIT_TAILS.md 仍寫「κ̂ 接近 null⇒獨立部分的放大適用」;同檔標頭與 IR3(第 9 項)說 κ̂ 不能用來推 β²,該句應刪 | REAL_CREDIT_TAILS.md:L44-L46;IR3 |
| X-3 | 來源矛盾:pooled 下與 group λ=0.25 公平對應的 λ,REPORT 說約 0.35;HANDOFF_P3 說 0.36(固定尺度 0.375);MP3 §7 說固定尺度 0.375 | REPORT:L3097;local_phase3_2026-12-13/HANDOFF_P3_TO_CODEX.md:L40;MP3 §7 |
| X-4 | 來源矛盾:HANDOFF_P3 說 A3_pool 比 A3 高 0.005–0.008(四環境);SYNTH_TABLE 顯示 E0 +0.006、E1 +0.005、E2 +0.007、E3 +0.003(E3 n=1) | HANDOFF_P3:L19;local_phase3_2026-12-13/results/SYNTH_TABLE.md |
| X-5 | 來源矛盾(可能為不同規則,(推斷)):ONR E9 說 gap+0.3 觸發在對照組 10/16 誤觸發且最早第 110 次,梯度範數×2 於 15/16 對照誤觸發;REPORT Phase II LOSO 規則(dev&gap0.3,persist 25)說對照組無早於 400 次的觸發 | ONR:L130-L134;REPORT:L2379-L2395 |
| X-6 | 來源矛盾(可能為不同候選,(推斷)):REPORT 退火 knots [[260,1],[340,0]](u=300→0.5);Phase II handoff 用 [[260,1],[340,0.25]](u=300→0.625) | REPORT:L2404-L2428;local_phase2_2026-12-13/LOCAL_PHASE2_HANDOFF_TO_CODEX.md |
| X-7 | 來源矛盾:REPORT 摘要表(L14-L23)的「前24秒/尾6秒/三窗CLAP」數值錯位(尾6秒 −0.1644、三窗CLAP +0.8187);正式表(L159-L171)為 前24秒 −0.16440、尾6秒 +0.81872、三窗CLAP +0.00040。(推斷)為文字擷取版面錯位,非原報告矛盾 | REPORT:L14-L23,L159-L171 |
| X-8 | 快照差異(非矛盾,但容易誤引):A6−A3 全曲:6 seeds +0.0363(Codex 12/12)、7 seeds +0.036、10 seeds +0.0276(Holm 0.0762 未過)、12 seeds +0.03117(Holm 0.02539)、17 seeds +0.0322(Holm 0.00523);限 9 個共同三臂 seeds +0.02758(Holm 0.05469 未過)。引用時務必寫 seeds 與截點 | CAUD handoff;REPORT:L1146-L1209,L156-L161;TNFT/PHASE_B_QUALITY_PANEL_2026-12-13.md:L7-L8 |
| X-9 | 來源矛盾:REPORT 附錄 C 原先說裁到 24 秒的洩漏方向有利 A6,12/13 20:00 更正為:洩漏造成 A6−A3 前段差約 20–25%,且方向相反於原說法(見 R-01) | REPORT(R-01 所列行) |

## 6. 合成 / MC / 梯度診斷(逐列標示 SYNTHETIC 或 REAL)

### §6.A 合成/MC/離線重播(依報告)
| 標記 | 項目 | 結果 | 來源 |
|---|---|---|---|
| SYNTHETIC(CPU 玩具,線性高斯,一步) | credit_toy:C0..C5 | 見 §3 以外;固定 λ 160 更新贏 C0(0.80–0.84 vs 0.72)、640 更新輸(0.79–0.89 vs 0.91);滑動 std+退火最好(局部 160:0.85–0.86、640:0.93–0.94);寬耦合無任何 temporal credit 贏 C0;C5perm 640 次仍輸 C0 | REPORT:L477-L636 |
| SYNTHETIC(共享參數 MLP,6 seeds/格,360 run) | s1_synth | 早期:A6−A3 前段 @100 +0.28~+0.37(四設定顯著),@600 +0.19~+0.27;偏差 b=1 時 A3/A6 皆提高尾段能量(E 0.80/0.86 vs 無偏 0.68/0.61),A6−A3 的 E 差 +0.03~+0.06 不顯著;PN/PNstable/PNregion/A8/Body Gate/body×2 與 A6 無顯著差異(CI 寬 ±0.17–0.30,檢定力不足);calib70 reward 校正比改 credit 有效;完全丟掉尾段 reward 使尾段更差(E 0.90–0.97,尾段 −0.06~−0.25);切換到 λ=0 前段增益在 40–100 次更新內消失;**沒有重現真實 A6 在 2560 的長期劣化**,故「不能用來評估退火能否挽回長期傷害」 | REPORT:L2611-L2687 |
| SYNTHETIC(Monte Carlo bandit,a12) | 命題 L2b 132 任務、L2′ 132 任務 | Adam V(0)/V(1) 4.42(A=5)、3.66(無clip)、K=8 4.60;V(0.25)/V(1) 1.06/1.00/1.07,預測 1/ρ:5.48/1.11;SGD 呈 U 形(V(0.25)/V(1) 0.64、無clip 0.21);L2c:G=4 時 E[1/σ̂²]=3×1/E[σ̂²],無 clip 時 λ=1 SGD 平衡誤差約 λ=0 的 3 倍(模擬 3.2);共享參數結論不變(<4%);λ=0.25 在 6 種設定都達 λ=1 平衡水準 | REPORT:L2776-L2807 |
| REAL reward 離線重播 | Pooled STD(1,104 組) | Early 超額峰度 43.75→3.87,late 41.96→7.06;固定整段STD+跨seed匹配局部RMS:Early 局部超額峰度 49.20(group)/3.62(lagged pooled)/3.16(shrinkage)/4.21(floor)/3.43(running);Late 12.64/7.04/6.81/8.59/6.74;Early 飽和 2.91%/3.71%/3.74%/3.61%/3.88%;Late 1.48%/1.31%/1.32%/1.35%/1.37%(表欄位錯位,對應為推斷) | REPORT:L2902-L2933 |
| MC(20 萬批) | Pooled std 理論 G=4,B=8 | m_glob 1.0638(MC 1.0642)/pooled 1.1427(1.1432);m_loc 1.5958/1.1924;κ group 1.5 / pooled 1.0435(MC 1.0434);local RMS 倍數 2.0/1.21;超額峰度 ∞/0.30;G=8:κ 1.1674 vs 1.1667、1.0181 vs 1.0182 | REPORT:L3009-L3025 |
| REAL reward | matched credit RMS(1,104 組) | local RMS 比 pooled/group(clip 前)真實 1.51、高斯null 1.56、理論 1.66;λ=0.25 clip 後 1.33;λ=1 clip 後 1.48;訊號斜率 κ 比 1.36/1.41(真實)、1.44/1.39(null)、理論 1.4375;公平比較 pooled 的 λ 需乘 1.33–1.51(實測)/1.44–1.66(理論) | REPORT:L3068-L3101 |
| REAL 梯度(1 checkpoint=s45 init,1 seed,6 組×G=4,r=8,5,505,024 參數) | 尾6秒(24–30)參數空間能量佔比中位 | A6 local 0.57、A6_perm 0.28、global(A3) 0.11;credit L2 0.50 vs 0.17;輸出空間 0.36 vs 0.10;三層 6/6 組,精確單尾 p=0.016;槓桿 ‖g_loc‖/‖g_glob‖ A6 0.62、perm 0.30,晚期 A6-2560 為 0.075(約降 8 倍);cos(body,tail) loc A6 −0.05;cross-fit 局部性比不可估(跨 prompt A3 內積和為負) | REPORT:L3113-L3268 |
| SYNTHETIC(2層 transformer flow,d=64,30 bin,尾段 6 bin,seed 0,1500 更新)screen 1(四環境 E0..E3;數值依 SYNTH_RESULTS.md 表,報告該表欄位錯位) | 四環境真品質(E0/E1/E2/E3):A3 0.872/0.852/0.892/0.890;A3 lr×4 0.894/0.880/0.913/0.919;A6 λ=1 0.921/0.916/0.920/0.932;A6 λ=0.25 0.913/0.899/0.911/0.926;A6 λ=0.5 0.919/0.910/0.917/0.930;退火 1→0.25 0.914/0.903/0.914/0.929;退火 1→0 0.904/0.874/0.900/0.910;A6 pooled 0.921/0.917/0.918/0.932;A6 running 同 pooled;DSL 0.922/0.915/0.917/0.931;PNstable 0.906/0.897/0.916/0.928。結論(文件說):A6 四環境皆比 A3 快、A3 lr×4 追不上(SNR 機制、非步長);退火到 0 在 E1 掉到 0.874(低於固定 λ),非零下限較安全;單 seed,無信賴區間 | local_phase3_2026-12-13/results/SYNTH_RESULTS.md(表);REPORT:L3290-L3385 |

### §6.B 獨立 MC 驗收
見 §2 後半的「獨立 Monte Carlo 驗收判定」表(全部 SYNTHETIC,本機 CPU);另 MCV 的 G 掃描:κ_G 斜率法 G=4/8/16/32=1.5006/1.1665/1.0714/1.0334(MCV:L40-L48)。

## 7. 既有 patch(全部為候選;**無一被正式採用到 vendor 的訓練程式**(文件說),除另註)

| 名稱 | 作用 | 測試狀態 | 是否正式採用 | 來源 |
|---|---|---|---|---|
| credit_position_shape(PNstable) | normalization="position_shape":平滑逐秒變異、floor 0.25×mean、雙重置中、重縮 RMS | test_position_shape 9/9 | 否(離線候選;各曲 mass 不同時欄和殘差 0.595) | local_phase2_2026-12-13/patches/;REPORT:L2849-L2853 |
| reward_time_weights(v1) | 對 reward 加時間權重(例尾段 0.25) | 7/7 | 否;v1 在異質長度/mask 下含尾段樣本得 0.85、尾段全缺得 1.00(分母 30 vs 25.5) | 同上;REPORT:L2855-L2861 |
| reward_time_weights_v2 | 修正分母/異質 mask | 24/24;獨立重跑通過 | 否 | local_phase3_2026-12-13/patches/REWARD_TIME_WEIGHTS_V2.md;TNFT/PHASE3_INCREMENT_2026-12-13.md:L28 |
| weighted_projection | q 加權雙零和投影,box 版 `weighted_box_projection`;可疊在 vendor credit.py 尾端 | 28/28;check_diffs 9/9;fp64 列欄殘差 ≤1.2e-16;反例:λ=1 近零全域尺度時 clipping 可改變列平均;|a|=L 嚴格內點外 fallback;eps=0 常數 reward 可生非有限權重 | 否(未套用) | WEIGHTED_PROJECTION.md:L3,L65-L69;REPORT:L2953-L2957 |
| drift_trigger_monitor | 漂移觸發規則(dev>k·mean) | 33 runs 結果一致 | 否;觸發規則 LOSO 後「自適應只比靜態 knot 略好」 | local_phase2_2026-12-13/patches/;REPORT:L2379-L2395 |
| check_lambda_schedule_knots | 驗證 lambda_schedule knots | ALL PASSED(2,000 組隨機);小發現:首 knot≥預算不生效,建議 parse 時驗證 | **Codex c015f9d 已正式**(`lambda_schedule`,HEAD 9ad3b1f);我的 overnight λ patch 作廢 | REPORT:L2404-L2428;ONR |
| credit_HEAD_9ad3b1f.py | 對應 HEAD 的 credit 快照 | — | 參考 | local_phase2_2026-12-13/patches/ |
| overnight patches | overnight_local_2026-12-13/patches/README.md 所列 | 見該檔 | 否/被取代 | overnight_local_2026-12-13/patches/README.md |
| 分母替換候選(pooled/shrinkage/floor/running/DSL) | 只換 local 分母 | 因果式 R0 replay;**local-only shrinkage STD** 為 Phase III 唯一長程候選;「通過前不開始長程」 | 否 | TNFT/PHASE3_INCREMENT_2026-12-13.md:L9-L35 |
| A8(mapping=joint) | 見 §1.3 | 41 項+16 項測試;已有 s42/640 pilot | 已進 `tnft.credit.joint_projection`(ffa57ff)並跑 pilot,**不作為正式主臂** | REPORT:L3646-L3659;TNFT/AGENT_HANDOFF.md:L44 |
| Codex 稽核建議 patch | 評估 cache 不可變簽章(adapter 內容 SHA、base/RM/decoder 版本、pooling、CLAP revision、config、ID 清單摘要、seed 規則);pass/fail/missing 三態 gate;log 清理 temp+replace;DDPO first-pass local parity | 僅規格,未實作(文件說) | 否 | CAUD/CODEX_INDEPENDENT_AUDIT_PHASE2_2026-12-12.md §8.1-§8.4 |

## 8. 未解問題

| # | 問題 | 來源 |
|---|---|---|
| U-1 | 人類盲聽(48 對/6 份清單/5 題)尚未收資料;所有「品質」結論都靠代理(RM、Audiobox、CLAP、MuQ) | REPORT:L1111-L1128 |
| U-2 | 跨預算的 96 首同批品質重評;前段退步與中央 CLAP 下降發生於 640–2560 之間的確切時點(需中間里程碑) | REPORT:L1217-L1234 |
| U-3 | 固定 λ=0.25 vs 退火 1→0.25 的同 seed 比較;實際 GPU 上非零下限候選未跑(只有合成/離線) | REPORT:L2873-L2890 |
| U-4 | MuQ/Audiobox 對 1280 的評估;R2 的真實模型效率與非零下限 | REPORT:L2252-L2271 |
| U-5 | Microbatch 等價/多輪/resume 驗收;BF16 逐位元重現(硬體、CUDA RNG 網格) | CAUD handoff;PHASE2 audit §8.3 |
| U-6 | 梯度 SNR 上升的主張未被量測(僅 6 組、單 checkpoint);cross-fit 局部性 ℒ̂ 需 ≥24 prompts 在 init/mid/late | REPORT:L1943-L1951,L3252-L3253;TNFT/MATCHED_GRADIENT_SIX_2026-12-13.md:L29-L31 |
| U-7 | 2560 embedding 多樣性未計算;screen 2/3 合成實驗(handoff 時 65/115 與 15/28 完成) | REPORT:L698,L3385 |
| U-8 | A8 在異質 mask 下的可行性:區分真正不可行/邊界可行/support 不連通/未收斂 | TNFT/A8_BATCH_AUDIT_2026-12-13.md:L19;CAUD PHASE2 audit §8.4 |
| U-9 | 正規化候選在早/晚 checkpoint 的梯度與 AdamW 位移檢驗(Phase III 下一輪 P0 s58,第 40/640 更新) | TNFT/PHASE3_INCREMENT_2026-12-13.md:L30-L35 |
| U-10 | K1-c 辨識問題:只用 reward 的統計量無法決定 λ,需梯度層級 Γ;locality ℒ 的真實值未知 | REPORT:L4358-L4380,L4505-L4523 |
| U-11 | 命題 9′ 的 A5 type-2 衰減預測(>約 210 次更新應停止指數成長)未檢驗;d 與更新次數完全共變 | REPORT:L3746-L3761 |
| U-12 | 檢定力:A6−A3 全曲效應約 +0.03,SD .05158 時約 22/28 paired seeds 才有 80%/90% 檢定力;決定最小實質效果與停止規則 | CAUD handoff |
| U-13 | 命題 D1 未經獨立驗證;ω(λ) 為排序用近似;L2 合成量級偏小(4.42 vs 5.48,原因未定) | REPORT:L4143-L4150,L4638-L4667 |
| U-14 | R2 超二次成長原因未定(指數 3.0–3.85 > Adam 上界 2;梯度範數 24–39 倍成長但 Adam 模擬 0.82–0.93) | REPORT:L2734-L2738 |
| U-15 | A6 為何在 body24 先升後降(E8 的 1600→2560 樣本)——機制未定(合成模型也未重現 A6 長期劣化) | ONR:L108-L125;FL2 |
| U-16 | 由 Phase B 的 A6_perm(<A3)造成「A6−排列不能當 A6−A3 的效應估計」;placebo 臂預算只到 1280/部分 seeds | REPORT:L1160-L1164 |
| U-17 | Codex 稽核建議的 matched gradient 四臂(aligned/shared permutation/row-mean scalar/standard)擴充尚未對更多 prompt group 與較早 checkpoint 完成 | CAUD handoff「接手順序」 |
| U-18 | 文獻定位:「尚未逐式核對,不宣稱已排除相近方法或世界首創」(OmniNFT、ReCAST 等) | TNFT/LITERATURE_REVIEW.md:L13 |

## 9. 符號與命名對照(跨文件)

| 符號/名稱 | 在不同文件的意義(碰撞點) | 來源 |
|---|---|---|
| A1–A8 | (a)實驗臂(DDPO…A8 joint);(b)Claude 命題「A1/A2」=Adam SNR→步長/局部化放大器;(c)Codex 數學附錄「A1–A12」=附錄章節;(d)MCV/IR3 的 A1-a/A1-b=命題 A1 的子項;(e)MP3 的 A1/A2 同(b) | TNFT/INPUT_REQUEST.md:L464-L472;MP3;CAUD/CODEX_MATHEMATICAL_APPENDIX_2026-12-12.md |
| 命題 R1 | (a)Phase II「逐秒常數位移不變性」(REPORT:L3884);(b)Phase III「G 小時隨機 group std」(REPORT:L4525);(c)Rubric 檔位 R1(LR 1e-4);(d)TNFT/PHASE3_INCREMENT 的「R1 證明的相對權重應乘 (G−1)/G」指(b) | REPORT |
| L1/L2 | 命題 L1(對齊度 ρ(λ))、L2/L2b/L2c/L2′(Adam/SGD 平衡誤差);「credit L1 佔比 vs 梯度能量 L2」為範數(R-03 的錯誤來源) | REPORT:L3931-L4207 |
| 命題 8/9/9′/10 | 12/10–12/11 編號(8:λ 退火/toy;9:共同結尾輪廓使 A4/A5 崩潰的不穩定;9′:修正模型(Jury、參考正則 κ>η|ā|);10:AdamW 步長混淆,已更正);與 MP3 的 K/R/P/S/C/A/D 編號是兩套;對照:命題 9/9′≈REPORT 命題 7.1 與「第 9 節模型」;命題 K1/K2 ≈ 12/13 Phase III 的 λ 理論 | REPORT:L3691-L3870 |
| 命題 1.1–7.1 | REPORT 附錄的「第一部分:報告章節」編號(1.1 NFT 梯度、2.1 temporal 差異、3.1 batch 正規化、4.1 P_S、5 投影串、6.1 置換、7.1 eigenvalue);另有 MATH_V3 的 P1–P7(雙重置中、A8、NFT 梯度、temporal、batch、命題9′、結尾模型) | REPORT:L3390-L3870;TNFT/MATH_V3_2026-12-12.md:L14-L127 |
| C0–C5 | 玩具實驗的 credit 家族(C0=標準;C2dc 雙重置中;C3 退火;C5perm…);與臂名無關;C1/C2 另指 MP3 命題 C1(Stein)、C2(各秒 κ_t) | REPORT:L477-L636;MP3 |
| κ | κ_G=(G−1)/(G−2)(group std 有效 λ 膨脹);κ_pool=ν/(ν−1);κ_clip=2Φ(L/σ_c)−1(Stein);κ_b(batch 尺度);κ_ref(reference coefficient,例 1e-4/1e-3);κ(R2 reference coefficient)與 κ_G 完全無關 | REPORT:L2961-L3025,L4525-L4604;MF:L5 |
| β | NFT 隱式混合參數(β),≠ reference coefficient;MP3/報告中亦有 β²(獨立部分的訊號放大)與 β̃(偏差暴露) | MF:L5;IR3(第 9 項) |
| λ / strength / lambda_local | 同指 local credit 係數(code 名 strength);lambda_schedule 為其時間表 | MF:L34;REPORT:L2404-L2428 |
| w | (a)NFT 每 frame mixture weight w=½+c/(2L);(b)尾段 reward 權重 w(w=0.25);(c)W1/W1′ 最佳尾段權重 w*;(d)全域 w_global | MF:L22;REPORT:L2511-L2547,L4209-L4286 |
| ρ | ρ(λ)(對齊度,命題 L1)、ρ_S(共享參數相關)、ρ(EMA 係數 .9,Codex lagged);Adam β2 不同 | REPORT:L3931-L4012;CAUD audit §3.3 |
| ℒ / Λ | ℒ=⟨D,μ0⟩/‖μ0‖²(局部性比);Λ=‖g_loc‖/‖g_glob‖(槓桿);「ℒ」亦見 loss L,adv_clip 亦記為 L(=5) | REPORT:L4505-L4523,L3113-L3268 |
| Holm/p 值 | 「sign-flip p」為 exact sign-flip(2^n);17 seeds 最小可得 2/2^17=0.00002;與 t 區間並列;「Holm 家族」只含兩個主要全曲比較(A6−A3、A6−排列);探索指標未校正 | REPORT:L251-L254 |
| n | 推論單位=訓練 seed;prompt 內抽樣不是獨立重複;216/320/1,104/368 等為 prompt 或 reward 群組數,不是 seeds | REPORT:L252-L254 |
| 「尾段」 | 最後 6 秒(24–30 s);「body/前段」=前 24 秒(或前 18 秒);「尾 24–30 秒」在梯度空間為參數空間分塊能量 | REPORT:L159-L171;TNFT/PHASE3_INCREMENT_2026-12-13.md:L24 |
| 預算單位 | 「640/1280/2560」=樣本數(首),對應 160/320/640 updates(每 update 4 首)。Codex 稽核與 REPORT 皆用此對應 | REPORT:L661,L796-L803(推斷:640 首=160 updates 由 L661 與 TNFT/AGENT_HANDOFF.md 的 160 更新一致) |
| 「Phase」 | Phase I/II(Codex 稽核的兩階段)、Phase A/B(排程階段)、Phase II/III(本機研究)為不同體系;「Phase B 快照」指 12/13 的 R0 多 seed | TNFT/PHASE_B_QUALITY_PANEL_2026-12-13.md |
