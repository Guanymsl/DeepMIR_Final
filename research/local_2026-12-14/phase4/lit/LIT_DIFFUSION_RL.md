# LIT_DIFFUSION_RL:Diffusion / flow-matching 強化學習目標函數文獻審查

日期:2026-12-14。範圍:diffusion / flow-matching RL 目標函數,對照 `OUR_METHODS_BRIEF.md`。

## 讀取深度說明(先看這個)

- 本次所有網頁內容都經 WebFetch 取得:它把頁面轉成 markdown 後由小模型依我的問題擷取,**不是逐字原文**。式子、式號、章節號因此有被轉述或抄錯的風險;凡是「關鍵式」我盡量抄自擷取結果,並在可行處用自己的推導交叉驗證(第 4 節)。
- 例外:DiffusionNFT 官方 `train_nft_sd3.py` 是逐字擷取的程式碼片段(`raw.githubusercontent.com/.../main/`,**不是**先前紀錄的 commit cbb14f8,是抓取當下的 main)。AWM、DDPO 等的 `PerPromptStatTracker`、`EMAModuleWrapper` 不在擷取片段內,未讀。
- 本機另有 PDF 轉文字(pdftotext)的是:Rubric-Based Optimization for Text-to-Music (2610.03589)、AdvantageFlow (2605.26013)、AGA (2611.23038)、Unified Path-Space (2608.14430)。這四篇我讀到的是較完整的原文文字(AGA、Unified 讀到前半到方法 / 設計空間;Rubric 讀到 §4.3、附錄 A.5、A.10;AdvantageFlow 讀到 §4 前段),附錄證明多數沒讀。
- 只讀到摘要或搜尋摘要(把握度低)的:DDPO、DPOK、Diffusion-DPO、D3PO、ImageReward / ReFL、DRaFT、AlignProp、Adjoint Matching 本體、DanceGRPO、MixGRPO、BranchGRPO、Pref-GRPO、Flow-GRPO 本體(只有搜尋摘要)、DenseGRPO、Stepwise-Flow-GRPO、CoCA、MR-FlowDPO、Weighted Adjoint Matching、NormGuard、VideoAWR、ReCAST、Distribution-Based Regularization、FMER。這些論文的 loss 式是我依一般文獻知識寫的,標為「(記憶,未在本次核對)」。
- 任一篇都沒有在本機重跑程式碼。

---

## A. 最接近我們的 5 篇(排名與一句話理由)

1. **DiffusionART** (Wan et al., arXiv 2610.12572v1, 2026-10-08):對 NFT 目標做了 guidance / consistency / restoration 的力分解(Prop. 1–2),並以「先聚合再傾斜」的 per-prompt 方向 G(c) 在構造上去掉 consistency 項;這是「修掉不想要的 NFT 梯度分量」最直接的前作。**無時間 / 空間位置信用**。
2. **LongCat-Video-Avatar 1.5 Technical Report** (Meituan LongCat Team, arXiv 2605.26486v1, 2026-05-26) §3.3 式 (1):把 multi-reward GRPO 擴成 **per-frame / per-temporal-partition 的 group-centered advantage**。我們的 A6 在 λ=1 時代數上正好等於「per-second、以 group std 縮放的 group-centered 信用」(見 §4.4 推導),所以「把 reward 拆到樣本內時間位置」這個想法**已有人在影片 GRPO 做過**。只讀到 §3.3 的擷取;該節沒給 loss 式。
3. **Blame Errant Words, Not the Canvas (TextDART / SCANNER)** (Hu et al., arXiv 2610.20794, 2026-10-14) Eq. (6)(7):**空間**區域 per-target advantage(group std 正規化,有 std floor),投影到 latent token 後做 per-token advantage;建在 Flow-GRPO + GRPO-Guard,不是 NFT。
4. **Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View** (Xu et al., arXiv 2608.14430v3, NeurIPS 2026 稿):把 Flow-GRPO、AWM、NFT 統一為 value-gradient 估計 + 兩個時間權重 (w^1, w^2);NFT 的力正比於 A·(v−v_old) 並給出 scale-bounded 權重原則。提供我們「credit → 梯度」映射 K 的理論語言,但 A 仍是 per-sample 純量。
5. **Rubric-Based Optimization for Text-to-Music Generation** (Wang et al., arXiv 2610.03589v2, 2026-10-05, under review):**在 ACE-Step v1 上用 DiffusionNFT + LoRA**,G=4、每更新 8 prompts、30 s,batch-wide std、A_max=5、KL 1e-3;與我們的實驗設定幾乎相同,但 reward 是**整段純量**,沒有時間位置信用。

次要但相關:OmniNFT (2605.12480,NFT 上的 per-token 區域權重,乘在 loss 上,不改 r)、AGA (2611.23038,anchor coupling 理論)、FlowAWR (2606.30376)、AdvantageFlow (2605.26013,batch std 正規化)、Reward Score Matching (2604.17415,梯度三分量)。

## B. 我們的哪些主張「已被做過」

| 我們的元素 | 已有前作 | 程度 |
|---|---|---|
| 把 reward 拆到樣本內位置(時間 / 空間)給 per-position advantage | LongCat-Video-Avatar 1.5 §3.3(per-frame,影片,GRPO);SCANNER(空間 region,GRPO);OmniNFT §5.3(per-token 權重,NFT,但是乘性 loss 權重) | 概念已做;**未見**在 NFT 的 r / v⁺ v⁻ 混合上做 per-frame r |
| NFT 目標的梯度分量分解(guidance / consistency / restoration) | DiffusionART Prop. 1–2;Reward Score Matching Eq. (11)–(12)(guidance / KL / trust region);AGA §3.1(anchor coupling) | 已做 |
| 修掉 NFT 的 consistency 梯度分量 | DiffusionART(aggregation-first,構造上去除) | 已做 |
| 「NFT 是 value-gradient 估計 + 權重函數」的統一視角 | Unified Path-Space 2608.14430 Eq. (7)(9)、Table 1 | 已做 |
| Group centering 抵消 prompt 層級的常數 | CRD 2603.14128(centered reward 抵消 β log Z(c)) | 概念同源 |
| NFT 用 batch / global std 而非 group std | NFT 原文 §3.3(Z_c 可為 global std)與官方碼 global fallback;AdvantageFlow Eq. (6);Rubric-Music A.5 | 已做(但無 κ=(G−1)/(G−2)、Student-t 的分析) |
| 在音樂(ACE-Step)上用 DiffusionNFT | Rubric-Based Optimization 2610.03589 | 已做(整段 reward) |
| 時間(去噪 timestep)方向的權重 / 信用 | TempFlow-GRPO、GRPO-Guard、AWM、ReCAST、Weighted Adjoint Matching、Unified Path-Space | 已做,但那是 diffusion 時間 τ,不是音樂時間 k |

## C. 在本次搜尋中**未找到等價工作**的主張

(寫法依規則:只代表「在附錄 §H 列的查詢與來源中未找到」,不代表無人做過。)

- 對 G×T reward 矩陣做**雙向(two-way)去中心化**,使 clip advantage 在時間上保持、且每個 second 對樣本和為 0 的 A6 = a_g + λℓ_{g,k},以及 λ 退火、非零 floor。(LongCat §3.3 只做 per-partition 組內去中心,沒有減樣本均值項,也沒有 clip 級與 local 級的 λ 混合。)
- K1(E[ĝ_λ] = (1−λ)μ₀ + λD)、K1-c(不可辨識)、K2(單步最佳 λ*)、M1(minimax λ)。
- G=4 時 group std 使有效 λ 膨脹 κ=(G−1)/(G−2)、local credit 變 Student-t(3 dof),以及 pooled std 的 κ=ν/(ν−1)、ν=B(G−1)。
- 加權箱形約束投影(Σ q_k w_k = w_global,KKT 解 w=clip(cand−τ,0,1))。
- `local_only` 尾段縮放、針對 RM 尾端偏差的處理。
- Δg = KΔw 的「reward 空間投影與 KᵀK 是否可交換」問題;reward-space → LoRA-parameter-space 的尾段集中放大(0.50→0.57 vs placebo 0.17→0.28)。
- 把 per-second 信用放進 NFT 的 v⁺/v⁻ 混合權重(per-frame w_k)並保留 detached 分母。
- 雙時間 c(i,k,τ)=a_i+λ(τ)ℓ_{i,k}:ReCAST / TempFlow / OTCA 做的是 τ 方向的權重,沒有看到與音樂時間 k 的聯合。

---

## D. 逐篇總表

「類別」= 與我們方法的數學關係:完全相同 / 數學等價 / 相近但有重要差異 / 已有理論尚未應用到本設定 / 無關。深度:全=讀了方法 + 多數附錄;部分=讀到方法;摘=只讀摘要或搜尋摘要。

| # | 論文 | arXiv / 狀態 | 程式碼 | 與我們的關係 | 深度 |
|---|---|---|---|---|---|
| 1 | DiffusionNFT (Zheng et al.) | 2509.16117;v1 2025-09-19,v2 2026-02-16;ICLR 2026 Oral | NVlabs/DiffusionNFT(讀 train_nft_sd3.py) | 我們的基礎演算法;我們 w 變成 per-frame | 全(經擷取) |
| 2 | DiffusionART (Wan et al.) | 2610.12572v1 2026-10-08;preprint | github.com/vanzll/DiffusionART(art.py, covariance.py, objectives.py) | 相近但有重要差異(去 consistency;無時間位置) | 部分(附錄 B.2.1–2、C.1–3 經擷取) |
| 3 | AWM (Xue et al.) | 2509.25050v1 2025-09-29;ICML 2026 (PMLR 306) | scxue/advantage_weighted_matching | 相近但有重要差異(per-sample A 加權 FM loss) | 部分 |
| 4 | Unified Path-Space (Xu et al.) | 2608.14430v3 2026-11-04;NeurIPS 2026 | xyx050/DesigningDiffusionRL | 已有理論、尚未應用到本設定 | 部分(前半全文) |
| 5 | AGA (Cao et al.) | 2611.23038v1 2026-11-17;preprint | 未找到 | 已有理論(anchor coupling)、尚未應用到時間信用 | 部分(前半) |
| 6 | CRD (Zhu et al.) | 2603.14128v1 2026-03-14;preprint | 未找到(基於 DiffusionNFT codebase) | 相近但有重要差異 | 部分 |
| 7 | FlowAWR (Fu et al.) | 2606.30376 v1 2026-06-29,v2 2026-10-09 | Fuzm7/FlowAWR | 相近但有重要差異(NFT 的 ±1/β 係數換成 reward 導出的 A) | 部分 |
| 8 | AdvantageFlow (Kveton et al.) | 2605.26013v2 2026-09-29 | 未找到 | 相近但有重要差異(batch std、rollout 正則) | 部分 |
| 9 | Reward Score Matching (Lee et al.) | 2604.17415v4(頁面戳 2026-08-26) | jaylee2000/rsm | 已有理論、尚未應用 | 部分 |
| 10 | OmniNFT (Zhang et al.) | 2605.12480v1 2026-05-12 | 未找到(project page zghhui.github.io/OmniNFT) | 相近但有重要差異(per-token loss 權重,非 r) | 部分 |
| 11 | Rubric-Based Optimization for T2M (Wang et al.) | 2610.03589v2 2026-10-05;under review | 未找到 | 相近但有重要差異(同設定,整段 reward) | 部分(§4.3、A.5、A.10) |
| 12 | LongCat-Video-Avatar 1.5 | 2605.26486v1 2026-05-26 | 未找到 | 相近但有重要差異(per-frame advantage,GRPO) | 摘(僅 §3.3 擷取) |
| 13 | SCANNER / TextDART (Hu et al.) | 2610.20794v1 2026-10-14 | 未找到(project page sujiehu.github.io/textdart-scanner) | 相近但有重要差異(空間,GRPO) | 部分 |
| 14 | Flow-GRPO (Liu et al.) | 2505.05470 v5 2025-10-27;NeurIPS 2025 | yifan123/flow_grpo | 無關(reverse SDE 策略梯度) | 摘 |
| 15 | DanceGRPO (Xue et al.) | 2505.07818 v4 2025-08-28 | XueZeyue/DanceGRPO | 無關 | 摘 |
| 16 | MixGRPO (Li et al.) | 2507.21802 v5 | 找到 repo 名稱未核對 | 無關 | 摘 |
| 17 | TempFlow-GRPO (He et al.) | 2508.04324 v3 2025-09-26;ICLR 2026 | 未找到 | 相近(去噪時間 τ 的權重 / 分支信用)| 部分 |
| 18 | BranchGRPO (Li et al.) | 2509.06040 v5 2025-09-29;ICLR 2026 | 專案頁(未核對) | 相近(τ 方向 step-level 優勢)| 摘 |
| 19 | Pref-GRPO (Wang et al.) | 2508.20751 v2 | 專案頁 | 相近(對 reward 近似→正規化放大的處理)| 摘 |
| 20 | GRPO-Guard (Wang et al.) | 2510.22319v1 2025-10-25;CVPR 2026 | 專案頁 jingw193.github.io/GRPO-Guard(程式碼未核對) | 無關(ratio 正規化),但 over-optimization 證據相關 | 部分 |
| 21 | Stepwise-Flow-GRPO (Savani et al.) | 2603.28718;CVPR 2026 | 未核對 | 相近(τ 方向 reward 增量信用)| 摘 |
| 22 | DenseGRPO / CoCA / OTCA | 2601.20218 / 2505.19196 / 2604.19234v2 | 未核對 | τ 方向密集信用 | 摘(OTCA 部分) |
| 23 | DDPO (Black et al.) | 2305.13301 v4 2024-01-04;(ICLR 2024,記憶) | 記憶:kvablack/ddpo-pytorch | 無關 | 摘 |
| 24 | DPOK (Fan et al.) | 2305.16381 v3 2023-11-01;NeurIPS 2023 | 未核對 | 無關 | 摘 |
| 25 | Diffusion-DPO (Wallace et al.) | 2311.12908 v1 2023-11-21;(CVPR 2024,記憶) | 未核對 | 無關 | 摘 |
| 26 | D3PO (Yang et al.) | 2311.13231 v3;CVPR 2024 | 未核對 | 無關 | 摘 |
| 27 | DRaFT / AlignProp / ReFL | 2309.17400 / 2310.03739 / 2304.05977 | 未核對 | 無關(直接反傳) | 摘 |
| 28 | Adjoint Matching (Domingo-Enrich et al.) + Weighted AM (Beyler & Bach 2610.20035) | 2409.08861;ICLR 2025 / 2610.20035v1 2026-10-14 | 未核對 | 相近(時間相依 control cost = τ 方向權重)| 摘 |
| 29 | NormGuard / VideoAWR / DFR / ReCAST / MR-FlowDPO / FMER | 2606.27771 / 2610.13338 / 2610.24897 / 2609.13425 / 2512.10264 / 2603.17685 | 見各段 | 見各段 | 摘 |

---

## E. 逐篇詳細(6 點格式)

六點:(1) advantage 計算與正規化;(2) timestep 權重 / 取樣;(3) 對 reference / old policy 的正則與 old 更新;(4) 是否拆到樣本內位置;(5) reward hacking 處理與證據;(6) 理論保證。

### E1. DiffusionNFT — Zheng et al., arXiv 2509.16117(v1 2025-09-19;v2 2026-02-16;ICLR 2026 Oral)

作者:Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, Ming-Yu Liu。arXiv 頁面未列程式碼連結;官方 repo 為 NVlabs/DiffusionNFT(先前紀錄用 commit cbb14f8)。

**關鍵式**(章節依擷取結果,式號可能有誤):
- §3.1 / §3.3:正負策略 π⁺ = r/p_old(o=1|c)·π_old,π⁻ = (1−r)/(1−p_old)·π_old。
- §3.3:r_norm = r_raw − mean_K(r_raw);r = 0.5 + 0.5·clip(r_norm/Z_c, −1, 1);Z_c「可取 global reward std」。
- Thm 3.1(= Thm A.3):Δ = [1−α(x_t)]·[v_old − v⁻] = α(x_t)·[v⁺ − v_old],α(x_t) = (π⁺_t/π_t^old)·E_{π_old}[r],0 ≤ α ≤ 1(Lemma A.2:後驗拆分 π_old,0|t = απ⁺ + (1−α)π⁻)。
- Eq. (5):v⁺_θ = (1−β)v_old + βv_θ;v⁻_θ = (1+β)v_old − βv_θ;L(θ) = E[ r‖v⁺_θ − v‖² + (1−r)‖v⁻_θ − v‖² ],v = ε − x_0(forward)。
- Thm 3.2(= Thm A.4):無限資料與容量下最優解 v_θ* = v_old + (2/β)Δ;證明路徑 L = β²E‖v_θ − (v_old + (2/β)Δ)‖² + const。「以適當 guidance 強度可保證 policy improvement」,β=α(x_t) 時 v*=v⁺。
- Algorithm 1:v_old←v_ref,v_θ←v_ref;每輪 rollout K 張 / prompt,存 {c,x0,r};minibatch 取 t、算 v⁺ v⁻、梯度更新;最後 θ_old ← η_iθ_old + (1−η_i)θ,清 buffer。
- §3.3 adaptive weighting:以 ‖x_θ(x_t) − x_0‖²/sg(mean|x_θ − x_0|) 取代 w(t)‖v_θ − v‖²,x_θ = x_t − t·v_θ;動機借自 DMD;消融指出 w(t)=1−t 會崩。
- §4.4 / App. C:η_i = min(0.001·i, 0.5)(預設);單 reward OCR η_max=0.999,多 reward η_max=0.95;η=0 加速早期但不穩,η=0.9 太慢。β:單 reward 預設 1,多 reward 0.1。App. C:LoRA r=32 α=64,lr 3e-4,48 groups × G=24。

**六點:**
1. Advantage:group 均值為 baseline;分母 Z_c 在論文中是「可用 global std」;**官方碼**預設是 global:`advantages = (avg_rewards_all − avg_rewards_all.mean())/(avg_rewards_all.std() + 1e-4)`,若 `config.per_prompt_stat_tracking` 開啟才用 `stat_tracker.update(...)`(`PerPromptStatTracker` 本體未讀)。再 `normalized_advantages_clip = (advantages_clip/config.train.adv_clip_max)/2.0 + 0.5; r = torch.clamp(.., 0, 1)`。即 w = clamp(0.5 + A/(2·adv_clip_max), 0, 1),與 brief 的映射一致。
2. Timestep:論文只說 loss 在 sampler 實際用過的 timestep 上算;官方碼 `timesteps = pipeline.scheduler.timesteps...`、`num_train_timesteps = int(num_steps·timestep_fraction)`,每樣本以 `torch.randperm` 排列時間步,`t = timesteps[:, j]/1000`,`xt = (1−t)·x0 + t·noise`。無額外 w(t),但 adaptive 分母隱含 t 與誤差尺度的重標。
3. Reference / old:論文**沒有** KL / reference 正則,v_ref 只用於初始化;old 是 EMA(上述 η_i)。**官方碼有**:`kl_div_loss = ((forward_prediction − ref_forward_prediction)**2).mean(dim=...)`,`loss += config.train.beta * torch.mean(kl_div_loss)`(與 NFT 的 `config.beta` 是不同的設定鍵);ref 以 `disable_adapter()` 取得。old 更新 `tgt = tgt·decay + src·(1−decay)`,decay 由 `return_decay`(flat / uprate / uphold)給。⇒ **論文與程式碼在 reference 正則上有出入**,引用時要註明是「官方實作」。
4. 樣本內位置:**無**。r 是 per-sample 純量。
5. Reward hacking:論文沒有專門討論;只提 OCR 單 reward 快速逼近 1 但不穩、只訓 OCR 損害其他指標的泛化。CRD 與 AGA 的第三方結果顯示 NFT 在 OCR 上 DrawBench ImageReward 為負(CRD Table 1:−0.81;AGA Table 2 也標出 NFT 過度優化)。
6. 理論:Thm 3.1/3.2(上述,population 層級)。無有限樣本、非 per-frame 的保證。

**程式碼片段(逐字,函式名見原檔 train_nft_sd3.py 的訓練迴圈):**
```python
positive_prediction = config.beta * forward_prediction + (1 - config.beta) * old_prediction.detach()
implicit_negative_prediction = (1.0 + config.beta) * old_prediction.detach() - config.beta * forward_prediction
x0_prediction = xt - t_expanded * positive_prediction
weight_factor = torch.abs(x0_prediction.double() - x0.double()).mean(dim=tuple(range(1, x0.ndim)), keepdim=True).clip(min=0.00001)   # no_grad
positive_loss = ((x0_prediction - x0) ** 2 / weight_factor).mean(dim=tuple(range(1, x0.ndim)))
ori_policy_loss = r * positive_loss / config.beta + (1.0 - r) * negative_loss / config.beta
policy_loss = (ori_policy_loss * config.train.adv_clip_max).mean()
loss = policy_loss + config.train.beta * torch.mean(kl_div_loss)
```
(負分支同形,`negative_weight_factor` 另算。)注意:`weight_factor` 對**每個樣本**沿所有非 batch 維做 mean,故 d± 是 per-sample 純量;這與 brief 中「same detached denominators」一致。

**8 未被證明 / 9 限制:** 沒有有限步或 off-policy(EMA old)下的改善保證;沒有 detached 分母對最優解的影響分析(見第 4.3 節我的推導);沒有 reward hacking 防護機制;r 對時間位置無解析度。

### E2. DiffusionART — Wan, Chen, Zhang, Zhou, Zhao, Kong, Wan, Gai, You;arXiv 2610.12572v1(2026-10-08);NUS HPC-AI Lab / Kling / HKUST;preprint

程式碼:https://github.com/vanzll/DiffusionART(Apache-2.0;`src/visual_rl/algorithms/art.py`、`covariance.py`、`training/objectives.py`;我只看到 repo 頁面,**未讀程式碼內容**)。

**關鍵式**(擷取):
- Eq. (1):L_NFT = E[ r‖v_{θ,+} − u_t‖² + (1−r)‖v_{θ,−} − u_t‖² ],v_{θ,±} = v_old ± β(v_θ − v_old);等價 L_NFT = β²E‖v_θ − v_tgt‖² + const,a = (2r−1)/β,v_tgt = a·u_t + (1−a)·v_old。
- Lemma 1:固定狀態下,正負兩分支沿同一個 reward-tilt 方向 g = Cov(r, u_t | s_t)。
- Prop. 1(力分解):F_NFT = 2g + (2q−1)e,q = E[r|s_t],e = v_fwd_old − v_rvs_old(forward 的理想速度與 sampler 實際用的 reverse 速度之差);分支力 F⁺ = g + qe、F⁻ = g − (1−q)e。
- Prop. 2(EMA 版):L_NFT = E[ −2β(2r−1)⟨d,h⟩ + β²‖d‖² ] + const,d = v_θ − v_old,h = u_t − v_old;線性項帶 guidance + consistency,二次項是 restoration。附錄 B.2.2:L(s_t) = β²‖d‖² − 2β⟨d, E[(2r−1)h|s_t]⟩ + E‖h‖²。
- Eq. (5) ART:Cov̄(R,x_0|c) = (1/K)Σ_i (R_i − R̄_c)(x_0^{(i)} − x̄_{0,c});G(c) = Cov̄/RMS(Cov̄);凍結目標 v_tgt^ART(s_t) = v_θ^{(0)}(s_t) + G(c),套在該 prompt 的**每個** rollout 狀態。Lemma 2:傾斜端點均值在 τ=0 的導數 = Cov(R,x_0|c)。
- Eq. (6):兩次更新(分兩個不相交 minibatch):第一次梯度 (2w/D)G(c);第二次 (2w/D)(G(c) − d(s_t)),即第二次才加入 restoration −d。
- Eq. (7)(8) trust-region mask:m(s_t) = ‖μ(s_t,v_θ) − μ(s_t,v_θ^{(0)})‖²/(2Dσ_ref²(t));w(s_t) = t·[1 − 1{m≥δ}·1{⟨d, G−d⟩>0}],δ=1e-5;mask 重算後視為常數(不反傳)。

**六點:**
1. Advantage:**沒有 per-sample advantage**;每個 prompt 的 group 用 (R_i − R̄_c) 與 x_0 的樣本共變異數得到一個方向,再以 RMS 正規化(固定 guidance 幅度,不需 β)。pairwise 變體:K/2 對,勝 1 / 敗 0 / 平 ½,Cov̄ = (1/(4M))Σ_{non-tied}(x_win − x_lose)。
2. Timestep:w(s_t) 含因子 t(強調高噪聲);其餘同 NFT 取樣。
3. Reference / old:實驗**不用 KL**;old = rollout 時快取的預測 v_θ^{(0)},**不用 EMA**;restoration 由第二次更新顯式加入。基線 NFT 的 η = min(0.001i, 0.5)。
4. 樣本內位置:**未見**(也無 per-frame / per-region;附錄明寫未描述)。局限處自承「prompt 級方向未必在每個狀態都符合後驗 guidance,per-state 偏差可累積」。
5. Reward hacking:擷取的文字中未討論;Fig. 6b 顯示單次更新 ART 學得快但逐漸劣化。
6. 理論:Lemma 1–2、Prop. 1–2(一階、局部);**沒有**收斂或全域最優保證。作者自承尚未建立 consistency 項是不穩定的唯一來源,且「為何 restoration 在聚合梯度中占主導」留待未來。

**與我們的關係:相近但有重要差異。** 他們的方向 G(c) 是 K 個樣本 x_0 對 reward 的共變異數,**全 clip 層級**;我們需要的是 G_k(c)(per frame)——ART 未做。細節見 §4。

### E3. AWM — Xue et al., arXiv 2509.25050v1(2025-09-29);ICML 2026 (PMLR 306)

程式碼 scxue/advantage_weighted_matching。
- 式:Eq. (11) 以 FM ELBO 項 −E_t[w(t)‖v_θ − (ε − x_0)‖²] 代替 log π;Eq. (12) ratio = exp(現在與 old 的 FM loss 差);Algorithm 1:`policy_loss = −advantage·ratio + β·kl_loss`;KL Eq. (13) 在速度空間 w(t)‖v_θ − v_ref‖²。
- (1) advantage 為「group-relative mean」,擷取未見明確式子或 std。(2) 預設 w(t)=1,對 sampler 時間格離散取樣;logit-normal 取樣落後並最終退化(Fig. 7a);訓練 4 個 timestep。(3) KL:β=0.4(GenEval、OCR)、0.01(PickScore);old:當前與 old 共用 timestep 與 noise;50% batch 重用 + importance ratio 的混合預設。(4) 無。(5) 無 AWM 專屬討論;相關工作段落指一階 reward 反傳方法較易 reward hack。(6) Theorem 1(DDPO ≡ 帶噪聲標的的 DSM,Eq. 6)、Lemma 1、Theorem 2(噪聲條件加 κ(s,t)·I 的目標共變異數,trace 增 d·κ)。
- 關係:相近但有重要差異(AWM 是 −A·ratio 型,NFT 是 v⁺/v⁻ 混合;我們 per-frame A 可直接放進 AWM 而不變成凸性問題嗎?AGA 指出 AWM 對負 A 為凹,需 EMA velocity penalty)。

### E4. Designing RL for Diffusion Models: A Unified Path-Space View — Xu, Zhang, Luo, Gao, Wang, He;arXiv 2608.14430v3(2026-11-04);NeurIPS 2026;程式碼 github.com/xyx050/DesigningDiffusionRL(只從摘要得知,未讀)

**關鍵式**:
- Eq. (3) 目標:L = E_c E_p[R(x_0,c)] − KL(p‖p_ref)。
- Eq. (4)(5):路徑空間 importance sampling,log 比 M₁(θ) = −∫√(2w̃_{1−r}) Δv·dw_r − ∫ w̃_{1−r}‖Δv‖² dr(Δv = v − v_base,w̃_t = (1+σ_t)²(1−t)/(4σ_t t))。
- Prop. 1(Eq. 6):−L_policy ≐ E_q[ A·∫√(2w̃)Δv·dw + A·∫w̃‖Δv‖²dr ]。Thm 2(Eq. 7):−L_policy = E_q ∫[(1+σ_t)v_θ·∇_{x_t}V_t + A·w̃_t‖Δv‖²]dt,V_t(x,c) = E_q[A(x_0,c)|x_t = x]。
- Prop. 3:∇V_t = −((1−t)/t)·E[A·(v(x_t,x_0) − v_base)];一樣本估計 V̂^det = −((1−t)/t)·A(x_0,c)·(v(x_t,x_0) − v_old(x_t,t))。
- Eq. (9) 統一模板:−L_policy = E_q ∫[ ŵ¹(A,t)‖Δv‖² + ŵ²(t)⟨Δv, V̂_t⟩ ]dt;**Table 1**:AWM 與 DiffusionNFT 都是 v_base = E[v|x_t](σ→1)、V̂ = −s(t)·A·(v − v_old),差在 ŵ¹ 與 ŵ²。Eq. (10) KDE 多樣本估計:V̂^KDE = −((1−t)/t)·Σ_i K(x_t,x_0^i)A(x_0^i)(v(x_t,x_0^i) − v_old) / Σ K,核 K = exp(−‖x_t − (1−t)x_0‖²/(2h t²))。Prop. 4:KDE 在 h=1 無偏且方差小於一樣本。
- scale-bounded 原則:ŵ²(t)·V̂_t 對 t 有界;Flow-GRPO 在 σ_t,t→0 發散,AWM / NFT / GRPO-Guard 有界。

**六點:** (1) A = group 正規化(Flow-GRPO 式)。(2) 時間權重是核心貢獻:提出 w¹∈{t^α,(1−t)^α,A·t^α,A·(1−t)^α}、w²∝t^α 家族,實驗消融。(3) KL 為 w¹ 項的 quadratic regularizer;old = v_old。(4) 無樣本內位置:A(x_0,c) 為純量,V_t(x,c) 對**狀態 x_t**取條件期望。(5) 附錄 E 提到 IS 比值期望 1 但高維下高機率 <1;未見 reward hacking 專章。(6) Thm 2、Prop. 3–4(無偏性與方差,**僅 h=1**)。作者主張 Flow-GRPO↔NFT 的效率差是**variance reduction**,不是不同 RL 原則。

關係:已有理論,尚未應用到本設定;其 ∇V 形式讓 Δg = KΔw 的 K 有顯式表示(K = ∂/∂θ 的 ⟨Δv, V̂⟩ 項),但他們沒研究 credit 的時間投影。

### E5. AGA — Cao, Zhou, Shu, Ge, Song, Yang;arXiv 2611.23038v1(2026-11-17)

- 把 forward-process RL 寫成統一局部二次形:ℓ_a(v) = a·D + κ(a)·K,D = ½‖v−u‖²,K = ½‖v − v_a‖²(v_a = sg 的 moving-policy 預測);AWM、AdvantageFlow:加顯式 velocity penalty;NFT、FlowAWR、RAM:展開後為 aD + (β−a)K(+常數),其中 NFT 對應 κ(a) = β − a(式 (3)(4))。
- **Observation 1(anchor coupling)**:仿射規則 κ(a) = κ₀ + κ₁a 若要消除負曲率,就不可能對所有正 a 保持 u 為唯一不動點;正樣本的穩態目標為 v = v_a + s(b)(u − v_a),s(b) = b/(b+κ(b))(式 (5)):NFT 與 FlowAWR 為 s(b)=b/β(|a|<β 的樣本拉不到 u,|a|>β 的樣本外插超過 u)。
- AGA:κ(a) = max(−a, 0);負樣本用在 v_a 的一階切線(式 (6)(7)(9)),正樣本維持二次;Prop. 1 證明在二次-anchor 家族內此 gate 唯一。另加 guided frozen reference R(θ) = ½E‖G_θ − G_θ0‖²(式 (14)),時間權重 W(t) ∝ t²,EMA decay min(0.01k,0.9)。
- 六點:(1) 組內 advantage a ∈ [−1,1] detached。(2) W(t) = t²。(3) 凍結 reference(CFG 組合場)+ moving copy;各方法統一 reference 權重 1e-4。(4) 無。(5) 重點:報告 DrawBench 品質指標;Table 3、Fig. 2 顯示 κ=−a 的規則在 OCR 上升的同時 DrawBench ImageReward 從 0.83 掉到 −1.74(崩潰);NFT 與 RAM 在 Table 2 出現 reward over-optimization。(6) Prop. 1(gate 唯一性)、Observation 1。
- 關係:已有理論、尚未應用;給我們一個**必須檢查的條件**:per-frame w_k 使 |2w_k−1| 可大於 β 時,NFT 的正樣本目標會外插(β=1 時因 w∈[0,1] 不會)。

### E6. Reward Score Matching — Lee, Chang, Kim, Ye;arXiv 2604.17415v4(頁面戳 2026-08-26);https://github.com/jaylee2000/rsm

- Eq. (10):L(θ) = E[ C₁(t)( ‖s_θ − (s_ref + Ψ)‖² + C₂(t)‖s_θ − s_θ†‖² ) ];Eq. (11)(12):∇L = 2E[J_θᵀ 𝒢],𝒢 = C₁( −Ψ + (s_θ − s_ref) + C₂(s_θ − s_θ†) ):**三項 = effective guidance、KL regularization、trust region**。Thm 3.2:Soft RL、VGG-Flow、DRaFT、ReFL、Adjoint Matching 都是此式特例;Thm 3.7:全 rollout 零階估計對 value gradient 無偏。DiffusionNFT 被描述為「接近但不嚴格約化到 RSM」。Normalized Influence Metric h(t) 刻畫每個 timestep 的 reward-gradient 強度。
- 六點:(1) 組均值中心(視為方差縮減,不改梯度),未見 std。(2) γ(t) 為啟發式 τ 權重。(3) KL + trust-region 兩個錨。(4) 無。(5) §6:重設計**未消除** reward hacking;附錄 F.2 細節未讀。(6) Thm 3.2、3.7、Prop 3.1、3.6;附錄 B.7 收斂未讀。
- 關係:已有理論,尚未應用到時間信用。其「梯度 = Jᵀ𝒢」與我們的 K 映射同型。

### E7. 其他 NFT 系(FlowAWR、AdvantageFlow、CRD、OmniNFT、Rubric-T2M、VideoAWR、NormGuard、DFR)

**FlowAWR**(Fu et al., 2606.30376;code Fuzm7/FlowAWR)
- Eq. (3)(4):NFT 混合場與 loss;Eq. (5)(6):KL 正則下最優策略 π* ∝ π_old exp(R/γ);Eq. (8):v* = v_old + ((1−t)/t)∇log φ;Eq. (9):A(x_1,x_t) = exp(R/γ)/φ − 1;Eq. (10):L_AWR = E‖v_θ − (v_old + A·(u_t − v_old))‖²;Eq. (11):A(x_1^{(i)}) ≈ exp(R_i/γ)/((1/G)Σ_j exp(R_j/γ)) − 1。γ 取 buffer 內 reward std。NFT 對應固定係數 ±1/β。
- (1) 不用 group std,用指數 reward 對組均值比;(2) t 均勻;(3) EMA μ_i = min(0.001 i, 0.5);(4) 無;(5) 僅有 DrawBench 泛化指標的暗示;(6) Thm 1(最優場形式)、Thm 2(L_AWR 與理想 loss 差常數)。
- 關係:相近但有重要差異。它的「A 是 per-sample 指數 reward 比」若換成 per-frame 版本,是比 NFT 更自然的 per-frame 擴充(係數不被 [0,1] 夾住)。
**AdvantageFlow**(Kveton et al., 2605.26013v2;Adobe)
- Eq. (5):ℓ = A(x_0,c)‖f − x_0‖² + λ_old‖f − f_old‖² + λ_ref‖f − f_ref‖²;Eq. (6):A_{i,k} = clip((r_{i,k} − r̂_i)/Z, −1, 1),r̂_i 為 per-prompt 均值,**Z 為整個 batch(L×K)的標準差**;§3.3 嚴格凸條件 A + λ_old + λ_ref > 0,λ_old(c) = A_max(c) + λ₀。Prop. 1:線性傾斜 q = (1+ηA)p_old 為 Fisher–Rao 自然梯度方向,期望 reward 提升 η·Var(r)。EMA 同 NFT。
- 關係:相近但有重要差異;其 batch-std 正規化與我們的 pooled std 同向,但無 κ / Student-t 分析。
**CRD**(Zhu et al., 2603.14128v1;基於 NFT codebase)
- Eqs. (6)(7):組內以 softmax 權重 w_j 做中心化的 reward 殘差 Δ_r^i = r_i − Σ_j w_j r_j 與隱含 reward 殘差的均方差;中心化抵消 β log Z(c);組內 mean / std 正規化(Alg. 1);CFG-guided 參考錨、獎勵自適應 KL 強度、old 與 sampling 兩個獨立 EMA(降低 log-ratio 塌縮);附錄 0.D:固定 reference 時 NFT 與 KL 正則最優同一個指數傾斜;0.E:moving reference 的反覆傾斜累積導致 reward hacking(僅讀到標題)。
- 證據:快速 old decay → KL 失穩、輸出崩成純文字平面背景(Figs. 4–5)。
**OmniNFT**(Zhang et al., 2605.12480)
- Eq. (10):s_i = (1/(|D||T|))ΣΣΣ Attn(V2A);Eq. (11):w_i = 1 + λ(s_i − min s)/(max s − min s),λ=1.5;Eq. (12):L_all = (1/Σw_i)Σ_i w_i·L_video^{(i)} + L_audio。權重**乘在 loss 上**,不改 r、不改 v⁺/v⁻ 混合(擷取推斷;其 Alg. 1 line 8 只產 per-sample w^{(j)},與 per-token 索引有衝突,論文未解釋)。Eq. (6)(7):per-reward group advantage、Ã_v = A_v + A_av;G=8;無 KL;無 reward hacking 分析;無理論。
- 關係:相近但有重要差異:**per-token(空間 / 位置)權重已在 NFT 家族出現,但是 loss 乘數,不是 per-token 的 r(即不是我們的 w_k)**。⟹ 注意:乘性權重 m_k 與 per-frame r_k 的梯度不同:前者 m_k·(β²‖d‖² − 2β(2r−1)⟨d,h⟩) 同時放大 restoration 項;後者只改線性項係數。
**Rubric-Based Optimization for Text-to-Music**(2610.03589v2)
- A.5 Eq. (7):A_i = (r_i − r̄_c)/(σ_r + ε)(batch-level std),clip 到 [−A_max, A_max],A_max=5;α_i = clip(A_i/(2A_max) + ½, 0, 1)。Eq. (8):L_NFT = E[A_max·(α_i ℓ_i⁺ + (1−α_i)ℓ_i⁻)] + λ_KL·E‖v_θ − v_ref‖²,λ_KL = 1e-3;v⁺ = v_θ(β=1)、v⁻ = 2v_old − v_θ;ℓ^± = ‖x_t − t v^± − x_0‖²/d,d = sg 的平均絕對重建誤差;old:d = min(1e-3·step, 0.5);LoRA r=32 α=64、attention 投影、lr 3e-4、grad clip 1.0、40 步 DPM-solver、guidance 1.0;MusicCaps 每更新 8 prompts、G=4、30 s、125 次更新;屬性任務 G=24、48 prompts、15 s。
- 證據:單一 evaluator 的 DPO(MusicGen)導致其他兩個 evaluator 退化,視為 reward hacking / over-optimization 的跡象;NFT+rubric 在 ACE-Step 上 CLAP、SongEval、Audiobox 同時提升,另有小型配對聽測(§4.5);Music Flamingo joint prompting 為明顯失敗(三指標全降,Audiobox 約 −15%)。
- 關係:相近但有重要差異:**同模型、同 G、同 NFT 實作形態**,但全為 clip-level;可作為「我們設定的基線已被他人用過」的引用。
**VideoAWR**(Fu et al., 2610.13338):Decoupled Timestep Rectification——每個 rollout 用獨立取樣的 timestep(摘要);EMA reference 的 guided rollout + 未引導 anchor。**NormGuard**(Pan et al., 2606.27771v5):觀察到 NFT / AWM / DPO 後 per-step velocity norm 上升 5–15%,訓練期 hinge 懲罰(只在 ‖v‖ 超過 reference norm 時啟動);**DFR**(Passaro et al., 2610.24897):分佈級 per-sample reward 取代速度 L2 KL。三者皆為 reward hacking / drift 防護,與時間信用無關;只讀摘要。

### E8. τ 方向(去噪時間)的信用與權重:TempFlow-GRPO、GRPO-Guard、BranchGRPO、Stepwise-Flow-GRPO、DenseGRPO、CoCA、OTCA、ReCAST、Adjoint Matching 系

- **TempFlow-GRPO**(He et al., 2508.04324v3,ICLR 2026):Eq. (3) Â = (R − mean)/std;Eq. (7) J = (1/G)Σ(1/T)Σ Norm(σ_t√Δt)·min(r_tÂ_t, clip·Â_t),權重 Norm(σ_t√Δt) 正規化為時間平均 1;分支(SDE 一步 + 之後 ODE)把終端 reward 歸因到該步;KL 閉式 Eq. (6),β=0.001 / 0.004;理論 §4.2 / A.1 為一階 Taylor 的啟發式推導。
- **GRPO-Guard**(Wang et al., 2510.22319v1;CVPR 2026):RatioNorm Eq. (8):log r̂_t = σ_t√dt·(log r_t + ‖Δμ_θ‖²/(2σ_t²dt)) = −Δμ_θ·ε;梯度重加權 Eq. (12) δ = 1/dt(Flow-GRPO)或 β/dt(DanceGRPO);**不用 KL**;證據 Fig. 1、Table 1:proxy 分數上升、gold 平均下降(SD3.5-M Flow-GRPO 1860 步:GenEval proxy 0.94、gold 0.84,GRPO-Guard 0.89);理論 Eq. (7):E[log r_t] = −‖Δμ‖²/(2σ_t²Δt)(ratio 左偏)。
- **BranchGRPO**(2509.06040v5):樹狀分支共享前綴,葉 reward 反傳到內部節點做 depth-wise 正規化,產生 step-level advantage。**Stepwise-Flow-GRPO**(Savani et al., 2603.28718,CVPR 2026):每步以中間估計的 reward 增量作為信用(望遠鏡求和 = 總 reward 增量);**DenseGRPO**(2601.20218):中間影像用 ODE 去噪估計 step-wise reward,校準各時間步探索噪聲;**CoCA**(2505.19196):把終端 reward 依各步貢獻再分配;**OTCA**(Li et al., 2604.19234v2):w_t = (max(0,ΔS_t)+ε)/Σ(...),S_t = 中間 latent 與終點 latent 的 cosine 相似度,Ã_t = w_t·Σ_k c_k A_k;**ReCAST**(Chen et al., 2609.13425,2026-09-11):reward×timestep 權重矩陣,列和 = 使用者預算,行和 = 每個去噪步等權,權重依 Rényi discriminability gain;**Weighted Adjoint Matching**(Beyler & Bach, 2610.20035):時間相依 control cost,證明等價時間變化 KL 正則下的 reward 最大化。
- 全部是**diffusion 時間 τ** 方向,對象是 reward 的歸因;沒有一個把 reward 沿**生成物自身的時間軸 k**(音樂 / 影片的時間)拆開(LongCat §3.3 是例外,見 E9)。關係:無關(τ 方向)或已有理論,尚未應用(Weighted AM 的時間變化 KL 可類比我們的 λ(τ))。

### E9. 樣本內位置信用:LongCat-Video-Avatar 1.5(2605.26486v1)與 SCANNER(2610.20794v1)

**LongCat-Video-Avatar 1.5**(Meituan LongCat Team,2026-05-26)§3.3 "Group-Relative Per-Frame Policy Optimization":
- Eq. (1):Â^i_{k,j} = (r^i_{k,j} − μ_{k,j})/σ^max_{k,j};r^i_{k,j} = reward model R_k 對樣本 i、時間分割 j 的分數;μ_{k,j} = 該分割在組內的均值;分母為「該 reward、該分割的**最大組內 std**」(沿 LongCat-Video 的穩定化正規化)。Eq. (2):Â_total,j^i = Σ_k w_kÂ^i_{k,j}。該節沒有給 loss 式;只說 per-frame advantage「用於儲存的去噪轉移上的 diffusion policy optimization」(Flow-GRPO 型)。
- 六點:(1) 組內去中心、分母為各分割最大 std(**不是**逐組 std);(2)(3)(5)(6) 擷取未見;(4) **有**:per-frame(時間)信用。
- 關係:相近但有重要差異。與我們 A6 的數學關係:A6 在 λ=1 時 c_{g,k} = (r_{g,k} − mean_{g'} r_{g',k})/s(s 為 clip 級 group std),即**同一種 per-partition 組內去中心**,只是正規化因子不同(他們是 per-partition max group std,我們是 clip 級 group std);A6 在 λ<1 時是 clip 級 A3 與該量的凸組合。**只讀到 §3.3 的擷取、沒有 loss、沒有消融;若審稿人拿它作 prior art,λ=1 端點的新穎性已被削弱。**

**SCANNER**(Hu et al., 2610.20794v1,2026-10-14):
- Eq. (6):A_{i,m} = (r_{i,m} − r̄_m)/max(σ_m^r, δ)(每個 text target m 在組內正規化,std floor δ);Eq. (7):region mask 投影到 latent 格,support Ω_{i,m} 內每個 token 得 A_{i,m}·λN/|ℳ_i|/|Ω_{i,m}|,重疊給較小 region,背景與 ℳ_i 為空時為 0;Eq. (8)(9):按轉移噪聲 std n_k 的 min-max 正規化得 ω_k,各步 A = ω_k·A^glob + (1−ω_k)·A^reg(p)(時間 τ 上全域 / 區域的混合);Eq. (10):per-target ratio(token 內 log-ratio 指數平均後取 exp,含 GRPO-Guard 項);Eq. (11):clipped GRPO per-token 損失 − β·D_KL(對凍結 reference,文字 / 背景權重不同)。
- 六點:(1) 組內 mean/std,有 floor。(2) τ 方向的 ω_k 混合(早期偏全域,後期偏區域)。(3) 凍結 reference KL;old = 取樣策略,無 EMA。(4) **有**(空間)。(5) 無專門實驗;動機是「無法區分失敗的 reward 會強化失敗」。(6) 無理論。
- 關係:相近但有重要差異:(a) 空間而非時間、(b) GRPO 而非 NFT、(c) 沒有雙向去中心、(d) 其 ω_k 的「全域↔區域」混合與我們 λ(τ) 的形式相近(c(i,k,τ) = a_i + λ(τ)ℓ_{i,k}),值得精讀全文。

### E10. 經典方法(只讀摘要;式為記憶,**未在本次核對**)

| 方法 | 基本資訊 | 目標 / 梯度(記憶) | 與我們 |
|---|---|---|---|
| DDPO (Black et al.) | 2305.13301,v1 2023-05-22 … v4 2024-01-04 | ∇J = E[Σ_t ∇log p_θ(x_{t−1}|x_t,c)·(R(x_0) − baseline)];per-prompt 統計正規化;IS 比 + clip 的 DDPO_IS | 無關(reverse 策略梯度)。reward 為整張影像純量 |
| DPOK (Fan et al.) | 2305.16381,v3 2023-11-01,NeurIPS 2023 | 在 DDPO 型梯度上加對每個去噪步的 KL(θ‖ref) 正則 | 無關 |
| Diffusion-DPO (Wallace et al.) | 2311.12908,2023-11-21 | L = −E log σ(−βT·ω(λ_t)[(‖ε−ε_θ(x_t^w)‖² − ‖ε−ε_ref(x_t^w)‖²) − (同式對 x_t^l)]);離線成對 | 無關 |
| D3PO (Yang et al.) | 2311.13231,CVPR 2024 | 對去噪步的 DPO,無 reward model | 無關 |
| DRaFT / AlignProp / ReFL | 2309.17400 / 2310.03739 / 2304.05977 | 直接反傳可微 reward:∇_θ r(x_0(θ));DRaFT-K 只反傳最後 K 步,AlignProp 隨機取 K,ReFL 在單步預測 x̂_0 上評 reward | 無關,但對「reward-hacking 風險較高」有共識(AWM §2.1.1 明說) |
| Adjoint Matching (Domingo-Enrich et al.) | 2409.08861,ICLR 2025 | 隨機最優控制,回歸到 lean adjoint,要求 memoryless noise schedule | 無關 / 已有理論 |

---

## F. NFT 目標的梯度分量分解(DiffusionNFT 與 DiffusionART)

記號:u = ε − x_0(forward 目標速度),v_old = old 策略(sampler 實際使用),d = v_θ − v_old,h = u − v_old,J = ∂v_θ/∂θ,β = 混合係數。

### F.1 基本分解(我自行推導,與 DiffusionART Prop. 2 逐項對照一致)

v^± = v_old ± βd。則
‖v⁺ − u‖² = ‖βd − h‖² = β²‖d‖² − 2β⟨d,h⟩ + ‖h‖²,
‖v⁻ − u‖² = ‖−βd − h‖² = β²‖d‖² + 2β⟨d,h⟩ + ‖h‖²。
加權 r、(1−r):

L_NFT = β²‖d‖² − 2β(2r−1)⟨d,h⟩ + ‖h‖²  (‖h‖² 對 θ 為常數)。

梯度:∇_θ L_NFT = 2β·Jᵀ[ βd − (2r−1)h ]。最優 d* = (2r−1)h/β,等價 v_tgt = a·u + (1−a)·v_old,a = (2r−1)/β(= ART Eq. (1) 之後的式子)。對 s_t 取條件期望:

E[(2r−1)h | s_t] = E[(2r−1)(u − E[u|s_t])] + (2q−1)(E[u|s_t] − v_old) = **2g + (2q−1)e**,

其中 g = Cov(r,u|s_t)(reward 傾斜方向)、q = E[r|s_t]、e = E[u|s_t] − v_old = v_fwd_old − v_rvs_old。此即 DiffusionART Prop. 1 的 F_NFT = 2g + (2q−1)e;**我的獨立推導與他們一致。**

### F.2 各分量的數學式

| 分量 | 數學式(θ 的梯度貢獻) | 來源 |
|---|---|---|
| reward guidance | −2β·Jᵀ·2g,g = Cov(r,u|s_t);群組層級 ∝ Σ_i(r_i − r̄)(u_i) → 方向 −Cov(r,x_0)(ε 的共變異數期望為 0) | ART Lemma 1–2、Prop. 1 |
| forward / reverse consistency | −2β·Jᵀ·(2q−1)e,e = v_fwd_old − v_rvs_old;**係數 (2q−1) 取決於 r 本身**,不是由 reward 差異驅動的方向 | ART Prop. 1(NFT 無獨立命名) |
| old-policy restoration | +2β²·Jᵀd,d = v_θ − v_old;二次項 β²‖d‖²;EMA 把 v_old 追著 v_θ 走,等價於可調的 trust region | ART Prop. 2;RSM Eq. (12) 的 C₂ 項;AGA「moving anchor」 |
| reference regularization | 論文:無。官方實作:+2c_ref·Jᵀ(v_θ − v_ref),c_ref = `config.train.beta`;Rubric-T2M:λ_KL = 1e-3;AGA / AWM:統一權重 1e-4 / β | NFT 官方碼;2610.03589 A.5;RSM Eq. (12) 的 KL 項 |
| detached normalization | 每個分支以 sg(·) 的 W^± = t/(D·mean|u − v^±|)(由 x^± − x_0 = t(u − v^±) 推出)縮放(`weight_factor`、`negative_weight_factor`) | NFT §3.3、官方碼;**無論文分析** |

### F.3 detached 正規化對分解的影響(我自行推導;**未見論文分析**)

adaptive weighting 後 loss = rW⁺‖v⁺−u‖² + (1−r)W⁻‖v⁻−u‖²,W^± 對 θ 為常數但各分支不同(分母 mean|u − v^±| 依分支而異)。代入 F.1:

L = β²(rW⁺ + (1−r)W⁻)‖d‖² − 2β(rW⁺ − (1−r)W⁻)⟨d,h⟩ + const,

有效係數 a_eff = (rW⁺ − (1−r)W⁻)/(β(rW⁺ + (1−r)W⁻));僅當 W⁺ = W⁻(例如 d=0 的 on-policy 起點)時 a_eff = (2r−1)/β。偏離時,在 W⁺ ≠ W⁻ 下,線性項與 restoration 項的相對比例(也就是「step 與 trust-region 的比」)被一個**樣本相依、不可微的因子**改寫。此為在目前程式碼(per-sample 純量 d^±)下才成立的陳述;若 d^± 改成 per-frame,就會 per-frame 地改寫。

### F.4 這些論文有沒有提出「修掉不想要的梯度分量」?

- **DiffusionART:有。**
  - 去掉 consistency 項:v_tgt^ART = v_θ^{(0)} + G(c) 從不使用 forward 速度 u_t,所以 (2q−1)e 項「構造上不存在」;Prop. 1 把 NFT 的力定位成 2g + (2q−1)e,ART 的力 ∝ G(c)。
  - restoration 被**拆成兩次更新**,第二次才加 −d(Eq. 6);另有 trust-region mask 只擋向外漂移,保留向內修正。
  - 限制(作者自述):prompt 級方向 G(c) 未必符合每個狀態的後驗 guidance;單次更新版本學得快但逐漸劣化(Fig. 6b);consistency 是否唯一不穩定來源未證。
- **AGA:有,但針對另一個分量。** 它處理的是 **anchor coupling**(負曲率與正目標位移的耦合),用 κ(a) = max(−a,0) 使正樣本保持 u 為唯一目標(Prop. 1)。這不是 consistency 項,而是 restoration / 正負分支係數的設計。
- **Reward Score Matching:** 只做三分量分解(guidance / KL / trust region),沒有提出移除其中一項的新方法;其結論是 NFT「接近但不嚴格」落在此式。
- **CRD / FlowAWR / AdvantageFlow:** 修的是 advantage 的形式(中心化、指數比、凸性條件),沒有針對 consistency 項。
- **GRPO-Guard:** 修的是 ratio 分布的漂移(RatioNorm),屬 Flow-GRPO 家族,與 NFT 的分量無關。

### F.5 與「把 per-sample 權重 w 換成 per-frame 權重 w_k」的數學關係(**我的推導,論文都沒做;未做數值驗證**)

設 frame 位置 k,per-frame 權重 w_{g,k}(對應 r),則 F.1 對每個 frame 成立,把 r → w_{g,k}、(2r−1) → (2w_{g,k}−1) = c_{g,k}/adv_clip(在 clamp 內部)。

(a) **consistency 項的形狀。** per-frame 力 = 2g_k + (2q_k − 1)e_k,q_k = E[w_k|s_t]。當 c 是 A3(常數於 k)或 A6(雙向去中心)且**未被 clamp**:
- A3:Σ_g c_g = 0(組內去中心)。
- A6:Σ_g c_{g,k} = Σ_g a_g + λΣ_g ℓ_{g,k} = 0 + 0 = 0 對**每個 k** 成立(ℓ 的雙向去中心保證)。
若 e_k(s) 在組內各樣本的狀態上近似相同(= ē_k),則 Σ_g(2w_{g,k}−1)e_k ≈ ē_k·Σ_g c_{g,k}/adv_clip = 0:**group 層級的 consistency 力被約掉。** 這個性質 A3 與 A6 **相同**(不是 A6 的新優點);它**被 clamp(w∈[0,1])與 box 投影破壞**,且 e_k 實際上依賴 s_t(狀態因噪聲而各不相同),所以只是一階近似。**因此我們的 per-frame w_k 並沒有「修掉」consistency 項,只是沿用 NFT 的組中心化對它的部分抵消;ART 的 aggregation-first 才是構造性的去除。**

(b) **guidance 項的 per-frame 版。** 沿 F.2,群組層級 Σ_g(2w_{g,k}−1)(u_{g,k} − v_old)。因 Σ_g c_{g,k} = 0,v_old 項約掉,剩 (1/adv_clip)·Σ_g c_{g,k}·u_{g,k} = −(1/adv_clip)·K_g·Cov_g(c_k, x_0^{(k)}) + 噪聲項(Cov(c,ε) 期望 0)。因此 **per-frame NFT 的 guidance = ART 的 G(c) 的 per-frame 版 G_k(c) = Cov_g(c_{·k}, x_0^{(·,k)})(以 c 取代 R)**,差別在 (i) NFT 把每個樣本自己的 u_{g,k} 放在自己的狀態上,ART 把聚合方向放在**所有**狀態上;(ii) NFT 多帶 (2q−1)e 項與 ε 噪聲項;(iii) ART 以 RMS 正規化幅度,NFT 靠 w 與 β。**這就是「w → w_k」與「聚合再傾斜」之間的關係:兩者的一階 guidance 方向同型,差別在是否在 u 與 s_t 同一樣本內配對(⇒ 才產生 consistency 項)。**

(c) **AGA 的正目標檢查。** NFT 正樣本穩態目標 s(b) = b/β,b = |2w_{g,k}−1|。β=1 時 w∈[0,1] ⇒ b ≤ 1,不會外插;β=0.1(多 reward 預設)時 b > 0.1 的 frame 會外插超過 u。per-frame c_{g,k} = a_g + λℓ_{g,k} 的幅度分布比 A3 寬(ℓ 加入方差),因此 β<1 時外插的 frame 比例會增加。這是可以(且應該)實測的點。

(d) **detached 分母**(F.3):若 d^± 是 per-sample 純量(官方碼,brief 亦如此),per-frame w_k 共用同一個 W^±,上式 a_eff 的 frame 版 = (w_kW⁺ − (1−w_k)W⁻)/(β(w_kW⁺ + (1−w_k)W⁻)) 對每個 frame 不同——frame 間的相對權重會被 W⁺/W⁻ 的比值扭曲。

**本節判定:** 在本次搜尋中沒有找到把 per-sample 權重換成 per-frame 權重並分析 consistency / restoration 分量行為的論文;最接近的是 DiffusionART(分量分解,但 clip 級)與 OmniNFT(per-token 乘性權重,但不改 r、無分解)。

---

## G. 未被證明的結論 / 值得研究的限制(跨篇彙整)

- NFT 家族在 (a) 有限步、(b) EMA old、(c) detached 分母下的**改善保證**:DiffusionNFT Thm 3.2 只在無限資料與容量下成立;DiffusionART、AGA 皆為局部 / 一階。F.3 的 a_eff 偏離尚無人分析。
- consistency 項是否為不穩定的主要來源:DiffusionART 自承未證。
- per-frame / per-region 信用在 NFT 目標下的**理論後果**(F.5):無人處理。LongCat §3.3、SCANNER 皆在 GRPO 家族,且沒有理論。
- RM 有位置偏差(例如尾段)時,細粒度信用是否加速 exploitation:LongCat、SCANNER、OmniNFT 皆無 reward hacking 實驗;Rubric-T2M 只有跨 evaluator 的退化證據。
- Group std 在小 G(=4)下的偏差:只有我們有 κ 分析;AdvantageFlow、Rubric-T2M、NFT 官方碼都用 batch / global std,但未討論其理由為何是 G 小。

---

## H. 搜尋查詢與日期(2026-12-14;皆只含論文標題 / 技術名詞)

WebSearch(皆 mode=standard):
1. DiffusionART diffusion reinforcement forward process NFT gradient analysis arXiv
2. Advantage Weighted Matching AWM diffusion reinforcement learning arXiv
3. Flow-GRPO Training Flow Matching Models via Online RL arXiv 2505.05470
4. GRPO-Guard mitigating implicit over-optimization flow matching ratio normalization
5. TempFlow-GRPO when timing matters GRPO flow models temporal credit
6. Adjoint Matching fine-tuning flow and diffusion generative models reward stochastic optimal control
7. DanceGRPO Unleashing GRPO on Visual Generation arXiv
8. MixGRPO Unlocking Flow-based GRPO Efficiency with Mixed ODE-SDE arXiv
9. BranchGRPO stable and efficient GRPO with structured branching in diffusion models arXiv
10. Pref-GRPO Pairwise Preference Reward-based GRPO text-to-image reward hacking UniGenBench
11. AdvantageFlow flow matching reinforcement learning promptwise anchor; FlowAWR; RAM reward-corrected targets optimal control forward-process RL
12. OmniNFT modality region weighting DiffusionNFT video
13. dense reward credit assignment diffusion RL per-region spatial advantage localized reward text-to-image GRPO pixel-level
14. Savani 2026 reward attribution denoising steps diffusion RL credit assignment
15. ReCAST denoising timestep credit assignment diffusion reinforcement learning
16. Reward Advantage Matching RAM optimal control reward-corrected target flow matching forward process RL; RVM reward velocity matching
17. FlowAWR advantage-weighted rectification flow models SD3.5 DiffusionNFT arXiv
18. text-to-music generation reinforcement learning DiffusionNFT OR flow matching reward model ACE-Step preference optimization
19. DRaFT Directly Fine-Tuning Diffusion Models on Differentiable Rewards; AlignProp ...; ImageReward ReFL arXiv
20. per-frame advantage temporal credit video diffusion reinforcement learning frame-level reward DiffusionNFT OR GRPO
21. audio music diffusion reinforcement learning time-varying segment-level reward advantage GRPO flow matching audio generation
22. forward-process reinforcement learning negative-aware fine-tuning gradient decomposition forward reverse inconsistency diffusion

WebFetch(論文頁 / 程式碼):arxiv.org/abs/2509.16117;arxiv.org/html/2509.16117;raw.githubusercontent.com/NVlabs/DiffusionNFT/main/scripts/train_nft_sd3.py;arxiv.org/pdf/2610.12572(超過大小上限失敗)、arxiv.org/html/2610.12572(含 offset 100000);github.com/vanzll/DiffusionART;arxiv.org/html/2509.25050v1;arxiv.org/pdf/2608.14430、2611.23038(PDF 轉文字後以 pdftotext 讀);arxiv.org/html/2603.14128;2508.04324v3;2510.22319v1;2604.17415;2605.12480;abs 頁:2606.30376、2605.26013、2603.17685、2606.27771、2610.13338、2610.24897、2609.13425、2610.20794、2610.20035、2305.13301、2305.16381、2311.12908、2311.13231、2304.05977;html:2610.20794、2606.30376、2604.19234v2、2605.26486(PDF 超過大小上限)。

本機:`lit/src/REPORT_67p.txt` 未讀(與外部文獻無關);`..\..\TemporalDiffusionNFT\docs\LITERATURE_REVIEW.md` 已讀(其中 OmniNFT / ReCAST 的初步檢索與本次結論一致:ReCAST 的 time 為 denoising timestep)。

失敗 / 未達:FlowAWR 的 PDF 與 AdvantageFlow、Unified、AGA 的原始 HTML 版未直接讀,僅用 PDF 轉文字或摘錄;RAM / RVM(AGA 內引為 [1]、[3])在搜尋中**未找到**獨立論文頁(搜尋兩次無結果),只能從 AGA 的轉述知道其存在;不得據此寫成它們「不存在」。
