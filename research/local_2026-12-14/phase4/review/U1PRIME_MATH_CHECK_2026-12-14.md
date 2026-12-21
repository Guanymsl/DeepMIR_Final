MINOR ISSUES — U1′ 的數學主體(無偏類、兩點無 UMVQUE 論證、H/Hessian 更正)正確;等價表有一處推論不當(「據此 S 不完備」)、一處文獻誤植(Cheng+ 2019),另有兩處措辭過強/過弱。

審查者:獨立審查(非作者),2026-12-14。對象:`math/MATH_PHASE4.md` §U1′(並參照 §U1)。未修改原檔。
數值檢查:`<local-path>`、`minsuff.py`(numpy,Isserlis 閉式 + MC n=10^6)。

## 逐條結論

1. **主張**:Θ_B 上 g 的無偏二次類恰為 δ_0^B + Σ_{|k−m|>B} c_km·mean(r_k s_m);rr、ss、帶內係數被強制。**VERIFIED。**
   理由:E δ_A = tr(AΣ);Θ_B 是子空間 V_B 中含 I 的非空開集,故恆等式 ⇔ 在 V_B 上線性泛函相等。rr、ss(含對角)與帶內 rs 座標皆自由 → 係數強制(E_ab 基底下帶內 1/T、其餘 0;若以矩陣元素計,A_{r_k s_m}=1/(2T),兩者一致,因 U1 的 E_ab 含 ½)。帶外座標恆 0 → 係數任意。
   數值:(T,B)=(2,0),(3,0),(3,1),(4,1),(5,2) 的解空間維度 = 帶外座標數(2,6,2,6,6),且等於 span{U_km}。
   小缺口(屬 U1a):「可限制在 δ_A」除交叉項外,還需說明逐觀測不同 A_i 可平均化(Var=Σ_i 2tr(A_iΣA_iΣ) 嚴格凸,無偏只限制 ΣA_i,Jensen)。結論不變,但應補一句。

2. **主張**:Σ=I 時帶內×帶外的 Isserlis 協方差為 0,故 c*=0。**VERIFIED。** Cov(r_a s_b, r_k s_m)=δ_ak δ_bm;(a,b)≠(k,m)。數值 |c*(I)|=0。

3. **主張**:Σ=I 但 Σ_{s_1 s_{B+2}}=ρ(|ρ|<1)正定、屬 Θ_B,Cov(r̄_1s_1, r̄_1s_{B+2})=ρ/n,故 c*≠0。**VERIFIED(但推論少一步)。**
   正定(2×2 區塊)與屬 Θ_B(只改 ss 座標)皆對;(1,B+2) 確在帶外(需 B≤T−2)。ρ/n 本身正確(=Σ_{r1r1}Σ_{s1s_{B+2}}+0)。
   但 c*=−Var(q)^{-1}Cov(q,δ_0^B) 需要的是 Cov(δ_0^B, q),不是單一乘積的協方差:正確值為 Cov(δ̄_0^B, q̄_{1,B+2})=ρ/(nT)(帶內和中只有 (1,1) 一項貢獻,不會抵銷);另外 (k, 1)、k∈{B+2,…,min(2B+2,T)} 也各為 ρ/(nT)。Var(q)≻0(U_km 線性獨立、Σ≻0)。數值:T=2..5 全部吻合 ρ/T,c*(Σ_B)≠0。建議把「ρ/n」改寫為 Cov(δ_0^B,q) 的分量 ρ/(nT)。
   B≥T−1 平凡情形敘述正確(此時 V_B=Sym,δ_0 甚至是全體無偏估計量中的 UMVUE)。

4. **主張**:U1 的 H 是 Var(q),變異式 Hessian 是 2H,c*=−H^{-1}g 不變。**VERIFIED。** n·Var(δ_c)=2tr(A_cΣA_cΣ),Hessian=4tr(U_jΣU_kΣ)=2H,梯度=2g → c*=−H^{-1}g。數值(T=2,ρ=.8):H=I、數值 Hessian=2I、c*=(−.4,−.4)。U1 表四列(0.5/1.0/0.5、0.5/1.8/0.18、0.5/0.2/0.18、0.745/2.79/0.178/−0.436)全部重現。

5. **主張**:最佳 CV 等價;ĉ 樣本估計有 O(1/n) 偏差,交叉擬合可消除。**VERIFIED**(數學);文獻(Lavenberg–Welch 1981、Nelson 1990、Glynn–Szechtman 2002)依記憶,書目看來正確。註:乘積非聯合常態,故 Lavenberg–Welch 常態下的無偏性不適用,O(1/n) 偏差說法成立。

6. **主張**:BLUE/GLS(Aitken)等價。**VERIFIED。** a^T W̄ 無偏 ⇔ a_1=1 → 即 δ_c;V^{-1}e_1 以首元正規化 = (1, −V_qq^{-1}v_q0)。數值差 1e−17。註:BLUE 依賴 Σ,同樣只是逐點最佳。

7. **主張**:MINQUE/MIVQUE 等價(局部最佳),迭代版「近似常態下的 REML/ML」。**大致正確,措辭小誤。** MIVQUE(Σ_0) = δ_{c*(Σ_0)} 正確;MINQUE 只在常態且範數取自 Σ_0 時才等於 MIVQUE。迭代 MINQUE 的固定點(若收斂)「等於」REML(本例平均已知 → ML),不是「近似」。最直接的前作應是線性協方差結構模型(Anderson 1973, Ann. Statist.;依記憶)。

8. **主張**:「若 A 的 (r_1,s_1) 與 (s_1,s_{B+2}) 非零,則 (A²)_{r_1 s_{B+2}}≠0」,故 V_B 非 Jordan algebra。**結論對,敘述過強。**
   作為存在性正確:A=E_{r1s1}+E_{s1s_{B+2}} ∈ V_B,(A²)_{r1s_{B+2}}=1/4≠0(數值確認),而 (r_1,s_{B+2}) 在帶外 → V_B 對平方不封閉。
   但「若…則…」對一般 A 不成立:(A²)_{r1s_{B+2}} 還含 A_{r1r_l}A_{r_l s_{B+2}}、A_{r1s_m}A_{s_m s_{B+2}} 等項可抵銷。反例(T=3,B=0):A_{r1s1}=A_{s1s3}=A_{r1r3}=1、A_{r3s3}=−1 → (A²)_{r1s3}=0。改寫為「取 A=E_{r1s1}+E_{s1s_{B+2}}」即可。

9. **主張**:「據此,充分統計量 S=ΣZ_iZ_i^T 不完備,也不保證每個可估函數都有 UMVQUE」;判斷欄「一般性的不存在由該定理給出」。**推論不當 + 前後輕重不一。**
   (a) S 不完備與 Jordan 性質無關:任何真子空間 V(即使是 Jordan algebra)下,S 的帶外分量均值恆 0,S 都不完備。Jordan 性質失敗真正給出的是更強的結論:span{Σ^{-1}:Σ∈Θ_B}=Sym(數值 rank 10/10、21/21、36/36),所以 S 本身就是最小充分統計量 → **不存在任何完備充分統計量**(Θ_B 是 curved exponential family)。建議改成此句。
   (b) Zmyślony 定理(依二手來源 Zmyślony & Kozioł 2019, Statistics in Transition 20(2):139–153, Thm 2–3,需 V(σ_0)=I):「每個可估函數都有 BQUE ⇔ MϑM 為 quadratic subspace」(M=I−XX^+;此處 X=0,且 I_n⊗V_B 為 quadratic subspace ⇔ V_B 是)。故該定理「確實」給出:存在某個可估函數沒有 BQUE。內文「不保證」是低估;判斷欄說法正確,但定理不指定是哪個函數,針對 g 仍需 U1′ 的兩點論證(表中已如此表述,OK)。
   (c) 歸屬:BQUE-iff 是 Zmyślony(1978/1980);quadratic subspace 命名與完備性結果是 Seely(1971;完備性推論二手來源引 Seely 1972/1977)。Seely 1971 原文未取得,其完備性結果是否為充要條件未能核實。

10. **主張**:Rao–Blackwell 不改變 δ_c;c^T q̄ 是非平凡零無偏估計量 → S 不完備,Lehmann–Scheffé 不適用。**VERIFIED。** 註:無完備充分統計量並不排除全體無偏類中存在 UMVUE(U1 已正確標為開放)。

11. **主張**:「reward-to-go 刪掉的零均值項重新當 CV 用,Cheng+ 2019 已有這個想法」,判為「高度重疊」。**文獻誤植(已讀原文核實)。**
    依 arXiv:1908.03263 PDF 第 3–7 頁:其出發點本身就是 reward-to-go 估計量 G_t=N_t C_{t:h}(式 2);TrajCV(式 12)減去 Σ_{k} (N_t Q̂_k − E_{A_k|S_k}[N_t Q̂_k]),也就是「時刻 t 的 score × 置中後的未來 Q 估計」,而且是係數固定為 1 的 difference estimator。它沒有把被 causality 刪掉的「過去 reward × 未來 score」項放回來當 CV,也沒有最佳化其係數。兩者的重疊只在「跨時間的 CV」這個精神層面。arXiv 頁面未列出發表場所。
    結論:應改引其他文獻,或刪除「已有這個想法」;可查的候選有 Peters & Schaal 2008 的逐時刻最佳 baseline(依記憶,未核實)。這一點不會讓 U1 變新:估計量理論仍是古典 CV。

12. **新穎性。** U1′ 的「下修」判斷保守、恰當,本節沒有過度宣稱。另有兩點:
    (i) 模型 Θ_B 是 Gaussian covariance graph(bidirected)模型,應引為模型背景(Kauermann 1996;Chaudhuri, Drton & Richardson 2007, Biometrika;依記憶);
    (ii) 「A6 的 λ 也是 CV 直線上的點」要成立,前提是 A6 屬於無偏二次類。本節沒有給出 A6 的定義,所以這點未驗證。

## 未檢查
- 全體(非二次)無偏估計量中 UMVUE 是否存在:U1 自己也標為開放,我沒有嘗試。
- group centering、N2 隨機分母、非高斯情形;`code/mc_umvque.py` 沒有執行,只用自己的腳本重現了數字。
- Seely 1971、Zmyślony 1980 原文都沒有讀到,定理內容來自 Zmyślony & Kozioł 2019 的轉述。Lavenberg–Welch、Nelson、Glynn–Szechtman、Rao 1971、LaMotte 1973、Greensmith 2004、Tucker 2018、Anderson 1973 均依記憶。Cheng+ 2019 只讀了第 3–7 頁,附錄沒看。
- §H1 以後各節與 A6 的定義。
