# Builds RESULTS_G1B.md from g1b_out/g1b_report.md (itself rendered from g1b_result.json). Every number in the note
# is taken from the report by this script, except the stamped G2 interval of the adapter and the times / hashes.
import io, re, hashlib, sys
rep = io.open('g1b_out/g1b_report.md', encoding='utf-8').read().split('\n')
secs = {}; h2 = h3 = None; i = 0
def cur(): return secs.setdefault((h2, h3), {'bul': {}, 'tabs': []})
while i < len(rep):
    l = rep[i]
    if l.startswith('## '): h2, h3 = l[3:].strip(), None
    elif l.startswith('### '): h3 = l[4:].strip()
    elif l.startswith('- ') and ': ' in l:
        k, v = l[2:].split(': ', 1); cur()['bul'][k.strip()] = v.strip()
    elif l.startswith('|') and i + 1 < len(rep) and rep[i + 1].startswith('|---'):
        cells = lambda x: [c.strip() for c in x.strip().strip('|').split('|')]
        hd = cells(l); rows = []; i += 2
        while i < len(rep) and rep[i].startswith('|'): rows.append(cells(rep[i])); i += 1
        cur()['tabs'].append((hd, rows)); continue
    i += 1
def tab(h2_, h3_, first): 
    t = [t for t in secs[(h2_, h3_)]['tabs'] if t[0][0] == first]; assert len(t) == 1, (h2_, h3_, first, len(t)); return t[0]
def wrows(h2_, h3_):
    hd, rows = tab(h2_, h3_, 'weight'); return {r[0]: dict(zip(hd, r)) for r in rows}
P1 = secs[('Primary result P1 (t = 0.6)', None)]['bul']; W = wrows('Primary result P1 (t = 0.6)', None)
VR06 = tab('Primary result P1 (t = 0.6)', None, 'VR value')[1][0]
P1n = secs[('P1n', None)]['bul']; R3 = secs[('R3_CHECK', None)]['bul']
FL = secs[('Flags', None)]['bul']; VA = secs[('Validity and clip counts', None)]['bul']; ME = secs[('Meta', None)]['bul']
def lev(t):
    hd, rows = tab('Per-level estimates', 't = ' + t, 'statistic'); return {(r[0], r[1]): dict(zip(hd, r)) for r in rows}
L = {t: lev(t) for t in ('0.8', '0.6', '0.4')}; NT = lev('x') if False else None
hd, rows = tab('Per-level estimates', 'Not tied to one level', 'statistic'); NT = {(r[0], r[1]): dict(zip(hd, r)) for r in rows}
def v(t, s, w='-'): return L[t][(s, w)]['value']
def ci(t, s, w='-'): return L[t][(s, w)]['95 % interval']
def vc(t, s, w='-'): return v(t, s, w) + ' ' + ci(t, s, w)
SEC = {t: (secs[('Secondary comparisons', 't = ' + t)]['bul'], wrows('Secondary comparisons', 't = ' + t)) for t in ('0.8', '0.6', '0.4')}
P2c = [t for t in secs[('P2 comparisons', None)]['tabs'] if t[0][:2] == ['level', 'comparison']]; assert len(P2c) == 1; P2c = P2c[0][1]; P2b = secs[('P2 comparisons', None)]['bul']
assert P1['P1 label'] == 'WEIGHT_DEPENDENT' and P1n['P1n label'] == 'WEIGHT_DEPENDENT' and R3['R3_CHECK label'] == 'NOT_REJECTED'
assert P1['P1 suffix_reasons'] == '[]' and all(x == 'false' for k, x in FL.items() if k.startswith(('A1_', 'T3_', 'Q_NOT_MONOTONE ')))
assert VA['valid'] == 'true' and VA['C1 pass'] == 'true' and VA['C2 pass'] == 'true'
import json
RJ = json.load(open('g1b_out/g1b_result.json')); PJ = RJ['P1']; SH = PJ['adapter_share_above_t']; SE = PJ['se_G2']
zw = {w: (PJ['weights'][w]['Q'] - SH) / (PJ['weights'][w]['sd_boot'] + SE) for w in ('lin', 'exp', 'om4')}
znw = {w: (PJ['weights'][w]['Qn'] - SH) / (PJ['weights'][w]['Qn_sd_boot'] + SE) for w in ('lin', 'exp', 'om4')}
for w in ('lin', 'exp', 'om4'):
    zz = (PJ['weights'][w]['Q'] - SH) / (PJ['weights'][w]['sd_boot'] ** 2 + SE ** 2) ** 0.5; assert abs(zz - PJ['weights'][w]['z']) < 1e-9, (w, zz)
assert all(abs(x) < 1.96 for x in zw.values()) and znw['lin'] < -1.96 and znw['om4'] < -1.96 and abs(znw['exp']) < 1.96
res_sha = hashlib.sha256(open('g1b_out/g1b_result.json', 'rb').read()).hexdigest()
rep_sha = hashlib.sha256(open('g1b_out/g1b_report.md', 'rb').read()).hexdigest()
f = lambda x: float(x)
gap_lin = '%.3f' % (f(P1['P1 adapter_share_above_t']) - f(W['lin']['Qn'])); gap_om4 = '%.3f' % (f(P1['P1 adapter_share_above_t']) - f(W['om4']['Qn']))
lmin_w = min(('lin', 'exp', 'om4'), key=lambda w: f(W[w]['Q 95 % interval'].strip('[]').split(',')[0]))
assert '%.4f' % f(W[lmin_w]['Q 95 % interval'].strip('[]').split(',')[0]) == P1['P1 L_min']
up = [r for r in P2c if r[1] == 'upper']; lo = [r for r in P2c if r[1] == 'lower_reward']; loo = [r for r in P2c if r[1] == 'lower_om4_reward']
assert len(up) == 12 and all(r[4] == 'NOT_REJECTED' for r in up) and len(lo) == 4 and all(r[4] == 'OPEN' for r in lo) and len(loo) == 2 and all(r[4] == 'RESPECTED' for r in loo)
RJ0 = __import__('json').load(open('g1b_out/g1b_result.json')); r2tr_o_lo = RJ0['estimates']['R2_tr_o|0.6']['ci95'][0]
margins = {k: r2tr_o_lo - RJ0['constants']['r2_lower_om4'][k]['0.6'] for k in ('L_direct_om', 'L_low_om')}
vr_ci = RJ0['P1']['VR']['ci95']; vr_half = (vr_ci[1] - vr_ci[0]) / 2
wname = {'lin': 'lin(線性)', 'exp': 'exp(指數,η* = 2.3050)', 'om4': 'om4(NFT 的選擇函數 ω₄)', 'eqp': 'eqp(lin,各 prompt 等權;只作敏感度,不進規則)'}
o = []
A = o.append
A('# G1b 正式結果(2026-12-25)')
A('')
A('**結論:主要判定 P1 = WEIGHT_DEPENDENT(沒有後綴),次要判定 P1n = WEIGHT_DEPENDENT,R3 檢查 = NOT_REJECTED。依登記的規則,這個結果沒有方向性的判讀:三種權重在這個樣本數下不一致,G1b 分不出「Base 模型本來就在高噪音段決定 reward」(BASE)與「adapter 比『依 reward 重新加權』更早把增益做出來」(METHOD);這兩種讀法並不互斥。** '
  f'可以報告的是 Base 模型的量測:從 t = 0.6 重生後,prompt 內 reward 與原本的相關是 {vc("0.6", "rho_r")};若 A1 成立,去噪一致的「依 reward 重新加權」在 t > 0.6 產生的增益份額,三種權重分別是 lin {W["lin"]["Q"]} {W["lin"]["Q 95 % interval"]}、om4 {W["om4"]["Q"]} {W["om4"]["Q 95 % interval"]}、exp {W["exp"]["Q"]} {W["exp"]["Q 95 % interval"]},區間下界最小是 L_min = {P1["P1 L_min"]};adapter 的實測(G2)是 0.9614 [0.9499, 0.9715]。')
A('')
A(f'- 來源:`g1b_out/g1b_result.json`,sha256 `{res_sha}`;叢集工作 2711;腳本 `g1b_analyze.py` sha256 `{ME["sha256 script"]}`(與蓋章值相同);輸入 `g1b_per_clip.csv` sha256 `{ME["sha256 g1b"]}`(與生成端事後回報的值相同);pool sha256 `{ME["sha256 pool"]}`;bootstrap {ME["bootstrap resamples"]} 次、seed {ME["seed"]}(都是預設值)。')
A('- 時間順序(UTC,12/24):登記檔、分析腳本、測試、欄位對照蓋章 16:55:29(當時叢集的 ext/ 下沒有名稱含 G1B 的資料夾)→ 生成 17:27:22–17:52:20(960 首,只用 Base;生成端回報 0 首靜音、0 首失敗)→ 蓋章後註記一 17:49:05(生成進行中)→ 註記二 17:56:07(生成已結束、分析尚未執行,這邊沒有讀過任何一筆分數)→ 正式分析 17:57:51,只跑一次,事後檢查 POSTCHECK PASS → 結果檔蓋章 18:00:30。')
A(f'- 下面的數字全部由 `math/g1b_render.py` 從結果檔產生 `g1b_out/g1b_report.md`(sha256 `{rep_sha}`),再以程式帶入本檔,沒有手抄;例外是 adapter 份額的區間(G2 的蓋章值)、上面的時間與雜湊值、引自登記檔的百分比與門檻、引自重算報告的數字,以及事後另算的差值與最壞情況 z(由同一支程式從結果檔的完整精度算出)。區間是 prompt bootstrap 的 95 % 百分位區間(48 個 prompt);z 的分母含 adapter 份額的標準誤。')
A('- 判讀規則在 `math/G1B_PREREG.md` 第 6–7 節;蓋章後、分析前追加的限制在 `math/G1B_POSTSTAMP_NOTES.md` 與 `math/G1B_POSTSTAMP_NOTES_2.md`(只讓解讀變弱,沒有改任何規則)。')
A('')
A('## 1. 設計(一段話)')
A('')
A('48 個 prompt,各 4 個新的 Base 樣本(主幹);每個主幹在 t ∈ {0.8, 0.6, 0.4} 各加噪一次,再用 Base 的 50 步 ODE 從該噪音層級重生一次(576 首);t = 0.6 另對每個 prompt 的 2 個主幹各做 2 條隨機(SDE)分支(192 首);加上 192 首主幹共 960 首。沒有用任何訓練過的 checkpoint,也沒有用 test100。核心是重生恆等式(`theory.tex` 推論 4.13):若 Base 是自己輸出分布的精確 flow 模型(A1),「依權重 w(r) 重新加權、並且去噪一致」的模型在高閘門 t 之上產生的 reward 增益份額,等於 Cov(r(x₀′), w(r(x₀))) / Cov(r(x₀), w(r(x₀))),其中 x₀′ 是從 x_t 重生的樣本。Q_r 是這個比值的估計;Qn_r = Q_r / √VR 是除掉重生前後變異數比 VR 的版本(A1 下 VR = 1,Qn_r 的抽樣誤差較小)。這個恆等式只對「實際套用的權重」精確,而 adapter 實際套用的權重未知,所以登記了三種候選權重。')
A('')
A(f'## 2. 主要判定 P1(t = 0.6;對照 G2 的 high06 份額 {P1["P1 adapter_share_above_t"]},標準誤 {P1["P1 se_G2"]})')
A('')
A('| 權重 | Q_r(0.6) | 95 % 區間 | bootstrap sd | z | Qn_r(0.6) | 95 % 區間 | bootstrap sd | zn |')
A('|---|---|---|---|---|---|---|---|---|')
for w in ('lin', 'exp', 'om4', 'eqp'):
    r = W[w]; A(f'| {wname[w]} | {r["Q"]} | {r["Q 95 % interval"]} | {r["Q boot sd"]} | {r["z"]} | {r["Qn"]} | {r["Qn 95 % interval"]} | {r["Qn boot sd"]} | {r["zn"]} |')
A('')
A(f'- VR(0.6) = {VR06[0]} {VR06[1]}(區間含 1);A1 旗標沒有舉起;三個標籤都沒有 `_A1FLAG` 後綴。L_min = {P1["P1 L_min"]}(來自 {lmin_w})。')
A(f'- 規則:三個決策權重(lin、exp、om4)的 z 都 < −1.96 → ADAPTER_ABOVE_SELECTION;都 > 1.96 → ADAPTER_BELOW_SELECTION;都在 ±1.96 之內 → SELECTION_CONSISTENT;其餘 → WEIGHT_DEPENDENT。實際 z = ({W["lin"]["z"]}, {W["exp"]["z"]}, {W["om4"]["z"]}):om4 剛越過 −1.96,另外兩個在界內,所以是 WEIGHT_DEPENDENT。')
A(f'- P1n(次要,以 A1 的變異數部分成立為條件):zn = ({W["lin"]["zn"]}, {W["exp"]["zn"]}, {W["om4"]["zn"]})。lin 與 om4 顯著低於 adapter(差 {gap_lin} 與 {gap_om4}),exp 不是(區間很寬),所以也是 WEIGHT_DEPENDENT。')
A(f'- 這個標籤是邊界情況(事後的敏感度說明,不改變登記的標籤):z_om4 = {W["om4"]["z"]} 只比門檻 −1.96 多出一點。若把兩個標準誤改用登記檔限制 2 的最壞情況(直接相加,而不是平方和開根號),三個 z 變成 {zw["lin"]:.2f}、{zw["exp"]:.2f}、{zw["om4"]:.2f},都在界內,標籤會是 SELECTION_CONSISTENT;zn 則是 {znw["lin"]:.2f}、{znw["exp"]:.2f}、{znw["om4"]:.2f},P1n 仍是 WEIGHT_DEPENDENT。另一位審查者用自己的實作換了 40 個 bootstrap seed 重算:z_om4 落在 −2.006 到 −1.959 之間,其中 2 次會得到 SELECTION_CONSISTENT;P1n 在 40 次裡都不變(`reviews/REVIEW_G1B_R8_recompute.md`)。兩種標籤都沒有方向性的判讀。')
A('- 登記的讀法(第 7 節):WEIGHT_DEPENDENT = 沒有方向性的判讀,三種權重在這個樣本數下不一致。這個標籤本身也**不表示**三種權重的份額真的不同:在審查者的模擬裡,adapter 是精確的 tilt 時仍有 9–23 % 的稽核得到這個標籤。非方向性的 P1n 讀法相同。')
A(f'- R3 檢查:登記的預期是 Q_r(0.6; om4) 不高於 adapter 的份額(z_om4 > 1.96 不該出現)。實際 z_om4 = {W["om4"]["z"]} → NOT_REJECTED。這只是「沒有被否定」,不是支持;而且註記一指出這個預期還需要三個原先沒列的前提。')
A('')
A('## 3. 量測(登記檔:不論標籤,都當作 Base 模型的量測報告)')
A('')
A('| t | 權重 | Q_r(t) | 95 % 區間 | Qn_r(t) | 95 % 區間 |')
A('|---|---|---|---|---|---|')
for t in ('0.8', '0.6', '0.4'):
    for w in ('lin', 'exp', 'om4', 'eqp'):
        A(f'| {t} | {w} | {v(t, "Q_r", w)} | {ci(t, "Q_r", w)} | {v(t, "Qn_r", w)} | {ci(t, "Qn_r", w)} |')
A('')
A('| t | ρ_r(t) = corr(r(x₀′), r(x₀)) | 95 % 區間 | R2_lo(t) = ρ_r² 的估計(R²_r 的下界) | 95 % 區間 | VR(t) | 95 % 區間 |')
A('|---|---|---|---|---|---|---|')
for t in ('0.8', '0.6', '0.4'):
    A(f'| {t} | {v(t, "rho_r")} | {ci(t, "rho_r")} | {v(t, "R2_lo")} | {ci(t, "R2_lo")} | {v(t, "VR")} | {ci(t, "VR")} |')
A('')
A('t = 0.6 的 R²(x_t 已決定的 reward 變異比例)的估計(前三種用於 P2 規則)。R2_tr 不需要對分支取樣器作任何假設,估計的是真實 R² 的下界;R2_br 需要分支的條件變異正確;R2_ex(登記的主要報告值)兩者都需要:')
A('')
A('| 統計量 | reward | 95 % 區間 | om4 reward | 95 % 區間 |')
A('|---|---|---|---|---|')
for s in ('R2_ex', 'R2_tr', 'R2_br', 'R2_cov'):
    A(f'| {s} | {v("0.6", s + "_r")} | {ci("0.6", s + "_r")} | {v("0.6", s + "_o")} | {ci("0.6", s + "_o")} |')
A('')
A('R2_cov(主幹與分支平均的共變異比,也是登記檔第 4 節定義的 R² 統計量)的點估計大於 1,而 R² 不可能大於 1;區間很寬,只說明它在這個樣本數下不精確。登記檔第 6 節的 P2 規則只用前三種,這裡一併揭露。')
A('')
A(f'相鄰層級的差(非負 = 份額隨 t 遞減,符合預期;沒有舉 Q_NOT_MONOTONE):DQ_hi = Q_r(0.4) − Q_r(0.6):lin {NT[("DQ_hi","lin")]["value"]} {NT[("DQ_hi","lin")]["95 % interval"]}、exp {NT[("DQ_hi","exp")]["value"]} {NT[("DQ_hi","exp")]["95 % interval"]}、om4 {NT[("DQ_hi","om4")]["value"]} {NT[("DQ_hi","om4")]["95 % interval"]};DQ_lo = Q_r(0.6) − Q_r(0.8):lin {NT[("DQ_lo","lin")]["value"]} {NT[("DQ_lo","lin")]["95 % interval"]}、exp {NT[("DQ_lo","exp")]["value"]} {NT[("DQ_lo","exp")]["95 % interval"]}、om4 {NT[("DQ_lo","om4")]["value"]} {NT[("DQ_lo","om4")]["95 % interval"]}。')
A('')
A('這些量測說的事(描述,不是對 BASE / METHOD 的判定):')
A('')
A(f'1. **在 Base 裡,t = 0.6 的狀態已經能預測大部分 prompt 內的 reward 變異(這是描述,不是對兩種讀法的檢定)。** 從 t = 0.6 重生,reward 的相關仍有 {v("0.6", "rho_r")};R² 的前三種估計在 {v("0.6", "R2_tr_r")}–{v("0.6", "R2_br_r")} 之間(R2_cov 不精確,見上表)。t = 0.8 時 ρ_r = {v("0.8", "rho_r")}(R² 的下界 {v("0.8", "R2_lo")}),t = 0.4 時 ρ_r = {v("0.4", "rho_r")}(下界 {v("0.4", "R2_lo")})。')
A(f'2. **若 A1 成立,去噪一致的「依 reward 重新加權」(三種候選權重)會把大部分增益放在 t > 0.6。** 三種權重在 t = 0.6 的份額區間下界都不低於 L_min = {P1["P1 L_min"]}。登記檔只在標籤是 SELECTION_CONSISTENT 時規定引用「在 A1 下,三種重新加權各自至少有 L_min 的增益產生在 t > 0.6」這句;這次標籤不同,所以這裡只把它當量測數字:若 A1 成立,對這三種權重,去噪一致的重新加權會把大部分 reward 增益放在 t > 0.6(三個 95 % 區間下界中最小的是 {P1["P1 L_min"]})。三個單邊敘述的名目聯合水準至少 92.5 %,48 個 prompt 的百分位區間在高斯模擬中的涵蓋率略低(約 92–94 %),其中 exp 的下界最不可靠(它的 bootstrap sd 偏小約 15 %)。因此,在 A1 與這三種候選權重的前提下,即使換成去噪一致的「依 reward 重新加權」,大部分增益也會落在 t > 0.6;所以「增益集中在高噪音段」本身分不出兩種讀法,這也不表示 adapter 的集中就是由選擇造成的(這一句是事後的描述,不是登記的判讀)。')
A(f'3. **adapter 是否比選擇更集中,這次沒有答案。** 校正變異數後,lin 與 om4 的份額({W["lin"]["Qn"]}、{W["om4"]["Qn"]})比 adapter 的 0.9614 低 {gap_lin} 與 {gap_om4}(zn = {W["lin"]["zn"]}、{W["om4"]["zn"]};eqp {W["eqp"]["zn"]}),exp 的份額({W["exp"]["Qn"]},區間 {W["exp"]["Qn 95 % interval"]},很寬)與 adapter 的差別則不顯著(zn = {W["exp"]["zn"]})。未校正時三個 z 是 {W["lin"]["z"]}、{W["exp"]["z"]}、{W["om4"]["z"]}。登記規則要求三種權重一致才下方向性的結論,所以這只是數字,不是結論;即使將來得到「高於」,註記一、二也已寫明那不等於「adapter 把樣本提早推走」(低噪音段改得比較少、權重或 prompt 強度分布不同、A1 的失效沒被旗標抓到,都可能給出同樣的結果)。')
A('')
A('## 4. 次要比較(假設一階可加;登記檔:只報告,不作 BASE / METHOD 的判讀)')
A('')
A('對照值是 adapter 在 t 之上的份額 = 1 − 低閘門的份額(G2)。')
A('')
A('| t | adapter 在 t 之上的份額 | 標準誤 | P1 規則的標籤 | P1n 規則的標籤 | z(lin, exp, om4) | zn(lin, exp, om4) |')
A('|---|---|---|---|---|---|---|')
for t in ('0.8', '0.6', '0.4'):
    b, w_ = SEC[t]
    A(f'| {t} | {b["t = " + t + " adapter_share_above_t"]} | {b["t = " + t + " se_G2"]} | {b["P1 rule label"]} | {b["P1n rule label"]} | {w_["lin"]["z"]}, {w_["exp"]["z"]}, {w_["om4"]["z"]} | {w_["lin"]["zn"]}, {w_["exp"]["zn"]}, {w_["om4"]["zn"]} |')
A('')
A('六個標籤都沒有後綴。t = 0.6 這一列用的是低閘門(1 − low06),與第 2 節用高閘門(high06)的主要判定是兩個不同的對照值。')
A('')
A('## 5. P2:R² 與界的比較(每個比較檢定的是一組假設的合取,不是單一假設)')
A('')
A('| t | 比較 | 界 | 值 | 標籤 |')
A('|---|---|---|---|---|')
kind = {'upper': '上界', 'lower_reward': 'reward 的下界', 'lower_om4_reward': 'om4 reward 的下界'}
for r in P2c: A(f'| {r[0]} | {kind[r[1]]} | {r[2]} | {r[3]} | {r[4]} |')
A('')
A(f'- 12 個上界比較全部 NOT_REJECTED;reward 的 4 個下界比較全部 OPEN;om4 reward 的 2 個下界比較 RESPECTED;T4 = {v("0.6", "T4")} {ci("0.6", "T4")} → {P2b["T4 0.6"]};T3 = {v("0.6", "T3")} {ci("0.6", "T3")}(沒有舉 T3_VIOLATED)。')
A(f'- 依登記:RESPECTED、NOT_REJECTED、OPEN 都不對那組假設下結論。另依限制 14:om4 reward 的 R2_tr 區間下界 {L["0.6"][("R2_tr_o","-")]["95 % interval"].strip("[]").split(",")[0]} 與 L_direct_om 只差 {margins["L_direct_om"]:.4f}(小於 0.02),而 om4 的 R² 統計量在測試的模擬中有約 +0.02 的偏差,所以這個 RESPECTED 要帶著這個但書;與 L_low_om 差 {margins["L_low_om"]:.4f}。')
A('')
A('## 6. 有效性與 A1 的檢查')
A('')
A(f'- C1(新主幹與 pool 相似):標準化平均偏差 {VA["C1 mean_std_dev"]}(門檻 0.35)、變異數比 {VA["C1 variance_ratio"]}(容許 0.55–1.60)→ 通過。C2(完整性):三個層級各 192/192 個 cell、SDE 96/96 → 通過。960 列,沒有缺漏、靜音或不可用的片段。')
A('- 旗標全部沒有舉起:A1_ODE(0.8 / 0.6 / 0.4)、A1_SDE、T3_VIOLATED、Q_NOT_MONOTONE(lin / exp / om4);旗標所需的區間沒有缺(描述性的 K_lo(0.4) 是 UNSTABLE,沒有區間)。登記檔提醒:沒舉旗只是弱證據,A1 只從重生後 reward 的平均與變異數檢查,耦合上的失效看不到。')
A('')
A('| t | d_ode(重生後 reward 的平均變化,單位:prompt 內標準差) | 95 % 區間 | 重生後頻譜重心的平均變化(Hz) | 95 % 區間 |')
A('|---|---|---|---|---|')
for t in ('0.8', '0.6', '0.4'):
    A(f'| {t} | {v(t, "d_ode")} | {ci(t, "d_ode")} | {v(t, "d_ode_centroid_hz")} | {ci(t, "d_ode_centroid_hz")} |')
A('')
A(f'- t = 0.8 的兩個區間都不含 0:從 t = 0.8 重生的片段 reward 略低、略暗。幅度沒有到舉旗門檻(|d_ode| > 0.25),但這是 A1 在 t = 0.8 的輕微偏離,t = 0.8 的次要比較要帶著這一點看。t = 0.6 與 0.4 的區間都含 0。')
A(f'- SDE 分支(t = 0.6,reward):d_sde = {vc("0.6", "d_sde_r")}(分支平均減主幹)、TVR = {vc("0.6", "TVR_r")}(分支輸出的總變異數相對於 pool)、D = {vc("0.6", "D_r")}(主幹離分支平均的距離,相對於分支彼此的距離;大於 1 表示分支的條件變異偏小或條件平均有誤差)。TVR 與 D 的點估計都高於容許帶的上端 1.25,但區間沒有整個落在 [0.80, 1.25] 之外,所以沒有舉 A1_SDE;分支取樣器的校準只能說「沒有被否定」,三個 R² 估計中以 R2_tr 最不依賴它。')
A('- 頻譜重心的份額:四個值都標 NOT_INTERPRETED(登記檔:這個樣本數下無法識別),不判讀。')
A('')
A('## 7. 能說與不能說的')
A('')
A('能說(量測):')
A('')
A('1. Base 模型在 t = 0.6 已經決定大部分 prompt 內的 M3 變異(第 3 節第 1 點;這是量測,不是對 BASE / METHOD 的判定)。')
A(f'2. 若 A1 成立,對三種候選權重,去噪一致的「依 reward 重新加權」在 t > 0.6 產生的增益份額是 {W["om4"]["Q"]}–{W["exp"]["Q"]},區間下界不低於 {P1["P1 L_min"]}。事後描述(不是登記的判讀;登記檔只在 SELECTION_CONSISTENT 下規定引用 L_min 那句):在這些條件下,「reward 增益集中在高噪音段」這個現象本身分不出 BASE 與 METHOD,也不支持其中任何一個。')
A('')
A('不能說:')
A('')
A('1. 不能說 adapter 比「依 reward 選擇」更早下手(METHOD):P1 沒有方向性的標籤。')
A('2. 不能說 adapter 與選擇一致:主要判定沒有得到那個標籤(SELECTION_CONSISTENT;它只出現在 t = 0.6 與 0.4 的次要比較);即使得到,登記的讀法也只是「這個樣本數下分不出來」。')
A('3. 不能說三種權重的份額彼此不同:WEIGHT_DEPENDENT 本身不代表這件事。')
A('4. R3 的 NOT_REJECTED 不是對理論的支持。')
A('5. P1n、次要比較與 P2 的比較沒有多重比較控制,也沒有聯合水準;只有 P1 是主要判定。')
A('')
A('限制(登記檔第 9 節與兩份註記,隨結果重述):')
A('')
A('1. adapter 的閘門值只來自一個 checkpoint(control,seed 42),不含訓練 seed 的變異。')
A('2. 稽核的 48 個 prompt 是 G2 那 100 個 prompt 的子集;兩個標準誤當作獨立合併,只有在兩個估計的 prompt 層級共變異不為負時才保守,而這一點未知。')
A(f'3. A1 只檢查重生後 reward 與重心的平均、變異數;耦合上的失效看不到。VR(0.6) 本身只準到約 ±0.08(登記檔的預估;實際區間是 {VR06[1]},約 ±{vr_half:.2f}),所以這個大小的收縮或擴張不能排除。')
A('4. 恆等式只對 adapter 實際套用的權重精確;三種權重是候選,不是窮舉。')
A('5. 合併比值假設 adapter 的強度在各 prompt 間的分布與合併比值相同;沒有用 G2 的逐 prompt 增益。')
A('6. 低閘門的比較用一階可加性,而可加性只在一個切點量過。')
A('7. 網路收到的時間值是四捨五入到 bfloat16 的(既有行為,與 G2 相同)。')
A('8. 只有 M3、10 秒片段、48 個 prompt、prompt 內統計量;沒有用 test100。')
A('9. 沒有評估任何訓練過的 checkpoint;adapter 的加權方式是推論的,不是量到的。')
A('10. 靜音片段會被排除(這次是 0 首)。')
A('11. 重心的份額在這個樣本數下無法識別。')
A('12. 檢定力有限:登記的模擬裡,真實份額 0.90 時得到「高於」(無旗標)的機率只有 15 %(校正變異數的規則 38 %);在很大範圍的真實值下,預期的標籤都是 SELECTION_CONSISTENT。')
A('13. 旗標很粗:沒舉 A1_ODE 或 A1_SDE 只是弱證據。')
A('14. om4 reward 的 R² 統計量有約 +0.02 的正偏差(見第 5 節)。')
A('15. 註記一:R3 的預期除了登記的 (i)–(v) 之外,還需要 (H2)、t 的訓練密度不反轉權重的遞增、adapter 的強度在各 prompt 間的分布與合併比值相同;動差條件與 ρ_r² ≤ R²_r 各需要一個原先沒寫的條件。註記二:「高於」的解釋不只兩種;恆等式是在「E[|f(x₀′)| w(r(x₀))] 與 E|f| 有限」的假設下使用,手上片段的分數有界,不能證明母體的動差有限。')
A('')
A('## 8. 驗收紀錄')
A('')
A('- **獨立核對**(全新審查者;看了結果檔、登記檔、兩份註記、蓋章檔與 log、G2 結果檔、數學稿的結果段落與本檔,不看產生本檔的程式):標籤與主要數字全部正確。本檔與數學稿結果段落合計,249 個表格數字 0 個不符;188 個內文小數 1 個末位不符(0.0136 應為 0.0137,已改);P1、P1n、R3 檢查、6 個次要標籤、19 個 P2 標籤、8 個旗標與 C1、C2 都照登記檔的文字重算,全部相符。第一次的結論是 FAIL(0 個嚴重、5 個主要、18 個次要):主要問題是三處判讀(一句把 adapter 的集中歸因給「選擇」、一個標題沒寫 A1 與權重的條件、一句沒標事後)、一個末位數、R2_cov 沒有揭露;另有 18 處措辭(含數學稿結果段落 3 處)。本版已全部照審查者給的替換文字修改;覆核:RESOLVED(0、0、7)——原 23 項全部處理;剩下 7 處是新寫的文字的措辭,已照審查者的替換文字改完(這最後 7 處沒有再送審,只做了字串比對)。第二次核對 255 個表格數字、211 個內文小數,全部相符。報告:`reviews/REVIEW_G1B_RESULT.md`。')
A('- **獨立重算**(第六輪的審查者,用自己寫的實作,不引用分析腳本):在真實資料上重現結果檔的全部數字與標籤。118 個點估計相差不超過 2e-12、234 個區間端點 1e-12、117 個 bootstrap sd 1e-9、32 個 z / zn 7e-12;39 個標籤、旗標與有效性項目沒有任何不同。bootstrap 的抽樣寫法取自腳本的一行(登記檔的文字沒有規定抽法);改用審查者自己的抽法時,點估計完全相同,區間端點相差在 0.13 個 bootstrap sd 以內,標籤全部相同。輸入檢查:960 列、48 × 4 個主幹、三個層級各 192 首、SDE 192 首、0 首靜音、seed 不重複。報告:`reviews/REVIEW_G1B_R8_recompute.md`。')
A('- **沒有驗證的:** 生成的起訖時間與「0 首失敗」只有生成端的回報;蓋章時間是檔案自述,沒有外部時間戳;「分析前沒有讀過任何分數」「只跑一次」只有自述與一份 log;音檔與評分本身、G2 的常數只核對了與 G2 結果檔相符,沒有從原始資料重算;pool 的 seed 清單只做了間接比對。')
txt = '\n'.join(o) + '\n'
io.open('RESULTS_G1B.md', 'w', encoding='utf-8', newline='\n').write(txt)
print('written RESULTS_G1B.md', len(o), 'lines; result sha256', res_sha[:16], 'report sha256', rep_sha[:16], '| L_min weight', lmin_w, '| margins', {k: round(x, 4) for k, x in margins.items()})
