"""Derived: FAD cost per unit M3 gain (dFAD/dM3) on D100 for EVERY row of master_vs_base.csv with point dM3 > 0
(all 1.5 Base arms; point estimates vs same-card Base). No hand-picking: the full filter is dM3 > 0."""
import csv,re
rows=list(csv.DictReader(open('report_latest/tables/master_vs_base.csv',encoding='utf8')))
def pt(s):
    m=re.match(r'\s*([+-]?[0-9.]+)',s or ''); return float(m.group(1)) if m else None
print('| key | 方法 | card | seed | ΔM3 | ΔFAD [95% CI] | ΔCLAP | ΔFAD/ΔM3 | GQ |'); print('|---|---|---|---|---|---|---|---|---|')
n=0
for r in rows:
    m,f,c=pt(r['dM3_95CI']),pt(r['dFAD_95CI']),pt(r['dCLAP_95CI'])
    if m is None or f is None or m<=0: continue
    meth='DDPO' if 'ddpo' in r['key'] else ('Rubric/official' if r['key'] in ('rubric_like','official_like') else 'NFT')
    print(f"| {r['key']} | {meth} | {r['card']} | {r['seed']} | {m:+.3f} | {r['dFAD_95CI']} | {c:+.4f} | {f/m:+.2f} | {r['GQ']} |"); n+=1
print(f"\n(共 {n} 臂;篩選條件只有 ΔM3 點估計 > 0)")
