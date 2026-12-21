"""Merge section row files into ALL_EXPERIMENTS.csv (SCHEMA.md columns + status_detail + human_valid_n).
Checks header equality and exp_id uniqueness; duplicate exp_ids across files are made unique with the report-table key.
Post-merge normalisation (all listed here, nothing silent):
  1. status -> enum (DONE/FAILED/PENDING/NOT_RUN/RETRACTED); the parenthetical goes to status_detail.
  2. eval_set short names 'test100' / 'val20' -> the long names used by the other rows.
  3. NOT_RUN matched-LR replications (P2_LR_*): lr / ref_coef parsed from the id (the item never resolved a config).
  4. P2X_REG_ddpo_mse/wmse: ref_type is the velocity-MSE penalty, not KL.
  5. E4_A3_NFT_test100: note that its delta CI is from the Expr4 formal bootstrap (Phase 3 table05 re-bootstrap differs).
  6. human_valid_n: blind-listening valid n per model row (questionnaire rows: their eval_n)."""
import csv,collections,sys,re
files=['sections/rows_early.csv','sections/rows_study10s_expr4.csv','sections/rows_phase23.csv','sections/rows_human.csv']
hdr=None; rows=[]
for f in files:
    r=list(csv.reader(open(f,encoding='utf8')))
    if hdr is None: hdr=r[0]
    assert r[0]==hdr, (f, [ (a,b) for a,b in zip(r[0],hdr) if a!=b])
    for x in r[1:]: rows.append((f,x))
ids0=collections.Counter(x[0] for f,x in rows)
H={k:i for i,k in enumerate(hdr)}
for f,x in rows:
    if ids0[x[0]]>1:
        m=re.search(r'\(key ([^)]+)\)',x[H['source_path']])
        if m: x[0]=x[0]+'#'+m.group(1)
ids=collections.Counter(x[0] for f,x in rows)
d=[k for k,v in ids.items() if v>1]
print('rows',len(rows),'dup exp_id',len(d))
for k in d[:30]: print('  DUP',k,[f for f,x in rows if x[0]==k])
ENUM={'DONE','FAILED','PENDING','NOT_RUN','RETRACTED'}
LONG={'test100':'test100 (Expr4 locked TEST, formal_test seeds)','val20':'val20 (VAL prompts; FAD/KL on 19)'}
E4HUM='0 可推論(blind20 12/16:0 份有效;web3:0 人完成;pair1 S1:1 人、每對 4 題;pick1:1 人完成、未分析)'
def human_n(x):
    i,ph=x[H['exp_id']],x[H['phase']]
    if ph=='P7_HUMAN': return x[H['eval_n']]
    if re.match(r'(E4_A[013]_|P3_B[012]_)',i): return E4HUM
    if i.startswith('P3_B3_'): return '0(pair1 S2 已部署、無作答)'
    if i=='P3_R1_s42_ema_u50': return 'pick2 收集中(未分析)'
    if i.startswith('P2_RUB_approx_ws2_s42'): return '0 可推論(pair1 S4 無作答;pick1 1 人完成、未分析)'
    if i in ('P2_V1_nft_formal_s42','P2_V1_nft_strong_s42','P2_V1_base_evd'): return '0(pair1 S3 已部署、無作答)'
    if ph=='P0_RM': return 'n/a'
    return '0(未納入盲聽)'
out_rows=[]
for f,x in rows:
    st=x[H['status']].strip(); tok=st.split(' ')[0]
    assert tok in ENUM, (x[0],st)
    detail=st[len(tok):].strip()
    if detail.startswith('(') and detail.endswith(')'): detail=detail[1:-1].strip()
    x[H['status']]=tok
    if x[H['eval_set']] in LONG: x[H['eval_set']]=LONG[x[H['eval_set']]]
    m=re.match(r'P2_LR_(ddpo|nft)_lr(\w+?)_(?:(weak|strong)_)?s\d+$',x[0])
    if m and not x[H['lr']]:
        x[H['lr']]=m.group(2).replace('e','e-') if 'e-' not in m.group(2) else m.group(2)
        x[H['ref_coef']]='0.04' if m.group(1)=='ddpo' else ('1' if m.group(3)=='strong' else '1e-4')
    if re.match(r'P2X_REG_ddpo_w?mse_',x[0]): x[H['ref_type']]='velocity MSE penalty (DDPO, matched shape)'
    if x[0]=='E4_A3_NFT_test100':
        x[H['not_comparable_reason']]+='; same audio as Phase 3 B2 - delta CI here is the Expr4 formal bootstrap (Phase 3 table05 re-bootstrap: dFAD [+4.15,+7.07])'
    out_rows.append(x+[detail,human_n(x)])
hdr2=hdr+['status_detail','human_valid_n']
out=sys.argv[1] if len(sys.argv)>1 else 'ALL_EXPERIMENTS.csv'
with open(out,'w',encoding='utf8',newline='') as fh:
    w=csv.writer(fh); w.writerow(hdr2); w.writerows(out_rows)
print(dict(collections.Counter(x[1] for x in out_rows)))
print(dict(collections.Counter(x[H['status']] for x in out_rows)))
print('eval_set kinds',len(set(x[H['eval_set']] for x in out_rows)))
