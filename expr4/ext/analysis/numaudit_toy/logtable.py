import csv,json,glob,statistics as st,os
import os; E=os.environ.get('EXPR4_EXT', 'ext/').rstrip('/') + '/'
RUNS=[('NFT c1e-4 LR1e-4','s42','P2_Q4_modern_base_s42/run'),('NFT c1e-4 LR1e-4','s42 rep2','P2_VAR_nft_formal_s42_5090_rep2/run'),
('NFT c1e-4 LR1e-4','s42 rep3','P2_VAR_nft_formal_s42_5090_rep3/run'),('NFT c1e-4 LR1e-4','s42 R03','R03_nft_rep5090/runs/diffusion_nft'),
('NFT c1e-4 LR1e-4','s43','P2_Q4_high_weak_s43_u200/run'),('NFT c1e-4 LR1e-4','s44','P2_Q4_high_weak_s44_u200/run'),
('NFT c1 LR1e-4','s42','P2_Q4_modern_highstrong_s42/run'),('NFT c1 LR1e-4','s43','P2_Q4_high_strong_s43_u200/run'),('NFT c1 LR1e-4','s44','P2_Q4_high_strong_s44_u200/run'),
('NFT c1e-4 LR4e-5','s42','P2_Q4_modern_lowweak_s42/run'),('NFT c1e-4 LR4e-5','s43','P2_Q4_low_weak_s43_u200/run'),('NFT c1e-4 LR4e-5','s44','P2_Q4_low_weak_s44_u200/run'),
('NFT c1 LR4e-5','s42','P2_Q4_lr4e5_ref1/run'),('NFT c1 LR4e-5','s43','P2_Q4_low_strong_s43_u200/run'),('NFT c1 LR4e-5','s44','P2_Q4_low_strong_s44_u200/run'),
('DDPO b.04 LR6e-4','s42 R04','R04_ddpo_rep5090/runs/ddpo'),('DDPO b.04 LR3e-4','s42','P2_DDPO_lr3e4/run')]
bank={'s42 R03':0.0316,'s43':0.0234,'s44':0.0130}   # P2_B3_BANK_nft_* r200 bank mse_sde (NFT c1e-4 LR1e-4 only)
out=[]
for cell,seed,p in RUNS:
    f=E+p+'/training_log.csv'
    if not os.path.exists(f): out.append([cell,seed,'missing']+['']*9); continue
    rows=list(csv.DictReader(open(f,encoding='utf-8-sig')))
    d=[float(r['reference_deviation']) for r in rows]
    g=[float(r['grad_norm']) for r in rows]
    ma=lambda k: sum(d[-k:])/k
    first=lambda thr: next((i+1 for i,x in enumerate(d) if x>thr),'-')
    mx=max(d); am=d.index(mx)+1
    b=bank.get(seed,'') if cell=='NFT c1e-4 LR1e-4' else ''
    out.append([cell,seed,len(d),f'{d[-1]:.3g}',f'{ma(5):.3g}',f'{ma(20):.3g}',f'{st.median(d[100:200]):.3g}',f'{mx:.3g} (r{am})',first(6.06e-4),first(1e-2),f'{st.median(g[-50:]):.3g}',b])
hdr=['cell','seed','rounds','last','MA5_end','MA20_end','median_r101-200','max (round)','first>6.06e-4','first>1e-2','gradnorm_med_r151-200','bank_mse_sde_r200']
w=csv.writer(open('refdev_logtable.csv','w',newline='')); w.writerow(hdr); w.writerows(out)
print('| '+' | '.join(hdr)+' |'); print('|'+'---|'*len(hdr))
for r in out: print('| '+' | '.join(str(x) for x in r)+' |')
