"""Build ALL_EXPERIMENTS rows for Expr4 Phase 2 (D100 dev, report pipeline build 20261221T165104Z) and Phase 3 (test100/val20).
Inputs: report_latest/ (cluster report pipeline copy), cfg_all.json (resolved configs), ../../../final_project/research_data_20261221/phase3/tables/."""
import csv,json,glob,os,re
HERE=os.path.dirname(os.path.abspath(__file__))
COLS="exp_id,phase,date_utc,backbone,clip_seconds,reward_train,method,variant,seed,gpu,lora_rank,lora_alpha,lr,ref_type,ref_coef,group_size,prompts_per_update,optimizer_updates,total_rollouts,ema,sampler_steps,cfg,eval_set,eval_n,metric_primary_name,metric_primary_value,M3,CLAP,FAD,KL_PaSST,Audiobox_PQ,Audiobox_CE,Audiobox_CU,Audiobox_PC,other_metrics,delta_vs_base,ci95,verdict,status,comparable_group,not_comparable_reason,source_path".split(',')
RL=os.path.join(HERE,'report_latest'); T=os.path.join(RL,'tables')
SRC_RL='cluster:expr4_report_auto/out/20261221T165104Z'
cfg=json.load(open(os.path.join(HERE,'cfg_all.json')))
rec=json.load(open(os.path.join(RL,'RECEIPT.json')))
def rd(name): return list(csv.DictReader(open(os.path.join(T,name+'.csv'),encoding='utf8')))
absm={r['key']:r for r in rd('absolute_metrics')}
# collect delta/GQ rows by key from every table that has a key column
delta={}
for f in sorted(glob.glob(os.path.join(T,'*.csv'))):
    name=os.path.basename(f)[:-4]
    rows=list(csv.DictReader(open(f,encoding='utf8')))
    if not rows or 'key' not in rows[0]: continue
    for r in rows:
        k=r['key']
        if not k: continue
        def g(*cands):
            for c in cands:
                if r.get(c): return r[c]
            return ''
        d={'table':name,'state':r.get('state',''),
           'dM3':g('dM3_95CI','vsBase_dM3_95CI'),'dCLAP':g('dCLAP_95CI','vsBase_dCLAP_95CI'),'dFAD':g('dFAD_95CI','vsBase_dFAD_95CI'),'dKL':g('dKL_95CI','vsBase_dKL_95CI'),
           'dcent':g('dcentroid_Hz_95CI'),'GQ':g('GQ','GQ_vs_Base'),'arm_id':r.get('arm_id',''),'label':g('label','method','factor','role','knob_reverted_to_formal'),
           'card':r.get('card',''),'seed':r.get('seed',''),'rounds':r.get('rounds',''),'abs_FAD':r.get('abs_FAD',''),'abs_M3':r.get('abs_M3',''),'abs_CLAP':r.get('abs_CLAP','')}
        if k not in delta or (not delta[k]['dM3'] and d['dM3']): delta[k]=d
arms={a['key']:a for a in rec['arms_loaded']}
keys=list(dict.fromkeys(list(arms)+[k for k in delta]))
def method_of(cid,c,label,group):
    m=(c or {}).get('method') or ''
    L=(label+' '+group+' '+cid).lower()
    if 'base' == group or cid.endswith('base_evd') or 'base' in (label.lower().split()[:1]): pass
    if m=='ddpo' or 'ddpo' in L: return 'DDPO'
    if m=='diffusion_nft' or 'nft' in L or 'rubric' in L or 'ar-' in L or 'adaptive' in L: return 'DiffusionNFT'
    return m or ''
rows=[]
for k in keys:
    a=arms.get(k,{}); m=absm.get(k,{}); d=delta.get(k,{})
    if k not in arms and (not d.get('arm_id') or ',' in d.get('arm_id','') or d.get('state','').startswith('PENDING:')): continue
    cid=a.get('id') or d.get('arm_id') or ''
    c=cfg.get(cid,{}); o=(c.get('overrides') or {})
    label=m.get('label') or d.get('label') or k
    group=a.get('group','')
    is_base=group in('base','base_v1') or k in('base5090','base5070','v1base')
    model_filter=a.get('model','')
    meth='Base' if is_base else method_of(cid,c,label,group)
    if model_filter.startswith('nft'): meth='DiffusionNFT'
    if model_filter.startswith('ddpo'): meth='DDPO'
    backbone='ACE-Step v1 3.5B' if ('v1' in k.lower() or 'V1' in cid or (o.get('backend')=='acestep_v1')) else 'ACE-Step 1.5 Base'
    rounds=o.get('rounds') or (c.get('expected') or {}).get('rounds') or a.get('rounds') or d.get('rounds') or ''
    if is_base: rounds=0
    lr=o.get('learning_rate') or (c.get('lr_ddpo') if meth=='DDPO' else c.get('lr_nft') if meth=='DiffusionNFT' else '')
    if meth=='DDPO': ref_type='KL beta'; ref=o.get('kl_beta', c.get('kl_beta',''))
    elif meth=='DiffusionNFT':
        ref_type='NFT c_ref' + (' (adaptive '+o['adaptive_reference'].get('controller','')+')' if isinstance(o.get('adaptive_reference'),dict) else '')
        ref=o.get('nft.reference_coefficient', c.get('c_ref',''))
        if isinstance(o.get('adaptive_reference'),dict): ref=f"c0={o['adaptive_reference'].get('c0')} delta={o['adaptive_reference'].get('delta')}"
    else: ref_type=ref=''
    gs=o.get('group_size', c.get('group_size','')); ppr=o.get('prompts_per_round', c.get('prompts_per_round',''))
    tot=(c.get('expected') or {}).get('generated_samples') or (int(rounds)*int(gs or 0)*int(ppr or 0) if (rounds and gs and ppr) else '')
    if is_base: tot=0
    variant='; '.join(f'{kk}={json.dumps(vv)}' for kk,vv in o.items() if kk!='seed') or ('formal recipe' if not is_base else 'initial LoRA B=0')
    seed=o.get('seed') or a.get('seed') or d.get('seed') or ''
    card=a.get('card') or d.get('card') or m.get('card') or ''
    st=d.get('state') or ('PASS' if k in arms else '')
    if st in('PASS','OK') or m: status='DONE'
    elif st.startswith('GATED') or 'NOT_QUALIFIED' in st: status='NOT_RUN (scientific gate NOT_QUALIFIED)'
    else: status='PENDING ('+st.lower()+')' if st else 'PENDING'
    lora_r=(c.get('lora') or {}).get('r',8 if cid else ''); lora_a=(c.get('lora') or {}).get('alpha',8 if cid else '')
    if 'r32a64' in k or 'r32a64' in cid: lora_r,lora_a=32,64
    gq=a.get('gq') or d.get('GQ') or ''
    deltas='; '.join(x for x in [f"dM3 {d.get('dM3')}" if d.get('dM3') else '',f"dCLAP {d.get('dCLAP')}" if d.get('dCLAP') else '',f"dFAD {d.get('dFAD')}" if d.get('dFAD') else '',f"dKL {d.get('dKL')}" if d.get('dKL') else '',f"dCentroid {d.get('dcent')}Hz" if d.get('dcent') else ''] if x)
    grp=('E4_D100_v1_'+card if backbone.startswith('ACE-Step v1') else 'E4_D100_'+card) if card else 'E4_D100'
    ncr='' if not backbone.startswith('ACE-Step v1') else 'v1 backbone: deltas vs v1 Base only; absolute values not comparable with 1.5 arms (different model, sampler grid)'
    if group=='legacy_ext': ncr='old runtime (T01-T45, 12/17-18); context only, deltas vs same Base'
    other=[]
    if m.get('centroid_Hz'): other.append(f"centroid_Hz={m['centroid_Hz']}")
    if m.get('hf_ratio'): other.append(f"hf_ratio={m['hf_ratio']}")
    if m.get('FAD_95CI'): other.append(f"FAD_CI={m['FAD_95CI']}")
    if d.get('table'): other.append(f"table={d['table']}")
    if a.get('controller_slurm_id'): other.append(f"slurm={a['controller_slurm_id']}")
    rows.append({'exp_id':cid or k,'phase':'P5_PHASE2' if not cid.startswith('P3') else 'P6_PHASE3','date_utc':'2026-12-17..21','backbone':backbone,'clip_seconds':10,'reward_train':'' if is_base else 'M3 (Robust_RM 087c9469)',
        'method':meth,'variant':(label+' | '+variant)[:300],'seed':seed,'gpu':card,'lora_rank':lora_r,'lora_alpha':lora_a,'lr':lr,'ref_type':ref_type,'ref_coef':ref,'group_size':gs,'prompts_per_update':ppr,
        'optimizer_updates':rounds,'total_rollouts':tot,'ema':'none (raw weights evaluated)' if not is_base else '','sampler_steps':50 if 'k40s3' not in k and 'RUB' not in cid else '40/shift3?','cfg':1.0,
        'eval_set':'dev_D100 (100 prompts, 1 clip/prompt)','eval_n':100,'metric_primary_name':'M3','metric_primary_value':m.get('M3') or d.get('abs_M3',''),
        'M3':m.get('M3') or d.get('abs_M3',''),'CLAP':m.get('CLAP') or d.get('abs_CLAP',''),'FAD':m.get('FAD') or d.get('abs_FAD',''),'KL_PaSST':m.get('KL',''),'Audiobox_PQ':'','Audiobox_CE':'','Audiobox_CU':'','Audiobox_PC':'',
        'other_metrics':'; '.join(other),'delta_vs_base':deltas if not is_base else '','ci95':'prompt-paired bootstrap 95% (4000; FAD 1000); excludes training-seed variance','verdict':('GQ '+gq) if gq else '',
        'status':status,'comparable_group':grp,'not_comparable_reason':ncr,'source_path':f"{SRC_RL}/tables/{d.get('table','absolute_metrics')}.csv (key {k}); config cluster:expr4/ext/{cid}/resolved_config.yaml"})
# ---- Phase 3 test100 / valsel / raw from local deliverable tables
P3=os.path.join(HERE,'..','..','..','final_project','research_data_20261221','phase3','tables')
SRC_P3='final_project/research_data_20261221/phase3/tables'
cfgp3={r['arm']:r for r in csv.DictReader(open(os.path.join(P3,'table01_training_config.csv'),encoding='utf8'))}
pd=list(csv.DictReader(open(os.path.join(P3,'table05_paired_deltas.csv'),encoding='utf8')))
def pdel(arm,seed,ckpt_update,ctype):
    out=[];gq=''
    for r in pd:
        if r['arm']==arm and r['comparator']=='Base' and str(r['seed'])==str(seed) and str(r['checkpoint_update'])==str(ckpt_update) and (ctype.split()[0] in r['checkpoint_type']):
            if r['metric'] in('m3','ce','pq','clap','fad','kl_passt'):
                out.append(f"d{r['metric']} {float(r['delta']):+.4f} [{float(r['ci_low']):+.4f},{float(r['ci_high']):+.4f}]")
            gq=r['gq_vs_base'] or gq
    return '; '.join(out),gq
for tname,tag in [('table04_final_test_metrics','primary'),('table04b_valsel','valsel'),('table04c_raw','raw')]:
    for r in csv.DictReader(open(os.path.join(P3,tname+'.csv'),encoding='utf8')):
        arm=r['arm']; c=cfgp3.get(arm,{})
        dl,gq=pdel(arm,r['seed'],r['checkpoint_update'],r['checkpoint_type']) if arm!='B0' else ('','')
        meth={'B0':'Base','B1':'DDPO','B2':'DiffusionNFT','B3':'DiffusionNFT'}.get(arm,'DiffusionNFT (Phase 3 multi-reward)')
        rew=c.get('reward','')
        rows.append({'exp_id':f"P3_{arm}_s{r['seed']}_{r['checkpoint_type'].split()[0]}_u{r['checkpoint_update']}",'phase':'P6_PHASE3' if arm.startswith('R') else 'P4_EXPR4_FORMAL' if arm in('B0','B1','B2') else 'P5_PHASE2',
            'date_utc':'2026-12-21','backbone':'ACE-Step 1.5 Base','clip_seconds':10,'reward_train':rew,'method':meth,'variant':f"{arm} {r['checkpoint_type']} u{r['checkpoint_update']} ({tag})",
            'seed':r['seed'],'gpu':'5090 (test generation)','lora_rank':c.get('lora_rank',8),'lora_alpha':c.get('lora_alpha',8),'lr':c.get('lr',''),'ref_type':'NFT c_ref' if meth.startswith('Diff') else ('KL beta' if meth=='DDPO' else ''),
            'ref_coef':c.get('reference_coefficient',''),'group_size':c.get('samples_per_prompt',''),'prompts_per_update':c.get('prompts_per_update',''),'optimizer_updates':r['checkpoint_update'],'total_rollouts':(int(r['checkpoint_update'])*int(c['prompts_per_update'])*int(c['samples_per_prompt']) if arm.startswith('R') and c.get('prompts_per_update') and c.get('samples_per_prompt') else c.get('rollouts','')),
            'ema':c.get('ema_decay','') if 'ema' in r['checkpoint_type'] else 'none (raw)','sampler_steps':50,'cfg':1.0,'eval_set':'test100 (Expr4 locked TEST, formal_test seeds)','eval_n':r['n_prompts'],
            'metric_primary_name':'M3','metric_primary_value':r['m3'],'M3':r['m3'],'CLAP':r['clap'],'FAD':r['fad'],'KL_PaSST':r['kl_passt'],'Audiobox_PQ':r['pq'],'Audiobox_CE':r['ce'],'Audiobox_CU':'','Audiobox_PC':'',
            'other_metrics':f"ab_z={r['ab_z']}; centroid_Hz={float(r['spectral_centroid_hz']):.0f}; rolloff_Hz={float(r['spectral_rolloff_hz']):.0f}",'delta_vs_base':dl,'ci95':'paired prompt bootstrap 95% (4000, rng 42); excludes seed variance',
            'verdict':('GQ '+gq) if gq else '','status':'DONE','comparable_group':'E4_TEST100_5090','not_comparable_reason':'' if arm.startswith('R') or arm=='B0' else 'existing recipe weights (200 updates, own LR/ref): recipe-level comparison only',
            'source_path':f"{SRC_P3}/{tname}.csv; deltas {SRC_P3}/table05_paired_deltas.csv"})
# ---- P3E validation (VAL 20 prompts, eval on RTX 5070 Ti), s42 u75/u100 (R0-R2) and R3 u5-u50; analysis only
ck=json.load(open(os.path.join(HERE,'p3e_ck_s42.json')))
for item,o in ck.items():
    if 'sets' not in o: continue
    arm=o['arm']; c=cfgp3.get(arm,{})
    for k,sv in o['sets'].items():
        m=sv['means']; dd=sv['deltas']
        def f(n):
            v=dd.get(n)
            if isinstance(v,dict) and v.get('ci95'): return f"d{n} {v.get('delta',v.get('mean',v.get('point',float('nan')))):+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]"
            return ''
        dl='; '.join(x for x in [f('m3'),f('ce'),f('pq'),f('clap'),f('kl_passt'),f('centroid_hz')] if x)
        typ,u=k.split('_u')
        rows.append({'exp_id':f'P3E_{arm}_s42_{typ}_u{u}','phase':'P6_PHASE3','date_utc':'2026-12-21','backbone':'ACE-Step 1.5 Base','clip_seconds':10,'reward_train':c.get('reward','R3 = Audiobox-only (P3E)' if arm=='R3' else ''),
            'method':'DiffusionNFT (Phase 3 multi-reward, P3E extension)' if arm!='R3' else 'DiffusionNFT (P3E R3)','variant':f'{arm} {typ} u{u} (P3E validation)','seed':42,'gpu':'5070Ti (eval); trained 5090','lora_rank':8,'lora_alpha':8,
            'lr':c.get('lr','4e-05'),'ref_type':'NFT c_ref','ref_coef':c.get('reference_coefficient','1.0'),'group_size':c.get('samples_per_prompt',4),'prompts_per_update':c.get('prompts_per_update',4),'optimizer_updates':u,
            'total_rollouts':int(u)*16,'ema':'0.99' if typ=='ema' else 'none (raw)','sampler_steps':50,'cfg':1.0,'eval_set':'val20 (VAL prompts; FAD/KL on 19)','eval_n':20,'metric_primary_name':'M3','metric_primary_value':round(m['m3'],4),
            'M3':round(m['m3'],4),'CLAP':round(m['clap'],4),'FAD':round(sv['fad']['fad'],3),'KL_PaSST':round(m['kl_passt'],4),'Audiobox_PQ':round(m['pq'],4),'Audiobox_CE':round(m['ce'],4),'Audiobox_CU':'','Audiobox_PC':'',
            'other_metrics':f"centroid_Hz={m['centroid_hz']:.0f}; base_M3={o['base']['means']['m3']:.4f}; base_FAD={o['base']['fad']['fad']:.3f}; D_rel={sv['drift'].get('D_rel')}",'delta_vs_base':dl,
            'ci95':'paired prompt bootstrap (20 VAL prompts); single seed','verdict':'analysis only (never selects test checkpoint)','status':'DONE','comparable_group':'P3_VAL20_5070Ti',
            'not_comparable_reason':'VAL 20 prompts on RTX 5070 Ti; not the test set; single seed; P3E test numbers stay closed until each seed test ends (P3E prereg section 7)','source_path':f'cluster:expr4/ext/{item}/p3_ckpt_eval.json (copy tmp/inventory_20261222/build/p3e_ck_s42.json)'})
with open(os.path.join(HERE,'..','sections','rows_phase23.csv'),'w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=COLS); w.writeheader(); [w.writerow({k:r.get(k,'') for k in COLS}) for r in rows]
print('rows',len(rows))
import collections; print(collections.Counter(r['status'] for r in rows)); print(collections.Counter(r['phase'] for r in rows))
