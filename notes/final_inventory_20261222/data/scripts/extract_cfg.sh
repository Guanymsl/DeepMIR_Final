PY=${SHARED_ROOT}/gcca/.venv/bin/python
$PY - <<'PYEOF'
import yaml,json,glob,os
R='${SHARED_ROOT}/expr4/ext/'
out={}
for f in sorted(glob.glob(R+'*/resolved_config.yaml')):
    e=f.split('/')[-2]
    try: c=yaml.safe_load(open(f))
    except Exception as ex: out[e]={'err':str(ex)}; continue
    t=c.get('train',{}) or {}; x=c.get('ext',{}) or {}
    d={'type':x.get('type'),'method':x.get('method'),'arm':x.get('arm'),'stage':x.get('stage'),'seed_ext':x.get('seed'),
       'overrides':x.get('overrides'),'expected':{k:(x.get('expected') or {}).get(k) for k in ('rounds','optimizer_steps','generated_samples','backward_calls')},
       'question':(x.get('question') or '')[:300],
       'model_config':(t.get('acestep') or {}).get('model_config'),'guidance':(t.get('acestep') or {}).get('guidance'),'steps':(t.get('acestep') or {}).get('steps'),'shift':(t.get('acestep') or {}).get('shift'),
       'lora':{k:(t.get('lora') or {}).get(k) for k in ('r','alpha','target_modules')},
       'group_size':t.get('group_size'),'prompts_per_round':t.get('prompts_per_round'),
       'lr_ddpo':((t.get('methods') or {}).get('ddpo') or {}).get('learning_rate'),'lr_nft':((t.get('methods') or {}).get('diffusion_nft') or {}).get('learning_rate'),
       'kl_beta':(t.get('ddpo') or {}).get('kl_beta'),'c_ref':(t.get('diffusion_nft') or {}).get('reference_coefficient'),'nft_beta':(t.get('diffusion_nft') or {}).get('beta'),
       'rounds_train':t.get('rounds'),'ema':t.get('ema'),'p3':{k:x.get(k) for k in x if k not in('controller','expected','overrides','question','id','type','method','arm','stage','seed')}}
    out[e]=d
s=json.dumps(out,default=str)
s=s.replace('${SHARED_ROOT}','<SHARED>').replace('${HOME}','<HOME>')
print(s)
PYEOF
