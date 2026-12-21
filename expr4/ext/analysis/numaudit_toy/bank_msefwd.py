import json,glob,statistics as st
import os; E=os.environ.get('EXPR4_EXT', 'ext/').rstrip('/') + '/'
for n in ['P2_B3_BANK_nft_s42_R03','P2_B3_BANK_nft_s43','P2_B3_BANK_nft_s44','P2_B3_DDPO_s42_formal','P2_B3_DDPO_s42_R04','P2_B3_DDPO_s43_u600']:
    f=glob.glob(E+n+'/**/ddpo_checkpoint_step.json',recursive=True)
    if not f: print(n,'no json (state?)'); continue
    d=json.load(open(f[0])); t=d['target']
    print('=====',n,'| method',d.get('method'),'| target run',t.get('run') or t.get('run_dir'),'| seed',t.get('lora_init_seed'),'| lr',t.get('learning_rate'),'| ov',t.get('overrides'))
    for rk,ck in d['checkpoints'].items():
        out=[f"r{rk:>3} dist {ck['lora_distance_to_reference']:.3g}"]
        for inp in ('bank','on_policy'):
            if inp not in ck: continue
            ms,kl,msesde=[],[],[]
            for pr in ck[inp]['prompts']:
                for j,rec in (pr.get('by_timestep') or {}).items():
                    ms+=rec.get('msefwd_values') or []
                    kl+=rec.get('kl_values') or []
                    msesde+=rec.get('mse_sde_values') or []
            g=lambda v: f"{st.mean(v):.3g}" if v else '-'
            out.append(f"{inp}: msefwd {g(ms)} mse_sde {g(msesde)} kl {g(kl)}")
        print('  '+' | '.join(out))
