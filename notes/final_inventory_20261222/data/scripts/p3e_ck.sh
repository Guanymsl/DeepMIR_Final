python3 - <<'PY'
import json
R='${SHARED_ROOT}/expr4/ext/'
out={}
for e in ['P3E_CK_R0_s42_S4','P3E_CK_R1_s42_S4','P3E_CK_R2_s42_S4','P3E_CK_R3_s42_S3','P3E_CK_R3_s42_S2']:
    try: j=json.load(open(R+e+'/p3_ckpt_eval.json'))
    except Exception as ex: out[e]={'err':str(ex)}; continue
    o={'arm':j.get('arm'),'split':j.get('split'),'gpu':j.get('gpu'),'base':{'means':j['base']['means'],'fad':j['base']['fad']},'sets':{}}
    for k,s in j['sets'].items():
        o['sets'][k]={'means':s['means'],'fad':s['fad'],'deltas':s['deltas'],'drift':{kk:s['drift'].get(kk) for kk in ('D_mean','D_rel','lora_distance')}}
    out[e]=o
print(json.dumps(out))
PY
