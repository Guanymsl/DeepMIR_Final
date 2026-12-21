python3 - <<'PY'
import json,os,re,glob,time
C='${HOME}/tnft_r2_microbatch_v1_20261213/after10'
R='${SHARED_ROOT}/expr4'
s=json.load(open(C+'/state.json')); p=json.load(open(C+'/plan.json'))
jobs=s['jobs']; gates=s['gates']
out={'state_ts':s['timestamp'],'now_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'plan_meta':{k:p[k] for k in p if k not in('items','authorization','claude_base')},'reserved_minutes':s.get('reserved_minutes'),'active':s.get('active'),'items':[]}
def tail_progress(path):
    try:
        with open(path,'rb') as f:
            f.seek(0,2); n=f.tell(); f.seek(max(0,n-6000)); t=f.read().decode('utf8','replace')
    except Exception: return None
    m=re.findall(r'^(\S+ \S+) (.*?)$',t,re.M)
    last=m[-1] if m else None
    rounds=re.findall(r'round (\d+)/(\d+)',t)
    return {'last_line':(last[0]+' '+last[1][:160]) if last else None,'round':rounds[-1] if rounds else None}
for it in p['items']:
    iid=it['id']; rec=jobs.get(iid)
    d={'id':iid,'lane':it.get('lane'),'priority':it.get('priority'),'minutes':it.get('minutes'),'kind':it.get('kind'),'hold':it.get('hold')}
    sp=it.get('expr4') or {}
    d['after']=sp.get('after'); d['after_ended']=sp.get('after_ended')
    if rec:
        d['rec_state']=rec.get('state')
        d['rec_keys']=[k for k in rec.keys() if k not in('expr4','reviewed')]
        for k in ('job','slurm_id','minutes'):
            if k in rec and k!='expr4': d['rec_'+k]=rec[k] if not isinstance(rec[k],dict) else {kk:rec[k][kk] for kk in list(rec[k])[:8]}
    d['gate']=gates.get(iid)
    st=sp.get('status')
    if st:
        fp=os.path.join(R,st)
        if os.path.exists(fp):
            try:
                S=json.load(open(fp))
                d['st']={k:S.get(k) for k in ('state','type','started','updated','gpu','host_gpu','failed')}
            except Exception as e: d['st']={'err':str(e)}
            if d.get('rec_state')=='ATTEMPT':
                d['progress']=tail_progress(os.path.join(os.path.dirname(fp),'run_ext.log'))
    out['items'].append(d)
json.dump(out,open('/tmp/e4_dump_%d.json'%os.getpid(),'w'))
print(json.dumps(out)[:200000000])
PY
