import json,re,datetime as dt,sys
D=json.load(open(sys.argv[1])); EST=json.load(open('yaml_est.json'))
now=dt.datetime.strptime(D['now_utc'],'%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=dt.timezone.utc)
TW=dt.timezone(dt.timedelta(hours=8))
items={i['id']:i for i in D['items']}
order=[i['id'] for i in D['items']]
def T(s): return dt.datetime.strptime(s.replace('+0000','+00:00'),'%Y-%m-%dT%H:%M:%S%z')
# --- duration model (minutes): measured family > 0.7*planner estimate; range [lo,hi]
def dur(iid,scenario_gate_open=True):
    n=iid[4:] if iid.startswith('e4x_') else iid
    est=(EST.get(n) or {}).get('est')
    m=None;src=''
    if re.match(r'P3E_R\d_s4\d_S4$',n): m=(34,33,36);src='measured P3E S4 s42 (33.6-34.8)'
    elif re.match(r'P3E_R\d_s4\d_S5$',n): m=(68,60,100) if scenario_gate_open else (1,0.5,2);src='2x measured S4 (100 updates); 1 min if gate closed'
    elif re.match(r'P3E_TEST_R\d',n): m=(19,9.5,30);src='TEST50 measured 9.4 (one ckpt); final test raw+EMA ~2x'
    elif re.match(r'P3E_CK_R\d_s4\d_S4$',n): m=(4.6,4.5,8);src='measured CK S4 s42 4.5-4.6'
    elif re.match(r'P3E_CK_R\d_s4\d_S5$',n): m=(9,6,28) if scenario_gate_open else (0.5,0.2,1);src='~2x CK S4'
    elif re.match(r'P3E_GATE_S5',n): m=(0.2,0.1,3);src='measured gates ~0.1'
    elif re.match(r'P3E_TEST_STATS',n): m=(1,0.9,3);src='measured 0.9-1.0'
    elif n=='P3E_MATCHED': m=(5,2,15);src='CPU analysis; est 15'
    elif re.match(r'P2X_AR2_(ctl|pirl|piemadb)',n): m=(39.5,39,41);src='measured AR2 5070Ti 39.2-40.2'
    elif re.match(r'P2X_AR2_rep_gate',n) or re.match(r'P2X_REG_rep_gate',n) or n=='P2X_RUB_full_gate': m=(0.2,0.1,5);src='gate/collect ~0.1'
    elif re.match(r'P2_RSF_(base|pooled|lr3e4|cref1e3)_s4[34]',n): m=(26.6,26,28);src='measured RSF s42 26.3-26.9'
    elif re.match(r'P2_RSF_ts39',n): m=(75.5,74,80);src='measured ts39 s42 75.5'
    elif re.match(r'P2_RSF_p8bstd',n): m=(161,158,170);src='measured p8bstd s42 160.8'
    elif re.match(r'P2_RSL_',n): m=(26.6,26,50);src='= RSF 125-update 5070Ti family (measured 26.6); est 50'
    elif est is not None:
        m=(0.7*est,0.5*est,1.0*est);src=f'0.7 x planner estimate {est:g} (calibration: measured/est 0.53-0.77)'
    else:
        lim=items[iid]['minutes']; m=(0.4*lim,0.2*lim,lim);src=f'no estimate; 0.4 x limit {lim}'
    return m,src
BLOCK_PAT=('stopped','not needed','Held:','Requires','Await','First additional','Matched RMS','Best-of-N scoring','Arm A3')
def permanently_blocked(i):
    g=i.get('gate') or ''
    return any(p in g for p in BLOCK_PAT)
cands={k:v for k,v in items.items() if (not v.get('rec_state') or v.get('rec_state')=='ATTEMPT')}
blocked={k for k,v in cands.items() if not v.get('rec_state') and permanently_blocked(v)}
# transitive block
changed=True
while changed:
    changed=False
    for k,v in cands.items():
        if k in blocked or v.get('rec_state'): continue
        for d in (v.get('after') or [])+(v.get('after_ended') or []):
            if d in blocked: blocked.add(k);changed=True;break
def simulate(gate_open=True,which=1):
    done_at={k:None for k in items}
    for k,v in items.items():
        if v.get('rec_state') in ('PASS','FAIL'): done_at[k]=now-dt.timedelta(minutes=1)
    # gates closing => downstream of REG/AR2 rep gates never run (gate FAIL)
    closed=set()
    if not gate_open:
        closed={k for k in cands if re.search(r'(REG|AR2)_rep_gate',k)}
    lanes={0:[],1:[]}  # list of (id,start,end) running+pending FIFO
    sched={}
    for k,v in cands.items():
        if v.get('rec_state')=='ATTEMPT':
            st=v.get('st') or {}
            m,_=dur(k,gate_open); d=m[which]
            if st.get('started'):
                s=T(st['started']); e=s+dt.timedelta(minutes=d)
                if e<now+dt.timedelta(minutes=2): e=now+dt.timedelta(minutes=5)
                sched[k]=(v['lane'],s,e,True)
    for L in (0,1):
        run=[k for k in sched if sched[k][0]==L]
        t=max([sched[k][2] for k in run],default=now)
        pend=[k for k,v in cands.items() if v.get('rec_state')=='ATTEMPT' and v['lane']==L and k not in sched]
        for k in pend:
            m,_=dur(k,gate_open); d=m[which]; sched[k]=(L,t,t+dt.timedelta(minutes=d),False); t=sched[k][2]
    for k,(L,s,e,_) in sched.items(): done_at[k]=e
    lane_free={L:max([e for k,(LL,s,e,_) in sched.items() if LL==L],default=now) for L in (0,1)}
    remaining=[k for k in cands if k not in sched and k not in blocked]
    prio=lambda k:(items[k]['priority'],order.index(k))
    t=now
    # tick simulation with queue depth: approximate by single-slot greedy when lane frees, eligibility evaluated at that time
    while remaining:
        progressed=False
        L=min(lane_free,key=lambda x:lane_free[x])
        tt=lane_free[L]
        elig=[]
        for k in remaining:
            v=items[k]
            if v['lane']!=L: continue
            ok=True
            for d in (v.get('after') or []):
                if d in closed: ok=False;break
                dd=done_at.get(d)
                chain=[d]+[f'{d}_r{n}' for n in range(2,10)]
                dts=[done_at.get(c) for c in chain if done_at.get(c)]
                if not dts or min(dts)>tt: ok=False;break
            if ok:
                for d in (v.get('after_ended') or []):
                    chain=[d]+[f'{d}_r{n}' for n in range(2,10)]
                    dts=[done_at.get(c) for c in chain if done_at.get(c)]
                    if not dts or max(dts)>tt: ok=False;break
            if ok: elig.append(k)
        if elig:
            k=min(elig,key=prio); m,_=dur(k,gate_open); d=m[which]
            s=tt+dt.timedelta(minutes=0.5); e=s+dt.timedelta(minutes=d)
            sched[k]=(L,s,e,False); done_at[k]=e; lane_free[L]=e; remaining.remove(k); progressed=True
        else:
            # advance this lane's clock to next completion time on any lane (dependency may unlock)
            future=sorted(x for x in done_at.values() if x and x>tt)
            if future: lane_free[L]=future[0]
            else:
                # nothing more can unlock on this lane
                lane_free[L]=dt.datetime.max.replace(tzinfo=dt.timezone.utc)
                if all(lane_free[x].year==9999 for x in lane_free): break
        if all(lane_free[x].year==9999 for x in lane_free): break
    stuck=[k for k in remaining]
    return sched,stuck,closed
res={}
for name,go,w in [('point_open',True,0),('low_open',True,1),('high_open',True,2),('point_closed',False,0)]:
    sched,stuck,closed=simulate(go,w)
    res[name]=(sched,stuck,closed)
out={'now_utc':D['now_utc'],'blocked':sorted(blocked),'scen':{}}
for name,(sched,stuck,closed) in res.items():
    rows=[]
    for k,(L,s,e,run) in sorted(sched.items(),key=lambda x:(x[1][0],x[1][1])):
        m,src=dur(k)
        rows.append({'id':k,'lane':L,'start_tw':s.astimezone(TW).strftime('%m-%d %H:%M'),'end_tw':e.astimezone(TW).strftime('%m-%d %H:%M'),'min':round((e-s).total_seconds()/60,1),'running':run,'prio':items[k]['priority'],'src':src})
    lane_end={L:max([e for k,(LL,s,e,_) in sched.items() if LL==L]).astimezone(TW).strftime('%m-%d %H:%M') for L in (0,1)}
    gh={L:round(sum(((e-max(s,now)).total_seconds()/3600) for k,(LL,s,e,_) in sched.items() if LL==L),1) for L in (0,1)}
    out['scen'][name]={'rows':rows,'stuck':stuck,'lane_end_tw':lane_end,'gpu_hours_remaining':gh,'closed':sorted(closed)}
json.dump(out,open(sys.argv[2],'w'),indent=1,ensure_ascii=False)
for name in out['scen']:
    s=out['scen'][name]; print(name,'lane_end',s['lane_end_tw'],'GPUh',s['gpu_hours_remaining'],'stuck',len(s['stuck']),s['stuck'][:6])
print('blocked',len(blocked))
