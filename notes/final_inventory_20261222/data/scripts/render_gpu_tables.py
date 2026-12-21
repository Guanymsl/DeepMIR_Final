import json,datetime as dt,re,sys
E=json.load(open('eta_v2.json')); D=json.load(open('state_dump2.json'))
items={i['id']:i for i in D['items']}
TW=dt.timezone(dt.timedelta(hours=8))
def tw(s): return dt.datetime.strptime(s.replace('+0000','+00:00'),'%Y-%m-%dT%H:%M:%S%z').astimezone(TW).strftime('%m-%d %H:%M')
P=E['scen']['point_open']; LO={r['id']:r for r in E['scen']['low_open']['rows']}; HI={r['id']:r for r in E['scen']['high_open']['rows']}
out=[]
lanes={0:'RTX 5090(lane 0,<head-node>)',1:'RTX 5070 Ti(lane 1,ws2)'}
for L in (0,1):
    out.append(f"\n### {['A','B'][L]}. {lanes[L].replace('<head-node>','主節點')}\n")
    rows=[r for r in P['rows'] if r['lane']==L]
    out.append('| # | 狀態 | 項目 | priority | Slurm | 開始(TW) | 結束(TW) | 估計 GPU-min(低–高) | 依據 |')
    out.append('|---|---|---|---|---|---|---|---|---|')
    for n,r in enumerate(rows,1):
        i=items[r['id']]; st=i.get('rec_state')
        if st=='ATTEMPT' and r['running']: lab='**執行中(實際)**'
        elif st=='ATTEMPT': lab='Slurm 已排隊(實際)'
        else:
            g=i.get('gate') or ''
            lab='可啟動,等空位' if ('Dependencies passed' in g or 'queue depth' in g) else '等依賴(條件)'
            if re.search(r'S5$|_S5|TEST_R|TEST_STATS|MATCHED',r['id']) and 'P3E' in r['id']: lab+=' / S5 gate'
            if re.search(r'rep_gate|REG_.*_s4[34]|AR2_(pirl|piemadb)_d12_s4[34]',r['id']): lab+=' / 複驗 gate'
        sid=i.get('rec_slurm_id') or ''
        lo=LO.get(r['id'],{}).get('min',''); hi=HI.get(r['id'],{}).get('min','')
        start=(tw(i['st']['started'])+' (實際)') if (r['running'] and i.get('st',{}).get('started')) else r['start_tw']
        out.append(f"| {n} | {lab} | `{r['id'].replace('e4x_','')}` | {r['prio']} | {sid} | {start} | {r['end_tw']} | {r['min']} ({lo}–{hi}) | {r['src']} |")
    tot=sum(r['min'] for r in rows); out.append(f"\n小計(點估計,含執行中項目全長):{tot/60:.1f} GPU-h;模擬剩餘 {P['gpu_hours_remaining'][str(L)]} GPU-h;最後一項結束 {P['lane_end_tw'][str(L)]}(TW)。\n")
open('gpu_tables.md','w',encoding='utf8').write('\n'.join(out))
# blocked list
bl=[]
for k in E['blocked']:
    i=items[k]; bl.append(f"| `{k.replace('e4x_','')}` | {i['lane']} | {i['priority']} | {(i.get('gate') or 'downstream of a stopped item')[:150]} |")
open('gpu_blocked.md','w',encoding='utf8').write('| 項目 | lane | priority | controller 理由(state.json gates) |\n|---|---|---|---|\n'+'\n'.join(bl))
print(len(out),len(bl))
