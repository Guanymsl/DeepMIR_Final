"""Render the P3E validation (VAL20, RTX 5070 Ti) table from p3e_ck_s42.json: absolute values + delta vs Base with paired CI."""
import json,sys
d=json.load(open('p3e_ck_s42.json',encoding='utf8'))
out=[]
out.append('| item | weights | M3 | ΔM3 [95% CI] | CE | ΔCE | PQ | ΔPQ | CLAP | ΔCLAP [CI] | KL-PaSST | ΔKL [CI] | FAD (n=19) | centroid Hz |')
out.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
def f(x,n=3): return f'{x:+.{n}f}'
for item,v in d.items():
    b=v['base']['means']; bf=v['base']['fad']['fad']
    out.append(f"| {item} | Base | {b['m3']:.3f} |  | {b['ce']:.3f} |  | {b['pq']:.3f} |  | {b['clap']:.4f} |  | {b['kl_passt']:.3f} |  | {bf:.2f} | {b['centroid_hz']:.0f} |")
    for s,sv in v['sets'].items():
        m=sv['means']; dl=sv['deltas']
        def dd(k,n=3):
            x=dl.get(k); 
            if not x: return ''
            return f"{x['mean']:+.{n}f} [{x['ci95'][0]:+.{n}f}, {x['ci95'][1]:+.{n}f}]"
        def dm(k,n=3):
            x=dl.get(k); return f"{x['mean']:+.{n}f}" if x else ''
        out.append(f"| {item} | {s} | {m['m3']:.3f} | {dd('m3')} | {m['ce']:.3f} | {dm('ce')} | {m['pq']:.3f} | {dm('pq')} | {m['clap']:.4f} | {dd('clap',4)} | {m['kl_passt']:.3f} | {dd('kl_passt')} | {sv['fad']['fad']:.2f} | {m['centroid_hz']:.0f} |")
open(sys.argv[1] if len(sys.argv)>1 else 'p3e_val_table.md','w',encoding='utf8').write('\n'.join(out)+'\n')
print('\n'.join(out))
