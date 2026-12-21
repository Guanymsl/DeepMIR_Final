"""Independent CLAP plus temporal/RMS diagnostics of paired development audio."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import soundfile as sf
import torch
from tnft.runtime import ROOT,json_write

def ci(x):
    x=np.asarray(x,dtype=float);gen=np.random.default_rng(20261210)
    means=x[gen.integers(0,len(x),(2000,len(x)))].mean(1)
    return {'mean':float(x.mean()),'lo':float(np.quantile(means,.025)),'hi':float(np.quantile(means,.975)),'n_captions':len(x)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args()
    out=ROOT/'results'/args.tag
    v=json.loads((out/'validation.json').read_text())
    from gcca.evaluation.clap import ClapScorer
    scorer=ClapScorer('laion/clap-htsat-unfused','8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a')
    captions=[r['caption'] for r in v['rows']];text=scorer.text(captions)
    rows=[]
    for i,row in enumerate(v['rows']):
        metric={}
        for model in ['base','trained']:
            x,sr=sf.read(out/'validation_audio'/model/(row['example_id']+'.wav'),always_2d=True,dtype='float32')
            if sr!=48000 or len(x)!=30*sr:raise ValueError('Expected 30s/48kHz pilot audio')
            mono=x.mean(1)
            segments=[mono[10*sr:20*sr],mono[:10*sr],mono[20*sr:30*sr]]
            sims=(scorer.audio(segments)@text[i]).tolist()
            r=np.asarray(row[model]['r'])
            metric[model]={'R':row[model]['R'],'CLAP_center10s':sims[0],'CLAP_3windows':float(np.mean(sims)),
                'bottom10':float(np.sort(r)[:max(1,int(np.ceil(len(r)*.1)))].mean()),
                'worst_second':float(r.min()),'temporal_variance':float(r.var()),
                'rms':row[model]['rms'],'peak':row[model]['peak'],'silence_fraction':row[model]['silence_fraction'],
                'clipping_ratio':row[model]['clipping_ratio']}
        rows.append({'example_id':row['example_id'],**metric})
    keys=list(rows[0]['base'])
    summary={k:ci([r['trained'][k]-r['base'][k] for r in rows]) for k in keys}
    summary['rm_win_rate']=ci([1. if r['trained']['R']>r['base']['R'] else .5 if r['trained']['R']==r['base']['R'] else 0. for r in rows])
    json_write(out/'independent_validation.json',{'paired_differences':summary,'rows':rows,
        'scope':'Single training seed development validation; CI resamples captions, not training seeds; unadjusted exploratory intervals',
        'not_yet_run':['Audiobox Aesthetics','human listening','formal multi-seed test evaluation']})
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
