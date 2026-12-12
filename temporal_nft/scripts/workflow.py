"""A single Slurm worker runs a declared sequence; no background process escapes Slurm."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tnft.runtime import ROOT,json_write


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--track',choices=['synthetic_a','synthetic_b','synthetic_c','pilot_a','pilot_b','pilot_c'],required=True)
    ap.add_argument('--config',default=str(ROOT/'configs/pilot.json'))
    ap.add_argument('--suite',default='')
    args=ap.parse_args()
    for gate in ['sampling','reward','nft']:
        p=ROOT/('results/preflight'+('_'+args.suite if args.suite else ''))/gate/'result.json'
        if not p.exists() or not json.loads(p.read_text()).get('passed'):raise RuntimeError('Missing preflight gate: '+gate)
    synthetic=ROOT/'results/synthetic/analytic.json'
    if not synthetic.exists() or not json.loads(synthetic.read_text()).get('passed'):raise RuntimeError('Analytic synthetic optimization failed')
    tracks={
      'synthetic_a':[('standard','none'),('clip_centered','none')],
      'synthetic_b':[('global_preserving','none')],
      'synthetic_c':[('global_preserving','temporal_permutation')],
      'pilot_a':[('standard','none'),('global_preserving','none')],
      'pilot_b':[('standard','none'),('clip_centered','none'),('global_preserving','temporal_permutation')],
      'pilot_c':[('direct','none'),('global_preserving','none'),('double_centered','none')],
    }
    is_synthetic=args.track.startswith('synthetic')
    updates=12 if is_synthetic else 40
    completed=[]
    for method,placebo in tracks[args.track]:
        tag=f'{args.track}_{method}_{placebo}_s42_r3{("_"+args.suite) if args.suite else ""}'
        cmd=[sys.executable,str(ROOT/'scripts/train.py'),'--method',method,'--placebo',placebo,
             '--reward','synthetic' if is_synthetic else 'aime','--updates',str(updates),
             '--validation-prompts','4' if is_synthetic else '12','--tag',tag,'--config',args.config]
        if (ROOT/'results'/tag/'summary.json').exists():
            pass
        else:
            if args.track=='synthetic_b' and not (ROOT/'results'/tag/'state.pt').exists():
                subprocess.run(cmd+['--stop-after','2'],check=True)
                cmd+=['--resume']
            elif (ROOT/'results'/tag/'state.pt').exists():cmd+=['--resume']
            subprocess.run(cmd,check=True)
        if not is_synthetic and not (ROOT/'results'/tag/'independent_validation.json').exists():
            subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_validation.py'),'--tag',tag],check=True)
        completed.append(tag)
        json_write(ROOT/'results/workflows'/f'{args.track}.json',{'track':args.track,'completed':completed,'all_complete':len(completed)==len(tracks[args.track])})


if __name__=='__main__':main()
