"""Single trainer for Standard and Temporal NFT, with restartable group updates."""
import argparse
import hashlib
import json
import math
import os
import random
import signal
import shutil
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from tnft.runtime import ROOT,GCCA,json_write
from tnft.credit import credit_weights,frame_map,frame_mass
from tnft.objective import nft_loss
from tnft.reward import make_reward


def seed_for(*items):
    return int(hashlib.sha256(':'.join(map(str,items)).encode()).hexdigest()[:8],16)%(2**31-1)


def source_hash():
    files=[Path(__file__)]+sorted((ROOT/'tnft').glob('*.py'))
    return {str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


# Parent snapshots whose train.py differs from later code only in reviewed ways that leave NFT
# training unchanged, by tag prefix: the formal runs (12/09), the weekend first phase (extra
# seeds 45/46) and the weekend fill (12/10).
REVIEWED_PARENTS={'12f754f1f209':'formal_','85fe719dc45a':'weekend_','2a038514901c':'weekend_',
                  # Monday round (12/11): 84af537 changed only DDPO code paths, and the R2
                  # multi-prompt path, phase timers, counters and the opt-in safety abort leave
                  # single-prompt NFT training unchanged (tests/test_rubric_batch.py).
                  '89da0524e3a9':'monday_'}
# File revisions reviewed as bit-identical on every pre-existing path: (file, saved sha256,
# current sha256) -> mapping whose runs the equivalence does not cover. ffa57ff added A8 only
# inside marked blocks; tests/test_joint_projection.py rebuilds the 89da052 credit.py from it by
# hash and checks every earlier method x mapping bit for bit. A 'joint' run never had a parent
# under the old file, so the exemption is limited to the other mappings.
REVIEWED_EQUIVALENT={('tnft/credit.py',
                      '832ecb0c836befe8ad40b6f93d6d9bed3bc4b7d0b7339dd60b31238a03a7549f',
                      'd074c31de4cdd5f779ef7fc75f8f46ba561704ce7eeec05c09abb38b29e9a666'):'joint'}


def reviewed_equivalent(path,saved_hash,current_hash,cfg):
    """True if a reviewed equivalence lets this file differ for a run with this config."""
    for (name,old,new),excluded in REVIEWED_EQUIVALENT.items():
        if name==path and saved_hash==old and current_hash==new and cfg.get('mapping')!=excluded:
            return True
    return False
DDPO_METHODS={'ddpo','local_ddpo','segment_ddpo'}
# Credit used by each DDPO method: standard gives zero local credit, so ddpo ignores lambda.
DDPO_CREDIT={'ddpo':'standard','local_ddpo':'double_centered','segment_ddpo':'double_centered'}
# The reviewed fixed-strength trainer in 7df1fed and a5b15f5. All other source hashes must still match.
FIXED_LAMBDA_TRAINER_SHA='c209e2236f03f5a8ac14be2a628530e369d59ae4b3754d74e8590bb30a78825e'


def parse_lambda_schedule(cfg):
    """Validate optional non-increasing knots on the cumulative zero-based update clock."""
    spec=cfg.get('lambda_schedule')
    if spec is None:
        return None
    if not isinstance(spec,dict) or set(spec)!={'mode','knots'} or spec['mode'] not in ('step','linear'):
        raise ValueError('lambda_schedule requires mode step or linear and a list of knots')
    base=cfg['lambda_local']
    if type(base) not in (int,float) or not math.isfinite(base) or base<0:
        raise ValueError('lambda_local must be finite and nonnegative for a schedule')
    knots=spec['knots']
    if not isinstance(knots,list) or not knots:
        raise ValueError('lambda_schedule needs at least one knot')
    prev_step,prev_value=-1,base
    for knot in knots:
        if not isinstance(knot,list) or len(knot)!=2:
            raise ValueError('Each lambda knot must be [update, value]')
        step,value=knot
        if (type(step) is not int or step<=prev_step or type(value) not in (int,float)
                or not math.isfinite(value) or not 0<=value<=prev_value):
            raise ValueError('Lambda knots require increasing nonnegative updates and non-increasing finite values')
        prev_step,prev_value=step,value
    if spec['mode']=='linear' and knots[0][1]!=base:
        raise ValueError('The first linear knot must start at the fixed lambda_local value')
    budget=cfg.get('updates')
    if budget is not None and knots[0][0]>=budget:
        raise ValueError('The first lambda knot must occur before the run update budget')
    return spec['mode'],tuple((step,value) for step,value in knots)


def lambda_at_update(base,schedule,update):
    if schedule is None:
        return base
    mode,knots=schedule
    if update<knots[0][0]:
        return base
    for (left,start),(right,end) in zip(knots,knots[1:]):
        if update<right:
            return start+(end-start)*(update-left)/(right-left) if mode=='linear' else start
    return knots[-1][1]


def future_lambda_fork(former_cfg,current_cfg,saved_updates,method):
    """Only a newly declared future schedule may change on a completed NFT fork."""
    if method!='double_centered' or former_cfg.get('lambda_schedule') is not None:
        return False
    spec=parse_lambda_schedule(current_cfg)
    return bool(spec and spec[1][0][0]>=saved_updates
                and former_cfg=={k:v for k,v in current_cfg.items() if k!='lambda_schedule'})


def apply_ddpo_defaults(cfg):
    """Fill only the DDPO keys the config leaves out; values the config sets are kept."""
    from tnft.ddpo import DDPO_DEFAULTS
    for key,value in DDPO_DEFAULTS.items():cfg.setdefault(key,value)
    return cfg


# ---------------------------------------------------------------------------------------------
# R2: several prompts per optimizer update (cfg['prompts_per_update'] = B, default 1).
# B == 1 never reaches these helpers except prompts_per_update(): main() keeps the original
# single-group code path, so absent the key training is bit-identical to the earlier trainer.
# B > 1 round = one optimizer update: B prompts x G samples are all generated with the same
# rollout (old) policy, rewards are centered per prompt and scaled by one batch-level std
# (Rubric paper, App. A.5/A.10: A_i = (r_i - mean_prompt) / (sigma_batch + eps), |A| <= Amax),
# the B*G*t microbatch-1 NFT losses are accumulated as loss/(B*G*t) (= mean-loss gradient),
# then one clip, one AdamW step and one old-policy update.
BATCH_STD={'raw','prompt_centered'}
PHASES=('rollout','reward','credit','forward_backward','optimizer')


def prompts_per_update(cfg,method):
    """B from the config (never written back, so B == 1 configs and records stay unchanged).

    B > 1 supports only the 'clip' mapping with global normalization, no smoothing, no reward
    noise, NFT methods other than 'direct': the batch rescaling below multiplies the per-group
    credit by kappa_b, which equals replacing the group std by the batch std only when the credit
    is linear in 1/std (clip of ag + lambda*local). Projection/joint mappings, position
    normalization and the legacy direct arm are not; DDPO keeps its own per-group update.
    """
    B=cfg.get('prompts_per_update',1)
    if not isinstance(B,int) or isinstance(B,bool) or B<1:
        raise ValueError('prompts_per_update must be a positive integer')
    if B==1:return 1
    if method in DDPO_METHODS:
        raise ValueError(f'prompts_per_update>1 is NFT-only; {method} updates one group at a time')
    if method=='direct':
        raise ValueError('prompts_per_update>1 does not support the legacy direct arm')
    mapping=cfg.get('mapping','projection' if method=='global_preserving' else 'clip')
    if mapping!='clip':
        raise ValueError(f"prompts_per_update>1 supports only mapping 'clip', not {mapping!r}")
    if cfg.get('smoothing','none')!='none':
        raise ValueError('prompts_per_update>1 does not support smoothing')
    if cfg.get('normalization','global')!='global':
        raise ValueError("prompts_per_update>1 supports only normalization 'global'")
    if cfg.get('reward_noise'):
        raise ValueError('prompts_per_update>1 does not support reward_noise')
    if cfg.get('batch_std','raw') not in BATCH_STD:
        raise ValueError(f"batch_std must be one of {sorted(BATCH_STD)}")
    if not isinstance(cfg.get('batch_norm',True),bool):
        raise ValueError('batch_norm must be true or false')
    return B


def round_prompts(prompts,schedule,update,B):
    """B consecutive schedule entries; B == 1 gives prompts[schedule[update % len(schedule)]]."""
    if B>len(schedule):
        raise ValueError('prompts_per_update exceeds the prompt pool (duplicate prompts would share seeds)')
    return [prompts[schedule[(update*B+b)%len(schedule)]] for b in range(B)]


# Seed keys. The B == 1 forms are the original ones (main() still writes those inline);
# B > 1 adds the prompt slot b (timestep/noise) or the prompt id (placebo) so prompts differ.
def timestep_seed(seed,update,b,k,B):
    return seed_for(seed,update,k,'timestep') if B==1 else seed_for(seed,update,b,k,'timestep')


def noise_seed(seed,update,b,k,j,B):
    return seed_for(seed,update,k,j,'noise') if B==1 else seed_for(seed,update,b,k,j,'noise')


def placebo_seed(seed,update,example_id,B):
    return seed_for(seed,update,'placebo') if B==1 else seed_for(seed,update,example_id,'placebo')


def accumulation_scale(B,G,timesteps):
    """Divisor of one microbatch-1 loss: sum over all (b,k,j) of loss/(B*G*t) is the batch mean.

    Exact because nft_loss uses per-sample detached denominators, so a batched call is the mean
    of independent per-sample losses (tests/test_rubric_batch.py checks the gradients)."""
    return B*G*timesteps


def to_device(cond,device):
    """Bit-exact move of every tensor in a conditioning dict (other values unchanged)."""
    return {k:v.to(device) if torch.is_tensor(v) else v for k,v in cond.items()}


@torch.no_grad()
def batch_credit(r,mask,mass,cfg,method,placebo,seeds):
    """Per-prompt centered, batch-std normalized credit for one round of B prompts.

    r, mask, mass: [B,G,T]; seeds: B placebo seeds. Each prompt's G x T matrix goes through
    credit_weights exactly as the single-group trainer calls it (double centering and placebos
    stay inside the prompt; prompts are never pooled into one preference group). With
    denom_b = std(R_b) + 1e-4 (credit.py's per-group denominator) and denom_B = sigma + 1e-4,
    sigma = population std of all B*G clip rewards ('raw', the paper's sigma_r) or of the
    prompt-centered rewards ('prompt_centered'), kappa_b = denom_b / denom_B and
        w_b = clamp(0.5 + kappa_b (ag_b + lambda local_b) / (2 adv_clip), 0, 1),
    i.e. denom_B replaces denom_b in both the global and the local term (one shared scale).
    cfg['batch_norm'] = False keeps kappa_b = 1 (per-prompt normalization, ablation).
    """
    if r.ndim!=3 or r.shape!=mask.shape or len(seeds)!=r.shape[0]:
        raise ValueError('Expected [prompts, group, temporal bins] rewards and one seed per prompt')
    mapping=cfg.get('mapping','projection' if method=='global_preserving' else 'clip')
    if mapping!='clip' or method=='direct':
        raise ValueError('Batch credit supports only the clip mapping of linear credit methods')
    mask=mask.bool();adv_clip=cfg['adv_clip'];parts=[]
    for b in range(r.shape[0]):
        _,s=credit_weights(r[b],mask[b],None if mass is None else mass[b],method=method,
            strength=cfg['lambda_local'],adv_clip=adv_clip,mapping=mapping,placebo=placebo,seed=seeds[b],
            normalization=cfg.get('normalization','global'),smoothing=cfg.get('smoothing','none'),
            shift_bins=cfg.get('shift_bins',5))
        parts.append(s)
    R=torch.stack([s['global_reward'] for s in parts])                         # [B,G]
    # Same expression as credit.py's per-group denom, evaluated per prompt.
    denom=torch.stack([s['global_reward'].std(unbiased=False) for s in parts])+1e-4
    kind=cfg.get('batch_std','raw')
    if kind=='raw':
        sigma=R.reshape(-1).std(unbiased=False)
    elif kind=='prompt_centered':
        sigma=(R-R.mean(-1,keepdim=True)).reshape(-1).std(unbiased=False)
    else:
        raise ValueError(kind)
    batch_denom=sigma+1e-4
    kappa=denom/batch_denom if cfg.get('batch_norm',True) else torch.ones_like(denom)
    ag0=torch.stack([s['global_advantage'] for s in parts])                    # [B,G], /denom_b
    local0=torch.stack([s['local_advantage'] for s in parts])                  # [B,G,T], /denom_b
    a=kappa[:,None,None]*(ag0[...,None]+cfg['lambda_local']*local0)
    ag,local=kappa[:,None]*ag0,kappa[:,None,None]*local0
    w=torch.where(mask,(.5+a/(2*adv_clip)).clamp(0,1),0)
    wg=(.5+ag.clamp(-adv_clip,adv_clip)/(2*adv_clip)).clamp(0,1)
    q=torch.stack([s['q'] for s in parts])
    flat=lambda x:x.reshape(-1,*x.shape[2:])
    return w,{'global_reward':flat(R),'global_advantage':flat(ag),'local_advantage':flat(local),
              'global_weight':flat(wg),'q':flat(q),
              'preservation_error':flat(((w*q).sum(-1)-wg).abs()),
              'saturation_ratio':(((w<=1e-6)|(w>=1-1e-6))&mask).sum()/mask.sum(),
              'batch_reward_std':sigma,'batch_denom':batch_denom,'per_prompt_denom':denom,
              'per_prompt_kappa':kappa}


class PhaseTimer:
    """Wall seconds per training phase within one round; each lap() charges the time since the
    previous lap to a phase. CUDA is synchronized before each timestamp when available."""
    def __init__(self):
        self.totals=dict.fromkeys(PHASES,0.);self.last=self.now()

    @staticmethod
    def now():
        if torch.cuda.is_available():torch.cuda.synchronize()
        return time.perf_counter()

    def lap(self,phase):
        t=self.now();self.totals[phase]+=t-self.last;self.last=t

    def log(self):
        return {f'time_{p}':v for p,v in self.totals.items()}


def round_counters(cfg,generated,B,update,is_ddpo=False):
    """Cumulative work counters, derived from the checkpointed generated-sample count, so they
    carry over --resume and --fork-from (forks extend a run with the same config). Every NFT
    sample gets t = train_timesteps_per_sample training evaluations, each one backward and
    three denoiser forwards (old, reference, current); rollout is counted nominally as
    cfg['steps'] forwards per sample (CFG-free stock ODE, guidance 1). DDPO has a different
    per-timestep cost and is not counted (None)."""
    t=cfg['train_timesteps_per_sample'];evals=generated*t
    return {'prompts_per_update':B,'sampling_rounds':update+1,
            'training_timestep_evaluations':None if is_ddpo else evals,
            'denoiser_forward_evals':None if is_ddpo else generated*cfg['steps']+3*evals,
            'denoiser_backward_evals':None if is_ddpo else evals}


def fork_mismatch(saved,record,former_cfg,current_cfg,prior_budget,saved_updates,updates,fork_from,method):
    """Why a completed run cannot be extended under the current code and config, or None.

    tnft/ddpo.py is imported only by DDPO methods; it changed after the formal and fill runs
    (log-prob recompute fixes), so NFT extensions ignore its hash. Every other tnft file must match.
    """
    unchanged={k for k in record if k not in {'config','source_hashes','git_provenance'}}
    if any(saved.get(k)!=record[k] for k in unchanged):
        return 'run record'
    commit=saved['git_provenance']['commit']
    known=any(commit.startswith(c) and fork_from.startswith(p) for c,p in REVIEWED_PARENTS.items())
    schedule_only=former_cfg!=current_cfg and future_lambda_fork(former_cfg,current_cfg,saved_updates,method)
    old_hashes,new_hashes=saved['source_hashes'],record['source_hashes']
    reviewed_schedule=(schedule_only and old_hashes.get('scripts/train.py')==FIXED_LAMBDA_TRAINER_SHA
                       and {k:v for k,v in old_hashes.items() if k!='scripts/train.py'}
                       =={k:v for k,v in new_hashes.items() if k!='scripts/train.py'})
    if not (known or reviewed_schedule or old_hashes==new_hashes):
        return 'source revision'
    ignored={'scripts/train.py'}|(set() if method in DDPO_METHODS else {'tnft/ddpo.py'})
    if any(record['source_hashes'].get(k)!=v for k,v in saved['source_hashes'].items()
           if k not in ignored and not (known and reviewed_equivalent(k,v,record['source_hashes'].get(k),current_cfg))):
        return 'source hashes'
    if former_cfg!=current_cfg and not schedule_only:
        return 'config'
    if prior_budget!=saved_updates or updates<=prior_budget:
        return 'budget'
    return None


def rng_state():
    return {'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),
            'numpy':np.random.get_state(),'python':random.getstate()}


def restore_rng(s):
    torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
    np.random.set_state(s['numpy']);random.setstate(s['python'])


def synthetic_rewards(audio,sr,duration):
    # Alternating loud/quiet 1-second RMS targets; no learned reward model.
    wave=torch.as_tensor(audio).float()
    if wave.ndim==2:wave=wave.mean(0)
    r=[]
    for k in range(math.ceil(duration)):
        seg=wave[int(k*sr):int(min(k+1,duration)*sr)]
        rms=seg.square().mean().sqrt()
        target=.12 if k%2==0 else .025
        r.append(-((rms-target)/.1).square())
    return torch.stack(r),torch.ones(len(r),dtype=torch.bool)


def aggregate(r,mask,seconds):
    if seconds<1 or int(seconds)!=seconds:raise ValueError('Initial resolution must be integer seconds')
    scores=[];valid=[]
    for lo in range(0,r.shape[-1],int(seconds)):
        m=mask[:,lo:lo+int(seconds)]
        scores.append((r[:,lo:lo+int(seconds)]*m).sum(-1)/m.sum(-1).clamp_min(1))
        valid.append(m.any(-1))
    return torch.stack(scores,-1),torch.stack(valid,-1)


def evaluate(gen,reward_backend,cfg,out,count,reward_kind):
    import soundfile as sf
    pool = cfg.get('validation_pool', 'pilot_val')
    prompts=json.loads((GCCA/f'data/manifests/prompts/{pool}.json').read_text())[:count]
    trained=gen.capture();saved_rng=rng_state();rows=[]
    for p in prompts:
        paired={}
        for model,state in [('base',gen.reference_state),('trained',trained)]:
            gen.assign(state)
            seed=seed_for(cfg['seed'],'validation',p['example_id'])
            _,_,audios=gen.sample(p['caption'],[seed],old=False)
            audio,sr=audios[0]
            batch=reward_backend(audio[None],sample_rate=sr)
            r,m=batch.values[0],batch.mask[0];R=float(r[m].mean())
            path=out/'validation_audio'/model/(p['example_id']+'.wav');path.parent.mkdir(parents=True,exist_ok=True)
            sf.write(path,audio.T.numpy(),sr,subtype='PCM_16')
            paired[model]={'R':float(R),'r':r.tolist(),'seed':seed,
                'rms':float(audio.square().mean().sqrt()),'silence_fraction':float((audio.abs()<1e-4).float().mean()),
                'peak':float(audio.abs().max()),'clipping_ratio':float((audio.abs()>=1).float().mean())}
        rows.append({'example_id':p['example_id'],'caption':p['caption'],**paired,
                     'delta_R':paired['trained']['R']-paired['base']['R']})
    gen.assign(trained);restore_rng(saved_rng)
    json_write(out/'validation.json',{'rows':rows,'n_prompts':len(rows),
               'mean_delta_R':sum(r['delta_R'] for r in rows)/len(rows) if rows else None,
               'scope':'development validation, not test results'})


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',default=str(ROOT/'configs/standard_nft.json'))
    ap.add_argument('--method',choices=['standard','direct','direct_additive','clip_centered','group_centered','double_centered','global_preserving','ddpo','local_ddpo','segment_ddpo'],required=True)
    ap.add_argument('--placebo',default='none',choices=['none','temporal_permutation','sample_shuffle','average','random_zero_mean','reverse','shift'])
    ap.add_argument('--reward',default='aime',choices=['aime','synthetic'])
    ap.add_argument('--updates',type=int);ap.add_argument('--seed',type=int);ap.add_argument('--tag',required=True)
    ap.add_argument('--validation-prompts',type=int,default=8)
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--stop-after',type=int,help='Exercise interruption/resume without changing the run configuration')
    ap.add_argument('--fork-from',help='A completed run tag from which to extend the optimizer trajectory')
    ap.add_argument('--milestones',type=int,nargs='*',default=[])
    ap.add_argument('--compute-checkpoint-seconds',type=float)
    ap.add_argument('--deadline-epoch',type=float)
    args=ap.parse_args();cfg=json.loads(Path(args.config).read_text())
    if args.updates is not None:cfg['updates']=args.updates
    if args.seed is not None:cfg['seed']=args.seed
    cfg.update(method=args.method,placebo=args.placebo,reward=args.reward)
    lambda_schedule=parse_lambda_schedule(cfg)
    if lambda_schedule is not None and args.method!='double_centered':
        raise ValueError('lambda_schedule is supported for double-centered Temporal NFT')
    B=prompts_per_update(cfg,args.method)
    if B>1:  # documented in the run record; B == 1 configs are left untouched
        cfg.setdefault('batch_std','raw');cfg.setdefault('batch_norm',True)
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=ROOT/'results'/args.tag;out.mkdir(parents=True,exist_ok=True)
    if (out/'state.pt').exists() and not args.resume:raise RuntimeError('Run already exists; choose another tag or --resume')
    if (out/'summary.json').exists() and not args.resume:raise RuntimeError('Completed output must not be overwritten')
    from tnft.generator import NFTGenerator
    is_ddpo = args.method in DDPO_METHODS
    if is_ddpo:
        from tnft.ddpo import DDPOGenerator, train_group
        apply_ddpo_defaults(cfg)
        gen=DDPOGenerator(cfg)
    else:
        gen=NFTGenerator(cfg)
    # ACE-Step's mutable decoder cache is incompatible with HF activation recomputation
    # (101 vs 90 saved tensors). A direct microbatch-1 backward fits both GPU types.
    decoder=gen.model.decoder
    decoder.eval()
    reward_backend=make_reward(args.reward,cfg)
    prompts=json.loads((GCCA/f"data/manifests/prompts/{cfg['prompt_pool']}.json").read_text())
    val=json.loads((GCCA/f"data/manifests/prompts/{cfg.get('validation_pool', 'pilot_val')}.json").read_text())
    assert not ({p['ytid'] for p in prompts}&{p['ytid'] for p in val}),'Prompt leakage'
    schedule=torch.randperm(len(prompts),generator=torch.Generator().manual_seed(cfg['seed'])).tolist()
    opt=torch.optim.AdamW(gen.lora_params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    record={'config':cfg,'source_hashes':source_hash(),'gpu':torch.cuda.get_device_name(),
            'git_provenance':json.loads((ROOT/'VERSION.json').read_text()) if (ROOT/'VERSION.json').exists() else None,
            'acestep_code_version':gen.code_version(),
            'torch':torch.__version__,'base_checkpoint_sha256':gen.checkpoint_sha256,
            'prompt_sha256':hashlib.sha256((GCCA/f"data/manifests/prompts/{cfg['prompt_pool']}.json").read_bytes()).hexdigest(),
            'upstream_nft_commit':'cbb14f84b8312b620390dfcbe2fab69c1383b104',
            'sampler':'Flow SDE noise=0.7' if is_ddpo else 'stock Euler ODE',
            'evaluation_sampler':'stock Euler ODE', 'training_velocity':'conditional, no APG',
            'train_timesteps_per_sample':cfg['train_timesteps_per_sample'],
            'note':'Pilot subset of forward-noising timesteps, not full 50-timestep upstream budget'}
    step0=0;elapsed=0.;generated=0
    if args.resume and args.fork_from:
        raise ValueError("Choose either --resume or --fork-from")
    if args.resume or args.fork_from:
        if args.fork_from:
            if Path(args.fork_from).name!=args.fork_from or args.fork_from==args.tag:
                raise ValueError("Expected a separate run tag")
            parent=ROOT/'results'/args.fork_from
            if not (parent/'summary.json').is_file():
                raise RuntimeError("Source training is incomplete")
            state=torch.load(parent/'state.pt',map_location='cpu',weights_only=False)
            saved=state['record']
            former_cfg=dict(saved['config'])
            prior_budget=former_cfg.pop('updates')
            current_cfg={k:v for k,v in cfg.items() if k!='updates'}
            reason=fork_mismatch(saved,record,former_cfg,current_cfg,prior_budget,state['updates'],
                                 cfg['updates'],args.fork_from,args.method)
            if reason:
                raise RuntimeError(f"Source checkpoint cannot extend under the requested configuration ({reason})")
            record['parent_run']=args.fork_from
            shutil.copyfile(parent/'train_log.jsonl',out/'train_log.jsonl')
        else:
            state=torch.load(out/'state.pt',map_location='cpu',weights_only=False)
            if 'parent_run' in state['record']:
                record['parent_run']=state['record']['parent_run']
            if state['record']!=record:raise RuntimeError('Resume config/code/hardware/inputs mismatch')
        gen.assign(state['current']);gen.old_state=state['old'];opt.load_state_dict(state['optimizer'])
        restore_rng(state['rng']);step0=state['updates'];elapsed=state['elapsed_seconds'];generated=state['generated_samples']
        # Drop any incomplete log suffix after a crash between log and checkpoint.
        lp=out/'train_log.jsonl'
        if lp.exists():
            rr=[]
            for s in lp.read_text().splitlines():
                try:rr.append(json.loads(s))
                except json.JSONDecodeError:continue  # half-written tail line
            # Rows past the checkpoint go; the rewrite is atomic (temp file, then replace).
            kept=[r for r in rr if isinstance(r,dict) and 'update' in r and r['update']<=step0]
            tmp=lp.with_suffix('.jsonl.tmp');tmp.write_text(''.join(json.dumps(r)+'\n' for r in kept));tmp.replace(lp)
    json_write(out/'manifest.json',record)
    # Opt-in safety abort (configs/rubric_*.json): stop a run whose mean reference deviation over
    # its last abort_window_updates updates exceeds abort_reference_deviation (the A7 collapse
    # passed 0.05 at update 320; healthy R0 runs stay below 0.005). The window includes rows
    # inherited from a fork or resume. abort.json marks the run as final for the worker.
    abort_at=cfg.get('abort_reference_deviation')
    abort_window=int(cfg.get('abort_window_updates',20))
    recent=[]
    if abort_at is not None and (out/'train_log.jsonl').exists():
        recent=[json.loads(s).get('reference_deviation') for s in (out/'train_log.jsonl').read_text().splitlines() if s.strip()]
        recent=[x for x in recent if x is not None]
    stop=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop.__setitem__(0,True))
    signal.signal(signal.SIGINT,lambda *_:stop.__setitem__(0,True))
    start=time.time()
    def checkpoint(update):
        state={'record':record,'updates':update,'current':gen.capture(),'old':gen.old_state,
               'optimizer':opt.state_dict(),'rng':rng_state(),'elapsed_seconds':elapsed+time.time()-start,
               'generated_samples':generated}
        temp=out/'state.tmp.pt';torch.save(state,temp);temp.replace(out/'state.pt')
        return state
    def save_adapter(state, name):
        folder=out/'milestones'
        folder.mkdir(exist_ok=True)
        temp=folder/(name+'.tmp')
        torch.save({k:state[k] for k in ('record','updates','current','elapsed_seconds','generated_samples')},temp)
        temp.replace(folder/(name+'.pt'))
    if not 1<=cfg['train_timesteps_per_sample']<=cfg['steps']:
        raise ValueError("Training timestep count must fit the sampling grid")
    if args.deadline_epoch is not None and time.time()>=args.deadline_epoch:
        raise RuntimeError("Training deadline already reached")
    if B>1:round_prompts(prompts,schedule,step0,B)  # fail before the first rollout if B > pool
    def finish_round(update,row):
        """Log, checkpoint, milestones, stop and deadline, once per round. A round is atomic:
        resume re-runs an interrupted round from its start with identical seeds. True = stop."""
        if lambda_schedule is not None:
            row['lambda_local_applied']=lambda_at_update(cfg['lambda_local'],lambda_schedule,update)
        with (out/'train_log.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        state=checkpoint(update+1)
        if update+1 in args.milestones:
            save_adapter(state,f"update_{update+1:04d}")
        if (args.compute_checkpoint_seconds is not None and state["elapsed_seconds"]>=args.compute_checkpoint_seconds
                and not (out/'milestones/compute_matched.pt').exists()):
            save_adapter(state,'compute_matched')
        print(json.dumps({k:v for k,v in row.items() if k not in {'r','global_advantage'}}),flush=True)
        if abort_at is not None and row.get('reference_deviation') is not None:
            recent.append(row['reference_deviation'])
            window=recent[-abort_window:]
            if len(window)==abort_window and sum(window)/abort_window>abort_at:
                json_write(out/'abort.json',{'reason':'reference_deviation','update':update+1,
                           'mean_reference_deviation':sum(window)/abort_window,
                           'window_updates':abort_window,'threshold':abort_at})
                return True
        if stop[0] or (args.stop_after is not None and update+1>=args.stop_after):return True
        if args.deadline_epoch is not None and time.time()>=args.deadline_epoch and update+1<cfg['updates']:
            json_write(out/'deadline_stop.json',{'updates':update+1,'generated_samples':generated})
            return True
        return False
    def batch_round(update):
        """One R2 round of B > 1 prompts = one optimizer update (NFT only); returns its log row."""
        nonlocal generated
        t0=time.time();timer=PhaseTimer();G=cfg['group_size']
        ps=round_prompts(prompts,schedule,update,B)
        items=[];raw_rs=[];raw_masks=[]
        # Collect all B*G samples with the same rollout (old) policy: neither the optimizer nor
        # the old policy moves until the round is complete. Latents and conditioning wait on
        # the CPU (bit-exact copies) and return to the GPU only for their own microbatches.
        decoder.eval()
        for p in ps:
            group=[];rr=[];mm=[]
            for k in range(G):
                seed=seed_for(cfg['seed'],update,p['example_id'],k)
                clean,cond,audios=gen.sample(p['caption'],[seed])
                group.append((clean.to('cpu'),to_device(cond,'cpu')))
                audio,sr=audios[0]
                timer.lap('rollout')
                batch=reward_backend(audio[None],sample_rate=sr)
                rr.append(batch.values[0]);mm.append(batch.mask[0])
                timer.lap('reward')
            items.append(group);raw_rs.append(torch.stack(rr));raw_masks.append(torch.stack(mm))
        generated+=B*G
        agg=[aggregate(x,m,cfg['credit_resolution_seconds']) for x,m in zip(raw_rs,raw_masks)]
        r,mask=torch.stack([a[0] for a in agg]),torch.stack([a[1] for a in agg])
        frames=[group[0][0].shape[1] for group in items]
        mass=torch.stack([frame_mass(r.shape[-1],f,duration=cfg['duration'],
                          bin_seconds=cfg['credit_resolution_seconds']).expand_as(r[b]) for b,f in enumerate(frames)])
        credit_cfg=cfg if lambda_schedule is None else {
            **cfg,'lambda_local':lambda_at_update(cfg['lambda_local'],lambda_schedule,update)}
        w,stats=batch_credit(r,mask,mass,credit_cfg,args.method,args.placebo,
                             [placebo_seed(cfg['seed'],update,p['example_id'],B) for p in ps])
        mapped=[frame_map(w[b],frames[b],cfg['duration'],mask[b],bin_seconds=cfg['credit_resolution_seconds'])
                for b in range(B)]
        timestep_indices=[[
            torch.randperm(cfg['steps'],generator=torch.Generator().manual_seed(
                timestep_seed(cfg['seed'],update,b,k,B)))[:cfg['train_timesteps_per_sample']].tolist()
            for k in range(G)] for b in range(B)]
        timer.lap('credit')
        losses=[];deviations=[]
        opt.zero_grad(set_to_none=True)
        decoder.eval()  # eval mode still records LoRA gradients; dropout stays disabled
        for b in range(B):
            fw,fmask=mapped[b]
            for k,(clean,cond) in enumerate(items[b]):
                x0=clean.to('cuda');cond=to_device(cond,'cuda')
                js=timestep_indices[b][k]
                for j in js:
                    t=torch.tensor([gen.ts[j]],device='cuda')
                    ng=torch.Generator(device='cuda').manual_seed(noise_seed(cfg['seed'],update,b,k,j,B))
                    noise=torch.randn(x0.shape,generator=ng,device='cuda')
                    xt=(1-t[:,None,None])*x0+t[:,None,None]*noise
                    with torch.no_grad():
                        with gen.use_state(gen.old_state):old=gen.velocity(xt,t,cond).detach()
                        with gen.use_state(gen.reference_state):ref=gen.velocity(xt,t,cond).detach()
                    cur=gen.velocity(xt,t,cond)
                    loss,d=nft_loss(cur,old,ref,x0,xt,t,fw[k:k+1].to('cuda'),
                        beta=cfg['nft_beta'],adv_clip=cfg['adv_clip'],reference_coefficient=cfg['reference_coefficient'],
                        frame_valid=fmask[k:k+1].to('cuda'))
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite NFT loss')
                    # Sum over the round of loss/(B*G*t) = gradient of the batch-mean loss.
                    (loss/accumulation_scale(B,G,len(js))).backward()
                    losses.append(float(loss.detach()));deviations.append(float(d['reference_deviation']))
                    del cur,old,ref,loss
                del x0,cond
        timer.lap('forward_backward')
        # One clip, one AdamW step and one old-policy update per round.
        norm=torch.nn.utils.clip_grad_norm_(gen.lora_params,cfg['max_grad_norm'])
        if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradients')
        opt.step();decay=gen.update_old(update+1,cfg['old_decay_type'])
        timer.lap('optimizer')
        # Same keys as the single-group row, over the whole round (prompt-major B*G rows).
        return {'update':update+1,'prompt_id':ps[0]['example_id'],'prompt_ids':[p['example_id'] for p in ps],
             'loss':sum(losses)/len(losses),
             'R_mean':float(stats['global_reward'].mean()),'r':[x for rr in raw_rs for x in rr.tolist()],
             'global_advantage':stats['global_advantage'].tolist(),
             'local_advantage_rms':float(stats['local_advantage'].square().mean().sqrt()),
             'saturation_ratio':float(stats['saturation_ratio']),
             'temporal_weight_sd':float(w.std(-1,unbiased=False).mean()),
             'observed_reward_fraction':float(mask.float().mean()),
             'global_preservation_max_error':float(stats['preservation_error'].max()),
             'gradient_norm':float(norm),'reference_deviation':sum(deviations)/len(deviations) if deviations else None,
             'optimizer_updates':update+1,
             'old_decay':decay,'generated_samples':generated,'latent_shape':list(items[0][0][0].shape),
             'batch_std':cfg['batch_std'],'batch_norm':cfg['batch_norm'],
             'batch_reward_std':float(stats['batch_reward_std']),'batch_denom':float(stats['batch_denom']),
             'per_prompt_kappa':stats['per_prompt_kappa'].tolist(),
             'per_prompt_R_mean':stats['global_reward'].reshape(B,G).mean(-1).tolist(),
             'peak_vram_gib':torch.cuda.max_memory_allocated()/2**30,
             'update_seconds':time.time()-t0,'elapsed_seconds':elapsed+time.time()-start,
             **timer.log(),**round_counters(cfg,generated,B,update)}
    for update in range(step0,cfg['updates']):
        if B>1:
            if finish_round(update,batch_round(update)):return
            continue
        t0=time.time();p=prompts[schedule[update%len(schedule)]]
        timer=PhaseTimer()
        items=[];rs=[];masks=[];trajectories=[]
        # Every group uses one prompt and four independent generated samples.
        decoder.eval()
        for k in range(cfg['group_size']):
            seed=seed_for(cfg['seed'],update,p['example_id'],k)
            if is_ddpo:
                tr=gen.trajectory(p['caption'],seed)
                trajectories.append(tr)
                clean,cond=tr.xs[-1][None],tr.cond
                audio,sr=tr.audio,tr.sample_rate
            else:
                clean,cond,audios=gen.sample(p['caption'],[seed])
                audio,sr=audios[0]
            timer.lap('rollout')
            batch=reward_backend(audio[None],sample_rate=sr)
            r,m=batch.values[0],batch.mask[0]
            items.append((clean,cond));rs.append(r);masks.append(m)
            timer.lap('reward')
        generated+=cfg['group_size']
        raw_r,raw_mask=torch.stack(rs),torch.stack(masks)
        r,mask=aggregate(raw_r,raw_mask,cfg['credit_resolution_seconds'])
        observed=mask
        noise=cfg.get('reward_noise',{})
        if noise:
            from tnft.reward_noise import perturb_rewards
            r,observed=perturb_rewards(r,mask,noise['kind'],noise['strength'],
                seed_for(cfg['seed'],update,'reward_noise'),noise.get('preserve_global',True))
        smoothing=cfg.get('smoothing','none')
        if smoothing in {'coarse_multiscale','fine_multiscale'}:
            from tnft.reward_noise import multiscale_rewards
            if not mask.all() or cfg['credit_resolution_seconds']!=1 or r.shape[-1]!=30:
                raise ValueError('Weighted multi-scale arms require complete 30-second 1 Hz rewards')
            r=multiscale_rewards(r,smoothing)
            smoothing='none'
        frames=items[0][0].shape[1]
        mass=frame_mass(r.shape[-1],frames,duration=cfg['duration'],bin_seconds=cfg['credit_resolution_seconds']).expand_as(r)
        mapping=cfg.get('mapping', 'projection' if args.method=='global_preserving' else 'clip')
        credit_method = DDPO_CREDIT.get(args.method,args.method)
        strength=lambda_at_update(cfg['lambda_local'],lambda_schedule,update)
        w,stats=credit_weights(r,mask,mass,method=credit_method,strength=strength,
            adv_clip=cfg['adv_clip'],mapping=mapping,placebo=args.placebo,seed=seed_for(cfg['seed'],update,'placebo'),
            normalization=cfg.get('normalization','global'),smoothing=smoothing,
            shift_bins=cfg.get('shift_bins',5))
        fw,fmask=frame_map(w,frames,cfg['duration'],mask,bin_seconds=cfg['credit_resolution_seconds'])
        timestep_indices = [
            torch.randperm(cfg['steps'],generator=torch.Generator().manual_seed(
                seed_for(cfg['seed'],update,k,'timestep')))[:cfg['train_timesteps_per_sample']].tolist()
            for k in range(cfg['group_size'])
        ]
        timer.lap('credit')
        ddpo_metrics = {}
        losses = []
        deviations = []
        if is_ddpo:
            if not bool(raw_mask.all()) or len(trajectories[0].bounds)!=r.shape[-1]:
                raise RuntimeError("DDPO baseline expects valid rewards covering each action block")
            ddpo_metrics = train_group(gen,opt,trajectories,timestep_indices,stats,cfg,args.method)
            losses = [ddpo_metrics['loss']]
            norm = ddpo_metrics['gradient_norm']
            decay = None
        opt.zero_grad(set_to_none=True)
        decoder.eval()  # eval mode still records LoRA gradients; dropout stays disabled
        for k,(clean,cond) in enumerate(items if not is_ddpo else []):
            x0=clean.to('cuda')
            js=timestep_indices[k]
            for j in js:
                t=torch.tensor([gen.ts[j]],device='cuda')
                ng=torch.Generator(device='cuda').manual_seed(seed_for(cfg['seed'],update,k,j,'noise'))
                noise=torch.randn(x0.shape,generator=ng,device='cuda')
                xt=(1-t[:,None,None])*x0+t[:,None,None]*noise
                with torch.no_grad():
                    with gen.use_state(gen.old_state):old=gen.velocity(xt,t,cond).detach()
                    with gen.use_state(gen.reference_state):ref=gen.velocity(xt,t,cond).detach()
                cur=gen.velocity(xt,t,cond)
                loss,d=nft_loss(cur,old,ref,x0,xt,t,fw[k:k+1].to('cuda'),
                    beta=cfg['nft_beta'],adv_clip=cfg['adv_clip'],reference_coefficient=cfg['reference_coefficient'],
                    frame_valid=fmask[k:k+1].to('cuda'))
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite NFT loss')
                (loss/(cfg['group_size']*len(js))).backward()
                losses.append(float(loss.detach()));deviations.append(float(d['reference_deviation']))
                del cur,old,ref,loss
        timer.lap('forward_backward')  # DDPO: train_group (with its own optimizer steps) is here
        if not is_ddpo:
            norm=torch.nn.utils.clip_grad_norm_(gen.lora_params,cfg['max_grad_norm'])
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradients')
            opt.step();decay=gen.update_old(update+1,cfg['old_decay_type'])
        timer.lap('optimizer')
        row={'update':update+1,'prompt_id':p['example_id'],'loss':sum(losses)/len(losses),
             'R_mean':float(stats['global_reward'].mean()),'r':raw_r.tolist(),
             'global_advantage':stats['global_advantage'].tolist(),
             'local_advantage_rms':float(stats['local_advantage'].square().mean().sqrt()),
             'saturation_ratio':float(stats['saturation_ratio']),
             'temporal_weight_sd':float(w.std(-1,unbiased=False).mean()),
             'observed_reward_fraction':float(observed.float().mean()),
             'global_preservation_max_error':float(stats['preservation_error'].max()),
             'gradient_norm':float(norm),'reference_deviation':sum(deviations)/len(deviations) if deviations else None,
             'optimizer_updates':(update+1)*(cfg['ddpo_passes'] if is_ddpo else 1),
             'old_decay':decay,'generated_samples':generated,'latent_shape':list(items[0][0].shape),
             'peak_vram_gib':torch.cuda.max_memory_allocated()/2**30,
             'update_seconds':time.time()-t0,'elapsed_seconds':elapsed+time.time()-start,**ddpo_metrics}
        row.update({**timer.log(),**round_counters(cfg,generated,1,update,is_ddpo)})  # log only
        if finish_round(update,row):return
    checkpoint(cfg['updates'])
    decoder.eval()
    if args.validation_prompts:
        evaluate(gen,reward_backend,cfg,out,args.validation_prompts,args.reward)
    state=torch.load(out/'state.pt',map_location='cpu',weights_only=False)
    json_write(out/'summary.json',{'complete':True,'updates':cfg['updates'],'generated_samples':generated,
        'gpu':record['gpu'],'elapsed_seconds':state['elapsed_seconds'],
        'gpu_hours':state['elapsed_seconds']/3600,'evaluation':'validation' if args.validation_prompts else 'separate evaluation job',
        'reward':args.reward,'method':args.method,'placebo':args.placebo})


if __name__=='__main__':main()
