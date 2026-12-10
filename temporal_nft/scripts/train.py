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
    ap.add_argument('--method',choices=['standard','direct','direct_additive','clip_centered','group_centered','double_centered','global_preserving','ddpo','local_ddpo'],required=True)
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
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']);random.seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=ROOT/'results'/args.tag;out.mkdir(parents=True,exist_ok=True)
    if (out/'state.pt').exists() and not args.resume:raise RuntimeError('Run already exists; choose another tag or --resume')
    if (out/'summary.json').exists() and not args.resume:raise RuntimeError('Completed output must not be overwritten')
    from tnft.generator import NFTGenerator
    is_ddpo = args.method in {'ddpo', 'local_ddpo'}
    if is_ddpo:
        from tnft.ddpo import DDPOGenerator, train_group
        cfg.update(ddpo_passes=2, ddpo_clip=1e-4, ddpo_kl_beta=.04)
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
            unchanged = {k for k in record if k not in {'config','source_hashes','git_provenance'}}
            hashed = {k:v for k,v in saved['source_hashes'].items() if k!='scripts/train.py'}
            former_cfg=dict(saved['config'])
            prior_budget=former_cfg.pop('updates')
            current_cfg={k:v for k,v in cfg.items() if k!='updates'}
            provenance=saved['git_provenance'] or {}
            known_formal=provenance.get('commit','').startswith('12f754f1f209') and args.fork_from.startswith('formal_')
            same_source = saved['source_hashes']==record['source_hashes']
            if (any(saved.get(k)!=record[k] for k in unchanged) or not (known_formal or same_source)
                    or any(record['source_hashes'].get(k)!=v for k,v in hashed.items())
                    or former_cfg!=current_cfg or prior_budget!=state['updates']
                    or cfg['updates']<=prior_budget):
                raise RuntimeError("Source checkpoint cannot extend under the requested configuration")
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
            rr=[json.loads(s) for s in lp.read_text().splitlines() if s.strip()]
            lp.write_text(''.join(json.dumps(r)+'\n' for r in rr if r['update']<=step0))
    json_write(out/'manifest.json',record)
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
    for update in range(step0,cfg['updates']):
        t0=time.time();p=prompts[schedule[update%len(schedule)]]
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
            batch=reward_backend(audio[None],sample_rate=sr)
            r,m=batch.values[0],batch.mask[0]
            items.append((clean,cond));rs.append(r);masks.append(m)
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
        credit_method = {'ddpo':'standard','local_ddpo':'double_centered'}.get(args.method,args.method)
        w,stats=credit_weights(r,mask,mass,method=credit_method,strength=cfg['lambda_local'],
            adv_clip=cfg['adv_clip'],mapping=mapping,placebo=args.placebo,seed=seed_for(cfg['seed'],update,'placebo'),
            normalization=cfg.get('normalization','global'),smoothing=smoothing,
            shift_bins=cfg.get('shift_bins',5))
        fw,fmask=frame_map(w,frames,cfg['duration'],mask,bin_seconds=cfg['credit_resolution_seconds'])
        timestep_indices = [
            torch.randperm(cfg['steps'],generator=torch.Generator().manual_seed(
                seed_for(cfg['seed'],update,k,'timestep')))[:cfg['train_timesteps_per_sample']].tolist()
            for k in range(cfg['group_size'])
        ]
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
        if not is_ddpo:
            norm=torch.nn.utils.clip_grad_norm_(gen.lora_params,cfg['max_grad_norm'])
            if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradients')
            opt.step();decay=gen.update_old(update+1,cfg['old_decay_type'])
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
        with (out/'train_log.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        state=checkpoint(update+1)
        if update+1 in args.milestones:
            save_adapter(state,f"update_{update+1:04d}")
        if (args.compute_checkpoint_seconds is not None and state["elapsed_seconds"]>=args.compute_checkpoint_seconds
                and not (out/'milestones/compute_matched.pt').exists()):
            save_adapter(state,'compute_matched')
        print(json.dumps({k:v for k,v in row.items() if k not in {'r','global_advantage'}}),flush=True)
        if stop[0] or (args.stop_after is not None and update+1>=args.stop_after):return
        if args.deadline_epoch is not None and time.time()>=args.deadline_epoch and update+1<cfg['updates']:
            json_write(out/'deadline_stop.json',{'updates':update+1,'generated_samples':generated})
            return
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
