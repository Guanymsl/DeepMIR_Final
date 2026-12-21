"""Paired one-step NFT interventions using immutable checkpoints and real AdamW moments.

Default target (no `run` key): the formal-config R03 run ext/R03_nft_rep5090/runs/diffusion_nft, checked against the
formal training fingerprint and T.code_record() (P2_B3_NFT_exact_s42 / _v2, unchanged).

Extension-run target (PHASE2_W25I_PREREG, B3 cross-seed): YAML keys
  run: <ID>                 a train_variant NFT experiment; its checkpoints are read from ext/<ID>/run (read-only)
  run_overrides: {...}      exactly the `overrides` of ext/experiments/<ID>.yaml and of the run's accepted STATUS
The training config is train_variant.apply_overrides(formal, diffusion_nft, run_overrides, n_train) - what
train_variant.plan() resolves for that run - so the fingerprint, the LoRA init seed (lora.init_seed = seed) and the
replayed hyper-parameters (formal c, clip, beta, max_grad_norm) are the run's own. The policy is built and reset from
that config exactly as train_variant.run() does before ExtTrainer trains. The checkpoint code map must equal
train_variant.ext_code_record() of this runtime (ExtTrainer stores that record; this module is not part of it). Every
other check (train STATUS PASS with the checkpoint sha256, META, format, method, round, data lock, reference adapter,
smoke False, LoRA sha256, old-adapter layout, AdamW moments) is the default one. No retry lineage (prior_attempt).
"""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path

import torch

import common as C
from ext import result


METHOD = 'diffusion_nft'
COEFFICIENTS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
RUN_ID = re.compile(r'[A-Za-z0-9_]{1,64}')


def flat(tensors):
    return torch.cat([tensor.detach().flatten().float() for tensor in tensors])


def vector_metrics(a, b):
    norm_a, norm_b = float(a.norm()), float(b.norm())
    inner = float(a.dot(b))
    return {'left_norm': norm_a, 'right_norm': norm_b, 'dot': inner,
            'cosine': max(-1.0, min(1.0, inner / (norm_a * norm_b))) if norm_a and norm_b else None}


def exact_gradient(loss, parameters, *, retain_graph=False):
    values = torch.autograd.grad(loss, parameters, retain_graph=retain_graph, allow_unused=True)
    return flat(v if v is not None else torch.zeros_like(p) for p, v in zip(parameters, values, strict=True))


def extension_target(base, exp, method=METHOD):
    """(training config, run folder) of the extension run named by exp['run'], after strict provenance checks of the
    run's YAML and accepted experiment STATUS (no GPU work, nothing written). method: the trained algorithm (default
    diffusion_nft; ext/ddpo_checkpoint_step.py passes its target method)."""
    from ext import run_ext
    from ext.train_variant import METHOD_ALIASES, apply_overrides

    run_id, overrides = exp.get('run'), exp.get('run_overrides')
    if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
        raise ValueError(f'Invalid target run id {run_id!r}')
    if not isinstance(overrides, dict) or not overrides:
        raise ValueError('run_overrides must be the non-empty overrides mapping of the target run')
    spec = run_ext.load_experiment(run_id)
    if (spec.get('type') != 'train_variant' or METHOD_ALIASES.get(str(spec.get('method'))) != method
            or spec.get('variants') or dict(spec.get('overrides') or {}) != overrides):
        name = 'an NFT' if method == METHOD else f'a {method}'
        raise ValueError(f'{run_id} is not {name} train_variant run with exactly these overrides')
    cfg = apply_overrides(base, method, overrides, n_train=len(C.load_split(base, 'train')))
    fingerprint = C.train_fingerprint(cfg)
    status = C.read_json(C.path(base, 'ext', run_id, 'STATUS.json')) or {}
    record = status.get('result') or {}
    if (status.get('state') != 'PASS' or status.get('experiment') != run_id or status.get('failed')
            or status.get('mock_rm') is not False or status.get('limited') is not False
            or record.get('method') != method or record.get('train_fingerprint') != fingerprint
            or record.get('overrides') != overrides or record.get('run_dir') != f'ext/{run_id}/run'):
        raise ValueError(f'{run_id} has no accepted PASS record for these overrides and training fingerprint')
    return cfg, C.path(base, 'ext', run_id, 'run')


def checked_checkpoint(cfg, run_dir, round_index, policy, code=None, method=METHOD):
    """code: the expected checkpoint code map (None = T.code_record(), the formal Trainer's record), or a callable
    record -> list of problems (the pinned-trainer rule of ext/ddpo_checkpoint_step.py; [] = accepted). method: the
    trained algorithm (default diffusion_nft)."""
    import train as T

    folder = run_dir / 'checkpoints' / T.ckpt_name(round_index)
    meta = T.complete_checkpoint(folder)
    status = C.read_json(run_dir / 'STATUS.json') or {}
    if not meta or status.get('state') != 'PASS' or status.get('checkpoints', {}).get(folder.name) != meta['state_sha256']:
        raise ValueError(f'Checkpoint {folder.name} has no matching PASS and checksum')
    state = torch.load(folder / 'state.pt', map_location='cpu', weights_only=False)
    expected = {'format': T.FORMAT, 'method': method, 'round': round_index,
                'fingerprint': C.train_fingerprint(cfg), 'data_lock_sha256': cfg['_lock_sha256'],
                'reference_sha256': policy.lora_sha256(policy.reference_state)}
    if not callable(code):
        expected['code_sha256'] = T.code_record() if code is None else code
    failed = [key for key, value in expected.items() if state.get(key) != value]
    problems = code(state.get('code_sha256')) if callable(code) else []
    if problems:
        failed.append('code_sha256')
    if failed or state.get('smoke') or policy.lora_sha256(state['lora']) != meta['lora_sha256']:
        raise ValueError(f'Checkpoint {folder.name} differs from the approved protocol: {failed}'
                         + (f' ({"; ".join(problems)})' if problems else ''))
    if set(state['old_lora']) != set(state['lora']):
        raise ValueError('The checkpoint old adapter has a different parameter layout')
    return state, meta['state_sha256']


def restore_adapter(policy, state):
    policy.assign(state['lora'])
    policy.old_state = {name: tensor.clone() for name, tensor in state['old_lora'].items()}


def optimizer_for(policy, state):
    parameters = list(policy.lora_params)
    optimizer = torch.optim.AdamW(parameters, lr=float(state['lr']))
    optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
    groups = [p for group in optimizer.param_groups for p in group['params']]
    if list(map(id, groups)) != list(map(id, parameters)) or not all(p.requires_grad and p.dtype == torch.float32 for p in groups):
        raise ValueError('Optimizer parameter groups do not match the trainable FP32 LoRA tensors')
    if state['round'] and (len(optimizer.state) != len(parameters) or any(
            {'step', 'exp_avg', 'exp_avg_sq'} - set(optimizer.state[p]) for p in parameters)):
        raise ValueError('An AdamW moment is missing from the checkpoint')
    return optimizer


def make_cohort(cfg, policy, reward, state, prompts, indices, log):
    import train as T
    from algorithms import group_advantages
    from algorithms.diffusion_nft import nft_weights

    tc = cfg['train']
    restore_adapter(policy, state)
    cohort = []
    for row in prompts:
        pid = row['sample_id']
        seeds = [C.seed_for('expr4_b3_fixed', pid, k) for k in range(tc['group_size'])]
        items, waves = [], []
        for seed in seeds:
            (clean, cond, audios), _ = T.with_retries(lambda: policy.sample(row['gen_prompt'], [seed], old=True),
                                                     int(tc['gen_retries']), log, 'B3 fixed rollout')
            audio, rate = audios[0]
            T.check_audio(audio, rate, cfg)
            items.append((clean.detach().cpu(), cond))
            waves.append(audio.float())
        scores = reward.score(torch.stack(waves), rate, [row[tc['reward']['text_field']]] * len(items))
        advantages, _, _ = group_advantages(scores, float(tc['advantage']['eps']))
        weights = nft_weights(advantages, float(tc['advantage']['clip']))
        steps = [list(indices) for _ in items]
        noise = [{j: C.seed_for('expr4_b3_fixed', pid, k, j, 'noise') for j in indices}
                 for k in range(len(items))]
        cohort.append((items, weights, steps, noise, seeds))
    return cohort


def components(policy, cohort_item, train):
    from algorithms.diffusion_nft import nft_loss

    items, weights, steps, noise, _ = cohort_item
    pars, device = tuple(policy.lora_params), policy.device
    by_step = {}
    for i, (clean, cond) in enumerate(items):
        x0 = clean.to(device)
        for j in steps[i]:
            t = torch.tensor([policy.ts[j]], device=device)
            generator = torch.Generator(device=device).manual_seed(noise[i][j])
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * torch.randn(x0.shape, generator=generator, device=device)
            with torch.no_grad():
                with policy.use_state(policy.old_state):
                    old = policy.velocity(xt, t, cond).detach()
                with policy.use_state(policy.reference_state):
                    reference = policy.velocity(xt, t, cond).detach()
            current = policy.velocity(xt, t, cond)
            loss, _ = nft_loss(current, old, reference, x0, xt, t, weights[i:i+1].to(device),
                               beta=float(train['diffusion_nft']['beta']), adv_clip=float(train['advantage']['clip']),
                               reference_coefficient=0.0)
            ref_loss = (current - reference).square().mean()
            a = exact_gradient(loss, pars, retain_graph=True)
            b = exact_gradient(ref_loss, pars)
            if j not in by_step:
                by_step[j] = (a, b)
            else:
                by_step[j][0].add_(a)
                by_step[j][1].add_(b)
    return {j: (a / len(items), b / len(items)) for j, (a, b) in by_step.items()}


def replay_step(policy, state, cohort_item, train, coefficient, capture=False):
    from algorithms.diffusion_nft import nft_update

    restore_adapter(policy, state)
    start = flat(policy.lora_params)
    optimizer = optimizer_for(policy, state)
    items, weights, steps, noise, _ = cohort_item
    settings = dict(train['diffusion_nft'], reference_coefficient=coefficient)
    metrics = nft_update(policy, optimizer, items, weights, steps, noise, settings,
                         float(train['advantage']['clip']), float(train['max_grad_norm']), state['round'] + 1)
    displacement = flat(policy.lora_params) - start
    post_clip = flat(p.grad if p.grad is not None else torch.zeros_like(p) for p in policy.lora_params)
    if metrics['optimizer_steps'] != 1 or metrics['backward_calls'] != sum(map(len, steps)):
        raise RuntimeError('Real NFT update changed its gradient accumulation or optimizer-step count')
    steps_after = {int(values['step'].item()) for values in optimizer.state.values()}
    if steps_after != {state['round'] + 1}:
        raise RuntimeError(f'AdamW moments stepped to {steps_after}, expected {state["round"] + 1}')
    if not torch.isfinite(displacement).all() or not torch.isfinite(post_clip).all():
        raise RuntimeError('Non-finite gradient or displacement in actual NFT update')
    if policy.lora_sha256(policy.reference_state) != state['reference_sha256']:
        raise RuntimeError('Reference adapter changed during the replay')
    if int(settings['old_decay_type']) == 1:
        expected_decay = min(0.5, (state['round'] + 1) * 0.001)
        updated = policy.capture()
        expected_old = {key: value.clone().mul_(expected_decay).add_(updated[key], alpha=1 - expected_decay)
                        for key, value in state['old_lora'].items()}
        if metrics['nft_old_decay'] != expected_decay or policy.lora_sha256(expected_old) != policy.lora_sha256(policy.old_state):
            raise RuntimeError('Replayed old adapter did not obey the saved-policy update rule')
    return displacement, post_clip if capture else None, {
        'coefficient': coefficient, 'pre_clip_norm': metrics['grad_norm'], 'post_clip_norm': float(post_clip.norm()),
        'update_norm': float(displacement.norm()), 'optimizer_step': state['round'] + 1,
        'old_decay': metrics['nft_old_decay'], 'backward_calls': metrics['backward_calls'],
    }


def audit_prompt(policy, state, batch, train, replay):
    restore_adapter(policy, state)
    parts = components(policy, batch, train)
    geometry = {j: dict(vector_metrics(a, b), timestep=float(policy.ts[j])) for j, (a, b) in parts.items()}
    one = next(iter(parts.values()))
    policy_g = sum((a for a, _ in parts.values()), torch.zeros_like(one[0])) / len(parts)
    ref_g = sum((b for _, b in parts.values()), torch.zeros_like(one[1])) / len(parts)
    update_rows = []
    replay_error = None
    if replay:
        zero = None
        for coefficient in COEFFICIENTS:
            displacement, gradient, row = replay_step(policy, state, batch, train, coefficient, capture=True)
            if zero is None:
                zero = displacement.clone()
            row['vs_zero'] = vector_metrics(displacement, zero)
            row['difference_norm_vs_zero'] = float((displacement - zero).norm())
            row['first_order_policy'] = float(policy_g.dot(displacement))
            row['first_order_reference'] = float(ref_g.dot(displacement))
            for j, (a, b) in parts.items():
                geometry[j].setdefault('first_order_replay', []).append({
                    'coefficient': coefficient, 'policy': float(a.dot(displacement)), 'reference': float(b.dot(displacement))})
            if coefficient == float(train['diffusion_nft']['reference_coefficient']):
                reconstructed = policy_g + coefficient * ref_g
                scale = min(1.0, float(train['max_grad_norm']) / (float(reconstructed.norm()) + 1e-6))
                denominator = float(policy_g.norm()) + coefficient * float(ref_g.norm())
                replay_error = float((reconstructed * scale - gradient).norm()) / max(denominator, 1e-12)
            update_rows.append(row)
    return {'by_timestep': geometry, 'pooled': vector_metrics(policy_g, ref_g), 'replays': update_rows,
            'formal_clip_gradient_relative_error': replay_error}


def run(cfg, exp, out, log=print):
    import reward as R
    from algorithms.policy import build_policy
    from ext import is_limited, run_flags
    from ext.train_variant import ext_code_record, formal_base, reset_policy

    if is_limited(cfg) or run_flags(cfg)['mock_rm']:
        raise ValueError('This real-checkpoint run requires the approved full design and M3 scorer')
    base = formal_base(cfg)
    base['_lock_sha256'] = C.verify_lock(base)['sha256']
    prior = exp.get('prior_attempt')
    target_id = exp.get('run')
    if target_id is None and 'run_overrides' in exp:
        raise ValueError('run_overrides needs run')
    if target_id is not None and prior is not None:
        raise ValueError('An extension-run target has no retry lineage')
    if prior is not None:
        if prior != 'P2_B3_NFT_exact_s42':
            raise ValueError('Unexpected retry lineage')
        previous = C.read_json(C.path(base, 'ext', prior, 'STATUS.json')) or {}
        if previous.get('state') != 'FAIL' or 'code_sha256' not in previous.get('error', ''):
            raise ValueError('The code-provenance retry requires the recorded pre-rollout failure')
    if target_id is None:
        target, run_dir, code = base, C.path(base, 'ext', 'R03_nft_rep5090', 'runs', METHOD), None
    else:
        (target, run_dir), code = extension_target(base, exp), ext_code_record()
    train = target['train']
    indices = tuple(exp['grid_indices'])
    rounds = tuple(exp['rounds'])
    if (len(indices) != train['train_timesteps_per_sample'] or len(set(indices)) != len(indices)
            or not all(0 <= j < train['acestep']['steps'] for j in indices) or 0 not in rounds):
        raise ValueError('Invalid fixed training-timestep grid or checkpoint rounds')
    design = C.train_sequence(C.load_split(base, 'train'))[:int(exp['n_prompts'])]
    n_replayed = int(exp['replay_prompts'])
    if len(design) != exp['n_prompts'] or not 1 <= n_replayed <= len(design):
        raise ValueError('Invalid development prompt counts')
    policy = build_policy(target)
    reset_policy(policy, target, int(train['lora']['init_seed']))
    frozen = policy.frozen_hashes()
    if frozen.get('non_lora_requires_grad', 0):
        raise RuntimeError('Frozen model exposes trainable non-LoRA parameters')
    states = {j: checked_checkpoint(target, run_dir, j, policy, code) for j in rounds}
    reward = R.build_reward(target, mock=False)
    try:
        cohort = make_cohort(target, policy, reward, states[0][0], design, indices, log)
    finally:
        reward.close()
    reports = {}
    for j in rounds:
        state, sha = states[j]
        log(f'B3 checkpoint {j}, fixed development cohort of {len(cohort)} prompts')
        reports[j] = {'checkpoint_sha256': sha, 'current_sha256': policy.lora_sha256(state['lora']),
                      'old_sha256': policy.lora_sha256(state['old_lora']), 'reference_sha256': state['reference_sha256'],
                      'prompts': [audit_prompt(policy, state, batch, train, i < n_replayed) for i, batch in enumerate(cohort)]}
    if policy.frozen_hashes() != frozen:
        raise RuntimeError('Frozen model weights changed in the diagnostic')
    errors = [r['formal_clip_gradient_relative_error'] for state in reports.values() for r in state['prompts']
              if r['formal_clip_gradient_relative_error'] is not None]
    tol = float(exp['linearity_tolerance'])
    passed = len(errors) == n_replayed * len(rounds) and all(math.isfinite(e) and e <= tol for e in errors)
    record = Path(out) / 'checkpoint_step.json'
    body = {'design': 'Paired on fixed round-0 old-policy rollouts, M3 scores, noise and grid. Each coefficient is a separate real one-step replay from the same checkpoint and moments.',
            'checkpoints': reports, 'max_linearity_error': max(errors, default=None), 'tolerance': tol,
            'data_lock_sha256': base['_lock_sha256'], 'fixed_seeds': [v[-1] for v in cohort],
            'prior_attempt': prior}
    if target_id is not None:
        body['target_run'] = {'run': target_id, 'run_dir': C.rel(base, run_dir), 'overrides': exp['run_overrides'],
                              'train_fingerprint': C.train_fingerprint(target),
                              'lora_init_seed': int(train['lora']['init_seed']),
                              'formal_reference_coefficient': float(train['diffusion_nft']['reference_coefficient']),
                              'code_record': 'train_variant.ext_code_record'}
    C.write_json(record, body)
    counts = {'checkpoints': len(reports), 'prompts_per_checkpoint': len(cohort), 'timesteps_per_clip': len(indices),
              'replays': sum(len(item['replays']) for s in reports.values() for item in s['prompts'])}
    return result(counts, exp['expected'], failed=[] if passed else ['formal_gradient_linearity'], outputs=[record],
                  max_linearity_error=max(errors, default=None), fixed_cohort=True)
