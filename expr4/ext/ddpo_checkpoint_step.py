"""DDPO B3: paired one-step gradient decomposition of DDPO checkpoints with the real saved AdamW moments
(ext/docs/PHASE2_DDPO_B3_PREREG.md). It is the DDPO target of the NFT B3 (ext/nft_checkpoint_step.py) and reuses its
provenance checks (extension_target, checked_checkpoint with the target method), flat / exact_gradient /
vector_metrics, restore_adapter and optimizer_for (true moments, step count, betas, eps, weight decay; never SGD).
It also gives NFT checkpoints the shared off-policy input bank (target_method: diffusion_nft, inputs: [bank]); the NFT
on-policy B3 stays nft_checkpoint_step.

Target (exactly one; read-only):
  run: <ID>, run_overrides     a train_variant run (checkpoints ext/<ID>/run): nft_checkpoint_step.extension_target with
                               the target method (YAML type / method / overrides, accepted ext STATUS, fingerprint).
                               Only PLAIN_OVERRIDES (seed, schedule, learning rate, the method's own coefficient): runs
                               with ExtTrainer hooks (adaptive reference, prompt / timestep sampling, advantage
                               estimators, reward correction, backend, old decay) are refused, because the replay is the
                               plain update with the config coefficient, loss_scale 1 and formal group advantages.
  formal_run_dir: <rel>        a formal-Trainer run folder, runs/<method> or ext/<ID>/runs/<method> (the R0x hardware
                               replications), with the formal config.
  target_method                ddpo | diffusion_nft.

Trainer provenance (trainer_code_sha256, pinned in the YAML). The NFT B3 requires the checkpoint code map to EQUAL the
runtime record, i.e. a runtime bundle per trainer version. Here every checkpoint code map must instead
  (1) hash to trainer_code_sha256 (sha256 of the canonical JSON map, the hash train_variant.write_ext_status uses);
  (2) name exactly the files of the runtime record of its trainer (T.code_record() for a formal run,
      train_variant.ext_code_record() for an extension run);
  (3) equal the runtime on every file the replay executes, i.e. every file except ORCHESTRATION (train.py, ext/*.py)
      and the other method's update module, or differ only by a REVIEWED_EQUIVALENT version (the formal-run
      algorithms/ddpo.py / diffusion_nft.py, which differ from the current files only by the loss_scale hook whose
      default 1.0 is the identity).
Allowed differences are written to the output (code_differences). Every other check is checked_checkpoint (PASS +
sha256, format, method, round, fingerprint, data lock, reference adapter, smoke, LoRA sha256, old-adapter layout).

Inputs: the first n_prompts prompts of the formal train order (the NFT B3 prompts), G clips per prompt with the NFT B3
rollout seeds seed_for("expr4_b3_fixed", sample_id, k), the fixed grid `grid_indices` for every clip. DDPO index j is
the transition x_j -> x_j+1 (t_j -> t_j+1), the NFT index j the forward-noising time t_j.
  on_policy (DDPO)   Flow-SDE trajectories regenerated at each checkpoint under its own LoRA (what round R+1 would
                     sample; same seeds, hence the same SDE noise draws), M3 scores, formal group advantages. The real
                     ddpo_update (reference means, old log-probabilities, rollout parity, first-pass and std guards) is
                     replayed for every beta of DDPO_COEFFICIENTS from the same checkpoint and moments. Round 0 reuses
                     the bank (the round-0 adapter is the reference adapter, checked by sha256).
  bank (OFF-POLICY)  Flow-SDE trajectories of the reference adapter (B = 0: the Base model) for the same prompts and
                     seeds, generated once and reused at every checkpoint: DDPO transitions (x_j, x_j+1) and the final
                     latent x_K as the NFT clean sample, NFT forward noise seed_for("expr4_b3_fixed", sample_id, k, j,
                     "noise") (the NFT B3 noise keys). For a trained checkpoint this is NOT its on-policy gradient: DDPO
                     takes old := current (ratio 1, the score-function gradient at theta on Base transitions) and its
                     AdamW step is the true optimizer step (restored moments) applied to that gradient (the real
                     ddpo_update would stop at its rollout-parity guard by design); NFT replays the real nft_update.
Gradients per checkpoint, prompt and grid index j (summed over the G clips and divided by G, as the backward does):
  policy    the method's own policy loss: DDPO the clipped-ratio PPO surrogate as implemented (ppo_loss); NFT nft_loss
            with c = 0 (nft_checkpoint_step.components);
  kl        KL_j = mean ||mu_theta - mu_ref||^2 / (2 sigma_j^2) on the SDE state x_j (unweighted; DDPO's regularizer);
  mse_sde   mean ||v_theta - v_ref||^2 on the same SDE state, from the same forward pass. The Flow-SDE mean is affine in
            v, mu_theta - mu_ref = alpha_j (v_theta - v_ref), so KL_j = kappa_j MSE_j with kappa_j = alpha_j^2 /
            (2 sigma_j^2); alpha_j, sigma_j are read from policy.transition (kl_over_kappa_mse records the ratio; not gated);
  msefwd    (bank) mean ||v_theta - v_ref||^2 at the NFT forward-noised state (1 - t_j) x_K + t_j eps (NFT's
            regularizer, nft_checkpoint_step.components' reference term).
The method's regularizer is kl (DDPO) / msefwd (NFT); total = policy + coefficient * regularizer; the pooled gradient
is the mean over the grid. Each replay records pre / post clip norms, the clip scale, the displacement vs the
coefficient-0 replay, first-order terms, the linear-reconstruction error of the post-clip gradient, and the analytic
AdamW decomposition at the restored moments (weight decay -lr wd p0, history -lr/bc1 b1 m_prev / denom, current
gradient -lr/bc1 (1 - b1) g / denom split into its policy and regularizer parts at the realised denominator, plus the
fresh-moment counterfactual); its sum is checked against the real step (adamw_analytic_rel_error).
PASS: counts == expected; every REAL replay (DDPO on-policy ddpo_update, NFT bank nft_update) at EVERY coefficient has
reconstruction error ||s raw - post|| / ||post|| <= linearity_tolerance (raw = g_pol + c g_reg from the decomposition,
s its clip scale, post the replay's post-clip gradient; all coefficients, so that an error in g_reg is visible at the
large coefficients where it carries weight) and pre-clip norm error | ||raw|| - pre | / pre <= linearity_tolerance
(a global scale error hidden by clipping); every analytic AdamW error <= ADAMW_TOLERANCE; every manual-vs-real step
(the manual AdamW step on the decomposed gradient against the real update at the formal coefficient) <=
linearity_tolerance; no DDPO replay guard. The DDPO bank steps are manual AdamW steps on the decomposed gradient
itself: their reconstruction error only checks clip_scale and is recorded with gated = false. A DDPO target therefore
needs on_policy. Output: ddpo_checkpoint_step.json.

Optional YAML key compute_precision (wave 25s, PHASE2_W25S_NUMERICS_PREREG.md): absent or bf16_autocast = the formal
numerics above (nothing is entered, the output has no compute_precision field). fp32 = the corrected diagnostic: the
provenance checks and every cohort rollout (bank, on-policy) stay at the formal numerics, so the inputs are the formal
B3 cohorts; every DiT call of the decomposition and of the replays (reference means, old log-probabilities, gradients,
the real updates and the manual steps) runs inside fp32_numerics (decoder cast to float32, every autocast region
disabled, restored on exit). Tolerances and PASS conditions are unchanged.
"""

from __future__ import annotations

import math
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

import common as C
from ext import nft_checkpoint_step as B3
from ext import result
from ext.nft_checkpoint_step import exact_gradient, flat, optimizer_for, restore_adapter, vector_metrics


METHODS = ('ddpo', 'diffusion_nft')
DDPO_COEFFICIENTS = (0.0, 0.004, 0.02, 0.04, 0.4, 4.0)       # beta ladder; formal .04, tested alternative .02
COEFFICIENTS = {'ddpo': DDPO_COEFFICIENTS, 'diffusion_nft': B3.COEFFICIENTS}
INPUTS = ('on_policy', 'bank')
PLAIN_OVERRIDES = frozenset({'seed', 'rounds', 'prompt_order', 'learning_rate', 'kl_beta', 'nft.reference_coefficient'})
ADAMW_TOLERANCE = 1e-3
ORCHESTRATION = frozenset({'expr4/train.py', 'expr4/ext/train_variant.py', 'expr4/ext/estimators.py',
                           'expr4/ext/sampling.py'})
UPDATE_FILE = {'ddpo': 'expr4/algorithms/ddpo.py', 'diffusion_nft': 'expr4/algorithms/diffusion_nft.py'}
# formal-run (commit 9294ef9) update modules -> current module: identical except the loss_scale hook (default 1.0).
REVIEWED_EQUIVALENT = {
    'expr4/algorithms/ddpo.py': {
        '30b1e52edac386a31cceb0a1e7b034c377a8eefbccd52311f1cc8feae429fae6':
            'c9ab36cb7906a9aafd9e79743a4a20b948b6b5e7969a2e841b757ab92172ddff'},
    'expr4/algorithms/diffusion_nft.py': {
        '980349290a44615a836dff2a7b83b5fae85d250dfcde7576d65f88c8555e86a5':
            '865197e38536b4d05f762c2a4fb1c7f8145b323fb6ade19152c45bb837d0aacf'},
}
FORMAL_RUN_DIR = re.compile(r'(?:ext/[A-Za-z0-9_]{1,64}/)?runs/(ddpo|diffusion_nft)')
DIGEST = re.compile(r'[0-9a-f]{64}')
LABEL = {'on_policy': 'on-policy: trajectories regenerated under each checkpoint adapter',
         'bank': 'OFF-POLICY bank: Base-model (reference adapter) Flow-SDE trajectories reused at every checkpoint; '
                 'never interpret as the on-policy gradient of a trained checkpoint'}


# ---------------------------------------------------------------------------------------------------- provenance
def record_digest(record) -> str:
    return C.sha256_text(C.canonical(record).decode())


def code_rule(runtime: dict, pinned: str, method: str):
    """record -> problems ([] = accepted): pinned trainer digest, the runtime trainer's file set, replay files equal to
    the runtime (or a reviewed-equivalent version)."""
    other = UPDATE_FILE['ddpo' if method == 'diffusion_nft' else 'diffusion_nft']

    def check(record) -> list:
        if not isinstance(record, dict) or not record:
            return ['the checkpoint has no code record']
        problems = []
        if record_digest(record) != pinned:
            problems.append(f'trainer digest {record_digest(record)[:12]} != trainer_code_sha256 {pinned[:12]}')
        if set(record) != set(runtime):
            problems.append(f'trainer file set differs: {sorted(set(record) ^ set(runtime))}')
        for name in sorted(set(record) & set(runtime)):
            if name in ORCHESTRATION or name == other or record[name] == runtime[name]:
                continue
            if runtime[name] is not None and REVIEWED_EQUIVALENT.get(name, {}).get(record[name]) == runtime[name]:
                continue
            problems.append(f'replay file {name} differs from the runtime')
        return problems
    return check


def code_differences(record: dict, runtime: dict, method: str) -> dict:
    other = UPDATE_FILE['ddpo' if method == 'diffusion_nft' else 'diffusion_nft']
    out = {}
    for name in sorted(set(record) & set(runtime)):
        if record[name] != runtime[name]:
            kind = ('orchestration' if name in ORCHESTRATION else 'other_method' if name == other
                    else 'reviewed_equivalent')
            out[name] = {'checkpoint': record[name], 'runtime': runtime[name], 'class': kind}
    return out


def resolve_target(base, exp):
    """(training config, run folder, method, runtime trainer record, record name) of the YAML target (no GPU work)."""
    import train as T
    from ext.train_variant import ext_code_record

    method = exp.get('target_method')
    if method not in METHODS:
        raise ValueError(f'target_method must be one of {METHODS}, got {method!r}')
    run_id, formal = exp.get('run'), exp.get('formal_run_dir')
    if (run_id is None) == (formal is None):
        raise ValueError('Exactly one of run / formal_run_dir names the target')
    if run_id is not None:
        hooks = sorted(set(exp.get('run_overrides') or {}) - PLAIN_OVERRIDES)
        if hooks:
            raise ValueError(f'run_overrides {hooks} change the trainer beyond the plain update; DDPO B3 replays the '
                             f'plain update only (allowed: {sorted(PLAIN_OVERRIDES)})')
        cfg, run_dir = B3.extension_target(base, exp, method=method)
        return cfg, run_dir, method, ext_code_record(), 'train_variant.ext_code_record'
    if 'run_overrides' in exp:
        raise ValueError('run_overrides needs run')
    match = FORMAL_RUN_DIR.fullmatch(str(formal))
    if not match or match.group(1) != method:
        raise ValueError(f'formal_run_dir must be runs/{method} or ext/<ID>/runs/{method}, got {formal!r}')
    return base, C.path(base, *str(formal).split('/')), method, T.code_record(), 'train.code_record'


# ---------------------------------------------------------------------------------------------------- inputs
def fixed_seeds(sample_id: str, group_size: int) -> list[int]:
    return [C.seed_for('expr4_b3_fixed', sample_id, k) for k in range(group_size)]


def noise_seeds(sample_id: str, group_size: int, indices) -> list[dict]:
    return [{j: C.seed_for('expr4_b3_fixed', sample_id, k, j, 'noise') for j in indices} for k in range(group_size)]


def trajectories_sha256(trajs) -> str:
    from algorithms.policy import state_sha256
    return state_sha256({f'{i}/{key}': value for i, tr in enumerate(trajs)
                         for key, value in (('xs', tr.xs), ('logp', tr.logp_joint))})


def cohort(cfg, policy, reward, lora: dict, prompts, log, what: str) -> list[dict]:
    """Flow-SDE trajectories of every prompt under the adapter `lora` (fixed seeds), M3 scores and the formal group
    advantages. The decoded audio is dropped after scoring (the gradients never use it)."""
    import train as T
    from algorithms import group_advantages
    from algorithms.ddpo import ddpo_rollout

    tc = cfg['train']
    out = []
    with policy.use_state(lora):
        for row in prompts:
            seeds = fixed_seeds(row['sample_id'], int(tc['group_size']))
            trajs = []
            for seed in seeds:
                tr, _ = T.with_retries(lambda: ddpo_rollout(policy, row['gen_prompt'], seed), int(tc['gen_retries']),
                                       log, f'B3 {what} rollout')
                T.check_audio(tr.audio, tr.sample_rate, cfg)
                trajs.append(tr)
            scores = reward.score(torch.stack([tr.audio.float() for tr in trajs]), trajs[0].sample_rate,
                                  [row[tc['reward']['text_field']]] * len(trajs))
            advantages, std, zero_var = group_advantages(scores, float(tc['advantage']['eps']))
            for tr in trajs:
                tr.audio = None
            out.append({'sample_id': row['sample_id'], 'trajs': trajs, 'seeds': seeds, 'advantages': advantages,
                        'scores': [float(s) for s in scores], 'reward_std': std, 'zero_variance': zero_var,
                        'sha256': trajectories_sha256(trajs)})
    return out


def grid_constants(policy, indices) -> dict:
    """t_j, alpha_j (the coefficient of v in the Flow-SDE transition mean), sigma_j and kappa_j = alpha^2 / (2 sigma^2),
    read from policy.transition itself."""
    out = {}
    for j in indices:
        mean, sigma = policy.transition(torch.zeros(1, dtype=torch.float64), torch.ones(1, dtype=torch.float64), j)
        alpha = float(mean[0])
        out[j] = {'t': float(policy.ts[j]), 't_next': float(policy.ts[j + 1]), 'alpha': alpha, 'sigma': float(sigma),
                  'kappa': alpha ** 2 / (2 * float(sigma) ** 2)}
    return out


# ---------------------------------------------------------------------------------------------------- gradients
def ddpo_components(policy, item, indices, dcfg, adv_clip, *, with_policy=True):
    """{j: {'policy', 'kl', 'mse_sde'} gradients averaged over the clips} and per-(clip, j) rows, under the current
    adapter, computed as ddpo_update computes its loss: reference means / velocities (no grad), old log-probabilities
    recomputed under the current adapter, then one differentiable log_probability per (clip, j) for the PPO surrogate,
    the unweighted transition KL and the SDE-state velocity MSE."""
    from algorithms.ddpo import ppo_loss

    pars, dev = tuple(policy.lora_params), policy.device
    trajs = item['trajs']
    adv = torch.as_tensor(item['advantages'], dtype=torch.float32).clamp(-adv_clip, adv_clip)
    clip = float(dcfg['clip_range'])
    with torch.no_grad(), policy.use_state(policy.reference_state):
        ref = {}
        for i, tr in enumerate(trajs):
            for j in indices:
                out = policy.log_probability(tr, j)
                ref[i, j] = (out[2].detach().float().cpu(), out[3].detach().float().cpu())
                del out
    old = {}
    for i, tr in enumerate(trajs):
        for j in indices:
            out = policy.log_probability(tr, j)
            old[i, j] = out[1][0].detach()
            del out
    sums, rows = {}, []
    for i, tr in enumerate(trajs):
        frames, channels = tr.xs.shape[-2:]
        for j in indices:
            _, joint, mean, velocity = policy.log_probability(tr, j)
            diff = (joint[0] - old[i, j]) / (frames * channels)
            loss, active, ratio = ppo_loss(diff, adv[i].to(dev), clip)
            ref_mean, ref_velocity = (x.to(dev) for x in ref[i, j])
            kl = (mean - ref_mean).square().mean() / (2 * tr.stds[j] ** 2)
            mse = (velocity.float() - ref_velocity).square().mean()
            grads = {}
            if with_policy:
                grads['policy'] = exact_gradient(loss, pars, retain_graph=True)
            grads['kl'] = exact_gradient(kl, pars, retain_graph=True)
            grads['mse_sde'] = exact_gradient(mse, pars)
            rollout_log_ratio = float((old[i, j].detach().double().cpu() - tr.logp_joint[j].double()) / (frames * channels))
            rows.append({'clip': i, 'j': j, 'advantage': float(adv[i]), 'policy_loss': float(loss.detach()),
                         'kl': float(kl.detach()), 'mse_sde': float(mse.detach()), 'ratio': float(ratio.detach()),
                         'ppo_clipped': not bool(active), 'rollout_log_ratio': rollout_log_ratio,
                         'rollout_ratio_outside_clip': abs(math.exp(max(-20.0, min(20.0, rollout_log_ratio))) - 1) > clip,
                         **{f'{k}_norm': float(v.norm()) for k, v in grads.items()},
                         'cos_kl_mse_sde': vector_metrics(grads['kl'], grads['mse_sde'])['cosine']})
            if j not in sums:
                sums[j] = grads
            else:
                for k, v in grads.items():
                    sums[j][k].add_(v)
            del joint, mean, velocity, loss, kl, mse
    return {j: {k: v / len(trajs) for k, v in g.items()} for j, g in sums.items()}, rows


def forward_mse_components(policy, item, indices):
    """{j: gradient of mean ||v_theta - v_ref||^2 at the NFT forward-noised state of each clip's final latent}, averaged
    over the clips (the reference term of nft_checkpoint_step.components, for a DDPO checkpoint on the bank)."""
    pars, dev = tuple(policy.lora_params), policy.device
    noise = noise_seeds(item['sample_id'], len(item['trajs']), indices)
    sums, values = {}, {}
    for i, tr in enumerate(item['trajs']):
        x0 = tr.xs[-1][None].to(dev)
        for j in indices:
            t = torch.tensor([policy.ts[j]], device=dev)
            generator = torch.Generator(device=dev).manual_seed(noise[i][j])
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * torch.randn(x0.shape, generator=generator, device=dev)
            with torch.no_grad(), policy.use_state(policy.reference_state):
                reference = policy.velocity(xt, t, tr.cond).detach()
            loss = (policy.velocity(xt, t, tr.cond) - reference).square().mean()
            g = exact_gradient(loss, pars)
            values.setdefault(j, []).append(float(loss.detach()))
            if j not in sums:
                sums[j] = g
            else:
                sums[j].add_(g)
    return {j: v / len(item['trajs']) for j, v in sums.items()}, values


def nft_bank_item(item, indices, adv_clip):
    """The bank prompt as an nft_checkpoint_step cohort item (clean latent = x_K, the trajectory conditioning)."""
    from algorithms.diffusion_nft import nft_weights

    items = [(tr.xs[-1][None].clone(), tr.cond) for tr in item['trajs']]
    return (items, nft_weights(item['advantages'], adv_clip), [list(indices) for _ in items],
            noise_seeds(item['sample_id'], len(items), indices), item['seeds'])


def pooled(parts: dict, key: str):
    vectors = [g[key] for g in parts.values()]
    return sum(vectors[1:], vectors[0].clone()) / len(vectors)


# ---------------------------------------------------------------------------------------------------- AdamW
def adam_snapshot(optimizer, policy) -> dict:
    """Flat copies of the restored AdamW state (before the replayed step) and its hyper-parameters."""
    group = optimizer.param_groups[0]
    parameters = list(policy.lora_params)
    steps = {int(optimizer.state[p]['step']) for p in parameters if p in optimizer.state}
    if len(steps) > 1:
        raise ValueError(f'AdamW tensors are at different steps {steps}')

    def moment(key):
        return flat(optimizer.state[p][key] if p in optimizer.state else torch.zeros_like(p) for p in parameters).double()

    return {'step': steps.pop() if steps else 0, 'exp_avg': moment('exp_avg'), 'exp_avg_sq': moment('exp_avg_sq'),
            'params': flat(parameters).double(), 'lr': float(group['lr']), 'betas': tuple(map(float, group['betas'])),
            'eps': float(group['eps']), 'weight_decay': float(group['weight_decay']),
            'amsgrad': bool(group.get('amsgrad')), 'maximize': bool(group.get('maximize'))}


def adamw_parts(snap: dict, grad, split=None):
    """Analytic decomposition of torch AdamW's next step at the restored moments for the post-clip gradient `grad`:
    displacement = weight decay + history + current gradient (split = {name: post-clip share of grad}, at the realised
    denominator), plus the fresh-moment (step-1) counterfactual. Returns (record, displacement float64)."""
    if snap['amsgrad'] or snap['maximize']:
        raise ValueError('only plain AdamW (amsgrad / maximize off) is decomposed')
    lr, (b1, b2), eps, wd = snap['lr'], snap['betas'], snap['eps'], snap['weight_decay']
    g = grad.double()
    step = snap['step'] + 1
    m_prev, v_prev = snap['exp_avg'], snap['exp_avg_sq']
    v = b2 * v_prev + (1 - b2) * g * g
    bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
    denom = v.sqrt() / math.sqrt(bc2) + eps
    size = lr / bc1
    parts = {'weight_decay': -lr * wd * snap['params'], 'history': -size * b1 * m_prev / denom,
             'gradient': -size * (1 - b1) * g / denom}
    total = parts['weight_decay'] + parts['history'] + parts['gradient']
    fresh = parts['weight_decay'] - lr * g / (g.abs() + eps)
    rec = {'step': step, 'lr': lr, 'weight_decay': wd, 'betas': [b1, b2], 'eps': eps,
           'norms': {k: float(x.norm()) for k, x in parts.items()}, 'total_norm': float(total.norm()),
           'cosine_with_total': {k: vector_metrics(x, total)['cosine'] for k, x in parts.items()},
           'without_weight_decay_norm': float((total - parts['weight_decay']).norm()),
           'fresh_moments': {'norm': float(fresh.norm()), 'vs_actual': vector_metrics(fresh, total)}}
    if split:
        shares = {k: -size * (1 - b1) * x.double() / denom for k, x in split.items()}
        rec['gradient_split'] = {k: float(x.norm()) for k, x in shares.items()}
        names = list(shares)
        if len(names) == 2:
            rec['gradient_split_cosine'] = vector_metrics(shares[names[0]], shares[names[1]])['cosine']
    return rec, total


def check_step(policy, optimizer, state, displacement, gradient, what):
    steps_after = {int(values['step'].item()) for values in optimizer.state.values()}
    if steps_after != {state['round'] + 1}:
        raise RuntimeError(f'{what}: AdamW moments stepped to {steps_after}, expected {state["round"] + 1}')
    if not torch.isfinite(displacement).all() or not torch.isfinite(gradient).all():
        raise RuntimeError(f'{what}: non-finite gradient or displacement')
    if policy.lora_sha256(policy.reference_state) != state['reference_sha256']:
        raise RuntimeError(f'{what}: reference adapter changed during the replay')


def manual_step(policy, state, gradient, max_grad_norm):
    """The true optimizer step for a given (pre-clip) gradient: restored adapter and AdamW moments, clip_grad_norm_,
    optimizer.step() (the last two lines of ddpo_update / nft_update). -> (displacement, post-clip gradient, pre-clip
    norm, snapshot of the restored moments)."""
    restore_adapter(policy, state)
    start = flat(policy.lora_params)
    optimizer = optimizer_for(policy, state)
    snap = adam_snapshot(optimizer, policy)
    optimizer.zero_grad(set_to_none=True)
    offset = 0
    for p in policy.lora_params:
        n = p.numel()
        p.grad = gradient[offset:offset + n].view_as(p).to(device=p.device, dtype=p.dtype).clone()
        offset += n
    if offset != gradient.numel():
        raise ValueError('gradient length differs from the LoRA parameter count')
    pre = float(torch.nn.utils.clip_grad_norm_(policy.lora_params, max_grad_norm))
    post = flat(p.grad for p in policy.lora_params)
    optimizer.step()
    displacement = flat(policy.lora_params) - start
    check_step(policy, optimizer, state, displacement, post, 'manual AdamW step')
    return displacement, post, pre, snap


def ddpo_replay(policy, state, item, indices, train, beta):
    """The real ddpo_update with kl_beta = beta from the restored checkpoint adapter and moments."""
    from algorithms.ddpo import ddpo_update

    restore_adapter(policy, state)
    start = flat(policy.lora_params)
    optimizer = optimizer_for(policy, state)
    snap = adam_snapshot(optimizer, policy)
    steps = [list(indices) for _ in item['trajs']]
    metrics = ddpo_update(policy, optimizer, item['trajs'], steps, item['advantages'],
                          dict(train['ddpo'], kl_beta=beta), float(train['advantage']['clip']),
                          float(train['max_grad_norm']), state['round'] + 1)
    displacement = flat(policy.lora_params) - start
    post = flat(p.grad if p.grad is not None else torch.zeros_like(p) for p in policy.lora_params)
    if metrics['optimizer_steps'] != 1 or metrics['backward_calls'] != sum(map(len, steps)):
        raise RuntimeError('Real DDPO update changed its gradient accumulation or optimizer-step count')
    check_step(policy, optimizer, state, displacement, post, 'real DDPO update')
    row = {'coefficient': beta, 'pre_clip_norm': metrics['grad_norm'], 'post_clip_norm': float(post.norm()),
           'update_norm': float(displacement.norm()), 'optimizer_step': state['round'] + 1,
           'backward_calls': metrics['backward_calls'], 'ppo_clip_fraction': metrics['ddpo_clip_fraction'],
           'ratio_outside_fraction': metrics['ddpo_ratio_outside_fraction'], 'mean_kl': metrics['ddpo_kl'],
           'logprob_check_max': metrics['logprob_check_max'], 'first_pass_max': metrics['ddpo_first_pass_max'],
           'mean_gap_max': metrics['ddpo_mean_gap_max'], 'parity_events': metrics['ddpo_parity_events']}
    return displacement, post, snap, row


def clip_scale(norm: float, max_grad_norm: float) -> float:
    """torch.nn.utils.clip_grad_norm_: clip_coef = max_norm / (total_norm + 1e-6), clamped to 1."""
    return min(1.0, max_grad_norm / (norm + 1e-6))


def replay_record(row, displacement, post, snap, policy_g, reg_g, coefficient, max_grad_norm, zero, gated):
    """Metrics shared by real and manual replays (zero = the coefficient-0 displacement of the same prompt; gated =
    the replay is a real update whose gradient is independent of the decomposition, so its errors enter PASS)."""
    raw = policy_g + coefficient * reg_g
    raw_norm = float(raw.norm())
    scale = clip_scale(raw_norm, max_grad_norm)
    row['gated'] = bool(gated)
    row['clip_scale'] = clip_scale(row['pre_clip_norm'], max_grad_norm)
    row['reconstruction_error'] = float((raw * scale - post).norm()) / max(float(post.norm()), 1e-12)
    row['pre_clip_norm_error'] = abs(raw_norm - row['pre_clip_norm']) / max(row['pre_clip_norm'], 1e-12)
    row['vs_zero'] = vector_metrics(displacement, zero)
    row['difference_norm_vs_zero'] = float((displacement - zero).norm())
    row['first_order_policy'] = float(policy_g.dot(displacement))
    row['first_order_regularizer'] = float(reg_g.dot(displacement))
    s = row['clip_scale']
    adamw, total = adamw_parts(snap, post, split={'policy': s * policy_g, 'regularizer': s * coefficient * reg_g})
    reference = float(displacement.norm())
    adamw['analytic_rel_error'] = float((total - displacement.double()).norm()) / max(reference, 1e-30)
    row['adamw'] = adamw
    return row


# ---------------------------------------------------------------------------------------------------- audit
def geometry(parts: dict, rows, grid: dict, policy_key: str, reg_key: str, extra=None) -> dict:
    out = {}
    for j, g in parts.items():
        rec = dict(vector_metrics(g[policy_key], g[reg_key]), timestep=grid[j]['t'], kappa=grid[j]['kappa'])
        for key in ('kl', 'mse_sde', 'msefwd'):
            if key in g:
                rec[f'{key}_norm'] = float(g[key].norm())
        if 'kl' in g and 'mse_sde' in g:
            rec['kl_vs_mse_sde'] = vector_metrics(g['kl'], g['mse_sde'])
            rec['kl_norm_over_kappa_mse_norm'] = (float(g['kl'].norm()) / (grid[j]['kappa'] * float(g['mse_sde'].norm()))
                                                  if float(g['mse_sde'].norm()) else None)
        clip_rows = [r for r in rows if r['j'] == j]
        if clip_rows:
            kl = [r['kl'] for r in clip_rows]
            mse = [r['mse_sde'] for r in clip_rows]
            rec['kl_values'] = kl
            rec['mse_sde_values'] = mse
            rec['kl_over_kappa_mse'] = [k / (grid[j]['kappa'] * m) if m else None for k, m in zip(kl, mse)]
        if extra and j in extra:
            rec['msefwd_values'] = extra[j]
        out[j] = rec
    return out


def audit_ddpo(policy, state, item, indices, train, grid, replay, inputs, max_grad_norm, failures):
    """One prompt of a DDPO checkpoint: decomposition, then (replayed prompts) the coefficient ladder."""
    dcfg, adv_clip = train['ddpo'], float(train['advantage']['clip'])
    restore_adapter(policy, state)
    parts, rows = ddpo_components(policy, item, indices, dcfg, adv_clip)
    msefwd = None
    if inputs == 'bank':
        fwd, msefwd = forward_mse_components(policy, item, indices)
        for j in parts:
            parts[j]['msefwd'] = fwd[j]
    policy_g, reg_g = pooled(parts, 'policy'), pooled(parts, 'kl')
    out = {'sample_id': item['sample_id'], 'scores': item['scores'], 'advantages': [float(a) for a in item['advantages']],
           'zero_variance': item['zero_variance'], 'by_timestep': geometry(parts, rows, grid, 'policy', 'kl', msefwd),
           'clips': rows, 'pooled': vector_metrics(policy_g, reg_g),
           'pooled_kl_vs_mse_sde': vector_metrics(reg_g, pooled(parts, 'mse_sde')),
           'ppo_clip_fraction': sum(r['ppo_clipped'] for r in rows) / len(rows),
           'rollout_ratio_outside_clip_fraction': sum(r['rollout_ratio_outside_clip'] for r in rows) / len(rows),
           'replays': [], 'manual_check': None, 'formal_clip_gradient_relative_error': None}
    if inputs == 'bank':
        fwd_g = pooled(parts, 'msefwd')
        out['pooled_policy_vs_msefwd'] = vector_metrics(policy_g, fwd_g)
        out['pooled_kl_vs_msefwd'] = vector_metrics(reg_g, fwd_g)
    if not replay:
        return out
    formal = float(dcfg['kl_beta'])
    zero = None
    for coefficient in DDPO_COEFFICIENTS:
        if inputs == 'on_policy':
            try:
                displacement, post, snap, row = ddpo_replay(policy, state, item, indices, train, coefficient)
            except Exception as e:  # noqa: BLE001 - a replay guard is a recorded result, never a crash
                from algorithms.ddpo import ReplayError
                if not isinstance(e, ReplayError):
                    raise
                failures.append('ddpo_replay_guard')
                out['replays'].append({'coefficient': coefficient, 'replay_guard': str(e)})
                if zero is None:          # no coefficient-0 displacement to compare with: the ladder stops here
                    out['replays'] += [{'coefficient': c, 'skipped': 'coefficient-0 replay stopped at a guard'}
                                       for c in DDPO_COEFFICIENTS if c != coefficient]
                    break
                continue
            row['kind'] = 'real ddpo_update'
        else:
            displacement, post, pre, snap = manual_step(policy, state, policy_g + coefficient * reg_g, max_grad_norm)
            row = {'coefficient': coefficient, 'pre_clip_norm': pre, 'post_clip_norm': float(post.norm()),
                   'update_norm': float(displacement.norm()), 'optimizer_step': state['round'] + 1,
                   'kind': 'manual AdamW step on the off-policy bank gradient (true moments)'}
        if zero is None:
            if coefficient != 0.0:
                raise RuntimeError('the coefficient-0 replay must come first')
            zero = displacement.clone()
        row = replay_record(row, displacement, post, snap, policy_g, reg_g, coefficient, max_grad_norm, zero,
                            gated=inputs == 'on_policy')
        if coefficient == formal:
            out['formal_clip_gradient_relative_error'] = row['reconstruction_error']
            if inputs == 'on_policy':
                manual, _, pre, _ = manual_step(policy, state, policy_g + coefficient * reg_g, max_grad_norm)
                out['manual_check'] = {'coefficient': coefficient, 'manual_pre_clip_norm': pre,
                                       'rel_error_vs_real': float((manual - displacement).norm())
                                       / max(float(displacement.norm()), 1e-30)}
        out['replays'].append(row)
    return out


def audit_nft_bank(policy, state, item, indices, train, grid, replay, max_grad_norm):
    """One bank prompt of an NFT checkpoint: nft_checkpoint_step.components (policy, msefwd) + the DDPO KL / SDE-state
    MSE on the bank transitions, then the real nft_update ladder (nft_checkpoint_step.replay_step)."""
    adv_clip = float(train['advantage']['clip'])
    batch = nft_bank_item(item, indices, adv_clip)
    restore_adapter(policy, state)
    nft_parts = B3.components(policy, batch, train)
    sde_parts, rows = ddpo_components(policy, item, indices, train['ddpo'], adv_clip, with_policy=False)
    parts = {j: {'policy': nft_parts[j][0], 'msefwd': nft_parts[j][1], **sde_parts[j]} for j in nft_parts}
    policy_g, reg_g = pooled(parts, 'policy'), pooled(parts, 'msefwd')
    kl_g = pooled(parts, 'kl')
    out = {'sample_id': item['sample_id'], 'scores': item['scores'], 'advantages': [float(a) for a in item['advantages']],
           'zero_variance': item['zero_variance'], 'by_timestep': geometry(parts, rows, grid, 'policy', 'msefwd'),
           'clips': rows, 'pooled': vector_metrics(policy_g, reg_g), 'pooled_policy_vs_kl': vector_metrics(policy_g, kl_g),
           'pooled_kl_vs_msefwd': vector_metrics(kl_g, reg_g),
           'pooled_kl_vs_mse_sde': vector_metrics(kl_g, pooled(parts, 'mse_sde')),
           'replays': [], 'manual_check': None, 'formal_clip_gradient_relative_error': None}
    if not replay:
        return out
    formal = float(train['diffusion_nft']['reference_coefficient'])
    zero = None
    for coefficient in B3.COEFFICIENTS:
        restore_adapter(policy, state)
        optimizer = optimizer_for(policy, state)
        snap = adam_snapshot(optimizer, policy)
        displacement, post, row = B3.replay_step(policy, state, batch, train, coefficient, capture=True)
        row['kind'] = 'real nft_update on the off-policy bank'
        if zero is None:
            zero = displacement.clone()
        row = replay_record(row, displacement, post, snap, policy_g, reg_g, coefficient, max_grad_norm, zero, gated=True)
        if coefficient == formal:
            out['formal_clip_gradient_relative_error'] = row['reconstruction_error']
            manual, _, pre, _ = manual_step(policy, state, policy_g + coefficient * reg_g, max_grad_norm)
            out['manual_check'] = {'coefficient': coefficient, 'manual_pre_clip_norm': pre,
                                   'rel_error_vs_real': float((manual - displacement).norm())
                                   / max(float(displacement.norm()), 1e-30)}
        out['replays'].append(row)
    return out


# ---------------------------------------------------------------------------------------------------- precision
PRECISIONS = ('bf16_autocast', 'fp32')
HALF_DTYPES = (torch.bfloat16, torch.float16)


def compute_precision(exp) -> str:
    """The optional YAML key compute_precision; absent = 'bf16_autocast' (the formal numerics)."""
    value = exp.get('compute_precision', 'bf16_autocast')
    if value not in PRECISIONS:
        raise ValueError(f'compute_precision must be one of {PRECISIONS}, got {value!r}')
    return value


@contextmanager
def autocast_forced_off():
    """Every autocast region constructed inside the scope (torch.autocast, torch.cuda.amp.autocast, ...) is disabled:
    the vendored tnft velocity / log_probability / trajectory enter torch.autocast('cuda', bfloat16) themselves, so an
    outer autocast(enabled=False) would not reach them. The original constructor is restored on exit."""
    cls = torch.amp.autocast_mode.autocast
    original = cls.__init__

    def init(self, *args, **kwargs):
        if len(args) >= 3:                             # (device_type, dtype, enabled, cache_enabled)
            args = args[:2] + (False,) + args[3:]
        else:
            kwargs['enabled'] = False
        original(self, *args, **kwargs)

    cls.__init__ = init
    try:
        yield
    finally:
        cls.__init__ = original


def autocast_probe() -> dict:
    """{device: autocast enabled inside a fresh torch.autocast(device, bfloat16) region} (False everywhere inside
    autocast_forced_off)."""
    out = {}
    for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
        with torch.autocast(device, dtype=torch.bfloat16):
            out[device] = bool(torch.is_autocast_enabled(device))
    return out


def first_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)):
        return next((t for t in map(first_tensor, value) if t is not None), None)
    if isinstance(value, dict):
        return next((t for t in map(first_tensor, value.values()) if t is not None), None)
    return None


@contextmanager
def fp32_numerics(policy):
    """Diagnostic-local fp32 numerics (compute_precision: fp32). Inside the scope every non-LoRA floating parameter and
    buffer of the DiT decoder held in a half dtype is float32 (policy.decoder_dtype follows the base parameters, so
    velocity / guided_velocity cast their inputs and the conditioning to float32) and every autocast region is
    disabled. On exit, also after an exception: each cast parameter gets its original dtype back (bf16 -> fp32 -> bf16
    is exact), each buffer its original tensor object, torch.autocast its original constructor, the dtype hooks are
    removed. The fp32 LoRA masters are never touched (same objects, so optimizer states stay valid). Yields a record
    for the output; its half_output_* fields (filled while the scope runs) count decoder module calls whose first
    output tensor was still bf16 / fp16 (a cast inside the vendored model that this scope cannot reach)."""
    decoder = policy.model.decoder
    lora = {id(p) for p in policy.lora_params}
    params, buffers, hooks = [], [], []
    seen = {'calls': 0, 'names': set()}
    try:
        for p in decoder.parameters():
            if id(p) not in lora and p.dtype in HALF_DTYPES:
                params.append((p, p.dtype))
                p.data = p.data.float()
        for module in decoder.modules():
            for name, buffer in list(module._buffers.items()):
                if buffer is not None and buffer.dtype in HALF_DTYPES:
                    buffers.append((module, name, buffer))
                    module._buffers[name] = buffer.float()
        left = sorted({str(p.dtype) for p in decoder.parameters() if p.is_floating_point() and p.dtype != torch.float32})
        if left or not all(p.dtype == torch.float32 for p in policy.lora_params):
            raise RuntimeError(f'fp32 numerics: decoder dtypes {left} remain / LoRA masters are not float32')
        dtype = getattr(policy, 'decoder_dtype', torch.float32)
        if dtype != torch.float32:
            raise RuntimeError(f'fp32 numerics: policy.decoder_dtype is {dtype}')
        record = {'mode': 'fp32', 'decoder_dtype': str(dtype), 'cast_parameters': len(params),
                  'cast_parameter_elements': sum(p.numel() for p, _ in params), 'cast_buffers': len(buffers),
                  'original_dtypes': sorted({str(d) for _, d in params} | {str(b.dtype) for _, _, b in buffers}),
                  'lora_dtypes': sorted({str(p.dtype) for p in policy.lora_params}), 'decoder_calls': 0,
                  'half_output_calls': 0, 'half_output_modules': []}

        def watch(name):
            def hook(module, args, output):
                tensor = first_tensor(output)
                if tensor is not None and tensor.dtype in HALF_DTYPES:
                    seen['calls'] += 1
                    seen['names'].add(name or '<decoder>')
                    record['half_output_calls'] = seen['calls']
                    record['half_output_modules'] = sorted(seen['names'])[:20]
                if module is decoder:
                    record['decoder_calls'] += 1
            return hook

        for name, module in decoder.named_modules():
            hooks.append(module.register_forward_hook(watch(name)))
        with ExitStack() as stack:
            stack.enter_context(autocast_forced_off())
            for device in ('cpu', 'cuda') if torch.cuda.is_available() else ('cpu',):
                stack.enter_context(torch.autocast(device, enabled=False))        # an outer region, if any
            probe = autocast_probe()
            if any(probe.values()):
                raise RuntimeError(f'fp32 numerics: autocast still enabled {probe}')
            record['autocast_in_scope'] = probe
            yield record
    finally:
        for handle in hooks:
            handle.remove()
        for module, name, buffer in reversed(buffers):
            module._buffers[name] = buffer
        for p, original in params:
            p.data = p.data.to(original)


@contextmanager
def diagnostic_numerics(policy, precision):
    """bf16_autocast: nothing is entered (the formal path); fp32: fp32_numerics."""
    if precision == 'fp32':
        with fp32_numerics(policy) as record:
            yield record
    else:
        yield None


# ---------------------------------------------------------------------------------------------------- handler
def validate(exp, train, method):
    indices = tuple(exp['grid_indices'])
    rounds = tuple(exp['rounds'])
    inputs = tuple(exp.get('inputs') or ())
    if (len(indices) != train['train_timesteps_per_sample'] or len(set(indices)) != len(indices)
            or not all(0 <= j < train['acestep']['steps'] for j in indices) or 0 not in rounds
            or len(set(rounds)) != len(rounds) or list(rounds) != sorted(rounds)):
        raise ValueError('Invalid fixed training-timestep grid or checkpoint rounds')
    if not inputs or len(set(inputs)) != len(inputs) or any(x not in INPUTS for x in inputs):
        raise ValueError(f'inputs must be a non-empty subset of {INPUTS}')
    if method == 'diffusion_nft' and inputs != ('bank',):
        raise ValueError('NFT checkpoints take the bank only (their on-policy B3 is nft_checkpoint_step)')
    if method == 'ddpo' and 'on_policy' not in inputs:
        raise ValueError('DDPO checkpoints need on_policy (the bank steps alone have no real-update check)')
    pinned = exp.get('trainer_code_sha256')
    if not isinstance(pinned, str) or not DIGEST.fullmatch(pinned):
        raise ValueError('trainer_code_sha256 must pin the 64-hex digest of the target checkpoints\' code record')
    if float(train['ddpo']['clip_range']) <= 0 or int(train['ddpo'].get('inner_epochs', 1)) != 1:
        raise ValueError('DDPO B3 assumes the formal one-inner-epoch PPO surrogate')
    return indices, rounds, inputs, pinned


def expected_counts(exp, method, inputs) -> dict:
    n_rounds, n_replay, n_coef = len(exp['rounds']), int(exp['replay_prompts']), len(COEFFICIENTS[method])
    return {'checkpoints': n_rounds, 'prompts_per_checkpoint': int(exp['n_prompts']),
            'timesteps_per_clip': len(exp['grid_indices']),
            'onpolicy_replays': n_rounds * n_replay * n_coef if 'on_policy' in inputs else 0,
            'bank_replays': n_rounds * n_replay * n_coef if 'bank' in inputs else 0,
            'manual_checks': n_rounds * n_replay if (method == 'diffusion_nft' or 'on_policy' in inputs) else 0}


def run(cfg, exp, out, log=print):
    import reward as R
    from algorithms.policy import build_policy
    from ext import is_limited, run_flags
    from ext.train_variant import formal_base, reset_policy

    if is_limited(cfg) or run_flags(cfg)['mock_rm']:
        raise ValueError('This real-checkpoint run requires the approved full design and M3 scorer')
    if exp.get('prior_attempt') is not None:
        raise ValueError('DDPO B3 has no retry lineage')
    base = formal_base(cfg)
    base['_lock_sha256'] = C.verify_lock(base)['sha256']
    target, run_dir, method, runtime, record_name = resolve_target(base, exp)
    train = target['train']
    indices, rounds, inputs, pinned = validate(exp, train, method)
    precision = compute_precision(exp)
    if expected_counts(exp, method, inputs) != dict(exp['expected']):
        raise ValueError(f'YAML expected {exp["expected"]} differs from the design {expected_counts(exp, method, inputs)}')
    design = C.train_sequence(C.load_split(base, 'train'))[:int(exp['n_prompts'])]
    n_replayed = int(exp['replay_prompts'])
    if len(design) != exp['n_prompts'] or not 1 <= n_replayed <= len(design):
        raise ValueError('Invalid development prompt counts')
    policy = build_policy(target)
    reset_policy(policy, target, int(train['lora']['init_seed']))
    frozen = policy.frozen_hashes()
    if frozen.get('non_lora_requires_grad', 0):
        raise RuntimeError('Frozen model exposes trainable non-LoRA parameters')
    rule = code_rule(runtime, pinned, method)
    states = {j: B3.checked_checkpoint(target, run_dir, j, policy, rule, method=method) for j in rounds}
    record = states[rounds[0]][0]['code_sha256']
    differences = code_differences(record, runtime, method)
    reference_sha = policy.lora_sha256(policy.reference_state)
    grid = grid_constants(policy, indices)
    reward = R.build_reward(target, mock=False)
    cohorts = {}
    try:
        bank = cohort(target, policy, reward, policy.reference_state, design, log, 'bank (reference adapter)')
        if 'on_policy' in inputs:
            for j in rounds:
                state = states[j][0]
                if policy.lora_sha256(state['lora']) == reference_sha:
                    cohorts[j] = (bank, True)
                else:
                    cohorts[j] = (cohort(target, policy, reward, state['lora'], design, log, f'round-{j} on-policy'), False)
    finally:
        reward.close()
    max_grad_norm = float(train['max_grad_norm'])
    failures, reports = [], {}
    reference_flat = flat(policy.reference_state[name] for name, _ in policy.lora_named)
    with diagnostic_numerics(policy, precision) as numerics:            # bf16_autocast: nothing entered
        for j in rounds:
            state, sha = states[j]
            log(f'DDPO B3 checkpoint {j} ({method}): {", ".join(inputs)}, {len(design)} prompts')
            rec = {'checkpoint_sha256': sha, 'current_sha256': policy.lora_sha256(state['lora']),
                   'old_sha256': policy.lora_sha256(state['old_lora']), 'reference_sha256': state['reference_sha256'],
                   'optimizer_steps_before': state['round'],
                   'lora_distance_to_reference': float((flat(state['lora'][name] for name, _ in policy.lora_named)
                                                        - reference_flat).norm())}
            for kind in inputs:
                items, reused = (bank, None) if kind == 'bank' else cohorts[j]
                if method == 'ddpo':
                    prompts = [audit_ddpo(policy, state, item, indices, train, grid, i < n_replayed, kind,
                                          max_grad_norm, failures) for i, item in enumerate(items)]
                else:
                    prompts = [audit_nft_bank(policy, state, item, indices, train, grid, i < n_replayed, max_grad_norm)
                               for i, item in enumerate(items)]
                rec[kind] = {'label': LABEL[kind], 'cohort_sha256': [item['sha256'] for item in items],
                             'reused_bank_at_round0': reused, 'prompts': prompts}
            reports[j] = rec
    if policy.frozen_hashes() != frozen:
        raise RuntimeError('Frozen model weights changed in the diagnostic')
    every = [p for rep in reports.values() for kind in inputs for p in rep[kind]['prompts']]
    real = [r for p in every for r in p['replays'] if r.get('gated')]
    linearity = [r['reconstruction_error'] for r in real]
    norm_errors = [r['pre_clip_norm_error'] for r in real]
    adamw = [r['adamw']['analytic_rel_error'] for p in every for r in p['replays'] if 'adamw' in r]
    manual = [p['manual_check']['rel_error_vs_real'] for p in every if p['manual_check']]
    tol = float(exp['linearity_tolerance'])
    failed = sorted(set(failures))
    n_real = n_replayed * len(rounds) * len(COEFFICIENTS[method])       # DDPO: on-policy; NFT: bank
    if len(linearity) != n_real or not all(math.isfinite(e) and e <= tol for e in linearity + norm_errors):
        failed.append('gradient_linearity')
    if not adamw or not all(math.isfinite(e) and e <= ADAMW_TOLERANCE for e in adamw):
        failed.append('adamw_analytic_decomposition')
    if not all(math.isfinite(e) and e <= tol for e in manual):
        failed.append('manual_vs_real_step')
    counts = {'checkpoints': len(reports), 'prompts_per_checkpoint': len(design), 'timesteps_per_clip': len(indices),
              'onpolicy_replays': sum(1 for rep in reports.values() for p in rep.get('on_policy', {}).get('prompts', [])
                                      for r in p['replays'] if 'adamw' in r),
              'bank_replays': sum(1 for rep in reports.values() for p in rep.get('bank', {}).get('prompts', [])
                                  for r in p['replays'] if 'adamw' in r),
              'manual_checks': len(manual)}
    path = Path(out) / 'ddpo_checkpoint_step.json'
    body = {'design': 'DDPO B3 (PHASE2_DDPO_B3_PREREG.md): exact per-term gradients and real / true-moment one-step '
                      'AdamW replays from immutable checkpoints, fixed prompts, seeds, noise and grid.',
            'labels': {k: LABEL[k] for k in inputs}, 'method': method,
            'target': {'run': exp.get('run'), 'formal_run_dir': exp.get('formal_run_dir'),
                       'run_dir': C.rel(base, run_dir), 'overrides': exp.get('run_overrides'),
                       'train_fingerprint': C.train_fingerprint(target),
                       'lora_init_seed': int(train['lora']['init_seed']),
                       'learning_rate': float(train['methods'][method]['learning_rate']),
                       'trainer_code_sha256': pinned, 'code_record': record_name,
                       'code_differences': differences},
            'formal_coefficient': float(train['ddpo']['kl_beta'] if method == 'ddpo'
                                        else train['diffusion_nft']['reference_coefficient']),
            'coefficients': list(COEFFICIENTS[method]), 'grid': grid, 'inputs': list(inputs),
            'bank': {'prompts': [item['sample_id'] for item in bank], 'seeds': [item['seeds'] for item in bank],
                     'scores': [item['scores'] for item in bank], 'sha256': [item['sha256'] for item in bank]},
            'checkpoints': reports, 'max_linearity_error': max(linearity, default=None),
            'max_pre_clip_norm_error': max(norm_errors, default=None), 'gated_replays': len(real), 'tolerance': tol,
            'max_adamw_analytic_rel_error': max(adamw, default=None), 'adamw_tolerance': ADAMW_TOLERANCE,
            'max_manual_vs_real_rel_error': max(manual, default=None), 'failures': failed,
            'gpu': policy.gpu_name(), 'data_lock_sha256': base['_lock_sha256']}
    extra = {}
    if 'compute_precision' in exp:                  # wave 25s; absent = the unchanged formal record
        extra['compute_precision'] = body['compute_precision'] = {
            'requested': precision, 'numerics': numerics,
            'scope': ('formal numerics everywhere' if numerics is None else
                      'cohort rollouts at the formal numerics; decomposition and replays inside fp32_numerics')}
    C.write_json(path, body)
    return result(counts, exp['expected'], failed=failed, outputs=[path], max_linearity_error=max(linearity, default=None),
                  max_adamw_analytic_rel_error=max(adamw, default=None), target_method=method,
                  trainer_code_sha256=pinned, code_differences=sorted(differences), **extra)
