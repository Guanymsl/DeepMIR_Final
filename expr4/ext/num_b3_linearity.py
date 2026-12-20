"""Wave 25s B, mechanism (PHASE2_W25S_NUMERICS_PREREG.md): checkpoint replay of the DDPO B3 gradient-linearity failure
of P2_B3_DDPO_s42_R04 (reconstruction error .1069 > tolerance .05 at R04 checkpoint 200, on-policy, e4_train_066,
beta 4), at the formal bf16 numerics, on the card type of the formal item. Type b3_linearity_replay.

Targets (code constants; the YAML restates them and each formal B3 item's own YAML must agree on run folder, trainer
digest, grid, rounds and design): R04 ext/R04_ddpo_rep5090/runs/ddpo checkpoints 200 (failing) and 100 (control); the
formal runs/ddpo checkpoint 200 (control, the target of P2_B3_DDPO_s42_formal). Prompts e4_train_066 and e4_train_187,
which must be the replayed prompts of the formal B3 design (its first replay_prompts train-order prompts). Provenance
exactly as the formal B3 (resolve_target, checked_checkpoint with the pinned trainer rule); the card must be the one of
the formal FAIL (its STATUS gpu). On-policy cohorts are regenerated exactly as the formal B3 does
(ddpo_checkpoint_step.cohort: checkpoint LoRA, B3 fixed seeds, M3, formal group advantages); whether checkpoint_sha256
and cohort_sha256 equal the formal B3 JSON is recorded (not gated).

Per cell (target, checkpoint, prompt); n clips, T grid indices (the real update divides each (clip, j) loss by n T),
s(x) = clip_scale(||x||) as the formal B3:
  1. separate decomposition = ddpo_components (the formal one) -> g_pol, g_kl pooled as the formal B3;
  2. combined decomposition: per (clip, j) one autograd.grad of (L_pol + c L_kl) / (n T), summed in fp32 in the real
     update's (clip, j) order (the first term assigned, the next ones added in place, as .grad accumulates) ->
     g_comb(c); the same forward pass gives g_pol,ij and g_kl,ij of that (clip, j);
  3. the real ddpo_update at c (ddpo_replay) -> post(c), for every c of DDPO_COEFFICIENTS.
Recorded per c: e_sep = ||s (g_pol + c g_kl) - post|| / ||post|| (the formal reconstruction_error, replay_record);
e_comb = ||s g_comb - post|| / ||post||; sep_vs_comb = ||g_comb - (g_pol + c g_kl)|| / ||post||; the same three
numerators over ||g_pol|| + c ||g_kl|| ("parts") and over S(c) = sum_ij (||g_pol,ij|| + c ||g_kl,ij||) / (n T)
("terms", the per-term norm sum); per (clip, j) ||g_comb,ij - (g_pol,ij + c g_kl,ij) / (n T)|| / ||g_comb,ij||; per
LoRA tensor norms of the e_sep and e_comb error vectors (nearest-rank quantiles, top 10); per grid index the max and
mean of |mu_theta - mu_ref| / sigma_j^2 (the KL upstream scale); cancellation ratios sum_ij ||g_ij|| / ||sum_ij g_ij||
of the policy, KL and combined gradients (all (clip, j), and per j over the clips).
Integrity (FAIL): counts == expected; e_sep(c = 0) <= C0_MAX in every cell; no replay guard.
Output: b3_linearity_replay.json (read by ext/phase2_quality_gate.py mode b3_numerical).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

import common as C
from ext import ddpo_checkpoint_step as DB
from ext import nft_checkpoint_step as B3
from ext import result
from ext.nft_checkpoint_step import exact_gradient, restore_adapter, vector_metrics


TARGETS = {'P2_B3_DDPO_s42_R04': {'formal_run_dir': 'ext/R04_ddpo_rep5090/runs/ddpo', 'rounds': (100, 200)},
           'P2_B3_DDPO_s42_formal': {'formal_run_dir': 'runs/ddpo', 'rounds': (200,)}}
FAILED_ITEM = 'P2_B3_DDPO_s42_R04'                 # the formal FAIL whose card the replay must use
PROMPTS = ('e4_train_066', 'e4_train_187')
METHOD = 'ddpo'
C0_MAX = 1e-6
TOP = 10
JSON_NAME = 'b3_linearity_replay.json'
KEYS = {'id', 'type', 'question', 'targets', 'target_method', 'trainer_code_sha256', 'prompts', 'grid_indices',
        'coefficients', 'expected', 'minutes_estimate', 'controller'}


def sanitize(obj):
    """A copy of obj with every non-finite float as the string 'inf' / '-inf' / 'nan' (write_json refuses them) and
    every dict key as a string."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else ('inf' if obj > 0 else '-inf' if obj < 0 else 'nan')
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------------------------------- YAML
def check_keys(exp) -> None:
    missing, extra = KEYS - set(exp), set(exp) - KEYS
    if missing or extra:
        raise ValueError(f"{exp.get('id')}: b3_linearity_replay keys missing {sorted(missing)}, unexpected {sorted(extra)}")


def registered(exp) -> None:
    """The YAML must restate TARGETS, PROMPTS, the method and the DDPO coefficient ladder; refused when it differs."""
    got = {}
    for item, spec in (exp.get('targets') or {}).items():
        if not isinstance(spec, dict) or set(spec) != {'formal_run_dir', 'rounds'}:
            raise ValueError(f'{item}: a target is {{formal_run_dir, rounds}}')
        got[item] = {'formal_run_dir': spec['formal_run_dir'], 'rounds': tuple(int(r) for r in spec['rounds'])}
    if (got != TARGETS or tuple(exp.get('prompts') or ()) != PROMPTS or exp.get('target_method') != METHOD
            or tuple(float(c) for c in exp.get('coefficients') or ()) != DB.DDPO_COEFFICIENTS):
        raise ValueError(f"{exp.get('id')}: YAML wiring differs from the registered replay design (targets, prompts, "
                         f"method, coefficient ladder)")


def expected_counts(exp, group_size: int) -> dict:
    checkpoints = sum(len(spec['rounds']) for spec in exp['targets'].values())
    cells = checkpoints * len(exp['prompts'])
    n_coefficients = len(exp['coefficients'])
    return {'targets': len(exp['targets']), 'checkpoints': checkpoints, 'cells': cells,
            'replays': cells * n_coefficients, 'combined_gradients': cells * n_coefficients,
            'clip_timestep_terms': cells * int(group_size) * len(exp['grid_indices'])}


def b3_spec(item: str) -> dict:
    """The formal B3 item's own YAML (ext/experiments/<item>.yaml)."""
    from ext import run_ext
    return run_ext.load_experiment(item)


def formal_design(exp, specs: dict) -> tuple[int, int]:
    """(n_prompts, replay_prompts) shared by the formal B3 items, after checking that each one is the replayed target."""
    designs = set()
    for item, spec in specs.items():
        want = TARGETS[item]
        if (spec.get('type') != 'ddpo_checkpoint_step' or spec.get('target_method') != METHOD
                or spec.get('formal_run_dir') != want['formal_run_dir'] or 'compute_precision' in spec
                or spec.get('trainer_code_sha256') != exp['trainer_code_sha256']
                or list(spec.get('grid_indices') or ()) != list(exp['grid_indices'])
                or not set(want['rounds']) <= set(spec.get('rounds') or ()) or 'on_policy' not in (spec.get('inputs') or ())):
            raise ValueError(f'{item}: the formal B3 item differs from this replay (run folder, trainer digest, grid, '
                             f'rounds, inputs or precision)')
        designs.add((int(spec['n_prompts']), int(spec['replay_prompts'])))
    if len(designs) != 1:
        raise ValueError('The formal B3 items use different prompt designs')
    return designs.pop()


# ---------------------------------------------------------------------------------------------------- metrics
def cancellation(norm_sum: float, vector) -> float | None:
    """sum_ij ||g_ij|| / ||sum_ij g_ij|| (1 = the terms are parallel, large = they cancel)."""
    total = float(vector.norm())
    return norm_sum / total if total > 0 else None


def linearity_errors(g_pol, g_kl, g_comb, post, coefficient: float, max_grad_norm: float, term_norm_sum: float):
    """-> (record, e_sep error vector, e_comb error vector). Numerators: sep = ||s(raw) raw - post|| (raw = g_pol +
    c g_kl), comb = ||s(g_comb) g_comb - post||, sep_vs_comb = ||g_comb - raw||; denominators: post = ||post|| (the formal
    one), parts = ||g_pol|| + c ||g_kl||, terms = term_norm_sum."""
    raw = g_pol + coefficient * g_kl
    s_sep = DB.clip_scale(float(raw.norm()), max_grad_norm)
    s_comb = DB.clip_scale(float(g_comb.norm()), max_grad_norm)
    err_sep = raw * s_sep - post
    err_comb = g_comb * s_comb - post
    nums = {'sep': float(err_sep.norm()), 'comb': float(err_comb.norm()), 'sep_vs_comb': float((g_comb - raw).norm())}
    dens = {'post': float(post.norm()), 'parts': float(g_pol.norm()) + coefficient * float(g_kl.norm()),
            'terms': float(term_norm_sum)}
    post_den = max(dens['post'], 1e-12)                  # the formal reconstruction_error denominator
    rec = {'e_sep': nums['sep'] / post_den, 'e_comb': nums['comb'] / post_den, 'sep_vs_comb': nums['sep_vs_comb'] / post_den,
           'clip_scale_sep': s_sep, 'clip_scale_comb': s_comb, 'numerators': nums, 'denominators': dens,
           'by_denominator': {d: {n: (v / dens[d] if dens[d] > 0 else None) for n, v in nums.items()}
                              for d in ('parts', 'terms')}}
    return rec, err_sep, err_comb


def tensor_errors(error, names_sizes, reference) -> dict:
    """Per LoRA tensor norms of an error vector: nearest-rank quantiles and the TOP largest (with the tensor's norm in
    `reference`, the post-clip gradient)."""
    rows, offset = [], 0
    for name, size in names_sizes:
        rows.append((float(error[offset:offset + size].norm()), name, float(reference[offset:offset + size].norm())))
        offset += size
    if offset != error.numel() or not rows:
        raise ValueError('error vector length differs from the LoRA tensors')
    values = sorted(v for v, _, _ in rows)
    total = sum(v * v for v in values)

    def q(p):
        return values[min(len(values) - 1, int(round(p * (len(values) - 1))))]

    top = sorted(rows, key=lambda x: (-x[0], x[1]))[:TOP]
    return {'tensors': len(rows), 'min': values[0], 'median': q(.5), 'p90': q(.9), 'p99': q(.99), 'max': values[-1],
            'top_share_of_squared_error': sum(v * v for v, _, _ in top) / total if total > 0 else None,
            'top': [{'name': n, 'error_norm': v, 'post_norm': r, 'relative': v / r if r > 0 else None} for v, n, r in top]}


def combined_terms(policy, item, indices, dcfg, adv_clip, coefficients) -> dict:
    """Step 2 of the module docstring. Reference means and old log-probabilities exactly as ddpo_components /
    ddpo_update (no grad / grad mode, detached); then per (clip, j) one forward and the backward passes g_pol,ij,
    g_kl,ij and one per coefficient of (L_pol + c L_kl) / (n T)."""
    from algorithms.ddpo import ppo_loss

    pars, dev = tuple(policy.lora_params), policy.device
    trajs = item['trajs']
    scale = len(trajs) * len(indices)
    adv = torch.as_tensor(item['advantages'], dtype=torch.float32).clamp(-adv_clip, adv_clip)
    clip = float(dcfg['clip_range'])
    with torch.no_grad(), policy.use_state(policy.reference_state):
        ref = {}
        for i, tr in enumerate(trajs):
            for j in indices:
                out = policy.log_probability(tr, j)
                ref[i, j] = out[2].detach().float().cpu()
                del out
    old = {}
    for i, tr in enumerate(trajs):
        for j in indices:
            out = policy.log_probability(tr, j)
            old[i, j] = out[1][0].detach()
            del out
    combined = dict.fromkeys(coefficients)
    term_norm_sum = dict.fromkeys(coefficients, 0.0)
    combined_norm_sum = dict.fromkeys(coefficients, 0.0)
    sums = {'policy': None, 'kl': None}
    norm_sums = {'policy': 0.0, 'kl': 0.0}
    by_j = {j: {'policy': None, 'kl': None, 'policy_norms': 0.0, 'kl_norms': 0.0, 'upstream_max': [], 'upstream_mean': []}
            for j in indices}
    rows = []
    for i, tr in enumerate(trajs):
        frames, channels = tr.xs.shape[-2:]
        for j in indices:
            _, joint, mean, _ = policy.log_probability(tr, j)
            diff = (joint[0] - old[i, j]) / (frames * channels)
            loss, active, ratio = ppo_loss(diff, adv[i].to(dev), clip)
            ref_mean = ref[i, j].to(dev)
            kl = (mean - ref_mean).square().mean() / (2 * tr.stds[j] ** 2)
            with torch.no_grad():
                upstream = (mean.detach().float() - ref_mean.float()).abs() / tr.stds[j] ** 2
            g_pol = exact_gradient(loss, pars, retain_graph=True)
            g_kl = exact_gradient(kl, pars, retain_graph=True)
            pol_norm, kl_norm = float(g_pol.norm()), float(g_kl.norm())
            row = {'clip': i, 'j': j, 'advantage': float(adv[i]), 'policy_loss': float(loss.detach()),
                   'kl': float(kl.detach()), 'ratio': float(ratio.detach()), 'ppo_clipped': not bool(active),
                   'policy_norm': pol_norm, 'kl_norm': kl_norm, 'cos_policy_kl': vector_metrics(g_pol, g_kl)['cosine'],
                   'kl_upstream_max': float(upstream.max()), 'kl_upstream_mean': float(upstream.mean()),
                   'separate_vs_combined': {}}
            for k, c in enumerate(coefficients):
                g_c = exact_gradient((loss + c * kl) / scale, pars, retain_graph=k < len(coefficients) - 1)
                gap = float((g_c - (g_pol + c * g_kl) / scale).norm())
                norm = float(g_c.norm())
                row['separate_vs_combined'][repr(float(c))] = {'abs': gap, 'rel': gap / norm if norm > 0 else None,
                                                               'combined_norm': norm}
                term_norm_sum[c] += (pol_norm + c * kl_norm) / scale
                combined_norm_sum[c] += norm
                if combined[c] is None:                  # the first backward assigns .grad ...
                    combined[c] = g_c
                else:                                    # ... the next ones add in place, in this (clip, j) order
                    combined[c].add_(g_c)
            for key, g, norm in (('policy', g_pol, pol_norm), ('kl', g_kl, kl_norm)):
                sums[key] = g.clone() if sums[key] is None else sums[key].add_(g)
                norm_sums[key] += norm
                by_j[j][key] = g.clone() if by_j[j][key] is None else by_j[j][key].add_(g)
                by_j[j][f'{key}_norms'] += norm
            by_j[j]['upstream_max'].append(row['kl_upstream_max'])
            by_j[j]['upstream_mean'].append(row['kl_upstream_mean'])
            rows.append(row)
            del joint, mean, loss, kl, g_pol, g_kl, g_c
    return {'combined': combined, 'term_norm_sum': term_norm_sum, 'scale': scale, 'rows': rows,
            'policy_sum': sums['policy'], 'kl_sum': sums['kl'],
            'cancellation': {'policy': cancellation(norm_sums['policy'], sums['policy']),
                             'kl': cancellation(norm_sums['kl'], sums['kl']),
                             'combined': {repr(float(c)): cancellation(combined_norm_sum[c], combined[c])
                                          for c in coefficients},
                             'by_timestep': {j: {'policy': cancellation(v['policy_norms'], v['policy']),
                                                 'kl': cancellation(v['kl_norms'], v['kl'])} for j, v in by_j.items()}},
            'kl_upstream_by_timestep': {j: {'max': max(v['upstream_max']),
                                            'mean': sum(v['upstream_mean']) / len(v['upstream_mean'])}
                                        for j, v in by_j.items()}}


def relative(a, b) -> float | None:
    norm = float(b.norm())
    return float((a - b).norm()) / norm if norm > 0 else None


def audit_cell(policy, state, item, indices, train, names_sizes, max_grad_norm, failures, formal_replays) -> dict:
    """Steps 1-3 for one (checkpoint, prompt). formal_replays: {coefficient: formal reconstruction_error} of the same
    cell in the formal B3 JSON (empty if the formal item did not replay it)."""
    from algorithms.ddpo import ReplayError

    dcfg, adv_clip = train['ddpo'], float(train['advantage']['clip'])
    restore_adapter(policy, state)
    parts, _ = DB.ddpo_components(policy, item, indices, dcfg, adv_clip)
    g_pol, g_kl = DB.pooled(parts, 'policy'), DB.pooled(parts, 'kl')
    del parts
    restore_adapter(policy, state)
    terms = combined_terms(policy, item, indices, dcfg, adv_clip, DB.DDPO_COEFFICIENTS)
    scale = terms['scale']
    out = {'separate': vector_metrics(g_pol, g_kl),
           'loop_vs_formal_decomposition': {'policy': relative(terms['policy_sum'] / scale, g_pol),
                                            'kl': relative(terms['kl_sum'] / scale, g_kl)},
           'cancellation': terms['cancellation'], 'kl_upstream_by_timestep': terms['kl_upstream_by_timestep'],
           'clip_timestep_terms': terms['rows'], 'replays': []}
    zero = None
    for c in DB.DDPO_COEFFICIENTS:
        try:
            displacement, post, snap, row = DB.ddpo_replay(policy, state, item, indices, train, c)
        except ReplayError as e:                         # a guard is a recorded result, never a crash
            failures.append('ddpo_replay_guard')
            out['replays'].append({'coefficient': c, 'replay_guard': str(e)})
            if zero is None:
                out['replays'] += [{'coefficient': x, 'skipped': 'coefficient-0 replay stopped at a guard'}
                                   for x in DB.DDPO_COEFFICIENTS if x != c]
                break
            continue
        if zero is None:
            zero = displacement.clone()
        row = DB.replay_record(row, displacement, post, snap, g_pol, g_kl, c, max_grad_norm, zero, gated=True)
        lin, err_sep, err_comb = linearity_errors(g_pol, g_kl, terms['combined'][c], post, c, max_grad_norm,
                                                  terms['term_norm_sum'][c])
        per_term = [r['separate_vs_combined'][repr(float(c))]['rel'] for r in terms['rows']]
        per_term = [x for x in per_term if x is not None]
        rec = {'coefficient': c, 'e_sep': row['reconstruction_error'], 'e_comb': lin['e_comb'],
               'sep_vs_comb': lin['sep_vs_comb'], 'e_sep_recomputed': lin['e_sep'],
               'pre_clip_norm_error': row['pre_clip_norm_error'], 'clip_scale': row['clip_scale'],
               'numerators': lin['numerators'], 'denominators': lin['denominators'],
               'by_denominator': lin['by_denominator'], 'clip_scale_sep': lin['clip_scale_sep'],
               'clip_scale_comb': lin['clip_scale_comb'],
               'per_term_separate_vs_combined': {'max': max(per_term, default=None),
                                                 'mean': sum(per_term) / len(per_term) if per_term else None},
               'tensor_errors': {'sep': tensor_errors(err_sep, names_sizes, post),
                                 'comb': tensor_errors(err_comb, names_sizes, post)},
               'formal_e_sep': formal_replays.get(float(c)),
               'replay': row}
        if rec['formal_e_sep'] is not None and rec['formal_e_sep'] > 0:
            rec['e_sep_over_formal'] = rec['e_sep'] / rec['formal_e_sep']
        out['replays'].append(rec)
        del displacement, post, err_sep, err_comb
    return out


# ---------------------------------------------------------------------------------------------------- formal JSON
def formal_record(cfg, item: str) -> dict:
    """The formal B3 item's STATUS and JSON (None fields when it has no JSON); comparisons only, nothing is gated."""
    d = C.path(cfg, 'ext', item)
    status = C.read_json(d / 'STATUS.json') or {}
    path = d / 'ddpo_checkpoint_step.json'
    rec = {'status_state': status.get('state'), 'status_failed': status.get('failed'), 'gpu': status.get('gpu'),
           'json_sha256': None, 'json_matches_status': None, 'data': None}
    if path.is_file():
        sha = C.sha256_file(path)
        rec.update(json_sha256=sha, json_matches_status=(status.get('outputs') or {}).get(C.rel(cfg, path)) == sha,
                   data=C.read_json(path))
    return rec


def formal_cell(formal: dict, round_index: int, sample_id: str) -> tuple:
    """(checkpoint_sha256, cohort_sha256, {coefficient: reconstruction_error}) of one cell of a formal B3 JSON."""
    ck = ((formal.get('data') or {}).get('checkpoints') or {}).get(str(round_index)) or {}
    on = ck.get('on_policy') or {}
    prompts = on.get('prompts') or []
    index = next((k for k, p in enumerate(prompts) if p.get('sample_id') == sample_id), None)
    if index is None:
        return ck.get('checkpoint_sha256'), None, {}
    cohort = (on.get('cohort_sha256') or [None] * len(prompts))[index]
    errors = {float(r['coefficient']): r['reconstruction_error'] for r in prompts[index].get('replays') or []
              if 'reconstruction_error' in r}
    return ck.get('checkpoint_sha256'), cohort, errors


# ---------------------------------------------------------------------------------------------------- handler
def run(cfg, exp, out, log=print):
    import reward as R
    from algorithms.policy import build_policy
    from ext import is_limited, run_flags
    from ext.train_variant import formal_base, reset_policy

    if is_limited(cfg) or run_flags(cfg)['mock_rm']:
        raise ValueError('This real-checkpoint replay requires the approved full design and M3 scorer')
    check_keys(exp)
    registered(exp)
    base = formal_base(cfg)
    base['_lock_sha256'] = C.verify_lock(base)['sha256']
    specs = {item: b3_spec(item) for item in TARGETS}
    n_prompts, n_replay = formal_design(exp, specs)
    resolved = {item: DB.resolve_target(base, specs[item]) for item in TARGETS}
    configs = {C.train_fingerprint(r[0]) for r in resolved.values()}
    if len(configs) != 1:
        raise ValueError('The replay targets have different training configs')
    target, _, method, runtime, record_name = resolved[FAILED_ITEM]
    train = target['train']
    indices = tuple(int(j) for j in exp['grid_indices'])
    if (len(indices) != train['train_timesteps_per_sample'] or len(set(indices)) != len(indices)
            or not all(0 <= j < train['acestep']['steps'] for j in indices)):
        raise ValueError('Invalid fixed training-timestep grid')
    plan = expected_counts(exp, int(train['group_size']))
    if plan != dict(exp['expected']):
        raise ValueError(f'YAML expected {exp["expected"]} differs from the design {plan}')
    design = C.train_sequence(C.load_split(base, 'train'))[:n_prompts]
    replayed = [row['sample_id'] for row in design[:n_replay]]
    if list(PROMPTS) != replayed:
        raise ValueError(f'prompts {list(PROMPTS)} are not the replayed prompts of the formal B3 design {replayed}')
    rows = [row for row in design if row['sample_id'] in PROMPTS]
    formal = {item: formal_record(base, item) for item in TARGETS}
    gpu = C.gpu_name()
    if not formal[FAILED_ITEM]['gpu'] or gpu != formal[FAILED_ITEM]['gpu']:
        raise ValueError(f'card {gpu!r} differs from the card of the formal FAIL {formal[FAILED_ITEM]["gpu"]!r}')
    policy = build_policy(target)
    reset_policy(policy, target, int(train['lora']['init_seed']))
    frozen = policy.frozen_hashes()
    if frozen.get('non_lora_requires_grad', 0):
        raise RuntimeError('Frozen model exposes trainable non-LoRA parameters')
    rule = DB.code_rule(runtime, exp['trainer_code_sha256'], method)
    states = {(item, r): B3.checked_checkpoint(target, resolved[item][1], r, policy, rule, method=method)
              for item in TARGETS for r in TARGETS[item]['rounds']}
    reference_sha = policy.lora_sha256(policy.reference_state)
    if any(policy.lora_sha256(s[0]['lora']) == reference_sha for s in states.values()):
        raise ValueError('A replayed checkpoint is the reference adapter (round 0 is not part of this replay)')
    reward = R.build_reward(target, mock=False)
    try:
        cohorts = {key: DB.cohort(target, policy, reward, state['lora'], rows, log, f'replay {key[0]} round {key[1]}')
                   for key, (state, _) in states.items()}
    finally:
        reward.close()
    names_sizes = [(name, p.numel()) for name, p in policy.lora_named]
    max_grad_norm = float(train['max_grad_norm'])
    failures, cells = [], []
    for (item, r), (state, sha) in states.items():
        for cohort_item in cohorts[item, r]:
            sid = cohort_item['sample_id']
            log(f'B3 linearity replay {item} checkpoint {r} {sid}')
            f_ck, f_cohort, f_errors = formal_cell(formal[item], r, sid)
            cell = {'target': item, 'formal_run_dir': TARGETS[item]['formal_run_dir'], 'checkpoint': r,
                    'sample_id': sid, 'checkpoint_sha256': sha, 'cohort_sha256': cohort_item['sha256'],
                    'formal_checkpoint_sha256_equal': None if f_ck is None else sha == f_ck,
                    'formal_cohort_sha256_equal': None if f_cohort is None else cohort_item['sha256'] == f_cohort,
                    'scores': cohort_item['scores'], 'advantages': [float(a) for a in cohort_item['advantages']],
                    'zero_variance': cohort_item['zero_variance']}
            cell.update(audit_cell(policy, state, cohort_item, indices, train, names_sizes, max_grad_norm, failures,
                                   f_errors))
            cells.append(cell)
    if policy.frozen_hashes() != frozen:
        raise RuntimeError('Frozen model weights changed in the diagnostic')
    done = [rep for cell in cells for rep in cell['replays'] if 'e_sep' in rep]
    c0 = [rep['e_sep'] for rep in done if rep['coefficient'] == 0.0]
    failed = sorted(set(failures))
    if len(c0) != len(cells) or not all(math.isfinite(e) and e <= C0_MAX for e in c0):
        failed.append('c0_reconstruction_error')
    counts = {'targets': len({c['target'] for c in cells}), 'checkpoints': len(states), 'cells': len(cells),
              'replays': len(done), 'combined_gradients': len(done),
              'clip_timestep_terms': sum(len(c['clip_timestep_terms']) for c in cells)}
    path = Path(out) / JSON_NAME
    body = {'design': 'Wave 25s B mechanism (PHASE2_W25S_NUMERICS_PREREG.md): separate vs combined per-(clip, j) '
                      'gradients against the real ddpo_update replay, formal bf16 numerics, formal B3 cohorts.',
            'numerics': 'formal (bf16 autocast DiT, fp32 LoRA masters)', 'method': method,
            'targets': {item: {**TARGETS[item], 'rounds': list(TARGETS[item]['rounds']),
                               'run_dir': C.rel(base, resolved[item][1]),
                               'formal_status': {k: v for k, v in formal[item].items() if k != 'data'}}
                        for item in TARGETS},
            'trainer_code_sha256': exp['trainer_code_sha256'], 'code_record': record_name,
            'train_fingerprint': C.train_fingerprint(target), 'prompts': list(PROMPTS), 'grid_indices': list(indices),
            'grid': DB.grid_constants(policy, indices), 'coefficients': list(DB.DDPO_COEFFICIENTS),
            'formal_design': {'n_prompts': n_prompts, 'replay_prompts': n_replay}, 'c0_max': C0_MAX,
            'cells': cells, 'max_e_sep': max((rep['e_sep'] for rep in done), default=None),
            'max_e_comb': max((rep['e_comb'] for rep in done), default=None),
            'max_c0_e_sep': max(c0, default=None), 'failures': failed, 'gpu': policy.gpu_name(),
            'card_of_formal_fail': formal[FAILED_ITEM]['gpu'], 'data_lock_sha256': base['_lock_sha256'],
            'code_sha256': C.sha256_file(Path(__file__)), 'peak_vram_gb': C.torch_peaks(reset=False)['peak_vram_gb']}
    C.write_json(path, sanitize(body))
    return result(counts, exp['expected'], failed=failed, outputs=[path], max_e_sep=body['max_e_sep'],
                  max_e_comb=body['max_e_comb'], max_c0_e_sep=body['max_c0_e_sep'])
