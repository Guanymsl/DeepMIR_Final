"""Finite D100 gates for matched NFT continuations. Operates on accepted EVD caches."""

from pathlib import Path

import numpy as np

import common as C
from ext import devset, is_limited, result, run_flags, score


LRS = ('low', 'high')
CELLS = ('low_weak', 'low_strong', 'high_weak', 'high_strong')


def signed_eval(root, name, *, require_features):
    directory = root / 'ext' / name
    status = C.read_json(directory / 'STATUS.json') or {}
    if (status.get('state') != 'PASS' or status.get('mock_rm') is not False or status.get('limited')
            or status.get('failed')):
        raise ValueError(f'{name}: expected accepted full EVD')
    base = name == 'X01_cfg_1v7'
    evd = directory if base else directory / 'run' / 'evd'
    feature_file = 'embeddings.npz' if base else '_features.npz'
    files = ['per_clip.csv', 'set_metrics.json']
    if require_features:
        files.append(feature_file)
    for filename in files:
        path = evd / filename
        if status.get('outputs', {}).get(path.relative_to(root).as_posix()) != C.sha256_file(path):
            raise ValueError(f'{name}: {filename} differs from accepted STATUS')
    groups = C.read_json(evd / 'set_metrics.json') or {}
    group = status['result']['evd']['returned_groups'][0] if not base else next(
        key for key in groups if key.endswith('|base|cfg1|s50'))
    model = 'base' if base else status['result']['evd']['spec']
    rows = [row for row in C.read_csv(evd / 'per_clip.csv') if row['model'] == model
            and float(row['cfg_scale']) == 1.0 and int(row['steps']) == 50 and int(row['k']) == 0]
    rows.sort(key=lambda row: row['prompt_id'])
    ids = [row['prompt_id'] for row in rows]
    if len(ids) != 100 or len(set(ids)) != 100 or groups[group]['n_prompts'] != 100:
        raise ValueError(f'{name}: invalid D100 cohort')
    values = {key: np.array([float(row[key]) for row in rows]) for key in ('clap', 'kl_passt', 'm3')}
    fad = float(groups[group]['fad'])
    if not np.isfinite(fad) or not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError(f'{name}: non-finite D100 scores')
    frames = None
    if require_features:
        with np.load(evd / feature_file, allow_pickle=False) as archive:
            index = {str(key): i for i, key in enumerate(archive['keys'])}
            if len(index) != len(archive['keys']):
                raise ValueError(f'{name}: duplicate AV feature keys')
            frames = archive['vggish_frames' if base else 'vggish'][[index[score.clip_key(row)] for row in rows]]
        if frames.shape != (100, 10, 128) or not np.isfinite(frames).all():
            raise ValueError(f'{name}: invalid VGGish frames')
    return ids, values, frames, fad, status


def check_pair_metadata(pair, statuses, lr, seed):
    left, right = (statuses[pair[f'{lr}_{arm}']] for arm in ('weak', 'strong'))
    if not left.get('code_sha256') or left['code_sha256'] != right.get('code_sha256'):
        raise ValueError('Same-runtime contrast requires identical extension trainer digests')
    for status, coefficient in ((left, 1e-4), (right, 1.0)):
        info = status['result']
        overrides = dict(info['overrides'])
        got_seed = overrides.pop('seed', 42)
        got_lr = float(overrides.pop('learning_rate', 1e-4))
        got_coefficient = float(overrides.pop('nft.reference_coefficient', 1e-4))
        rounds = overrides.pop('rounds', 200)
        order = overrides.pop('prompt_order', None)
        if (info['method'] != 'diffusion_nft' or got_seed != seed or got_coefficient != coefficient
                or got_lr != (4e-5 if lr == 'low' else 1e-4) or overrides
                or rounds not in (200, 600) or order != ('repeat' if rounds == 600 else None)
                or status['counts']['rounds'] != rounds or status['counts']['optimizer_steps'] != rounds):
            raise ValueError('Unexpected method, seed, LR, reference coefficient, or training budget')
    if left['result']['formal_train_fingerprint'] != right['result']['formal_train_fingerprint']:
        raise ValueError('Control and treatment have different formal train locks')
    if left['counts']['rounds'] != right['counts']['rounds']:
        raise ValueError('Control and treatment have different training budgets')


def draws_for(values, frames, reference, signed_fad, draws):
    means = {key: (v.mean(), v[draws].mean(axis=1)) for key, v in values.items()}
    if frames is None:
        return {**means, 'fad': (signed_fad, None)}
    engine = score.E()
    ref = engine.ClipStats(list(reference))
    generated = engine.ClipStats(list(frames))
    n = reference.shape[0]
    picks = np.vstack([np.arange(n), draws[:1000]])
    fad = np.array([engine.frechet_distance(*generated.stats(pick), *ref.stats(pick)) for pick in picks])
    if not np.isfinite(fad).all() or abs(float(fad[0]) - signed_fad) > 1e-4:
        raise ValueError('Cached VGGish features do not reproduce the accepted FAD point estimate')
    return {**means, 'fad': (fad[0], fad[1:])}


def contrast(samples, coefficients):
    values = {}
    for metric in ('clap', 'kl_passt', 'fad', 'm3'):
        point = sum(weight * samples[name][metric][0] for name, weight in coefficients.items())
        pairs = [(weight, samples[name][metric][1]) for name, weight in coefficients.items()]
        ci = None
        if all(draws is not None for _, draws in pairs):
            distribution = sum(weight * draws for weight, draws in pairs)
            ci = np.quantile(distribution, [.025, .975]).tolist()
        values[metric] = {'delta': float(point), 'ci95': ci}
    return values


def independent_gain(metrics):
    return (metrics['clap']['ci95'][0] > 0 or (metrics['fad']['ci95'] is not None and metrics['fad']['ci95'][1] < 0)
            or metrics['kl_passt']['ci95'][1] < 0)


def quality(metrics, *, strict):
    def limit(metric, index):
        if not strict:
            return metrics[metric]['delta']
        ci = metrics[metric]['ci95']
        if ci is None:
            raise ValueError(f'{metric}: strict gate requires a paired interval')
        return ci[index]

    margins = (limit('clap', 0) >= -.01 and limit('fad', 1) <= .5 and limit('kl_passt', 1) <= .05)
    return margins and (not strict or independent_gain(metrics))


def evaluate_group(samples, group):
    comparisons = {}
    for lr in (lr for lr in LRS if f'{lr}_strong' in group):
        strong, weak = group[f'{lr}_strong'], group[f'{lr}_weak']
        comparisons[lr] = {'strong_vs_base': contrast(samples, {strong: 1, 'X01_cfg_1v7': -1}),
                           'strong_vs_weak': contrast(samples, {strong: 1, weak: -1})}
    if set(group) == set(CELLS):
        a, b, c, d = (group[key] for key in CELLS)
        comparisons['interaction'] = contrast(samples, {a: -1, b: 1, c: 1, d: -1})
        comparisons['lr'] = contrast(samples, {a: .5, b: .5, c: -.5, d: -.5})
        comparisons['ref'] = contrast(samples, {a: -.5, b: .5, c: -.5, d: .5})
    return comparisons


def decision(mode, by_seed, selected_lr=None):
    if mode == 'factorial_entry':
        comp = by_seed[42]
        recovery = [independent_gain(comp[lr]['strong_vs_weak']) for lr in LRS]
        interaction = any(np.prod(comp['interaction'][key]['ci95']) > 0 for key in ('clap', 'kl_passt'))
        return any(ok and quality(comp[lr]['strong_vs_base'], strict=False) for lr, ok in zip(LRS, recovery)) and (
            interaction or all(recovery))
    if mode not in ('long_entry', 'confirmation_entry') or selected_lr not in LRS or set(by_seed) != {43, 44}:
        raise ValueError('Unregistered continuation gate')
    candidates = [lr for lr in LRS if all(lr in comp and quality(comp[lr]['strong_vs_base'], strict=True)
                                          and independent_gain(comp[lr]['strong_vs_weak']) for comp in by_seed.values())]
    # One LR is allowed to enter the expensive confirmation. If both pass, prefer the lower LR, fixed in advance.
    return bool(candidates) and selected_lr == candidates[0]


def run(cfg, exp, out, log=print):
    if is_limited(cfg) or run_flags(cfg)['mock_rm']:
        raise ValueError('The gate needs locked D100 production evidence')
    C.verify_lock(cfg)
    paths = devset.dev_paths(cfg)
    rows = devset.load_dev(paths)
    require_features = exp['mode'] != 'factorial_entry'
    groups = {int(seed): names for seed, names in exp['cohorts'].items()}
    names = {'X01_cfg_1v7'} | {name for cells in groups.values() for name in cells.values()}
    root = C.root(cfg)
    inputs = {name: signed_eval(root, name, require_features=require_features) for name in sorted(names)}
    statuses = {name: data[-1] for name, data in inputs.items()}
    for seed, group in groups.items():
        for lr in (lr for lr in LRS if f'{lr}_strong' in group):
            check_pair_metadata(group, statuses, lr, seed)
        if len({statuses[name]['code_sha256'] for name in group.values()}) != 1:
            raise ValueError('Mixed-runtime factorial cell')
    ordered = sorted(row['sample_id'] for row in rows)
    if len(ordered) != 100 or len(set(ordered)) != 100:
        raise ValueError('Invalid locked D100 support')
    reference = None
    if require_features:
        cache = paths.cache / f'dev_refs_{devset.lock_sha(paths)[:16]}' / 'eval' / 'cache' / 'av'
        namespace = score.E()._evaluator_id(score.E().C.eval_cfg(cfg), 'av')
        meta = C.read_json(cache / 'reference.json') or {}
        hashes = {row['sample_id']: row['reference_sha256'] for row in rows}
        ids = meta.get('ids', [])
        target = cache / 'reference.npz'
        if (sorted(ids) != ordered or meta != {**namespace, 'ids': ids, 'wav_sha256': [hashes[pid] for pid in ids]}
                or C.sha256_file(target) != exp['reference_features_sha256']):
            raise ValueError('Locked reference evaluator cache does not match the reviewed D100 inputs')
        index = {pid: i for i, pid in enumerate(ids)}
        with np.load(target, allow_pickle=False) as archive:
            reference = archive['vggish'][[index[pid] for pid in ordered]].astype(np.float64)
        if reference.shape != (100, 10, 128) or not np.isfinite(reference).all():
            raise ValueError('Invalid locked reference features')
    draws = np.random.default_rng(42).integers(100, size=(4000, 100))
    samples = {}
    for name, (ids, values, frames, fad, _) in inputs.items():
        if ids != ordered:
            raise ValueError(f'{name}: different D100 prompt support')
        samples[name] = draws_for(values, frames, reference, fad, draws)
    by_seed = {seed: evaluate_group(samples, group) for seed, group in groups.items()}
    accepted = decision(exp['mode'], by_seed, exp.get('selected_lr'))
    out = Path(out) / 'D100_GATE.json'
    C.write_json(out, {'decision': 'PASS' if accepted else 'NOT_QUALIFIED', 'mode': exp['mode'],
                       'selected_lr': exp.get('selected_lr'), 'independent_bootstrap_prompts': 100,
                       'bootstrap_draws': {'mean': 4000, 'fad': 1000 if require_features else 0}, 'by_seed': by_seed,
                       'reference_features_sha256': exp.get('reference_features_sha256') if require_features else None,
                       'verified_outputs': {name: {key: val for key, val in status['outputs'].items()
                                                   if Path(key).name in ('per_clip.csv', 'set_metrics.json')
                                                   or (require_features and Path(key).name in ('embeddings.npz', '_features.npz'))}
                                            for name, status in statuses.items()},
                       'trainer_sha256': {name: status.get('code_sha256') for name, status in statuses.items()}})
    return result({'prompts': 100, 'training_seeds': len(groups)}, exp['expected'],
                  failed=[] if accepted else ['scientific_gate_not_qualified'], outputs=[out],
                  gate_source_sha256=C.sha256_file(Path(__file__)))
