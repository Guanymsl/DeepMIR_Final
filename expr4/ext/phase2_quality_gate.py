"""Finite D100 gates for matched NFT continuations. Operates on accepted EVD caches."""

from pathlib import Path

import numpy as np

import common as C
from ext import devset, is_limited, result, run_flags, score


LRS = ('low', 'high')
CELLS = ('low_weak', 'low_strong', 'high_weak', 'high_strong')


# Wave 26e (expr4/phase3/docs/PHASE2_W26E_FEATURES_COMPAT.md): three accepted trainer EVDs whose STATUS predates the
# registration of `_features.npz` in `outputs` (key absent; never a different hash). For these names only, and only
# when the key is absent, the features file is accepted without a STATUS hash if it is not newer than the accepted
# STATUS.json (no tolerance). Its content is then verified by every gate that reads frames: draws_for recomputes the
# FAD point estimate from these VGGish frames and must reproduce the signed set_metrics.json FAD within the
# unchanged 1e-4. A registered but different hash still fails. The observed sha256 is reported as
# `legacy_unregistered_features`, never written into or presented as a STATUS output.
LEGACY_UNREGISTERED_FEATURES = frozenset({'P2_DDPO_lr3e4', 'P2_Q4_modern_base_s42', 'P2_Q4_modern_highstrong_s42'})
LEGACY_FEATURES_CHECK = ('features file not newer than the accepted STATUS.json; content verified by reproducing the '
                         'signed FAD point estimate from its VGGish frames (draws_for, |difference| <= 1e-4)')


def signed_eval(root, name, *, require_features, base=None):
    # `base` (wave 25r): a gen_eval Base EVD other than X01_cfg_1v7 (P2_V1_base_evd). Omitted = the original rule.
    directory = root / 'ext' / name
    status = C.read_json(directory / 'STATUS.json') or {}
    if (status.get('state') != 'PASS' or status.get('mock_rm') is not False or status.get('limited')
            or status.get('failed')):
        raise ValueError(f'{name}: expected accepted full EVD')
    base = name == 'X01_cfg_1v7' if base is None else bool(base)
    evd = directory if base else directory / 'run' / 'evd'
    feature_file = 'embeddings.npz' if base else '_features.npz'
    files = ['per_clip.csv', 'set_metrics.json']
    if require_features:
        files.append(feature_file)
    outputs, legacy = status.get('outputs', {}), None
    for filename in files:
        path = evd / filename
        key = path.relative_to(root).as_posix()
        if (filename == '_features.npz' and not base and name in LEGACY_UNREGISTERED_FEATURES and key not in outputs
                and path.is_file()):
            status_file = directory / 'STATUS.json'
            if path.stat().st_mtime_ns > status_file.stat().st_mtime_ns:
                raise ValueError(f'{name}: unregistered _features.npz is newer than the accepted STATUS')
            legacy = {'path': key, 'sha256': C.sha256_file(path), 'mtime_ns': path.stat().st_mtime_ns,
                      'status_mtime_ns': status_file.stat().st_mtime_ns, 'check': LEGACY_FEATURES_CHECK}
            continue
        if outputs.get(key) != C.sha256_file(path):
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
    if legacy is not None:
        status = {**status, '_legacy_unregistered_features': legacy}
    return ids, values, frames, fad, status


def _legacy_features(statuses):
    return {name: s['_legacy_unregistered_features'] for name, s in statuses.items()
            if s.get('_legacy_unregistered_features')}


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
    if exp.get('mode') == B3N_MODE:                  # wave 25s (PHASE2_W25S_NUMERICS_PREREG.md); no D100 input
        return run_b3_numerical(cfg, exp, out, log)
    if exp.get('mode') == AR2_MODE:                  # wave 26j (PHASE2X_AR2_PREREG.md section 5); no D100 input
        return run_ar2_replication(cfg, exp, out, log)
    if exp.get('mode') in MECHANICAL_MODES:          # wave 25r (PHASE2_W25R_PREREG.md); every other mode unchanged
        return run_mechanical(cfg, exp, out, log)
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
                       'trainer_sha256': {name: status.get('code_sha256') for name, status in statuses.items()},
                       'legacy_unregistered_features': _legacy_features(statuses)})
    return result({'prompts': 100, 'training_seeds': len(groups)}, exp['expected'],
                  failed=[] if accepted else ['scientific_gate_not_qualified'], outputs=[out],
                  gate_source_sha256=C.sha256_file(Path(__file__)))


# ---------------------------------------------------------------------------------------------------- wave 25r
# Mechanical versions of two rules written before their results (ext/docs/PHASE2_W25R_PREREG.md):
#   lr_replication  PHASE2_W25O_PREREG.md section 5 + post-review supplement 2: s43/s44 of one matched-LR cell;
#   v1_expansion    PHASE2_V1_VS_15_PREREG.md "擴展 gate" (200 rounds -> s43/s44), one gate per v1 arm.
# Limits and the registered wiring are constants copied from those documents, never read from YAML; the YAML must
# restate the wiring and is refused when it differs. GQ is quality(..., strict=True) against the same-card Base.
MECHANICAL_MODES = ('lr_replication', 'v1_expansion', 'reg_replication')    # reg_replication: wave 26j (below)
LR_FAD_POINT_LIMIT = 4.4          # |FAD(cell) - FAD(adjacent)| > 4.4 (strict): 5090 same-setting rerun range
LR_M3_POINT_LIMIT = .80           # |mean M3(cell) - mean M3(adjacent)| > .80 (strict)
V1_FAD_UPPER_LIMIT = .5           # v1 formal arm: FAD CI95 upper bound vs the v1 Base <= +.50 = "opposite to 1.5"
LR_BASE, V1_BASE = 'X01_cfg_1v7', 'P2_V1_base_evd'
# cell -> (adjacent existing cell, adjacent cell used if the first one ends FAIL, same-method LR 1e-4 cell)
LR_CELLS = {
    'P2_LR_ddpo_lr1e4_s42': ('P2_DDPO_lr3e4', None, None),
    'P2_LR_ddpo_lr4e5_s42': ('P2_LR_ddpo_lr1e4_s42', 'P2_DDPO_lr3e4', 'P2_LR_ddpo_lr1e4_s42'),
    'P2_LR_nft_lr6e4_weak_s42': ('P2_Q4_modern_base_s42', None, 'P2_Q4_modern_base_s42'),
    'P2_LR_nft_lr6e4_strong_s42': ('P2_Q4_modern_highstrong_s42', None, 'P2_Q4_modern_highstrong_s42'),
}
V1_CELLS = {'formal': 'P2_V1_nft_formal_s42', 'strong': 'P2_V1_nft_strong_s42'}
V1_ARM_RULES = {'formal': ('gq', 'fad_upper'), 'strong': ('gq',)}
GATE_SEED, GATE_ROUNDS = 42, 200
COMMON_KEYS = {'id', 'type', 'phase2_quality_gate', 'mode', 'gpu_contains', 'reference_features_sha256', 'expected',
               'controller'}
MODE_KEYS = {'lr_replication': ({'cell', 'neighbor', 'lr1e4_cell', 'base', 'runs'}, {'neighbor_if_failed'}),
             'v1_expansion': ({'arm', 'cell', 'base', 'runs'}, set()),
             'reg_replication': ({'pair', 'ablation', 'control', 'base', 'runs'}, {'equivalence'})}


def _norm(value):
    if value is None or isinstance(value, bool):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def check_gate_keys(exp):
    required, optional = MODE_KEYS[exp['mode']]
    missing = (required | COMMON_KEYS) - set(exp)
    extra = set(exp) - required - optional - COMMON_KEYS
    if missing or extra:
        raise ValueError(f"{exp.get('id')}: {exp['mode']} gate keys missing {sorted(missing)}, unexpected {sorted(extra)}")


def lr_roles(root, exp):
    """{cell, neighbor, lr1e4, base} of one lr_replication gate. The adjacent-cell fallback is taken only when the
    primary adjacent cell has a terminal FAIL record; any other non-PASS state stops the gate (it cannot choose)."""
    cell = exp['cell']
    if cell not in LR_CELLS:
        raise ValueError(f'{cell}: not a registered wave-25o cell')
    neighbor, fallback, lr1e4 = LR_CELLS[cell]
    if (exp['neighbor'], exp.get('neighbor_if_failed'), exp['lr1e4_cell'], exp['base']) != (neighbor, fallback, lr1e4,
                                                                                              LR_BASE):
        raise ValueError(f'{cell}: YAML wiring differs from PHASE2_W25O_PREREG.md supplement 2')
    selection = {'primary': neighbor, 'if_failed': fallback, 'primary_state': None, 'used': neighbor}
    if fallback is not None:
        state = (C.read_json(root / 'ext' / neighbor / 'STATUS.json') or {}).get('state')
        selection['primary_state'] = state
        if state == 'FAIL':
            selection['used'] = fallback
            lr1e4 = None if lr1e4 == neighbor else lr1e4
        elif state != 'PASS':
            raise ValueError(f'{neighbor}: adjacent cell has no terminal PASS/FAIL record (state {state!r})')
    return {'cell': cell, 'neighbor': selection['used'], 'lr1e4': lr1e4, 'base': LR_BASE}, selection


def v1_roles(exp):
    arm = exp['arm']
    if arm not in V1_CELLS or exp['cell'] != V1_CELLS[arm] or exp['base'] != V1_BASE:
        raise ValueError(f"{exp.get('id')}: YAML wiring differs from PHASE2_V1_VS_15_PREREG.md")
    return {'cell': exp['cell'], 'base': V1_BASE}


def check_run_identity(name, status, want):
    """A training input is the registered cell: method, overrides (numbers compared as floats), s42, 200 rounds."""
    info = status.get('result') or {}
    got = {key: _norm(val) for key, val in (info.get('overrides') or {}).items()}
    expected = {key: _norm(val) for key, val in (want.get('overrides') or {}).items()}
    counts = status.get('counts') or {}
    if (status.get('type') != 'train_variant' or info.get('method') != want.get('method') or got != expected
            or got.get('seed', GATE_SEED) != GATE_SEED or counts.get('rounds') != GATE_ROUNDS
            or counts.get('optimizer_steps') != GATE_ROUNDS or not info.get('formal_train_fingerprint')):
        raise ValueError(f'{name}: method, overrides, seed or training budget differ from the registered cell')


def check_v1_base(root, name, status):
    """The v1 Base EVD was generated with the ACE-Step v1 backend (its resolved config, sha256-checked)."""
    import yaml
    path = root / 'ext' / name / 'resolved_config.yaml'
    if not path.is_file() or C.sha256_file(path) != status.get('resolved_config_sha256'):
        raise ValueError(f'{name}: resolved config differs from the accepted STATUS')
    resolved = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if (resolved.get('ext') or {}).get('backend') != 'acestep_v1':
        raise ValueError(f'{name}: not an ACE-Step v1 Base EVD')


def locked_reference(cfg, exp, paths, rows, ordered):
    """The locked D100 VGGish reference frames (same checks as run())."""
    cache = paths.cache / f'dev_refs_{devset.lock_sha(paths)[:16]}' / 'eval' / 'cache' / 'av'
    namespace = score.E()._evaluator_id(score.E().C.eval_cfg(cfg), 'av')
    meta = C.read_json(cache / 'reference.json') or {}
    hashes = {row['sample_id']: row['reference_sha256'] for row in rows}
    ids = meta.get('ids', [])
    target = cache / 'reference.npz'
    if (sorted(ids) != ordered or meta != {**namespace, 'ids': ids, 'wav_sha256': [hashes[pid] for pid in ids]}
            or not target.is_file() or C.sha256_file(target) != exp['reference_features_sha256']):
        raise ValueError('Locked reference evaluator cache does not match the reviewed D100 inputs')
    index = {pid: i for i, pid in enumerate(ids)}
    with np.load(target, allow_pickle=False) as archive:
        reference = archive['vggish'][[index[pid] for pid in ordered]].astype(np.float64)
    if reference.shape != (100, 10, 128) or not np.isfinite(reference).all():
        raise ValueError('Invalid locked reference features')
    return reference


def gq_record(metrics):
    """GQ verdict (quality(strict=True)) with each margin it reads, for the gate record."""
    clap, fad, kl = (metrics[key]['ci95'] for key in ('clap', 'fad', 'kl_passt'))
    return {'pass': bool(quality(metrics, strict=True)), 'clap_ci95_lower': clap[0], 'clap_lower_min': -.01,
            'fad_ci95_upper': fad[1], 'fad_upper_max': .5, 'kl_passt_ci95_upper': kl[1], 'kl_passt_upper_max': .05,
            'independent_gain': bool(independent_gain(metrics)), 'metrics': metrics}


def lr_replication_decision(points, gq_cell, gq_lr1e4):
    """PHASE2_W25O_PREREG.md section 5. points = {'fad': (cell, adjacent), 'm3': (cell, adjacent)} (accepted D100
    FAD; mean per-clip M3); gq_* = GQ verdicts vs the same-card Base, gq_lr1e4 None = condition not applicable.
    Replicate when ANY condition holds; the point limits are strict (a difference of exactly 4.4 / .80 does not)."""
    if not isinstance(gq_cell, bool) or not (gq_lr1e4 is None or isinstance(gq_lr1e4, bool)):
        raise ValueError('GQ verdicts must be booleans')
    conditions = {}
    for metric, limit in (('fad', LR_FAD_POINT_LIMIT), ('m3', LR_M3_POINT_LIMIT)):
        cell, adjacent = (float(value) for value in points[metric])
        delta = cell - adjacent
        if not np.isfinite(delta):
            raise ValueError(f'{metric}: non-finite point estimate')
        conditions[f'{metric}_point_vs_adjacent'] = {
            'rule': '|cell - adjacent| > threshold', 'applicable': True, 'cell': cell, 'adjacent': adjacent,
            'delta': delta, 'abs_delta': abs(delta), 'threshold': limit, 'triggered': bool(abs(delta) > limit)}
    conditions['gq_differs_from_lr1e4'] = {
        'rule': 'GQ(cell vs Base) != GQ(same-method LR 1e-4 cell vs Base)', 'applicable': gq_lr1e4 is not None,
        'cell_gq_pass': gq_cell, 'lr1e4_gq_pass': gq_lr1e4, 'triggered': bool(gq_lr1e4 is not None and gq_cell != gq_lr1e4)}
    return any(c['triggered'] for c in conditions.values()), conditions


def v1_expansion_decision(arm, metrics):
    """PHASE2_V1_VS_15_PREREG.md expansion gate, per arm: GQ vs the v1 Base passes, or (formal arm only, the
    prereg's own example of a degradation opposite to 1.5) the FAD CI95 upper bound vs the v1 Base is <= +.50."""
    if arm not in V1_ARM_RULES:
        raise ValueError(f'{arm}: not a registered v1 arm')
    record = gq_record(metrics)
    upper = metrics['fad']['ci95'][1]
    if not np.isfinite(upper):
        raise ValueError('fad: non-finite interval')
    applicable = 'fad_upper' in V1_ARM_RULES[arm]
    conditions = {
        'gq_vs_v1_base': {'rule': 'GQ(arm vs v1 Base) passes', 'applicable': True,
                          **{key: val for key, val in record.items() if key != 'metrics'}, 'triggered': record['pass']},
        'fad_upper_vs_v1_base': {'rule': 'FAD CI95 upper(arm - v1 Base) <= threshold', 'applicable': applicable,
                                 'value': float(upper), 'threshold': V1_FAD_UPPER_LIMIT,
                                 'triggered': bool(applicable and upper <= V1_FAD_UPPER_LIMIT)}}
    return any(c['triggered'] for c in conditions.values()), conditions


def _verified_files(status):
    keep = ('per_clip.csv', 'set_metrics.json', 'embeddings.npz', '_features.npz')
    return {key: val for key, val in (status.get('outputs') or {}).items() if Path(key).name in keep}


def run_mechanical(cfg, exp, out, log=print):
    """lr_replication / v1_expansion gate: PASS releases the registered s43/s44 items; NOT_QUALIFIED ends FAIL
    (scientific_gate_not_qualified) so they never start; missing or inconsistent inputs raise (FAIL, no record)."""
    if is_limited(cfg) or run_flags(cfg)['mock_rm']:
        raise ValueError('The gate needs locked D100 production evidence')
    mode = exp['mode']
    check_gate_keys(exp)
    C.verify_lock(cfg)
    paths = devset.dev_paths(cfg)
    rows = devset.load_dev(paths)
    ordered = sorted(row['sample_id'] for row in rows)
    if len(ordered) != 100 or len(set(ordered)) != 100:
        raise ValueError('Invalid locked D100 support')
    root = C.root(cfg)
    if mode == 'lr_replication':
        roles, selection = lr_roles(root, exp)
        registered = {exp['cell'], exp['neighbor'], exp.get('neighbor_if_failed'), exp['lr1e4_cell']} - {None}
    elif mode == REG_MODE:                           # wave 26j: (c) is read only when its terminal state is PASS
        roles, selection = reg_roles(root, exp)
        registered = {exp['ablation'], exp['control'], exp.get('equivalence')} - {None}
    else:
        roles, selection = v1_roles(exp), None
        registered = {exp['cell']}
    if set(exp['runs'] or {}) != registered:
        raise ValueError(f"{exp['id']}: `runs` must list exactly the registered training inputs {sorted(registered)}")
    base = roles['base']
    trained = sorted({name for role, name in roles.items() if role != 'base' and name is not None})
    inputs = {name: signed_eval(root, name, require_features=True) for name in trained}
    inputs[base] = signed_eval(root, base, require_features=True, base=True)
    statuses = {name: data[-1] for name, data in inputs.items()}
    gpu = str(exp['gpu_contains'] or '')
    for name, status in statuses.items():
        if not gpu or gpu not in str(status.get('gpu')):
            raise ValueError(f'{name}: not evaluated on the registered card {gpu!r}')
    for name in trained:
        check_run_identity(name, statuses[name], exp['runs'][name])
    if len({statuses[name]['result']['formal_train_fingerprint'] for name in trained}) != 1:
        raise ValueError('Training inputs have different formal train locks')
    if statuses[base].get('type') != 'gen_eval':
        raise ValueError(f'{base}: expected a gen_eval Base EVD')
    if mode == 'v1_expansion':
        check_v1_base(root, base, statuses[base])
    reference = locked_reference(cfg, exp, paths, rows, ordered)
    draws = np.random.default_rng(42).integers(100, size=(4000, 100))
    samples = {}
    for name, (ids, values, frames, fad, _) in inputs.items():
        if ids != ordered:
            raise ValueError(f'{name}: different D100 prompt support')
        samples[name] = draws_for(values, frames, reference, fad, draws)
    gq = {name: gq_record(contrast(samples, {name: 1, base: -1})) for name in trained}
    if mode == 'lr_replication':
        cell, adjacent, lr1e4 = roles['cell'], roles['neighbor'], roles['lr1e4']
        points = {'fad': (inputs[cell][3], inputs[adjacent][3]),
                  'm3': (inputs[cell][1]['m3'].mean(), inputs[adjacent][1]['m3'].mean())}
        accepted, conditions = lr_replication_decision(points, gq[cell]['pass'], gq[lr1e4]['pass'] if lr1e4 else None)
        if lr1e4 is None:
            conditions['gq_differs_from_lr1e4']['reason'] = (
                'this cell is the DDPO LR 1e-4 cell' if LR_CELLS[cell][2] is None else
                'the LR 1e-4 cell ended FAIL: no GQ verdict, the condition is not evaluable (counted as not met)')
        rule = 'PHASE2_W25O_PREREG.md section 5 + supplement 2'
    elif mode == REG_MODE:
        accepted, conditions, reg_extra = reg_gate_record(root, roles, selection, inputs, statuses, gq)
        rule = REG_RULE
        selection = None                             # (c)'s state is recorded under `equivalence_selection`
    else:
        accepted, conditions = v1_expansion_decision(exp['arm'], gq[roles['cell']]['metrics'])
        rule = 'PHASE2_V1_VS_15_PREREG.md expansion gate (200 rounds -> s43/s44)'
    decision_name = 'PASS' if accepted else 'NOT_QUALIFIED'
    path = Path(out) / 'D100_GATE.json'
    record = {
        'decision': decision_name, 'mode': mode, 'gate': exp['id'], 'arm': exp.get('arm'), 'rule': rule,
        'prereg': 'ext/docs/PHASE2_W25R_PREREG.md', 'roles': roles, 'neighbor_selection': selection,
        'conditions': conditions, 'replicate_if': 'any condition triggered',
        'limits': {'fad_point_abs_gt': LR_FAD_POINT_LIMIT, 'm3_point_abs_gt': LR_M3_POINT_LIMIT,
                   'v1_fad_upper_le': V1_FAD_UPPER_LIMIT, 'gq': 'CLAP lo >= -.01, FAD hi <= +.50, KL-PaSST hi <= +.05, '
                                                              'and at least one independent gain'},
        'gq_vs_base': gq, 'independent_bootstrap_prompts': 100, 'bootstrap_draws': {'mean': 4000, 'fad': 1000},
        'reference_features_sha256': exp['reference_features_sha256'],
        'inputs': {name: {'type': status.get('type'), 'gpu': status.get('gpu'), 'code_sha256': status.get('code_sha256'),
                          'status_sha256': C.sha256_file(root / 'ext' / name / 'STATUS.json'),
                          'verified_outputs': _verified_files(status)} for name, status in statuses.items()},
        'legacy_unregistered_features': _legacy_features(statuses)}
    if mode == REG_MODE:                             # wave 26j: lr / v1 records are written exactly as before
        record.update(reg_extra)
    C.write_json(path, record)
    log(f"{exp['id']}: {decision_name} ({mode}; triggered: "
        f"{sorted(key for key, c in conditions.items() if c['triggered'])})")
    return result({'prompts': len(ordered), 'training_seeds': 1}, exp['expected'],
                  failed=[] if accepted else ['scientific_gate_not_qualified'], outputs=[path],
                  gate_source_sha256=C.sha256_file(Path(__file__)), decision=decision_name)


# ---------------------------------------------------------------------------------------------------- wave 25s
# b3_numerical  PHASE2_W25S_NUMERICS_PREREG.md B: is the formal DDPO B3 linearity FAIL of P2_B3_DDPO_s42_R04 (kept as
# is) a numerical property of the diagnostic? Input: P2_NUMB_b3lin_replay (ext/num_b3_linearity.py), checked against
# the formal FAIL record. Constants are copied from the preregistration and never read from YAML; the YAML restates
# the wiring and is refused when it differs. PASS = NUMERICAL_CONFIRMED (releases the corrected-diagnostic item
# P2_B3FP32_DDPO_s42_R04); NOT_CONFIRMED = FAIL(scientific_gate_not_qualified). The formal tolerance .05 is not touched.
B3N_MODE = 'b3_numerical'
B3N_REPLAY = 'P2_NUMB_b3lin_replay'
B3N_REPLAY_JSON = 'b3_linearity_replay.json'
B3N_FORMAL = 'P2_B3_DDPO_s42_R04'
B3N_FORMAL_JSON = 'ddpo_checkpoint_step.json'
B3N_CELL = {'target': 'P2_B3_DDPO_s42_R04', 'checkpoint': 200, 'input': 'on_policy', 'sample_id': 'e4_train_066',
            'coefficient': 4.0}
B3N_FORMAL_ERROR = 0.10692835304374099     # formal reconstruction_error of B3N_CELL (exact)
B3N_FORMAL_TOLERANCE = 0.05                # formal linearity_tolerance (unchanged; recorded only)
B3N_C1_BAND = 0.20                         # C1: formal * (1 - .2) <= replayed e_sep <= formal * (1 + .2)
B3N_C2_MAX = 1e-3                          # C2: e_comb <= 1e-3 at every coefficient of every cell
B3N_C3_MAX = 1e-6                          # C3: e_sep(c = 0) <= 1e-6 in every cell
B3N_KEYS = {'id', 'type', 'phase2_quality_gate', 'mode', 'question', 'replay', 'formal', 'cell', 'expected',
            'controller'}


def check_b3n_keys(exp):
    missing, extra = B3N_KEYS - set(exp), set(exp) - B3N_KEYS
    if missing or extra:
        raise ValueError(f"{exp.get('id')}: {B3N_MODE} gate keys missing {sorted(missing)}, unexpected {sorted(extra)}")
    cell = {k: _norm(v) for k, v in (exp['cell'] or {}).items()}
    if (exp['replay'] != B3N_REPLAY or exp['formal'] != B3N_FORMAL
            or cell != {k: _norm(v) for k, v in B3N_CELL.items()}):
        raise ValueError(f"{exp['id']}: replay / formal / cell differ from the registered wiring "
                         f"({B3N_REPLAY}, {B3N_FORMAL}, {B3N_CELL})")


def b3n_input(root, name, filename, state, failed_contains=None):
    """(STATUS, JSON, sha256) of an accepted input whose JSON matches its STATUS record."""
    directory = root / 'ext' / name
    status = C.read_json(directory / 'STATUS.json') or {}
    path = directory / filename
    if (status.get('state') != state or status.get('mock_rm') is not False or status.get('limited')
            or (failed_contains is not None and failed_contains not in (status.get('failed') or []))
            or (failed_contains is None and status.get('failed'))):
        raise ValueError(f'{name}: expected an accepted full {state} record'
                         + (f' with {failed_contains}' if failed_contains else ''))
    sha = C.sha256_file(path) if path.is_file() else None
    if not sha or (status.get('outputs') or {}).get(path.relative_to(root).as_posix()) != sha:
        raise ValueError(f'{name}: {filename} differs from accepted STATUS')
    return status, C.read_json(path), sha


def formal_cell_error(formal: dict) -> float:
    """reconstruction_error of B3N_CELL in the formal B3 JSON (raises when the cell is absent or ambiguous)."""
    ck = ((formal.get('checkpoints') or {}).get(str(B3N_CELL['checkpoint'])) or {}).get(B3N_CELL['input']) or {}
    prompts = [p for p in ck.get('prompts') or [] if p.get('sample_id') == B3N_CELL['sample_id']]
    rows = [r for p in prompts for r in p.get('replays') or []
            if _norm(r.get('coefficient')) == B3N_CELL['coefficient'] and 'reconstruction_error' in r]
    if len(prompts) != 1 or len(rows) != 1:
        raise ValueError(f'{B3N_FORMAL}: the failing cell {B3N_CELL} is not in the formal B3 JSON exactly once')
    return float(rows[0]['reconstruction_error'])


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and bool(np.isfinite(value))


def b3_numerical_decision(cells, replayed_error):
    """cells: the replay JSON cells; replayed_error: e_sep of the failing cell (None if absent) ->
    (accepted, conditions). Every condition is evaluated; a missing or non-finite value counts as not met."""
    lo, hi = B3N_FORMAL_ERROR * (1 - B3N_C1_BAND), B3N_FORMAL_ERROR * (1 + B3N_C1_BAND)
    c1 = _finite(replayed_error) and lo <= replayed_error <= hi
    combined, zero, missing = [], [], []
    for cell in cells:
        name = f"{cell.get('target')}/{cell.get('checkpoint')}/{cell.get('sample_id')}"
        rows = cell.get('replays') or []
        done = [r for r in rows if 'e_sep' in r and 'e_comb' in r]
        if not rows or len(done) != len(rows):
            missing.append(name)
        combined += [(name, r['coefficient'], r['e_comb']) for r in done]
        zeros = [r['e_sep'] for r in done if _norm(r['coefficient']) == 0.0]
        if len(zeros) != 1:
            missing.append(f'{name}: coefficient 0')
        zero += [(name, z) for z in zeros]
    c2 = bool(cells) and not missing and all(_finite(e) and e <= B3N_C2_MAX for _, _, e in combined)
    c3 = bool(cells) and not missing and all(_finite(e) and e <= B3N_C3_MAX for _, e in zero)
    worst_comb = max(combined, key=lambda x: x[2] if _finite(x[2]) else np.inf, default=None)
    worst_zero = max(zero, key=lambda x: x[1] if _finite(x[1]) else np.inf, default=None)
    conditions = {
        'C1_failure_reproduced': {'met': bool(c1), 'value': replayed_error, 'formal': B3N_FORMAL_ERROR,
                                  'band': [lo, hi], 'rule': 'formal * (1 - .20) <= replayed e_sep <= formal * (1 + .20)'},
        'C2_combined_linear': {'met': bool(c2), 'max': worst_comb[2] if worst_comb else None,
                               'argmax': list(worst_comb[:2]) if worst_comb else None, 'threshold': B3N_C2_MAX,
                               'values': len(combined), 'rule': 'e_comb <= 1e-3 at every coefficient of every cell'},
        'C3_zero_coefficient_exact': {'met': bool(c3), 'max': worst_zero[1] if worst_zero else None,
                                      'argmax': worst_zero[0] if worst_zero else None, 'threshold': B3N_C3_MAX,
                                      'values': len(zero), 'rule': 'e_sep(c = 0) <= 1e-6 in every cell'}}
    return bool(c1 and c2 and c3), conditions, sorted(set(missing))


def run_b3_numerical(cfg, exp, out, log=print):
    """b3_numerical gate: inconsistent or missing inputs raise (FAIL, no record)."""
    if is_limited(cfg) or run_flags(cfg)['mock_rm']:
        raise ValueError('The gate needs the full replay and the formal record')
    check_b3n_keys(exp)
    root = C.root(cfg)
    formal_status, formal, formal_sha = b3n_input(root, B3N_FORMAL, B3N_FORMAL_JSON, 'FAIL', 'gradient_linearity')
    formal_error = formal_cell_error(formal)
    if formal_error != B3N_FORMAL_ERROR or not formal_error > B3N_FORMAL_TOLERANCE:
        raise ValueError(f'{B3N_FORMAL}: formal failing-cell error {formal_error!r} != the registered '
                         f'{B3N_FORMAL_ERROR!r} (or not above the formal tolerance)')
    replay_status, replay, replay_sha = b3n_input(root, B3N_REPLAY, B3N_REPLAY_JSON, 'PASS')
    cells = list(replay.get('cells') or [])
    expected_cells = int((exp.get('expected') or {}).get('cells', -1))
    if len(cells) != expected_cells or (replay_status.get('counts') or {}).get('cells') != expected_cells:
        raise ValueError(f'{B3N_REPLAY}: {len(cells)} cells, the gate expects {expected_cells}')
    target = [c for c in cells if c.get('target') == B3N_CELL['target'] and _norm(c.get('checkpoint'))
              == B3N_CELL['checkpoint'] and c.get('sample_id') == B3N_CELL['sample_id']]
    if len(target) != 1:
        raise ValueError(f'{B3N_REPLAY}: the failing cell {B3N_CELL} is not replayed exactly once')
    rows = [r for r in target[0].get('replays') or [] if _norm(r.get('coefficient')) == B3N_CELL['coefficient']]
    replayed = rows[0].get('e_sep') if len(rows) == 1 else None
    accepted, conditions, incomplete = b3_numerical_decision(cells, replayed)
    decision_name = 'NUMERICAL_CONFIRMED' if accepted else 'NOT_CONFIRMED'
    path = Path(out) / 'B3_NUMERICAL_GATE.json'
    C.write_json(path, {
        'decision': decision_name, 'mode': B3N_MODE, 'gate': exp['id'],
        'prereg': 'ext/docs/PHASE2_W25S_NUMERICS_PREREG.md', 'rule': 'PASS = C1 and C2 and C3',
        'conditions': conditions, 'incomplete_cells': incomplete, 'cell': B3N_CELL,
        'formal': {'item': B3N_FORMAL, 'state': formal_status.get('state'), 'failed': formal_status.get('failed'),
                   'cell_error': formal_error, 'tolerance': B3N_FORMAL_TOLERANCE,
                   'note': 'the formal FAIL is kept; this gate neither changes nor re-evaluates it'},
        'replay': {'item': B3N_REPLAY, 'gpu': replay_status.get('gpu'), 'max_e_sep': replay.get('max_e_sep'),
                   'max_e_comb': replay.get('max_e_comb'), 'cells': len(cells)},
        'inputs': {name: {'status_sha256': C.sha256_file(root / 'ext' / name / 'STATUS.json'), 'json': filename,
                          'json_sha256': sha, 'code_sha256': status.get('code_sha256'), 'gpu': status.get('gpu')}
                   for name, filename, sha, status in ((B3N_FORMAL, B3N_FORMAL_JSON, formal_sha, formal_status),
                                                        (B3N_REPLAY, B3N_REPLAY_JSON, replay_sha, replay_status))}})
    log(f"{exp['id']}: {decision_name} (met: {sorted(k for k, c in conditions.items() if c['met'])})")
    return result({'conditions': len(conditions), 'cells': len(cells)}, exp['expected'],
                  failed=[] if accepted else ['scientific_gate_not_qualified'], outputs=[path],
                  gate_source_sha256=C.sha256_file(Path(__file__)), decision=decision_name)


# ---------------------------------------------------------------------------------------------------- wave 26j
# Two mechanical s42 -> s43/s44 replication gates written before their results. Wiring and limits are constants
# copied from the preregistrations, never read from YAML; the YAML restates the wiring and is refused when it differs.
#   ar2_replication  PHASE2X_AR2_PREREG.md section 5 + amendment A1, one gate per V2 arm: PASS iff G1 and G2 and G3 of
#                    the reviewed ext/analysis/p2x_ar2_gate.py gate() (called, not reimplemented) on the accepted s42
#                    training records; delta / lo / hi / step_max come from the arm YAML's overrides.adaptive_reference.
#   reg_replication  PHASE2X_REG_PREREG.md section 7: G1 implementation equivalence ((c) vs (a), DDPO pair only), then
#                    G2 T1-T4 (X vs N). FAD, mean M3 and GQ are the lr_replication values (signed_eval, draws_for,
#                    gq_record: default_rng(42), 4000 draws, FAD recomputed on the first 1000).
AR2_MODE = 'ar2_replication'
AR2_ARMS = {'P2X_AR2_pirl_d12_s42': 'pi_rl', 'P2X_AR2_piemadb_d12_s42': 'pi_ema_db'}     # arm -> its controller
AR2_PI_CONTROL, AR2_C1_CONTROL = 'P2X_AR2_ctl_pi_d12_s42', 'P2_WS2_strong_s42_u200'
AR2_GPU = '5070'                                  # prereg sections 3-4: every arm and control on the same RTX 5070 Ti
AR2_PARAMS = ('delta', 'lo', 'hi', 'step_max')
AR2_SCRIPT = Path(__file__).resolve().parent / 'analysis' / 'p2x_ar2_gate.py'
AR2_THRESHOLDS = ('HI_FRAC_MAX', 'LATE_SIGN_CHANGES_MAX', 'LATE_RANGE_RATIO_MAX', 'DRIFT_CEILING', 'DRIFT_WINDOW',
                  'HI_RAIL_FRAC', 'M3_MARGIN', 'RTOL')
AR2_CONDITIONS = ('G1_c_stability', 'G2_drift_tracking', 'G3_m3_non_inferior_to_c1')
AR2_KEYS = {'id', 'type', 'phase2_quality_gate', 'mode', 'arm', 'pi_control', 'c1_control', 'gpu_contains', 'expected',
            'controller'}

REG_MODE = 'reg_replication'
REG_BASE = LR_BASE                                # X01_cfg_1v7, the same-card (RTX 5090) D100 Base
# pair -> (X = ablation, N = control, implementation-equivalence arm (c) or None)
REG_PAIRS = {'ddpo': ('P2X_REG_ddpo_mse_s42', 'P2X_REG_ddpo_kl_s42', 'P2X_REG_ddpo_wmse_s42'),
             'nft': ('P2X_REG_nft_wmse_s42', 'P2X_REG_nft_mse_s42', None)}
REG_FAD_POINT_LIMIT = LR_FAD_POINT_LIMIT          # 4.4: |FAD difference| > 4.4 (strict), G1 and T1
REG_M3_POINT_LIMIT = LR_M3_POINT_LIMIT            # .80: |mean M3 difference| > .80 (strict), G1 and T2
REG_D_RATIO_BAND = (.5, 2.0)                      # T4: D(X) / D(N) outside [1/2, 2], i.e. ratio < 1/2 or ratio > 2
REG_D_ROUNDS = (181, 200)                         # D(X) = mean training_log reference_deviation over these rounds
REG_RULE = 'PHASE2X_REG_PREREG.md section 7 (G1 implementation equivalence, DDPO pair only; G2 T1-T4)'


# ------------------------------------------------------------------------------------------------ ar2_replication
def check_ar2_keys(exp):
    missing, extra = AR2_KEYS - set(exp), set(exp) - AR2_KEYS
    if missing or extra:
        raise ValueError(f"{exp.get('id')}: {AR2_MODE} gate keys missing {sorted(missing)}, unexpected {sorted(extra)}")
    if (exp['arm'] not in AR2_ARMS or exp['pi_control'] != AR2_PI_CONTROL or exp['c1_control'] != AR2_C1_CONTROL
            or str(exp['gpu_contains']) != AR2_GPU):
        raise ValueError(f"{exp['id']}: YAML wiring differs from PHASE2X_AR2_PREREG.md section 5 "
                         f"(arm in {sorted(AR2_ARMS)}, {AR2_PI_CONTROL}, {AR2_C1_CONTROL}, card {AR2_GPU})")


def ar2_gate_module():
    """The reviewed ext/analysis/p2x_ar2_gate.py, loaded from its file (ext/analysis is not a package)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('p2x_ar2_gate', AR2_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def own_yaml(name):
    from ext.run_ext import load_experiment
    return load_experiment(name)


def ar2_parameters(arm):
    """{delta, lo, hi, step_max} of the arm YAML's overrides.adaptive_reference (the values its s42 run used: the gate
    also checks that the run's STATUS overrides equal this YAML)."""
    own = own_yaml(arm)
    ar = (own.get('overrides') or {}).get('adaptive_reference') or {}
    if own.get('method') != 'diffusion_nft' or ar.get('controller') != AR2_ARMS[arm] or any(k not in ar for k in AR2_PARAMS):
        raise ValueError(f'{arm}: YAML is not the registered V2 arm ({AR2_ARMS[arm]} with {AR2_PARAMS})')
    params = {key: float(ar[key]) for key in AR2_PARAMS}
    if not all(np.isfinite(v) for v in params.values()):
        raise ValueError(f'{arm}: non-finite adaptive_reference parameter')
    return params


def ar2_input(root, name, gpu):
    """(STATUS, {root-relative file: sha256}) of an accepted full s42 training record whose training_log.csv and
    val_m3.csv (ext/<name>/run/, the run layout every gate reads) match the STATUS outputs."""
    directory = root / 'ext' / name
    status = C.read_json(directory / 'STATUS.json') or {}
    if (status.get('state') != 'PASS' or status.get('mock_rm') is not False or status.get('limited')
            or status.get('failed')):
        raise ValueError(f'{name}: expected an accepted full training record')
    files = {}
    for filename in ('training_log.csv', 'val_m3.csv'):
        path = directory / 'run' / filename
        key = path.relative_to(root).as_posix()
        sha = C.sha256_file(path) if path.is_file() else None
        if not sha or (status.get('outputs') or {}).get(key) != sha:
            raise ValueError(f'{name}: {filename} differs from accepted STATUS')
        files[key] = sha
    if gpu not in str(status.get('gpu')):
        raise ValueError(f'{name}: not trained on the registered card {gpu!r}')
    own = own_yaml(name)
    check_run_identity(name, status, {'method': own.get('method'), 'overrides': own.get('overrides') or {}})
    return status, files


def run_ar2_replication(cfg, exp, out, log=print):
    """ar2_replication gate: PASS releases the arm's s43/s44 items; NOT_QUALIFIED ends FAIL
    (scientific_gate_not_qualified) so they never start; missing or inconsistent inputs raise (FAIL, no record)."""
    if is_limited(cfg) or run_flags(cfg)['mock_rm']:
        raise ValueError('The gate needs the full s42 training records')
    check_ar2_keys(exp)
    root = C.root(cfg)
    arm = exp['arm']
    params = ar2_parameters(arm)
    roles = {'arm': arm, 'pi_control': AR2_PI_CONTROL, 'c1_control': AR2_C1_CONTROL}
    statuses, files = {}, {}
    for name in roles.values():
        statuses[name], files[name] = ar2_input(root, name, AR2_GPU)
    if len({status['result']['formal_train_fingerprint'] for status in statuses.values()}) != 1:
        raise ValueError('Training inputs have different formal train locks')
    G = ar2_gate_module()
    runs = {role: root / 'ext' / name / 'run' for role, name in roles.items()}
    verdict = G.gate(runs['arm'], runs['pi_control'], runs['c1_control'], **params)
    conditions = {key: bool(verdict[key]['pass']) for key in AR2_CONDITIONS}
    accepted = all(conditions.values())
    if accepted != bool(verdict['deploy_s43_s44']):
        raise ValueError('p2x_ar2_gate.py: deploy_s43_s44 is not G1 and G2 and G3')
    decision_name = 'PASS' if accepted else 'NOT_QUALIFIED'
    # G3 also requires n_paired == both round-200 sample counts; recorded with the script's own reader (descriptive)
    g3_samples = {role: len(G.val_m3(runs[role], 200)) for role in ('arm', 'c1_control')}
    path = Path(out) / 'AR2_GATE.json'
    C.write_json(path, {
        'decision': decision_name, 'mode': AR2_MODE, 'gate': exp['id'], 'arm': arm,
        'rule': 'PHASE2X_AR2_PREREG.md section 5 + amendment A1: PASS iff G1 and G2 and G3',
        'prereg': 'ext/docs/PHASE2X_AR2_PREREG.md', 'roles': roles, 'conditions': conditions,
        'parameters': dict(params, source=f'ext/experiments/{arm}.yaml overrides.adaptive_reference'),
        'thresholds': {key: getattr(G, key) for key in AR2_THRESHOLDS}, 'gate_result': verdict,
        'g3_round200_samples': g3_samples,
        'gate_script': 'ext/analysis/p2x_ar2_gate.py', 'gate_script_sha256': C.sha256_file(AR2_SCRIPT),
        'inputs': {name: {'role': role, 'type': statuses[name].get('type'), 'gpu': statuses[name].get('gpu'),
                          'code_sha256': statuses[name].get('code_sha256'),
                          'formal_train_fingerprint': statuses[name]['result']['formal_train_fingerprint'],
                          'status_sha256': C.sha256_file(root / 'ext' / name / 'STATUS.json'),
                          'verified_outputs': files[name]} for role, name in roles.items()}})
    log(f"{exp['id']}: {decision_name} ({AR2_MODE}; {conditions})")
    return result({'runs': len(roles), 'conditions': len(conditions)}, exp['expected'],
                  failed=[] if accepted else ['scientific_gate_not_qualified'], outputs=[path],
                  gate_source_sha256=C.sha256_file(Path(__file__)), ar2_gate_script_sha256=C.sha256_file(AR2_SCRIPT),
                  decision=decision_name)


# ------------------------------------------------------------------------------------------------ reg_replication
def reg_roles(root, exp):
    """({ablation, control, equivalence, base}, equivalence selection) of one reg_replication gate. (c) (DDPO pair) is
    an `after_ended` dependency: a terminal FAIL is the G1 HOLD case (equivalence role None, its EVD is not read);
    PASS makes it a D100 input; any other state stops the gate (FAIL, no record): it cannot be judged."""
    pair = exp['pair']
    if pair not in REG_PAIRS:
        raise ValueError(f"{exp.get('id')}: pair {pair!r} is not a registered PHASE2X_REG pair")
    ablation, control, equivalence = REG_PAIRS[pair]
    if (exp['ablation'], exp['control'], exp.get('equivalence'), exp['base']) != (ablation, control, equivalence,
                                                                                   REG_BASE):
        raise ValueError(f"{exp['id']}: YAML wiring differs from PHASE2X_REG_PREREG.md section 7")
    selection, used = None, None
    if equivalence is not None:
        status_file = root / 'ext' / equivalence / 'STATUS.json'
        status = C.read_json(status_file) or {}
        state = status.get('state')
        if state not in ('PASS', 'FAIL'):
            raise ValueError(f'{equivalence}: implementation-equivalence arm (c) has no terminal PASS/FAIL record '
                             f'(state {state!r})')
        selection = {'item': equivalence, 'state': state, 'failed': status.get('failed'),
                     'status_sha256': C.sha256_file(status_file)}
        used = equivalence if state == 'PASS' else None
    return {'ablation': ablation, 'control': control, 'equivalence': used, 'base': REG_BASE}, selection


def reference_deviation_tail(root, name, status):
    """D(name): mean of the training_log.csv `reference_deviation` over rounds 181-200 (each exactly once, finite,
    non-negative), from the file whose sha256 the accepted STATUS records."""
    path = root / 'ext' / name / 'run' / 'training_log.csv'
    key = path.relative_to(root).as_posix()
    sha = C.sha256_file(path) if path.is_file() else None
    if not sha or (status.get('outputs') or {}).get(key) != sha:
        raise ValueError(f'{name}: training_log.csv differs from accepted STATUS')
    first, last = REG_D_ROUNDS
    rows = [row for row in C.read_csv(path) if first <= int(row['round']) <= last]
    rows.sort(key=lambda row: int(row['round']))
    if [int(row['round']) for row in rows] != list(range(first, last + 1)):
        raise ValueError(f'{name}: training_log.csv does not hold rounds {first}-{last} exactly once')
    # common.append_csv logs a non-finite value (e.g. a skipped zero-signal round) as an empty cell
    values = [float(row['reference_deviation']) if row.get('reference_deviation') not in ('', None) else float('nan')
              for row in rows]
    if not all(np.isfinite(v) and v >= 0 for v in values):
        raise ValueError(f'{name}: non-finite (empty) or negative reference_deviation in rounds {first}-{last}')
    return {'mean': float(np.mean(values)), 'rounds': [first, last], 'values': values, 'training_log': key,
            'training_log_sha256': sha}


def _point_condition(metric, limit, left, right, names):
    a, b = float(left[metric]), float(right[metric])
    delta = a - b
    if not np.isfinite(delta):
        raise ValueError(f'{metric}: non-finite point estimate')
    return {'rule': f'|{metric}({names[0]}) - {metric}({names[1]})| > threshold', names[0]: a, names[1]: b,
            'delta': delta, 'abs_delta': abs(delta), 'threshold': limit, 'triggered': bool(abs(delta) > limit)}


def reg_replication_decision(ablation, control, equivalence=None, *, equivalence_state=None):
    """PHASE2X_REG_PREREG.md section 7. ablation (X) / control (N) = {'fad', 'm3', 'gq', 'd'}; equivalence ((c), the
    DDPO pair only) = {'fad', 'm3', 'gq'} when its terminal state is PASS, None when FAIL; equivalence_state None =
    G1 not applicable (NFT pair). -> (accepted, G2 conditions, G1 record). Strict inequalities, absolute differences;
    accepted = (G1 not HOLD) and any of T1-T4. T1-T4 are evaluated and recorded under HOLD too (not applied)."""
    for rec in (ablation, control) + ((equivalence,) if equivalence is not None else ()):
        if not isinstance(rec['gq'], bool):
            raise ValueError('GQ verdicts must be booleans')
    if equivalence_state is None:
        if equivalence is not None:
            raise ValueError('An equivalence arm without its state')
        g1 = {'applicable': False, 'reason': 'NFT pair: no implementation-equivalence arm', 'hold': False,
              'conditions': {}}
    else:
        if equivalence_state not in ('PASS', 'FAIL') or (equivalence is None) != (equivalence_state == 'FAIL'):
            raise ValueError(f'(c): state {equivalence_state!r} does not match its inputs')
        g1c = {'equivalence_not_pass': {'rule': '(c) is not PASS (incl. EVD) after controller retries',
                                        'state': equivalence_state, 'triggered': equivalence_state != 'PASS'}}
        if equivalence is not None:
            g1c['fad_point_vs_control'] = _point_condition('fad', REG_FAD_POINT_LIMIT, equivalence, control,
                                                           ('equivalence', 'control'))
            g1c['m3_point_vs_control'] = _point_condition('m3', REG_M3_POINT_LIMIT, equivalence, control,
                                                          ('equivalence', 'control'))
            g1c['gq_differs_from_control'] = {
                'rule': 'GQ((c) vs Base) != GQ((a) vs Base)', 'equivalence_gq_pass': equivalence['gq'],
                'control_gq_pass': control['gq'], 'triggered': bool(equivalence['gq'] != control['gq'])}
        else:
            for key, rule in (('fad_point_vs_control', '|fad((c)) - fad((a))| > threshold'),
                              ('m3_point_vs_control', '|m3((c)) - m3((a))| > threshold'),
                              ('gq_differs_from_control', 'GQ((c) vs Base) != GQ((a) vs Base)')):
                g1c[key] = {'rule': rule, 'evaluable': False, 'reason': '(c) ended FAIL: no accepted D100 EVD',
                            'triggered': False}
        g1 = {'applicable': True, 'hold': any(c['triggered'] for c in g1c.values()), 'conditions': g1c}
    d_x, d_n = float(ablation['d']), float(control['d'])
    if not (np.isfinite(d_x) and np.isfinite(d_n)) or d_x < 0 or d_n <= 0:
        raise ValueError(f'D: need finite D(X) >= 0 and D(N) > 0 (got {d_x!r}, {d_n!r})')
    ratio = d_x / d_n
    lo, hi = REG_D_RATIO_BAND
    conditions = {
        'T1_fad_point': _point_condition('fad', REG_FAD_POINT_LIMIT, ablation, control, ('ablation', 'control')),
        'T2_m3_point': _point_condition('m3', REG_M3_POINT_LIMIT, ablation, control, ('ablation', 'control')),
        'T3_gq_differs': {'rule': 'GQ(X vs X01_cfg_1v7) != GQ(N vs X01_cfg_1v7)', 'ablation_gq_pass': ablation['gq'],
                          'control_gq_pass': control['gq'], 'triggered': bool(ablation['gq'] != control['gq'])},
        'T4_drift_ratio': {'rule': 'D(X) / D(N) outside [1/2, 2] (ratio < 1/2 or ratio > 2)', 'ablation_d': d_x,
                           'control_d': d_n, 'ratio': ratio, 'band': [lo, hi],
                           'triggered': bool(ratio < lo or ratio > hi)}}
    accepted = not g1['hold'] and any(c['triggered'] for c in conditions.values())
    return bool(accepted), conditions, g1


def reg_gate_record(root, roles, selection, inputs, statuses, gq):
    """(accepted, G2 conditions, extra D100_GATE.json fields) from the lr_replication values of the inputs."""
    x, n, e = roles['ablation'], roles['control'], roles['equivalence']

    def point(name):
        return {'fad': float(inputs[name][3]), 'm3': float(inputs[name][1]['m3'].mean()), 'gq': gq[name]['pass']}

    drift = {name: reference_deviation_tail(root, name, statuses[name]) for name in (x, n)}
    accepted, conditions, g1 = reg_replication_decision(
        dict(point(x), d=drift[x]['mean']), dict(point(n), d=drift[n]['mean']), point(e) if e else None,
        equivalence_state=selection['state'] if selection else None)
    outcome = ('HOLD' if g1['hold'] else 'REPLICATE' if accepted
               else 'NO_MEASURABLE_DIFFERENCE_AT_PREREGISTERED_THRESHOLDS')
    extra = {
        'prereg': 'ext/docs/PHASE2X_REG_PREREG.md', 'outcome': outcome, 'g1_implementation_equivalence': g1,
        'g2_applied': not g1['hold'], 'equivalence_selection': selection,
        'points': {name: point(name) for name in (x, n, e) if name},
        'reference_deviation': drift,
        'replicate_if': 'G1 not HOLD (DDPO pair only) and any of T1-T4 triggered (X and N PASS: controller `after`)',
        'limits': {'fad_point_abs_gt': REG_FAD_POINT_LIMIT, 'm3_point_abs_gt': REG_M3_POINT_LIMIT,
                   'd_ratio_outside_closed': list(REG_D_RATIO_BAND), 'd_rounds': list(REG_D_ROUNDS),
                   'gq': 'CLAP lo >= -.01, FAD hi <= +.50, KL-PaSST hi <= +.05, and at least one independent gain'}}
    return accepted, conditions, extra
