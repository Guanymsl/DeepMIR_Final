"""Recover the scored 5070 control and compare a fixed WAV panel across scorers."""

from pathlib import Path
import shutil

import numpy as np

import common as C
from ext import devset, gen, is_limited, result, run_flags, score


def verify_clips(cfg, rows, gpu):
    if not rows or any(gpu not in row['gpu'] for row in rows) or gen.verify_manifest(cfg, rows):
        raise ValueError('Missing, altered, or incorrectly attributed cached WAVs')


def recover(cfg, exp, out, dev, paths, log):
    source = C.path(cfg, 'ext', 'X01b_ctrl_5070')
    manifest, checks_file = source / 'manifest.csv', source / 'checks.json'
    status = C.read_json(source / 'STATUS.json') or {}
    if (status.get('state') != 'FAIL' or status.get('mock_rm') is not False or status.get('limited')
            or "extractor 'clap' failed" not in status.get('error', '')):
        raise ValueError('The original control does not have the expected evaluator failure')
    for file, key in ((manifest, 'manifest_sha256'), (checks_file, 'checks_sha256')):
        if C.sha256_file(file) != exp[key]:
            raise ValueError(f'{file.name} does not match the reviewed archived control')
    checks = C.read_json(checks_file)
    models = {'base', 'ddpo_u200', 'nft_u200'}
    if (checks['dit_calls']['clips'] != 300 or checks['dit_calls']['bad'] != 0
            or {r['model'] for r in checks['formal_identity']} != models
            or any(r['identical'] is not True or r['max_abs_diff'] != 0 for r in checks['formal_identity'])):
        raise ValueError('Original 5070 sampler checks did not pass')
    rows = C.read_csv(manifest)
    expected = {(model, row['sample_id']) for model in models for row in dev}
    if (len(rows) != len(expected) or {(row['model'], row['prompt_id']) for row in rows} != expected
            or any((float(r['cfg_scale']), int(r['steps']), int(r['k'])) != (1., 50, 0) for r in rows)):
        raise ValueError('Recovered generation manifest differs from the prescribed 300-clip D100 grid')
    verify_clips(cfg, rows, '5070')
    copied = out / 'manifest.csv'
    C.write_csv(copied, rows, list(rows[0]))
    old_scores = source / 'm3_cache.csv'
    new_scores = out / 'm3_cache.csv'
    if C.sha256_file(old_scores) != exp['m3_cache_sha256']:
        raise ValueError('The reused M3 cache checksum differs from its reviewed snapshot')
    if not new_scores.exists():
        shutil.copyfile(old_scores, new_scores)
    refs = devset.ensure_refs(cfg, paths, dev, m3=False, log=log)
    from ext.run_ext import compare_groups
    group_by = ('block', 'model', 'cfg_scale', 'steps')
    metrics = ('m3', 'clap', 'kl', 'fad', 'spectral')
    score.score_set(cfg, copied, out, refs=refs, metrics=metrics, group_by=group_by, embeddings=True, log=log)
    per = C.read_csv(out / 'per_clip.csv')
    feats = score.load_features(out)
    bs = score.boot_cfg(cfg)
    comparisons = [compare_groups(cfg, a, b, per, feats, refs, group_by, bs) for a, b in exp['compare']]
    C.write_json(out / 'comparisons.json', comparisons)
    C.write_json(out / 'checks.json', checks)
    outputs = [out / f for f in ('manifest.csv', 'checks.json', 'per_clip.csv', 'embeddings.npz',
                                 'set_metrics.json', 'comparisons.json')]
    return result({'reused_clips': len(rows), 'generated_clips': 0, 'scored': len(per)}, exp['expected'],
                  outputs=outputs, original_failure='clap_cache_missing', cross_gpu=checks['cross_gpu'])


def parity(cfg, exp, out, dev, log):
    base = C.path(cfg, 'ext', 'X01_cfg_1v7')
    status = C.read_json(base / 'STATUS.json') or {}
    source = base / 'per_clip.csv'
    if (status.get('state') != 'PASS' or status.get('mock_rm') is not False or status.get('failed')
            or status.get('outputs', {}).get(C.rel(cfg, source)) != C.sha256_file(source)):
        raise ValueError('The original 5090 scores have no matching accepted receipt')
    cohort = sorted((r for r in C.read_csv(source) if r['model'] == 'base' and
                     (float(r['cfg_scale']), int(r['steps']), int(r['k'])) == (1., 50, 0)), key=lambda r: r['prompt_id'])
    if len(cohort) != 100 or {r['prompt_id'] for r in cohort} != {r['sample_id'] for r in dev}:
        raise ValueError('Unexpected source D100 cohort')
    selected = [cohort[i] for i in np.linspace(0, 99, 32, dtype=int)]
    if gen.verify_manifest(cfg, selected):
        raise ValueError('A frozen scorer-parity WAV has changed')
    ids = [r['prompt_id'] for r in selected]
    caps = {r['sample_id']: r['caption'] for r in dev}
    embeddings = score.extract_view(cfg, out / 'view', 'g', ids, [C.root(cfg) / row['path'] for row in selected],
                                    [caps[pid] for pid in ids], clap=True, av=False, log=log)
    reference = np.array([float(row['clap']) for row in selected], np.float64)
    actual = score.E().cosine_rows(embeddings['clap_audio'], embeddings['clap_text'])
    delta = np.abs(actual - reference)
    maximum = float(delta.max())
    tolerance = .001
    accepted = bool(np.isfinite(delta).all() and maximum <= tolerance)
    record = out / 'PARITY.json'
    C.write_json(record, {'clips': len(delta), 'scorer': 'CLAP', 'max_absolute_delta': maximum,
                          'tolerance': tolerance, 'base_scores_sha256': C.sha256_file(source), 'passed': accepted})
    return result({'clips': len(delta)}, exp['expected'], failed=[] if accepted else ['clap_parity'], outputs=[record],
                  max_absolute_delta=maximum, tolerance=tolerance)


def run(cfg, exp, out, log=print):
    if is_limited(cfg) or run_flags(cfg)['mock_rm'] or '5070' not in (C.gpu_name() or ''):
        raise ValueError('Recovery and scorer parity require production inputs on the RTX 5070 Ti')
    paths = devset.dev_paths(cfg)
    dev = devset.load_dev(paths)
    if len(dev) != 100:
        raise ValueError('Expected the locked D100 development panel')
    out = Path(out)
    if exp['ws2_mode'] == 'recover_x01b':
        return recover(cfg, exp, out, dev, paths, log)
    if exp['ws2_mode'] == 'scorer_parity':
        return parity(cfg, exp, out, dev, log)
    raise ValueError('Unknown workstation diagnostic')
