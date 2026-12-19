"""Fixed-audio X05 follow-up with paired level controls. No generator is loaded."""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
from scipy import signal

import common as C
from ext import is_limited, result, run_flags
from ext.probe import fft_filter


RATE = 48_000
CONDITIONS = ('identity', 'null_fft', 'lp4k_raw', 'gain_only', 'lp4k_rms', 'lp4k_loudness')
CONTRASTS = (('null_fft', 'identity'), ('lp4k_raw', 'identity'), ('lp4k_raw', 'gain_only'),
             ('gain_only', 'identity'), ('lp4k_rms', 'identity'), ('lp4k_loudness', 'identity'))


def canonical(x, rate):
    if rate != RATE:
        factor = gcd(rate, RATE)
        x = signal.resample_poly(x.astype(np.float64), RATE // factor, rate // factor, axis=-1)
    if x.shape[-1] != 10 * RATE or not np.isfinite(x).all():
        raise ValueError('Expected one finite 10-second WAV')
    return x.astype(np.float64)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.mean(axis=0)))))


def integrated_mono_loudness(x):
    """BS.1770 K-weighted mono, 48 kHz, 400 ms blocks with 100 ms hop and gated integrated loudness."""
    filtered = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285],
                              [1.0, -1.69065929318241, 0.73248077421585], x.mean(axis=0))
    filtered = signal.lfilter([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621], filtered)
    size, hop = RATE * 4 // 10, RATE // 10
    sums = np.r_[0.0, np.cumsum(np.square(filtered))]
    starts = np.arange(0, filtered.size - size + 1, hop)
    energy = (sums[starts + size] - sums[starts]) / size
    audio = energy[energy > 10 ** ((-70 + 0.691) / 10)]
    if not audio.size:
        raise ValueError('Cannot loudness-match an all-gated clip')
    gated = audio[audio >= audio.mean() / 10]
    return float(-0.691 + 10 * np.log10(gated.mean()))


def controls(x):
    low = fft_filter(x, RATE, 4000, 'lp')
    before, after = rms(x), rms(low)
    if min(before, after) < 1e-6:
        raise ValueError('Cannot match level of a silent/invalid mono signal')
    target, measured = integrated_mono_loudness(x), integrated_mono_loudness(low)
    loud = low * 10 ** ((target - measured) / 20)
    # Correct any change in the absolute loudness gate after applying gain.
    for _ in range(3):
        gap = target - integrated_mono_loudness(loud)
        if abs(gap) < 0.01:
            break
        loud *= 10 ** (gap / 20)
    return {'identity': x, 'null_fft': np.fft.irfft(np.fft.rfft(x, axis=-1), n=x.shape[-1], axis=-1),
            'lp4k_raw': low, 'gain_only': x * (after / before), 'lp4k_rms': low * (before / after),
            'lp4k_loudness': loud}


def verify_controls(conditions):
    x, y = conditions['identity'], conditions['null_fft']
    return {'null_max_wave_delta': float(np.max(np.abs(x-y))),
            'raw_vs_gain_rms_gap_db': float(20 * np.log10(rms(conditions['lp4k_raw']) / rms(conditions['gain_only']))),
            'restored_rms_gap_db': float(20 * np.log10(rms(conditions['lp4k_rms']) / rms(x))),
            'restored_loudness_gap_lu': integrated_mono_loudness(conditions['lp4k_loudness']) - integrated_mono_loudness(x)}


def run(cfg, exp, out, log):
    import torch
    import train as T
    from ext import devset as DV, score as S
    from ext.phase2_reward_audit import numeric, paired

    if is_limited(cfg) or run_flags(cfg)['mock_rm']:
        raise ValueError('Use the frozen D100 panel and production evaluator for this scientific replay')
    root = C.root(cfg)
    source = root / 'ext' / 'X05_m3probe'
    status = C.read_json(source / 'STATUS.json') or {}
    manifest = source / 'probe_manifest.csv'
    if status.get('state') != 'PASS' or status.get('outputs', {}).get(C.rel(cfg, manifest)) != C.sha256_file(manifest):
        raise ValueError('The original X05 has no matching signed manifest')
    dev = DV.load_dev(DV.dev_paths(cfg))
    ordered = sorted(dev, key=lambda r: r['sample_id'])
    n = int(exp['n_prompts'])
    excluded_probe = exp.get('exclude_discovery_probe')
    if excluded_probe is not None:
        if excluded_probe != 'P2_A1_matched_lpf':
            raise ValueError('Unregistered discovery panel for the matched-filter replication')
        previous = root / 'ext' / excluded_probe
        previous_manifest = previous / 'probe_manifest.csv'
        receipt = C.read_json(previous / 'STATUS.json') or {}
        if (receipt.get('state') != 'PASS' or receipt.get('mock_rm') is not False
                or receipt.get('outputs', {}).get(C.rel(cfg, previous_manifest)) != C.sha256_file(previous_manifest)):
            raise ValueError('The discovery panel has no matching signed manifest')
        discovery = {r['prompt_id'] for r in C.read_csv(previous_manifest)}
        if len(discovery) != 32 or not discovery <= {r['sample_id'] for r in ordered}:
            raise ValueError('The discovery panel differs from the locked D100')
        ordered = [row for row in ordered if row['sample_id'] not in discovery]
        if len(ordered) != n:
            raise ValueError('The replication must use every remaining D100 prompt')
    positions = [int(i) for i in np.linspace(0, len(ordered)-1, n)]
    if n < 2 or len(set(positions)) != n:
        raise ValueError('Invalid D100 panel size')
    panel = [ordered[i] for i in positions]
    by_source = {(r['prompt_id'], r['block']):r for r in C.read_csv(manifest) if r['condition'] == 'identity'}
    rows, level = [], []
    for sample in panel:
        for kind in ('base', 'ref'):
            pid = sample['sample_id']
            source_row = by_source[pid, kind]
            wav = root / source_row['path']
            if C.sha256_file(wav) != source_row['sha256']:
                raise ValueError('Original X05 identity WAV checksum mismatch')
            outputs = controls(canonical(*S.load_wave(wav)))
            audit = verify_controls(outputs)
            level.append({'prompt_id':pid, 'source':kind, **audit})
            for condition, wave in outputs.items():
                p = Path(out) / 'audio' / kind / condition / f'{pid}.wav'
                sha = T.write_wav(p, torch.from_numpy(wave.astype(np.float32)), RATE, 'FLOAT')
                rows.append({'model': f'{kind}:{condition}', 'prompt_id': pid, 'k': 0, 'block': kind,
                             'cfg_scale': '', 'steps': '', 'path': C.rel(cfg, p), 'sha256': sha,
                             'source_sha256': source_row['sha256'], 'peak': float(np.abs(wave).max())})
    new_manifest = Path(out) / 'probe_manifest.csv'
    C.write_csv(new_manifest, rows, rows[0].keys())
    S.score_set(cfg, new_manifest, out, refs=None, metrics=('m3', 'clap', 'spectral'), group_by=('model',),
                prompts=DV.prompts_of(panel), log=log)
    scores = C.read_csv(Path(out) / 'per_clip.csv')
    lookup = {(r['prompt_id'], r['model']):r for r in scores}
    report = {}
    rng = np.random.default_rng(42)
    for a, b in CONTRASTS:
        metrics = {}
        for metric in ('m3', 'clap', 'centroid_hz', 'hf_ratio'):
            per_kind = {}
            for kind in ('base', 'ref'):
                vals = [(numeric(lookup[p['sample_id'], f'{kind}:{a}'], metric),
                         numeric(lookup[p['sample_id'], f'{kind}:{b}'], metric)) for p in panel]
                if any(x is None or y is None for x, y in vals):
                    raise ValueError(f'Non-finite {metric} in {a} versus {b}')
                per_kind[kind] = np.array([x-y for x, y in vals])
            metrics[metric] = {**{kind: paired(v, rng) for kind, v in per_kind.items()},
                               'base_minus_ref_interaction': paired(per_kind['base']-per_kind['ref'], rng)}
        report[f'{a}:{b}'] = metrics
    failures = []
    if any(x['null_max_wave_delta'] > 1e-7 or any(abs(v) > 0.02 for k, v in x.items() if k.endswith(('gap_db', 'gap_lu')))
           for x in level):
        failures.append('waveform_control_tolerance')
    analysis = Path(out) / 'analysis.json'
    C.write_json(analysis, {'contrasts': report, 'control_checks': level, 'panel_size': n,
                           'source_manifest_sha256': C.sha256_file(manifest), 'rate': RATE,
                          'excluded_discovery_probe': excluded_probe,
                           'source_restriction': 'Internal authorized X05 audio only. Source content can still differ.'})
    counts = {'sources': 2*n, 'probe_clips': len(rows), 'scored': len(scores)}
    return result(counts, exp['expected'], failed=failures, outputs=[new_manifest, Path(out) / 'per_clip.csv', analysis])
