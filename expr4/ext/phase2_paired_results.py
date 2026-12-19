"""Prompt-paired DDPO and LR/reference effects from existing development-set artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np

from ext import score as S
from ext.phase2_reward_audit import read_csv, numeric


ARMS = {
    'ddpo_control': ('X09_rep_evd', 'rep:R04_ddpo_rep5090:ddpo_u200'),
    'ddpo_low_lr': ('P2_DDPO_lr3e4', None),
    'ddpo_weaker_kl': ('P2_DDPO_kl02', None),
    'nft_high_lr_weak_ref': ('X09_rep_evd', 'rep:R03_nft_rep5090:nft_u200'),
    'nft_high_lr_strong_ref': ('T09', None),
    'nft_low_lr_weak_ref': ('T06', None),
    'nft_low_lr_strong_ref': ('P2_Q4_lr4e5_ref1', None),
    'base': ('X01_cfg_1v7', 'base'),
}
METRICS = ('clap', 'kl_passt', 'm3', 'centroid_hz', 'hf_ratio')
CONTRASTS = {
    'ddpo_low_lr_minus_control': {'ddpo_low_lr': 1, 'ddpo_control': -1},
    'ddpo_weaker_kl_minus_control': {'ddpo_weaker_kl': 1, 'ddpo_control': -1},
    'nft_strong_ref_main_effect': {'nft_low_lr_strong_ref': .5, 'nft_low_lr_weak_ref': -.5,
                                   'nft_high_lr_strong_ref': .5, 'nft_high_lr_weak_ref': -.5},
    'nft_lower_lr_main_effect': {'nft_low_lr_strong_ref': .5, 'nft_low_lr_weak_ref': .5,
                                'nft_high_lr_strong_ref': -.5, 'nft_high_lr_weak_ref': -.5},
    'nft_interaction': {'nft_low_lr_strong_ref': 1, 'nft_low_lr_weak_ref': -1,
                        'nft_high_lr_strong_ref': -1, 'nft_high_lr_weak_ref': 1},
    'nft_lower_lr_strong_ref_minus_base': {'nft_low_lr_strong_ref': 1, 'base': -1},
}


def load_arm(directory, model):
    rows = [r for r in read_csv(directory / 'per_clip.csv') if int(r['steps']) == 50
            and float(r['cfg_scale']) == 1.0 and (model is None or r['model'] == model)]
    ordered = sorted(rows, key=lambda r: r['prompt_id'])
    ids = [r['prompt_id'] for r in ordered]
    if len(ids) != 100 or len(set(ids)) != 100 or any(int(r['k']) != 0 for r in ordered):
        raise ValueError(f'{directory.name}: has no exact D100 one-audio-per-prompt panel')
    metrics = {k: np.array([numeric(row, k) for row in ordered], dtype=np.float64) for k in METRICS}
    if not all(np.isfinite(col).all() for col in metrics.values()):
        raise ValueError(f'{directory.name}: invalid score')
    with np.load(directory / '_features.npz', allow_pickle=False) as vectors:
        index = {str(k): i for i, k in enumerate(vectors['keys'])}
        if len(index) != len(vectors['keys']):
            raise ValueError(f'{directory.name}: duplicate feature row keys')
        selected = [index[S.clip_key(r)] for r in ordered]
        frames = vectors['vggish'][selected].astype(np.float64)
    if frames.shape != (100, 10, 128) or not np.isfinite(frames).all():
        raise ValueError(f'{directory.name}: wrong VGGish feature shape')
    return ids, metrics, frames


def bootstrap_report(root, count):
    arms = {}
    ids = None
    for name, (directory, model) in ARMS.items():
        if not (root / directory / 'per_clip.csv').exists():
            continue
        arm_ids, metrics, frames = load_arm(root / directory, model)
        if ids is None:
            ids = arm_ids
        elif arm_ids != ids:
            raise ValueError(f'{name}: prompt set differs from the comparison lock')
        arms[name] = metrics, frames
    if ids is None:
        raise ValueError('No phase-2 EVD artifacts are present')
    rng = np.random.default_rng(42)
    draws = rng.integers(len(ids), size=(4000, len(ids)))
    reference_npz, reference_order = root / 'reference.npz', root / 'reference.json'
    fad = None
    if reference_npz.is_file() and reference_order.is_file():
        meta = json.loads(reference_order.read_text(encoding='utf-8-sig'))
        index = {p: i for i, p in enumerate(meta['ids'])}
        if len(index) != len(meta['ids']) or set(ids) != set(index):
            raise ValueError('VGGish reference IDs do not match D100')
        ev = S.E()
        with np.load(reference_npz, allow_pickle=False) as cache:
            ref_features = cache['vggish'][[index[p] for p in ids]].astype(np.float64)
        if ref_features.shape != (100, 10, 128) or not np.isfinite(ref_features).all():
            raise ValueError('Unexpected reference VGGish shape or values')
        reference = ev.ClipStats(list(ref_features))
        stats = {name: ev.ClipStats(list(frames)) for name, (_, frames) in arms.items()}
        fad = {name: [] for name in arms}
        for pick in np.vstack([np.arange(100), draws[:count]]):
            r = reference.stats(pick)
            for name, obj in stats.items():
                fad[name].append(ev.frechet_distance(*obj.stats(pick), *r))
        fad = {name: np.array(vals) for name, vals in fad.items()}
    out = {}
    for name, variation in CONTRASTS.items():
        if not set(variation) <= arms.keys():
            out[name] = {'state': 'PENDING', 'missing_arms': sorted(set(variation) - arms.keys())}
            continue
        def interval(point, distribution):
            return {'delta': float(point), 'ci95': np.quantile(distribution, [.025, .975]).tolist()}

        rec = {}
        for metric in METRICS:
            v = sum(coefficient * arms[arm][0][metric] for arm, coefficient in variation.items())
            rec[metric] = interval(v.mean(), v[draws].mean(axis=1))
        if fad is not None:
            v = sum(coefficient * fad[arm] for arm, coefficient in variation.items())
            rec['fad'] = interval(v[0], v[1:])
        out[name] = {'state': 'DESCRIPTIVE_S42', 'metrics': rec, 'n_prompts': len(ids)}
    return {'panel': 'D100 fixed, CFG1, 50 steps, one clip per prompt', 'bootstrap_prompts': len(draws),
            'bootstrap_fad': count if fad is not None else 0, 'contrasts': out}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path)
    parser.add_argument('--fad-draws', type=int, default=1000)
    options = parser.parse_args()
    if not 1 <= options.fad_draws <= 4000:
        parser.error('--fad-draws must be between 1 and 4000')
    print(json.dumps(bootstrap_report(options.artifacts, options.fad_draws), indent=2, allow_nan=False))
