"""Paired analysis of existing X05 and X06 score tables. Reads no audio or captions."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = ('m3', 'clap', 'centroid_hz', 'hf_ratio', 'rms')


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def numeric(row, key):
    try:
        value = float(row[key])
        return value if np.isfinite(value) else None
    except (ValueError, KeyError):
        return None


def paired(values, rng):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {'n_prompts': 0, 'mean': None, 'ci95': None}
    draws = rng.integers(len(values), size=(4000, len(values)))
    return {'n_prompts': len(values), 'mean': float(values.mean()),
            'ci95': np.quantile(values[draws].mean(axis=1), [0.025, 0.975]).tolist()}


def treatment_difference(fixture, p, source, condition, metric):
    a = numeric(fixture[p, source, condition], metric)
    b = numeric(fixture[p, source, 'identity'], metric)
    return a - b if a is not None and b is not None else None


def analyze_filters(rows, rng):
    fixture = {}
    for r in rows:
        source, condition = r['model'].split(':', 1)
        key = r['prompt_id'], source, condition
        if key in fixture:
            raise ValueError('X05 duplicated a source × condition × prompt')
        fixture[key] = r
    prompts = sorted({key[0] for key in fixture})
    conditions = sorted({key[2] for key in fixture} - {'identity'})
    result = {}
    for condition in conditions:
        result[condition] = {}
        for metric in METRICS:
            by_source = {source: {
                p: treatment_difference(fixture, p, source, condition, metric)
                for p in prompts} for source in ('base', 'ref')}
            interaction = [a - b for p in prompts if (a := by_source['base'][p]) is not None
                           and (b := by_source['ref'][p]) is not None]
            result[condition][metric] = {
                **{src: paired([x for x in values.values() if x is not None], rng)
                   for src, values in by_source.items()},
                'source_interaction_base_minus_ref': paired(interaction, rng),
            }
    return {'rows': len(rows), 'causal_scope': 'Filter effects on frozen WAV are paired; the between-source difference may inherit differences in source composition. The original X05 filters are not new gain-matched interventions.', 'conditions': result}


def closest_pairs(left, right, tolerance):
    edges = []
    for a, lrow in enumerate(left):
        for b, rrow in enumerate(right):
            lval, rval = numeric(lrow, 'm3'), numeric(rrow, 'm3')
            if lval is not None and rval is not None and abs(lval - rval) <= tolerance:
                edges.append((abs(lval - rval), a, b))
    seen_left, seen_right = set(), set()
    matches = []
    for _, a, b in sorted(edges):
        if a not in seen_left and b not in seen_right:
            matches.append((left[a], right[b]))
            seen_left.add(a)
            seen_right.add(b)
    return matches


def analyze_bon(rows, rng):
    table = defaultdict(list)
    for r in rows:
        table[r['prompt_id'], r['model']].append(r)
    prompts = sorted({key[0] for key in table})
    models = sorted({key[1] for key in table} - {'base'})
    if any(len(table[p, m]) != 32 or len({row['k'] for row in table[p, m]}) != 32
           for p in prompts for m in ('base', *models)):
        raise ValueError('Unexpected X06 prompt/seed coverage')
    result = {}
    for model in models:
        result[model] = {}
        for tolerance in (0.10, 0.25):
            matches = [closest_pairs(table[p, model], table[p, 'base'], tolerance) for p in prompts]
            metrics = {}
            for metric in (*METRICS, 'kl_passt'):
                per_prompt = []
                for group in matches:
                    diffs = [a - b for left, right in group if (a := numeric(left, metric)) is not None
                             and (b := numeric(right, metric)) is not None]
                    if diffs:
                        per_prompt.append(np.mean(diffs))
                metrics[metric] = paired(per_prompt, rng)
            result[model][str(tolerance)] = {'matched_candidates': sum(map(len, matches)), 'metrics': metrics}
    return {'rows': len(rows), 'prompts': len(prompts), 'direction': 'trained minus Base',
            'scope': 'Greedy closest pairs inside each prompt, without replacement, using shared M3 support. Prompt bootstrap. Selection on M3 makes this a descriptive association.', 'results': result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--x05', type=Path, required=True)
    parser.add_argument('--x06', type=Path, required=True)
    args = parser.parse_args()
    random = np.random.default_rng(42)
    result = {'x05': analyze_filters(read_csv(args.x05), random), 'x06': analyze_bon(read_csv(args.x06), random)}
    print(json.dumps(result, indent=2, allow_nan=False))
