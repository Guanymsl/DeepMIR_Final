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


def maximum_coverage_pairs(left, right, tolerance):
    """Maximum-cardinality matches for a symmetric distance threshold on the M3 line."""
    left = sorted(((numeric(row, 'm3'), row) for row in left if numeric(row, 'm3') is not None),
                  key=lambda item: item[0])
    right = sorted(((numeric(row, 'm3'), row) for row in right if numeric(row, 'm3') is not None),
                   key=lambda item: item[0])
    matches = []
    a = b = 0
    while a < len(left) and b < len(right):
        delta = left[a][0] - right[b][0]
        if -tolerance <= delta <= tolerance:
            matches.append((left[a][1], right[b][1]))
            a += 1
            b += 1
        elif delta < -tolerance:
            a += 1
        else:
            b += 1
    return matches


def support_coverage(groups):
    """Empirical interval intersection measured inside each prompt, before matching."""
    shared = np.zeros(2, dtype=int)
    counts = np.zeros(2, dtype=int)
    overlapping = 0
    for group in groups:
        left, right = [np.array([v for r in rows if (v := numeric(r, 'm3')) is not None]) for rows in group]
        counts += [len(left), len(right)]
        if not len(left) or not len(right):
            continue
        lo, hi = max(left.min(), right.min()), min(left.max(), right.max())
        if lo <= hi:
            overlapping += 1
            shared += [int(((scores >= lo) & (scores <= hi)).sum()) for scores in (left, right)]
    return {'overlap_prompts': overlapping, 'scores_in_shared_interval': shared.tolist(), 'all_scores': counts.tolist()}


def matched_summary(matches, rng):
    metrics = {}
    for metric in (*METRICS, 'kl_passt'):
        per_prompt = []
        for group in matches:
            diffs = [a - b for left, right in group if (a := numeric(left, metric)) is not None
                     and (b := numeric(right, metric)) is not None]
            if diffs:
                per_prompt.append(np.mean(diffs))
        metrics[metric] = paired(per_prompt, rng)
    distances = [abs(numeric(left, 'm3') - numeric(right, 'm3')) for group in matches for left, right in group]
    return {'matched_candidates': len(distances), 'matched_prompts': sum(map(bool, matches)),
            'median_absolute_m3_gap': float(np.median(distances)) if distances else None, 'metrics': metrics}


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
        groups = [(table[p, model], table[p, 'base']) for p in prompts]
        result[model]['shared_support'] = support_coverage(groups)
        for tolerance in (0.05, 0.10, 0.25, 0.50):
            matches = [closest_pairs(left, right, tolerance) for left, right in groups]
            row = matched_summary(matches, rng)
            row['coverage_each_arm'] = row['matched_candidates'] / (32 * len(prompts))
            if tolerance in (0.10, 0.25):
                row['maximum_cardinality_sensitivity'] = matched_summary([
                    maximum_coverage_pairs(left, right, tolerance) for left, right in groups], rng)
            result[model][str(tolerance)] = row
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
