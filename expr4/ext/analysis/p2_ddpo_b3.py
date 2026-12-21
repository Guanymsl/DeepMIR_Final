"""DDPO B3 vs NFT B3: comparison table, pre-registered descriptive criteria and figures (PHASE2_DDPO_B3_PREREG.md).

Reads <ROOT>/<item>/ddpo_checkpoint_step.json (DDPO B3 and the NFT bank items, ext/ddpo_checkpoint_step.py) and
<ROOT>/<item>/checkpoint_step.json (the NFT on-policy B3, ext/nft_checkpoint_step.py). Missing items are skipped and
listed. Everything is DESCRIPTIVE: 4 fixed train-order prompts x G = 4 clips x 4 grid indices per checkpoint, local
one-step geometry; the bank rows are OFF-POLICY (Base-model inputs) and are never read as on-policy gradients.

Metrics per (item, inputs, checkpoint); prompt-level median [min, max]:
  ratio_formal   c_formal |g_reg| / |g_pol| of the pooled gradients (DDPO: beta .04, g_reg = grad KL; NFT: c 1e-4,
                 g_reg = grad of the velocity reference MSE)
  ratio_unit     |g_reg| / |g_pol| (coefficient 1)
  cos            pooled cos(g_pol, g_reg)
  disp_formal    |d_formal - d_0| / |d_0| of the one-step AdamW displacement (replayed prompts only, 2 per checkpoint)
  update_formal  |d_formal|
  first-order    g_reg . (d_formal - d_0): the change of the regularizer's first-order increment caused by the term
                 (< 0 = the term restores towards the reference)
  adamw          shares of |d| at the formal coefficient: weight decay, history (b1 m_prev), current gradient; and
                 |d_grad,reg| / |d_grad,pol| at the realised preconditioner (DDPO B3 / bank items only)
Usage: python ext/analysis/p2_ddpo_b3.py ROOT OUT_DIR
"""
from __future__ import annotations

import csv
import json
import math
import statistics as st
import sys
from pathlib import Path

DDPO_ITEMS = {  # item: (seed, training GPU, arm)
    'P2_B3_DDPO_s42_R04': (42, 'RTX 5090', 'DDPO beta .04'),
    'P2_B3_DDPO_s42_formal': (42, 'RTX 5070 Ti', 'DDPO beta .04'),
    'P2_B3_DDPO_s43_u600': (43, 'RTX 5090', 'DDPO beta .04'),
    'P2_B3_DDPO_s44_u600': (44, 'RTX 5090', 'DDPO beta .04'),
    'P2_B3_DDPO_s45_b04': (45, 'RTX 5090', 'DDPO beta .04'),
    'P2_B3_DDPO_s46_b04': (46, 'RTX 5070 Ti', 'DDPO beta .04'),
}
NFT_BANK_ITEMS = {
    'P2_B3_BANK_nft_s42_R03': (42, 'RTX 5090', 'NFT c 1e-4'),
    'P2_B3_BANK_nft_s43': (43, 'RTX 5090', 'NFT c 1e-4'),
    'P2_B3_BANK_nft_s44': (44, 'RTX 5090', 'NFT c 1e-4'),
}
NFT_ONPOLICY_ITEMS = {  # existing NFT B3 (all RTX 5090); `strong` = trained with c = 1 (formal coefficient of the run)
    'P2_B3_NFT_exact_s42_v2': (42, 'RTX 5090', 'NFT c 1e-4', 1e-4),
    'P2_B3_xseed_s43_weak': (43, 'RTX 5090', 'NFT c 1e-4', 1e-4),
    'P2_B3_xseed_s44_weak': (44, 'RTX 5090', 'NFT c 1e-4', 1e-4),
    'P2_B3_xseed_s43_strong': (43, 'RTX 5090', 'NFT c 1 (trained)', 1.0),
    'P2_B3_xseed_s44_strong': (44, 'RTX 5090', 'NFT c 1 (trained)', 1.0),
}
PRIMARY_SEEDS = (42, 43, 44)
LATE = (50, 100, 200)
NOTE = ('DESCRIPTIVE. 4 fixed train-order prompts x G=4 x grid j in {4,17,31,43}; median over prompts, bars = min-max; '
        'displacement metrics use the 2 replayed prompts. Bank = OFF-POLICY Base-model inputs. '
        "'on_policy*' (NFT B3 comparator) = fixed round-0 old-policy rollouts, i.e. Base stock-ODE samples reused at "
        'every checkpoint: NOT on-policy (prereg Amendment A2); E1 therefore compares DDPO on-policy with NFT '
        'Base-input ratios, and the BANK items are the matched-input comparison. Bank NFT clean sample = SDE final '
        'state x_K (carries the last-step noise, sigma_49 ~ .014). Diagnostic card: RTX 5070 Ti. '
        'Items without a PASS STATUS or with failures are excluded and listed as failed_items (C1).')


def summary(values):
    v = [x for x in values if x is not None and math.isfinite(x)]
    return {'median': st.median(v), 'min': min(v), 'max': max(v), 'n': len(v)} if v else None


def replay_metrics(prompt, formal):
    reps = {float(r['coefficient']): r for r in prompt.get('replays', []) if 'update_norm' in r}
    if 0.0 not in reps or formal not in reps:
        return None
    zero, rep = reps[0.0], reps[formal]
    out = {'disp_formal': rep['difference_norm_vs_zero'] / zero['update_norm'] if zero['update_norm'] else None,
           'update_formal': rep['update_norm'], 'update_zero': zero['update_norm'],
           'cos_d_formal_d0': rep['vs_zero']['cosine'],
           'first_order_reg_change': (rep.get('first_order_regularizer', rep.get('first_order_reference'))
                                      - zero.get('first_order_regularizer', zero.get('first_order_reference'))),
           'clip_scale': rep.get('clip_scale'), 'pre_clip_norm': rep.get('pre_clip_norm')}
    a = rep.get('adamw')
    if a:
        total = a['total_norm'] or float('nan')
        out.update(share_weight_decay=a['norms']['weight_decay'] / total, share_history=a['norms']['history'] / total,
                   share_gradient=a['norms']['gradient'] / total,
                   reg_over_pol_in_step=(a['gradient_split']['regularizer'] / a['gradient_split']['policy']
                                         if a['gradient_split']['policy'] else None),
                   fresh_cos=a['fresh_moments']['vs_actual']['cosine'], adamw_error=a['analytic_rel_error'])
    return out


def checkpoint_rows(prompts, formal):
    rows = {'ratio_formal': [], 'ratio_unit': [], 'cos': []}
    rep_rows = {}
    for p in prompts:
        pol, reg = p['pooled']['left_norm'], p['pooled']['right_norm']
        rows['ratio_unit'].append(reg / pol if pol else None)
        rows['ratio_formal'].append(formal * reg / pol if pol else None)
        rows['cos'].append(p['pooled']['cosine'])
        m = replay_metrics(p, formal)
        for k, v in (m or {}).items():
            rep_rows.setdefault(k, []).append(v)
    rows.update(rep_rows)
    return {k: summary(v) for k, v in rows.items()}


def by_timestep(prompts, formal):
    out = {}
    for p in prompts:
        for j, rec in p['by_timestep'].items():
            d = out.setdefault(int(j), {'ratio_formal': [], 'kappa': rec.get('kappa'), 't': rec.get('timestep'),
                                        'kl_formal_over_pol': [], 'msefwd_nftc_over_pol': [], 'kl_over_kappa_mse': []})
            pol = rec['left_norm']
            if pol:
                d['ratio_formal'].append(formal * rec['right_norm'] / pol)
                if rec.get('kl_norm') is not None:
                    d['kl_formal_over_pol'].append(0.04 * rec['kl_norm'] / pol)
                if rec.get('msefwd_norm') is not None:
                    d['msefwd_nftc_over_pol'].append(1e-4 * rec['msefwd_norm'] / pol)
            d['kl_over_kappa_mse'] += [x for x in rec.get('kl_over_kappa_mse') or [] if x is not None]
    return {j: {k: (summary(v) if isinstance(v, list) else v) for k, v in d.items()} for j, d in sorted(out.items())}


def accepted(root: Path, item: str, d: dict) -> bool:
    """Review 25q condition C1: only items whose ext/<ID>/STATUS.json is PASS and whose JSON lists no failures."""
    try:
        status = json.loads((root / item / 'STATUS.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return status.get('state') == 'PASS' and not status.get('failed') and not d.get('failures')


FAILED: list = []  # items present but not accepted (C1); filled by load()


def load(root: Path):
    data, missing = [], []
    FAILED.clear()
    for item, (seed, gpu, arm) in {**DDPO_ITEMS, **NFT_BANK_ITEMS}.items():
        f = root / item / 'ddpo_checkpoint_step.json'
        if not f.is_file():
            missing.append(item)
            continue
        d = json.loads(f.read_text(encoding='utf-8'))
        if not accepted(root, item, d):
            FAILED.append(item)
            continue
        for kind in d['inputs']:
            for rnd, ck in d['checkpoints'].items():
                data.append({'item': item, 'method': d['method'], 'seed': seed, 'train_gpu': gpu, 'run_gpu': d.get('gpu'),
                             'arm': arm, 'inputs': kind, 'round': int(rnd), 'formal': d['formal_coefficient'],
                             'drift': ck.get('lora_distance_to_reference'),
                             'metrics': checkpoint_rows(ck[kind]['prompts'], d['formal_coefficient']),
                             'timesteps': by_timestep(ck[kind]['prompts'], d['formal_coefficient']),
                             'max_linearity_error': d.get('max_linearity_error'), 'grid': d.get('grid')})
    for item, (seed, gpu, arm, formal) in NFT_ONPOLICY_ITEMS.items():
        f = root / item / 'checkpoint_step.json'
        if not f.is_file():
            missing.append(item)
            continue
        d = json.loads(f.read_text(encoding='utf-8'))
        if not accepted(root, item, d):
            FAILED.append(item)
            continue
        for rnd, ck in d['checkpoints'].items():
            data.append({'item': item, 'method': 'diffusion_nft', 'seed': seed, 'train_gpu': gpu, 'run_gpu': 'RTX 5090',
                         'arm': arm, 'inputs': 'on_policy*', 'round': int(rnd), 'formal': formal, 'drift': None,
                         'metrics': checkpoint_rows(ck['prompts'], formal), 'timesteps': by_timestep(ck['prompts'], formal),
                         'max_linearity_error': d.get('max_linearity_error'), 'grid': None})
    return data, missing


def med(row, key):
    s = row['metrics'].get(key)
    return None if s is None else s['median']


def criteria(data):
    """PHASE2_DDPO_B3_PREREG section 4 (descriptive; evaluated per primary seed, then counted)."""
    def find(method, arm, inputs, seed, rnd):
        rows = [r for r in data if r['method'] == method and r['arm'] == arm and r['inputs'] == inputs
                and r['seed'] == seed and r['round'] == rnd and (method != 'ddpo' or r['train_gpu'] == 'RTX 5090'
                                                                 or seed != 42)]
        return rows[0] if rows else None

    per_seed = {}
    for seed in PRIMARY_SEEDS:
        e = {}
        dd = {rnd: find('ddpo', 'DDPO beta .04', 'on_policy', seed, rnd) for rnd in LATE}
        nn = {rnd: find('diffusion_nft', 'NFT c 1e-4', 'on_policy*', seed, rnd) for rnd in LATE}
        if not all(dd.values()):
            per_seed[seed] = {'status': 'PENDING (DDPO B3 missing)'}
            continue
        nft_ok = [rnd for rnd in LATE if nn[rnd] is not None]
        pairs = [(med(dd[r], 'ratio_formal'), med(nn[r], 'ratio_formal')) for r in nft_ok]
        e['E1_ratio_10x_nft'] = (all(a >= 10 * b for a, b in pairs)
                                 if pairs and all(a is not None and b is not None for a, b in pairs) else None)
        e['E2_disp_r200_ge_1pct'] = med(dd[200], 'disp_formal') is not None and med(dd[200], 'disp_formal') >= 0.01
        fo = dd[200]['metrics'].get('first_order_reg_change')
        e['E3_restoring_r200'] = fo is not None and fo['max'] < 0
        a1 = [(med(dd[r], 'ratio_formal'), med(dd[r], 'disp_formal')) for r in LATE]
        e['A1_inert_all'] = (all(ra < 1e-3 and di < 0.01 for ra, di in a1)
                             if all(ra is not None and di is not None for ra, di in a1) else None)
        e['ddpo_drift_r200'] = dd[200]['drift']
        e['ddpo_update_r200'] = med(dd[200], 'update_formal')
        e['nft_update_r200'] = med(nn[200], 'update_formal') if nn.get(200) else None
        per_seed[seed] = e
    done = {s: e for s, e in per_seed.items() if 'status' not in e}
    count = lambda k: sum(bool(e.get(k)) for e in done.values())  # noqa: E731
    if len(done) < 2:
        verdict = 'PENDING'
    elif sum(all(e.get(k) for k in ('E1_ratio_10x_nft', 'E2_disp_r200_ge_1pct', 'E3_restoring_r200'))
             for e in done.values()) >= 2:
        verdict = 'SUPPORTED (DESCRIPTIVE): the formal KL term is an active, restoring part of the DDPO step'
    elif count('A1_inert_all') >= 2:
        verdict = 'NOT SUPPORTED (DESCRIPTIVE): the formal KL term is as inert in the DDPO step as c=1e-4 in NFT'
    else:
        verdict = 'INCONCLUSIVE (DESCRIPTIVE)'
    return {'per_seed': per_seed, 'seeds_evaluated': sorted(done), 'verdict': verdict,
            'note': 'B3 measures the local one-step share of the regularizer; it cannot show that DDPO is stable '
                    'BECAUSE of it (that needs the training interventions, e.g. T13 beta=0). Label: DESCRIPTIVE.'}


def fmt(s, f='%.3g'):
    return '' if s is None else (f % s['median']) + ' [' + (f % s['min']) + ', ' + (f % s['max']) + ']'


def write_table(data, out: Path):
    keys = ['ratio_formal', 'ratio_unit', 'cos', 'disp_formal', 'update_formal', 'first_order_reg_change',
            'share_weight_decay', 'share_history', 'share_gradient', 'reg_over_pol_in_step', 'clip_scale']
    with open(out / 'ddpo_vs_nft_b3_table.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['method', 'arm', 'seed', 'train_gpu', 'run_gpu', 'item', 'inputs', 'round', 'drift']
                   + [f'{k}_{s}' for k in keys for s in ('median', 'min', 'max')])
        for r in sorted(data, key=lambda r: (r['method'], r['arm'], r['seed'], r['item'], r['inputs'], r['round'])):
            vals = []
            for k in keys:
                s = r['metrics'].get(k)
                vals += [None, None, None] if s is None else [s['median'], s['min'], s['max']]
            w.writerow([r['method'], r['arm'], r['seed'], r['train_gpu'], r['run_gpu'], r['item'], r['inputs'], r['round'],
                        r['drift']] + vals)
    lines = ['| method | seed | GPU (train) | inputs | ckpt | ratio @formal | cos(g_pol,g_reg) | disp change @formal |'
             ' |d| @formal | history / grad / wd share | reg/pol in step |', '|' + ' --- |' * 11]
    for r in sorted(data, key=lambda r: (r['method'], r['arm'], r['seed'], r['train_gpu'], r['inputs'], r['round'])):
        if r['round'] == 0 and r['inputs'] != 'on_policy':
            continue
        m = r['metrics']
        share = ('%.2f / %.2f / %.3f' % (m['share_history']['median'], m['share_gradient']['median'],
                                         m['share_weight_decay']['median'])) if m.get('share_history') else ''
        lines.append(f"| {r['arm']} | {r['seed']} | {r['train_gpu']} | {r['inputs']} | {r['round']} | "
                     f"{fmt(m.get('ratio_formal'), '%.2e')} | {fmt(m.get('cos'), '%+.2f')} | {fmt(m.get('disp_formal'), '%.4f')} | "
                     f"{fmt(m.get('update_formal'), '%.3g')} | {share} | {fmt(m.get('reg_over_pol_in_step'), '%.2e')} |")
    (out / 'ddpo_vs_nft_b3_table.md').write_text('\n'.join(lines) + '\n\n' + NOTE + '\n', encoding='utf-8')


# ---------------------------------------------------------------------------------------------------- figures
def figures(data, out: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    colors = {42: '#1f77b4', 43: '#ff7f0e', 44: '#2ca02c', 45: '#9467bd', 46: '#8c564b'}
    style = {('ddpo', 'on_policy'): ('-', 'o'), ('ddpo', 'bank'): ('--', 'o'),
             ('diffusion_nft', 'on_policy*'): ('-', 's'), ('diffusion_nft', 'bank'): (':', 's')}

    def series(key, select):
        groups = {}
        for r in data:
            if select(r) and r['metrics'].get(key) is not None:
                groups.setdefault((r['method'], r['arm'], r['inputs'], r['seed'], r['train_gpu']), []).append(r)
        return groups

    def panel(ax, key, select, ylabel, log=True):
        for (method, arm, inputs, seed, gpu), rows in sorted(series(key, select).items()):
            rows = sorted(rows, key=lambda r: r['round'])
            x = [r['round'] for r in rows]
            y = [r['metrics'][key]['median'] for r in rows]
            lo = [r['metrics'][key]['median'] - r['metrics'][key]['min'] for r in rows]
            hi = [r['metrics'][key]['max'] - r['metrics'][key]['median'] for r in rows]
            ls, mk = ('-.', '^') if 'c 1 ' in arm else style.get((method, inputs), ('-', 'x'))
            if log:
                keep = [i for i, v in enumerate(y) if v and v > 0]
                x, y, lo, hi = ([s[i] for i in keep] for s in (x, y, lo, hi))
                lo = [min(a, b * 0.999) for a, b in zip(lo, y)]
            ax.errorbar(x, y, yerr=[lo, hi], ls=ls, marker=mk, color=colors.get(seed, 'k'), capsize=2, ms=4,
                        label=f'{arm} s{seed} {gpu.replace("RTX ", "")} {inputs}')
        if log:
            ax.set_yscale('log')
        ax.set_xlabel('checkpoint round')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.3)

    def save(fig, name, title):
        fig.suptitle(title, fontsize=10)
        fig.text(0.01, 0.005, NOTE, fontsize=6, wrap=True)
        fig.tight_layout(rect=(0, 0.04, 1, 0.95))
        for ext in ('png', 'pdf'):
            fig.savefig(out / f'{name}.{ext}', dpi=200)
        plt.close(fig)

    late = lambda r: r['round'] > 0  # noqa: E731  (round 0: g_reg = 0 by construction)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    panel(axes[0], 'ratio_formal', late, 'c_formal |g_reg| / |g_pol|  (higher = stronger regularizer share)')
    panel(axes[1], 'ratio_unit', late, '|g_reg| / |g_pol| (coefficient 1)')
    axes[0].axhline(1e-3, color='grey', lw=.8, ls='--')
    axes[1].legend(fontsize=6, ncol=1)
    save(fig, 'fig_b3_ratio_vs_checkpoint', 'Regularizer / policy gradient ratio vs checkpoint (DDPO beta .04 vs NFT c 1e-4)')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    panel(axes[0], 'update_formal', lambda r: True, '|d| one-step AdamW displacement @formal (L2, LoRA params)')
    panel(axes[1], 'disp_formal', late, '|d_formal - d_0| / |d_0|  (higher = regularizer changes the step more)')
    axes[1].axhline(0.01, color='grey', lw=.8, ls='--')
    axes[1].legend(fontsize=6)
    save(fig, 'fig_b3_update_norm_vs_checkpoint', 'One-step update size and regularizer effect vs checkpoint (true AdamW moments)')

    fig, ax = plt.subplots(figsize=(8, 5))
    panel(ax, 'cos', late, 'pooled cos(g_pol, g_reg)  (< 0: policy pushes away, regularizer pulls back)', log=False)
    ax.axhline(0, color='grey', lw=.8)
    ax.legend(fontsize=6)
    save(fig, 'fig_b3_reference_cosine', 'Policy vs regularizer gradient cosine')

    rows = [r for r in data if r['metrics'].get('share_history') and r['inputs'] in ('on_policy', 'bank')]
    rows = sorted(rows, key=lambda r: (r['method'], r['inputs'], r['seed'], r['train_gpu'], r['round']))
    if rows:
        fig, ax = plt.subplots(figsize=(max(8, .35 * len(rows)), 5))
        labels, bottom = [], [0.0] * len(rows)
        comp = [('history', 'share_history', '#7f7f7f'), ('current gradient', 'share_gradient', '#1f77b4'),
                ('weight decay', 'share_weight_decay', '#d62728')]
        for name, key, col in comp:
            vals = [r['metrics'][key]['median'] for r in rows]
            ax.bar(range(len(rows)), vals, bottom=bottom, color=col, label=name)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax2 = ax.twinx()
        ax2.plot(range(len(rows)), [(r['metrics'].get('reg_over_pol_in_step') or {}).get('median') for r in rows], 'k*',
                 label='|d_grad,reg| / |d_grad,pol| (right)')
        ax2.set_yscale('log')
        labels = [f"{'D' if r['method'] == 'ddpo' else 'N'}{r['seed']}{'b' if r['inputs'] == 'bank' else ''}"
                  f"{'T' if r['train_gpu'] == 'RTX 5070 Ti' else ''} r{r['round']}" for r in rows]
        ax.set_xticks(range(len(rows)), labels, rotation=90, fontsize=6)
        ax.set_ylabel('component norm / |d| (non-additive: components are not orthogonal)')
        ax.legend(fontsize=7, loc='upper left')
        ax2.legend(fontsize=7, loc='upper right')
        save(fig, 'fig_b3_adamw_decomposition',
             'AdamW one-step decomposition at the formal coefficient (D=DDPO, N=NFT, b=bank OFF-POLICY, T=5070 Ti)')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    grid = next((r['grid'] for r in data if r.get('grid')), None)
    if grid:
        js = sorted(grid, key=int)
        t = [grid[j]['t'] for j in js]
        axes[0].semilogy(t, [grid[j]['kappa'] for j in js], 'o-', label='kappa_j = alpha_j^2 / (2 sigma_j^2)')
        axes[0].semilogy(t, [0.04 * grid[j]['kappa'] for j in js], 's-', label='beta kappa_j (beta = .04): KL-equivalent c')
        axes[0].axhline(1e-4, color='r', ls='--', label='NFT formal c = 1e-4')
        axes[0].set_xlabel('t_j')
        axes[0].set_ylabel('coefficient on mean ||v - v_ref||^2')
        axes[0].invert_xaxis()
        axes[0].legend(fontsize=7)
        axes[0].grid(alpha=.3)
    for r in data:
        if r['inputs'] != 'bank' or r['round'] != 200:
            continue
        ts = r['timesteps']
        x = [ts[j]['t'] for j in ts]
        for key, mk, lab in (('kl_formal_over_pol', 'o', 'beta|g_KL| / |g_pol| (SDE states)'),
                             ('msefwd_nftc_over_pol', 's', 'c|g_MSE,fwd| / |g_pol| (NFT states)')):
            y = [(ts[j].get(key) or {}).get('median') for j in ts]
            if any(v for v in y if v):
                axes[1].semilogy(x, y, mk + ('-' if r['method'] == 'ddpo' else ':'), color=colors.get(r['seed'], 'k'),
                                 label=f"{'DDPO' if r['method'] == 'ddpo' else 'NFT'} s{r['seed']} r200: {lab}")
    axes[1].set_xlabel('t_j')
    axes[1].set_ylabel('formal-weighted regularizer gradient / own policy gradient')
    axes[1].invert_xaxis()
    axes[1].legend(fontsize=5)
    axes[1].grid(alpha=.3)
    save(fig, 'fig_b3_kl_vs_mse_constraint',
         'KL vs velocity-MSE constraint: exact conversion (left) and actual gradient share on the OFF-POLICY bank (right)')


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    data, missing = load(root)
    crit = criteria(data)
    write_table(data, out)
    (out / 'ddpo_vs_nft_b3_summary.json').write_text(json.dumps(
        {'label': 'DESCRIPTIVE', 'note': NOTE, 'missing_items': missing, 'failed_items': list(FAILED),
         'criteria': crit, 'rows': data}, indent=1,
        default=str), encoding='utf-8')
    if data:
        figures(data, out)
    print('missing:', missing)
    print('failed (excluded, C1):', FAILED)
    print('verdict:', crit['verdict'])
    for seed, e in crit['per_seed'].items():
        print(' ', seed, e)


if __name__ == '__main__':
    main()
