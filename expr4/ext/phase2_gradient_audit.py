"""Audit frozen X08 Gram files and test reference updates on fixed toy inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


REFERENCE_COEFFICIENTS = (0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            h.update(block)
    return h.hexdigest()


def norm(value: float) -> float:
    return float(np.sqrt(max(value, 0.0)))


def cosine(dot, left_squared, right_squared):
    denominator = norm(left_squared) * norm(right_squared)
    return float(dot / denominator) if denominator else None


def summary(data):
    values = np.array([value for value in data if value is not None])
    if not len(values):
        return {'n': 0, 'median': None, 'p10': None, 'p90': None}
    p10, median, p90 = np.quantile(values, [0.1, 0.5, 0.9])
    return {'n': len(values), 'median': float(median), 'p10': float(p10), 'p90': float(p90)}


def block_indices(labels, prompts, positions, group_size=4):
    row_for_sample = {int(label['sample']) for label in labels}
    if row_for_sample != set(range(len(prompts))):
        raise ValueError('Missing or unexpected sample labels in Gram metadata')
    for prompt in np.unique(prompts):
        indices = np.flatnonzero(prompts == prompt)
        indices = indices[np.argsort(positions[indices], kind='stable')]
        if len(indices) % group_size:
            raise ValueError('Incomplete prompt group')
        yield from np.split(indices, len(indices) // group_size)


def weights_for_group(labels, group, rewards, timesteps, method):
    select = np.flatnonzero(np.isin(labels['sample'], group))
    r = rewards[group]
    advantage = np.clip((r - r.mean()) / (r.std() + 1e-4), -5.0, 5.0)
    mix = dict(zip(map(int, group), 0.5 + advantage / 10.0, strict=True))
    signed_adv = dict(zip(map(int, group), advantage, strict=True))
    p = np.zeros(len(select))
    q = np.zeros(len(select))
    for index, label in enumerate(labels[select]):
        sample, name = int(label['sample']), str(label['component'])
        if method == 'diffusion_nft' and name in ('pos', 'neg'):
            p[index] = mix[sample] if name == 'pos' else 1.0 - mix[sample]
        elif method == 'ddpo' and name == 'logp':
            p[index] = -signed_adv[sample]
        elif name in ('ref', 'kl'):
            q[index] = 1.0
        else:
            raise ValueError(f'Unrecognized component {name!r} for {method!r}')
    # X08 stores sums over sampled timesteps. The trainers divide by each clip's count.
    divisor = len(group) * np.array([len(timesteps[label['sample']]) for label in labels[select]])
    return select, p / divisor, q / divisor


def run_gram(root: Path):
    out = {}
    meta = json.loads((root / 'meta.json').read_text(encoding='utf-8'))
    for state, info in meta['states'].items():
        if file_sha256(root / info['gram']) != info['gram_sha256']:
            raise ValueError(f'{state}: Gram file hash mismatch')
        sketch_path = root / info['sketch']
        sketch = None
        if sketch_path.is_file():
            if file_sha256(sketch_path) != info['sketch_sha256']:
                raise ValueError(f'{state}: CountSketch file hash mismatch')
            sketch = np.load(sketch_path, mmap_mode='r', allow_pickle=False)
        with np.load(root / info['gram'], allow_pickle=False) as artifact:
            g, labels, rewards = [artifact[k] for k in ('gram', 'labels', 'rewards')]
            method = str(artifact['method'])
            if method != info['method'] or str(artifact['state']) != state:
                raise ValueError(f'{state}: metadata and Gram disagree')
            if g.shape != (len(labels), len(labels)) or not np.isfinite(g).all():
                raise ValueError(f'{state}: invalid Gram')
            if not np.allclose(g, g.T, rtol=1e-9, atol=1e-12):
                raise ValueError(f'{state}: Gram is not symmetric')
            timesteps = artifact['timesteps']
            rows = []
            sketch_errors = []
            for group in block_indices(labels, artifact['prompts'], artifact['ks']):
                select, p, q = weights_for_group(labels, group, rewards, timesteps, method)
                sub = g[np.ix_(select, select)]
                pp, qq, pq = float(p @ sub @ p), float(q @ sub @ q), float(p @ sub @ q)
                rows.append((pp, qq, pq))
                if sketch is not None:
                    replay = sketch[select].astype(np.float64) * artifact['sketch_scale'][select, None]
                    p_vec, q_vec = p @ replay, q @ replay
                    approx = cosine(float(p_vec @ q_vec), float(p_vec @ p_vec), float(q_vec @ q_vec))
                    exact = cosine(pq, pp, qq)
                    if approx is not None and exact is not None:
                        sketch_errors.append(abs(exact - approx))
            coefficients = REFERENCE_COEFFICIENTS if method == 'diffusion_nft' else (0.0, 0.02, 0.04, 0.08)
            cosine_values = [cosine(pq, pp, qq) for pp, qq, pq in rows]
            out[state] = {
                'gram_sha256': info['gram_sha256'],
                'groups': len(rows), 'independent_prompts': len(set(artifact['prompts'])),
                'policy_norm': summary([norm(pp) for pp, _, _ in rows]),
                'ref_norm': summary([norm(qq) for _, qq, _ in rows]),
                'cosine': summary(cosine_values),
                'negative_cosine_count': sum(value is not None and value < 0 for value in cosine_values),
                'abs_cosine_sketch_error': summary(sketch_errors),
                'by_coefficient': [
                    {'coefficient': c,
                     'weighted_reference_norm': summary([c * norm(qq) for _, qq, _ in rows]),
                     'weighted_reference_policy_ratio': summary([
                         c * norm(qq) / norm(pp) if pp > 0 else None for pp, qq, _ in rows]),
                     'policy_first_order_reversal_count': sum(pp + c * pq < 0 for pp, _, pq in rows),
                     'reference_first_order_descent_count': sum(pq + c * qq > 0 for _, qq, pq in rows),
                     'combined_norm': summary([norm(pp + 2 * c * pq + c * c * qq) for pp, qq, pq in rows]),
                     'post_clip_combined_norm': summary([
                         min(1.0, norm(pp + 2 * c * pq + c * c * qq)) for pp, qq, pq in rows])}
                    for c in coefficients],
            }
    return {'scope': 'X08 per-clip timestep-averaged components; groups of four fixed consecutive draws within each prompt. Exact Gram does not identify individual timestep vectors or AdamW displacement.', 'states': out}


def toy(device, dtype):
    import torch

    gen = torch.Generator().manual_seed(4207)
    sample = lambda *size: torch.randn(*size, generator=gen, dtype=torch.float64).to(device, dtype)
    design, cur, old, ref = sample(9, 5), sample(5), sample(5), sample(5)
    target, epsilon, first_moment, second_moment = sample(9), sample(9), sample(5), sample(5).square() + 0.1
    t = torch.linspace(0.1, 0.9, 9, device=device, dtype=dtype)
    xt, reward = (1 - t) * target + t * epsilon, torch.linspace(0.1, 0.9, 9, device=device, dtype=dtype)
    old_velocity, reference = design @ old, design @ ref
    reference_before = reference.clone()

    def errors(parameter):
        velocity = design @ parameter
        return xt - t * velocity - target, xt - t * (2 * old_velocity - velocity) - target

    # A frozen denominator is necessary for a central difference of the autodiff surrogate.
    den = tuple(error.abs().mean().clamp_min(1e-5).detach() for error in errors(cur))

    def loss(parameter, coefficient):
        positive, negative = errors(parameter)
        policy = 5.0 * (reward * positive.square() / den[0] + (1 - reward) * negative.square() / den[1]).mean()
        return policy + coefficient * (design @ parameter - reference).square().mean()

    output = []
    for coefficient in REFERENCE_COEFFICIENTS:
        parameter = torch.nn.Parameter(cur.clone())
        optimizer = torch.optim.AdamW([parameter], lr=4e-5, weight_decay=0.01, fused=False, foreach=False)
        optimizer.state[parameter] = {'step': torch.tensor(11.), 'exp_avg': first_moment.clone(),
                                      'exp_avg_sq': second_moment.clone()}
        loss(parameter, coefficient).backward()
        gradient = parameter.grad.detach().clone()
        fd_error = None
        if dtype == torch.float64:
            basis = torch.eye(5, device=device, dtype=dtype) * 1e-5
            fd = torch.stack([(loss(cur + b, coefficient) - loss(cur - b, coefficient)) / (2e-5) for b in basis])
            fd_error = float((torch.linalg.norm(gradient - fd) / torch.linalg.norm(gradient)).item())
            if fd_error > 1e-8:
                raise RuntimeError(f'Finite difference does not match coefficient={coefficient}: {fd_error}')
        torch.nn.utils.clip_grad_norm_([parameter], 1.0)
        optimizer.step()
        displacement = parameter.detach() - cur
        output.append({'coefficient': coefficient, 'fd_relative_l2': fd_error,
                       'gradient': gradient.cpu().tolist(), 'displacement': displacement.cpu().tolist()})
    if not torch.equal(reference_before, reference) or reference.requires_grad or old_velocity.requires_grad:
        raise RuntimeError('Reference or old policy changed')
    if output[0]['displacement'] == output[-1]['displacement']:
        raise RuntimeError('Toy did not detect any change in the actual AdamW update')
    return output


def toy_audit(cuda):
    import torch

    torch.set_num_threads(2)
    output = {'cpu_fp64': toy('cpu', torch.float64)}
    if cuda:
        cpu, gpu = toy('cpu', torch.float32), toy('cuda', torch.float32)
        metrics = []
        for left, right in zip(cpu, gpu, strict=True):
            for term in ('gradient', 'displacement'):
                p, q = np.asarray(left[term]), np.asarray(right[term])
                error = float(np.linalg.norm(p - q) / np.linalg.norm(p))
                alignment = cosine(float(p @ q), float(p @ p), float(q @ q))
                metrics.append({'coefficient': left['coefficient'], 'term': term,
                                'relative_l2': error, 'cosine': alignment})
                if error > 1e-3 or alignment is None or alignment < 0.999:
                    raise RuntimeError(f'Toy CPU/CUDA parity mismatch: {metrics[-1]}')
        output['cpu_cuda_fp32'] = metrics
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gram', type=Path)
    parser.add_argument('--toy', action='store_true')
    parser.add_argument('--cuda', action='store_true', help='Use only after acquiring the GPU lock')
    args = parser.parse_args()
    if not (args.gram or args.toy) or (args.cuda and not args.toy):
        parser.error('Choose --gram and/or --toy; --cuda only applies to --toy')
    result = {}
    if args.gram:
        result['gram'] = run_gram(args.gram)
    if args.toy:
        result['toy'] = toy_audit(args.cuda)
    print(json.dumps(result, indent=2, allow_nan=False))
