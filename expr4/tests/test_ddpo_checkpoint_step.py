"""DDPO B3 (ext/ddpo_checkpoint_step.py), CPU: fake policy + mock reward, plus pure-torch AdamW checks. Formal-run
target (ext/<ID>/runs/ddpo, T.code_record()), extension-run target (ext/<ID>/run, ext_code_record()), the NFT bank
target, trainer-digest / replay-file guards, and the GPU YAMLs. NOT results."""
import json
import math
import re
import shutil
import types

import pytest
import torch
import yaml

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason='GCCA project not found')

import common as C  # noqa: E402
import reward as R  # noqa: E402
from ext import ddpo_checkpoint_step as DB  # noqa: E402
from ext import nft_checkpoint_step as B3  # noqa: E402
from ext import run_ext  # noqa: E402

GRID = [4, 17, 31, 43]


def _no_reward(*a, **k):
    raise AssertionError('a provenance guard must fail before any rollout or M3 scoring')


def _digest(run_dir, rnd=0):
    state = torch.load(run_dir / 'checkpoints' / f'round_{rnd:03d}' / 'state.pt', map_location='cpu', weights_only=False)
    return DB.record_digest(state['code_sha256'])


def _exp(method='ddpo', inputs=('on_policy', 'bank'), rounds=(0, 3), n_prompts=1, replay=1, **target):
    exp = {'id': 'TEST_DB3', 'type': 'ddpo_checkpoint_step', 'target_method': method, 'inputs': list(inputs),
           'n_prompts': n_prompts, 'replay_prompts': replay, 'rounds': list(rounds), 'grid_indices': GRID,
           'linearity_tolerance': 0.05, **target}
    exp['expected'] = DB.expected_counts(exp, method, tuple(inputs))
    return exp


def _formal_target(tmp_path, monkeypatch, method='ddpo', rid='R04_ddpo_rep5090'):
    import algorithms.policy as P
    (tmp_path / 'cache').mkdir()
    cfg, policy = H.formal_tree(tmp_path / 'cache', monkeypatch, tmp_path / 'tree')
    run_dir = C.path(cfg, 'ext', rid, 'runs', method)
    shutil.copytree(C.run_dir(cfg, method), run_dir)
    monkeypatch.setattr(P, 'build_policy', lambda _: policy)
    return cfg, policy, run_dir


def _trained_extension_run(cfg, policy, run_id):
    """As tests/test_nft_checkpoint_step.py: train run_id (its YAML overrides, mini config) and add the `result` block
    run_ext writes into ext/<ID>/STATUS.json."""
    from ext import train_variant as TV
    spec = run_ext.load_experiment(run_id)
    exp = {k: v for k, v in spec.items() if k not in ('expected', 'controller')}
    out = C.path(cfg, 'ext', run_id)
    res = TV.run(cfg, exp, out, policy=policy, reward=R.MockReward(), evd_fn=H.EvdStub())
    assert res['state'] == 'PASS', res['failed']
    status = C.read_json(out / 'STATUS.json')
    status['result'] = res['extra']
    C.write_json(out / 'STATUS.json', status)
    return out / 'run', res['extra']


# ---------------------------------------------------------------------------------------------------- AdamW (pure torch)
def _toy(seed=0, n=3):
    g = torch.Generator().manual_seed(seed)
    params = [torch.nn.Parameter(torch.randn(4, 5, generator=g) * 0.1) for _ in range(n)]
    return types.SimpleNamespace(lora_params=params), g


def _flat(ts):
    return torch.cat([t.detach().flatten().double() for t in ts])


@pytest.mark.parametrize('history', [0, 3])
@pytest.mark.parametrize('wd', [0.0, 0.01])
def test_adamw_decomposition_matches_torch_step(history, wd):
    pol, g = _toy()
    opt = torch.optim.AdamW(pol.lora_params, lr=6e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd)
    for _ in range(history):                                           # real moments, step count = history
        for p in pol.lora_params:
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()
    snap = DB.adam_snapshot(opt, pol)
    assert snap['step'] == history and snap['weight_decay'] == wd
    grad = torch.randn(sum(p.numel() for p in pol.lora_params), generator=g, dtype=torch.float32)
    start = _flat(pol.lora_params)
    rec, analytic = DB.adamw_parts(snap, grad, split={'a': 0.25 * grad, 'b': 0.75 * grad})
    off = 0
    for p in pol.lora_params:
        p.grad = grad[off:off + p.numel()].view_as(p).clone()
        off += p.numel()
    opt.step()
    actual = _flat(pol.lora_params) - start
    assert float((analytic - actual).norm()) / float(actual.norm()) < 1e-4       # fp32 rounding of p0 + d
    assert rec['step'] == history + 1
    if history == 0:
        assert rec['norms']['history'] == 0.0                           # no moments yet
        assert rec['fresh_moments']['vs_actual']['cosine'] == pytest.approx(1.0, abs=1e-9)
    else:
        assert rec['norms']['history'] > 0.0
    assert (rec['norms']['weight_decay'] > 0) == (wd > 0)
    assert rec['gradient_split']['a'] / rec['gradient_split']['b'] == pytest.approx(1 / 3)
    assert rec['gradient_split_cosine'] == pytest.approx(1.0)


def test_fresh_moment_counterfactual_is_a_new_adamw_step():
    pol, g = _toy(1)
    opt = torch.optim.AdamW(pol.lora_params, lr=1e-3, weight_decay=0.01)
    for _ in range(2):
        for p in pol.lora_params:
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()
    snap = DB.adam_snapshot(opt, pol)
    grad = torch.randn(sum(p.numel() for p in pol.lora_params), generator=g)
    rec, _ = DB.adamw_parts(snap, grad)
    fresh_pol = types.SimpleNamespace(lora_params=[torch.nn.Parameter(p.detach().clone()) for p in pol.lora_params])
    fresh = torch.optim.AdamW(fresh_pol.lora_params, lr=1e-3, weight_decay=0.01)
    start = _flat(fresh_pol.lora_params)
    off = 0
    for p in fresh_pol.lora_params:
        p.grad = grad[off:off + p.numel()].view_as(p).clone()
        off += p.numel()
    fresh.step()
    assert rec['fresh_moments']['norm'] == pytest.approx(float((_flat(fresh_pol.lora_params) - start).norm()), rel=1e-5)


def test_clip_scale_matches_torch():
    pol, g = _toy(2)
    for p in pol.lora_params:
        p.grad = torch.randn(p.shape, generator=g) * 3
    raw = _flat(p.grad for p in pol.lora_params)
    torch.nn.utils.clip_grad_norm_(pol.lora_params, 1.0)
    post = _flat(p.grad for p in pol.lora_params)
    assert float((raw * DB.clip_scale(float(raw.norm()), 1.0) - post).norm()) < 1e-6


# ---------------------------------------------------------------------------------------------------- provenance rules
def test_code_rule_and_digest():
    runtime = {'expr4/train.py': 'a' * 64, 'expr4/algorithms/ddpo.py': 'c9ab36cb7906a9aafd9e79743a4a20b948b6b5e7969a2e841b757ab92172ddff',
               'expr4/algorithms/diffusion_nft.py': 'n' * 64, 'expr4/common.py': 'c' * 64}
    assert DB.record_digest(runtime) == C.sha256_text(C.canonical(runtime).decode())   # = write_ext_status hashing
    same = DB.code_rule(runtime, DB.record_digest(runtime), 'ddpo')
    assert same(runtime) == []
    formal = dict(runtime, **{'expr4/algorithms/ddpo.py': '30b1e52edac386a31cceb0a1e7b034c377a8eefbccd52311f1cc8feae429fae6',
                              'expr4/train.py': 'b' * 64, 'expr4/algorithms/diffusion_nft.py': 'm' * 64})
    assert DB.code_rule(runtime, DB.record_digest(formal), 'ddpo')(formal) == []        # reviewed-equivalent + orchestration
    diff = DB.code_differences(formal, runtime, 'ddpo')
    assert {k: v['class'] for k, v in diff.items()} == {'expr4/algorithms/ddpo.py': 'reviewed_equivalent',
                                                        'expr4/train.py': 'orchestration',
                                                        'expr4/algorithms/diffusion_nft.py': 'other_method'}
    # for an NFT target the NFT update is a replay file and DDPO's the other method
    assert DB.code_rule(runtime, DB.record_digest(formal), 'diffusion_nft')(formal) == [
        'replay file expr4/algorithms/diffusion_nft.py differs from the runtime']
    bad = dict(runtime, **{'expr4/common.py': 'd' * 64})
    assert any('replay file expr4/common.py' in x for x in same(bad))
    assert any('trainer digest' in x for x in same(bad))
    assert any('file set' in x for x in same(dict(runtime, extra='e' * 64)))
    assert same(None) == ['the checkpoint has no code record']


# ---------------------------------------------------------------------------------------------------- round trips
def test_formal_ddpo_round_trip(tmp_path, monkeypatch):
    cfg, policy, run_dir = _formal_target(tmp_path, monkeypatch)
    monkeypatch.setattr(R, 'build_reward', lambda *a, **k: R.MockReward())
    before = H.snapshot(run_dir)
    exp = _exp(formal_run_dir='ext/R04_ddpo_rep5090/runs/ddpo', trainer_code_sha256=_digest(run_dir))
    out = tmp_path / 'out'
    report = DB.run(cfg, exp, out)
    assert report['failed'] == [] and report['counts'] == report['expected']
    assert H.snapshot(run_dir) == before                                        # read-only on the training run
    data = json.loads((out / 'ddpo_checkpoint_step.json').read_text())
    assert data['method'] == 'ddpo' and data['formal_coefficient'] == 0.04
    assert data['coefficients'] == list(DB.DDPO_COEFFICIENTS)
    assert data['target']['code_record'] == 'train.code_record' and data['target']['code_differences'] == {}
    assert 'OFF-POLICY' in data['labels']['bank'] and 'on-policy' in data['labels']['on_policy']
    ck0, ck3 = data['checkpoints']['0'], data['checkpoints']['3']
    assert ck0['on_policy']['reused_bank_at_round0'] is True and ck3['on_policy']['reused_bank_at_round0'] is False
    assert ck0['on_policy']['cohort_sha256'] == ck0['bank']['cohort_sha256'] != ck3['on_policy']['cohort_sha256']
    assert ck0['lora_distance_to_reference'] == 0.0 < ck3['lora_distance_to_reference']
    # round 0: current == reference, so the KL / MSE terms and their gradients vanish exactly
    p0 = ck0['on_policy']['prompts'][0]
    assert p0['pooled']['right_norm'] == 0.0 and p0['pooled']['left_norm'] > 0.0
    p3 = ck3['on_policy']['prompts'][0]
    assert p3['pooled']['right_norm'] > 0.0
    assert set(p3['by_timestep']) == {str(j) for j in GRID}
    for j, rec in p3['by_timestep'].items():                                     # KL_j = kappa_j MSE_j on SDE states
        assert all(abs(x - 1) < 1e-3 for x in rec['kl_over_kappa_mse'])
        assert rec['kl_vs_mse_sde']['cosine'] == pytest.approx(1.0, abs=1e-4)
        assert rec['kl_norm_over_kappa_mse_norm'] == pytest.approx(1.0, rel=1e-3)
        assert rec['kappa'] == pytest.approx(data['grid'][j]['alpha'] ** 2 / (2 * data['grid'][j]['sigma'] ** 2))
    assert p3['ppo_clip_fraction'] == 0.0                                        # one inner epoch: ratio 1
    reps = {r['coefficient']: r for r in p3['replays']}
    assert list(reps) == list(DB.DDPO_COEFFICIENTS) and {r['kind'] for r in reps.values()} == {'real ddpo_update'}
    assert reps[0.0]['difference_norm_vs_zero'] == 0.0                            # beta = 0: no regularizer share
    assert reps[0.0]['adamw']['gradient_split']['regularizer'] == 0.0
    assert reps[0.04]['difference_norm_vs_zero'] > 0.0
    assert {r['optimizer_step'] for r in reps.values()} == {4}
    assert all(r['reconstruction_error'] < 1e-4 and r['pre_clip_norm_error'] < 1e-4 for r in reps.values())
    assert all(r['gated'] for r in reps.values()) and data['gated_replays'] == 2 * len(DB.DDPO_COEFFICIENTS)
    assert all(r['adamw']['analytic_rel_error'] < 1e-4 for r in reps.values())   # analytic AdamW == real step
    assert p3['manual_check']['rel_error_vs_real'] < 1e-4                         # manual true-moment step == real
    b3 = ck3['bank']['prompts'][0]
    assert {r['kind'] for r in b3['replays']} == {'manual AdamW step on the off-policy bank gradient (true moments)'}
    assert not any(r['gated'] for r in b3['replays'])                             # tautological: not part of PASS
    assert b3['rollout_ratio_outside_clip_fraction'] >= 0.0 and 'pooled_kl_vs_msefwd' in b3
    assert all('msefwd_norm' in rec for rec in b3['by_timestep'].values())
    assert data['max_linearity_error'] < 1e-4 and data['bank']['prompts'] == [b['sample_id'] for b in ck0['bank']['prompts']]


def test_extension_ddpo_round_trip(tmp_path, monkeypatch):
    import algorithms.policy as P
    from ext import train_variant as TV
    (tmp_path / 'cache').mkdir()
    cfg, policy = H.formal_tree(tmp_path / 'cache', monkeypatch, tmp_path / 'tree')
    run_dir, extra = _trained_extension_run(cfg, policy, 'T01')
    before = H.snapshot(run_dir)
    monkeypatch.setattr(P, 'build_policy', lambda _: policy)
    monkeypatch.setattr(R, 'build_reward', lambda *a, **k: R.MockReward())
    exp = _exp(run='T01', run_overrides={'seed': 43}, trainer_code_sha256=_digest(run_dir))
    assert exp['trainer_code_sha256'] == DB.record_digest(TV.ext_code_record())
    out = tmp_path / 'out'
    report = DB.run(cfg, exp, out)
    assert report['failed'] == [] and report['counts'] == report['expected']
    assert H.snapshot(run_dir) == before
    data = json.loads((out / 'ddpo_checkpoint_step.json').read_text())
    t = data['target']
    assert t['run'] == 'T01' and t['run_dir'] == 'ext/T01/run' and t['lora_init_seed'] == 43
    assert t['train_fingerprint'] == extra['train_fingerprint'] != extra['formal_train_fingerprint']
    assert t['code_record'] == 'train_variant.ext_code_record'
    assert data['checkpoints']['3']['on_policy']['prompts'][0]['manual_check']['rel_error_vs_real'] < 1e-4
    # the wrong method / overrides never reach a rollout
    monkeypatch.setattr(R, 'build_reward', _no_reward)
    with pytest.raises(ValueError, match='exactly these overrides'):
        DB.run(cfg, _exp(run='T01', run_overrides={'seed': 44}, trainer_code_sha256=exp['trainer_code_sha256']), out)
    with pytest.raises(ValueError, match='exactly these overrides'):
        DB.run(cfg, _exp(method='diffusion_nft', inputs=('bank',), run='T01', run_overrides={'seed': 43},
                         trainer_code_sha256=exp['trainer_code_sha256']), out)
    # an orchestration-file change (train_variant.py) is accepted and listed; a replay-file change is refused
    real = TV.ext_code_record()
    monkeypatch.setattr(R, 'build_reward', lambda *a, **k: R.MockReward())
    monkeypatch.setattr(TV, 'ext_code_record', lambda: dict(real, **{'expr4/ext/train_variant.py': '0' * 64}))
    out2 = tmp_path / 'out2'
    small = _exp(inputs=('on_policy',), rounds=(0,), run='T01', run_overrides={'seed': 43},
                 trainer_code_sha256=exp['trainer_code_sha256'])
    assert DB.run(cfg, small, out2)['failed'] == []
    diff = json.loads((out2 / 'ddpo_checkpoint_step.json').read_text())['target']['code_differences']
    assert diff == {'expr4/ext/train_variant.py': {'checkpoint': real['expr4/ext/train_variant.py'], 'runtime': '0' * 64,
                                                   'class': 'orchestration'}}
    monkeypatch.setattr(R, 'build_reward', _no_reward)
    monkeypatch.setattr(TV, 'ext_code_record', lambda: dict(real, **{'expr4/algorithms/policy.py': '0' * 64}))
    with pytest.raises(ValueError, match='code_sha256.*replay file expr4/algorithms/policy.py'):
        DB.run(cfg, small, out2)


def test_formal_target_guards(tmp_path, monkeypatch):
    import train as T
    cfg, policy, run_dir = _formal_target(tmp_path, monkeypatch)
    monkeypatch.setattr(R, 'build_reward', _no_reward)
    out = tmp_path / 'out'
    good = _exp(formal_run_dir='ext/R04_ddpo_rep5090/runs/ddpo', trainer_code_sha256=_digest(run_dir))
    with pytest.raises(ValueError, match='code_sha256.*trainer digest'):
        DB.run(cfg, dict(good, trainer_code_sha256='0' * 64), out)
    with pytest.raises(ValueError, match='trainer_code_sha256 must pin'):
        DB.run(cfg, dict(good, trainer_code_sha256='abc'), out)
    with pytest.raises(ValueError, match='Exactly one'):
        DB.run(cfg, dict(good, run='T01', run_overrides={'seed': 43}), out)
    with pytest.raises(ValueError, match='formal_run_dir must be'):
        DB.run(cfg, dict(good, formal_run_dir='ext/R04_ddpo_rep5090/runs/diffusion_nft'), out)
    with pytest.raises(ValueError, match='formal_run_dir must be'):
        DB.run(cfg, dict(good, formal_run_dir='../runs/ddpo'), out)
    with pytest.raises(ValueError, match='run_overrides needs run'):
        DB.run(cfg, dict(good, run_overrides={'seed': 43}), out)
    with pytest.raises(ValueError, match='DDPO checkpoints need on_policy'):
        DB.run(cfg, dict(good, inputs=['bank'], expected=DB.expected_counts(good, 'ddpo', ('bank',))), out)
    with pytest.raises(ValueError, match='beyond the plain update'):
        DB.run(cfg, _exp(run='T01', run_overrides={'seed': 43, 'prompt_sampling': 'm3_variance'},
                         trainer_code_sha256='0' * 64), out)
    with pytest.raises(ValueError, match='NFT checkpoints take the bank only'):
        DB.run(cfg, dict(good, target_method='diffusion_nft', formal_run_dir='runs/diffusion_nft'), out)
    with pytest.raises(ValueError, match='YAML expected'):
        DB.run(cfg, dict(good, expected=dict(good['expected'], onpolicy_replays=1)), out)
    with pytest.raises(ValueError, match='Invalid fixed'):
        DB.run(cfg, dict(good, rounds=[3]), out)
    with pytest.raises(ValueError, match='no retry lineage'):
        DB.run(cfg, dict(good, prior_attempt='x'), out)
    with pytest.raises(ValueError, match='full design'):
        DB.run(dict(cfg, ext_run={'mock_rm': True}), good, out)
    real = T.code_record()
    monkeypatch.setattr(T, 'code_record', lambda: dict(real, **{'expr4/reward.py': '0' * 64}))
    with pytest.raises(ValueError, match='replay file expr4/reward.py'):
        DB.run(cfg, good, out)
    monkeypatch.setattr(T, 'code_record', lambda: real)
    state = torch.load(run_dir / 'checkpoints/round_003/state.pt', map_location='cpu', weights_only=False)
    next(iter(state['optimizer']['state'].values())).pop('exp_avg_sq')
    with pytest.raises(ValueError, match='AdamW moment'):
        B3.optimizer_for(policy, state)
    assert not (out / 'ddpo_checkpoint_step.json').exists()


def test_nft_bank_round_trip(tmp_path, monkeypatch):
    cfg, policy, run_dir = _formal_target(tmp_path, monkeypatch, 'diffusion_nft', 'R03_nft_rep5090')
    monkeypatch.setattr(R, 'build_reward', lambda *a, **k: R.MockReward())
    before = H.snapshot(run_dir)
    exp = _exp(method='diffusion_nft', inputs=('bank',), formal_run_dir='ext/R03_nft_rep5090/runs/diffusion_nft',
               trainer_code_sha256=_digest(run_dir))
    out = tmp_path / 'out'
    report = DB.run(cfg, exp, out)
    assert report['failed'] == [] and report['counts'] == report['expected']
    assert report['counts']['onpolicy_replays'] == 0 and report['counts']['bank_replays'] == 12
    assert H.snapshot(run_dir) == before
    data = json.loads((out / 'ddpo_checkpoint_step.json').read_text())
    assert data['formal_coefficient'] == 1e-4 and data['coefficients'] == list(B3.COEFFICIENTS)
    p3 = data['checkpoints']['3']['bank']['prompts'][0]
    assert {r['kind'] for r in p3['replays']} == {'real nft_update on the off-policy bank'}
    assert p3['manual_check']['rel_error_vs_real'] < 1e-4
    assert all(r['reconstruction_error'] < 1e-4 and r['adamw']['analytic_rel_error'] < 1e-4 and r['gated']
               for r in p3['replays'])
    assert data['gated_replays'] == 2 * len(B3.COEFFICIENTS)
    assert p3['pooled']['right_norm'] > 0.0 and p3['pooled_kl_vs_msefwd']['left_norm'] > 0.0
    assert data['checkpoints']['0']['bank']['prompts'][0]['pooled']['right_norm'] == 0.0


def test_bank_is_shared_between_methods(tmp_path, monkeypatch):
    """The same prompts / seeds give the same bank for a DDPO and an NFT target (reference adapter, B = 0)."""
    cfg, policy, ddpo_dir = _formal_target(tmp_path, monkeypatch)
    nft_dir = C.path(cfg, 'ext', 'R03_nft_rep5090', 'runs', 'diffusion_nft')
    shutil.copytree(C.run_dir(cfg, 'diffusion_nft'), nft_dir)
    monkeypatch.setattr(R, 'build_reward', lambda *a, **k: R.MockReward())
    a = DB.run(cfg, _exp(rounds=(0,), formal_run_dir='ext/R04_ddpo_rep5090/runs/ddpo',
                         trainer_code_sha256=_digest(ddpo_dir)), tmp_path / 'a')
    b = DB.run(cfg, _exp(method='diffusion_nft', inputs=('bank',), rounds=(0,),
                         formal_run_dir='ext/R03_nft_rep5090/runs/diffusion_nft', trainer_code_sha256=_digest(nft_dir)),
               tmp_path / 'b')
    assert a['failed'] == b['failed'] == []
    da, db = (json.loads((tmp_path / x / 'ddpo_checkpoint_step.json').read_text())['bank'] for x in 'ab')
    assert da == db


def test_ddpo_b3_module_is_not_part_of_any_training_code_record():
    import train as T
    from ext import train_variant as TV
    for record in (T.code_record(), TV.ext_code_record()):
        assert not any('checkpoint_step' in key for key in record)
    assert 'ext/ddpo_checkpoint_step.py' in run_ext.TRAINER_CODE['ddpo_checkpoint_step']
    assert run_ext.handler('ddpo_checkpoint_step') is DB.run


# ---------------------------------------------------------------------------------------------------- GPU YAMLs
def _yamls():
    return sorted(p.stem for p in run_ext.EXPERIMENTS.glob('P2_B3_*.yaml')
                  if (yaml.safe_load(p.read_text(encoding='utf-8')) or {}).get('type') == 'ddpo_checkpoint_step')


def test_ddpo_b3_yamls():
    ids = _yamls()
    assert len(ids) >= 6
    nft = run_ext.load_experiment('P2_B3_NFT_exact_s42_v2')
    smoke = [i for i in ids if 'smoke' in i]
    assert len(smoke) == 1
    digest = re.compile(r'[0-9a-f]{64}')
    for i in ids:
        exp = run_ext.load_experiment(i)
        text = json.dumps(exp)
        assert len(i) <= 48 and not any(i.endswith(f'_r{k}') for k in range(2, 10)) and 'final_eval' not in text
        assert exp['type'] == 'ddpo_checkpoint_step' and 'prior_attempt' not in exp
        method = exp['target_method']
        inputs = tuple(exp['inputs'])
        assert exp['expected'] == DB.expected_counts(exp, method, inputs)
        assert digest.fullmatch(exp['trainer_code_sha256'])
        assert exp['grid_indices'] == nft['grid_indices'] and exp['linearity_tolerance'] == nft['linearity_tolerance']
        if i not in smoke:
            assert (exp['n_prompts'], exp['replay_prompts']) == (nft['n_prompts'], nft['replay_prompts'])
            assert exp['rounds'] == [0, 50, 100, 200]
        assert inputs == (('on_policy', 'bank') if method == 'ddpo' else ('bank',))
        if 'run' in exp:
            run = yaml.safe_load((run_ext.EXPERIMENTS / f"{exp['run']}.yaml").read_text(encoding='utf-8'))
            assert run['type'] == 'train_variant' and run['overrides'] == exp['run_overrides']
            assert {'ddpo': 'ddpo', 'diffusion_nft': 'diffusion_nft', 'nft': 'diffusion_nft'}[run['method']] == method
            assert set(exp['rounds']) <= set(run['expected']['checkpoints'])
            target = exp['run']
        else:
            assert DB.FORMAL_RUN_DIR.fullmatch(exp['formal_run_dir']).group(1) == method
            target = exp['formal_run_dir'].split('/')[1] if exp['formal_run_dir'].startswith('ext/') else None
        c = exp['controller']
        mx = {0: (600, 100), 1: (1200, 50)}[c['lane']]
        assert 10 <= c['minutes'] <= mx[0] and c['mem_gb'] <= mx[1] and c['cpus'] <= 16
        assert c['minutes'] == math.ceil(3 * exp['minutes_estimate'])
        assert 'ws2_shared_clap' not in c                                   # no CLAP in B3
        assert isinstance(c['after'], list) and 'after_ended' not in c
        if target is not None:
            assert target in c['after']
        if i not in smoke:
            assert smoke[0] in c['after']


# ---------------------------------------------------------------------------------------------------- negative PASS tests
def _small_formal(tmp_path, monkeypatch):
    cfg, policy, run_dir = _formal_target(tmp_path, monkeypatch)
    monkeypatch.setattr(R, 'build_reward', lambda *a, **k: R.MockReward())
    exp = _exp(formal_run_dir='ext/R04_ddpo_rep5090/runs/ddpo', trainer_code_sha256=_digest(run_dir))
    return cfg, exp


def test_replay_guard_fails_the_item(tmp_path, monkeypatch):
    import algorithms.ddpo as AD
    cfg, exp = _small_formal(tmp_path, monkeypatch)

    def guard(*a, **k):
        raise AD.ReplayError('test: rollout parity')
    monkeypatch.setattr(AD, 'ddpo_update', guard)
    report = DB.run(cfg, exp, tmp_path / 'out')
    assert {'ddpo_replay_guard', 'gradient_linearity'} <= set(report['failed'])
    assert report['counts']['onpolicy_replays'] == 0 != report['expected']['onpolicy_replays']
    data = json.loads((tmp_path / 'out' / 'ddpo_checkpoint_step.json').read_text())
    reps = data['checkpoints']['3']['on_policy']['prompts'][0]['replays']
    assert reps[0]['replay_guard'].endswith('rollout parity') and all('skipped' in r for r in reps[1:])
    assert len(reps) == len(DB.DDPO_COEFFICIENTS)


def test_kl_sign_error_fails_the_item(tmp_path, monkeypatch):
    """A wrong g_reg is invisible at beta = .04 (about 1e-3 of the step) but not at beta = 4: all coefficients gate."""
    cfg, exp = _small_formal(tmp_path, monkeypatch)
    real = DB.pooled
    monkeypatch.setattr(DB, 'pooled', lambda parts, key: -real(parts, key) if key == 'kl' else real(parts, key))
    report = DB.run(cfg, exp, tmp_path / 'out')
    assert 'gradient_linearity' in report['failed']


def test_adamw_error_fails_the_item(tmp_path, monkeypatch):
    cfg, exp = _small_formal(tmp_path, monkeypatch)
    real = DB.adamw_parts

    def off(snap, grad, split=None):
        rec, total = real(snap, grad, split)
        return rec, total * 1.01
    monkeypatch.setattr(DB, 'adamw_parts', off)
    report = DB.run(cfg, exp, tmp_path / 'out')
    assert 'adamw_analytic_decomposition' in report['failed']


@pytest.mark.parametrize('policy_scale', [1.0, 2.0])
def test_clipped_replays(tmp_path, monkeypatch, policy_scale):
    """max_grad_norm 1e-4 (set after the provenance checks) puts every replay in the clip branch; a global scale error
    in the decomposition (policy x 2) is then invisible to the direction check and caught by the pre-clip norm check."""
    cfg, exp = _small_formal(tmp_path, monkeypatch)
    held, real_validate, real_grid, real_pooled = {}, DB.validate, DB.grid_constants, DB.pooled

    def validate(e, train, method):
        held['train'] = train
        return real_validate(e, train, method)

    def grid(policy, indices):                       # runs after checked_checkpoint (fingerprints already verified)
        held['train']['max_grad_norm'] = 1e-4
        return real_grid(policy, indices)
    monkeypatch.setattr(DB, 'validate', validate)
    monkeypatch.setattr(DB, 'grid_constants', grid)
    monkeypatch.setattr(DB, 'pooled', lambda parts, key: real_pooled(parts, key) * (policy_scale if key == 'policy' else 1))
    report = DB.run(cfg, exp, tmp_path / 'out')
    data = json.loads((tmp_path / 'out' / 'ddpo_checkpoint_step.json').read_text())
    reps = data['checkpoints']['3']['on_policy']['prompts'][0]['replays']
    assert all(r['clip_scale'] < 0.5 for r in reps)
    if policy_scale == 1.0:
        assert report['failed'] == []
        assert all(r['reconstruction_error'] < 1e-4 and r['pre_clip_norm_error'] < 1e-4 for r in reps)
        assert data['checkpoints']['3']['on_policy']['prompts'][0]['manual_check']['rel_error_vs_real'] < 1e-4
    else:
        assert 'gradient_linearity' in report['failed']
        assert reps[0]['reconstruction_error'] < 1e-2 and reps[0]['pre_clip_norm_error'] > 0.5   # (clip eps 1e-6)
