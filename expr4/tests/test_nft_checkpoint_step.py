"""B3 one-step NFT checkpoint interventions (ext/nft_checkpoint_step.py), CPU: fake policy + mock reward.
Default R03 target (formal Trainer checkpoints, T.code_record()) and the wave-25j extension-run target (ExtTrainer
checkpoints of ext/<ID>/run, ext_code_record(), the run's overrides / fingerprint / LoRA init seed). NOT results."""
import json
import shutil

import pytest
import torch
import yaml

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason='GCCA project not found')

import common as C  # noqa: E402
import reward as R  # noqa: E402
from ext import nft_checkpoint_step as B3  # noqa: E402
from ext import run_ext  # noqa: E402

XSEED = {'P2_B3_xseed_s43_weak': 'P2_Q4_high_weak_s43_u200', 'P2_B3_xseed_s43_strong': 'P2_Q4_high_strong_s43_u200',
         'P2_B3_xseed_s44_weak': 'P2_Q4_high_weak_s44_u200', 'P2_B3_xseed_s44_strong': 'P2_Q4_high_strong_s44_u200'}
SMALL = {'rounds': [0, 3], 'n_prompts': 1, 'replay_prompts': 1,
         'expected': {'checkpoints': 2, 'prompts_per_checkpoint': 1, 'timesteps_per_clip': 4, 'replays': 12}}


def _no_reward(*a, **k):
    raise AssertionError('a provenance guard must fail before any rollout or M3 scoring')


def _trained_extension_run(cfg, policy, run_id):
    """Train run_id (its YAML overrides, mini config: 3 rounds) through train_variant.run, then add the `result` block
    that run_ext.run_experiment writes into ext/<ID>/STATUS.json (res['extra'] of the handler)."""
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


def _xseed_exp(exp_id, **changes):
    exp = run_ext.load_experiment(exp_id)
    exp.update(SMALL, **changes)
    return exp


def test_checkpoint_replay_round_trip(tmp_path, monkeypatch):
    import algorithms.policy as P

    (tmp_path / 'cache').mkdir()
    cfg, policy = H.formal_tree(tmp_path / 'cache', monkeypatch, tmp_path / 'tree')
    run_dir = C.path(cfg, 'ext', 'R03_nft_rep5090', 'runs', 'diffusion_nft')
    shutil.copytree(C.run_dir(cfg, 'diffusion_nft'), run_dir)
    before = H.snapshot(run_dir)
    monkeypatch.setattr(P, 'build_policy', lambda _: policy)
    monkeypatch.setattr(R, 'build_reward', lambda *a, **k: R.MockReward())
    exp = run_ext.load_experiment('P2_B3_NFT_exact_s42')
    exp.update(rounds=[0, 3], n_prompts=1, replay_prompts=1,
               expected={'checkpoints': 2, 'prompts_per_checkpoint': 1, 'timesteps_per_clip': 4, 'replays': 12})
    out = tmp_path / 'out'
    report = B3.run(cfg, exp, out)
    assert report['failed'] == [] and report['counts'] == report['expected']
    assert H.snapshot(run_dir) == before
    data = json.loads((out / 'checkpoint_step.json').read_text())
    assert data['checkpoints']['0']['prompts'][0]['pooled']['right_norm'] == 0.0
    assert data['checkpoints']['3']['prompts'][0]['pooled']['right_norm'] > 0.0
    assert data['checkpoints']['3']['prompts'][0]['replays'][-1]['difference_norm_vs_zero'] > 0.0
    assert data['max_linearity_error'] < 1e-4
    assert {record['optimizer_step'] for record in data['checkpoints']['3']['prompts'][0]['replays']} == {4}
    assert 'target_run' not in data and data['prior_attempt'] is None          # default path: output unchanged


def test_replay_rejects_missing_saved_moments(tmp_path, monkeypatch):
    (tmp_path / 'cache').mkdir()
    cfg, policy = H.formal_tree(tmp_path / 'cache', monkeypatch, tmp_path / 'tree')
    checkpoint = C.run_dir(cfg, 'diffusion_nft') / 'checkpoints/round_003/state.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert len(state['optimizer']['state']) > 0
    next(iter(state['optimizer']['state'].values())).pop('exp_avg')
    with pytest.raises(ValueError, match='AdamW moment'):
        B3.optimizer_for(policy, state)


@pytest.mark.parametrize('exp_id,coefficient', [('P2_B3_xseed_s43_weak', 1e-4), ('P2_B3_xseed_s43_strong', 1.0)])
def test_extension_run_round_trip(tmp_path, monkeypatch, exp_id, coefficient):
    import algorithms.policy as P

    (tmp_path / 'cache').mkdir()
    cfg, policy = H.formal_tree(tmp_path / 'cache', monkeypatch, tmp_path / 'tree')
    formal_ref = torch.load(C.run_dir(cfg, 'diffusion_nft') / 'checkpoints/round_000/state.pt',
                            weights_only=False)['reference_sha256']
    run_dir, extra = _trained_extension_run(cfg, policy, XSEED[exp_id])
    before = H.snapshot(run_dir)
    monkeypatch.setattr(P, 'build_policy', lambda _: policy)
    monkeypatch.setattr(R, 'build_reward', lambda *a, **k: R.MockReward())
    out = tmp_path / 'out'
    report = B3.run(cfg, _xseed_exp(exp_id), out)
    assert report['failed'] == [] and report['counts'] == report['expected']
    assert H.snapshot(run_dir) == before                                          # read-only on the training run
    data = json.loads((out / 'checkpoint_step.json').read_text())
    target = data['target_run']
    assert target['run'] == XSEED[exp_id] and target['run_dir'] == f'ext/{XSEED[exp_id]}/run'
    assert target['train_fingerprint'] == extra['train_fingerprint'] != extra['formal_train_fingerprint']
    assert target['overrides'] == extra['overrides'] and target['lora_init_seed'] == 43
    assert target['formal_reference_coefficient'] == coefficient
    ck0 = data['checkpoints']['0']
    assert ck0['reference_sha256'] == ck0['current_sha256'] != formal_ref     # salted seed-43 init, B = 0
    assert data['max_linearity_error'] < 1e-4
    assert data['checkpoints']['3']['prompts'][0]['formal_clip_gradient_relative_error'] is not None
    assert data['checkpoints']['3']['prompts'][0]['pooled']['right_norm'] > 0.0


def test_extension_run_guards(tmp_path, monkeypatch):
    import algorithms.policy as P
    import train as T
    from ext import train_variant as TV

    (tmp_path / 'cache').mkdir()
    cfg, policy = H.formal_tree(tmp_path / 'cache', monkeypatch, tmp_path / 'tree')
    run_dir, extra = _trained_extension_run(cfg, policy, 'P2_Q4_high_weak_s43_u200')
    monkeypatch.setattr(P, 'build_policy', lambda _: policy)
    monkeypatch.setattr(R, 'build_reward', _no_reward)
    out = tmp_path / 'out'
    exp_id = 'P2_B3_xseed_s43_weak'
    with pytest.raises(ValueError, match='exactly these overrides'):
        B3.run(cfg, _xseed_exp(exp_id, run_overrides={'seed': 44}), out)
    with pytest.raises(ValueError, match='exactly these overrides'):
        B3.run(cfg, _xseed_exp(exp_id, run='P2_Q4_high_weak_s44_u200'), out)
    with pytest.raises(ValueError, match='run_overrides needs run'):
        B3.run(cfg, _xseed_exp(exp_id, run=None), out)
    with pytest.raises(ValueError, match='no retry lineage'):
        B3.run(cfg, _xseed_exp(exp_id, prior_attempt='P2_B3_NFT_exact_s42'), out)
    status_file = C.path(cfg, 'ext', 'P2_Q4_high_weak_s43_u200', 'STATUS.json')
    good = C.read_json(status_file)
    for key, value in (('state', 'FAIL'), ('mock_rm', True), ('limited', True)):
        C.write_json(status_file, dict(good, **{key: value}))
        with pytest.raises(ValueError, match='no accepted PASS record'):
            B3.run(cfg, _xseed_exp(exp_id), out)
    C.write_json(status_file, dict(good, result=dict(good['result'], train_fingerprint='0' * 64)))
    with pytest.raises(ValueError, match='no accepted PASS record'):
        B3.run(cfg, _xseed_exp(exp_id), out)
    C.write_json(status_file, good)
    # checkpoint code map: the ExtTrainer record, never the formal T.code_record(), and no other runtime
    real = TV.ext_code_record()
    assert set(real) - set(T.code_record()) == {f'expr4/ext/{f}' for f in TV.EXT_CODE}
    monkeypatch.setattr(TV, 'ext_code_record', lambda: dict(real, **{next(iter(real)): '0' * 64}))
    with pytest.raises(ValueError, match='code_sha256'):
        B3.run(cfg, _xseed_exp(exp_id), out)
    monkeypatch.setattr(TV, 'ext_code_record', lambda: real)
    base = TV.formal_base(cfg)
    base['_lock_sha256'] = C.verify_lock(base)['sha256']
    target, rd = B3.extension_target(base, _xseed_exp(exp_id))
    assert rd == run_dir and C.train_fingerprint(target) == extra['train_fingerprint']
    TV.reset_policy(policy, target, int(target['train']['lora']['init_seed']))
    with pytest.raises(ValueError, match='code_sha256'):
        B3.checked_checkpoint(target, run_dir, 0, policy)                    # the default (formal) code record
    B3.checked_checkpoint(target, run_dir, 0, policy, real)                 # the extension record passes
    # LoRA init: resetting with the formal seed instead of the run's seed fails the reference-adapter check
    reset = TV.reset_policy
    monkeypatch.setattr(TV, 'reset_policy', lambda pol, c, seed: reset(pol, base, seed))
    with pytest.raises(ValueError, match='reference_sha256'):
        B3.run(cfg, _xseed_exp(exp_id), out)
    assert not (out / 'checkpoint_step.json').exists()


def test_b3_module_is_not_part_of_any_training_code_record():
    import train as T
    from ext import train_variant as TV
    for record in (T.code_record(), TV.ext_code_record()):
        assert not any('nft_checkpoint_step' in key for key in record)


def test_cross_seed_yamls_reuse_the_s42_design():
    design = ('n_prompts', 'replay_prompts', 'rounds', 'grid_indices', 'linearity_tolerance', 'expected')
    s42 = run_ext.load_experiment('P2_B3_NFT_exact_s42')
    for exp_id, run_id in XSEED.items():
        exp = run_ext.load_experiment(exp_id)
        run = yaml.safe_load((run_ext.EXPERIMENTS / f'{run_id}.yaml').read_text(encoding='utf-8'))
        assert exp['type'] == 'nft_checkpoint_step' and 'prior_attempt' not in exp
        assert {k: exp[k] for k in design} == {k: s42[k] for k in design}
        assert exp['run'] == run_id and exp['run_overrides'] == run['overrides']
        assert run['type'] == 'train_variant' and run['method'] == 'diffusion_nft'
        seed = int(exp_id.split('_s')[1][:2])
        assert run['overrides']['seed'] == seed
        assert run['overrides'].get('nft.reference_coefficient', 1e-4) == (1.0 if exp_id.endswith('strong') else 1e-4)
        c = exp['controller']
        assert (c['lane'], c['mem_gb'], c['cpus']) == (0, 40, 6) and 10 <= c['minutes'] <= 30
        assert c['after'] == [run_id, 'P2_B3_NFT_exact_s42_v2'] and 'after_ended' not in c
