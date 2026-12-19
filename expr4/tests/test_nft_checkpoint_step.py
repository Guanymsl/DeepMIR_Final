import json
import shutil

import pytest
import torch

import test_ext_train_helpers as H

pytestmark = pytest.mark.skipif(not H.READY, reason='GCCA project not found')

import common as C
import reward as R
from ext import nft_checkpoint_step as B3
from ext import run_ext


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


def test_replay_rejects_missing_saved_moments(tmp_path, monkeypatch):
    (tmp_path / 'cache').mkdir()
    cfg, policy = H.formal_tree(tmp_path / 'cache', monkeypatch, tmp_path / 'tree')
    checkpoint = C.run_dir(cfg, 'diffusion_nft') / 'checkpoints/round_003/state.pt'
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert len(state['optimizer']['state']) > 0
    next(iter(state['optimizer']['state'].values())).pop('exp_avg')
    with pytest.raises(ValueError, match='AdamW moment'):
        B3.optimizer_for(policy, state)
