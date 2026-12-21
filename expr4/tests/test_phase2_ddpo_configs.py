from pathlib import Path

import pytest
import yaml

import common as C
from ext import train_variant as TV


@pytest.mark.parametrize('experiment,change,value', [
    ('P2_DDPO_lr3e4', 'learning_rate', 0.0003),
    ('P2_DDPO_kl02', 'kl_beta', 0.02),
])
def test_matched_single_factor(experiment, change, value, tmp_path):
    directory = Path(__file__).resolve().parents[1] / 'ext' / 'experiments'
    document = yaml.safe_load((directory / f'{experiment}.yaml').read_text(encoding='utf-8'))
    cfg = C.load_config(root=tmp_path)
    old = cfg['train']
    variant = TV.apply_overrides(cfg, 'ddpo', document['overrides'], n_train=200)
    updated = variant['train']
    assert document['id'] == experiment and document['method'] == 'ddpo'
    assert document['overrides'] == {change: value}
    assert set(updated['ext']['changed']) == {change}
    assert TV.expected_counts(variant) == document['expected']
    assert variant['seed'] == cfg['seed'] == 42
    for key in ('group_size', 'train_timesteps_per_sample', 'lora', 'acestep', 'optimizer', 'guards'):
        assert old[key] == updated[key]
    assert old['ddpo']['parity'] == updated['ddpo']['parity']
    assert C.train_fingerprint(variant) != C.train_fingerprint(cfg)
    assert document['controller']['after'] == ['XS_smoke_train', 'X00_devset']
