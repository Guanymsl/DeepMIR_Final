import numpy as np
import pytest

from ext import matched_filter_probe as A1
from ext import run_ext
from ext.phase2_reward_audit import closest_pairs, maximum_coverage_pairs, support_coverage


def test_level_controls_are_separate_from_filter():
    t = np.arange(A1.RATE * 10) / A1.RATE
    base = 0.1 * np.sin(2 * np.pi * 700 * t) + 0.13 * np.sin(2 * np.pi * 5700 * t)
    x = np.stack([base, base * 0.8])
    controls = A1.controls(x)
    assert tuple(controls) == A1.CONDITIONS
    checks = A1.verify_controls(controls)
    assert checks['null_max_wave_delta'] < 1e-12
    assert abs(checks['restored_rms_gap_db']) < 1e-10
    assert abs(checks['raw_vs_gain_rms_gap_db']) < 1e-10
    assert abs(checks['restored_loudness_gap_lu']) < 0.01
    assert np.linalg.norm(controls['gain_only'] - controls['lp4k_raw']) > 10
    assert np.linalg.norm(controls['identity'] - controls['lp4k_rms']) > 10
    assert abs(float(np.abs(np.fft.rfft(controls['lp4k_rms'][0]))[57000])) < 1e-6


def test_locked_probe_and_matching_coverage():
    document = run_ext.load_experiment('P2_A1_matched_lpf')
    assert document['controller']['after'] == ['X00_devset', 'X05_m3probe']
    assert document['expected']['probe_clips'] == 2 * document['n_prompts'] * len(A1.CONDITIONS)
    assert A1.canonical(np.zeros((2, 441000)), 44100).shape == (2, 480000)
    with pytest.raises(ValueError, match='silent'):
        A1.controls(np.zeros((2, 480000)))
    left, right = [[{'m3': v} for v in x] for x in ([0.0, 0.20], [0.18, 0.35])]
    assert len(closest_pairs(left, right, 0.19)) == 1
    assert len(maximum_coverage_pairs(left, right, 0.19)) == 2
    assert support_coverage([(left, right)]) == {'overlap_prompts': 1, 'scores_in_shared_interval': [1, 1],
                                                 'all_scores': [2, 2]}
