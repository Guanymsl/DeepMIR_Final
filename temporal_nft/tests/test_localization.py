import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from localization import CONTROLS, KINDS, SR, alter, detection


def test_variants_preserve_unmodified_audio():
    wave=np.random.default_rng(9).uniform(-.5,.5,(2,30*SR)).astype("float32")
    for kind in KINDS+CONTROLS:
        out=alter(wave,kind,10.,.5,2,np.random.default_rng(17))
        assert out.shape==wave.shape
        assert np.isfinite(out).all()
        assert np.array_equal(out[:,:10*SR],wave[:,:10*SR])
        assert np.array_equal(out[:,int(10.5*SR):],wave[:,int(10.5*SR):])
        assert np.array_equal(out,wave)==(kind=="sham")


def test_detection_has_known_hit_and_fractional_bin_contrast():
    drop=np.zeros(30)
    drop[6:8]=1.
    stats=detection(drop,6.4,1.4)
    assert stats["hit_at_1"] and stats["hit_at_3"] and stats["auroc"]==1.
    assert stats["inside_drop"]==1. and stats["outside_drop"]==0.
    assert stats["overlap_iou"]==1.
