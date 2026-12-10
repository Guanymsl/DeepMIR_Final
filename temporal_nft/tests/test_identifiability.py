import torch
from tnft.credit import credit_weights


def test_legacy_direct_equals_double_for_equal_valid_bins():
    r=torch.randn(4,30,generator=torch.Generator().manual_seed(5))
    a,_=credit_weights(r,method='direct')
    b,_=credit_weights(r,method='double_centered')
    assert torch.allclose(a,b,atol=2e-7,rtol=0)


def test_uncentered_addition_is_a_distinct_baseline():
    r=torch.randn(4,30,generator=torch.Generator().manual_seed(5))
    a,_=credit_weights(r,method='direct_additive')
    b,_=credit_weights(r,method='double_centered')
    assert not torch.allclose(a,b,atol=1e-3,rtol=0)
    zero,d=credit_weights(r,method='direct_additive',strength=0)
    assert torch.allclose(zero,d['global_weight'][:,None].expand_as(zero),atol=1e-7,rtol=0)
