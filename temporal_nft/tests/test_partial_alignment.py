import torch
from tnft.credit import frame_map,frame_mass


def test_partial_last_second():
    w=torch.arange(8.)[None]/8
    mapped,mask=frame_map(w,183,7.3,bin_seconds=1)
    t=(torch.arange(183)+.5)*7.3/183
    expected=w[:,t.long()]
    assert torch.equal(mapped,expected) and mask.all()
    q=frame_mass(8,183,duration=7.3,bin_seconds=1)
    assert q[-1]<q[0]/2
    assert torch.allclose((w*q).sum(-1),mapped.mean(-1))


def test_partial_linear_constant_and_mask():
    w=torch.full((1,8),.3);mask=torch.ones(1,8,dtype=torch.bool);mask[:,-1]=False
    result,valid=frame_map(w,183,7.3,mask=mask,mode='linear',bin_seconds=1)
    assert torch.allclose(result[valid],torch.full_like(result[valid],.3))
    assert not valid[0,-1]
