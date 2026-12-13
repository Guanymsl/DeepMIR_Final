import torch
from tnft.reward import AIMEAdapter,SyntheticRMSAdapter


def test_batch_true_length_masks_without_padding_labels():
    class Scorer:
        def score_audio(self,w,sr):
            n=int(__import__('math').ceil(w.shape[-1]/sr))
            return torch.arange(n).float(),0.,torch.ones(n,dtype=torch.bool)
    adapter=AIMEAdapter(scorer=Scorer())
    out=adapter(torch.zeros(2,2,3000),100,valid_lengths=[3000,730])
    assert out.values.shape==(2,30)
    assert out.mask[0].all() and out.mask[1].sum()==8 and not out.mask[1,8:].any()
    assert torch.allclose(out.durations,torch.tensor([30.,7.3]))


def test_synthetic_alternating_rms_target():
    sr=100
    target=torch.tensor([.12 if k%2==0 else .025 for k in range(30)])
    audio=target.repeat_interleave(sr)[None,None].expand(4,1,-1)
    result=SyntheticRMSAdapter()(audio,sr)
    assert result.values.shape==(4,30) and result.mask.all()
    assert result.values.abs().max()<1e-10
