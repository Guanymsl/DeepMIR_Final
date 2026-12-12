"""Replaceable waveform -> temporal reward interface with true-length masks."""
from dataclasses import dataclass
import math
import torch
from .runtime import GCCA


@dataclass
class TemporalRewards:
    values: torch.Tensor       # [B,K], invalid outputs zero
    mask: torch.Tensor         # [B,K] bool
    durations: torch.Tensor    # [B] actual seconds, never padded duration


class AIMEAdapter:
    def __init__(self,cfg=None,scorer=None):
        if scorer is None:
            from gcca.reward_model.scorer import RewardScorer
            scorer=RewardScorer(GCCA/cfg['reward_checkpoint'],expected_sha256=cfg['reward_checkpoint_sha256'])
        self.scorer=scorer

    def one(self,audio,sr):
        r,_,mask=self.scorer.score_audio(audio,sr)
        return r,mask

    @torch.no_grad()
    def __call__(self,audio,sample_rate,valid_lengths=None):
        if audio.ndim!=3 or sample_rate<=0:raise ValueError('Expected audio [B,C,samples] and positive sample rate')
        lengths=[audio.shape[-1]]*len(audio) if valid_lengths is None else list(map(int,valid_lengths))
        if len(lengths)!=len(audio) or any(n<=0 or n>audio.shape[-1] for n in lengths):raise ValueError('Invalid true lengths')
        outputs=[self.one(w[...,:n],sample_rate) for w,n in zip(audio,lengths)]
        K=max(len(r) for r,m in outputs)
        values=torch.zeros(len(audio),K);mask=torch.zeros(len(audio),K,dtype=torch.bool)
        for i,(r,m) in enumerate(outputs):
            values[i,:len(r)]=torch.where(m,r,0);mask[i,:len(r)]=m
        return TemporalRewards(values,mask,torch.tensor(lengths)/sample_rate)


class SyntheticRMSAdapter(AIMEAdapter):
    def __init__(self):pass

    def one(self,audio,sr):
        wave=audio.float().mean(0) if audio.ndim==2 else audio.float()
        duration=wave.shape[-1]/sr
        r=[]
        for k in range(math.ceil(duration-1e-6)):
            seg=wave[int(k*sr):int(min(k+1,duration)*sr)]
            rms=seg.square().mean().sqrt()
            target=.12 if k%2==0 else .025
            r.append(-((rms-target)/.1).square())
        return torch.stack(r),torch.ones(len(r),dtype=torch.bool)


def make_reward(kind,cfg):
    if kind=='aime':return AIMEAdapter(cfg)
    if kind=='synthetic':return SyntheticRMSAdapter()
    raise ValueError(kind)
