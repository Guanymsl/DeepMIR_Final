"""R0-body reward aggregation for the pre-registered factorial (rm_robustness §5).

r0_body(rewards, body_bins): per-second rewards [group, T] -> same shape, with every tail bin
(index >= body_bins) replaced by that clip's body mean. Consequences (checked in test_r0_body.py
against the unmodified tnft.credit.credit_weights, standard config: equal bin mass, all bins valid,
normalization "global", mapping "clip"):
  * clip mean of the transformed rewards == body mean  -> A1/A3 use body-only aggregation;
  * double-centred (A6) local credit on tail bins == 0 exactly (up to float rounding), so tail frames
    stay in the NFT loss with the global weight only;
  * body local credit equals double-centring of the body-only rewards rescaled by the same denom.
Formal train.py / credit.py are NOT modified; a launcher would apply this transform to the reward
tensor before calling credit_weights, inside a separately reviewed snapshot.
"""
import torch


def r0_body(rewards: torch.Tensor, body_bins: int = 24) -> torch.Tensor:
    if rewards.ndim != 2 or not 0 < body_bins < rewards.shape[1]:
        raise ValueError("Expected [group, T] with 0 < body_bins < T")
    out = rewards.clone()
    out[:, body_bins:] = rewards[:, :body_bins].mean(-1, keepdim=True)
    return out
