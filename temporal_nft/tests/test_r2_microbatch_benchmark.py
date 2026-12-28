"""Independent scalar oracle for the benchmark kernel, using the actual NFT loss."""

from contextlib import contextmanager
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_r2_microbatch import Song, passes, train_round, vector_error
from tnft.objective import nft_loss


class ToyGenerator:
    def __init__(self, rng):
        rand = lambda: torch.randn(4, 4, generator=rng, dtype=torch.float64)
        self.current = torch.nn.Parameter(rand())
        self.lora_params = [self.current]
        self.old_state, self.reference_state = rand(), rand()
        self.active = self.current

    @contextmanager
    def use_state(self, state):
        previous, self.active = self.active, state
        try:
            yield
        finally:
            self.active = previous

    def velocity(self, x, t, cond):
        return (x+cond["ctx"]*t[:, None, None]).double() @ self.active

    @torch.no_grad()
    def update_old(self, step, mode):
        assert (step, mode) == (7, 2)
        self.old_state = self.old_state.mul(.3).add(self.current, alpha=.7)
        return .3


def scalar_oracle(gen, opt, songs, cfg):
    total = sum(len(s.timesteps) for s in songs)
    losses = []
    for song in songs:
        for ts, seed in zip(song.timesteps, song.noise_seeds):
            t = torch.tensor([ts])
            x0 = song.clean
            noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(seed))
            xt = (1-t[:, None, None])*x0 + t[:, None, None]*noise
            v = (xt+song.cond["ctx"]*t[:, None, None]).double()
            loss, _ = nft_loss(v @ gen.current, v @ gen.old_state, v @ gen.reference_state, x0, xt,
                               t, song.weights, beta=.7, adv_clip=5., reference_coefficient=.003,
                               frame_valid=song.mask)
            losses.append(loss.detach())
            (loss / total).backward()
    raw_grad = gen.current.grad.detach().clone()
    torch.nn.utils.clip_grad_norm_(gen.lora_params, cfg["max_grad_norm"])
    opt.step()
    gen.update_old(7, 2)
    return torch.stack(losses).mean(), raw_grad


def test_ragged_real_benchmark_kernel_matches_independent_scalar_oracle():
    rng = torch.Generator().manual_seed(3)
    songs = []
    for n in (3, 5):
        raw = torch.randn(1, 7, 4, generator=rng)
        songs.append(Song(raw, {"ctx": raw/3}, torch.rand(1, 7, generator=rng),
                          torch.tensor([[True, True, True, True, True, True, n == 3]]),
                          tuple((i+1)/7 for i in range(n)), tuple(range(101, 101+n))))
    cfg = dict(nft_beta=.7, adv_clip=5., reference_coefficient=.003, max_grad_norm=.03, old_decay_type=2)
    ref = ToyGenerator(torch.Generator().manual_seed(90))
    ref_opt = torch.optim.AdamW(ref.lora_params, lr=.001)
    rng_before = torch.random.get_rng_state()
    loss, gradient = scalar_oracle(ref, ref_opt, songs, cfg)
    for batch in (1, 2, 4, 8):
        gen = ToyGenerator(torch.Generator().manual_seed(90))
        opt = torch.optim.AdamW(gen.lora_params, lr=.001)
        row, raw = train_round(gen, cfg, opt, songs, batch, 7, device="cpu", capture_gradient=True)
        assert row["terms"] == 8
        assert int(opt.state[gen.current]["step"]) == 1
        assert abs(row["loss"]-float(loss)) < 1e-11
        torch.testing.assert_close(raw.reshape_as(gradient), gradient, rtol=1e-10, atol=1e-11)
        torch.testing.assert_close(gen.current, ref.current, rtol=1e-10, atol=1e-11)
        torch.testing.assert_close(gen.old_state, ref.old_state, rtol=1e-10, atol=1e-11)
        assert torch.equal(torch.random.get_rng_state(), rng_before)


def test_benchmark_gate_rejects_undefined_gradient_and_wrong_direction():
    good = vector_error(torch.tensor([1., 2.]), torch.tensor([1., 2.]))
    for subject, accepted in ((good, True), (vector_error(torch.zeros(2), torch.zeros(2)), False),
                              (vector_error(torch.tensor([-1., -2.]), torch.tensor([1., 2.])), False)):
        assert passes(dict(relative_loss=0., absolute_reference_delta=0., gradient=subject,
                           displacement=good)) is accepted
