"""Wave 25s numerics audit (ext/docs/PHASE2_W25S_NUMERICS_PREREG.md): ext/num_refdev_unified.py (refdev_unified),
ext/num_b3_linearity.py (b3_linearity_replay), ext/phase2_quality_gate.py mode b3_numerical, the optional
compute_precision / fp32_numerics of ext/ddpo_checkpoint_step.py and the 4 wave-25s YAMLs. CPU only: pure metric
functions, toy modules, synthetic gate inputs, and (GCCA project needed) the fake policy + mock reward on the mini
formal tree. NOT results."""
import json
import math
import re
import shutil
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
import yaml

import common as C
import test_ext_train_helpers as H
from ext import ddpo_checkpoint_step as DB
from ext import num_b3_linearity as NB
from ext import num_refdev_unified as NR
from ext import phase2_quality_gate as Q
from ext import run_ext as R

EXP = Path(__file__).resolve().parents[1] / 'ext' / 'experiments'
# id -> (type, lane, priority, minutes_estimate or None, controller minutes, after)      (W25S spec table)
NEW = {'P2_NUMA_refdev_unified': ('refdev_unified', 1, 85, 30, 75, []),
       'P2_NUMB_b3lin_replay': ('b3_linearity_replay', 1, 86, 20, 60, []),
       'P2_NUMB_b3lin_gate': ('collect', 1, 87, None, 10, ['P2_NUMB_b3lin_replay']),
       'P2_B3FP32_DDPO_s42_R04': ('ddpo_checkpoint_step', 0, 140, 15, 45, ['P2_NUMB_b3lin_gate'])}
needs_gcca = pytest.mark.skipif(not H.READY, reason='GCCA project not found')
GRID = [4, 17, 31, 43]
FLAGS = {'mock_rm': False, 'limit_prompts': None, 'limit_rounds': None, 'limited': False}


def _load(i):
    return yaml.safe_load((EXP / f'{i}.yaml').read_text(encoding='utf-8'))


def _after(x):
    return math.nextafter(x, math.inf)


def _before(x):
    return math.nextafter(x, -math.inf)


# ---------------------------------------------------------------------------------------------------- YAMLs
def test_new_ids_are_unambiguous():
    ids = {p.stem for p in EXP.glob('*.yaml')}
    order = json.loads((EXP / 'ORDER.json').read_text(encoding='utf-8'))
    prefixes = {x['exp_prefix'] for x in order['items']}
    assert set(NEW) <= ids
    old = (ids - set(NEW)) | prefixes
    for i in NEW:
        assert len(i) <= 48 and not re.search(r'_r[2-9]$', i), i
        clash = sorted(o for o in old if o.startswith(i) or i.startswith(o))
        assert not clash, (i, clash)
    for a in NEW:
        assert not [b for b in NEW if b != a and b.startswith(a)], a


@pytest.mark.parametrize('i', sorted(NEW))
def test_yaml_loads_through_run_ext(i):
    e = R.load_experiment(i)
    typ, lane, priority, estimate, minutes, after = NEW[i]
    assert e['id'] == i and e['type'] == typ and 'final_eval' not in json.dumps(e)
    c = e['controller']
    assert c == {'lane': lane, 'priority': priority, 'minutes': minutes, 'mem_gb': c['mem_gb'], 'cpus': 6,
                 'after': after}
    assert all(isinstance(c[k], int) and not isinstance(c[k], bool) for k in ('lane', 'priority', 'minutes', 'mem_gb'))
    assert c['mem_gb'] == (24 if typ == 'collect' else 40)
    assert all((EXP / f'{a}.yaml').is_file() for a in c['after'])
    assert e.get('minutes_estimate') == estimate


def test_refdev_yaml_is_the_registered_design(tmp_path):
    from ext import train_variant as TV
    e = _load('P2_NUMA_refdev_unified')
    NR.check_keys(e)
    NR.registered(e)
    assert e['expected'] == NR.expected_counts(e) == {'runs': 5, 'checkpoints': 25, 'bank_prompts': 8, 'timesteps': 8,
                                                     'own_sample_checkpoints': 10, 'fp32_checkpoints_attempted': 10}
    full = C.load_config(root=tmp_path)
    formal = C.train_fingerprint(full)
    seeds = {'s42': 42, 's43': 43, 's44': 44}
    for run_id, group in e['runs'].items():                     # each run's own YAML: formal setting, seed only
        own = _load(run_id)
        overrides = dict(own.get('overrides') or {})
        assert own['type'] == 'train_variant' and TV.METHOD_ALIASES[own['method']] == 'diffusion_nft'
        assert set(overrides) <= {'seed'} and int(overrides.get('seed', 42)) == seeds[group]
        cfg = TV.apply_overrides(full, 'diffusion_nft', overrides, n_train=200)
        assert int(cfg['train']['lora']['init_seed']) == seeds[group]
        assert (C.train_fingerprint(cfg) == formal) == (group == 's42')
    assert NR.grid_indices(int(full['train']['acestep']['steps']), 8) == [0, 7, 14, 21, 28, 35, 42, 49]
    with pytest.raises(ValueError, match='registered refdev_unified design'):
        NR.registered(dict(e, timesteps=4))
    with pytest.raises(ValueError, match='unexpected'):
        NR.check_keys(dict(e, extra=1))


def test_b3lin_yaml_is_the_registered_design(tmp_path):
    e = _load('P2_NUMB_b3lin_replay')
    NB.check_keys(e)
    NB.registered(e)
    specs = {i: R.load_experiment(i) for i in NB.TARGETS}
    assert NB.formal_design(e, specs) == (4, 2)
    group = int(C.load_config(root=tmp_path)['train']['group_size'])
    assert e['expected'] == NB.expected_counts(e, group) == {'targets': 2, 'checkpoints': 3, 'cells': 6, 'replays': 36,
                                                             'combined_gradients': 36, 'clip_timestep_terms': 96}
    assert e['trainer_code_sha256'] == specs['P2_B3_DDPO_s42_R04']['trainer_code_sha256']
    with pytest.raises(ValueError, match='registered replay design'):
        NB.registered(dict(e, prompts=['e4_train_187', 'e4_train_066']))
    with pytest.raises(ValueError, match='differs from this replay'):
        NB.formal_design(e, dict(specs, P2_B3_DDPO_s42_R04=dict(specs['P2_B3_DDPO_s42_R04'], grid_indices=[1, 2, 3, 4])))
    with pytest.raises(ValueError, match='differs from this replay'):
        NB.formal_design(e, dict(specs, P2_B3_DDPO_s42_R04=dict(specs['P2_B3_DDPO_s42_R04'], compute_precision='fp32')))


def test_gate_yaml_restates_the_registered_wiring():
    e = _load('P2_NUMB_b3lin_gate')
    Q.check_b3n_keys(e)
    assert e['phase2_quality_gate'] is True and e['mode'] == Q.B3N_MODE
    assert e['expected'] == {'conditions': 3, 'cells': _load('P2_NUMB_b3lin_replay')['expected']['cells']}
    assert e['replay'] == 'P2_NUMB_b3lin_replay' and e['formal'] == 'P2_B3_DDPO_s42_R04' == NB.FAILED_ITEM
    assert Q.B3N_CELL['sample_id'] == NB.PROMPTS[0] and Q.B3N_CELL['coefficient'] == max(DB.DDPO_COEFFICIENTS)
    assert Q.B3N_FORMAL_TOLERANCE == _load('P2_B3_DDPO_s42_R04')['linearity_tolerance']
    with pytest.raises(ValueError, match='registered wiring'):
        Q.check_b3n_keys(dict(e, cell=dict(e['cell'], coefficient=0.4)))
    with pytest.raises(ValueError, match='unexpected'):
        Q.check_b3n_keys(dict(e, gpu_contains='5090'))


def test_fp32_yaml_is_the_formal_r04_protocol(tmp_path):
    e, formal = _load('P2_B3FP32_DDPO_s42_R04'), _load('P2_B3_DDPO_s42_R04')
    own = {'id', 'question', 'minutes_estimate', 'controller', 'compute_precision'}
    assert {k: v for k, v in e.items() if k not in own} == {k: v for k, v in formal.items() if k not in own}
    assert DB.compute_precision(e) == 'fp32' and DB.compute_precision(formal) == 'bf16_autocast'
    assert e['expected'] == DB.expected_counts(e, 'ddpo', tuple(e['inputs'])) == formal['expected']
    train = C.load_config(root=tmp_path)['train']
    assert DB.validate(e, train, 'ddpo') == DB.validate(formal, train, 'ddpo')
    assert e['linearity_tolerance'] == 0.05                     # never raised


def test_existing_b3_yamls_keep_the_formal_numerics():
    ids = sorted(p.stem for p in EXP.glob('P2_B3_*.yaml'))
    assert 'P2_B3FP32_DDPO_s42_R04' not in ids and 'P2_B3_DDPO_s42_R04' in ids
    for i in ids:
        e = R.load_experiment(i)
        if e['type'] != 'ddpo_checkpoint_step':
            continue
        assert 'compute_precision' not in e and DB.compute_precision(e) == 'bf16_autocast'
        assert e['expected'] == DB.expected_counts(e, e['target_method'], tuple(e['inputs']))
    with pytest.raises(ValueError, match='compute_precision must be'):
        DB.compute_precision({'compute_precision': 'fp16'})


def test_handlers_and_code_records():
    from ext import train_variant as TV
    assert R.handler('refdev_unified') is NR.run and R.handler('b3_linearity_replay') is NB.run
    assert R.TRAINER_CODE['ddpo_checkpoint_step'] == ['ext/ddpo_checkpoint_step.py', 'ext/nft_checkpoint_step.py',
                                                      'ext/train_variant.py', 'algorithms/ddpo.py',
                                                      'algorithms/diffusion_nft.py']
    here = EXP.parents[1]
    for kind, own in (('refdev_unified', 'ext/num_refdev_unified.py'), ('b3_linearity_replay', 'ext/num_b3_linearity.py')):
        files = R.TRAINER_CODE[kind]
        assert files[0] == own and 'ext/ddpo_checkpoint_step.py' in files and all((here / f).is_file() for f in files)
    assert not [f for f in TV.EXT_CODE if 'num_' in f or 'ddpo_checkpoint' in f]   # trainer digests untouched


# ---------------------------------------------------------------------------------------------------- refdev metrics
def test_refdev_metric_math():
    F, Ch = 6, 4
    shift = {('a', 0): 0.5, ('a', 7): 1.0, ('b', 0): 0.0, ('b', 7): 2.0}
    ref_value = {('a', 0): 2.0, ('a', 7): 1.0, ('b', 0): 1.0, ('b', 7): 3.0}
    v_ref = {k: torch.full((1, F, Ch), v) for k, v in ref_value.items()}
    v_theta = {k: v_ref[k] + d for k, d in shift.items()}
    m = NR.metrics(v_theta, v_ref, F, Ch)
    d_mean = (0.25 + 1.0 + 0.0 + 4.0) / 4
    assert m['D_mean'] == d_mean and m['pairs'] == 4
    assert m['D_sum'] == d_mean * F * Ch
    assert m['D_L2'] == pytest.approx((0.5 + 1.0 + 0.0 + 2.0) * math.sqrt(F * Ch) / 4)
    assert m['D_rel'] == pytest.approx((0.25 + 1 + 0 + 4) / (4 + 1 + 1 + 9))
    assert m['D_mean_by_timestep'] == {0: (0.25 + 0.0) / 2, 7: (1.0 + 4.0) / 2}
    # a non-constant field: D_mean = mean over pairs of the per-sample frame x channel mean of dv^2
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(1, F, Ch, generator=g), torch.randn(1, F, Ch, generator=g)
    t = NR.pair_terms(a, b)
    assert t['mean'] == float(((a - b) ** 2).mean()) and t['sumsq'] == pytest.approx(float(((a - b) ** 2).sum()))
    assert t['l2'] == pytest.approx(float((a - b).norm())) and t['ref_sumsq'] == pytest.approx(float((b ** 2).sum()))


def test_round0_self_check_is_exact():
    g = torch.Generator().manual_seed(0)
    v = {('a', 0): torch.randn(1, 5, 3, generator=g), ('b', 7): torch.randn(1, 5, 3, generator=g)}
    same = {k: x.clone() for k, x in v.items()}
    assert NR.metrics(same, v, 5, 3)['D_mean'] == 0.0
    assert NR.self_check({'r1': 0.0, 'r2': 0.0}) is True
    assert NR.self_check({'r1': 0.0, 'r2': 1e-30}) is False and NR.self_check({}) is False


@needs_gcca
def test_deviation_mean_is_the_logged_nft_formula():
    from algorithms import setup_paths
    setup_paths()                                               # tnft on sys.path
    from tnft.objective import nft_loss
    g = torch.Generator().manual_seed(1)
    for b in (1, 3):
        cur, old, ref, x0, xt = (torch.randn(b, 7, 5, generator=g) for _ in range(5))
        t = torch.rand(b, generator=g)
        _, d = nft_loss(cur, old, ref, x0, xt, t, torch.full((b,), 0.5), beta=1.0, adv_clip=5.0,
                        reference_coefficient=1e-4)
        assert torch.equal(d['reference_deviation'], NR.deviation_mean(cur.float() - ref.float()).mean())


def _finals(s42, other):
    """{run: value}: the three s42 runs get s42 (scalar or triple), s43 / s44 get other (pair)."""
    s42 = s42 if isinstance(s42, (list, tuple)) else [s42] * 3
    return dict(zip(NR.RUNS, list(s42) + list(other)))


@pytest.mark.parametrize('bank,own,outcome', [
    ((10.0, (1.0, 0.5)), (1.0, (1.0, 1.0)), 'O1_TRAINING_FUNCTION_DRIFT'),          # R_bank = 10 exactly
    ((_before(10.0), (1.0, 0.5)), (100.0, (1.0, 1.0)), 'PARTIAL'),                  # 3 <= R_bank < 10
    ((3.0, (1.0, 0.5)), (100.0, (1.0, 1.0)), 'PARTIAL'),                            # R_bank = 3 is not < 3
    ((_before(3.0), (1.0, 0.5)), (10.0, (1.0, 0.5)), 'O2_ON_POLICY_DISTRIBUTION'),  # R_own = 10 exactly
    ((_before(3.0), (1.0, 0.5)), (_before(10.0), (1.0, 0.5)), 'PARTIAL'),
    ((_before(3.0), (1.0, 0.5)), (_before(3.0), (1.0, 0.5)), 'O3_METRIC_INCONSISTENCY'),
    ((_before(3.0), (1.0, 0.5)), (3.0, (1.0, 0.5)), 'PARTIAL'),
    (([1.0, 50.0, 2.0], (1.0, 1.0)), (1.0, (1.0, 1.0)), 'O3_METRIC_INCONSISTENCY'),  # median, not mean, of s42
    ((1.0, (0.0, 0.0)), (1.0, (1.0, 1.0)), 'O1_TRAINING_FUNCTION_DRIFT'),             # R_bank = inf
    ((0.0, (0.0, 0.0)), (1.0, (1.0, 1.0)), 'PARTIAL'),                                # R_bank = nan
])
def test_classification_boundaries(bank, own, outcome):
    rec = NR.classify(_finals(*bank), _finals(*own))
    assert rec['outcome'] == outcome
    assert rec['s42_runs'] == [r for r, g in NR.RUNS.items() if g == 's42'] and len(rec['comparison_runs']) == 2
    json.dumps(rec, allow_nan=False)                            # inf / nan are recorded as strings


def test_classification_ratio_values():
    rec = NR.classify(_finals(1.5, (0.006, 0.005)), _finals(0.03, (0.01, 0.02)))
    assert rec['R_bank'] == pytest.approx(1.5 / 0.006) and rec['R_own'] == pytest.approx(0.03 / 0.02)
    assert NR.classify(_finals(1.0, (0.0, 0.0)), _finals(1.0, (1.0, 1.0)))['R_bank'] == 'inf'
    assert NR.classify(_finals(0.0, (0.0, 0.0)), _finals(1.0, (1.0, 1.0)))['R_bank'] == 'nan'


@pytest.mark.parametrize('logged,own,verdict', [
    (5.0, 1.0, 'CONSISTENT'), (_after(5.0), 1.0, 'INCONSISTENT'), (1.0, 5.0, 'CONSISTENT'),
    (_before(1.0), 5.0, 'INCONSISTENT'), (1.4, 0.006, 'INCONSISTENT'), (1.0, 0.0, 'INCONSISTENT'),
    (0.0, 0.0, 'INCONSISTENT')])
def test_logging_consistency_boundaries(logged, own, verdict):
    rec = NR.logging_consistency(logged, own)
    assert rec['verdict'] == verdict and rec['band'] == [0.2, 5.0]
    json.dumps(rec, allow_nan=False)


def test_bank_rules_and_lora_geometry():
    ids = [f'e4_train_{i:03d}' for i in range(200)]
    assert NR.bank_ids(list(reversed(ids)), 8) == [ids[i] for i in range(0, 200, 25)]
    with pytest.raises(ValueError):
        NR.bank_ids(ids[:5], 8)
    assert NR.grid_indices(50, 8) == [0, 7, 14, 21, 28, 35, 42, 49]
    with pytest.raises(ValueError):
        NR.grid_indices(4, 8)
    g = torch.Generator().manual_seed(2)
    a0, a, b = (torch.randn(8, 16, generator=g) for _ in range(3))
    b = b.reshape(16, 8)
    state = {'m.lora_A.default.weight': a, 'm.lora_B.default.weight': b}
    ref = {'m.lora_A.default.weight': a0, 'm.lora_B.default.weight': torch.zeros(16, 8)}
    geo = NR.lora_geometry(state, ref, list(state))
    assert geo['lora_distance'] == pytest.approx(math.sqrt(float((a - a0).square().sum()) + float(b.square().sum())))
    assert geo['lora_sum_BA_fro'] == pytest.approx(float((b.double() @ a.double()).norm())) and geo['lora_modules'] == 1
    assert NR.lora_geometry(ref, ref, list(ref)) == {'lora_distance': 0.0, 'lora_sum_BA_fro': 0.0, 'lora_modules': 1}


# ---------------------------------------------------------------------------------------------------- toy fp32 numerics
class Caster(torch.nn.Module):
    def forward(self, x):
        return x.to(torch.bfloat16)


class ToyDecoder(torch.nn.Module):
    """A bf16 base layer + bf16 buffer + fp32 LoRA master (as the ACE-Step DiT after GuidedPolicy / NFTGenerator)."""

    def __init__(self, cast=False):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.base = torch.nn.Linear(4, 4).to(torch.bfloat16)
        with torch.no_grad():
            self.base.weight.copy_(torch.randn(4, 4, generator=g))
        self.base.requires_grad_(False)
        self.lora_A = torch.nn.Parameter(0.1 * torch.randn(4, 4, generator=g))
        self.register_buffer('scale', torch.tensor([1.5], dtype=torch.bfloat16))
        self.caster = Caster() if cast else None

    def forward(self, x):
        h = self.base(x) + x @ self.lora_A.to(x.dtype)
        if self.caster is not None:
            h = self.caster(h)
        return h * self.scale


class ToyPolicy:
    def __init__(self, cast=False, oom_state=None, error_state=None):
        self.model = types.SimpleNamespace(decoder=ToyDecoder(cast))
        self.lora_params = [self.model.decoder.lora_A]
        self.device = 'cpu'
        self.ts = [k / 49 for k in range(50)]
        self.oom_state, self.error_state, self.current = oom_state, error_state, None

    @property
    def decoder_dtype(self):
        return self.model.decoder.base.weight.dtype

    @contextmanager
    def use_state(self, state):
        self.current = state
        yield

    def velocity(self, x, t, cond):                  # as NFTGenerator.velocity: decoder dtype + bf16 autocast region
        if self.decoder_dtype == torch.float32 and self.oom_state is not None and self.current is self.oom_state:
            raise torch.cuda.OutOfMemoryError('CUDA out of memory. Tried to allocate 2.00 GiB (toy)')
        if self.decoder_dtype == torch.float32 and self.error_state is not None and self.current is self.error_state:
            raise RuntimeError('not a memory error')
        with torch.autocast('cpu', dtype=torch.bfloat16):
            out = self.model.decoder(x.to(self.decoder_dtype) + float(t[0]))
        return out.float()


def test_fp32_numerics_scope_on_a_toy_module():
    pol = ToyPolicy()
    dec = pol.model.decoder
    weight, lora, buffer = dec.base.weight, dec.lora_A, dec.scale
    before = (weight.detach().clone(), lora.detach().clone(), buffer.clone())
    init = torch.amp.autocast_mode.autocast.__init__
    x = torch.randn(1, 3, 4)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert dec(x.to(torch.bfloat16)).dtype == torch.bfloat16 and torch.is_autocast_enabled('cpu')
    with DB.fp32_numerics(pol) as rec:
        assert pol.decoder_dtype == torch.float32 and dec.base.weight is weight and dec.lora_A is lora
        assert dec.base.weight.dtype == dec.base.bias.dtype == dec.scale.dtype == lora.dtype == torch.float32
        with torch.autocast('cpu', dtype=torch.bfloat16):     # what the vendored velocity does: disabled here
            assert not torch.is_autocast_enabled('cpu')
            assert dec(x).dtype == torch.float32
        with torch.autocast('cpu', torch.bfloat16, True):       # positional `enabled` is overridden too
            assert not torch.is_autocast_enabled('cpu')
        assert pol.velocity(x, torch.tensor([0.5]), None).dtype == torch.float32
        assert rec['mode'] == 'fp32' and rec['cast_parameters'] == 2 and rec['cast_buffers'] == 1
        assert rec['original_dtypes'] == ['torch.bfloat16'] and rec['lora_dtypes'] == ['torch.float32']
        assert rec['autocast_in_scope']['cpu'] is False and not any(rec['autocast_in_scope'].values())
    assert rec['decoder_calls'] == 2 and rec['half_output_calls'] == 0
    assert torch.amp.autocast_mode.autocast.__init__ is init
    assert dec.base.weight is weight and dec.base.weight.dtype == torch.bfloat16 and dec.scale is buffer
    assert torch.equal(weight, before[0]) and torch.equal(lora, before[1]) and torch.equal(dec.scale, before[2])
    with torch.autocast('cpu', dtype=torch.bfloat16):
        assert torch.is_autocast_enabled('cpu') and dec(x.to(torch.bfloat16)).dtype == torch.bfloat16
    assert not dec._forward_hooks and not dec.base._forward_hooks
    # restored after an exception inside the scope too
    with pytest.raises(KeyError):
        with DB.fp32_numerics(pol):
            raise KeyError('inside')
    assert dec.base.weight.dtype == torch.bfloat16 and dec.scale is buffer
    assert torch.amp.autocast_mode.autocast.__init__ is init and torch.equal(weight, before[0])
    # bf16_autocast enters nothing
    with DB.diagnostic_numerics(pol, 'bf16_autocast') as nothing:
        assert nothing is None and pol.decoder_dtype == torch.bfloat16


def test_fp32_numerics_records_casts_it_cannot_reach():
    pol = ToyPolicy(cast=True)
    with DB.fp32_numerics(pol) as rec:
        pol.velocity(torch.randn(1, 3, 4), torch.tensor([0.1]), None)
    assert rec['half_output_calls'] >= 1 and 'caster' in rec['half_output_modules']
    assert pol.decoder_dtype == torch.bfloat16


def test_fp32_numerics_refuses_a_non_fp32_lora_master():
    pol = ToyPolicy()
    pol.model.decoder.lora_A.data = pol.model.decoder.lora_A.data.to(torch.bfloat16)
    with pytest.raises(RuntimeError, match='LoRA masters'):
        with DB.fp32_numerics(pol):
            pass
    assert pol.model.decoder.base.weight.dtype == torch.bfloat16      # partial casts undone


def _fp32_inputs(pol):
    g = torch.Generator().manual_seed(5)
    inputs = {(sid, j): torch.randn(1, 3, 4, generator=g) for sid in ('a', 'b') for j in (0, 7)}
    conds = {'a': None, 'b': None}
    refs = {run: {'ref': run} for run in NR.RUNS}
    kept, v_ref = {}, {}
    for run in NR.RUNS:
        v_ref[run] = NR.velocities(pol, refs[run], inputs, conds)
        lora = {'lora': run}
        kept[run] = {r: (lora, NR.velocities(pol, lora, inputs, conds)) for r in NR.FP32_ROUNDS}
    return refs, kept, inputs, conds, v_ref


def test_refdev_fp32_oom_is_recorded_not_failed():
    pol = ToyPolicy()
    refs, kept, inputs, conds, v_ref = _fp32_inputs(pol)
    oom_run = list(NR.RUNS)[3]
    pol.oom_state = refs[oom_run]
    out = NR.fp32_part(pol, refs, kept, inputs, conds, v_ref, 3, 4, log=lambda *_: None)
    assert out[oom_run]['status'] == 'unavailable: OOM' and 'out of memory' in out[oom_run]['error']
    ok = [r for r in NR.RUNS if r != oom_run]
    assert all(out[r]['status'] == 'available' for r in ok)
    rec = out[ok[0]]
    assert set(rec['checkpoints']) == set(NR.FP32_ROUNDS) and rec['floor_ref'] > 0      # bf16 vs fp32 velocities
    assert all(c['floor_theta'] > 0 and c['D_mean'] >= 0 for c in rec['checkpoints'].values())
    assert rec['numerics']['mode'] == 'fp32' and pol.decoder_dtype == torch.bfloat16
    pol2 = ToyPolicy()
    refs2, kept2, inputs2, conds2, v_ref2 = _fp32_inputs(pol2)
    pol2.error_state = refs2[list(NR.RUNS)[1]]
    with pytest.raises(RuntimeError, match='not a memory error'):              # any other error is a failure
        NR.fp32_part(pol2, refs2, kept2, inputs2, conds2, v_ref2, 3, 4, log=lambda *_: None)
    assert pol2.decoder_dtype == torch.bfloat16
    assert NR.is_oom(torch.cuda.OutOfMemoryError('x')) and NR.is_oom(RuntimeError('CUDA error: out of memory'))
    assert not NR.is_oom(ValueError('out of memory'))


def test_refdev_fp32_oom_while_casting(monkeypatch):
    pol = ToyPolicy()
    refs, kept, inputs, conds, v_ref = _fp32_inputs(pol)

    @contextmanager
    def no_room(policy):
        raise torch.cuda.OutOfMemoryError('CUDA out of memory (cast)')
        yield  # noqa: unreachable
    monkeypatch.setattr(DB, 'fp32_numerics', no_room)
    out = NR.fp32_part(pol, refs, kept, inputs, conds, v_ref, 3, 4, log=lambda *_: None)
    assert {r['status'] for r in out.values()} == {'unavailable: OOM'} and set(out) == set(NR.RUNS)


# ---------------------------------------------------------------------------------------------------- b3 replay math
def test_linearity_errors_and_denominators():
    g = torch.Generator().manual_seed(4)
    g_pol, g_kl = torch.randn(50, generator=g), torch.randn(50, generator=g)
    c = 0.4
    post = g_pol + c * g_kl                                 # no clipping (max norm far above)
    delta = torch.randn(50, generator=g)
    delta *= 1e-3 * float(post.norm()) / float(delta.norm())
    rec, err_sep, err_comb = NB.linearity_errors(g_pol, g_kl, post + delta, post, c, 1e9, term_norm_sum=7.0)
    assert rec['e_sep'] == 0.0 and float(err_sep.norm()) == 0.0
    assert rec['e_comb'] == pytest.approx(1e-3, rel=1e-4) and rec['sep_vs_comb'] == pytest.approx(1e-3, rel=1e-4)
    parts = float(g_pol.norm()) + c * float(g_kl.norm())
    assert rec['denominators'] == {'post': float(post.norm()), 'parts': parts, 'terms': 7.0}
    assert rec['by_denominator']['parts']['comb'] == pytest.approx(rec['numerators']['comb'] / parts)
    assert rec['by_denominator']['terms']['sep_vs_comb'] == pytest.approx(rec['numerators']['sep_vs_comb'] / 7.0)
    assert rec['clip_scale_sep'] == rec['clip_scale_comb'] == 1.0
    # clipped: post = s raw with torch's clip coefficient
    raw = g_pol + 4.0 * g_kl
    s = 1.0 / (float(raw.norm()) + 1e-6)
    rec, _, _ = NB.linearity_errors(g_pol, g_kl, raw.clone(), raw * s, 4.0, 1.0, term_norm_sum=1.0)
    assert rec['clip_scale_sep'] == pytest.approx(s) and rec['e_sep'] < 1e-6 and rec['e_comb'] < 1e-6
    # cancellation: the formal failure mode (large opposing terms, small post) inflates e_sep, not the numerators
    big = torch.randn(50, generator=g) * 1e3
    rec, _, _ = NB.linearity_errors(big, -big / 4.0 + 1e-3 * g_kl, post, post, 4.0, 1e9, term_norm_sum=2e3)
    assert rec['denominators']['parts'] > 100 * rec['denominators']['post']
    assert rec['by_denominator']['parts']['sep'] < rec['e_sep'] / 100


def test_cancellation_and_tensor_errors():
    a = torch.tensor([3.0, 4.0])
    assert NB.cancellation(10.0, a) == 2.0 and NB.cancellation(1.0, torch.zeros(2)) is None
    names = [('m1.lora_A', 2), ('m1.lora_B', 3), ('m2.lora_A', 1)]
    err = torch.tensor([3.0, 4.0, 0.0, 0.0, 1.0, 2.0])
    ref = torch.tensor([1.0, 0.0, 2.0, 0.0, 0.0, 4.0])
    rec = NB.tensor_errors(err, names, ref)
    assert rec['tensors'] == 3 and rec['max'] == 5.0 and rec['min'] == 1.0 and rec['median'] == 2.0
    assert [r['name'] for r in rec['top']] == ['m1.lora_A', 'm2.lora_A', 'm1.lora_B']
    assert rec['top'][0]['relative'] == 5.0 and rec['top'][1]['relative'] == 0.5
    assert rec['top_share_of_squared_error'] == 1.0
    with pytest.raises(ValueError):
        NB.tensor_errors(err[:5], names, ref)


def test_formal_cell_reading():
    formal = {'data': {'checkpoints': {'200': {'checkpoint_sha256': 'CK', 'on_policy': {
        'cohort_sha256': ['S0', 'S1'], 'prompts': [
            {'sample_id': 'e4_train_066', 'replays': [{'coefficient': 0.0, 'reconstruction_error': 1e-7},
                                                      {'coefficient': 4.0, 'reconstruction_error': 0.107}]},
            {'sample_id': 'e4_train_187', 'replays': []}]}}}}}
    assert NB.formal_cell(formal, 200, 'e4_train_066') == ('CK', 'S0', {0.0: 1e-7, 4.0: 0.107})
    assert NB.formal_cell(formal, 200, 'e4_train_187') == ('CK', 'S1', {})
    assert NB.formal_cell(formal, 100, 'e4_train_066') == (None, None, {})
    assert NB.formal_cell({'data': None}, 200, 'e4_train_066') == (None, None, {})


# ---------------------------------------------------------------------------------------------------- b3_numerical gate
def _replay_cell(target, checkpoint, sid, e_sep=None, e_comb=1e-5, zero=1e-8):
    reps = []
    for c in DB.DDPO_COEFFICIENTS:
        sep = zero if c == 0.0 else (e_sep if (e_sep is not None and c == 4.0) else 0.01)
        reps.append({'coefficient': c, 'e_sep': sep, 'e_comb': e_comb})
    return {'target': target, 'checkpoint': checkpoint, 'sample_id': sid, 'replays': reps}


def _cells(e_sep=Q.B3N_FORMAL_ERROR, **kw):
    cells = []
    for target, rounds in (('P2_B3_DDPO_s42_R04', (100, 200)), ('P2_B3_DDPO_s42_formal', (200,))):
        for r in rounds:
            for sid in ('e4_train_066', 'e4_train_187'):
                failing = (target, r, sid) == ('P2_B3_DDPO_s42_R04', 200, 'e4_train_066')
                cells.append(_replay_cell(target, r, sid, e_sep if failing else 0.02, **kw))
    return cells


class GateTree:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.cfg = {'root': str(self.root), 'ext_run': dict(FLAGS)}

    def _item(self, name, filename, body, **status):
        d = self.root / 'ext' / name
        d.mkdir(parents=True, exist_ok=True)
        C.write_json(d / filename, body)
        rec = {'experiment': name, 'state': 'PASS', 'failed': [], 'mock_rm': False, 'limited': False,
               'gpu': 'NVIDIA GeForce RTX 5070 Ti', 'code_sha256': 'c' * 64,
               'outputs': {f'ext/{name}/{filename}': C.sha256_file(d / filename)}}
        rec.update(status)
        C.write_json(d / 'STATUS.json', rec)
        return d

    def formal(self, error=Q.B3N_FORMAL_ERROR, **status):
        prompts = [{'sample_id': 'e4_train_066', 'replays': [{'coefficient': c, 'reconstruction_error':
                                                              error if c == 4.0 else 1e-3} for c in DB.DDPO_COEFFICIENTS]},
                   {'sample_id': 'e4_train_187', 'replays': []}]
        body = {'checkpoints': {'200': {'on_policy': {'prompts': prompts, 'cohort_sha256': ['A', 'B']}}}}
        return self._item(Q.B3N_FORMAL, Q.B3N_FORMAL_JSON, body,
                          **{'state': 'FAIL', 'failed': ['gradient_linearity'], **status})

    def replay(self, cells, **status):
        body = {'cells': cells, 'max_e_sep': 0.1, 'max_e_comb': 1e-5}
        return self._item(Q.B3N_REPLAY, Q.B3N_REPLAY_JSON, body, **{'counts': {'cells': len(cells)}, **status})


def _gate_exp():
    return _load('P2_NUMB_b3lin_gate')


def test_b3_numerical_gate_pass_and_record(tmp_path):
    t = GateTree(tmp_path)
    t.formal()
    t.replay(_cells())
    out = tmp_path / 'out'
    out.mkdir()
    res = Q.run(t.cfg, _gate_exp(), out, log=lambda *_: None)                       # dispatch through run()
    assert res['failed'] == [] and res['counts'] == res['expected'] == {'conditions': 3, 'cells': 6}
    assert res['extra']['decision'] == 'NUMERICAL_CONFIRMED'
    rec = json.loads((out / 'B3_NUMERICAL_GATE.json').read_text(encoding='utf-8'))
    assert rec['decision'] == 'NUMERICAL_CONFIRMED' and rec['incomplete_cells'] == []
    assert all(c['met'] for c in rec['conditions'].values())
    assert rec['conditions']['C1_failure_reproduced']['band'] == [Q.B3N_FORMAL_ERROR * 0.8, Q.B3N_FORMAL_ERROR * 1.2]
    assert rec['formal']['cell_error'] == Q.B3N_FORMAL_ERROR and rec['formal']['tolerance'] == 0.05
    assert rec['formal']['state'] == 'FAIL'
    assert set(rec['inputs']) == {Q.B3N_FORMAL, Q.B3N_REPLAY}
    for name, inp in rec['inputs'].items():
        assert inp['json_sha256'] == C.sha256_file(tmp_path / 'ext' / name / inp['json'])
        assert inp['status_sha256'] == C.sha256_file(tmp_path / 'ext' / name / 'STATUS.json')


def _decide(cells, failing=Q.B3N_FORMAL_ERROR):
    return Q.b3_numerical_decision(cells, failing)


@pytest.mark.parametrize('value,met', [
    (Q.B3N_FORMAL_ERROR * 0.8, True), (Q.B3N_FORMAL_ERROR * 1.2, True), (Q.B3N_FORMAL_ERROR, True),
    (_before(Q.B3N_FORMAL_ERROR * 0.8), False), (_after(Q.B3N_FORMAL_ERROR * 1.2), False), (0.05, False),
    (None, False), (float('nan'), False)])
def test_gate_c1_band(value, met):
    accepted, cond, _ = _decide(_cells(), failing=value)
    assert cond['C1_failure_reproduced']['met'] is met and accepted is met


@pytest.mark.parametrize('e_comb,met', [(1e-3, True), (_after(1e-3), False), (0.0, True), (float('inf'), False)])
def test_gate_c2_combined(e_comb, met):
    cells = _cells()
    cells[4]['replays'][2]['e_comb'] = e_comb
    accepted, cond, _ = _decide(cells)
    assert cond['C2_combined_linear']['met'] is met and accepted is met
    assert cond['C3_zero_coefficient_exact']['met'] is True


@pytest.mark.parametrize('zero,met', [(1e-6, True), (_after(1e-6), False), (0.0, True)])
def test_gate_c3_zero_coefficient(zero, met):
    cells = _cells()
    cells[2]['replays'][0]['e_sep'] = zero
    accepted, cond, _ = _decide(cells)
    assert cond['C3_zero_coefficient_exact']['met'] is met and accepted is met
    assert cond['C2_combined_linear']['met'] is True


def test_gate_missing_values_count_as_not_met():
    cells = _cells()
    cells[1]['replays'][3] = {'coefficient': 0.04, 'replay_guard': 'parity gap'}
    accepted, cond, incomplete = _decide(cells)
    assert not accepted and not cond['C2_combined_linear']['met'] and not cond['C3_zero_coefficient_exact']['met']
    assert incomplete and cond['C1_failure_reproduced']['met']
    cells = _cells()
    cells[0]['replays'] = [r for r in cells[0]['replays'] if r['coefficient'] != 0.0]
    accepted, cond, incomplete = _decide(cells)
    assert not accepted and any('coefficient 0' in x for x in incomplete)
    assert _decide([], failing=Q.B3N_FORMAL_ERROR)[0] is False


def test_gate_not_qualified_ends_fail_with_record(tmp_path):
    t = GateTree(tmp_path)
    t.formal()
    t.replay(_cells(e_comb=0.02))                                # combined gradient not linear either
    out = tmp_path / 'out'
    out.mkdir()
    res = Q.run(t.cfg, _gate_exp(), out, log=lambda *_: None)
    assert res['failed'] == ['scientific_gate_not_qualified'] and res['extra']['decision'] == 'NOT_CONFIRMED'
    rec = json.loads((out / 'B3_NUMERICAL_GATE.json').read_text(encoding='utf-8'))
    assert rec['conditions']['C2_combined_linear'] == dict(rec['conditions']['C2_combined_linear'], met=False,
                                                           max=0.02, threshold=1e-3)


def test_gate_input_guards(tmp_path):
    exp = _gate_exp()
    out = tmp_path / 'out'
    out.mkdir()
    t = GateTree(tmp_path)
    t.formal(error=_after(Q.B3N_FORMAL_ERROR))                   # the registered constant must match exactly
    t.replay(_cells())
    with pytest.raises(ValueError, match='registered'):
        Q.run(t.cfg, exp, out)
    t.formal(state='PASS', failed=[])                            # the formal record must be the gradient_linearity FAIL
    with pytest.raises(ValueError, match='accepted full FAIL'):
        Q.run(t.cfg, exp, out)
    t.formal(failed=['adamw_analytic_decomposition'])
    with pytest.raises(ValueError, match='gradient_linearity'):
        Q.run(t.cfg, exp, out)
    d = t.formal()
    (d / Q.B3N_FORMAL_JSON).write_text('{"checkpoints": {}}', encoding='utf-8')     # JSON no longer = STATUS record
    with pytest.raises(ValueError, match='differs from accepted STATUS'):
        Q.run(t.cfg, exp, out)
    t.formal()
    t.replay(_cells(), state='FAIL', failed=['c0_reconstruction_error'])
    with pytest.raises(ValueError, match='accepted full PASS'):
        Q.run(t.cfg, exp, out)
    t.replay(_cells()[:5])
    with pytest.raises(ValueError, match='the gate expects 6'):
        Q.run(t.cfg, exp, out)
    t.replay(_cells()[:5] + [_cells()[2]])                       # the failing cell twice
    with pytest.raises(ValueError, match='not replayed exactly once'):
        Q.run(t.cfg, exp, out)
    t.replay(_cells())
    with pytest.raises(ValueError, match='registered wiring'):
        Q.run(t.cfg, dict(exp, formal='P2_B3_DDPO_s42_formal'), out)
    with pytest.raises(ValueError, match='full replay'):
        Q.run(dict(t.cfg, ext_run=dict(FLAGS, mock_rm=True)), exp, out)
    assert Q.run(t.cfg, exp, out)['failed'] == []


# ---------------------------------------------------------------------------------------------------- fake policy (GCCA)
def _formal_tree(tmp_path, monkeypatch):
    import algorithms.policy as P
    import reward as RW
    (tmp_path / 'cache').mkdir()
    cfg, policy = H.formal_tree(tmp_path / 'cache', monkeypatch, tmp_path / 'tree')
    monkeypatch.setattr(P, 'build_policy', lambda *_a, **_k: policy)
    monkeypatch.setattr(RW, 'build_reward', lambda *a, **k: RW.MockReward())
    cfg = dict(cfg, ext_run=dict(FLAGS))
    return cfg, policy


def _digest(run_dir, rnd=0):
    state = torch.load(run_dir / 'checkpoints' / f'round_{rnd:03d}' / 'state.pt', map_location='cpu', weights_only=False)
    return DB.record_digest(state['code_sha256'])


def _db_exp(digest, **extra):
    exp = {'id': 'TEST_DB3_W25S', 'type': 'ddpo_checkpoint_step', 'target_method': 'ddpo',
           'formal_run_dir': 'ext/R04_ddpo_rep5090/runs/ddpo', 'trainer_code_sha256': digest,
           'inputs': ['on_policy', 'bank'], 'n_prompts': 1, 'replay_prompts': 1, 'rounds': [0, 3], 'grid_indices': GRID,
           'linearity_tolerance': 0.05, **extra}
    exp['expected'] = DB.expected_counts(exp, 'ddpo', tuple(exp['inputs']))
    return exp


@needs_gcca
def test_ddpo_b3_without_compute_precision_is_the_formal_path(tmp_path, monkeypatch):
    cfg, policy = _formal_tree(tmp_path, monkeypatch)
    run_dir = C.path(cfg, 'ext', 'R04_ddpo_rep5090', 'runs', 'ddpo')
    shutil.copytree(C.run_dir(cfg, 'ddpo'), run_dir)
    exp = _db_exp(_digest(run_dir))
    real_fp32 = DB.fp32_numerics

    def never(*a, **k):
        raise AssertionError('the formal path must not enter fp32_numerics')
    monkeypatch.setattr(DB, 'fp32_numerics', never)
    init = torch.amp.autocast_mode.autocast.__init__
    res = DB.run(cfg, exp, tmp_path / 'formal')
    assert res['failed'] == [] and res['counts'] == res['expected'] and 'compute_precision' not in res['extra']
    formal = json.loads((tmp_path / 'formal' / 'ddpo_checkpoint_step.json').read_text(encoding='utf-8'))
    assert 'compute_precision' not in formal and torch.amp.autocast_mode.autocast.__init__ is init
    res2 = DB.run(cfg, dict(exp, compute_precision='bf16_autocast'), tmp_path / 'explicit')
    explicit = json.loads((tmp_path / 'explicit' / 'ddpo_checkpoint_step.json').read_text(encoding='utf-8'))
    assert explicit.pop('compute_precision') == {'requested': 'bf16_autocast', 'numerics': None,
                                                 'scope': 'formal numerics everywhere'}
    assert explicit == formal and res2['extra'].pop('compute_precision') and res2['extra'] == res['extra']
    monkeypatch.setattr(DB, 'fp32_numerics', real_fp32)
    res3 = DB.run(cfg, dict(exp, compute_precision='fp32'), tmp_path / 'fp32')
    assert res3['failed'] == [] and res3['counts'] == res['counts']
    fp32 = json.loads((tmp_path / 'fp32' / 'ddpo_checkpoint_step.json').read_text(encoding='utf-8'))
    num = fp32['compute_precision']['numerics']
    assert fp32['compute_precision']['requested'] == 'fp32' and num['mode'] == 'fp32'
    assert num['cast_parameters'] == 0 and num['autocast_in_scope']['cpu'] is False   # the fake DiT is fp32 already
    assert num['decoder_calls'] > 0 and num['half_output_calls'] == 0
    assert fp32['checkpoints'] == formal['checkpoints']          # CPU fp32 fake: identical numbers, inputs unchanged
    assert torch.amp.autocast_mode.autocast.__init__ is init
    with pytest.raises(ValueError, match='compute_precision must be'):
        DB.run(cfg, dict(exp, compute_precision='fp16'), tmp_path / 'bad')


def _train_nft(cfg, policy, run_id, overrides):
    import reward as RW
    from ext import train_variant as TV
    exp = {'id': run_id, 'type': 'train_variant', 'method': 'diffusion_nft', 'overrides': dict(overrides)}
    out = C.path(cfg, 'ext', run_id)
    res = TV.run(cfg, exp, out, policy=policy, reward=RW.MockReward(), evd_fn=H.EvdStub())
    assert res['state'] == 'PASS', res['failed']
    status = C.read_json(out / 'STATUS.json')
    status['result'] = res['extra']
    C.write_json(out / 'STATUS.json', status)
    return exp


def _refdev_exp():
    exp = {'id': 'TEST_NUMA', 'type': 'refdev_unified', 'question': 'test', **NR.design(), 'minutes_estimate': 1,
           'controller': {'lane': 1, 'minutes': 10, 'mem_gb': 8, 'cpus': 1, 'after': []}}
    exp['expected'] = NR.expected_counts(exp)
    return exp


@needs_gcca
def test_refdev_end_to_end_on_the_fake_policy(tmp_path, monkeypatch):
    cfg, policy = _formal_tree(tmp_path, monkeypatch)
    runs = {'TA_s42': ('s42', {}), 'TB_s42': ('s42', {}), 'TC_s42': ('s42', {}), 'TD_s43': ('s43', {'seed': 43}),
            'TE_s44': ('s44', {'seed': 44})}
    specs = {rid: _train_nft(cfg, policy, rid, ov) for rid, (_, ov) in runs.items()}
    load = R.load_experiment
    monkeypatch.setattr(R, 'load_experiment', lambda i: specs[i] if i in specs else load(i))
    monkeypatch.setattr(NR, 'RUNS', {rid: g for rid, (g, _) in runs.items()})
    monkeypatch.setattr(NR, 'ROUNDS', (0, 2, 3))
    monkeypatch.setattr(NR, 'OWN_ROUNDS', (2, 3))
    monkeypatch.setattr(NR, 'FP32_ROUNDS', (3,))
    monkeypatch.setattr(NR, 'BANK_PROMPTS', 3)
    monkeypatch.setattr(NR, 'LOG_WINDOW', (2, 3))
    exp = _refdev_exp()
    before = {rid: H.snapshot(C.path(cfg, 'ext', rid, 'run')) for rid in runs}
    out = tmp_path / 'out'
    out.mkdir()
    res = NR.run(cfg, exp, out, log=lambda *_: None)
    assert res['failed'] == [] and res['counts'] == res['expected'] == {
        'runs': 5, 'checkpoints': 15, 'bank_prompts': 3, 'timesteps': 8, 'own_sample_checkpoints': 10,
        'fp32_checkpoints_attempted': 5}
    assert {rid: H.snapshot(C.path(cfg, 'ext', rid, 'run')) for rid in runs} == before      # read-only
    data = json.loads((out / 'refdev_unified.json').read_text(encoding='utf-8'))
    assert data['self_check'] == {'round0_D_mean': {rid: 0.0 for rid in runs}, 'pass': True}
    assert data['bank']['grid_indices'] == [0, 7, 14, 21, 28, 35, 42, 49] and len(data['bank']['ids']) == 3
    assert data['classification']['outcome'] in ('O1_TRAINING_FUNCTION_DRIFT', 'O2_ON_POLICY_DISTRIBUTION',
                                                 'O3_METRIC_INCONSISTENCY', 'PARTIAL')
    keys = ('D_mean', 'D_sum', 'D_L2', 'D_rel', 'lora_distance', 'lora_sum_BA_fro')
    a, b = ({r: {k: c[k] for k in keys} for r, c in data['runs'][x]['checkpoints'].items()} for x in ('TA_s42', 'TB_s42'))
    assert a == b                                                # same seed, same deterministic training
    a = data['runs']['TA_s42']
    assert a['reference_sha256'] != data['runs']['TD_s43']['reference_sha256']
    for rid, run in data['runs'].items():
        assert run['frozen_module_hashes_equal'] and set(run['checkpoints']) == {'0', '2', '3'}
        ck0, ck3 = run['checkpoints']['0'], run['checkpoints']['3']
        assert ck0['lora_distance'] == 0.0 and ck0['D_L2'] == 0.0 and ck3['D_mean'] > 0.0
        assert ck3['D_sum'] == pytest.approx(ck3['D_mean'] * data['bank']['frames'] * data['bank']['channels'])
        assert set(ck3['own']) >= {'D_mean', 'D_sum', 'D_L2', 'D_rel', 'D_mean_by_timestep'} and 'own' not in ck0
        fp = run['fp32']
        assert fp['status'] == 'available' and fp['floor_ref'] == 0.0                  # fp32 fake: no rounding gap
        assert fp['checkpoints']['3']['D_mean'] == ck3['D_mean'] and fp['checkpoints']['3']['floor_theta'] == 0.0
        lc = run['logging_consistency']
        assert lc['verdict'] in ('CONSISTENT', 'INCONSISTENT') and set(run['logged']['rounds']) == {'2', '3'}
        log = [r for r in C.read_csv(C.path(cfg, 'ext', rid, 'run', 'training_log.csv')) if int(r['round']) in (2, 3)]
        assert run['logged']['mean'] == pytest.approx(sum(float(r['reference_deviation']) for r in log) / 2)
    assert res['extra']['outcome'] == data['classification']['outcome']
    assert set(res['extra']['fp32'].values()) == {'available'}
    # provenance guards (before any metric)
    with pytest.raises(ValueError, match='registered refdev_unified design'):
        NR.run(cfg, dict(exp, bank_prompts=8), out)
    with pytest.raises(ValueError, match='YAML expected'):
        NR.run(cfg, dict(exp, expected=dict(exp['expected'], runs=4)), out)
    with pytest.raises(ValueError, match='full design'):
        NR.run(dict(cfg, ext_run=dict(FLAGS, limit_rounds=1)), exp, out)
    st = C.read_json(C.path(cfg, 'ext', 'TD_s43', 'STATUS.json'))
    C.write_json(C.path(cfg, 'ext', 'TD_s43', 'STATUS.json'), dict(st, result=dict(st['result'], overrides={'seed': 44})))
    with pytest.raises(ValueError, match='TD_s43: no accepted PASS'):
        NR.run(cfg, exp, out)
    C.write_json(C.path(cfg, 'ext', 'TD_s43', 'STATUS.json'), st)
    monkeypatch.setattr(R, 'load_experiment', lambda i: dict(specs[i], overrides={'learning_rate': 3e-4})
                        if i == 'TE_s44' else (specs[i] if i in specs else load(i)))
    with pytest.raises(ValueError, match='TE_s44: not a formal-setting'):
        NR.run(cfg, exp, out)


@needs_gcca
def test_b3_linearity_replay_end_to_end_on_the_fake_policy(tmp_path, monkeypatch):
    cfg, policy = _formal_tree(tmp_path, monkeypatch)
    r04 = C.path(cfg, 'ext', 'R04_ddpo_rep5090', 'runs', 'ddpo')
    shutil.copytree(C.run_dir(cfg, 'ddpo'), r04)
    digest = _digest(r04)
    targets = {'P2_B3_DDPO_s42_R04': {'formal_run_dir': 'ext/R04_ddpo_rep5090/runs/ddpo', 'rounds': (3,)},
               'P2_B3_DDPO_s42_formal': {'formal_run_dir': 'runs/ddpo', 'rounds': (3,)}}
    monkeypatch.setattr(NB, 'TARGETS', targets)
    monkeypatch.setattr(NB, 'PROMPTS', ('t_train_001',))           # the first train-order prompt of the mini split
    formal_specs = {i: dict(_db_exp(digest, inputs=['on_policy']), id=i, formal_run_dir=t['formal_run_dir'])
                    for i, t in targets.items()}
    monkeypatch.setattr(NB, 'b3_spec', lambda i: formal_specs[i])
    # the formal B3 JSON of the R04 item (as run_ext records it: outputs sha256 + card)
    d = C.path(cfg, 'ext', 'P2_B3_DDPO_s42_R04')
    d.mkdir(parents=True)
    res0 = DB.run(cfg, formal_specs['P2_B3_DDPO_s42_R04'], d)
    C.write_json(d / 'STATUS.json', {'state': 'PASS' if not res0['failed'] else 'FAIL', 'failed': res0['failed'],
                                     'gpu': C.gpu_name(), 'mock_rm': False, 'limited': False,
                                     'outputs': R.output_record(cfg, res0['outputs'])})
    exp = {'id': 'TEST_NUMB', 'type': 'b3_linearity_replay', 'question': 'test',
           'targets': {i: {'formal_run_dir': t['formal_run_dir'], 'rounds': list(t['rounds'])} for i, t in targets.items()},
           'target_method': 'ddpo', 'trainer_code_sha256': digest, 'prompts': ['t_train_001'], 'grid_indices': GRID,
           'coefficients': list(DB.DDPO_COEFFICIENTS), 'minutes_estimate': 1,
           'controller': {'lane': 1, 'minutes': 10, 'mem_gb': 8, 'cpus': 1, 'after': []}}
    exp['expected'] = NB.expected_counts(exp, int(cfg['train']['group_size']))
    out = tmp_path / 'out'
    out.mkdir()
    before = H.snapshot(r04)
    res = NB.run(cfg, exp, out, log=lambda *_: None)
    assert res['failed'] == [] and res['counts'] == res['expected']
    assert H.snapshot(r04) == before
    data = json.loads((out / 'b3_linearity_replay.json').read_text(encoding='utf-8'))
    assert len(data['cells']) == 2 and data['card_of_formal_fail'] == C.gpu_name() and data['gpu'] == policy.gpu_name()
    formal = json.loads((d / 'ddpo_checkpoint_step.json').read_text(encoding='utf-8'))
    by_target = {c['target']: c for c in data['cells']}
    r04_cell, formal_cell = by_target['P2_B3_DDPO_s42_R04'], by_target['P2_B3_DDPO_s42_formal']
    assert r04_cell['formal_checkpoint_sha256_equal'] is True and r04_cell['formal_cohort_sha256_equal'] is True
    assert formal_cell['formal_checkpoint_sha256_equal'] is None and formal_cell['formal_cohort_sha256_equal'] is None
    want = {r['coefficient']: r['reconstruction_error']
            for r in formal['checkpoints']['3']['on_policy']['prompts'][0]['replays']}
    n_terms = int(cfg['train']['group_size']) * len(GRID)
    for cell in data['cells']:
        assert [r['coefficient'] for r in cell['replays']] == list(DB.DDPO_COEFFICIENTS)
        assert len(cell['clip_timestep_terms']) == n_terms
        assert max(cell['loop_vs_formal_decomposition'].values()) < 1e-5
        assert set(cell['cancellation']) == {'policy', 'kl', 'combined', 'by_timestep'}
        assert set(cell['kl_upstream_by_timestep']) == {str(j) for j in GRID}
        for rep in cell['replays']:
            assert rep['e_comb'] < 1e-5 and rep['sep_vs_comb'] < 1e-5 and rep['e_sep'] < 1e-4
            assert rep['e_sep'] == pytest.approx(rep['e_sep_recomputed'], abs=1e-9)
            assert set(rep['denominators']) == {'post', 'parts', 'terms'}
            assert set(rep['by_denominator']) == {'parts', 'terms'}
            assert rep['tensor_errors']['sep']['tensors'] == len(policy.lora_named)
            if rep['coefficient'] == 0.0:
                assert rep['e_sep'] <= NB.C0_MAX
        if cell['target'] == 'P2_B3_DDPO_s42_R04':                # same cohort, checkpoint, code path: same numbers
            for rep in cell['replays']:
                assert rep['formal_e_sep'] == want[rep['coefficient']]
                assert rep['e_sep'] == pytest.approx(want[rep['coefficient']], rel=1e-6, abs=1e-12)
    # guards
    st = C.read_json(d / 'STATUS.json')
    C.write_json(d / 'STATUS.json', dict(st, gpu='NVIDIA GeForce RTX 5070 Ti'))
    with pytest.raises(ValueError, match='card'):
        NB.run(cfg, exp, out)
    C.write_json(d / 'STATUS.json', st)
    monkeypatch.setattr(NB, 'PROMPTS', ('t_train_002',))
    with pytest.raises(ValueError, match='not the replayed prompts'):
        NB.run(cfg, dict(exp, prompts=['t_train_002']), out)
    monkeypatch.setattr(NB, 'PROMPTS', ('t_train_001',))
    with pytest.raises(ValueError, match='YAML expected'):
        NB.run(cfg, dict(exp, expected=dict(exp['expected'], cells=3)), out)
    with pytest.raises(ValueError, match='registered replay design'):
        NB.run(cfg, dict(exp, coefficients=[0.0, 0.04]), out)
