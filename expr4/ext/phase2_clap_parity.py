"""Measure the formal CLAP preprocessing on the fixed 32-WAV fixture."""

import argparse
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_common as C
from eval import _check_weight, load_mono, prepare


def check_host_limits(root):
    import torch

    free, _ = torch.cuda.mem_get_info()
    temperature = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'], text=True,
    ).splitlines()[0]
    free_ram = None
    if sys.platform == 'win32':
        memory = (ctypes.c_uint64 * 8)()
        ctypes.cast(memory, ctypes.POINTER(ctypes.c_uint32))[0] = ctypes.sizeof(memory)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            raise ctypes.WinError()
        free_ram = memory[2] / 2**30
        if free_ram < 2:
            raise RuntimeError(f'Free RAM below 2 GiB: {free_ram:.2f}')
    if free / 2**30 < 0.7 or int(temperature) >= 83 or shutil.disk_usage(root).free / 2**30 < 15:
        raise RuntimeError(f'Resource limit reached, free VRAM {free / 2**30:.2f} GiB, GPU {temperature} C')
    return {'free_vram_gib': free / 2**30, 'free_ram_gib': free_ram, 'temperature_c': int(temperature)}


def run(root, weights, seconds, disable_tf32=False):
    import laion_clap
    import torch
    import transformers

    torch.set_num_threads(2)
    torch.manual_seed(0)
    if disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    config = C.default_eval_cfg()['clap']
    _check_weight(weights, config['sha256'], 'CLAP checkpoint')
    fixture = json.loads((root / 'fixture.json').read_text(encoding='utf-8'))
    with np.load(root / 'gold.npz', allow_pickle=False) as data:
        gold_audio, gold_text = data['gold_audio'], data['gold_text']
    if len(fixture['items']) != 32 or gold_audio.shape != (32, 512) or gold_text.shape != (32, 512):
        raise ValueError('CLAP fixture must have 32 WAVs and 512-dimensional embeddings')
    inputs = []
    for item in fixture['items']:
        path = root / item['wav']
        if path.resolve().parent != root.resolve() or C.sha256_file(path) != item['sha256']:
            raise ValueError('Fixture WAV hash did not match')
        mono, rate, _channels = load_mono(path)
        if rate != item['expected_sample_rate'] or len(mono) != rate * item['expected_clip_seconds']:
            raise ValueError('Fixture duration or sample rate differed from the locked 10-second setup')
        inputs.append(prepare(mono, rate, config['sample_rate'], config['seconds']))
    resources_before_load = check_host_limits(root)
    if resources_before_load['free_ram_gib'] is not None:
        required = 2 + weights.stat().st_size / 2**30
        if resources_before_load['free_ram_gib'] < required:
            raise RuntimeError('The official checkpoint loader cannot preserve RAM headroom on this laptop')
    model = laion_clap.CLAP_Module(enable_fusion=config['enable_fusion'], amodel=config['amodel'], device='cuda').eval()
    model.load_ckpt(str(weights), verbose=False)
    check_host_limits(root)
    normalize = torch.nn.functional.normalize

    def extract():
        return np.stack([normalize(model.get_audio_embedding_from_data(x.to('cuda'), use_tensor=True).float(), dim=-1)[0]
                         .cpu().numpy() for x in inputs])

    with torch.inference_mode():
        texts = np.stack([normalize(model.get_text_embedding([item['caption']], use_tensor=True).float(), dim=-1)[0]
                          .cpu().numpy() for item in fixture['items']])
        audio = extract()
        if not np.isfinite(audio).all() or not np.isfinite(texts).all():
            raise ValueError('CLAP produced non-finite embeddings')
        pred_score, gold_score = (audio * texts).sum(1), (gold_audio * gold_text).sum(1)
        gates = {'max_score_delta': float(np.abs(pred_score - gold_score).max()),
                 'spearman': float(spearmanr(pred_score, gold_score).statistic),
                 'min_audio_cosine': float((audio * gold_audio).sum(1).min()),
                 'min_text_cosine': float((texts * gold_text).sum(1).min())}
        parity = (gates['max_score_delta'] <= 1e-3 and gates['spearman'] >= 0.995
                  and min(gates['min_audio_cosine'], gates['min_text_cosine']) >= 0.999)
        print(json.dumps({'stage': 'scorer_parity', 'pass': parity, 'gates': gates,
                          'torch': str(torch.__version__), 'transformers': transformers.__version__,
                          'cuda_matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
                          'cudnn_tf32': torch.backends.cudnn.allow_tf32,
                          'checkpoint_sha256': config['sha256'], 'device': torch.cuda.get_device_name(),
                          'fixture_sha256': C.sha256_file(root / 'fixture.json'),
                          'reference': 'CLAP audio/text evaluation only; no PaSST or FAD reference distribution used'}), flush=True)
        if not parity:
            return False
        began = time.monotonic()
        batches = []
        while len(batches) < 3 or time.monotonic() - began < seconds:
            batch_start = time.monotonic()
            observed = extract()
            elapsed = time.monotonic() - batch_start
            sample = check_host_limits(root)
            if not np.isfinite(observed).all() or float((observed * audio).sum(1).min()) < 0.999:
                raise RuntimeError('Cross-batch embedding stability gate failed')
            batches.append(elapsed)
            if len(batches) % 10 == 0:
                print(json.dumps({'stage': 'progress', 'batches': len(batches), 'host': sample}), flush=True)
        initial, final = np.median(batches[:3]), np.median(batches[-3:])
        stable = final <= initial / 0.85
        print(json.dumps({'stage': 'sustained_stability', 'pass': bool(stable and seconds >= 1200),
                          'seconds': time.monotonic() - began, 'batches': len(batches),
                          'warm_clips_per_second': float(32 / initial), 'final_clips_per_second': float(32 / final),
                          'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2**20,
                          'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2**20, 'host': sample}), flush=True)
    return bool(stable)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('--seconds', type=int, default=0, choices=(0, 1200, 1500, 1800))
    parser.add_argument('--disable-tf32', action='store_true')
    args = parser.parse_args()
    if not run(args.fixture, args.weights, args.seconds, args.disable_tf32):
        raise SystemExit(2)
