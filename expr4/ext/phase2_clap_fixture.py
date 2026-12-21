"""Stage 32 already-generated D100 WAVs and their frozen CLAP outputs."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def add_bytes(tar, name, content):
    entry = tarfile.TarInfo(name)
    entry.size = len(content)
    tar.addfile(entry, io.BytesIO(content))


def build(root, output):
    source = root / 'ext' / 'X01_cfg_1v7'
    if json.loads((source / 'STATUS.json').read_text())['state'] != 'PASS':
        raise ValueError('X01 is not complete')
    lock_file = root / 'ext' / 'data' / 'LOCK_dev.json'
    dev_file = root / 'ext' / 'data' / 'dev.csv'
    lock = json.loads(lock_file.read_text())
    if sha256(dev_file) != lock['files']['dev.csv']:
        raise ValueError('D100 data lock disagrees with manifest')
    pp = {r['sample_id']: (r['caption'], r['gen_prompt']) for r in read_csv(dev_file)}
    if len(pp) != 100:
        raise ValueError('D100 cohort size changed')
    models = ('base', 'ddpo_u200', 'nft_u200')
    rows = {(r['prompt_id'], r['model']): r for r in read_csv(source / 'manifest.csv')
            if r['block'] == 'main' and float(r['cfg_scale']) == 1 and int(r['steps']) == 50
            and r['model'] in models}
    chosen = [sorted(pp)[int(i)] for i in np.linspace(0, len(pp) - 1, 11)]
    selected = [rows[p, m] for p in chosen for m in models][:32]
    features_path = source / '_features.npz'
    with np.load(features_path, allow_pickle=False) as data:
        index = {str(key): i for i, key in enumerate(data['keys'])}
        positions = [index[f"{r['model']}|cfg1|s50|{r['prompt_id']}|k{int(r['k'])}"] for r in selected]
        gold = io.BytesIO()
        audio, text = data['clap_audio'][positions], data['clap_text'][positions]
        np.savez(gold, gold_audio=audio, gold_text=text)
    contents = []
    with tarfile.open(output, mode='x') as tar:
        for i, row in enumerate(selected):
            wav = (root / row['path']).resolve()
            if not wav.is_relative_to((source / 'audio').resolve()) or sha256(wav) != row['sha256']:
                raise ValueError('WAV is outside the generated X01 audio directory or failed its hash')
            name = f'{i:03d}.wav'
            caption, gen_prompt = pp[row['prompt_id']]
            if hashlib.sha256(gen_prompt.encode()).hexdigest() != row['caption_sha256']:
                raise ValueError('Caption does not match the generation manifest')
            tar.add(wav, arcname=name, recursive=False)
            contents.append({'wav': name, 'sha256': row['sha256'], 'caption': caption,
                             'expected_clip_seconds': 10.0, 'expected_sample_rate': 48000})
        add_bytes(tar, 'gold.npz', gold.getvalue())
        add_bytes(tar, 'fixture.json', json.dumps({'items': contents, 'dataset_lock_sha256': sha256(lock_file),
                  'source_manifest_sha256': sha256(source / 'manifest.csv'),
                  'source_features_sha256': sha256(features_path), 'partition': 'D100 generated WAV only'}).encode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    options = parser.parse_args()
    build(options.root, options.output)
