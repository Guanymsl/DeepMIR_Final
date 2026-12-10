"""Controlled local perturbations of existing 30-second recordings."""
import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal, stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tnft.runtime import GCCA, ROOT, json_write
from gcca.evaluation.captions import mentions_vocals


KINDS = ("clipping", "noise", "dropout", "silence", "rhythm", "shift", "repetition",
         "spectral", "transition")
CONTROLS = ("sham", "gain", "soft_fade")
DURATIONS = (.5, 1, 2, 3, 5)
SOURCE_GROUPS = ("base30", "G2_30", "LC2v2_30")
SR = 48000


def seed(*items):
    return int.from_bytes(hashlib.sha256(repr(items).encode()).digest()[:8], "little")


def sources():
    deepmir = Path(os.environ.get("DEEPMIR_ROOT", GCCA.parent / "deepmir"))
    split = json.loads((deepmir / "data/musiccaps/split_seed0.json").read_text())
    words = {p["ytid"]: p["caption"] for p in split["test"]}
    groups = [deepmir / "runs/eval" / model / "audio" for model in SOURCE_GROUPS]
    keys = {p.name.rsplit("_k", 1)[0] for p in groups[0].glob("*.wav")}
    ordered = sorted(keys, key=lambda x: seed("localization-source", x))
    for i, name in enumerate(ordered):
        caption = words.get(name.split("_", 1)[1], "")
        for g, folder in enumerate(groups):
            path = folder / f"{name}_k{(i+g)%2}.wav"
            if not path.is_file():
                raise FileNotFoundError(path)
            yield i, g, name, caption, path


def alter(wave, kind, start, seconds, severity, rng):
    first = round(start * SR)
    length = round(seconds * SR)
    stop = first + length
    original = wave[:, first:stop]
    if kind == "sham":
        patch = original.copy()
    elif kind == "gain":
        patch = original * (.84 if severity == 1 else 1.16)
    elif kind == "soft_fade":
        envelope = 1 - (.22 if severity == 1 else .38) * np.sin(np.linspace(0, np.pi, length))**2
        patch = original * envelope
    elif kind == "clipping":
        level = np.maximum(np.quantile(np.abs(original), .85 if severity == 1 else .60, axis=-1), .003)
        patch = np.clip(original, -level[:, None], level[:, None])
    elif kind == "noise":
        rms = max(.008, float(np.sqrt(np.mean(original**2))))
        patch = original + (.28 if severity == 1 else .65) * rms * rng.standard_normal(original.shape)
    elif kind == "dropout":
        period = round(.10 * SR)
        keep = np.arange(length) % period >= period * (.25 if severity == 1 else .55)
        patch = original * keep[None, :]
    elif kind == "silence":
        patch = original.copy()
        trim = int(length * (.20 if severity == 1 else .08))
        patch[:, trim:length-trim] = 0.
    elif kind == "rhythm":
        parts = np.split(original, 4, axis=-1)
        order = (0, 2, 1, 3) if severity == 1 else (2, 0, 3, 1)
        patch = np.concatenate([parts[i] for i in order], axis=-1)
    elif kind == "shift":
        patch = np.roll(original, round(length * (.18 if severity == 1 else .37)), axis=-1)
    elif kind == "repetition":
        repeats = 2 if severity == 1 else 4
        patch = np.tile(original[:, :length//repeats], (1, repeats))[:, :length]
    elif kind == "spectral":
        cutoff = 4200 if severity == 1 else 1300
        filt = signal.butter(4, cutoff, fs=SR, output="sos")
        patch = signal.sosfiltfilt(filt, original, axis=-1)
    elif kind == "transition":
        other = first+7*SR if stop+7*SR < wave.shape[-1] else first-7*SR
        patch = wave[:, other:other+length] * (.70 if severity == 1 else 1.35)
    else:
        raise ValueError(kind)
    # All variants get identical edge handling. Sham remains exactly equal.
    ramp_length = min(round(.012 * SR), length//2)
    ramp = np.ones(length)
    ramp[:ramp_length] = np.linspace(0, 1, ramp_length)
    ramp[-ramp_length:] = ramp[:ramp_length][::-1]
    out = wave.copy()
    out[:, first:stop] = np.clip(original + (patch-original)*ramp, -1, 1)
    return out


def plan(row, kind, index):
    prompt_index, family, name, _, _ = row
    number = 3*prompt_index+family
    duration = DURATIONS[(number+index) % 5]
    region = ((number//5)+index) % 3
    severity = 1 + ((number//15)+index) % 2
    rng = np.random.default_rng(seed("perturbation", name, family, kind))
    left, right = ((.25, 8.75), (10., 20.), (21., 29.75))[region]
    start = round(rng.uniform(left, right-duration)*4)/4
    return start, duration, region, severity


def detection(drop, t0, duration):
    k = np.arange(len(drop))
    stop = t0+duration
    overlap = np.maximum(0, np.minimum(k+1, stop)-np.maximum(k,t0))
    yes = overlap > 0
    outside = ((k+1 <= t0-2) | (k >= stop+2))
    rank = np.argsort(-drop, kind="stable")
    rank_group = stats.rankdata(drop)
    auc = (rank_group[yes].sum()-yes.sum()*(yes.sum()+1)/2)/(yes.sum()*(~yes).sum())
    precision = np.cumsum(yes[rank])/np.arange(1,len(rank)+1)
    errors = abs((k+.5)-(t0+duration/2))
    top = rank[:yes.sum()]
    peak = max(float(drop.max()), 0.)
    return {"inside_drop":float(np.average(drop,weights=overlap)), "outside_drop":float(drop[outside].mean()),
            "contrast":float(np.average(drop,weights=overlap)-drop[outside].mean()),
            "peak_error_seconds":float(errors[rank[0]]),"hit_at_1":bool(yes[rank[0]]),
            "hit_at_3":bool(yes[rank[:3]].any()),
            "chance_hit_at_1":float(yes.mean()),
            "chance_hit_at_3":1-math.comb(int((~yes).sum()), 3)/math.comb(len(k),3),
            "auroc":float(auc),"auprc":float(precision[yes[rank]].mean()),
            "overlap_iou":float(yes[top].sum()/(2*yes.sum()-yes[top].sum())),
            "width_half_max":int((drop >= .5*peak).sum()) if peak > 1e-8 else 0,
            "alert_gt_025":bool(peak > .25)}


def worker(shard, shards, device, limit, threads):
    import torch
    from gcca.reward_model.scorer import RewardScorer
    torch.set_num_threads(threads)
    cfg = json.loads((ROOT/"configs/standard_nft.json").read_text())
    scorer = RewardScorer(GCCA/cfg["reward_checkpoint"], device=device,
                          expected_sha256=cfg["reward_checkpoint_sha256"])
    out = ROOT/"results/weekend/localization"
    rows = list(sources())[shard::shards]
    keys = []
    for row in rows[:limit or None]:
        i,g,name,caption,path = row
        key = f"{name}_{SOURCE_GROUPS[g]}"
        keys.append(key)
        target = out/"samples"/f"{key}.json"
        if target.exists():
            continue
        clock = time.monotonic()
        x,sr = sf.read(path, dtype="float32", always_2d=True)
        if sr != SR or len(x) != 30*SR:
            raise ValueError(f"Expected 30s/48kHz audio: {path}")
        wave = x.T.copy()
        clean, scalar, mask = scorer.score_audio(wave,sr)
        if tuple(clean.shape) != (30,) or not bool(mask.all()):
            raise ValueError("Need 30 valid reward bins")
        clean = clean.numpy()
        rms = np.sqrt(np.mean(wave.reshape(wave.shape[0],30,SR)**2,axis=(0,2)))
        variants = []
        for j,kind in enumerate(KINDS+CONTROLS):
            t0, dur, region, severity = plan(row,kind,j)
            y = alter(wave,kind,t0,dur,severity,np.random.default_rng(seed(key,kind)))
            r,_,m = scorer.score_audio(y,sr)
            if not bool(m.all()) or not torch.isfinite(r).all():
                raise RuntimeError("Invalid perturbed rewards")
            drop = clean-r.numpy()
            variants.append({"kind":kind, "onset":t0,"duration":dur,"region":region, "severity":severity,
                             "drop":drop.tolist(), **detection(drop,t0,dur)})
            if i in (0,13) and g==0 and kind in ("noise","rhythm","spectral","soft_fade","sham"):
                example = out/"examples"/key
                example.mkdir(parents=True,exist_ok=True)
                sf.write(example/"clean.wav",x,sr,subtype="PCM_16")
                sf.write(example/f"{kind}.wav",y.T,sr,subtype="PCM_16")
        json_write(target, {"key":key,"prompt_id":name,"caption":caption,
            "mentions_vocals":mentions_vocals(caption),"source_family":SOURCE_GROUPS[g],"clean":clean.tolist(),
            "clean_R":scalar,"rms_by_second":rms.tolist(),"rm_sha256":scorer.sha256,"variants":variants,
            "seconds":time.monotonic()-clock})
        print(key,round(time.monotonic()-clock,2),flush=True)
    json_write(out/f"shard_{shard}.json",{"keys":keys,"device":device})


def bootstrap(rows, value):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["prompt_id"]].append(value(row))
    a=np.array([np.mean(v) for v in groups.values()])
    means=a[np.random.default_rng(124992).integers(len(a),size=(2000,len(a)))].mean(axis=1)
    return {"mean":float(a.mean()),"ci95":np.quantile(means,[.025,.975]).tolist(),
            "n_prompts":len(a),"n_perturbations":len(rows)}


def summarize():
    out=ROOT/"results/weekend/localization"
    samples = [json.loads(p.read_text()) for p in sorted((out/"samples").glob("*.json"))]
    if not samples:
        raise RuntimeError("Need finished localization samples")
    rows = [dict(v,prompt_id=s["prompt_id"],vocal=s["mentions_vocals"]) for s in samples for v in s["variants"]]
    tests = [r for r in rows if r["kind"] in KINDS]
    controls = {k:bootstrap([r for r in rows if r["kind"]==k],lambda r:r["alert_gt_025"]) for k in CONTROLS}
    # Fixed primary subset. 0.5s is a generalization stress test for a 5s context reward.
    primary = [r for r in tests if 1 <= r["duration"] <= 3]
    main = {"contrast":bootstrap(primary,lambda r:r["contrast"]),
            "hit_at_3_gain":bootstrap(primary,lambda r:r["hit_at_3"]-r["chance_hit_at_3"])}
    passed = (len(samples)>=100 and main["contrast"]["ci95"][0]>0 and
              main["hit_at_3_gain"]["mean"]>=.15 and main["hit_at_3_gain"]["ci95"][0]>0)
    def mean_metrics(block):
        metrics=("inside_drop","outside_drop","contrast","peak_error_seconds","hit_at_1","hit_at_3",
                 "auroc","auprc","overlap_iou","width_half_max","alert_gt_025")
        return {"n":len(block), **{m:float(np.mean([r[m] for r in block])) for m in metrics}}
    by_kind = {k:mean_metrics([r for r in rows if r["kind"]==k]) for k in KINDS+CONTROLS}
    groups = {f"seconds_{d}":mean_metrics([r for r in tests if r["duration"]==d]) for d in DURATIONS}
    groups.update({f"severity_{s}":mean_metrics([r for r in tests if r["severity"]==s]) for s in (1,2)})
    groups.update({f"region_{s}":mean_metrics([r for r in tests if r["region"]==s]) for s in (0,1,2)})
    quiet_diagnostic=[]
    for row in samples:
        rms=np.array(row["rms_by_second"])
        r=np.array(row["clean"])
        quiet_diagnostic.append({"prompt_id":row["prompt_id"],"tail_reward_delta":float(r[-3:].mean()-r[10:23].mean()),
            "tail_to_middle_rms":float(rms[-3:].mean()/max(rms[10:23].mean(),1e-6)),
            "quiet_middle_to_other_reward":[float(r[4+int(np.argmin(rms[4:25]))]),float(np.median(r[4:25]))],
            "lowest_reward_in_last_3":bool(r.argmin()>=27)})
    result={"clips":len(samples),"prompts":len({s["prompt_id"] for s in samples}),"primary":main,
            "localization_gate":passed,"controls":controls,"by_kind":by_kind,"slices":groups,
            "tail_and_quiet_observations":quiet_diagnostic,
            "scope":"Artificial perturbations; unannotated natural quiet, fades and transitions are observational."}
    json_write(out/"summary.json",result)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    regions=np.arange(-10,11)
    band=[]
    for k in KINDS+CONTROLS:
        matches=[r for r in rows if r["kind"]==k]
        aligned=[]
        for r in matches:
            idx=regions+math.floor(r["onset"])
            aligned.append(np.where((idx>=0)&(idx<30),np.array(r["drop"])[idx.clip(0,29)],np.nan))
        band.append(np.nanmean(aligned,axis=0))
    fig,ax=plt.subplots(figsize=(8,5))
    image=ax.imshow(band,aspect="auto",extent=(-10.5,10.5,len(band)-.5,-.5),cmap="coolwarm")
    ax.set(yticks=np.arange(len(band)),yticklabels=KINDS+CONTROLS,xlabel="Seconds relative to perturbation onset",
           title="Frozen AIME RM response to localized audio changes")
    ax.axvline(0,color="black",linewidth=.8)
    fig.colorbar(image,ax=ax,label="Clean reward − perturbed reward")
    fig.tight_layout()
    fig.savefig(out/"reward_response_heatmap.png",dpi=150)
    plt.close(fig)
    print(json.dumps({"n":len(samples),"localization_gate":passed,"primary":main,"controls":controls}),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=2)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--summarize",action="store_true")
    a=parser.parse_args()
    if a.summarize: summarize()
    else: worker(a.shard,a.shards,a.device,a.limit,a.threads)
