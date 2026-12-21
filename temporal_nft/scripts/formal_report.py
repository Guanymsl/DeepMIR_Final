"""Aggregate independent training seeds and retain complete per-seed records."""
import csv
import itertools
import json
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from tnft.runtime import ROOT, json_write
from train import seed_for


METRICS=("R","bottom10","worst_second","CLAP_center10s","CLAP_windows","trailing_silent_seconds",
         "temporal_variance","rms","peak","silence_fraction","clipping_ratio","PQ","PC","CE","CU")
COMPARISONS=(("A7","A3"),("A7","B1"),("A7","A4"),("A6","A5"),("A7","A1"),("A7","A2"),
             ("A3","A0"),("A4","A0"),("A5","A0"),("A6","A0"),("A7","A0"),("A1","A0"),("A2","A0"))


def paired_stats(values):
    values=np.asarray(values,dtype=float)
    mean=float(values.mean())
    sd=float(values.std(ddof=1)) if len(values)>1 else None
    interval=[mean-4.3026527299*sd/np.sqrt(3),mean+4.3026527299*sd/np.sqrt(3)] if len(values)==3 else None
    exact=None
    if len(values)==3:
        flips=np.array(list(itertools.product((-1,1),repeat=3)))
        exact=float((np.abs((flips*values).mean(axis=1))>=abs(mean)-1e-12).mean())
    return {"mean":mean,"sd":sd,"t_ci_95":interval,"sign_flip_p":exact,"n_training_seeds":len(values),
            "per_seed":values.tolist()}


def read_models(folder):
    done=folder/"complete.json"
    if not done.exists():
        return {}
    model_ids=json.loads(done.read_text())["models"]
    result={}
    for name in model_ids:
        result[name]={}
        for path in (folder/name).glob("*.json"):
            if path.name.endswith(".aes.json"):
                continue
            row=json.loads(path.read_text())
            aes=path.with_suffix(".aes.json")
            if aes.exists():
                row.update(json.loads(aes.read_text()))
            result[name][row["example_id"]]=row
    return result


def summarize_stratum(lanes, selector):
    metrics={}
    for method,ref in COMPARISONS:
        per_metric={}
        for metric in (*METRICS,"reward_win_rate","embedding_diversity"):
            deltas=[]; sizes=[]
            for lane in lanes:
                ids=[key for key in sorted(set(lane.get(method,{})) & set(lane.get(ref,{})))
                     if selector(lane[method][key])]
                pairs=[(lane[method][key],lane[ref][key]) for key in ids]
                if metric=="reward_win_rate":
                    vals=[1. if x["R"]>y["R"] else .5 if x["R"]==y["R"] else 0. for x,y in pairs]
                elif metric=="embedding_diversity":
                    if len(pairs)<2:
                        continue
                    left,right=[np.asarray([pair[side]["audio_embedding"] for pair in pairs]) for side in (0,1)]
                    # Mean off-diagonal cosine distance in O(n*d).
                    def diversity(a):
                        n=len(a)
                        return float(1-((a.sum(0)**2).sum()-n)/(n*(n-1)))
                    vals=[diversity(left)-diversity(right)]
                else:
                    if not all(metric in x and metric in y for x,y in pairs):
                        continue
                    vals=[x[metric]-y[metric] for x,y in pairs]
                if vals:
                    deltas.append(float(np.mean(vals)))
                    sizes.append(len(pairs))
            if deltas:
                per_metric[metric]={**paired_stats(deltas),"paired_captions_per_seed":sizes}
        if per_metric:
            metrics[f"{method}-{ref}"]=per_metric
    return metrics


def holm_primary(rows):
    # The family stays at 12 tests; a missing comparison (e.g. a skipped DDPO arm) counts as p=1.
    tests=[]
    for arm,ref in COMPARISONS[:6]:
        for metric in ("R","bottom10"):
            r=rows.get(f"{arm}-{ref}",{}).get(metric)
            ok=r is not None and r.get("sign_flip_p") is not None
            tests.append((r["sign_flip_p"] if ok else 1., r if ok else None))
    previous=0.
    for i,(p,r) in enumerate(sorted(tests,key=lambda x:x[0])):
        previous=max(previous,min(1.,(len(tests)-i)*p))
        if r is not None:
            r["holm_p_primary_family"]=previous
            r["holm_family_size"]=len(tests)
            r["holm_missing_tests"]=sum(x[1] is None for x in tests)


def listening_package(models, folder):
    source=ROOT/"results/holdout/lane1_30s"
    if (folder/"listening_admin/answer_key.json").exists():
        return
    candidates=[row for row in models.get("A0",{}).values() if not row["vocal_caption"]]
    group=["A0","A3","A7","B1"]
    picks=sorted(candidates,key=lambda row:seed_for("blind_prompts",row["example_id"]))[:12]
    if len(picks)!=12 or not all(name in models for name in group):
        return
    blinded=[];key=[]
    for i,pick in enumerate(picks,1):
        task=f"task_{i:02d}"
        target=folder/"listening"/task
        target.mkdir(parents=True,exist_ok=True)
        ident=pick["example_id"]
        ordering=random.SystemRandom().sample(group,len(group))
        for j,name in enumerate(ordering,1):
            filename=f"sample_{j}.wav"
            shutil.copyfile(source/name/(ident+".wav"),target/filename)
            key.append({"task":task,"file":filename,"model":name})
        blinded.append({"task":task,"caption":pick["caption"],"duration":30})
    json_write(folder/"listening/tasks.json",blinded)
    json_write(folder/"listening_admin/answer_key.json",key)


def main():
    out=ROOT/"results/research/final"
    out.mkdir(parents=True,exist_ok=True)
    result={};missing=[]
    for duration in (30,15,45):
        lanes=[read_models(ROOT/"results/holdout"/f"lane{lane}_{duration}s") for lane in range(3)]
        missing.extend(f"lane{lane}_{duration}s" for lane,data in enumerate(lanes) if not data)
        overall=summarize_stratum(lanes,lambda _:True)
        if duration==30:
            holm_primary(overall)
        genres=sorted({g for lane in lanes for row in lane.get("A0",{}).values() for g in row["genre_tags"]})
        result[str(duration)]={"overall":overall,
            "with_vocal_descriptions":summarize_stratum(lanes,lambda r:r["vocal_caption"]),
            "other_descriptions":summarize_stratum(lanes,lambda r:not r["vocal_caption"]),
            "genres":{g:summarize_stratum(lanes,lambda r,g=g:g in r["genre_tags"]) for g in genres}}
        if duration==30:
            listening_package(lanes[1],out)
    aes_missing=[lane for lane in range(3)
                 if not (ROOT/"results/holdout"/f"lane{lane}_30s/audiobox_complete.json").exists()]
    json_write(out/"comparisons.json",{"duration_results":result,"missing_holdout":missing,
               "missing_audiobox_lanes":aes_missing,"training_seeds":[42,43,44],
               "interval_method":"t interval on three paired training-seed means",
               "caveat":"Inference at n=3 is low-powered; caption count is not the number of training runs.",
               "human_listening":"materials only", "additional_reward":"requires teammate reward checkpoint"})
    with (out/"paired_30s.csv").open("w",encoding="utf-8",newline="") as f:
        cols=("contrast","metric","mean","sd","t_ci_95","sign_flip_p","holm_p_primary_family",
              "n_training_seeds","per_seed","paired_captions_per_seed")
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        for contrast,metrics in result["30"]["overall"].items():
            for metric,values in metrics.items():
                writer.writerow({"contrast":contrast,"metric":metric,**values})
    print(json.dumps({"missing_holdout":missing,"missing_audiobox":aes_missing,"report":str(out)},ensure_ascii=False))
    if missing or aes_missing:
        raise SystemExit(1)


if __name__=="__main__":
    main()
