"""Collect training curves and screen comparisons for the reproducibility report."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from tnft.runtime import ROOT, json_write


def main():
    result=ROOT/"results/research/final"
    result.mkdir(parents=True,exist_ok=True)
    curves=[];screens={};pos={}
    for folder in sorted((ROOT/"results").glob("*_lane*")):
        if not folder.name.startswith(("screen_","formal_")):
            continue
        log=folder/"train_log.jsonl"
        if not log.exists():
            continue
        data=[json.loads(line) for line in log.read_text().splitlines() if line.endswith("}")]
        for item in data:
            curves.append({"run":folder.name,"update":item["update"],
                "optimizer_updates":item.get("optimizer_updates",item["update"]),
                "generated_samples":item["generated_samples"],"online_group_R":item["R_mean"],
                "training_loop_gpu_hours":item["elapsed_seconds"]/3600,
                "gradient_norm":item["gradient_norm"],"weight_saturation_ratio":item["saturation_ratio"],
                "preservation_error":item["global_preservation_max_error"],
                "reference_velocity_mse":item.get("reference_deviation"),
                "ddpo_transition_kl":item.get("ddpo_reference_transition_kl")})
        if folder.name.startswith("screen_"):
            path=folder/"independent_validation.json"
            if path.exists():
                screens[folder.name]=json.loads(path.read_text())["paired_differences"]
    for lane in range(3):
        folder=ROOT/"results/holdout"/f"lane{lane}_30s"
        if not (folder/"complete.json").exists():
            continue
        for method in ("A3","A7","B1"):
            matched=[]
            for path in (folder/"A0").glob("*.json"):
                if path.name.endswith(".aes.json"):
                    continue
                target=folder/method/path.name
                if target.exists():
                    matched.append(np.array(json.loads(target.read_text())["r"])-json.loads(path.read_text())["r"])
            if matched:
                pos[f"lane{lane}_{method}"]={"n_paired_captions":len(matched),
                    "mean_delta_per_second":np.mean(matched,axis=0).tolist(),
                    "delta_quantiles_per_second":np.quantile(matched,[.1,.5,.9],axis=0).tolist()}
    if curves:
        with (result/"learning_curves.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(curves[0]))
            writer.writeheader()
            writer.writerows(curves)
    json_write(result/"ablation_validation.json",screens)
    json_write(result/"per_position_holdout.json",pos)


if __name__=="__main__":
    main()
