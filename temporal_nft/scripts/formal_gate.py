"""Short GPU checks before spending the complete comparison budget."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tnft.runtime import ROOT, json_write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--task",choices=("ddpo","holdout"),required=True)
    args=parser.parse_args()
    if args.task=="holdout":
        subprocess.run([sys.executable,"scripts/holdout.py","--lane","0","--smoke"],check=True)
        return
    cfg=json.loads((ROOT/"configs/standard_nft.json").read_text())
    cfg["updates"]=2
    conf=ROOT/"results/research/configs/ddpo_smoke.json"
    json_write(conf,cfg)
    for method in ("ddpo","local_ddpo"):
        tag=f"formal_smoke_{method}"
        if (ROOT/"results"/tag/"summary.json").exists():
            continue
        cmd=[sys.executable,"scripts/train.py","--config",str(conf),"--method",method,
             "--validation-prompts","0","--tag",tag]
        if (ROOT/"results"/tag/"state.pt").exists():
            cmd.append("--resume")
        subprocess.run(cmd,check=True)
        logs=[json.loads(line) for line in (ROOT/"results"/tag/"train_log.jsonl").read_text().splitlines()]
        if len(logs)!=2 or logs[-1]["optimizer_updates"]!=4 or logs[-1]["generated_samples"]!=8:
            raise RuntimeError(f"Invalid DDPO smoke counters for {method}")
    json_write(ROOT/"results/research/ddpo_smoke.json",{"passed":True})


if __name__=="__main__":
    main()
