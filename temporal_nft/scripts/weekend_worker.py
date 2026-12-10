"""Finite weekend batches. Decisions use fixed development captions and time budgets."""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tnft.runtime import ROOT,json_write
from research_matrix import CORE


DIR=ROOT/"results/weekend"
TRAIN_DEADLINE=datetime(2026,12,13,10,tzinfo=timezone.utc).timestamp()
EVAL_DEADLINE=datetime(2026,12,13,12,tzinfo=timezone.utc).timestamp()
TOOL=Path(sys.executable)
MAIN=("A3","A7","B1")
PILOT_RATE=(10.,16.,16.)


def completed(tag):
    return (ROOT/"results"/tag/"summary.json").exists()


class Worker:
    def __init__(self,lane,phase):
        self.lane,self.phase=lane,phase
        self.seed=42+lane
        self.events=[]
        self.identity=f"lane{lane}_{phase}"
        self.last_rate=PILOT_RATE[lane]

    def write(self, **record):
        self.events.append({"unix_time":time.time(),**record})
        json_write(DIR/"operations"/(self.identity+".json"),self.events)
        print(json.dumps(self.events[-1]),flush=True)

    def train(self, id_, label, seed, updates, *, parent=None, reward="aime", overrides=None,
              milestones=(), compute_seconds=None):
        tag=f"weekend_{label}_{id_}_s{seed}_lane{self.lane}"
        out=ROOT/"results"/tag
        if completed(tag):
            return out
        cfg=json.loads((ROOT/"configs/standard_nft.json").read_text())
        cfg.update(seed=seed,updates=updates)
        cfg.update(overrides or {})
        resumed_updates=0
        logfile=(out if out.exists() else ROOT/"results"/(parent or "unstarted"))/"train_log.jsonl"
        if logfile.exists():
            lines=logfile.read_text().splitlines()
            if lines:
                resumed_updates=json.loads(lines[-1])["update"]
        estimated=1.15*self.last_rate*(updates-resumed_updates)*max(1.,1.+.17*(cfg["train_timesteps_per_sample"]-4))
        if time.time()+estimated+600>=TRAIN_DEADLINE:
            self.write(task=tag,status="skipped_deadline",estimated_remaining_seconds=estimated)
            return None
        config_path=DIR/"configs"/(tag+".json")
        json_write(config_path,cfg)
        method=CORE[id_]
        cmd=[str(TOOL),"scripts/train.py","--config",str(config_path),"--method",method,
             "--placebo","temporal_permutation" if id_=="B1" else "none","--reward",reward,
             "--tag",tag,"--validation-prompts","0","--deadline-epoch",str(TRAIN_DEADLINE)]
        if milestones:
            cmd.extend(["--milestones",*map(str,milestones)])
        if compute_seconds is not None:
            cmd.extend(["--compute-checkpoint-seconds",str(compute_seconds)])
        if (out/"state.pt").is_file():
            cmd.append("--resume")
        elif parent:
            if not completed(parent):
                self.write(task=tag,status="skip_missing_source",source=parent)
                return None
            cmd.extend(["--fork-from",parent])
        start=time.monotonic()
        result=subprocess.run(cmd,check=False)
        seconds=time.monotonic()-start
        complete=completed(tag)
        self.write(task=tag,status="complete" if complete else "incomplete",
                   exit_code=result.returncode,elapsed_seconds=seconds)
        if complete and cfg["train_timesteps_per_sample"]==4 and updates>resumed_updates:
            self.last_rate=max(PILOT_RATE[self.lane],seconds/(updates-resumed_updates))
        return out if complete else None

    def evaluate(self,seed,items,split="validation",duration=30):
        if not items or time.time()>=EVAL_DEADLINE:
            return
        command=[str(TOOL),"scripts/weekend_eval.py","--seed",str(seed),"--split",split,
                 "--duration",str(duration),"--items",json.dumps({k:str(v) for k,v in items.items()}),
                 "--deadline",str(EVAL_DEADLINE)]
        result=subprocess.run(command,check=False)
        self.write(task=f"{split}_s{seed}_{duration}s",labels=list(items),exit_code=result.returncode)

    def val(self,id_,label):
        path=DIR/"validation"/f"s{self.seed}_30s"/label/"scores.json"
        if not path.exists():
            return None
        value=json.loads(path.read_text())
        return value["paired_delta"]

    def formal(self,id_):
        return f"formal_{id_}_s{self.seed}_lane{self.lane}"

    def extra_seed(self):
        if self.lane==2:
            return
        seed=45+self.lane
        items={}
        for id_ in MAIN:
            out=self.train(id_,"confirm640",seed,160,milestones=(40,80,120,160))
            if out:
                items[id_]=out/"state.pt"
        self.evaluate(seed,items,split="test")

    def first(self,localization):
        anchors={f"formal640_{id_}":ROOT/"results"/self.formal(id_)/"state.pt"
                 for id_ in MAIN if completed(self.formal(id_))}
        self.evaluate(self.seed,anchors)
        if self.lane in (0,1):
            self.extra_seed()

        lengths=MAIN if localization else ("A3",) if self.lane==0 else ()
        for id_ in lengths:
            out=self.train(id_,"budget2560",self.seed,640,parent=self.formal(id_),milestones=(320,640))
            if out:
                self.evaluate(self.seed,{f"budget{n*4}_{id_}":out/"milestones"/f"update_{n:04d}.pt"
                                         for n in (320,640)})

        if self.lane in (0,2):
            for id_ in ("A3","A7") if localization or self.lane==0 else ("A3",):
                if not completed(self.formal(id_)):
                    continue
                old=json.loads((ROOT/"results"/self.formal(id_)/"summary.json").read_text())
                out=self.train(id_,"t16",self.seed,160,overrides={"train_timesteps_per_sample":16},
                               milestones=(40,80,120,160),compute_seconds=old["elapsed_seconds"])
                if out:
                    items={f"t16_640_{id_}":out/"state.pt"}
                    marker=out/"milestones/compute_matched.pt"
                    if marker.exists():
                        items[f"t16_compute_{id_}"]=marker
                    self.evaluate(self.seed,items)
        if self.lane==0:
            ref=self.val("A3","budget2560_A3") or self.val("A3","formal640_A3")
            if ref is None or ref["R"]<.02:
                anchor=f"screen_A3_s42_lane0"
                items={"lr_1_A3":ROOT/"results"/anchor/"state.pt"} if completed(anchor) else {}
                for rate in (.25,.5,2.):
                    out=self.train("A3",f"lr{rate:g}",self.seed,40,overrides={"learning_rate":1e-5*rate})
                    if out:
                        items[f"lr_{rate:g}_A3"]=out/"state.pt"
                self.evaluate(self.seed,items)
        if not localization and self.lane==2:
            # Well-defined synthetic reward gives an optimization control when
            # AIME localization is unreliable or still unresolved.
            for id_ in MAIN:
                self.train(id_,"rms640",self.seed,160,reward="synthetic",milestones=(40,80,160))

    def should_extend(self,budget,previous):
        recent={i:self.val(i,f"budget{budget}_{i}") for i in MAIN}
        prior={i:self.val(i,f"budget{previous}_{i}" if previous>640 else f"formal640_{i}") for i in MAIN}
        if not all(recent.values()) or not all(prior.values()):
            return False
        aligned=recent["A7"]["bottom10"]-max(recent["A3"]["bottom10"],recent["B1"]["bottom10"])
        absolute=recent["A7"]["R"]-prior["A7"]["R"]
        stable_clap=recent["A7"]["CLAP_center10s"]>=-.01
        return stable_clap and (aligned>=.02 or absolute>=.02)

    def second(self,localization):
        extends=localization and self.should_extend(2560,640)
        self.write(task="budget_5120_gate",eligible=bool(extends),criterion="validation only")
        if extends:
            for id_ in MAIN:
                parent=f"weekend_budget2560_{id_}_s{self.seed}_lane{self.lane}"
                out=self.train(id_,"budget5120",self.seed,1280,parent=parent,milestones=(1280,))
                if out:
                    self.evaluate(self.seed,{f"budget5120_{id_}":out/"state.pt"})
            wall=1.15*3*1280*self.last_rate+1800
            if self.lane==0 and localization and self.should_extend(5120,2560) and time.time()+wall<TRAIN_DEADLINE:
                for id_ in MAIN:
                    parent=f"weekend_budget5120_{id_}_s{self.seed}_lane{self.lane}"
                    out=self.train(id_,"budget10240",self.seed,2560,parent=parent,milestones=(1920,2560))
                    if out:
                        self.evaluate(self.seed,{f"budget10240_{id_}":out/"state.pt"})
        if self.lane==1 and localization:
            for id_ in ("A5","A7"):
                out=self.train(id_,"noise_half_sd",self.seed,160,
                               overrides={"reward_noise":{"kind":"gaussian","strength":.5}})
                if out:
                    self.evaluate(self.seed,{f"noise_half_sd_{id_}":out/"state.pt"})
            out=self.train("A7","coarse_multiscale",self.seed,160,overrides={"smoothing":"coarse_multiscale"})
            if out:
                self.evaluate(self.seed,{"coarse_multiscale_A7":out/"state.pt"})
        if self.lane==0:
            ref=self.val("A3","budget2560_A3")
            if ref and ref["R"]<.02:
                out=self.train("A3","old_policy_hard_update",self.seed,160,overrides={"old_decay_type":0})
                if out:
                    self.evaluate(self.seed,{"old_policy_hard_update_A3":out/"state.pt"})
            t16=self.val("A3","t16_640_A3")
            t4=self.val("A3","formal640_A3")
            if t16 and t4 and t16["R"]-t4["R"]>=.02:
                for id_ in ("A3","A7"):
                    out=self.train(id_,"t8",self.seed,160,overrides={"train_timesteps_per_sample":8})
                    if out:
                        self.evaluate(self.seed,{f"t8_640_{id_}":out/"state.pt"})
        if self.lane==2 and time.time()+3600<EVAL_DEADLINE:
            arms={id_:ROOT/"results"/self.formal(id_)/"state.pt" for id_ in MAIN if completed(self.formal(id_))}
            for duration in (10,60):
                self.evaluate(self.seed,arms,split="test",duration=duration)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--lane",type=int,choices=(0,1,2),required=True)
    parser.add_argument("--phase",choices=("first","second"),required=True)
    args=parser.parse_args()
    worker=Worker(args.lane,args.phase)
    path=DIR/"localization/summary.json"
    localization=bool(path.exists() and json.loads(path.read_text())["localization_gate"])
    worker.write(task="localization_decision",passed=localization,available=path.exists())
    getattr(worker,args.phase)(localization)
