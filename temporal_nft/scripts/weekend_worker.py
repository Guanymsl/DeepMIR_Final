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
from research_matrix import CORE,arm,screens


DIR=ROOT/"results/weekend"
TRAIN_DEADLINE=datetime(2026,12,13,10,tzinfo=timezone.utc).timestamp()
EVAL_DEADLINE=datetime(2026,12,13,12,tzinfo=timezone.utc).timestamp()
TOOL=Path(sys.executable)
MAIN=("A3","A7","B1")
PILOT_RATE=(10.,16.,16.)
DDPO_COST=1.2  # measured 12/10: DDPO update about 17.4 s vs NFT 16.2 s on a 5070 Ti, plus margin
# Extra paired training seeds for the main A3/A7/B1 comparison, added 12/10 before any
# formal result was available. Lane L takes 47+L, 50+L, ...; each seed stays on one GPU.
FILL_SEEDS=tuple(range(47,83))
# Post-weekend round (docs/BLITZ_2026-12-13.md, docs/CREDIT_THEORY_2026-12-10.md), registered
# 12/10 before any held-out or test score: a gate on the formal held-out A3-A0 picks the branch;
# tiers run in order, seed-major, on every seed with paired A3/A7/B1 test scores on this lane.
BLITZ_TRAIN_DEADLINE=datetime(2026,12,17,10,tzinfo=timezone.utc).timestamp()
BLITZ_EVAL_DEADLINE=datetime(2026,12,17,12,tzinfo=timezone.utc).timestamp()
BLITZ_GATE=.02  # same "Standard NFT is weak" threshold as the weekend optimisation diagnostics
BLITZ_TIERS={
    # Standard NFT learns: test the theory credit against its own placebos and DDPO.
    "theory":(("TH","TH_perm","TH_shift","A1"),
              ("TH_lambda_0.5","TH_lambda_2","A6","A2"),
              ("B2","B5","B6","C_5s")),
    # Standard NFT does not learn: separate step size from gradient noise first.
    "training":(("A3_lr4","TH","TH_lr4"),
                ("TH_perm","TH_perm_lr4","A3_lr10","TH_lr10"),
                ("A1","B2")),
}


def blitz_rows():
    rows={row["id"]:row for row in screens()}
    rows.update({id_:arm(id_,CORE[id_]) for id_ in ("A1","A2","A6")})
    # Theory credit: double-centred (per-position group baseline) and passed through the
    # adjoint of the RM's centred 5 s window (5-tap moving average), lambda 1, mean-preserving.
    theory=dict(smoothing="moving_average",mapping="projection")
    rows["TH"]=arm("TH","double_centered",**theory)
    rows["TH_perm"]=arm("TH_perm","double_centered","temporal_permutation",**theory)
    rows["TH_shift"]=arm("TH_shift","double_centered","shift",**theory)
    for strength in (.5,2):
        rows[f"TH_lambda_{strength:g}"]=arm(f"TH_lambda_{strength:g}","double_centered",
                                             lambda_local=strength,**theory)
    for rate in (4,10):
        lr=dict(learning_rate=1e-5*rate)
        rows[f"A3_lr{rate}"]=arm(f"A3_lr{rate}","standard",**lr)
        rows[f"TH_lr{rate}"]=arm(f"TH_lr{rate}","double_centered",**theory,**lr)
    rows["TH_perm_lr4"]=arm("TH_perm_lr4","double_centered","temporal_permutation",
                            learning_rate=4e-5,**theory)
    return rows


def blitz_branch():
    """Decide once from the formal held-out A3-A0 (mean over training seeds, 30 s, R)."""
    path=DIR/"blitz_gate.json"
    if path.exists():
        return json.loads(path.read_text())
    formal=ROOT/"results/research/final/comparisons.json"
    value,source=None,"none"
    if formal.exists():
        d=json.loads(formal.read_text()).get("duration_results",{}).get("30",{}).get("overall",{})
        d=d.get("A3-A0",{}).get("R",{})
        if d.get("n_training_seeds",0)>=2:
            value,source=float(d["mean"]),"formal_holdout_30s"
    if value is None:
        vals=[json.loads(p.read_text())["paired_delta"]["R"] for p in
              (DIR/"validation"/f"s{42+lane}_30s"/"formal640_A3"/"scores.json" for lane in range(3))
              if p.exists()]
        if vals:
            value,source=float(statistics.mean(vals)),"weekend_validation_formal640"
    # With no evidence at all the registered default is the theory branch.
    branch="theory" if value is None or value>=BLITZ_GATE else "training"
    decision={"branch":branch,"A3_minus_A0_R":value,"source":source,"threshold":BLITZ_GATE}
    # Lanes may start together on different nodes: write a complete file, then hard-link it
    # into place (atomic create-if-absent on the shared filesystem); the first link wins.
    tmp=path.with_name(f".{path.name}.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(decision,indent=2))
    try:
        os.link(tmp,path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink()
    return json.loads(path.read_text())


def completed(tag):
    return (ROOT/"results"/tag/"summary.json").exists()


class Worker:
    def __init__(self,lane,phase):
        self.lane,self.phase=lane,phase
        self.seed=42+lane
        self.events=[]
        self.identity=f"lane{lane}_{phase}"
        self.last_rate=PILOT_RATE[lane]
        blitz=phase=="blitz"
        self.prefix="blitz" if blitz else "weekend"
        self.train_deadline=BLITZ_TRAIN_DEADLINE if blitz else TRAIN_DEADLINE
        self.eval_deadline=BLITZ_EVAL_DEADLINE if blitz else EVAL_DEADLINE

    def write(self, **record):
        self.events.append({"unix_time":time.time(),**record})
        json_write(DIR/"operations"/(self.identity+".json"),self.events)
        print(json.dumps(self.events[-1]),flush=True)

    def train(self, id_, label, seed, updates, *, parent=None, reward="aime", overrides=None,
              milestones=(), compute_seconds=None, method=None, placebo=None):
        tag=f"{self.prefix}_{label}_{id_}_s{seed}_lane{self.lane}"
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
        # last_rate is seconds per 4-sample NFT update; scale by group size and DDPO cost.
        method=method or CORE[id_]
        cost=cfg["group_size"]/4*(DDPO_COST if method in ("ddpo","local_ddpo") else 1.)
        estimated=1.15*self.last_rate*cost*(updates-resumed_updates)*max(1.,1.+.17*(cfg["train_timesteps_per_sample"]-4))
        if time.time()+estimated+600>=self.train_deadline:
            self.write(task=tag,status="skipped_deadline",estimated_remaining_seconds=estimated)
            return None
        config_path=DIR/"configs"/(tag+".json")
        json_write(config_path,cfg)
        placebo=placebo or ("temporal_permutation" if id_=="B1" else "none")
        cmd=[str(TOOL),"scripts/train.py","--config",str(config_path),"--method",method,
             "--placebo",placebo,"--reward",reward,
             "--tag",tag,"--validation-prompts","0","--deadline-epoch",str(self.train_deadline)]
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
            self.last_rate=max(PILOT_RATE[self.lane],seconds/(updates-resumed_updates)/cost)
        return out if complete else None

    def evaluate(self,seed,items,split="validation",duration=30):
        if not items or time.time()>=self.eval_deadline:
            return
        command=[str(TOOL),"scripts/weekend_eval.py","--seed",str(seed),"--split",split,
                 "--duration",str(duration),"--items",json.dumps({k:str(v) for k,v in items.items()}),
                 "--deadline",str(self.eval_deadline)]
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

    def fill(self,localization):
        """Use the remaining weekend GPU time for more 640-sample seeds of A3/A7/B1."""
        for seed in FILL_SEEDS[self.lane::3]:
            items={}
            for id_ in MAIN:
                out=self.train(id_,"confirm640",seed,160,milestones=(40,80,120,160))
                if out is None:
                    break
                items[id_]=out/"state.pt"
            if len(items)<len(MAIN):
                self.write(task=f"fill_stop_s{seed}",completed_arms=list(items))
                return
            self.evaluate(seed,items,split="test")

    def blitz_seeds(self):
        """Seeds on this lane with paired A3/A7/B1 references (formal run or weekend test fold)."""
        seeds=[self.seed] if all(completed(self.formal(id_)) for id_ in MAIN) else []
        extra=((45+self.lane,) if self.lane<2 else ())+FILL_SEEDS[self.lane::3]
        for seed in extra:
            fold=DIR/"test"/f"s{seed}_30s"
            if all((fold/id_/"scores.json").exists() for id_ in MAIN):
                seeds.append(seed)
        return seeds

    def blitz(self,localization):
        rows=blitz_rows()
        seeds=self.blitz_seeds()
        decision=blitz_branch()
        tiers=BLITZ_TIERS[decision["branch"]]
        self.write(task="blitz_plan",seeds=seeds,gate=decision,tiers=[list(t) for t in tiers])
        for tier in tiers:
            for seed in seeds:
                items={}
                if seed==self.seed:
                    # Formal references are re-scored in the weekend test fold for pairing.
                    items.update({id_:ROOT/"results"/self.formal(id_)/"state.pt" for id_ in MAIN})
                for id_ in tier:
                    row=rows[id_]
                    size=row["config"].get("group_size",4)
                    out=self.train(id_,"640",seed,640//size,method=row["method"],
                                   placebo=row["placebo"],overrides=row["config"])
                    if out:
                        items[id_]=out/"state.pt"
                self.evaluate(seed,items,split="test")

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
            if self.lane==0 and localization and self.should_extend(5120,2560) and time.time()+wall<self.train_deadline:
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
        if self.lane==2 and time.time()+3600<self.eval_deadline:
            arms={id_:ROOT/"results"/self.formal(id_)/"state.pt" for id_ in MAIN if completed(self.formal(id_))}
            for duration in (10,60):
                self.evaluate(self.seed,arms,split="test",duration=duration)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--lane",type=int,choices=(0,1,2),required=True)
    parser.add_argument("--phase",choices=("first","second","fill","blitz"),required=True)
    args=parser.parse_args()
    worker=Worker(args.lane,args.phase)
    path=DIR/"localization/summary.json"
    localization=bool(path.exists() and json.loads(path.read_text())["localization_gate"])
    worker.write(task="localization_decision",passed=localization,available=path.exists())
    getattr(worker,args.phase)(localization)
