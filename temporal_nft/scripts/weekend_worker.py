"""Finite weekend batches. Decisions use fixed development captions and time budgets."""
import argparse
import json
import math
import os
import signal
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
# Round to Monday 12/14 (docs/PLAN_TO_MONDAY_2026-12-11.md), registered 12/11 after the weekend
# long runs showed 640-sample results do not carry to 2560 (A7 collapsed). Replaces the fill.
MONDAY_TRAIN_DEADLINE=datetime(2026,12,13,23,30,tzinfo=timezone.utc).timestamp()
MONDAY_EVAL_DEADLINE=datetime(2026,12,14,1,tzinfo=timezone.utc).timestamp()
MONDAY_DDPO_RATES=(("lr1e-4",1e-4),("lr3e-4",3e-4))
# A6 counts as collapsed (Phase B then runs A3 only) below this validation R at 2560 samples or
# above this mean reference deviation over its last 80 extension updates (A7 reached 0.27 at 400).
MONDAY_COLLAPSE_R=-.3
MONDAY_COLLAPSE_DEVIATION=.05
# One 300-caption test label costs about 75 update-times (12 min on the 5090 at ~10 s/update,
# 21 min on a 5070 Ti at ~16 s/update, measured in the fill).
MONDAY_TEST_LABEL_UPDATES=75
# Rubric-calibrated baselines (docs/RUBRIC_CALIBRATION.md, registered 12/12 before any R1/R2
# result): lane 0 only, inserted into Phase B before the first seed that still needs training.
# A run starts only if its estimate ends before RUBRIC_DEADLINE, which leaves lane 0 time for
# at least three more Phase B seeds (about 6.1 h each on the 5090).
RUBRIC_DEADLINE=datetime(2026,12,13,4,30,tzinfo=timezone.utc).timestamp()
# Matched-gradient pilot (docs/report_parts/gradient.md §0): one time-boxed attempt on lane 0.
MATCHED_PILOT_SECONDS=2400
RUBRIC_SEED=42
RUBRIC_ARMS={"A3":("standard","none"),"A6":("double_centered","none"),
             "A6_perm":("double_centered","temporal_permutation")}
# Conservative seconds per optimizer update on the 5090 until a finished run of the same
# config gives a measured median (C-class estimates from the R0 t=4/8/16 runs).
RUBRIC_RATE={"r1":14.,"r2":320.,"ddpo_smoke":30.,"a8":12.}


def rubric_cfg(name):
    return json.loads((ROOT/"configs"/f"rubric_{name}.json").read_text())


def measured_rate(tag):
    """Median wall seconds per update in a run's log, or None."""
    log=ROOT/"results"/tag/"train_log.jsonl"
    if not log.exists():
        return None
    values=[]
    for line in log.read_text().splitlines():
        try:
            values.append(json.loads(line)["update_seconds"])
        except (json.JSONDecodeError,KeyError):
            continue
    return statistics.median(values) if values else None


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
        self.prefix=phase if phase in ("blitz","monday") else "weekend"
        self.rubric_done=False
        self.train_deadline,self.eval_deadline={
            "blitz":(BLITZ_TRAIN_DEADLINE,BLITZ_EVAL_DEADLINE),
            "monday":(MONDAY_TRAIN_DEADLINE,MONDAY_EVAL_DEADLINE),
        }.get(phase,(TRAIN_DEADLINE,EVAL_DEADLINE))

    def write(self, **record):
        self.events.append({"unix_time":time.time(),**record})
        json_write(DIR/"operations"/(self.identity+".json"),self.events)
        print(json.dumps(self.events[-1]),flush=True)

    def train(self, id_, label, seed, updates, *, parent=None, reward="aime", overrides=None,
              milestones=(), compute_seconds=None, method=None, placebo=None,
              fit_by=None, seconds_per_update=None):
        tag=f"{self.prefix}_{label}_{id_}_s{seed}_lane{self.lane}"
        out=ROOT/"results"/tag
        if completed(tag):
            return out
        if (out/"abort.json").exists():
            # A safety abort (train.py) is final for this run; never resume it.
            self.write(task=tag,status="aborted",abort=json.loads((out/"abort.json").read_text()))
            return None
        cfg=json.loads((ROOT/"configs/standard_nft.json").read_text())
        cfg.update(seed=seed,updates=updates)
        cfg.update(overrides or {})
        resumed_updates=0
        logfile=(out if out.exists() else ROOT/"results"/(parent or "unstarted"))/"train_log.jsonl"
        if logfile.exists():
            # The last complete row; a half-written tail line (crash mid-write) is skipped.
            for line in reversed(logfile.read_text().splitlines()):
                try:
                    resumed_updates=int(json.loads(line)["update"])
                    break
                except (json.JSONDecodeError,KeyError,TypeError,ValueError):
                    continue
        # last_rate is seconds per 4-sample NFT update; scale by group size and DDPO cost.
        method=method or CORE[id_]
        cost=cfg["group_size"]/4*(DDPO_COST if method in ("ddpo","local_ddpo","segment_ddpo") else 1.)
        if seconds_per_update is not None:
            estimated=1.15*seconds_per_update*(updates-resumed_updates)
        else:
            estimated=1.15*self.last_rate*cost*(updates-resumed_updates)*max(1.,1.+.17*(cfg["train_timesteps_per_sample"]-4))
        if time.time()+estimated+600>=min(self.train_deadline,fit_by or self.train_deadline):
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
        status="complete" if complete else "aborted" if (out/"abort.json").exists() else "incomplete"
        self.write(task=tag,status=status,exit_code=result.returncode,elapsed_seconds=seconds)
        # Only R0-shaped runs long enough to amortise the model load calibrate the Phase B rate.
        r0_shaped=(cfg["train_timesteps_per_sample"]==4 and cfg["steps"]==50
                   and cfg.get("prompts_per_update",1)==1)
        # Rubric-block runs carry their own rate (seconds_per_update) and never calibrate Phase B.
        if complete and r0_shaped and seconds_per_update is None and updates-resumed_updates>=40:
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

    def extend(self,id_,seed,parent,**kwargs):
        """Continue a completed 160-update (640-sample) run to 640 updates (2560 samples)."""
        return self.train(id_,"budget2560",seed,640,parent=parent,milestones=(320,640),**kwargs)

    def monday(self,localization):
        self.monday_long()
        self.monday_seeds_round()

    def monday_long(self):
        """Phase A: A6 (and A5 on lane 0) at 2560 samples from the formal runs; DDPO learning rates."""
        seed=self.seed
        long={}
        for id_ in ("A6","A5") if self.lane==0 else ("A6",):
            out=self.extend(id_,seed,self.formal(id_))
            if out:
                long[id_]=out
                self.evaluate(seed,{f"budget{n*4}_{id_}":out/"milestones"/f"update_{n:04d}.pt"
                                    for n in (320,640)})
        if self.lane==0:
            items={}
            if completed(self.formal("A1")):
                items["formal640_A1"]=ROOT/"results"/self.formal("A1")/"state.pt"
            for name,rate in MONDAY_DDPO_RATES:
                out=self.train("A1",f"ddpo_{name}",seed,160,overrides={"learning_rate":rate})
                if out:
                    items[f"ddpo_{name}_A1"]=out/"state.pt"
            self.evaluate(seed,items)
        else:
            # Takeoff at updates 300-400 coincides with old_decay rising. The official schedule
            # (type 2) reaches 0.64 at 160 updates instead of 0.16; formal640_A3 is already scored.
            items={}
            if completed(self.formal("A6")):
                items["formal640_A6"]=ROOT/"results"/self.formal("A6")/"state.pt"
            for id_ in ("A3","A6"):
                out=self.train(id_,"decay2_640",seed,160,overrides={"old_decay_type":2},
                               milestones=(40,80,120,160))
                if out:
                    items[f"decay2_640_{id_}"]=out/"state.pt"
            self.evaluate(seed,items)
        # Test fold for this seed's long runs. Labels never reuse A3/A7/B1, which hold 640-sample scores.
        items={}
        for id_ in MAIN:
            tag=f"weekend_budget2560_{id_}_s{seed}_lane{self.lane}"
            if completed(tag):
                items[f"budget2560_{id_}"]=ROOT/"results"/tag/"state.pt"
        items.update({f"budget2560_{id_}":out/"state.pt" for id_,out in long.items()})
        self.evaluate(seed,items,split="test")

    def monday_seeds(self):
        """This lane's seeds in fill order: fill seeds reuse their 640-sample A3 run, later ones train it."""
        return list(((45+self.lane,) if self.lane<2 else ())+FILL_SEEDS[self.lane::3])

    @staticmethod
    def a6_collapse():
        """Reasons to stop training A6; evidence from every lane, missing evidence is not collapse.

        Only A6 runs count: an A6_perm collapse is a result about the placebo, not a reason to stop A6.
        """
        reasons=[]
        for lane in range(3):
            path=DIR/"validation"/f"s{42+lane}_30s"/"budget2560_A6"/"scores.json"
            if path.exists():
                value=json.loads(path.read_text())["paired_delta"]["R"]
                if value<MONDAY_COLLAPSE_R:
                    reasons.append({"seed":42+lane,"validation_R":value})
        for log in sorted((ROOT/"results").glob("monday_budget2560_A6_s*_lane*/train_log.jsonl")):
            rows=[]
            for line in log.read_text().splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # another lane may be mid-write
                    continue
            recent=[r["reference_deviation"] for r in rows
                    if r.get("update",0)>160 and r.get("reference_deviation") is not None][-80:]
            if recent and statistics.mean(recent)>MONDAY_COLLAPSE_DEVIATION:
                reasons.append({"run":log.parent.name,"reference_deviation":statistics.mean(recent)})
        return reasons

    def monday_seeds_round(self):
        """Phase B: paired A3 / A6 / A6_perm at 2560 samples on new seeds, test fold."""
        seeds=self.monday_seeds()
        self.write(task="monday_plan",seeds=seeds)
        for seed in seeds:
            fill=f"weekend_confirm640_A3_s{seed}_lane{self.lane}"
            reuse=completed(fill)
            # The Rubric block goes between seeds: a seed whose runs are all trained (only its
            # test scoring left) finishes first; the block runs before any new training.
            if (self.lane==0 and not self.rubric_done
                    and self.monday_seed_cost(seed,("A3","A6","A6_perm"),reuse)[0]>0):
                self.rubric_insert()
            collapse=self.a6_collapse()
            arms=("A3",) if collapse else ("A3","A6","A6_perm")
            # Start a seed only if its remaining runs and test scoring fit, so started seeds stay paired.
            train,score=self.monday_seed_cost(seed,arms,reuse)
            # A seed with all runs finished (resubmission) still gets whatever test scoring fits.
            if train and (time.time()+train+600>=self.train_deadline
                          or time.time()+train+score+600>=self.eval_deadline):
                self.write(task=f"monday_stop_s{seed}",status="skipped_deadline",
                           estimated_train_seconds=train,estimated_test_seconds=score)
                return
            self.write(task=f"monday_seed_s{seed}",arms=list(arms),collapse=collapse,reuse_fill_A3=reuse)
            short=ROOT/"results"/fill if reuse else self.train("A3","confirm640",seed,160,
                                                                 milestones=(40,80,120,160))
            out=self.extend("A3",seed,short.name) if short is not None else None
            if out is None:
                # Without the A3 reference the A6 arms would be unpaired; move to the next seed.
                self.write(task=f"monday_skip_s{seed}",reason="A3 640 or 2560 run unavailable")
                continue
            # "A3" is the fill's 640-sample label (already scored when the fill evaluated this seed).
            items={"A3":short/"state.pt","budget2560_A3":out/"state.pt"}
            for id_ in arms[1:]:
                kwargs=dict(method="double_centered",
                            placebo="temporal_permutation" if id_=="A6_perm" else "none")
                short=self.train(id_,"confirm640",seed,160,milestones=(40,80,120,160),**kwargs)
                if short is None:
                    continue
                if id_=="A6":
                    items["confirm640_A6"]=short/"state.pt"  # not "A6": blitz uses that label
                out=self.extend(id_,seed,short.name,**kwargs)
                if out:
                    items[f"budget2560_{id_}"]=out/"state.pt"
            self.evaluate(seed,items,split="test")

    def rubric_run(self,config,id_,label,updates,*,parent=None,milestones=()):
        """One Rubric-block run of a credit arm under the R1/R2 config (or R0 for the A8 pilot)."""
        method,placebo=RUBRIC_ARMS[id_]
        overrides=rubric_cfg(config) if config in ("r1","r2") else {}
        return self.train(id_,label,RUBRIC_SEED,updates,parent=parent,overrides=overrides,
                          method=method,placebo=placebo,milestones=milestones,
                          fit_by=RUBRIC_DEADLINE,seconds_per_update=self.rubric_rate(config))

    def rubric_left(self,id_,label,rounds,prev):
        """Rounds an R2 extension still has to train: 0 if complete, else from its own log
        (a resubmitted worker resumes it), else from the parent's last round."""
        tag=f"{self.prefix}_{label}_{id_}_s{RUBRIC_SEED}_lane{self.lane}"
        if completed(tag):
            return 0
        done=prev
        log=ROOT/"results"/tag/"train_log.jsonl"
        if log.exists():
            for line in reversed(log.read_text().splitlines()):
                try:
                    done=int(json.loads(line)["update"])
                    break
                except (json.JSONDecodeError,KeyError,TypeError,ValueError):
                    continue
        return max(0,rounds-done)

    def rubric_rate(self,config):
        """Measured seconds per round of this config's own 640-sample runs, else the registered
        conservative estimate."""
        rates=[r for r in (measured_rate(f"{self.prefix}_rubric{config.upper()}_640_{a}_s{RUBRIC_SEED}_lane{self.lane}")
                           for a in RUBRIC_ARMS) if r]
        return max(rates) if rates else RUBRIC_RATE[config]

    def rubric_score(self,id_,label):
        """The signed validation record of one Rubric arm at one budget, else None."""
        path=DIR/"validation"/f"s{RUBRIC_SEED}_30s"/f"{label}_{id_}"/"scores.json"
        try:
            record=json.loads(path.read_text())
        except (OSError,json.JSONDecodeError):
            return None
        ok="signature_hash" in record and "R" in record.get("paired_delta",{})
        return record if ok else None

    def rubric_state(self,id_,label):
        """PASS / FAIL / MISSING. Unsigned, unreadable or absent scores are MISSING: fail-closed,
        missing evidence never extends training."""
        record=self.rubric_score(id_,label)
        if record is None:
            return "MISSING"
        return "PASS" if record["paired_delta"]["R"]>=MONDAY_COLLAPSE_R else "FAIL"

    def rubric_aborted(self,id_,label):
        return (ROOT/"results"/f"{self.prefix}_{label}_{id_}_s{RUBRIC_SEED}_lane{self.lane}"/"abort.json").exists()

    def rubric_gate(self,id_,label,checkpoint):
        """Gate one arm at one budget. MISSING (timeout, missing checkpoint or result, failed
        evaluation) gets one retry at the same budget, recorded on disk so a resubmitted worker
        does not retry again; still MISSING means deferred, which never extends training."""
        state=self.rubric_state(id_,label)
        marker=DIR/"operations"/f"rubric_retry_{label}_{id_}.json"
        if state=="MISSING" and not marker.exists() and Path(checkpoint).exists():
            json_write(marker,{"unix_time":time.time(),"checkpoint":str(checkpoint)})
            self.evaluate(RUBRIC_SEED,{f"{label}_{id_}":checkpoint})
            state=self.rubric_state(id_,label)
        self.write(task=f"rubric_gate_{label}_{id_}",state=state,
                   **({"action":"deferred"} if state=="MISSING" else {}))
        return state

    def rubric_insert(self):
        """Lane-0 Rubric block (docs/RUBRIC_CALIBRATION.md): every run is idempotent via completed().

        Order: R2 A3/A6 at 640 samples, then 1280 and 2560, both arms at the same budgets and
        extended only when both PASS the validation gate at the previous budget; R2 A6_perm only if
        A6 >= A3 with both PASS at a common budget; R1 only if an R2 run is blocked (not finished
        and not aborted); A8 pilot last; test fold.
        """
        self.rubric_done=True
        seed=RUBRIC_SEED
        missing=[n for n in ("r1","r2") if not (ROOT/"configs"/f"rubric_{n}.json").is_file()]
        if missing:
            # The block is defined by its registered configs; without them Phase B goes on unchanged.
            self.write(task="rubric_start",status="skipped_missing_config",missing=missing)
            return
        self.write(task="rubric_start",deadline=RUBRIC_DEADLINE)
        # The temporal DDPO smoke waits for the valid-block first-pass gate (Codex audit item 4).
        self.write(task="ddpo_smoke",status="skipped_until_valid_block_gate")
        r2,gates,blocked={},{},[]
        for id_ in ("A3","A6"):
            out=self.rubric_run("r2",id_,"rubricR2_640",20,milestones=(10,20))
            if out:
                r2[id_]=out
            elif self.rubric_aborted(id_,"rubricR2_640"):
                gates[id_]="FAIL"  # the abort rule fired: a result, not a blocked run
            else:
                blocked.append(id_)
        self.evaluate(seed,{f"rubricR2_{n*32}_{id_}":out/"milestones"/f"update_{n:04d}.pt"
                            for id_,out in r2.items() for n in (10,20)})
        for id_,out in r2.items():
            gates[id_]=self.rubric_gate(id_,"rubricR2_640",out/"milestones"/"update_0020.pt")
        self.matched_pilot()  # after R2 640, before any longer budget; never blocks the block
        if blocked:
            # R1 (one prompt per update) replaces R2 only when an R2 run could not finish.
            self.write(task="rubric_r2_blocked",blocked=blocked,completed=list(r2))
            r1={}
            for id_ in ("A3","A6"):
                out=self.rubric_run("r1",id_,"rubricR1_640",160,milestones=(80,160))
                if out:
                    r1[id_]=out
            self.evaluate(seed,{f"rubricR1_{n*4}_{id_}":out/"milestones"/f"update_{n:04d}.pt"
                                for id_,out in r1.items() for n in (80,160)})
        final,at1280={},{}
        for budget,rounds,prev,milestones in ((1280,40,20,(40,)),(2560,80,40,(60,80))):
            if any(gates.get(id_)!="PASS" for id_ in ("A3","A6")):
                # Paired budgets: both arms go on only when both passed the previous gate.
                self.write(task="rubric_stop",before=budget,gates=gates)
                break
            # Both extensions, back to back, must fit before the block deadline (same estimate as
            # Worker.train); an unpaired longer run is useless for the comparison.
            left=[self.rubric_left(id_,f"rubricR2_{budget}",rounds,prev) for id_ in ("A3","A6")]
            need=sum(1.15*self.rubric_rate("r2")*n+600 for n in left if n)
            if time.time()+need>=RUBRIC_DEADLINE:
                self.write(task="rubric_stop",before=budget,reason="pair_does_not_fit",
                           estimated_pair_seconds=need)
                break
            reached={}
            for id_ in ("A3","A6"):
                ext=self.rubric_run("r2",id_,f"rubricR2_{budget}",rounds,parent=r2[id_].name,
                                    milestones=milestones)
                if ext:
                    reached[id_]=ext
                    final[id_]=(budget,ext)
            r2=reached
            self.evaluate(seed,{f"rubricR2_{n*32}_{id_}":out/"milestones"/f"update_{n:04d}.pt"
                                for id_,out in reached.items() for n in milestones})
            gates={id_:self.rubric_gate(id_,f"rubricR2_{budget}",out/"milestones"/f"update_{rounds:04d}.pt")
                   for id_,out in reached.items()}
            if budget==1280:
                at1280=dict(reached)
                if self.rubric_a6_ahead():
                    perm=self.rubric_run("r2","A6_perm","rubricR2_640",20,milestones=(10,20))
                    if perm:
                        self.evaluate(seed,{"rubricR2_640_A6_perm":perm/"milestones"/"update_0020.pt"})
                        if self.rubric_gate("A6_perm","rubricR2_640",perm/"milestones"/"update_0020.pt")=="PASS":
                            ext=self.rubric_run("r2","A6_perm","rubricR2_1280",40,parent=perm.name,
                                                milestones=(40,))
                            if ext:
                                final["A6_perm"]=(1280,ext)
                                self.evaluate(seed,{"rubricR2_1280_A6_perm":ext/"milestones"/"update_0040.pt"})
                                self.rubric_gate("A6_perm","rubricR2_1280",ext/"milestones"/"update_0040.pt")
        # (c) A8 pilot under R0, only if the snapshot carries the reviewed A8 commit.
        import research_matrix
        a8=getattr(research_matrix,"GATED",{}).get("A8")
        if a8:
            out=self.train("A8","a8pilot_640",seed,160,method=a8["method"],placebo=a8["placebo"],
                           overrides=a8["config"],milestones=(40,80,120,160),fit_by=RUBRIC_DEADLINE,
                           seconds_per_update=RUBRIC_RATE["a8"])
            if out:
                self.evaluate(seed,{"a8pilot_640_A8":out/"state.pt"})
        else:
            self.write(task="a8_pilot",status="skipped_not_in_snapshot")
        # Test fold (development evaluation): the longest R2 checkpoint of each arm, plus A3/A6 at
        # 1280 when A6_perm stops there, so the placebo is only compared at a common budget.
        items={f"rubricR2_{n}_{id_}":out/"state.pt" for id_,(n,out) in final.items()}
        if "A6_perm" in final:
            items.update({f"rubricR2_1280_{id_}":out/"state.pt" for id_,out in at1280.items()})
        self.evaluate(seed,items,split="test")
        self.write(task="rubric_end",runs={k:out.name for k,(n,out) in final.items()})

    def matched_pilot(self):
        """One attempt at the matched-gradient pilot inside this GPU allocation. Its process group is
        killed after MATCHED_PILOT_SECONDS; the outcome is recorded on disk (so a resubmitted worker
        does not run it again) and never stops the Rubric block. The pilot resumes finished groups."""
        marker=DIR/"operations"/"matched_pilot.json"
        script=(ROOT/"results").resolve().parent/"gradient_v2"/"run_matched_pilot.sh"
        if marker.exists():
            self.write(task="matched_pilot",status="already_attempted")
            return
        if not script.is_file():
            self.write(task="matched_pilot",status="skipped_missing_script")
            return
        if time.time()+MATCHED_PILOT_SECONDS+600>=RUBRIC_DEADLINE:
            self.write(task="matched_pilot",status="skipped_deadline")
            return
        start=time.time()
        json_write(marker,{"status":"started","unix_time":start})
        def kill(sig):
            try:
                os.killpg(proc.pid,sig)
            except (ProcessLookupError,PermissionError):  # the whole group already exited
                pass
        try:
            proc=subprocess.Popen(["bash",str(script)],start_new_session=True)
        except OSError as error:
            proc,code,status=None,None,f"failed_to_start: {error}"
        if proc is not None:
            try:
                code=proc.wait(timeout=MATCHED_PILOT_SECONDS)
                status="complete" if code==0 else "failed"
            except subprocess.TimeoutExpired:
                kill(signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    kill(signal.SIGKILL)
                    proc.wait()
                code,status=None,"timeout"
            kill(signal.SIGKILL)  # stragglers that outlived the script itself
        record={"status":status,"exit_code":code,"elapsed_seconds":time.time()-start}
        json_write(marker,record)
        self.write(task="matched_pilot",**record)

    def rubric_a6_ahead(self):
        """R2 A6 >= R2 A3 on validation at the longest common budget where both PASS."""
        for budget in (1280,640):
            label=f"rubricR2_{budget}"
            if self.rubric_state("A3",label)=="PASS" and self.rubric_state("A6",label)=="PASS":
                return (self.rubric_score("A6",label)["paired_delta"]["R"]
                        >=self.rubric_score("A3",label)["paired_delta"]["R"])
        return False

    def monday_seed_cost(self,seed,arms,reuse):
        """Seconds still needed for a seed: unfinished runs, then unscored test labels (base included)."""
        tag=lambda label,id_:f"{self.prefix}_{label}_{id_}_s{seed}_lane{self.lane}"
        runs=[] if reuse else [(tag("confirm640","A3"),160)]
        runs.append((tag("budget2560","A3"),480))
        for id_ in arms[1:]:
            runs+=[(tag("confirm640",id_),160),(tag("budget2560",id_),480)]
        train=1.15*self.last_rate*sum(n for t,n in runs if not completed(t))
        labels=["base","A3",*(f"budget2560_{id_}" for id_ in arms)]+(["confirm640_A6"] if "A6" in arms else [])
        fold=DIR/"test"/f"s{seed}_30s"
        pending=sum(not (fold/label/"scores.json").exists() for label in labels)
        return train,1.15*self.last_rate*MONDAY_TEST_LABEL_UPDATES*pending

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
    parser.add_argument("--phase",choices=("first","second","fill","blitz","monday"),required=True)
    args=parser.parse_args()
    worker=Worker(args.lane,args.phase)
    path=DIR/"localization/summary.json"
    localization=bool(path.exists() and json.loads(path.read_text())["localization_gate"])
    worker.write(task="localization_decision",passed=localization,available=path.exists())
    getattr(worker,args.phase)(localization)
