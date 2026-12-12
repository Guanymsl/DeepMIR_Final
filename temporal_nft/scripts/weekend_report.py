"""Summarize available Friday or Sunday evidence, keeping unfinished work explicit."""
import argparse
import itertools
import json
import sys
from datetime import datetime,timedelta,timezone
from pathlib import Path

import numpy as np
from scipy.stats import t

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tnft.runtime import ROOT,json_write


RESULTS=ROOT/"results"
WEEKEND=RESULTS/"weekend"
CONTRASTS=(("A7","A3"),("A7","B1"))
METRICS=("R","bottom10","CLAP_center10s")


def read(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def extra_seeds():
    """Training seeds beyond the formal 42-44: 45/46 from the first phase, 47+ from fill jobs."""
    folds=(WEEKEND/"test").glob("s*_30s")
    seeds=sorted({int(p.name[1:].split("_")[0]) for p in folds if p.name[1:].split("_")[0].isdigit()})
    return [s for s in seeds if s>=45]


def confirm(formal):
    original=formal.get("duration_results",{}).get("30",{}).get("overall",{})
    rows=[]
    for arm,ref in CONTRASTS:
        for metric in METRICS:
            d=original.get(f"{arm}-{ref}",{}).get(metric,{})
            values=dict(zip((42,43,44),d.get("per_seed",[]))) if d.get("n_training_seeds")==3 else {}
            for seed in extra_seeds():
                fold=WEEKEND/"test"/f"s{seed}_30s"
                data=[read(fold/name/"scores.json") for name in (arm,ref)]
                if not all(data):
                    continue
                a,b=({r["example_id"]:r[metric] for r in x["rows"]} for x in data)
                if len(a)==300 and a.keys()==b.keys():
                    values[seed]=float(np.mean([a[k]-b[k] for k in a]))
            if not values:
                continue
            a=np.asarray(list(values.values()))
            n=len(a)
            mean=float(a.mean())
            sd=float(a.std(ddof=1)) if n>1 else None
            width=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if n>1 else None
            if n<=16:
                flip=np.array(list(itertools.product((-1,1),repeat=n)))
            else:
                flip=np.random.default_rng(20261210).choice((-1,1),size=(200000,n))
            p=float(np.mean(abs((flip*a).mean(1))>=abs(mean)-1e-12))
            rows.append({"contrast":f"{arm}-{ref}","metric":metric,"effects":values,"mean":mean,"sd":sd,
                "ci95":[mean-width,mean+width] if width is not None else None,"n":n,
                "positive_seeds":int((a>0).sum()),"negative_seeds":int((a<0).sum()),"paired_sign_flip_p":p})
    tests=sorted([r for r in rows if r["n"]>=5 and r["metric"] in {"R","bottom10"}],
                 key=lambda r:r["paired_sign_flip_p"])
    previous=0.
    for i,row in enumerate(tests):
        previous=max(previous,min(1.,(len(tests)-i)*row["paired_sign_flip_p"]))
        row["holm_p_primary"]=previous
    return rows


def registry():
    records=[]
    for pattern in ("pilot_*cfg1","screen_*_lane*","formal_*_lane*","weekend_*_lane*"):
        for run in sorted(RESULTS.glob(pattern)):
            manifest=read(run/"manifest.json")
            if not manifest:
                continue
            summary=read(run/"summary.json",{})
            log=run/"train_log.jsonl"
            data=[json.loads(s) for s in log.read_text().splitlines() if s.endswith("}")] if log.exists() else []
            last=data[-1] if data else {}
            records.append({"run":run.name,"complete":bool(summary),"gpu":manifest["gpu"],
                "seed":manifest["config"]["seed"],"method":manifest["config"]["method"],
                "commit":(manifest.get("git_provenance") or {}).get("commit"),
                "sample_target":manifest["config"]["updates"]*manifest["config"]["group_size"],
                "samples":last.get("generated_samples"),"optimizer_updates":last.get("optimizer_updates",last.get("update")),
                "train_elapsed_seconds":summary.get("elapsed_seconds",last.get("elapsed_seconds")),
                "peak_vram_gib":max((r["peak_vram_gib"] for r in data),default=None),
                "checkpoint":run.name+"/state.pt","reward_sha256":manifest["config"].get("reward_checkpoint_sha256"),
                "config":manifest["config"]})
    return records


def figures(folder,rows,noise):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True,exist_ok=True)
    if rows:
        fig,ax=plt.subplots(figsize=(8,4))
        for i,r in enumerate(rows):
            if r["ci95"]:
                mean=r["mean"];lo,hi=r["ci95"]
                ax.errorbar(mean,i,xerr=[[mean-lo],[hi-mean]],fmt="o")
            xs=list(r["effects"].values())
            ax.scatter(xs,[i]*len(xs),alpha=.5,s=18)
        ax.set(yticks=range(len(rows)),yticklabels=[f'{r["contrast"]} {r["metric"]} (n={r["n"]})' for r in rows],
               xlabel="Paired training-seed difference")
        ax.axvline(0,color="gray",linewidth=1)
        fig.tight_layout()
        fig.savefig(folder/"formal_paired_effects.png",dpi=150)
        plt.close(fig)
    budget=[read(p) for p in (WEEKEND/"validation").glob("s*_30s/*/scores.json")]
    budget=[r for r in budget if r["label"].startswith(("budget","formal640")) and "paired_delta" in r]
    for axis,name in (("generated_samples","training_samples"),("elapsed_seconds","training_wall_time")):
        if not budget:
            break
        fig,ax=plt.subplots(figsize=(8,4))
        for seed in sorted({x["seed"] for x in budget}):
            for arm in ("A3","A7","B1"):
                selected=sorted([r for r in budget if r["seed"]==seed and r["label"].endswith("_"+arm)],
                                key=lambda row:row[axis])
                if selected:
                    ax.plot([r[axis]/(3600 if axis=="elapsed_seconds" else 1) for r in selected],
                            [r["paired_delta"]["R"] for r in selected],marker="o",label=f"{arm}, seed {seed}")
        ax.axhline(0,color="gray",linewidth=1)
        ax.set(xlabel="Measured training hours" if axis=="elapsed_seconds" else "Generated training samples",
               ylabel="Paired validation RM difference vs base")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(folder/f"{name}.png",dpi=150)
        plt.close(fig)
    if noise:
        for kind in ("gaussian","shift","missing_random","blur"):
            fig,ax=plt.subplots(figsize=(8,4))
            for method in ("direct","clipping","projected","smoothed","equal_multiscale","coarse_multiscale"):
                d=sorted([r for r in noise["results"] if r["method"]==method and r["noise"]==kind],key=lambda r:r["strength"])
                if d:
                    ax.plot([r["strength"] for r in d],[r["weight_rmse"] for r in d],marker="o",label=method)
            ax.set(xlabel=kind,ylabel="Perturbed vs clean mixture-weight RMSE")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(folder/f"robustness_{kind}.png",dpi=150)
            plt.close(fig)


def main(meeting):
    folder=WEEKEND/("professor_2026-12-11" if meeting else "final_2026-12-13")
    folder.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    formal=read(RESULTS/"research/final/comparisons.json",{})
    report=confirm(formal)
    localization=read(WEEKEND/"localization/summary.json",{})
    noise=read(WEEKEND/"reward_noise_offline.json",{})
    runs=registry()
    title="教授討論摘要" if meeting else "研究報告"
    lines=[f"# Temporal DiffusionNFT {title}","",f"資料截至台灣時間 {now}。","",
           "核心問題是把偏好訊號分配到正確音樂時間後，能否改善局部和整段品質。主比較為 A7 對 A3，以及 A7 對時間錯位組 B1。","",
           "MusicCaps → ACE-Step 生成 → AIME/MERT 評分 → 全段及局部權重 → NFT loss → LoRA 更新。"
           "核心式為 xₜ=(1−t)x₀+tε，L=mean(wℓ₊+(1−w)ℓ₋)+reference penalty。投影滿足 Σqₖwₖ=w_global。",""]
    for prefix,target in (("pilot_",9),("screen_",38),("formal_",24),("weekend_",None)):
        count=sum(r["complete"] for r in runs if r["run"].startswith(prefix))
        lines.append(f"- {prefix} 已完成 {count} 組"+(f"，原訂 {target} 組。" if target else "。"))
    lines+=["","## 主要配對結果",""]
    if report:
        lines+=["| 比較 | 指標 | 平均差 | 95% CI | 訓練 seed |","|---|---|---:|---|---:|"]
        for r in report:
            ci="資料不足" if not r["ci95"] else f'{r["ci95"][0]:+.4f} 至 {r["ci95"][1]:+.4f}'
            lines.append(f'| {r["contrast"]} | {r["metric"]} | {r["mean"]:+.4f} | {ci} | {r["n"]} |')
    else:
        lines.append("正式 300 題配對彙整尚未完成。既有 pilot 沒有顯示清楚的 RM 分數提升。")
    lines+=["","## 局部 reward 定位",""]
    if localization:
        c=localization["primary"]["contrast"];h=localization["primary"]["hit_at_3_gain"]
        verdict="通過" if localization["localization_gate"] else "未達預定條件"
        lines.append(f'共 {localization["clips"]} 首、{localization["prompts"]} 個原始 prompt。'
                     f'1–3 秒擾動的區內相對區外 reward drop 差為 {c["mean"]:+.3f}，'
                     f'Hit@3 高出機會值 {h["mean"]:+.1%}。定位關卡{verdict}。')
    else:
        lines.append("定位評分仍在執行或等待彙整。")
    lines+=["","人工擾動驗證只涵蓋所施加的錯誤類型。自然淡出與安靜片段採描述統計。"
            "真人聽測結果待受試者評分；跨 RM 比較待新版 checkpoint。","",
            "與教授討論正確時間 credit 是否優於錯位、RM 定位是否足以支撐判讀，以及更多計算量是否帶來獨立品質指標的改善。"]
    (folder/"研究摘要.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    json_write(folder/"evidence.json",{"as_of":now,"comparisons":report,"runs":runs,
        "localization":localization,"formal_incomplete":formal.get("missing_holdout"),
        "listening":read(WEEKEND/"listening/ready.json"),"cross_rm":"awaiting checkpoint"})
    figures(folder/"figures",report,noise)
    print(folder,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--meeting",action="store_true")
    main(parser.parse_args().meeting)
