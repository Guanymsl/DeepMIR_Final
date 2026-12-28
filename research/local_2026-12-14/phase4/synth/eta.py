"""Realistic remaining-time estimate from live progress (read-only; independent of the supervisor).
For each in-progress run: rate = checkpoint update / (checkpoint mtime - launch time of its .json.log).
Per-queue per-update seconds = median over in-progress runs (fallback: completed runs' seconds / updates).
Remaining = (sum over unfinished runs of remaining updates) * sec_per_update / workers. Writes logs/ETA.md."""
import json, os, statistics, sys, time
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[1]
plan = json.loads((ROOT / "synth/plan_phase3.json").read_text())
lines = [f"# 剩餘時間估計(即時速率,{time.strftime('%Y-%m-%d %H:%M')})", "",
         "| 佇列 | 完成 / 總數 | 進行中 | 即時每次更新秒數(中位) | 已完成 run 的每次更新秒數 | 剩餘更新數 | 剩餘(小時) | 預計完成 |", "|---|---|---|---|---|---|---|---|"]
for q in plan:
    jobs = json.loads((ROOT / q["cfg_file"]).read_text())
    rates, rem_upd, done_rates, n_done, n_run = [], 0, [], 0, 0
    for j in jobs:
        out = ROOT / j["out"]; N = j["cfg"].get("updates", 640)
        if out.exists():
            n_done += 1
            try: done_rates.append(json.loads(out.read_text())["seconds"] / N)
            except Exception: pass
            continue
        ck, lg = Path(str(out) + ".ckpt.pt"), Path(str(out) + ".log")
        upd = 0
        if ck.exists():
            try:
                upd = torch.load(ck, map_location="cpu", weights_only=False)["upd"]; n_run += 1
                if upd > 0 and lg.exists():
                    rates.append((ck.stat().st_mtime - lg.stat().st_ctime) / upd)
            except Exception: pass
        rem_upd += N - upd
    spu = statistics.median(rates) if rates else (statistics.mean(done_rates) if done_rates else float("nan"))
    rem_h = rem_upd * spu / q["workers"] / 3600
    eta = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() + rem_h * 3600)) if rem_h == rem_h else "?"
    lines.append(f"| {q['name']} ({q['kind']} × {q['workers']}) | {n_done} / {len(jobs)} | {n_run} | {spu:.3f} | "
                 f"{(statistics.mean(done_rates) if done_rates else float('nan')):.3f} | {rem_upd} | {rem_h:.2f} | {eta} |")
lines += ["", "即時速率反映目前的 CPU 競爭;已完成 run 的速率是當時的負載。兩者差很多時,以即時速率為準。"]
(ROOT / "logs/ETA.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
