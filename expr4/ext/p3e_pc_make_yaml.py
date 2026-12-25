"""Writes the item files of wave 33 / E3 (arm RPC, ext/p3e_pc.py). usage: python -m ext.p3e_pc_make_yaml
Per seed: S1 -> S2 -> S3 -> fork at update 50 -> S4 -> S5 (no gate) -> evaluation of S5, then of S4 (descriptive). All on
the 5090 (lane 0), one job at a time; seed 42 first. minutes = 3 x estimate, the same limits as the R3 items."""
from pathlib import Path

import yaml

from ext.p3e_pc import ARM, PIN, SEEDS

HERE = Path(__file__).resolve().parent
PRIORITY = 1000                                                  # after every item that is open today; larger = later
HEAD = "# wave 33 E3 (phase3/docs/e3/E3_PREREG.md): Audiobox production complexity (PC) as the only reward, P3E recipe\n"
CAL = {"calibration": "ext/P3_CAL/calibration.json", "calibration_sha256": PIN["sha256"]}
VAL = {"val_refs": "ext/P3_VALREF/val_refs"}


def items() -> dict:
    out = {}
    for n, s in enumerate(SEEDS):
        def add(name, typ, question, minutes, mem, cpus, after, k, **kw):
            out[name] = {"id": name, "type": typ, "question": question, "arm": ARM, "seed": s, **kw, **CAL,
                         **({} if typ == "p3e_pc_fork" else VAL), "minutes_estimate": minutes,
                         "controller": {"lane": 0, "priority": PRIORITY + 10 * n + k, "minutes": 3 * minutes,
                                        "mem_gb": mem, "cpus": cpus, "after": after}}
        t = f"P3E_{ARM}_s{s}"
        prev = ["P3_CAL", "P3_VALREF"]
        for k, (stage, minutes, what) in enumerate((("S1", 15, "updates 1-5"), ("S2", 30, "updates 6-25"),
                                                    ("S3", 30, "updates 26-50"))):
            add(f"{t}_{stage}", "p3e_pc_train", f"E3 reward PC seed {s}, {stage} ({what})", minutes, 48, 8, prev, k, stage=stage)
            prev = [f"{t}_{stage}"]
        add(f"P3E_FORK_{ARM}_s{s}", "p3e_pc_fork", f"E3 seed {s}: copy the update-50 state into the extension folder", 10, 16, 4,
            prev, 3, src_round=50, copy_audio=False)
        add(f"{t}_S4", "p3e_pc_train", f"E3 reward PC seed {s}, S4 (updates 51-100)", 50, 48, 8, [f"P3E_FORK_{ARM}_s{s}"], 4,
            stage="S4")
        add(f"{t}_S5", "p3e_pc_train", f"E3 reward PC seed {s}, S5 (updates 101-200), always run after S4", 100, 48, 8,
            [f"{t}_S4"], 5, stage="S5")
        ck = dict(source="ext", split="val", weights=["raw", "ema"])
        add(f"P3E_CK_{ARM}_s{s}_S5", "p3e_pc_ckpt_eval", f"E3 seed {s}: validation clips at updates 125-200 (primary: raw, 200)",
            40, 40, 6, [f"{t}_S5"], 6, checkpoints=[125, 150, 175, 200], **ck)
        add(f"P3E_CK_{ARM}_s{s}_S4", "p3e_pc_ckpt_eval", f"E3 seed {s}: validation clips at updates 75 and 100 (descriptive only)",
            25, 40, 6, [f"{t}_S5"], 7, checkpoints=[75, 100], **ck)
    return out


def main():
    for name, e in items().items():
        (HERE / "experiments" / f"{name}.yaml").write_text(
            HEAD + yaml.safe_dump(e, sort_keys=False, allow_unicode=True, width=110), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
