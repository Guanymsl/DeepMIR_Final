"""Generator of the P3E_* experiment YAMLs (Phase 3 Extension; phase3/docs/P3E_PREREG.md). Run once, commit the output:
    python ext/p3e_make_yaml.py            # writes ext/experiments/P3E_*.yaml, prints the item table and lane-minute totals
Not imported by anything; it only documents how the 100-odd small files were produced and keeps them consistent."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parent / "experiments"
SEEDS = (42, 43, 44)
ARMS = ("R0", "R1", "R2", "R3")
TRIPLET = ("R0", "R1", "R2")
BARRIER = ["P3X_TEST_R0_s44", "P3X_TEST_R1_s44", "P3X_TEST_R2_s44"]      # TRACK_RULES lane-0 barrier
CAL = {"calibration": "ext/P3_CAL/calibration.json", "calibration_sha256": None}
VREF = {"val_refs": "ext/P3_VALREF/val_refs"}
HEAD = ("# Expr4 Phase 3 EXTENSION (P3E; phase3/docs/P3E_PREREG.md). Independent study: the teammate's Phase 3 runs and results are\n"
        "# never written to. DEPLOY ONLY AFTER the teammate has agreed (P3E_PREREG section 0). priority 150 is a placeholder (the lead\n"
        "# sets the final value); controller.minutes = 3 x estimate. Lane-0 items carry the lane-0 barrier (after_ended).\n")
ITEMS: dict[str, dict] = {}


def orig_s3(arm: str, seed: int) -> str:
    if arm == "R3":
        return f"P3E_R3_s{seed}_S3"
    return f"P3_{arm}_S3" if seed == 42 else f"P3X_{arm}_s{seed}_S3"


def add(id_, type_, question, lane, minutes, mem, cpus, after=(), after_ended=(), body=None, prio=None):
    prio = {0: 120, 1: 85}[lane] if prio is None else prio      # wave 26j: lane-0 120 (after P3X 119), lane-1 85 (after P3X 84)
    ctl = {"lane": lane, "priority": prio, "minutes": max(10, int(round(3 * minutes))), "mem_gb": mem, "cpus": cpus,
           "after": list(after)}
    if after_ended:
        ctl["after_ended"] = list(after_ended)
    d = {"id": id_, "type": type_, "question": question, **(body or {}), "minutes_estimate": minutes, "controller": ctl}
    assert id_ not in ITEMS and len(id_) <= 48
    ITEMS[id_] = d


def build():
    # ---- smoke (real model; the main items list SMOKE_CONT in `after`)
    add("P3E_SMOKE_R3", "p3e_train", "P3E smoke 1/3: arm R3 (z_Audiobox), 3 real updates in the original-config path", 0, 15, 48, 8,
        ["P3_CAL", "P3_VALREF"], BARRIER, {"arm": "R3", "stage": "S1", "seed": 42, "smoke_rounds": 3,
                                          "run_name": "P3E_SMOKE_base_run", **CAL, **VREF})
    add("P3E_SMOKE_FORK", "p3e_fork", "P3E smoke 2/3: fork + state migration of the smoke run (CPU; no Phase 3 folder involved)",
        1, 5, 16, 4, ["P3E_SMOKE_R3"], [], {"arm": "R3", "seed": 42, "source_run": "P3E_SMOKE_base_run",
                                            "run_name": "P3E_SMOKE_ext_run", "src_round": 3, "smoke_final_round": 6, **CAL})
    add("P3E_SMOKE_CONT", "p3e_train", "P3E smoke 3/3: continue the forked smoke run 3 -> 6 (resume of a migrated state, extended config)",
        0, 12, 48, 8, ["P3E_SMOKE_FORK"], BARRIER, {"arm": "R3", "stage": "S4", "seed": 42, "smoke_rounds": 6,
                                                   "smoke_src_round": 3, "run_name": "P3E_SMOKE_ext_run", **CAL, **VREF})
    for seed in SEEDS:
        s = f"s{seed}"
        # ---- R3 trained 0-50 from scratch (original protocol, own folder)
        prev = None
        for stage, est in (("S1", 15), ("S2", 30), ("S3", 30)):
            after = ["P3_CAL", "P3_VALREF", "P3E_SMOKE_R3"] if stage == "S1" else [prev]
            add(f"P3E_R3_{s}_{stage}", "p3e_train", f"P3E arm R3 (z_Audiobox control) seed {seed} stage {stage} (original 50-update protocol)",
                0, est, 48, 8, after, BARRIER, {"arm": "R3", "stage": stage, "seed": seed, **CAL, **VREF})
            prev = f"P3E_R3_{s}_{stage}"
        add(f"P3E_TEST50_R3_{s}", "p3e_test", f"P3E test of R3 seed {seed} at update 50: EMA, raw, validation-selected (50-update context)",
            0, 30, 40, 6, [f"P3E_R3_{s}_S3"], BARRIER, {"arm": "R3", "seed": seed, "source": "base", "final": 50,
                                                       "picks": ["ema_final", "raw_final", "valsel"], **CAL,
                                                       "test_refs_dir": "ext/P3_TEST_shared", "seed_rule": "formal_test"})
        p3_items = ["P3_TEST_B0"] + ([f"P3_TEST_R{i}" for i in range(3)] if seed == 42 else [f"P3X_TEST_R{i}_{s}" for i in range(3)])
        add(f"P3E_TEST50_STATS_{s}", "p3e_test_stats", f"P3E seed {seed}: R3 at update 50 vs B0 and vs R0 EMA u50 (analysis only)",
            1, 10, 16, 4, [], ["P3_TEST_B0", f"P3E_TEST50_R3_{s}"] + p3_items[1:],
            {"items": [f"P3E_TEST50_R3_{s}"], "phase3_items": p3_items, "references": ["B0", "R0_ema_u50"],
             "test_refs_dir": "ext/P3_TEST_shared"})
        if seed == 42:
            for stage, cks, est in (("S2", [5, 10, 20, 25], 25), ("S3", [30, 40, 50], 20)):
                add(f"P3E_CK_R3_{s}_{stage}", "p3e_ckpt_eval", f"Raw vs EMA validation analysis of R3, checkpoints {cks} (A1.2 protocol; analysis only)",
                    1, est, 40, 6, [f"P3E_R3_{s}_{stage}"], [], {"arm": "R3", "seed": seed, "source": "base", "split": "val",
                                                                 "checkpoints": cks, "weights": ["raw", "ema"], **CAL, **VREF})
        # ---- forks of the finished 50-update runs (CPU, lane 1) and the entry gate
        for arm in ARMS:
            add(f"P3E_FORK_{arm}_{s}", "p3e_fork", f"P3E fork: copy the u50 state of the {arm} seed-{seed} run into its own P3E folder (source read-only, checksummed)",
                1, 10, 16, 4, [], [orig_s3(arm, seed)], {"arm": arm, "seed": seed, "src_round": 50, "copy_audio": False, **CAL})
        gate_body = {"gate": "entry", "seed": seed, "arms": list(TRIPLET), "follow": ["R3"], "require_consent": True,
                     "consent_file": "ext/P3E_CONSENT/consent.json", "require_r0_diag": False}
        ent_end = [orig_s3(a, seed) for a in TRIPLET]
        if seed != 42:
            gate_body["seed_gate"] = {"seed": 42, "stage": "S4"}
            ent_end += [f"P3E_{a}_s42_S4" for a in TRIPLET]
        add(f"P3E_GATE_ENT_{s}", "p3e_gate", f"P3E entry gate of the seed-{seed} extension (stop rules, A1.6 evidence, consent record"
            + ("; seed-42 extension S4 completed)" if seed != 42 else ")"), 1, 3, 8, 2, [], ent_end, gate_body)
        # ---- S4 / S5 per arm
        for arm in ARMS:
            add(f"P3E_{arm}_{s}_S4", "p3e_train", f"P3E extension S4 (updates 51-100) of {arm} seed {seed}: forked state, same settings",
                0, 50, 48, 8, [f"P3E_FORK_{arm}_{s}", f"P3E_GATE_ENT_{s}", "P3E_SMOKE_CONT"], BARRIER,
                {"arm": arm, "stage": "S4", "seed": seed, "gate": f"P3E_GATE_ENT_{s}", **CAL, **VREF})
            add(f"P3E_CK_{arm}_{s}_S4", "p3e_ckpt_eval", f"Raw vs EMA validation analysis of {arm} seed {seed}, checkpoints [75, 100] (analysis only)",
                1, 25, 40, 6, [f"P3E_{arm}_{s}_S4"], [], {"arm": arm, "seed": seed, "source": "ext", "split": "val",
                                                          "checkpoints": [75, 100], "weights": ["raw", "ema"],
                                                          "gate": f"P3E_GATE_ENT_{s}", **CAL, **VREF})
        g5 = {"gate": "s5", "seed": seed, "arms": list(TRIPLET), "follow": ["R3"]}
        if seed != 42:
            g5["seed_gate"] = {"seed": 42, "stage": "S5", "item": "P3E_GATE_S5_s42"}
        add(f"P3E_GATE_S5_{s}", "p3e_gate", f"P3E S4 -> S5 gate of seed {seed} (EXTENSION_DESIGN_P3 section 2, joint rule)"
            + ("; seed-42 S5 gate must be open" if seed != 42 else ""), 1, 3, 8, 2, [],
            [f"P3E_{a}_{s}_S4" for a in ARMS] + ([] if seed == 42 else ["P3E_GATE_S5_s42"]), g5)
        for arm in ARMS:
            add(f"P3E_{arm}_{s}_S5", "p3e_train", f"P3E extension S5 (updates 101-200) of {arm} seed {seed}, only if the S5 gate is open",
                0, 100, 48, 8, [f"P3E_GATE_S5_{s}"], BARRIER + [f"P3E_{a}_{s}_S4" for a in ARMS],
                {"arm": arm, "stage": "S5", "seed": seed, "gate": f"P3E_GATE_S5_{s}", **CAL, **VREF})
            add(f"P3E_CK_{arm}_{s}_S5", "p3e_ckpt_eval", f"Raw vs EMA validation analysis of {arm} seed {seed}, checkpoints [125, 150, 175, 200] (analysis only)",
                1, 40, 40, 6, [f"P3E_{arm}_{s}_S5"], [], {"arm": arm, "seed": seed, "source": "ext", "split": "val",
                                                          "checkpoints": [125, 150, 175, 200], "weights": ["raw", "ema"],
                                                          "gate": f"P3E_GATE_S5_{s}", **CAL, **VREF})
        for arm in ARMS:
            add(f"P3E_TEST_{arm}_{s}", "p3e_test", f"P3E test of {arm} seed {seed}: EMA at the final reached update (100 or 200), raw, validation-selected",
                0, 30, 40, 6, [], BARRIER + [f"P3E_{a}_{s}_S5" for a in ARMS],
                {"arm": arm, "seed": seed, "source": "ext", "final": "auto", "picks": ["ema_final", "raw_final", "valsel"],
                 **CAL, "test_refs_dir": "ext/P3_TEST_shared", "seed_rule": "formal_test"})
        add(f"P3E_TEST_STATS_{s}", "p3e_test_stats", f"P3E seed {seed}: final-checkpoint test statistics vs the shared B0 and vs R0 at the same update (analysis only)",
            1, 10, 16, 4, [], ["P3_TEST_B0"] + [f"P3E_TEST_{a}_{s}" for a in ARMS],
            {"items": [f"P3E_TEST_{a}_{s}" for a in ARMS], "phase3_items": ["P3_TEST_B0"],
             "references": ["B0", "R0e_ema_u100", "R0e_ema_u200"], "test_refs_dir": "ext/P3_TEST_shared"})
    # ---- matched effective update analysis (CPU, analysis only)
    series = []
    for arm in ARMS:
        series.append({"name": f"{arm}_s42", "label": f"{arm} seed 42 (P3E, 0-200)", "run": f"ext/P3E_{arm}_run/run",
                       "earlier_runs": [f"ext/P3_{arm}_run/run" if arm != "R3" else "ext/P3E_R3_base_run/run"],
                       "lora_scale": 1.0})
    series += [{"name": "P2_NFT_lr4e5_ref1_s42", "label": "Phase 2 NFT LR 4e-5 c_ref 1 (1 prompt / update)",
                "run": "ext/P2_Q4_lr4e5_ref1/run", "lora_scale": 1.0},
               {"name": "P2_NFT_highstrong_s42", "label": "Phase 2 NFT LR 1e-4 c_ref 1 (B3)",
                "run": "ext/P2_Q4_modern_highstrong_s42/run", "lora_scale": 1.0},
               {"name": "B2_formal_nft_s42", "label": "formal NFT (B2)", "run": "runs/diffusion_nft", "lora_scale": 1.0}]
    add("P3E_MATCHED", "p3e_matched", "P3E matched-effective-update ANALYSIS (CPU only; reads saved checkpoints and records; no training, "
        "no generation, selects no checkpoint)", 1, 15, 24, 6, [], [f"P3E_{a}_s42_S5" for a in ARMS],
        {"series": series, "grid_points": 8})


def main(write: bool = True):
    build()
    if write:
        for old in EXP.glob("P3E_*.yaml"):
            old.unlink()
        for i, d in ITEMS.items():
            (EXP / f"{i}.yaml").write_text(HEAD + yaml.safe_dump(d, sort_keys=False, allow_unicode=True), encoding="utf-8",
                                           newline="\n")
    tot = {0: 0, 1: 0}
    for d in ITEMS.values():
        tot[d["controller"]["lane"]] += d["minutes_estimate"]
    print(f"{len(ITEMS)} items; estimated minutes lane0 {tot[0]} ({tot[0] / 60:.1f} h), lane1 {tot[1]} ({tot[1] / 60:.1f} h)")
    return tot


if __name__ == "__main__":
    main(write="--dry" not in sys.argv)
