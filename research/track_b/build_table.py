"""由 items/*.json(已去識別化的 controller outcome)產生 track_b_items.json 與 TRACK_B_ITEMS.md。
只重排與摘要既有欄位,不做任何新分析;沒有任何數值是在這裡計算的(MQA 兩欄為原檔欄位)。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = """fact_r0_pair_gpuA_s42 dm_pair_gpuA_s42 fact_r0_a6_gpuB_s46 fact_r0_a3_lane1_s46 dm_pd_lane1_s46 dm_lr_lane1_s46
ttr3_m2_lane1_s46 ttr3_pd_lane2_s46 fair_ddpo_s46_lane1 mqa_eval_lane2_r2 meas_a0_fixdev_lane1
fair_long_pair_gpuA_s43 fair_long_pair_gpuA_s44 d1_gram_s45_init d1_gram_s45_A3_2560 d1x_gram_s45_A3_2560 d1x_gram_s45_A6_2560
d1b_gram_s45_A3_2560 d1b_gram_s45_A6_2560 gradbank_v1_A_lane1 gradbank_v1_B_lane2""".split()
ARM_KEYS = ["final20_reference_deviation", "worst_reference_window", "learning_rate", "drift_match_success", "c_max_used",
            "c_final", "first_constrained_update", "constrained_updates", "updates_at_c_max"]
TOP = ["state", "reason", "paired_training_seed", "training_seed", "paired_arms", "new_arms", "samples_per_arm",
       "learning_rate", "reward_transform", "matched_eval_pairs", "worst_reference_window", "drift_target",
       "all_arms_drift_matched", "parameter_updates", "measurement", "diagnostic", "variant", "checkpoint", "groups",
       "n_vectors", "a3_reconstruction_rel_err", "backward_passes", "elapsed_seconds", "eval_cohort",
       "same_lr_long_pair", "scorer_returncode"]


def headline(d):
    h = {k: d[k] for k in TOP if k in d}
    if "a6_block_reconstruction_rel_err" in d:
        h["a6_block_reconstruction_rel_err"] = d["a6_block_reconstruction_rel_err"]
    arms = {}
    for a, s in (d.get("arm_summaries") or {}).items():
        arms[a] = {k: s[k] for k in ARM_KEYS if k in s}
        c = s.get("controller")
        if c:
            arms[a]["controller"] = c.get("name")
    if arms:
        h["arm_summaries"] = arms
    for k in ("global_deviation_ratios_final20", "a1_summary"):
        if k in d:
            h[k] = d[k]
    fs = d.get("fixed_state_measurement") or {}
    if "D_fixed" in fs:
        h["fixed_state_D"] = fs["D_fixed"]
    v = (d.get("validation") or {}).get("A6_minus_A3")
    if v:
        h["validation_A6_minus_A3"] = v
    if "panels" in d:
        h["panels_A6_minus_A3"] = {s: p["validation"]["A6_minus_A3"] for s, p in d["panels"].items()}
        h["panel_control_guards"] = d.get("panel_control_guards")
        h["fixed_state_n"] = {k: d["fixed_state"][k] for k in ("n_checkpoints", "n_states")} if "fixed_state" in d else None
    if isinstance(d.get("arms"), list) and d["arms"] and "MQAScore_default_attributes" in d["arms"][0]:
        h["mqa"] = [{"set": a["set"], "arm": a["arm_label"], "n": a["count"],
                     "MQAScore_default_attributes": a["MQAScore_default_attributes"],
                     "MQAScore_all_attributes": a["MQAScore_all_attributes"]} for a in d["arms"]]
    return h


def f(x):
    return "" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))


def main():
    rows = []
    for name in ORDER:
        d = json.loads((HERE / "items" / (name + ".json")).read_text(encoding="utf-8"))
        rows.append({"item": name, **headline(d)})
    (HERE / "track_b_items.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    L = ["| item | state | seed | 配對 arms(新增) | 樣本/arm | lr | worst_reference_window | drift_target | A6−A3 R(該 seed 的基準對) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        v = r.get("validation_A6_minus_A3") or {}
        arms = "/".join(r.get("paired_arms", [])) + (f"(新增 {'/'.join(r['new_arms'])})" if r.get("new_arms") else "")
        L.append("| " + " | ".join([r["item"], r["state"], f(r.get("paired_training_seed", r.get("training_seed"))), arms,
                                     f(r.get("samples_per_arm")), f(r.get("learning_rate")),
                                     f(r.get("worst_reference_window")), f(r.get("drift_target")), f(v.get("R"))]) + " |")
    L += ["", "## Arm 層級(來自各 item 的 arm_summaries)", "",
          "| item | arm | controller | final20 reference deviation | worst_reference_window | drift_match_success | c_max_used | c_final | constrained_updates |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for a, s in (r.get("arm_summaries") or {}).items():
            L.append("| " + " | ".join([r["item"], a, f(s.get("controller")), f(s.get("final20_reference_deviation")),
                                         f(s.get("worst_reference_window")), f(s.get("drift_match_success")),
                                         f(s.get("c_max_used")), f(s.get("c_final")), f(s.get("constrained_updates"))]) + " |")
    L += ["", "## 固定狀態 reference deviation D_fixed(item 內的 fixed_state_measurement)", "",
          "| item | arm | D_fixed |", "|---|---|---|"]
    for r in rows:
        for a, v in (r.get("fixed_state_D") or {}).items():
            L.append(f"| {r['item']} | {a} | {f(v)} |")
    L += ["", "## 梯度 Gram 診斷(d1 / d1x / d1b;訓練 seed 45,parameter_updates = 0)", "",
          "| item | 檢查點 | groups | n_vectors | a3_reconstruction_rel_err | a6 block 重建誤差 mean [min, max] |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("diagnostic"):
            b = r.get("a6_block_reconstruction_rel_err")
            bs = (f"{f(b['mean'])} [{f(b['min'])}, {f(b['max'])}]" if isinstance(b, dict) else
                  (f"{f(sum(b)/len(b))} [{f(min(b))}, {f(max(b))}]" if b else ""))
            L.append(f"| {r['item']} | {f(r.get('checkpoint'))} | {f(r.get('groups'))} | {f(r.get('n_vectors'))} | {f(r.get('a3_reconstruction_rel_err'))} | {bs} |")
    L += ["", "## MQAScore(mqa_eval_lane2_r2;HW3 協定;每組 24 首;set 名稱內含 seed)", "",
          "| set | arm | n | MQAScore_default_attributes | MQAScore_all_attributes |", "|---|---|---|---|---|"]
    for r in rows:
        for m in r.get("mqa", []):
            L.append(f"| {m['set']} | {m['arm']} | {m['n']} | {f(m['MQAScore_default_attributes'])} | {f(m['MQAScore_all_attributes'])} |")
    L += ["", "## 同 seed 面板 A6−A3(meas_a0_fixdev_lane1)", "", "| 面板 seed | R | CLAP_center10s | trailing_silent_seconds | rms |", "|---|---|---|---|---|"]
    for r in rows:
        for s, v in (r.get("panels_A6_minus_A3") or {}).items():
            L.append(f"| {s} | {f(v['R'])} | {f(v['CLAP_center10s'])} | {f(v['trailing_silent_seconds'])} | {f(v['rms'])} |")
    (HERE / "TRACK_B_ITEMS_TABLE.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(len(rows), "items")


if __name__ == "__main__":
    main()
