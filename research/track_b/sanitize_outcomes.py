"""把 controller 的逐項 outcome JSON 去識別化後寫入 items/(只做刪除與改名,不改任何數值)。

用法:python sanitize_outcomes.py RAW_DIR OLD=NEW [OLD=NEW ...]
  RAW_DIR 內是 controller 的 results/*.json(不在 repo 內);OLD=NEW 是機器代號改名(舊代號只在本機,故不寫在程式裡)。
- 刪除:bundle_files / imported_files / panel_inputs / audio_dir / gpu / card / output / *_sha256 / results_files /
  source_guards / scorer / set_report 內的檔案路徑 等(檔案路徑、雜湊、硬體型號)。
- 改名:依 OLD=NEW 參數取代 item 名稱與字串內的機器代號(本次為 gpuA / gpuB;lane0/lane1/lane2 保留)。
- 長數值陣列(> 12 項)改為 {n, mean, min, max};不改其他數值。
"""
import json, re, sys
from pathlib import Path

PUBLIC_ITEMS = """fact_r0_pair_gpuA_s42 dm_pair_gpuA_s42 fact_r0_a6_gpuB_s46 fact_r0_a3_lane1_s46 dm_pd_lane1_s46 dm_lr_lane1_s46
ttr3_m2_lane1_s46 ttr3_pd_lane2_s46 fair_ddpo_s46_lane1 mqa_eval_lane2_r2 d1_gram_s45_init d1_gram_s45_A3_2560
d1x_gram_s45_A3_2560 d1x_gram_s45_A6_2560 d1b_gram_s45_A3_2560 d1b_gram_s45_A6_2560 meas_a0_fixdev_lane1
fair_long_pair_gpuA_s43 fair_long_pair_gpuA_s44 gradbank_v1_A_lane1 gradbank_v1_B_lane2""".split()
RENAMES = {}
DROP = {"bundle_files", "imported_files", "panel_inputs", "audio_dir", "gpu", "card", "output", "output_sha256", "file",
        "sha256", "tags_sha256", "fixed_states_sha256", "results_files", "source_guards", "scorer", "set_report",
        "placement", "full_checkpoint_verified_meaning", "worst_reference_window_meaning"}


def pub(s):
    for old, new in RENAMES.items():
        s = s.replace(old, new)
    return s


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in DROP}
    if isinstance(x, list):
        if len(x) > 12 and all(isinstance(i, (int, float)) for i in x):
            return {"n": len(x), "mean": sum(x) / len(x), "min": min(x), "max": max(x)}
        return [clean(i) for i in x]
    if isinstance(x, str):
        if "/" in x:
            x = x.split("/")[0]
        return pub(x)
    return x


def main(raw, renames):
    RENAMES.update(dict(r.split("=", 1) for r in renames))
    out = Path(__file__).resolve().parent / "items"
    out.mkdir(exist_ok=True)
    for f in sorted(Path(raw).glob("*.json")):
        name = pub(f.stem)
        if name not in PUBLIC_ITEMS:
            continue
        d = {"item": name, **clean(json.loads(f.read_text(encoding="utf-8")))}
        (out / (name + ".json")).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
