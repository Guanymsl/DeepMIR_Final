"""Two extra looks at finished F1 / F2 items (review notes N4 and N8 of REVIEW_CODE_33f.md). CPU, read only, no scores of the
generated D100 clips are read. They change no rule and no label of the frozen files; a difference is reported to a person.

usage: python extra_looks33f.py CODE ROOT          CODE = the expr4 folder of the bundle, ROOT = the folder that holds ext/<ID>;
       the environment of the items is needed (GCCA_ROOT)

Version 2 (2026-12-31): N4 compares in the form in which ext/w33.py records the values. Version 1 compared bare tensor hashes, but
checks.json holds applied_state_sha256 = "lora:" + state_sha256(state) (w33.py, applied()) and state_sha256 = the sha256 of the file
state.pt (gen.resolve_model); version 1 therefore printed DIFFERENT for every item, right or wrong. New: a control that must fail
(factor + 0.001). N8 is unchanged.

N4 (F1): the adapter state that every arm really ran with = the pinned file, with lora_B times the factor exactly once.
N8 (F2): round 1 of FLIP_NFT_s uses the start adapter, prompt and seeds of its control: the raw rewards are equal up to rounding of
         the GPU, the advantages are those of minus the raw rewards, and the values given to the loss are 0.5 + advantage / 10.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

SCALES = {("INF", 42): 0.742, ("INF", 43): 0.512, ("INF", 44): 0.873, ("SHUF", 42): 1.347, ("SHUF", 43): 1.952, ("SHUF", 44): 1.146}
TRAINED = {"INF": "P2_RSF_base_s{}", "SHUF": "SHUF_NFT_s{}"}


def floats(row, col):
    return [float(x) for x in str(row[col]).split(";")]


def n4(root, kind, seed, state_sha256, scaled_state, load):
    f = root / "ext" / f"F1_{kind}_s{seed}" / "checks.json"
    if not f.is_file():
        return {"state": "NOT THERE YET"}
    arms = json.loads(f.read_text(encoding="utf-8"))["arms"]
    pt = root / "ext" / TRAINED[kind].format(seed) / "run" / "checkpoints" / "round_125" / "state.pt"
    st, pin = load(pt), hashlib.sha256(pt.read_bytes()).hexdigest()
    q, sha = SCALES[kind, seed], lambda state: "lora:" + state_sha256(state)
    want = {"full": sha(st), "matched": sha(scaled_state(st, q))}
    twice, other = sha(scaled_state(scaled_state(st, q), q)), sha(scaled_state(st, q + 0.001))
    ok = {a: arms[a]["applied_state_sha256"] == [w] for a, w in want.items()}
    ok["file"] = all(arms[a]["state_sha256"] == [pin] for a in ("full", "matched"))
    wrong = {"scaled_twice": twice, "factor_plus_0.001": other, "unscaled": want["full"]}
    wrong = {k: arms["matched"]["applied_state_sha256"] == [w] for k, w in wrong.items()}                    # every one must be false
    return {"state": "OK" if all(ok.values()) and not any(wrong.values()) else "DIFFERENT", **ok, **wrong}


def n8(root, seed, group_advantages, tol=0.01):
    a, b = (root / "ext" / f"{n}_s{seed}" / "run" / "training_log.csv" for n in ("P2_RSF_base", "FLIP_NFT"))
    if not b.is_file():
        return {"state": "NOT THERE YET"}
    ra, rb = (list(csv.DictReader(p.open(encoding="utf-8", newline=""))) for p in (a, b))
    x, y = ra[0], rb[0]
    big = lambda u, v: max(abs(p - q) for p, q in zip(u, v, strict=True))                                          # noqa: E731
    d = {"raw_vs_control": big(floats(x, "raw_rewards"), floats(y, "raw_rewards"))}
    adv, loss = [], []
    for r in rb:
        g = [float(v) for v in group_advantages([-t for t in floats(r, "raw_rewards")])]
        adv.append(big(g, floats(r, "advantage_values")))
        loss.append(big([min(1.0, max(0.0, 0.5 + min(5.0, max(-5.0, v)) / 10)) for v in g], floats(r, "loss_input_values")))
    d.update(advantages_all_rounds=max(adv), loss_values_all_rounds=max(loss), rounds=len(rb),
             same_prompt_and_seeds=x["prompt_sample_id"] == y["prompt_sample_id"] and x["seeds"] == y["seeds"])
    ok = d["same_prompt_and_seeds"] and d["raw_vs_control"] <= tol and max(adv) <= 1e-4 and max(loss) <= 1e-4
    return {"state": "OK" if ok else "DIFFERENT", **d}


def main(code, root):
    sys.path.insert(0, str(code))
    import numpy as np
    import torch
    import yaml
    from algorithms import group_advantages
    from algorithms.policy import state_sha256
    from ext.w33 import scaled_state
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)["lora"]                                 # noqa: E731
    # the eps of the training recipe itself (1e-4), not the optimizer's 1e-8 (found by the reviewer of the deployment package)
    eps = float(yaml.safe_load((Path(code) / "configs" / "expr4.yaml").read_text(encoding="utf-8"))["train"]["advantage"]["eps"])
    adv = lambda v: np.asarray(group_advantages(np.asarray(v, dtype=np.float64), eps)[0])                          # noqa: E731
    out = {f"F1_{k}_s{s}": n4(Path(root), k, s, state_sha256, scaled_state, load) for k, s in SCALES}
    out.update({f"FLIP_NFT_s{s}": n8(Path(root), s, adv) for s in (42, 43, 44)})
    for k, v in out.items():
        print(k, json.dumps(v))
    print("EXTRA LOOKS", "OK" if all(v["state"] == "OK" for v in out.values()) else "NOT ALL OK (see the lines above)")
    return out


if __name__ == "__main__":
    main(*sys.argv[1:3])
