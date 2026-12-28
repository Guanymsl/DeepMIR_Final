"""EXPLORATORY (not pre-registered) cross-job descriptive contrasts for seed 46:
A1 (DDPO, panel of fair_ddpo_s46_lane1) vs the temporal-trust-region arms PD3A6 / M23A6 / PDA6 (panel of ttr3_m2_lane1_s46).

Why this is allowed as descriptive evidence: both panels use the same 24 development prompts and the same
generation seeds, and both were generated on the same GPU model.  Pairing is on (example_id, generation_seed).
Anchor check: the A3 and A6 arms appear in both panels.  If their sidecar wav_sha256 match prompt-by-prompt,
the two panels are bitwise-consistent and the cross-job pairing is clean.  If the anchors do not match, the
output says so and every contrast is labelled 'anchor mismatch'.

Prompt bootstrap: B = 10000, 95 % percentile.  RNG per contrast
np.random.default_rng([20261214, int(sha256(name)[:12], 16)]).  Holm adjustment is done over this file's
contrasts on PQ only (descriptive).  The output holds no example ids or captions.

usage: python ddpo_s46_crossjob.py PERCLIP_DIR OUTPUTS_DIR OUT.json"""
import glob, hashlib, json, sys
import numpy as np

D, O, OUT = sys.argv[1:4]
B = 10000
KEYS = ["PQ", "CE", "CU", "PC", "CLAP_center10s_music", "MuQ_text_sim", "last1_rel_db", "fade_cancel", "trailing_silence_s"]
DDPO, TTR = "fair_ddpo_s46_lane1", "ttr3_m2_lane1_s46"


def rng(name):
    return np.random.default_rng([20261214, int(hashlib.sha256(name.encode()).hexdigest()[:12], 16)])


def load(setname):
    rows = json.load(open(f"{D}/{setname}.perclip.json"))["rows"]
    P = {}
    for r in rows:
        P.setdefault(r["arm"], {})[(r["example_id"], str(r["generation_seed"]))] = r
    return P


def shas(setname, arm):
    out = {}
    for f in glob.glob(f"{O}/{setname}/{arm}/*.json"):
        j = json.load(open(f))
        if "wav_sha256" in j:
            out[(j["example_id"], str(j["generation_seed"]))] = j["wav_sha256"]
    return out


Pd, Pt = load(DDPO), load(TTR)
anchor = {}
for a in ("A3", "A6"):
    s1, s2 = shas(DDPO, a), shas(TTR, a)
    common = sorted(set(s1) & set(s2))
    anchor[a] = {"n_common": len(common), "n_equal": int(sum(s1[k] == s2[k] for k in common))}
clean = all(v["n_common"] == 24 and v["n_equal"] == 24 for v in anchor.values())

res = {"label": "EXPLORATORY cross-job descriptive (not pre-registered)", "anchor_bitwise": anchor,
       "anchor_clean": clean, "contrasts": {}}
pvals = {}
for other in ("PD3A6", "M23A6", "PDA6"):
    name = f"A1 - {other}"
    if "A1" not in Pd or other not in Pt:
        res["contrasts"][name] = "missing arm"
        continue
    keys = sorted(set(Pd["A1"]) & set(Pt[other]))
    row = {"n": len(keys)}
    g = rng(name)
    idx = g.integers(0, len(keys), size=(B, len(keys)))
    for k in KEYS:
        x = np.array([float(Pd["A1"][q][k]) if Pd["A1"][q].get(k) is not None else np.nan for q in keys])
        y = np.array([float(Pt[other][q][k]) if Pt[other][q].get(k) is not None else np.nan for q in keys])
        d = x - y
        if np.isnan(d).any():
            row[k] = "nan present"
            continue
        bs = d[idx].mean(1)
        row[k] = {"mean": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        if k == "PQ":
            pvals[name] = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    res["contrasts"][name] = row
# Holm over PQ bootstrap p-values (descriptive only)
order = sorted(pvals, key=pvals.get)
m, run = len(order), 0.0
holm = {}
for i, n in enumerate(order):
    run = max(run, min(1.0, (m - i) * pvals[n]))
    holm[n] = run
res["PQ_boot_p"] = pvals
res["PQ_holm"] = holm
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps({"anchor_clean": clean, "PQ": {n: res["contrasts"][n]["PQ"] for n in res["contrasts"]
                                                 if isinstance(res["contrasts"][n], dict)}, "holm": holm}))
