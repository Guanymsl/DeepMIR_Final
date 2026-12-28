"""Print the key numbers of s1/s2/s3 result JSONs (for writing RESULTS.md). usage: python summarize.py RESULTS_DIR"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1])
EST = ("mean", "body24", "posdebias", "posstd", "trim10", "median", "cvar20", "tailcap")


def f(x, k=3):
    return "nan" if x is None or x != x else f"{x:+.{k}f}"


def ci(st, k=3):
    return f"{f(st['est'], k)} [{f(st['ci95'][0], k)}, {f(st['ci95'][1], k)}]"


s1 = json.loads((R / "s1_results.json").read_text())
S = s1["stats"]
print("== S1 checks", json.dumps(s1["checks"]))
for w in ("nonA6", "all"):
    for q in ("PQ", "CU"):
        print(f"-- tau pool {w} {q}")
        for e in EST:
            d = S.get(f"dtau|pool|{w}|{q}|{e}")
            print(f"  {e:9s} tau {ci(S[f'tau|pool|{w}|{q}|{e}'])}  d_vs_mean {ci(d) if d else '-'}")
for fam in ("F46", "F42"):
    print(f"-- tau {fam} all PQ:", " ".join(f"{e}={f(S[f'tau|{fam}|all|PQ|{e}']['est'])}" for e in EST))
print("-- tau pool4 all PQ:", " ".join(f"{e}={f(S[f'tau|pool4|all|PQ|{e}']['est'])}" for e in EST))
for fam in ("F43", "F44"):
    print(f"-- tau {fam} all PQ (sign agreement):", " ".join(f"{e}={f(S[f'tau|{fam}|all|PQ|{e}']['est'])}" for e in EST))
print("-- hack gap: delta PQ per seed:", {k: f(S[f"delta|{k}:A6-A3|PQ"]["est"]) for k in ("F42", "F43", "F44", "F46")})
for e in EST:
    row = " ".join(f"{k}:{f(S[f'delta|{k}:A6-A3|{e}']['est'], 2)}" for k in ("F42", "F43", "F44", "F46"))
    dh = S.get(f"dH|seedmean|{e}")
    print(f"  {e:9s} delta {row} | H seedmean {ci(S[f'H|seedmean|{e}'])} | dH {ci(dh) if dh else '-'}")
print("-- extra contrasts H (PQ):")
for k in ("F42:A6hi-A3hi", "F46:PDA6-A3", "F46:DMA6-A3", "F46:R0A6-A3", "F46:R0A6-A6", "F46:R0A3-A3",
          "F42:DDPO_lr3e4_2560-A3", "F42:DDPO_lr1e4_1280-A3u320", "F42:DDPO_lr6e4_1280-A3u320"):
    print(f"  {k:28s} dPQ {f(S[f'delta|{k}|PQ']['est'],2)} | " + " ".join(
        f"{e}={f(S[f'delta|{k}|{e}']['est'], 2)}" for e in ("mean", "body24", "trim10", "median", "cvar20", "tailcap", "posstd")))
print("-- tail share pool:", " ".join(f"{e}={ci(S[f'share|pool|{e}'], 2)}" for e in EST))
for fam in ("F46", "F42", "F43", "F44"):
    print(f"   {fam}:", " ".join(f"{e}={f(S[f'share|{fam}|{e}']['est'], 2)}" for e in EST), "tailV", f(S[f"tailV|{fam}"]["est"], 2))
print("   tailV pool", ci(S["tailV|pool"], 3))
print("-- reliability A3 vs A3rep:", " ".join(f"{e}={ci(S[f'rel|{e}'], 2)}" for e in list(EST) + ["PQ", "CU"]))
print("-- arm means F46/F42 (mean, body24, tail_mean_r, PQ, last1):")
for fam in ("F46", "F42", "F43", "F44"):
    for a, m in s1["arm_means"][fam].items():
        print(f"   {fam} {a:16s} mean {m['mean']:+.3f} body {m['body24']:+.3f} tail {m['tail_mean_r']:+.3f} PQ {m['PQ']:.3f} CU {m['CU']:.3f} last1 {m['last1_rel_db']:+.2f}")

s2 = json.loads((R / "s2_results.json").read_text())
S = s2["stats"]
print("== S2 checks", json.dumps(s2["checks"]), json.dumps(s2["hypothesis_S2H"]))
for name in ("pool", "F46", "F42", "F43", "F44"):
    print(f"-- {name}")
    for v in ("A6", "A6R0", "PB", "CC"):
        print(f"  {v:5s} tailmass {ci(S[f'tailmass|{name}|{v}'])} rho {ci(S[f'rho|{name}|{v}']) if f'rho|{name}|{v}' in S else '-'}"
              f" r {f(S[f'r|{name}|{v}']['est']) if f'r|{name}|{v}' in S else '-'} bodyret {f(S[f'bodyret|{name}|{v}']['est'])}")
    for v in ("PB", "CC"):
        print(f"  d {v}-A6 tailmass {ci(S[f'dtailmass|{name}|{v}-A6'])} d|rho| {ci(S[f'dabsrho|{name}|{v}-A6'])}")
print("-- arm mean tail credit (A6 / PB):")
for fam in ("F46", "F42"):
    for a in s2["arms"][fam]:
        print(f"   {fam} {a:16s} A6 {ci(S[f'armtail|{fam}|A6|{a}'], 2)}  PB {ci(S[f'armtail|{fam}|PB|{a}'], 2)}")
print("-- sign stability:", json.dumps({k: v for k, v in s2["sign_stability"].items() if k.startswith("pool")}))
print("-- sensitivity random4:", json.dumps(s2["sensitivity_random4"]))

s3 = json.loads((R / "s3_results.json").read_text())
print("== S3", s3["params"])
for name, sc in s3["scenarios"].items():
    print(f"-- {name} ({sc['note']}) coords {sc['coords']} E {sc['E_total']:.0f} spike {sc['spike']} centroid {sc['energy_centroid']:.1f}")
    for t, c in sc["checkpoints"].items():
        print(f"   t={t}: F_exact {c['F_exact']:.3f} F_s1 {c['F_short_start']:.3f} ({c['relerr_short_start_vs_exact']:+.2%}) "
              f"F_cen {c['F_short_centre']:.3f} ({c['relerr_short_centre_vs_exact']:+.2%}) sim {c['sim_vhat_ratio_pooled']:.3f} "
              f"[{c['sim_vhat_ratio_reps']['ci95_mc'][0]:.3f},{c['sim_vhat_ratio_reps']['ci95_mc'][1]:.3f}] ({c['sim_vs_exact_relerr']:+.2%}) "
              f"coordmean {c['sim_mean_coordinatewise_ratio']:.3f} | step {c['sim_step_ratio_pooled']:.4f} vs F^-1/2 {c['F_exact^-1/2']:.4f} ({c['step_vs_Fexact^-1/2_relerr']:+.2%})")
    for rho, r in sc["recovery"].items():
        sv = r["sim_vhat_reps"]
        print(f"   rho={rho}: closed s1 {r['closed_short_start']:.1f} cen {r['closed_short_centre']:.1f} exact {r['closed_exact']:.1f} "
              f"| sim vhat {r['sim_vhat_pooled']} reps {json.dumps(sv)} | sim step {r['sim_step_pooled']}")
