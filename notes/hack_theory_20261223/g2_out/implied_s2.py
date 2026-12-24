"""Post-hoc description (not a test): the modal variance s^2 that the closed-form tilt curve of T4,
phi = 1 - q / sqrt(1 + q^2), q = (1 - t_c) s / t_c, would need to give each observed retained fraction of G2.
Reads g2_result.json only.  Point estimates and the ends of the 95 % interval of rho."""
import json, math, sys
j = json.load(open(sys.argv[1], encoding="utf-8"))
TC = {"low04": 0.4, "low06": 0.6, "low08": 0.8}
def s2(phi, tc):
    if phi is None or not (0.0 < phi < 1.0): return float("nan")
    u = 1.0 - phi                       # q / sqrt(1 + q^2)
    q = u / math.sqrt(1.0 - u * u)
    return (q * tc / (1.0 - tc)) ** 2
# self-check against the pre-registered table (GPU_SPEC 2.5): s^2 = 1 -> .17/.45/.76, s^2 = 4.5 -> .05/.18/.53, s^2 = 10 -> .02/.10/.38
for v, row in ((1.0, (.17, .45, .76)), (4.5, (.05, .18, .53)), (10.0, (.02, .10, .38))):
    for (g, tc), want in zip(TC.items(), row):
        q = (1 - tc) * math.sqrt(v) / tc
        assert abs((1 - q / math.sqrt(1 + q * q)) - want) < 0.006, (v, g)
        assert abs(s2(1 - q / math.sqrt(1 + q * q), tc) - v) < 1e-9
print("self-check against the pre-registered table: ok")
for ck in ("ctl_s42", "weak_s43", "weak_s44"):
    g = j["checkpoints"][ck]["gates"]
    for key, name in (("rho_m3", "M3 "), ("rho_cen", "cen")):
        out = []
        for gate, tc in TC.items():
            r = g[gate][key]; lo, hi = r["ci95"]
            out.append(f"{gate} rho={r['value']:.3f} s2={s2(r['value'], tc):5.1f} [{s2(hi, tc):.1f}, {s2(lo, tc):.1f}]")
        print(ck, name, " | ".join(out))
