"""Compact text summary of all aggregate results (no example ids, no captions) -> stdout and results/SUMMARY.md.
usage: python summarize.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def f(x, d=3):
    return "nan" if x is None or x != x else f"{x:.{d}f}"


def main():
    lines = ["| set | arm | MuQ text | CE | CU | PC | PQ | fade_cancel | div MuQ | div CLAP | FD vggish vs A3 | FD mert vs A3 | FD clap vs A3 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    paired = ["| set | contrast | dMuQ text [CI] | dPQ [CI] | dlast1_rel_db [CI] | dfade_cancel [CI] | ddiv MuQ [CI] p |",
              "|---|---|---|---|---|---|---|"]
    for p in sorted(C.RES.glob("*.json")):
        if p.name in ("STATUS.json", "verification.json"):
            continue
        j = json.loads(p.read_text())
        if not j.get("complete"):
            continue
        s = j["set"]
        for a in j["arms"]:
            pa = j["per_arm"][a]
            fd = lambda k: j["fd"][k].get(f"{a}_vs_A3", {}).get("fd")  # noqa: E731
            lines.append(f"| {s} | {a} | {f(pa['MuQ_text_sim']['mean'])} | " + " | ".join(f(pa[x]['mean'], 2) for x in ("CE", "CU", "PC", "PQ"))
                         + f" | {f(pa['fade_cancel']['mean'], 2)} | {f(j['diversity']['MuQ'][a]['div'])} | {f(j['diversity']['CLAP'][a]['div'])}"
                         + f" | {f(fd('vggish'), 2)} | {f(fd('mert'), 2)} | {f(fd('clap'), 3)} |")
        for c, v in j["paired"].items():
            dv = j["diversity"]["MuQ"].get(c, {})
            ci = lambda m: f"{f(v[m]['mean'])} [{f(v[m]['ci95'][0])}, {f(v[m]['ci95'][1])}]"  # noqa: E731
            paired.append(f"| {s} | {c} | {ci('MuQ_text_sim')} | {ci('PQ')} | {ci('last1_rel_db')} | {ci('fade_cancel')} | "
                          f"{f(dv.get('diff'))} [{f(dv.get('boot_ci95', [None, None])[0])}, {f(dv.get('boot_ci95', [None, None])[1])}] p={f(dv.get('perm_p_two_sided'), 4)} |")
    txt = "\n".join(lines + [""] + paired)
    (C.RES / "SUMMARY.md").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
