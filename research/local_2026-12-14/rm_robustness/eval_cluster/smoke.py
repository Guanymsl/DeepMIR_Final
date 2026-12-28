"""Smoke test: load every extractor, run it on 2 clips of the fact_s46 panel (A3), report shapes / timing and the
relative difference to the local cache values uploaded in verify/verify_pack_fact_s46.npz. Writes nothing under
results/. usage: python smoke.py [kinds]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import numpy as np  # noqa: E402


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def main():
    kinds = sys.argv[1].split(",") if len(sys.argv) > 1 else ["signal", "vggish", "mert", "muq", "clap", "audiobox"]
    C.set_threads(6)
    d = next(s for s in C.discover() if s[0].startswith("fact_r0_a6_"))[1]
    items = [c for c in C.clips(d) if c[0] == "A3"][:2]
    pack = np.load(C.CE / "verify/verify_pack_fact_s46.npz")
    for kind in kinds:
        t0 = time.time()
        if kind == "audiobox":
            import audiobox as AB
            ext = AB.Audiobox()
        else:
            import extract as E
            ext = E.EXT[kind]()
        tl = time.time() - t0
        for a, w, sc in items:
            key = f"{a}/{w.name}"
            x = C.load(w)
            t1 = time.time()
            out = ext.run(x) if kind == "audiobox" else ext.run(x, C.caption(sc["example_id"]))
            dt = time.time() - t1
            msg = f"{kind}: load {tl:.0f}s run {dt:.1f}s"
            if kind == "audiobox":
                msg += f" rel_vs_local={rel(out, pack[key + '::ab_scores']):.2e}"
            else:
                shp = {k: v.shape for k, v in out.get("npy", {}).items()}
                msg += f" {shp}"
                if kind == "muq":
                    msg += (f" rel_full={rel(out['npy']['muq_full'], pack[key + '::muq_full']):.2e}"
                            f" rel_win={rel(out['npy']['muq_win'], pack[key + '::muq_win']):.2e}"
                            f" text={'sim_full' in out['json']}")
                if kind == "signal":
                    j = out["json"]
                    msg += " " + " ".join(f"{f}:{abs(j[f] - float(pack[key + '::sig_' + f])):.1e}"
                                          for f in ("last1_rel_db", "trailing_silence_s", "body_db", "rms"))
                if kind == "clap":
                    msg += f" center_music={out['json'].get('CLAP_center10s_music', float('nan')):.3f} sidecar={sc['CLAP_center10s']:.3f}"
            print(msg, flush=True)
        del ext


if __name__ == "__main__":
    main()
