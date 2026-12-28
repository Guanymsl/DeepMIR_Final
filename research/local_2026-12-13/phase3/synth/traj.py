import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import synth_flow as sf
cache = Path(sys.argv[1]); cfgs = json.loads(sys.argv[2])
for c in cfgs:
    s = sf.run(c, cache, Path("results/smoke/tmp.json"), log=lambda *a: None)
    print(c["env"], c["arm"]["name"], "lr", c.get("lr"), f"{s['seconds']:.0f}s")
    for r in s["rows"]:
        print("  ", r["upd"], " ".join(f"{k}={r[k]:.3f}" for k in ("true","true_body","proxy","loud","jitter","style","ref_dev","saturation")))
