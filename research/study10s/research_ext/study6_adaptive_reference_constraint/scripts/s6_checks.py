"""Study 6 follow-up checks requested by the independent review (relay models, windowed PI). Usage: python s6_checks.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import s6_lib as L  # noqa: E402

out = {"label": "linear / relay model checks (no data)"}
out["static_plant_relay_late_ptp_logc"] = {
    f"{k}|aw={int(a)}|delay={d}": float(np.ptp(L.relay_static_plant(k, a, delay=d)[-500:]))
    for k in ("v2", "v3") for a in (True, False) for d in (0, 1)}
out["windowed_pi_integrating_radius"] = {f"bkI={i},bkP={p},W={w}": L.radius_windowed_pi_integrating(i, p, w)
                                         for i, p in ((0.1, 0.5), (0.1, 0.0), (0.01, 0.3)) for w in (1, 10)}
grid = np.linspace(0.005, 1.0, 200)
out["W10_max_stable_bkP_at_bkI_0.01"] = float(max(p for p in grid if L.radius_windowed_pi_integrating(0.01, p, 10) < 1))
out["integrating_relay_logD_sd_last2000"] = {
    f"{k}|aw={int(a)}|kp={kp}|b={b}": float(np.std(L.relay_integrating_plant(k, a, b=b, noise=0.6, kp_log=kp)[-2000:]))
    for k in ("v2", "v3") for a in (True,) for kp in (0.0, 0.5) for b in (0.02, 0.1)}
(HERE.parent / "results/s6_checks_results.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
