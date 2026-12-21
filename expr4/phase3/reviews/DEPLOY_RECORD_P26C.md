# Deploy record — wave 26c (prereg A3: early raw/EMA at u5 on the 5070 Ti)

- **Deployed:** 2026-12-21T02:44:53Z. plan `9051bedb` → `e6864330`, bundle `expr4_phase3_w26c_v1` (manifest `8dcd9720…`, 437 files). Simulation: 57 pre-existing items, 57 identical decisions. No controller or experiment-code change.
- **Items:** `e4x_P3_RAWEMA_R{0,1,2}_S1` (lane 1, priority 82, 45-min limit). Each evaluates raw + EMA at u5 plus same-card Base on 20 VAL prompts (KL/FAD on 19), analysis only, own folder. First job: 1900.
- **Review:** `INDEPENDENT_REVIEW_P26C.md` (sha256 abd9d80c…), ADOPT, 0 blockers. Note: these items share priority 82 with the official RAWEMA items, so an official item may start up to ~45 min later; lane 0 is unaffected.
- **Measured S1 throughput (5090):** 34.6–35.8 s per update, peak VRAM 7.98 GB; S1 for all three arms PASS by 02:02Z.
- **Features-integrity finding (Phase 2, not fixed here):** the four matched-LR replicate gates failed with `_features.npz differs from accepted STATUS`. The features files are unchanged since acceptance (mtime equals the STATUS update time). The accepted STATUS of those older items never registered `_features.npz` in `outputs` (e.g. P2_DDPO_lr3e4 lists 7 outputs, none of them the features file), so the gate (`require_features`) fails closed. The data is intact. A fix needs a reviewed gate change; the gate stays unchanged.
