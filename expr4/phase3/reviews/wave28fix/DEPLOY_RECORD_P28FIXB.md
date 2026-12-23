# Deploy record: wave 28 SFT fix, variant 28fixb

- **Deployed 2026-12-23T02:22:48Z**, rc 0. No controller code changed. Jobs running at the time were not touched.
- Bundle `expr4_w28fix_v1`, 914 files, manifest `808039439eb3b33a681bdc2c030816939471bf89a88fa9dd042604b4dc7b0436`. The old bundle `expr4_w28_v1` stays as it was.
- Plan `1542ffa9…` → `626142e6d96ac5f96cccaedbc83d4ad5c5e094462954e3ddfad34ffe6ff5ca1b`, 692 → 697 items.
- Independent review: ADOPT, sha256 `6fd437fb0960108f625c2e51313fcf9df97cff1729fd5f8b6a6ba91cafd6128a` (`INDEPENDENT_REVIEW_P28FIXB.md`).
- **Cause:** the policy fingerprint check refused every SFT NFT / DDPO / MEANO training at start. `SFT_NFT_s42` failed this way and wrote no training data.
- **Reruns:** `SFT_NFT_s42_r2`, `SFT_NFT_s43_r2` (lane 0), `CARD_TEST_B12_r2`, `SFT_TEST_NFT_s42_r2` (lane 2). The failed records are kept.
- **New:** `CARDFIX_STATS` (lane 1). It is `CARD_STATS` run again once the missing B1 / B2 records exist, so that the preregistered B2w vs B1w comparison is complete. `SFT_PREREG.md` does not name it; report it as a rerun of `CARD_STATS`.
- **Same items, fixed bundle:** `SFT_NFT_s44`, `SFT_DDPO_s42`–`s44`, `SFT_MEANO_s42`–`s44`, `SFT_TEST_NFT_s43`, `SFT_STATS_CORE`, `SFT_STATS_MEANO`, `MATRIX_*`.
- Training hardware, seeds, thresholds and recipes are unchanged from `SFT_PREREG.md`.
- **Expected:** `SFT_NFT_s43` was already queued with the old bundle. It fails at start, and then `SFT_NFT_s43_r2` becomes ready.
- **Not verified before the deploy:** a full 200-round SFT training and its evaluation on a real GPU. Check the first `SFT_NFT_s42_r2` run.
