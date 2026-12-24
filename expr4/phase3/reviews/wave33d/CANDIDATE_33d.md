# Wave 33d candidate: G1b (branching audit of the untrained Base model)

Status: built against the live plan `403117410b43...` of 2026-12-24T17:00:05Z. Not deployed when this file was written.
Branch `codex/w33-mechanism`, commit `546b247d1260fe30540da6091f9391a9d31c0eae`. Code review before this build: commit `94355c6`.
Approved by the project owner on 2026-12-24: untrained 1.5 Base only, inference only, 960 clips, no test100, no further seeds or models.

## 1. The item

One new item, `W33_G1B_BASE`: lane 1 (ws2), priority 992 (behind every open item), needs `X00_devset`, limit 120 min, 16 GB, 8 CPUs. Nothing else in the plan changes; the controller code does not change.
Generation: section 9 of `phase3/docs/W33_MECHANISM_PREREG.md`. Reading: `phase3/docs/g1b/G1B_PREREG.md` and `g1b_analyze.py`, owned by the reward-hacking session.
First step of the item: the stamp check (sha256 of the rules, the analysis and the sums file), then check S1 on the GPU. If either fails, the item ends FAIL before any clip is made.

## 2. Memory and time

Watchdog of `launch.py` (software, not a cgroup limit): stop at 16 GiB RAM of the process tree, below 6 GiB free on the node, or at 85 % of the card. One GPU job at a time on the card.
Peaks of finished items with the same model, the same scorers and one clip at a time, same launcher:

| Item | min | RAM peak GiB | card peak MiB | share of card |
|---|---|---|---|---|
| W33_CHECK_r2 | 4.5 | 3.00 | 7782 | 47.7% |
| W33_G2_CTL_s42 | 34.9 | 8.66 | 9903 | 60.7% |
| W33_G2_WEAK_s43 | 33.0 | 8.55 | 9891 | 60.7% |
| W33_G2_WEAK_s44 | 33.3 | 8.73 | 9919 | 60.8% |
| W33_EV_E2B_M0_s43 | 3.6 | 5.38 | 9921 | 60.9% |

The peak of G1b itself has not been measured. Expected time 27 to 35 min: 38,400 model calls and 960 clips to decode and score, against 50,000 calls and 1,000 clips in a G2 item of 33 to 35 min.

## 3. Hashes

| File | sha256 |
|---|---|
| live base plan (2026-12-24T17:00:05Z) | `403117410b43e95c9f9ef42954410de9050c72945f7c5b75813d3d3651880b96` |
| source tree | `0ed65605151ed366c94f1faba00839438f2c8c0a` |
| built_33d.tar | `f1b50bb2104aabfdb8c18ad3325fe2e0f6a1f1baac72cfc606aacac9b7c9f26d` |
| bundle manifest (expr4_w33d_v1, 1082 files) | `76ac3d98e34d13e1d913b21dcc173b199f5e0c80d9f90d399cf2e70e98ec785f` |
| p25_spec_33d.json | `14eb246501be6e8abc14e07a36196c907fbcae5c0c26f49c4b8fb3b43541e541` |
| EXPECTED_P33d.json | `3db4b6f80b884abbff08428ae0825277921967c1eb133ae34681129437cd3c8d` |
| new plan | `af7708ef1530d08fd9474100f6b0c299e4dfce0eca6e548116df3a8014830243` |
| p24.py | `3bc3bcea2d6795e469306c625167f42e9e65ab5f0cbbe831f5c7ac6822722449` |
| launch.py | `1bda8aebaad62f2493589f2dc60c6e4a8400c5227cd66f42ff731a6b04774815` |
| ext/g1b.py | `c5ab0c6ed918fb7b30ca529a3ed491200d1f55b29f5f30bbb2a668906e7ed8e7` |
| ext/run_ext.py | `2e939e39787376ee66c8904ae92d1fdad109e3efaf5e6939a7c3ac74dab65937` |
| ext/experiments/W33_G1B_BASE.yaml | `eba57ad38d7d2573c6f7f98cb0f6232a59f61c0d549a617be727e9603ba53e94` |
| tests/test_w33_g1b.py | `a2727c70830c9073a35c9abd190153a0dd61442194293566410377a051606fb4` |
| phase3/docs/W33_MECHANISM_PREREG.md | `1e9e2bc4a9b0ae9fa1974c6ffad3de99eea1ca470a999938885c01650c6c370a` |
| phase3/docs/g1b/G1B_PREREG.md | `d0a90ca1344d8124e8ccce9c1103f0222282633734f6ae6110c7ebc826eb339e` |
| phase3/docs/g1b/g1b_analyze.py | `c2feaf640e6a222c72e7c88693c48c2b6f52fd1d0bd81e2c54eb19ab6b6db138` |
| phase3/docs/g1b/test_g1b_analyze.py | `17c99c186c78442002385e71c57c18bc39de199f65cea7a24a394e00a89de73f` |
| phase3/docs/g1b/g1b_colmap.json | `2b349c7ea1f5d434b757687c7c4c1e2354e0acb6f6572e6f277fcafe2a1dd049` |
| phase3/docs/g1b/SHA256SUMS | `ee892ef1fbe254588448eb1f980ff78dcb60274b84cc22fa8b81b60bf2c2e60c` |

## 4. Dry run and simulation

- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: as_is
- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: queue_moved
- `FAKE DEPLOY, DUPLICATE REFUSAL, GATE WALK, AND ROLLBACK PASS`: queue_empty
- `REFUSED WITH NOTHING CHANGED`: plan_changed
- `REFUSED WITH NOTHING CHANGED`: w33d_exists

The gate walk makes 20 checks: exactly one new item, all 731 existing items byte-identical and in the same order, the decisions of all open existing items unchanged before, during and after the item, no repeated start.

```
== scale 1.0 deploy 25 Dec 02:00: started without 28 with 29, peak active 4->4; missing []
     W33_G1B_BASE lane 1 25 Dec 02:03 -> 25 Dec 02:43
   GPU minutes of the new items: 40.0
   existing items that end later (min): {}
   last existing item ends 25 Dec 23:08 -> 25 Dec 23:08

== scale 1.5 deploy 25 Dec 02:00: started without 28 with 29, peak active 4->4; missing []
     W33_G1B_BASE lane 1 25 Dec 02:03 -> 25 Dec 03:03
   GPU minutes of the new items: 60.0
   existing items that end later (min): {}
   last existing item ends 26 Dec 11:04 -> 26 Dec 11:04
```

Deployment times over 24 hours, every 20 minutes:

- duration x1: 69 of 72 deploy times delay no existing item. Largest delay per item: MATRIX_full 30 min (deploy 25 Dec 04:32), SFT_STATS_R2 20 min (deploy 25 Dec 03:52); items that can be delayed: 2.
- duration x1.5: 68 of 72 deploy times delay no existing item. Largest delay per item: SFT_STATS_R2 40 min (deploy 25 Dec 06:12), MATRIX_full 40 min (deploy 25 Dec 06:52); items that can be delayed: 2.

## 5. Tests

All on the CPU, no GPU job. The fake generator has the loop, the precision and the cache object of the stock one, not its weights.

| What | Code | Result |
|---|---|---|
| `test_w33_g1b.py`, 12 tests: S2, S3, grid, last step, whole item with resume, clips of other code, failed S1, a score that is not finite, retry, stamp, pool and card guards, item file | `546b247` | 12 passed (3 + 9, two processes) |
| `test_w33_yaml.py` and the registration tests of `test_w33_g2.py` | `546b247` | 10 passed |
| Independent code review | `94355c6` | PASS (`REVIEW_CODE_33d.md`); the two later commits change one sentence, one test, the item file's three sha256 and add the five stamped files |
| Fake output of 960 rows from the real writing code, read by the analysis script | `94355c6` | reported by the author of the script: readable, result UNTESTABLE as expected for fake scores |

S2: largest relative error of one step against the score form 4.65e-8. S3: closed form for a Gaussian, 100-step grid:

| t0 | coefficient against the exact value | variance against the exact value |
|---|---|---|
| 0.8 | 0.93185 | 1.00493 |
| 0.6 | 0.97325 | 1.01106 |
| 0.4 | 0.98974 | 1.01729 |

Three tests outside this change fail on the parent commit as well: two in `test_reg_match.py` and `test_ext_infer.py::test_handlers_cover_contract`.

## 6. Not tested before the deployment

- No step of G1b has run on a GPU. S1 is the first thing the item does there, and it stops the item if it fails.
- RAM, VRAM and time of the item were not measured (section 2).
- The deployment was only simulated on a copy of the live state of 2026-12-24T17:00:05Z.

## 7. Deploy and rollback

After an ADOPT review in `phase24_candidate/INDEPENDENT_REVIEW_P33d.md` that names the manifest above: `deploy_p24_from_wsl.sh p25_spec_33d.json <sha256 of the review>`. The deployment refuses if the live plan is not the base plan of section 3.
Rollback on the cluster, only until the item has a record: `after10/rollback-phase24-33d-<stamp>.sh`. Later: `HOLD`.
