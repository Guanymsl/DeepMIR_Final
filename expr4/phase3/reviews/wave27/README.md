# Wave 27 records (2026-12-22): three-task convergence

| Wave | Deployed (UTC) | What | Record |
|---|---|---|---|
| 27p | 03:33:51 | priority only: 42 not-yet-started XM / REG / Rubric full pilot / RSF / RSL items → 900–996 | `DEPLOY_RECORD_P27P.md` |
| 27h | 03:53:23 | `hold` on those 42; v1 DDPO 152–155 → 110–113; p24 `hold_set` | `DEPLOY_RECORD_P27H.md` |
| 27r | 04:48:07 | hold released on 39 short items (fillers, priority stays 900+) | `DEPLOY_RECORD_P27R.md` |
| 27a | 05:36:49 | lane 2 = ws3 with the memory watchdog; P3EL + V1C formal test100 incl. v1 DDPO | `DEPLOY_RECORD_P27A.md` |
| 27b | 07:04:09 | v1 Mean Ensemble NFT (V1E) + its test100, figures, P3EL R0 / R2 listening audio; last three holds released | `DEPLOY_RECORD_P27B.md` |

- The review reports, specs, diffs and the build report in this folder are **sanitized copies**. In them, the account name, shared paths and node host names are replaced by `<SHARED>`, `<ws-node>`, `<ws2-node>` and `<ws3-node>`. The originals that the deploy tool checked by sha256 stay with the deploy copies on the cluster.
- The 27a spec still says `previous: 27h`, although 27r was deployed in between. The field is informational only; the pins were taken from the post-27r live plan.
