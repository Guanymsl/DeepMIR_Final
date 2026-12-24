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
