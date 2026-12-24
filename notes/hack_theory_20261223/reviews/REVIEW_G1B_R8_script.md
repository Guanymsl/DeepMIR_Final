PASS: 0 BLOCKER, 0 MAJOR, 0 MINOR open on the hashes below. One MAJOR (text only) was found and is already fixed.
## Finding (closed)
MAJOR-1, G1B_PREREG.md Sec. 6 "Secondary comparisons" (text dc87d435 and before); g1b_analyze.py `_a1_reasons`, `compare`.
  "the P1 rule with its suffix rule (A1_ODE(t), reproduction by the zn values)" omitted the VR(t)-interval reason that M1
  added and the script applies at every level. Edit (b) in text d0a90ca1 now lists it. Script unchanged.
## Step 0, text d0a90ca1
M1-M4 and MINOR 1-8 of the text review are resolved; no new ambiguity. Delta, each edit against the code:
(a) recomputed from the P1 rows with VR = 1: 8.7, 9.3, 10.6, 9.5, 6.0, 8.8 %; "6 to 11 %" is right. (b) equals `compare`.
(c) equals `decide_lower`: with T3 missing and the R2 statistics stable, 125 interval combinations gave only RESPECTED/OPEN.
(d) right: with the VR interval as only reason, z and zn of all three weights are beyond the same limit. (e) no word changed.
## Step 1, own implementation (written from the text before I opened the script)
7 synthetic files: original, shuffled, 9 rows deleted, silent clips with empty/nan/inf scores, other number formats plus
an extra column, noisy, C2 failing. Cell counts equal; eta* differs by 7.7e-12. Largest relative difference:
| family | diff | family | diff | family | diff |
|---|---|---|---|---|---|
| VR | 6e-16 | Q_r, Qn_r | 3.4e-13 | Q_c | 1.9e-12 |
| rho_r | 2e-16 | R2_lo | 4e-16 | d_ode (reward, centroid) | 1.6e-15 |
| K_hi | 6e-16 | K_lo | 3.4e-13 | DQ | 4.8e-13 |
| part B reward | 4e-16 | part B centroid | 9e-16 | part B om4 | 4e-16 |
| T3, T4 | 4e-16 | C1 | 3e-16 | slopes (absolute, Hz) | 2.3e-13 |
## Step 2
Bootstrap (10000 each, different draws): sd ratios within 2.3 %, interval ends within 0.11 sd (heavy-tailed K_hi, Q_c: 0.36).
UNSTABLE on constructed denominators: 2.2 %, 1.03 % raise it; 0.70 %, 0.22 % do not; inheritance correct.
4000 random/boundary label cases through the full analysis path agree with my own Sec. 6 code (all rules and flags; exact
+-1.96 gives CONSISTENT). Line-by-line reading of Sec. 4-6: no other deviation. The summary of the M1 code change is right;
I did not repeat the six mutations.
## Step 3
Exit 2 and no result: duplicate row, sde at 0.8, trunk 4, sde trunk 2, ode branch 1, t 0.5, nan or empty m3, nan centroid,
unknown kind, missing column, blank silent flag. Writer sample: exit 0, strict JSON, UNTESTABLE.
Differs from the brief, not from the text: 959 rows give exit 0 with a result (Sec. 4: a missing row is an unusable clip).
Only the wrapper stops that case, so check there that it refuses anything but 960 clips.
## Step 4
Repeat runs identical except argv and utc_time; 10000 and 20261225 recorded. Script, test, colmap, power script and text:
ASCII, LF, no absolute path, user name or host name.
## Step 5
--selftest: exit 0, PASS. Full suite on exactly these hashes: ALL 24 TESTS PASSED, none skipped (also once before, with text
dc87d435). The tests can fail: closed forms (T1-T3), brute force (T6), plain-loop recomputation (T8). No test merely restates
the code. T7b does not cover the sentence of MAJOR-1.
## Step 6
Sec. 8 contains g1b_power_out.txt verbatim; its header names script c2feaf64. Percent without / with suffix; table (400 runs)
; mine (1000 runs, own code). Consistent within Monte Carlo error (largest gap 3.5 points). BELOW is at most 0.8.
| rho, VR, rule | ABOVE | CONS | WDEP |
|---|---|---|---|
| .90, 1, P1 | 15.0/5.8; 15.9/7.2 | 43.8/3.8; 42.9/3.7 | 30.8/1.0; 29.5/0.8 |
| .90, 1, P1n | 37.5/3.5; 38.5/2.6 | 0/0; 0/0 | 56.5/2.5; 54.8/4.1 |
| .9614, 1, P1 | 0/1.0; 0/1.0 | 88.5/2.0; 85.6/1.2 | 5.5/2.8; 7.4/4.0 |
| .9614, 1, P1n | 0/0; 0.1/0 | 85.0/5.2; 83.3/5.9 | 9.0/0.8; 10.0/0.7 |
| .9614, .90, P1 | 0/36.5; 0.1/37.2 | 25.0/2.2; 21.5/3.5 | 8.5/27.8; 8.9/28.8 |
| .9614, .90, P1n | 0/0; 0.1/0 | 30.5/59.5; 29.3/60.1 | 4.2/5.8; 2.3/8.2 |
Not verified: the wrapper; real G1b data; the other eight power rows; Qhat as separate outputs. sha256:
d0a90ca1344d8124e8ccce9c1103f0222282633734f6ae6110c7ebc826eb339e *G1B_PREREG.md
c2feaf640e6a222c72e7c88693c48c2b6f52fd1d0bd81e2c54eb19ab6b6db138 *g1b_analyze.py
17c99c186c78442002385e71c57c18bc39de199f65cea7a24a394e00a89de73f *test_g1b_analyze.py
2b349c7ea1f5d434b757687c7c4c1e2354e0acb6f6572e6f277fcafe2a1dd049 *g1b_colmap.json
