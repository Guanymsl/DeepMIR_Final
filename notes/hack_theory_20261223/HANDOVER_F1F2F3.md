# F1, F2, F3: what to deploy (frozen packages)

The rules and scripts are frozen; `SHA256SUMS` in each folder. Nothing in the folders may change. Public-safe: no accounts, hosts, paths or names.
None of these results is promised for the course report. No test100, no new downloads, no lane that belongs to other work.

| | F1 matched size | F2 trained on -M3 | F3 new rewards |
|---|---|---|---|
| New training | none | 3 runs | 9 runs |
| Evaluation | 6 items x 3 arms x 100 clips | D100, 3 runs | 1 item, 10 arms x 100 clips |
| Card type | the one of the six adapters | the same | RTX 5090 for training |
| GPU time | about 1 h | about 1.5 h | about 21 h + under 1 h |
| New code | scale names above 1 (done) | `reward_sign` (done) | reward heads, item type, checkpoint loader (not written) |

Order: F1, F2, then F3 after the course report. One item at a time; look at the card before every start.

## F1
- Items `F1_INF_s42..44`, `F1_SHUF_s42..44`, type `w33_eval`, arms `base`, `full`, `matched`; the conditions are in the text.
- S7 for all six: `limit: false`. Informative: `arm: matched, against: [full]`. Shuffled: `arm: full, against: [matched]`.
- Afterwards, on the CPU: `python f1_matched_size.py CODE ROOT REFDIR OUT.json`.

## F2
- Items `FLIP_NFT_s42..44`: the config of `P2_RSF_base_s<seed>` plus `reward_sign: {mode: negate}`. No short test run.
- Afterwards, on the CPU: `python f2_sign_flip.py CODE ROOT REFDIR OUT.json [AUDIOBOX.csv]`.

## F3
- Before publishing: a PREDICTS label must stand next to the caveat sentence in the text (general damage gives the same label in 75 to 93 % of
  simulated experiments at 0.20 SD).
- Items `P3E_<NM3|NPC|CLP>_s<42|43|44>_S5`, then one `w33_eval` item on D100. Two tests are required before any run: trainer and evaluator give the same
  CLAP score for the same clip; for NM3 and NPC the reward used is minus the logged value.
- Afterwards, on the CPU: `f3_audiobox.py`, then `f3_analyze.py`.

## Rules for running
- A run that the trainer's own checks reject is not repeated; report it. A killed job or a machine or disk error may be repeated with the same seed.
- Run the analysis once, when all items of the experiment are there, and publish the output whatever it shows.
- If an analysis script refuses its input, no label exists and the outcome is UNRESOLVED; report the message. Repeat only after a technical cause is named.
- Result files replace the folders of the machine by PATH. The code and Python folders are not covered:
  search the files for "Users" and "home" before publishing.
- The deployment note records the sha256 of the code files used.
