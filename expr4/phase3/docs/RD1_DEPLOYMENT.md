# RD1 (wave 33h): deployment note

Written 2027-01-02, after the independent review and before the first training step. The times of the deployment and of the runs are added below when they exist.

- **Approval.** Project owner, 2027-01-02: 「可以部署」, the answer to 「要我把這 12 個短訓練和 5 個評估部署到 ws2 或 ws3 嗎？」. Twelve trainings and five evaluations, once each, development prompts (D100) only.
- **Code.** Commit `b1d46962cf4cb5e641a30511fa6d48f27c156f53`; bundle `expr4_w33h_v1`, sha256 of its file list `bd1dfe9e7a362363e1ceddc77deca81e05fe9c8d6b8ca9d110231d9a63dd76b5` (1209 files).
- **Frozen rules.** `phase3/docs/rd1/`, sha256 of the list `e9caeb1d077a5b8cab58ba94c75fd4ce4b9e81e19991c6ad36412e1d2dea5689`.
- **Review.** By a separate Claude agent that wrote no part of the wave: ADOPT, no blocker (sha256 of the report `8d62dabaa3b3bfbaf7dfab472de115030ffa4589ab0f9d623a5be3e29e151ef2`). Not checked by it: a training step on a real GPU with the real model, M3 and audio, and everything on the cluster.

| Files that do the training, the check and the evaluation | sha256 |
|---|---|
| `train.py` | `411e092ac2262e2346910cc734cfc5ea9af604ea86cde75e39b1707df866adcc` |
| `ext/train_variant.py` | `aeba9c9059eed086b061e159b05a500279f7eb4abea401754e873ea4050c7611` |
| `ext/rd1.py` | `ae641630641110e696c27d59d380f9dfb404ed5314120562fab118ae645613e0` |
| `ext/band_reward.py` | `cbf55b9de654e54c57c8a62e918bf5a6f8b6b4cf8e3042fae96e341e9cd7c5e8` |
| `ext/rd1_gate.py` | `fd89166da2b17ddc91379ee880b02a9ec4608e32d84492e0665fc9d01a445516` |
| `ext/run_ext.py` | `bc97242065acd198c11041385bc2e0d04211971ae5fa4facb44df50f89326ca2` |
| `ext/gen.py` | `eb0247e4ab439262f2ca385a9db697293c80111e036fa6fbe4192a3de7bd862c` |

## Two decisions made before the first run

1. **The displacement file is missing after the first run.** The frozen request asks to see three files before the next run starts, and also says that a missing or unusable displacement file is no reason to repeat or stop a run.
   `RD1_FIRST_CHECK` follows the first sentence and would fail. Decision: the cause is named first; `RD_A_s42` counts as finished and is not repeated; a check without this one name is reviewed and added to the plan, and the other eleven runs wait for it.
   Every other part of the check stays as it is. Nobody reads a reward, a level or a score for this.
2. **The check does not open the 100 evaluation clips of the first run.** Accepted. Their sha256 values are compared once by hand after `RD_A_s42`, without reading a score. This comparison is not a condition for the start of the other runs;
   a damaged clip is reported to the writers of the rules.

## An additional reading, fixed before the runs

The writers of the rules will also read the total level after peak normalisation from the same tables. It needs nothing new from the runs, changes nothing in `phase3/docs/rd1/`, and is read only after the main analysis.
Its forecast was fixed at 2027-01-01T18:17:52Z (time stated by its writers; the two hashes were checked on this copy at 18:18:16Z): `loud1_forecast.json` `dc2b32e422e5de705ff58cc5df214913585bad921acf0eb4438eee7cfd847b5f`,
`loud1_forecast.py` `a8152e39acebfc8e7d556b8808804425e86a7358f4fdb7e596f067ac888ed38f`. Its label rules were not frozen when this note was written.

## Added after the deployment

- **Deployed 2027-01-01T18:33:38Z**: 18 items (twelve trainings, the check of the first one, five evaluations), all on the same RTX 5070 Ti machine. The code and the first part of this note were public before that.
- **Additional reading.** Its label rules and its analysis script were frozen at 2027-01-01T18:33:59Z (time stated by its writers), sha256 of the list `36fbc4111ab3fe8a4f61f705ae9413245a0e8f23db852ce5257892d8a2772525`.
  That is about 20 seconds after the deployment and before any run had been submitted. It is a secondary, descriptive reading: it decides no RD1 label and reads only the table `CLIPS.csv`, after the main analysis has finished.
