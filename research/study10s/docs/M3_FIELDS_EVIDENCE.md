# M3 model-card fields: evidence (2026-12-16)

**Result: 2 of the 4 missing fields are now filled from cited evidence (`licence_backbone`, `overlap_with_study_prompts`).
2 stay missing (`licence_weights`, `licence_training_data`): only the teammate can supply them.** Gate item `1_fields`
therefore still FAILs, which is the honest outcome.

- Fields file: `rm_m3/team_rm_fields_m3_v2.json` (sha256 `cea6973b…`, the file frozen in gate_v2). The v1 file `rm_m3/team_rm_fields_m3.json`
  (sha256 `d145877e…`, used by gate_v1) is unchanged.
- In the JSON, an unevidenced field starts with `TODO:`. `rm_validation.check_fields` counts it as missing. A bare
  "NOT PROVIDED" would pass its emptiness test, so it is not used.
- Licence files and model cards are kept with their sha256 in `results_private/m3/evidence/` (cluster copy:
  lab cluster storage). The HF cards were fetched at the revisions pinned in
  `robust_rm_m3/repo/study/sources.json`, except the dataset cards, which were read at `main`.
- No caption or prompt text appears in this file or in any output of the overlap script.

## 1. `licence_backbone`: FILLED

Verdict: CC-BY-NC-4.0 overall (non-commercial). This is the most restrictive component.

| component (pinned revision) | evidence file (sha256 prefix) | quoted identifier |
|---|---|---|
| MERT-v1-330M @`5240c270` | `evidence/MERT-v1-330M_README.md` (`50e8eeec`), from https://huggingface.co/m-a-p/MERT-v1-330M/raw/5240c2708a5acaee1007f43fb9735c7dcd0b78c9/README.md, line 2 | `license: cc-by-nc-4.0` |
| LAION-CLAP checkpoint `music_audioset_epoch_15_esc_90.14.pt` (lukewys/laion_clap @`b3708341`) | `evidence/lukewys_laion_clap_README.md` (`2e26d704`), from https://huggingface.co/lukewys/laion_clap/raw/b3708341862f581175dba5c356a4ebf74a9b6651/README.md, line 2 | `license: cc0-1.0` |
| laion_clap 1.1.7 package (code) | `evidence/laion_clap-1.1.7_dist-info_LICENSE` (`a2010f34`): the M3 venv's `laion_clap-1.1.7.dist-info/licenses/LICENSE`, line 3. Identical to `LAION-CLAP_LICENSE` from github LAION-AI/CLAP main | `CC0 1.0 Universal` |
| roberta-base @`e2da8e2f` (CLAP text tokenizer and config) | `evidence/roberta-base_README.md` (`139c5c5c`), from https://huggingface.co/FacebookAI/roberta-base/raw/e2da8e2f811d1448a5b465c236feacd80ffbac7b/README.md, line 5 | `license: mit` |

Corroboration: the TuneJury LICENSE at `9dd8ea3e` (`evidence/TuneJury_LICENSE_9dd8ea3e`, `5082a2dd`; the same file as
`robust_rm_m3/repo/data/upstream/TuneJury/LICENSE`, pinned in sources.json) names the same two encoders,
"LAION-CLAP-Music CC0 1.0 and MERT-v1-330M CC BY-NC 4.0".

## 2. `overlap_with_study_prompts`: FILLED (counts only)

- **Script:** `rm_m3/m3_overlap.py` (sha256 `0044c403…`).
- **Output:** `results_private/m3/v2/overlap_counts.json`.
- **RM side:** `robust_rm_m3/repo/study/split_manifest.json` (sha256 `e106d793…`) at commit 087c9469.
- **Study side:** instrumental splits v2. Each id list was re-derived and checked against the sha256 recorded in
  `study10s_instrumental_splits_v2.json`; all three match.
- **Match kinds:**
  - exact: identical string.
  - normalized: NFKC, lower-case, every run of non-alphanumeric characters replaced by one space.

| RM prompt group (unique prompts) | train_instr (1314) exact / norm | dev_screen_instr (78) | dev_panel_instr (20) |
|---|---|---|---|
| **M3 fine-tuning: Music Arena train 308 + validation 77 pairs (225)** | **0 / 0** | **0 / 0** | **0 / 0** |
| M3 held-out test: Music Arena (80) | 0 / 0 | 0 / 0 | 0 / 0 |
| M3 held-out test: MusicPrefs (101) | 0 / 0 | 0 / 0 | 0 / 0 |
| M3 held-out test: CMI-Pref (381; 1 empty prompt ignored) | 0 / 0 | 0 / 0 | 0 / 0 |

Not checked: the prompts of TuneJury's pre-training data, which M3 inherits through its initialisation. That data is
about 17.5K pairs and is not in the Robust_RM repo. TuneJury itself publishes split files under `data/splits/`
(`AIME-random_split.json`, `MusicPrefs-random_split.json`, `MusicArena-random_split_bench_clean.json`,
`SongEval-balanced_split.json`, `test_aime.txt`; GitHub tree listing of yonghyunk1m/TuneJury at `9dd8ea3e`, read
2026-12-16). They were not downloaded or compared, so this remains an open gap. The field text says so; note that the
gate's `check_fields` only tests that a field is non-empty, so `overlap_with_study_prompts` passes with this gap.

## 3. `licence_weights`: NOT PROVIDED (ask teammate)

- The Robust_RM repo at 087c9469 has no LICENSE file. Its file list has no licence file, and grepping README.md and
  study/*.json finds no licence for M0–M3.
- **Constraint from evidence:** M3 is fine-tuned from the official TuneJury checkpoint
  (`study/final_configuration.json` `input_identity.official_checkpoint_sha256`). TuneJury's README at 9dd8ea3e
  (`evidence/TuneJury_README.md`, `f3fcba4d`, line 138) states:
  > All checkpoints are released under CC-BY-NC 4.0

  The LICENSE file (line 1) says the same: "Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)". The M3
  weights are therefore at least bound by attribution plus non-commercial terms. The licence the teammate actually
  grants is still unknown.

## 4. `licence_training_data`: NOT PROVIDED for part (ask teammate)

| data | role for M3 | evidence | identifier |
|---|---|---|---|
| Music Arena (music-arena/music-arena-dataset) | fine-tuning, train 308 / val 77 pairs | `evidence/music-arena-dataset_README.md` (`45969fd8`, card at **main**, not pinned), line 2 | `license: cc-by-4.0`. The card also says sao / sao-small audio is not in the public release |
| TuneJury pre-training pairs (Music Arena, MusicPrefs, AIME, SongEval) | inherited through the initialisation | `evidence/TuneJury_README.md` line 40 lists the four sources | see the rows below |
| AIME (disco-eth/AIME) | inside TuneJury pre-training | `gcca_experiment/docs/references.md` line 12 (our 12/06 check of the card at `b84d4be5`) | `CC-BY-4.0` |
| MusicPrefs (i-need-sleep/musicprefs) | TuneJury pre-training; M3 held-out test (206 pairs) | `evidence/musicprefs_README.md` (`4e3fb6e6`, card at the pinned revision 84b57795) | **no licence stated** |
| SongEval data | TuneJury pre-training | not checked | **unknown** |
| CMI-Pref (HaiwenXia/cmi-pref) | M3 held-out test only (406 pairs) | `evidence/cmi-pref_README.md` (`6c9b2b98`, card at main), line 9 | `license: cc-by-nc-sa-4.0` |

## 5. Related correction: `overlap_with_aime_test`

TuneJury's README (line 40) lists AIME among its training pairs. M3 starts from TuneJury, so our AIME test pairs (the
gcca split) may have been seen in training. The old field text said only that the TuneJury data "were not checked".
The v2 text records this possible overlap.

The gate still treats the field as contamination: any value other than "no" triggers it, as in v1. `5_ranking`
therefore stays WARN; the reason is now evidenced.
