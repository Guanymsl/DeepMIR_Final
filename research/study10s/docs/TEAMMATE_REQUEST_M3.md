# Request to the M3 / Robust_RM teammate (2026-12-16)

We use M3 frozen: Robust_RM commit `087c9469983385c6066f32139e672bbfa43f5a62`, `study/checkpoints/M3_best.pt`,
sha256 `07e44165…`. It is the reward model for our 10-s RL study. Our pre-registered acceptance gate still lists 2
fields as missing, and only you can supply them. Details: `docs/M3_FIELDS_EVIDENCE.md`.

1. **Licence of the M3 weights (`M3_best.pt`).**
   - The repo has no LICENSE file.
   - M3 is fine-tuned from the TuneJury checkpoint, which is CC-BY-NC-4.0 (TuneJury LICENSE at 9dd8ea3e).
   - Please state the licence you release M3 under, e.g. CC-BY-NC-4.0, and whether we may redistribute the
     checkpoint and the scores it produces in a public repo or report. If possible, add a LICENSE file to the repo.
2. **Training-data licences.**
   - Please confirm the data M3 was trained on: fine-tuning on Music Arena train/validation, initialised from TuneJury.
   - Please give the licence of each source. Two are open on our side:
     - MusicPrefs: the HF card states no licence.
     - SongEval data: we have not checked it.
   - Music Arena (CC-BY-4.0) and AIME (CC-BY-4.0) we have from the cards. Please correct us if your copies differ.
3. **TuneJury pre-training splits (optional but useful).**
   - Were any AIME test pairs (our gcca split, 780 pairs / 130 crops) in TuneJury's training data?
   - Did any MusicCaps captions appear as prompts there?
   - We found 0 exact and 0 normalized matches between M3's own fine-tuning prompts and our study prompts. TuneJury's data
     is not in the Robust_RM repo; TuneJury publishes split files under `data/splits/` (commit `9dd8ea3e`), which we
     have not compared yet. If you used other splits for M3's initialisation, please tell us.

Not needed from you: the backbone licences (MERT CC-BY-NC-4.0, LAION-CLAP CC0-1.0, roberta-base MIT; all evidenced)
and the overlap counts for M3's own split.
