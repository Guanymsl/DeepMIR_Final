# Independent privacy and integrity audit of this sync (2026-12-13)

Auditor: a separate agent with fresh context; it did not take part in building the public tree. Read-only.

**Result: no severe finding; privacy/leak check PASS; pseudonymization consistency PASS; 1 medium + 2 minor findings, all fixed before commit.**

## What was checked
- Every file to be committed (441), PDF text layer and metadata (no Author/XMP), the decompressed `.gz` (22.7 MB),
  PNG tEXt chunks: private paths, host names, accounts, IPs, team-member names (also romanized), e-mail, credential patterns,
  student-id patterns. 0 hits. The same scanner run on the unsanitized originals finds the expected private strings (positive control).
- Raw clip ids, matched against three sources (the 64 pseudonymized ids, all 600 final_eval candidates, ~4.1k MusicCaps ids): 0 hits.
  600 caption prefixes: 0 hits. HMAC key string: 0 hits.
- Split hygiene: final-set ∩ pseudonym map = 0; gradient_eval ∩ prompts 301–600 = 0; development_ids ∩ prompts 301–600 = 0.
- Pseudonymization: applying the private map to the originals reproduces the public files byte for byte (4 files, 11,820
  replacements); row counts unchanged (7086 / 3360 / 414); condition names `F_cutramp50_27/29` untouched (138 each); 64/64
  HMACs recomputed with the key.
- Integrity: all FILE_INDEX rows vs disk; LOCAL_ONLY manifest hashes; tree vs the originals' 690 tracked files (only the
  264 repo-ignored Slurm `*.out` are absent; their content is JSON only, 0 keyword hits); `.gz` identical to the original.
- Handoff facts spot-checked (commits, page counts, ledger size, verification counts, key numbers): all consistent.
  Both diffs pass `git apply --check` against the current TNFT HEAD using a temporary index (TNFT index untouched).
  Public-tree tests re-run: reward_time_weights 7 PASS, overnight run_tests 0 fail, runner exit 0, knots ALL PASSED.

## Findings and fixes
| # | Severity | Finding | Fix |
|---|---|---|---|
| F1 | medium | 73 text files were CRLF on disk; the repo's `* text=auto eol=lf` converts them at commit, so FILE_INDEX hashes (taken from disk) would not match a clone | normalized those files to LF before staging and regenerated FILE_INDEX; after staging, every index blob was checked to equal the disk bytes |
| F2 | minor | "offline" reproduction claimed all inputs were in results/ or the manifest; several Codex/gcca inputs were missing | manifest extended to 13 external input files (SHA-256), 2 audio directories (listing digest), and model-weight pins; handoff §5/§7 reworded |
| F3 | minor | A12 sbatch writes `--output=logs/...`; the directory is not tracked, so tasks would fail to open stdout | handoff §5 now runs `mkdir -p logs` first and waits for completion before collecting |
| style | — | missing `smoke_e1.jsonl` in one list; wrong placeholder names; contradictory "0 hits / only hit" sentence; 1.00–1.06 → 0.998–1.065; directory naming in the A12 command; manifest file name could suggest leaked private files | all edited; manifest renamed `LOCAL_ONLY_MANIFEST.json` |

## Not checked
The four local-layout tests were not re-run by the auditor (they need local-only inputs; they were re-run by the builder, see
`SYNC_TEST_RUN_2026-12-13.md`). PNGs were viewed 4/11; images embedded in the PDFs were not OCR'd. Scientific correctness of
the sub-reports beyond the cited numbers was not re-audited here (Phase II has its own verification record). Slurm behaviour not run.
