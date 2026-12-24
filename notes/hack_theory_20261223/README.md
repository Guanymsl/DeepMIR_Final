# Reward hacking: theory, predictions, analysis scripts and reviews

Copy of the working folder of the theory part (2026-12-23 to 2026-12-25), made for this public repository on 2026-12-25.

- `math/`: the G1b rules and scripts, two dated notes written after the rules and before the analysis (`G1B_POSTSTAMP_NOTES*.md`), and `verify_math.py`, the numerical check of the mathematics. The theory text itself (`theory.tex`, `theory.pdf`, the paper section and the status note) is still being reviewed and will be added when it is final.
- `C4_*`, `C5_*`, `C6_*`, `E1_*`, `E2B_*`, `math/G1B_PREREG.md`: rules written before the data. `RESULTS.md`, `RESULTS_E2B.md`: what came out.
- `g2_out/`, `e2b_out/`, `c6_out/`, `out/`: result files of the CPU analyses.
- `reviews/`: written reviews by separate Claude agents. Their test scratch is not included.
- `E3_PREREG.md` is a draft: E3 has not been approved and has not run. E1 did not run either, because its condition (`e1_go`) was not met.

Account names, host names and home paths are replaced by `<USER>`, `<SHARED>`, `<HOME>`, `<NODE>` and `<PC_HOME>`. Files changed by this, or by converting Windows line endings, have a different sha256 from the originals; `CHANGED_FILES.tsv` lists both values. All other files are byte-identical. The time stamps themselves stay on the cluster.
The five G1b files that the running job checks are, unmasked and unchanged, in `expr4/phase3/docs/g1b/` on branch `codex/w33-mechanism`.
