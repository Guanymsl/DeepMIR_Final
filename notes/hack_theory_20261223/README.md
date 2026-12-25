# Reward hacking: theory, predictions, analysis scripts and reviews

Copy of the working folder of the theory part (2026-12-23 to 2026-12-26), made for this public repository on 2026-12-25; the E3 result was added on 2026-12-26.

- `math/`: the theory text (`theory.tex`, `theory.pdf`; `MATH_STATUS_ZH.md` is a plain-language summary in Chinese), a draft paper section (`paper_theory_section.tex`, with `paper_theory_map.md`), `verify_math.py` (numerical check of the mathematics), the G1b rules and scripts, and two dated notes written after the G1b rules and before the G1b analysis (`G1B_POSTSTAMP_NOTES*.md`).
- `C4_*`, `C5_*`, `C6_*`, `E1_*`, `E2B_*`, `math/G1B_PREREG.md`: rules written before the data. `RESULTS.md`, `RESULTS_E2B.md`, `RESULTS_G1B.md`, `RESULTS_E3.md`: what came out.
- `e3_out/`, `g1b_out/`, `g2_out/`, `e2b_out/`, `c6_out/`, `out/`: result files of the CPU analyses.
- `reviews/`: written reviews by separate Claude agents. Their test scratch is not included.
- `E3_PREREG.md` is an early draft (2026-12-24). The rules that count for E3 are in `expr4/phase3/docs/e3/` on branch `codex/w33-mechanism`; `RESULTS_E3.md` calls that file `e3/E3_PREREG.md`. The label in `RESULTS_E3.md` is BRIGHTENS, and it must always be quoted together with its note: the gain condition was not met. E1 did not run, because its condition (`e1_go`) was not met.

Account names, host names and home paths are replaced by `<USER>`, `<SHARED>`, `<HOME>`, `<NODE>` and `<PC_HOME>`. Files changed by this, or by converting Windows line endings, have a different sha256 from the originals; `CHANGED_FILES.tsv` lists both values. All other files are byte-identical. The time stamps themselves stay on the cluster.
`RESULTS_G1B.md` quotes the sha256 of the original `g1b_out/g1b_result.json` and `g1b_out/g1b_report.md`; the copies here have masked paths, so their sha256 differs (both values are in `CHANGED_FILES.tsv`).
The five G1b files that the job checked are, unmasked and unchanged, in `expr4/phase3/docs/g1b/` on branch `codex/w33-mechanism`.
