# G1b: second note recorded after the time stamp and before the analysis (2026-12-24, UTC)

Status. This note follows `G1B_POSTSTAMP_NOTES.md` (sha256 23ee05f919ff03356c625d99e53da19700c0f2f9b2a8bf89938aeaa42e0d750a,
time-stamped 2026-12-24T17:49:05Z). The reviewer of `REVIEW_M1f_theory.md` read that file (section "Follow-up on
revision 5.2" of the report): N1-N4 state the points correctly, only weaken readings and change no rule. Three
precisions were suggested and are recorded here. The generation of the audit clips ended while this note was written
(item status PASS). The analysis script had not been run, and this session had read no score of an audit clip.
No rule, constant, estimator or label changes.

P1 (to N4). "has a larger share" should read "can have a larger share": the statement rests on one example.

P2 (to N4). The two explanations of the label ADAPTER_ABOVE_SELECTION named in N4 (an earlier change of the samples; a
  smaller change at low noise than that of the exact flow model) are not exhaustive. Also possible: the adapter
  applies a weight other than the three that are computed, its strength follows another pattern over prompts than the
  pooled ratios, or A1 fails in a way that the registered flags do not detect. The label will be described as in
  Section 7 of the pre-registration, and all of these will be named with it.

P3 (to N2). "The reward is bounded on the clips, so nothing changes" is too strong: bounded scores on the clips at hand
  do not prove finite moments of the population. The identity is used under the assumption that
  E[|f(x_0')| w(r(x_0))] and E|f| are finite for the reward and for each of the three weights.

Not changed: the pre-registration, the analysis script, the tests, the column map, the wrapper of the formal run.
