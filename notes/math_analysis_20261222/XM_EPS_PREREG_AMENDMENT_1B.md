# XM prereg, amendment 1b: node split (2026-12-22 UTC; pushed before any XM record exists)

Applies on top of amendment 1 (`XM_EPS_PREREG_AMENDMENT_1.md`, 98a3d10). Schedule only.

- **Change.** Amendment 1 put both XM arms on `<ws4-node>`. This file allows the two arms to run on two RTX 5070 Ti
  nodes, one node per arm:
  - XM DDPO arm `P2_XM_ddpo_b903em6_s42/43/44`: `<ws3-node>` (already qualified, wave 27a), so the eps verdict does not
    wait for the fourth GPU's qualification;
  - XM NFT arm `P2_XM_nft_c4428em6_s42/43/44`: `<ws4-node>`, after the wave-30i qualification PASSes.
- **Rule kept from amendment 1.** All three seeds of an arm run on the same node. Each arm is compared with a D100 Base
  generated on its own node (X01b protocol: 1.5 Base, k0, CFG 1, 50 steps): `P2_WS4_base_evd` for the NFT arm, and a
  `<ws3-node>` Base for the DDPO arm (an existing `<ws3-node>` D100 Base record of exactly this protocol may be reused;
  otherwise a new item `P2_WS3_base_evd`).
- **Why this changes no inference.** The two nodes have the same GPU model as the card the formal s42 runs were trained
  on. The decision quantity ρ and the d band are self-normalised and absolute (amendment 1, A2). Cross-card handling,
  labels, DiD and the report-only card-sensitive flag are exactly as in amendment 1, A3, with "fourth GPU" read as
  "the arm's node".
- **Unchanged.** Every threshold, category, decision rule, seed, hyper-parameter, item id and the scorer (784f2e9).
- **Existence check, read-only, cluster clock 2026-12-22T17:31:25Z.** `ext/P2_XM_*` directories: 0; Slurm queue
  entries with XM in the name: 0.
- **Conditional.** Takes effect only if the deploy that places the DDPO arm on `<ws3-node>` goes live, and only if it
  does not delay any existing non-filler item; otherwise amendment 1 applies as written.
