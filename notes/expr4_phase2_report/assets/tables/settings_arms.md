# ACE-Step 1.5 settings arms (Rubric-paper-like approximation and official-like light) — pairwise

Rubric-like is an approximation, not a reproduction (different RM, prompts, LoRA scale, 1 prompt/update, 10 s clips).

| contrast | state | dCLAP_95CI | dFAD_95CI | dKL_95CI | dM3_95CI | dcentroid_Hz_95CI |
|---|---|---|---|---|---|---|
| Rubric-like - formal NFT ctrl (5070Ti) | OK | -0.1231 [-0.1489,-0.0981] | +6.886 [+5.297,+8.351] | +0.247 [+0.094,+0.392] | -3.355 [-3.684,-3.022] | +1395 [+1280,+1507] |
| Rubric-like - c=1 s42 (5070Ti) | OK | -0.2336 [-0.2634,-0.2036] | +13.063 [+11.044,+14.453] | +0.867 [+0.650,+1.099] | -3.565 [-3.873,-3.236] | +418 [+236,+591] |
| official-like - formal NFT 1686 (5090) | OK | +0.0387 [+0.0075,+0.0706] | -1.851 [-4.749,+0.420] | -0.195 [-0.393,-0.008] | +1.982 [+1.595,+2.375] | +58 [+20,+95] |
| official-like - c=1 s42 (5090) | OK | -0.1153 [-0.1452,-0.0863] | +8.990 [+7.085,+10.148] | +0.721 [+0.462,+0.974] | +1.237 [+1.111,+1.374] | -904 [-1077,-737] |
| official-like - T17 G8 100r (5090) | OK | -0.0941 [-0.1206,-0.0682] | +7.540 [+6.027,+8.355] | +0.544 [+0.353,+0.741] | +0.810 [+0.640,+1.003] | -362 [-462,-273] |
