"""Arm registry for the Team AMBA DeepMIR final-report assets (D100 dev set only).

Each entry: key -> dict(id=<cluster ext/ dir>, evd=<sub dir holding per_clip.csv>, model=<per_clip model filter or None>,
group, label, [seed], [card]).  Card / seed / rounds are normally read from STATUS.json; the fields here are fallbacks
(and the expected card for arms that do not exist yet, so pending rows still show the right card).
"""

G_BASE, G_FORMAL, G_C1, G_Q4LOW, G_AR, G_DOSE, G_U600, G_TS, G_DDPO, G_SET, G_ORIG, G_LEG = (
    "base", "nft_formal", "nft_c1", "q4_lowlr", "adaptive_ref", "ref_dose", "u600", "timestep_strat", "ddpo",
    "settings", "expr4_orig", "legacy_ext")

C90, C70 = "5090", "5070Ti"

ARMS = {}


def add(key, id_, evd="run/evd", model=None, group=None, label=None, seed=None, card=None, rounds=None, base=None,
        steps=None):
    ARMS[key] = dict(id=id_, evd=evd, model=model, group=group, label=label or key, seed=seed, card=card,
                     rounds=rounds)
    if base:                      # explicit Base arm key (ACE-Step v1 arms -> v1 Base); default = same-card 1.5 Base
        ARMS[key]["base"] = base
    if steps:                     # EVD sampler steps if not 50 (wave 26i Rubric-port 40-step shift-3 arms)
        ARMS[key]["steps"] = steps


# ---- same-card Base references
add("base5090", "X01_cfg_1v7", "", "base", G_BASE, "Base (5090)", 42, C90, 0)
add("base5070", "P2_WS2_recover_X01b", "", "base", G_BASE, "Base (5070 Ti)", 42, C70, 0)
# XM_EPS_PREREG_AMENDMENT_1 / 1B: each XM arm's same-node Base (X01b protocol: 1.5 Base, D100, k0, CFG 1, 50 steps).
# Third GPU: the Base clips of P3EL_R1_s42_u200 (that node, exactly this protocol, embeddings on); fourth GPU: new item.
add("base_ws3", "P3EL_R1_s42_u200", "", "base", G_BASE, "Base (5070 Ti, third GPU)", 42, C70, 0)
add("base_ws4", "P2_WS4_base_evd", "", "base", G_BASE, "Base (5070 Ti, fourth GPU)", 42, C70, 0)

# ---- original Expr4 checkpoints (A3 NFT / A1 DDPO, trained once), regenerated on each card (inference-only x-GPU)
add("a3_nft_orig_g90", "X01_cfg_1v7", "", "nft_u200", G_ORIG, "Expr4 A3 NFT ckpt, gen 5090", 42, C90, 200)
add("a1_ddpo_orig_g90", "X01_cfg_1v7", "", "ddpo_u200", G_ORIG, "Expr4 A1 DDPO ckpt, gen 5090", 42, C90, 200)
add("a3_nft_orig_g70", "P2_WS2_recover_X01b", "", "nft_u200", G_ORIG, "Expr4 A3 NFT ckpt, gen 5070 Ti", 42, C70, 200)
add("a1_ddpo_orig_g70", "P2_WS2_recover_X01b", "", "ddpo_u200", G_ORIG, "Expr4 A1 DDPO ckpt, gen 5070 Ti", 42, C70, 200)

# ---- formal NFT (LR 1e-4, c_ref 1e-4 = weak reference)
add("nft_1686", "P2_Q4_modern_base_s42", group=G_FORMAL, label="formal NFT s42 (1686)", seed=42, card=C90)
add("nft_rep2_90", "P2_VAR_nft_formal_s42_5090_rep2", group=G_FORMAL, label="formal NFT s42 rep2", seed=42, card=C90)
add("nft_rep3_90", "P2_VAR_nft_formal_s42_5090_rep3", group=G_FORMAL, label="formal NFT s42 rep3", seed=42, card=C90)
add("nft_r03", "X09_rep_evd", "", "rep:R03_nft_rep5090:nft_u200", G_FORMAL, "formal NFT s42 R03 (archived rt)", 42,
    C90, 200)
add("nft_r01", "P2_WS2_rep_evd", "", "rep:R01_nft_rep5070:nft_u200", G_FORMAL, "formal NFT s42 R01", 42, C70, 200)
add("nft_ctrl_70", "P2_WS2_ctrl_weak_s42_u200", group=G_FORMAL, label="formal NFT s42 ctrl (25i)", seed=42, card=C70)
add("nft_rep3_70", "P2_VAR_nft_formal_s42_ws2_rep3", group=G_FORMAL, label="formal NFT s42 rep3", seed=42, card=C70)
for s in (43, 44):
    add(f"nft_s{s}", f"P2_Q4_high_weak_s{s}_u200", group=G_FORMAL, label=f"formal NFT s{s}", seed=s, card=C90)

# ---- fixed strong reference c = 1
add("c1_90_s42", "P2_Q4_modern_highstrong_s42", group=G_C1, label="NFT c=1 s42", seed=42, card=C90)
for s in (43, 44):
    add(f"c1_90_s{s}", f"P2_Q4_high_strong_s{s}_u200", group=G_C1, label=f"NFT c=1 s{s}", seed=s, card=C90)
for s in (42, 43, 44):
    add(f"c1_70_s{s}", f"P2_WS2_strong_s{s}_u200", group=G_C1, label=f"NFT c=1 s{s}", seed=s, card=C70)

# ---- Q4 low-LR cells (LR 4e-5)
add("q4_lw_s42", "P2_Q4_modern_lowweak_s42", group=G_Q4LOW, label="NFT lowLR weak s42", seed=42, card=C90)
add("q4_ls_s42", "P2_Q4_lr4e5_ref1", group=G_Q4LOW, label="NFT lowLR c=1 s42", seed=42, card=C90)
for s in (43, 44):
    add(f"q4_lw_s{s}", f"P2_Q4_low_weak_s{s}_u200", group=G_Q4LOW, label=f"NFT lowLR weak s{s}", seed=s, card=C90)
    add(f"q4_ls_s{s}", f"P2_Q4_low_strong_s{s}_u200", group=G_Q4LOW, label=f"NFT lowLR c=1 s{s}", seed=s, card=C90)

# ---- adaptive reference (waves 25l / 25n)
for c in ("pi", "dual", "prop"):
    for s in (42, 43, 44):
        add(f"ar_{c}_s{s}", f"P2_AR_{c}_d12_s{s}", group=G_AR, label=f"AR-{c} d1.2e-3 s{s}", seed=s, card=C90)
add("arws2_pi06_s42", "P2_AR_WS2_pi_d06_s42", group=G_AR, label="AR-pi d6.06e-4 s42", seed=42, card=C70)
add("arws2_pi24_s42", "P2_AR_WS2_pi_d24_s42", group=G_AR, label="AR-pi d2.4e-3 s42", seed=42, card=C70)
for s in (43, 44):
    add(f"arws2_pi12_s{s}", f"P2_AR_WS2_pi_d12_s{s}", group=G_AR, label=f"AR-pi d1.2e-3 s{s}", seed=s, card=C70)

# ---- fixed reference dose (5090, s42)
for tag, c in (("03", .3), ("06", .6), ("3", 3.0)):
    add(f"dose_{tag}", f"P2_REF_dose{tag}_s42", group=G_DOSE, label=f"NFT c={c:g} s42", seed=42, card=C90)

# ---- 600-round reference boundary pair (both cards)
add("u600_c1_90", "P2_NFT_boundary_c1_s42_u600", group=G_U600, label="NFT c=1 600r", seed=42, card=C90, rounds=600)
add("u600_c3_90", "P2_NFT_boundary_c3_s42_u600", group=G_U600, label="NFT c=3 600r", seed=42, card=C90, rounds=600)
add("u600_c1_70", "P2_WS2_NFT_boundary_c1_s42_u600", group=G_U600, label="NFT c=1 600r", seed=42, card=C70, rounds=600)
add("u600_c3_70", "P2_WS2_NFT_boundary_c3_s42_u600", group=G_U600, label="NFT c=3 600r", seed=42, card=C70, rounds=600)

# ---- timestep stratification (25i)
add("ts_70", "P2_WS2_TS_s42_u200", group=G_TS, label="NFT timestep-stratified s42", seed=42, card=C70)

# ---- DDPO
add("ddpo_r04", "X09_rep_evd", "", "rep:R04_ddpo_rep5090:ddpo_u200", G_DDPO, "DDPO b.04 s42 R04", 42, C90, 200)
add("ddpo_r02", "P2_WS2_rep_evd", "", "rep:R02_ddpo_rep5070:ddpo_u200", G_DDPO, "DDPO b.04 s42 R02", 42, C70, 200)
for s in (43, 44):
    add(f"ddpo_b04_s{s}", "P2_DDPO_modern_formal_r200", "", f"ext:P2_DDPO_formal_s{s}_u600:r200", G_DDPO,
        f"DDPO b.04 s{s} (r200 of 600r run)", s, C90, 200)
    add(f"ddpo_b04_s{s}_u600", f"P2_DDPO_formal_s{s}_u600", group=G_DDPO, label=f"DDPO b.04 s{s} 600r", seed=s,
        card=C90, rounds=600)
add("ddpo_b02_s42", "P2_DDPO_kl02", group=G_DDPO, label="DDPO b.02 s42", seed=42, card=C90)
for s in (43, 44):
    add(f"ddpo_b02_s{s}", f"P2_DDPO_kl02_s{s}", group=G_DDPO, label=f"DDPO b.02 s{s}", seed=s, card=C90)
add("ddpo_lr3e4", "P2_DDPO_lr3e4", group=G_DDPO, label="DDPO LR 3e-4 s42", seed=42, card=C90)
add("ddpo_b04_s45", "P2_DDPO_b04_s45", group=G_DDPO, label="DDPO b.04 s45", seed=45, card=C90)
add("ddpo_b02_s45", "P2_DDPO_b02_s45", group=G_DDPO, label="DDPO b.02 s45", seed=45, card=C90)
add("ddpo_b04_s46", "P2_DDPO_b04_s46", group=G_DDPO, label="DDPO b.04 s46", seed=46, card=C70)
add("ddpo_b02_s46", "P2_DDPO_b02_s46", group=G_DDPO, label="DDPO b.02 s46", seed=46, card=C70)

# ---- ACE-Step 1.5 settings arms (wave 25m)
add("rubric_like", "P2_RUB_approx_ws2_s42", group=G_SET, label="Rubric-paper-like approx. (125u)", seed=42, card=C70,
    rounds=125)
add("official_like", "P2_OFF_light_s42", group=G_SET, label="official-like light (100u)", seed=42, card=C90, rounds=100)

# ---- legacy extension arms (old runtime, 5090; context only)
LEGACY = {"T01": "DDPO s43 (old rt)", "T02": "DDPO s44 (old rt)", "T03": "NFT s43 (old rt)", "T04": "NFT s44 (old rt)",
          "T05": "NFT LR 1e-5", "T06": "NFT LR 4e-5", "T07": "NFT c=.01", "T08": "NFT c=.1", "T09": "NFT c=1",
          "T10": "NFT no old-decay", "T11": "DDPO LR 2e-3", "T12": "DDPO LR 6e-3", "T13": "DDPO b=0",
          "T14": "DDPO 16 ts", "T15": "DDPO G8 100r", "T16": "DDPO G16 50r", "T17": "NFT G8 100r", "T18": "NFT G16 50r",
          "T19": "DDPO G8 200r", "T40": "NFT progress sampling", "T41": "NFT c=0", "T42": "NFT c=1e-3",
          "T43": "NFT 16 ts", "T45": "NFT 8 ts"}
for t, lab in LEGACY.items():
    add(f"leg_{t}", t, group=G_LEG, label=f"{t} {lab}", card=C90)

# ==== waves 25o / 25p / 25r (added 2026-12-20). These groups appear only in the new tables (matched_lr,
# matched_lr_cross_method, backbone_v1_vs_15, rubric_loo; stage_newwaves.py); master_vs_base / absolute_metrics and
# the other earlier tables do not include them, so those stay byte-identical.  Arms that do not exist yet are listed
# as NOT_STARTED / gated and are picked up automatically once their item PASSes.
G_LR, G_V1BASE, G_V1, G_RUBLOO = "matched_lr", "base_v1", "v1_nft", "rubric_loo"
NEW_GROUPS = (G_LR, G_V1BASE, G_V1, G_RUBLOO)
BASE_GROUPS = (G_BASE, G_V1BASE)

# 25o matched-LR cells (5090; PHASE2_W25O_PREREG.md): s42 = wave 25o, s43/s44 = wave 25r replication, which only
# runs if the cell's mechanical gate P2_LR_rep_gate_<cell> (PHASE2_W25R_PREREG.md) decides PASS.
LR_CELLS = {"ddpo_lr4e5": ("DDPO", "beta .04", 4e-5), "ddpo_lr1e4": ("DDPO", "beta .04", 1e-4),
            "nft_lr6e4_weak": ("NFT", "c 1e-4 (weak)", 6e-4), "nft_lr6e4_strong": ("NFT", "c 1 (strong)", 6e-4)}
for tag, (meth, reg, lr) in LR_CELLS.items():
    for s in (42, 43, 44):
        add(f"lr_{tag}_s{s}", f"P2_LR_{tag}_s{s}", group=G_LR, label=f"{meth} {reg} LR {lr:g} s{s}", seed=s, card=C90)
LR_GATES = {tag: f"P2_LR_rep_gate_{tag}" for tag in LR_CELLS}

# 25p ACE-Step v1 (5090; PHASE2_V1_VS_15_PREREG.md): v1 arms are compared with v1's own Base EVD, never with 1.5 Base.
add("v1base", "P2_V1_base_evd", "", "base", G_V1BASE, "ACE-Step v1 Base (5090)", 42, C90, 0)
for s in (42, 43, 44):
    add(f"v1_formal_s{s}", f"P2_V1_nft_formal_s{s}", group=G_V1, label=f"v1 formal NFT (c 1e-4) s{s}", seed=s,
        card=C90, base="v1base")
    add(f"v1_strong_s{s}", f"P2_V1_nft_strong_s{s}", group=G_V1, label=f"v1 NFT c=1 s{s}", seed=s, card=C90,
        base="v1base")
V1_GATES = {"formal": "P2_V1_exp_gate_formal", "strong": "P2_V1_exp_gate_strong"}

# 25r Rubric-approx leave-one-out (5070 Ti, s42, 125 updates; PHASE2_W25R_RUB_LOO_PREREG.md)
RUBLOO = {"lr1e4": "LR 3e-4 -> 1e-4", "groupstd": "advantage pooled -> group_std", "cref1e4": "c_ref 1e-3 -> 1e-4",
          "ts4": "timesteps/clip 39 -> 4"}
for tag, knob in RUBLOO.items():
    add(f"rubloo_{tag}", f"P2_RUBLOO_{tag}_s42", group=G_RUBLOO, label=f"Rubric-approx LOO: {knob}", seed=42,
        card=C70, rounds=125)

# 25q DDPO B3 items (+ NFT bank / on-policy B3 comparators) read by expr4lib/analysis/p2_ddpo_b3.py, and the 25r gate
# items: not arms; watched by fingerprint.py so that a finished item triggers a rebuild.
B3_ITEMS = ("P2_B3_DDPO_s42_R04", "P2_B3_DDPO_s42_formal", "P2_B3_DDPO_s43_u600", "P2_B3_DDPO_s44_u600",
            "P2_B3_DDPO_s45_b04", "P2_B3_DDPO_s46_b04", "P2_B3_BANK_nft_s42_R03", "P2_B3_BANK_nft_s43",
            "P2_B3_BANK_nft_s44", "P2_B3_NFT_exact_s42_v2", "P2_B3_xseed_s43_weak", "P2_B3_xseed_s44_weak",
            "P2_B3_xseed_s43_strong", "P2_B3_xseed_s44_strong")
WATCH_IDS = tuple(sorted(set(B3_ITEMS) | set(LR_GATES.values()) | set(V1_GATES.values())))

# real D100 reference audio (spectra only; no per-arm metrics)
SPEC_EXTRA = {"ref_real": dict(id="X05_m3probe", evd="", model="ref:identity", label="real reference audio")}

# ==== waves 26f / 26g / 26i / 26j (added 2026-12-21). Like the 25o/25p/25r groups above, these groups appear only in
# their own tables (stage_waves26.py: rsf_single_factor, xm_cross_matched, ar2, reg_shape, rubric_port,
# w26j_replication); master_vs_base / absolute_metrics / every earlier table and figure do not include them.  Item ids
# are the YAML ids of ext/experiments/ (26f, 26g, 26i, 26j Part A) and, for the 26j Part B gates and their gated
# replicates, the ids fixed in PHASE2X_W26J_PREREG.md Part B (ext/gated/ and the Part B YAMLs).  Arms that do not
# exist yet are listed as pending rows and are picked up automatically once their item PASSes.
NEW_GROUPS_25 = NEW_GROUPS            # the 25o/25p/25r groups (REPORT_ASSETS count line keeps its earlier meaning)
G_RSF, G_XM, G_AR2, G_REG, G_RUB, G_RUBBASE = "rsf", "xm", "ar2", "reg", "rub_port", "base_rub4030"
NEWER_GROUPS = (G_RSF, G_XM, G_AR2, G_REG, G_RUB, G_RUBBASE)
NEW_GROUPS = NEW_GROUPS_25 + NEWER_GROUPS
BASE_GROUPS = BASE_GROUPS + (G_RUBBASE,)

# 26f-A Rubric single-factor additions (RTX 5070 Ti, 125 updates; PHASE2X_W26F_PREREG.md A) + 26j s43/s44 replicates.
# RSF_LOO: the deployed 25r leave-one-out item that removes the same factor from the approx recipe (None: the factor
# is not part of the approx recipe, so there is no LOO estimate).
RSF = {"base": "formal NFT (control)", "pooled": "+ pooled advantage", "lr3e4": "+ LR 3e-4", "cref1e3": "+ c_ref 1e-3",
       "ts39": "+ 39 timesteps/clip", "p8bstd": "+ P8 x G4 raw batch-std (omitted from approx)"}
RSF_LOO = {"pooled": "groupstd", "lr3e4": "lr1e4", "cref1e3": "cref1e4", "ts39": "ts4", "p8bstd": None}
SEEDS3 = (42, 43, 44)
for tag, lab in RSF.items():
    for s in SEEDS3:
        add(f"rsf_{tag}_s{s}", f"P2_RSF_{tag}_s{s}", group=G_RSF, label=f"RSF {lab} s{s}", seed=s, card=C70, rounds=125)

# 26f-B cross-matched regularization strength (200 updates; PHASE2X_W26F_PREREG.md B) + 26j replicates.  Hardware per
# XM_EPS_PREREG_AMENDMENT_1 / 1B: DDPO arm on the third GPU, NFT arm on the fourth GPU (both RTX 5070 Ti) -> card C70,
# Base = the arm's own node (XM_BASE), never base5090 or the second GPU's base5070.
# XM_FORMAL: the formal same-seed 5090 runs used as comparators (as in matched_lr: DDPO s42 = R04 rerun on the 5090,
# s43/s44 = round-200 snapshot of the 600-round runs; NFT s42 = 1686).  XM - formal is cross-card (amendment 1 A3.3(ii)):
# the raw paired difference and the difference in differences (XM - XM_BASE) - (formal - the formal's Base).
XM = {"nft": ("P2_XM_nft_c4428em6", "NFT c_ref 4.428e-3 (DDPO-strength)"),
      "ddpo": ("P2_XM_ddpo_b903em6", "DDPO beta 9.03e-4 (NFT-strength)")}
XM_FORMAL = {"nft": {42: "nft_1686", 43: "nft_s43", 44: "nft_s44"},
             "ddpo": {42: "ddpo_r04", 43: "ddpo_b04_s43", 44: "ddpo_b04_s44"}}
XM_BASE = {"ddpo": "base_ws3", "nft": "base_ws4"}
XM_SENS = {"ddpo": "a1_ddpo_orig_g70", "nft": "a3_nft_orig_g70"}   # s42 formal runs trained on a 5070 Ti (A3.3(iii))
for tag, (iid, lab) in XM.items():
    for s in SEEDS3:
        add(f"xm_{tag}_s{s}", f"{iid}_s{s}", group=G_XM, label=f"XM {lab} s{s}", seed=s, card=C70, base=XM_BASE[tag])

# 26g Adaptive Reference V2 (RTX 5070 Ti, 200 updates; PHASE2X_AR2_PREREG.md).  s43/s44 = gated replicates
# (ext/gated/, released only by the 26j Part B gate items).  Controls: 4 new same-card items + reused c=1 / weak.
AR2 = {"pirl": "AR2-A pi_rl (floor .1 + rate limit .25)", "piemadb": "AR2-B pi_ema_db (A + EMA signal + deadband)"}
for tag, lab in AR2.items():
    for s in SEEDS3:
        add(f"ar2_{tag}_s{s}", f"P2X_AR2_{tag}_d12_s{s}", group=G_AR2, label=f"{lab} s{s}", seed=s, card=C70)
AR2_CTL = {"c3": ("P2X_AR2_ctl_c3_s42_u200", "AR2 control fixed c=3 200r"),
           "pi": ("P2X_AR2_ctl_pi_d12_s42", "AR2 control PI (25l recipe, lo .01)"),
           "dual": ("P2X_AR2_ctl_dual_d12_s42", "AR2 control multiplicative dual"),
           "prop": ("P2X_AR2_ctl_prop_d12_s42", "AR2 control proportional")}
for tag, (iid, lab) in AR2_CTL.items():
    add(f"ar2ctl_{tag}", iid, group=G_AR2, label=f"{lab} s42", seed=42, card=C70)
AR2_PI = {42: "ar2ctl_pi", 43: "arws2_pi12_s43", 44: "arws2_pi12_s44"}     # same-card PI control per seed
AR2_C1 = {42: "c1_70_s42", 43: "c1_70_s43", 44: "c1_70_s44"}               # same-card fixed c=1 per seed
AR2_GATES = {"pirl": "P2X_AR2_rep_gate_pirl", "piemadb": "P2X_AR2_rep_gate_piemadb"}

# 26i matched-shape regularization (RTX 5090, 200 updates; PHASE2X_REG_PREREG.md).  (c) is never replicated; the
# other s43/s44 runs exist only if the 26j Part B gate P2X_REG_rep_gate_<pair> decides PASS.
REG = {"ddpo_kl": ("(a)", "DDPO formal beta KL (control)"), "ddpo_mse": ("(b)", "DDPO constant MSE c 4.428e-3"),
       "ddpo_wmse": ("(c)", "DDPO beta w_k MSE (equivalence check)"), "nft_mse": ("(d)", "NFT formal c_ref 1e-4 (control)"),
       "nft_wmse": ("(e)", "NFT c_k = 1e-4 w_k / w-bar")}
for tag, (role, lab) in REG.items():
    for s in ((42,) if tag == "ddpo_wmse" else SEEDS3):
        add(f"reg_{tag}_s{s}", f"P2X_REG_{tag}_s{s}", group=G_REG, label=f"REG {role} {lab} s{s}", seed=s, card=C90)
REG_PAIRS = (("ddpo", "ddpo_mse", "ddpo_kl"), ("ddpo_equiv", "ddpo_wmse", "ddpo_kl"), ("nft", "nft_wmse", "nft_mse"))
REG_GATES = {"ddpo": "P2X_REG_rep_gate_ddpo", "nft": "P2X_REG_rep_gate_nft"}

# 26i Rubric port (PHASE2X_RUBRIC_PREREG.md) + 26j replicates of the three lane-1 single factors.  k40s3 and the
# full-recipe arms evaluate at 40 steps / shift 3, so they are compared with the same-sampler Base EVD
# (P2X_RUB_base4030_*); EMA items: evd/ = EMA weights, evd_raw/ = raw weights (both registered).
add("rubb_ws2", "P2X_RUB_base4030_ws2", "evd", None, G_RUBBASE, "Base 40 steps / shift 3 (5070 Ti)", 42, C70, 0,
    steps=40)
add("rubb_5090", "P2X_RUB_base4030_5090", "evd", None, G_RUBBASE, "Base 40 steps / shift 3 (5090)", 42, C90, 0,
    steps=40)
for s in SEEDS3:
    add(f"rub_r32a64g_s{s}", f"P2X_RUB_r32a64g_s{s}", group=G_RUB, label=f"RUB LoRA r32/a64 gaussian s{s}", seed=s,
        card=C70, rounds=125)
    add(f"rub_k40s3_s{s}", f"P2X_RUB_k40s3_s{s}", group=G_RUB, label=f"RUB 40-step shift-3 grid s{s}", seed=s,
        card=C70, rounds=125, base="rubb_ws2", steps=40)
    add(f"rub_ema09_s{s}", f"P2X_RUB_ema09_s{s}", group=G_RUB, label=f"RUB adapter EMA 0.9 (EMA weights) s{s}", seed=s,
        card=C70, rounds=125)
    add(f"rub_ema09raw_s{s}", f"P2X_RUB_ema09_s{s}", "run/evd_raw", group=G_RUB,
        label=f"RUB adapter EMA 0.9 (raw weights) s{s}", seed=s, card=C70, rounds=125)
add("rub_pilot25", "P2X_RUB_full_pilot25_s42", group=G_RUB, label="RUB full recipe pilot 25u (EMA weights)", seed=42,
    card=C90, rounds=25, base="rubb_5090", steps=40)
add("rub_pilot25raw", "P2X_RUB_full_pilot25_s42", "run/evd_raw", group=G_RUB,
    label="RUB full recipe pilot 25u (raw weights)", seed=42, card=C90, rounds=25, base="rubb_5090", steps=40)
add("rub_full", "P2X_RUB_full_lr1e4_s42", group=G_RUB, label="RUB full recipe 125u (EMA weights)", seed=42, card=C90,
    rounds=125, base="rubb_5090", steps=40)
add("rub_fullraw", "P2X_RUB_full_lr1e4_s42", "run/evd_raw", group=G_RUB, label="RUB full recipe 125u (raw weights)",
    seed=42, card=C90, rounds=125, base="rubb_5090", steps=40)
RUB_GATE = "P2X_RUB_full_gate"

# not arms: smokes, gates and the REG checkpoint diagnostic; watched by fingerprint.py (a state change triggers a
# rebuild) and shown in the table notes.
WATCH_26FJ = ("P2_RSF_smoke", "P2X_AR2_smoke", "P2X_REG_smoke", "P2X_REG_ckpt_diag", "P2X_RUB_smoke_ws2",
              "P2X_RUB_smoke_full", RUB_GATE) + tuple(AR2_GATES.values()) + tuple(REG_GATES.values())
WATCH_IDS = tuple(sorted(set(WATCH_IDS) | set(WATCH_26FJ)))
