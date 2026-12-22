"""Wave 30i-Bp (XM_EPS_PREREG_AMENDMENT_1 / 1B): the fourth GPU's D100 Base item for the XM NFT arm and the report-
pipeline registry (XM arms on card C70, each against its own node's Base; XM - formal labelled cross-card with a DiD)."""
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parents[1]
EXP = HERE / "ext" / "experiments"
sys.path.insert(0, str(HERE / "ext" / "report_pipeline" / "code"))
FORBIDDEN = ("bach" + "elor1", "icc" + "id")


def _load(i):
    return yaml.safe_load((EXP / f"{i}.yaml").read_text(encoding="utf-8"))


def test_ws4_base_is_the_x01b_protocol_base_only():
    from ext import run_ext as R
    b, x = _load("P2_WS4_base_evd"), _load("X01b_ctrl_5070")
    txt = (EXP / "P2_WS4_base_evd.yaml").read_text(encoding="utf-8")
    assert txt.startswith("# wave 30i") and not any(w in txt.lower() for w in FORBIDDEN) and "/shared/" not in txt
    assert b["type"] == x["type"] == "gen_eval" and b["dev_n"] == x["dev_n"] == 100 and b["gpu_contains"] == "5070"
    assert b["grid"] == [dict(x["grid"][0], models=["base"])] and b["score"] == x["score"]          # embeddings on
    assert b["checks"]["sha_vs"] == {"item": "X01b_ctrl_5070", "model": "base", "gate": False,
                                     "prompts": [f"x_dev_{i:03d}" for i in range(100)]}            # information only
    assert b["checks"]["cross_gpu"] == "X01b_ctrl_5070" and b["expected"] == {"clips": 100}
    c = b["controller"]
    assert c["lane"] == 3 and c["mem_gb"] == 12 and c["cpus"] == 8 and c["ws2_shared_clap"] is True
    assert c["after"] == ["X00_devset", "W30I_WS4_EVAL", "W30I_WS4_SMOKE"] and "after_ended" not in c
    assert c["minutes"] == 3 * b["minutes_estimate"]
    R.handler(b["type"])


def test_ws3_base_reuse_is_the_same_protocol():
    p = _load("P3EL_R1_s42_u200")
    g = p["grid"][0]
    assert "base" in g["models"] and g["cfg_scale"] == [1] and g["steps"] == [50] and g["k"] == [0]
    assert p["dev_n"] == 100 and p["score"]["embeddings"] is True and p["controller"]["lane"] == 2


def test_registry_xm_cards_bases_and_did():
    import registry as RG
    import stage_stats as SS
    assert RG.ARMS["base_ws3"]["id"] == "P3EL_R1_s42_u200" and RG.ARMS["base_ws3"]["model"] == "base"
    assert RG.ARMS["base_ws4"]["id"] == "P2_WS4_base_evd" and RG.ARMS["base_ws4"]["model"] == "base"
    assert RG.XM_BASE == {"ddpo": "base_ws3", "nft": "base_ws4"}
    for tag in RG.XM:
        for s in RG.SEEDS3:
            a = RG.ARMS[f"xm_{tag}_s{s}"]
            assert a["card"] == RG.C70 and a["base"] == RG.XM_BASE[tag]
    f = SS.define_contrasts_26fj()
    assert not SS.CONTRAST_ERRORS_26FJ and len(f["xm_vs_formal"]) == len(f["xm_vs_formal_did"]) == 6
    for tag in RG.XM:
        for s in RG.SEEDS3:
            fk = RG.XM_FORMAL[tag][s]
            raw = f["xm_vs_formal"][f"{tag} s{s}: XM - formal"]
            did = f["xm_vs_formal_did"][f"{tag} s{s}: (XM - own Base) - (formal - its Base)"]
            assert raw[0] == {f"xm_{tag}_s{s}": 1, fk: -1} and raw[1]["comparison"].startswith("cross-card")
            assert did[0] == {f"xm_{tag}_s{s}": 1, RG.XM_BASE[tag]: -1, fk: -1, "base5090": 1}
            assert did[1]["comparison"].startswith("cross-card difference in differences")


def test_ws3_training_smoke_is_the_ws4_recipe_on_lane_2():
    from ext import run_ext as R
    a, b = _load("W30I_WS4_SMOKE"), _load("W30I_WS3_SMOKE")
    txt = (EXP / "W30I_WS3_SMOKE.yaml").read_text(encoding="utf-8")
    assert txt.startswith("# wave 30i") and not any(w in txt.lower() for w in FORBIDDEN) and "/shared/" not in txt
    drop = ("id", "question", "controller")
    assert {k: v for k, v in a.items() if k not in drop} == {k: v for k, v in b.items() if k not in drop}
    ca, cb = dict(a["controller"]), dict(b["controller"])
    assert cb == {"lane": 2, "priority": 899, "minutes": ca["minutes"], "mem_gb": 12, "cpus": 8, "ws2_shared_clap": True,
                  "after": ["X00_devset"]}
    assert b["limits"] == {"trainer_vram_reserved_gb": 12.8, "gpu_used_gb": 13.6} and "third GPU" in b["question"]
    R.handler(b["type"])
