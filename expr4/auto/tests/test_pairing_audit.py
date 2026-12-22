"""Tests of expr4/auto/pairing_audit.py and pairing_guard.py on synthetic records (matched, mismatched, missing partner,
FAIL partner, stopped partner, unknown update, name collision, P3E, MATRIX). CPU, stdlib + PyYAML. NOT results."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # expr4/auto
sys.path.insert(0, str(HERE))

import pairing_audit as A                       # noqa: E402
import pairing_guard as G                       # noqa: E402
from synth_records import BASE_META, SENTINEL, Tree, ck_meta, sft_meta   # noqa: E402

SFT_CORE = dict(items=["SFT_TEST_BASE", "SFT_TEST_R0_s42", "SFT_TEST_R1_s42"], comparator="S0",
                pairs=[["R1e_s42", "R0e_s42"], ["R1r_s42", "R0r_s42"]],
                groups={"R1_vs_R0_ema": [["R1e_s42", "R0e_s42"]], "R0_ema": ["R0e_s42"]})


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.relative_to(root)}:{st.st_size}:{st.st_mtime_ns}:".encode())
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.t = Tree(Path(self._td.name))

    def tearDown(self):
        self._td.cleanup()

    def sft_arm(self, arm, rnd_e, rnd_r=None, state="PASS", final=None, gate_final=200, seed=42, notes=None,
                records=True):
        recs = {}
        if records:
            recs = {f"{arm}e_s{seed}": sft_meta(arm, seed, "ema_final", rnd_e, final, gate_final),
                    f"{arm}r_s{seed}": sft_meta(arm, seed, "raw_final", rnd_r or rnd_e, final, gate_final)}
        self.t.test_item(f"SFT_TEST_{arm}_s{seed}", recs, state=state, index_extra={"notes": notes or []})

    def sft_base(self):
        self.t.test_item("SFT_TEST_BASE", {"S0": BASE_META})

    def run_audit(self):
        return A.run_audit(self.t.root, self.t.exp)

    def pair(self, rep, family, a, b, pick="ema", seed=42):
        for p in rep["pairs"]:
            if (p["family"], p["seed"], p["pick"], p["arm_a"], p["arm_b"]) == (family, seed, pick, a, b):
                return p
        self.fail(f"no pair {family} {seed} {pick} {a}-{b} in {[(p['family'], p['arm_a'], p['arm_b']) for p in rep['pairs']]}")


class TestGuard(unittest.TestCase):
    def test_matched_unmatched_unknown_base(self):
        a, b = sft_meta("R1", 42, "ema_final", 200), sft_meta("R0", 42, "ema_final", 200)
        self.assertTrue(G.pair_label("R1e_s42", a, "R0e_s42", b)["formal"])
        c = sft_meta("R1", 42, "ema_final", 100)
        lab = G.pair_label("R1e_s42", c, "R0e_s42", b)
        self.assertFalse(lab["formal"])
        self.assertEqual(lab["kind"], G.DESC_UNMATCHED)
        self.assertIn("u100 vs u200", lab["label"])
        with self.assertRaises(G.UnmatchedUpdateError):
            G.require_formal_pair("R1e_s42", c, "R0e_s42", b)
        self.assertEqual(G.pair_label("R1e_s42", {"spec": "sftp3:X:ema_final"}, "R0e_s42", b)["kind"], G.DESC_UNKNOWN)
        self.assertEqual(G.pair_label("R1e_s42", c, "S0", BASE_META)["kind"], G.VS_BASE)
        self.assertEqual(G.label_for_report("R1e_s42", c, "R0e_s42", b, "PASS"), lab["label"])
        self.assertEqual(G.label_for_report("R1e_s42", a, "R0e_s42", b, "PASS"), "PASS")

    def test_update_sources(self):
        self.assertEqual(G.record_update("B1", {"spec": "formal:ddpo",
                                                "checkpoint": "runs/ddpo/checkpoints/round_200/state.pt"})["update"], 200)
        self.assertEqual(G.record_update("N_s43", {"spec": "ext:P2_X_s43_u200:r200"})["update"], 200)
        self.assertEqual(G.record_update("R0w", {"spec": "p3e:P3E_R0_s42_S5:ema_u200", "round": 200,
                                                 "dir": "ext/P3E_R0_run/run/checkpoints/round_200"})["update"], 200)
        bad = G.record_update("R0e_ema_u100", {"round": 200})
        self.assertIsNone(bad["update"])
        self.assertIn("disagree", bad["problem"])
        self.assertIsNone(G.record_update("R0e_ema_u100", None)["update"])        # name alone is not evidence
        self.assertTrue(G.record_update("B0", {"spec": "formal:baseline"})["base"])


class TestFamilyAndStats(Base):
    def test_matched_pass(self):
        self.sft_base()
        self.sft_arm("R0", 200)
        self.sft_arm("R1", 200)
        self.t.stats_item("SFT_STATS_CORE", "p3_test_stats",
                          {"R0e_s42__vs__S0": True, "R1e_s42__vs__S0": True, "R1e_s42__vs__R0e_s42": True,
                           "R1r_s42__vs__R0r_s42": True},
                          ["S0", "R0e_s42", "R0r_s42", "R1e_s42", "R1r_s42"], yaml_body=SFT_CORE)
        rep = self.run_audit()
        self.assertEqual(self.pair(rep, "sft_p3e", "R0", "R1")["status"], "MATCHED")
        self.assertEqual(self.pair(rep, "sft_p3e", "R0", "R1", "raw")["status"], "MATCHED")
        s = rep["stats_items"]["SFT_STATS_CORE"]
        self.assertEqual(s["verdict"], "PASS", s)
        self.assertEqual(rep["verdict"], "PASS")

    def test_mismatch_after_training_partner_fail(self):
        """SFT_R1 FAILed after u100: its post-hoc final is lowered to u100 while R0 is tested at u200 (review P28)."""
        self.sft_base()
        self.sft_arm("R0", 200)
        self.sft_arm("R1", 100, final=100, gate_final=200)
        self.t.status("SFT_R1_s42", "FAIL", "sft_p3_train")
        self.t.status("SFT_R0_s42", "PASS", "sft_p3_train")
        self.t.stats_item("SFT_STATS_CORE", "p3_test_stats",
                          {"R0e_s42__vs__S0": True, "R1e_s42__vs__S0": True, "R1e_s42__vs__R0e_s42": True,
                           "R1r_s42__vs__R0r_s42": True},
                          ["S0", "R0e_s42", "R0r_s42", "R1e_s42", "R1r_s42"], yaml_body=SFT_CORE)
        rep = self.run_audit()
        p = self.pair(rep, "sft_p3e", "R0", "R1")
        self.assertEqual(p["status"], "UNMATCHED_UPDATE")
        self.assertIn("SFT_R1_s42: FAIL", p["detail"])
        self.assertIn("arm final u100 < gate final u200", p["detail"])
        s = rep["stats_items"]["SFT_STATS_CORE"]
        self.assertEqual(s["verdict"], "UNMATCHED_UPDATE")
        hard = [c for c in s["comparisons"] if c["status"] == "UNMATCHED_UPDATE"]
        self.assertEqual({c["key"] for c in hard}, {"R1e_s42__vs__R0e_s42", "R1r_s42__vs__R0r_s42"})
        self.assertTrue(any(f["status"] == "FAMILY_UNMATCHED" for f in s["findings"]))
        self.assertEqual(rep["verdict"], "UNMATCHED_UPDATE")
        self.assertGreaterEqual(rep["counts"]["hard_flags"], 3)

    def test_missing_partner_pending_then_failed(self):
        self.sft_base()
        self.sft_arm("R0", 200)
        self.t.yaml("SFT_TEST_R1_s42", type="p3_test")                 # expected, not started
        rep = self.run_audit()
        self.assertEqual(self.pair(rep, "sft_p3e", "R0", "R1")["status"], "PENDING")
        self.assertEqual(rep["verdict"], "PENDING")
        self.t.status("SFT_TEST_R1_s42", "FAIL", "p3_test")            # the partner's TEST item failed
        self.t.stats_item("SFT_STATS_CORE", "p3_test_stats", {"R0e_s42__vs__S0": True},
                          ["S0", "R0e_s42", "R0r_s42"], yaml_body=SFT_CORE)
        rep = self.run_audit()
        p = self.pair(rep, "sft_p3e", "R0", "R1")
        self.assertEqual(p["status"], "PARTNER_MISSING")
        self.assertIn("test item FAIL", p["detail"])
        s = rep["stats_items"]["SFT_STATS_CORE"]
        self.assertIn("DECLARED_PAIR_MISSING", s["counts"])
        self.assertIn("GROUP_MEMBER_MISSING", s["counts"])
        self.assertEqual(s["verdict"], "WARN")
        self.assertEqual(rep["verdict"], "WARN")

    def test_stopped_partner_by_rule(self):
        self.sft_base()
        self.sft_arm("R0", 200)
        self.sft_arm("R1", 0, records=False,
                     notes=["R1e_s42: sftp3:SFT_R1_s42:ema_final not evaluated: arm R1 stopped at round 120 (<= 200)",
                            "R1r_s42: sftp3:SFT_R1_s42:raw_final not evaluated: arm R1 stopped at round 120 (<= 200)"])
        rep = self.run_audit()
        p = self.pair(rep, "sft_p3e", "R0", "R1")
        self.assertEqual(p["status"], "PARTNER_MISSING")
        self.assertIn("not evaluated", p["detail"])

    def test_unknown_update(self):
        self.sft_base()
        self.sft_arm("R0", 200)
        self.t.test_item("SFT_TEST_R1_s42", {"R1e_s42": {"spec": "sftp3:SFT_R1_s42:ema_final", "arm": "R1"},
                                             "R1r_s42": None})
        rep = self.run_audit()
        self.assertEqual(self.pair(rep, "sft_p3e", "R0", "R1")["status"], "UNKNOWN")
        self.assertEqual(self.pair(rep, "sft_p3e", "R0", "R1", "raw")["status"], "UNKNOWN")
        self.assertEqual(rep["verdict"], "UNKNOWN")

    def test_unknown_when_stats_definition_missing(self):
        self.sft_base()
        self.sft_arm("R0", 200)
        self.sft_arm("R1", 200)
        self.t.stats_item("SFT_STATS_CORE", "p3_test_stats", {"R1e_s42__vs__R0e_s42": True},
                          ["S0", "R0e_s42", "R1e_s42"], yaml_body=SFT_CORE)
        (self.t.exp / "SFT_STATS_CORE.yaml").unlink()
        rep = self.run_audit()
        self.assertEqual(rep["stats_items"]["SFT_STATS_CORE"]["verdict"], "UNKNOWN")

    def test_definition_from_resolved_config(self):
        """The item's own ext/<ID>/resolved_config.yaml (the definition it ran with) is preferred to the code copy."""
        import yaml
        self.sft_base()
        self.sft_arm("R0", 200)
        self.sft_arm("R1", 200)
        self.t.stats_item("SFT_STATS_CORE", "p3_test_stats",
                          {"R1e_s42__vs__R0e_s42": True, "R1r_s42__vs__R0r_s42": True},
                          ["S0", "R0e_s42", "R0r_s42", "R1e_s42", "R1r_s42"], yaml_body=SFT_CORE)
        (self.t.exp / "SFT_STATS_CORE.yaml").unlink()             # stale code copy: the YAML is missing there
        ext = dict(id="SFT_STATS_CORE", type="p3_test_stats", **SFT_CORE)
        (self.t.root / "ext" / "SFT_STATS_CORE" / "resolved_config.yaml").write_text(
            "# resolved\n" + yaml.safe_dump({"seed": 1, "ext": ext}), encoding="utf-8")
        rep = self.run_audit()
        self.assertEqual(rep["stats_items"]["SFT_STATS_CORE"]["verdict"], "PASS", rep["stats_items"]["SFT_STATS_CORE"])
        rd = A.Reader(self.t.root, self.t.exp)
        self.assertEqual(rd.experiment("SFT_STATS_CORE")["pairs"], SFT_CORE["pairs"])
        self.assertIn("ext/SFT_STATS_CORE/resolved_config.yaml", rd.read_digests)

    def test_descriptive_valsel_and_formal_unmatched(self):
        """Phase 3 style: valsel records vs R0 EMA u50 without a GQ label are descriptive; with one they are hard."""
        self.t.test_item("P3_TEST_B0", {"B0": {"spec": "formal:baseline", "checkpoint": "Base (B = 0)"}})
        self.t.test_item("P3_TEST_R0", {"R0_ema_u50": ck_meta(50), "R0_raw_u50": ck_meta(50, "raw"),
                                        "R0_valsel_ema_u30": ck_meta(30, valsel=True)})
        self.t.test_item("P3_TEST_R1", {"R1_ema_u50": ck_meta(50), "R1_raw_u50": ck_meta(50, "raw"),
                                        "R1_valsel_ema_u25": ck_meta(25, valsel=True)})
        recs = ["B0", "R0_ema_u50", "R0_raw_u50", "R0_valsel_ema_u30", "R1_ema_u50", "R1_raw_u50", "R1_valsel_ema_u25"]
        comps = {"R1_ema_u50__vs__B0": True, "R1_ema_u50__vs__R0_ema_u50": False,
                 "R1_valsel_ema_u25__vs__R0_ema_u50": False, "B0__vs__R0_ema_u50": False}
        body = dict(items=["P3_TEST_B0", "P3_TEST_R0", "P3_TEST_R1"])
        self.t.stats_item("P3_TEST_STATS", "p3_test_stats", comps, recs, yaml_body=body)
        rep = self.run_audit()
        s = rep["stats_items"]["P3_TEST_STATS"]
        by = {c["key"]: c["status"] for c in s["comparisons"]}
        self.assertEqual(by["R1_valsel_ema_u25__vs__R0_ema_u50"], "UNMATCHED_DESCRIPTIVE")
        self.assertEqual(by["R1_ema_u50__vs__R0_ema_u50"], "MATCHED")
        self.assertEqual(by["B0__vs__R0_ema_u50"], "BASE_REF")
        self.assertEqual(s["verdict"], "WARN")
        self.assertEqual(self.pair(rep, "p3_u50", "R0", "R1")["status"], "MATCHED")
        comps["R1_valsel_ema_u25__vs__R0_ema_u50"] = True
        self.t.stats_item("P3_TEST_STATS", "p3_test_stats", comps, recs, yaml_body=body)
        rep = self.run_audit()
        self.assertEqual(rep["stats_items"]["P3_TEST_STATS"]["verdict"], "UNMATCHED_UPDATE")

    def test_name_collision(self):
        self.t.test_item("P3_TEST_B0", {"B0": {"spec": "formal:baseline"}})
        self.t.test_item("P3_TEST_R0", {"R0_ema_u50": ck_meta(50)})
        self.t.test_item("P3X_TEST_R0_s43", {"R0_ema_u50": ck_meta(50)})
        self.t.stats_item("X_STATS", "p3_test_stats", {"R0_ema_u50__vs__B0": True}, ["B0", "R0_ema_u50"],
                          yaml_body=dict(items=["P3_TEST_B0", "P3_TEST_R0", "P3X_TEST_R0_s43"]))
        rep = self.run_audit()
        s = rep["stats_items"]["X_STATS"]
        col = [f for f in s["findings"] if f["status"] == "NAME_COLLISION"]
        self.assertEqual(len(col), 1)
        self.assertIn("P3X_TEST_R0_s43 (last loaded)", col[0]["detail"])

    def test_p3e_lowered_final(self):
        """P3E: R2's S5 training FAILed -> reached_final u100; R0 at u200. The p3e stats never compare them directly
        (same-update rule), but both appear vs B0 side by side: FAMILY_UNMATCHED + family pair UNMATCHED_UPDATE."""
        self.t.test_item("P3_TEST_B0", {"B0": {"spec": "formal:baseline"}})
        self.t.test_item("P3E_TEST_R0_s43", {"R0e_ema_u200": ck_meta(200), "R0e_raw_u200": ck_meta(200, "raw")},
                         index_file="p3e_test_index.json", index_extra={"final": 200, "arm": "R0", "seed": 43})
        self.t.test_item("P3E_TEST_R2_s43", {"R2e_ema_u100": ck_meta(100), "R2e_raw_u100": ck_meta(100, "raw")},
                         index_file="p3e_test_index.json", index_extra={"final": 100, "arm": "R2", "seed": 43})
        self.t.status("P3E_R2_s43_S5", "FAIL", "p3e_train")
        recs = ["B0", "R0e_ema_u200", "R0e_raw_u200", "R2e_ema_u100", "R2e_raw_u100"]
        self.t.stats_item("P3E_TEST_STATS_s43", "p3e_test_stats",
                          {"R0e_ema_u200__vs__B0": True, "R2e_ema_u100__vs__B0": True,
                           "R0e_raw_u200__vs__R0e_ema_u200": False}, recs,
                          yaml_body=dict(items=["P3E_TEST_R0_s43", "P3E_TEST_R2_s43"], phase3_items=["P3_TEST_B0"],
                                         references=["B0", "R0e_ema_u100", "R0e_ema_u200"]))
        rep = self.run_audit()
        p = self.pair(rep, "p3e", "R0", "R2", seed=43)
        self.assertEqual(p["status"], "UNMATCHED_UPDATE")
        self.assertIn("P3E_R2_s43_S5: FAIL", p["detail"])
        s = rep["stats_items"]["P3E_TEST_STATS_s43"]
        self.assertEqual(s["verdict"], "UNMATCHED_UPDATE")
        self.assertTrue(any(f["status"] == "FAMILY_UNMATCHED" for f in s["findings"]))

    def test_matrix(self):
        self.sft_base()
        self.sft_arm("R0", 200)
        self.sft_arm("R1", 100, final=100)
        self.t.test_item("P3E_TEST_R0_s42", {"R0e_ema_u200": ck_meta(200)}, index_file="p3e_test_index.json",
                         index_extra={"final": 200})
        self.t.test_item("P3E_TEST_R1_s42", {"R1e_ema_u200": ck_meta(200)}, index_file="p3e_test_index.json",
                         index_extra={"final": 200})
        self.t.test_item("CARD_TEST_P3E", {"R0w": {"spec": "p3e:P3E_R0_s42_S5:ema_u200", "kind": "p3e", "round": 200,
                                                   "item": "P3E_R0_s42_S5", "arm": "R0", "pick": "ema_u200"}},
                         yaml_body={"baselines": {"R0w": "p3e:P3E_R0_s42_S5:ema_u200",
                                                  "R1w": "p3e:P3E_R1_s42_S5:ema_u200"}})
        cells = {"v15_sft|own|R0|42": {"item": "SFT_TEST_R0_s42", "record": "R0e_s42"},
                 "v15_sft|own|R1|42": {"item": "SFT_TEST_R1_s42", "record": "R1e_s42"},
                 "v15_sft|cardB|base|None": {"item": "SFT_TEST_BASE", "record": "S0"},
                 "v15_base|own|R0|42": {"item": "P3E_TEST_R0_s42", "record": "R0e_ema_u200"},
                 "v15_base|own|R1|42": {"item": "P3E_TEST_R1_s42", "record": "R1e_ema_u200"},
                 "v15_base|cardB|R0|42": {"item": "CARD_TEST_P3E", "record": "R0w"}}
        stats = {"cells": cells, "deltas_vs_own_base": {"v15_sft|own|R0|42": {"m3": {"mean": SENTINEL}}},
                 "cross_generator": {"own|R1|42": {"delta": {"v15_sft": {}, "v15_base": {}}},
                                     "own|R0|42": {"delta": {"v15_sft": {}, "v15_base": {}}}},
                 "card_effect": {"v15_base|R0|42": {}}, "replication": {"v15_sft|own|R0": {}}}
        self.t.xgen_item("MATRIX_core", stats)
        rep = self.run_audit()
        s = rep["stats_items"]["MATRIX_core"]
        st = {(f["status"], f.get("what"), f.get("key")) for f in s["findings"]}
        self.assertIn(("FAMILY_UNMATCHED", None, None), st)            # SFT R0 u200 vs R1 u100 side by side
        self.assertIn(("UNMATCHED_DESCRIPTIVE", "cross_generator", "own|R1|42"), st)
        self.assertNotIn(("UNMATCHED_DESCRIPTIVE", "cross_generator", "own|R0|42"), st)
        self.assertFalse(any(f.get("what") == "card_effect" for f in s["findings"]))     # both u200
        self.assertEqual(s["verdict"], "UNMATCHED_UPDATE")
        card = self.pair(rep, "card_p3e", "R0", "R1")             # R1w expected by the YAML, absent
        self.assertEqual(card["status"], "PARTNER_MISSING")

    def test_card_effect_any_number_of_cards(self):
        """A card / lane added later (any name) enters the card-effect check; no card names are assumed."""
        self.t.test_item("P3E_TEST_R0_s42", {"R0e_ema_u200": ck_meta(200)}, index_file="p3e_test_index.json",
                         index_extra={"final": 200})
        w = {"spec": "p3e:P3E_R0_s42_S5:ema_u200", "kind": "p3e", "round": 200, "item": "P3E_R0_s42_S5", "arm": "R0",
             "pick": "ema_u200"}
        self.t.test_item("CARD_TEST_P3E", {"R0w": w}, yaml_body={"baselines": {"R0w": w["spec"]}})
        w4 = dict(w, spec="p3e:P3E_R0_s42_S5:ema_u100", round=100, pick="ema_u100")
        self.t.test_item("CARD_TEST_P3E_LANE4", {"R0x": w4}, yaml_body={"baselines": {"R0x": w4["spec"]}})
        cells = {"v15_base|own|R0|42": {"item": "P3E_TEST_R0_s42", "record": "R0e_ema_u200"},
                 "v15_base|cardB|R0|42": {"item": "CARD_TEST_P3E", "record": "R0w"},
                 "v15_base|cardC|R0|42": {"item": "CARD_TEST_P3E_LANE4", "record": "R0x"}}
        self.t.xgen_item("MATRIX_cards", {"cells": cells, "card_effect": {"v15_base|R0|42": {}}})
        rep = self.run_audit()
        f = [x for x in rep["stats_items"]["MATRIX_cards"]["findings"] if x.get("what") == "card_effect"]
        self.assertEqual(len(f), 1, f)
        self.assertEqual(f[0]["status"], "UNMATCHED_DESCRIPTIVE")
        self.assertEqual(f[0]["updates"], {"own": 200, "cardB": 200, "cardC": 100})
        self.assertEqual(A.item_family("CARD_TEST_P3E_LANE4")[0], "card_p3e_lane4")


class TestReadOnlyAndHygiene(Base):
    def test_read_only_and_no_metric_values(self):
        self.sft_base()
        self.sft_arm("R0", 200)
        self.sft_arm("R1", 100, final=100)
        self.t.stats_item("SFT_STATS_CORE", "p3_test_stats", {"R1e_s42__vs__R0e_s42": True, "R0e_s42__vs__S0": True},
                          ["S0", "R0e_s42", "R0r_s42", "R1e_s42", "R1r_s42"], yaml_body=SFT_CORE)
        before = tree_digest(self.t.root)
        out = Path(self._td.name) / "out"
        rc = A.main(["--root", str(self.t.root), "--experiments", str(self.t.exp), "--out", str(out)])
        self.assertEqual(rc, 0)
        self.assertEqual(tree_digest(self.t.root), before)
        text = (out / "PAIRING_AUDIT.json").read_text(encoding="utf-8") + (out / "PAIRING_AUDIT.md").read_text("utf-8")
        self.assertNotIn(str(SENTINEL), text)
        self.assertNotIn("0.1234", text)
        rep = json.loads((out / "PAIRING_AUDIT.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["verdict"], "UNMATCHED_UPDATE")
        self.assertEqual(A.main(["--root", str(self.t.root), "--out", str(self.t.root / "ext" / "x")]), 2)
        self.assertFalse((self.t.root / "ext" / "x").exists())

    def test_deterministic_digest(self):
        self.sft_base()
        self.sft_arm("R0", 200)
        a, b = self.run_audit(), self.run_audit()
        self.assertEqual(a["inputs"]["sha256"], b["inputs"]["sha256"])
        self.assertEqual(json.dumps(a["pairs"], sort_keys=True), json.dumps(b["pairs"], sort_keys=True))


if __name__ == "__main__":
    unittest.main()
