"""Plan validator rules and report.py refusals (page cap, untraced numbers,
figure limit), on small hand-made inputs. No real dataset needed.

Run from the repo root:  venv/bin/python -m unittest discover -s tests -v
"""
import copy
import json
import shutil
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import report  # noqa: E402
from tool_menu import MENU  # noqa: E402
from validate_plan import validate  # noqa: E402

PROFILE = {
    "modalities": {"rna": {"kind": "counts", "n_features": 2000},
                   "image": {"kind": "image", "cached_encoders": ["enc_a"]}},
    "groupings": {"label:cell": {"role": "label", "n_groups": 5},
                  "batch:rep": {"role": "batch", "n_groups": 3},
                  "design:condition": {"role": "condition", "n_groups": 4}},
    "multimodal": {"n_modalities": 2},
    "n_samples": 1000,
}
OBJECTIVE = {"questions": [{"id": "q1", "kind": "variation_sources", "text": "What drives variation here?"}]}
CHALLENGES = {"challenges": [{"id": "batch_effect", "severity": "high"}, {"id": "sparse_counts", "severity": "medium"},
                              {"id": "high_dimensional", "severity": "medium"}]}
REASON = "Specific reason tied to this dataset's profile values and the question being asked."
EV = [{"path": ["modalities", "rna", "n_features"], "value": 2000}]


def step(sid, tool, inputs, params=None, addresses=(), answers=()):
    return {"id": sid, "tool": tool, "inputs": inputs, "params": params or {}, "addresses": list(addresses),
            "answers": list(answers), "evidence": EV, "reason": REASON}


GOOD = {"steps": [
    step("prep", "preprocess", {"modality": "rna"}, addresses=["sparse_counts"]),
    step("pca1", "pca", {"rep": "step:prep"}, {"n_components": 30}, addresses=["high_dimensional"]),
    step("um", "umap", {"rep": "step:pca1"}, {"color_by": ["batch:rep"]}, answers=["q1"]),
    step("var", "variation", {"rep": "step:pca1"}, {"groupings": ["batch:rep", "label:cell"]},
         addresses=["batch_effect"], answers=["q1"]),
]}


class TestPlanValidator(unittest.TestCase):
    def errs(self, plan):
        return " | ".join(validate(PROFILE, OBJECTIVE, CHALLENGES, plan)["errors"])

    def test_good_plan_passes(self):
        res = validate(PROFILE, OBJECTIVE, CHALLENGES, GOOD)
        self.assertTrue(res["passed"], res["errors"])

    def test_visualization_cannot_feed_later_step(self):
        p = copy.deepcopy(GOOD)
        p["steps"][3]["inputs"]["rep"] = "step:um"
        self.assertIn("visualization_only", self.errs(p))

    def test_forward_reference_rejected(self):
        p = copy.deepcopy(GOOD)
        p["steps"][1]["inputs"]["rep"] = "step:var"
        self.assertIn("not an earlier step", self.errs(p))

    def test_high_challenge_must_be_covered(self):
        p = copy.deepcopy(GOOD)
        p["steps"][3]["addresses"] = []
        self.assertIn("high-severity challenge 'batch_effect'", self.errs(p))
        p["deferred"] = [{"challenge": "batch_effect", "reason": REASON}]
        self.assertNotIn("batch_effect", self.errs(p))

    def test_question_needs_quantitative_step(self):
        p = copy.deepcopy(GOOD)
        p["steps"][3]["answers"] = []
        self.assertIn("only by visualization-only steps", self.errs(p))

    def test_unknown_grouping_and_uncached_encoder(self):
        p = copy.deepcopy(GOOD)
        p["steps"][3]["params"]["groupings"] = ["label:nope"]
        p["steps"].append(step("enc", "encode", {"modality": "image"}, {"encoder": "enc_b"}, answers=["q1"]))
        e = self.errs(p)
        self.assertIn("label:nope", e)
        self.assertIn("not cached", e)

    def test_placeholder_reason_rejected(self):
        p = copy.deepcopy(GOOD)
        p["steps"][1]["reason"] = "PCA is the standard choice for this kind of high-dimensional data."
        self.assertIn("placeholder", self.errs(p))

    def test_de_with_replicates_must_be_pseudobulk(self):
        p = copy.deepcopy(GOOD)
        saved = MENU["de"]["available"]
        MENU["de"]["available"] = True
        try:
            p["steps"].append(step("de1", "de", {"modality": "rna", "condition": "design:condition"},
                                   {"control": "ctrl"}, answers=["q1"]))
            self.assertIn("pseudoreplication", self.errs(p))
            p["steps"][-1]["params"]["replicate"] = "batch:rep"
            self.assertNotIn("pseudoreplication", self.errs(p))
        finally:
            MENU["de"]["available"] = saved


class TestReportRefusals(unittest.TestCase):
    NAME = "_test_report_tmp"

    def setUp(self):
        self.out = REPO / "outputs" / self.NAME
        shutil.rmtree(self.out, ignore_errors=True)
        (self.out / "figures").mkdir(parents=True)
        (self.out / "results").mkdir()
        (self.out / "metrics").mkdir()
        for n, d in (("objective", {"objective_text": "audit"}), ("challenges", {"challenges": []}),
                     ("plan", {"steps": [{"id": "de_prot", "tool": "de", "inputs": {"modality": "protein"}}]}),
                     ("profile", {"x": 0.4516})):
            (self.out / f"{n}.json").write_text(json.dumps(d))
        (self.out / "metrics" / "summary.json").write_text(json.dumps({"a.m": {"value": 0.9593, "baseline": 0.1658}}))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4, 2.5)); ax.plot([0, 1]); fig.savefig(self.out / "figures" / "f.png"); plt.close(fig)

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)
        shutil.rmtree(REPO / "reports" / self.NAME, ignore_errors=True)

    def findings(self, results="Result 0.959 vs 0.166.\nFIGURE: figures/f.png | Takeaway.", extra="", limitations="Text."):
        secs = {s: "Text." for s in report.SECTIONS}
        secs["Results"] = results
        secs["Summary"] = "Summary with 0.452." + extra
        secs["Limitations"] = limitations
        (self.out / "findings.md").write_text("\n\n".join(f"## {k}\n{v}" for k, v in secs.items()))

    def test_builds_small_report(self):
        self.findings()
        n = report.build(self.NAME, 1)
        self.assertLessEqual(n, report.MAX_PAGES)
        self.assertTrue((REPO / "reports" / self.NAME / "generated_report_1" / "report.pdf").exists())

    def test_index_and_readable_labels(self):
        self.findings()
        report.build(self.NAME, 1)
        idx = (REPO / "reports" / self.NAME / "generated_report_1" / "INDEX.md").read_text()
        for item in ("Analysis plan", "Quantitative evaluation", "Visualizations", "Methods summary", "Report"):
            self.assertIn(item, idx)
        plan = json.loads((self.out / "plan.json").read_text())
        self.assertEqual(report.readable_step(plan, plan["steps"][0]), "pseudobulk differential test (protein)")
        self.assertNotIn("...", report._fmt(["a" * 60, "b" * 60]))

    def test_refuses_more_than_three_significant_figures(self):
        self.findings(extra=" Exact 0.4516.")
        with self.assertRaises(SystemExit) as cm:
            report.build(self.NAME, 1)
        self.assertIn("0.4516", str(cm.exception))

    def test_refuses_step_ids_in_prose(self):
        self.findings(extra=" The de_prot step found it.")
        with self.assertRaises(SystemExit) as cm:
            report.build(self.NAME, 1)
        self.assertIn("de_prot", str(cm.exception))

    def test_refuses_repeated_limitation(self):
        b = "- Only three replicates are usable, so replicate-level power is low for small perturbations."
        self.findings(limitations=b + "\n" + b.replace("Only", "Just"))
        with self.assertRaises(SystemExit) as cm:
            report.build(self.NAME, 1)
        self.assertIn("stated twice", str(cm.exception))

    def test_critique_needs_response_per_finding(self):
        (self.out / "critique.json").write_text(json.dumps({"findings": [{"title": "t", "severity": "high"}]}))
        self.findings()
        with self.assertRaises(SystemExit) as cm:
            report.build(self.NAME, 1)
        self.assertIn("critique_response.json", str(cm.exception))
        (self.out / "critique_response.json").write_text(json.dumps([{"finding_title": "t", "severity": "high",
            "change": "No change: the step was right.", "effect_on_final": "None."}]))
        report.build(self.NAME, 1)

    def test_refuses_untraced_number(self):
        self.findings(extra=" A made-up 0.777.")
        with self.assertRaises(SystemExit) as cm:
            report.build(self.NAME, 1)
        self.assertIn("0.777", str(cm.exception))

    def test_refuses_more_than_four_figures(self):
        self.findings(results="\n".join("FIGURE: figures/f.png | t." for _ in range(5)))
        with self.assertRaises(SystemExit) as cm:
            report.build(self.NAME, 1)
        self.assertIn("at most 4", str(cm.exception))

    def test_page_cap_enforced(self):
        long = "\n\n".join("This paragraph repeats to make the report too long for the page cap. " * 12 for _ in range(90))
        self.findings(extra="\n\n" + long)
        with self.assertRaises(SystemExit) as cm:
            report.build(self.NAME, 1)
        self.assertIn("cap is 15", str(cm.exception))
        self.assertFalse((REPO / "reports" / self.NAME / "generated_report_1" / "report.pdf").exists())


if __name__ == "__main__":
    unittest.main()
