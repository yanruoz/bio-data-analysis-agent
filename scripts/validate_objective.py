"""Validate outputs/<dataset>/objective.json.

Schema:
{
  "objective_text": "<the user's objective, verbatim>",
  "interpretation": "<what the user needs to learn, in plain words>",
  "questions": [{"id": "q1", "text": "...", "kind": <KIND>, "groupings": ["label:...", ...]}],
  "primary_question": "q1",
  "out_of_scope": ["..."],
  "success_criteria": ["<how a reader will know each question was answered>"]
}
KIND: variation_sources | label_reliability | label_learnability | leakage |
      condition_effect | modality_agreement | population_structure | other

Usage: venv/bin/python scripts/validate_objective.py --dataset <d> --objective "<text>"
       -> outputs/<d>/objective_validation.json ; exit 1 on failure
"""
import argparse
import json
import re
import sys
from pathlib import Path

from evidence import check_reason

REPO = Path(__file__).resolve().parent.parent
KINDS = {"variation_sources", "label_reliability", "label_learnability", "leakage", "condition_effect",
         "modality_agreement", "population_structure", "other"}


def _norm(t):
    return re.sub(r"\s+", " ", (t or "").strip()).lower()


def validate(profile, doc, objective=None):
    errors = []
    if objective is not None and _norm(doc.get("objective_text")) != _norm(objective):
        errors.append("objective_text must be the user's objective verbatim")
    check_reason(doc.get("interpretation"), "interpretation", errors)
    qs = doc.get("questions") or []
    if not qs:
        errors.append("questions: at least one question is required")
    if len(qs) > 6:
        errors.append("questions: at most 6 (a report answers a few questions well)")
    ids = set()
    known = set(profile.get("groupings", {}))
    for i, q in enumerate(qs):
        w = f"questions[{i}]"
        if not re.fullmatch(r"q[0-9]+", str(q.get("id", ""))):
            errors.append(f"{w}: id must look like q1, q2, ...")
        if q.get("id") in ids:
            errors.append(f"{w}: duplicate id")
        ids.add(q.get("id"))
        if q.get("kind") not in KINDS:
            errors.append(f"{w}: kind must be one of {sorted(KINDS)}")
        if not isinstance(q.get("text"), str) or len(q["text"]) < 15:
            errors.append(f"{w}: text must state the question")
        for g in q.get("groupings", []):
            if g not in known:
                errors.append(f"{w}: grouping {g!r} is not in profile.json groupings {sorted(known)}")
        if q.get("kind") == "condition_effect" and "design" not in profile:
            errors.append(f"{w}: condition_effect needs a declared or detected experimental design (profile has none)")
        if q.get("kind") == "modality_agreement" and profile["multimodal"]["n_modalities"] < 2:
            errors.append(f"{w}: modality_agreement needs at least two modalities")
    if doc.get("primary_question") not in ids:
        errors.append("primary_question must be one of the question ids")
    if not doc.get("success_criteria"):
        errors.append("success_criteria: at least one is required")
    return {"passed": not errors, "errors": errors}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--objective", required=True)
    a = ap.parse_args()
    out = REPO / "outputs" / a.dataset
    profile = json.loads((out / "profile.json").read_text())
    try:
        doc = json.loads((out / "objective.json").read_text())
        res = validate(profile, doc, a.objective)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        res = {"passed": False, "errors": [f"cannot read objective.json: {e}"]}
    (out / "objective_validation.json").write_text(json.dumps(res, indent=2) + "\n")
    print("PASSED" if res["passed"] else "FAILED")
    for e in res["errors"]:
        print(" -", e)
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
