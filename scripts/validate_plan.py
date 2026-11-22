"""Validate outputs/<dataset>/plan.json against the tool menu, profile.json,
objective.json and challenges.json.

Schema:
{
  "seed": 0,
  "steps": [
    {"id": "<snake_case>", "tool": "<menu tool>", "inputs": {...}, "params": {...},
     "addresses": ["<challenge id from challenges.json>", ...],
     "answers": ["<question id from objective.json>", ...],
     "evidence": [{"path": [...], "value": ...}],
     "reason": "<why this tool, with these settings, for this data>"}
  ],
  "deferred": [{"challenge": "<id>", "reason": "..."}],
  "not_used": [{"tool": "<menu tool>", "reason": "..."}]
}

Checks:
- tools exist and are available; inputs match the tool's input kinds; step refs
  point to EARLIER steps of the right role (visualization-only output never
  feeds another step); groupings exist; encoders are cached for the modality;
- every step addresses a listed challenge or answers a question, cites
  evidence that resolves in profile.json, and gives a specific reason;
- every high-severity challenge is addressed by a step or deferred with a
  reason; every question is answered by at least one step that is not
  visualization-only;
- differential testing with replicates in the data must be pseudobulk
  (pseudoreplication guard);
- at most 20 steps.

Usage: venv/bin/python scripts/validate_plan.py --dataset <d>
       -> outputs/<d>/plan_validation.json ; exit 1 on failure
"""
import argparse
import json
import re
import sys
from pathlib import Path

from evidence import check_evidence, check_reason
from tool_menu import MATRIX_KINDS, MENU, UNSTRUCTURED_KINDS

REPO = Path(__file__).resolve().parent.parent
MAX_STEPS = 20
GROUPING_PREFIXES = ("label:", "design:", "batch:", "meta:", "qc:")


def _replicate_groupings(profile):
    return [g for g, s in profile.get("groupings", {}).items()
            if s["role"] in ("batch", "batch_candidate") and s.get("n_groups", 0) >= 2]


def validate(profile, objective, challenges, plan):
    errors, warnings = [], []
    steps = plan.get("steps") or []
    if not steps:
        errors.append("steps: at least one step is required")
    if len(steps) > MAX_STEPS:
        errors.append(f"steps: at most {MAX_STEPS}")
    listed = {c["id"]: c for c in challenges.get("challenges", [])}
    qids = {q["id"] for q in objective.get("questions", [])}
    groupings = set(profile.get("groupings", {}))
    mods = profile["modalities"]
    seen = {}  # step id -> tool
    for i, st in enumerate(steps):
        sid, tool = st.get("id", ""), st.get("tool")
        w = f"steps[{i}] ({sid})"
        if not re.fullmatch(r"[a-z][a-z0-9_]{1,40}", sid):
            errors.append(f"{w}: id must be snake_case")
        if sid in seen:
            errors.append(f"{w}: duplicate id")
        spec = MENU.get(tool)
        if spec is None:
            errors.append(f"{w}: unknown tool {tool!r}; menu: {sorted(MENU)}")
            seen[sid] = tool
            continue
        if not spec["available"]:
            errors.append(f"{w}: tool {tool!r} is not available yet")
        inputs, params = st.get("inputs", {}), st.get("params", {})

        def ref_ok(ref, roles, where):
            if not (isinstance(ref, str) and ref.startswith("step:")):
                errors.append(f"{where}: expected 'step:<id>', got {ref!r}")
                return
            r = ref.split(":", 1)[1]
            if r not in seen:
                errors.append(f"{where}: {ref} is not an earlier step")
            elif MENU.get(seen[r], {}).get("role") not in roles:
                errors.append(f"{where}: {ref} comes from {seen[r]!r} (role {MENU.get(seen[r], {}).get('role')}), "
                              f"but this input needs role {sorted(roles)}")

        def grouping_ok(g, where):
            if isinstance(g, str) and g.startswith("step:") and g.endswith("_phase") and seen.get(g[5:-6]) == "cell_cycle":
                return  # phase grouping saved by a cell_cycle step
            if isinstance(g, str) and g.startswith("step:"):
                ref_ok(g, {"grouping"}, where)
            elif g not in groupings and g != "split" and not str(g).startswith("qc:"):
                errors.append(f"{where}: grouping {g!r} not in profile groupings {sorted(groupings)}")

        for name, kind in spec["inputs"].items():
            v = inputs.get(name)
            where = f"{w}.inputs.{name}"
            if v is None:
                errors.append(f"{where}: required")
            elif kind == "modality_matrix" and (v not in mods or mods[v]["kind"] not in MATRIX_KINDS):
                errors.append(f"{where}: needs a counts/continuous modality, got {v!r}")
            elif kind == "modality_unstructured" and (v not in mods or mods[v]["kind"] not in UNSTRUCTURED_KINDS):
                errors.append(f"{where}: needs an image/text modality, got {v!r}")
            elif kind == "rep":
                ref_ok(v, {"representation"}, where)
            elif kind == "reps":
                if not isinstance(v, list) or len(v) < spec.get("min_reps", 1):
                    errors.append(f"{where}: needs a list of at least {spec.get('min_reps', 1)} refs")
                else:
                    for r in v:
                        ref_ok(r, {"representation"}, where)
            elif kind == "grouping":
                grouping_ok(v, where)
        for g in (params.get("groupings", []) + params.get("compare_to", []) + params.get("labels", [])
                  + params.get("nuisance_groupings", []) + ([params["replicate"]] if params.get("replicate") else [])):
            grouping_ok(g, f"{w}.params")
        if params.get("replicate") and profile.get("groupings", {}).get(params["replicate"], {}).get("role") not in ("batch", "batch_candidate"):
            errors.append(f"{w}.params.replicate: {params['replicate']!r} is not a batch/replicate grouping")
        if tool in ("de", "effect_size", "cpca"):
            cg = profile.get("groupings", {}).get(inputs.get("condition"), {})
            if params.get("control") is None:
                errors.append(f"{w}.params.control: the reference level is required")
            elif cg and not cg.get("counts_truncated") and params["control"] not in cg.get("counts", {}):
                errors.append(f"{w}.params.control: {params['control']!r} is not a level of {inputs.get('condition')}")
        for c in params.get("covariates", []) + params.get("regress_out", []) + params.get("background_covariates", []):
            if str(c).startswith("step:"):
                ref_ok(c, {"representation"}, f"{w}.params")
            elif not str(c).startswith("qc:"):
                errors.append(f"{w}.params: covariate {c!r} must be 'qc:<modality>:<col>' or 'step:<id>'")
        for g in params.get("color_by", []):
            if not str(g).startswith("qc:"):
                grouping_ok(g, f"{w}.params.color_by")
        if tool == "encode":
            enc = params.get("encoder")
            cached = mods.get(inputs.get("modality"), {}).get("cached_encoders", [])
            if enc not in cached:
                errors.append(f"{w}: encoder {enc!r} is not cached for this modality; cached: {cached}")
        if tool == "pca" and not (2 <= int(params.get("n_components", 30)) <= 100):
            errors.append(f"{w}: n_components must be between 2 and 100")
        if tool == "de":
            reps = _replicate_groupings(profile)
            if reps and not params.get("replicate"):
                errors.append(f"{w}: the data has replicate/batch groupings {reps}; differential tests must be "
                              "pseudobulk across replicates (set params.replicate). Per-cell tests would treat cells "
                              "as independent replicates (pseudoreplication).")
        addr = st.get("addresses", [])
        ans = st.get("answers", [])
        if not addr and not ans:
            errors.append(f"{w}: must address a challenge or answer a question")
        for a in addr:
            if a not in listed:
                errors.append(f"{w}: addresses {a!r}, which is not listed in challenges.json")
        for q in ans:
            if q not in qids:
                errors.append(f"{w}: answers {q!r}, which is not a question in objective.json")
        check_evidence(profile, st.get("evidence"), w, errors)
        check_reason(st.get("reason"), f"{w}.reason", errors)
        seen[sid] = tool
    covered = {a for st in steps for a in st.get("addresses", [])}
    deferred = {}
    for i, d in enumerate(plan.get("deferred", [])):
        deferred[d.get("challenge")] = d
        check_reason(d.get("reason"), f"deferred[{i}].reason", errors)
        if d.get("challenge") not in listed:
            errors.append(f"deferred[{i}]: {d.get('challenge')!r} is not listed in challenges.json")
    for cid, c in listed.items():
        if c.get("severity") == "high" and cid not in covered and cid not in deferred:
            errors.append(f"high-severity challenge {cid!r} is neither addressed by a step nor deferred with a reason")
        elif cid not in covered and cid not in deferred:
            warnings.append(f"challenge {cid!r} ({c.get('severity')}) is not addressed or deferred")
    for q in qids:
        answering = [st for st in steps if q in st.get("answers", [])]
        if not answering:
            errors.append(f"question {q!r} is not answered by any step")
        elif all(MENU.get(st.get("tool"), {}).get("role") == "visualization_only" for st in answering):
            errors.append(f"question {q!r} is answered only by visualization-only steps; add a quantitative step")
    for i, n in enumerate(plan.get("not_used", [])):
        if n.get("tool") not in MENU:
            errors.append(f"not_used[{i}]: unknown tool {n.get('tool')!r}")
        check_reason(n.get("reason"), f"not_used[{i}].reason", errors)
    return {"passed": not errors, "errors": errors, "warnings": warnings, "n_steps": len(steps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    out = REPO / "outputs" / a.dataset
    try:
        docs = {n: json.loads((out / f"{n}.json").read_text()) for n in ("profile", "objective", "challenges", "plan")}
        res = validate(docs["profile"], docs["objective"], docs["challenges"], docs["plan"])
    except (FileNotFoundError, json.JSONDecodeError) as e:
        res = {"passed": False, "errors": [f"cannot read inputs: {e}"], "warnings": []}
    (out / "plan_validation.json").write_text(json.dumps(res, indent=2) + "\n")
    print("PASSED" if res["passed"] else "FAILED")
    for e in res["errors"]:
        print(" -", e)
    for wn in res.get("warnings", []):
        print(" ~", wn)
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
