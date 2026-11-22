"""Execute a validated plan: one process per step (scripts/run_tool.py), in
plan order. A failed step is recorded and its dependants are skipped; the
other steps still run, so one failure never stops the report.

Refuses to run unless objective, challenges and plan validations passed and
plan_validation.json is newer than plan.json.

Writes outputs/<d>/run_log.json and outputs/<d>/metrics/summary.json (every
metric with its baseline, keyed '<step>.<metric>').

Usage: venv/bin/python scripts/run_plan.py --dataset <d> [--only <step> ...]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable


def _refs(obj):
    if isinstance(obj, str):
        return [obj.split(":", 1)[1]] if obj.startswith("step:") else []
    if isinstance(obj, list):
        return [r for x in obj for r in _refs(x)]
    if isinstance(obj, dict):
        return [r for x in obj.values() for r in _refs(x)]
    return []


def check_gates(out):
    probs = []
    for name in ("objective_validation", "challenges_validation", "plan_validation"):
        f = out / f"{name}.json"
        if not f.exists() or not json.loads(f.read_text()).get("passed"):
            probs.append(f"{name}.json missing or not passed")
    pv, pj = out / "plan_validation.json", out / "plan.json"
    if pv.exists() and pj.exists() and pv.stat().st_mtime < pj.stat().st_mtime:
        probs.append("plan.json changed after validation; re-run validate_plan.py")
    return probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    out = REPO / "outputs" / a.dataset
    probs = check_gates(out)
    if probs:
        sys.exit("REFUSED: " + "; ".join(probs))
    plan = json.loads((out / "plan.json").read_text())
    (out / "requests").mkdir(exist_ok=True)
    log = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}
    status, previous = {}, {}
    if a.only:
        # steps not being re-run keep the status of their own saved result
        for st in plan["steps"]:
            rs = out / "results" / f"{st['id']}.json"
            if rs.exists():
                status[st["id"]] = json.loads(rs.read_text()).get("status")
        if (out / "run_log.json").exists():
            previous = {s["id"]: s for s in json.loads((out / "run_log.json").read_text())["steps"]}
    for st in plan["steps"]:
        sid = st["id"]
        if a.only and sid not in a.only:
            continue
        deps = sorted(set(_refs(st.get("inputs", {})) + _refs(st.get("params", {}))))
        bad = [d for d in deps if status.get(d) != "ok"]
        if bad:
            status[sid] = "skipped"
            log["steps"].append({"id": sid, "tool": st["tool"], "status": "skipped", "reason": f"dependency failed or missing: {bad}"})
            print(f"[skipped] {sid}: dependency {bad}")
            continue
        req = {"dataset": a.dataset, "step_id": sid, "tool": st["tool"], "inputs": st.get("inputs", {}),
               "params": st.get("params", {}), "seed": plan.get("seed", 0)}
        rq = out / "requests" / f"{sid}.json"
        rq.write_text(json.dumps(req, indent=2))
        rs = out / "results" / f"{sid}.json"
        t0 = time.time()
        p = subprocess.run([PY, str(REPO / "scripts" / "run_tool.py"), "--request", str(rq), "--out", str(rs)],
                           capture_output=True, text=True)
        print(p.stdout.strip() or p.stderr.strip()[-400:], flush=True)
        res = json.loads(rs.read_text()) if rs.exists() else {"status": "error", "error": p.stderr[-800:]}
        status[sid] = res["status"]
        log["steps"].append({"id": sid, "tool": st["tool"], "status": res["status"], "runtime_s": round(time.time() - t0, 1),
                             "summary": res.get("summary"), "error": res.get("error")})
    if a.only:
        rerun = {s["id"]: s for s in log["steps"]}
        log["steps"] = [rerun.get(st["id"]) or previous.get(st["id"]) for st in plan["steps"]
                        if st["id"] in rerun or st["id"] in previous]
    log["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "run_log.json").write_text(json.dumps(log, indent=2) + "\n")
    summary = {}
    for st in plan["steps"]:
        rs = out / "results" / f"{st['id']}.json"
        if not rs.exists():
            continue
        res = json.loads(rs.read_text())
        if res.get("status") != "ok":
            continue
        for k, m in res.get("metrics", {}).items():
            entry = {"step": st["id"], "tool": st["tool"]} | m
            if m.get("baseline") is not None and m.get("value") is not None:
                entry["exceeds_baseline"] = m["value"] > m["baseline"]
            summary[f"{st['id']}.{k}"] = entry
    (out / "metrics").mkdir(exist_ok=True)
    (out / "metrics" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    n_ok = sum(1 for s in log["steps"] if s["status"] == "ok")
    print(f"done: {n_ok}/{len(log['steps'])} steps ok; {len(summary)} metrics in metrics/summary.json")


if __name__ == "__main__":
    main()
