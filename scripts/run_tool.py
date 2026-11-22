"""Run one plan step: request JSON in, result JSON out.

    venv/bin/python scripts/run_tool.py --request outputs/<d>/requests/<step>.json --out outputs/<d>/results/<step>.json

request: {"dataset", "step_id", "tool", "inputs", "params", "seed"}
result:  {"status": "ok"|"error", "step_id", "tool", "summary", "metrics", "figures",
          "rep"?, "grouping"?, "details", "runtime_s", "error"?}
"""
import argparse
import importlib
import json
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tool_menu import MENU  # noqa: E402
from tools import common  # noqa: E402

MODULES = {"umap": "umap_viz"}


def execute(req):
    t0 = time.time()
    base = {"step_id": req["step_id"], "tool": req["tool"]}
    try:
        if req["tool"] not in MENU or not MENU[req["tool"]]["available"]:
            raise ValueError(f"tool {req['tool']!r} is not available")
        mod = importlib.import_module(f"tools.{MODULES.get(req['tool'], req['tool'])}")
        ctx = common.Context(req["dataset"], req["step_id"], req.get("seed", 0))
        res = mod.run(ctx, req.get("inputs", {}), req.get("params", {}))
        return {"status": "ok"} | base | res | {"runtime_s": round(time.time() - t0, 1)}
    except Exception as e:
        return {"status": "error"} | base | {"error": f"{type(e).__name__}: {e}",
                                            "traceback": traceback.format_exc()[-2000:],
                                            "runtime_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = execute(json.loads(Path(a.request).read_text()))
    common.write_json(a.out, res)
    print(f"[{res['status']}] {res['step_id']} ({res['tool']}): {res.get('summary') or res.get('error')}")
    sys.exit(0 if res["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
