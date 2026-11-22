"""Adapter to the Project 3 representation-learning agent, treated as a
command-line tool with JSON in and out.

Until scripts/sync_p3.sh has copied a pinned P3 commit into tools/p3/, the
adapter only reports what is cached ("fallback_frozen_cache" or
"unavailable"). After the sync it runs P3's own scripts inside tools/p3/
(never inside the P3 folder itself) and reads their JSON outputs.

CLI (JSON in, JSON out):
    venv/bin/python scripts/tools/p3_adapter.py --request req.json --out result.json
    request: {"dataset": ..., "action": "embeddings", "encoder": ...}
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
P3 = REPO / "tools" / "p3"
sys.path.insert(0, str(REPO / "scripts"))
import loaders  # noqa: E402


def p3_available():
    return (P3 / "scripts" / "extract_embeddings.py").is_file()


def p3_commit():
    f = P3 / "P3_COMMIT"
    return f.read_text().strip() if f.is_file() else None


def ensure_embeddings(dataset, encoder):
    """Make sure cache/<dataset>/<encoder>/ exists. Returns a status string."""
    caches = loaders.list_embedding_caches(dataset)
    if encoder in caches:
        return "cached" + (f" (P3 {p3_commit()[:7]})" if p3_commit() else " (fallback_frozen_cache: P3 not synced)")
    if not p3_available():
        return "unavailable: no cache and tools/p3 not synced"
    cmd = [sys.executable, "scripts/extract_embeddings.py", "--dataset", dataset, "--encoder", encoder,
           "--data-root", str(REPO / "data"), "--cache-root", str(REPO / "cache"), "--if-missing"]
    r = subprocess.run(cmd, cwd=P3, capture_output=True, text=True)
    if r.returncode != 0:
        return f"failed: {r.stderr.strip()[-300:]}"
    return f"extracted by P3 {p3_commit() or ''}".strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    req = json.loads(Path(a.request).read_text())
    if req.get("action") == "embeddings":
        res = {"status": ensure_embeddings(req["dataset"], req["encoder"]),
               "caches": list(loaders.list_embedding_caches(req["dataset"]))}
    else:
        res = {"status": "unsupported action", "p3_available": p3_available()}
    res["p3_commit"] = p3_commit()
    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
