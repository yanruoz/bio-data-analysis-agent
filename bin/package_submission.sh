#!/usr/bin/env bash
# Package the submission after the final runs.
#
#   bin/package_submission.sh            # rebuild report folders, compile docs/report.pdf, check, zip
#
# 1. Rebuilds reports/<dataset>/generated_report_<N>/ from outputs/<dataset>/ with scripts/report.py
#    (deterministic: same findings.md and JSON files in, same folder out).
# 2. Compiles docs/report.tex -> docs/report.pdf (tectonic) and checks it is at most 4 pages.
# 3. Checks each report folder has the five required outputs listed in its INDEX.md.
# 4. Writes dist/bio-data-analysis-agent.zip with `git archive HEAD` (tracked files only, so data,
#    venv, cache and outputs are left out). Commit first; the script refuses a dirty tree.
set -euo pipefail
cd "$(dirname "$0")/.."
REPORTS=("rocov2:1" "papalexi_eccite:2")

for r in "${REPORTS[@]}"; do
  d="${r%%:*}"; n="${r##*:}"
  venv/bin/python scripts/report.py --dataset "$d" --report-number "$n"
  dest="reports/$d/generated_report_$n"
  for f in INDEX.md report.pdf analysis_plan.md methods_summary.md evaluation.csv metrics/summary.json \
           metrics/critique.json figures; do
    [[ -e "$dest/$f" ]] || { echo "ERROR: $dest/$f missing" >&2; exit 1; }
  done
done

if [[ -f docs/report.tex ]]; then
  # fixed timestamp, so an unchanged .tex gives a byte-identical PDF
  (cd docs && SOURCE_DATE_EPOCH=1796000000 tectonic -X compile report.tex >/dev/null)
  pages=$(pdfinfo docs/report.pdf | awk '/^Pages:/{print $2}')
  [[ $pages -le 4 ]] || { echo "ERROR: docs/report.pdf has $pages pages (max 4)" >&2; exit 1; }
  echo "docs/report.pdf: $pages pages"
fi

if [[ -n "$(git status --porcelain)" ]]; then
  echo "Rebuilt files differ from the last commit. Review, commit, then rerun to make the zip:" >&2
  git status --short >&2
  exit 1
fi
mkdir -p dist
git archive --format=zip -o dist/bio-data-analysis-agent.zip HEAD
echo "wrote dist/bio-data-analysis-agent.zip ($(git rev-parse --short HEAD))"
