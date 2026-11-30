# bio-data-analysis-agent

BIOS 774 Project 4: an agent that inspects a biomedical dataset, identifies its
analytical challenges, plans and runs an analysis, evaluates the results, and
writes a report.

## Run

```bash
python3 scripts/fetch_data.py --dataset papalexi_eccite   # downloads and md5-checks the data (rocov2 likewise)

./run.sh rocov2 "Before we train a classifier on this radiology image–caption collection, audit it: what are the main sources of variation, which labels are reliable and learnable from the images, and where would a naive model be misled?" --report-number 1

./run.sh papalexi_eccite "Find which CRISPR perturbations change the transcriptome and surface proteins relative to non-targeting controls, separating perturbation effects from replicate and cell-cycle variation." --report-number 2
```

Robustness check (profile, challenges and plan only, no tools run):

```bash
./run.sh pbmc_multiome "Identify cell populations and check whether RNA and ATAC agree on them." --until-plan
```

Outputs: `outputs/<dataset>/` (profile, challenges, plan, results, metrics,
figures) and `reports/<dataset>/generated_report_<N>/`, whose `INDEX.md` maps the
five required outputs (analysis plan, quantitative evaluation, visualizations,
methods summary, report).

Design report: `docs/report.pdf` (source `docs/report.tex`); talk outline:
`docs/slides_outline.md`. `bin/package_submission.sh` rebuilds both report
folders, compiles the design report, checks the page limits and writes
`dist/bio-data-analysis-agent.zip` from the committed tree.

Requirements: Claude Code (`claude`) logged in, Python 3.11+. `run.sh` creates
`venv/` from `requirements.txt`.
