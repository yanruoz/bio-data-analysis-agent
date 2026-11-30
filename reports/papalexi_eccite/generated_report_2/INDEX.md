# generated_report_2: papalexi_eccite

Objective: Find which CRISPR perturbations change the transcriptome and surface proteins relative to non-targeting controls, separating perturbation effects from replicate and cell-cycle variation.

| Required output | File(s) in this folder |
|---|---|
| Analysis plan | `analysis_plan.md` (questions, challenges, every step with its reason, tools not used); `metrics/plan.json`, `metrics/challenges.json` |
| Quantitative evaluation | `evaluation.csv` (every metric with its baseline, 3 significant figures); `metrics/summary.json` (full precision); `metrics/results/<step>.json` |
| Visualizations | `figures/` (all figures; the report uses the ones listed below) |
| Methods summary | `methods_summary.md` (tool, source, inputs, parameters and outcome per step) |
| Report | `report.pdf` (built from `findings.md`); critic review in `metrics/critique.json` and `metrics/critique_response.json` |

Figures in the report:
  - `figures/de_rna__n_de.png`: Five perturbations have hundreds to thousands of replicate-level DE genes; 18 have none.
  - `figures/de_protein__log2fc_heatmap.png`: PD-L1 and PD-L2 loss concentrates in the interferon-gamma pathway knockouts, with an on-target PD-L2 loss after PDCD1LG2 knockout.
  - `figures/var_rna__variation.png`: Perturbation, cell cycle and replicate explain similar shares of RNA variance, all far above permutation.
  - `figures/cpca_rna__cpca.png`: After removing variation shared with controls, cells of the strongest knockouts split into a separated group and a group that overlaps controls.
