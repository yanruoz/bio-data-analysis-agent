# generated_report_2: papalexi_eccite

Objective: Find which CRISPR perturbations change the transcriptome and surface proteins relative to non-targeting controls, separating perturbation effects from replicate and cell-cycle variation.

| Required output | File(s) in this folder |
|---|---|
| Analysis plan | `analysis_plan.md` (questions, challenges, every step with its reason, tools not used); `metrics/plan.json`, `metrics/challenges.json` |
| Quantitative evaluation | `metrics/summary.json` (every metric with its baseline); `metrics/results/<step>.json` |
| Visualizations | `figures/` (all figures; the report uses the ones listed below) |
| Methods summary | `methods_summary.md` (tool, source, inputs, parameters and outcome per step) |
| Report | `report.pdf` (built from `findings.md`); critic review in `metrics/critique.json` and `metrics/critique_response.json` |

Figures in the report:
  - `figures/es_rna__edist.png`: Five IFN-gamma pathway and SMAD4 knockouts stand far above the control-versus-control line in RNA; most other perturbations sit at it.
  - `figures/de_prot__log2fc_heatmap.png`: PDL1 and PDL2 fall after loss of JAK2, IFNGR2, STAT1 and IRF1, while CD86 and PDCD1LG2 knockouts lower mainly their own protein.
  - `figures/var_rna__variation.png`: Perturbation, cell cycle and replicate explain comparable shares of RNA variation, all far above permutation.
  - `figures/cpca_rna__cpca.png`: Once variation shared with controls is removed, STAT1, JAK2 and IFNGR2 cells separate from controls along the first contrastive component.
