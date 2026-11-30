# generated_report_1: rocov2

Objective: Before we train a classifier on this radiology image–caption collection, audit it: what are the main sources of variation, which labels are reliable and learnable from the images, and where would a naive model be misled?

| Required output | File(s) in this folder |
|---|---|
| Analysis plan | `analysis_plan.md` (questions, challenges, every step with its reason, tools not used); `metrics/plan.json`, `metrics/challenges.json` |
| Quantitative evaluation | `evaluation.csv` (every metric with its baseline, 3 significant figures); `metrics/summary.json` (full precision); `metrics/results/<step>.json` |
| Visualizations | `figures/` (all figures; the report uses the ones listed below) |
| Methods summary | `methods_summary.md` (tool, source, inputs, parameters and outcome per step) |
| Report | `report.pdf` (built from `findings.md`); critic review in `metrics/critique.json` and `metrics/critique_response.json` |

Figures in the report:
  - `figures/probe_modality__per_class_f1.png`: Modality is learnable from images under both encoders; angiography is the weakest class and PET's perfect scores rest on very few test images.
  - `figures/probe_body_region__per_class_f1.png`: Body region is learnable for chest and skull-and-jaw, but spine, pelvis and upper limb are hard, and breast is not estimable.
  - `figures/var_image__variation.png`: The labels explain far more image variance than the train/test split, whose share is near zero.
  - `figures/clust_image__composition.png`: Unsupervised clusters recover ultrasound, X-ray and angiography, while CT and MRI share clusters and PET has none.
