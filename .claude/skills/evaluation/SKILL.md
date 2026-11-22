---
name: evaluation
description: Which metric answers which question, which baseline each needs, and how to read spread and permutation baselines. Used when planning (step 4 of AGENT.md) and when reading results (steps 6 and 8).
---

# Evaluation

Every tool writes its metrics as `{"value", "baseline", "baseline_kind", ...}` in `results/<step>.json`, and `run_plan.py` collects them in `metrics/summary.json` with `exceeds_baseline`. A number without its baseline is not a result.

## Which metric for which question

| Question kind | Metric | Baseline | Read it as |
|---|---|---|---|
| variation_sources | `variation`: R² and kNN enrichment per grouping | 95th percentile over label permutations | Rank groupings by R². Above the permutation value = real structure; compare a batch's R² with the label's or condition's |
| label_learnability | `probe`: macro-F1 per representation x classifier | frequency-matched random guessing; majority-class macro-F1 | Headline is macro-F1; look at per-class F1 for the classes that drive it |
| leakage | `probe` gap between inputs; `crossmodal` | the other input's score with its spread | A gap larger than the spread means one input carries a shortcut |
| label_reliability | missingness pattern, `cluster` ARI/NMI vs label, `crossmodal` label agreement | permutation / chance values in the result | Labels that agree with the data's own structure and with the other modality are more trustworthy |
| modality_agreement | `crossmodal` recall@k, label agreement | chance (k / candidates; sum of squared frequencies) | Far above chance = the modalities describe the same samples consistently |
| condition_effect | `effect_size` energy distance with permutation p; `de` counts at FDR; `cpca` separation | permutation null; control-vs-control | Report how many conditions pass, which ones, and effect sizes, not just significance |
| population_structure | `cluster` silhouette, ARI/NMI | permutation | Clusters are a description, not a finding, unless they agree with something external |

## Spread

- `probe` reports `sd_over_splits` (three stratified splits) or `sd_bootstrap_test` (bootstrap of a fixed official test set). A gap between two scores smaller than about the larger SD is **no clear difference**.
- Permutation baselines are 95th percentiles: a value just above them is weak evidence; say so.
- Small groups (fewer than about 30 samples) give unstable per-group numbers; say which groups.

## Pseudoreplication

When the profile shows replicates (a `batch:` grouping with two or more groups), the replicate is the independent unit. Differential tests must aggregate within replicate (pseudobulk) and test across replicates. A per-cell p-value on replicated data overstates certainty by orders of magnitude; never report one as evidence.

## Visual checks

Open every figure. A UMAP can suggest structure but never confirms it; confirm with `variation` or `probe`. If a figure and a metric disagree, trust the metric and say so.
