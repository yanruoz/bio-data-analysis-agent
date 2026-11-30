# Methods used

## cc_scores: cell_cycle
- Source: new
- What it does: S and G2/M scores per cell (human gene lists inside the tool); usable as covariates or CPCA background.
- Inputs: `{"modality": "rna"}`; parameters: `{}`
- Outcome (ok): cell-cycle scores for 20729 samples; phase fractions {np.str_('G1'): 0.8089, np.str_('G2M'): 0.1271, np.str_('S'): 0.064}
- Full result: `metrics/results/cc_scores.json`

## rna_pre: preprocess
- Source: P1 (preprocessing steps)
- What it does: Depth-normalize, log-transform, keep top-variance features, optionally regress out covariates, standardize.
- Inputs: `{"modality": "rna"}`; parameters: `{"normalize": true, "log1p": true, "n_top_features": 2000, "standardize": true}`
- Outcome (ok): rna: normalize_total_1e4+log1p -> top_variance_2000 -> standardize; 20729 x 2000
- Full result: `metrics/results/rna_pre.json`

## rna_pca: pca
- Source: P1
- What it does: Linear dimension reduction; variance captured vs a permuted-feature baseline.
- Inputs: `{"rep": "step:rna_pre"}`; parameters: `{"n_components": 30}`
- Outcome (ok): PCA 30 components capture 0.239 of variance (permuted-feature baseline 0.046)
- Full result: `metrics/results/rna_pca.json`

## rna_pre_ccreg: preprocess
- Source: P1 (preprocessing steps)
- What it does: Depth-normalize, log-transform, keep top-variance features, optionally regress out covariates, standardize.
- Inputs: `{"modality": "rna"}`; parameters: `{"normalize": true, "log1p": true, "n_top_features": 2000, "standardize": true, "regress_out": ["step:cc_scores"]}`
- Outcome (ok): rna: normalize_total_1e4+log1p -> top_variance_2000 -> regress_out:step:cc_scores -> standardize; 20729 x 2000
- Full result: `metrics/results/rna_pre_ccreg.json`

## rna_pca_ccreg: pca
- Source: P1
- What it does: Linear dimension reduction; variance captured vs a permuted-feature baseline.
- Inputs: `{"rep": "step:rna_pre_ccreg"}`; parameters: `{"n_components": 30}`
- Outcome (ok): PCA 30 components capture 0.229 of variance (permuted-feature baseline 0.046)
- Full result: `metrics/results/rna_pca_ccreg.json`

## prot_pre: preprocess
- Source: P1 (preprocessing steps)
- What it does: Depth-normalize, log-transform, keep top-variance features, optionally regress out covariates, standardize.
- Inputs: `{"modality": "protein"}`; parameters: `{"normalize": false, "log1p": true, "n_top_features": null, "standardize": true}`
- Outcome (ok): protein: log1p -> standardize; 20729 x 4
- Full result: `metrics/results/prot_pre.json`

## var_rna: variation
- Source: new
- What it does: Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.
- Inputs: `{"rep": "step:rna_pca"}`; parameters: `{"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_scores"]}`
- Outcome (ok): largest source of variation: design:condition (n=8000) (R2 0.069, permutation 95th pct 0.004)
- Full result: `metrics/results/var_rna.json`

## var_rna_ccreg: variation
- Source: new
- What it does: Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.
- Inputs: `{"rep": "step:rna_pca_ccreg"}`; parameters: `{"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_scores"]}`
- Outcome (ok): largest source of variation: design:condition (n=8000) (R2 0.066, permutation 95th pct 0.003)
- Full result: `metrics/results/var_rna_ccreg.json`

## var_prot: variation
- Source: new
- What it does: Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.
- Inputs: `{"rep": "step:prot_pre"}`; parameters: `{"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_scores"]}`
- Outcome (ok): largest source of variation: design:condition (n=8000) (R2 0.053, permutation 95th pct 0.004)
- Full result: `metrics/results/var_prot.json`

## de_rna: de
- Source: new
- What it does: Differential expression/abundance vs control; pseudobulk across replicates when replicates exist.
- Inputs: `{"modality": "rna", "condition": "design:condition"}`; parameters: `{"control": "control", "replicate": "batch:replicate", "min_cells": 20}`
- Outcome (ok): pseudobulk paired moderated t (empirical Bayes): 6/24 conditions with more differential features than the null
- Full result: `metrics/results/de_rna.json`

## de_prot: de
- Source: new
- What it does: Differential expression/abundance vs control; pseudobulk across replicates when replicates exist.
- Inputs: `{"modality": "protein", "condition": "design:condition"}`; parameters: `{"control": "control", "replicate": "batch:replicate", "min_cells": 20}`
- Outcome (ok): pseudobulk paired t-test: 5/24 conditions with more differential features than the null
- Full result: `metrics/results/de_prot.json`

## es_rna: effect_size
- Source: new
- What it does: Energy distance of each condition from control with a permutation test.
- Inputs: `{"rep": "step:rna_pca", "condition": "design:condition"}`; parameters: `{"control": "control", "replicate": "batch:replicate", "n_dims": 20, "n_perm": 200, "min_cells": 30}`
- Outcome (ok): 11/25 conditions differ from control (permutation q < 0.05)
- Full result: `metrics/results/es_rna.json`

## es_rna_ccreg: effect_size
- Source: new
- What it does: Energy distance of each condition from control with a permutation test.
- Inputs: `{"rep": "step:rna_pca_ccreg", "condition": "design:condition"}`; parameters: `{"control": "control", "replicate": "batch:replicate", "n_dims": 20, "n_perm": 200, "min_cells": 30}`
- Outcome (ok): 11/25 conditions differ from control (permutation q < 0.05)
- Full result: `metrics/results/es_rna_ccreg.json`

## es_prot: effect_size
- Source: new
- What it does: Energy distance of each condition from control with a permutation test.
- Inputs: `{"rep": "step:prot_pre", "condition": "design:condition"}`; parameters: `{"control": "control", "replicate": "batch:replicate", "n_dims": 4, "n_perm": 200, "min_cells": 30}`
- Outcome (ok): 10/25 conditions differ from control (permutation q < 0.05)
- Full result: `metrics/results/es_prot.json`

## cpca_rna: cpca
- Source: new (course L20; Abid et al. 2018)
- What it does: Directions with high variance in perturbed (foreground) but low variance in controls (background).
- Inputs: `{"rep": "step:rna_pca", "condition": "design:condition"}`; parameters: `{"control": "control", "n_components": 10, "background_covariates": ["step:cc_scores"], "nuisance_groupings": ["batch:replicate"], "min_cells": 50}`
- Outcome (ok): cPCA alpha=2: held-out condition kNN macro-F1 0.136 vs 0.106 at alpha=0 (chance 0.042)
- Full result: `metrics/results/cpca_rna.json`

## umap_rna: umap
- Source: P1
- What it does: 2-D picture of structure colored by groupings. Visualization only: never evidence on its own.
- Inputs: `{"rep": "step:rna_pca"}`; parameters: `{"color_by": ["design:condition", "batch:replicate"]}`
- Outcome (ok): UMAP of 15000 samples; trustworthiness 0.896 vs 0.788 for the first two PCs
- Full result: `metrics/results/umap_rna.json`

## xmod: crossmodal
- Source: new (P3 when synced)
- What it does: Do paired modalities agree? Retrieval recall@k and label agreement vs chance.
- Inputs: `{"reps": ["step:rna_pca", "step:prot_pre"]}`; parameters: `{"labels": ["design:condition"], "cca_components": 4}`
- Outcome (ok): step:rna_pca vs step:prot_pre: recall@10 0.0121 (chance 0.0024) via CCA (4 components) fitted on train
- Full result: `metrics/results/xmod.json`
