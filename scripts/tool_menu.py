"""The analysis tool menu: what each tool is for, what it takes, and when it
may be used. validate_plan.py enforces this table; the analysis-planning skill
explains how to choose from it.

Input kinds:
  modality_matrix  name of a counts/continuous modality
  modality_unstructured  name of an image/text modality
  rep              'step:<id>' of an earlier representation-producing step
  reps             list of such refs (>= min_reps)
  grouping         'label:<n>', 'design:<n>', 'batch:<n>', 'split', 'meta:<col>' or 'step:<id>' (a grouping step)
  groupings        list of groupings (params)
Roles: representation (output can feed later steps), visualization_only
(never feeds later steps), analysis (metrics only), grouping (saves labels).

Usage: venv/bin/python scripts/tool_menu.py   -> prints the menu as JSON
"""
import json

MENU = {
    "preprocess": {
        "label": "preprocessing",
        "source": "P1 (preprocessing steps)", "role": "representation", "available": True,
        "inputs": {"modality": "modality_matrix"},
        "params": {"normalize": "bool (default true)", "log1p": "bool (default true)",
                   "n_top_features": "int or null", "standardize": "bool (default true)",
                   "regress_out": "list of 'step:<id>' covariate representations (e.g. cell-cycle scores)"},
        "addresses": ["sparse_counts", "high_dimensional", "cell_cycle_variation"],
        "purpose": "Depth-normalize, log-transform, keep top-variance features, optionally regress out covariates, standardize.",
    },
    "encode": {
        "label": "frozen encoder embeddings",
        "source": "P3 (frozen pretrained encoders; via p3_adapter)", "role": "representation", "available": True,
        "inputs": {"modality": "modality_unstructured"},
        "params": {"encoder": "one of the profile's cached_encoders for that modality", "l2_normalize": "bool (default true)"},
        "addresses": ["unstructured_modality", "heterogeneous_inputs", "multimodal_paired"],
        "purpose": "Turn images or text into vectors with a frozen pretrained encoder.",
    },
    "pca": {
        "label": "PCA",
        "source": "P1", "role": "representation", "available": True,
        "inputs": {"rep": "rep"}, "params": {"n_components": "int (2-100)"},
        "addresses": ["high_dimensional"],
        "purpose": "Linear dimension reduction; variance captured vs a permuted-feature baseline.",
    },
    "umap": {
        "label": "UMAP picture",
        "source": "P1", "role": "visualization_only", "available": True,
        "inputs": {"rep": "rep"}, "params": {"color_by": "list of up to 4 groupings or continuous covariates",
                                             "n_neighbors": "int", "min_dist": "float"},
        "addresses": ["batch_effect", "train_test_shift", "class_imbalance"],
        "purpose": "2-D picture of structure colored by groupings. Visualization only: never evidence on its own.",
    },
    "variation": {
        "label": "variance decomposition",
        "source": "new", "role": "analysis", "available": True,
        "inputs": {"rep": "rep"},
        "params": {"groupings": "list of groupings", "covariates": "list of continuous columns ('qc:...') or 'step:<id>' covariate reps"},
        "addresses": ["batch_effect", "train_test_shift", "cell_cycle_variation", "batch_condition_confounding", "label_input_leakage"],
        "purpose": "Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.",
    },
    "cluster": {
        "label": "clustering",
        "source": "P1", "role": "grouping", "available": True,
        "inputs": {"rep": "rep"}, "params": {"k_range": "[min, max]", "k": "int or null", "compare_to": "list of groupings"},
        "addresses": ["class_imbalance", "missing_values_or_labels", "label_input_leakage"],
        "purpose": "k-means clusters; agreement with known groupings (ARI, NMI) vs permutation baseline.",
    },
    "probe": {
        "label": "label probe",
        "source": "new", "role": "analysis", "available": True,
        "inputs": {"reps": "reps", "label": "grouping"},
        "params": {"models": "subset of ['knn', 'logistic']", "concat": "bool", "min_class_train": "int (default 10)"},
        "addresses": ["class_imbalance", "small_groups", "label_input_leakage", "unstructured_modality", "missing_values_or_labels"],
        "purpose": "How predictable a label is from each representation (macro-F1 vs random and majority baselines, per-class F1).",
    },
    "crossmodal": {
        "label": "cross-modal agreement",
        "source": "new", "role": "analysis", "available": True,
        "inputs": {"reps": "reps"}, "params": {"labels": "list of groupings", "cca_components": "int"},
        "min_reps": 2,
        "addresses": ["multimodal_paired", "low_modality_agreement", "label_input_leakage"],
        "purpose": "Do paired modalities agree? Retrieval recall@k and label agreement vs chance.",
    },
    "cell_cycle": {
        "label": "cell-cycle scoring",
        "source": "new", "role": "representation", "available": True,
        "inputs": {"modality": "modality_matrix"}, "params": {},
        "addresses": ["cell_cycle_variation"],
        "purpose": "S and G2/M scores per cell (human gene lists inside the tool); usable as covariates or CPCA background.",
    },
    "de": {
        "label": "pseudobulk differential test",
        "source": "new", "role": "analysis", "available": True,
        "inputs": {"modality": "modality_matrix", "condition": "grouping"},
        "params": {"control": "reference level", "replicate": "batch grouping (required when the data has replicates)",
                   "min_cells": "int per condition x replicate (default 20)", "conditions": "optional subset of levels",
                   "normalization": "'library_size' (log-CPM; default) or 'per_cell_mean' (log2 mean count per cell; for small targeted panels, where dividing by the panel total makes features compositional)"},
        "addresses": ["weak_condition_signal", "targeted_panel", "small_groups"],
        "purpose": "Differential expression/abundance vs control; pseudobulk across replicates when replicates exist.",
    },
    "effect_size": {
        "label": "energy-distance effect size",
        "source": "new", "role": "analysis", "available": True,
        "inputs": {"rep": "rep", "condition": "grouping"},
        "params": {"control": "reference level", "replicate": "batch grouping to stratify permutations", "n_dims": "int (default 20)",
                   "n_perm": "int (default 200)", "min_cells": "int (default 30)"},
        "addresses": ["weak_condition_signal", "small_groups"],
        "purpose": "Energy distance of each condition from control with a permutation test.",
    },
    "cpca": {
        "label": "contrastive PCA",
        "source": "new (course L20; Abid et al. 2018)", "role": "representation", "available": True,
        "inputs": {"rep": "rep", "condition": "grouping"},
        "params": {"control": "background level", "alphas": "list of floats (default 0-50)", "n_components": "int (default 10)",
                   "background_covariates": "list of 'step:<id>' covariate reps (e.g. cell-cycle scores)",
                   "nuisance_groupings": "groupings whose share of variance is compared, cPCA vs PCA", "min_cells": "int (default 50)"},
        "addresses": ["weak_condition_signal", "batch_effect", "cell_cycle_variation"],
        "purpose": "Directions with high variance in perturbed (foreground) but low variance in controls (background).",
    },
}

# Inputs that depend on the profile
MATRIX_KINDS = {"counts", "continuous"}
UNSTRUCTURED_KINDS = {"image", "text"}

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in MENU.items()}, indent=2))
