# Methods used

## enc_image: encode
- Source: P3 (frozen pretrained encoders; via p3_adapter)
- What it does: Turn images or text into vectors with a frozen pretrained encoder.
- Inputs: `{"modality": "image"}`; parameters: `{"encoder": "biomedclip_frozen"}`
- Outcome (ok): image encoded with frozen biomedclip_frozen (512 dims); P3 tool status: cached (fallback_frozen_cache: P3 not synced)
- Full result: `metrics/results/enc_image.json`

## enc_caption: encode
- Source: P3 (frozen pretrained encoders; via p3_adapter)
- What it does: Turn images or text into vectors with a frozen pretrained encoder.
- Inputs: `{"modality": "caption"}`; parameters: `{"encoder": "biomedclip_frozen"}`
- Outcome (ok): caption encoded with frozen biomedclip_frozen (512 dims); P3 tool status: cached (fallback_frozen_cache: P3 not synced)
- Full result: `metrics/results/enc_caption.json`

## pca_image: pca
- Source: P1
- What it does: Linear dimension reduction; variance captured vs a permuted-feature baseline.
- Inputs: `{"rep": "step:enc_image"}`; parameters: `{"n_components": 30}`
- Outcome (ok): PCA 30 components capture 0.749 of variance (permuted-feature baseline 0.121)
- Full result: `metrics/results/pca_image.json`

## var_image: variation
- Source: new
- What it does: Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.
- Inputs: `{"rep": "step:pca_image"}`; parameters: `{"groupings": ["label:modality", "label:body_region", "split"]}`
- Outcome (ok): largest source of variation: label:body_region (n=2172) (R2 0.331, permutation 95th pct 0.004)
- Full result: `metrics/results/var_image.json`

## umap_image: umap
- Source: P1
- What it does: 2-D picture of structure colored by groupings. Visualization only: never evidence on its own.
- Inputs: `{"rep": "step:pca_image"}`; parameters: `{"color_by": ["label:modality", "label:body_region"]}`
- Outcome (ok): UMAP of 10539 samples; trustworthiness 0.981 vs 0.807 for the first two PCs
- Full result: `metrics/results/umap_image.json`

## probe_modality: probe
- Source: new
- What it does: How predictable a label is from each representation (macro-F1 vs random and majority baselines, per-class F1).
- Inputs: `{"reps": ["step:enc_image", "step:enc_caption"], "label": "label:modality"}`; parameters: `{"models": ["knn", "logistic"], "concat": true}`
- Outcome (ok): label:modality: best macro-F1 0.9612 (enc_image+enc_caption__knn) vs random 0.1658
- Full result: `metrics/results/probe_modality.json`

## probe_region: probe
- Source: new
- What it does: How predictable a label is from each representation (macro-F1 vs random and majority baselines, per-class F1).
- Inputs: `{"reps": ["step:enc_image", "step:enc_caption"], "label": "label:body_region"}`; parameters: `{"models": ["knn", "logistic"], "concat": false, "min_class_train": 10}`
- Outcome (ok): label:body_region: best macro-F1 0.8135 (enc_caption__knn) vs random 0.141
- Full result: `metrics/results/probe_region.json`

## xmod: crossmodal
- Source: new (P3 when synced)
- What it does: Do paired modalities agree? Retrieval recall@k and label agreement vs chance.
- Inputs: `{"reps": ["step:enc_image", "step:enc_caption"]}`; parameters: `{"labels": ["label:modality"]}`
- Outcome (ok): step:enc_image vs step:enc_caption: recall@10 0.8858 (chance 0.006) via shared encoder space (cosine)
- Full result: `metrics/results/xmod.json`
