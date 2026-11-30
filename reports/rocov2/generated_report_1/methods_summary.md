# Methods used

## enc_image_bmc: frozen encoder embeddings (image, biomedclip_frozen) (`encode`)
- Source: P3 (frozen pretrained encoders; via p3_adapter)
- What it does: Turn images or text into vectors with a frozen pretrained encoder.
- Inputs: `{"modality": "image"}`; parameters: `{"encoder": "biomedclip_frozen"}`
- Outcome (ok): image encoded with frozen biomedclip_frozen (512 dims); P3 tool status: cached (P3 7fad256)
- Full result: `metrics/results/enc_image_bmc.json`

## enc_image_dino: frozen encoder embeddings (image, dinov2_vitb14_frozen) (`encode`)
- Source: P3 (frozen pretrained encoders; via p3_adapter)
- What it does: Turn images or text into vectors with a frozen pretrained encoder.
- Inputs: `{"modality": "image"}`; parameters: `{"encoder": "dinov2_vitb14_frozen"}`
- Outcome (ok): image encoded with frozen dinov2_vitb14_frozen (768 dims); P3 tool status: cached (P3 7fad256)
- Full result: `metrics/results/enc_image_dino.json`

## enc_caption_bmc: frozen encoder embeddings (caption, biomedclip_frozen) (`encode`)
- Source: P3 (frozen pretrained encoders; via p3_adapter)
- What it does: Turn images or text into vectors with a frozen pretrained encoder.
- Inputs: `{"modality": "caption"}`; parameters: `{"encoder": "biomedclip_frozen"}`
- Outcome (ok): caption encoded with frozen biomedclip_frozen (512 dims); P3 tool status: cached (P3 7fad256)
- Full result: `metrics/results/enc_caption_bmc.json`

## var_image: variance decomposition (image, biomedclip_frozen) (`variation`)
- Source: new
- What it does: Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.
- Inputs: `{"rep": "step:enc_image_bmc"}`; parameters: `{"groupings": ["label:modality", "label:body_region", "split"]}`
- Outcome (ok): largest source of variation: body region (n=2172) (R2 0.217, permutation 95th pct 0.004)
- Full result: `metrics/results/var_image.json`

## var_caption: variance decomposition (caption, biomedclip_frozen) (`variation`)
- Source: new
- What it does: Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.
- Inputs: `{"rep": "step:enc_caption_bmc"}`; parameters: `{"groupings": ["label:modality", "label:body_region", "split"]}`
- Outcome (ok): largest source of variation: body region (n=2172) (R2 0.173, permutation 95th pct 0.004)
- Full result: `metrics/results/var_caption.json`

## probe_modality: label probe (image, biomedclip_frozen + image, dinov2_vitb14_frozen + caption, biomedclip_frozen) (`probe`)
- Source: new
- What it does: How predictable a label is from each representation (macro-F1 vs random and majority baselines, per-class F1).
- Inputs: `{"reps": ["step:enc_image_bmc", "step:enc_image_dino", "step:enc_caption_bmc"], "label": "label:modality"}`; parameters: `{"models": ["knn", "logistic"]}`
- Outcome (ok): label:modality: best macro-F1 0.9593 (enc_image_bmc__knn) vs random 0.1658
- Full result: `metrics/results/probe_modality.json`

## probe_body_region: label probe (image, biomedclip_frozen + image, dinov2_vitb14_frozen + caption, biomedclip_frozen) (`probe`)
- Source: new
- What it does: How predictable a label is from each representation (macro-F1 vs random and majority baselines, per-class F1).
- Inputs: `{"reps": ["step:enc_image_bmc", "step:enc_image_dino", "step:enc_caption_bmc"], "label": "label:body_region"}`; parameters: `{"models": ["knn", "logistic"], "min_class_train": 5}`
- Outcome (ok): label:body_region: best macro-F1 0.8349 (enc_image_bmc__knn) vs random 0.1232
- Full result: `metrics/results/probe_body_region.json`

## xmodal: cross-modal agreement (image, biomedclip_frozen + caption, biomedclip_frozen) (`crossmodal`)
- Source: new
- What it does: Do paired modalities agree? Retrieval recall@k and label agreement vs chance.
- Inputs: `{"reps": ["step:enc_image_bmc", "step:enc_caption_bmc"]}`; parameters: `{"labels": ["label:modality", "label:body_region"]}`
- Outcome (ok): step:enc_image_bmc vs step:enc_caption_bmc: recall@10 0.8858 (chance 0.006) via shared encoder space (cosine)
- Full result: `metrics/results/xmodal.json`

## clust_image: clustering (image, dinov2_vitb14_frozen) (`cluster`)
- Source: P1
- What it does: k-means clusters; agreement with known groupings (ARI, NMI) vs permutation baseline.
- Inputs: `{"rep": "step:enc_image_dino"}`; parameters: `{"k": 6, "compare_to": ["label:modality"]}`
- Outcome (ok): k-means k=6 (silhouette 0.163)
- Full result: `metrics/results/clust_image.json`

## umap_image: UMAP picture (image, biomedclip_frozen) (`umap`)
- Source: P1
- What it does: 2-D picture of structure colored by groupings. Visualization only: never evidence on its own.
- Inputs: `{"rep": "step:enc_image_bmc"}`; parameters: `{"color_by": ["label:modality", "label:body_region", "split"]}`
- Outcome (ok): UMAP of 10539 samples; trustworthiness 0.976 vs 0.793 for the first two PCs
- Full result: `metrics/results/umap_image.json`
