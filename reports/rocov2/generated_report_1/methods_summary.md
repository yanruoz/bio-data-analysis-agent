# Methods used

## enc_image_biomedclip: encode
- Source: P3 (frozen pretrained encoders; via p3_adapter)
- What it does: Turn images or text into vectors with a frozen pretrained encoder.
- Inputs: `{"modality": "image"}`; parameters: `{"encoder": "biomedclip_frozen"}`
- Outcome (ok): image encoded with frozen biomedclip_frozen (512 dims); P3 tool status: cached (fallback_frozen_cache: P3 not synced)
- Full result: `metrics/results/enc_image_biomedclip.json`

## enc_image_dinov2: encode
- Source: P3 (frozen pretrained encoders; via p3_adapter)
- What it does: Turn images or text into vectors with a frozen pretrained encoder.
- Inputs: `{"modality": "image"}`; parameters: `{"encoder": "dinov2_vitb14_frozen"}`
- Outcome (ok): image encoded with frozen dinov2_vitb14_frozen (768 dims); P3 tool status: cached (fallback_frozen_cache: P3 not synced)
- Full result: `metrics/results/enc_image_dinov2.json`

## enc_caption_biomedclip: encode
- Source: P3 (frozen pretrained encoders; via p3_adapter)
- What it does: Turn images or text into vectors with a frozen pretrained encoder.
- Inputs: `{"modality": "caption"}`; parameters: `{"encoder": "biomedclip_frozen"}`
- Outcome (ok): caption encoded with frozen biomedclip_frozen (512 dims); P3 tool status: cached (fallback_frozen_cache: P3 not synced)
- Full result: `metrics/results/enc_caption_biomedclip.json`

## variation_image: variation
- Source: new
- What it does: Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.
- Inputs: `{"rep": "step:enc_image_biomedclip"}`; parameters: `{"groupings": ["label:modality", "label:body_region", "split"]}`
- Outcome (ok): largest source of variation: label:body_region (n=2172) (R2 0.217, permutation 95th pct 0.004)
- Full result: `metrics/results/variation_image.json`

## variation_image_dinov2: variation
- Source: new
- What it does: Rank sources of variation: R^2 and kNN enrichment per grouping/covariate vs a permutation baseline.
- Inputs: `{"rep": "step:enc_image_dinov2"}`; parameters: `{"groupings": ["label:modality", "label:body_region", "split"]}`
- Outcome (ok): largest source of variation: label:modality (n=7934) (R2 0.350, permutation 95th pct 0.001)
- Full result: `metrics/results/variation_image_dinov2.json`

## probe_modality: probe
- Source: new
- What it does: How predictable a label is from each representation (macro-F1 vs random and majority baselines, per-class F1).
- Inputs: `{"reps": ["step:enc_image_biomedclip", "step:enc_image_dinov2", "step:enc_caption_biomedclip"], "label": "label:modality"}`; parameters: `{"models": ["logistic", "knn"], "concat": false}`
- Outcome (ok): label:modality: best macro-F1 0.9593 (enc_image_biomedclip__knn) vs random 0.1658
- Full result: `metrics/results/probe_modality.json`

## probe_body_region: probe
- Source: new
- What it does: How predictable a label is from each representation (macro-F1 vs random and majority baselines, per-class F1).
- Inputs: `{"reps": ["step:enc_image_biomedclip", "step:enc_image_dinov2", "step:enc_caption_biomedclip"], "label": "label:body_region"}`; parameters: `{"models": ["logistic", "knn"], "concat": false}`
- Outcome (ok): label:body_region: best macro-F1 0.8135 (enc_caption_biomedclip__knn) vs random 0.141
- Full result: `metrics/results/probe_body_region.json`

## crossmodal_image_caption: crossmodal
- Source: new (P3 when synced)
- What it does: Do paired modalities agree? Retrieval recall@k and label agreement vs chance.
- Inputs: `{"reps": ["step:enc_image_biomedclip", "step:enc_caption_biomedclip"]}`; parameters: `{"labels": ["label:modality", "label:body_region"]}`
- Outcome (ok): step:enc_image_biomedclip vs step:enc_caption_biomedclip: recall@10 0.8858 (chance 0.006) via shared encoder space (cosine)
- Full result: `metrics/results/crossmodal_image_caption.json`

## umap_image: umap
- Source: P1
- What it does: 2-D picture of structure colored by groupings. Visualization only: never evidence on its own.
- Inputs: `{"rep": "step:enc_image_biomedclip"}`; parameters: `{"color_by": ["label:modality", "label:body_region", "split"]}`
- Outcome (ok): UMAP of 10539 samples; trustworthiness 0.976 vs 0.793 for the first two PCs
- Full result: `metrics/results/umap_image.json`
