# Analysis plan

**Objective:** Find which CRISPR perturbations change the transcriptome and surface proteins relative to non-targeting controls, separating perturbation effects from replicate and cell-cycle variation.

**Interpretation:** The user wants a ranked, replicate-supported list of targeted genes whose knockout shifts RNA expression and/or the four measured surface proteins away from non-targeting control cells, so they can decide which perturbations to follow up. Because replicate and cell-cycle variation are comparable in size to many perturbation effects, the analysis must show how much variation each source explains and must test perturbations with the replicate (not the cell) as the unit of inference.

## Questions
- q1 (condition_effect): Which targeted genes, when perturbed, change the transcriptome relative to non-targeting control cells, with replicates as the unit of inference?
- q2 (condition_effect): Which targeted genes, when perturbed, change the levels of the four measured surface proteins relative to non-targeting control cells?
- q3 (variation_sources): How much of the expression variation is explained by perturbation compared with replicate and cell-cycle phase, and do perturbation effects remain after accounting for them?
- q4 (modality_agreement): Do the RNA and surface-protein readouts agree on which perturbations have an effect?

## Challenges
- **weak_condition_signal** (high): The median perturbation shifts RNA only 0.122 control-spreads away from controls (null q95 0.0747), while STAT1 reaches 0.805; most perturbations are small and diluted by guide-carrying cells without a functional knockout. A UMAP or clustering will not separate them, so the ranking must come from per-perturbation tests against controls, and small effects must be reported as weak rather than as absent.
- **batch_effect** (high): Replicate explains 0.0517 of RNA variance against 0.07 for perturbation, and 0.0683 vs 0.1133 for protein, so replicate structure is nearly as large as the effect studied. Treating cells as independent would turn replicate-to-replicate differences into tiny p-values; the replicate must be the unit of inference (pseudobulk per perturbation x replicate) and replicate a covariate. Low confounding (Cramer's V 0.073) means this adjustment is possible.
- **cell_cycle_variation** (high): Cell-cycle scores explain 0.0604 of RNA variance and 0.1674 of PC1, the same PC1 share as perturbation (0.164). Perturbations that slow proliferation (the targets include MYC and BRD4) would change phase composition, so a cell-cycle-driven expression change could be mistaken for a direct perturbation effect, and cycle variation could mask small effects in embeddings. The objective explicitly asks to separate it.
- **multimodal_paired** (high): RNA and protein are measured on the same cells and the objective asks about both readouts. Integrating them into one embedding would let the 18,649-gene RNA dominate the 4-protein panel; each modality must be tested separately against controls and the per-perturbation verdicts compared.
- **low_modality_agreement** (medium): Cell neighborhoods overlap at 0.0074 against 0.0025 by chance, so cell-level structure differs strongly between modalities; this is expected for a 4-protein panel. It argues against joint integration, and agreement should be judged at the perturbation level (which perturbations are detected in each), not by cell neighborhoods.
- **targeted_panel** (medium): With only 4 proteins, dimension reduction or clustering of protein data carries almost no extra information; per-protein differential tests against controls answer q2 directly, and composition-aware normalization is needed because ADT totals over 4 features shift when one protein (e.g. PD-L1) changes.
- **class_imbalance** (medium): Cells per perturbation range from 2,386 controls and 1,341 for IFNGR1 down to 48 for SPI1, so power differs strongly; the number of significant genes partly reflects group size. Small perturbations (SPI1, MYC) may give few replicate pseudobulks with enough cells, and a null result there means low power, not no effect.
- **sparse_counts** (medium): 82% zeros in raw integer UMI counts: per-cell Gaussian tests and PCA on raw values would be driven by depth. Pseudobulk summing to replicate level with a count-based model handles this for testing; log-normalization is needed for embeddings.
- **high_dimensional** (medium): 18,649 genes per test means many tests per perturbation; results need multiple-testing control (FDR), and embedding or variance-partition steps need feature selection before distances are meaningful.

## Steps
- **cc_rna**: cell_cycle {"modality": "rna"} {}
  - addresses: cell_cycle_variation; answers: q3
  - reason: Cycle scores explain 0.0604 of RNA variance and all 54 G2/M genes are present, so per-cell S and G2/M scores can be computed reliably; they are needed as a covariate for the variance decomposition, the regressed representation and the contrastive background.
- **pre_rna**: preprocess {"modality": "rna"} {"normalize": true, "log1p": true, "n_top_features": 2000, "standardize": true}
  - addresses: sparse_counts, high_dimensional; answers: q3
  - reason: 82% zeros across 18,649 raw-count genes: depth normalization and log1p remove depth differences, and keeping 2,000 top-variance genes matches the profiler's diagnostic space, so variance shares here are comparable with profile.json. Cell cycle is kept in this representation so its share can be measured.
- **pca_rna**: pca {"rep": "step:pre_rna"} {"n_components": 30}
  - addresses: high_dimensional; answers: q3
  - reason: 30 components capture 0.243 of variance in the profiler's diagnostic space and keep the perturbation-related PC1 (condition PC1 R2 0.164) and the replicate-dominated PC (max PC R2 0.3332); 30 is enough for the 20 dimensions used by downstream effect sizes.
- **var_rna**: variation {"rep": "step:pca_rna"} {"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_rna", "qc:rna:ncounts", "qc:rna:percent_mito"]}
  - addresses: batch_effect, cell_cycle_variation; answers: q3
  - reason: Replicate (R2 0.0517) and perturbation (R2 0.07) are close in size, and cell cycle adds 0.0604; measuring all of them in the same PCA space, together with depth and mitochondrial fraction, against permutation baselines ranks the sources the objective asks to separate.
- **pre_rna_ccreg**: preprocess {"modality": "rna"} {"normalize": true, "log1p": true, "n_top_features": 2000, "standardize": true, "regress_out": ["step:cc_rna"]}
  - addresses: cell_cycle_variation, sparse_counts; answers: q1, q3
  - reason: Cycle scores explain 0.1674 of PC1, as much as perturbation; regressing them out gives a representation where per-perturbation shifts cannot be produced by phase composition alone. Judgment call: regression also removes real perturbation effects on proliferation (e.g. MYC, BRD4), so the unregressed space is kept for the variance decomposition and the pseudobulk tests use counts.
- **pca_rna_ccreg**: pca {"rep": "step:pre_rna_ccreg"} {"n_components": 30}
  - addresses: high_dimensional; answers: q1
  - reason: Same 30 components as the unregressed PCA so the two spaces are comparable; input for the energy-distance effect sizes and a check that cycle variance has been removed.
- **var_rna_ccreg**: variation {"rep": "step:pca_rna_ccreg"} {"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_rna"]}
  - addresses: cell_cycle_variation, batch_effect; answers: q3
  - reason: Checks that regression removed the 0.0604 cycle share and shows whether perturbation R2 stays above its permutation baseline once cycle is removed, which is the direct answer to whether perturbation effects remain after accounting for cycle.
- **es_rna**: effect_size {"rep": "step:pca_rna_ccreg", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "n_dims": 20, "n_perm": 200, "min_cells": 30}
  - addresses: weak_condition_signal, batch_effect, class_imbalance; answers: q1
  - reason: The profile shows 21/25 perturbations above a control-subset null but a median shift of only 0.122, so a multivariate distance per perturbation with a permutation test is needed to rank them. Permutations are stratified by replicate so replicate composition cannot create distance; min_cells 30 keeps the smallest perturbation (SPI1, 48 cells) in.
- **de_rna**: de {"modality": "rna", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "min_cells": 20}
  - addresses: weak_condition_signal, batch_effect, sparse_counts, high_dimensional, class_imbalance; answers: q1, q4
  - reason: Replicate structure (R2 0.0517) makes per-cell tests pseudoreplicated, so counts are summed per perturbation x replicate and tested across replicates with FDR over genes. min_cells 20 drops rep2-ctrl (4 cells) and most rep2-tx pseudobulks; with Cramer's V 0.073, rep1, rep3 and rep4 each contain both controls and perturbed cells.
- **de_protein**: de {"modality": "protein", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "min_cells": 20, "normalization": "per_cell_mean"}
  - addresses: targeted_panel, weak_condition_signal, batch_effect, multimodal_paired; answers: q2, q4
  - reason: Only 4 proteins, so per-protein tests answer q2 directly; per_cell_mean avoids the compositional artifact where a PD-L1 drop would look like rises in the other three proteins under library-size normalization. Replicate pseudobulk as for RNA, since protein replicate R2 is 0.0683.
- **cpca_rna**: cpca {"rep": "step:pca_rna", "condition": "design:condition"} {"control": "control", "background_covariates": ["step:cc_rna"], "nuisance_groupings": ["batch:replicate"], "n_components": 10, "min_cells": 50}
  - addresses: weak_condition_signal, batch_effect, cell_cycle_variation; answers: q3
  - reason: 2,386 control cells carry the same replicate (one PC has replicate R2 0.3332) and cycle variation as perturbed cells, so they are a large background; contrastive PCA shows whether perturbation separation survives once that shared variation is removed and reports replicate R2 with and without it. min_cells 50 excludes only SPI1 (48 cells) from this step.
- **pre_protein**: preprocess {"modality": "protein"} {"normalize": false, "log1p": true, "n_top_features": null, "standardize": true}
  - addresses: targeted_panel; answers: q4
  - reason: 4 proteins with almost no zeros: all are kept and log-transformed. Judgment call: normalize is off because dividing by a 4-protein total is compositional; the alternative (depth normalization) would make one protein's change appear in the others.
- **xmod**: crossmodal {"reps": ["step:pca_rna_ccreg", "step:pre_protein"]} {"labels": ["design:condition"], "cca_components": 3}
  - addresses: multimodal_paired, low_modality_agreement; answers: q4
  - reason: Cell-neighborhood overlap is 0.0074 vs 0.0025 chance; this measures cell-level retrieval and perturbation-label agreement between modalities against chance. 3 CCA components because the protein space has only 4 features. Perturbation-level agreement is read from the two pseudobulk tests.
- **umap_rna**: umap {"rep": "step:pca_rna"} {"color_by": ["design:condition", "batch:replicate", "qc:rna:ncounts"]}
  - addresses: batch_effect, cell_cycle_variation; answers: q3
  - reason: Replicate kNN enrichment of 1.79 suggests visible replicate structure; one picture colored by perturbation, replicate and sequencing depth illustrates the variance decomposition. Visualization only.
- not used **cluster**: Perturbation labels are known for every cell and condition kNN enrichment is only 1.956 with silhouette -0.0777, so unsupervised clusters would mostly reflect cycle and replicate, not perturbations.
- not used **probe**: The objective asks which perturbations differ from controls, not whether a classifier can predict 26 guide labels; with 49.71-fold imbalance and diluted knockouts, probe scores would conflate effect size with group size. Per-perturbation tests answer the question directly.
- not used **encode**: Both modalities are count matrices; there is no image or text modality to encode.
