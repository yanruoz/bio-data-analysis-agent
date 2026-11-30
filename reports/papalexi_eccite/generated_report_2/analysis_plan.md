# Analysis plan

**Objective:** Find which CRISPR perturbations change the transcriptome and surface proteins relative to non-targeting controls, separating perturbation effects from replicate and cell-cycle variation.

**Interpretation:** The user needs a ranked, replicate-supported list of the 25 targeted genes whose knockout shifts RNA expression and/or the four measured surface proteins away from non-targeting control cells, so they can decide which perturbations to follow up. Because replicate (hto) and cell-cycle phase also structure expression, the analysis must show how large those sources are and that perturbation effects remain after accounting for them, with the replicate (not the cell) as the unit of inference.

## Questions
- q1 (condition_effect): Which targeted genes change the transcriptome relative to non-targeting controls, and how strongly, when the replicate is the unit of inference?
- q2 (condition_effect): Which targeted genes change the four surface proteins (CD86, PDL1, PDL2, CD366) relative to non-targeting controls, and in which direction?
- q3 (variation_sources): How much of the expression variation is due to replicate and cell-cycle phase compared with perturbation identity, and does correcting for them change which perturbations stand out?
- q4 (modality_agreement): Do the RNA and protein readouts agree on which perturbations have an effect?

## Challenges
- **batch_effect** (high): Replicate explains R2 0.0517 of RNA and 0.0683 of protein variation, close to the 0.07 explained by all 25 perturbations together, and replicate cells co-locate (kNN enrichment 1.79). A per-cell comparison would treat thousands of correlated cells from three replicates as independent, inflating significance; effects must be tested with replicate as the unit (pseudobulk) and with replicate as a covariate.
- **cell_cycle_variation** (high): Cell-cycle scores explain 0.0604 of RNA variance and R2 0.1674 of PC1, about the same as perturbation identity on PC1 (0.164). Perturbations that change proliferation (e.g. those with fewer cells) could appear to change the transcriptome only through phase composition, so the ranking must be checked after regressing out cycle scores.
- **weak_condition_signal** (high): Twenty-one of 25 perturbations shift RNA beyond the control-subset null (q95 0.0747), but the median shift is only 0.122 of control spread, and guide-carrying cells without a functional knockout dilute effects. Unsupervised embeddings will not separate most perturbations from controls; the analysis needs a direct per-perturbation contrast to controls with a null baseline, not clustering.
- **multimodal_paired** (high): The objective asks about both transcriptome and surface proteins measured in the same cells. Analyzing only one modality would miss perturbations that act post-transcriptionally on PD-L1 or CD86; each modality needs its own contrast to controls, and the two rankings must be compared.
- **targeted_panel** (medium): With only 4 proteins, dimension reduction or integration of the protein modality has nothing to compress; per-protein tests against controls are the direct answer to which perturbations move each protein, and a small-panel normalization must avoid compositional artifacts across 4 features.
- **sparse_counts** (medium): 82% zeros in integer UMI counts: cell-level Gaussian tests on raw values are invalid. Summing counts per replicate x perturbation into pseudobulk and using a count model handles this directly.
- **high_dimensional** (medium): 18,649 genes means any per-gene ranking needs multiple-testing control, and distance-based shift metrics need a reduced space (top variable genes, PCs) so that noise genes do not swamp the signal.
- **class_imbalance** (medium): Perturbation groups range from 2386 controls to 48 SPI1 cells. Counts of significant genes scale with group size, so a raw DE count would rank large groups higher for power alone; effect sizes relative to a size-matched null are needed, and the smallest groups (SPI1, MYC) may have too few cells per replicate for pseudobulk.
- **low_modality_agreement** (medium): Cell-level neighbourhoods agree only 0.0074 vs 0.0025 chance, which is expected from a 4-protein space and does not imply the modalities disagree on perturbation effects. Agreement for this objective must be measured at the perturbation level (do both modalities rank the same genes as strong), not by integrating cells.
- **other:tiny_replicate_groups** (medium): rep2 has 77 cells in total, too few to form a pseudobulk sample per perturbation. Treating it as a replicate would create near-empty pseudobulk samples; effectively there are three usable replicates, which limits replicate-level power and must be stated.

## Steps
- **cc_scores**: cell_cycle {"modality": "rna"} {}
  - addresses: cell_cycle_variation; answers: q3
  - reason: Cycle scores explain 0.0604 of RNA variance and all 54 G2M and 40 of 43 S genes are present, so per-cell S and G2M scores can be computed reliably and reused as a covariate to measure and remove cycle variation.
- **rna_prep**: preprocess {"modality": "rna"} {"normalize": true, "log1p": true, "n_top_features": 2000, "standardize": true}
  - addresses: sparse_counts, high_dimensional; answers: q1, q3
  - reason: Integer UMI counts with 82% zeros need depth normalization and log1p; 2000 top-variance genes match the profiler's diagnostic space, in which 21 of 25 perturbations already exceeded the null, so the shift results stay comparable to the profile. No cycle regression here so the uncorrected ranking can be compared with the corrected one.
- **rna_pca**: pca {"rep": "step:rna_prep"} {"n_components": 30}
  - addresses: high_dimensional; answers: q1, q3
  - reason: 30 components captured 0.243 of variance in the profiler's space, with the top components carrying the replicate (max PC R2 0.3332) and condition (PC1 R2 0.164) structure; 30 leaves room for effect_size's 20 dimensions.
- **rna_prep_cc**: preprocess {"modality": "rna"} {"normalize": true, "log1p": true, "n_top_features": 2000, "standardize": true, "regress_out": ["step:cc_scores"]}
  - addresses: cell_cycle_variation, sparse_counts, high_dimensional; answers: q3
  - reason: Cycle scores explain R2 0.1674 of PC1; regressing them out of the same 2000-gene space gives a cycle-corrected representation, so the effect-size ranking can be compared before and after correction (the q3 test of whether cycle drives any perturbation's apparent effect).
- **rna_pca_cc**: pca {"rep": "step:rna_prep_cc"} {"n_components": 30}
  - addresses: high_dimensional, cell_cycle_variation; answers: q3
  - reason: Same 30 components as the uncorrected PCA so the two effect-size runs differ only in cycle correction.
- **prot_prep**: preprocess {"modality": "protein"} {"normalize": false, "log1p": true, "n_top_features": null, "standardize": true}
  - addresses: targeted_panel; answers: q2, q3
  - reason: Only 4 proteins: keep all of them (no feature selection, no PCA) so the per-protein space is used directly for variation and effect sizes. No per-cell total normalization: dividing by the 4-protein total would turn a PD-L1 drop into apparent rises of the other three (the same reason the protein differential test uses per-cell means), so raw ADT counts are only log1p-transformed and standardized. Judgment call: residual per-cell ADT depth differences stay in this space; the alternative, a centered log-ratio, is also compositional across 4 features.
- **var_rna**: variation {"rep": "step:rna_pca"} {"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_scores"]}
  - addresses: batch_effect, cell_cycle_variation; answers: q3
  - reason: Replicate (R2 0.0517) and perturbation (0.07) explain similar shares of RNA variation in the profile; decomposing both together with the cycle scores against permutation baselines gives the size of each source for q3.
- **var_prot**: variation {"rep": "step:prot_prep"} {"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_scores"]}
  - addresses: batch_effect; answers: q3
  - reason: In protein, replicate explains 0.0683 against 0.1133 for perturbation; measuring both with permutation baselines (plus RNA-derived cycle scores) shows whether replicate is a comparable nuisance in the protein readout.
- **de_rna**: de {"modality": "rna", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "min_cells": 20}
  - addresses: weak_condition_signal, batch_effect, sparse_counts, other:tiny_replicate_groups; answers: q1, q4
  - reason: Replicates exist and are not confounded with perturbation (Cramer's V 0.073), so each perturbation can be tested against controls across replicates by pseudobulk; min_cells 20 per perturbation x replicate drops rep2 (73 and 4 cells spread over 26 groups) automatically, leaving three usable replicates, and library-size log-CPM fits the 18,649-gene counts.
- **de_prot**: de {"modality": "protein", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "min_cells": 20, "normalization": "per_cell_mean"}
  - addresses: targeted_panel, weak_condition_signal, batch_effect; answers: q2, q4
  - reason: With 4 proteins, dividing by the panel total would turn a PD-L1 drop into apparent rises of the other three, so per_cell_mean normalization is used; pseudobulk across replicates gives a replicate-level test and direction per protein for the 18 perturbations the profile already shows above null.
- **es_rna**: effect_size {"rep": "step:rna_pca", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "n_dims": 20, "n_perm": 200, "min_cells": 30}
  - addresses: weak_condition_signal, class_imbalance; answers: q1, q4
  - reason: Median shift 0.122 is small and group sizes range 48 to 2386, so a whole-transcriptome energy distance per perturbation with a replicate-stratified permutation null gives a size-aware effect measure that does not depend on per-gene power; min_cells 30 keeps SPI1 (48 cells) in.
- **es_rna_cc**: effect_size {"rep": "step:rna_pca_cc", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "n_dims": 20, "n_perm": 200, "min_cells": 30}
  - addresses: cell_cycle_variation, weak_condition_signal; answers: q3
  - reason: Identical settings on the cycle-corrected PCA: a perturbation whose energy distance drops after correction (12.5% of cells are in G2M) was partly a cycle effect; the comparison answers q3 directly.
- **es_prot**: effect_size {"rep": "step:prot_prep", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "n_dims": 4, "n_perm": 200, "min_cells": 30}
  - addresses: weak_condition_signal, targeted_panel; answers: q2, q4
  - reason: A joint 4-protein energy distance per perturbation gives one protein-level effect score whose ranking (not magnitude, since the spaces differ) can be set beside the RNA ranking for q4; n_dims 4 because there are only 4 proteins.
- **cpca_rna**: cpca {"rep": "step:rna_pca", "condition": "design:condition"} {"control": "control", "n_components": 10, "background_covariates": ["step:cc_scores"], "nuisance_groupings": ["batch:replicate"], "min_cells": 50}
  - addresses: weak_condition_signal, batch_effect, cell_cycle_variation; answers: q3, q1
  - reason: Replicate reaches R2 0.3332 on one PC; contrastive PCA with controls plus cycle scores as background tests whether perturbation structure survives once variation shared with controls is removed, and reports replicate R2 and held-out perturbation separation with and without it.
- **xmodal**: crossmodal {"reps": ["step:rna_pca", "step:prot_prep"]} {"labels": ["design:condition"], "cca_components": 4}
  - addresses: multimodal_paired, low_modality_agreement; answers: q4
  - reason: Cell-level kNN overlap is 0.0074 vs 0.0025 chance; retrieval and perturbation-label agreement between RNA and the 4-protein space against chance quantify how far the modalities share structure; cca_components 4 is the protein dimension.
- **umap_rna**: umap {"rep": "step:rna_pca"} {"color_by": ["batch:replicate", "design:condition"]}
  - addresses: batch_effect; answers: q3
  - reason: Replicate neighbourhood enrichment is 1.79; a picture coloured by replicate and perturbation illustrates what the variation metrics quantify. Visualization only.
- not used **probe**: The objective asks which perturbations differ from controls, not whether perturbation identity can be predicted per cell; with knockout dilution and 26 classes a classifier score would mostly measure guide-escape rate.
- not used **cluster**: THP-1 is a single cell line and condition silhouette is -0.0777, so clusters would not correspond to perturbations; direct contrasts to controls answer the question.
- not used **encode**: Both modalities are structured count matrices; no image or text inputs.
