# Analysis plan

**Objective:** Find which CRISPR perturbations change the transcriptome and surface proteins relative to non-targeting controls, separating perturbation effects from replicate and cell-cycle variation.

**Interpretation:** The user wants a ranked, evidence-backed list of which of the 25 targeted genes (design:condition, control = non-targeting guides) shift RNA expression and the four measured surface proteins away from control cells, so they can decide which perturbations to follow up. The ranking must not be driven by replicate (batch:replicate, the hashtag) or by cell-cycle phase, so those sources must be measured and accounted for, and the inference unit must be the replicate rather than the cell.

## Questions
- q1 (variation_sources): How much of the RNA and protein variation is explained by replicate and by cell-cycle phase, compared with perturbation identity, and does removing them change the perturbation signal?
- q2 (condition_effect): Which targeted genes change the transcriptome relative to non-targeting control cells, with replicate (not cell) as the unit of inference?
- q3 (condition_effect): Which targeted genes change the four surface proteins relative to non-targeting control cells, with replicate as the unit of inference?
- q4 (modality_agreement): Do the RNA and protein readouts agree on which perturbations have effects?

## Challenges
- **batch_effect** (high): Replicate explains 0.0517 of RNA variance and 0.0683 of protein variance, close to the 0.07 (RNA) explained by perturbation, and replicate neighborhoods are 1.79-fold enriched in RNA. Cell-level tests would count replicate noise as perturbation signal and inflate p-values; replicate must be the unit of inference (pseudobulk) and corrected for in embeddings. Low confounding (Cramer's V 0.073) means correction will not remove perturbation signal. Replicates rep2-tx (73 cells) and rep2-ctrl (4 cells) are too small to be pseudobulk units, so effectively 3 replicates remain.
- **cell_cycle_variation** (high): Cell-cycle scores explain 0.0604 of RNA variance and 0.1674 of PC1, about as much as perturbation explains of PC1 (0.164). Perturbations that change proliferation (for example MYC or BRD4 knockouts) would shift cycle-phase composition, so a raw shift could reflect phase differences rather than direct transcriptional effects; cycle effects must be measured and regressed out in a sensitivity comparison. Whether PC1 is shared by cycle and perturbation is not settled by the profile.
- **weak_condition_signal** (high): 21 of 25 perturbations exceed the RNA null (q95 0.0747) but the median shift is only 0.122 of control spread, and the top effects (STAT1 0.805) are far larger than most. Plain PCA/UMAP will not separate most perturbations, so effects must be judged by per-perturbation DE and shift statistics against a null, not by visual clustering. The description notes that unedited cells carrying a targeting guide dilute average effects, so small shifts may underestimate true knockout effects.
- **multimodal_paired** (high): RNA and protein are measured in the same cells, and the objective asks about both. They must be analyzed per modality with the same contrasts so the perturbation calls can be compared; integrating 18,649 genes with 4 proteins into one embedding would let RNA dominate and hide protein-only effects.
- **targeted_panel** (medium): Only 4 proteins are measured, so dimension reduction or clustering of the protein modality is meaningless; protein effects must be per-protein effect sizes and replicate-level tests against controls.
- **low_modality_agreement** (medium): Cell-level neighborhoods overlap only 0.0074 against chance 0.0025, expected given the 4-protein panel. Agreement should therefore be judged at the perturbation level (do the same perturbations shift both modalities), not cell neighborhoods; low cell-level overlap is not evidence that the modalities disagree on perturbation effects.
- **class_imbalance** (medium): Perturbation sizes range from 1,341 cells (IFNGR1) to 48 (SPI1). Per-perturbation DE power depends on cell count, so a perturbation with few DE genes may be underpowered rather than inert; rankings must report group size and use effect sizes, and SPI1 split over 3 replicates gives about 16 cells per pseudobulk sample.
- **sparse_counts** (medium): 82% zeros in raw integer UMI counts: embeddings need depth normalization and log transform, and DE should run on summed counts per replicate (pseudobulk) with a count model rather than Gaussian tests on raw values.
- **high_dimensional** (medium): 18,649 genes: shift and embedding computations need highly variable gene selection and PCA; DE across all genes needs multiple-testing correction per perturbation.

## Steps
- **cc_scores**: cell_cycle {"modality": "rna"} {}
  - addresses: cell_cycle_variation; answers: q1
  - reason: Cycle scores explain 0.0604 of RNA variance and 40/43 S and 54/54 G2M genes are present, so per-cell S and G2M scores can be computed reliably; they are needed as covariates to measure cycle variation and to regress it out in a sensitivity representation.
- **rna_pre**: preprocess {"modality": "rna"} {"normalize": true, "log1p": true, "n_top_features": 2000, "standardize": true}
  - addresses: sparse_counts, high_dimensional; answers: q1, q2
  - reason: Raw UMI counts with 82% zeros and 18,649 genes need depth normalization and log1p; 2,000 top-variance genes matches the profile's diagnostic space (n_features_used 2000), so results are comparable with the profile's condition-shift and replicate statistics.
- **rna_pca**: pca {"rep": "step:rna_pre"} {"n_components": 30}
  - addresses: high_dimensional; answers: q1, q2
  - reason: 30 components, as in the profile diagnostic space (24.3% variance), give the space where replicate, cycle and perturbation R2 are compared and where energy distances are computed.
- **rna_pre_ccreg**: preprocess {"modality": "rna"} {"normalize": true, "log1p": true, "n_top_features": 2000, "standardize": true, "regress_out": ["step:cc_scores"]}
  - addresses: cell_cycle_variation; answers: q1, q2
  - reason: Cycle scores explain 0.1674 of PC1, as much as perturbation (0.164); a representation with cycle scores regressed out lets us check whether perturbation effects survive once cycle variation is removed (q1 sensitivity). Judgment call: regressing out could also remove real perturbation effects on proliferation, so this is a comparison, not a replacement of the uncorrected analysis.
- **rna_pca_ccreg**: pca {"rep": "step:rna_pre_ccreg"} {"n_components": 30}
  - addresses: cell_cycle_variation; answers: q1, q2
  - reason: Same 30 components as rna_pca so effect sizes before and after cycle regression are computed in equally sized spaces.
- **prot_pre**: preprocess {"modality": "protein"} {"normalize": false, "log1p": true, "n_top_features": null, "standardize": true}
  - addresses: targeted_panel; answers: q1, q3, q4
  - reason: Only 4 proteins with almost no zeros: keep all of them (no feature selection, no PCA). Revised after the critic: total-count scaling over only 4 proteins makes them compositional (a PDL1 drop shows up as rises in the other three), so raw ADT counts are log1p-transformed and standardized without per-cell total scaling. Judgment call: this leaves per-cell antibody capture differences in the data; the alternative (CLR or RNA-depth scaling) is not offered by the tool.
- **var_rna**: variation {"rep": "step:rna_pca"} {"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_scores"]}
  - addresses: batch_effect, cell_cycle_variation; answers: q1
  - reason: Puts perturbation (profile R2 0.07), replicate (0.0517) and cycle scores side by side in the same RNA space with permutation baselines, which is the q1 measurement.
- **var_rna_ccreg**: variation {"rep": "step:rna_pca_ccreg"} {"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_scores"]}
  - addresses: cell_cycle_variation; answers: q1
  - reason: Checks that regression removed cycle variance (cycle R2 should fall) and whether perturbation R2 is kept, which tells us whether cycle and perturbation share variation.
- **var_prot**: variation {"rep": "step:prot_pre"} {"groupings": ["design:condition", "batch:replicate"], "covariates": ["step:cc_scores"]}
  - addresses: batch_effect, cell_cycle_variation; answers: q1
  - reason: Protein replicate R2 (0.0683) is closer to perturbation R2 (0.1133) than in RNA; measuring both plus RNA-derived cycle scores in protein space shows whether cycle also moves surface protein levels.
- **de_rna**: de {"modality": "rna", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "min_cells": 20}
  - addresses: weak_condition_signal, batch_effect, sparse_counts; answers: q2, q4
  - reason: Pseudobulk DE (counts summed per perturbation x replicate, tested across replicates) makes replicate the inference unit, as required with replicate R2 0.0517. min_cells 20 drops rep2 pseudobulks (73 and 4 cells spread over 26 groups) and SPI1 (48 cells over 3 replicates) may fall below it in some replicates; that is reported rather than lowering the threshold, because pseudobulks of a handful of cells are noisy.
- **de_prot**: de {"modality": "protein", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "min_cells": 20}
  - addresses: targeted_panel, weak_condition_signal, batch_effect; answers: q3, q4
  - reason: With 4 proteins, per-protein replicate-level tests are the direct readout of surface protein change; same contrasts and replicate handling as de_rna so the two modalities' calls can be compared for q4.
- **es_rna**: effect_size {"rep": "step:rna_pca", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "n_dims": 20, "n_perm": 200, "min_cells": 30}
  - addresses: weak_condition_signal, class_imbalance; answers: q2, q4
  - reason: Energy distance per perturbation vs control with replicate-stratified permutations gives a multivariate effect size and a null that does not mix replicates; it complements DE counts, which depend on group size (48 to 1,341 cells). min_cells 30 keeps SPI1 (48).
- **es_rna_ccreg**: effect_size {"rep": "step:rna_pca_ccreg", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "n_dims": 20, "n_perm": 200, "min_cells": 30}
  - addresses: cell_cycle_variation; answers: q1, q2
  - reason: Same test after cycle regression: perturbations whose effect drops sharply are those whose raw shift is partly a cycle-composition shift.
- **es_prot**: effect_size {"rep": "step:prot_pre", "condition": "design:condition"} {"control": "control", "replicate": "batch:replicate", "n_dims": 4, "n_perm": 200, "min_cells": 30}
  - addresses: weak_condition_signal, targeted_panel; answers: q3, q4
  - reason: Joint 4-protein energy distance per perturbation with the same permutation scheme as es_rna, so RNA and protein effect calls are on a comparable footing for q4; n_dims 4 because there are only 4 proteins.
- **cpca_rna**: cpca {"rep": "step:rna_pca", "condition": "design:condition"} {"control": "control", "n_components": 10, "background_covariates": ["step:cc_scores"], "nuisance_groupings": ["batch:replicate"], "min_cells": 50}
  - addresses: weak_condition_signal, batch_effect, cell_cycle_variation; answers: q1, q2
  - reason: Removes directions of variance shared with controls (which carry replicate and cycle variation) and reports whether replicate R2 falls and held-out perturbation separation rises compared with PCA, a direct test of separating perturbation from nuisance. min_cells 50 excludes SPI1 (48) from the foreground; that is stated as a limitation.
- **umap_rna**: umap {"rep": "step:rna_pca"} {"color_by": ["design:condition", "batch:replicate"]}
  - addresses: batch_effect; answers: q1
  - reason: One picture of RNA structure colored by perturbation and replicate, to illustrate the variation measured by var_rna; visualization only.
- **xmod**: crossmodal {"reps": ["step:rna_pca", "step:prot_pre"]} {"labels": ["design:condition"], "cca_components": 4}
  - addresses: multimodal_paired, low_modality_agreement; answers: q4
  - reason: Paired RNA and protein in the same cells: measures cell-level retrieval and perturbation-label agreement between modalities against chance. cca_components 4 because protein has only 4 features. Cell-level agreement is expected to be low (profile kNN overlap 0.0074); the perturbation-level answer to q4 comes from comparing the de/effect_size calls, this step only checks the cell-level picture.
- not used **probe**: The objective asks which perturbations differ from control, not whether guide identity is predictable; a classifier over 26 imbalanced groups would mostly reflect the few strong perturbations.
- not used **cluster**: Perturbation silhouette is negative (-0.0777 in RNA) so unsupervised clusters would not correspond to perturbations; effects are tested directly against controls.
- not used **encode**: No image or text modality; both modalities are count matrices.
