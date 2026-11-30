## Summary

At replicate level, five knockouts clearly change the transcriptome: JAK2, IFNGR2, IFNGR1, SMAD4 and STAT1. Pseudobulk differential expression (DE, counts summed per perturbation and replicate, tested across the 3 usable replicates) found 2369, 2253, 1707, 1016 and 886 genes at false discovery rate (FDR) below 0.05 for these five. The sign-flip null median was 0 for every perturbation. IRF1 had 3 genes, which is weak evidence, and the other 18 testable perturbations had none.

For surface proteins, the same IFN-gamma pathway knockouts (JAK2, IFNGR1, IFNGR2, STAT1) plus BRD4 change the four measured proteins at replicate level. The clearest signal is a drop in PDL1 (for example log2 fold change -0.604 for JAK2, q 0.027125).

Replicate and cell cycle are real sources of variation but do not drive these calls. In the RNA principal component analysis (PCA) space, replicate explains R² (fraction of variance explained) 0.0513 and cell-cycle scores 0.0627, next to 0.0686 for perturbation (permutation 95th percentiles 0.0005, 0.0004 and 0.0035). After regressing out cell cycle, the perturbation R² was 0.0656 and the five strongest effects stayed the strongest.

The two modalities agree on the four strongest IFN-gamma pathway hits and disagree on SMAD4 (RNA only) and BRD4 (protein only). No formal overlap statistic was computed.

## Challenges found

The challenges that mattered most were replicate structure, cell-cycle variation and a weak condition signal. Replicate R² in RNA (0.0517 in the profile) is close to the perturbation R² (0.07), so cell-level tests would count replicate noise as signal. Replicate is only weakly confounded with perturbation (Cramer's V 0.073), so pseudobulk across replicates is a valid design. Cell-cycle scores explain 0.1674 of the first principal component, as much as perturbation does (0.164). Only 21 of 25 perturbations exceed the profile's shift null, and the median shift is 0.122, so most effects are small.

The protein panel has only 4 features. This made per-protein tests the right readout, but it also caused the normalization problem described in the Critic section.

## Analysis plan and decisions

- Inference unit: replicate. de_rna and de_prot (pseudobulk differential tests) sum counts per perturbation and replicate and pair each perturbation with control within replicate. The alternative, per-cell tests, would treat about 20,000 cells as independent. Replicates rep2-tx (73 cells) and rep2-ctrl (4 cells) fall below the 20-cell minimum, which leaves rep1-tx, rep3-tx and rep4-tx.
- Cell cycle: cc_scores (per-cell S and G2/M scores) were measured as a covariate in var_rna (variance decomposition). They were also regressed out in a parallel representation (rna_pre_ccreg, rna_pca_ccreg) used for var_rna_ccreg and es_rna_ccreg. This is a judgment call. Regressing out could remove real effects on proliferation, so it was used as a sensitivity comparison, not as a replacement.
- Effect sizes: es_rna, es_rna_ccreg and es_prot compute the energy distance (a multivariate distance between the perturbed and control cell distributions) of each perturbation from control. They are used to rank effects. Their permutation q-values treat cells as the unit, so they are not replicate-level evidence.
- Nuisance removal: cpca_rna (contrastive PCA, which finds directions that vary in perturbed cells but not in controls) checks whether perturbation structure survives once variation shared with controls is removed.
- Protein preprocessing: prot_pre keeps all 4 proteins without PCA. After the critic's review it was rerun without per-cell total scaling (see Critic).
- Modality agreement: xmod (canonical correlation analysis (CCA) based cross-modal retrieval) measures cell-level agreement. Not used: probe (guide identity prediction is not the question), cluster (perturbation silhouette is -0.0777, so clusters would not match perturbations) and encode (no image or text data).

## Results

q1, variation sources. In RNA, perturbation (R² 0.0686), cell-cycle scores (0.0627) and replicate (0.0513) all exceed their permutation baselines, and the three are of similar size. Regressing out cell cycle removed it (R² 0.0002 vs baseline 0.0003) while perturbation R² stayed at 0.0656 and replicate at 0.054. No spread was estimated, so this is "no clear difference" in perturbation signal, not a demonstrated gain.

Energy distances barely changed after cycle regression: STAT1 9.0109 to 7.6656, JAK2 6.2225 to 5.7464, IFNGR2 6.1786 to 5.7369, IFNGR1 5.1649 to 5.0732, SMAD4 2.9653 to 2.721. The ranking of the strongest effects is the same.

In protein space, perturbation (R² 0.0529) and replicate (0.05) are of similar size, and cell cycle is small (0.0025). Contrastive PCA cut replicate R² from 0.0668 to 0.0094 and cycle R² from 0.0692 to 0.0097. It also raised held-out perturbation k-nearest-neighbour (kNN) macro-F1 (the mean F1 over perturbations) from 0.1057 to 0.1363 (chance 0.0417). The drop in nuisance R² is partly built into the method, because controls carry that variation.

q2, transcriptome (primary). Of the 24 perturbations testable at replicate level, 6 had more DE genes than the null. These were JAK2 (2369), IFNGR2 (2253), IFNGR1 (1707), SMAD4 (1016), STAT1 (886) and IRF1 (3), out of 12796 genes tested. The targeted gene's own transcript was reduced for STAT1 (log2 fold change -2.276, q 0.023) and JAK2 (-2.036, q 0.0086). It was not reduced for IFNGR1 (-0.015, q 0.9301), even though IFNGR1 had 1707 DE genes. This is consistent with knockouts that act through protein loss rather than mRNA decay.

By energy distance, MYC (1.5803 vs a control-vs-control value of 0.3827), CUL3 (1.3844), IRF1 (1.1986), BRD4 (1.038) and STAT2 (0.8725) also move away from control. They had 0 DE genes (IRF1 had 3), so they are candidates, not replicate-confirmed hits. MYC (109 cells) and CUL3 (274) are likely underpowered at 3 replicates. SPI1 (48 cells) had only 1 replicate with enough cells and could not be tested.

q3, surface proteins. de_prot calls JAK2 and IFNGR1 and IFNGR2 (4 of 4 proteins each), STAT1 (3) and BRD4 (3). In all four IFN-gamma pathway knockouts, PDL1 is the protein that falls: IFNGR1 -0.565 (q 0.047558), IFNGR2 -0.545 (q 0.030889), STAT1 -0.474 (q 0.027105). The accompanying rises in CD86 and CD366 are probably artifacts of normalizing over 4 proteins (Critic, finding 1). BRD4 moves the other way, with PDL1 0.238 (q 0.008389) and CD86 -0.429 (q 0.026337).

The CD86 knockout lowered CD86 (-0.693) but not significantly (q 0.1153). The PDCD1LG2 knockout lowered its protein PDL2 (-0.405, q 0.192488), also not significant. With raw protein counts (the corrected prot_pre), energy distance ranks JAK2 (0.5961), IFNGR2 (0.5757), STAT1 (0.3662) and IFNGR1 (0.3235) first, followed by PDCD1LG2 (0.151 vs 0.0131), IRF1, CMTM6, CD86, CUL3 and BRD4. These are cell-level rankings.

q4, modality agreement. At cell level, agreement is weak but above chance: CCA retrieval recall@10 (the fraction of cells whose true partner is among the 10 nearest matches) was 0.0121 vs chance 0.0024. Perturbation-label agreement of cross-modal neighbours was 0.0752 vs chance 0.0507. At perturbation level, both replicate-level analyses call JAK2, IFNGR1, IFNGR2 and STAT1. SMAD4 changes RNA only (1016 genes, no protein call) and BRD4 changes proteins only (no RNA DE genes). No overlap or rank-correlation statistic was computed, so this answer is descriptive.

FIGURE: figures/de_rna__n_de.png | Five perturbations (JAK2, IFNGR2, IFNGR1, SMAD4, STAT1) carry almost all replicate-level DE genes. Every other perturbation is at or near the null.
FIGURE: figures/es_rna__edist.png | The energy-distance ranking agrees with DE for the strongest effects and adds smaller, cell-level candidates (MYC, SPI1, CUL3, IRF1, BRD4, STAT2).
FIGURE: figures/de_prot__log2fc_heatmap.png | PDL1 falls in the IFN-gamma pathway knockouts. The matching rises in the other proteins are probably a normalization artifact.
FIGURE: figures/cpca_rna__cpca.png | Once control-shared variation is removed, STAT1, JAK2 and IFNGR2 cells separate from controls. In plain PCA they overlap.

## Critic

The critic rated the run not ready and made 9 findings. The protein fix described below was made after the critique, so the critique's protein numbers refer to the first run.

- Finding 1, high: total-count normalization over 4 antibody tags creates compositional artifacts. This showed a step was wrong, so it got the one bounded fix: prot_pre was rerun without per-cell total scaling, followed by var_prot, es_prot and xmod. de_prot normalizes inside the tool and could not be changed through the plan. Its PDL1 decreases are therefore reported as the main protein finding, its rises in other proteins are treated as unreliable, and this is stated as a limitation.
- Finding 2, high: the effect_size q-values use cells as the unit. Agreed. In this report energy distances only rank effects, and only de_rna and de_prot calls count as replicate-level hits.
- Finding 3, high: q4 has no perturbation-level metric. Agreed. The answer above is a descriptive comparison of calls, with no statistic. This is a limitation.
- Finding 4, medium: with 3 replicates the sign-flip null is 0 by construction. Agreed. IRF1 (3 genes) is called weak evidence.
- Finding 5, medium: the before/after cell-cycle comparisons have no spread. Agreed. They are reported as no clear difference.
- Finding 6, medium: SPI1 and MYC rest on too few cells. SPI1 is reported as untestable at replicate level and MYC as underpowered.
- Finding 7, medium: cell-cycle correction was not applied to pseudobulk DE. The menu's de tool has no covariate option, so this remains a limitation. The cycle-regressed energy distances suggest the large effects are not cycle-driven.
- Finding 8, low: the protein on-target check misses PDL2 because of naming. Reported by hand in q3 above.
- Finding 9, low: the contrastive PCA nuisance drop is partly built into the method, and its alpha was chosen on one split. Stated in q1.

## Limitations

- Only 3 replicates are usable, so replicate-level power is low. Perturbations with fewer cells (SPI1 48, MYC 109, CUL3 274, BRD4 341) can have real effects and still 0 DE genes.
- A targeting guide does not guarantee a knockout, as the data description notes. All effects are averages over edited and unedited cells, so they likely underestimate per-cell knockout effects.
- de_prot normalizes the 4 proteins by their total, which makes them compositional. Only the dominant change (PDL1) should be read directly.
- Pseudobulk DE was not adjusted for cell cycle. Cycle effects were only checked through variance and energy-distance sensitivity runs.
- No spread (bootstrap or repeated subsamples) was estimated for R² or energy distance. Small before/after differences cannot be interpreted.
- Agreement between RNA and protein at perturbation level was compared by eye, without a statistic.
- Only 4 proteins were measured, and all usable cells were IFN-gamma stimulated. The data say nothing about other surface proteins or about unstimulated cells.

## Recommendations

- Treat JAK2, IFNGR1, IFNGR2 and STAT1 as confirmed regulators of both the IFN-gamma transcriptional response and PDL1 surface levels, and SMAD4 as a confirmed RNA-only effect. Follow up BRD4 as a protein-level PDL1 effect with no detected transcriptome change.
- Re-test MYC, CUL3, IRF1, STAT2 and SPI1 with more cells or replicates. They are cell-level candidates that the 3-replicate pseudobulk could not confirm.
- Re-analyse protein with centered log-ratio normalization and add a perturbation-level overlap statistic between RNA and protein calls with a permutation null.
- Classify cells as edited or unedited (for example by a perturbation signature score) before DE. This would reduce dilution from unedited cells and may reveal effects in the weaker perturbations.
