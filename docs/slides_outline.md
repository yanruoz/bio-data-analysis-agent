# Slide outline: build instructions

## Header

- **Talk title:** An AI agent that decides how to analyze biomedical data
- **Speaker:** Yanruo Zhang
- **Course:** BIOS 774, Project 4
- **Length:** 8-minute talk; title slide + 8 slides
- **Grading (quoted):** "machine-learning aspects and implications in biomedical research;
  understanding of the subject matter; ability to communicate complex ideas; integration of ML
  techniques in biomedicine"
- **Deliverable:** a static `presentation.pdf`, 16:9 (no animations or transitions)
- **Repository:** github.com/yanruoz/bio-data-analysis-agent

## Rules for the slide builder

- Use each slide's **Title** as written. It states the takeaway.
- **On screen** is the full slide text. It holds at most 3 numbers; do not add more. Gene,
  protein, model and metric names that contain digits (JAK2, PD-L1, DINOv2, R², log2, F1) and
  project labels (P1, P2, P3) are names, not numbers. Numbers inside a figure do not count.
- **Figure:** exactly one per content slide, from the path given (relative to the repository
  root). Do not redraw data figures or edit their values. The title slide has no figure.
- **Speaker notes** go in the notes, not on the slide. Aim for about 50 seconds per slide.
- Use only numbers listed in **Facts** (end of this file). Do not compute, round further or add
  numbers. A page number is fine.

---

## Title slide

**An AI agent that decides how to analyze biomedical data**
Yanruo Zhang · BIOS 774, Project 4

*Speaker notes:* Given a dataset and a goal in plain words, the agent decides how the data
should be analyzed, runs the analysis, checks itself, and writes a report.

---

## Slide 1

**Title:** The analysis choice decides whether a biological signal is visible

**On screen:**
- Input: any dataset + an objective in plain words
- Hard part: choosing methods for *this* data
- Replicates? Controls? Leakage? Imbalance? Weak signal?

**Figure:** `reports/papalexi_eccite/generated_report_2/figures/cpca_rna__cpca.png`
(left: PCA, strongest knockouts overlap controls; right: contrastive PCA, many separate)

*Speaker notes:* These are the same cells from a CRISPR screen. In ordinary PCA, cells with the
strongest knockouts overlap the controls. In contrastive PCA many of them form a separate
group. A fixed pipeline picks the method before seeing the data, but datasets fail in different
ways: a screen has replicates and controls, a radiology collection has captions that leak the
label. The goal is an agent that finds these problems from the data and chooses methods that
address them. It runs with one command and writes a report.

---

## Slide 2

**Title:** The language model decides, deterministic scripts compute

**On screen:**
- Model writes decisions as JSON; validators check each one
- Scripts compute every number
- A separate critic reviews the results
- Tools and harness reuse Projects 1–3

**Figure:** `docs/figures/architecture.png`

*Speaker notes:* The pipeline goes from profile to objective, challenges, plan, tool runs,
reading results, critic, and report. Blue boxes are model decisions, gray boxes are scripts,
orange boxes are checks that block progress. The tools build on earlier projects: Project 1
supplies preprocessing, PCA, UMAP and clustering; the run harness comes from Project 2; the
frozen image and text encoders come from Project 3, copied at a pinned commit and called
through a JSON adapter. The diagnostics, differential test, effect size and contrastive PCA
are new in this project. The model is Claude Code running headless.

---

## Slide 3

**Title:** Challenges are detected from the data, with evidence, before any method is chosen

**On screen:**
- 17 rules with fixed thresholds fire on profile measurements
- CRISPR screen: replicate R² 0.0517 vs perturbation R² 0.07 (data profile)
- Radiology: captions name their own label (label leakage)
- The agent writes why each challenge matters for the objective

**Figure:** `reports/papalexi_eccite/generated_report_2/figures/var_rna__variation.png`
(caption it: "Later variance-decomposition step: condition, cell cycle and replicate are of
similar size")

*Speaker notes:* A profiler measures the data and rules fire with the measured values. R²
here is the share of variance explained by a grouping. The slide numbers come from the data
profile, which is what the rule fired on. The figure comes from a later step, the variance
decomposition, computed in the analysis representation, so its values differ slightly. In the
radiology collection, 0.452 of captions name their own imaging modality, so a model fed
captions would look accurate without reading the image. The agent may lower a severity by one
level or dismiss a rule with a reason, and a validator rejects a fired rule that is neither
listed nor dismissed.

---

## Slide 4

**Title:** The agent picks contrastive PCA only when controls can absorb nuisance variation

**On screen:**
- Weak signal + replicate variation + controls → contrastive PCA
- Replicates exist → pseudobulk testing, not per-cell tests
- No control group (radiology, blood cells) → no contrastive PCA
- Median perturbation shift 0.122 control spreads (null 0.0747)

**Figure:** `docs/figures/cpca_schematic.png`
(schematic with synthetic points: control cells are the background, perturbed cells the
foreground; the shared nuisance direction has high variance in both, so ordinary PCA picks it;
the contrastive direction has high foreground and low background variance)

*Speaker notes:* Most perturbations are weak: the median shift is barely above what two random
control subsets show. Contrastive PCA looks for directions that vary a lot in perturbed cells
and little in controls. The agent's own reason was that the 2386 control cells carry the same
replicate and cell-cycle variation as perturbed cells. In the real data, in the contrastive PCA
input space, replicate R² fell from 0.0668 to 0.0094. For testing, counts are summed per
perturbation and replicate and compared across 3 usable replicates, because cells from one
replicate are not independent; the validator rejects per-cell tests when replicates exist. On
a blood-cell dataset with RNA and chromatin data, used only as a planning check, the agent left
contrastive PCA out because there is no control condition.

---

## Slide 5

**Title:** Independent checks changed the conclusions

**On screen:**
- Critic: a separate agent that sees only the files
- Cell-level effect test called 11 hits; 5 lacked replicate support
- Those 5 were downgraded to candidates
- Every report number traces to a file

**Figure:** `reports/papalexi_eccite/generated_report_2/figures/es_rna__edist.png`
(caption it: "Blue: cell-level permutation test calls a difference")

*Speaker notes:* An agent that writes its own report can overclaim, so there are four guards.
Validators block each stage until its file passes, and reject reasons like "standard choice".
The critic never sees the builder's reasoning; it made 10 findings on the CRISPR screen and 8
on the radiology data, and the agent had to answer each one. The chart shows the main catch:
this energy-distance test treats cells as independent, so hits without support from the
replicate-level test are not reported as findings. On radiology, "captions are safe" became
"leakage not measured by a model". The report builder refuses numbers that match no file, and
a test keeps dataset, gene and file names out of the agent's instructions.

---

## Slide 6

**Title:** CRISPR screen: interferon-γ pathway knockouts drive the clearest changes

**On screen:**
- Replicate-level hits led by JAK2, IFNGR2, IFNGR1, SMAD4, STAT1
- JAK2: 2369 genes changed; the other 18 tested: no DE genes
- STAT1, JAK2, IFNGR2 knockouts lower PD-L1 protein
- Cell-cycle regression leaves the perturbation share almost unchanged

**Figure:** `reports/papalexi_eccite/generated_report_2/figures/de_rna__n_de.png`

*Speaker notes:* The data are 25 targeted genes, RNA plus 4 surface proteins, in
interferon-γ-stimulated cells. DE means differentially expressed, here at false discovery rate
below 0.05. The counts are JAK2 2369, IFNGR2 2253, IFNGR1 1707, SMAD4 1016 and STAT1 886. IRF1
has only 3, and the other 18 tested perturbations have no DE genes. On protein, STAT1, JAK2 and
IFNGR2 knockouts lower PD-L1 by a log2 fold change of about -1.07 to -1.31. This fits known
biology: without the interferon-γ receptor or its JAK-STAT signaling, cells lose
interferon-induced PD-L1, an immune checkpoint protein. In the variance decomposition,
perturbation R² was 0.0686 before and 0.0656 after cell-cycle regression. In the contrastive
PCA picture from the first slide, some knockout cells still overlap controls, which is
consistent with guides that did not produce a knockout.

---

## Slide 7

**Title:** Radiology audit: labels are learnable from images, but a naive model can be misled

**On screen:**
- General-purpose image encoder: modality macro-F1 0.92, body region 0.785
- Traps: strong class imbalance; body region labeled only for X-rays
- Captions name the label; its effect on a model was not measured
- Biomedical encoder may have seen these figures in pretraining

**Figure:**
`reports/rocov2/generated_report_1/figures/probe_body_region__per_class_f1.png`
(per-class F1 for body region; breast rests on very few test images)

*Speaker notes:* The objective was to audit the data before training a classifier. Macro-F1 is
F1 averaged equally over classes. The scores come from a logistic probe on DINOv2, a
general-purpose encoder; majority-class baselines are 0.0917 for modality and 0.0694 for body
region. The agent chose DINOv2 for the headline because the biomedical encoder was trained on
figures from the same source. Chest is easy; spine, pelvis and upper limb are hard. Imbalance
reaches 79.3-fold for body region, and 0.728 of images have no body-region label. Variation in
the images follows the labels, not the train/test split: in the variance decomposition,
modality R² is 0.163 and split R² is 0.0012.

---

## Slide 8

**Title:** An analysis agent is useful when a scientist can audit it

**On screen:**
- Adapts from generic instructions; decisions are visible
- Limits: no cell-cycle covariate in the differential test
- 4-protein normalization is unstable
- 3 replicates miss large effects, such as IFNGR1 on PD-L1

**Figure:** `reports/papalexi_eccite/generated_report_2/figures/de_protein__log2fc_heatmap.png`
(point to the IFNGR1 row: strong PD-L1 loss, no significance star)

*Speaker notes:* The strengths are that every decision cites evidence, the same instructions
gave different sensible plans on different data, and the critic changed conclusions. The
limits are real. The differential test cannot adjust for cell cycle. Normalizing a panel of
only 4 proteins is fragile: dividing by the panel total created false rises in an early run,
and the per-cell-mean option used now still leaves antibody depth differences. With 3 usable
replicates, IFNGR1 shows a PD-L1 loss as large as the others but is not significant. The tool
menu is fixed, so a missing test means an unanswered question, and the rule thresholds are
untested beyond the datasets used in development. For biomedical research, the value lies in
the checks around the methods: the replicate as the unit of inference, a baseline for every
metric, an independent critic and traceable numbers.

---

## Facts

Every number allowed on the slides or in the notes. Paths: `P/` =
`reports/papalexi_eccite/generated_report_2/`, `R/` = `reports/rocov2/generated_report_1/`.
JSON keys are separated by ` > `. Values are rounded to 3 significant figures (counts exact).

| Value | Meaning | Source: file | Key or section |
|---|---|---|---|
| 8 | talk length in minutes; content slides | this file | Header |
| 50 | seconds per slide (pacing guide) | this file | Rules |
| 16:9 | slide format | this file | Header |
| 3 | maximum numbers on a slide | this file | Rules |
| 1–3 | course projects reused | `docs/report.tex` | Table 1 caption (P1, P3); `docs/PROGRESS.md`, M0 (P2 harness) |
| 17 | challenge rules | `docs/report.tex` | Section 2 |
| 0.0517 | replicate R², data profile, RNA | `P/metrics/profile.json` | modalities > rna > group_structure > batch:replicate > variance_explained_by_group |
| 0.07 | perturbation R², data profile, RNA | `P/metrics/profile.json` | modalities > rna > group_structure > design:condition > variance_explained_by_group |
| 0.122 | median perturbation shift, control spreads | `P/metrics/profile.json` | modalities > rna > condition_signal > median_shift |
| 0.0747 | control-subset null, 95th percentile | `P/metrics/profile.json` | modalities > rna > condition_signal > null_shift_q95 |
| 2386 | control cells | `P/metrics/profile.json` | groupings > design:condition > counts > control |
| 25 | targeted genes | `P/metrics/profile.json` | design > n_conditions_excluding_control |
| 4 | surface proteins | `P/metrics/profile.json` | modalities > protein > n_features |
| 3 | usable replicates | `P/metrics/results/de_rna.json` | details > replicates_used (length) |
| 0.0668 | replicate R², contrastive PCA input space, before (alpha = 0) | `P/metrics/summary.json` | cpca_rna.nuisance_r2__batch:replicate > baseline |
| 0.0094 | replicate R², after contrastive PCA | `P/metrics/summary.json` | cpca_rna.nuisance_r2__batch:replicate > value |
| 11 | perturbations called by the cell-level energy-distance test | `P/findings.md` and `P/figures/es_rna__edist.png` | critic response: "5 of 11 hits lack pseudobulk support" in `P/metrics/critique_response.json` |
| 5 | of those, without replicate-level support | `P/metrics/critique_response.json` | first entry, finding_title |
| 10 | critic findings, CRISPR screen | `P/metrics/critique.json` | findings (length) |
| 8 | critic findings, radiology | `R/metrics/critique.json` | findings (length) |
| 4 | guards named in slide 5 notes (validators, critic, traced numbers, generic instructions) | `docs/report.tex` | Section 4 |
| 0.05 | false discovery rate threshold | `P/findings.md` | Summary |
| 2369 | JAK2 DE genes | `P/metrics/results/de_rna.json` | details > per_condition > JAK2 > n_de_fdr05 |
| 2253 | IFNGR2 DE genes | `P/metrics/results/de_rna.json` | details > per_condition > IFNGR2 > n_de_fdr05 |
| 1707 | IFNGR1 DE genes | `P/metrics/results/de_rna.json` | details > per_condition > IFNGR1 > n_de_fdr05 |
| 1016 | SMAD4 DE genes | `P/metrics/results/de_rna.json` | details > per_condition > SMAD4 > n_de_fdr05 |
| 886 | STAT1 DE genes | `P/metrics/results/de_rna.json` | details > per_condition > STAT1 > n_de_fdr05 |
| 3 | IRF1 DE genes | `P/metrics/results/de_rna.json` | details > per_condition > IRF1 > n_de_fdr05 |
| 18 | other tested perturbations with no DE genes | `P/findings.md` | Summary |
| -1.07 | STAT1 knockout, PD-L1 log2 fold change | `P/metrics/results/de_protein.json` | details > per_condition > STAT1 > log2fc_all > PDL1 |
| -1.31 | JAK2 knockout, PD-L1 log2 fold change | `P/metrics/results/de_protein.json` | details > per_condition > JAK2 > log2fc_all > PDL1 |
| 0.0686 | perturbation R², variance decomposition, before cell-cycle regression | `P/metrics/summary.json` | var_rna.r2__design:condition > value |
| 0.0656 | perturbation R², variance decomposition, after regression | `P/metrics/summary.json` | var_rna_ccreg.r2__design:condition > value |
| 0.452 | captions naming their own modality | `R/metrics/profile.json` | modalities > caption > label_mentions > label:modality > fraction_text_contains_own_label |
| 0.92 | modality macro-F1, DINOv2 logistic probe (stored as 0.9195; written 0.92, as in the report) | `R/metrics/summary.json` | probe_modality.macro_f1__enc_image_dino__logistic > value |
| 0.785 | body-region macro-F1, DINOv2 logistic probe | `R/metrics/summary.json` | probe_body_region.macro_f1__enc_image_dino__logistic > value |
| 0.0917 | modality majority-class baseline | `R/findings.md` | Summary |
| 0.0694 | body-region majority-class baseline | `R/findings.md` | Summary |
| 79.3 | body-region imbalance, fold | `R/metrics/profile.json` | groupings > label:body_region > imbalance_ratio |
| 0.728 | images without a body-region label | `R/metrics/profile.json` | groupings > label:body_region > missing_fraction |
| 0.163 | modality R², variance decomposition, image embeddings | `R/metrics/summary.json` | var_image.r2__label:modality > value |
| 0.0012 | train/test split R², variance decomposition, image embeddings | `R/metrics/summary.json` | var_image.r2__split > value |

Background claims that are not numbers (interferon-γ stimulation, PD-L1 biology, guides without
a knockout, pretraining overlap, the early-run false protein rises) are in `docs/report.tex`
Sections 5 and 6 and in the two `findings.md` files. The blood-cell planning check (PBMC) is
reported in `docs/report.tex` Section 3 only, because its output folder is not committed.
