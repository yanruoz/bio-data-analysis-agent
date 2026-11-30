# Slides: An AI agent that decides how to analyze biomedical data

8-minute talk: title + 8 slides, about 1 minute per slide. All numbers are from the final
runs (`reports/rocov2/generated_report_1/`, `reports/papalexi_eccite/generated_report_2/`,
`outputs/pbmc_multiome/plan.json`). Figures named below exist in those folders or in
`docs/report.pdf`.

---

## Title

**An AI agent that decides how to analyze biomedical data**
BIOS 774, Project 4. Repository: github.com/yanruoz/bio-data-analysis-agent

*Speaker notes:* One sentence: given a dataset and a goal in plain words, the agent decides
how the data should be analyzed, runs it, checks itself, and writes a report.

---

## 1. Problem and goal

- Input: a dataset (any modalities) and a free-text objective
- Output: a report that answers the objective, with every number traceable
- Hard part: not running methods, but choosing them for this data
  - replicates? controls? leakage? imbalance? weak signal?
- One command: `./run.sh <dataset> "<objective>"`

*Speaker notes:* Analysis pipelines usually fix the method first. Real datasets differ in
what goes wrong: a CRISPR screen has replicates and controls, a radiology collection has
captions that leak the label. The goal is an agent that finds these problems from the data
itself and picks methods that address them. It runs headless with Claude Code, with no
access to my notes or this talk.

---

## 2. Architecture

*Figure:* pipeline diagram (Figure 1 of `docs/report.pdf`).

- The language model decides and writes JSON; scripts compute every number
- Profile → objective → challenges → plan → run → read results → critic → report
- Validators block each stage until its JSON passes
- Critic is a separate agent that sees only files

*Speaker notes:* The key design rule is separating deciding from computing. The model reads
a data profile and five skill files, then writes objective.json, challenges.json and
plan.json. Each is checked by a validator script that returns errors the agent must fix. The
tools are deterministic and seeded. After the run, a critic that never sees the builder's
reasoning reviews the results, and the agent must answer every finding.

---

## 3. How challenges are identified

- Profiler measures the data; 17 rules with fixed thresholds fire with evidence
- The agent writes each challenge: evidence, severity, why it matters for this objective
- papalexi: **batch effect (high)**: replicate R² 0.0517 vs perturbation 0.07;
  kNN enrichment 1.79; Cramér's V 0.073 (not confounded, so adjustable)
- ROCOv2: **label leakage (high)**: 0.452 of captions name their own modality;
  labels were partly extracted from the captions
- Validator: every fired rule listed or dismissed; severity lowered at most one level

*Speaker notes:* The rules are deterministic, so challenge detection is reproducible. The
agent's job is interpretation: why this challenge matters for this objective. For papalexi,
replicate structure is almost as large as the effect we want, so per-cell p-values would be
wrong. For ROCOv2, a classifier fed captions would look near perfect and say nothing about
the images. The agent can also dismiss a rule with a reason, which we will see on PBMC.

---

## 4. How strategies are chosen

- Each plan step names the challenges it addresses, the questions it answers, its evidence
- **cPCA for weak signal plus replicate variation (papalexi):** median shift 0.122 control
  spreads (null 0.0747); "2,386 control cells carry the same replicate and cycle variation
  as perturbed cells, so they are a large background"
- **Pseudobulk because replicates exist:** counts summed per perturbation × replicate, tested
  across 3 replicates; the validator rejects per-cell tests when replicates exist
- **cPCA not chosen on PBMC:** "needs a background (control) condition; no condition
  grouping exists"; cell cycle dismissed (0.0469 vs 0.7281 for cell type)

*Speaker notes:* The skills map situations to tools but do not fix a pipeline. On papalexi,
the agent chose contrastive PCA because controls share the nuisance variation with perturbed
cells, which is exactly the case contrastive PCA is built for. It chose pseudobulk because
replicates exist, and a validator enforces that. On PBMC, with no controls, it left
contrastive PCA out and also dismissed the cell-cycle rule: regressing cycle from RNA only
would distort the RNA-versus-ATAC comparison it was asked to make.

---

## 5. How the agent is kept honest

- **Validators:** high-severity challenges covered; every question has a quantitative step;
  no "default" or "standard" as a reason
- **Critic:** 8 checks incl. pseudoreplication, leakage, gaps within the spread;
  8 findings on ROCOv2, 10 on papalexi, each answered in `critique_response.json`
- **Traced numbers:** `report.py` refuses untraced decimals, more than 3 significant figures,
  step ids in prose, repeated points, more than 15 pages
- **Generic skills:** a test fails if instructions name a dataset, gene or file

*Speaker notes:* An agent that writes its own report can overclaim. Each of these checks
targets a specific failure. The critic changed conclusions in both runs: on papalexi,
cell-level energy-distance hits without replicate support became candidates; on ROCOv2,
"captions are safe" became "leakage unmeasured by a model". The generic-skills test means
the choices on the last slide came from the data, not from instructions written for it.

---

## 6. papalexi results (CRISPR screen, RNA + 4 surface proteins)

*Figure:* `de_rna__n_de.png` or the contrastive PCA panel (Figure 2 of `docs/report.pdf`).

- Replicate-level DE (FDR < 0.05): JAK2 2369, IFNGR2 2253, IFNGR1 1707, SMAD4 1016,
  STAT1 886 genes; IRF1 3; 18 others none (sign-flip null 0)
- Protein: STAT1, JAK2, IFNGR2 lower PD-L1 (log2 FC about −1.07 to −1.31), also PD-L2, CD86
- Biology: losing the IFN-γ receptor or JAK–STAT signaling removes IFN-γ-induced PD-L1
- Cell cycle is not the driver: perturbation R² 0.0686 → 0.0656 after cycle regression
- cPCA: replicate R² 0.0668 → 0.0094; held-out separation 0.106 → 0.136 (chance 0.0417)

*Speaker notes:* The strongest hits are the interferon-gamma receptor and its JAK-STAT
pathway, and on protein they lower PD-L1, which is the regulation this screen was designed
to find. SMAD4 is the least expected strong hit. Contrastive PCA removed most replicate and
cycle variation, and the strongest knockouts split into two groups: one separated and one
overlapping controls, consistent with guides that did not produce a knockout.

---

## 7. ROCOv2 audit and PBMC robustness

*Figure:* `probe_body_region__per_class_f1.png` from generated report 1.

- ROCOv2 (audit before training a classifier):
  - labels, not split, drive image variation: modality R² 0.163, body region 0.217 (X-rays),
    split 0.0012
  - learnable from images: DINOv2 macro-F1 0.92 (modality), 0.785 (body region) vs majority
    0.0917, 0.0694
  - pitfalls: 79.3-fold imbalance; body region only for X-rays (0.728 unlabelled); captions
    name the label (0.452), reported as unmeasured, not absent
- PBMC (plan only, 2.0 min): no controls → no cPCA, DE or energy distance; cell cycle
  dismissed; per-modality clustering and cross-modal agreement chosen

*Speaker notes:* For ROCOv2 the agent quoted the general-domain encoder as the headline,
because the biomedical encoder was pretrained on figures from the same source. It could not
measure caption leakage with a model because no keyword baseline is on the menu, and it said
so instead of claiming the captions are safe. PBMC was not submitted; it shows the same
instructions lead to a different, sensible plan on data with no controls.

---

## 8. Strengths, limitations, implications

- Strengths: decisions are visible and checkable; adapts to data from generic instructions;
  the critic changed conclusions in both runs
- Limitations:
  - pseudobulk DE has no cell-cycle covariate
  - protein normalization across only 4 proteins is unstable
  - 3 usable replicates: large protein effects (IFNGR1 on PD-L1) miss significance
  - fixed tool menu: a missing test means an unanswered question
- Implication: the value is in the checks around the methods (replicate as the unit,
  baselines, independent critic, traceable numbers), which make automated analysis auditable

*Speaker notes:* The two weaknesses the critic found are real: the differential test cannot
adjust for cell cycle, and normalizing a 4-protein panel is fragile; the first run showed
false protein rises before the per-cell-mean option was added. For biomedical research, the
lesson is that an analysis agent is trustworthy only when a scientist can audit each decision
and each number, and the design here is built around that.
