# Progress log

## Sun Nov 22 (M0)
- scPerturb dataset chosen: PapalexiSatija2021_eccite (RNA + 4 surface proteins).
  Downloaded from Zenodo 13350497 and md5-verified with `scripts/fetch_data.py`.
  Facts checked on the real files: 20,729 cells; 18,649 genes; 25 targeted genes
  (3-4 guides each) + 2,386 non-targeting controls; replicates rep1/rep3/rep4
  (rep2 has 77 cells); replicate not confounded with perturbation.
- rocov2 and pbmc_multiome data and the rocov2 frozen-embedding cache cloned
  (`cp -c`) from P3; their DATA_DESCRIPTION.md files copied unchanged.
- P2 harness copied: run.sh, bin/, settings, tests/test_settings.py (+ P4 denies
  for docs/, resources/, README.md, CLAUDE.md, scripts/, cache/, tools/).
- fetch_data.py rewritten (stdlib only, multi-file `## Files`, md5 or sha256)
  because P2's handled a single file; P3's is not copied before the sync.

## Sun Nov 22 (M1)
- `scripts/loaders.py`: new multi-modality loader (h5ad per modality, parquet
  image/text), `## Loading` keys modality/label/design/batch/qc/id_column/split.
  `first_code_of` = first code in the list that the map names (P3 semantics).
- `scripts/profiler.py`: modality summaries, groupings (labels, condition,
  batches, split, auto-detected batch-like columns), structure per modality
  (R² by group, kNN enrichment, silhouette), condition shift vs a control null,
  batch-condition Cramér's V, modality kNN agreement, caveat flags. ~5 s each.
- `scripts/challenge_rules.py` (17-id taxonomy, fixed thresholds) and
  `scripts/validate_challenges.py`; 9 synthetic-data tests.
- Triggers on real data:
  - papalexi_eccite: high_dimensional, sparse_counts, batch_effect (high:
    replicate R² 0.05 vs condition 0.07), weak_condition_signal (median shift
    0.12 of control spread), targeted_panel (4 proteins), class_imbalance,
    multimodal_paired, low_modality_agreement. Not confounded (V = 0.07).
  - rocov2: unstructured_modality, heterogeneous_inputs, label_input_leakage
    (45% of captions name their own modality label), class_imbalance,
    missing_values_or_labels (high: body region missing for non-X-ray),
    small_groups, multimodal_paired, pretraining_overlap. No train/test shift.
  - pbmc_multiome: high_dimensional, sparse_counts, class_imbalance,
    small_groups, multimodal_paired, low_modality_agreement, label_input_leakage.
- Decision (applies the user's menu rule): VAE outlier tool removed from the
  menu, listed as an extension, because qc_outliers fires on no dataset.

## Sun Nov 22 (feedback + M2 + start of M3)
- Feedback applied: ROCOv2 audit objective (PLAN §2, README); pseudobulk DE rule
  (validator + critic check 3); cell-cycle tool + `cell_cycle_variation` rule;
  schedule and cut list (1-3 assumed cut); report format (PLAN §11).
- L20: not found anywhere under BIOS774/ (no resources/ folder in this repo).
  CPCA follows Abid et al. 2018 and cites L20 by name; align when the file appears.
- P3 reporting skill copied from P3 commit 362ed67 (structure + rules), adapted.
- M2 built: tool framework (scripts/tools/), tool_menu.py, run_tool.py, run_plan.py,
  validate_objective.py, validate_plan.py, report.py (15-page cap, <=4 figures,
  untraced-number refusal), AGENT.md, 5 skills, bio-critic, smoke test passes.
- M3 tools written and tested on synthetic data and on papalexi (not yet enabled in
  tool_menu.py while the first full ROCOv2 run was in progress):
  - cell_cycle: phases G1 0.8089 / G2M 0.1271 / S 0.064.
  - de (pseudobulk, paired moderated t across rep1/rep3/rep4; rep2 too small):
    IFNGR1 1707, IFNGR2 2253, JAK2 2369, SMAD4 1016, STAT1 886 RNA features at
    FDR 0.05; sign-flip null 0. On-target log2FC JAK2 -2.036, STAT1 -2.276.
  - effect_size (E-distance, permutations within replicate): 12/25 q < 0.05.
  - cpca (alpha chosen on half A): held-out condition kNN macro-F1 0.147 vs 0.106
    at alpha 0 (chance 0.042); replicate R2 0.067 -> 0.038; cell-cycle R2
    0.069 -> 0.008 in the top components.

## Sun Nov 22 evening: first full agent run (rocov2), Tuesday target met early
- `./run.sh rocov2 "<audit objective>" --report-number 1`: 5.5 min, 48 turns, 6-page
  report, all validators passed, critic ran (readiness not_ready: the planned
  caption-minus-image leakage gap sits inside the spread; agent answered every
  finding in the Critic section). 1 permission denial (python heredoc edit; it
  fell back to Edit).
- Agent's own choice worth showing in the talk: added a second, non-biomedical
  image encoder (DINOv2) to test the pretraining-overlap caveat.
- Candidate tools from the critic (address challenges the profiler detects; build
  if time after M4): shortcut probe on image metadata (size, color mode) for
  `heterogeneous_inputs`; keyword/TF-IDF caption baseline for `label_input_leakage`.
- Fixes after the run: italics rendered as plain text; reporting skill forbids em
  dashes and inline emphasis; M3 tools enabled; validator checks replicate,
  control level and nuisance groupings.

## Sun Nov 22 late: first papalexi agent run stopped by the usage limit
- Run reached the critic (4.9 min): objective, challenges and plan passed their
  validators, all plan steps ran, then the Claude usage limit (5-hour window)
  ended the session before critique.json, findings.md and the report.
- Not a pipeline bug. Next: rerun `./run.sh papalexi_eccite "<objective>" --report-number 2`
  after the limit resets (outputs/papalexi_eccite/ holds the partial run).
- Note: the agent's plan did not include cpca (check the plan before rerunning;
  the planning skill may need to make the weak-signal case for it clearer).

## Sun Nov 29: papalexi report 2 built end to end
- Planning skill: one clarifying sentence on what cpca measures that effect_size/de
  do not (nuisance removed vs included). The Nov 22 plan had skipped cpca on the
  premise that effect_size/de already answered its question.
- `./run.sh papalexi_eccite "<objective>" --report-number 2`: 9.5 min, 73 turns,
  17 steps (cpca included), all validators passed, 7-page report, critic not_ready
  with 9 findings, all answered. 2 permission denials (python heredocs; harmless).
- Headline: JAK2, IFNGR2, IFNGR1, SMAD4, STAT1 have 2369/2253/1707/1016/886 DE genes
  at replicate level (sign-flip null 0); PDL1 protein falls in the 4 IFN-gamma
  pathway knockouts; cpca cuts replicate R2 0.0668 -> 0.0094, cycle 0.0692 -> 0.0097,
  held-out kNN macro-F1 0.1057 -> 0.1363 (chance 0.0417).
- Tool limits the critic exposed (not agent errors): `de` total-count normalizes a
  4-protein panel (compositional artifacts); `de` has no covariate option.

## Sun Nov 29: M5 P3 sync
- P3 unchanged since Nov 22 (HEAD 7fad256, clean). `scripts/sync_p3.sh 7fad256` ->
  tools/p3/ (31 files, P3_COMMIT recorded). Added open_clip_torch, transformers,
  huggingface_hub to requirements.txt (P3 needs them to extract embeddings; cache/
  is gitignored, so a fresh clone uses this path).
- Live path checked: P3 extract_embeddings.py (run from tools/p3/, 64 rocov2 samples,
  scratch cache) reproduces the cached biomedclip embeddings (min cosine 1.0, image
  and caption). All tests pass.
- tool_menu: crossmodal source relabelled "new" (it never called P3).

## Sun Nov 29: de normalization for small panels (critic finding 1 of report 2)
- `de` gains `normalization: library_size | per_cell_mean`; the planning skill says to
  use per_cell_mean for a targeted panel. New synthetic test: one of 4 features drops;
  per_cell_mean calls only it, library_size shows the false rises.
- Real papalexi protein, per_cell_mean vs library_size: CD86/CD366 rises in the IFN-gamma
  pathway knockouts disappear; PDL1 log2FC JAK2 -1.306 (was -0.604); PDL2 also falls
  (about -0.5); the BRD4 protein effect disappears (it was the artifact).
- Rerunning report 2 with this tool; rerunning report 1 after (it predates the
  em-dash/italics fixes).

## Sun Nov 29: P3 report review applied to report.py (user request)
- P3 diff 7fad256..167e0ae touches only scripts/report.py, validate_plan.py, visualize.py;
  the adapter uses extract_embeddings.py and its imports, unchanged. No resync.
- report.py now refuses: numbers with more than 3 significant figures; plan step ids in
  prose; near-duplicate bullets (plan, limitations, recommendations, critic responses);
  critic findings without a critique_response.json entry. Critic section renders a table
  (finding | severity | what changed | effect). Tables no longer truncate ("..."). Tools
  have readable labels (tool_menu `label`), used in the challenge table and methods.
  Each deliverable folder gets INDEX.md mapping the five required outputs.
- Reporting skill and AGENT.md updated to match; 5 new report tests.
- rocov2 report 1 used the audit objective but predates these rules and the em-dash
  fix, so both reports are rerun.

## Sun Nov 29 late: clean reruns, display fixes (stopped by usage limit)
- Clean reruns started from empty outputs (old ones moved to the session scratchpad).
  papalexi report 2: 8.6 min, 16 steps, cpca and per_cell_mean protein DE chosen,
  critique_response.json written, 7 pages, both critic weaknesses in Limitations.
  run.sh was edited during that run (added --until-plan), so its final success check
  printed "line 109: ions.: command not found"; the agent part had already finished.
  Do not edit run.sh during a run.
- rocov2 report 1 rerun and pbmc --until-plan check were running when the limit hit;
  check outputs/rocov2, outputs/pbmc_multiome/plan.json (cpca must not be chosen).
- Display fixes (no decision changes): variation figure uses readable labels
  (common.readable_ref) with the legend below; plan table tool column is
  "label (modality) [source]". Not done: same labels for cluster/umap/probe figures.
- run.sh: --until-plan (steps 1-4 only).
- docs/report.tex: design sections drafted (architecture figure, challenges, strategies,
  tool table); results, strengths/limitations and slides not written yet.
- Next: if the pbmc plan needs a skill change, rerun both reports from empty outputs; then
  rebuild deliverables (report.py), fill report.tex from final numbers only, slides outline.

## Mon Nov 30 early: pbmc check result, final runs
- pbmc --until-plan: cpca NOT chosen (not_used: "Needs a background (control) population;
  this sample has no control condition"), nor de/effect_size. No skill change needed. The
  run ended on an API error before fixing one validator error ("usual" in a reason).
- rocov2 rerun died at 4.6 min (usage limit). 
- Readable labels now in probe, cluster and UMAP figures too; labels carry the encoder
  name so two encoders on one modality are distinguishable.
- Final runs from empty outputs, all at the same commit: rocov2, papalexi (rerun so its
  figures use the readable labels), pbmc --until-plan.

## Mon Nov 30 early: final runs done
- rocov2 report 1: 7.2 min, 64 turns, 10 steps, 7 pages, critic not_ready (high finding
  accepted: leakage reported as unmeasured by a model). papalexi report 2: ~7.6 min, 14 steps
  (cpca, per_cell_mean protein DE), 7 pages, 10 critic findings all answered. (Its
  agent_result.json shows 1 turn: the critic's completion notice started a short extra
  turn after the main work; agent_stream records the last result only.)
- pbmc --until-plan: plan validates; cpca not used ("needs a background (control)
  condition; no condition grouping exists"); de/effect_size/variation/cell_cycle not used.
- After the runs: variance-figure display fixes (wrapped title, QC covariate labels, tick
  explained in the axis label) and a compact challenge table. Re-rendered only the
  variation steps with run_plan.py --only; all 60 rocov2 and 130 papalexi metrics are
  identical to the agent's run; reports rebuilt with report.py (agent text unchanged).

## Mon Nov 30 early: deliverables packaged
- docs/report.pdf (4 pages): architecture, challenge identification, strategy choice
  (three-dataset decision table), honesty mechanisms, results, strengths/limitations
  (incl. the two critic weaknesses stated plainly). Numbers only from the final runs.
- docs/slides_outline.md: title + 8 slides with speaker notes, user's outline.
- bin/package_submission.sh: rebuilds report folders (byte-identical: no PDF timestamps),
  compiles docs/report.pdf with a fixed SOURCE_DATE_EPOCH, checks pages, zips HEAD to
  dist/bio-data-analysis-agent.zip (202 files; no data/outputs/venv/cache).
- Not done: fresh-clone check of run.sh (PLAN §9); the slide deck itself (outline only).

## Mon Nov 30: slide outline rewritten for a repo-only slide builder (user request)
- docs/slides_outline.md: header (speaker, course, grading quote, presentation.pdf 16:9),
  claim titles, at most 3 numbers on screen, one committed figure per content slide, Facts
  table with sources. Title slide has no figure.
- New docs/figures/: architecture.png (from report.tex TikZ), cpca_schematic.png
  (synthetic illustration), make_figures.py. No pipeline code, outputs or reports changed.
- dist/ zip predates this commit.
