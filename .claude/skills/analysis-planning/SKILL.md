---
name: analysis-planning
description: Choose tools from the menu and write plan.json - each step tied to the challenges it addresses and the questions it answers, with evidence and a data-specific reason - checked by validate_plan.py. Used in step 4 of AGENT.md.
---

# Analysis planning

Print the menu with `venv/bin/python scripts/tool_menu.py`. Only tools with `"available": true` can be used. Each tool lists its inputs, parameters, role and the challenges it addresses.

## How to choose

Work from `challenges.json` and `objective.json`, not from the menu:

1. For each **question**, decide what quantitative result would answer it (a metric against a baseline). Pick the tool that produces it.
2. For each **high-severity challenge**, either add a step that addresses it (the analysis is done in a way that the challenge cannot distort the result, or the challenge is measured so the report can state its size) or defer it with a reason.
3. Add only the representation steps those tools need. Every step must address a challenge or answer a question.
4. Prefer the smallest plan that answers the questions. A step nobody reads is cost without value. Put tools you considered and rejected in `not_used` with a reason; the report uses this to show the decision.

## Choosing by evidence

| Situation in the profile | Tool and setting |
|---|---|
| Image or text modality | `encode` with a cached encoder for that modality; if two modalities share one multi-modal encoder, use it for both so agreement can be measured in one space |
| Sparse counts, many features | `preprocess` (normalize, log1p, `n_top_features` 1000-3000, standardize), then `pca` |
| A targeted panel (few features) | `preprocess` with `n_top_features: null`; skip `pca` unless needed as input; test features directly; in `de`, set `normalization: per_cell_mean`, because dividing by the total of a few features makes one feature's drop look like rises in the others |
| Batch, replicate or split structure to measure | `variation` on the PCA representation with the batch and the label/condition groupings together, so their sizes can be compared |
| Labels whose learnability is the question | `probe` from each modality separately (and `concat` if fusion matters); macro-F1 is the headline under imbalance |
| A label possibly leaked through one input | `probe` from each input separately; the gap between the leaking input and the others is the measurement |
| Paired modalities | `crossmodal` for agreement (retrieval and label agreement) |
| No labels, or labels to check against the data's own structure | `cluster` with `compare_to` the labels |
| A picture is needed for the report | `umap` colored by at most 4 groupings; it is visualization only |
| Cell-cycle variation | `cell_cycle` scores, then use them in `preprocess.regress_out` or as `cpca.background_covariates`, or measure them with `variation.covariates` |
| Condition vs control, weak signal | `cpca` (foreground = conditions, background = controls), `effect_size` per condition, `de` per condition. They answer different things: `effect_size` and `de` measure each condition's difference from control in the given representation, nuisance variation included; `cpca` measures whether condition structure survives once variation shared with controls is removed, and reports nuisance-grouping R² and held-out condition separation with and without it |
| Differential tests with replicates | `de` with `replicate` set: pseudobulk (sum counts per condition x replicate, test across replicates). Per-cell tests only when there are no replicates, and they are exploratory |

## Plan schema

```json
{
  "seed": 0,
  "steps": [
    {"id": "snake_case_id", "tool": "<menu tool>", "inputs": {...}, "params": {...},
     "addresses": ["<challenge id>"], "answers": ["q1"],
     "evidence": [{"path": [...], "value": ...}],
     "reason": "why this tool with these settings for this data"}
  ],
  "deferred": [{"challenge": "<id>", "reason": "..."}],
  "not_used": [{"tool": "<tool>", "reason": "..."}]
}
```

- Representation inputs are `"step:<id>"` of an **earlier** step whose role is `representation`. A `visualization_only` output never feeds another step.
- Groupings are keys of `profile.json → groupings` (`label:..`, `design:..`, `batch:..`, `split`, `meta:..`) or `"step:<id>"` of a `cluster` step. Continuous covariates are `"qc:<modality>:<column>"` or a representation step.
- Parameters you set need a reason in `reason` (why 30 components, why these groupings). Leave others out.

## Rough cost on a laptop (about 10-20k samples)

`encode` (cached) seconds; `preprocess` 10-30 s; `pca` 5-10 s; `variation` 10-30 s; `probe` 20-60 s; `crossmodal` 5-20 s; `cluster` 30-90 s; `umap` 30-90 s; `de` (pseudobulk) under 1 min; `effect_size` 1-3 min; `cpca` under 1 min. Keep the plan within the budget given in the prompt.

Run `venv/bin/python scripts/validate_plan.py --dataset <dataset>` and fix until it passes.
