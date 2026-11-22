---
name: challenge-identification
description: Turn profile.json and challenge_triggers.json into challenges.json - the analytical challenges of this dataset for this objective, each with evidence, severity and why it matters - checked by validate_challenges.py. Used in step 3 of AGENT.md.
---

# Challenge identification

A challenge is a property of the data that, if ignored, would make an analysis wrong or misleading **for this objective**. `challenge_rules.py` has already applied fixed thresholds to `profile.json` and written `challenge_triggers.json` (`fired` and `not_fired`, each with evidence). You decide what each fired rule means here.

## For every fired rule, do one of two things

- **List it** in `challenges` with:
  - `severity`: start from the rule's severity. You may lower it by **one** level with a `severity_reason` that cites the data and the objective (e.g. a batch effect that is small next to the effect being studied). You may raise it freely.
  - `evidence`: one or more `{"path": [...], "value": ...}` entries copied from `challenge_triggers.json` or pointing into `profile.json`. Values must match the profile exactly.
  - `why_it_matters`: what goes wrong for **this objective** if it is ignored. Name the consequence (inflated scores, a confounded comparison, an unusable label), not the textbook definition.
- **Dismiss it** in `dismissed` with a `reason` and evidence (required for high-severity rules) showing why it does not affect this objective. Example: a variation rule that fires, but the profile shows the same variation is explained by a stronger label grouping.

You may add a challenge the rules do not cover with id `other:<snake_case>`, only with evidence from the profile.

## Reading the evidence

- **Batch, replicate or split structure** (`group_structure.<batch>`): compare its R² and kNN enrichment with those of the label or condition. A batch effect matters most when it is comparable to the effect of interest, and is worst when it is confounded with it (`design.batch_confounding_cramers_v`).
- **Weak condition signal** (`condition_signal`): the median shift of conditions from controls vs a null from control subsets. Many conditions above the null but a small median shift means effects are real but small next to shared variation.
- **Cell cycle** (`cell_cycle.variance_explained_by_scores`): if a label or condition grouping explains much more variance, cycle-score R² can partly reflect those groups; say so rather than dismissing silently.
- **Missing labels** (`groupings.<label>.missingness_by`): missingness tied to another variable means the label only exists for a subgroup; any model of it applies only there.
- **Leakage** (`caveat_flags`, `label_mentions`): a label derived from, or named in, one input inflates any result using that input.
- **Imbalance and small groups**: decide what the evaluation must do (macro metrics, minimum group size, exclusions), not just that imbalance exists.
- **Targeted panels** (few features): per-feature tests fit better than dimension reduction.
- **Not fired** rules are findings too: a split with no shift or a batch not confounded with condition is good news worth one sentence in the report.

## Schema

```json
{
  "dataset": "<name>",
  "challenges": [{"id": "...", "severity": "high|medium|low", "evidence": [{"path": [...], "value": ...}],
                  "why_it_matters": "...", "severity_reason": "(only when lowered)"}],
  "dismissed": [{"id": "...", "reason": "...", "evidence": [...]}]
}
```

Run `venv/bin/python scripts/validate_challenges.py --dataset <dataset>` and fix until it passes.
