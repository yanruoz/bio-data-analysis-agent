---
name: objective-interpretation
description: Turn the user's free-text objective into objective.json (interpretation, 1-6 questions with kinds and groupings, primary question, out of scope, success criteria), checked by validate_objective.py. Used in step 2 of AGENT.md.
---

# Objective interpretation

The objective is written by a person, not a schema. Your job is to turn it into a small number of answerable questions, each tied to the groupings in `profile.json` that can answer it.

## Steps

1. Copy the objective verbatim into `objective_text`.
2. Write `interpretation`: what the user needs to learn or decide, in plain words. Name the decision the analysis supports (e.g. "whether to train a classifier and on which labels", "which conditions to follow up").
3. Break it into **1 to 6 questions**. One question per thing the user asked; do not add questions they did not ask unless the profile shows something that would mislead their stated next step (then say so in the question).
4. Give each question a `kind`:

| kind | Use when the user asks... |
|---|---|
| `variation_sources` | what drives variation, whether batch/replicate/split structure exists |
| `label_reliability` | whether labels are trustworthy (missingness, construction, agreement with data) |
| `label_learnability` | whether a label can be predicted from a given modality |
| `leakage` | where a naive model would be misled (shortcuts, imbalance, shift) |
| `condition_effect` | which conditions/perturbations differ from controls, and how strongly |
| `modality_agreement` | whether paired modalities tell the same story |
| `population_structure` | which subpopulations exist without labels |
| `other` | none of the above (explain in the text) |

5. List the `groupings` each question involves, using the exact keys in `profile.json → groupings` (e.g. `label:<name>`, `design:<name>`, `batch:<name>`, `split`).
6. Pick the `primary_question`: the one the user's next decision depends on most.
7. `out_of_scope`: things the objective might suggest but this data cannot answer (e.g. a label that does not exist, a clinical outcome not recorded). Check the profile before claiming something is answerable.
8. `success_criteria`: how a reader will know each question was answered (a metric against a baseline, a ranked list, a verdict per label).

## Schema

```json
{
  "objective_text": "<verbatim>",
  "interpretation": "...",
  "questions": [{"id": "q1", "text": "...", "kind": "variation_sources", "groupings": ["..."]}],
  "primary_question": "q1",
  "out_of_scope": ["..."],
  "success_criteria": ["..."]
}
```

Run `venv/bin/python scripts/validate_objective.py --dataset <dataset> --objective "<objective>"` and fix until it passes.
