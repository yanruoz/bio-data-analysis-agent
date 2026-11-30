---
name: reporting
description: Write findings.md for the generated report - summary, challenges, plan and decisions, results with at most 4 figures, critic, limitations, recommendations - every number traceable to an artifact. Used in step 8 of AGENT.md.
---

# Reporting

`report.py` builds the PDF, the challenge table (challenge | evidence | severity | how it was handled), the plan table and the critic table from the JSON files. You write `outputs/<dataset>/findings.md` and `outputs/<dataset>/critique_response.json`. Structure and rules follow Project 3's reporting skill (commit 362ed67), adapted to this agent. Full results stay in the output files; the report points to them.

**Length: the PDF must be at most 15 pages; aim for 10-12.** `report.py` refuses longer reports. Prefer fewer, clearer sentences.

## Structure of findings.md (these headings, in this order)

```
## Summary
3-5 sentences answering the objective directly: each question's answer with its headline number vs baseline and spread.

## Challenges found
2-4 sentences: which challenges mattered most for this objective and why. (The table follows automatically; do not repeat it.)

## Analysis plan and decisions
- One bullet per decision: what was chosen, the evidence, and the alternative not taken (from plan.json's reasons and not_used).

## Results
One short paragraph per question: the metric vs its baseline with spread, and the per-group effects that explain it.
Then at most 4 figure lines, each with a one-sentence takeaway:
FIGURE: figures/<file>.png | <what the reader should see, in one sentence>

## Critic
1-3 sentences: the critic's readiness verdict and which findings changed the conclusions. (The table of findings and responses follows automatically from critique_response.json; do not repeat it.)

## Limitations
- One bullet per limitation: caveats from the data description, untested assumptions, what the tools could not show.

## Recommendations
- One bullet per recommendation: what to do next with this data, tied to a result.
```

## critique_response.json

One entry per finding in `critique.json`, in the same order:

```json
[{"finding_title": "<the critic's title, shortened if needed>", "severity": "high | medium | low",
  "change": "what was re-run or rewritten, or why nothing changed",
  "effect_on_final": "what this does to the final conclusions, e.g. 'call reported as weak evidence' or 'stated in Limitations'"}]
```

If a finding is also a limitation, put the limitation in Limitations and write "stated in Limitations" here instead of repeating it.

Choose figures that carry the answer to the primary question first. A visualization-only figure (UMAP) needs a metric beside it in the text.

## Rules

- **Every decimal number must appear in an artifact** (profile, challenges, plan, results, metrics summary, critique), rounded to **3 significant figures** (0.027125 is written 0.0271; 9.1019 is written 9.10; integers such as counts stay as they are). `report.py` refuses untraced numbers and numbers with more than 3 significant figures. Never compute new numbers (no differences, no ratios, no percent changes).
- Spell out every abbreviation the first time it appears (for example kNN, macro-F1, recall@k, ARI, NMI, PCA, UMAP, CCA, CPCA, DE, FDR, R²).
- **No plan step ids in the prose** (`report.py` refuses them). Name the tool by its menu `label` and what it ran on, for example "the pseudobulk differential test on protein" or "variance decomposition after cell-cycle regression". Step ids stay in the plan table and the files.
- **Say each reason and each limitation once.** A decision's reason goes in Analysis plan and decisions; a limitation goes in Limitations; the critic table points to them. `report.py` refuses near-duplicate bullets.
- **Limitations are plain.** State what a tool could not do in this run, for example a test with no covariate option, or a normalization that is unstable with few features, without softening it.
- No field names or JSON paths in prose. Plain text only: no bold or italics inside sentences, no em dashes (use a colon, a comma or a new sentence).
- Say "no clear difference" when a gap is within the spread. Never claim more than the numbers show.
- After `report.py`, look at the page images in `outputs/<dataset>/report_pages/`. Fix any page that is empty, cut off, or unreadable, then rebuild.
