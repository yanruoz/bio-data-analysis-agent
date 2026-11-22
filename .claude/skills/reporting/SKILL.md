---
name: reporting
description: Write findings.md for the generated report - summary, challenges, plan and decisions, results with at most 4 figures, critic, limitations, recommendations - every number traceable to an artifact. Used in step 8 of AGENT.md.
---

# Reporting

`report.py` builds the PDF, the challenge table (challenge | evidence | severity | how it was handled) and the plan table from the JSON files. You write only `outputs/<dataset>/findings.md`. Structure and rules follow Project 3's reporting skill (commit 362ed67), adapted to this agent. Full results stay in the output files; the report points to them.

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
Each critic finding in one or two sentences: what it means for the conclusions and whether it is stated as a limitation.

## Limitations
- One bullet per limitation: caveats from the data description, untested assumptions, what the tools could not show.

## Recommendations
- One bullet per recommendation: what to do next with this data, tied to a result.
```

Choose figures that carry the answer to the primary question first. A visualization-only figure (UMAP) needs a metric beside it in the text.

## Rules

- **Every decimal number must appear in an artifact** (profile, challenges, plan, results, metrics summary, critique) at the precision you write. `report.py` refuses to build otherwise. Copy numbers; never round differently or compute new ones (no differences, no ratios, no percent changes).
- Spell out every abbreviation the first time it appears (for example kNN, macro-F1, recall@k, ARI, NMI, PCA, UMAP, CCA, CPCA, DE, FDR, R²).
- Use step ids as they appear in the plan, and say in plain words what each is the first time.
- No field names or JSON paths in prose. Plain text only: no bold or italics inside sentences, no em dashes (use a colon, a comma or a new sentence).
- Say "no clear difference" when a gap is within the spread. Never claim more than the numbers show.
- After `report.py`, look at the page images in `outputs/<dataset>/report_pages/`. Fix any page that is empty, cut off, or unreadable, then rebuild.
