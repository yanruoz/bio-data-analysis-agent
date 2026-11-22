"""Perturbation effect size: energy distance (E-distance; used by scPerturb,
Peidli et al. 2024) between each condition and the reference in a
representation, with a permutation test.

E = 2 E|X - Y| - E|X - X'| - E|Y - Y'| on the first `n_dims` components, with
at most `max_cells` cells per group. Permutations shuffle condition and
reference labels **within replicate** when a replicate grouping is given, so
replicate composition is held fixed. Cells are still the sampling unit here:
this is a ranking of effect sizes, complementing (not replacing)
replicate-level pseudobulk tests.
Baseline: E-distance between two random halves of the reference cells
(reference vs itself at the same group size).
"""
import numpy as np
import pandas as pd

from tools import common


def edist(A, B):
    from scipy.spatial.distance import cdist
    return 2 * cdist(A, B).mean() - cdist(A, A).mean() - cdist(B, B).mean()


def run(ctx, inputs, params):
    X, meta = ctx.load_rep(inputs["rep"])
    nd = int(params.get("n_dims", 20))
    Z = X[:, :nd].astype(np.float64)
    cond = np.asarray(ctx.grouping(inputs["condition"]), dtype=object)
    ref = params["control"]
    rep = np.asarray(ctx.grouping(params["replicate"]), dtype=object) if params.get("replicate") else None
    max_cells = int(params.get("max_cells", 300))
    n_perm = int(params.get("n_perm", 200))
    min_cells = int(params.get("min_cells", 30))
    rng = np.random.default_rng(ctx.seed)
    ref_idx = np.where(cond == ref)[0]
    levels = [c for c in pd.Series(cond).dropna().astype(str).unique() if c != ref]
    out, metrics = {}, {}
    for c in levels:
        ci = np.where(cond == c)[0]
        if len(ci) < min_cells:
            out[c] = {"status": f"fewer than {min_cells} cells", "n_cells": int(len(ci))}
            continue
        a = rng.choice(ci, min(max_cells, len(ci)), replace=False)
        b = rng.choice(ref_idx, min(max_cells, len(ref_idx)), replace=False)
        e = edist(Z[a], Z[b])
        pool = np.concatenate([a, b]); lab = np.r_[np.ones(len(a), bool), np.zeros(len(b), bool)]
        strata = rep[pool] if rep is not None else np.zeros(len(pool), dtype=object)
        null = []
        for _ in range(n_perm):
            perm = lab.copy()
            for s in pd.unique(strata):
                m = strata == s
                perm[m] = rng.permutation(perm[m])
            null.append(edist(Z[pool[perm]], Z[pool[~perm]]))
        p = (1 + np.sum(np.array(null) >= e)) / (n_perm + 1)
        half = rng.permutation(ref_idx)[: 2 * min(len(a), len(ref_idx) // 2)]
        self_e = edist(Z[half[: len(half) // 2]], Z[half[len(half) // 2:]])
        out[c] = {"n_cells": int(len(ci)), "e_distance": common.rnd(e), "p_perm": common.rnd(p, 5),
                  "reference_self_e_distance": common.rnd(self_e)}
    tested = {c: v for c, v in out.items() if "e_distance" in v}
    qs = dict(zip(tested, _bh([v["p_perm"] for v in tested.values()]))) if tested else {}
    for c, v in tested.items():
        v["q"] = common.rnd(qs[c], 5)
        metrics[f"e_distance__{c}"] = common.metric(v["e_distance"], v["reference_self_e_distance"],
                                                    "reference vs itself (random halves)", q=v["q"], n_cells=v["n_cells"])
    figs = []
    if tested:
        plt = common.style()
        order = sorted(tested, key=lambda c: tested[c]["e_distance"])
        fig, ax = plt.subplots(figsize=(5.0, 0.2 * len(order) + 1.2))
        cols = [common.SERIES[0] if tested[c]["q"] < 0.05 else common.OTHER for c in order]
        ax.barh(range(len(order)), [tested[c]["e_distance"] for c in order], color=cols, height=0.6)
        ax.scatter([tested[c]["reference_self_e_distance"] for c in order], range(len(order)), marker="|", s=80,
                   color=common.INK, label="reference vs itself")
        ax.set_yticks(range(len(order)), order, fontsize=7)
        ax.set_xlabel(f"energy distance to {ref} (first {nd} components)")
        ax.set_title("Effect size per condition (blue: permutation q < 0.05)")
        ax.legend(loc="lower right")
        fig.tight_layout(); fig.savefig(ctx.fig_path("edist")); plt.close(fig)
        figs.append(ctx.rel(ctx.fig_path("edist")))
    n_sig = sum(1 for v in tested.values() if v["q"] < 0.05)
    return {"summary": f"{n_sig}/{len(tested)} conditions differ from {ref} (permutation q < 0.05)",
            "metrics": metrics, "figures": figs,
            "details": {"per_condition": out, "n_dims": nd, "n_perm": n_perm, "stratified_by": params.get("replicate"),
                        "unit": "cells (effect-size ranking; replicate-level inference comes from pseudobulk tests)"}}


def _bh(p):
    from tools.de import bh
    return bh(p)
