"""Differential expression / abundance of each condition vs a reference.

With replicates (params.replicate set): **pseudobulk**. Counts are summed per
condition x replicate (cells are not independent replicates), converted to
log2 counts-per-million, and each condition is compared with the reference
across replicates with a paired moderated t-test: the per-replicate
differences are tested against zero, with feature variances shrunk toward a
common prior estimated from all features (empirical Bayes, as in limma;
Smyth 2004). Panels with fewer than 50 features use the plain paired t-test.
P-values are adjusted per condition (Benjamini-Hochberg).
Baseline: the number of features passing FDR when the condition/reference
labels are sign-flipped within replicates (median over all non-trivial flips),
i.e. what "no effect" gives with this many replicates.

Without replicates: per-cell Wilcoxon rank-sum tests, labelled exploratory
(cells are treated as independent, which overstates certainty).

On-target check: when a condition's name equals a feature name (e.g. the
targeted gene in a knockout screen), its own log fold change is reported.
"""
import itertools

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import special, stats

from tools import common

FDR = 0.05
MIN_FEATURES_FOR_EB = 50


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def _trigamma_inverse(x):
    # Newton iteration (Smyth 2004, appendix)
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.max(-dif / y) < 1e-8:
            break
    return y


def eb_prior(s2, df):
    """Prior df d0 and variance s0^2 from per-feature variances (limma's fitFDist)."""
    s2 = np.maximum(s2, 1e-12)
    z = np.log(s2)
    e = z - special.digamma(df / 2) + np.log(df / 2)
    emean = e.mean()
    evar = np.var(e, ddof=1) - special.polygamma(1, df / 2)
    if evar > 0:
        d0 = 2 * _trigamma_inverse(evar)
        s0 = np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2))
    else:
        d0, s0 = np.inf, np.exp(emean)
    return d0, s0


def paired_test(D, moderate):
    """D: replicates x features differences. Returns t, p, mean diff, df."""
    R = D.shape[0]
    df = R - 1
    d = D.mean(0)
    s2 = D.var(0, ddof=1) if R > 1 else np.full(D.shape[1], np.nan)
    if moderate and R > 1:
        d0, s0 = eb_prior(s2, df)
        if np.isinf(d0):
            s2t, dft = np.full_like(s2, s0), np.inf
        else:
            s2t, dft = (d0 * s0 + df * s2) / (d0 + df), d0 + df
    else:
        s2t, dft = s2, df
    t = d / np.sqrt(np.maximum(s2t, 1e-12) / R)
    p = 2 * stats.t.sf(np.abs(t), dft) if np.isfinite(dft) else 2 * stats.norm.sf(np.abs(t))
    return t, p, d, dft


def run(ctx, inputs, params):
    mod = ctx.ds.modalities[inputs["modality"]]
    X = mod.X.tocsr() if sp.issparse(mod.X) else sp.csr_matrix(np.asarray(mod.X))
    names = np.asarray(mod.feature_names)
    cond = np.asarray(ctx.grouping(inputs["condition"]), dtype=object)
    ref = params.get("control")
    if ref is None:
        raise ValueError("params.control (the reference level) is required")
    levels = [c for c in pd.Series(cond).dropna().astype(str).unique() if c != ref]
    if params.get("conditions"):
        levels = [c for c in levels if c in params["conditions"]]
    min_cells = int(params.get("min_cells", 20))  # per condition x replicate; smaller pseudobulks are too noisy
    rep_ref = params.get("replicate")
    norm = params.get("normalization", "library_size")
    if norm not in ("library_size", "per_cell_mean"):
        raise ValueError("params.normalization must be 'library_size' or 'per_cell_mean'")
    figs, per_cond, metrics = [], {}, {}
    if rep_ref:
        rep = np.asarray(ctx.grouping(rep_ref), dtype=object)
        keys = pd.DataFrame({"c": cond, "r": rep})
        counts = keys.value_counts()
        reps_ok = [r for r in pd.unique(rep) if r is not None and counts.get((ref, r), 0) >= min_cells]
        # pseudobulk sums
        lib = {}
        def pb(c, r):
            m = (cond == c) & (rep == r)
            v = np.asarray(X[m].sum(axis=0)).ravel()
            return v, int(m.sum())
        ref_pb = {r: pb(ref, r) for r in reps_ok}
        def logcpm(vn):
            v, n = vn
            if norm == "per_cell_mean":  # no division by the panel total: avoids compositional coupling in small panels
                return np.log2(v / max(n, 1) + 1)
            return np.log2(v / max(v.sum(), 1) * 1e6 + 1)
        # feature filter: expressed in the reference pseudobulks
        ref_cpm = np.vstack([logcpm(ref_pb[r]) for r in reps_ok])
        keep = (ref_cpm > 1).mean(0) >= 0.5 if X.shape[1] >= MIN_FEATURES_FOR_EB else np.ones(X.shape[1], bool)
        moderate = keep.sum() >= MIN_FEATURES_FOR_EB
        for c in levels:
            rs = [r for r in reps_ok if counts.get((c, r), 0) >= min_cells]
            if len(rs) < 2:
                per_cond[c] = {"status": "too few replicates with enough cells", "n_replicates": len(rs)}
                continue
            D = np.vstack([logcpm(pb(c, r))[keep] - logcpm(ref_pb[r])[keep] for r in rs])
            t, p, lfc, dft = paired_test(D, moderate)
            q = bh(p)
            n_de = int((q < FDR).sum())
            nulls = []
            for flips in itertools.product([1, -1], repeat=len(rs)):
                if len(set(flips)) == 1:
                    continue
                _, pn, _, _ = paired_test(D * np.array(flips)[:, None], moderate)
                nulls.append(int((bh(pn) < FDR).sum()))
            top = np.argsort(p)[:10]
            entry = {"n_replicates": len(rs), "n_cells": int((cond == c).sum()), "n_de_fdr05": n_de,
                     "null_n_de_median": float(np.median(nulls)) if nulls else None,
                     "top_features": [{"feature": str(names[keep][i]), "log2fc": common.rnd(lfc[i], 3),
                                       "q": common.rnd(q[i], 6)} for i in top]}
            if c in set(names[keep]):
                i = int(np.where(names[keep] == c)[0][0])
                entry["on_target"] = {"log2fc": common.rnd(lfc[i], 3), "q": common.rnd(q[i], 6)}
            if keep.sum() <= 20:
                entry["log2fc_all"] = {str(n): common.rnd(v, 3) for n, v in zip(names[keep], lfc)}
                entry["q_all"] = {str(n): common.rnd(v, 6) for n, v in zip(names[keep], q)}
            per_cond[c] = entry
        mode = "pseudobulk paired " + ("moderated t (empirical Bayes)" if moderate else "t-test")
        details_extra = {"replicates_used": [str(r) for r in reps_ok], "n_features_tested": int(keep.sum()), "normalization": norm}
    else:
        mode = "per-cell Wilcoxon rank-sum (EXPLORATORY: cells treated as independent)"
        Xd = X
        lib_ = np.asarray(Xd.sum(axis=1)).ravel(); lib_[lib_ == 0] = 1
        Xn = (sp.csr_matrix(Xd, dtype=float, copy=True) if norm == "per_cell_mean" else sp.diags(1e4 / lib_) @ Xd); Xn.data = np.log1p(Xn.data); Xn = Xn.tocsc()
        refm = cond == ref
        det = np.asarray((Xn[refm] > 0).mean(axis=0)).ravel()
        keep = det >= 0.05
        idx = np.where(keep)[0]
        for c in levels:
            m = cond == c
            if m.sum() < min_cells:
                per_cond[c] = {"status": "too few cells"}
                continue
            A = Xn[m][:, idx].toarray(); B = Xn[refm][:, idx].toarray()
            _, p = stats.mannwhitneyu(A, B, axis=0)
            lfc = (A.mean(0) - B.mean(0)) / np.log(2)
            q = bh(p)
            top = np.argsort(p)[:10]
            per_cond[c] = {"n_cells": int(m.sum()), "n_de_fdr05": int((q < FDR).sum()), "exploratory": True,
                           "top_features": [{"feature": str(names[idx][i]), "log2fc": common.rnd(lfc[i], 3), "q": common.rnd(q[i], 6)} for i in top]}
        details_extra = {"n_features_tested": int(keep.sum())}
    tested = {c: e for c, e in per_cond.items() if "n_de_fdr05" in e}
    for c, e in tested.items():
        metrics[f"n_de__{c}"] = common.metric(e["n_de_fdr05"], e.get("null_n_de_median"),
                                              "median over within-replicate sign flips" if rep_ref else None,
                                              exploratory=not bool(rep_ref))
        if "on_target" in e:
            metrics[f"on_target_log2fc__{c}"] = common.metric(e["on_target"]["log2fc"], 0.0, "no change", q=e["on_target"]["q"])
    if tested:
        plt = common.style()
        order = sorted(tested, key=lambda c: tested[c]["n_de_fdr05"])
        small_panel = all("log2fc_all" in tested[c] for c in order)
        if small_panel:
            feats = list(tested[order[0]]["log2fc_all"])
            M = np.array([[tested[c]["log2fc_all"][f] for f in feats] for c in order])
            Q = np.array([[tested[c]["q_all"][f] for f in feats] for c in order])
            from matplotlib.colors import LinearSegmentedColormap
            lim = max(0.5, np.nanmax(np.abs(M)))
            fig, ax = plt.subplots(figsize=(1.0 * len(feats) + 2.6, 0.24 * len(order) + 1.3))
            im = ax.imshow(M, cmap=LinearSegmentedColormap.from_list("d", list(common.DIVERGING)), vmin=-lim, vmax=lim, aspect="auto")
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if Q[i, j] < FDR:
                        ax.text(j, i, "*", ha="center", va="center", fontsize=8, color=common.INK)
            ax.set_xticks(range(len(feats)), feats); ax.set_yticks(range(len(order)), order, fontsize=7)
            fig.colorbar(im, ax=ax, label=f"log2 fold change vs {ref}", shrink=0.8)
            ax.set_title(f"{inputs['modality']}: change vs {ref} (* FDR < {FDR})")
            name = "log2fc_heatmap"
        else:
            fig, ax = plt.subplots(figsize=(5.2, 0.2 * len(order) + 1.2))
            ax.barh(range(len(order)), [tested[c]["n_de_fdr05"] for c in order], color=common.SERIES[0], height=0.6)
            nulls = [tested[c].get("null_n_de_median") for c in order]
            if any(v is not None for v in nulls):
                ax.scatter([v or 0 for v in nulls], range(len(order)), marker="|", s=80, color=common.INK, label="sign-flip null (median)")
                ax.legend(loc="lower right")
            ax.set_yticks(range(len(order)), order, fontsize=7)
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlabel(f"features at FDR < {FDR}")
            ax.set_title(f"{inputs['modality']}: differential features vs {ref} ({'pseudobulk' if rep_ref else 'exploratory per-cell'})")
            name = "n_de"
        fig.tight_layout(); fig.savefig(ctx.fig_path(name)); plt.close(fig)
        figs.append(ctx.rel(ctx.fig_path(name)))
    n_sig = sum(1 for e in tested.values() if e["n_de_fdr05"] > (e.get("null_n_de_median") or 0))
    return {"summary": f"{mode}: {n_sig}/{len(tested)} conditions with more differential features than the null",
            "metrics": metrics, "figures": figs,
            "details": {"mode": mode, "reference": ref, "fdr": FDR, "per_condition": per_cond} | details_extra}
