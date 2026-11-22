"""Contrastive PCA (cPCA): directions with high variance in the foreground
(samples under a condition) and low variance in the background (reference /
control samples). Abid, Zhang, Bharadwaj and Zou, Nature Communications 2018;
also covered in course lecture L20 (contrastive dimension reduction).

For a contrast strength alpha, the components are the top eigenvectors of
    C_fg - alpha * C_bg,
where C_fg and C_bg are the covariance matrices of the foreground and the
background, each centered on its own mean. alpha = 0 is ordinary PCA of the
foreground (the baseline). Covariates (e.g. cell-cycle scores) can be added to
the background: their linear effect on the features, B^T Cov(c) B with B from
a regression of features on covariates, is added to C_bg so those directions
are also suppressed.

Choosing alpha without tuning on the reported number: cells are split into
halves A and B (stratified by condition). For each alpha, a kNN classifier
(k=15) of the foreground conditions is trained on A and scored on A by
cross-validation; the alpha with the best macro-F1 is chosen and then scored
once on B (trained on A). Baseline: the same score at alpha = 0, and
frequency-matched random guessing.
Also reported: the fraction of variance in the top components explained by
each nuisance grouping/covariate, for cPCA vs PCA, so a reader can see what
the contrast removed.
"""
import numpy as np
import pandas as pd

from tools import common

DEFAULT_ALPHAS = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]


def _components(Xf, Xb, alpha, k, Cextra=None):
    Cf = np.cov(Xf - Xf.mean(0), rowvar=False)
    Cb = np.cov(Xb - Xb.mean(0), rowvar=False)
    if Cextra is not None:
        Cb = Cb + Cextra
    w, V = np.linalg.eigh(Cf - alpha * Cb)
    return V[:, np.argsort(-w)[:k]]


def _knn_f1(Ztr, ytr, Zte, yte):
    from sklearn.metrics import f1_score
    from sklearn.neighbors import KNeighborsClassifier
    clf = KNeighborsClassifier(n_neighbors=15).fit(Ztr, ytr)
    return f1_score(yte, clf.predict(Zte), average="macro", zero_division=0)


def _cv_f1(Z, y, rng, folds=3):
    idx = rng.permutation(len(y))
    parts = np.array_split(idx, folds)
    s = []
    for i in range(folds):
        te = parts[i]; tr = np.concatenate([parts[j] for j in range(folds) if j != i])
        s.append(_knn_f1(Z[tr], y[tr], Z[te], y[te]))
    return float(np.mean(s))


def _r2(Z, y=None, C=None):
    if y is not None:
        m = pd.DataFrame(Z).groupby(y).transform("mean").to_numpy()
        res = Z - m
    else:
        D = np.column_stack([np.ones(len(C)), C])
        beta, *_ = np.linalg.lstsq(D, Z, rcond=None)
        res = Z - D @ beta
    tot = ((Z - Z.mean(0)) ** 2).sum()
    return float(1 - (res ** 2).sum() / tot) if tot > 0 else 0.0


def run(ctx, inputs, params):
    X, meta = ctx.load_rep(inputs["rep"])
    X = X.astype(np.float64)
    cond = np.asarray(ctx.grouping(inputs["condition"]), dtype=object)
    ref = params["control"]
    k = int(params.get("n_components", 10))
    alphas = [float(a) for a in params.get("alphas", DEFAULT_ALPHAS)]
    min_cells = int(params.get("min_cells", 50))
    rng = np.random.default_rng(ctx.seed)
    bg = cond == ref
    counts = pd.Series(cond[~bg]).value_counts()
    keep_levels = set(counts[counts >= min_cells].index) - {None}
    fg = np.array([c in keep_levels for c in cond])
    Cextra, cov_names = None, []
    covs = []
    for ref_c in params.get("background_covariates", []):
        C, _ = ctx.load_rep(ref_c)
        covs.append(C.astype(np.float64)); cov_names.append(ref_c)
    if covs:
        C = np.column_stack(covs)
        Cc = C - C.mean(0)
        B, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(C)), Cc]), X - X.mean(0), rcond=None)
        B = B[1:]
        Cextra = B.T @ np.cov(Cc, rowvar=False).reshape(len(B), len(B)) @ B
    # stratified halves of the foreground
    yf = cond[fg].astype(str)
    fidx = np.where(fg)[0]
    half = np.zeros(len(fidx), bool)
    for c in np.unique(yf):
        m = np.where(yf == c)[0]
        half[rng.choice(m, len(m) // 2, replace=False)] = True
    A, Bh = fidx[half], fidx[~half]
    bidx = np.where(bg)[0]
    bA = rng.choice(bidx, len(bidx) // 2, replace=False)
    scores = {}
    for a in alphas:
        V = _components(X[A], X[bA], a, k, Cextra)
        scores[a] = _cv_f1(X[A] @ V, cond[A].astype(str), np.random.default_rng(ctx.seed))
    best = max(scores, key=scores.get)
    V_best = _components(X[A], X[bA], best, k, Cextra)
    V_pca = _components(X[A], X[bA], 0.0, k, None)
    f1_best = _knn_f1(X[A] @ V_best, cond[A].astype(str), X[Bh] @ V_best, cond[Bh].astype(str))
    f1_pca = _knn_f1(X[A] @ V_pca, cond[A].astype(str), X[Bh] @ V_pca, cond[Bh].astype(str))
    labs, tf = np.unique(cond[Bh].astype(str), return_counts=True)
    trf = np.array([(cond[A].astype(str) == l).mean() for l in labs]); tf = tf / tf.sum()
    chance = float(np.mean([2 * p * q / (p + q) for p, q in zip(tf, trf)]))
    Zc = X @ V_best
    rid = ctx.save_rep(Zc, {"role": "representation", "source": inputs["rep"], "method": "cpca", "alpha": best,
                            "background": f"{inputs['condition']} == {ref}", "background_covariates": cov_names})
    metrics = {
        "condition_knn_macro_f1_heldout": common.metric(f1_best, f1_pca, "same score at alpha = 0 (PCA of the foreground)",
                                                         chance=chance, alpha=best, n_heldout=int(len(Bh))),
    }
    nuisance = {}
    for g in params.get("nuisance_groupings", []):
        y = np.asarray(ctx.grouping(g), dtype=object)
        ok = np.array([v is not None for v in y]) & fg
        nuisance[g] = {"cpca": _r2(Zc[ok], y=y[ok].astype(str)), "pca": _r2((X @ V_pca)[ok], y=y[ok].astype(str))}
    for ref_c, C in zip(cov_names, covs):
        nuisance[ref_c] = {"cpca": _r2(Zc[fg], C=C[fg]), "pca": _r2((X @ V_pca)[fg], C=C[fg])}
    for g, v in nuisance.items():
        metrics[f"nuisance_r2__{g}"] = common.metric(v["cpca"], v["pca"], "same grouping in PCA of the foreground (alpha = 0)")
    # figure: PCA vs cPCA, three conditions with the largest held-out shift in cPCA + reference
    plt = common.style()
    Zp = X @ V_pca
    shifts = {}
    for c in keep_levels:
        m = cond[Bh] == c
        shifts[c] = np.linalg.norm(Zc[Bh][m, :2].mean(0) - Zc[bg, :2].mean(0))
    top3 = sorted(shifts, key=shifts.get, reverse=True)[:3]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, Z, title in ((axes[0], Zp, "PCA of foreground (alpha = 0)"), (axes[1], Zc, f"contrastive PCA (alpha = {best:g})")):
        sub = rng.choice(len(Z), min(6000, len(Z)), replace=False)
        lab = np.array([c if c in top3 else (ref if c == ref else "other") for c in cond[sub]], dtype=object)
        ax.scatter(Z[sub][lab == "other", 0], Z[sub][lab == "other", 1], s=2, c="#dedcd5", linewidths=0, label="other conditions", rasterized=True)
        ax.scatter(Z[sub][lab == ref, 0], Z[sub][lab == ref, 1], s=2, c=common.OTHER, linewidths=0, label=ref, rasterized=True)
        for i, c in enumerate(top3):
            m = lab == c
            ax.scatter(Z[sub][m, 0], Z[sub][m, 1], s=3, c=common.SERIES[i], linewidths=0, label=c, rasterized=True)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("component 1"); ax.set_ylabel("component 2")
    axes[1].legend(markerscale=4, fontsize=7, loc="best")
    fig.tight_layout(); fig.savefig(ctx.fig_path("cpca")); plt.close(fig)
    return {"summary": f"cPCA alpha={best:g}: held-out condition kNN macro-F1 {f1_best:.3f} vs {f1_pca:.3f} at alpha=0 (chance {chance:.3f})",
            "metrics": metrics, "figures": [ctx.rel(ctx.fig_path("cpca"))], "rep": rid,
            "details": {"alpha_scores_on_half_A": {str(a): common.rnd(s) for a, s in scores.items()}, "chosen_alpha": best,
                        "n_foreground_conditions": len(keep_levels), "excluded_conditions": sorted(set(counts.index) - keep_levels),
                        "nuisance_r2": {g: {k_: common.rnd(v_) for k_, v_ in v.items()} for g, v in nuisance.items()},
                        "top_conditions_in_figure": top3}}
