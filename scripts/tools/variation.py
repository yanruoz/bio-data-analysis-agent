"""Sources of variation: how much of a representation each grouping or
covariate explains. Used for batch/replicate effects, train/test shift,
cell-cycle and quality covariates, and for "what drives variation" audits.

For each grouping (categorical) or covariate (continuous):
- R^2: fraction of each component's variance explained (group means for a
  grouping, a linear fit for a covariate), weighted by component variance
  when the representation came from PCA;
- kNN enrichment (groupings only): fraction of 15 nearest neighbours sharing
  the sample's group, divided by the fraction expected by chance;
- baseline: the 95th percentile of the same statistics after permuting the
  grouping 20 times (what "no association" looks like at this sample size).
"""
import numpy as np
import pandas as pd

from tools import common

MAX_ROWS = 8000
N_PERM = 20
K = 15


def _r2_groups(Z, y, w):
    r2 = []
    for j in range(Z.shape[1]):
        z = Z[:, j]
        m = pd.Series(z).groupby(y).transform("mean").to_numpy()
        tot = ((z - z.mean()) ** 2).sum()
        r2.append(((m - z.mean()) ** 2).sum() / tot if tot > 0 else 0.0)
    return float((w * np.array(r2)).sum())


def _r2_cov(Z, c, w):
    C = np.column_stack([np.ones(len(c)), c])
    beta, *_ = np.linalg.lstsq(C, Z, rcond=None)
    res = ((Z - C @ beta) ** 2).sum(0)
    tot = ((Z - Z.mean(0)) ** 2).sum(0)
    return float((w * np.clip(1 - res / np.maximum(tot, 1e-12), 0, 1)).sum())


def _knn_same(idx, y):
    return float((y[idx] == y[:, None]).mean())


def run(ctx, inputs, params):
    from sklearn.neighbors import NearestNeighbors
    X, meta = ctx.load_rep(inputs["rep"])
    rng = np.random.default_rng(ctx.seed)
    rows = np.sort(rng.choice(len(X), min(MAX_ROWS, len(X)), replace=False))
    Z = X[rows].astype(np.float64)
    Z = Z[:, : min(50, Z.shape[1])]
    evr = meta.get("explained_variance_ratio")
    w = np.array(evr[: Z.shape[1]]) / np.sum(evr[: Z.shape[1]]) if evr else np.ones(Z.shape[1]) / Z.shape[1]
    nn = NearestNeighbors(n_neighbors=K + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    metrics, rows_out = {}, []
    for g in params.get("groupings", []):
        v = ctx.grouping(g)[rows]
        ok = np.array([x is not None for x in v])
        if ok.sum() < 50:
            continue
        y = np.asarray(v[ok]).astype(str)
        if len(np.unique(y)) < 2:
            continue
        Zg, idx = Z[ok], None
        r2 = _r2_groups(Zg, y, w)
        sub_nn = NearestNeighbors(n_neighbors=K + 1).fit(Zg).kneighbors(Zg, return_distance=False)[:, 1:] if not ok.all() else nn
        same = _knn_same(sub_nn, y)
        _, cnt = np.unique(y, return_counts=True)
        expected = float(((cnt / cnt.sum()) ** 2).sum())
        null_r2, null_enr = [], []
        for _ in range(N_PERM):
            yp = rng.permutation(y)
            null_r2.append(_r2_groups(Zg, yp, w))
            null_enr.append(_knn_same(sub_nn, yp) / expected)
        metrics[f"r2__{g}"] = common.metric(r2, np.quantile(null_r2, 0.95), "95th percentile over 20 label permutations",
                                            n=int(ok.sum()), n_groups=int(len(cnt)))
        metrics[f"knn_enrichment__{g}"] = common.metric(same / expected, np.quantile(null_enr, 0.95),
                                                        "95th percentile over 20 label permutations")
        rows_out.append((f"{common.readable_ref(ctx, g)} (n={int(ok.sum())})", r2, float(np.quantile(null_r2, 0.95))))
    for c in params.get("covariates", []):
        if c.startswith("step:"):
            C, _ = ctx.load_rep(c)
            C = C[rows].astype(np.float64)
        else:
            C = np.asarray(ctx.grouping(c)[rows], dtype=float)[:, None]
        ok = np.isfinite(C).all(1)
        r2 = _r2_cov(Z[ok], C[ok], w)
        null = [_r2_cov(Z[ok], C[ok][rng.permutation(ok.sum())], w) for _ in range(N_PERM)]
        metrics[f"r2__{c}"] = common.metric(r2, np.quantile(null, 0.95), "95th percentile over 20 permutations", n=int(ok.sum()))
        rows_out.append((f"{common.readable_ref(ctx, c)} (n={int(ok.sum())})", r2, float(np.quantile(null, 0.95))))
    if not rows_out:
        raise ValueError("no grouping or covariate could be scored")
    rows_out.sort(key=lambda t: t[1])
    plt = common.style()
    fig, ax = plt.subplots(figsize=(5.2, 0.45 * len(rows_out) + 1.0))
    ypos = np.arange(len(rows_out))
    ax.barh(ypos, [r[1] for r in rows_out], color=common.SERIES[0], height=0.6)
    ax.scatter([r[2] for r in rows_out], ypos, marker="|", s=200, color=common.INK, label="permutation 95th pct.")
    ax.set_yticks(ypos, [r[0] for r in rows_out])
    ax.set_xlabel("fraction of variance explained (R²)")
    ax.set_title(f"Sources of variation in {common.readable_ref(ctx, inputs['rep'])}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32 if len(rows_out) <= 3 else -0.18), frameon=False, fontsize=8)
    ax.set_xlim(0, max(max(r[1], r[2]) for r in rows_out) * 1.18)
    for yv, r in zip(ypos, rows_out):
        ax.text(r[1], yv, f" {r[1]:.3f}", va="center", fontsize=7, color=common.INK2)
    fig.tight_layout(); fig.savefig(ctx.fig_path("variation")); plt.close(fig)
    top = rows_out[-1]
    return {"summary": f"largest source of variation: {top[0]} (R2 {top[1]:.3f}, permutation 95th pct {top[2]:.3f})",
            "metrics": metrics, "figures": [ctx.rel(ctx.fig_path("variation"))],
            "details": {"n_rows_used": int(len(rows)), "ranked": [{"name": r[0], "r2": common.rnd(r[1]),
                                                                   "null_q95": common.rnd(r[2])} for r in rows_out[::-1]]}}
