"""PCA (Project 1's run_pca) on a representation, with a noise baseline:
the variance the same number of components capture after each feature is
permuted independently (structure destroyed, marginals kept)."""
import numpy as np

from tools import common
from tools.p1_methods import run_pca

NULL_ROWS = 3000


def run(ctx, inputs, params):
    X, meta = ctx.load_rep(inputs["rep"])
    k = int(params.get("n_components", 30))
    k = min(k, X.shape[1], X.shape[0] - 1)
    Z, info = run_pca(X.astype(np.float64), {"n_components": k}, ctx.seed)
    rng = np.random.default_rng(ctx.seed)
    rows = rng.choice(len(X), min(NULL_ROWS, len(X)), replace=False)
    Xn = X[rows].copy()
    for j in range(Xn.shape[1]):
        Xn[:, j] = Xn[rng.permutation(len(rows)), j]
    _, null = run_pca(Xn.astype(np.float64), {"n_components": k}, ctx.seed)
    evr = np.array(info["explained_variance_ratio"])
    rid = ctx.save_rep(Z, {"role": "representation", "source": inputs["rep"], "method": "pca",
                           "explained_variance_ratio": evr.tolist()})
    plt = common.style()
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(np.arange(1, k + 1), evr, color=common.SERIES[0], lw=2, label="data")
    ax.plot(np.arange(1, k + 1), null["explained_variance_ratio"], color=common.OTHER, lw=2, ls="--", label="permuted features")
    ax.set_xlabel("component"); ax.set_ylabel("variance explained"); ax.legend()
    ax.set_title("PCA variance by component")
    fig.tight_layout(); fig.savefig(ctx.fig_path("scree")); plt.close(fig)
    return {"summary": f"PCA {k} components capture {evr.sum():.3f} of variance "
                       f"(permuted-feature baseline {null['variance_explained_by_used_components']:.3f})",
            "metrics": {"variance_explained": common.metric(evr.sum(), null["variance_explained_by_used_components"],
                                                            "independently permuted features"),
                        "pc1_variance": common.metric(evr[0], null["explained_variance_ratio"][0], "independently permuted features"),
                        "components_for_90pct": common.metric(info["components_needed_for_90pct_variance"],
                                                              lower_bound=info["components_needed_for_90pct_variance_is_lower_bound"])},
            "figures": [ctx.rel(ctx.fig_path("scree"))], "rep": rid,
            "details": {"explained_variance_ratio": [common.rnd(v) for v in evr]}}
