"""Unsupervised clusters (Project 1's k-means with silhouette scan), compared
with known groupings by adjusted Rand index (ARI) and normalized mutual
information (NMI). Baseline: the same scores after permuting the grouping
(95th percentile of 20 permutations). The cluster labels are saved as a
grouping that later steps (e.g. marker tests) can use."""
import numpy as np
import pandas as pd

from tools import common
from tools.p1_methods import choose_and_fit

MAX_DIMS = 30
N_PERM = 20


def run(ctx, inputs, params):
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    X, meta = ctx.load_rep(inputs["rep"])
    Z = X[:, :MAX_DIMS].astype(np.float64)
    k = params.get("k")
    k_range = params.get("k_range", [2, 15])
    labels, info = choose_and_fit(Z, k_range, k, ctx.seed)
    gid = ctx.save_grouping([f"c{int(l)}" for l in labels], {"source": inputs["rep"], "k": info["k"]})
    rng = np.random.default_rng(ctx.seed)
    metrics = {"silhouette": common.metric(info["silhouette_at_k"], k=info["k"])}
    first = None
    for g in params.get("compare_to", []):
        v = ctx.grouping(g)
        ok = np.array([x is not None for x in v])
        y = np.asarray(v[ok]).astype(str)
        if len(np.unique(y)) < 2:
            continue
        ari = adjusted_rand_score(y, labels[ok]); nmi = normalized_mutual_info_score(y, labels[ok])
        null_a = [adjusted_rand_score(rng.permutation(y), labels[ok]) for _ in range(N_PERM)]
        null_n = [normalized_mutual_info_score(rng.permutation(y), labels[ok]) for _ in range(N_PERM)]
        metrics[f"ari__{g}"] = common.metric(ari, np.quantile(null_a, 0.95), "95th percentile over 20 label permutations", n=int(ok.sum()))
        metrics[f"nmi__{g}"] = common.metric(nmi, np.quantile(null_n, 0.95), "95th percentile over 20 label permutations")
        first = first or (g, y, labels[ok])
    figs = []
    if first:
        g, y, lab = first
        tab = pd.crosstab(pd.Series(lab, name="cluster"), pd.Series(y, name=g))
        frac = tab.div(tab.sum(1), axis=0)
        plt = common.style()
        from matplotlib.colors import LinearSegmentedColormap
        fig, ax = plt.subplots(figsize=(0.45 * frac.shape[1] + 2.4, 0.32 * frac.shape[0] + 1.6))
        im = ax.imshow(frac.values, cmap=LinearSegmentedColormap.from_list("s", common.SEQ), vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(frac.shape[1]), frac.columns, rotation=45, ha="right")
        ax.set_yticks(range(frac.shape[0]), [f"c{c} (n={tab.sum(1)[c]})" for c in frac.index])
        ax.set_title(f"Cluster composition by {common.readable_ref(ctx, g)}")
        fig.colorbar(im, ax=ax, shrink=0.8, label="fraction of cluster")
        fig.tight_layout(); fig.savefig(ctx.fig_path("composition")); plt.close(fig)
        figs.append(ctx.rel(ctx.fig_path("composition")))
    return {"summary": f"k-means k={info['k']} (silhouette {info['silhouette_at_k']:.3f})", "metrics": metrics,
            "figures": figs, "grouping": gid,
            "details": {"k": info["k"], "k_selection": info["k_selection"]["selected_by"],
                        "cluster_sizes": info["cluster_sizes"],
                        "silhouette_by_k": {k_: common.rnd(v) for k_, v in info["silhouette_by_k"].items()}}}
