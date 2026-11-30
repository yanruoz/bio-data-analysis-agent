"""UMAP for visualization only (Project 1's run_umap). Draws small multiples
colored by up to four groupings. Its coordinates are saved as
visualization-only and can never feed another step.

Quality check: trustworthiness (k=10) of the UMAP layout vs the first two
principal components of the same representation (baseline)."""
import numpy as np

from tools import common
from tools.p1_methods import compute_trustworthiness, run_umap

MAX_POINTS = 15000


def run(ctx, inputs, params):
    X, meta = ctx.load_rep(inputs["rep"])
    rng = np.random.default_rng(ctx.seed)
    rows = np.sort(rng.choice(len(X), min(MAX_POINTS, len(X)), replace=False))
    Xs = X[rows].astype(np.float64)
    U, _ = run_umap(Xs, {"n_neighbors": params.get("n_neighbors", 15), "min_dist": params.get("min_dist", 0.3)}, ctx.seed)
    Xc = Xs - Xs.mean(0)
    _, _, Vt = np.linalg.svd(Xc[: min(5000, len(Xc))], full_matrices=False)
    P2 = Xc @ Vt[:2].T
    tw_u, sub, n_used = compute_trustworthiness(Xs, U, ctx.seed)
    tw_p, _, _ = compute_trustworthiness(Xs, P2, ctx.seed)
    full = np.full((len(X), 2), np.nan, dtype=np.float32)
    full[rows] = U
    ctx.save_rep(full, {"role": "visualization_only", "source": inputs["rep"], "method": "umap"})
    color_by = params.get("color_by", [])[:4]
    plt = common.style()
    n = max(1, len(color_by))
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.3), squeeze=False)
    for ax, g in zip(axes[0], color_by or [None]):
        vals = ctx.grouping(g)[rows] if g else np.array([None] * len(rows), dtype=object)
        if g and _is_continuous(vals):
            v = np.asarray(vals, dtype=float)
            sc = ax.scatter(U[:, 0], U[:, 1], s=2, c=v, cmap=_seq_cmap(), linewidths=0, rasterized=True)
            fig.colorbar(sc, ax=ax, shrink=0.7)
            ax.set_title(common.readable_ref(ctx, g)); ax.set_xticks([]); ax.set_yticks([])
        else:
            common.scatter_by_group(ax, U, vals, common.readable_ref(ctx, g) if g else "all samples")
    fig.suptitle(f"UMAP of {inputs['rep'].split(':', 1)[1]} (visualization only)", fontsize=10)
    fig.tight_layout(); fig.savefig(ctx.fig_path("umap")); plt.close(fig)
    return {"summary": f"UMAP of {len(rows)} samples; trustworthiness {tw_u:.3f} vs {tw_p:.3f} for the first two PCs",
            "metrics": {"trustworthiness": common.metric(tw_u, tw_p, "first two principal components", n_scored=n_used)},
            "figures": [ctx.rel(ctx.fig_path("umap"))],
            "details": {"n_points": int(len(rows)), "color_by": color_by}}


def _is_continuous(vals):
    try:
        v = np.asarray([x for x in vals if x is not None], dtype=float)
    except (TypeError, ValueError):
        return False
    return len(np.unique(v)) > 20


def _seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("seq", common.SEQ)
