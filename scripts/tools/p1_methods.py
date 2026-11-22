"""Methods copied from Project 1 (dim-reduction-agent, scripts/reduce_dim.py,
scripts/cluster.py, scripts/evaluate.py), unchanged except that plan_schema
imports are dropped. Copied, not imported across folders.

- run_pca: PCA with a deeper diagnostic fit (variance captured, components for 90%)
- run_umap: UMAP, visualization only
- choose_and_fit: k-means with a silhouette scan and a DBSCAN density cross-check
- compute_trustworthiness
"""
import numpy as np

TRUSTWORTHINESS_SUBSAMPLE_THRESHOLD = 5000
TRUSTWORTHINESS_SUBSAMPLE_SIZE = 5000
TRUSTWORTHINESS_N_NEIGHBORS = 10

def run_pca(X, hp, seed):
    """Fits deeper than n_components asks for, so the fixed embedding it
    returns can be reported alongside how much variance it actually captured
    and how many components a 90%-variance target would need. The requested
    n_components is still exactly what gets returned as the embedding; this
    only adds diagnostic numbers to the sidecar output, per-component reasons
    still come from plan.json, not this heuristic."""
    from sklearn.decomposition import PCA

    n_requested = hp.get("n_components", 2)
    # Look 4x deeper than requested, capped at 200 and at what's available,
    # so the diagnostic fit stays cheap even on a large dataset.
    diagnostic_cap = min(4 * n_requested, 200, X.shape[0], X.shape[1])

    model = PCA(n_components=diagnostic_cap, random_state=seed)
    full_embedding = model.fit_transform(X)  # (n_samples, diagnostic_cap)
    embedding = full_embedding[:, :n_requested]  # (n_samples, n_requested): the actual returned embedding

    evr = model.explained_variance_ratio_  # length == diagnostic_cap
    cumulative = np.cumsum(evr)
    reached_90 = np.where(cumulative >= 0.90)[0]
    if len(reached_90) > 0:
        components_for_90pct = int(reached_90[0] + 1)
        is_lower_bound = False
    else:
        # 90% wasn't reached within the diagnostic fit; report a true lower
        # bound rather than guessing how many more components it would take.
        components_for_90pct = diagnostic_cap
        is_lower_bound = True

    return embedding, {
        "explained_variance_ratio": evr[:n_requested].tolist(),
        # Full spectrum from the diagnostic fit (up to diagnostic_cap components),
        # kept so a scree plot can show more than just the components used.
        "explained_variance_ratio_diagnostic": evr.tolist(),
        "variance_explained_by_used_components": round(float(evr[:n_requested].sum()), 4),
        "diagnostic_fit_components": diagnostic_cap,
        "components_needed_for_90pct_variance": components_for_90pct,
        "components_needed_for_90pct_variance_is_lower_bound": is_lower_bound,
    }


def run_umap(X, hp, seed):
    import umap

    model = umap.UMAP(
        n_components=hp.get("n_components", 2),
        n_neighbors=hp.get("n_neighbors", 15),
        min_dist=hp.get("min_dist", 0.1),
        random_state=seed,
        n_jobs=1,  # required by umap-learn for exact reproducibility with a fixed seed
    )
    return model.fit_transform(X), {}


SILHOUETTE_SCAN_SIZE = 5000  # silhouette is O(N^2); the k scan scores a fixed-seed subsample above this
KMEANS_N_INIT = 10

# --- Density cross-check: picking k so k-means doesn't merge genuinely distinct groups ---
#
# Plain silhouette-argmax favors the coarsest split in the range (its average is dominated by
# whichever partition has the fewest, best-separated blobs), so it can systematically miss a real,
# smaller group that sits close to a much larger one. Found on pbmc: a ~350-cell group, visibly its
# own island in every figure, stayed merged into the main cluster at every k up to a manually raised
# floor. This automates that manual investigation: DBSCAN on a visualization_only embedding (UMAP
# preferred; that objective preserves local neighborhoods/density directly, unlike t-SNE) nominates
# candidate groups from density alone, with no k or count chosen by hand. Those candidates are used
# ONLY to check the real clustering (k-means on the general_purpose source): the smallest scanned k
# where every candidate group has its own distinct majority k-means cluster is selected. The
# visualization_only embedding never feeds the clustering itself, only this diagnostic question,
# matching CLAUDE.md's guard rail (its own geometry is never trusted directly, only used to raise a
# candidate that's then verified against the general-purpose embedding before anything acts on it).
DENSITY_MIN_SAMPLES = 10
DENSITY_MIN_GROUP_FRACTION = 0.01  # a DBSCAN group must be >= 1% of the scored sample (and >= DENSITY_MIN_SAMPLES) to count
VIZ_PREFERENCE = ("umap", "tsne")  # UMAP preferred: its objective preserves local density/neighborhoods more directly


def _knee_eps(Z, min_samples):
    """Automatic DBSCAN eps via the k-distance-graph knee: the point of maximum perpendicular
    distance from the chord connecting the sorted k-distance curve's endpoints. Standard,
    parameter-free heuristic for where a point cloud's density visibly drops off; no eps chosen by
    hand for any particular dataset."""
    from sklearn.neighbors import NearestNeighbors

    nbrs = NearestNeighbors(n_neighbors=min_samples).fit(Z)
    dists, _ = nbrs.kneighbors(Z)
    kdist = np.sort(dists[:, -1])  # distance to each point's min_samples-th neighbor, ascending

    x = np.arange(len(kdist))
    p1, p2 = np.array([x[0], kdist[0]]), np.array([x[-1], kdist[-1]])
    line_norm = (p2 - p1) / np.linalg.norm(p2 - p1)
    vecs = np.stack([x - p1[0], kdist - p1[1]], axis=1)
    perp = vecs - np.outer(vecs @ line_norm, line_norm)
    return float(kdist[np.argmax(np.linalg.norm(perp, axis=1))])


def _density_reference_groups(viz_Z, min_group_size):
    """DBSCAN candidate groups on a 2D (or other) visualization embedding, dropping noise (-1) and
    anything smaller than min_group_size. Returns {label: boolean mask (len(viz_Z),)} and the eps used."""
    from sklearn.cluster import DBSCAN

    eps = _knee_eps(viz_Z, DENSITY_MIN_SAMPLES)
    labels = DBSCAN(eps=eps, min_samples=DENSITY_MIN_SAMPLES).fit_predict(viz_Z)
    groups = {
        int(lab): (labels == lab)
        for lab in np.unique(labels)
        if lab != -1 and int((labels == lab).sum()) >= min_group_size
    }
    return groups, eps


def _groups_map_to_distinct_clusters(groups, kmeans_labels, n_clusters):
    """True if every reference group's majority k-means cluster is unique to it, i.e. no two
    groups share a majority cluster (k-means hasn't merged genuinely distinct groups together)."""
    majority = {}
    for lab, mask in groups.items():
        counts = np.bincount(kmeans_labels[mask], minlength=n_clusters)
        majority[lab] = int(np.argmax(counts))
    return len(set(majority.values())) == len(groups), majority


def _select_k(fits, scores, candidates, viz_Z, idx):
    """Picks k. With a usable visualization_only embedding and >=2 significant density groups on
    it, picks the smallest scanned k where every group gets its own distinct k-means cluster.
    Otherwise (no such embedding, or fewer than 2 significant groups, or the check is never
    satisfied within the range) falls back to the silhouette argmax, as before. Returns (k, info)."""
    density = {"used": False}
    if viz_Z is not None:
        min_size = max(int(DENSITY_MIN_GROUP_FRACTION * len(idx)), DENSITY_MIN_SAMPLES)
        groups, eps = _density_reference_groups(viz_Z[idx], min_size)
        density = {
            "used": True,
            "eps": eps,
            "min_samples": DENSITY_MIN_SAMPLES,
            "n_significant_groups": len(groups),
            "group_sizes": sorted((int(m.sum()) for m in groups.values()), reverse=True),
        }
        if len(groups) >= 2:
            for kk in sorted(candidates):
                if scores.get(kk) is None:
                    continue
                distinct, majority = _groups_map_to_distinct_clusters(groups, fits[kk][idx], kk)
                if distinct:
                    density["selected_by"] = "density_cross_check"
                    density["majority_cluster_per_group"] = {str(g): c for g, c in majority.items()}
                    return kk, density
            density["selected_by"] = "density_cross_check_never_satisfied_in_range"

    scored = {kk: s for kk, s in scores.items() if s is not None}
    density.setdefault("selected_by", "silhouette_argmax")
    return max(scored, key=scored.get), density


def choose_and_fit(Z, k_range, k, seed, viz_embedding=None):
    """KMeans on Z (n, d). With `k` given, uses it. Otherwise picks k via `_select_k` (density
    cross-check against `viz_embedding` if given, else silhouette argmax) on a fixed-seed
    subsample. Returns (labels (n,), info dict)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = Z.shape[0]
    candidates = [k] if k is not None else list(range(k_range[0], min(k_range[1], n - 1) + 1))
    if not candidates or min(candidates) < 2 or max(candidates) >= n:
        raise ValueError(f"need 2 <= k < n_samples ({n}); got candidates {candidates}")

    # Fixed-seed subsample for scoring only (KMeans itself is fit on all n rows)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=SILHOUETTE_SCAN_SIZE, replace=False) if n > SILHOUETTE_SCAN_SIZE else np.arange(n)

    fits, scores = {}, {}
    for kk in candidates:
        labels = KMeans(n_clusters=kk, n_init=KMEANS_N_INIT, random_state=seed).fit_predict(Z)  # (n,)
        fits[kk] = labels
        # silhouette needs at least 2 distinct labels among the scored rows
        scores[kk] = float(silhouette_score(Z[idx], labels[idx])) if len(np.unique(labels[idx])) > 1 else None

    if not any(s is not None for s in scores.values()):
        raise ValueError("no candidate k produced a scorable clustering")

    if k is not None:
        best_k, k_selection = k, {"selected_by": "fixed"}
    else:
        best_k, k_selection = _select_k(fits, scores, candidates, viz_embedding, idx)

    # Relabel by cluster size (0 = largest) so label numbers are stable across reruns
    labels = fits[best_k]
    order = np.argsort(-np.bincount(labels, minlength=best_k), kind="stable")
    remap = np.empty(best_k, dtype=int)
    remap[order] = np.arange(best_k)
    labels = remap[labels]

    # k_selection["majority_cluster_per_group"], if present, was computed on the pre-relabel
    # k-means numbering (inside _select_k, before this remap exists); translate it through the
    # same remap so its cluster indices actually match cluster_sizes/the saved labels below,
    # instead of silently referring to a numbering nothing else in this file uses.
    if "majority_cluster_per_group" in k_selection:
        k_selection["majority_cluster_per_group"] = {
            g: int(remap[c]) for g, c in k_selection["majority_cluster_per_group"].items()
        }

    info = {
        "k": int(best_k),
        "k_was_fixed": k is not None,
        "k_selection": k_selection,
        "silhouette_by_k": {str(kk): s for kk, s in scores.items()},
        "silhouette_at_k": scores[best_k],
        "cluster_sizes": [int(c) for c in np.bincount(labels, minlength=best_k)],
        "n_samples": int(n),
        "n_scored": int(len(idx)),
        "silhouette_subsampled": bool(n > SILHOUETTE_SCAN_SIZE),
    }
    return labels, info


def compute_trustworthiness(X, embedding, seed):
    from sklearn.manifold import trustworthiness

    n = X.shape[0]
    if n > TRUSTWORTHINESS_SUBSAMPLE_THRESHOLD:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=TRUSTWORTHINESS_SUBSAMPLE_SIZE, replace=False)
        X_used, embedding_used = X[idx], embedding[idx]
        subsampled = True
    else:
        X_used, embedding_used = X, embedding
        subsampled = False

    score = trustworthiness(X_used, embedding_used, n_neighbors=TRUSTWORTHINESS_N_NEIGHBORS)
    return float(score), subsampled, X_used.shape[0]


