"""Cross-modal agreement between two paired representations.

Retrieval: for each test sample in modality A, rank all test samples of
modality B and record where its own partner lands (recall@1/@10 and median
rank, both directions). Representations from the same multi-modal encoder
share a space and are compared by cosine similarity directly; otherwise a
CCA (canonical correlation analysis) map is fitted on the training split.
Baseline: chance recall (k / number of candidates).

Label agreement (optional): for each test sample in A, the fraction of its 10
nearest B neighbours that share its label, vs the chance level (sum of
squared label frequencies).
"""
import numpy as np

from tools import common

KS = [1, 10]


def _split(ctx, n, seed):
    s = ctx.split()
    if s is not None:
        s = np.asarray(s).astype(str)
        if (s == "train").any() and (s == "test").any():
            return np.where(s == "train")[0], np.where(s == "test")[0], "official"
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    return p[: int(0.8 * n)], p[int(0.8 * n):], "random 80/20"


def _norm(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def run(ctx, inputs, params):
    (ra, rb) = inputs["reps"][:2]
    A, ma = ctx.load_rep(ra)
    B, mb = ctx.load_rep(rb)
    tr, te, split_kind = _split(ctx, len(A), ctx.seed)
    shared = ma.get("shared_space_group") and ma.get("shared_space_group") == mb.get("shared_space_group")
    if shared:
        Fa, Fb, how = _norm(A[te]), _norm(B[te]), "shared encoder space (cosine)"
    else:
        from sklearn.cross_decomposition import CCA
        k = int(min(params.get("cca_components", 32), A.shape[1], B.shape[1]))
        cca = CCA(n_components=k, max_iter=1000).fit(A[tr], B[tr])
        Fa, Fb = cca.transform(A[te], B[te])
        Fa, Fb, how = _norm(Fa), _norm(Fb), f"CCA ({k} components) fitted on train"
    S = Fa @ Fb.T
    n = len(te)
    metrics = {}
    for direction, M in (("a_to_b", S), ("b_to_a", S.T)):
        ranks = (M > M[np.arange(n), np.arange(n)][:, None]).sum(1)  # 0 = partner ranked first
        for k in KS:
            metrics[f"recall@{k}__{direction}"] = common.metric(np.mean(ranks < k), k / n, "chance (k / candidates)", n_candidates=n)
        metrics[f"median_rank__{direction}"] = common.metric(np.median(ranks) + 1, (n + 1) / 2, "chance (middle rank)")
    for g in params.get("labels", []):
        v = np.asarray(ctx.grouping(g))[te]
        ok = np.array([x is not None for x in v])
        if ok.sum() < 50:
            continue
        y = v.astype(str)
        Sk = S[np.ix_(ok, ok)]
        top = np.argsort(-Sk, axis=1)[:, :10]
        yk = y[ok]
        agree = float((yk[top] == yk[:, None]).mean())
        _, cnt = np.unique(yk, return_counts=True)
        metrics[f"label_agreement@10__{g}"] = common.metric(agree, float(((cnt / cnt.sum()) ** 2).sum()), "chance (sum of squared label frequencies)", n=int(ok.sum()))
    plt = common.style()
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    names = [f"{d} @{k}" for d in ("a_to_b", "b_to_a") for k in KS]
    vals = [metrics[f"recall@{k}__{d}"]["value"] for d in ("a_to_b", "b_to_a") for k in KS]
    base = [metrics[f"recall@{k}__{d}"]["baseline"] for d in ("a_to_b", "b_to_a") for k in KS]
    ax.bar(range(4), vals, color=common.SERIES[0], width=0.6)
    ax.scatter(range(4), base, marker="_", s=300, color=common.INK, label="chance")
    ax.set_xticks(range(4), [x.replace("a_to_b", f"{ra.split(':')[1]}→{rb.split(':')[1]}").replace("b_to_a", f"{rb.split(':')[1]}→{ra.split(':')[1]}") for x in names], rotation=20, ha="right", fontsize=7)
    ax.set_ylabel("recall"); ax.set_ylim(0, 1); ax.legend()
    ax.set_title("Cross-modal retrieval (test split)")
    for i, v_ in enumerate(vals):
        ax.text(i, v_, f"{v_:.2f}", ha="center", va="bottom", fontsize=7, color=common.INK2)
    fig.tight_layout(); fig.savefig(ctx.fig_path("retrieval")); plt.close(fig)
    return {"summary": f"{ra} vs {rb}: recall@10 {metrics['recall@10__a_to_b']['value']} (chance {metrics['recall@10__a_to_b']['baseline']}) via {how}",
            "metrics": metrics, "figures": [ctx.rel(ctx.fig_path("retrieval"))],
            "details": {"a": ra, "b": rb, "comparison": how, "split": split_kind, "n_test": int(n)}}
