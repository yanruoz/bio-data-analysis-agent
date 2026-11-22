"""Count or continuous matrix -> analysis-ready representation.

Steps (each optional, applied in this order): depth normalization to 10k per
sample, log1p, keep the top-variance features, regress out covariates
(e.g. cell-cycle scores saved by another step), standardize features.
Normalization and top-variance selection follow Project 1's preprocessing
(scripts/reduce_dim.py there).
"""
import numpy as np
import scipy.sparse as sp

from tools.cell_cycle import lognorm


def run(ctx, inputs, params):
    mod = ctx.ds.modalities[inputs["modality"]]
    if mod.X is None:
        raise ValueError(f"modality {inputs['modality']!r} has no matrix (kind {mod.kind})")
    X = mod.X.tocsr() if sp.issparse(mod.X) else sp.csr_matrix(np.asarray(mod.X))
    steps = []
    if params.get("normalize", True) and params.get("log1p", True):
        X = lognorm(X); steps.append("normalize_total_1e4+log1p")
    elif params.get("log1p", False):
        X = X.astype(np.float64); X.data = np.log1p(X.data); steps.append("log1p")
    n_top = params.get("n_top_features")
    names = np.asarray(mod.feature_names)
    if n_top and n_top < X.shape[1]:
        mean = np.asarray(X.mean(axis=0)).ravel()
        var = np.asarray(X.multiply(X).mean(axis=0)).ravel() - mean ** 2
        keep = np.sort(np.argsort(-var)[:n_top])
        X = X[:, keep]; names = names[keep]; steps.append(f"top_variance_{n_top}")
    D = X.toarray().astype(np.float32)
    covs = []
    for ref in params.get("regress_out", []):
        C, meta = ctx.load_rep(ref)
        covs.append(C); steps.append(f"regress_out:{ref}")
    if covs:
        C = np.column_stack([np.ones(len(D))] + covs).astype(np.float64)
        beta, *_ = np.linalg.lstsq(C, D.astype(np.float64), rcond=None)
        D = (D - C @ beta).astype(np.float32)
    if params.get("standardize", True):
        D = (D - D.mean(0)) / np.maximum(D.std(0), 1e-6); steps.append("standardize")
    rid = ctx.save_rep(D, {"role": "representation", "source": f"modality:{inputs['modality']}",
                           "steps": steps, "feature_names": names[:50].tolist(), "n_features": int(D.shape[1])})
    np.save(ctx.out / "reps" / f"{rid}__features.npy", names)
    return {"summary": f"{inputs['modality']}: {' -> '.join(steps)}; {D.shape[0]} x {D.shape[1]}",
            "metrics": {}, "figures": [], "rep": rid, "details": {"steps": steps, "shape": list(D.shape)}}
