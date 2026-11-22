"""Cell-cycle scoring for human gene-expression counts.

Gene lists: the S and G2/M phase genes of Tirosh et al. (Science 2016), the
lists scanpy uses in its cell-cycle tutorial (regev_lab_cell_cycle_genes.txt)
and Seurat ships as cc.genes. They live here and nowhere else: skills and
AGENT.md never name genes.

Scoring follows scanpy.tl.score_genes: the mean log-normalized expression of a
gene set minus the mean of reference genes drawn from the same expression bins
(25 bins, 50 reference genes per set gene). Phase: S or G2M when that score is
positive and larger than the other, else G1 (scanpy.tl.score_genes_cell_cycle).
"""
import numpy as np
import scipy.sparse as sp

S_GENES = [
    "MCM5", "PCNA", "TYMS", "FEN1", "MCM2", "MCM4", "RRM1", "UNG", "GINS2", "MCM6", "CDCA7", "DTL", "PRIM1",
    "UHRF1", "MLF1IP", "HELLS", "RFC2", "RPA2", "NASP", "RAD51AP1", "GMNN", "WDR76", "SLBP", "CCNE2", "UBR7",
    "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1", "TIPIN", "DSCC1", "BLM", "CASP8AP2",
    "USP1", "CLSPN", "POLA1", "CHAF1B", "BRIP1", "E2F8",
]
G2M_GENES = [
    "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80", "CKS2", "NUF2", "CKS1B", "MKI67",
    "TMPO", "CENPF", "TACC3", "FAM64A", "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB", "BUB1", "KIF11", "ANP32E",
    "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "HN1", "CDC20", "TTK", "CDC25C", "KIF2C", "RANGAP1", "NCAPD2",
    "DLGAP5", "CDCA2", "CDCA8", "ECT2", "KIF23", "HMMR", "AURKA", "PSRC1", "ANLN", "LBR", "CKAP5", "CENPE",
    "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA",
]
MIN_FOUND_FRACTION = 0.5   # score only if at least half of each list is present
N_BINS = 25
N_REF = 50


def lognorm(X):
    """Counts -> log1p(counts per 10k), sparse in, sparse out."""
    X = X.tocsr().astype(np.float64) if sp.issparse(X) else sp.csr_matrix(np.asarray(X, dtype=np.float64))
    lib = np.asarray(X.sum(axis=1)).ravel()
    lib[lib == 0] = 1
    Xn = sp.diags(1e4 / lib) @ X
    Xn.data = np.log1p(Xn.data)
    return Xn.tocsr()


def _score_set(Xn, mean_expr, bins, idx_set, rng):
    ref = []
    for b in np.unique(bins[idx_set]):
        pool = np.where(bins == b)[0]
        ref.extend(rng.choice(pool, min(N_REF, len(pool)), replace=False))
    ref = np.setdiff1d(np.unique(ref), idx_set)
    s = np.asarray(Xn[:, idx_set].mean(axis=1)).ravel()
    r = np.asarray(Xn[:, ref].mean(axis=1)).ravel() if len(ref) else 0.0
    return s - r


def score(Xn, gene_names, seed=0):
    """Xn: log-normalized cells x genes. Returns dict with s_score, g2m_score,
    phase arrays and coverage, or None when too few listed genes are present."""
    names = np.asarray([str(g).upper() for g in gene_names])
    pos = {g: i for i, g in enumerate(names)}
    s_idx = np.array([pos[g] for g in S_GENES if g in pos], dtype=int)
    g_idx = np.array([pos[g] for g in G2M_GENES if g in pos], dtype=int)
    cover = {"s_found": int(len(s_idx)), "s_listed": len(S_GENES),
             "g2m_found": int(len(g_idx)), "g2m_listed": len(G2M_GENES)}
    if len(s_idx) < MIN_FOUND_FRACTION * len(S_GENES) or len(g_idx) < MIN_FOUND_FRACTION * len(G2M_GENES):
        return None, cover
    rng = np.random.default_rng(seed)
    mean_expr = np.asarray(Xn.mean(axis=0)).ravel()
    ranks = np.argsort(np.argsort(mean_expr))
    bins = (ranks * N_BINS // len(mean_expr)).astype(int)
    s = _score_set(Xn, mean_expr, bins, s_idx, rng)
    g = _score_set(Xn, mean_expr, bins, g_idx, rng)
    phase = np.where((s > g) & (s > 0), "S", np.where((g > s) & (g > 0), "G2M", "G1"))
    return {"s_score": s, "g2m_score": g, "phase": phase}, cover


def r2_on_pcs(Z, evr, covariates):
    """Fraction of each PC's variance explained by a linear fit on the
    covariates (cells x k), averaged with PC-variance weights; plus PC1's R^2."""
    C = np.column_stack([np.ones(len(Z)), covariates])
    r2 = []
    for j in range(Z.shape[1]):
        z = Z[:, j]
        beta, *_ = np.linalg.lstsq(C, z, rcond=None)
        tot = ((z - z.mean()) ** 2).sum()
        r2.append(1 - ((z - C @ beta) ** 2).sum() / tot if tot > 0 else 0.0)
    r2 = np.clip(np.array(r2), 0, 1)
    w = evr[: len(r2)] / evr[: len(r2)].sum()
    return float((w * r2).sum()), float(r2[0]), float(r2.max())


def run(ctx, inputs, params):
    """Plan-step entry: scores per sample saved as a 2-column representation
    (S, G2M) for use as covariates, and the phase saved as a grouping."""
    from tools import common
    mod = ctx.ds.modalities[inputs["modality"]]
    Xn = lognorm(mod.X)
    sc, cover = score(Xn, mod.feature_names, ctx.seed)
    if sc is None:
        raise ValueError(f"too few cell-cycle genes found in {inputs['modality']}: {cover}")
    S = np.column_stack([sc["s_score"], sc["g2m_score"]])
    rid = ctx.save_rep(S, {"role": "representation", "source": f"modality:{inputs['modality']}",
                           "method": "cell-cycle scores (S, G2M)", "columns": ["s_score", "g2m_score"]})
    gid = ctx.save_grouping(sc["phase"], {"source": rid, "kind": "cell-cycle phase"}, name=f"{ctx.step_id}_phase")
    ph, n = np.unique(sc["phase"], return_counts=True)
    frac = {k: common.rnd(v / n.sum(), 4) for k, v in zip(ph, n)}
    return {"summary": f"cell-cycle scores for {len(S)} samples; phase fractions {frac}",
            "metrics": {f"phase_fraction__{k}": common.metric(v) for k, v in frac.items()},
            "figures": [], "rep": rid, "grouping": gid,
            "details": {"genes": cover, "phase_grouping": f"step:{gid}"}}
