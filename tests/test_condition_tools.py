"""Condition-vs-control tools on a synthetic replicated screen:
pseudobulk DE finds a planted effect and not a null one; per-cell mode is
labelled exploratory; CPCA beats PCA when the effect hides under strong
shared variation; energy distance ranks the planted condition first.

Run from the repo root:  venv/bin/python -m unittest discover -s tests -v
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
import loaders  # noqa: E402
from tools import common, cpca, de, effect_size, preprocess  # noqa: E402

NAME = "_synth_screen_tmp"


def make_screen(root):
    import anndata as ad
    import scipy.sparse as sp
    rng = np.random.default_rng(3)
    n_per, p = 150, 400
    rows = []
    for rep in ("r1", "r2", "r3"):
        for cond in ("ctrl", "HIT", "NULL"):
            rows += [(rep, cond)] * n_per
    obs = pd.DataFrame(rows, columns=["rep", "cond"])
    n = len(obs)
    mu = np.exp(rng.normal(0.5, 1, p))
    scale = np.ones((n, p))
    nuisance = rng.normal(0, 1, n)                      # strong shared variation (e.g. a cycle-like program)
    scale[:, :80] *= np.exp(0.8 * nuisance)[:, None]
    for i, r in enumerate(("r1", "r2", "r3")):          # replicate shifts
        scale[(obs.rep == r).to_numpy(), 80:120] *= 1 + 0.3 * i
    hit = (obs.cond == "HIT").to_numpy()
    scale[hit, 200:230] *= 2.0                          # planted effect
    X = rng.poisson(mu * scale).astype(np.float32)
    obs.index = [f"c{i}" for i in range(n)]
    d = root / NAME
    d.mkdir()
    ad.AnnData(sp.csr_matrix(X), obs=obs, var=pd.DataFrame(index=[f"g{j}" for j in range(p)])).write_h5ad(d / "rna.h5ad")
    # 4-feature panel: only P0 drops (to a third) in HIT; P1-P3 are unchanged
    pm = np.array([300.0, 100.0, 100.0, 100.0]) * np.ones((n, 4))
    pm[hit, 0] /= 3
    P = rng.poisson(pm * np.exp(rng.normal(0, 0.2, (n, 1)))).astype(np.float32)
    ad.AnnData(sp.csr_matrix(P), obs=obs, var=pd.DataFrame(index=[f"P{j}" for j in range(4)])).write_h5ad(d / "prot.h5ad")
    (d / "DATA_DESCRIPTION.md").write_text("# s\n\n## Loading\n- modality.rna: file=rna.h5ad | kind=counts\n"
                                           "- modality.prot: file=prot.h5ad | kind=counts\n"
                                           "- design.condition: column=cond | control=ctrl\n- batch.replicate: column=rep\n")


class TestConditionTools(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        make_screen(Path(cls.tmp.name))
        cls._orig = loaders.load_dataset.__defaults__
        loaders.load_dataset.__defaults__ = (True, Path(cls.tmp.name))
        ctx = common.Context(NAME, "prep")
        preprocess.run(ctx, {"modality": "rna"}, {"n_top_features": None})

    @classmethod
    def tearDownClass(cls):
        loaders.load_dataset.__defaults__ = cls._orig
        shutil.rmtree(REPO / "outputs" / NAME, ignore_errors=True)
        cls.tmp.cleanup()

    def test_pseudobulk_finds_planted_effect_only(self):
        res = de.run(common.Context(NAME, "de"), {"modality": "rna", "condition": "design:condition"},
                     {"control": "ctrl", "replicate": "batch:replicate"})
        pc = res["details"]["per_condition"]
        self.assertIn("pseudobulk", res["details"]["mode"])
        self.assertGreaterEqual(pc["HIT"]["n_de_fdr05"], 15)
        self.assertLessEqual(pc["NULL"]["n_de_fdr05"], 2)
        self.assertEqual(pc["HIT"]["n_replicates"], 3)
        top = {t["feature"] for t in pc["HIT"]["top_features"]}
        self.assertTrue(top <= {f"g{j}" for j in range(200, 230)})

    def test_small_panel_normalization(self):
        def lfc(norm):
            res = de.run(common.Context(NAME, "de_p_" + norm), {"modality": "prot", "condition": "design:condition"},
                         {"control": "ctrl", "replicate": "batch:replicate", "normalization": norm})
            return res["details"]["per_condition"]["HIT"]["log2fc_all"]
        lib, mean = lfc("library_size"), lfc("per_cell_mean")
        self.assertLess(mean["P0"], -1.2)
        self.assertTrue(all(abs(mean[f"P{j}"]) < 0.15 for j in (1, 2, 3)))
        self.assertTrue(all(lib[f"P{j}"] > 0.4 for j in (1, 2, 3)))  # the compositional artifact

    def test_per_cell_mode_is_exploratory(self):
        res = de.run(common.Context(NAME, "de_cell"), {"modality": "rna", "condition": "design:condition"},
                     {"control": "ctrl"})
        self.assertIn("EXPLORATORY", res["details"]["mode"])
        self.assertTrue(all(m.get("exploratory") for m in res["metrics"].values()))

    def test_cpca_beats_pca_and_removes_nuisance(self):
        res = cpca.run(common.Context(NAME, "cp"), {"rep": "step:prep", "condition": "design:condition"},
                       {"control": "ctrl", "nuisance_groupings": ["batch:replicate"], "min_cells": 50})
        m = res["metrics"]["condition_knn_macro_f1_heldout"]
        self.assertGreater(res["details"]["chosen_alpha"], 0)
        self.assertGreater(m["value"], m["baseline"])

    def test_effect_size_ranks_hit_first(self):
        res = effect_size.run(common.Context(NAME, "ed"), {"rep": "step:prep", "condition": "design:condition"},
                              {"control": "ctrl", "replicate": "batch:replicate", "n_perm": 50, "n_dims": 400})
        pc = res["details"]["per_condition"]
        self.assertGreater(pc["HIT"]["e_distance"], pc["NULL"]["e_distance"])
        self.assertLess(pc["HIT"]["q"], 0.05)


if __name__ == "__main__":
    unittest.main()
