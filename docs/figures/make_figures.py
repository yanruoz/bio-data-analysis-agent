"""Build the two slide figures in docs/figures/ (not part of the pipeline).

architecture.png: the TikZ pipeline diagram from docs/report.tex, rendered alone.
cpca_schematic.png: an illustration of contrastive PCA on synthetic points (not data).

Run from the repo root: venv/bin/python docs/figures/make_figures.py  (needs tectonic, pdftoppm)
"""
import re
import subprocess
import tempfile
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOCS = Path(__file__).resolve().parent.parent
OUT = DOCS / "figures"


def architecture():
    tex = (DOCS / "report.tex").read_text()
    pic = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", tex, re.S).group(0)
    doc = "\n".join([
        r"\documentclass[border=6pt]{standalone}", r"\usepackage[T1]{fontenc}", r"\usepackage{lmodern}",
        r"\usepackage{tikz}", r"\usetikzlibrary{positioning,arrows.meta,fit}",
        r"\newcommand{\code}[1]{\texttt{\detokenize{#1}}}", r"\begin{document}", pic, r"\end{document}"])
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "arch.tex").write_text(doc)
        subprocess.run(["tectonic", "-X", "compile", "arch.tex"], cwd=t, check=True, capture_output=True)
        subprocess.run(["pdftoppm", "-r", "400", "-png", "-singlefile", "arch.pdf", str(OUT / "architecture")],
                       cwd=t, check=True)


def cpca_schematic():
    rng = np.random.default_rng(0)
    ctrl = rng.normal(0, [2.2, 0.35], (500, 2))                       # large shared variation along x
    fg = np.vstack([rng.normal([0, 1.3], [2.2, 0.35], (140, 2)),      # perturbed: same shared variation,
                    rng.normal([0, -1.3], [2.2, 0.35], (140, 2))])    # plus extra variation along y
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, pts, color, title in ((axes[0], ctrl, "#8a8984", "Background: control cells"),
                                  (axes[1], fg, "#2a78d6", "Foreground: perturbed cells")):
        ax.scatter(*pts.T, s=8, c=color, linewidths=0)
        ax.set_title(title, fontsize=14)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-7, 7); ax.set_ylim(-4, 4)
        for s in ax.spines.values():
            s.set_color("#cccbc5")
    arrow = dict(arrowstyle="-|>", lw=2.5, mutation_scale=20)
    for ax in axes:
        ax.annotate("", (5.8, -3.0), (-5.8, -3.0), arrowprops=dict(color="#52514e", **arrow))
        ax.annotate("", (-5.8, 3.2), (-5.8, -3.0), arrowprops=dict(color="#eb6834", **arrow))
        ax.text(0.5, -3.65, "PCA direction: shared nuisance variation", ha="center", fontsize=10, color="#52514e")
        ax.text(-5.3, 2.9, "contrastive direction", fontsize=11, color="#eb6834")
    fig.suptitle("Contrastive PCA keeps directions with high foreground and low background variance", fontsize=13)
    fig.text(0.5, 0.01, "Schematic with synthetic points, not data", ha="center", fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "cpca_schematic.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    cpca_schematic()
