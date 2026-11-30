"""Shared helpers for analysis tools: the run context, representations passed
between plan steps, grouping variables, figure style, and JSON output.

A tool is a module in scripts/tools/ with a `run(ctx, inputs, params)` function
returning a result dict:
    {"summary": "<one line>",
     "metrics": {<name>: {"value": x, "baseline": b, "baseline_kind": "...", ...}, ...},
     "figures": [<paths relative to outputs/<dataset>/>],
     "rep": "<rep id>" (optional: a samples x dims representation saved for later steps),
     "grouping": "<grouping id>" (optional: per-sample labels saved for later steps),
     "details": {...}}
Each tool runs in its own process (scripts/run_tool.py), so one failure never
stops the others.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import loaders

REPO = loaders.REPO

# Reference palette (dataviz skill, light mode): categorical slots in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#b5b4ad"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIVERGING = ("#2a78d6", "#f0efec", "#e34948")
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3de"


def readable_ref(ctx, ref):
    """Plot label for a grouping or step reference: 'design:condition' -> 'condition',
    'step:<id>' -> the step's tool label and modality from plan.json (ids stay out of figures)."""
    ref = str(ref)
    if ref.startswith("qc:") and ref.count(":") >= 2:
        _, mod, col = ref.split(":", 2)
        return f"{col.replace('_', ' ')} ({mod})"
    if not ref.startswith("step:"):
        return ref.split(":", 1)[-1].replace("_", " ")
    try:
        from tool_menu import MENU
        steps = {st["id"]: st for st in json.loads((ctx.out / "plan.json").read_text()).get("steps", [])}
        st = steps[ref[5:]]
        lab = MENU.get(st["tool"], {}).get("label", st["tool"])
        cur, mod = st, None
        for _ in range(10):
            ins = cur.get("inputs", {})
            if "modality" in ins:
                enc = (cur.get("params") or {}).get("encoder")
                mod = f"{ins['modality']}, {enc}" if enc else ins["modality"]; break
            r = ins.get("rep")
            if not (isinstance(r, str) and r.startswith("step:") and r[5:] in steps):
                break
            cur = steps[r[5:]]
        extra = " after regression" if (st.get("params") or {}).get("regress_out") else ""
        if st["tool"] == "pca" and cur is not st and (cur.get("params") or {}).get("regress_out"):
            extra = " after regression"
        return f"{lab} ({mod}){extra}" if mod else lab + extra
    except Exception:
        return ref[5:].replace("_", " ")


def rnd(x, k=4):
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return x
    return round(xf, k) if np.isfinite(xf) else None


class Context:
    def __init__(self, dataset, step_id="adhoc", seed=0):
        self.dataset = dataset
        self.step_id = step_id
        self.seed = seed
        self.out = REPO / "outputs" / dataset
        for sub in ("reps", "groupings", "figures", "results", "metrics"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)
        self._ds = None

    @property
    def ds(self):
        if self._ds is None:
            self._ds = loaders.load_dataset(self.dataset)
        return self._ds

    @property
    def ids(self):
        return self.ds.obs.index

    # ── representations ──
    def save_rep(self, Z, meta, name=None):
        rid = name or self.step_id
        np.save(self.out / "reps" / f"{rid}.npy", np.asarray(Z, dtype=np.float32))
        (self.out / "reps" / f"{rid}.json").write_text(json.dumps(meta | {"shape": list(np.shape(Z))}, indent=2))
        return rid

    def load_rep(self, ref):
        """ref: 'step:<id>' (a saved representation)."""
        if not ref.startswith("step:"):
            raise ValueError(f"representation inputs are 'step:<id>', got {ref!r}")
        rid = ref.split(":", 1)[1]
        path = self.out / "reps" / f"{rid}.npy"
        if not path.exists():
            raise ValueError(f"no representation saved by step {rid!r}")
        meta = json.loads((self.out / "reps" / f"{rid}.json").read_text())
        if meta.get("role") == "visualization_only":
            raise ValueError(f"step {rid!r} is visualization-only and cannot feed another step")
        return np.load(path), meta

    # ── groupings ──
    def save_grouping(self, values, meta, name=None):
        gid = name or self.step_id
        pd.DataFrame({"id": self.ids, "value": pd.Series(values, dtype=object).values}).to_csv(
            self.out / "groupings" / f"{gid}.csv", index=False)
        (self.out / "groupings" / f"{gid}.json").write_text(json.dumps(meta, indent=2))
        return gid

    def grouping(self, ref):
        """Per-sample values (object array aligned to samples, None = missing).
        ref: 'label:<n>', 'design:<n>', 'batch:<n>', 'split', 'meta:<col>', or 'step:<id>'."""
        if ref.startswith("step:"):
            df = pd.read_csv(self.out / "groupings" / f"{ref.split(':', 1)[1]}.csv", dtype={"value": object})
            return df["value"].where(df["value"].notna(), None).to_numpy(dtype=object)
        if ref not in self.ds.obs.columns:
            raise ValueError(f"unknown grouping {ref!r}; available: "
                             f"{[c for c in self.ds.obs.columns if not c.startswith('qc:')][:30]}")
        v = self.ds.obs[ref].astype(object)
        v = v.where(v.notna() & ~v.astype(str).str.lower().isin(["nan", "none", ""]), None)
        return v.to_numpy(dtype=object)

    def split(self):
        """Official split if the dataset declares one, else None."""
        return self.ds.obs["split"].to_numpy(dtype=object) if "split" in self.ds.obs.columns else None

    # ── figures ──
    def fig_path(self, name):
        return self.out / "figures" / f"{self.step_id}__{name}.png"

    def rel(self, path):
        return str(Path(path).relative_to(self.out))


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": False, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
        "figure.dpi": 150,
    })
    return plt


def category_colors(values, max_slots=8):
    """Fixed-order slots for the most frequent categories; the rest fold into 'Other'."""
    s = pd.Series(values, dtype=object).dropna().astype(str)
    order = s.value_counts().index.tolist()
    cmap = {c: SERIES[i] for i, c in enumerate(order[:max_slots])}
    return cmap, order


def scatter_by_group(ax, Z2, values, title, max_slots=8, label_centroids=True):
    """2-D scatter colored by a grouping; categories beyond the slot count are
    grey 'Other'; missing values are drawn first in light grey. Group names are
    written at their centroids so identity is not carried by color alone."""
    vals = pd.Series(values, dtype=object)
    cmap, order = category_colors(vals, max_slots)
    miss = vals.isna().to_numpy()
    lab = vals.astype(str).to_numpy()
    if miss.any():
        ax.scatter(Z2[miss, 0], Z2[miss, 1], s=2, c="#dedcd5", linewidths=0, label="missing", rasterized=True)
    other = ~miss & ~np.isin(lab, list(cmap))
    if other.any():
        ax.scatter(Z2[other, 0], Z2[other, 1], s=2, c=OTHER, linewidths=0, label="other", rasterized=True)
    cents = {}
    for c, col in cmap.items():
        m = ~miss & (lab == c)
        ax.scatter(Z2[m, 0], Z2[m, 1], s=2, c=col, linewidths=0, label=c, rasterized=True)
        if m.sum() > 20:
            cents[c] = (np.median(Z2[m, 0]), np.median(Z2[m, 1]))
    if label_centroids and len(cents) >= 2:
        # label a group at its centroid only when no other centroid is close (overlapping groups stay legend-only)
        span = np.nanmax(Z2, 0) - np.nanmin(Z2, 0)
        diag = float(np.hypot(*span)) or 1.0
        pts = np.array(list(cents.values()))
        for i, (c, (cx, cy)) in enumerate(cents.items()):
            d = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            d[i] = np.inf
            if d.min() > 0.08 * diag:
                ax.text(cx, cy, c, fontsize=7, color=INK, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", fc=SURFACE, ec="none", alpha=0.75))
    ax.set_title(title)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(markerscale=4, fontsize=7, loc="best", ncol=1 if len(cmap) < 6 else 2)


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False, default=_default) + "\n")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return rnd(o, 6)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


def metric(value, baseline=None, baseline_kind=None, **extra):
    """A metric entry. Every headline metric carries a baseline and says what kind."""
    out = {"value": rnd(value)}
    if baseline is not None:
        out["baseline"] = rnd(baseline)
        out["baseline_kind"] = baseline_kind
    out.update({k: (rnd(v) if isinstance(v, (float, np.floating)) else v) for k, v in extra.items()})
    return out
