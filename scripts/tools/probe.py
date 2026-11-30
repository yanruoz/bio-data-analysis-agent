"""Label probe: how well a label can be predicted from each representation.

Uses the official train/test split when the dataset has one, else stratified
80/20 splits over three seeds. Classes with fewer than `min_class_train`
training samples are excluded and listed. Two classifiers: kNN (k=15, cosine)
and class-balanced logistic regression on standardized features.

Metrics per representation x classifier: macro-F1 (headline, robust to
imbalance; spread = SD over the three splits, or over 200 bootstrap resamples
of the test set when the official split is used), balanced accuracy, accuracy. Baselines: majority-class macro-F1
and the expected macro-F1 of guessing by class frequency. Per-class F1 is in
details so a reader can see which classes drive the average.
"""
import numpy as np

from tools import common

SEEDS = [0, 1, 2]
N_BOOT = 200


def _splits(ctx, ok, y):
    split = ctx.split()
    if split is not None:
        s = np.asarray(split)[ok].astype(str)
        tr, te = np.where(s == "train")[0], np.where(s == "test")[0]
        if len(tr) and len(te):
            return [("official", tr, te)]
    from sklearn.model_selection import train_test_split
    out = []
    for sd in SEEDS:
        tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=sd)
        out.append((f"seed{sd}", tr, te))
    return out


def _fit_predict(model, Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    if model == "knn":
        clf = KNeighborsClassifier(n_neighbors=15, metric="cosine")
        return clf.fit(Xtr, ytr).predict(Xte)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=LOGREG_C)
    return clf.fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))


LOGREG_C = 1.0


def run(ctx, inputs, params):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
    label = inputs["label"]
    v = ctx.grouping(label)
    ok = np.array([x is not None for x in v])
    y_all = np.asarray(v[ok]).astype(str)
    reps = {}
    for r in inputs["reps"]:
        X, _ = ctx.load_rep(r)
        reps[r.split(":", 1)[1]] = X[ok].astype(np.float64)
    if params.get("concat") and len(reps) > 1:
        reps["+".join(reps)] = np.hstack(list(reps.values()))
    splits = _splits(ctx, ok, y_all)
    min_tr = int(params.get("min_class_train", 10))
    models = params.get("models", ["knn", "logistic"])
    metrics, per_class, excluded = {}, {}, set()
    for split_name, tr, te in splits:
        cls, cnt = np.unique(y_all[tr], return_counts=True)
        keep_cls = set(cls[cnt >= min_tr])
        excluded |= set(cls[cnt < min_tr]) | (set(np.unique(y_all[te])) - set(cls))
        tr = tr[np.isin(y_all[tr], list(keep_cls))]
        te = te[np.isin(y_all[te], list(keep_cls))]
        ytr, yte = y_all[tr], y_all[te]
        labs = sorted(keep_cls)
        maj = max(labs, key=lambda c: (ytr == c).sum())
        base_major = f1_score(yte, np.full(len(yte), maj), average="macro", labels=labs, zero_division=0)
        freq = np.array([(ytr == c).mean() for c in labs]); tf = np.array([(yte == c).mean() for c in labs])
        # expected per-class F1 when guessing class c with probability freq_c: precision tf_c, recall freq_c
        base_rand = float(np.mean([2 * p * q / (p + q) if p + q > 0 else 0 for p, q in zip(tf, freq)]))
        for rname, X in reps.items():
            for m in models:
                pred = _fit_predict(m, X[tr], ytr, X[te])
                key = f"{rname}__{m}"
                d = metrics.setdefault(key, {"macro_f1": [], "balanced_accuracy": [], "accuracy": [], "base_major": [], "base_rand": []})
                d["macro_f1"].append(f1_score(yte, pred, average="macro", labels=labs, zero_division=0))
                if len(splits) == 1:  # one fixed split: spread from bootstrap resamples of the test set
                    brng = np.random.default_rng(ctx.seed)
                    boots = []
                    for _ in range(N_BOOT):
                        ix = brng.integers(0, len(yte), len(yte))
                        boots.append(f1_score(yte[ix], pred[ix], average="macro", labels=labs, zero_division=0))
                    d["boot_sd"] = float(np.std(boots))
                d["balanced_accuracy"].append(balanced_accuracy_score(yte, pred))
                d["accuracy"].append(accuracy_score(yte, pred))
                d["base_major"].append(base_major); d["base_rand"].append(base_rand)
                pc = f1_score(yte, pred, average=None, labels=labs, zero_division=0)
                per_class.setdefault(key, []).append(dict(zip(labs, pc)))
    out = {}
    for key, d in metrics.items():
        sd = float(np.std(d["macro_f1"])) if len(d["macro_f1"]) > 1 else None
        spread = {"sd_over_splits": common.rnd(sd)} if sd is not None else {"sd_bootstrap_test": common.rnd(d.get("boot_sd"))}
        out[f"macro_f1__{key}"] = common.metric(np.mean(d["macro_f1"]), np.mean(d["base_rand"]),
                                                "frequency-matched random guessing", majority_class_baseline=common.rnd(np.mean(d["base_major"])),
                                                n_splits=len(d["macro_f1"]), **spread)
        out[f"balanced_accuracy__{key}"] = common.metric(np.mean(d["balanced_accuracy"]), 1.0 / max(1, len(per_class[key][0])),
                                                         "chance (1 / number of classes)")
        out[f"accuracy__{key}"] = common.metric(np.mean(d["accuracy"]))
    pcm = {k: {c: common.rnd(np.mean([s[c] for s in v])) for c in v[0]} for k, v in per_class.items()}
    # figure: per-class F1 for the logistic model of each representation
    plt = common.style()
    keys = [k for k in pcm if k.endswith("__logistic")] or list(pcm)
    classes = list(pcm[keys[0]])
    fig, ax = plt.subplots(figsize=(min(8, 0.5 * len(classes) * len(keys) + 3.2), 2.8))
    width = 0.8 / len(keys)
    for i, k in enumerate(keys):
        ax.bar(np.arange(len(classes)) + i * width, [pcm[k][c] for c in classes], width=width * 0.92,
               color=common.SERIES[i % 8], label=" + ".join(common.readable_ref(ctx, "step:" + n) for n in k.rsplit("__", 1)[0].split("+")))
    ax.set_xticks(np.arange(len(classes)) + width * (len(keys) - 1) / 2, classes, rotation=30, ha="right")
    ax.set_ylabel("F1 (test)"); ax.set_ylim(0, 1)
    ax.set_title(f"Per-class F1 for {common.readable_ref(ctx, label)} (logistic probe)")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(ctx.fig_path("per_class_f1")); plt.close(fig)
    best = max((k for k in out if k.startswith("macro_f1__")), key=lambda k: out[k]["value"])
    return {"summary": f"{label}: best macro-F1 {out[best]['value']} ({best.split('__', 1)[1]}) vs random {out[best]['baseline']}",
            "metrics": out, "figures": [ctx.rel(ctx.fig_path("per_class_f1"))],
            "details": {"label": label, "split": splits[0][0] if len(splits) == 1 else "stratified 80/20 x3 seeds",
                        "n_labeled": int(ok.sum()), "excluded_classes": sorted(excluded),
                        "per_class_f1": pcm}}
