"""Shared helpers: feature groups, loading, models, metrics with bootstrap CIs."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]

GROUPS = {
    "morph": lambda n: n.startswith("nuc_"),
    "graph": lambda n: n in ("n_nuclei", "density", "mst_max", "nn1_mean", "nn1_cv") or n.startswith(("del_", "mst_edge")),
    "spectral": lambda n: n.startswith(("spec_", "heat_")) or n == "knn_clust",
    "ph": lambda n: n.startswith(("h0_", "h1_", "betti1_")),
}
TOPO = ["graph", "spectral", "ph"]          # the cell-graph topology descriptors
HAND = ["morph", "graph", "spectral", "ph"]  # all handcrafted


def load_hand(prefix, groups):
    X = np.load(prefix + ".npy")
    names = json.load(open(prefix + ".json"))["names"]
    cols = [i for i, n in enumerate(names) if any(GROUPS[g](n) for g in groups)]
    X = X[:, cols]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, [names[i] for i in cols]


def labels_from_paths(paths):
    return np.array([CLASSES.index(p.split("/")[-2]) for p in paths])


def deep_model(seed=0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, random_state=seed))


def hand_model(seed=0):
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, early_stopping=False, random_state=seed)


def metrics(y, prob, n_classes):
    pred = prob.argmax(1)
    m = {"acc": accuracy_score(y, pred), "bacc": balanced_accuracy_score(y, pred),
         "f1": f1_score(y, pred, average="macro")}
    try:
        if n_classes == 2:
            m["auc"] = roc_auc_score(y, prob[:, 1])
        else:
            m["auc"] = roc_auc_score(y, prob, multi_class="ovr", average="macro")
    except ValueError:
        m["auc"] = float("nan")
    return m


def bootstrap_ci(y, prob, n_classes, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {k: [] for k in ("acc", "bacc", "f1", "auc")}
    for _ in range(B):
        i = rng.integers(0, n, n)
        m = metrics(y[i], prob[i], n_classes)
        for k in out:
            out[k].append(m[k])
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in out.items()}


def mcnemar(y, pa, pb):
    """Exact-binomial McNemar test on paired correctness of two prediction vectors."""
    from scipy.stats import binomtest
    a = pa == y
    b = pb == y
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
    return n01, n10, float(p)
