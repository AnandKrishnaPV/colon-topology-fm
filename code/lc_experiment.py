"""Experiment 1b: how much do random splits inflate LC25000 colon accuracy?

Same features, same classifiers, two split protocols (5-fold, 3 repeats each):
  random  : StratifiedKFold on images (what most published LC25000 work does)
  grouped : StratifiedGroupKFold on the recovered source groups (no source image on both sides)
Also reports, for the random protocol, the share of test images whose source group is present in
the training fold, and a 1-nearest-neighbour probe (pure memorisation).
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from common import deep_model, hand_model, load_hand, metrics, HAND, TOPO

g = pd.read_csv("results/lc_groups.csv")
paths = [l.strip() for l in open("features/lc_paths.txt")]
assert list(g.path) == paths
y, grp = g.label.values, g.group.values

feats = {f"deep:{b}": np.load(f"features/lc_{b}.npy") for b in ["vit_in21k", "phikon", "phikon2"]}
feats["hand:topo"] = load_hand("features/lc_graph", TOPO)[0]
feats["hand:all"] = load_hand("features/lc_graph", HAND)[0]
feats["hand:colour"] = np.load("features/lc_colour.npy")

# Prototype groups published by Batchkala et al. (LC25000-clean), matched by file name
ref = pd.read_csv("data/ext/LC25000-clean/kaggle/lc25000_image_groups.csv")
ref = ref[ref.tissue == "colon"].set_index("filename")
grp_ref = np.array([f"{ref.loc[p.split('/')[-1], 'label']}_{ref.loc[p.split('/')[-1], 'group_id']}" for p in paths])

rows, leak = [], []
for seed in range(3):
    splitters = {"random": StratifiedKFold(5, shuffle=True, random_state=seed).split(paths, y),
                 "grouped": StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(paths, y, grp),
                 "grouped_ref": StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(paths, y, grp_ref)}
    for proto, it in splitters.items():
        for fold, (tr, te) in enumerate(it):
            seen = np.isin(grp[te], grp[tr]).mean()
            seen_ref = np.isin(grp_ref[te], grp_ref[tr]).mean()
            leak.append({"protocol": proto, "seed": seed, "fold": fold, "test_in_train_group_frac": seen,
                         "test_in_train_refgroup_frac": seen_ref})
            for name, X in feats.items():
                if name.startswith("deep"):
                    clfs = {"logreg": deep_model(seed)}
                    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
                    knn = KNeighborsClassifier(1).fit(Xn[tr], y[tr])
                    p = np.eye(2)[knn.predict(Xn[te])]
                    rows.append({"protocol": proto, "seed": seed, "fold": fold, "features": name, "clf": "1nn", **metrics(y[te], p, 2)})
                else:
                    clfs = {"hgb": hand_model(seed)}
                for cn, c in clfs.items():
                    p = c.fit(X[tr], y[tr]).predict_proba(X[te])
                    rows.append({"protocol": proto, "seed": seed, "fold": fold, "features": name, "clf": cn, **metrics(y[te], p, 2)})
            print(proto, seed, fold, round(seen, 3), flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/lc_split_results.csv", index=False)
pd.DataFrame(leak).to_csv("results/lc_split_leak.csv", index=False)
summ = df.groupby(["features", "clf", "protocol"])[["acc", "auc", "bacc"]].agg(["mean", "std"]).round(4)
summ.to_csv("results/lc_split_summary.csv")
print(summ)
