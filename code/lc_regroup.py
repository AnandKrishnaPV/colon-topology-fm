"""Source groups for LC25000 colon from verified pairs, with a threshold set from a null distribution.

Null: inlier counts for 3,000 cross-class pairs (adenocarcinoma vs benign cannot share a source image):
1,500 random pairs and 1,500 hardest pairs (nearest cross-class neighbour in embedding space).
Threshold T = 20 inliers, about twice the largest null value. Groups = connected components of pairs >= T.
Also writes a threshold sensitivity table against the LC25000-clean prototype groups.
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

T = 20
pairs = pd.read_csv("results/lc_audit_pairs.csv")
paths = [l.strip() for l in open("features/lc_paths.txt")]
y = np.array([1 if "/colon_aca/" in p else 0 for p in paths])
null = np.concatenate([np.load("results/lc_null_hard.npy"), np.load("results/lc_null_random.npy")])
ref = pd.read_csv("data/ext/LC25000-clean/kaggle/lc25000_image_groups.csv")
ref = ref[ref.tissue == "colon"].set_index("filename")
gref = np.array([f"{ref.loc[p.split('/')[-1], 'label']}_{ref.loc[p.split('/')[-1], 'group_id']}" for p in paths])


def components(t):
    par = list(range(len(paths)))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in pairs.loc[pairs.inliers >= t, ["i", "j"]].values:
        ra, rb = f(a), f(b)
        if ra != rb:
            par[ra] = rb
    return np.unique([f(i) for i in range(len(paths))], return_inverse=True)[1]


sens = []
for t in [12, 15, 20, 30, 50, 100]:
    gid = components(t)
    s = pd.Series(gid).value_counts()
    sens.append({"threshold": t, "n_groups": len(s), "singletons": int((s == 1).sum()), "median_size": float(s.median()),
                 "max_size": int(s.max()), "ari_vs_ref": round(adjusted_rand_score(gref, gid), 4)})
pd.DataFrame(sens).to_csv("results/lc_threshold_sensitivity.csv", index=False)

gid = components(T)
g = pd.DataFrame({"path": paths, "label": y, "group": gid})
g.to_csv("results/lc_groups.csv", index=False)
sizes = g.groupby("group").size()
exact = json.load(open("results/lc_audit_summary_T100.json"))["exact_pixel_duplicates"]
summ = {"n_images": len(paths), "exact_pixel_duplicates": exact, "candidate_pairs": int(len(pairs)),
        "null_pairs": int(len(null)), "null_max_inliers": int(null.max()),
        "null_p999": float(np.percentile(null, 99.9)), "inlier_threshold": T,
        "verified_duplicate_pairs": int((pairs.inliers >= T).sum()), "n_groups": int(sizes.size),
        "n_groups_per_class": {int(c): int(g[g.label == c].group.nunique()) for c in (0, 1)},
        "singletons": int((sizes == 1).sum()),
        "group_size": {"mean": float(sizes.mean()), "median": float(sizes.median()), "min": int(sizes.min()), "max": int(sizes.max())},
        "groups_of_20": int((sizes == 20).sum()),
        "mixed_label_groups": int((g.groupby("group").label.nunique() > 1).sum()),
        "ari_vs_ref": round(adjusted_rand_score(gref, gid), 4), "ami_vs_ref": round(adjusted_mutual_info_score(gref, gid), 4)}
json.dump(summ, open("results/lc_audit_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
print(pd.DataFrame(sens))
