"""Agreement between our geometrically recovered LC25000 colon groups and the published
LC25000-clean prototype groups (Batchkala et al. 2024): ARI, AMI, pairwise precision/recall."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

g = pd.read_csv("results/lc_groups.csv")
ref = pd.read_csv("data/ext/LC25000-clean/kaggle/lc25000_image_groups.csv")
ref = ref[ref.tissue == "colon"].set_index("filename")
g["fn"] = g.path.str.split("/").str[-1]
g["ref"] = [f"{ref.loc[f, 'label']}_{ref.loc[f, 'group_id']}" for f in g.fn]


def pairs(lab):
    s = set()
    for _, idx in pd.Series(range(len(lab))).groupby(lab):
        v = idx.values
        s.update((a, b) for i, a in enumerate(v) for b in v[i + 1:])
    return s


P, R = pairs(g.group.values), pairs(g.ref.values)
tp = len(P & R)
out = {"ARI": adjusted_rand_score(g.ref, g.group), "AMI": adjusted_mutual_info_score(g.ref, g.group),
       "n_groups_ours": int(g.group.nunique()), "n_groups_ref": int(g.ref.nunique()),
       "pairs_ours": len(P), "pairs_ref": len(R), "pair_precision": tp / max(len(P), 1), "pair_recall": tp / max(len(R), 1),
       "ref_groups_split_across_ours": int((g.groupby("ref").group.nunique() > 1).sum()),
       "our_groups_merging_refs": int((g.groupby("group").ref.nunique() > 1).sum())}
json.dump(out, open("results/lc_compare_ref.json", "w"), indent=1)
print(json.dumps(out, indent=1))
