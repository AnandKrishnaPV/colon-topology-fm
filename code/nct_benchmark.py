"""Experiment 2-4: train on NCT-CRC-HE-100K (stratified subset), test on external CRC-VAL-HE-7K.

  E2 main table (1,500 tiles per class) : deep-only (3 backbones), handcrafted groups, early and late fusion, bootstrap CIs
  E3 significance    : McNemar, fusion vs deep-only, per backbone
  E4 learning curves : n labelled tiles per class in {10,25,50,100,250,500,1000,all}, 5 seeds
  E5 interpretability: permutation importance of handcrafted descriptors on the external set

Fusion weights are chosen on out-of-fold training predictions only; the external set is used
once, for reporting.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix
from common import (CLASSES, HAND, TOPO, load_hand, labels_from_paths, deep_model, hand_model,
                    metrics, bootstrap_ci, mcnemar)

BACKBONES = ["vit_in21k", "phikon", "phikon2"]
NC = len(CLASSES)


def load():
    tr_paths = [l.strip() for l in open("features/nct_paths.txt")]
    te_paths = [l.strip() for l in open("features/val_paths.txt")]
    ytr, yte = labels_from_paths(tr_paths), labels_from_paths(te_paths)
    D = {b: (np.load(f"features/nct_{b}.npy"), np.load(f"features/val_{b}.npy")) for b in BACKBONES}
    return ytr, yte, D


def hand(groups):
    Xtr, names = load_hand("features/nct_graph", groups)
    Xte, _ = load_hand("features/val_graph", groups)
    return Xtr, Xte, names


def oof(model_fn, X, y, seed=0):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(model_fn(seed), X, y, cv=skf, method="predict_proba", n_jobs=-1)


def best_weight(pd_, ph_, y):
    ws = np.round(np.arange(0, 1.01, 0.1), 2)
    from sklearn.metrics import balanced_accuracy_score
    sc = [balanced_accuracy_score(y, (w * pd_ + (1 - w) * ph_).argmax(1)) for w in ws]
    return float(ws[int(np.argmax(sc))])


def main():
    ytr, yte, D = load()
    rows, preds, cis = [], {}, {}

    def record(name, family, prob, extra=None):
        m = metrics(yte, prob, NC)
        ci = bootstrap_ci(yte, prob, NC, B=1000)
        r = {"model": name, "family": family, **{k: round(v, 4) for k, v in m.items()}}
        for k, (lo, hi) in ci.items():
            r[f"{k}_lo"], r[f"{k}_hi"] = round(lo, 4), round(hi, 4)
        if extra:
            r.update(extra)
        rows.append(r)
        preds[name] = prob
        print(name, {k: round(v, 4) for k, v in m.items()}, flush=True)

    # handcrafted
    hand_oof = {}
    for g in ["morph", "graph", "spectral", "ph", "topo", "hand"]:
        groups = TOPO if g == "topo" else HAND if g == "hand" else [g]
        Xtr, Xte, names = hand(groups)
        mdl = hand_model().fit(Xtr, ytr)
        record(f"hand:{g}", "handcrafted", mdl.predict_proba(Xte), {"n_features": Xtr.shape[1]})
        if g in ("topo", "hand"):
            hand_oof[g] = (oof(hand_model, Xtr, ytr), mdl)
        if g == "hand":
            hand_full = (mdl, Xte, names)

    # colour-only control (no spatial or nuclear information)
    Ctr, Cte = np.load("features/nct_colour.npy"), np.load("features/val_colour.npy")
    record("hand:colour", "colour control", hand_model().fit(Ctr, ytr).predict_proba(Cte), {"n_features": Ctr.shape[1]})

    # deep and fusion
    weights = {}
    for b in BACKBONES:
        Xtr, Xte = D[b]
        mdl = deep_model().fit(Xtr, ytr)
        pdeep = mdl.predict_proba(Xte)
        record(f"deep:{b}", "deep", pdeep, {"n_features": Xtr.shape[1]})
        poof = oof(deep_model, Xtr, ytr)
        for g in ("topo", "hand"):
            hoof, hm = hand_oof[g]
            w = best_weight(poof, hoof, ytr)
            weights[f"{b}+{g}"] = w
            Xh_te = hand(TOPO if g == "topo" else HAND)[1]
            record(f"late:{b}+{g}", "late fusion", w * pdeep + (1 - w) * hm.predict_proba(Xh_te), {"w_deep": w})
            # early fusion: concatenate standardised blocks, logistic regression
            Htr, Hte, _ = hand(TOPO if g == "topo" else HAND)
            s1, s2 = StandardScaler().fit(Xtr), StandardScaler().fit(np.log1p(np.abs(Htr)) * np.sign(Htr))
            f = lambda X, H: np.hstack([s1.transform(X), s2.transform(np.log1p(np.abs(H)) * np.sign(H))])
            em = deep_model().fit(f(Xtr, Htr), ytr)
            record(f"early:{b}+{g}", "early fusion", em.predict_proba(f(Xte, Hte)))

    df = pd.DataFrame(rows)
    df.to_csv("results/nct_main.csv", index=False)
    np.savez_compressed("results/nct_test_probs.npz", y=yte, **{k.replace(":", "__").replace("+", "_p_"): v for k, v in preds.items()})

    # McNemar: fusion vs its deep-only backbone
    mc = []
    for b in BACKBONES:
        for kind in ("late", "early"):
            for g in ("topo", "hand"):
                a = preds[f"{kind}:{b}+{g}"].argmax(1)
                d = preds[f"deep:{b}"].argmax(1)
                n01, n10, p = mcnemar(yte, a, d)
                mc.append({"fusion": f"{kind}:{b}+{g}", "vs": f"deep:{b}", "fusion_right_deep_wrong": n01,
                           "deep_right_fusion_wrong": n10, "p_value": p})
    pd.DataFrame(mc).to_csv("results/nct_mcnemar.csv", index=False)

    # confusion matrices for the best of each family
    cms = {}
    for fam in df.family.unique():
        best = df[df.family == fam].sort_values("bacc").iloc[-1].model
        cms[best] = confusion_matrix(yte, preds[best].argmax(1), labels=range(NC)).tolist()
    json.dump({"weights": weights, "confusion": cms}, open("results/nct_extras.json", "w"), indent=1)

    # permutation importance (handcrafted, all groups) on external set
    mdl, Xte, names = hand_full
    pi = permutation_importance(mdl, Xte, yte, scoring="balanced_accuracy", n_repeats=10, random_state=0, n_jobs=-1)
    pd.DataFrame({"feature": names, "importance": pi.importances_mean, "std": pi.importances_std}) \
        .sort_values("importance", ascending=False).to_csv("results/nct_perm_importance.csv", index=False)

    learning_curve(ytr, yte, D, weights)


def learning_curve(ytr, yte, D, weights):
    Htr, Hte, _ = hand(HAND)
    Ttr, Tte, _ = hand(TOPO)
    out = []
    for n in [10, 25, 50, 100, 250, 500, 1000, None]:
        for seed in range(5 if n else 1):
            rng = np.random.default_rng(seed)
            if n:
                idx = np.concatenate([rng.choice(np.where(ytr == c)[0], n, replace=False) for c in range(NC)])
            else:
                idx = np.arange(len(ytr))
            ph = hand_model(seed).fit(Htr[idx], ytr[idx]).predict_proba(Hte)
            pt = hand_model(seed).fit(Ttr[idx], ytr[idx]).predict_proba(Tte)
            res = {"hand": ph, "topo": pt}
            for b in BACKBONES:
                pdp = deep_model(seed).fit(D[b][0][idx], ytr[idx]).predict_proba(D[b][1])
                res[f"deep:{b}"] = pdp
                res[f"late:{b}+hand"] = weights[f"{b}+hand"] * pdp + (1 - weights[f"{b}+hand"]) * ph
            for k, p in res.items():
                m = metrics(yte, p, NC)
                out.append({"n_per_class": n or "all", "seed": seed, "model": k, **m})
            print("LC", n, seed, flush=True)
    pd.DataFrame(out).to_csv("results/nct_learning_curve.csv", index=False)


if __name__ == "__main__":
    main()
