"""All manuscript figures, drawn from the saved results (no hand-entered numbers)."""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.spatial import Delaunay, cKDTree
from ripser import ripser

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "legend.frameon": False})
FAM = {"deep": "#3b6ea8", "handcrafted": "#c9733a", "late fusion": "#4a9a6b", "early fusion": "#8a6bb0", "colour control": "#8c8c8c"}
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
NICE = {"deep:vit_in21k": "ViT-B/16 (ImageNet)", "deep:phikon": "Phikon", "deep:phikon2": "Phikon-v2",
        "hand:morph": "Nuclear morphology", "hand:graph": "Graph statistics", "hand:spectral": "Laplacian spectrum",
        "hand:ph": "Persistent homology", "hand:topo": "Graph + spectrum + PH", "hand:hand": "All handcrafted",
        "hand:all": "All handcrafted", "hand:colour": "Colour only"}


def nice(m):
    if m in NICE:
        return NICE[m]
    kind, rest = m.split(":")
    b, g = rest.split("+")
    return f"{NICE['deep:' + b]} + {'topology' if g == 'topo' else 'all handcrafted'} ({kind})"


def fig1_pipeline():
    """Example tile -> StarDist nuclei -> Delaunay / kNN graph -> Laplacian spectrum -> persistence diagram."""
    paths = [l.strip() for l in open("features/val_paths.txt")]
    C = np.load("features/val_graph_centroids.npz")
    picks = []
    for cls in ("TUM", "NORM", "LYM"):
        idx = [i for i, p in enumerate(paths) if f"/{cls}/" in p]
        n = np.array([len(C[f"arr_{i}"]) for i in idx[:400]])
        picks.append(idx[int(np.argsort(np.abs(n - np.median(n)))[0])])
    fig, ax = plt.subplots(3, 5, figsize=(11, 6.8))
    for r, i in enumerate(picks):
        cls = paths[i].split("/")[-2]
        P = C[f"arr_{i}"]  # micrometres
        im = np.asarray(Image.open(paths[i]).convert("RGB"))
        px = P / 0.5
        ax[r, 0].imshow(im); ax[r, 0].set_ylabel(cls, fontsize=10)
        ax[r, 1].imshow(im); ax[r, 1].scatter(px[:, 0], px[:, 1], s=5, c="#00e676", edgecolors="none")
        if len(P) >= 4:
            tri = Delaunay(P)
            ax[r, 2].triplot(px[:, 0], px[:, 1], tri.simplices, lw=0.4, color="#3b6ea8")
        ax[r, 2].scatter(px[:, 0], px[:, 1], s=4, c="k"); ax[r, 2].set_xlim(0, 224); ax[r, 2].set_ylim(224, 0); ax[r, 2].set_aspect("equal")
        for a in ax[r, :3]:
            a.set_xticks([]); a.set_yticks([])
        if len(P) >= 6:
            k = 5
            _, j = cKDTree(P).query(P, k=k + 1)
            A = np.zeros((len(P), len(P)))
            A[np.repeat(np.arange(len(P)), k), j[:, 1:].ravel()] = 1
            A = np.maximum(A, A.T)
            d = A.sum(1)
            lam = np.linalg.eigvalsh(np.eye(len(P)) - A / np.sqrt(np.outer(d, d)))
            ax[r, 3].hist(lam, bins=np.linspace(0, 2, 21), color="#4a9a6b")
        ax[r, 3].set_xlabel("eigenvalue of normalised Laplacian"); ax[r, 3].set_ylabel("count")
        if len(P) >= 4:
            dg = ripser(P, maxdim=1)["dgms"]
            h0 = dg[0][np.isfinite(dg[0][:, 1])]
            m = max(h0[:, 1].max() if len(h0) else 1, dg[1][:, 1].max() if len(dg[1]) else 1) * 1.05
            ax[r, 4].scatter(np.zeros(len(h0)), h0[:, 1], s=6, c="#3b6ea8", label="H$_0$")
            ax[r, 4].scatter(dg[1][:, 0], dg[1][:, 1], s=8, c="#c9733a", label="H$_1$")
            ax[r, 4].plot([0, m], [0, m], "k:", lw=0.6); ax[r, 4].set_xlim(-1, m); ax[r, 4].set_ylim(-1, m)
            ax[r, 4].set_xlabel("birth (µm)"); ax[r, 4].set_ylabel("death (µm)")
            if r == 0:
                ax[r, 4].legend(loc="lower right")
        ax[r, 1].set_title(f"{len(P)} nuclei" if r else f"StarDist nuclei\n{len(P)} nuclei")
    for a, t in zip(ax[0], ["H&E tile (112 µm)", None, "Delaunay graph", "Laplacian spectrum (k-NN)", "Rips persistence"]):
        if t:
            a.set_title(t)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_pipeline.png"); fig.savefig(f"{OUT}/fig1_pipeline.pdf"); plt.close(fig)


def fig2_audit():
    pairs = pd.read_csv("results/lc_audit_pairs.csv")
    s = json.load(open("results/lc_audit_summary.json"))
    g = pd.read_csv("results/lc_groups.csv")
    split = pd.read_csv("results/lc_split_results.csv")
    fig = plt.figure(figsize=(11, 6.5))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05])
    a = fig.add_subplot(gs[0, 0])
    a.hist(pairs.inliers.clip(upper=300), bins=np.arange(0, 305, 5), color="#777")
    a.axvline(s["inlier_threshold"], color="#c0392b", lw=1)
    a.set_yscale("log"); a.set_xlabel("RANSAC inliers (SIFT, candidate pairs)"); a.set_ylabel("pairs")
    a.set_title("a  Geometric verification")
    b = fig.add_subplot(gs[0, 1])
    sizes = g.groupby("group").size()
    b.hist(sizes, bins=np.arange(0.5, sizes.max() + 1.5, 1), color="#3b6ea8")
    b.set_xlabel("images per recovered source group"); b.set_ylabel("groups")
    b.set_title(f"b  {s['n_groups']} groups from 10,000 images")
    # montage of one median-size group
    c = fig.add_subplot(gs[0, 2:])
    med = int(sizes.median())
    gid = sizes[sizes == med].index[0]
    ps = g[g.group == gid].path.tolist()[:8]
    tiles = [np.asarray(Image.open(p).convert("RGB").resize((160, 160))) for p in ps]
    c.imshow(np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:8])])); c.axis("off")
    c.set_title(f"c  {len(ps)} of the {med} images in one recovered group (different file names)")
    d = fig.add_subplot(gs[1, :])
    sm = split.groupby(["features", "clf", "protocol"]).acc.agg(["mean", "std"]).reset_index()
    order = [("deep:vit_in21k", "1nn"), ("deep:vit_in21k", "logreg"), ("deep:phikon", "1nn"), ("deep:phikon", "logreg"),
             ("deep:phikon2", "logreg"), ("hand:topo", "hgb"), ("hand:all", "hgb"), ("hand:colour", "hgb")]
    PROTOS = [("random", "#bbbbbb", "random split"), ("grouped", "#c0392b", "grouped (ours)"),
              ("grouped_ref", "#7b241c", "grouped (LC25000-clean)")]
    W = 0.27
    labels = {"1nn": "1-NN", "logreg": "logistic", "hgb": "gradient boosting"}
    x = np.arange(len(order))
    for k, (proto, col, lab) in enumerate(PROTOS):
        v = [sm[(sm.features == f) & (sm.clf == c_) & (sm.protocol == proto)] for f, c_ in order]
        m = [float(r["mean"].iloc[0]) if len(r) else np.nan for r in v]
        e = [float(r["std"].iloc[0]) if len(r) else 0 for r in v]
        d.bar(x + (k - 1) * W, m, W, yerr=e, color=col, label=lab, capsize=2)
        for xi, mi in zip(x, m):
            d.text(xi + (k - 1) * W, max(0.755, mi - 0.006), f"{mi:.3f}", ha="center", va="top", fontsize=5.5,
                   rotation=90, color="white" if k else "black")
    ft = pd.read_csv("results/lc_finetune.csv") if os.path.exists("results/lc_finetune.csv") else None
    names = [f"{NICE.get(f, f).replace('All handcrafted','All handcrafted')}\n{labels[c_]}" for f, c_ in order]
    if ft is not None:
        xi = len(order)
        for k, (proto, col, _) in enumerate(PROTOS[:2]):
            r = ft[ft.protocol == proto].acc
            d.bar(xi + (k - 1) * W, r.mean(), W, yerr=r.std(), color=col, capsize=2)
            d.text(xi + (k - 1) * W, r.mean() - 0.006, f"{r.mean():.3f}", ha="center", va="top", fontsize=5.5,
                   rotation=90, color="white" if k else "black")
        names.append("ResNet-18\nfine-tuned")
    d.set_xticks(np.arange(len(names))); d.set_xticklabels(names, fontsize=7)
    lo = np.nanmin(sm["mean"]) - 0.05
    d.set_ylim(max(0.5, lo), 1.01); d.set_ylabel("accuracy (5-fold × 3 repeats)")
    d.legend(loc="lower left"); d.set_title("d  Accuracy on LC25000 colon under image-level vs source-grouped splits")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_lc_audit.png"); fig.savefig(f"{OUT}/fig2_lc_audit.pdf"); plt.close(fig)


def fig3_main():
    df = pd.read_csv("results/nct_main.csv")
    df = df.sort_values("bacc")
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    y = np.arange(len(df))
    ax.errorbar(df.bacc, y, xerr=[df.bacc - df.bacc_lo, df.bacc_hi - df.bacc], fmt="none", ecolor="#999", lw=1)
    ax.scatter(df.bacc, y, c=[FAM[f] for f in df.family], s=28, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([nice(m) for m in df.model], fontsize=7)
    ax.set_xlabel("balanced accuracy on external CRC-VAL-HE-7K (95% bootstrap CI)")
    for f, c in FAM.items():
        ax.scatter([], [], c=c, label=f)
    ax.legend(loc="lower right")
    ax.grid(axis="x", lw=0.3)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig3_external.png"); fig.savefig(f"{OUT}/fig3_external.pdf"); plt.close(fig)


def fig4_lc():
    lc = pd.read_csv("results/nct_learning_curve.csv")
    lc["n"] = lc.n_per_class.replace("all", 1500).astype(int)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for a, b in zip(axs, ["vit_in21k", "phikon", "phikon2"]):
        for m, col, lab in [(f"deep:{b}", FAM["deep"], "deep only"), ("hand", FAM["handcrafted"], "all handcrafted"),
                            ("topo", "#e0a96d", "topology only"), (f"late:{b}+hand", FAM["late fusion"], "late fusion")]:
            s = lc[lc.model == m].groupby("n").bacc.agg(["mean", "std"])
            a.plot(s.index, s["mean"], "-o", ms=3, color=col, label=lab)
            a.fill_between(s.index, s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0), color=col, alpha=0.15, lw=0)
        a.set_xscale("log"); a.set_xlabel("labelled training tiles per class"); a.set_title(NICE[f"deep:{b}"])
        a.grid(lw=0.3)
    axs[0].set_ylabel("balanced accuracy (external)"); axs[0].legend(loc="lower right")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig4_learning_curves.png"); fig.savefig(f"{OUT}/fig4_learning_curves.pdf"); plt.close(fig)


def fig5_importance():
    pi = pd.read_csv("results/nct_perm_importance.csv").head(15)[::-1]
    grp = lambda n: "morph" if n.startswith("nuc_") else "spectral" if n.startswith(("spec_", "heat_")) or n == "knn_clust" \
        else "ph" if n.startswith(("h0_", "h1_", "betti1_")) else "graph"
    col = {"morph": "#777", "graph": "#3b6ea8", "spectral": "#4a9a6b", "ph": "#c9733a"}
    from common import load_hand, HAND, labels_from_paths
    X, names = load_hand("features/val_graph", HAND)
    y = labels_from_paths([l.strip() for l in open("features/val_paths.txt")])
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    axs[0].barh(range(len(pi)), pi.importance, xerr=pi["std"], color=[col[grp(n)] for n in pi.feature])
    axs[0].set_yticks(range(len(pi))); axs[0].set_yticklabels(pi.feature, fontsize=7)
    axs[0].set_xlabel("drop in balanced accuracy when permuted")
    from matplotlib.patches import Patch
    lab = {"morph": "nuclear morphology", "graph": "graph statistics", "spectral": "Laplacian spectrum", "ph": "persistent homology"}
    axs[0].legend(handles=[Patch(color=c, label=lab[k]) for k, c in col.items()], loc="lower right", fontsize=7)
    top_topo = [n for n in pd.read_csv("results/nct_perm_importance.csv").feature if grp(n) != "morph"][:2]
    for a, f in zip(axs[1:], top_topo):
        v = X[:, names.index(f)]
        a.boxplot([v[y == c] for c in range(9)], showfliers=False, widths=0.6)
        a.set_xticks(range(1, 10)); a.set_xticklabels(CLASSES, rotation=60, fontsize=7); a.set_title(f"{f} (validation tiles)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig5_importance.png"); fig.savefig(f"{OUT}/fig5_importance.pdf"); plt.close(fig)


def fig6_quantum():
    q = pd.read_csv("results/quantum_ablation.csv")
    main = q[~q.model.str.startswith("VQC noisy")]
    s = main.groupby("model").auc.agg(["mean", "std"]).sort_values("mean")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.4, 1]})
    axs[0].barh(range(len(s)), s["mean"], xerr=s["std"], color=["#8a6bb0" if "VQC" in m else "#999" for m in s.index])
    axs[0].set_yticks(range(len(s))); axs[0].set_yticklabels(s.index, fontsize=7)
    axs[0].set_xlim(max(0.5, s["mean"].min() - 0.05), min(1, s["mean"].max() + 0.05)); axs[0].set_xlabel("AUC, TUM vs NORM, external (5 seeds)")
    nz = q[q.model.str.startswith("VQC noisy")].copy()
    nz["p"] = nz.model.str.extract(r"p=([\d.]+)").astype(float)
    t = nz.groupby("p").auc.agg(["mean", "std"])
    xs = np.array([1e-4 if p == 0 else p for p in t.index])
    axs[1].errorbar(xs, t["mean"], yerr=t["std"], fmt="-o", color="#8a6bb0", ms=4)
    axs[1].set_xscale("log"); axs[1].set_xticks(xs); axs[1].set_xticklabels(["0" if p == 0 else str(p) for p in t.index])
    axs[1].set_xlabel("depolarising probability per qubit per layer"); axs[1].set_ylabel("AUC (400-tile subset)")
    fig.tight_layout(); fig.savefig(f"{OUT}/fig6_quantum.png"); fig.savefig(f"{OUT}/fig6_quantum.pdf"); plt.close(fig)


def figS_confusion():
    ex = json.load(open("results/nct_extras.json"))["confusion"]
    fig, axs = plt.subplots(1, len(ex), figsize=(4 * len(ex), 3.8))
    for a, (m, cm) in zip(np.atleast_1d(axs), ex.items()):
        cm = np.array(cm, float); cmn = cm / cm.sum(1, keepdims=True)
        a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(9):
            for j in range(9):
                a.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=5.5, color="w" if cmn[i, j] > 0.6 else "k")
        a.set_xticks(range(9)); a.set_yticks(range(9)); a.set_xticklabels(CLASSES, rotation=90, fontsize=6); a.set_yticklabels(CLASSES, fontsize=6)
        a.set_title(nice(m), fontsize=7); a.set_xlabel("predicted"); a.set_ylabel("true")
    fig.tight_layout(); fig.savefig(f"{OUT}/figS1_confusion.png"); fig.savefig(f"{OUT}/figS1_confusion.pdf"); plt.close(fig)


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["fig1_pipeline", "fig2_audit", "fig3_main", "fig4_lc", "fig5_importance", "fig6_quantum", "figS_confusion"]
    for f in todo:
        try:
            globals()[f](); print("ok", f)
        except FileNotFoundError as e:
            print("skip", f, e)
