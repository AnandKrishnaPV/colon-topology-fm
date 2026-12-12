"""Fig. 10: cell-physics attention (TopoFormer) and its controls on tissue typing (CRC) and MSI prediction."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.edgecolor": "#888", "xtick.color": "#444", "ytick.color": "#444", "axes.labelcolor": "#222"})
BB = {"phikon": ("#257de0", "o", "Phikon"), "midnight": ("#f47230", "s", "Midnight")}
ORDER = ["plain", "grid_heat", "cell_heat", "cell_heat_shuf", "stats_feat", "stats_token", "cross_fusion", "topoformer"]
LAB = {"plain": "plain transformer", "grid_heat": "heat bias, patch grid", "cell_heat": "heat bias, cell graph",
       "cell_heat_shuf": "heat bias, shuffled cell graph", "stats_feat": "packing stats as features",
       "stats_token": "packing stats in tokens", "cross_fusion": "cross-attention fusion", "topoformer": "TopoFormer (full)"}

crc, msi = pd.read_csv("results/topo_crc_main.csv"), pd.read_csv("results/topo_msi_main.csv")
fig = plt.figure(figsize=(11, 6.6))
gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], hspace=0.45, wspace=0.95)


def dots(ax, df, metric, title, xlabel):
    y = np.arange(len(ORDER))[::-1]
    for j, bb in enumerate(BB):
        col, mk, name = BB[bb]
        s = df[df.backbone == bb].groupby("variant")[metric].agg(["mean", "std"]).reindex(ORDER)
        yy = y + (0.16 if j == 0 else -0.16)
        ax.errorbar(s["mean"], yy, xerr=s["std"], fmt=mk, color=col, ms=5, mec="white", mew=0.8, elinewidth=1.2,
                    capsize=0, label=name)
        base = s.loc["plain", "mean"]
        ax.axvline(base, color=col, lw=0.8, ls=":", zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([LAB[v] for v in ORDER])
    ax.get_yticklabels()[ORDER.index("topoformer")].set_fontweight("bold")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    ax.set_xlabel(xlabel); ax.set_title(title, loc="left", fontsize=9)


ax = fig.add_subplot(gs[0, 0])
dots(ax, crc, "bacc", "a  Tissue typing, CRC-VAL-HE-7K (9 classes)", "balanced accuracy (mean ± s.d., 5 seeds)")
h, l = ax.get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.18, 0.965), ncol=2, fontsize=8, handletextpad=0.2)
ax = fig.add_subplot(gs[1, 0])
dots(ax, msi, "patient_auc", "b  MSI vs MSS, 108 test patients", "patient-level AUC (mean ± s.d., 5 seeds)")

# c: paired seed differences
ax = fig.add_subplot(gs[:, 1])
comps = [("cell_heat", "cell_heat_shuf", "real − shuffled graph"), ("cell_heat", "grid_heat", "cell graph − grid"),
         ("topoformer", "plain", "TopoFormer − plain"), ("stats_feat", "plain", "stats features − plain")]
rows = []
for task, df, metric in (("CRC", crc, "bacc"), ("MSI", msi, "patient_auc")):
    p = df.pivot_table(index=["backbone", "seed"], columns="variant", values=metric)
    for a, b, name in comps:
        for bb in BB:
            d = (p.loc[bb, a] - p.loc[bb, b]).values
            rows.append((task, name, bb, d))
yl = []
for i, (task, name, bb, d) in enumerate(rows):
    y = len(rows) - i
    col, mk, _ = BB[bb]
    ax.plot(d, np.full(len(d), y), mk, color=col, ms=4, mec="white", mew=0.6, alpha=0.9)
    ax.plot([d.mean()] * 2, [y - 0.32, y + 0.32], color="#222", lw=1.6)
    if bb == "midnight":
        yl.append((y + 0.5, f"{task}: {name}"))
ax.axvline(0, color="#888", lw=0.8)
ax.set_yticks([y for y, _ in yl]); ax.set_yticklabels([t for _, t in yl], fontsize=7)
for k in range(1, 8):
    ax.axhline(len(rows) - 2 * k + 0.5, color="#f0f0f0", lw=0.8, zorder=0)
ax.set_xlabel("paired difference per seed (dots) and mean (bar)\nCRC: balanced accuracy; MSI: patient AUC")
ax.set_title("c  Does the real cell structure matter?", loc="left", fontsize=9)
ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)


# d: MSI low-label curves
ax = fig.add_subplot(gs[:, 2])
cu = pd.read_csv("results/topo_msi_curves.csv")
full = msi[msi.backbone == "phikon"].groupby("variant").patient_auc.agg(["mean", "std"])
CC = {"plain": ("#257de0", "o"), "cell_heat": ("#f47230", "s"), "topoformer": ("#00b894", "^")}
for v, (col, mk) in CC.items():
    s = cu[cu.variant == v].groupby("n_per_class").patient_auc.agg(["mean", "std"])
    x = list(s.index) + [2000]
    m = list(s["mean"]) + [full.loc[v, "mean"]]
    e = list(s["std"]) + [full.loc[v, "std"]]
    ax.errorbar(x, m, e, color=col, marker=mk, ms=5, mec="white", mew=0.8, lw=2, elinewidth=1, capsize=0, label=LAB[v])
ax.set_xscale("log"); ax.set_xticks([10, 50, 250, 2000]); ax.set_xticklabels(["10", "50", "250", "all*"])
ax.set_xlim(7, 3500)
ax.set_xlabel("labelled training tiles per class (Phikon)"); ax.set_ylabel("patient-level AUC, MSI")
ax.set_title("d  Low-label regime, MSI", loc="left", fontsize=9)
ax.grid(color="#e6e6e6", lw=0.6); ax.set_axisbelow(True); ax.legend(fontsize=6.5, loc="lower right")
fig.savefig("figures/fig10_topoformer.png", dpi=300, bbox_inches="tight"); fig.savefig("figures/fig10_topoformer.pdf", bbox_inches="tight")
print("ok")
