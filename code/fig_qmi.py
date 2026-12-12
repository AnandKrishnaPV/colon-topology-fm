"""Figures for the quantum-first paper (qmi/). Run from the repository root.

  circuits : the ring and local (brick) circuit layers, q = 4
  trainability : gradient variance at initialisation (all designs) and gradient norm at the first step
  scaling  : external balanced accuracy against qubit count, ring vs local vs classical twins
  main     : main comparison, both backbones (needs results/qv2_main.csv)
  hardware : hardware vs exact expectation values, ring vs local (needs the qBraid summaries)
Palette (validated for colour-vision deficiency): ring #f47230, local #6a4ce2, matched twin #00b894, same-shape twin #777777.
Variants of one architecture share its hue and differ by line style.
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "axes.edgecolor": "#555", "axes.labelcolor": "#222", "xtick.color": "#444", "ytick.color": "#444"})
RING, LOC, MAT, SAME, LIN, CT = "#f47230", "#6a4ce2", "#00b894", "#777777", "#444444", "#257de0"
GRID = dict(color="#e6e6e6", lw=0.6)
OUT = "figures/qmi_"


def save(fig, name):
    fig.savefig(OUT + name + ".png", dpi=300, bbox_inches="tight"); fig.savefig(OUT + name + ".pdf", bbox_inches="tight"); plt.close(fig)


def circuits():
    q = 4
    fig, axs = plt.subplots(1, 2, figsize=(10, 2.6))
    for ax, kind in zip(axs, ("ring", "brick")):
        ax.set_xlim(-0.9, 9.4); ax.set_ylim(-0.8, q - 0.1); ax.axis("off")
        Y = lambda k: q - 1 - k
        for k in range(q):
            ax.plot([-0.4, 9.0], [Y(k)] * 2, color="#999", lw=0.8, zorder=0)
            ax.text(-0.55, Y(k), f"$q_{k}$", ha="right", va="center", fontsize=9)

        def gate(x, k, t, ec):
            ax.add_patch(FancyBboxPatch((x - 0.42, Y(k) - 0.26), 0.84, 0.52, boxstyle="round,pad=0.02,rounding_size=0.1",
                                        fc="white", ec=ec, lw=1.2, zorder=3))
            ax.text(x, Y(k), t, ha="center", va="center", fontsize=8, zorder=4)

        def dot(x, k):
            ax.add_patch(Circle((x, Y(k)), 0.08, color="#222", zorder=3))
        for k in range(q):
            gate(0.4, k, f"$R_Y(a_{k})$", "#b34d7d")
        if kind == "ring":
            for k in range(q):
                gate(1.6, k, "$R_Y$", RING); gate(2.6, k, "$R_Z$", RING)
            for j, k in enumerate(range(q)):
                x, t = 3.6 + 0.55 * j, (k + 1) % q
                ax.plot([x, x], [Y(k), Y(t)], color="#222", lw=1, zorder=2); dot(x, k)
                ax.add_patch(Circle((x, Y(t)), 0.15, fc="white", ec="#222", lw=1, zorder=3))
                ax.plot([x, x], [Y(t) - 0.15, Y(t) + 0.15], color="#222", lw=1, zorder=4)
            ax.add_patch(FancyBboxPatch((1.05, -0.5), 4.6, q - 0.25, boxstyle="round,pad=0.02,rounding_size=0.15",
                                        fc=RING, alpha=0.08, ec="none", zorder=0))
            ax.set_title("a  Ring (standard): rotations, then a CNOT ring; repeated L times", loc="left", fontsize=8.5)
        else:
            for x0, pairs in ((1.4, [(0, 1), (2, 3)]), (1.95, [(1, 2)])):
                for c, t in pairs:
                    ax.plot([x0, x0], [Y(c), Y(t)], color="#222", lw=1, zorder=2); dot(x0, c); dot(x0, t)
            for k in range(q):
                gate(2.8, k, "$R_Y$", LOC); gate(3.8, k, "$R_Z$", LOC)
            ax.add_patch(FancyBboxPatch((1.05, -0.5), 3.25, q - 0.25, boxstyle="round,pad=0.02,rounding_size=0.15",
                                        fc=LOC, alpha=0.08, ec="none", zorder=0))
            ax.text(4.55, -0.72, "re-upload variant: $R_Y(a_k)$ again before layers 2…L", fontsize=7, color="#555")
            ax.set_title("b  Local (brick): CZ on neighbouring pairs, then rotations; repeated L times", loc="left", fontsize=8.5)
        for k in range(q):
            ax.add_patch(FancyBboxPatch((8.3, Y(k) - 0.26), 0.7, 0.52, boxstyle="round,pad=0.02,rounding_size=0.1",
                                        fc="#eee", ec="#444", lw=1, zorder=3))
            ax.text(8.65, Y(k), r"$\langle Z\rangle$", ha="center", va="center", fontsize=8, zorder=4)
        ax.text(0.4, q - 0.45, "encode", ha="center", fontsize=7, color="#b34d7d")
        ax.text(8.65, q - 0.45, "read out", ha="center", fontsize=7, color="#444")
    fig.tight_layout(); save(fig, "circuits")


def trainability():
    sw, br = pd.read_csv("results/qvit_sweep.csv"), pd.read_csv("results/qv2_sweep_brick.csv")
    have = os.path.exists("results/qv2_plateau.csv")
    fig, ax = plt.subplots(1, 3 if have else 2, figsize=(11 if have else 7.5, 3.2))
    ax = np.atleast_1d(ax); a0 = ax[0]
    if have:
        pl = pd.read_csv("results/qv2_plateau.csv")
        style = {"quantum": (RING, "-", "ring, uniform"), "ring_s": (RING, "--", "ring, small-angle"),
                 "brick_u": (LOC, "--", "local, uniform"), "brick": (LOC, "-", "local, small-angle"),
                 "reup": (LOC, ":", "local, re-upload")}
        for j, (L, title) in enumerate(((2, "a  Gradient variance, L = 2"), (8, "b  Gradient variance, L = 8"))):
            for kind, (c, ls, lab) in style.items():
                s = pl[(pl.kind == kind) & (pl.L == L) & (pl.observable == "middle")]
                ax[j].semilogy(s.q, s.grad_var, color=c, ls=ls, marker="o", ms=3, lw=1.6, label=lab)
            ax[j].set_xlabel("qubits q"); ax[j].set_ylabel(r"Var$[\partial\langle Z_{q/2}\rangle/\partial\theta]$")
            ax[j].set_title(title, loc="left"); ax[j].grid(**GRID)
        h, l = ax[0].get_legend_handles_labels()
        a0 = ax[2]
    for d, k, c, lab in ((sw, "quantum", RING, "ring circuit"), (br, "brick", LOC, "local circuit"),
                         (sw, "matched", MAT, "twin, parameter-matched"), (sw, "same", SAME, "twin, same shape")):
        s = d[(d.model == k) & (d.q >= 4)].groupby("q").core_grad_norm_step0.mean()
        a0.semilogy(s.index, s.values, color=c, marker="o", ms=3, lw=1.6, label=lab)
    a0.set_xlabel("qubits q"); a0.set_ylabel("gradient norm at the first step"); a0.grid(**GRID)
    a0.set_title(("c" if have else "a") + "  Gradient norm at the first training step", loc="left")
    if have:
        h2, l2 = a0.get_legend_handles_labels()
        fig.legend(h + h2[2:], [f"circuit: {x}" for x in l] + l2[2:], loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.1))
        a0.text(12.2, 0.0345, "ring", fontsize=7, color="#333", ha="right"); a0.text(12.2, 0.083, "local", fontsize=7, color="#333", ha="right")
    else:
        a0.legend(fontsize=6.5)
    if not have:
        pl = pd.read_csv("results/qvit_plateau.csv")
        for L, ls in ((2, "-"), (8, "--")):
            s = pl[pl.L == L]
            ax[1].semilogy(s.q, s.grad_var, color=RING, ls=ls, marker="o", ms=3, label=f"ring, L = {L}")
        ax[1].set_title("b  Gradient variance (ring)", loc="left"); ax[1].legend(fontsize=6.5); ax[1].grid(**GRID)
    fig.tight_layout(); save(fig, "trainability")


def scaling():
    sw, br = pd.read_csv("results/qvit_sweep.csv"), pd.read_csv("results/qv2_sweep_brick.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2), gridspec_kw={"width_ratios": [1.4, 1]})
    for d, k, c, lab in ((sw, "same", SAME, "twin, same shape"), (sw, "matched", MAT, "twin, parameter-matched"),
                         (sw, "quantum", RING, "ring circuit"), (br, "brick", LOC, "local circuit")):
        s = d[(d.model == k) & (d.q >= 4)].groupby("q").bacc.agg(["mean", "std"])
        ax[0].errorbar(s.index, s["mean"], s["std"], color=c, marker="o", ms=3.5, lw=1.6, capsize=2, label=lab)
        off = {"same": 0, "matched": -0.0006, "quantum": 0.0012, "brick": -0.0022}[k]
        ax[0].text(s.index[-1] + 0.25, s["mean"].iloc[-1] + off, f"{s['mean'].iloc[-1]:.3f}", va="center", fontsize=6.5, color="#333")
        p = d[d.model == k].groupby("q").core_params.first()
        ax[1].plot(p.index[p.index >= 4], p[p.index >= 4], color=c, marker="o", ms=3.5, lw=1.6,
                   ls="--" if k == "brick" else "-", label=lab)
    ax[0].set_xlim(3.5, 13.3); ax[0].set_xlabel("qubits q (token width)"); ax[0].set_ylabel("balanced accuracy, CRC-VAL-HE-7K")
    ax[0].set_title("a  Accuracy against qubit count (Phikon tokens)", loc="left"); ax[0].legend(fontsize=6.5, loc="lower right")
    ax[0].grid(**GRID)
    ax[1].set_yscale("log"); ax[1].set_xlabel("qubits q"); ax[1].set_ylabel("parameters in the four sub-layers")
    ax[1].set_title("b  Size of the sub-layers", loc="left"); ax[1].grid(**GRID)
    ax[1].text(12.2, 245, "ring = local (2qL per circuit)", fontsize=6.5, color="#333", ha="right")
    fig.tight_layout(); save(fig, "scaling")


def main():
    old, new = pd.read_csv("results/qvit_main.csv"), pd.read_csv("results/qv2_main.csv")
    d = pd.concat([old, new])
    order = [("linear", LIN, "linear probe"), ("ctrans", CT, "classical transformer"), ("same", SAME, "twin, same shape"),
             ("matched", MAT, "twin, parameter-matched"), ("quantum", RING, "ring, uniform"), ("ring_s", RING, "ring, small-angle"),
             ("brick_u", LOC, "local, uniform"), ("brick", LOC, "local, small-angle"), ("reup", LOC, "local, re-upload")]
    order = [o for o in order if o[0] in set(d.model)]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for j, bb in enumerate(("phikon", "midnight")):
        s = d[d.backbone == bb].groupby("model").bacc.agg(["mean", "std"])
        y = np.arange(len(order))[::-1]
        for yy, (k, c, lab) in zip(y, order):
            m, e = s.loc[k, "mean"], 0 if np.isnan(s.loc[k, "std"]) else s.loc[k, "std"]
            hollow = k in ("ring_s", "brick_u")
            ax[j].errorbar(m, yy, xerr=e, fmt="o", ms=6, color=c, mfc="white" if hollow else c, mew=1.8, capsize=3, lw=1.4)
            ax[j].text(m + e + 0.0008, yy, f"{m:.3f}", va="center", fontsize=6.5, color="#333")
        ax[j].set_xlim(s["mean"].min() - 0.01, s["mean"].max() + 0.008); ax[j].set_xlabel("balanced accuracy, CRC-VAL-HE-7K (5 seeds)")
        ax[j].set_title(("a  Phikon" if j == 0 else "b  Midnight") + " tokens", loc="left"); ax[j].grid(axis="x", **GRID)
        ax[j].set_yticks(y); ax[j].set_yticklabels([o[2] for o in order])
    fig.tight_layout(); save(fig, "main")


def shots():
    cu, sr, sb = pd.read_csv("results/qvit_curves.csv"), pd.read_csv("results/qvit_shots.csv"), pd.read_csv("results/qv2_shots_brick.csv")
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.1))
    for k, c, lab in (("linear", LIN, "linear probe"), ("ctrans", CT, "classical transformer"),
                      ("matched", MAT, "twin, parameter-matched"), ("quantum", RING, "ring circuit")):
        s = cu[cu.model == k].groupby("n_per_class").bacc.agg(["mean", "std"])
        ax[0].errorbar(s.index, s["mean"], s["std"], color=c, marker="o", ms=3.5, lw=1.6, capsize=2, label=lab)
    ax[0].set_xscale("log"); ax[0].set_xlabel("labelled tiles per class"); ax[0].set_ylabel("balanced accuracy, CRC-VAL-HE-7K")
    ax[0].set_title("a  Learning curves (Phikon tokens)", loc="left"); ax[0].legend(fontsize=6.5, loc="lower right"); ax[0].grid(**GRID)
    for d, c, lab in ((sr, RING, "ring circuit"), (sb, LOC, "local circuit")):
        d = d.copy(); d["n"] = d.shots.astype(str)
        s = d.groupby("n", sort=False).bacc.agg(["mean", "std"])
        ax[1].errorbar(range(len(s)), s["mean"], s["std"].fillna(0), color=c, marker="o", ms=3.5, lw=1.6, capsize=2, label=lab)
        ax[1].set_xticks(range(len(s))); ax[1].set_xticklabels(s.index)
    ax[1].set_xlabel("measurement shots per expectation value"); ax[1].set_ylabel("balanced accuracy, CRC-VAL-HE-7K")
    ax[1].set_title("b  Finite-shot read-out (trained heads, seed 0)", loc="left"); ax[1].legend(fontsize=6.5); ax[1].grid(**GRID)
    fig.tight_layout(); save(fig, "shots")


def hardware():
    pts = json.load(open("results/qmi_hw_points.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.6))
    for a, (name, c, title) in zip(ax, (("ring", RING, "a  Ring circuit"), ("local", LOC, "b  Local circuit, re-uploading"))):
        v = pts[name]; x, y = np.array(v["sim"]), np.array(v["hw"])
        a.scatter(x, y, s=8, color=c, alpha=0.75, edgecolor="none")
        a.plot([-1, 1], [-1, 1], color="#999", lw=0.8, ls="--")
        a.set_xlim(-1.05, 1.05); a.set_ylim(-1.05, 1.05); a.set_aspect("equal"); a.grid(**GRID)
        a.set_xlabel(r"exact $\langle Z\rangle$ (simulation)"); a.set_ylabel(r"$\langle Z\rangle$ on Rigetti Cepheus-1")
        a.set_title(title, loc="left", fontsize=8.5)
        a.text(-0.98, 0.95, f"r = {v['corr']:.2f}\n{v['twoq_per_circuit']:.1f} two-qubit gates per circuit\n408 values, 1,000 shots",
               va="top", fontsize=7, color="#333")
    fig.tight_layout(); save(fig, "hardware")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        globals()[f]()
    print("ok")
