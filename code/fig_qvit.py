"""Figures 8 and 9: qubit scaling / trainability, and the quantum vs classical transformer comparison."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
COL = {"quantum": "#f47230", "matched": "#257de0", "same": "#00b894", "ctrans": "#6a4ce2", "linear": "#777777"}
LAB = {"quantum": "QViT (quantum circuits)", "matched": "classical twin, parameter-matched", "same": "classical twin, same shape",
       "ctrans": "classical transformer", "linear": "linear probe"}


def fig8():
    sw, pl = pd.read_csv("results/qvit_sweep.csv"), pd.read_csv("results/qvit_plateau.csv")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    for k in ("quantum", "matched", "same"):
        s = sw[sw.model == k].groupby("q").bacc.agg(["mean", "std"])
        ax[0].errorbar(s.index, s["mean"], s["std"], color=COL[k], marker="o", ms=3, capsize=2, label=LAB[k])
        c = sw[sw.model == k].groupby("q").core_params.first()
        ax[1].plot(c.index, c.values, color=COL[k], marker="o", ms=3, label=LAB[k])
    ax[0].set_xlabel("qubits q (token dimension)"); ax[0].set_ylabel("balanced accuracy, external"); ax[0].legend(fontsize=7)
    ax[0].set_title("a  Accuracy vs qubit count (Phikon tokens)")
    ax[1].set_xlabel("qubits q"); ax[1].set_ylabel("parameters in the four sub-layers"); ax[1].set_yscale("log")
    ax[1].set_title("b  Size of the quantum or classical sub-layers")
    for L, m in ((2, "o"), (8, "s")):
        s = pl[pl.L == L]
        ax[2].semilogy(s.q, s.grad_var, marker=m, ms=3, color=COL["quantum"], ls="-" if L == 2 else "--", label=f"L = {L} layers")
    ax[2].set_xlabel("qubits q"); ax[2].set_ylabel("Var[∂⟨Z₀⟩/∂θ] at random initialisation"); ax[2].legend(fontsize=7)
    ax[2].set_title("c  Gradient variance (barren plateau test)")
    fig.tight_layout(); fig.savefig("figures/fig8_qubit_scaling.png", dpi=300); fig.savefig("figures/fig8_qubit_scaling.pdf"); plt.close(fig)


def fig9():
    mn, cu, sh = pd.read_csv("results/qvit_main.csv"), pd.read_csv("results/qvit_curves.csv"), pd.read_csv("results/qvit_shots.csv")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.3, 1, 0.8]})
    order = ["linear", "ctrans", "same", "matched", "quantum"]
    for j, bb in enumerate(("phikon", "midnight")):
        s = mn[mn.backbone == bb].groupby("model").bacc.agg(["mean", "std"]).reindex(order)
        y = np.arange(len(order)) + (0.2 if j == 0 else -0.2)
        ax[0].barh(y, s["mean"], 0.38, xerr=s["std"].fillna(0), color=[COL[k] for k in order], alpha=1 if j else 0.55,
                   capsize=2, label="Midnight" if j else "Phikon")
        for yy, v, e in zip(y, s["mean"], s["std"].fillna(0)):
            ax[0].text(v + e + 0.0015, yy, f"{v:.3f}", va="center", fontsize=6)
    ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([LAB[k] for k in order])
    lo = mn.bacc.min() - 0.02
    ax[0].set_xlim(lo, min(1, mn.bacc.max() + 0.02)); ax[0].set_xlabel("balanced accuracy, external (5 seeds)")
    ax[0].set_title("a  Phikon (light) and Midnight (dark) tokens")
    for k in ("linear", "ctrans", "matched", "quantum"):
        s = cu[cu.model == k].groupby("n_per_class").bacc.agg(["mean", "std"])
        ax[1].errorbar(s.index, s["mean"], s["std"], color=COL[k], marker="o", ms=3, capsize=2, label=LAB[k])
    ax[1].set_xscale("log"); ax[1].set_xlabel("labelled tiles per class"); ax[1].set_ylabel("balanced accuracy, external")
    ax[1].legend(fontsize=6.5); ax[1].set_title("b  Learning curves (Phikon)")
    sh["n"] = sh.shots.astype(str)
    s = sh.groupby("n", sort=False).bacc.agg(["mean", "std"])
    ax[2].errorbar(range(len(s)), s["mean"], s["std"], color=COL["quantum"], marker="o", ms=3, capsize=2)
    ax[2].set_xticks(range(len(s))); ax[2].set_xticklabels(s.index); ax[2].set_xlabel("measurement shots per expectation")
    ax[2].set_ylabel("balanced accuracy, external"); ax[2].set_title("c  Finite-shot read-out (QViT-8)")
    fig.tight_layout(); fig.savefig("figures/fig9_qvit_comparison.png", dpi=300); fig.savefig("figures/fig9_qvit_comparison.pdf"); plt.close(fig)


if __name__ == "__main__":
    fig8(); fig9(); print("ok")
