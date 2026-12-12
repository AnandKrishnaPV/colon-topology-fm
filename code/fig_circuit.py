"""Publication-style drawing of one QViT circuit (q = 4 qubits shown; the layer block repeats L times)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Arc, Rectangle

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})
q = 4
ENC, VAR, ENT, MEAS = "#f6d5e5", "#e3dcf3", "#dbe8f6", "#e8e8e8"
EDGE = {"enc": "#b34d7d", "var": "#6a4fa0", "meas": "#444"}
fig, ax = plt.subplots(figsize=(10, 3.6))
ax.set_xlim(-1.2, 14.4); ax.set_ylim(-1.3, q + 0.4); ax.axis("off"); ax.set_aspect("equal")
Y = lambda k: q - 1 - k


def region(x0, x1, col, title):
    ax.add_patch(FancyBboxPatch((x0, -0.62), x1 - x0, q - 0.1 + 0.25, boxstyle="round,pad=0.02,rounding_size=0.25",
                                fc=col, ec="none", alpha=0.55, zorder=0))
    ax.text((x0 + x1) / 2, q - 0.15, title, ha="center", va="bottom", fontsize=11, color="#333")


def gate(x, k, tex, kind):
    ax.add_patch(FancyBboxPatch((x - 0.55, Y(k) - 0.3), 1.1, 0.6, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=EDGE[kind], lw=1.4, zorder=3))
    ax.text(x, Y(k), tex, ha="center", va="center", fontsize=10, zorder=4)


def cnot(x, c, t):
    ax.plot([x, x], [Y(c), Y(t)], color="#222", lw=1.2, zorder=2)
    ax.add_patch(Circle((x, Y(c)), 0.09, color="#222", zorder=3))
    ax.add_patch(Circle((x, Y(t)), 0.2, fc="white", ec="#222", lw=1.2, zorder=3))
    ax.plot([x - 0.2, x + 0.2], [Y(t), Y(t)], color="#222", lw=1.2, zorder=4)
    ax.plot([x, x], [Y(t) - 0.2, Y(t) + 0.2], color="#222", lw=1.2, zorder=4)


def meter(x, k):
    ax.add_patch(FancyBboxPatch((x - 0.4, Y(k) - 0.3), 0.8, 0.6, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="white", ec=EDGE["meas"], lw=1.4, zorder=3))
    ax.add_patch(Arc((x, Y(k) - 0.14), 0.52, 0.42, theta1=0, theta2=180, color="#222", lw=1.1, zorder=4))
    ax.annotate("", (x + 0.2, Y(k) + 0.2), (x, Y(k) - 0.14), arrowprops=dict(arrowstyle="-|>", color="#222", lw=1.0), zorder=5)


region(0.35, 2.35, ENC, "angle encoding")
region(2.6, 11.0, VAR, "trainable layer  (repeated $L$ times)")
region(11.4, 13.4, MEAS, "read-out")
for k in range(q):
    ax.plot([0.2, 12.9], [Y(k), Y(k)], color="#222", lw=1.1, zorder=1)
    ax.text(-0.15, Y(k), rf"$|0\rangle$", ha="right", va="center", fontsize=13)
    gate(1.35, k, rf"$R_Y(\pi\,\tanh z_{k})$".replace(r"\,", " ") if False else rf"$R_Y(a_{k})$", "enc")
    gate(3.45, k, rf"$R_Y(\theta_{k})$", "var")
    gate(4.85, k, rf"$R_Z(\varphi_{k})$", "var")
    meter(12.4, k)
    ax.text(13.05, Y(k), rf"$\langle Z_{k}\rangle$", ha="left", va="center", fontsize=12)
for j in range(q):
    cnot(6.4 + 1.1 * j, j, (j + 1) % q)
ax.text(7.0 + 1.1 * 1.5, -1.0, "ring of CNOT gates (entanglement)", ha="center", fontsize=10, color="#333")
ax.text(1.35, -1.0, r"$a_k = \pi\,\tanh\, z_k$", ha="center", fontsize=11, color="#333")
ax.text(4.35, -1.0, r"$2q$ angles per layer", ha="center", fontsize=10, color="#333")
ax.text(12.4, -1.0, r"$q$ outputs in $[-1, 1]$", ha="center", fontsize=10, color="#333")
fig.savefig("figures/fig7b_circuit.png", dpi=300, bbox_inches="tight")
fig.savefig("figures/fig7b_circuit.pdf", bbox_inches="tight")
print("ok")
