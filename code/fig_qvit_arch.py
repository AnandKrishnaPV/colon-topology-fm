"""Fig. 7: schematic of the quantum vision transformer head and its circuit."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(11, 7.6))
ax = fig.add_axes([0, 0.53, 1, 0.47]); ax.set_xlim(0, 110); ax.set_ylim(0, 40); ax.axis("off")
Q, C, G = "#8a6bb0", "#3b6ea8", "#888888"


def box(x, y, w, h, text, col, fs=8, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=col, ec="none"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=tc, fontsize=fs)


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#333", lw=0.9, shrinkA=1, shrinkB=1))


box(1, 15, 9, 10, "H&E tile\n224 × 224", "#c98fb4")
box(13, 15, 11, 10, "frozen\nbackbone\n(Phikon or\nMidnight)", G)
box(27, 15, 10, 10, "17 tokens\nCLS + 4 × 4\npooled", G)
box(40, 15, 10, 10, "LayerNorm\nLinear d → q", C)
for i, (lab, y) in enumerate([("circuit Q", 30), ("circuit K", 20), ("circuit V", 10)]):
    box(54, y - 2.5, 10, 5, lab, Q)
    arrow(50.8, 20, 53.6, y)
box(68, 15, 10, 10, "softmax(QKᵀτ) V\n+ residual", C)
for y in (30, 20, 10):
    arrow(64.8, y, 67.6, 20)
box(81, 15, 9, 10, "circuit F\n(feed-\nforward)\n+ residual", Q)
box(93, 15, 13, 10, "LayerNorm,\nmean over\ntokens,\nLinear q → 9", C)
for a, b in [(10.8, 13), (24.8, 27), (37.8, 40), (78.8, 81), (90.8, 93)]:
    arrow(a, 20, b, 20)
ax.text(1, 37, "a  QViT head (one encoder block). Purple: parameterised quantum circuits (q qubits each); blue: classical.", fontsize=9)
ax.text(1, 3, "Classical twins replace each purple block by tanh(Linear(q, q)) (same shape) or a low-rank tanh(Linear·Linear) with ≈ the same number of parameters.",
        fontsize=7.5, color="#444")

# circuit panel: the publication-style drawing made by fig_circuit.py
cx = fig.add_axes([0.02, 0.0, 0.96, 0.5]); cx.axis("off")
cx.imshow(plt.imread("figures/fig7b_circuit.png"))
fig.text(0.01, 0.5, "b  One circuit, applied to each token (q = 4 shown)", fontsize=9)
fig.savefig("figures/fig7_qvit_architecture.png", dpi=300); fig.savefig("figures/fig7_qvit_architecture.pdf")
print("ok")
