"""Experiment 6: variational quantum classifier (VQC) vs parameter-matched classical models.

Task      : tumour (TUM) vs normal mucosa (NORM), cell-graph topology descriptors only.
Train     : 500 tiles per class from the NCT-CRC-HE-100K subset (5 seeds).
Test      : all TUM and NORM tiles of the external CRC-VAL-HE-7K.
Encoding  : PCA (fit on train) -> 8 components -> min-max to [0, pi] -> RY angle encoding, 8 qubits.
VQC       : StronglyEntanglingLayers, L=3 (72 rotation parameters) + 1 classical bias,
            readout <Z_0>, logistic loss, Adam. Exact statevector simulation (PennyLane
            default.qubit); no quantum hardware was used.
Noise     : the trained circuits are re-evaluated on default.mixed with a depolarising channel
            after every gate layer, p in {0.001, 0.01, 0.05}, on a fixed 400-tile test subset.
Classical : logistic regression (9 params), MLP 8-8-1 (81 params), RBF-SVM, gradient boosting on
            the same 8 PCA inputs, and gradient boosting on all topology descriptors.
"""
import numpy as np
import pandas as pd
import torch
import pennylane as qml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from common import load_hand, labels_from_paths, CLASSES, TOPO

NQ, L = 8, 3
TUM, NORM = CLASSES.index("TUM"), CLASSES.index("NORM")

Xtr_all, _ = load_hand("features/nct_graph", TOPO)
Xte_all, _ = load_hand("features/val_graph", TOPO)
ytr_all = labels_from_paths([l.strip() for l in open("features/nct_paths.txt")])
yte_all = labels_from_paths([l.strip() for l in open("features/val_paths.txt")])
te = np.isin(yte_all, [TUM, NORM])
Xte_raw, yte = Xte_all[te], (yte_all[te] == TUM).astype(int)

dev = qml.device("default.qubit", wires=NQ)


def circuit(x, w):
    qml.AngleEmbedding(x, wires=range(NQ), rotation="Y")
    qml.StronglyEntanglingLayers(w, wires=range(NQ))
    return qml.expval(qml.PauliZ(0))


qnode = qml.QNode(circuit, dev, interface="torch", diff_method="backprop")


def noisy_qnode(p):
    d = qml.device("default.mixed", wires=NQ)

    def c(x, w):
        qml.AngleEmbedding(x, wires=range(NQ), rotation="Y")
        for i in range(NQ):
            qml.DepolarizingChannel(p, wires=i)
        for layer in range(L):
            qml.StronglyEntanglingLayers(w[layer:layer + 1], wires=range(NQ), ranges=[(layer % (NQ - 1)) + 1])
            for i in range(NQ):
                qml.DepolarizingChannel(p, wires=i)
        return qml.expval(qml.PauliZ(0))
    return qml.QNode(c, d, interface="torch")


def train_vqc(X, y, seed, epochs=40):
    torch.manual_seed(seed)
    w = torch.nn.Parameter(0.1 * torch.randn(L, NQ, 3, dtype=torch.float64))
    b = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    a = torch.nn.Parameter(torch.ones(1, dtype=torch.float64))  # output scale (classical)
    opt = torch.optim.Adam([w, b, a], lr=0.05)
    X, y = torch.tensor(X), torch.tensor(y, dtype=torch.float64)
    n = len(X)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 50):
            idx = perm[i:i + 50]
            out = qnode(X[idx], w)  # parameter broadcasting over the batch
            loss = torch.nn.functional.binary_cross_entropy_with_logits(a * 3 * out + b, y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return w.detach(), b.detach(), a.detach()


def vqc_scores(X, params, qn=qnode):
    w, b, a = params
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 50):
            out.append((a * 3 * qn(torch.tensor(X[i:i + 50]), w) + b).numpy())
    return np.concatenate(out)


rows = []
for seed in range(5):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(ytr_all == c)[0], 500, replace=False) for c in (TUM, NORM)])
    Xtr_raw, ytr = Xtr_all[idx], (ytr_all[idx] == TUM).astype(int)
    sc = StandardScaler().fit(Xtr_raw)
    pca = PCA(NQ, random_state=seed).fit(sc.transform(Xtr_raw))
    mm = MinMaxScaler((0, np.pi), clip=True).fit(pca.transform(sc.transform(Xtr_raw)))
    f = lambda X: mm.transform(pca.transform(sc.transform(X)))
    Ztr, Zte = f(Xtr_raw), f(Xte_raw)

    def rec(name, nparam, s):
        rows.append({"seed": seed, "model": name, "n_params": nparam, "auc": roc_auc_score(yte, s),
                     "bacc": balanced_accuracy_score(yte, (s > (0 if s.min() < 0 else 0.5)).astype(int))})
        print(seed, name, round(rows[-1]["auc"], 4), round(rows[-1]["bacc"], 4), flush=True)

    params = train_vqc(Ztr, ytr, seed)
    rec("VQC (8 qubits, L=3)", L * NQ * 3 + 2, vqc_scores(Zte, params))
    lr = LogisticRegression(max_iter=2000).fit(Ztr, ytr)
    rec("Logistic regression", NQ + 1, lr.decision_function(Zte))
    torch.manual_seed(seed)
    mlp = torch.nn.Sequential(torch.nn.Linear(NQ, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)).double()
    opt = torch.optim.Adam(mlp.parameters(), lr=0.02)
    Xt, yt = torch.tensor(Ztr, dtype=torch.float64), torch.tensor(ytr, dtype=torch.float64)
    for ep in range(300):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(mlp(Xt).squeeze(1), yt)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        rec("MLP 8-8-1", sum(p.numel() for p in mlp.parameters()), mlp(torch.tensor(Zte, dtype=torch.float64)).squeeze(1).numpy())
    svm = SVC(kernel="rbf", C=1.0).fit(Ztr, ytr)
    rec("RBF-SVM", int(svm.n_support_.sum()), svm.decision_function(Zte))
    hgb = HistGradientBoostingClassifier(random_state=seed).fit(Ztr, ytr)
    rec("Gradient boosting (8 PCA)", -1, hgb.predict_proba(Zte)[:, 1])
    hgb2 = HistGradientBoostingClassifier(random_state=seed).fit(Xtr_raw, ytr)
    rec("Gradient boosting (all topology)", -1, hgb2.predict_proba(Xte_raw)[:, 1])

    # depolarising noise on a fixed test subset
    sub = np.random.default_rng(100).choice(len(Zte), 400, replace=False)
    for p in (0.0, 0.001, 0.01, 0.05):
        qn = noisy_qnode(p)
        s = vqc_scores(Zte[sub], params, qn)
        rows.append({"seed": seed, "model": f"VQC noisy p={p}", "n_params": L * NQ * 3 + 2,
                     "auc": roc_auc_score(yte[sub], s), "bacc": balanced_accuracy_score(yte[sub], (s > 0).astype(int))})
        print(seed, "noise", p, round(rows[-1]["auc"], 4), flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/quantum_ablation.csv", index=False)
print(df.groupby("model")[["auc", "bacc"]].agg(["mean", "std"]).round(4))
