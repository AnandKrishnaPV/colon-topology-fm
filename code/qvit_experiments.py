"""Quantum vision transformer experiments (train NCT-CRC-HE-100K subset, test CRC-VAL-HE-7K).

  plateau : variance of d<Z_0>/d theta at random initialisation vs qubits (2..12) and depth (2, 8)
  sweep   : QViT and both classical twins at q = 2, 4, ..., 12 qubits (Phikon tokens, 3 seeds)
  main    : QViT-8, twins-8, classical transformer, linear probe on Phikon and Midnight (5 seeds),
            bootstrap CIs and McNemar tests on seed 0
  curves  : 10, 50, 250, 1,500 labelled tiles per class (Phikon, 3 seeds)
  shots   : trained QViT-8 (Phikon, seed 0) evaluated with finite measurement shots

q = 8 and L = 2 were fixed in advance for the main comparison; the external set is used only for
reporting. Usage: python qvit_experiments.py <tokdir> <experiment> [...]
"""
import sys, time, json, math
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import labels_from_paths, metrics, bootstrap_ci, mcnemar
from qsim import Circuit
from qvit import EncoderHead, ClassicalTransformer

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOK = sys.argv[1]
ytr_all = labels_from_paths([l.strip() for l in open("features/nct_paths.txt")])
yte = labels_from_paths([l.strip() for l in open("features/val_paths.txt")])


def load(bb):
    return (torch.from_numpy(np.load(f"{TOK}/tok_nct_{bb}.npy").astype(np.float32)),
            torch.from_numpy(np.load(f"{TOK}/tok_val_{bb}.npy").astype(np.float32)))


def make(kind, d, q=8, L=2):
    return ClassicalTransformer(d) if kind == "ctrans" else EncoderHead(d, q, L, kind)


def train(model, X, y, seed, epochs=20, bs=128, min_steps=400):
    torch.manual_seed(seed)
    model = model.to(DEV)
    if isinstance(model, EncoderHead):
        core = [p for m in (model.Q, model.K, model.V, model.F) for p in m.parameters()]
        ids = {id(p) for p in core}
        groups = [{"params": core, "lr": 1e-2}, {"params": [p for p in model.parameters() if id(p) not in ids], "lr": 2e-3}]
    else:
        groups = [{"params": model.parameters(), "lr": 1e-3}]
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    n = len(X)
    steps = max(min_steps, epochs * math.ceil(n / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    yt = torch.as_tensor(y)
    grad0, t0, step = None, time.time(), 0
    model.train()
    while step < steps:
        for idx in torch.randperm(n, generator=g).split(bs):
            if step >= steps:
                break
            loss = torch.nn.functional.cross_entropy(model(X[idx].to(DEV)), yt[idx].to(DEV))
            opt.zero_grad(); loss.backward()
            if grad0 is None and isinstance(model, EncoderHead):
                grad0 = float(torch.sqrt(sum((p.grad ** 2).sum() for p in core if p.grad is not None)))
            opt.step(); sched.step(); step += 1
    return model, {"train_s": round(time.time() - t0, 1), "steps": steps, "core_grad_norm_step0": grad0}


@torch.no_grad()
def predict(model, X, shots=None, bs=512):
    model.eval()
    return np.concatenate([torch.softmax(model(X[i:i + bs].to(DEV), shots=shots), -1).cpu().numpy() for i in range(0, len(X), bs)])


def run(kind, bb, Xtr, ytr, Xte, seed, q=8, L=2, **kw):
    m = make(kind, Xtr.shape[-1], q, L)
    m, info = train(m, Xtr, ytr, seed, **kw)
    p = predict(m, Xte)
    core, total = m.param_counts()
    return m, p, {"model": kind, "backbone": bb, "q": q if kind != "ctrans" else None, "L": L, "seed": seed,
                  "core_params": core, "total_params": total, **info, **metrics(yte, p, 9)}


def linear_probe(Xtr, ytr, Xte):
    f = lambda X: torch.cat([X[:, 0], X[:, 1:].mean(1)], -1).numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    return clf.fit(f(Xtr), ytr).predict_proba(f(Xte))


def subset(n, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.where(ytr_all == c)[0], n, replace=False) for c in range(9)])


def exp_plateau():
    rows = []
    for L in (2, 8):
        for q in range(2, 13, 2):
            g = []
            for s in range(200):
                torch.manual_seed(1000 + s)
                c = Circuit(q, L)
                a = (torch.rand(1, q) * 2 - 1) * math.pi
                c(a)[0, 0].backward()
                g.append(c.w.grad[0, 0, 0].item())
            rows.append({"L": L, "q": q, "grad_var": float(np.var(g)), "grad_mean_abs": float(np.mean(np.abs(g)))})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/qvit_plateau.csv", index=False)


def exp_sweep():
    Xtr, Xte = load("phikon")
    rows = []
    import os
    for q in range(2, int(os.environ.get("QMAX", 12)) + 1, 2):
        for kind in ("quantum", "matched", "same"):
            for seed in range(3):
                _, _, r = run(kind, "phikon", Xtr, ytr_all, Xte, seed, q=q)
                rows.append(r); print({k: r[k] for k in ("model", "q", "seed", "bacc", "core_params", "train_s")}, flush=True)
                pd.DataFrame(rows).to_csv("results/qvit_sweep.csv", index=False)


def exp_main():
    rows, mc, probs, ci = [], [], {}, {}
    for bb in ("phikon", "midnight"):
        Xtr, Xte = load(bb)
        p = linear_probe(Xtr, ytr_all, Xte)
        rows.append({"model": "linear", "backbone": bb, "seed": 0, **metrics(yte, p, 9)}); probs[f"{bb}:linear"] = p
        for kind in ("quantum", "matched", "same", "ctrans"):
            for seed in range(5):
                m, p, r = run(kind, bb, Xtr, ytr_all, Xte, seed)
                rows.append(r); print({k: r[k] for k in ("model", "backbone", "seed", "bacc")}, flush=True)
                if seed == 0:
                    probs[f"{bb}:{kind}"] = p
                    if kind == "quantum" and bb == "phikon":
                        torch.save(m.state_dict(), "results/qvit8_phikon_seed0.pt")
                pd.DataFrame(rows).to_csv("results/qvit_main.csv", index=False)
        for k in [k for k in probs if k.startswith(bb)]:
            ci[k] = bootstrap_ci(yte, probs[k], 9, B=1000)
        a = probs[f"{bb}:quantum"].argmax(1)
        for other in ("matched", "same", "ctrans", "linear"):
            n01, n10, pv = mcnemar(yte, a, probs[f"{bb}:{other}"].argmax(1))
            mc.append({"backbone": bb, "qvit_vs": other, "qvit_right_other_wrong": n01, "other_right_qvit_wrong": n10, "p_value": pv})
    pd.DataFrame(mc).to_csv("results/qvit_mcnemar.csv", index=False)
    json.dump({k: {m: list(v) for m, v in d.items()} for k, d in ci.items()}, open("results/qvit_main_ci.json", "w"), indent=1)
    np.savez_compressed("results/qvit_test_probs.npz", y=yte, **{k.replace(":", "__"): v for k, v in probs.items()})


def exp_curves():
    Xtr, Xte = load("phikon")
    rows = []
    for n in (10, 50, 250, 1500):
        for seed in range(3):
            idx = subset(n, seed) if n < 1500 else np.arange(len(ytr_all))
            p = linear_probe(Xtr[idx], ytr_all[idx], Xte)
            rows.append({"n_per_class": n, "model": "linear", "seed": seed, **metrics(yte, p, 9)})
            for kind in ("quantum", "matched", "ctrans"):
                _, _, r = run(kind, "phikon", Xtr[idx], ytr_all[idx], Xte, seed)
                rows.append({"n_per_class": n, **r}); print(n, kind, seed, round(r["bacc"], 4), flush=True)
            pd.DataFrame(rows).to_csv("results/qvit_curves.csv", index=False)


def exp_shots():
    Xtr, Xte = load("phikon")
    m = EncoderHead(Xtr.shape[-1], 8, 2, "quantum").to(DEV)
    m.load_state_dict(torch.load("results/qvit8_phikon_seed0.pt", map_location=DEV))
    rows = []
    for shots in (None, 10000, 1000, 100, 10):
        for rep in range(3 if shots else 1):
            torch.manual_seed(rep)
            p = predict(m, Xte, shots=shots)
            rows.append({"shots": shots or "exact", "rep": rep, **metrics(yte, p, 9)}); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv("results/qvit_shots.csv", index=False)


if __name__ == "__main__":
    for e in sys.argv[2:]:
        globals()[f"exp_{e}"]()
