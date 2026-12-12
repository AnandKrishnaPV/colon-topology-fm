"""TopoFormer experiments: train NCT-CRC-HE-100K subset, test CRC-VAL-HE-7K (colorectal).

  main   : all eight variants x Phikon and Midnight tokens x 5 seeds; bootstrap CIs and McNemar
           (TopoFormer vs every other variant, seed 0); learned diffusion times
  curves : plain, grid_heat, cell_heat, topoformer at 10, 50, 250 labelled tiles per class (3 seeds, Phikon)
  attn   : attention spread (mean diffusion distance of the class-token-free attention) per tissue class

Hyper-parameters are those of the classical transformer head in qvit_experiments.py and were not tuned on
the external set. DATA=crc (default) or DATA=msi selects the task. Usage: python topo_experiments.py <tokdir> <experiment> [...]
"""
import os, re, sys, json, time, math
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from common import labels_from_paths, metrics, bootstrap_ci, mcnemar
from topoformer import TopoHead, VARIANTS

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOK = sys.argv[1]
DATA = os.environ.get("DATA", "crc")
# dataset: (train split, test split, number of classes)
CFG = {"crc": ("nct", "val", 9), "msi": ("msi_train", "msi_test", 2)}
TR, TE, NC = CFG[DATA]
OUT = f"results/topo_{DATA}"


def labels(split):
    paths = [l.strip() for l in open(f"features/{split}_paths.txt") if l.strip()]
    if DATA == "msi":
        return np.array(["MSIMUT" in p for p in paths], int), [re.search(r"(TCGA-\w\w-\w\w\w\w)", p).group(1) for p in paths]
    return labels_from_paths(paths), None


ytr, _ = labels(TR)
yte, PAT = labels(TE)


def patient_auc(p):
    """MSI: mean tile probability per patient, then ROC AUC over patients."""
    if PAT is None:
        return {}
    from sklearn.metrics import roc_auc_score
    d = pd.DataFrame({"pat": PAT, "y": yte, "p": p[:, 1]}).groupby("pat").mean()
    return {"patient_auc": roc_auc_score(d.y, d.p), "n_patients": len(d)}


def phys(split, mu=None, sd=None):
    z = np.load(f"features/{split}_cellphys.npz")
    s = z["stats"].astype(np.float32)
    if mu is None:
        mu, sd = s.reshape(-1, s.shape[-1]).mean(0), s.reshape(-1, s.shape[-1]).std(0) + 1e-6
    return {"stats": torch.from_numpy((s - mu) / sd), "lam": torch.from_numpy(z["lam"]), "U": torch.from_numpy(z["U"]),
            "glam": torch.from_numpy(z["grid_lam"]), "gU": torch.from_numpy(z["grid_U"])}, mu, sd


PTR, MU, SD = phys(TR)
PTE, _, _ = phys(TE, MU, SD)


def tokens(bb):
    return (torch.from_numpy(np.load(f"{TOK}/tok_{TR}_{bb}.npy").astype(np.float32)),
            torch.from_numpy(np.load(f"{TOK}/tok_{TE}_{bb}.npy").astype(np.float32)))


def graph(P, idx, variant, perm=None):
    if variant == "grid_heat":
        n = len(idx)
        return P["glam"].expand(n, -1), P["gU"].expand(n, -1, -1)
    j = idx if perm is None else perm[idx]
    return P["lam"][j], P["U"][j]


def batch(X, P, idx, variant, perm=None):
    lam, U = graph(P, idx, variant, perm)
    return X[idx].to(DEV), P["stats"][idx].to(DEV), lam.to(DEV), U.to(DEV)


def train(variant, X, P, y, seed, idx_tr=None, epochs=20, bs=128, min_steps=400):
    torch.manual_seed(seed)
    idx_tr = np.arange(len(y)) if idx_tr is None else idx_tr
    perm = torch.from_numpy(np.random.default_rng(seed + 99).permutation(len(y))) if variant == "cell_heat_shuf" else None
    m = TopoHead(X.shape[-1], variant, n_classes=NC).to(DEV)
    tp = [p for n, p in m.named_parameters() if n == "att.s"]
    rest = [p for n, p in m.named_parameters() if n != "att.s"]
    groups = [{"params": rest, "lr": 1e-3, "weight_decay": 1e-4}] + ([{"params": tp, "lr": 5e-2, "weight_decay": 0.0}] if tp else [])
    opt = torch.optim.AdamW(groups)
    steps = max(min_steps, epochs * math.ceil(len(idx_tr) / bs))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=steps, pct_start=0.1)
    g = torch.Generator().manual_seed(seed)
    yt = torch.as_tensor(y)
    t0, step = time.time(), 0
    m.train()
    while step < steps:
        for b in torch.from_numpy(idx_tr)[torch.randperm(len(idx_tr), generator=g)].split(bs):
            if step >= steps:
                break
            x, s, lam, U = batch(X, P, b, variant, perm)
            loss = F.cross_entropy(m(x, s, lam, U), yt[b].to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); step += 1
    return m, {"train_s": round(time.time() - t0, 1), "steps": steps}


@torch.no_grad()
def predict(m, X, P, variant, bs=512, perm=None):
    m.eval(); out = []
    for i in range(0, len(X), bs):
        x, s, lam, U = batch(X, P, torch.arange(i, min(i + bs, len(X))), variant, perm)
        out.append(F.softmax(m(x, s, lam, U), -1).cpu().numpy())
    return np.concatenate(out)


def test_perm(variant, seed):
    return torch.from_numpy(np.random.default_rng(seed + 7).permutation(len(yte))) if variant == "cell_heat_shuf" else None


def exp_main():
    rows, mc, probs, ci, times = [], [], {}, {}, []
    for bb in ("phikon", "midnight"):
        Xtr, Xte = tokens(bb)
        for v in VARIANTS:
            for seed in range(5):
                m, info = train(v, Xtr, PTR, ytr, seed)
                p = predict(m, Xte, PTE, v, perm=test_perm(v, seed))
                n_par = sum(q.numel() for q in m.parameters())
                rows.append({"backbone": bb, "variant": v, "seed": seed, "params": n_par, **info, **metrics(yte, p, NC), **patient_auc(p)})
                if m.diffusion_times():
                    times.append({"backbone": bb, "variant": v, "seed": seed, **{f"t{h}": t for h, t in enumerate(m.diffusion_times())}})
                print({k: rows[-1][k] for k in ("backbone", "variant", "seed", "bacc", "train_s")}, flush=True)
                if seed == 0:
                    probs[f"{bb}:{v}"] = p
                    if v == "topoformer":
                        torch.save(m.state_dict(), f"{OUT}_topoformer_{bb}_seed0.pt")
                pd.DataFrame(rows).to_csv(OUT + "_main.csv", index=False)
        for v in VARIANTS:
            ci[f"{bb}:{v}"] = bootstrap_ci(yte, probs[f"{bb}:{v}"], NC, B=1000)
        a = probs[f"{bb}:topoformer"].argmax(1)
        for v in VARIANTS[:-1]:
            n01, n10, pv = mcnemar(yte, a, probs[f"{bb}:{v}"].argmax(1))
            mc.append({"backbone": bb, "topoformer_vs": v, "topo_right_other_wrong": n01, "other_right_topo_wrong": n10, "p_value": pv})
    pd.DataFrame(mc).to_csv(OUT + "_mcnemar.csv", index=False)
    pd.DataFrame(times).to_csv(OUT + "_diffusion_times.csv", index=False)
    json.dump({k: {mm: list(vv) for mm, vv in d.items()} for k, d in ci.items()}, open(OUT + "_main_ci.json", "w"), indent=1)
    np.savez_compressed(OUT + "_test_probs.npz", y=yte, **{k.replace(":", "__"): v for k, v in probs.items()})


def exp_curves():
    Xtr, Xte = tokens("phikon")
    rows = []
    for n in (10, 50, 250):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            idx = np.concatenate([rng.choice(np.where(ytr == c)[0], n, replace=False) for c in range(NC)])
            for v in ("plain", "grid_heat", "cell_heat", "stats_token", "topoformer"):
                m, info = train(v, Xtr, PTR, ytr, seed, idx_tr=idx)
                p = predict(m, Xte, PTE, v)
                rows.append({"n_per_class": n, "variant": v, "seed": seed, **metrics(yte, p, NC), **patient_auc(p)})
                print(n, v, seed, round(rows[-1]["bacc"], 4), flush=True)
                pd.DataFrame(rows).to_csv(OUT + "_curves.csv", index=False)


@torch.no_grad()
def exp_attn():
    """How far attention reaches across the tile, per class: mean grid distance between attending regions."""
    Xtr, Xte = tokens("phikon")
    m = TopoHead(Xte.shape[-1], "topoformer", n_classes=NC).to(DEV)
    m.load_state_dict(torch.load(f"{OUT}_topoformer_phikon_seed0.pt", map_location=DEV)); m.eval()
    G = 4
    rc = torch.tensor([[r, c] for r in range(G) for c in range(G)], dtype=torch.float32)
    D = torch.cdist(rc, rc).to(DEV)
    rows = []
    for i in range(0, len(Xte), 512):
        idx = torch.arange(i, min(i + 512, len(Xte)))
        x, s, lam, U = batch(Xte, PTE, idx, "topoformer")
        m(x, s, lam, U)
        a = m.att.last[:, :, 1:, 1:]
        a = a / a.sum(-1, keepdim=True)
        reach = (a * D).sum(-1).mean(-1)          # (B, heads)
        for j, k in enumerate(idx.tolist()):
            rows.append({"cls": int(yte[k]), **{f"reach_h{h}": float(reach[j, h]) for h in range(reach.shape[1])}})
    df = pd.DataFrame(rows)
    df.groupby("cls").mean().to_csv(OUT + "_attention_reach.csv")
    print(df.groupby("cls").mean(), flush=True)


if __name__ == "__main__":
    for e in sys.argv[2:]:
        globals()[f"exp_{e}"]()
