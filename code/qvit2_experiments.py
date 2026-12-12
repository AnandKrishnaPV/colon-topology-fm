"""Barren-plateau remedies for the quantum vision transformer head (same data, splits and training as
qvit_experiments.py; the original ring circuit is kind "quantum").

Circuit kinds (see qvit.QVARIANTS; every kind has 2qL trainable angles per circuit):
  quantum : CNOT ring, uniform start (the original QViT)
  ring_s  : CNOT ring, near-identity start
  brick_u : local CZ chain, uniform start
  brick   : local CZ chain, near-identity start
  reup    : brick + data re-uploading

  plateau2 : gradient variance at initialisation for all kinds, q = 2..12, L = 2 and 8, for <Z_0>
             (edge qubit) and <Z_q/2> (middle qubit)
  main2    : kinds in $KINDS (default brick reup brick_u ring_s), q = 8, L = 2, Phikon and Midnight, 5 seeds;
             bootstrap CIs and McNemar tests on seed 0 against the stored seed-0 predictions of the twins
  sweep2   : kinds in $KINDS (default brick) at q in $QS (default 4 6 8 10 12), Phikon, 3 seeds (2 at q = 12)
  deep     : brick and the parameter-matched twin with L = 4, q = 8, Phikon, 5 seeds
  shots2   : trained brick head (Phikon, seed 0) with finite measurement shots
Usage: python qvit2_experiments.py <tokdir> <experiment> [...]
"""
import os, sys, json, math
import numpy as np
import pandas as pd
import torch
from qvit_experiments import (DEV, ytr_all, yte, load, run, predict, metrics, bootstrap_ci, mcnemar)
from qsim import Circuit
from qvit import EncoderHead, QVARIANTS

KW = dict(QVARIANTS, quantum=dict(arch="ring", init="uniform"))


def exp_plateau2():
    rows = []
    for kind, kw in KW.items():
        for L in (2, 8):
            for q in range(2, 13, 2):
                for obs in ("edge", "middle"):
                    k = 0 if obs == "edge" else q // 2
                    g = []
                    for s in range(200):
                        torch.manual_seed(1000 + s)
                        c = Circuit(q, L, **kw)
                        a = (torch.rand(1, q) * 2 - 1) * math.pi
                        c(a)[0, k].backward()
                        g.append(c.w.grad[0, k, 0].item())
                    rows.append({"kind": kind, "L": L, "q": q, "observable": obs, "grad_var": float(np.var(g)),
                                 "grad_mean_abs": float(np.mean(np.abs(g)))})
                    print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv("results/qv2_plateau.csv", index=False)


def exp_main2():
    kinds = os.environ.get("KINDS", "brick reup brick_u ring_s").split()
    old = np.load("results/qvit_test_probs.npz") if os.path.exists("results/qvit_test_probs.npz") else {}
    rows, mc, ci, probs = [], [], {}, {}
    for bb in ("phikon", "midnight"):
        Xtr, Xte = load(bb)
        for kind in kinds:
            for seed in range(5):
                m, p, r = run(kind, bb, Xtr, ytr_all, Xte, seed)
                rows.append(r); print({k: r[k] for k in ("model", "backbone", "seed", "bacc", "train_s")}, flush=True)
                if seed == 0:
                    probs[f"{bb}:{kind}"] = p
                    ci[f"{bb}:{kind}"] = bootstrap_ci(yte, p, 9, B=1000)
                    if bb == "phikon":
                        torch.save(m.state_dict(), f"results/qv2_{kind}8_phikon_seed0.pt")
                    for other in ("quantum", "matched", "same", "ctrans", "linear"):
                        key = f"{bb}__{other}"
                        if key in old:
                            n01, n10, pv = mcnemar(yte, p.argmax(1), old[key].argmax(1))
                            mc.append({"backbone": bb, "model": kind, "vs": other, "model_right_other_wrong": n01,
                                       "other_right_model_wrong": n10, "p_value": pv})
                pd.DataFrame(rows).to_csv("results/qv2_main.csv", index=False)
                pd.DataFrame(mc).to_csv("results/qv2_mcnemar.csv", index=False)
    json.dump({k: {m: list(v) for m, v in d.items()} for k, d in ci.items()}, open("results/qv2_main_ci.json", "w"), indent=1)
    np.savez_compressed("results/qv2_test_probs.npz", y=yte, **{k.replace(":", "__"): v for k, v in probs.items()})


def exp_sweep2():
    kinds = os.environ.get("KINDS", "brick").split()
    qs = [int(x) for x in os.environ.get("QS", "4 6 8 10 12").split()]
    Xtr, Xte = load("phikon")
    rows = []
    for q in qs:
        for kind in kinds:
            for seed in range(2 if q >= 12 else 3):
                _, _, r = run(kind, "phikon", Xtr, ytr_all, Xte, seed, q=q)
                rows.append(r); print({k: r[k] for k in ("model", "q", "seed", "bacc", "train_s", "core_grad_norm_step0")}, flush=True)
                pd.DataFrame(rows).to_csv(f"results/qv2_sweep_{'_'.join(kinds)}.csv", index=False)


def exp_deep():
    Xtr, Xte = load("phikon")
    rows = []
    for kind in ("brick", "matched"):
        for seed in range(5):
            _, _, r = run(kind, "phikon", Xtr, ytr_all, Xte, seed, L=4)
            rows.append(r); print({k: r[k] for k in ("model", "L", "seed", "bacc", "core_params", "train_s")}, flush=True)
            pd.DataFrame(rows).to_csv("results/qv2_deep.csv", index=False)


def exp_shots2():
    kind = os.environ.get("SHOTKIND", "brick")
    Xtr, Xte = load("phikon")
    m = EncoderHead(Xtr.shape[-1], 8, 2, kind).to(DEV)
    m.load_state_dict(torch.load(f"results/qv2_{kind}8_phikon_seed0.pt", map_location=DEV))
    rows = []
    for shots in (None, 10000, 1000, 100, 10):
        for rep in range(3 if shots else 1):
            torch.manual_seed(rep)
            rows.append({"kind": kind, "shots": shots or "exact", "rep": rep, **metrics(yte, predict(m, Xte, shots=shots), 9)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"results/qv2_shots_{kind}.csv", index=False)


if __name__ == "__main__":
    for e in sys.argv[2:]:
        globals()[f"exp_{e}"]()
