"""Run trained QViT circuits on an IBM quantum processor and compare with exact simulation.

Budget: the IBM Quantum open plan (10 min of QPU time per 28 days). The script is built to stay well inside it:
  - takes the trained QViT-8 (Phikon, seed 0) and K test tiles (default 24, stratified over the 9 classes)
  - for each tile, the 17 tokens x 3 attention circuits (Q, K, V) are the inputs of the first block; we send
    the Q, K and V circuits of every token (51 circuits per tile), which fully determines attention on hardware
  - all qubits are measured in the Z basis in one job (SamplerV2), 1,000 shots per circuit, so one circuit gives
    all q expectation values <Z_k>
  - circuits are bound parameter sets of three templates (Q, K, V), transpiled once, then sent as PUBs
  - with K = 24: 1,224 circuits x 1,000 shots. Measured QPU time on Heron-class devices for circuits this size
    is roughly 2-5 minutes; run with --dry-run first to see counts and the device's estimate.

Outputs (results/ibm_*.csv): per-circuit hardware vs simulator <Z_k>, their correlation and mean absolute error,
and the tile-level prediction when hardware Q/K/V replace the simulated ones (feed-forward simulated).

The IBM token is read by qiskit-ibm-runtime from the saved account; save it yourself once with
  python -c "from qiskit_ibm_runtime import QiskitRuntimeService as S; S.save_account(channel='ibm_quantum_platform', token='<your token>')"
This script never asks for, prints or stores the token.

Usage: python ibm_hardware.py <tokdir> [--tiles 24] [--shots 1000] [--backend name] [--dry-run]
"""
import argparse, math, json
import numpy as np
import pandas as pd
import torch
from common import labels_from_paths, metrics
from qvit import EncoderHead

ap = argparse.ArgumentParser()
ap.add_argument("tok"); ap.add_argument("--tiles", type=int, default=24); ap.add_argument("--shots", type=int, default=1000)
ap.add_argument("--backend"); ap.add_argument("--dry-run", action="store_true")
A = ap.parse_args()

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

yte = labels_from_paths([l.strip() for l in open("features/val_paths.txt")])
X = torch.from_numpy(np.load(f"{A.tok}/tok_val_phikon.npy").astype(np.float32))
m = EncoderHead(X.shape[-1], 8, 2, "quantum")
m.load_state_dict(torch.load("results/qvit8_phikon_seed0.pt", map_location="cpu")); m.eval()
q, L = 8, 2
rng = np.random.default_rng(0)
tiles = np.concatenate([rng.choice(np.where(yte == c)[0], max(1, A.tiles // 9), replace=False) for c in range(9)])[:A.tiles]


def template(w):
    """Same gate order as qsim.Circuit: RY(a_k) encoding; per layer RY(theta) then RZ(phi) on each qubit; CNOT ring."""
    a = ParameterVector("a", q)
    qc = QuantumCircuit(q)
    for k in range(q):
        qc.ry(a[k], k)
    for l in range(L):
        for k in range(q):
            qc.ry(float(w[l, k, 0]), k); qc.rz(float(w[l, k, 1]), k)
        for k in range(q):
            qc.cx(k, (k + 1) % q)
    qc.measure_all()
    return qc, a


# qiskit orders qubit 0 as the least significant bit; qsim uses qubit 0 as the most significant -> reverse
def z_from_counts(counts, shots):
    z = np.zeros(q)
    for bits, c in counts.items():
        b = bits[::-1]
        for k in range(q):
            z[k] += c * (1 - 2 * int(b[k]))
    return z / shots


with torch.no_grad():
    zf = m.front(X[tiles])                                     # (T, 17, q)
    ang = (math.pi * torch.tanh(zf)).numpy()
    sim = {n: getattr(m, n)(zf).numpy() for n in ("Q", "K", "V")}

from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
svc = QiskitRuntimeService()
be = svc.backend(A.backend) if A.backend else svc.least_busy(operational=True, simulator=False, min_num_qubits=q)
pm = generate_preset_pass_manager(optimization_level=3, backend=be)
pubs, index = [], []
for n in ("Q", "K", "V"):
    qc, a = template(getattr(m, n).c.w.detach().numpy())
    isa = pm.run(qc)
    vals = ang.reshape(-1, q)                                   # (T*17, q)
    pubs.append((isa, vals, A.shots))
    index.append(n)
n_circ = sum(len(p[1]) for p in pubs)
print(f"backend {be.name}; {n_circ} circuits x {A.shots} shots; depth after transpile",
      [p[0].depth() for p in pubs], flush=True)
if A.dry_run:
    raise SystemExit("dry run only: nothing sent")

job = SamplerV2(mode=be).run(pubs)
print("job", job.job_id(), flush=True)
res = job.result()
rows, hw = [], {}
for n, r in zip(index, res):
    ba = r.data.meas
    zs = np.array([z_from_counts(ba.get_counts(i), A.shots) for i in range(len(ang.reshape(-1, q)))])
    hw[n] = zs.reshape(ang.shape)
    s = sim[n].reshape(-1, q)
    rows.append({"circuit": n, "corr": float(np.corrcoef(zs.ravel(), s.ravel())[0, 1]), "mae": float(np.abs(zs - s).mean())})
pd.DataFrame(rows).to_csv("results/ibm_circuit_agreement.csv", index=False)
print(rows, flush=True)

# tile predictions with hardware Q/K/V (feed-forward circuit simulated exactly)
with torch.no_grad():
    Q, K, V = (torch.from_numpy(hw[n]).float() for n in ("Q", "K", "V"))
    Aw = torch.softmax(Q @ K.transpose(1, 2) * m.tau, -1)
    h = zf + Aw @ V
    h = h + m.F(h)
    p_hw = torch.softmax(m.out(m.norm(h).mean(1)), -1).numpy()
    p_sim = torch.softmax(m(X[tiles]), -1).numpy()
out = pd.DataFrame({"tile": tiles, "y": yte[tiles], "pred_sim": p_sim.argmax(1), "pred_hw": p_hw.argmax(1)})
out.to_csv("results/ibm_tile_predictions.csv", index=False)
summary = {"backend": be.name, "job": job.job_id(), "tiles": len(tiles), "circuits": n_circ, "shots": A.shots,
           "agree_sim_hw": float((out.pred_sim == out.pred_hw).mean()),
           "acc_sim": float((out.pred_sim == out.y).mean()), "acc_hw": float((out.pred_hw == out.y).mean()),
           "qpu_seconds": job.usage() if hasattr(job, "usage") else None}
json.dump(summary, open("results/ibm_summary.json", "w"), indent=1)
print(summary, flush=True)
