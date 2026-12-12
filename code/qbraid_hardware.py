"""Run trained QViT circuits on quantum hardware through qBraid, with a hard spending limit.

Same circuits as ibm_hardware.py: the Q, K and V circuits (8 qubits, L = 2) of the trained QViT-8 (Phikon, seed 0)
for every token of a few external test tiles (51 circuits per tile), measured in the Z basis.

Safety:
  * `list`            : prints the devices your qBraid account can use, with status and the pricing qBraid reports.
  * `check <device>`  : runs nothing on hardware. Builds the circuits, runs a few of them on a free qBraid simulator
                        (to confirm the bit order of the returned counts against our exact simulator) and prints the
                        cost estimate for <device> from qBraid's own pricing metadata.
  * `run <device> --budget N` : submits only if the estimate is known and <= N (in the units qBraid reports).
The qBraid API key is read from the saved qBraid configuration; this script never asks for, prints or stores it.
Save it once yourself:  python -c "from qbraid.runtime import QbraidProvider as P; P(api_key='<key>').save_config()"

Usage: python qbraid_hardware.py <tokdir> list
       python qbraid_hardware.py <tokdir> check <device_id> [--tiles 1] [--shots 100]
       python qbraid_hardware.py <tokdir> run <device_id> --budget <max cost> [--tiles 1] [--shots 100]
"""
import argparse, json, math, time
import numpy as np
import pandas as pd
import torch
from common import labels_from_paths
from qvit import EncoderHead, QVARIANTS

ap = argparse.ArgumentParser()
ap.add_argument("tok"); ap.add_argument("mode", choices=["list", "check", "run"]); ap.add_argument("device", nargs="?")
ap.add_argument("--tiles", type=int, default=1); ap.add_argument("--shots", type=int, default=100)
ap.add_argument("--budget", type=float)
ap.add_argument("--pack", type=int, default=1, help="independent 8-qubit circuits placed side by side in one job")
ap.add_argument("--kind", default="quantum", help="circuit design: quantum (CNOT ring) or a qvit.QVARIANTS key, e.g. brick")
ap.add_argument("--big-endian", action="store_true", help="use if `check` showed the big-endian error is the small one")
A = ap.parse_args()

from qbraid.runtime import QbraidProvider
prov = QbraidProvider()

if A.mode == "list":
    for d in prov.get_devices():
        try:
            md = d.metadata()
        except Exception:
            md = {}
        print(d.id, "| status", d.status(), "| qubits", md.get("num_qubits"), "| simulator", md.get("simulator"),
              "| pricing", md.get("pricing"))
    raise SystemExit

from qiskit import QuantumCircuit
q, L = 8, 2
yte = labels_from_paths([l.strip() for l in open("features/val_paths.txt")])
X = torch.from_numpy(np.load(f"{A.tok}/tok_val_phikon.npy").astype(np.float32))
m = EncoderHead(X.shape[-1], q, L, A.kind)
wfile = "results/qvit8_phikon_seed0.pt" if A.kind == "quantum" else f"results/qv2_{A.kind}8_phikon_seed0.pt"
m.load_state_dict(torch.load(wfile, map_location="cpu")); m.eval()
KV = dict(QVARIANTS.get(A.kind, {}))
TAG = "" if A.kind == "quantum" else f"_{A.kind}"
rng = np.random.default_rng(0)
tiles = rng.choice(len(yte), A.tiles, replace=False) if A.tiles < 9 else \
    np.concatenate([rng.choice(np.where(yte == c)[0], A.tiles // 9, replace=False) for c in range(9)])
with torch.no_grad():
    zf = m.front(X[tiles]); ang = (math.pi * torch.tanh(zf)).numpy().reshape(-1, q)
    sim = {n: getattr(m, n)(zf).numpy().reshape(-1, q) for n in ("Q", "K", "V")}


def circuit(w, a):
    qc = QuantumCircuit(q)
    for k in range(q):
        qc.ry(float(a[k]), k)
    brick = KV.get("arch") == "brick"
    for l in range(L):
        if KV.get("reupload") and l > 0:
            for k in range(q):
                qc.ry(float(a[k]), k)
        if brick:                                        # open-chain CZ entangler before the rotations
            for k in range(q - 1):
                qc.cz(k, k + 1)
        for k in range(q):
            qc.ry(float(w[l, k, 0]), k); qc.rz(float(w[l, k, 1]), k)
        if not brick:
            for k in range(q):
                qc.cx(k, (k + 1) % q)
    qc.measure_all()
    return qc


def packed(blocks):
    """Several independent q-qubit circuits side by side on k*q qubits, one task."""
    k = len(blocks)
    qc = QuantumCircuit(k * q)
    for j, b in enumerate(blocks):
        qc.compose(b.remove_final_measurements(inplace=False), qubits=range(j * q, (j + 1) * q), inplace=True)
    qc.measure_all()
    return qc


circs, index = [], []
for n in ("Q", "K", "V"):
    w = getattr(m, n).c.w.detach().numpy()
    for i, a in enumerate(ang):
        circs.append(circuit(w, a)); index.append((n, i))


def z_blocks(counts, little_endian, k):
    """<Z> of every qubit of each of the k packed blocks -> array (k, q)."""
    tot = sum(counts.values()); z = np.zeros((k, q))
    for bits, c in counts.items():
        b = bits.replace(" ", "")[-k * q:]
        b = b[::-1] if little_endian else b
        v = 1 - 2 * np.array([int(x) for x in b]).reshape(k, q)
        z += c * v
    return z / tot


def counts_of(job):
    r = job.result()
    return r.data.get_counts()


def tasks(n):
    return [list(range(i, min(i + A.pack, n))) for i in range(0, n, A.pack)]


def estimate(dev, n_tasks, shots):
    p = (dev.metadata() or {}).get("pricing") or {}
    per_task, per_shot, per_min = p.get("perTask"), p.get("perShot"), p.get("perMinute")
    if per_task is None and per_shot is None:
        return None, p
    return n_tasks * float(per_task or 0) + n_tasks * shots * float(per_shot or 0), p


print(f"{len(tiles)} tile(s) -> {len(circs)} circuits x {A.shots} shots", flush=True)
if A.mode == "check":
    sd = prov.get_device("qbraid:qbraid:sim:qir-sv")
    pr = (sd.metadata() or {}).get("pricing") or {}
    assert all(float(v or 0) == 0 for v in pr.values()), f"simulator is not free: {pr}"
    if True:
        print("bit-order check on free simulator", sd.id, flush=True)
        errs = {True: [], False: []}
        sel = [0, len(circs) // 2, len(circs) - 1]
        cnt = counts_of(sd.run(packed([circs[i] for i in sel]), shots=2000))
        for le in (True, False):
            z = z_blocks(cnt, le, len(sel))
            for j, i in enumerate(sel):
                n, t = index[i]
                errs[le].append(np.abs(z[j] - sim[n][t]).mean())
        print("mean |error| little-endian", np.mean(errs[True]), "big-endian", np.mean(errs[False]), flush=True)
    est, p = estimate(prov.get_device(A.device), len(tasks(len(circs))), A.shots)
    print("device", A.device, "pricing", p, f"{len(tasks(len(circs)))} jobs of up to {A.pack} circuits;",
          "estimated cost", est, flush=True)
    raise SystemExit("check only: nothing sent to hardware")

dev = prov.get_device(A.device)
T = tasks(len(circs))
est, p = estimate(dev, len(T), A.shots)
if est is None or A.budget is None or est > A.budget:
    raise SystemExit(f"refusing to submit: estimate {est} (pricing {p}) vs budget {A.budget}")
print("submitting", len(circs), "circuits in", len(T), "jobs to", dev.id, "estimated cost", est, flush=True)
jobs = [dev.run(packed([circs[i] for i in t]), shots=A.shots) for t in T]
raw = [counts_of(j) for j in jobs]
json.dump({"jobs": [j.id for j in jobs], "tasks": T, "index": index, "counts": raw},
          open(f"results/qbraid_{dev.id.replace(':', '_')}{TAG}_raw_counts.json", "w"))


def decode(le):
    out = {n: np.zeros_like(sim[n]) for n in sim}
    for t, cnt in zip(T, raw):
        z = z_blocks(cnt, le, len(t))
        for r, i in enumerate(t):
            n, tok = index[i]
            out[n][tok] = z[r]
    return out


cand = {le: decode(le) for le in (True, False)}
err = {le: np.mean([np.abs(cand[le][n] - sim[n]).mean() for n in sim]) for le in cand}
print("mean |hw - sim| little-endian", err[True], "big-endian", err[False], flush=True)
le = min(err, key=err.get)
hw = cand[le]
rows = [{"circuit": n, "corr": float(np.corrcoef(hw[n].ravel(), sim[n].ravel())[0, 1]),
         "mae": float(np.abs(hw[n] - sim[n]).mean())} for n in sim]
pd.DataFrame(rows).to_csv(f"results/qbraid_{dev.id.replace(':', '_')}{TAG}_agreement.csv", index=False)
# end-to-end: finish the forward pass of each tile with the hardware Q, K, V (F circuit and the rest simulated)
with torch.no_grad():
    def logits(Qv, Kv, Vv):
        Qt, Kt, Vt = (torch.from_numpy(np.asarray(v, dtype=np.float32)).reshape(len(tiles), -1, q) for v in (Qv, Kv, Vv))
        h = zf + torch.softmax(Qt @ Kt.transpose(1, 2) * m.tau, -1) @ Vt
        h = h + m.F(h)
        return m.out(m.norm(h).mean(1)).numpy()
    lg_hw, lg_sim = logits(hw["Q"], hw["K"], hw["V"]), logits(sim["Q"], sim["K"], sim["V"])
pred = {"true": yte[tiles].tolist(), "sim": lg_sim.argmax(1).tolist(), "hardware": lg_hw.argmax(1).tolist(),
        "p_true_sim": [float(torch.softmax(torch.tensor(r), 0)[t]) for r, t in zip(lg_sim, yte[tiles])],
        "p_true_hw": [float(torch.softmax(torch.tensor(r), 0)[t]) for r, t in zip(lg_hw, yte[tiles])]}
print("tile predictions", pred, flush=True)
json.dump({"kind": A.kind, "prediction": pred, "device": dev.id, "tiles": tiles.tolist(), "circuits": len(circs), "jobs": len(T), "pack": A.pack, "shots": A.shots, "estimate": est,
           "job_ids": [j.id for j in jobs], "agreement": rows,
           "bit_order": "little" if le else "big", "mae_by_order": {"little": float(err[True]), "big": float(err[False])}},
          open(f"results/qbraid_{dev.id.replace(':', '_')}{TAG}_summary.json", "w"), indent=1)
print(rows, flush=True)
