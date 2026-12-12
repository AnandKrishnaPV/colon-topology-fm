"""Hardware vs exact expectation values for the ring (QViT) and local re-uploading runs on Rigetti Cepheus-1.

Re-derives every number from the raw counts: decodes both bit orders, keeps the one closer to the simulator,
and counts two-qubit gates in the provider's compiled program of every job. Writes results/qmi_hw_points.json.
Usage (repository root): PYTHONPATH=code python code/hw_points.py tok
"""
import json, math, re, sys
import numpy as np
import torch
from qvit import EncoderHead

q, L = 8, 2
X = torch.from_numpy(np.load(f"{sys.argv[1]}/tok_val_phikon.npy").astype(np.float32))
RUNS = {"ring": ("quantum", "results/qvit8_phikon_seed0.pt", "results/qbraid_aws_rigetti_qpu_cepheus-1-108q_raw_counts.json"),
        "local": ("reup", "results/qv2_reup8_phikon_seed0.pt", "results/qbraid_aws_rigetti_qpu_cepheus-1-108q_reup_raw_counts.json")}
TILE = 6107

try:
    from qbraid.runtime import QbraidProvider
    client = QbraidProvider().client
except Exception:
    client = None


def twoq(job):
    if client is None:
        return None
    try:
        r = client.get_job_compiled_program(job)
        s = getattr(r, "data", r if isinstance(r, str) else json.dumps(r, default=str))
        return sum(1 for l in s.splitlines() if re.match(r"\s*(CZ|ISWAP|XY|CPHASE)\b", l))
    except Exception as e:
        print("compiled program unavailable:", e); return None


out = {}
for name, (kind, wfile, cfile) in RUNS.items():
    try:
        raw = json.load(open(cfile))
    except FileNotFoundError:
        print("missing", cfile); continue
    m = EncoderHead(X.shape[-1], q, L, kind); miss = m.load_state_dict(torch.load(wfile, map_location="cpu"), strict=False); m.eval()
    assert not miss.unexpected_keys and all(k.endswith("czsign") for k in miss.missing_keys), miss  # fixed buffer added after the ring run
    with torch.no_grad():
        zf = m.front(X[[TILE]])
        sim = {n: getattr(m, n)(zf).numpy().reshape(-1, q) for n in ("Q", "K", "V")}
    best = None
    for le in (True, False):
        hw = {n: np.zeros_like(sim[n]) for n in sim}
        for t, cnt in zip(raw["tasks"], raw["counts"]):
            tot = sum(cnt.values()); z = np.zeros((len(t), q))
            for bits, c in cnt.items():
                b = bits.replace(" ", "")[-len(t) * q:]
                b = b[::-1] if le else b
                z += c * (1 - 2 * np.array([int(x) for x in b]).reshape(len(t), q))
            z /= tot
            for r, i in enumerate(t):
                n, tok = raw["index"][i]; hw[n][tok] = z[r]
        mae = np.mean([np.abs(hw[n] - sim[n]).mean() for n in sim])
        if best is None or mae < best[0]:
            best = (mae, le, hw)
    mae, le, hw = best
    xs = np.concatenate([sim[n].ravel() for n in ("Q", "K", "V")]); ys = np.concatenate([hw[n].ravel() for n in ("Q", "K", "V")])
    # end-to-end prediction of the tile with hardware Q, K, V
    with torch.no_grad():
        def logits(Qv, Kv, Vv):
            Qt, Kt, Vt = (torch.from_numpy(v.astype(np.float32)).reshape(1, -1, q) for v in (Qv, Kv, Vv))
            h = zf + torch.softmax(Qt @ Kt.transpose(1, 2) * m.tau, -1) @ Vt
            h = h + m.F(h)
            return torch.softmax(m.out(m.norm(h).mean(1)), -1)[0].numpy()
        ps, ph = logits(sim["Q"], sim["K"], sim["V"]), logits(hw["Q"], hw["K"], hw["V"])
    g = [twoq(j) for j in raw["jobs"]]
    ncirc = sum(len(t) for t in raw["tasks"])
    out[name] = {"kind": kind, "sim": xs.tolist(), "hw": ys.tolist(), "corr": float(np.corrcoef(xs, ys)[0, 1]), "mae": float(mae),
                 "corr_per_circuit": {n: float(np.corrcoef(sim[n].ravel(), hw[n].ravel())[0, 1]) for n in sim},
                 "mean_abs_hw": float(np.abs(ys).mean()), "mean_abs_sim": float(np.abs(xs).mean()),
                 "bit_order": "little" if le else "big", "twoq_per_job": g,
                 "twoq_per_circuit": (sum(g) / ncirc) if all(v is not None for v in g) else None,
                 "pred_class_sim": int(ps.argmax()), "pred_class_hw": int(ph.argmax()),
                 "p_pred_sim": float(ps.max()), "p_sim_class_on_hw": float(ph[ps.argmax()])}
    print(name, {k: v for k, v in out[name].items() if k not in ("sim", "hw")}, flush=True)
json.dump(out, open("results/qmi_hw_points.json", "w"))
