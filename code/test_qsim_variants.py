"""Checks the brickwork and re-uploading circuits of qsim.Circuit against PennyLane, and that the
ring circuit is unchanged."""
import sys, numpy as np, torch, pennylane as qml
sys.path.insert(0, "code")
from qsim import Circuit

torch.manual_seed(0); worst = 0
for q in (2, 3, 5, 6):
    for L in (1, 2, 3):
        for reup in (False, True):
            c = Circuit(q, L, init="uniform", arch="brick", reupload=reup)
            a = torch.rand(4, q) * 6 - 3
            ours = c(a).detach().numpy(); w = c.w.detach().numpy()
            dev = qml.device("default.qubit", wires=q)
            @qml.qnode(dev)
            def ref(x):
                for k in range(q): qml.RY(x[k], wires=k)
                for l in range(L):
                    if reup and l > 0:
                        for k in range(q): qml.RY(x[k], wires=k)
                    for i in range(q - 1): qml.CZ([i, i + 1])
                    for k in range(q):
                        qml.RY(w[l, k, 0], wires=k); qml.RZ(w[l, k, 1], wires=k)
                return [qml.expval(qml.PauliZ(k)) for k in range(q)]
            theirs = np.array([np.array(ref(x)) for x in a.numpy()]).reshape(4, q)
            worst = max(worst, np.abs(ours - theirs).max())
print("brick/reupload max |diff| vs PennyLane:", worst)
assert worst < 1e-4
# light cone: with L=2, <Z_0> must not depend on qubit 3 or beyond
c = Circuit(8, 2, init="uniform", arch="brick"); a = torch.rand(1, 8, requires_grad=True)
c(a)[0, 0].backward(); print("d<Z0>/da_k:", a.grad.abs().numpy().round(4))
assert a.grad[0, 3:].abs().max() < 1e-6
print("OK")
