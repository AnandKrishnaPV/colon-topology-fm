"""Checks qsim.Circuit against PennyLane default.qubit on random inputs and parameters."""
import sys, numpy as np, torch, pennylane as qml
sys.path.insert(0, "code")
from qsim import Circuit

torch.manual_seed(0)
worst = 0
for q in (1, 2, 3, 5):
    for L in (1, 3):
        c = Circuit(q, L)
        a = torch.rand(4, q) * 6 - 3
        ours = c(a).detach().numpy()
        dev = qml.device("default.qubit", wires=q)
        @qml.qnode(dev)
        def ref(x, w):
            for k in range(q): qml.RY(x[k], wires=k)
            for l in range(L):
                for k in range(q):
                    qml.RY(w[l, k, 0], wires=k); qml.RZ(w[l, k, 1], wires=k)
                if q == 2: qml.CNOT([0, 1])
                elif q > 2:
                    for k in range(q): qml.CNOT([k, (k + 1) % q])
            return [qml.expval(qml.PauliZ(k)) for k in range(q)]
        w = c.w.detach().numpy()
        theirs = np.array([np.array(ref(x, w)) for x in a.numpy()]).reshape(4, q)
        err = np.abs(ours - theirs).max(); worst = max(worst, err)
        print(f"q={q} L={L} max|diff|={err:.2e}")
# gradient check (finite differences)
c = Circuit(3, 2).double() if False else Circuit(3, 2)
a = torch.rand(2, 3)
loss = c(a).sum(); loss.backward(); g = c.w.grad[0, 1, 0].item()
eps = 1e-2
with torch.no_grad():
    c.w[0, 1, 0] += eps; lp = c(a).sum().item(); c.w[0, 1, 0] -= 2 * eps; lm = c(a).sum().item()
print("grad autograd", round(g, 4), "finite diff", round((lp - lm) / (2 * eps), 4))
assert worst < 1e-4
print("OK")
