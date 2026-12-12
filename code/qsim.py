"""Exact statevector simulation of the parameterised circuits used in the quantum vision transformer.

Circuit for q qubits and L layers (hardware-efficient ansatz):
  encoding : RY(a_k) on qubit k                         (product state)
  layer l  : RZ(phi_lk) RY(theta_lk) on every qubit k, then a ring of CNOTs k -> k+1 (mod q)
  readout  : <Z_k> for every qubit k  -> q real outputs in [-1, 1]

Single-qubit gates are applied by tensor contraction on the qubit's axis and the CNOT ring as a
fixed basis permutation, so the cost per layer is O(q 2^q) per sample. Qubit 0 is the most
significant bit. Results are identical to PennyLane's default.qubit (see test_qsim.py).
Finite-shot readout is simulated by binomial sampling of each <Z_k>.

Variants used to test barren-plateau remedies (arch / init / reupload):
  arch="brick" : local entangler; each layer first applies CZ to every neighbour pair (i, i+1) of an open
                 chain (no wrap-around; CZs commute, depth 2), then the trainable rotations. CZ comes first
                 because a diagonal gate just before a Z read-out has no effect. Each <Z_k> then depends on
                 at most 2L+1 neighbouring qubits (light cone), independent of q.
  init="small" : trainable angles start near zero (N(0, 0.1^2)), i.e. near the identity.
  reupload     : RY(a_k) is applied again before every layer after the first (data re-uploading).
"""
import math
import torch


def _ry(t):
    c, s = torch.cos(t / 2), torch.sin(t / 2)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2).to(torch.complex64)


def _rz(p):
    e = torch.exp(-0.5j * p.to(torch.complex64))
    z = torch.zeros_like(e)
    return torch.stack([torch.stack([e, z], -1), torch.stack([z, e.conj()], -1)], -2)


def _kron_all(mats):
    out = mats[0]
    for m in mats[1:]:
        out = torch.kron(out, m)
    return out


class Circuit(torch.nn.Module):
    def __init__(self, q, L, init="uniform", arch="ring", reupload=False):
        super().__init__()
        self.q, self.L, self.arch, self.reupload = q, L, arch, reupload
        w = torch.rand(L, q, 2) * 2 * math.pi if init == "uniform" else torch.randn(L, q, 2) * 0.1
        self.w = torch.nn.Parameter(w)
        n = 2 ** q
        idx = torch.arange(n)
        bits = ((idx[:, None] >> (q - 1 - torch.arange(q))[None, :]) & 1)          # (n, q)
        perm = idx.clone()
        for k in range(q if q > 2 else q - 1):                                          # CNOT ring
            c, t = k, (k + 1) % q
            src = perm.clone()
            b = ((src >> (q - 1 - c)) & 1).bool()
            perm = torch.where(b, src ^ (1 << (q - 1 - t)), src)
        # perm[i] is where basis state i is sent; gather index is its inverse
        inv = torch.empty_like(perm); inv[perm] = idx
        self.register_buffer("gather", inv)
        self.register_buffer("zsign", (1 - 2 * bits).float())                           # (n, q)
        self.register_buffer("bits", bits)
        # CZ on every neighbour pair of an open chain: sign (+1/-1) per basis state
        sgn = torch.ones(n)
        for i in range(q - 1):
            sgn = sgn * (1 - 2 * (bits[:, i] & bits[:, i + 1])).float()
        self.register_buffer("czsign", sgn.to(torch.complex64))                        # (n,)

    @property
    def n_params(self):
        return self.w.numel()

    def encode(self, a):
        """Product state of RY(a_k)|0> for each qubit; a: (N, q) -> (N, 2^q) complex."""
        c, s = torch.cos(a / 2), torch.sin(a / 2)                                       # (N, q)
        amp = torch.where(self.bits[None].bool(), s[:, None, :], c[:, None, :]).prod(-1)  # (N, n)
        return amp.to(torch.complex64)

    def unitaries(self):
        return [_kron_all([_rz(self.w[l, k, 1]) @ _ry(self.w[l, k, 0]) for k in range(self.q)]) for l in range(self.L)]

    def forward(self, a, shots=None):
        psi = self.encode(a)
        N, q = psi.shape[0], self.q
        for l in range(self.L):
            if self.reupload and l > 0:                          # data re-uploading: RY(a_k) again
                for k in range(q):
                    G = _ry(a[:, k])                             # (N, 2, 2), one gate per sample
                    psi = torch.einsum("aij,akjb->akib", G, psi.reshape(N, 2 ** k, 2, 2 ** (q - k - 1))).reshape(N, -1)
            if self.arch == "brick":                             # local entangler before the rotations
                psi = psi * self.czsign
            for k in range(q):                                   # apply RZ.RY on qubit k by tensor contraction
                G = _rz(self.w[l, k, 1]) @ _ry(self.w[l, k, 0])
                psi = torch.einsum("ij,akjb->akib", G, psi.reshape(N, 2 ** k, 2, 2 ** (q - k - 1))).reshape(N, -1)
            if self.arch == "ring" and q > 1:
                psi = psi[:, self.gather]
        p = psi.real ** 2 + psi.imag ** 2
        e = p @ self.zsign                                                              # (N, q) in [-1, 1]
        if shots:
            pr = ((1 + e) / 2).clamp(0, 1)
            e = 2 * torch.distributions.Binomial(shots, pr.detach()).sample() / shots - 1
        return e
