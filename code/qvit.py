"""Transformer heads on frozen patch tokens: quantum vision transformer and classical comparators.

All heads see the same input, 17 tokens (class token + 4 x 4 pooled patch tokens) from a frozen
backbone, and share the same front end: LayerNorm(d) -> Linear(d, q) -> token vectors z in R^q.

QViT (quantum)        : one encoder block. Queries, keys and values are the <Z> read-outs of three
                        q-qubit circuits applied to each token (angle encoding pi*tanh(z));
                        attention softmax(QK^T * tau); residual; feed-forward = a fourth circuit;
                        residual; LayerNorm; mean over tokens; Linear(q, 9).
Twin, same shape      : identical, each circuit replaced by tanh(Linear(q, q)).
Twin, parameter-matched: identical, each circuit replaced by tanh(Linear(r, q) Linear(q, r)) with r
                        chosen so that its parameter count is closest to the circuit's (2 q L).
Classical transformer : Linear(d, 64) + one standard TransformerEncoderLayer (4 heads, FF 128),
                        mean pooling, Linear(64, 9). A conventional, larger reference head.
"""
import math
import torch
import torch.nn as nn
from qsim import Circuit


# barren-plateau remedies (see qsim.Circuit); all have 2qL trainable angles per circuit like "quantum"
QVARIANTS = {"brick": dict(arch="brick", init="small"),            # local brickwork, near-identity start
             "brick_u": dict(arch="brick", init="uniform"),        # locality alone
             "ring_s": dict(arch="ring", init="small"),            # small start alone
             "reup": dict(arch="brick", init="small", reupload=True)}  # + data re-uploading


class QBlockFn(nn.Module):
    """Token-wise map R^q -> [-1, 1]^q, quantum or classical."""

    def __init__(self, q, L, kind):
        super().__init__()
        self.kind = kind
        if kind == "quantum":
            self.c = Circuit(q, L)
        elif kind in QVARIANTS:
            self.c = Circuit(q, L, **QVARIANTS[kind])
        elif kind == "same":
            self.f = nn.Linear(q, q)
        elif kind == "matched":
            r = max(1, round((2 * q * L - q) / (2 * q + 1)))
            self.f = nn.Sequential(nn.Linear(q, r, bias=False), nn.Linear(r, q))
        else:
            raise ValueError(kind)

    def forward(self, z, shots=None):
        if self.kind == "quantum" or self.kind in QVARIANTS:
            s = z.shape
            return self.c(math.pi * torch.tanh(z.reshape(-1, s[-1])), shots=shots).reshape(s)
        return torch.tanh(self.f(z))


class EncoderHead(nn.Module):
    def __init__(self, d, q, L=2, kind="quantum", n_classes=9):
        super().__init__()
        self.front = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, q))
        self.Q, self.K, self.V, self.F = (QBlockFn(q, L, kind) for _ in range(4))
        self.tau = nn.Parameter(torch.tensor(1.0))
        self.norm = nn.LayerNorm(q)
        self.out = nn.Linear(q, n_classes)

    def forward(self, x, shots=None):
        z = self.front(x)
        Q, K, V = self.Q(z, shots), self.K(z, shots), self.V(z, shots)
        A = torch.softmax(Q @ K.transpose(1, 2) * self.tau, -1)
        h = z + A @ V
        h = h + self.F(h, shots)
        return self.out(self.norm(h).mean(1))

    def param_counts(self):
        core = sum(p.numel() for m in (self.Q, self.K, self.V, self.F) for p in m.parameters())
        total = sum(p.numel() for p in self.parameters())
        return core, total


class ClassicalTransformer(nn.Module):
    def __init__(self, d, n_classes=9, width=64):
        super().__init__()
        self.front = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width))
        self.enc = nn.TransformerEncoderLayer(width, 4, 128, dropout=0.1, batch_first=True)
        self.out = nn.Linear(width, n_classes)

    def forward(self, x, shots=None):
        return self.out(self.enc(self.front(x)).mean(1))

    def param_counts(self):
        core = sum(p.numel() for p in self.enc.parameters())
        return core, sum(p.numel() for p in self.parameters())
