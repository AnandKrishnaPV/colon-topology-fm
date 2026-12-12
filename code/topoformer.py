"""TopoFormer: cell physics steering attention over frozen foundation-model tokens, and its controls.

Every variant is the same one-block transformer head (width 64, 4 heads, feed-forward 128, mean pooling) on the
17 tokens of a tile (class token + G x G pooled patch tokens). They differ only in how nuclear structure enters:

  plain          no structure
  grid_heat      attention bias log(exp(-t L_grid)) from the 4-neighbour patch grid (GraphiT-style control)
  cell_heat      attention bias log(exp(-t L_cell)) from the tile's own nucleus Delaunay graph (heat diffusion)
  cell_heat_shuf as cell_heat, but each tile receives the cell graph of a different, random tile (control)
  stats_feat     packing-order statistics concatenated to the pooled vector (plain-feature control)
  stats_token    packing-order statistics embedded and added to the matching tokens
  cross_fusion   tokens cross-attend to embedded statistics tokens (two-pathway fusion control, ITC-style)
  topoformer     cell_heat + stats_token

One diffusion time t_h = softplus(s_h) per head is learned; the bias is added to the attention logits of the
region tokens (the class token row and column get no bias).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = ("plain", "grid_heat", "cell_heat", "cell_heat_shuf", "stats_feat", "stats_token", "cross_fusion", "topoformer")


class BiasedAttention(nn.Module):
    def __init__(self, w, h, heat):
        super().__init__()
        self.h, self.dh = h, w // h
        self.qkv, self.o = nn.Linear(w, 3 * w), nn.Linear(w, w)
        self.heat = heat
        if heat:
            self.s = nn.Parameter(torch.log(torch.expm1(torch.tensor([0.5, 1.0, 2.0, 4.0][:h]))))
        self.last = None

    def heat_bias(self, lam, U):
        t = F.softplus(self.s)                                   # (h,)
        e = torch.exp(-t[None, :, None] * lam[:, None, :])       # (B,h,R)
        H = torch.einsum("bij,bhj,bkj->bhik", U, e, U)           # (B,h,R,R)
        B = torch.log(H.clamp_min(0) + 1e-4)
        return F.pad(B, (1, 0, 1, 0))                             # class token: no bias

    def forward(self, x, lam=None, U=None):
        Bn, T, W = x.shape
        q, k, v = self.qkv(x).view(Bn, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        if self.heat:
            a = a + self.heat_bias(lam, U)
        a = a.softmax(-1)
        self.last = a.detach()
        return self.o((a @ v).transpose(1, 2).reshape(Bn, T, W))


class TopoHead(nn.Module):
    def __init__(self, d, variant, n_stats=10, n_classes=9, w=64, h=4):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        heat = variant in ("grid_heat", "cell_heat", "cell_heat_shuf", "topoformer")
        self.front = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, w))
        self.n1, self.n2 = nn.LayerNorm(w), nn.LayerNorm(w)
        self.att = BiasedAttention(w, h, heat)
        self.ff = nn.Sequential(nn.Linear(w, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, w))
        self.drop = nn.Dropout(0.1)
        if variant in ("stats_token", "topoformer", "cross_fusion"):
            self.semb = nn.Sequential(nn.Linear(n_stats, w), nn.GELU(), nn.Linear(w, w))
        if variant == "cross_fusion":
            self.cross = nn.MultiheadAttention(w, h, batch_first=True)
            self.nc = nn.LayerNorm(w)
        extra = 2 * n_stats if variant == "stats_feat" else 0
        self.out = nn.Linear(w + extra, n_classes)

    def forward(self, x, stats=None, lam=None, U=None):
        z = self.front(x)
        if self.variant in ("stats_token", "topoformer"):
            z = z + self.semb(stats)
        if self.variant == "cross_fusion":
            s = self.semb(stats)
            z = z + self.cross(self.nc(z), s, s, need_weights=False)[0]
        z = z + self.drop(self.att(self.n1(z), lam, U))
        z = z + self.drop(self.ff(self.n2(z)))
        p = z.mean(1)
        if self.variant == "stats_feat":
            p = torch.cat([p, stats[:, 0], stats[:, 1:].mean(1)], -1)
        return self.out(p)

    def diffusion_times(self):
        return F.softplus(self.att.s).tolist() if self.att.heat else None
