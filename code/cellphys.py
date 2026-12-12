"""Cell-physics priors for TopoFormer, computed from StarDist nucleus centroids (micrometres).

The tile is divided into the same G x G grid of regions as the pooled foundation-model tokens.
For every tile this script stores

  cell graph Laplacian (regions): A_ij = sum over Delaunay edges (u, v) with u in region i, v in region j
      of exp(-d_uv^2 / (2 s^2)), edges longer than `cut` um dropped; self-loops from edges inside a region;
      a small grid coupling eps keeps the region graph connected. L = I - D^-1/2 A D^-1/2 is stored as its
      eigendecomposition so that the heat kernel exp(-t L) = U diag(exp(-t lam)) U^T is cheap and
      differentiable in the diffusion time t.
  packing-order statistics per region and for the whole tile (class token):
      log nucleus density, mean nearest-neighbour distance, coefficient of variation of NN distances,
      pair correlation g(r) in four shells (0-6, 6-12, 12-18, 18-30 um; edge-corrected by Monte Carlo),
      mean hexatic order |psi_6| from Delaunay neighbours, coefficient of variation of Delaunay edge length.

Usage: python cellphys.py <centroids.npz> <tile_um> <out.npz> [--grid 4]
"""
import sys
import numpy as np
from scipy.spatial import Delaunay, cKDTree

CUT, SIG, EPS = 30.0, 10.0, 1e-3
SHELLS = np.array([0, 6, 12, 18, 30.0])
NSTAT = 10


def grid_adjacency(G):
    A = np.zeros((G * G, G * G))
    for r in range(G):
        for c in range(G):
            i = r * G + c
            for dr, dc in ((0, 1), (1, 0)):
                if r + dr < G and c + dc < G:
                    j = (r + dr) * G + c + dc
                    A[i, j] = A[j, i] = 1
    return A


def laplacian_eig(A):
    A = A + np.eye(len(A)) * 1e-6
    d = A.sum(1)
    Dm = 1 / np.sqrt(d)
    L = np.eye(len(A)) - Dm[:, None] * A * Dm[None]
    lam, U = np.linalg.eigh((L + L.T) / 2)
    return lam.clip(0), U


def shell_area(P, rad, S, n_mc=64, rng=None):
    """Mean area of the annulus around each point that falls inside the S x S tile (edge correction)."""
    th = rng.uniform(0, 2 * np.pi, n_mc)
    out = []
    for r0, r1 in zip(rad[:-1], rad[1:]):
        rr = np.sqrt(rng.uniform(r0 ** 2, r1 ** 2, n_mc))
        q = P[:, None, :] + np.stack([rr * np.cos(th), rr * np.sin(th)], -1)[None]
        inside = ((q >= 0) & (q <= S)).all(-1).mean(1)
        out.append(inside * np.pi * (r1 ** 2 - r0 ** 2))
    return np.stack(out, 1)  # (n, shells)


def packing_stats(P, sel, S, tri_nb, tree, dens, area_sel, rng):
    """Statistics of the nuclei with index set `sel` (neighbours may be anywhere in the tile)."""
    f = np.zeros(NSTAT)
    f[0] = np.log1p(len(sel) / area_sel * 1e4)  # nuclei per (100 um)^2
    if len(sel) == 0 or len(P) < 2:
        return f
    d, _ = tree.query(P[sel], k=2)
    nn = d[:, 1]
    f[1], f[2] = nn.mean() / 10, nn.std() / (nn.mean() + 1e-9)
    if dens > 0:
        cnt = np.stack([np.array([len(tree.query_ball_point(p, r1)) - len(tree.query_ball_point(p, r0)) if r0 > 0
                                  else len(tree.query_ball_point(p, r1)) - 1 for p in P[sel]])
                        for r0, r1 in zip(SHELLS[:-1], SHELLS[1:])], 1)
        ar = shell_area(P[sel], SHELLS, S, rng=rng)
        f[3:7] = np.log1p((cnt / np.maximum(ar * dens, 1e-9)).mean(0))
    psi, el = [], []
    for i in sel:
        nb = tri_nb[i]
        if len(nb):
            v = P[nb] - P[i]
            psi.append(abs(np.exp(6j * np.arctan2(v[:, 1], v[:, 0])).mean()))
            el.extend(np.hypot(v[:, 0], v[:, 1]))
    if psi:
        f[7] = np.mean(psi)
        el = np.array(el)
        f[8] = el.std() / (el.mean() + 1e-9)
    f[9] = 1.0
    return f


def tile(P, S, G, rng):
    R = G * G
    A = EPS * grid_adjacency(G)
    stats = np.zeros((R + 1, NSTAT))
    n = len(P)
    reg = (np.clip((P[:, 1] // (S / G)), 0, G - 1) * G + np.clip(P[:, 0] // (S / G), 0, G - 1)).astype(int) if n else np.zeros(0, int)
    tri_nb = [[] for _ in range(n)]
    if n >= 3:
        try:
            tri = Delaunay(P)
            ip, ix = tri.vertex_neighbor_vertices
            tri_nb = [ix[ip[i]:ip[i + 1]] for i in range(n)]
            for i in range(n):
                for j in tri_nb[i]:
                    if j > i:
                        d = np.hypot(*(P[i] - P[j]))
                        if d <= CUT:
                            w = np.exp(-d * d / (2 * SIG * SIG))
                            A[reg[i], reg[j]] += w
                            if reg[i] != reg[j]:
                                A[reg[j], reg[i]] += w
        except Exception:
            pass
    lam, U = laplacian_eig(A)
    tree = cKDTree(P) if n else None
    dens = n / (S * S)
    if n:
        stats[0] = packing_stats(P, np.arange(n), S, tri_nb, tree, dens, S * S, rng)
        for r in range(R):
            stats[r + 1] = packing_stats(P, np.where(reg == r)[0], S, tri_nb, tree, dens, (S / G) ** 2, rng)
    return lam, U, stats


def main():
    src, S, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    G = int(sys.argv[sys.argv.index("--grid") + 1]) if "--grid" in sys.argv else 4
    z = np.load(src)
    keys = sorted(z.files, key=lambda k: int(k.split("_")[1]))
    rng = np.random.default_rng(0)
    lam, U, st = [], [], []
    for i, k in enumerate(keys):
        a, b, c = tile(np.asarray(z[k], float).reshape(-1, 2), S, G, rng)
        lam.append(a); U.append(b); st.append(c)
        if i % 2000 == 0:
            print(i, len(keys), flush=True)
    glam, gU = laplacian_eig(grid_adjacency(G))
    np.savez_compressed(out, lam=np.array(lam, np.float32), U=np.array(U, np.float32), stats=np.array(st, np.float32),
                        grid_lam=glam.astype(np.float32), grid_U=gU.astype(np.float32), tile_um=S, grid=G)
    print("saved", out, np.array(st).shape)


if __name__ == "__main__":
    main()
