"""Cell-graph descriptors for H&E tiles: graph statistics, Laplacian spectra, persistent homology.

Pipeline per tile
  1. Nuclei: StarDist 2D_versatile_he (pretrained on H&E, Schmidt et al. 2018 / Weigert et al. 2020).
     Tiles are resampled so that the input is ~0.25 um/px (40x), the scale the model was trained at.
     Each instance gives a centroid plus area/eccentricity/solidity (morphology group).
  2. Graphs on centroids: Delaunay triangulation, Euclidean minimum spanning tree, symmetric k-NN (k=5).
  3. Descriptors
       morph    : nucleus area, eccentricity, solidity and haematoxylin statistics
       graph    : counts, density, edge-length / triangle-area / degree statistics, clustering
       spectral : normalised-Laplacian eigenvalue histogram, algebraic connectivity, spectral
                  entropy, heat-kernel traces of the k-NN graph
       ph       : Vietoris-Rips persistent homology (H0, H1) of the centroid point cloud:
                  persistence totals, maxima, entropies, Betti-1 curve

Coordinates are converted to micrometres with the per-dataset pixel size (--mpp) so that
length features mean the same thing across tile sizes.

Usage: python graph_features.py <list.txt> <out_prefix> --mpp 0.5 --scale 2.0
"""
import os
import sys
import json
import argparse
import numpy as np
from PIL import Image
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse.csgraph import minimum_spanning_tree, connected_components
from scipy.sparse import coo_matrix
from scipy.stats import skew
from ripser import ripser

SPEC_BINS = np.linspace(0, 2, 11)
HEAT_T = [0.5, 1, 2, 5, 10]
BETTI_R = [2, 4, 6, 8, 10, 12, 15, 20]  # micrometres (Rips radius = half the edge length)
K = 5
MAX_PH_POINTS = 400

ARGS = None


MODEL = None


def detect_nuclei(rgb, mpp):
    """StarDist instances -> centroids (um) and per-nucleus morphology."""
    from csbdeep.utils import normalize
    from skimage.measure import regionprops
    from skimage.color import rgb2hed
    x = normalize(rgb, 1, 99.8, axis=(0, 1))
    lab, det = MODEL.predict_instances(x, verbose=False)
    h = rgb2hed(rgb)[..., 0]
    props = regionprops(lab, intensity_image=h)
    if not props:
        return np.zeros((0, 2)), {}
    P = np.array([p.centroid[::-1] for p in props]) * mpp
    morph = {"area": np.array([p.area for p in props]) * mpp * mpp,
             "ecc": np.array([p.eccentricity for p in props]),
             "sol": np.array([p.solidity for p in props]),
             "hint": np.array([p.intensity_mean for p in props])}
    return P, morph


def morph_feats(m):
    f = {}
    for k in ("area", "ecc", "sol", "hint"):
        x = m.get(k, np.zeros(0))
        f[f"nuc_{k}_mean"] = float(x.mean()) if x.size else 0.0
        f[f"nuc_{k}_std"] = float(x.std()) if x.size else 0.0
    return f


def stats(x, prefix):
    x = np.asarray(x, float)
    if x.size == 0:
        return {f"{prefix}_{s}": 0.0 for s in ("mean", "std", "med", "p90", "skew")}
    return {f"{prefix}_mean": x.mean(), f"{prefix}_std": x.std(), f"{prefix}_med": np.median(x),
            f"{prefix}_p90": np.percentile(x, 90), f"{prefix}_skew": float(skew(x)) if x.size > 2 and x.std() > 0 else 0.0}


def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def graph_feats(P, area):
    f = {"n_nuclei": len(P), "density": len(P) / area}
    n = len(P)
    # Delaunay
    if n >= 4:
        try:
            tri = Delaunay(P)
            s = tri.simplices
            e = np.vstack([s[:, [0, 1]], s[:, [1, 2]], s[:, [0, 2]]])
            e = np.unique(np.sort(e, 1), axis=0)
            L = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
            a = P[s]
            A = 0.5 * np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 2, 0] - a[:, 0, 0]) * (a[:, 1, 1] - a[:, 0, 1]))
            deg = np.bincount(e.ravel(), minlength=n)
        except Exception:
            L, A, deg = [], [], []
    else:
        L, A, deg = [], [], []
    f.update(stats(L, "del_edge")); f.update(stats(A, "del_area")); f.update(stats(deg, "del_deg"))
    # MST
    if n >= 2:
        T = cKDTree(P)
        kk = min(n, 11)
        d, j = T.query(P, k=kk)
        rows = np.repeat(np.arange(n), kk - 1)
        G = coo_matrix((d[:, 1:].ravel() + 1e-9, (rows, j[:, 1:].ravel())), shape=(n, n)).tocsr()
        G = G.maximum(G.T)
        M = minimum_spanning_tree(G)
        ml = M.data
        f.update(stats(ml, "mst_edge"))
        f["mst_max"] = float(ml.max()) if ml.size else 0.0
        f["nn1_mean"] = float(d[:, 1].mean())
        f["nn1_cv"] = float(d[:, 1].std() / d[:, 1].mean()) if d[:, 1].mean() > 0 else 0.0
    else:
        f.update(stats([], "mst_edge")); f["mst_max"] = 0.0; f["nn1_mean"] = 0.0; f["nn1_cv"] = 0.0
    return f


def knn_adj(P):
    n = len(P)
    k = min(K, n - 1)
    T = cKDTree(P)
    _, j = T.query(P, k=k + 1)
    A = np.zeros((n, n))
    A[np.repeat(np.arange(n), k), j[:, 1:].ravel()] = 1
    return np.maximum(A, A.T)


def spectral_feats(P):
    f = {}
    n = len(P)
    names = [f"spec_hist{i}" for i in range(10)] + ["spec_l2", "spec_lmax", "spec_gap_mean", "spec_entropy",
                                                    "spec_zero_frac", "knn_clust"] + [f"heat_t{t}" for t in HEAT_T]
    if n < 6:
        return {k: 0.0 for k in names}
    A = knn_adj(P)
    d = A.sum(1)
    Dm = 1 / np.sqrt(d)
    Ln = np.eye(n) - Dm[:, None] * A * Dm[None, :]
    lam = np.clip(np.linalg.eigvalsh(Ln), 0, 2)
    h, _ = np.histogram(lam, SPEC_BINS)
    for i, v in enumerate(h / n):
        f[f"spec_hist{i}"] = float(v)
    nz = lam[lam > 1e-8]
    f["spec_l2"] = float(lam[1])
    f["spec_lmax"] = float(lam[-1])
    f["spec_gap_mean"] = float(np.diff(lam).mean())
    f["spec_entropy"] = entropy(nz)
    f["spec_zero_frac"] = float((lam <= 1e-8).sum() / n)
    tri = np.einsum("ij,jk,ki->i", A, A, A) / 2
    pairs = d * (d - 1) / 2
    f["knn_clust"] = float(np.mean(np.where(pairs > 0, tri / np.maximum(pairs, 1), 0)))
    for t in HEAT_T:
        f[f"heat_t{t}"] = float(np.exp(-t * lam).mean())
    return f


def ph_feats(P):
    names = ["h0_total", "h0_max", "h0_entropy", "h1_count", "h1_total", "h1_max", "h1_mean_life",
             "h1_entropy", "h1_birth_mean", "h1_death_mean"] + [f"betti1_r{r}" for r in BETTI_R]
    n = len(P)
    if n < 4:
        return {k: 0.0 for k in names}
    kw = {"maxdim": 1}
    if n > MAX_PH_POINTS:
        kw["n_perm"] = MAX_PH_POINTS  # greedy furthest-point subsample (ripser)
    dg = ripser(P, **kw)["dgms"]
    h0 = dg[0][np.isfinite(dg[0][:, 1])]
    l0 = h0[:, 1] - h0[:, 0]
    h1 = dg[1]
    l1 = h1[:, 1] - h1[:, 0] if len(h1) else np.zeros(0)
    f = {"h0_total": float(l0.sum()), "h0_max": float(l0.max()) if l0.size else 0.0, "h0_entropy": entropy(l0),
         "h1_count": float(len(h1)), "h1_total": float(l1.sum()), "h1_max": float(l1.max()) if l1.size else 0.0,
         "h1_mean_life": float(l1.mean()) if l1.size else 0.0, "h1_entropy": entropy(l1),
         "h1_birth_mean": float(h1[:, 0].mean()) if len(h1) else 0.0,
         "h1_death_mean": float(h1[:, 1].mean()) if len(h1) else 0.0}
    for r in BETTI_R:
        f[f"betti1_r{r}"] = float(((h1[:, 0] <= 2 * r / 2) & (h1[:, 1] > 2 * r / 2)).sum()) if len(h1) else 0.0
    return f


def process(path):
    try:
        im = Image.open(path).convert("RGB")
        w = int(round(im.width * ARGS.scale))
        if w != im.width:
            im = im.resize((w, w), Image.BICUBIC)
        rgb = np.asarray(im)
        mpp = ARGS.mpp / ARGS.scale  # micrometres per pixel of the resampled tile
        P, morph = detect_nuclei(rgb, mpp)
        area = (rgb.shape[0] * mpp) * (rgb.shape[1] * mpp) / 1e4  # in units of (100 um)^2
        f = morph_feats(morph)
        f.update(graph_feats(P, area))
        f.update(spectral_feats(P))
        f.update(ph_feats(P))
        return f, None, P.astype(np.float32)
    except Exception as ex:  # keep row alignment; report
        return None, f"{path}: {ex}", np.zeros((0, 2), np.float32)


def worker(paths, start, end, log):
    """Process tiles [start, end) sequentially, appending one JSON line per tile.

    A StarDist polygon-NMS failure can abort the process from C++ (uncaught ClipperLib exception).
    Writing a 'begin' marker before each tile lets the driver identify the tile that crashed,
    record it as failed and restart after it.
    """
    with open(log, "a") as fh:
        for i in range(start, end):
            fh.write(json.dumps({"begin": i}) + "\n"); fh.flush()
            f, e, P = process(paths[i])
            fh.write(json.dumps({"i": i, "f": f, "e": e, "P": np.round(P, 2).tolist()}) + "\n"); fh.flush()


def scan(log):
    done, begun = {}, set()
    if os.path.exists(log):
        for line in open(log):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "begin" in r:
                begun.add(r["begin"])
            else:
                done[r["i"]] = r
    return done, begun


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("lst"); ap.add_argument("out")
    ap.add_argument("--mpp", type=float, required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--worker", nargs=3, type=int, metavar=("START", "END", "ID"))
    ARGS = ap.parse_args()
    paths = [l.strip() for l in open(ARGS.lst) if l.strip()]
    if ARGS.worker:
        s, e, wid = ARGS.worker
        _init(ARGS)
        worker(paths, s, e, f"{ARGS.out}_part{wid}.jsonl")
        return

    import subprocess
    import time
    n = len(paths)
    bounds = np.linspace(0, n, ARGS.procs + 1).astype(int)
    parts = [(bounds[k], bounds[k + 1], k) for k in range(ARGS.procs)]
    failed = {}
    procs = {}

    def launch(k):
        s, e, wid = parts[k]
        done, begun = scan(f"{ARGS.out}_part{wid}.jsonl")
        nxt = s
        while nxt < e and (nxt in done or nxt in failed):
            nxt += 1
        if nxt >= e:
            return None
        cmd = [sys.executable, __file__, ARGS.lst, ARGS.out, "--mpp", str(ARGS.mpp), "--scale", str(ARGS.scale),
               "--worker", str(nxt), str(e), str(wid)]
        env = dict(os.environ, OMP_NUM_THREADS="1", TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="1",
                   TF_CPP_MIN_LOG_LEVEL="3")
        return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=open(f"{ARGS.out}_part{wid}.err", "a"), env=env)

    for k in range(len(parts)):
        procs[k] = launch(k)
    last = 0
    while any(p is not None for p in procs.values()):
        time.sleep(5)
        for k, p in list(procs.items()):
            if p is None or p.poll() is None:
                continue
            s, e, wid = parts[k]
            done, begun = scan(f"{ARGS.out}_part{wid}.jsonl")
            if p.returncode != 0:
                crashed = sorted(b for b in begun if b not in done and b not in failed)
                for b in crashed[:1]:
                    failed[b] = f"{paths[b]}: worker aborted (exit {p.returncode})"
                    print("tile failed:", failed[b], flush=True)
            procs[k] = launch(k)
        tot = sum(len(scan(f"{ARGS.out}_part{w}.jsonl")[0]) for _, _, w in parts)
        if tot - last >= 1000:
            print(f"{tot}/{n}", flush=True)
            last = tot

    rows, cents, errs = [None] * n, [np.zeros((0, 2), np.float32)] * n, []
    for _, _, w in parts:
        done, _ = scan(f"{ARGS.out}_part{w}.jsonl")
        for i, r in done.items():
            rows[i] = r["f"]
            cents[i] = np.array(r["P"], np.float32).reshape(-1, 2)
            if r["e"]:
                errs.append(r["e"])
    errs += list(failed.values())
    names = list(next(r for r in rows if r is not None).keys())
    X = np.array([[r[k] for k in names] if r is not None else [np.nan] * len(names) for r in rows], np.float32)
    np.save(ARGS.out + ".npy", X)
    np.savez_compressed(ARGS.out + "_centroids.npz", *cents)
    json.dump({"names": names, "errors": errs, "n_failed": int(np.isnan(X[:, 0]).sum()), "mpp": ARGS.mpp,
               "scale": ARGS.scale}, open(ARGS.out + ".json", "w"), indent=1)
    print("done", X.shape, "failed tiles", int(np.isnan(X[:, 0]).sum()), flush=True)


def _init(a):
    global ARGS, MODEL
    ARGS = a
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    from stardist.models import StarDist2D
    MODEL = StarDist2D.from_pretrained("2D_versatile_he")


if __name__ == "__main__":
    main()
