"""Cross-class null distribution of RANSAC inliers (adenocarcinoma vs benign pairs cannot share a source image).
Needs the SIFT cache written by lc_audit.py. Writes results/lc_null_hard.npy and results/lc_null_random.npy."""
import sys, pickle, numpy as np
sys.path.insert(0, "code")
import lc_audit as A
A.KPTS, A.DESC, _ = pickle.load(open("features/lc_sift_cache.pkl", "rb"))
paths = [l.strip() for l in open("features/lc_paths.txt")]
y = np.array([1 if "/colon_aca/" in p else 0 for p in paths])
E = np.load("features/lc_vit_in21k_tta.npy"); E /= np.linalg.norm(E, axis=1, keepdims=True)
rng = np.random.default_rng(0)
a0, a1 = np.where(y == 0)[0], np.where(y == 1)[0]
# hardest negatives: nearest cross-class neighbour by embedding, plus random cross-class pairs
S = E[a1] @ E[a0].T
hard = [(a1[i], a0[j]) for i, j in enumerate(S.argmax(1))]
hard = [hard[k] for k in rng.choice(len(hard), 1500, replace=False)]
rand = list(zip(rng.choice(a1, 1500), rng.choice(a0, 1500)))
for name, P in (("hard", hard), ("random", rand)):
    v = np.array([A.inliers(int(a), int(b)) for a, b in P])
    print(name, "n", len(v), "pcts 50/99/99.9/max", np.percentile(v, [50, 99, 99.9]).round(1), v.max(), flush=True)
    np.save(f"results/lc_null_{name}.npy", v)
