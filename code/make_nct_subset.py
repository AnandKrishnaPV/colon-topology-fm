"""Stratified random subset of NCT-CRC-HE-100K: 1,500 tiles per class, seed 0."""
import glob, os
import numpy as np
from common import CLASSES
rng = np.random.default_rng(0)
root = os.path.abspath("../data/NCT-CRC-HE-100K")
out = []
for c in CLASSES:
    f = sorted(glob.glob(f"{root}/{c}/*.tif"))
    print(c, len(f))
    out += sorted(rng.choice(f, 1500, replace=False).tolist())
open("../features/nct_paths.txt", "w").write("\n".join(out) + "\n")
print("subset", len(out))
