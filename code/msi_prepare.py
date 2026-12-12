"""Patient-level split of the TCGA colorectal MSI/MSS tile set (Kather et al. 2019, Zenodo 2530835, CC-BY 4.0).

Tiles (224 x 224 px, 0.5 um/px, tumour regions of diagnostic slides) are grouped by TCGA patient barcode.
Patients are split 70/30 into training and test sets, stratified by MSI status, and at most 30 randomly chosen
tiles are kept per patient so that no patient dominates. Paths are written relative to the project root
(data/MSI/<MSIMUT_JPEG|MSS_JPEG>/...).

Usage: python msi_prepare.py <root containing MSIMUT_JPEG and MSS_JPEG> [tiles_per_patient]
"""
import os, re, sys
import numpy as np

root, per = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30
rng = np.random.default_rng(0)
pat = {}
for lab in ("MSIMUT_JPEG", "MSS_JPEG"):
    for f in sorted(os.listdir(os.path.join(root, lab))):
        m = re.search(r"(TCGA-\w\w-\w\w\w\w)", f)
        if m:
            pat.setdefault((m.group(1), lab), []).append(f"data/MSI/{lab}/{f}")
by_lab = {lab: sorted(p for p, l in pat if l == lab) for lab in ("MSIMUT_JPEG", "MSS_JPEG")}
split = {"train": [], "test": []}
for lab, ps in by_lab.items():
    ps = list(rng.permutation(ps))
    k = int(round(0.3 * len(ps)))
    for name, group in (("test", ps[:k]), ("train", ps[k:])):
        for p in group:
            files = pat[(p, lab)]
            split[name] += list(rng.choice(files, min(per, len(files)), replace=False))
os.makedirs("features", exist_ok=True)
for name, files in split.items():
    open(f"features/msi_{name}_paths.txt", "w").write("\n".join(files) + "\n")
    y = np.array(["MSIMUT" in f for f in files])
    pts = {re.search(r"(TCGA-\w\w-\w\w\w\w)", f).group(1) for f in files}
    print(name, len(files), "tiles", len(pts), "patients", "MSI tiles", int(y.sum()), flush=True)
print("patients MSI", len(by_lab["MSIMUT_JPEG"]), "MSS", len(by_lab["MSS_JPEG"]))
