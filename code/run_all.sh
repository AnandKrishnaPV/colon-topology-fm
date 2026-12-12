#!/bin/bash
# Full pipeline, in the order used for the paper. Run from the repository root.
# Feature extraction is slow on a laptop (StarDist: about 2-4 tiles/s with 8 processes);
# the analysis steps were run on a Kaggle notebook (4 CPU cores + 1 GPU).
set -e
mkdir -p features results figures
# tile lists
find data/lc_colon -name "*.jpeg" | sort > features/lc_paths.txt
find data/CRC-VAL-HE-7K -name "*.tif" | sort > features/val_paths.txt
(cd code && python make_nct_subset.py)            # 1,500 tiles per class, seed 0
# nuclei, cell graphs, spectra, persistent homology (StarDist 2D_versatile_he)
python code/graph_features.py features/lc_paths.txt  features/lc_graph  --mpp 0.4 --scale 0.5 --procs 8
python code/graph_features.py features/val_paths.txt features/val_graph --mpp 0.5 --scale 2 --procs 8
python code/graph_features.py features/nct_paths.txt features/nct_graph --mpp 0.5 --scale 2 --procs 8
# colour-only control
for s in lc val nct; do python code/colour_features.py features/${s}_paths.txt features/${s}_colour.npy; done
# frozen foundation-model embeddings
python code/deep_features.py features/lc_paths.txt vit_in21k features/lc_vit_in21k_tta.npy --tta
for m in vit_in21k phikon phikon2; do for s in lc val nct; do
  python code/deep_features.py features/${s}_paths.txt $m features/${s}_$m.npy; done; done
# LC25000 audit and split experiments
python code/lc_audit.py          # SIFT + RANSAC on embedding-kNN candidate pairs
python code/lc_null.py           # cross-class null distribution
python code/lc_regroup.py        # groups at the null-based threshold of 20 inliers
python code/lc_compare.py
python code/lc_experiment.py
python code/lc_finetune.py       # GPU
# external benchmark, learning curves, importance; quantum ablation
python code/nct_benchmark.py
python code/quantum_ablation.py
python code/figures.py
