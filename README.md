# Cell-graph topology vs pathology foundation models for colorectal tissue classification

Code, features and results for the study *"Do cell-graph topology descriptors add to pathology foundation models? A leakage-controlled, externally validated study of colorectal tissue classification"*.

## What the study does

1. **LC25000 colon audit.** The 10,000 colon images of LC25000 were generated from 500 source images by augmentation, and the file names do not identify the source. We recover the source groups by SIFT matching with RANSAC verification of candidate pairs (found by k-NN on flip-averaged ViT embeddings), set the match threshold from a cross-class null distribution, and compare the groups with the LC25000-clean prototypes of Batchkala et al. (2024).
2. **Leakage experiment.** Same features and classifiers under random, grouped (ours) and grouped (LC25000-clean) 5-fold splits.
3. **External benchmark.** Train on NCT-CRC-HE-100K (1,500 tiles per class), test once on CRC-VAL-HE-7K. We compare StarDist-based graph statistics, Laplacian spectra and Vietoris–Rips persistent homology (72 descriptors) with frozen ViT-B/16 (ImageNet-21k), Phikon and Phikon-v2 embeddings, alone and fused, plus a colour-only control and learning curves from 10 to 1,500 tiles per class.
4. **Quantum ablation.** An 8-qubit variational classifier (PennyLane, exact simulation) vs parameter-matched classical models on the same inputs, with depolarising noise.

## Main results

| | Balanced accuracy, external (95% CI) |
|---|---|
| Topology descriptors (64) | 0.378 (0.368–0.389) |
| All handcrafted (72) | 0.620 (0.609–0.631) |
| Colour only (36) | 0.733 (0.723–0.744) |
| ViT-B/16 ImageNet | 0.927 (0.921–0.933) |
| Phikon | 0.942 (0.935–0.948) |
| Phikon-v2 | 0.936 (0.930–0.943) |
| Best fusion (Phikon + topology, early) | 0.944 (0.938–0.950) |

On LC25000 colon, 99.8% of test images have a source sibling in training under random splits; removing that leakage lowers handcrafted and colour models by about 5 points, while Phikon and Phikon-v2 stay at 100%.

## Repository layout

```
code/       all scripts (see code/run_all.sh for the order)
features/   handcrafted and colour features, tile lists, nucleus centroids
            (foundation-model embeddings are not stored; regenerate with deep_features.py)
results/    every table the paper reports (CSV/JSON), recovered LC25000 groups
figures/    paper figures (PNG)
```

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash code/download_data.sh     # needs the Kaggle CLI for LC25000
bash code/run_all.sh
```

All scripts run from the repository root. Feature extraction ran on an Apple M4 laptop; the analysis steps ran on a Kaggle notebook (4 CPU cores, one GPU). Phikon and Phikon-v2 are downloaded from Hugging Face (`owkin/phikon`, `owkin/phikon-v2`).

## Data

- LC25000: Borkowski et al., arXiv:1912.12142 (2019).
- NCT-CRC-HE-100K and CRC-VAL-HE-7K: Kather et al., PLoS Med 16:e1002730 (2019); Zenodo 10.5281/zenodo.1214456.
- LC25000-clean: Batchkala et al. (2024), https://github.com/GeorgeBatch/LC25000-clean.

## Licence

Code: MIT. Derived features and results: CC BY 4.0. The underlying datasets keep their own licences.
