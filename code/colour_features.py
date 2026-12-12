"""Colour-only control descriptors (no spatial or nuclear information).

Per tile: mean and standard deviation of R, G, B and of H, S, V, plus a 8-bin histogram of each RGB
channel (normalised) -> 36 features. Used to measure how far a classifier can get on colour alone,
following reports of colour bias in NCT-CRC-HE-100K (Ignatov & Malivenko 2025; Rodrigues et al. 2026).
Usage: python colour_features.py <list.txt> <out.npy>
"""
import sys
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor


def feats(p):
    im = Image.open(p)
    im.draft("RGB", (448, 448))
    im = im.convert("RGB").resize((224, 224), Image.BILINEAR)
    rgb = np.asarray(im).reshape(-1, 3).astype(np.float32)
    hsv = np.asarray(im.convert("HSV")).reshape(-1, 3).astype(np.float32)
    h = [np.histogram(rgb[:, c], bins=8, range=(0, 256))[0] / len(rgb) for c in range(3)]
    return np.concatenate([rgb.mean(0), rgb.std(0), hsv.mean(0), hsv.std(0), *h]).astype(np.float32)


if __name__ == "__main__":
    paths = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with ThreadPoolExecutor(2) as ex:
        X = np.stack(list(ex.map(feats, paths)))
    np.save(sys.argv[2], X)
    print(sys.argv[2], X.shape)
