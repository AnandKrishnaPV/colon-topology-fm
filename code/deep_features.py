"""Extract frozen deep-feature embeddings for a list of image paths.

Models
------
vit_in21k : timm ViT-B/16, ImageNet-21k pretrain, ImageNet-1k fine-tune (general-purpose baseline)
phikon    : owkin/phikon, ViT-B/16 iBOT on 40M TCGA tiles (pathology foundation model)
phikon2   : owkin/phikon-v2, ViT-L/16 DINOv2 on PANCAN-XL (pathology foundation model)

All models take 224x224 RGB with ImageNet mean/std. The CLS token is used as embedding.
With --tta, the embedding is averaged over the 4 flip transforms (used for the duplicate audit).

Usage: python deep_features.py <list.txt> <model> <out.npy> [--tta]
"""
import sys
import numpy as np
import torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def read(path):
    im = Image.open(path)
    im.draft("RGB", (448, 448))  # fast JPEG DCT downscale for large tiles; no-op for TIFF
    im = im.convert("RGB").resize((224, 224), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.0
    return (x - MEAN) / STD


def batches(paths, bs=32):
    """Decode images in a thread pool (PIL releases the GIL) and yield stacked batches in order."""
    with ThreadPoolExecutor(8) as ex:
        chunks = [paths[i:i + bs] for i in range(0, len(paths), bs)]
        nxt = ex.map(read, chunks[0]) if chunks else None
        for k in range(len(chunks)):
            cur = list(nxt)
            if k + 1 < len(chunks):
                nxt = ex.map(read, chunks[k + 1])
            yield torch.stack(cur)


def load(name):
    if name == "vit_in21k":
        import timm
        m = timm.create_model("vit_base_patch16_224.augreg_in21k_ft_in1k", pretrained=True, num_classes=0)
        return m, lambda m, x: m(x)
    from transformers import AutoModel
    repo = {"phikon": "owkin/phikon", "phikon2": "owkin/phikon-v2"}[name]
    m = AutoModel.from_pretrained(repo)
    return m, lambda m, x: m(pixel_values=x).last_hidden_state[:, 0, :]


def dihedral(x):
    """Identity, horizontal, vertical and double flip (LC25000 was augmented by flips and small rotations)."""
    return [x, torch.flip(x, dims=(3,)), torch.flip(x, dims=(2,)), torch.flip(x, dims=(2, 3))]


def main():
    lst, name, out = sys.argv[1], sys.argv[2], sys.argv[3]
    tta = "--tta" in sys.argv
    paths = [l.strip() for l in open(lst) if l.strip()]
    torch.set_num_threads(2)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m, fwd = load(name)
    m = m.eval().to(dev)
    feats = []
    with torch.inference_mode():
        for i, x in enumerate(batches(paths)):
            x = x.to(dev)
            if tta:
                f = torch.stack([fwd(m, v) for v in dihedral(x)]).mean(0)
            else:
                f = fwd(m, x)
            feats.append(f.float().cpu().numpy())
            if i % 10 == 0:
                print(f"{name}: {i * 32}/{len(paths)}", flush=True)
    np.save(out, np.concatenate(feats).astype(np.float32))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
