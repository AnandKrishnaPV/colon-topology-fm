"""Patch-token features from frozen pathology foundation models, for the transformer heads.

For each tile: the class token plus the patch-token grid average-pooled to 4 x 4, i.e. 17 tokens.
  phikon   : owkin/phikon, ViT-B/16, 14 x 14 patches, 768-d, ImageNet mean/std
  midnight : kaiko-ai/midnight (Midnight-12k), ViT-g/14, 16 x 16 patches, 1,536-d, mean = std = 0.5
Stored as float16 arrays of shape (n_tiles, 17, d).

Usage: python tokens.py <list.txt> <model> <out.npy>
"""
import sys
import numpy as np
import torch
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

CFG = {"phikon": ("owkin/phikon", (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
       "midnight": ("kaiko-ai/midnight", (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))}


def main():
    lst, name, out = sys.argv[1:4]
    repo, mean, std = CFG[name]
    mean, std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
    paths = [l.strip() for l in open(lst) if l.strip()]

    def read(p):
        im = Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC)
        return (torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255 - mean) / std

    from transformers import AutoModel
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = AutoModel.from_pretrained(repo).eval().to(dev)
    if dev.type == "cuda":
        m = m.half()
    feats, bs = [], 64
    with ThreadPoolExecutor(4) as ex, torch.inference_mode():
        for i in range(0, len(paths), bs):
            x = torch.stack(list(ex.map(read, paths[i:i + bs]))).to(dev)
            h = m(pixel_values=x.half() if dev.type == "cuda" else x).last_hidden_state
            cls, pt = h[:, :1], h[:, 1:]
            g = int(round(pt.shape[1] ** 0.5))
            pt = pt[:, -g * g:].reshape(len(x), g, g, -1).permute(0, 3, 1, 2)
            pooled = torch.nn.functional.adaptive_avg_pool2d(pt.float(), 4).flatten(2).transpose(1, 2)
            feats.append(torch.cat([cls.float(), pooled], 1).half().cpu().numpy())
            if i % (bs * 20) == 0:
                print(name, i, len(paths), flush=True)
    np.save(out, np.concatenate(feats))
    print("saved", out, np.concatenate(feats).shape, flush=True)


if __name__ == "__main__":
    main()
