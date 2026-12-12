"""Experiment 1c: end-to-end fine-tuning of an ImageNet ResNet-18 on LC25000 colon, random vs grouped split.

One 80/20 split per protocol and seed (seeds 0,1,2), 4 epochs, AdamW lr 3e-4, batch 64, 224 px,
random flips + 90-degree rotations as training augmentation. Reports test accuracy and AUC.
"""
import sys
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, accuracy_score

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
g = pd.read_csv("results/lc_groups.csv")
paths, y, grp = g.path.tolist(), g.label.values, g.group.values

print("caching images at 224 px", flush=True)
def rd(p):
    return np.asarray(Image.open(p).convert("RGB").resize((224, 224), Image.BICUBIC))
with ThreadPoolExecutor(8) as ex:
    IM = np.stack(list(ex.map(rd, paths)))  # 10000 x 224 x 224 x 3 uint8 (~1.5 GB)


def batch(idx, aug, rng):
    x = torch.from_numpy(IM[idx]).permute(0, 3, 1, 2).float() / 255
    if aug:
        if rng.random() < 0.5: x = torch.flip(x, (3,))
        if rng.random() < 0.5: x = torch.flip(x, (2,))
        x = torch.rot90(x, int(rng.integers(4)), (2, 3))
    return ((x - MEAN) / STD).to(dev)


rows = []
for seed in range(3):
    for proto in ("random", "grouped"):
        if proto == "random":
            tr, te = next(StratifiedKFold(5, shuffle=True, random_state=seed).split(paths, y))
        else:
            tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(paths, y, grp))
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
        m.fc = torch.nn.Linear(512, 2)
        m = m.to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
        yt = torch.tensor(y)
        for ep in range(4):
            m.train()
            perm = rng.permutation(tr)
            for i in range(0, len(perm), 64):
                b = perm[i:i + 64]
                loss = torch.nn.functional.cross_entropy(m(batch(b, True, rng)), yt[b].to(dev))
                opt.zero_grad(); loss.backward(); opt.step()
            print(proto, seed, "epoch", ep, float(loss), flush=True)
        m.eval(); ps = []
        with torch.no_grad():
            for i in range(0, len(te), 128):
                ps.append(torch.softmax(m(batch(te[i:i + 128], False, rng)), 1)[:, 1].cpu().numpy())
        p = np.concatenate(ps)
        rows.append({"protocol": proto, "seed": seed, "acc": accuracy_score(y[te], p > 0.5), "auc": roc_auc_score(y[te], p),
                     "n_test": len(te), "test_group_in_train": float(np.isin(grp[te], grp[tr]).mean())})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("results/lc_finetune.csv", index=False)
