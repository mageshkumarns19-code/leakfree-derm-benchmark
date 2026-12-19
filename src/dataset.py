"""
loader_v3.py  --  Kaggle cell for the CLEAN experiments (Paper B).

REPLACES the old dataset-loader cell (the one that defines manifest / bbox_lookup / find_file /
LesionDataset).  Keep the model cell above it and the loss cell below it.

Needs two things on Kaggle:
  1. your existing dataset  "Fused HAM10000 Multi-Task Dataset"  (images + masks, already attached)
  2. the small file  manifest_v3.csv  (add it as a second input: Add Input -> Upload -> new dataset)

Every one of the 10,015 original HAM10000 images has a class label (metadata), a lesion mask and a
box derived from that mask, so all three tasks are supervised on every image.
Splits are lesion-level (train / validation / test), made by build_manifest_v3.py.
"""
import glob, os, random
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

BASE = "/kaggle/input/datasets/mageshkumarnagappan/fused-ham10000-multi-task-dataset"
if not os.path.isdir(BASE):                                       # fall back to a search
    hits = glob.glob("/kaggle/input/**/full_segmentation/images", recursive=True)
    assert hits, "could not find full_segmentation/images under /kaggle/input"
    BASE = os.path.dirname(os.path.dirname(os.path.dirname(hits[0])))
IMG_DIR = glob.glob(os.path.join(BASE, "**", "full_segmentation", "images"), recursive=True)[0]
MASK_DIR = glob.glob(os.path.join(BASE, "**", "full_segmentation", "masks"), recursive=True)[0]
print("images:", IMG_DIR, "\nmasks :", MASK_DIR)

mf = glob.glob("/kaggle/input/**/manifest_v3.csv", recursive=True)
assert mf, "manifest_v3.csv not found: add it as an input (Add Input -> Upload)"
manifest = pd.read_csv(mf[0])
assert set(manifest.class_label) <= set(CLASS_NAMES), set(manifest.class_label)
print("manifest:", mf[0], len(manifest), "rows")
print(pd.crosstab(manifest.class_label, manifest.split, margins=True))


def _read_mask(image_id):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(MASK_DIR, f"{image_id}_mask{ext}")
        if os.path.exists(p):
            return cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    raise FileNotFoundError(f"mask for {image_id}")


def _box_from_mask(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) < 10:
        return np.zeros(4, np.float32), 0.0
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    h, w = mask.shape
    return np.array([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h], np.float32), 1.0


class LesionDataset(Dataset):
    """df needs columns image_id, class_label.  .df and .augment can be overwritten after creation."""

    def __init__(self, df, base=None, split="train", augment=False):
        self.df = df.reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def _augment(self, img, mask):
        if random.random() < 0.5:
            img, mask = img[:, ::-1], mask[:, ::-1]
        if random.random() < 0.5:
            img, mask = img[::-1], mask[::-1]
        k = random.randint(0, 3)
        img, mask = np.rot90(img, k), np.rot90(mask, k)
        img, mask = np.ascontiguousarray(img), np.ascontiguousarray(mask)
        if random.random() < 0.7:                                   # small affine, same matrix for both
            ang = random.uniform(-20, 20); sc = random.uniform(0.9, 1.1)
            tx, ty = (random.uniform(-0.05, 0.05) * SIZE for _ in range(2))
            M = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), ang, sc); M[:, 2] += (tx, ty)
            img = cv2.warpAffine(img, M, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (SIZE, SIZE), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        if random.random() < 0.8:                                   # colour jitter on the image only
            img = img.astype(np.float32)
            img = img * random.uniform(0.8, 1.2) + random.uniform(-20, 20)
            img = (img - img.mean()) * random.uniform(0.85, 1.15) + img.mean()
            img = np.clip(img * np.array([random.uniform(0.95, 1.05) for _ in range(3)], np.float32), 0, 255).astype(np.uint8)
        return img, mask

    def __getitem__(self, i):
        r = self.df.iloc[i]
        iid = r["image_id"]
        img = cv2.imread(os.path.join(IMG_DIR, iid + ".jpg"))[:, :, ::-1]
        mask = _read_mask(iid)
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        mask = (cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
        if self.augment:
            img, mask = self._augment(img, mask)
        box, det_ok = _box_from_mask(mask)                         # box follows the (augmented) mask
        x = ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(x)),
            "mask": torch.from_numpy(mask.astype(np.float32))[None],
            "box": torch.from_numpy(box),
            "cls_label": torch.tensor(CLASS_TO_IDX[r["class_label"]], dtype=torch.long),
            "cls_valid": torch.tensor(1.0),
            "mask_valid": torch.tensor(1.0),
            "det_valid": torch.tensor(det_ok),
            "image_id": iid,
        }


# quick self-check
_ds = LesionDataset(manifest[manifest.split == "train"].head(8), BASE, augment=True)
_b = _ds[0]
print({k: (tuple(v.shape) if hasattr(v, "shape") else v) for k, v in _b.items()})
print("box:", _b["box"].numpy().round(3), " mask area:", float(_b["mask"].mean()))
