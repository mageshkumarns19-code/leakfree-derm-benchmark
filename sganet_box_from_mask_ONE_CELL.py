"""
Unified multi-task architecture for skin lesion segmentation, classification,
and detection (MGA-Net: Mask-Guided Attention Network).

Architecture:
  Input image
    -> Shared EfficientNet-B3 encoder (multi-scale features)
    -> Segmentation decoder (U-Net style + attention gates) -> pixel mask
    -> Mask-guided cross-task attention fusion (combines mask + encoder skip features)
    -> Classification head (7-class softmax)
    -> Detection head (anchor-free: objectness + box regression)

Designed to run under partial supervision: a given sample may have only a
class label, only a mask, or all three annotation types. The loss function
(in a separate file) masks out unavailable heads per-sample.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ---------------------------------------------------------------------------
# Attention building blocks
# ---------------------------------------------------------------------------

class AttentionGate(nn.Module):
    """Additive attention gate for U-Net skip connections (Oktay et al. style)."""

    def __init__(self, gate_channels, skip_channels, inter_channels):
        super().__init__()
        self.W_gate = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=True),
            nn.BatchNorm2d(inter_channels),
        )
        self.W_skip = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=True),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip):
        g = self.W_gate(gate)
        s = self.W_skip(skip)
        if g.shape[2:] != s.shape[2:]:
            g = F.interpolate(g, size=s.shape[2:], mode="bilinear", align_corners=False)
        attn = self.relu(g + s)
        attn = self.psi(attn)
        return skip * attn


class CBAM(nn.Module):
    """Convolutional Block Attention Module: channel + spatial attention."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        channel_attn = torch.sigmoid(self.channel_mlp(avg_pool) + self.channel_mlp(max_pool))
        x = x * channel_attn

        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attn = torch.sigmoid(self.spatial_conv(torch.cat([avg_out, max_out], dim=1)))
        x = x * spatial_attn
        return x


class MaskGuidedAttention(nn.Module):
    """
    Fuses the segmentation mask (single channel, soft probability map) with
    the encoder's deepest feature map, then applies CBAM refinement.
    This is the core novel component: it lets classification/detection
    attend to the region the model itself believes is the lesion.
    """

    def __init__(self, feature_channels):
        super().__init__()
        self.mask_proj = nn.Conv2d(1, feature_channels, kernel_size=1)
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(feature_channels * 2, feature_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(feature_channels),
            nn.ReLU(inplace=True),
        )
        self.cbam = CBAM(feature_channels)

    def forward(self, encoder_features, mask_logits):
        mask_prob = torch.sigmoid(mask_logits)
        mask_resized = F.interpolate(
            mask_prob, size=encoder_features.shape[2:], mode="bilinear", align_corners=False
        )
        mask_feat = self.mask_proj(mask_resized)
        fused = torch.cat([encoder_features, mask_feat], dim=1)
        fused = self.fuse_conv(fused)
        fused = self.cbam(fused)
        return fused


# ---------------------------------------------------------------------------
# Segmentation decoder (U-Net style with attention gates)
# ---------------------------------------------------------------------------

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.attn_gate = AttentionGate(in_channels, skip_channels, out_channels // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        skip_attended = self.attn_gate(x, skip)
        x = torch.cat([x, skip_attended], dim=1)
        return self.conv(x)


class SegmentationDecoder(nn.Module):
    def __init__(self, encoder_channels):
        # encoder_channels: list of channel counts from shallow -> deep,
        # e.g. for EfficientNet-B3 via timm features_only: [24, 32, 48, 136, 384]
        super().__init__()
        c = encoder_channels
        self.block4 = DecoderBlock(c[4], c[3], 256)
        self.block3 = DecoderBlock(256, c[2], 128)
        self.block2 = DecoderBlock(128, c[1], 64)
        self.block1 = DecoderBlock(64, c[0], 32)
        self.final_conv = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, features):
        # features: [f0, f1, f2, f3, f4] shallow -> deep
        f0, f1, f2, f3, f4 = features
        x = self.block4(f4, f3)
        x = self.block3(x, f2)
        x = self.block2(x, f1)
        x = self.block1(x, f0)
        mask_logits = self.final_conv(x)
        mask_logits = F.interpolate(mask_logits, scale_factor=2, mode="bilinear", align_corners=False)
        return mask_logits, x  # return decoder features too, for potential reuse


# ---------------------------------------------------------------------------
# Classification and detection heads
# ---------------------------------------------------------------------------

class ClassificationHead(nn.Module):
    def __init__(self, in_channels, num_classes=7, dropout=0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_channels, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.pool(x)
        return self.classifier(x)


class DetectionHead(nn.Module):
    """
    Anchor-free detection head: predicts, per spatial cell, an objectness
    score and a 4-value box (center offset x, y, width, height), all
    normalized 0-1. Since HAM10000-derived images contain exactly one
    lesion, this is framed as localization rather than multi-object
    detection -- the head predicts a single best box via the highest
    -objectness cell.
    """

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.objectness = nn.Conv2d(128, 1, kernel_size=1)
        self.box_reg = nn.Conv2d(128, 4, kernel_size=1)  # x_center, y_center, w, h

    def forward(self, x):
        feat = self.conv(x)
        obj_logits = self.objectness(feat)          # (B, 1, H, W)
        box_pred = torch.sigmoid(self.box_reg(feat))  # (B, 4, H, W), normalized 0-1
        return obj_logits, box_pred


# ---------------------------------------------------------------------------
# Full unified model
# ---------------------------------------------------------------------------

class MGANet(nn.Module):
    """
    Mask-Guided Attention Network for unified skin lesion segmentation,
    classification, and detection.
    """

    def __init__(self, num_classes=7, encoder_name="efficientnet_b3", pretrained=True,
                 mask_guidance=True):
        super().__init__()
        # mask_guidance=False is the "w/o mask-guided attention" ablation:
        # the heads read the raw encoder features instead of the mask-fused ones.
        self.mask_guidance = mask_guidance

        self.encoder = timm.create_model(
            encoder_name, pretrained=pretrained, features_only=True
        )
        encoder_channels = self.encoder.feature_info.channels()  # e.g. [24,32,48,136,384]

        self.seg_decoder = SegmentationDecoder(encoder_channels)
        self.mask_attention = MaskGuidedAttention(encoder_channels[-1])
        self.cls_head = ClassificationHead(encoder_channels[-1], num_classes=num_classes)
        self.det_head = DetectionHead(encoder_channels[-1])

    def forward(self, x):
        features = self.encoder(x)              # list shallow -> deep
        deepest = features[-1]

        mask_logits, _ = self.seg_decoder(features)

        if self.mask_guidance:
            fused = self.mask_attention(deepest, mask_logits)
        else:
            fused = deepest

        cls_logits = self.cls_head(fused)
        obj_logits, box_pred = self.det_head(fused)

        return {
            "mask_logits": mask_logits,     # (B, 1, H, W) - segmentation
            "cls_logits": cls_logits,       # (B, num_classes) - classification
            "obj_logits": obj_logits,       # (B, 1, h, w) - detection objectness
            "box_pred": box_pred,           # (B, 4, h, w) - detection box regression
        }




import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert device.type == "cuda", "GPU is OFF - Settings > Accelerator > GPU T4 x2, then run again"
print("device:", device)
assert device.type == "cuda", "GPU is OFF: set Settings -> Accelerator -> GPU T4 x2"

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


import os, glob, json, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, balanced_accuracy_score, cohen_kappa_score)

N_FOLDS, SEED, BATCH_SIZE = 5, 42, 32
DEVICE = device
OUT_DIR = "/kaggle/working/sganet_box_from_mask"; os.makedirs(OUT_DIR, exist_ok=True)

ck = sorted(glob.glob("/kaggle/input/**/run_baseline_sganet_mtl/fold*_best.pth", recursive=True))
assert len(ck) == N_FOLDS, f"expected 5 checkpoints, found {ck}"
CKPTS = {int(os.path.basename(p)[4]): p for p in ck}
print("checkpoints:", CKPTS)


# ----------------------------------------------------------------- metrics (same as train_cv_v2)
def ece_score(probs, labels, n_bins=15):
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, labels):
    lg = torch.tensor(logits, dtype=torch.float32); lb = torch.tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(lg / log_t.exp(), lb); loss.backward(); return loss
    opt.step(closure); return float(log_t.exp().item())


def cls_metrics(pred, true, probs=None):
    out = {"cls_accuracy": accuracy_score(true, pred),
           "cls_precision_macro": precision_score(true, pred, average="macro", zero_division=0),
           "cls_recall_macro": recall_score(true, pred, average="macro", zero_division=0),
           "cls_f1_macro": f1_score(true, pred, average="macro", zero_division=0),
           "cls_mcc": matthews_corrcoef(true, pred), "cls_balanced_acc": balanced_accuracy_score(true, pred),
           "cls_kappa": cohen_kappa_score(true, pred)}
    if probs is not None: out["cls_ece"] = ece_score(probs, true)
    return out


def seg_metrics(prob, true):
    p = (prob > 0.5).astype(np.float32); t = true.astype(np.float32); ax = (1, 2, 3)
    inter = (p * t).sum(ax); ps, ts = p.sum(ax), t.sum(ax)
    tn = np.prod(t.shape[1:]) - ps - ts + inter
    return {"seg_dice": float(((2*inter+1e-6)/(ps+ts+1e-6)).mean()), "seg_iou": float(((inter+1e-6)/(ps+ts-inter+1e-6)).mean()),
            "seg_pixel_acc": float((p == t).mean(ax).mean()), "seg_sensitivity": float(((inter+1e-6)/(ts+1e-6)).mean()),
            "seg_specificity": float(((tn+1e-6)/(tn+(ps-inter)+1e-6)).mean())}


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    inter = max(0, min(ax2, bx2)-max(ax1, bx1)) * max(0, min(ay2, by2)-max(ay1, by1))
    return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter + 1e-6)


def det_metrics(pred, true):
    ious = np.array([box_iou(p, t) for p, t in zip(pred, true)]); hit = (ious >= 0.5).astype(float)
    p = r = hit.mean(); ce = np.sqrt((pred[:, 0]-true[:, 0])**2 + (pred[:, 1]-true[:, 1])**2)
    return {"det_mAP50": float(hit.mean()), "det_avg_iou": float(ious.mean()), "det_precision": float(p), "det_recall": float(r),
            "det_f1": float(2*p*r/(p+r+1e-6)), "det_f2": float(5*p*r/(4*p+r+1e-6)), "det_center_error": float(ce.mean())}


# ----------------------------------------------------------------- inference in FP32
@torch.no_grad()
def infer(model, loader, want_feat=False):
    model.eval(); feats = []
    h = None
    if want_feat:
        h = model.mask_attention.register_forward_hook(
            lambda m, i, o: feats.append(F.adaptive_avg_pool2d(o, 1).flatten(1).cpu().numpy()))
    R = {k: [] for k in ["logit", "label", "mask", "mtrue", "box", "btrue", "bvalid", "id"]}
    for b in loader:
        x = b["image"].to(DEVICE)
        out = model(x)                                            # plain fp32, no autocast
        obj = out["obj_logits"]; B, _, G, _ = obj.shape
        idx = obj.reshape(B, -1).argmax(1); r, c = idx // G, idx % G
        R["box"].append(torch.stack([out["box_pred"][i, :, r[i], c[i]] for i in range(B)]).cpu().numpy())
        R["logit"].append(out["cls_logits"].cpu().numpy()); R["label"].append(b["cls_label"].numpy())
        R["mask"].append(torch.sigmoid(out["mask_logits"]).cpu().numpy().astype(np.float16))
        R["mtrue"].append((b["mask"].numpy() > 0.5).astype(np.uint8))
        R["btrue"].append(b["box"].numpy()); R["bvalid"].append(b["det_valid"].numpy()); R["id"].extend(list(b["image_id"]))
    if h: h.remove()
    R = {k: (np.concatenate(v) if k != "id" else np.array(v)) for k, v in R.items()}
    R["feat"] = np.concatenate(feats) if feats else None
    n_bad = int((~np.isfinite(R["logit"]).all(1)).sum() + (~np.isfinite(R["box"]).all(1)).sum())
    print(f"    non-finite predictions: {n_bad}")
    return R


def full_metrics(R, T=1.0):
    pr = torch.softmax(torch.tensor(R["logit"] / T), 1).numpy()
    res = cls_metrics(pr.argmax(1), R["label"], pr)
    res.update(seg_metrics(R["mask"].astype(np.float32), R["mtrue"]))
    v = R["bvalid"].astype(bool); res.update(det_metrics(R["box"][v], R["btrue"][v]))
    return res



# ================= SGA-Net boxes taken from its own predicted mask (no retraining) =================
PRETRAINED = False
class SGACrossAttentionFusion(torch.nn.Module):
    """Bidirectional cross-attention between EfficientNet-B4 and Swin-T maps (SGA-Net, unchanged)."""
    def __init__(self, cnn_dim, trans_dim, d_model=512, n_heads=8):
        super().__init__()
        nn_ = torch.nn
        self.proj_cnn = nn_.Linear(cnn_dim, d_model); self.proj_trans = nn_.Linear(trans_dim, d_model)
        self.cnn_to_trans_attn = nn_.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.trans_to_cnn_attn = nn_.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn_.LayerNorm(d_model); self.norm2 = nn_.LayerNorm(d_model); self.d_model = d_model
    def forward(self, cnn_feat, trans_feat):
        b, c, h, w = cnn_feat.shape
        ct = self.proj_cnn(cnn_feat.flatten(2).transpose(1, 2)); tt = self.proj_trans(trans_feat.flatten(1, 2))
        ca, _ = self.cnn_to_trans_attn(query=ct, key=tt, value=tt); ca = self.norm1(ct + ca)
        ta, _ = self.trans_to_cnn_attn(query=tt, key=ct, value=ct); ta = self.norm2(tt + ta)
        return torch.cat([ca, ta], dim=-1).transpose(1, 2).reshape(b, 2 * self.d_model, h, w)


class SGANetWrap(torch.nn.Module):
    """SGA-Net (previous model of the authors), heads as in the original notebook; mask 56x56 upsampled to 224."""
    def __init__(self, d_model=512):
        super().__init__()
        nn_ = torch.nn
        self.cnn_backbone = timm.create_model("efficientnet_b4", pretrained=PRETRAINED, features_only=True, out_indices=(4,))
        self.trans_backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=PRETRAINED,
                                                features_only=True, out_indices=(3,))
        cd = self.cnn_backbone.feature_info.channels()[-1]; td = self.trans_backbone.feature_info.channels()[-1]
        self.fusion = SGACrossAttentionFusion(cd, td, d_model); fc = 2 * d_model
        self.pool = nn_.AdaptiveAvgPool2d((1, 1))
        self.cls_head = nn_.Sequential(nn_.Linear(fc, 256), nn_.ReLU(inplace=True), nn_.Dropout(0.3), nn_.Linear(256, 7))
        self.det_head = nn_.Sequential(nn_.Linear(fc, 128), nn_.ReLU(inplace=True), nn_.Linear(128, 4), nn_.Sigmoid())
        self.seg_head = nn_.Sequential(nn_.ConvTranspose2d(fc, 128, 4, stride=2, padding=1), nn_.ReLU(inplace=True),
                                       nn_.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn_.ReLU(inplace=True),
                                       nn_.ConvTranspose2d(64, 1, 4, stride=2, padding=1))
    def forward(self, x):
        cf = self.cnn_backbone(x)[0]; tf = self.trans_backbone(x)[0]
        if tf.shape[1] != cf.shape[2]: tf = tf.permute(0, 2, 3, 1)        # make Swin output channel-last
        fm = self.fusion(cf, tf); pooled = self.pool(fm).flatten(1); B = x.shape[0]
        seg = F.interpolate(self.seg_head(fm), size=x.shape[2:], mode="bilinear", align_corners=False)
        return {"cls_logits": self.cls_head(pooled), "mask_logits": seg,
                "obj_logits": x.new_zeros(B, 1, 1, 1), "box_pred": self.det_head(pooled).view(B, 4, 1, 1)}



def mask_boxes(prob):
    """tight box (cx, cy, w, h, normalised) of each predicted mask (>0.5); whole image if empty"""
    out = np.zeros((len(prob), 4), np.float32)
    for i, p in enumerate(prob[:, 0] > 0.5):
        ys, xs = np.where(p); H, W = p.shape
        if len(xs) < 10: out[i] = [0.5, 0.5, 1.0, 1.0]; continue
        x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        out[i] = [(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H]
    return out

cv_pool = manifest[manifest["split"].isin(["train", "validation"])].reset_index(drop=True)
strat = cv_pool["class_label"].astype(str)
folds = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
             .split(cv_pool, strat, groups=cv_pool["lesion_id"].astype(str)))
val_ds = LesionDataset(cv_pool, BASE, split="train", augment=False); val_ds.df = cv_pool; val_ds.augment = False

rows = []
for k, (tr, va) in enumerate(folds, start=1):
    print(f"FOLD {k}: val={len(va)}")
    m = SGANetWrap().to(DEVICE); m.load_state_dict(torch.load(CKPTS[k], map_location=DEVICE))
    R = infer(m, DataLoader(Subset(val_ds, va), batch_size=BATCH_SIZE, num_workers=2))
    v = R["bvalid"].astype(bool); mb = mask_boxes(R["mask"].astype(np.float32))
    head_ = det_metrics(R["box"][v], R["btrue"][v]); fromm = det_metrics(mb[v], R["btrue"][v])
    rows.append({"fold": k, **{f"head_{a}": b for a, b in head_.items()}, **{f"mask_{a}": b for a, b in fromm.items()}})
    print("   head AP50 %.4f IoU %.4f | from mask AP50 %.4f IoU %.4f" % (head_["det_mAP50"], head_["det_avg_iou"], fromm["det_mAP50"], fromm["det_avg_iou"]))
    del m; torch.cuda.empty_cache()
cvdf = pd.DataFrame(rows); cvdf.to_csv(os.path.join(OUT_DIR, "cv_box_from_mask.csv"), index=False)
print("\n5-FOLD (mean +/- std)")
for c in cvdf.columns[1:]: print(f"  {c:24s} {cvdf[c].mean():.4f} +/- {cvdf[c].std():.4f}")

test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
test_ds = LesionDataset(test_df, BASE, split="test", augment=False); test_ds.df = test_df
tl = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=2)
MK = BXm = None
for k in range(1, N_FOLDS + 1):
    m = SGANetWrap().to(DEVICE); m.load_state_dict(torch.load(CKPTS[k], map_location=DEVICE))
    R = infer(m, tl); mk = R["mask"].astype(np.float32); bm = mask_boxes(mk)
    MK = mk if MK is None else MK + mk; BXm = bm if BXm is None else BXm + bm
    del m; torch.cuda.empty_cache()
MK /= N_FOLDS; BXm /= N_FOLDS; v = R["bvalid"].astype(bool)
ens_mask_box = mask_boxes(MK)
res = {"test_box_from_ensemble_mask": det_metrics(ens_mask_box[v], R["btrue"][v]),
       "test_avg_of_per_model_mask_boxes": det_metrics(BXm[v], R["btrue"][v])}
json.dump(res, open(os.path.join(OUT_DIR, "test_box_from_mask.json"), "w"), indent=2)
pd.DataFrame({"image_id": R["id"][v], **{f"true_{a}": R["btrue"][v][:, j] for j, a in enumerate("xywh")},
              **{f"pred_{a}": ens_mask_box[v][:, j] for j, a in enumerate("xywh")}}).to_csv(os.path.join(OUT_DIR, "test_predictions_det_from_mask.csv"), index=False)
print("\nTEST:", json.dumps(res, indent=2))
print("DONE ->", OUT_DIR, os.listdir(OUT_DIR))
