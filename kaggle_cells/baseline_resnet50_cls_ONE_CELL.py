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


import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(pred_logits, target, valid, eps=1e-6):
    """Soft Dice loss, masked per-sample by validity flag."""
    pred = torch.sigmoid(pred_logits)
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)

    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    dice = (2 * intersection + eps) / (union + eps)
    loss_per_sample = 1 - dice

    loss_per_sample = loss_per_sample * valid
    denom = valid.sum().clamp(min=1)
    return loss_per_sample.sum() / denom


def masked_bce_seg(pred_logits, target, valid):
    """Pixel-wise BCE, masked per-sample by validity flag."""
    bce = F.binary_cross_entropy_with_logits(pred_logits, target, reduction="none")
    bce = bce.mean(dim=[1, 2, 3])  # per-sample mean over pixels
    bce = bce * valid
    denom = valid.sum().clamp(min=1)
    return bce.sum() / denom


def masked_ce_cls(pred_logits, target, valid):
    """Cross-entropy, masked per-sample. target of -1 for invalid rows is safe since we zero it out below."""
    safe_target = target.clone()
    safe_target[safe_target < 0] = 0  # placeholder, will be zeroed by valid mask anyway
    ce = F.cross_entropy(pred_logits, safe_target, reduction="none")
    ce = ce * valid
    denom = valid.sum().clamp(min=1)
    return ce.sum() / denom


def build_detection_targets(boxes, valid, grid_size):
    """
    Build per-cell objectness target (1 at the cell containing the box center,
    0 elsewhere) and per-sample target box, for an anchor-free grid head.
    boxes: (B, 4) normalized [x_center, y_center, w, h]
    Returns: obj_target (B, 1, G, G), cell_idx (B, 2) row/col of target cell
    """
    B = boxes.size(0)
    obj_target = torch.zeros(B, 1, grid_size, grid_size, device=boxes.device)
    cell_rows = torch.zeros(B, dtype=torch.long, device=boxes.device)
    cell_cols = torch.zeros(B, dtype=torch.long, device=boxes.device)

    for i in range(B):
        if valid[i] > 0:
            cx, cy = boxes[i, 0].item(), boxes[i, 1].item()
            col = min(int(cx * grid_size), grid_size - 1)
            row = min(int(cy * grid_size), grid_size - 1)
            obj_target[i, 0, row, col] = 1.0
            cell_rows[i] = row
            cell_cols[i] = col

    return obj_target, cell_rows, cell_cols


def detection_loss(obj_logits, box_pred, target_boxes, valid):
    """Objectness BCE over full grid + box regression at target cell."""
    B, _, G, _ = obj_logits.shape
    obj_target, cell_rows, cell_cols = build_detection_targets(target_boxes, valid, G)

    obj_loss = F.binary_cross_entropy_with_logits(obj_logits, obj_target, reduction="none")
    obj_loss = obj_loss.mean(dim=[1, 2, 3])  # per-sample
    obj_loss = (obj_loss * valid).sum() / valid.sum().clamp(min=1)

    box_losses = []
    for i in range(B):
        if valid[i] > 0:
            pred_box = box_pred[i, :, cell_rows[i], cell_cols[i]]  # (4,)
            box_losses.append(F.smooth_l1_loss(pred_box, target_boxes[i]))
    box_loss = torch.stack(box_losses).mean() if box_losses else torch.tensor(0.0, device=obj_logits.device)

    return obj_loss + box_loss


class UncertaintyWeightedMultiTaskLoss(nn.Module):
    """
    Combines segmentation, classification, and detection losses with
    learnable homoscedastic uncertainty weighting (Kendall et al., 2018).
    """

    def __init__(self):
        super().__init__()
        self.log_var_seg = nn.Parameter(torch.zeros(1))
        self.log_var_cls = nn.Parameter(torch.zeros(1))
        self.log_var_det = nn.Parameter(torch.zeros(1))

    def forward(self, outputs, batch):
        seg_dice = dice_loss(outputs["mask_logits"], batch["mask"], batch["mask_valid"])
        seg_bce = masked_bce_seg(outputs["mask_logits"], batch["mask"], batch["mask_valid"])
        seg_loss = seg_dice + seg_bce

        cls_loss = masked_ce_cls(outputs["cls_logits"], batch["cls_label"], batch["cls_valid"])

        det_loss = detection_loss(
            outputs["obj_logits"], outputs["box_pred"], batch["box"], batch["det_valid"]
        )

        precision_seg = torch.exp(-self.log_var_seg)
        precision_cls = torch.exp(-self.log_var_cls)
        precision_det = torch.exp(-self.log_var_det)

        total_loss = (
            precision_seg * seg_loss + self.log_var_seg
            + precision_cls * cls_loss + self.log_var_cls
            + precision_det * det_loss + self.log_var_det
        ).squeeze()

        return {
            "total": total_loss,
            "seg": seg_loss.detach(),
            "cls": cls_loss.detach(),
            "det": det_loss.detach(),
            "w_seg": precision_seg.item(),
            "w_cls": precision_cls.item(),
            "w_det": precision_det.item(),
        }




"""
train_cv_v2.py  --  paper-grade 5-fold CV for MGA-Net  (Kaggle cell)

Paste as ONE cell AFTER these cells have run:
    MGANet cell, dataset-loader cell (manifest, LesionDataset, BASE, CLASS_NAMES),
    loss cell (UncertaintyWeightedMultiTaskLoss).
It REPLACES the old 5-epoch CV cell and the old export cell.

What is new compared with train_cv.py
  * up to 20 epochs per fold with early stopping on validation balanced accuracy
  * per-epoch TRAIN *and* VALIDATION curves (needed for Figure 1 / 8 / 12)
  * mixed precision + cosine LR schedule (faster, usually better)
  * group-aware folds (no near-duplicate / same-lesion image on both sides)
  * out-of-fold predictions for every image (pooled confusion matrix, ROC)
  * ECE + temperature scaling fitted on out-of-fold logits
  * held-out TEST evaluation by ensembling the 5 fold models (the test set is
    never used to choose anything, and no extra retraining is needed)
  * ABLATION switch for the single-task / no-mask-guidance baselines

Outputs (all in /kaggle/working/<RUN_NAME>/):
  cv_fold_results.csv  cv_history.csv  oof_predictions_cls.csv
  calibration.json     fold{k}_best.pth
  test_predictions_cls.csv / _seg.csv / _det.csv  test_features.npz
"""
import os, json, copy, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import timm
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, balanced_accuracy_score, cohen_kappa_score)

# ============================ CONFIG ======================================
# ABLATION:  "full"        = MGA-Net, all three tasks, mask guidance   (main result)
#            "cls_only"    = only classification supervision           (single-task baseline)
#            "seg_cls"     = classification + segmentation, no detection
#            "no_maskguide"= all three tasks but heads read raw encoder features
# BASELINE:  "effb3_cls"      plain EfficientNet-B3 classifier
#            "resnet50_cls"   ResNet-50 classifier
#            "swint_cls"      Swin-T classifier
#            "unet_seg"       attention U-Net (EfficientNet-B3 encoder), segmentation only; box = tight box of predicted mask
#            "sganet_mtl"     SGA-Net (EfficientNet-B4 + Swin-T, cross-attention), all three tasks
BASELINE      = "resnet50_cls"
ABLATION      = {"effb3_cls": "cls_only", "resnet50_cls": "cls_only", "swint_cls": "cls_only",
                 "unet_seg": "seg_only", "sganet_mtl": "full"}[BASELINE]
QUICK_TEST    = False       # True = 2 folds x 1 epoch on 200 images, to check the code runs
N_FOLDS       = 5
MAX_EPOCHS    = 20
PATIENCE      = 5
BATCH_SIZE    = 32
LR            = 1e-4
WEIGHT_DECAY  = 1e-4
SEED          = 42
USE_AMP       = True
PRETRAINED    = True
RUN_NAME      = f"run_baseline_{BASELINE}"
OUT_DIR       = os.path.join("/kaggle/working", RUN_NAME)
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = device  # defined in the model cell

if QUICK_TEST:
    N_FOLDS, MAX_EPOCHS, BATCH_SIZE = 2, 1, 8

torch.manual_seed(SEED); np.random.seed(SEED)
print(f"BASELINE={BASELINE}  ABLATION={ABLATION}  folds={N_FOLDS}  max_epochs={MAX_EPOCHS}  amp={USE_AMP}")


# ============================ METRICS =====================================
def ece_score(probs, labels, n_bins=15):
    conf = probs.max(1); pred = probs.argmax(1); acc = (pred == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, labels):
    """Single scalar T minimising NLL (Guo et al. 2017)."""
    ok = np.isfinite(logits).all(1)
    if (~ok).any():
        print(f"  WARNING: {(~ok).sum()} non-finite logit rows ignored for temperature fitting")
    logits, labels = logits[ok], labels[ok]
    lg = torch.tensor(logits, dtype=torch.float32); lb = torch.tensor(labels, dtype=torch.long)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lg / log_t.exp(), lb)
        loss.backward(); return loss
    opt.step(closure)
    return float(log_t.exp().item())


def cls_metrics(pred, true, probs=None):
    out = {
        "cls_accuracy": accuracy_score(true, pred),
        "cls_precision_macro": precision_score(true, pred, average="macro", zero_division=0),
        "cls_recall_macro": recall_score(true, pred, average="macro", zero_division=0),
        "cls_f1_macro": f1_score(true, pred, average="macro", zero_division=0),
        "cls_mcc": matthews_corrcoef(true, pred),
        "cls_balanced_acc": balanced_accuracy_score(true, pred),
        "cls_kappa": cohen_kappa_score(true, pred),
    }
    if probs is not None:
        out["cls_ece"] = ece_score(probs, true)
    return out


def seg_metrics(pred_prob, true, valid):
    m = valid.astype(bool)
    if m.sum() == 0: return {}
    p = (pred_prob[m] > 0.5).astype(np.float32); t = true[m].astype(np.float32)
    ax = (1, 2, 3)
    inter = (p * t).sum(ax); ps, ts = p.sum(ax), t.sum(ax)
    dice = (2 * inter + 1e-6) / (ps + ts + 1e-6)
    iou = (inter + 1e-6) / (ps + ts - inter + 1e-6)
    tn = np.prod(t.shape[1:]) - ps - ts + inter
    return {"seg_dice": float(dice.mean()), "seg_iou": float(iou.mean()),
            "seg_pixel_acc": float((p == t).mean(ax).mean()),
            "seg_sensitivity": float(((inter + 1e-6) / (ts + 1e-6)).mean()),
            "seg_specificity": float(((tn + 1e-6) / (tn + (ps - inter) + 1e-6)).mean())}


def box_iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1, by1, bx2, by2 = b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    iw = max(0, min(ax2, bx2) - max(ax1, bx1)); ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / ((ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter + 1e-6)


def det_metrics(pred, true, valid):
    m = valid.astype(bool)
    if m.sum() == 0: return {}
    ious = np.array([box_iou_xywh(pred[i], true[i]) for i in np.where(m)[0]])
    hit = (ious >= 0.5).astype(float)
    # one predicted box per image => precision == recall at IoU 0.5
    p = r = hit.mean()
    f1 = 2*p*r/(p+r+1e-6); f2 = 5*p*r/(4*p+r+1e-6)
    ce = np.sqrt((pred[m][:, 0]-true[m][:, 0])**2 + (pred[m][:, 1]-true[m][:, 1])**2)
    return {"det_mAP50": float(hit.mean()), "det_avg_iou": float(ious.mean()),
            "det_precision": float(p), "det_recall": float(r), "det_f1": float(f1),
            "det_f2": float(f2), "det_center_error": float(ce.mean())}


# ============================ ABLATION =====================================
def apply_ablation(batch):
    """Switch tasks off by clearing their validity flags (loss ignores them)."""
    if ABLATION == "cls_only":
        batch["mask_valid"] = torch.zeros_like(batch["mask_valid"])
        batch["det_valid"] = torch.zeros_like(batch["det_valid"])
    elif ABLATION == "seg_cls":
        batch["det_valid"] = torch.zeros_like(batch["det_valid"])
    elif ABLATION == "seg_only":            # detection is NOT trained (U-Net has no box head); box comes from the mask
        batch["cls_valid"] = torch.zeros_like(batch["cls_valid"])
    return batch


# ============================ ONE PASS OVER A LOADER ======================
def top_box(outputs):
    obj = outputs["obj_logits"]; B, _, G, _ = obj.shape
    idx = obj.reshape(B, -1).argmax(1)
    r, c = (idx // G), (idx % G)
    bp = outputs["box_pred"]
    return torch.stack([bp[i, :, r[i], c[i]] for i in range(B)]).detach().cpu().numpy()


def run_pass(model, criterion, loader, optimizer=None, scaler=None, collect=False):
    train = optimizer is not None
    model.train(train)
    tot, nb = 0.0, 0
    w = {"w_seg": 0.0, "w_cls": 0.0, "w_det": 0.0}
    store = {k: [] for k in ["logit", "label", "cvalid", "mask", "mtrue", "mvalid",
                              "box", "btrue", "bvalid", "id"]}
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            ids = batch["image_id"]
            batch = {k: (v.to(DEVICE) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            batch = apply_ablation(batch)
            # fp16 is used for TRAINING only: evaluation in fp16 produced NaN outputs for a few images (v6 run)
            with torch.autocast(device_type="cuda", enabled=(USE_AMP and DEVICE.type == "cuda" and train)):
                out = model(batch["image"])
            out = {k: v.float() for k, v in out.items()}
            losses = criterion(out, batch)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(losses["total"]).backward(); scaler.step(optimizer); scaler.update()
                else:
                    losses["total"].backward(); optimizer.step()
            tot += float(losses["total"].detach()); nb += 1
            for k in w:
                if k in losses: w[k] += float(losses[k])
            store["logit"].append(out["cls_logits"].detach().cpu().numpy())
            store["label"].append(batch["cls_label"].cpu().numpy())
            store["cvalid"].append(batch["cls_valid"].cpu().numpy())
            store["bvalid"].append(batch["det_valid"].cpu().numpy())
            store["mvalid"].append(batch["mask_valid"].cpu().numpy())
            store["btrue"].append(batch["box"].cpu().numpy())
            store["box"].append(top_box(out))
            if collect or not train:
                store["mask"].append(torch.sigmoid(out["mask_logits"]).detach().cpu().numpy().astype(np.float16))
                store["mtrue"].append((batch["mask"].cpu().numpy() > 0.5).astype(np.uint8))
            store["id"].extend(list(ids))
    cat = {k: (np.concatenate(v) if k != "id" and len(v) else v) for k, v in store.items()}
    return tot / max(nb, 1), {k: x / max(nb, 1) for k, x in w.items()}, cat


def evaluate(cat, T=1.0):
    res = {}
    v = cat["cvalid"].astype(bool)
    if v.sum():
        lg = cat["logit"][v] / T
        pr = torch.softmax(torch.tensor(lg), 1).numpy()
        res.update(cls_metrics(pr.argmax(1), cat["label"][v], pr))
    if len(cat["mask"]):
        res.update(seg_metrics(cat["mask"].astype(np.float32), cat["mtrue"], cat["mvalid"]))
    res.update(det_metrics(cat["box"], cat["btrue"], cat["bvalid"]))
    return res


# ============================ DATA / FOLDS =================================
cv_pool = manifest[manifest["split"].isin(["train", "validation"])].reset_index(drop=True)
if QUICK_TEST:
    cv_pool = cv_pool.sample(n=min(200, len(cv_pool)), random_state=SEED).reset_index(drop=True)
strat_key = cv_pool["class_label"].fillna(cv_pool["subset"]).astype(str)

# Group column: images that must never be split across folds.
# Best = lesion_id (HAM10000_metadata.csv). Otherwise a perceptual-hash cluster id.
GROUP_COL = next((c for c in ["lesion_id", "group_id", "phash_cluster", "cluster_id", "dup_group"]
                  if c in cv_pool.columns), None)
if GROUP_COL:
    print(f"Group-aware folds using column '{GROUP_COL}'")
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    split_iter = splitter.split(cv_pool, strat_key, groups=cv_pool[GROUP_COL].astype(str))
else:
    print("WARNING: no lesion/duplicate group column in manifest -> plain stratified folds.\n"
          "         Same-lesion images may sit in both train and validation (optimistic scores).")
    split_iter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(cv_pool, strat_key)

train_ds = LesionDataset(cv_pool, BASE, split="train", augment=False)
train_ds.df = cv_pool; train_ds.augment = True
val_ds = LesionDataset(cv_pool, BASE, split="train", augment=False)
val_ds.df = cv_pool; val_ds.augment = False          # same rows, NO augmentation for validation


class ClsWrap(torch.nn.Module):
    """timm classifier with the same output dict as MGA-Net (empty seg/det outputs)."""
    def __init__(self, name):
        super().__init__()
        self.net = timm.create_model(name, pretrained=PRETRAINED, num_classes=7, drop_rate=0.3)
    def forward(self, x):
        B = x.shape[0]
        return {"cls_logits": self.net(x), "mask_logits": x.new_zeros(B, 1, x.shape[2], x.shape[3]),
                "obj_logits": x.new_zeros(B, 1, 1, 1), "box_pred": x.new_zeros(B, 4, 1, 1)}


def _mask_box(prob):
    """Tight box (cx, cy, w, h, normalised) of each predicted mask; whole image if the mask is empty."""
    m = (prob[:, 0] > 0.5); B, H, W = m.shape; out = prob.new_zeros(B, 4)
    for i in range(B):
        ys, xs = torch.where(m[i])
        if len(xs) < 10: out[i] = torch.tensor([0.5, 0.5, 1.0, 1.0], device=prob.device); continue
        x1, x2, y1, y2 = xs.min().float(), xs.max().float() + 1, ys.min().float(), ys.max().float() + 1
        out[i] = torch.stack([(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H])
    return out


class UNetWrap(torch.nn.Module):
    """Attention U-Net = MGA-Net's encoder + decoder only (no MGA module, no cls/det heads)."""
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("efficientnet_b3", pretrained=PRETRAINED, features_only=True)
        self.seg_decoder = SegmentationDecoder(self.encoder.feature_info.channels())
    def forward(self, x):
        mask_logits, _ = self.seg_decoder(self.encoder(x)); B = x.shape[0]
        with torch.no_grad(): box = _mask_box(torch.sigmoid(mask_logits.float()))
        return {"cls_logits": x.new_zeros(B, 7), "mask_logits": mask_logits,
                "obj_logits": x.new_zeros(B, 1, 1, 1), "box_pred": box.view(B, 4, 1, 1)}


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


def make_model():
    if BASELINE in ("effb3_cls", "resnet50_cls", "swint_cls"):
        name = {"effb3_cls": "efficientnet_b3", "resnet50_cls": "resnet50", "swint_cls": "swin_tiny_patch4_window7_224"}[BASELINE]
        return ClsWrap(name).to(DEVICE)
    if BASELINE == "unet_seg": return UNetWrap().to(DEVICE)
    return SGANetWrap().to(DEVICE)


# ============================ CV LOOP ======================================
fold_results, history, oof_rows, oof_logits_all, oof_labels_all = [], [], [], [], []
fold_ckpts = []
t0 = time.time()

for fold, (tr_idx, va_idx) in enumerate(split_iter, start=1):
    print(f"\n{'='*64}\nFOLD {fold}/{N_FOLDS}   train={len(tr_idx)}  val={len(va_idx)}\n{'='*64}")
    tr_loader = DataLoader(Subset(train_ds, tr_idx), batch_size=BATCH_SIZE, shuffle=True,
                           num_workers=2, drop_last=True)
    va_loader = DataLoader(Subset(val_ds, va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = make_model()
    crit = UncertaintyWeightedMultiTaskLoss().to(DEVICE)
    opt = torch.optim.AdamW(list(model.parameters()) + list(crit.parameters()),
                            lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    scaler = torch.cuda.amp.GradScaler() if (USE_AMP and DEVICE.type == "cuda") else None

    best_bacc, best_state, bad = -1.0, None, 0
    for ep in range(1, MAX_EPOCHS + 1):
        ts = time.time()
        tr_loss, w, tr_cat = run_pass(model, crit, tr_loader, opt, scaler)
        sched.step()
        va_loss, _, va_cat = run_pass(model, crit, va_loader)
        trm = evaluate({**tr_cat, "mask": [], "mtrue": []})   # cls/det only (cheap) on train
        vam = evaluate(va_cat)
        monitor = vam.get("cls_balanced_acc", vam.get("seg_dice", -va_loss))
        history.append({"fold": fold, "epoch": ep, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_cls_accuracy": trm.get("cls_accuracy"),
                        "val_cls_accuracy": vam.get("cls_accuracy"),
                        "val_cls_balanced_acc": vam.get("cls_balanced_acc"),
                        "val_seg_dice": vam.get("seg_dice"), "val_det_mAP50": vam.get("det_mAP50"),
                        "lr": opt.param_groups[0]["lr"], **w, "sec": time.time() - ts})
        print(f"  ep {ep:02d}  train_loss {tr_loss:.4f}  val_loss {va_loss:.4f}  "
              f"val_acc {vam.get('cls_accuracy', float('nan')):.4f}  "
              f"val_bacc {vam.get('cls_balanced_acc', float('nan')):.4f}  "
              f"dice {vam.get('seg_dice', float('nan')):.4f}  "
              f"mAP50 {vam.get('det_mAP50', float('nan')):.4f}  ({time.time()-ts:.0f}s)")
        if monitor > best_bacc:
            best_bacc, bad = monitor, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  early stop at epoch {ep}"); break

    model.load_state_dict(best_state)
    ck = os.path.join(OUT_DIR, f"fold{fold}_best.pth"); torch.save(best_state, ck); fold_ckpts.append(ck)

    _, _, va_cat = run_pass(model, crit, va_loader)
    res = evaluate(va_cat); res["fold"] = fold; res["epochs_run"] = ep
    fold_results.append(res)
    v = va_cat["cvalid"].astype(bool)
    n_bad = int((~np.isfinite(va_cat["logit"]).all(1)).sum() + (~np.isfinite(va_cat["box"]).all(1)).sum())
    if n_bad: print(f"  WARNING: {n_bad} non-finite predictions in this fold")
    oof_logits_all.append(va_cat["logit"][v]); oof_labels_all.append(va_cat["label"][v])
    ids = np.array(va_cat["id"])[v]
    for i, lab, lg in zip(ids, va_cat["label"][v], va_cat["logit"][v]):
        oof_rows.append({"fold": fold, "image_id": i, "true_label": int(lab), "pred_label": int(lg.argmax()),
                         **{f"logit_{c}": float(x) for c, x in zip(CLASS_NAMES, lg)}})
    print("  fold metrics:", {k: round(x, 4) for k, x in res.items() if isinstance(x, float)})

    pd.DataFrame(fold_results).to_csv(os.path.join(OUT_DIR, "cv_fold_results.csv"), index=False)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "cv_history.csv"), index=False)   # saved every fold
    pd.DataFrame(oof_rows).to_csv(os.path.join(OUT_DIR, "oof_predictions_cls.csv"), index=False)
    del model, opt; torch.cuda.empty_cache()

print(f"\nTotal CV time: {(time.time()-t0)/60:.1f} min")
df = pd.DataFrame(fold_results)
print("\n5-FOLD SUMMARY (mean +/- std)")
for c in df.columns:
    if c not in ("fold", "epochs_run"):
        print(f"  {c:22s} {df[c].mean():.4f} +/- {df[c].std():.4f}")

# ============================ CALIBRATION ==================================
oof_lg = np.concatenate(oof_logits_all); oof_lb = np.concatenate(oof_labels_all)
if len(oof_lb):
    T = fit_temperature(oof_lg, oof_lb)
    p_raw = torch.softmax(torch.tensor(oof_lg), 1).numpy()
    p_cal = torch.softmax(torch.tensor(oof_lg / T), 1).numpy()
    calib = {"temperature": T, "ece_before": ece_score(p_raw, oof_lb), "ece_after": ece_score(p_cal, oof_lb)}
else:
    T = 1.0; calib = {"temperature": 1.0, "note": "no classification head"}
json.dump(calib, open(os.path.join(OUT_DIR, "calibration.json"), "w"), indent=2)
print("\nCalibration (out-of-fold):", calib)

# ============================ HELD-OUT TEST (fold ensemble) ================
print("\nEvaluating on the held-out TEST split with the 5-model ensemble ...")
test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
test_ds = LesionDataset(test_df, BASE, split="test", augment=False); test_ds.df = test_df
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
crit_eval = UncertaintyWeightedMultiTaskLoss().to(DEVICE)

sum_logit = sum_mask = sum_box = None
feat_best = None
for k, ck in enumerate(fold_ckpts, start=1):
    m = make_model(); m.load_state_dict(torch.load(ck, map_location=DEVICE)); m.eval()
    feats = []
    h = m.mask_attention.register_forward_hook(
        lambda mod, i, o: feats.append(F.adaptive_avg_pool2d(o, 1).flatten(1).detach().cpu().numpy())) \
        if hasattr(m, "mask_attention") else None
    # the hook stays registered for the whole pass, so every batch is captured (no stale tensors)
    _, _, cat = run_pass(m, crit_eval, test_loader)
    if h is not None: h.remove()
    lg, mk, bx = cat["logit"], cat["mask"].astype(np.float32), cat["box"]
    sum_logit = lg if sum_logit is None else sum_logit + lg
    sum_mask = mk if sum_mask is None else sum_mask + mk
    sum_box = bx if sum_box is None else sum_box + bx
    if k == 1 and feats: feat_best = np.concatenate(feats)
    del m; torch.cuda.empty_cache()

n = len(fold_ckpts)
cat["logit"], cat["mask"], cat["box"] = sum_logit / n, sum_mask / n, sum_box / n
ens_probs_T = torch.softmax(torch.tensor(cat["logit"] / T), 1).numpy()
test_res = evaluate(cat, T=T)
print("TEST (ensemble, temperature-scaled):")
for k_, v_ in test_res.items(): print(f"  {k_:22s} {v_:.4f}")
json.dump(test_res, open(os.path.join(OUT_DIR, "test_metrics.json"), "w"), indent=2)

ids = np.array(cat["id"]); cv_ = cat["cvalid"].astype(bool)
rows = []
for i in np.where(cv_)[0]:
    rows.append({"image_id": ids[i], "true_label": int(cat["label"][i]), "pred_label": int(ens_probs_T[i].argmax()),
                 **{f"prob_{c}": float(p) for c, p in zip(CLASS_NAMES, ens_probs_T[i])}})
pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "test_predictions_cls.csv"), index=False)

seg_rows = []
for i in np.where(cat["mvalid"].astype(bool))[0]:
    p = (cat["mask"][i, 0] > 0.5).astype(np.float32); t = cat["mtrue"][i, 0].astype(np.float32)
    inter = (p * t).sum(); u = p.sum() + t.sum()
    seg_rows.append({"image_id": ids[i], "dice": (2*inter+1e-6)/(u+1e-6), "iou": (inter+1e-6)/(u-inter+1e-6)})
pd.DataFrame(seg_rows).to_csv(os.path.join(OUT_DIR, "test_predictions_seg.csv"), index=False)

det_rows = []
for i in np.where(cat["bvalid"].astype(bool))[0]:
    pb, tb = cat["box"][i], cat["btrue"][i]
    det_rows.append({"image_id": ids[i], **{f"true_{a}": float(tb[j]) for j, a in enumerate("xywh")},
                     **{f"pred_{a}": float(pb[j]) for j, a in enumerate("xywh")}})
pd.DataFrame(det_rows).to_csv(os.path.join(OUT_DIR, "test_predictions_det.csv"), index=False)

if feat_best is not None:
    sel = np.where(cv_)[0]
    np.savez(os.path.join(OUT_DIR, "test_features.npz"), features=feat_best[sel],
             labels=cat["label"][sel], image_ids=ids[sel])
print(f"\nDONE. Everything is in {OUT_DIR}")
for f in sorted(os.listdir(OUT_DIR)): print("  ", f)
