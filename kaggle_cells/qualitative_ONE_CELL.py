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


"""qualitative_figs.py -- Figures 6 (segmentation), 9 (boxes), 11 (Grad-CAM) from a saved fold model. No retraining."""
import os, glob
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


_c = sorted(glob.glob("/kaggle/input/**/fold1_best.pth", recursive=True))
CKPT = os.environ.get("CKPT_OVERRIDE") or _c[0]
print("checkpoint:", CKPT)
PER_CLASS = 2            # examples per class in the grid
OUT = "/kaggle/working/figures"
os.makedirs(os.path.join(OUT, "gradcam_samples"), exist_ok=True)

DMEAN = np.array([0.485, 0.456, 0.406], np.float32); DSTD = np.array([0.229, 0.224, 0.225], np.float32)   # own names: do NOT overwrite the loader's MEAN/STD

model = MGANet(num_classes=7, pretrained=False).to(device)
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()

# Grad-CAM target = fused feature map produced by the mask-guided attention block
# (the exact tensor the classification head pools), so the heat-map shows what the
# classifier used AFTER the segmentation mask has guided it.
cache = {}
def _hook(module, inp, out):
    out.retain_grad()
    cache["act"] = out
handle = model.mask_attention.register_forward_hook(_hook)

test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
ds = LesionDataset(test_df, BASE, split="test", augment=False); ds.df = test_df
loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=2)

def norm01(a):
    a = a - a.min()
    return a / (a.max() + 1e-8)

def _pred_box(out, i):
    obj = out["obj_logits"][i, 0].detach(); h, w = obj.shape
    k = int(obj.flatten().argmax()); yy, xx = divmod(k, w)
    return out["box_pred"][i, :, yy, xx].detach().cpu().numpy()      # x_c, y_c, w, h (normalised)

def box_iou(a, b):
    def c(b): return b[0]-b[2]/2, b[1]-b[3]/2, b[0]+b[2]/2, b[1]+b[3]/2
    A, B = c(a), c(b)
    iw = max(0, min(A[2], B[2]) - max(A[0], B[0])); ih = max(0, min(A[3], B[3]) - max(A[1], B[1]))
    i = iw*ih; u = a[2]*a[3] + b[2]*b[3] - i
    return i/u if u > 0 else 0.0

picked = {c: [] for c in CLASS_NAMES}
for batch in loader:
    if all(len(v) >= PER_CLASS for v in picked.values()):
        break
    x = batch["image"].to(device).float()
    model.zero_grad(set_to_none=True)
    out = model(x)                                       # grad enabled on purpose
    logits = out["cls_logits"]
    pred = logits.argmax(1)
    # one backward per sample so each CAM uses only its own predicted-class score
    for i in range(x.shape[0]):
        lab = int(batch["cls_label"][i]); cname = CLASS_NAMES[lab]
        if (batch["cls_valid"][i] == 0 or batch["mask_valid"][i] == 0
                or int(pred[i]) != lab or len(picked[cname]) >= PER_CLASS):
            continue
        model.zero_grad(set_to_none=True)
        if cache["act"].grad is not None:
            cache["act"].grad.zero_()
        logits[i, pred[i]].backward(retain_graph=True)
        act = cache["act"][i].detach()                   # (C, h, w)
        grad = cache["act"].grad[i]                      # (C, h, w)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = F.relu((weights * act).sum(0, keepdim=True))[None]          # (1,1,h,w)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        attn = act.mean(0, keepdim=True)[None]                            # channel-mean attention
        attn = F.interpolate(attn, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

        img = batch["image"][i].numpy() * DSTD.reshape(3, 1, 1) + DMEAN.reshape(3, 1, 1)
        img = np.clip(img.transpose(1, 2, 0), 0, 1)
        picked[cname].append({
            "id": batch["image_id"][i], "img": img,
            "gt": batch["mask"][i, 0].numpy(),
            "pred_mask": torch.sigmoid(out["mask_logits"][i, 0]).detach().cpu().numpy(),
            "cam": norm01(cam), "attn": norm01(attn),
            "gt_box": batch["box"][i].numpy(),
            "pred_box": _pred_box(out, i), "label": cname,
        })
handle.remove()

# ---- figure grid ---------------------------------------------------------
cols = ["Image", "Ground-truth mask", "Predicted mask", "Grad-CAM", "Mask-guided attention"]
rows = [(c, s) for c in CLASS_NAMES for s in picked[c]]
fig, axes = plt.subplots(len(rows), 5, figsize=(10, 2.0 * len(rows)))
axes = np.atleast_2d(axes)
for r, (cname, s) in enumerate(rows):
    panels = [
        (s["img"], None), (s["gt"], "gray"), (s["pred_mask"] > 0.5, "gray"),
        (None, "cam"), (None, "attn"),
    ]
    for c in range(5):
        ax = axes[r, c]; ax.axis("off")
        if c == 0: ax.imshow(s["img"])
        elif c == 1: ax.imshow(s["gt"], cmap="gray")
        elif c == 2: ax.imshow(s["pred_mask"] > 0.5, cmap="gray")
        elif c == 3: ax.imshow(s["img"]); ax.imshow(s["cam"], cmap="jet", alpha=0.45)
        else: ax.imshow(s["img"]); ax.imshow(s["attn"], cmap="jet", alpha=0.45)
        if r == 0: ax.set_title(cols[c], fontsize=9)
        if c == 0: ax.text(-0.08, 0.5, cname, transform=ax.transAxes, rotation=90,
                           va="center", ha="right", fontsize=9, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "fig11_gradcam_grid.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

for cname, s_list in picked.items():
    for s in s_list:
        f2, ax = plt.subplots(figsize=(3, 3)); ax.imshow(s["img"]); ax.imshow(s["cam"], cmap="jet", alpha=0.45)
        ax.axis("off"); f2.savefig(os.path.join(OUT, "gradcam_samples", f"{cname}_{s['id']}.png"),
                                   dpi=200, bbox_inches="tight"); plt.close(f2)

print({c: len(v) for c, v in picked.items()})
print("Saved", os.path.join(OUT, "fig11_gradcam_grid.png"))

# ---- Figure 6: qualitative segmentation (GT contour green, prediction contour red) ----
def dice(a, b): return 2*(a & b).sum() / (a.sum() + b.sum() + 1e-8)
samples = [s for c in CLASS_NAMES for s in picked[c]]
n = len(samples); ncol = 4; nrow = int(np.ceil(n / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.1*ncol, 3.1*nrow)); axes = np.atleast_2d(axes)
for ax in axes.ravel(): ax.axis("off")
for ax, s in zip(axes.ravel(), samples):
    pm = s["pred_mask"] > 0.5; gm = s["gt"] > 0.5
    ax.imshow(s["img"]); ax.contour(gm, levels=[0.5], colors="lime", linewidths=1.4); ax.contour(pm, levels=[0.5], colors="red", linewidths=1.2)
    ax.set_title(f"{s['label']}  Dice={dice(pm, gm):.3f}", fontsize=9)
fig.suptitle("Qualitative segmentation  (green = ground truth, red = prediction)", fontsize=10)
plt.tight_layout(); fig.savefig(os.path.join(OUT, "fig06_qualitative_segmentation.png"), dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Figure 9: predicted vs ground-truth boxes ----
fig, axes = plt.subplots(nrow, ncol, figsize=(3.1*ncol, 3.1*nrow)); axes = np.atleast_2d(axes)
for ax in axes.ravel(): ax.axis("off")
for ax, s in zip(axes.ravel(), samples):
    H, W = s["img"].shape[:2]; ax.imshow(s["img"])
    for b, col in ((s["gt_box"], "lime"), (s["pred_box"], "red")):
        ax.add_patch(Rectangle(((b[0]-b[2]/2)*W, (b[1]-b[3]/2)*H), b[2]*W, b[3]*H, fill=False, ec=col, lw=1.6))
    ax.set_title(f"{s['label']}  IoU={box_iou(s['gt_box'], s['pred_box']):.3f}", fontsize=9)
fig.suptitle("Detection  (green = ground truth, red = prediction)", fontsize=10)
plt.tight_layout(); fig.savefig(os.path.join(OUT, "fig09_pred_vs_gt_boxes.png"), dpi=300, bbox_inches="tight"); plt.close(fig)
print("Saved fig06, fig09 and fig11 in", OUT)
