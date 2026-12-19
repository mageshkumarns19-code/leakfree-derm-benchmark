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




# ======================= EXTERNAL VALIDATION: BCN20000 + PH2 =======================
# Runs the five v6 fold models (full MGA-Net) as an ensemble. No training.
import os, re, glob, json, time
import numpy as np, pandas as pd, cv2, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef,
                             roc_auc_score, confusion_matrix, recall_score, precision_score)

INPUT = os.environ.get("EXT_INPUT", "/kaggle/input")
OUT = os.environ.get("EXT_OUT", "/kaggle/working/external"); os.makedirs(OUT, exist_ok=True)
T_CAL = 2.3309                     # temperature fitted on out-of-fold logits (fp32 re-evaluation)
CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)

# ---------------- checkpoints ----------------
CKPTS = sorted(glob.glob(f"{INPUT}/**/v6-clean-lesion-level-cv/**/fold*_best.pth", recursive=True)) or \
        sorted(glob.glob(f"{INPUT}/**/fold*_best.pth", recursive=True))
assert len(CKPTS) == 5, CKPTS
print("checkpoints:", [os.path.basename(c) for c in CKPTS])

# ---------------- BCN20000 labels ----------------
def map_bcn(row):
    """Map BCN20000 diagnosis text to a HAM10000 class, or None (excluded)."""
    txt = " ".join(str(row.get(c, "")) for c in ["diagnosis", "diagnosis_3", "diagnosis_2"]).lower()
    if "metasta" in txt: return None                       # melanoma metastasis: not a primary lesion
    if "squamous" in txt: return None                      # invasive SCC: no HAM10000 class
    if "melanoma" in txt: return "MEL"
    if "basal cell" in txt: return "BCC"
    if "actinic" in txt or "bowen" in txt: return "AKIEC"
    if "seborrheic" in txt or "lentigo" in txt or "lichenoid" in txt or "solar lentigo" in txt: return "BKL"
    if "dermatofibroma" in txt: return "DF"
    if "vascular" in txt or "hemangioma" in txt or "angioma" in txt or "angiokeratoma" in txt \
            or "pyogenic" in txt: return "VASC"
    if "nevus" in txt or "naevus" in txt: return "NV"
    return None

bcn_meta_f = glob.glob(f"{INPUT}/**/bcn20000/**/metadata.csv", recursive=True) or \
             glob.glob(f"{INPUT}/**/bcn20000/metadata.csv", recursive=True)
bcn = pd.read_csv(bcn_meta_f[0])
bcn_dir = os.path.dirname(bcn_meta_f[0])
print("\nBCN20000 metadata:", len(bcn), "rows")
print("raw 'diagnosis' values:\n", bcn["diagnosis"].fillna("<blank>").value_counts().to_string())
bcn["class_label"] = bcn.apply(map_bcn, axis=1)
mapping = bcn.groupby([bcn["diagnosis"].fillna("<blank>"), bcn["diagnosis_3"].fillna("<blank>")])["class_label"] \
             .agg(lambda s: s.iloc[0]).reset_index().rename(columns={"class_label": "mapped_to"})
mapping["n"] = bcn.groupby([bcn["diagnosis"].fillna("<blank>"), bcn["diagnosis_3"].fillna("<blank>")]).size().values
mapping.to_csv(f"{OUT}/bcn_label_mapping.csv", index=False)
print("\nmapping (diagnosis | diagnosis_3 -> class):\n", mapping.to_string(index=False))
bcn["path"] = bcn["isic_id"].map(lambda i: os.path.join(bcn_dir, f"{i}.jpg"))
bcn = bcn[bcn["class_label"].notna() & bcn["path"].map(os.path.exists)].reset_index(drop=True)
print("\nBCN20000 images used:", len(bcn), " lesions:", bcn["lesion_id"].nunique())
print(bcn["class_label"].value_counts().reindex(CLASS_NAMES).fillna(0).astype(int).to_string())

# ---------------- PH2 ----------------
ph2_txt = glob.glob(f"{INPUT}/**/PH2_dataset.txt", recursive=True)[0]
diag = {}
for line in open(ph2_txt, encoding="latin-1"):
    parts = [p.strip() for p in line.split("||")]
    names = [i for i, p in enumerate(parts) if re.fullmatch(r"IMD\d{3}", p)]
    if not names: continue
    i = names[0]
    vals = [p for p in parts[i + 1:i + 4] if p in ("0", "1", "2")]   # clinical diagnosis 0/1/2
    if vals: diag[parts[i]] = int(vals[0])
img_f = {os.path.basename(os.path.dirname(p)).split("_")[0]: p
         for p in glob.glob(f"{INPUT}/**/*_Dermoscopic_Image/*.bmp", recursive=True)}
msk_f = {os.path.basename(os.path.dirname(p)).split("_")[0]: p
         for p in glob.glob(f"{INPUT}/**/*_lesion/*.bmp", recursive=True)}
ph2 = pd.DataFrame([{"image_id": k, "clinical": diag[k], "path": img_f[k], "mask_path": msk_f[k]}
                    for k in sorted(diag) if k in img_f and k in msk_f])
ph2["class_label"] = np.where(ph2["clinical"] == 2, "MEL", "NV")
print("\nPH2 images used:", len(ph2), " clinical diagnosis counts (0 common nevus, 1 atypical, 2 melanoma):",
      ph2["clinical"].value_counts().sort_index().to_dict())
assert len(ph2) >= 190, "PH2 parsing problem - send this output to Claude"

# ---------------- data ----------------
def box_from_mask(m):
    ys, xs = np.where(m > 0)
    if len(xs) < 10: return np.zeros(4, np.float32), 0.0
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    h, w = m.shape
    return np.array([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h], np.float32), 1.0

class ExtDS(Dataset):
    def __init__(self, df, with_mask): self.df, self.wm = df.reset_index(drop=True), with_mask
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = cv2.imread(r["path"])[:, :, ::-1]
        img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        x = ((img.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)
        out = {"image": torch.from_numpy(np.ascontiguousarray(x)).float()}
        if self.wm:
            m = cv2.imread(r["mask_path"], cv2.IMREAD_GRAYSCALE)
            m = (cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 127).astype(np.uint8)
            b, _ = box_from_mask(m)
            out["mask"] = torch.from_numpy(m.astype(np.float32))[None]; out["box"] = torch.from_numpy(b)
        return out

def top_box(o):
    obj = o["obj_logits"]; B, _, G, _ = obj.shape
    idx = obj.reshape(B, -1).argmax(1); r, c = idx // G, idx % G
    return torch.stack([o["box_pred"][i, :, r[i], c[i]] for i in range(B)]).cpu().numpy()

@torch.no_grad()
def ensemble(df, with_mask):
    dl = DataLoader(ExtDS(df, with_mask), batch_size=32, shuffle=False, num_workers=2)
    LG = MK = BX = None
    for k, ck in enumerate(CKPTS, 1):
        t0 = time.time()
        m = MGANet(num_classes=7, pretrained=False).to(DEVICE)
        m.load_state_dict(torch.load(ck, map_location=DEVICE)); m.eval()
        lg, mk, bx = [], [], []
        for b in dl:
            o = m(b["image"].to(DEVICE).float())
            lg.append(o["cls_logits"].float().cpu().numpy())
            bx.append(top_box(o))
            if with_mask: mk.append(torch.sigmoid(o["mask_logits"]).float().cpu().numpy().astype(np.float16))
        lg, bx = np.concatenate(lg), np.concatenate(bx)
        assert np.isfinite(lg).all(), "non-finite logits"
        LG = lg if LG is None else LG + lg; BX = bx if BX is None else BX + bx
        if with_mask:
            mk = np.concatenate(mk).astype(np.float32); MK = mk if MK is None else MK + mk
        print(f"   model {k}/5 done ({time.time() - t0:.0f}s)")
        del m; torch.cuda.empty_cache()
    n = len(CKPTS)
    return LG / n, (MK / n if with_mask else None), BX / n

def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1); e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        s = (conf > lo) & (conf <= hi)
        if s.any(): e += s.mean() * abs((pred[s] == y[s]).mean() - conf[s].mean())
    return float(e)

def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def cluster_boot(groups, stat, B=1000, seed=0):
    """95% CI by resampling whole lesions (images of one lesion stay together)."""
    rng = np.random.RandomState(seed); g = pd.Series(groups)
    idx_by = g.groupby(g).indices; keys = np.array(list(idx_by))
    vals = []
    for _ in range(B):
        pick = rng.choice(keys, len(keys), replace=True)
        ii = np.concatenate([idx_by[k] for k in pick]); vals.append(stat(ii))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

results = {}
# ================= BCN20000: classification =================
print("\n=== BCN20000 inference ===")
lg, _, _ = ensemble(bcn, False)
P = softmax(lg / T_CAL); y = bcn["class_label"].map(CLASS_NAMES.index).values; p = P.argmax(1)
present = sorted(set(y))
f1m = lambda ii: f1_score(y[ii], p[ii], labels=present, average="macro", zero_division=0)
r = {"n_images": int(len(y)), "n_lesions": int(bcn["lesion_id"].nunique()),
     "accuracy": accuracy_score(y, p), "macro_f1": f1m(np.arange(len(y))),
     "balanced_acc": balanced_accuracy_score(y, p), "mcc": matthews_corrcoef(y, p),
     "macro_auc": roc_auc_score(y, P[:, present], multi_class="ovr", labels=present) if len(present) > 2 else None,
     "ece": ece(P, y)}
r["accuracy_ci"] = cluster_boot(bcn["lesion_id"].values, lambda ii: accuracy_score(y[ii], p[ii]))
r["macro_f1_ci"] = cluster_boot(bcn["lesion_id"].values, f1m)
r["per_class"] = {CLASS_NAMES[c]: {"n": int((y == c).sum()),
                                   "recall": float(recall_score(y == c, p == c, zero_division=0)),
                                   "precision": float(precision_score(y == c, p == c, zero_division=0)),
                                   "f1": float(f1_score(y == c, p == c, zero_division=0)),
                                   "auc": float(roc_auc_score(y == c, P[:, c]))} for c in present}
mel = CLASS_NAMES.index("MEL")
r["melanoma_vs_rest_auc"] = float(roc_auc_score(y == mel, P[:, mel]))
results["BCN20000"] = r
cm = confusion_matrix(y, p, labels=list(range(7)))
pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(f"{OUT}/bcn_confusion_matrix.csv")
pd.DataFrame({"isic_id": bcn["isic_id"], "lesion_id": bcn["lesion_id"], "true": bcn["class_label"],
              "pred": [CLASS_NAMES[i] for i in p], **{f"prob_{c}": P[:, i] for i, c in enumerate(CLASS_NAMES)}}
             ).to_csv(f"{OUT}/bcn_predictions.csv", index=False)

# ================= PH2: segmentation, localization, melanoma vs nevus =================
print("\n=== PH2 inference ===")
lg, mk, bx = ensemble(ph2, True)
P = softmax(lg / T_CAL)
_ds = ExtDS(ph2, True); _it = [_ds[i] for i in range(len(ph2))]
gt_m = np.stack([d["mask"].numpy() for d in _it]); gt_b = np.stack([d["box"].numpy() for d in _it])
pm = (mk > 0.5).astype(np.float32); inter = (pm * gt_m).sum((1, 2, 3)); ps, ts = pm.sum((1, 2, 3)), gt_m.sum((1, 2, 3))
dice = (2 * inter + 1e-6) / (ps + ts + 1e-6); iou = (inter + 1e-6) / (ps + ts - inter + 1e-6)
def biou(a, b):
    a1, a2 = a[:, :2] - a[:, 2:] / 2, a[:, :2] + a[:, 2:] / 2; b1, b2 = b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2
    wh = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None); i = wh[:, 0] * wh[:, 1]
    return i / (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - i + 1e-6)
bi = biou(bx, gt_b)
ymel = (ph2["clinical"] == 2).values; pmel = P[:, mel]; predmel = P.argmax(1) == mel
rng = np.random.RandomState(0); n = len(ph2)
def boot(f, B=2000):
    v = np.array([f(rng.randint(0, n, n)) for _ in range(B)], dtype=float)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
r = {"n_images": int(n), "n_melanoma": int(ymel.sum()),
     "dice": float(dice.mean()), "dice_median": float(np.median(dice)), "iou": float(iou.mean()),
     "dice_ci": boot(lambda ii: dice[ii].mean()),
     "AP50": float((bi >= 0.5).mean()), "AP50_ci": boot(lambda ii: (bi[ii] >= 0.5).mean()), "box_iou": float(bi.mean()),
     "melanoma_auc": float(roc_auc_score(ymel, pmel)),
     "melanoma_auc_ci": boot(lambda ii: roc_auc_score(ymel[ii], pmel[ii]) if ymel[ii].any() and (~ymel[ii]).any() else np.nan),
     "melanoma_sensitivity_argmax": float(predmel[ymel].mean()), "nevus_specificity_argmax": float((~predmel[~ymel]).mean()),
     "pred_class_counts": {c: int((P.argmax(1) == i).sum()) for i, c in enumerate(CLASS_NAMES)}}
results["PH2"] = r
pd.DataFrame({"image_id": ph2["image_id"], "clinical": ph2["clinical"], "dice": dice, "iou": iou, "box_iou": bi,
              "pred": [CLASS_NAMES[i] for i in P.argmax(1)], "prob_MEL": pmel}).to_csv(f"{OUT}/ph2_predictions.csv", index=False)

json.dump(results, open(f"{OUT}/external_metrics.json", "w"), indent=2, default=float)
print("\n" + "=" * 70 + "\nEXTERNAL VALIDATION RESULTS\n" + "=" * 70)
print(json.dumps(results, indent=2, default=lambda v: round(float(v), 4)))
print("\nBCN20000 confusion matrix (rows = true):\n", pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_string())
print("\nDONE ->", OUT, sorted(os.listdir(OUT)))
