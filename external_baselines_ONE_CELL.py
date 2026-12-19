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




# ============ EXTERNAL VALIDATION OF THE BASELINES: BCN20000 + PH2 (no training) ============
# Inputs to attach: BCN20000, PH2, and the committed outputs of the five baseline notebooks
# (each contains run_baseline_<name>/fold1..5_best.pth and calibration.json).
import os, re, glob, json, time
import numpy as np, pandas as pd, cv2, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score, matthews_corrcoef,
                             roc_auc_score, confusion_matrix, recall_score, precision_score)

INPUT = os.environ.get("EXT_INPUT", "/kaggle/input")
OUT = os.environ.get("EXT_OUT", "/kaggle/working/external_baselines"); os.makedirs(OUT, exist_ok=True)
CLASS_NAMES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]
SIZE = 224; PRETRAINED = False
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEVICE)
assert DEVICE.type == "cuda" or os.environ.get("ALLOW_CPU"), "GPU is OFF - Settings > Accelerator > GPU T4 x2, then run again"
BASELINES = ["effb3_cls", "resnet50_cls", "swint_cls", "unet_seg", "sganet_mtl"]
HAS_CLS = {"effb3_cls": True, "resnet50_cls": True, "swint_cls": True, "unet_seg": False, "sganet_mtl": True}
HAS_SEG = {"effb3_cls": False, "resnet50_cls": False, "swint_cls": False, "unet_seg": True, "sganet_mtl": True}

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


# ---------------- wrappers (identical to the baseline training script) ----------------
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



def make_model(B):
    if B in ("effb3_cls", "resnet50_cls", "swint_cls"):
        return ClsWrap({"effb3_cls": "efficientnet_b3", "resnet50_cls": "resnet50",
                        "swint_cls": "swin_tiny_patch4_window7_224"}[B]).to(DEVICE)
    if B == "unet_seg": return UNetWrap().to(DEVICE)
    return SGANetWrap().to(DEVICE)

# ---------------- images loaded ONCE into memory (224x224 uint8), reused by every model ----------------
def box_from_mask(m):
    ys, xs = np.where(m > 0)
    if len(xs) < 10: return np.array([0.5, 0.5, 1.0, 1.0], np.float32)
    x1, x2, y1, y2 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    h, w = m.shape
    return np.array([(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h], np.float32)

class LoadDS(Dataset):
    def __init__(self, paths): self.p = list(paths)
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        img = cv2.imread(self.p[i])[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)))

def load_images(paths):
    t0 = time.time()
    X = torch.cat([b for b in DataLoader(LoadDS(paths), batch_size=64, num_workers=4)])
    print(f"   loaded {len(X)} images in {time.time() - t0:.0f}s"); return X        # (N,224,224,3) uint8

_mean = torch.tensor(MEAN).view(1, 3, 1, 1); _std = torch.tensor(STD).view(1, 3, 1, 1)
def to_input(xb):
    x = xb.permute(0, 3, 1, 2).float() / 255.0
    return ((x - _mean) / _std).to(DEVICE)

@torch.no_grad()
def ensemble(B, X, ckpts, want_mask):
    LG = MK = BX = None
    for k, ck in enumerate(ckpts, 1):
        t0 = time.time()
        m = make_model(B); m.load_state_dict(torch.load(ck, map_location=DEVICE)); m.eval()
        lg, mk, bx = [], [], []
        for i in range(0, len(X), 64):
            o = m(to_input(X[i:i + 64]))                      # plain fp32
            lg.append(o["cls_logits"].float().cpu().numpy())
            bx.append(o["box_pred"][:, :, 0, 0].float().cpu().numpy())
            if want_mask: mk.append(torch.sigmoid(o["mask_logits"].float()).cpu().numpy().astype(np.float16))
        lg, bx = np.concatenate(lg), np.concatenate(bx)
        assert np.isfinite(lg).all() and np.isfinite(bx).all(), "non-finite outputs"
        LG = lg if LG is None else LG + lg; BX = bx if BX is None else BX + bx
        if want_mask:
            mk = np.concatenate(mk).astype(np.float32); MK = mk if MK is None else MK + mk
        print(f"   {B}: model {k}/{len(ckpts)} done ({time.time() - t0:.0f}s)")
        del m; torch.cuda.empty_cache()
    n = len(ckpts)
    return LG / n, (MK / n if want_mask else None), BX / n

def biou(a, b):
    a1, a2 = a[:, :2] - a[:, 2:] / 2, a[:, :2] + a[:, 2:] / 2; b1, b2 = b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2
    wh = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None); i = wh[:, 0] * wh[:, 1]
    return i / (a[:, 2] * a[:, 3] + b[:, 2] * b[:, 3] - i + 1e-6)

# ---------------- find checkpoints ----------------
CK, TEMP = {}, {}
for B in BASELINES:
    c = sorted(glob.glob(f"{INPUT}/**/run_baseline_{B}/fold*_best.pth", recursive=True))
    if len(c) != 5:
        print(f"!! {B}: found {len(c)} checkpoints - SKIPPED (attach that notebook's output)"); continue
    CK[B] = c
    cal = os.path.join(os.path.dirname(c[0]), "calibration.json")
    TEMP[B] = float(json.load(open(cal)).get("temperature", 1.0)) if os.path.exists(cal) else 1.0
    print(f"{B}: 5 checkpoints, temperature {TEMP[B]:.3f}")
assert CK, "no baseline checkpoints found under /kaggle/input"

print("\n=== loading BCN20000 and PH2 images ===")
XB = load_images(bcn["path"]) if any(HAS_CLS[b] for b in CK) else None
XP = load_images(ph2["path"])
gt_m = np.stack([(cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) > 127)
                 .astype(np.float32) for p in ph2["mask_path"]])[:, None]
gt_b = np.stack([box_from_mask(m[0]) for m in gt_m])
y = bcn["class_label"].map(CLASS_NAMES.index).values; present = sorted(set(y)); mel = CLASS_NAMES.index("MEL")
ymel = (ph2["clinical"] == 2).values; n = len(ph2)

ALL, rows = {}, []
for B in CK:
    print(f"\n################ {B} ################")
    od = os.path.join(OUT, B); os.makedirs(od, exist_ok=True); R = {"temperature": TEMP[B]}
    if HAS_CLS[B]:
        lg, _, _ = ensemble(B, XB, CK[B], False)
        P = softmax(lg / TEMP[B]); p = P.argmax(1)
        f1m = lambda ii: f1_score(y[ii], p[ii], labels=present, average="macro", zero_division=0)
        r = {"n_images": int(len(y)), "accuracy": accuracy_score(y, p), "macro_f1": f1m(np.arange(len(y))),
             "balanced_acc": balanced_accuracy_score(y, p), "mcc": matthews_corrcoef(y, p),
             "macro_auc": roc_auc_score(y, P[:, present], multi_class="ovr", labels=present), "ece": ece(P, y),
             "melanoma_vs_rest_auc": float(roc_auc_score(y == mel, P[:, mel]))}
        r["accuracy_ci"] = cluster_boot(bcn["lesion_id"].values, lambda ii: accuracy_score(y[ii], p[ii]))
        r["macro_f1_ci"] = cluster_boot(bcn["lesion_id"].values, f1m)
        r["per_class"] = {CLASS_NAMES[c]: {"n": int((y == c).sum()),
                                           "recall": float(recall_score(y == c, p == c, zero_division=0)),
                                           "f1": float(f1_score(y == c, p == c, zero_division=0)),
                                           "auc": float(roc_auc_score(y == c, P[:, c]))} for c in present}
        R["BCN20000"] = r
        pd.DataFrame(confusion_matrix(y, p, labels=list(range(7))), index=CLASS_NAMES, columns=CLASS_NAMES
                     ).to_csv(f"{od}/bcn_confusion_matrix.csv")
        pd.DataFrame({"isic_id": bcn["isic_id"], "lesion_id": bcn["lesion_id"], "true": bcn["class_label"],
                      "pred": [CLASS_NAMES[i] for i in p], **{f"prob_{c}": P[:, i] for i, c in enumerate(CLASS_NAMES)}}
                     ).to_csv(f"{od}/bcn_predictions.csv", index=False)
    lg, mk, bx = ensemble(B, XP, CK[B], HAS_SEG[B])
    rng = np.random.RandomState(0)
    def boot(f, nb=2000):
        v = np.array([f(rng.randint(0, n, n)) for _ in range(nb)], dtype=float)
        return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    r = {"n_images": int(n)}; pc = {"image_id": ph2["image_id"], "clinical": ph2["clinical"]}
    if HAS_SEG[B]:
        pm = (mk > 0.5).astype(np.float32); inter = (pm * gt_m).sum((1, 2, 3)); ps, ts = pm.sum((1, 2, 3)), gt_m.sum((1, 2, 3))
        dice = (2 * inter + 1e-6) / (ps + ts + 1e-6); iou = (inter + 1e-6) / (ps + ts - inter + 1e-6)
        mbox = np.stack([box_from_mask(m[0] > 0.5) for m in mk]); bm = biou(mbox, gt_b)
        r.update({"dice": float(dice.mean()), "dice_median": float(np.median(dice)), "iou": float(iou.mean()),
                  "dice_ci": boot(lambda ii: dice[ii].mean()),
                  "mask_box_AP50": float((bm >= 0.5).mean()), "mask_box_AP50_ci": boot(lambda ii: (bm[ii] >= 0.5).mean()),
                  "mask_box_iou": float(bm.mean())})
        pc.update({"dice": dice, "iou": iou, "mask_box_iou": bm})
    if B == "sganet_mtl":                                        # SGA-Net also has a box-regression head
        bh = biou(bx, gt_b)
        r.update({"head_box_AP50": float((bh >= 0.5).mean()), "head_box_AP50_ci": boot(lambda ii: (bh[ii] >= 0.5).mean()),
                  "head_box_iou": float(bh.mean())}); pc["head_box_iou"] = bh
    if HAS_CLS[B]:
        P = softmax(lg / TEMP[B]); pmel = P[:, mel]; predmel = P.argmax(1) == mel
        r.update({"melanoma_auc": float(roc_auc_score(ymel, pmel)),
                  "melanoma_auc_ci": boot(lambda ii: roc_auc_score(ymel[ii], pmel[ii]) if ymel[ii].any() and (~ymel[ii]).any() else np.nan),
                  "melanoma_sensitivity_argmax": float(predmel[ymel].mean()),
                  "nevus_specificity_argmax": float((~predmel[~ymel]).mean())})
        pc.update({"pred": [CLASS_NAMES[i] for i in P.argmax(1)], "prob_MEL": pmel})
    R["PH2"] = r; pd.DataFrame(pc).to_csv(f"{od}/ph2_predictions.csv", index=False)
    json.dump(R, open(f"{od}/external_metrics.json", "w"), indent=2, default=float); ALL[B] = R
    b_, p_ = R.get("BCN20000", {}), R["PH2"]
    rows.append({"network": B, "BCN_macro_f1": b_.get("macro_f1"), "BCN_accuracy": b_.get("accuracy"),
                 "BCN_macro_auc": b_.get("macro_auc"), "BCN_mel_auc": b_.get("melanoma_vs_rest_auc"),
                 "PH2_dice": p_.get("dice"), "PH2_mask_box_AP50": p_.get("mask_box_AP50"),
                 "PH2_head_box_AP50": p_.get("head_box_AP50"), "PH2_mel_auc": p_.get("melanoma_auc")})
    pd.DataFrame(rows).to_csv(f"{OUT}/summary_external_baselines.csv", index=False)

json.dump(ALL, open(f"{OUT}/external_metrics_all.json", "w"), indent=2, default=float)
print("\n" + "=" * 70 + "\nEXTERNAL VALIDATION OF BASELINES\n" + "=" * 70)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\nDONE ->", OUT)
