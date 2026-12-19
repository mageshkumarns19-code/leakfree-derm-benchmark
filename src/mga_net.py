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


if __name__ == "__main__":
    # Quick smoke test
    model = MGANet(num_classes=7, pretrained=False)
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    for k, v in out.items():
        print(f"{k}: {v.shape}")
