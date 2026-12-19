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
