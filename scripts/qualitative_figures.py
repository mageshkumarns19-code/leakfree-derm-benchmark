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
