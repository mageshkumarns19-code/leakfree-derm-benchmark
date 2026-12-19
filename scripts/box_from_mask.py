import os, glob, json, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, balanced_accuracy_score, cohen_kappa_score)

N_FOLDS, SEED, BATCH_SIZE = 5, 42, 32
DEVICE = device
OUT_DIR = "/kaggle/working/mga_box_from_mask"; os.makedirs(OUT_DIR, exist_ok=True)

ck = sorted(glob.glob("/kaggle/input/**/fold*_best.pth", recursive=True))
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



# ================= MGA-Net boxes taken from its own predicted mask (no retraining) =================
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
    m = MGANet(num_classes=7, pretrained=False).to(DEVICE); m.load_state_dict(torch.load(CKPTS[k], map_location=DEVICE))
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
    m = MGANet(num_classes=7, pretrained=False).to(DEVICE); m.load_state_dict(torch.load(CKPTS[k], map_location=DEVICE))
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
