"""
reeval_fp32.py  --  re-evaluate the v6 fold models in full precision (NO retraining, ~10 minutes)

Why: in run v6 a few images gave NaN outputs because evaluation ran in fp16. That made the fitted
temperature NaN and broke the test classification metrics.  The trained weights are fine.

Kaggle steps
  1. New notebook (or a new cell at the END of the existing one is NOT possible, the old session is gone), so:
     File -> New notebook, accelerator GPU T4 x2.
  2. Add Input: (a) "Fused HAM10000 Multi-Task Dataset"  (b) "mga-manifest-v3"
                (c) Add Input -> "Notebook Output Files" -> your notebook8403382dce -> Version 6
     (the checkpoints fold1_best.pth ... fold5_best.pth come from (c))
  3. Cell 1:  !pip install -q timm
  4. Cell 2:  paste mga_net.py content (the MGANet model cell: everything incl. the smoke test is fine)
  5. Cell 3:  paste loader_v3.py
  6. Cell 4:  paste THIS file and run.
Outputs: /kaggle/working/run_full_fp32/*   (same file names as before)
"""
import os, glob, json, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             matthews_corrcoef, balanced_accuracy_score, cohen_kappa_score)

N_FOLDS, SEED, BATCH_SIZE = 5, 42, 32
DEVICE = device
OUT_DIR = "/kaggle/working/run_full_fp32"; os.makedirs(OUT_DIR, exist_ok=True)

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


# ----------------------------------------------------------------- recompute the SAME folds as v6
cv_pool = manifest[manifest["split"].isin(["train", "validation"])].reset_index(drop=True)
strat = cv_pool["class_label"].astype(str)
folds = list(StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
             .split(cv_pool, strat, groups=cv_pool["lesion_id"].astype(str)))
val_ds = LesionDataset(cv_pool, BASE, split="train", augment=False); val_ds.df = cv_pool; val_ds.augment = False

fold_rows, oof_rows, oof_lg, oof_lb = [], [], [], []
for k, (tr, va) in enumerate(folds, start=1):
    print(f"FOLD {k}: val={len(va)}")
    m = MGANet(num_classes=7, pretrained=False).to(DEVICE); m.load_state_dict(torch.load(CKPTS[k], map_location=DEVICE))
    R = infer(m, DataLoader(Subset(val_ds, va), batch_size=BATCH_SIZE, num_workers=2))
    res = full_metrics(R); res["fold"] = k; fold_rows.append(res)
    oof_lg.append(R["logit"]); oof_lb.append(R["label"])
    for i, lab, lg in zip(R["id"], R["label"], R["logit"]):
        oof_rows.append({"fold": k, "image_id": i, "true_label": int(lab), "pred_label": int(lg.argmax()),
                         **{f"logit_{c}": float(x) for c, x in zip(CLASS_NAMES, lg)}})
    print("   ", {a: round(b, 4) for a, b in res.items() if a in ("cls_accuracy", "cls_f1_macro", "cls_balanced_acc", "seg_dice", "det_mAP50")})
    del m; torch.cuda.empty_cache()

df = pd.DataFrame(fold_rows); df.to_csv(os.path.join(OUT_DIR, "cv_fold_results.csv"), index=False)
pd.DataFrame(oof_rows).to_csv(os.path.join(OUT_DIR, "oof_predictions_cls.csv"), index=False)
print("\n5-FOLD SUMMARY (mean +/- std)")
for c in df.columns:
    if c != "fold": print(f"  {c:22s} {df[c].mean():.4f} +/- {df[c].std():.4f}")

OL, OB = np.concatenate(oof_lg), np.concatenate(oof_lb); assert np.isfinite(OL).all(), "still non-finite logits"
T = fit_temperature(OL, OB)
calib = {"temperature": T, "ece_before": ece_score(torch.softmax(torch.tensor(OL), 1).numpy(), OB),
         "ece_after": ece_score(torch.softmax(torch.tensor(OL / T), 1).numpy(), OB)}
json.dump(calib, open(os.path.join(OUT_DIR, "calibration.json"), "w"), indent=2); print("\ncalibration:", calib)

# ----------------------------------------------------------------- TEST: 5-model ensemble
test_df = manifest[manifest["split"] == "test"].reset_index(drop=True)
test_ds = LesionDataset(test_df, BASE, split="test", augment=False); test_ds.df = test_df
tl = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=2)
S = {"logit": 0, "mask": 0, "box": 0}; first = None
for k in range(1, N_FOLDS + 1):
    print(f"TEST with fold-{k} model")
    m = MGANet(num_classes=7, pretrained=False).to(DEVICE); m.load_state_dict(torch.load(CKPTS[k], map_location=DEVICE))
    R = infer(m, tl, want_feat=(k == 1))
    for a in S: S[a] = S[a] + R[a].astype(np.float32)
    if k == 1: first = R
    del m; torch.cuda.empty_cache()
R = dict(first); [R.__setitem__(a, S[a] / N_FOLDS) for a in S]
tm = full_metrics(R, T=T); json.dump(tm, open(os.path.join(OUT_DIR, "test_metrics.json"), "w"), indent=2)
print("\nTEST (5-model ensemble, temperature-scaled)")
for a, b in tm.items(): print(f"  {a:22s} {b:.4f}")

P = torch.softmax(torch.tensor(R["logit"] / T), 1).numpy(); ids = R["id"]
pd.DataFrame([{"image_id": ids[i], "true_label": int(R["label"][i]), "pred_label": int(P[i].argmax()),
               **{f"prob_{c}": float(p) for c, p in zip(CLASS_NAMES, P[i])}} for i in range(len(ids))]
             ).to_csv(os.path.join(OUT_DIR, "test_predictions_cls.csv"), index=False)
sg = []
for i in range(len(ids)):
    p = (R["mask"][i, 0] > 0.5).astype(np.float32); t = R["mtrue"][i, 0].astype(np.float32); it = (p*t).sum(); u = p.sum()+t.sum()
    sg.append({"image_id": ids[i], "dice": (2*it+1e-6)/(u+1e-6), "iou": (it+1e-6)/(u-it+1e-6)})
pd.DataFrame(sg).to_csv(os.path.join(OUT_DIR, "test_predictions_seg.csv"), index=False)
pd.DataFrame([{"image_id": ids[i], **{f"true_{a}": float(R["btrue"][i][j]) for j, a in enumerate("xywh")},
               **{f"pred_{a}": float(R["box"][i][j]) for j, a in enumerate("xywh")}} for i in range(len(ids)) if R["bvalid"][i]]
             ).to_csv(os.path.join(OUT_DIR, "test_predictions_det.csv"), index=False)
np.savez(os.path.join(OUT_DIR, "test_features.npz"), features=first["feat"], labels=R["label"], image_ids=ids)
print("\nDONE ->", OUT_DIR); print(sorted(os.listdir(OUT_DIR)))
