import numpy as np, pandas as pd, json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, f1_score, precision_recall_fscore_support
from sklearn.preprocessing import label_binarize
from sklearn.manifold import TSNE
# folders produced by train_cv.py / reeval_fp32.py
import sys
R = (sys.argv[1] if len(sys.argv) > 1 else "results/mga_net") + "/"            # run folder with cv_fold_results.csv, predictions, test_features.npz
H = sys.argv[2] if len(sys.argv) > 2 else R + "cv_history.csv"
O = (sys.argv[3] if len(sys.argv) > 3 else "figures") + "/"; import os; os.makedirs(O, exist_ok=True)
C=["AKIEC","BCC","BKL","DF","MEL","NV","VASC"]
plt.rcParams.update({"font.family":"serif","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":300,"figure.dpi":100})
cols=["#0072B2","#D55E00","#009E73","#CC79A7","#E69F00"]
cv=pd.read_csv(R+"cv_fold_results.csv"); hist=pd.read_csv(H)
oof=pd.read_csv(R+"oof_predictions_cls.csv"); tc=pd.read_csv(R+"test_predictions_cls.csv")
det=pd.read_csv(R+"test_predictions_det.csv"); seg=pd.read_csv(R+"test_predictions_seg.csv")
# Fig1 train/val acc & loss
fig,ax=plt.subplots(1,2,figsize=(10,3.8))
for k in range(1,6):
    h=hist[hist.fold==k]
    ax[0].plot(h.epoch,h.train_cls_accuracy,c=cols[k-1],ls="-",label=f"Fold {k} train"); ax[0].plot(h.epoch,h.val_cls_accuracy,c=cols[k-1],ls="--")
    ax[1].plot(h.epoch,h.train_loss,c=cols[k-1]); ax[1].plot(h.epoch,h.val_loss,c=cols[k-1],ls="--")
ax[0].set(xlabel="Epoch",ylabel="Accuracy",title="(a) Classification accuracy"); ax[1].set(xlabel="Epoch",ylabel="Total loss",title="(b) Multi-task loss",ylim=(-0.6,2.6))
ax[0].legend(fontsize=7,title="solid=train, dashed=val",title_fontsize=7); plt.tight_layout(); plt.savefig(O+"fig01_train_curves.png"); plt.close()
# Fig2 boxplots
mets=[("cls_accuracy","Accuracy"),("cls_f1_macro","Macro-F1"),("cls_mcc","MCC"),("seg_dice","Dice"),("seg_iou","IoU"),("det_mAP50","mAP@0.5")]
fig,ax=plt.subplots(1,6,figsize=(12,3.2))
for a,(m,n) in zip(ax,mets):
    a.boxplot(cv[m],widths=.5,patch_artist=True,boxprops=dict(facecolor="#9ecae1")); a.scatter(np.ones(5)+np.random.RandomState(0).uniform(-.08,.08,5),cv[m],c="k",s=12,zorder=3); a.set_title(n); a.set_xticks([])
plt.tight_layout(); plt.savefig(O+"fig02_cv_boxplots.png"); plt.close()
# Fig3 confusion matrix (test, raw + normalised)
cm=confusion_matrix(tc.true_label,tc.pred_label,labels=range(7)); cn=cm/cm.sum(1,keepdims=True)
fig,ax=plt.subplots(1,2,figsize=(11,4.6))
for a,M,t,f in [(ax[0],cm,"(a) Counts","d"),(ax[1],cn,"(b) Row-normalised","0.2f")]:
    im=a.imshow(M,cmap="Blues"); a.set_xticks(range(7)); a.set_yticks(range(7)); a.set_xticklabels(C,rotation=45); a.set_yticklabels(C); a.set(xlabel="Predicted",ylabel="True",title=t)
    for i in range(7):
        for j in range(7): a.text(j,i,format(M[i,j],f),ha="center",va="center",fontsize=8,color="w" if M[i,j]>M.max()/2 else "k")
plt.tight_layout(); plt.savefig(O+"fig03_confusion_matrix.png"); plt.close()
# Fig4 ROC
P=tc[[f"prob_{c}" for c in C]].values; Y=label_binarize(tc.true_label,classes=range(7))
fig,ax=plt.subplots(figsize=(5.5,5)); aucs={}
for i,c in enumerate(C):
    f,t,_=roc_curve(Y[:,i],P[:,i]); aucs[c]=auc(f,t); ax.plot(f,t,label=f"{c} (AUC={aucs[c]:.3f})")
ax.plot([0,1],[0,1],"k:",lw=.8); ax.set(xlabel="False positive rate",ylabel="True positive rate",title=f"One-vs-rest ROC (macro AUC={np.mean(list(aucs.values())):.3f})"); ax.legend(fontsize=7,loc="lower right")
plt.tight_layout(); plt.savefig(O+"fig04_roc.png"); plt.close()
# Fig5 t-SNE
d=np.load(R+"test_features.npz"); Z=TSNE(2,perplexity=30,random_state=0,init="pca").fit_transform(d["features"])
fig,ax=plt.subplots(figsize=(6,5)); pal=["#E69F00","#56B4E9","#009E73","#F0E442","#D55E00","#999999","#CC79A7"]
for i,c in enumerate(C): m=d["labels"]==i; ax.scatter(Z[m,0],Z[m,1],s=8,c=pal[i],label=c,alpha=.8)
ax.legend(markerscale=2,fontsize=7); ax.set(title="t-SNE of encoder features (test set)",xticks=[],yticks=[]); plt.tight_layout(); plt.savefig(O+"fig05_tsne.png"); plt.close()
# Fig7 Dice / IoU dist
fig,ax=plt.subplots(1,2,figsize=(9,3.5))
for a,m,col in [(ax[0],"dice",cols[0]),(ax[1],"iou",cols[2])]:
    a.hist(seg[m],bins=40,color=col); a.axvline(seg[m].mean(),c="k",ls="--",label=f"mean={seg[m].mean():.3f}\nmedian={seg[m].median():.3f}"); a.set(xlabel=m.upper(),ylabel="Images"); a.legend(fontsize=8)
plt.tight_layout(); plt.savefig(O+"fig07_dice_iou_dist.png"); plt.close()
# Fig8 seg learning curve (val Dice)
fig,ax=plt.subplots(figsize=(5.5,3.8))
for k in range(1,6): h=hist[hist.fold==k]; ax.plot(h.epoch,h.val_seg_dice,c=cols[k-1],label=f"Fold {k}")
ax.set(xlabel="Epoch",ylabel="Validation Dice",title="Segmentation learning curve"); ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(O+"fig08_seg_curve.png"); plt.close()
# Fig10 box IoU hist
def iou(r):
    ax1,ay1,ax2,ay2=r.true_x-r.true_w/2,r.true_y-r.true_h/2,r.true_x+r.true_w/2,r.true_y+r.true_h/2
    bx1,by1,bx2,by2=r.pred_x-r.pred_w/2,r.pred_y-r.pred_h/2,r.pred_x+r.pred_w/2,r.pred_y+r.pred_h/2
    iw=max(0,min(ax2,bx2)-max(ax1,bx1)); ih=max(0,min(ay2,by2)-max(ay1,by1)); i=iw*ih; u=r.true_w*r.true_h+r.pred_w*r.pred_h-i; return i/u if u>0 else 0
# check box convention (centre vs corner)
cen=det.apply(iou,axis=1).mean()
det2=det.copy(); 
def iou_c(r):
    a=(r.true_x,r.true_y,r.true_x+r.true_w,r.true_y+r.true_h); b=(r.pred_x,r.pred_y,r.pred_x+r.pred_w,r.pred_y+r.pred_h)
    iw=max(0,min(a[2],b[2])-max(a[0],b[0])); ih=max(0,min(a[3],b[3])-max(a[1],b[1])); i=iw*ih; u=r.true_w*r.true_h+r.pred_w*r.pred_h-i; return i/u if u>0 else 0
cor=det.apply(iou_c,axis=1).mean(); print("mean IoU centre-format",cen,"corner-format",cor,"expected 0.7908")
use=iou if abs(cen-0.7908)<abs(cor-0.7908) else iou_c
ious=det.apply(use,axis=1); print("chosen mean",ious.mean(),"AP50",(ious>=.5).mean())
fig,ax=plt.subplots(figsize=(5.5,3.8)); ax.hist(ious,bins=40,color=cols[1]); ax.axvline(.5,c="k",ls=":"); ax.axvline(ious.mean(),c="k",ls="--",label=f"mean IoU={ious.mean():.3f}"); ax.set(xlabel="Box IoU",ylabel="Images",title=f"Detection IoU (mAP@0.5={(ious>=.5).mean():.3f})"); ax.legend(fontsize=8); plt.tight_layout(); plt.savefig(O+"fig10_det_iou_hist.png"); plt.close()
# Fig12 uncertainty weights
fig,ax=plt.subplots(1,3,figsize=(11,3.3),sharey=True)
for a,w,n in zip(ax,["w_seg","w_cls","w_det"],["Segmentation","Classification","Detection"]):
    for k in range(1,6): h=hist[hist.fold==k]; a.plot(h.epoch,h[w],c=cols[k-1],label=f"Fold {k}")
    a.set(title=n,xlabel="Epoch")
ax[0].set_ylabel("Task weight  exp(-s)"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.savefig(O+"fig12_uncertainty_weights.png"); plt.close()
# Fig13 radar (test)
tm=json.load(open(R+"test_metrics.json")); keys=[("cls_accuracy","Cls Acc"),("cls_f1_macro","Cls F1"),("cls_balanced_acc","Bal Acc"),("seg_dice","Dice"),("seg_iou","IoU"),("seg_specificity","Seg Spec"),("det_mAP50","mAP50"),("det_avg_iou","Box IoU")]
v=[tm[k] for k,_ in keys]; ang=np.linspace(0,2*np.pi,len(v),endpoint=False); v2=v+v[:1]; a2=list(ang)+[ang[0]]
fig=plt.figure(figsize=(5.5,5)); ax=plt.subplot(111,polar=True); ax.plot(a2,v2,c=cols[0]); ax.fill(a2,v2,alpha=.25,color=cols[0]); ax.set_xticks(ang); ax.set_xticklabels([n for _,n in keys],fontsize=8); ax.set_ylim(.5,1); ax.set_title("Multi-task performance (test)",y=1.08)
plt.tight_layout(); plt.savefig(O+"fig13_radar.png"); plt.close()
# Tables
rows=[]
for k,n in [("cls_accuracy","Accuracy"),("cls_precision_macro","Macro precision"),("cls_recall_macro","Macro recall"),("cls_f1_macro","Macro F1"),("cls_mcc","MCC"),("cls_balanced_acc","Balanced acc."),("cls_kappa","Cohen kappa"),("cls_ece","ECE (before calib.)"),("seg_dice","Dice"),("seg_iou","IoU"),("seg_pixel_acc","Pixel acc."),("seg_sensitivity","Sensitivity"),("seg_specificity","Specificity"),("det_mAP50","mAP@0.5"),("det_avg_iou","Mean box IoU"),("det_precision","Precision"),("det_recall","Recall"),("det_f1","F1"),("det_f2","F2"),("det_center_error","Centre error")]:
    rows.append(dict(Metric=n,CV_mean_std=f"{cv[k].mean():.4f} ± {cv[k].std():.4f}",Test_ensemble=f"{tm[k]:.4f}"))
pd.DataFrame(rows).to_csv(O+"table_metrics_cv_test.csv",index=False)
p,r,f,s=precision_recall_fscore_support(oof.true_label,oof.pred_label,labels=range(7),zero_division=0)
Po=oof[[f"logit_{c}" for c in C]].values; Yo=label_binarize(oof.true_label,classes=range(7))
pc=pd.DataFrame(dict(Class=C,Precision=p,Recall=r,F1=f,Support=s,AUC_OOF=[auc(*roc_curve(Yo[:,i],Po[:,i])[:2]) for i in range(7)],AUC_test=[aucs[c] for c in C])).round(3)
pc.to_csv(O+"table_per_class_oof.csv",index=False); print(pc); print(pd.DataFrame(rows).to_string())
