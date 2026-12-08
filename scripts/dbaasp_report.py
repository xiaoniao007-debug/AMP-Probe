import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from ampbench.eval import aac_matrix, composition_probe_auc
results=root/"results"
out=results/"review"
out.mkdir(exist_ok=True)
cols=pq.read_table(root/"data/modeling_ready/application_mic.parquet").to_pydict()
comps=aac_matrix(cols["sequence"])
model_names={"aac_lr":"Composition + LR","esm_mlp":"ESM-2 + MLP","esm_fused_adv":"AmpDebias"}
colors=["#716e79","#aa99cb","#5b4785"]
splits=["random","homology","species","temporal"]
metrics=[]
probes=[]
paired=[]
quart=[]
prec=[]
rng=np.random.default_rng(1)
def csvout(name,rows):
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def paired_boot(y,a,b):
    point=roc_auc_score(y,a)-roc_auc_score(y,b)
    pos,neg=np.flatnonzero(y==1),np.flatnonzero(y==0)
    _,ai=np.unique(a,return_inverse=True)
    _,bi=np.unique(b,return_inverse=True)
    an,bn=int(ai.max())+1,int(bi.max())+1
    def auc(group,n,p,q):
        x=np.bincount(group[p],minlength=n)
        z=np.bincount(group[q],minlength=n)
        return np.sum(x*(np.cumsum(z)-.5*z))/(len(p)*len(q))
    reps=[]
    for _ in range(2000):
        p,q=rng.choice(pos,len(pos)),rng.choice(neg,len(neg))
        reps.append(auc(ai,an,p,q)-auc(bi,bn,p,q))
    reps=np.asarray(reps)
    lo,hi=np.quantile(reps,[.025,.975])
    return dict(delta=point,ci_low=lo,ci_high=hi,
                p=(1+np.count_nonzero(np.abs(reps-reps.mean())>=abs(point)))/(len(reps)+1))

for split in splits:
    sp="split_"+split
    with np.load(results/f"dbaasp_application_mic_F_F_{sp}_esm2_t12_35M_UR50D.npz") as f:
        y,i=f["y_true"],f["test_indices"]
        n=len(i)
        avg={}
        for m in model_names:
            scores=f[m]
            avg[m]=scores.mean(axis=0)
            for seed,ss in enumerate(scores):
                metrics.append(dict(split=split,model=m,seed=seed,AUROC=roc_auc_score(y,ss)))

            probes.append(dict(split=split,model=m,**composition_probe_auc(
                [cols["sequence"][j] for j in i],avg[m],y)))
            if split=="random":
                order=np.argsort(-avg[m],kind="stable")
                for k in [100,200,500,1000,n]:
                    prec.append(dict(model=m,k=k,precision=float(y[order[:k]].mean())))
        a,b=avg["esm_fused_adv"],avg["esm_mlp"]
        paired.append(dict(split=split,stratum="all",n=n,**paired_boot(y,a,b)))
        center=comps[np.asarray(cols[sp])=="train"].mean(axis=0)
        dist=1-(comps[i]@center)/(np.linalg.norm(comps[i],axis=1)*np.linalg.norm(center)+1e-12)
        edges=np.quantile(dist,[.25,.5,.75])
        quarter=np.searchsorted(edges,dist,side="right")
        for q in range(4):
            sel=quarter==q
            quart.append(dict(split=split,quartile=q+1,n=int(sel.sum()),
                              esm_mlp=roc_auc_score(y[sel],b[sel]),
                              ampdebias=roc_auc_score(y[sel],a[sel])))
            paired.append(dict(split=split,stratum=f"Q{q+1}",n=int(sel.sum()),**paired_boot(y[sel],a[sel],b[sel])))
csvout("dbaasp_refit_auroc.csv",metrics)
csvout("dbaasp_refit_composition.csv",probes)
csvout("dbaasp_refit_precision.csv",prec)
csvout("dbaasp_refit_paired.csv",paired)
csvout("dbaasp_refit_quartiles.csv",quart)
plt.rcParams.update({"font.family":["Arial","Liberation Sans","DejaVu Sans"],
                     "font.size":8,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.color":"#e8e9ef","pdf.fonttype":42})
fig,axs=plt.subplots(1,3,figsize=(10,2.8),layout="constrained")
for j,(m,c) in enumerate(zip(model_names,colors)):
    v=[r["AUROC"] for r in metrics if r["model"]==m]
    axs[0].errorbar(np.mean(v),j,xerr=np.std(v),color=c,marker="o",capsize=2)
    for k,metric in enumerate(["composition_R2","probe_AUC","AUC_residual"]):
        v=[r[metric] for r in probes if r["model"]==m]
        axs[1].scatter(np.mean(v),k+.12*(j-1),color=c,s=20)
    p=[r for r in prec if r["model"]==m][:4]
    axs[2].plot([r["k"] for r in p],[r["precision"] for r in p],marker="o",color=c,
                label=model_names[m],linewidth=1)
axs[0].set_yticks(range(3),list(model_names.values()))
axs[0].invert_yaxis();axs[0].axvline(.5,ls="--",color=colors[0]);axs[0].set_xlabel("AUROC")
axs[1].set_yticks(range(3),["Composition R²","Probe AUROC","Residual AUROC"])
axs[1].invert_yaxis();axs[1].set_xlim(0,1.02)
axs[2].axhline(prec[4]["precision"],ls="--",color=colors[0])
axs[2].set_xscale("log");axs[2].set_xticks([100,200,500,1000],[100,200,500,1000])
axs[2].set_ylabel("Precision@K");axs[2].set_xlabel("K");axs[2].legend(fontsize=7,frameon=False)
for ax,tag in zip(axs,"ABC"):
    ax.set_title(tag,loc="left",fontweight="bold")
fig.savefig(out/"Figure_8_corrected.pdf",bbox_inches="tight")
fig.savefig(out/"Figure_8_corrected_600dpi.tiff",dpi=600,bbox_inches="tight",pil_kwargs={"compression":"tiff_lzw"})
plt.close(fig)
