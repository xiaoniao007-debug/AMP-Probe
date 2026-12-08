import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

root=Path(__file__).resolve().parents[1]
results=root/"results"
out=results/"review"
out.mkdir(exist_ok=True)
encoders=["esm2_t6_8M_UR50D","esm2_t12_35M_UR50D","esm2_t33_650M_UR50D"]
splits=["random","homology","species","temporal"]
colours=["#716e79","#5b4785","#aa99cb","#cc8d91"]
plt.rcParams.update({"font.family":["Arial","Liberation Sans","DejaVu Sans"],"font.size":9,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.grid":True,"grid.color":"#e8e9ef","pdf.fonttype":42})

def csvout(name, rows):
    if not rows:
        return
    with (out/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def export(fig,name):
    fig.savefig(out/(name+".pdf"),bbox_inches="tight")
    fig.savefig(out/(name+"_600dpi.tiff"),dpi=600,bbox_inches="tight",
                pil_kwargs={"compression":"tiff_lzw"})
    plt.close(fig)

paths=[results/f"crossdomain_signif_{e}.json" for e in encoders]
if all(p.exists() for p in paths):
    rows=[]
    for name,p in zip(("t6","t12","t33"),paths):
        d=json.loads(p.read_text())
        assert d["seeds"]==list(range(5)) and d["bootstrap"]==10000
        for dataset,r in d["external_to_ours"].items():
            rows.append(dict(direction="A",encoder=name,dataset=dataset,model="ESM-2 + MLP",**r))
        for m,ds in d["ours_to_external"].items():
            for dataset,r in ds.items():
                rows.append(dict(direction="B",encoder=name,dataset=dataset,
                                 model={"esm_mlp":"ESM-2 + MLP","esm_adv":"ESM-2 + MLP + adv"}[m],**r))
    assert len(rows)==18
    csvout("table_S9_corrected.csv",rows)
    fig,axes=plt.subplots(1,2,figsize=(9,3.35),layout="constrained")
    markers={"AMPlify":"o","DAMP":"D"}
    for i,(ax,direction) in enumerate(zip(axes,"AB")):
        data=[r for r in rows if r["direction"]==direction]
        groups=["AMPlify","DAMP"] if direction=="A" else ["t6","t12","t33"]
        key="dataset" if direction=="A" else "encoder"
        for j,g in enumerate(groups):
            rr=[r for r in data if r[key]==g]
            for y,r in zip(j+np.linspace(-.26,.26,len(rr)),rr):
                color=(colours[(0,2,1)[("t6","t12","t33").index(r["encoder"])]]
                       if direction=="A" else colours[2 if r["model"]=="ESM-2 + MLP" else 1])
                lo,hi=r["ci"]
                ax.hlines(y,lo,hi,color=color,linewidth=1)
                ax.vlines([lo,hi],y-.025,y+.025,color=color,linewidth=1)
                ax.scatter(r["gap"],y,marker=markers[r["dataset"]] if direction=="B" else "o",
                           color=color,s=20,zorder=3)
        ax.set_yticks(range(len(groups)),groups)
        ax.set_ylim(len(groups)-.55,-.45)
        if direction=="B":
            ax.axvline(0,color=colours[0],linestyle="--",linewidth=.9)
        ax.set_xlabel("ΔAUROC (home − target)")
        ax.set_title(direction,loc="left",fontweight="bold")
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([],[],marker="o",linestyle="",color=colours[(0,2,1)[i]],label=e)
                            for i,e in enumerate(("t6","t12","t33"))],loc="lower center",bbox_to_anchor=(.5,1.02),ncol=3,frameon=False)
    handles=[Line2D([],[],marker="o",linestyle="",color=colours[i],label=m)
             for i,m in [(2,"ESM-2 + MLP"),(1,"ESM-2 + MLP + adv")]]
    handles += [Line2D([],[],marker=v,linestyle="",color=colours[0],label=k) for k,v in markers.items()]
    axes[1].legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=7)
    export(fig,"Figure_6_corrected")

rows=[]
for pattern in ("corrected_classification_*.json", "ablation_classification_*.json", "dbaasp_application_mic_*.json"):
    for f in sorted(results.glob(pattern)):
        d = json.loads(f.read_text())
        for model, records in d["models"].items():
            for record in records:
                rows.append(dict(table=d["table"], split=d["split"], encoder=d["encoder"],
                                 protocol=d["protocol"], model=model, **record))

csvout("corrected_per_seed_metrics.csv",rows)

def get(encoder,split):
    return results/f"corrected_classification_realneg_C_C_split_{split}_{encoder}.npz"
if (all(get(e,s).exists() for e in encoders[1:] for s in splits) and
    all((results/f"ablation_classification_realneg_C_C_split_{s}_{encoders[2]}.json").exists() for s in splits)):
    rows=[]
    rng=np.random.default_rng(1)
    def weighted_auc(group, n, pi, ni):
        pos_w=np.bincount(group[pi],minlength=n)
        neg_w=np.bincount(group[ni],minlength=n)
        return np.sum(pos_w*(np.cumsum(neg_w)-.5*neg_w))/(len(pi)*len(ni))
    for s in splits:
        with np.load(get(encoders[1],s)) as l, np.load(get(encoders[2],s)) as h:
            y=h["y_true"]
            np.testing.assert_array_equal(l["test_indices"],h["test_indices"])
            pos,neg=np.where(y==1)[0],np.where(y==0)[0]
            for i,(a,b) in enumerate(zip(l["esm_fused_adv"],h["esm_fused_adv"])):
                t12,t33=roc_auc_score(y,a),roc_auc_score(y,b)
                _, ag=np.unique(a,return_inverse=True)
                _, bg=np.unique(b,return_inverse=True)
                an,bn=int(ag.max())+1,int(bg.max())+1
                dist=[]
                for _ in range(2000):
                    pi,ni=rng.choice(pos,len(pos)),rng.choice(neg,len(neg))
                    dist.append(weighted_auc(bg,bn,pi,ni)-weighted_auc(ag,an,pi,ni))
                lo,hi=np.quantile(dist,[.025,.975])
                rows.append(dict(split=s,seed=i,t12=t12,t33=t33,delta=t33-t12,ci_low=lo,ci_high=hi))
    csvout("table_S6_encoder_bootstrap_corrected.csv",rows)
    allrows=list(csv.DictReader((out/"corrected_per_seed_metrics.csv").open()))
    features=[]
    for s in splits:
        rec={"split":s}
        for k,m in zip(("F0","F1","F2"),("f0_width128","esm_fused_adv","f2_scaled_ph")):
            r=[float(x["AUROC"]) for x in allrows if x["split"]=="split_"+s and
               x["table"]=="classification_realneg" and x["encoder"]==encoders[2] and x["model"]==m]
            assert len(r)==5
            rec[k]=float(np.mean(r))
        features.append(rec)
    csvout("table_S7_features_corrected.csv",features)
    fig=plt.figure(figsize=(9,5.2),layout="constrained")
    gs=fig.add_gridspec(2,4)
    a,b=fig.add_subplot(gs[0,:2]),fig.add_subplot(gs[0,2:])
    for j,s in enumerate(splits):
        rr=[r for r in rows if r["split"]==s]
        u,v=(np.mean([r[k] for r in rr]) for k in ("t12","t33"))
        a.plot((u,v),(j,j),color=colours[0],linewidth=1)
        a.scatter((u,v),(j,j),color=[colours[2],colours[1]],zorder=3)
        d=features[j]
        b.scatter(np.array([0,1])+(j-1.5)*.07,[d["F1"]-d["F0"],d["F2"]-d["F1"]],
                  color=colours[j],label=s.title(),zorder=3)
        ax=fig.add_subplot(gs[1,j])
        for r in rr:
            clr=colours[1] if r["ci_low"]>0 or r["ci_high"]<0 else colours[0]
            ax.vlines(r["seed"],r["ci_low"],r["ci_high"],color=clr)
            ax.scatter(r["seed"],r["delta"],color=clr,s=14,zorder=3)
        ax.axhline(0,color=colours[0],linestyle="--",linewidth=.8)
        ax.set_title(s.title() if j else "C · "+s.title())
        ax.set_xlabel("Training seed")
        ax.set_xticks(range(5))
        ax.set_ylim(min(min(r["ci_low"] for r in rows),0)-.002,max(max(r["ci_high"] for r in rows),0)+.002)
        if j==0:
            ax.set_ylabel("ΔAUROC (t33 − t12)")
    a.set_title("A",loc="left",fontweight="bold")
    a.set_yticks(range(4),[s.title() for s in splits])
    a.invert_yaxis()
    a.set_xlabel("AUROC (five-seed mean)")
    from matplotlib.lines import Line2D
    a.legend(handles=[Line2D([],[],marker="o",linestyle="",color=c,label=k)
                      for c,k in [(colours[2],"t12"),(colours[1],"t33")]],
             frameon=False,fontsize=7)
    b.set_title("B",loc="left",fontweight="bold")
    b.set_xticks([0,1],["F1 − F0","F2 − F1"])
    b.axhline(0,linestyle="--",color=colours[0],linewidth=.8)
    b.set_ylabel("ΔAUROC")
    b.legend(frameon=False,ncol=2,fontsize=7)
    export(fig,"Figure_5_corrected")
print(f"Review outputs: {out}",flush=True)
