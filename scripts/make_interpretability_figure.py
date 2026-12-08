import os, csv, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = str(__import__("pathlib").Path(__file__).resolve().parents[1]); RES = os.path.join(BASE, "results")
AA = "ACDEFGHIKLMNPQRSTVWY"; amap = {a: i for i, a in enumerate(AA)}
INK, NAVY, RED, GREY = "#1a1f2b", "#1f3b73", "#c0392b", "#5a6472"

pca = pd.read_csv(os.path.join(RES, "figure_data", "biological_pca.csv"))
summ = pd.read_csv(os.path.join(RES, "figure_data", "biological_pca_summary.csv"))
sv = dict(zip(summ["metric"], summ["value"]))

df = pd.DataFrame(pq.read_table(os.path.join(BASE, "data", "modeling_ready",
                                             "regression_ready.parquet")).to_pydict())
def aac(s):
    s = str(s).replace("X", ""); n = max(len(s), 1); v = np.zeros(20)
    for ch in s:
        if ch in amap: v[amap[ch]] += 1
    return v / n
A = np.stack(df["sequence"].astype(str).map(aac).values)
dm = np.array([(float(x) if x is not None else np.nan) for x in df["delta_mic"]])
seqs = np.asarray(df["sequence"].astype(str).values)
splits = {"split_random": "Random", "split_homology": "Homology",
          "split_species": "Species", "split_temporal": "Temporal"}
DIST_THR, DIFF_THR = 0.08, 1.5

fig, axes = plt.subplots(1, 4, figsize=(19.5, 4.4), dpi=300,
                         gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
fig.subplots_adjust(left=0.045, right=0.99, bottom=0.14, top=0.90, wspace=0.28)

def panel_label(ax, s):
    ax.text(-0.10, 1.07, s, transform=ax.transAxes, size=15, weight="bold", color=INK)

ax = axes[0]
neg = pca[pca["activity"] == 0]; pos = pca[pca["activity"] == 1]
ax.scatter(neg["PC1"], neg["PC2"], s=1.5, c="#4C72B0", alpha=0.25, lw=0,
           label="non-AMP", rasterized=True)
ax.scatter(pos["PC1"], pos["PC2"], s=1.5, c=RED, alpha=0.30, lw=0,
           label="AMP", rasterized=True)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title(f"Activity (AMP red): AUC(PC1$\\to$AMP)={sv['PC1_AUC_to_AMP']:.2f}", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper right", markerscale=4)
panel_label(ax, "a")

ax = axes[1]
tiers = sorted(pca.loc[pca["activity"] == 1, "source_tier"].unique())
tier_colors = {t: c for t, c in zip(tiers, [NAVY, "#e0a458", "#2e7d32"])}
tier_names = {t: f"tier {int(t)}" for t in tiers}

if set(tiers) <= {-1, 0, 1, 2}:
    tier_names = {-1: "non-AMP (neg)", 0: "AMP natural", 1: "AMP synth other", 2: "AMP synth patent"}
for t in tiers:
    sub = pca[(pca["activity"] == 1) & (pca["source_tier"] == t)]
    ax.scatter(sub["PC1"], sub["PC2"], s=1.5, c=tier_colors[t], alpha=0.30, lw=0,
               label=tier_names[t], rasterized=True)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title("Source tier of AMPs (intermixed)", fontsize=10)
ax.legend(frameon=False, fontsize=7.5, loc="upper right", markerscale=4)
panel_label(ax, "b")

ax = axes[2]
sc = ax.scatter(pca["PC1"], pca["PC2"], s=1.5, c=pca["length"], cmap="viridis",
                alpha=0.35, lw=0, rasterized=True)
cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
cb.set_label("Sequence length (aa)", fontsize=8); cb.ax.tick_params(labelsize=7)
ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
ax.set_title("Length tracks PC1 (compositional axis)", fontsize=10)
panel_label(ax, "c")

ax = axes[3]
rng = np.random.RandomState(0)
cliff_rows, bg_rows, report = [], [], {}
for k, (sc_, sn) in enumerate(splits.items()):
    m = (df[sc_] == "test") & df["has_delta"] & ~np.isnan(dm)
    idx = np.where(m.values)[0]; n = len(idx)
    a = A[idx]; d = dm[idx]; sq = np.asarray(seqs[idx])
    ncliff = nstrain = 0
    if n > 1:
        G = a @ a.T
        D = np.sqrt(np.maximum(G.diagonal()[:, None] + G.diagonal()[None, :] - 2 * G, 0.0))
        diff = np.abs(d[:, None] - d[None, :]); iu = np.triu_indices(n, 1)
        sameseq = (sq[iu[0]] == sq[iu[1]])
        nstrain = int(((diff[iu] > DIFF_THR) & sameseq).sum())
        cm = (D[iu] < DIST_THR) & (diff[iu] > DIFF_THR) & (~sameseq)
        ncliff = int(cm.sum())

        sel = rng.choice(n, size=min(n, 2500), replace=False)
        Dd = D[np.ix_(sel, sel)]; dd = diff[np.ix_(sel, sel)]
        sqs = sq[sel]; dseq = (sqs[:, None] != sqs[None, :])
        cm2 = (Dd < DIST_THR) & (dd > DIFF_THR) & dseq
        iu2 = np.triu_indices(Dd.shape[0], 1)
        xs, ys, cc = Dd[iu2], dd[iu2], cm2[iu2]
        ax.scatter(xs[~cc], ys[~cc], s=2, color="#4C72B0", alpha=0.10, lw=0, rasterized=True)
        ax.scatter(xs[cc], ys[cc], s=9, color=RED, alpha=0.8, lw=0,
                   label="true cliff (diff. seq.)" if k == 0 else None, zorder=3)

        ci = np.where(cc)[0]
        for j in ci:
            cliff_rows.append((sn, round(float(xs[j]), 4), round(float(ys[j]), 2), 1))
        bgi = rng.choice(len(xs), size=min(6000, len(xs)), replace=False)
        for j in bgi:
            if not cc[j]:
                bg_rows.append((sn, round(float(xs[j]), 4), round(float(ys[j]), 2), 0))
    report[sn] = {"n_test": int(n), "n_cliffs": ncliff, "n_strain": nstrain}

ax.hlines(DIFF_THR, -0.02, 1.45, color=GREY, lw=0.8, ls="--", zorder=1)
ax.vlines(DIST_THR, -0.4, 24, color=GREY, lw=0.8, ls="--", zorder=1)
ax.set_xlim(-0.02, 1.45); ax.set_ylim(-0.4, 24)
ax.set_xlabel("Amino-acid composition distance (Euclidean)", fontsize=9)
ax.set_ylabel("Absolute strain-centred log2 MIC difference", fontsize=9)
ax.set_title("Activity cliffs in the MIC regression cohort", fontsize=10)
ax.legend(frameon=False, fontsize=8, loc="upper right", markerscale=2)
panel_label(ax, "d")

fig.savefig(os.path.join(RES, "fig_interpretability_downstream.png"),
            dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(RES, "fig_interpretability_downstream.svg"), bbox_inches="tight")

with open(os.path.join(RES, "table16_activity_cliffs.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["split", "n_test", "true_cliffs", "strain_specific_pairs"])
    for sn in splits.values():
        r = report[sn]; w.writerow([sn, r["n_test"], r["n_cliffs"], r["n_strain"]])
with open(os.path.join(RES, "figure9_cliff_scatter.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["split", "comp_dist", "abs_dmic_diff", "is_cliff"])
    w.writerows(cliff_rows); w.writerows(bg_rows)
json.dump(report, open(os.path.join(RES, "downstream_summary.json"), "w"), indent=1)
print("saved fig_interpretability_downstream.png + exports")
print(json.dumps(report, indent=1))
