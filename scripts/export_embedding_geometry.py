import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parents[1]
data = root / "data"
ids = pq.read_table(
    data / "modeling_ready/classification_realneg.parquet",
    columns=["label", "pos_tier", "length"],
).to_pydict()
embeddings = np.load(data / "emb/classification_realneg.esm2_t33_650M_UR50D.npy")
if len(ids["label"]) != embeddings.shape[0]:
    raise ValueError("The embedding cache must match the frozen benchmark row order.")

pca = PCA(n_components=2, random_state=0)
point = pca.fit_transform(StandardScaler().fit_transform(embeddings.astype(np.float32)))
tier = {"natural": 0, "synthetic_other": 1, "synthetic_patent": 2}

target = root / "results/figure_data"
target.mkdir(exist_ok=True, parents=True)
with (target / "biological_pca.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["PC1", "PC2", "activity", "source_tier", "length"])
    for (pc1, pc2), label, provenance, length in zip(
        point, ids["label"], ids["pos_tier"], ids["length"]
    ):
        writer.writerow([round(float(pc1), 5), round(float(pc2), 5),
                         label, tier.get(provenance, -1) if label else -1, length])
with (target / "biological_pca_summary.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["metric", "value"])
    writer.writerows([
        ["PC1_AUC_to_AMP", round(roc_auc_score(ids["label"], point[:, 0]), 4)],
        ["PC2_AUC_to_AMP", round(roc_auc_score(ids["label"], point[:, 1]), 4)],
        ["explained_var_PC1", round(float(pca.explained_variance_ratio_[0]), 4)],
        ["explained_var_PC2", round(float(pca.explained_variance_ratio_[1]), 4)],
        ["n_points", len(point)],
    ])
