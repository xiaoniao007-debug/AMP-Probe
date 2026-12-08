import csv
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from ampbench.eval import composition_probe_auc, ece

splits = ("random", "homology", "species", "temporal")
encoders = {"t12": "esm2_t12_35M_UR50D", "t33": "esm2_t33_650M_UR50D"}
runs = (
    ("classification_realneg", "t33", splits),
    ("classification_realneg", "t12", ("homology",)),
    ("classification_shuffle", "t12", ("homology",)),
)
output = root / "results/review/diagnostics.csv"
output.parent.mkdir(parents=True, exist_ok=True)
with output.open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("table", "split", "model", "R2", "probe", "residual", "ECE"))
    for table, scale, split_names in runs:
        source = root / "data/modeling_ready" / (table + ".parquet")
        sequences = pq.read_table(source, columns=["sequence"])["sequence"].to_pylist()
        for split in split_names:
            filename = f"corrected_{table}_C_C_split_{split}_{encoders[scale]}.npz"
            with np.load(root / "results" / filename) as predictions:
                labels = predictions["y_true"]
                for model in ("esm_mlp", "esm_adv", "esm_fused_adv"):
                    scores = predictions[model]
                    diagnostics = ("", "", "")
                    if split == "homology":
                        test = [sequences[i] for i in predictions["test_indices"]]
                        d = composition_probe_auc(test, scores.mean(axis=0), labels)
                        diagnostics = (d["composition_R2"], d["probe_AUC"], d["AUC_residual"])
                    error = np.mean([ece(labels, row) for row in scores])
                    writer.writerow((f"{table}_{scale}", split, model, *diagnostics, error))
