import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, f1_score, balanced_accuracy_score

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from ampbench.models import prepare, predict, fit, pr, MLPNet

p = argparse.ArgumentParser()
p.add_argument("--split", default="split_homology")
p.add_argument("--table", default="classification_realneg")
p.add_argument("--emb", default="esm2_t33_650M_UR50D")
p.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--protocol", choices=["C_C","F_F"], default="C_C")
p.add_argument("--methods", nargs="+", default=["esm_mlp","esm_adv","esm_fused_adv","esm_fused_ph_adv","kmer_lr"])
p.add_argument("--tag", default="corrected")
a = p.parse_args()
cols = pq.read_table(root / "data/modeling_ready" / (a.table + ".parquet"),
                     columns=[a.split, "sequence"]).to_pydict()
part = np.asarray(cols[a.split])
keep = np.asarray([a.protocol == "F_F" or len(x) >= 10 for x in cols["sequence"]])
tr, va, te = [np.flatnonzero(keep & (part == k)) for k in ("train","val","test")]
assert all(len(i) for i in (tr,va,te))
d = prepare(a.table,a.emb,train_indices=tr)
y = d["y"]
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
results = {"encoder": a.emb, "table": a.table, "split": a.split, "protocol": a.protocol,
           "seeds": a.seeds, "epochs": a.epochs, "n": [len(i) for i in (tr,va,te)], "models": {}}
preds = {"test_indices": te, "y_true": y[te]}
for method in a.methods:
    records = []
    scores = []
    for seed in a.seeds:
        torch.manual_seed(seed)
        if method in ("esm_fused_ph_adv", "f0_width128", "f2_scaled_ph"):
            if method == "f0_width128":
                x = d["esm"]
            else:
                ph = d["PH"]
                if method == "f2_scaled_ph":
                    ph = StandardScaler().fit(ph[tr]).transform(ph).astype(np.float32)
                x = np.hstack([d["fused"], ph])
            m = MLPNet(x.shape[1], 128, adv=True).to(device)
            m = fit(m, x, y, tr, va, d["src"], True, 0.5, a.epochs, seed)
            s = pr(m, x)[te]
        else:
            s = predict({"kmer_lr": "kmer3_lr"}.get(method, method), d, tr, va, te, seed, epochs=a.epochs, device=device)
        labels = s >= .5
        row = dict(seed=seed, AUROC=roc_auc_score(y[te],s), AP=average_precision_score(y[te],s),
                   MCC=matthews_corrcoef(y[te],labels), F1=f1_score(y[te],labels),
                   BAcc=balanced_accuracy_score(y[te],labels))
        scores.append(s)
        records.append(row)
        print(method, row, flush=True)
    results["models"][method] = records
    preds[method] = np.stack(scores)
out = root / "results" / (f"{a.tag}_{a.table}_{a.protocol}_{a.split}_{a.emb}")
out.with_suffix(".json").write_text(json.dumps(results, indent=2))
np.savez_compressed(out.with_suffix(".npz"), **preds)
