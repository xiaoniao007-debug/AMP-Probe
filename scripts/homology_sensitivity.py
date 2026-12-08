import argparse, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from collections import defaultdict, Counter

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Check homology AUROC after filtering flagged test pairs.")
parser.add_argument("--data", type=Path, default=root / "data/modeling_ready/classification_realneg.parquet")
parser.add_argument("--predictions", type=Path,
                    default=root / "results/corrected_classification_realneg_C_C_split_homology_esm2_t33_650M_UR50D.npz")
parser.add_argument("--output", type=Path, default=root / "results/homology_sensitivity.json")
args = parser.parse_args()
def log(m):
    print(m, flush=True)
tb = pq.read_table(args.data, columns=["label", "sequence", "length", "split_homology", "pair_id"])
label = np.array(tb.column("label").to_pylist())
seqs = np.array(tb.column("sequence").to_pylist())
L = np.array([int(x or 0) for x in tb.column("length").to_pylist()])
sp_h = np.array(tb.column("split_homology").to_pylist())
m = (label == 1) & (L >= 10)
tr_pos = [i for i in np.where(m)[0] if sp_h[i] == "train"]
te_pos = [i for i in np.where(m)[0] if sp_h[i] == "test"]
log("clean train pos %d, clean test pos %d" % (len(tr_pos), len(te_pos)))
tr_set = set(seqs[tr_pos].tolist())
dup = sum(1 for i in te_pos if seqs[i] in tr_set)

def kmer_set(s, k=3):
    return {s[i:i + k] for i in range(len(s) - k + 1)}

inv = defaultdict(list)
tr_sets = {}
for i in tr_pos:
    ks = kmer_set(seqs[i]); tr_sets[i] = ks
    for k in ks:
        inv[k].append(i)
maxj = np.zeros(len(te_pos)); maxid = np.zeros(len(te_pos))
for j, i in enumerate(te_pos):
    ks = kmer_set(seqs[i])
    cand = Counter()
    for k in ks:
        for t in inv[k]:
            cand[t] += 1
    bestj, bi = 0.0, -1
    for t, inter in cand.items():
        u = len(ks) + len(tr_sets[t]) - inter
        jj = inter / u
        if jj > bestj or (jj == bestj and (bi < 0 or t < bi)):
            bestj, bi = jj, t
    maxj[j] = bestj
    if bi < 0:
        continue
    a, b = seqs[i], seqs[bi]
    best_off_id = 0.0
    for off in range(-(len(b) - 5), len(a) - 4):
        lo = max(off, 0); hi = min(off + len(b), len(a))
        x = a[lo:hi]; y = b[lo - off:hi - off]
        if len(x) < 5 or len(y) != len(x):
            continue
        mm = sum(1 for pp, qq in zip(x, y) if pp == qq)
        if mm / len(x) > best_off_id:
            best_off_id = mm / len(x)
    maxid[j] = best_off_id
    if j % 500 == 0:
        log("  F4clean %d/%d" % (j, len(te_pos)))
out = {
    "metric": "clean-subset (>=10 aa) version of F4: best-offset ungapped identity to the highest-Jaccard training positive, with ties broken by training row order",
    "n_test_clean": len(te_pos),
    "n_exact_duplicates_train_test": int(dup),
    "median": round(float(np.median(maxid)), 3),
    "p90": round(float(np.percentile(maxid, 90)), 3),
    "p99": round(float(np.percentile(maxid, 99)), 3),
    "max": round(float(maxid.max()), 3),
    "frac_ge_0.8": round(float((maxid >= 0.8).mean()), 4),
    "frac_ge_0.9": round(float((maxid >= 0.9).mean()), 4),
    "n_pairs_jaccard3_ge_0.5": int((maxj >= 0.5).sum()),
}
log("F4clean done: %s" % json.dumps(out))

from sklearn.metrics import roc_auc_score
preds = np.load(args.predictions)
rows = preds["test_indices"]
truth = preds["y_true"]
assert np.array_equal(truth, label[rows])
pairs = np.array(tb.column("pair_id").to_pylist())
excluded = set(pairs[np.asarray(te_pos)[maxid >= .8]])
keep = np.array([pairs[i] not in excluded for i in rows])
same_sized = np.array([sum((truth==1) & keep), sum((truth==0)&keep)])
scores = {}
for k in ["esm_mlp","esm_adv","esm_fused_adv","kmer3_lr"]:
    vals = preds[k]
    scores[k] = {
        "all": float(np.mean([roc_auc_score(truth, s) for s in vals])),
        "filtered": float(np.mean([roc_auc_score(truth[keep], s[keep]) for s in vals])),
    }
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open("w") as f:
    json.dump({"identity_audit":out,"excluded_pairs":len(excluded),"retained_class_counts":same_sized.tolist(),"scores":scores}, f, indent=2)
