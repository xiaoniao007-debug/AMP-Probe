import os, io, json, sys, argparse
import numpy as np
import pyarrow.parquet as pq

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
from ampbench.eval import binary_metrics, composition_probe_auc
from sklearn.metrics import average_precision_score, roc_curve

MR = os.path.join(BASE, "data", "modeling_ready")
OUT = os.path.join(BASE, "results", "sota_external")
os.makedirs(OUT, exist_ok=True)
SPLITS = ["split_random", "split_homology", "split_species", "split_temporal"]
MIN_LEN = 10

def _load(table):
    t = pq.read_table(os.path.join(MR, f"{table}.parquet"))
    return t.to_pydict()

def _to_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0

def prep():
    rn = _load("classification_realneg")
    n = len(rn["sequence"])
    meta = {"realneg": {}, "shuffle_homology": {}}
    for i in range(n):
        rid = str(rn["row_id"][i])
        seq = (rn["sequence"][i] or "").upper()
        lab = int(rn["label"][i])
        L = _to_int(rn.get("length", [0] * n)[i])
        tests = [s for s in SPLITS if rn[s][i] == "test"]
        if L >= MIN_LEN and tests:
            meta["realneg"][rid] = {"seq": seq, "label": lab, "len": L, "tests": tests}
    sh = _load("classification_shuffle")
    m = len(sh["sequence"])
    for i in range(m):
        rid = str(sh["row_id"][i])
        seq = (sh["sequence"][i] or "").upper()
        lab = int(sh["label"][i])
        L = _to_int(sh.get("length", [0] * m)[i])
        if sh["split_homology"][i] == "test" and L >= MIN_LEN:
            meta["shuffle_homology"][f"sh_{rid}"] = {"seq": seq, "label": lab, "len": L}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), ensure_ascii=False)
    print(f"realneg test rows (>=10aa): {len(meta['realneg'])} | "
          f"shuffle-homology test rows (>=10aa): {len(meta['shuffle_homology'])}")

    for sp in SPLITS:
        c = sum(1 for d in meta["realneg"].values() if sp in d["tests"])
        print(f"  {sp}: {c} test rows")

def emit():
    meta = json.load(open(os.path.join(OUT, "meta.json")))
    rows, seen = [], set()
    for rid, d in meta["realneg"].items():
        rows.append({"row_id": rid, "sequence": d["seq"]})
    for rid, d in meta["shuffle_homology"].items():
        if rid not in seen:
            rows.append({"row_id": rid, "sequence": d["seq"]})
            seen.add(rid)
    json.dump(rows, open(os.path.join(OUT, "seqs_to_score.json"), "w"), ensure_ascii=False)
    print(f"seqs_to_score.json: {len(rows)} unique sequences")

def score(tool, scores_file, flip_auto=True):
    meta = json.load(open(os.path.join(OUT, "meta.json")))
    sc = json.load(open(scores_file))
    sc = {str(k): (float(v) if v is not None else float("nan")) for k, v in sc.items()}

    def S(rid):
        return sc.get(rid, float("nan"))

    rids = [r for r, d in meta["realneg"].items() if "split_random" in d["tests"]]
    yy = np.array([meta["realneg"][r]["label"] for r in rids], dtype=float)
    ss = np.array([S(r) for r in rids], dtype=float)
    m0 = ~np.isnan(ss)
    auc_r = binary_metrics(yy[m0].tolist(), ss[m0].tolist())["AUC"]
    flip = (auc_r < 0.5) if flip_auto else False

    def Sc(rid):
        v = S(rid)
        return -v if (flip and not np.isnan(v)) else v

    res = {"tool": tool, "flip": bool(flip), "auc_random_raw": round(float(auc_r), 4)}
    res["metrics_by_split"] = {}
    for sp in SPLITS:
        rids = [r for r, d in meta["realneg"].items() if sp in d["tests"]]
        yy = np.array([meta["realneg"][r]["label"] for r in rids], dtype=float)
        ss = np.array([Sc(r) for r in rids], dtype=float)
        mm = ~np.isnan(ss)
        if mm.sum() < 50:
            res[sp] = None
            continue
        labels, scores = yy[mm], ss[mm]
        fpr, tpr, thresholds = roc_curve(labels, scores)
        threshold = float(thresholds[np.argmax(tpr - fpr)])
        metrics = binary_metrics(labels, scores, thr=threshold)
        metrics["AP"] = round(float(average_precision_score(labels, scores)), 4)
        metrics["youden_test_threshold"] = threshold if np.isfinite(threshold) else None
        metrics["threshold_source"] = "test_set_youden"
        metrics["coverage"] = round(float(mm.mean()), 4)
        res["metrics_by_split"][sp] = metrics
        res[sp] = metrics["AUC"]

    rids = list(meta["shuffle_homology"].keys())
    yy = np.array([meta["shuffle_homology"][r]["label"] for r in rids], dtype=float)
    ss = np.array([Sc(r) for r in rids], dtype=float)
    mm = ~np.isnan(ss)
    if mm.sum() < 50:
        res["decoy_homology_shuffle"] = None
    else:
        res["decoy_homology_shuffle"] = round(
            binary_metrics(yy[mm].tolist(), ss[mm].tolist())["AUC"], 4)

    rids = [r for r, d in meta["realneg"].items() if "split_homology" in d["tests"]]
    seqs = [meta["realneg"][r]["seq"] for r in rids]
    ss = np.array([Sc(r) for r in rids], dtype=float)
    yy = np.array([meta["realneg"][r]["label"] for r in rids], dtype=float)
    mm = ~np.isnan(ss)
    if mm.sum() < 50:
        res["probe_homology"] = None
    else:
        res["probe_homology"] = composition_probe_auc(
            [seqs[i] for i in np.where(mm)[0]], ss[mm].tolist(), yy[mm].tolist())
    json.dump(res, open(os.path.join(OUT, f"{tool}.json"), "w"), ensure_ascii=False, indent=2)
    master = (json.load(open(os.path.join(OUT, "master.json")))
              if os.path.exists(os.path.join(OUT, "master.json")) else {})
    master[tool] = res
    json.dump(master, open(os.path.join(OUT, "master.json"), "w"), ensure_ascii=False, indent=2)
    print(f"[{tool}] flip={flip} raw_random={auc_r:.4f}")
    print(f"  splits: " + "  ".join(f"{s.split('_')[1][:4]}={res[s]}" for s in SPLITS))
    print(f"  decoy_homology_shuffle={res['decoy_homology_shuffle']} "
          f"probe={res['probe_homology']}")

if __name__ == "__main__":
    P = argparse.ArgumentParser()
    P.add_argument("cmd", choices=["prep", "emit", "score"])
    P.add_argument("--tool", default="")
    P.add_argument("--scores", default="")
    P.add_argument("--no-flip", action="store_true")
    a = P.parse_args()
    if a.cmd == "prep":
        prep()
    elif a.cmd == "emit":
        if not os.path.exists(os.path.join(OUT, "meta.json")):
            prep()
        emit()
    elif a.cmd == "score":
        score(a.tool, a.scores, flip_auto=not a.no_flip)
