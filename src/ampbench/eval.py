import math
from collections import Counter

def _auc(y, s):

    pairs = sorted(zip(s, y))
    n1 = sum(1 for _, v in pairs if v == 1)
    n0 = len(pairs) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = 0.0
    i = 0
    ranks = [0.0] * len(pairs)
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    r = sum(rk for rk, (_, v) in zip(ranks, pairs) if v == 1)
    return (r - n1 * (n1 + 1) / 2.0) / (n1 * n0)

def _ap(y, s):
    order = sorted(range(len(s)), key=lambda i: -s[i])
    tp = fp = 0
    npos = sum(1 for v in y if v == 1)
    if npos == 0:
        return float("nan")
    prev_rec, ap = 0.0, 0.0
    for i in order:
        if y[i] == 1:
            tp += 1
        else:
            fp += 1
        rec = tp / npos
        prec = tp / (tp + fp)
        ap += (rec - prev_rec) * prec
        prev_rec = rec
    return ap

def binary_metrics(y_true, y_score, thr=0.5):

    y = [int(v) for v in y_true]
    s = [float(v) for v in y_score]
    auc, ap = _auc(y, s), _ap(y, s)
    pred = [1 if v >= thr else 0 for v in s]
    tp = sum(1 for a, b in zip(y, pred) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y, pred) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y, pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, pred) if a == 1 and b == 0)
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if (prec and sens) else 0.0
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / den) if den > 0 else 0.0
    bacc = (sens + spec) / 2
    return {"AUC": round(auc, 4), "AP": round(ap, 4), "MCC": round(mcc, 4),
            "F1": round(f1, 4), "BAcc": round(bacc, 4),
            "Sens": round(sens, 4), "Spec": round(spec, 4),
            "Precision": round(prec, 4), "n": len(y), "n_pos": tp + fn}

def stratified_auc(y_true, y_score, tiers):

    out = {}
    for t in ("natural", "synthetic_other", "synthetic_patent"):
        ys = [int(v) for v, g in zip(y_true, tiers) if g == t]
        ss = [v for v, g in zip(y_score, tiers) if g == t]
        if not ys:
            continue

        out[t] = {"n": len(ys), "mean_score": round(sum(ss) / len(ss), 4)}

    neg = [v for v, g in zip(y_score, tiers) if g == "negative"]
    nz = len(neg)
    for t in ("natural", "synthetic_other", "synthetic_patent"):
        pos_s = [v for v, g in zip(y_score, tiers) if g == t]
        if not pos_s or nz == 0:
            continue
        y = [1] * len(pos_s) + [0] * nz
        s = pos_s + neg
        out[t] = {"n": len(pos_s), "AUC_vs_neg": round(_auc(y, s), 4),
                  "AP_vs_neg": round(_ap(y, s), 4)}
    return out

def aac_matrix(seqs):

    import numpy as np
    AA = "ACDEFGHIKLMNPQRSTVWY"
    X = np.zeros((len(seqs), 20), dtype=np.float32)
    for r, s in enumerate(seqs):
        c = Counter(s)
        L = max(1, len(s))
        for j, a in enumerate(AA):
            X[r, j] = c.get(a, 0) / L
    return X

def composition_probe_auc(seqs, model_scores, y_true=None):

    import numpy as np
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import r2_score

    X = aac_matrix(seqs)
    yv = np.asarray(model_scores, dtype=np.float32)

    rg = Ridge(alpha=1.0).fit(X, yv)
    resid = yv - rg.predict(X)
    r2 = float(r2_score(yv, rg.predict(X)))

    order = sorted(range(len(yv)), key=lambda i: yv[i])
    n = len(order)
    lo, hi = order[:max(1, n // 4)], order[-max(1, n // 4):]
    idx = lo + hi
    yb = [0] * len(lo) + [1] * len(hi)
    clf = LogisticRegression(max_iter=1000)
    p = cross_val_predict(clf, X[idx], yb, cv=3, method="predict_proba")[:, 1]
    pauc = _auc(yb, list(p))

    out = {"composition_R2": round(r2, 4), "probe_AUC": round(pauc, 4)}
    if y_true is not None:
        out["AUC_residual"] = round(_auc([int(v) for v in y_true], list(resid)), 4)
    return out

def ece(y_true, y_prob, n_bins=10):
    bins = [[] for _ in range(n_bins)]
    for v, p in zip(y_true, y_prob):
        b = min(n_bins - 1, int(float(p) * n_bins))
        bins[b].append((float(p), int(v)))
    tot = len(y_true)
    e = 0.0
    for b in bins:
        if not b:
            continue
        conf = sum(p for p, _ in b) / len(b)
        acc = sum(v for _, v in b) / len(b)
        e += len(b) / tot * abs(conf - acc)
    return round(e, 4)

def reg_metrics(y_true, y_pred):
    import numpy as np
    from scipy.stats import spearmanr, pearsonr
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    m = ~np.isnan(y) & ~np.isnan(p)
    y, p = y[m], p[m]
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {
        "R2": round(1 - ss_res / ss_tot, 4),
        "Pearson": round(float(pearsonr(y, p)[0]), 4),
        "Spearman": round(float(spearmanr(y, p)[0]), 4),
        "MAE": round(float(abs(y - p).mean()), 4),
        "RMSE": round(float(((y - p) ** 2).mean() ** 0.5), 4),
        "n": int(len(y)),
    }
