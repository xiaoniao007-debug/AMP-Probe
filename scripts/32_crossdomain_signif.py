import os, io, json, sys, argparse

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from scipy.stats import rankdata

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
OUT = os.path.join(BASE, "results")
BEN = os.path.join(BASE, "data", "benchmarks")
os.makedirs(OUT, exist_ok=True)

from ampbench.models import prepare, MLPNet, fit, pr
from ampbench.embed import embed
from ampbench.eval import binary_metrics

P = argparse.ArgumentParser()
P.add_argument("--emb", default="esm2_t6_8M_UR50D")
P.add_argument("--epochs", type=int, default=30)
P.add_argument("--seeds", default="0,1,2,3,4")
P.add_argument("--bootstrap", type=int, default=10000)
a = P.parse_args()

log = lambda m: print(m, flush=True)
SEEDS = [int(x) for x in a.seeds.split(",")]

def read_fasta(path, want_label=None):
    out, lab, buf = [], None, []
    for l in io.open(path, encoding="utf-8", errors="replace"):
        l = l.strip()
        if l.startswith(">"):
            if lab is not None and buf:
                out.append((lab, "".join(buf)))
            lab = int(l[1:2]) if l[1:2].isdigit() else None
            buf = []
        elif l:
            buf.append(l)
    if lab is not None and buf:
        out.append((lab, "".join(buf)))
    return [(l, s.upper()) for l, s in out
            if l is not None and (want_label is None or l == want_label)]

def auc_fast(yy, s):
    r = rankdata(s)
    n1 = int(yy.sum()); n0 = len(yy) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)

def boot_auc(yy, ss, B, rng):

    _, group = np.unique(ss, return_inverse=True)
    pos, neg = group[yy == 1], group[yy == 0]
    n1, n0 = len(pos), len(neg)
    n_groups = int(group.max()) + 1
    out = np.empty(B, dtype=np.float64)
    for b in range(B):
        w_pos = np.bincount(pos[rng.randint(0, n1, n1)], minlength=n_groups)
        w_neg = np.bincount(neg[rng.randint(0, n0, n0)], minlength=n_groups)
        out[b] = np.sum(w_pos * (np.cumsum(w_neg) - 0.5 * w_neg)) / (n1 * n0)
    return out

D = prepare("classification_realneg", a.emb)
y_ours, cols = D["y"], D["cols"]
X_ours = D["esm"]
sp = np.asarray(cols["split_homology"])
tr_o = np.where(sp == "train")[0]
te_o = np.where(sp == "test")[0]
log(f"[1] ours: X{X_ours.shape} train={len(tr_o)} test={len(te_o)}")

EXT = {}
for name, pf, nf in (("AMPlify", "AMPlify_AMPlify.fasta", "amplify_neg_clean.fasta"),
                     ("DAMP", "AMPScanner_AMPScanner.fasta", "ampscanner_neg_clean.fasta")):
    pos = [s for l, s in read_fasta(os.path.join(BEN, pf), 1)]
    neg = [s for l, s in read_fasta(os.path.join(BEN, nf), 0)]
    assert all(isinstance(x, str) for x in pos + neg), "read_fasta 返回了非字符串"
    X = embed(pos + neg, name, a.emb)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(np.int64)
    EXT[name] = (X, y, np.asarray(pos + neg))
    log(f"[2] {name}: pos={len(pos)} neg={len(neg)} X{X.shape}")

va_o = np.where(sp == "val")[0]
assert all(len(x) for x in (tr_o, va_o, te_o))
assert not (set(tr_o) & set(va_o) or set(tr_o) & set(te_o) or set(va_o) & set(te_o))
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def init_model(width, adv, seed):
    torch.manual_seed(seed)
    return MLPNet(width, 256, adv=adv).to(device)

def summarise(a, b, distributions):
    point = float(np.mean(a) - np.mean(b))

    d = np.mean(np.asarray(distributions), axis=0)
    if not np.all(np.isfinite(d)):
        raise ValueError("Non-finite bootstrap estimate")
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = (1 + np.count_nonzero(np.abs(d - d.mean()) >= abs(point))) / (len(d) + 1)
    return float(np.mean(a)), float(np.mean(b)), lo, hi, p

amp_seqs = np.asarray(cols["sequence"])
amp_seen = set(amp_seqs[np.r_[tr_o,va_o]])
amp_ids = np.asarray(cols["pair_id"])

RES = {"emb": a.emb, "seeds": SEEDS, "bootstrap": a.bootstrap, "external_partition": "60/20/20 stratified", "home_validation": "independent", "inference": "conditional on fixed trained runs", "target_overlap_exclusion": "exact matches to source training/validation; whole AMP-Probe matched pair removed"}
L = []
w = L.append
w("# 跨数据集泛化（含落差显著性检验）\n")
w(f"> 嵌入：`{a.emb}`　|　种子：{SEEDS}　|　bootstrap B={a.bootstrap}\n")
w("> 落差 = AUC(自身集) − AUC(迁移集)。\n")

w("\n## 方向 A · 在公开 benchmark 上训练\n")
w("| 训练/自测集 | 自测 AUC（对照） | 迁移到去偏集 AUC | 落差 | 95% CI | p 值 |")
w("|---|---|---|---|---|---|")
RES["external_to_ours"] = {}
for name, (X, y, external_seqs) in EXT.items():
    A, B_, D_, target_counts = [], [], [], []
    for sd in SEEDS:
        tr_e, held = train_test_split(np.arange(len(y)), test_size=0.4,
                                      stratify=y, random_state=sd)
        va_e, te_e = train_test_split(held, test_size=0.5, stratify=y[held],
                                      random_state=sd)
        assert len(set(tr_e) | set(va_e) | set(te_e)) == len(y)
        m = fit(init_model(X.shape[1], False, sd), X, y, tr_e, va_e,
                np.full(len(y), -1, dtype=np.int64),
                adv=False, lam=0.0, epochs=a.epochs, seed=sd)
        p_own = pr(m, X)[te_e]
        seen = set(external_seqs[np.r_[tr_e,va_e]])
        excluded = {amp_ids[i] for i in te_o if amp_seqs[i] in seen}
        target = te_o[[amp_ids[i] not in excluded for i in te_o]]
        target_counts.append(len(target))
        p_ours = pr(m, X_ours)[target]
        A.append(auc_fast(y[te_e], p_own))
        B_.append(auc_fast(y_ours[target], p_ours))
        brng = np.random.RandomState(1000 + sd)
        d1 = boot_auc(y[te_e], p_own, a.bootstrap, brng)
        d2 = boot_auc(y_ours[target], p_ours, a.bootstrap, brng)
        D_.append(d1 - d2)
        log(f"  [{name}] seed{sd}: own={A[-1]:.4f} transfer={B_[-1]:.4f} "
            f"落差={A[-1] - B_[-1]:+.4f}")
    a_, b_, lo, hi, p = summarise(A, B_, D_)
    w(f"| {name}（60% 训练 / 20% 验证 / 20% 测试） | {a_:.4f} | {b_:.4f} | {a_ - b_:+.4f} | "
      f"[{lo:+.4f}, {hi:+.4f}] | {p:.4f} |")
    RES["external_to_ours"][name] = {"own": round(a_, 4), "transfer": round(b_, 4),
                                     "gap": round(a_ - b_, 4),
                                     "ci": [round(float(lo), 4), round(float(hi), 4)],
                                     "p": round(p, 4), "target_rows": target_counts}

w("\n## 方向 B · 在去偏数据上训练\n")
w("| 模型 | 去偏集自测 AUC | 迁移到公开集 | 外部集 AUC | 落差 | 95% CI | p 值 |")
w("|---|---|---|---|---|---|---|")
RES["ours_to_external"] = {}
for arch, adv in (("esm_mlp", False), ("esm_adv", True)):
    RES["ours_to_external"][arch] = {}
    for name, (X, y, external_seqs) in EXT.items():
        A, B_, D_, target_counts = [], [], [], []
        eligible = np.asarray([s not in amp_seen for s in external_seqs])
        target_y = y[eligible]
        for sd in SEEDS:
            m = fit(init_model(X_ours.shape[1], adv, sd), X_ours, y_ours,
                          tr_o, va_o, D["src"], adv=adv,
                          lam=0.5, epochs=a.epochs, seed=sd)
            p_own = pr(m, X_ours)[te_o]
            p_ext = pr(m, X)[eligible]
            target_counts.append(int(eligible.sum()))
            A.append(auc_fast(y_ours[te_o], p_own))
            B_.append(auc_fast(target_y, p_ext))
            brng = np.random.RandomState(1000 + sd)
            d1 = boot_auc(y_ours[te_o], p_own, a.bootstrap, brng)
            d2 = boot_auc(target_y, p_ext, a.bootstrap, brng)
            D_.append(d1 - d2)
        a_, b_, lo, hi, p = summarise(A, B_, D_)
        w(f"| {'ESM-2+MLP+对抗' if adv else 'ESM-2+MLP'} | {a_:.4f} | {name} | "
          f"{b_:.4f} | {a_ - b_:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.4f} |")
        RES["ours_to_external"][arch][name] = {
            "own": round(a_, 4), "transfer": round(b_, 4),
            "gap": round(a_ - b_, 4),
            "ci": [round(float(lo), 4), round(float(hi), 4)], "p": round(p, 4), "target_rows": target_counts}

o1 = os.path.join(OUT, f"crossdomain_signif_{a.emb}.json")
io.open(o1, "w", encoding="utf-8").write(json.dumps(RES, ensure_ascii=False, indent=2))
o2 = os.path.join(OUT, f"CROSSDOMAIN_{a.emb}.md")
io.open(o2, "w", encoding="utf-8").write("\n".join(L))
log(f"\n[DONE] -> {o1}\n[DONE] -> {o2}")
