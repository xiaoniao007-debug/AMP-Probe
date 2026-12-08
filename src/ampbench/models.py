import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eval import aac_matrix
from .features import kmers

__all__ = ["GRL", "MLPNet", "SeqNet", "fit", "pr", "build", "predict",
           "prepare", "METHODS", "FEAT_OF", "AA", "AAIDX", "MAXLEN", "PH_KEYS"]

AA = "ACDEFGHIKLMNPQRSTVWY"
AAIDX = {c: i + 1 for i, c in enumerate(AA)}

MAXLEN = 64
PH_KEYS = ["length", "molecular_weight", "net_charge", "gravy",
           "hydrophobic_ratio", "aromatic_ratio", "charge_density", "nonstandard"]

METHODS = ["aac_lr", "kmer3_lr", "physchem_rf", "bilstm", "cnn_bigru",
           "esm_mlp", "esm_adv", "esm_fused_adv"]
FEAT_OF = {"aac_lr": "aac", "kmer3_lr": "kmer3", "physchem_rf": "physchem",
           "esm_mlp": "esm", "esm_adv": "esm", "esm_fused_adv": "fused"}
TIERS = ["negative", "natural", "synthetic_other", "synthetic_patent"]

def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0

def _encode(s, maxlen=MAXLEN):
    v = [AAIDX.get(c, 0) for c in s[:maxlen]]
    return np.asarray(v + [0] * (maxlen - len(v)), dtype=np.int64)

def _svd_kmer(seqs, n_comp=64, seed=0, train_indices=None):
    from collections import Counter
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD

    train = np.arange(len(seqs)) if train_indices is None else np.asarray(train_indices)
    if len(train) == 0:
        raise ValueError("No training sequences for k-mer feature fitting")
    vocab = {}
    for i in train:
        for word in kmers(seqs[i], 3):
            vocab.setdefault(word, len(vocab))
    indptr, indices, values = [0], [], []
    for seq in seqs:
        for word, count in Counter(kmers(seq, 3)).items():
            if word in vocab:
                indices.append(vocab[word])
                values.append(count)
        indptr.append(len(indices))
    x = csr_matrix((np.asarray(values, dtype=np.float32), indices, indptr),
                   shape=(len(seqs), len(vocab)))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    svd.fit(x[train])
    return x, svd.transform(x).astype(np.float32)

def prepare(table="classification_realneg", emb="esm2_t6_8M_UR50D",
            mr=None, embdir=None, kmer_comp=64, maxlen=MAXLEN, train_indices=None):
    import pyarrow.parquet as pq
    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    mr = mr or os.path.join(base, "data", "modeling_ready")
    embdir = embdir or os.path.join(base, "data", "emb")

    cols = pq.read_table(os.path.join(mr, f"{table}.parquet")).to_pydict()
    seqs = [(s or "").upper() for s in cols["sequence"]]
    y = np.asarray(cols["label"], dtype=np.int64)
    tier = cols["pos_tier"]
    N = len(seqs)

    src = np.full(N, -1, dtype=np.int64)
    if "pos_tier" in cols:
        src[y == 1] = np.asarray([TIERS.index(t) if t in TIERS else 0
                                  for t in tier])[y == 1] - 1

    PH = np.zeros((N, len(PH_KEYS)), dtype=np.float32)
    for j, k in enumerate(PH_KEYS):
        if k in cols:
            PH[:, j] = [_f(v) for v in cols[k]]

    X_kmer, X_kmer_d = _svd_kmer(seqs, kmer_comp, 0, train_indices=train_indices)
    X_esm = np.load(os.path.join(embdir, f"{table}.{emb}.npy")).astype(np.float32)
    if X_esm.shape[0] != N:
        raise ValueError(f"嵌入行数 {X_esm.shape[0]} 与表格 {N} 不一致")

    return {
        "cols": cols, "seqs": seqs, "y": y, "src": src, "tier": tier, "N": N,
        "SEQ": np.vstack([_encode(s, maxlen) for s in seqs]),
        "PH": PH, "kmer": X_kmer, "esm": X_esm,
        "fused": np.hstack([X_esm, X_kmer_d]).astype(np.float32),
        "_aac": None,
    }

def feat(D, kind):
    if kind == "aac":
        if D["_aac"] is None:
            D["_aac"] = aac_matrix(D["seqs"])
        return D["_aac"]
    return D[kind]

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None

class MLPNet(nn.Module):
    def __init__(self, d_in, d_hid, adv=True, norm=True, p_drop=0.15):
        super().__init__()
        self.adv = adv

        def blk(u, v):
            ls = [nn.Linear(u, v)]
            if norm:
                ls.append(nn.LayerNorm(v))
            ls += [nn.GELU(), nn.Dropout(p_drop)]
            return ls

        self.trunk = nn.Sequential(*blk(d_in, d_hid), *blk(d_hid, d_hid // 2))
        self.head = nn.Linear(d_hid // 2, 1)
        self.sh = nn.Linear(d_hid // 2, 3)

    def forward(self, x, lam=0.0):
        h = self.trunk(x)
        z = self.head(h).squeeze(-1)
        if self.adv and self.training:
            return z, self.sh(GRL.apply(h, lam))
        return z, self.sh(h.detach())

class SeqNet(nn.Module):
    def __init__(self, vocab=21, emb=64, hid=128, cnn=False):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.cnn = nn.Conv1d(emb, 64, kernel_size=5, padding=2) if cnn else None
        self.rnn = nn.GRU(emb if not cnn else 64, hid, batch_first=True,
                          bidirectional=True)
        self.head = nn.Linear(hid * 2, 1)

    def forward(self, x, lam=0.0):
        e = self.emb(x)
        if self.cnn is not None:
            e = F.gelu(self.cnn(e.transpose(1, 2)).transpose(1, 2))
        lens = (x != 0).sum(1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            e, lens, batch_first=True, enforce_sorted=False)
        o, _ = self.rnn(packed)
        o, _ = nn.utils.rnn.pad_packed_sequence(
            o, batch_first=True, total_length=x.size(1))
        m = (x != 0).unsqueeze(-1).float()
        h = (o * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(h).squeeze(-1), None

def build(method, d_in):
    if method == "bilstm":
        return SeqNet(cnn=False)
    if method == "cnn_bigru":
        return SeqNet(cnn=True)
    if method == "esm_mlp":
        return MLPNet(d_in, 256, adv=False)
    if method == "esm_adv":
        return MLPNet(d_in, 256, adv=True)
    if method == "esm_fused_adv":
        return MLPNet(d_in, 128, adv=True)
    raise ValueError(method)

def _dev_of(m):
    try:
        return next(m.parameters()).device
    except StopIteration:
        return torch.device("cpu")

def _tot(X, idx, dev):
    arr = X[idx].toarray() if hasattr(X, "toarray") else X[idx]
    return torch.from_numpy(np.ascontiguousarray(arr)).to(dev)

def fit(m, X, y, tr, va, src, adv, lam, epochs, seed, bs=1024, patience=5):

    dev = _dev_of(m)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    Xt, Xv = _tot(X, tr, dev), _tot(X, va, dev)
    yt = torch.from_numpy(np.asarray(y)[tr]).float().to(dev)
    st = torch.from_numpy(np.asarray(src)[tr]).to(dev)
    from sklearn.metrics import roc_auc_score
    best, bst, pat = -1e9, None, 0
    rng = np.random.RandomState(seed)
    for _ in range(epochs):
        m.train()
        perm = torch.from_numpy(rng.permutation(len(tr))).to(dev)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            z, sz = m(Xt[idx], lam)
            loss = F.binary_cross_entropy_with_logits(z, yt[idx])
            if adv:
                pm = st[idx] >= 0
                if int(pm.sum()) > 0:
                    loss = loss + lam * F.cross_entropy(sz[pm], st[idx][pm])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            out = m(Xv)
            pv = torch.sigmoid(out[0] if isinstance(out, tuple) else out).cpu().numpy()
        try:
            auc = float(roc_auc_score(np.asarray(y)[va], pv))
        except ValueError:
            auc = float("nan")
        if not (auc == auc):
            auc = -1.0
        if auc > best:
            best, pat, bst = auc, 0, {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            pat += 1
            if pat >= patience:
                break
    if bst is not None:
        m.load_state_dict(bst)
    m.eval()
    return m

@torch.no_grad()
def pr(m, X, bs=8192):

    dev = _dev_of(m)
    if hasattr(X, "toarray"):
        X = X.toarray()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).to(dev)
        o = m(xb)
        o = o[0] if isinstance(o, tuple) else o
        out.append(torch.sigmoid(o).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32)

def predict(method, D, tr, va, te, seed, epochs=30, device=None):

    if method == "aac_lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        mm = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        mm.fit(feat(D, "aac")[tr], D["y"][tr])
        return mm.predict_proba(feat(D, "aac"))[te, 1].astype(np.float32)
    if method == "kmer3_lr":
        from sklearn.linear_model import LogisticRegression
        mm = LogisticRegression(max_iter=2000)
        mm.fit(D["kmer"][tr], D["y"][tr])
        return mm.predict_proba(D["kmer"])[te, 1].astype(np.float32)
    if method == "physchem_rf":
        from sklearn.ensemble import RandomForestClassifier
        mm = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
        mm.fit(D["PH"][tr], D["y"][tr])
        return mm.predict_proba(D["PH"])[te, 1].astype(np.float32)

    X = D["SEQ"] if method in ("bilstm", "cnn_bigru") else feat(D, FEAT_OF[method])
    m = build(method, X.shape[1])
    if device is not None:
        m = m.to(device)
    m = fit(m, X, D["y"], tr, va, D["src"],
            adv=(method in ("esm_adv", "esm_fused_adv")),
            lam=0.5, epochs=epochs, seed=seed,
            bs=512 if method in ("bilstm", "cnn_bigru") else 1024)
    return pr(m, X)[te].astype(np.float32)
