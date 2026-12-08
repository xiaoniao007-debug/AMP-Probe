import os, io, json, sys, time, math, argparse as _ap
from collections import Counter

import numpy as np
import torch
from torch.serialization import add_safe_globals
add_safe_globals([__import__("argparse").Namespace])

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
MR = os.path.join(BASE, "data", "modeling_ready")
EMB = os.path.join(BASE, "data", "emb")
os.makedirs(EMB, exist_ok=True)

torch.set_num_threads(max(1, os.cpu_count() or 4))

P = _ap.ArgumentParser()
P.add_argument("--model", default="esm2_t6_8M_UR50D")
P.add_argument("--only", default="")
P.add_argument("--batch-tokens", type=int, default=4096)
P.add_argument("--max-len", type=int, default=1022)
a = P.parse_args()

CKPT = os.path.join(BASE, "models", f"{a.model}.pt")
if not os.path.exists(CKPT):
    sys.exit(f"缺少权重 {CKPT}")

from esm.pretrained import load_model_and_alphabet_core

log = lambda m: print(m, flush=True)
log(f"[0] torch {torch.__version__} threads={torch.get_num_threads()}")

sd = torch.load(CKPT, map_location="cpu")
model, alphabet = load_model_and_alphabet_core(a.model, sd, None)
model.eval()
D = model.embed_dim
L = model.num_layers
conv = alphabet.get_batch_converter()
log(f"[0] {a.model}: dim={D} layers={L}")

def load_rows(tag):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(MR, f"{tag}.parquet"))
    return {c: t.column(c).to_pylist() for c in t.column_names}

def batches(seqs, max_tok):

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    cur, cur_len = [], 0
    for i in order:
        L_ = min(len(seqs[i]), a.max_len) + 2
        if cur and (cur_len + L_) * (len(cur) + 1) > max_tok:
            yield cur
            cur, cur_len = [], 0
        cur.append(i)
        cur_len += L_
    if cur:
        yield cur

OK = set("ACDEFGHIKLMNPQRSTVWY")

def clean(s):

    return "".join(c if c in OK else "X" for c in (s or ""))

def run(tag, cols):
    seqs = [clean(s)[:a.max_len] for s in cols["sequence"]]
    n = len(seqs)
    out = np.zeros((n, D), dtype=np.float32)
    done = np.zeros(n, dtype=bool)

    cache = os.path.join(EMB, f"{tag}.{a.model}.npy")
    if os.path.exists(cache):
        old = np.load(cache)
        if old.shape[0] == n:
            log(f"[cache] {tag} 已有 {old.shape}，跳过（删除文件可重算）")
            return

    t0 = time.time()
    nbatch = 0
    for bidx in batches(seqs, a.batch_tokens):
        nbatch += 1
        data = [(f"p{i}", seqs[i]) for i in bidx]
        _, _, toks = conv(data)
        with torch.no_grad():
            res = model(toks, repr_layers=[L])
        r = res["representations"][L]
        for k, i in enumerate(bidx):
            s = seqs[i]

            end = len(s) + 1
            v = r[k, 1:end].mean(0)
            out[i] = v.float().numpy()
            done[i] = True
        if nbatch % 50 == 0:
            el = time.time() - t0
            done_n = int(done.sum())
            eta = el / max(1, done_n) * (n - done_n)
            log(f"    {tag}: {done_n}/{n} 批 {nbatch} 用时 {el/60:.1f}min 预计剩余 {eta/60:.1f}min")

    np.save(cache, out)
    meta = {"tag": tag, "model": a.model, "n": n, "dim": D,
            "mean_len": round(float(np.mean([len(s) for s in seqs])), 2),
            "seconds": round(time.time() - t0, 1)}
    io.open(os.path.join(EMB, f"{tag}.{a.model}.meta.json"), "w", encoding="utf-8").write(
        json.dumps(meta, ensure_ascii=False, indent=2))
    log(f"[DONE] {tag} -> {cache} {out.shape} ({time.time()-t0:.0f}s)")

TAGS = ["classification_realneg", "classification_ready", "regression_ready"]
if a.only:
    TAGS = [a.only]
for tag in TAGS:
    p = os.path.join(MR, f"{tag}.parquet")
    if not os.path.exists(p):
        continue
    log(f"\n[=] {tag}")
    run(tag, load_rows(tag))

log("\n[ALL DONE]")
