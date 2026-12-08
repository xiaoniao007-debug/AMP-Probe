import os, io, json, sys, time, argparse as _ap
import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
MR = os.path.join(BASE, "data", "modeling_ready")
EMB = os.path.join(BASE, "data", "emb")
os.makedirs(EMB, exist_ok=True)

P = _ap.ArgumentParser()
P.add_argument("--model", default="esm2_t33_650M_UR50D")
P.add_argument("--device", default="cuda:0")
P.add_argument("--only", help="Embed just this modelling table.")
P.add_argument("--batch-tokens", type=int, default=4096)
P.add_argument("--max-len", type=int, default=1022)
a = P.parse_args()

from esm.pretrained import load_model_and_alphabet
print("[0] loading", a.model, flush=True)
model, alphabet = load_model_and_alphabet(a.model)
model = model.eval().to(a.device)
D = model.embed_dim
L = model.num_layers
conv = alphabet.get_batch_converter()
print(f"[0] {a.model}: dim={D} layers={L} dev={a.device}", flush=True)

def load_rows(tag):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(MR, f"{tag}.parquet"))
    return t.column("sequence").to_pylist()

OK = set("ACDEFGHIKLMNPQRSTVWY")

def clean(s):
    return "".join(c if c in OK else "X" for c in (s or ""))

def batches(seqs, max_tok, max_len):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    cur, cur_len = [], 0
    for i in order:
        l_ = min(len(seqs[i]), max_len) + 2
        if cur and (cur_len + l_) * (len(cur) + 1) > max_tok:
            yield cur
            cur, cur_len = [], 0
        cur.append(i)
        cur_len += l_
    if cur:
        yield cur

def run(tag):
    seqs = [clean(s)[:a.max_len] for s in load_rows(tag)]
    n = len(seqs)
    out = np.zeros((n, D), dtype=np.float32)
    cache = os.path.join(EMB, f"{tag}.{a.model}.npy")
    if os.path.exists(cache):
        old = np.load(cache)
        if old.shape[0] == n:
            print(f"[cache] {tag} has {old.shape}, skip", flush=True)
            return
    t0 = time.time()
    nb = 0
    for bidx in batches(seqs, a.batch_tokens, a.max_len):
        nb += 1
        _, _, toks = conv([(f"p{i}", seqs[i]) for i in bidx])
        toks = toks.to(a.device)
        with torch.no_grad():
            r = model(toks, repr_layers=[L])["representations"][L]
        r = r.float()
        for k, i in enumerate(bidx):
            out[i] = r[k, 1:len(seqs[i]) + 1].mean(0).cpu().numpy()
        if nb % 50 == 0:
            done = int((out != 0).any(1).sum())
            print(f"    {tag}: {done}/{n} batch {nb} {time.time()-t0:.0f}s", flush=True)
    np.save(cache, out)
    meta = {"tag": tag, "model": a.model, "n": n, "dim": D,
            "seconds": round(time.time() - t0, 1)}
    io.open(os.path.join(EMB, f"{tag}.{a.model}.meta.json"), "w", encoding="utf-8").write(
        json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"[DONE] {tag} -> {cache} {out.shape} ({time.time()-t0:.0f}s)", flush=True)

TAGS = ["classification_realneg", "classification_shuffle", "regression_ready"]
if a.only and not os.path.isfile(os.path.join(MR, f"{a.only}.parquet")):
    P.error(f"Modelling table not found: {a.only}")
for tag in ([a.only] if a.only else TAGS):
    if os.path.exists(os.path.join(MR, f"{tag}.parquet")):
        print(f"\n[=] {tag}", flush=True)
        run(tag)
print("\n[ALL DONE]", flush=True)
