import os, sys, json
import numpy as np

import scipy.linalg
if not hasattr(scipy.linalg, "triu"):
    scipy.linalg.triu = np.triu
if not hasattr(scipy.linalg, "tril"):
    scipy.linalg.tril = np.tril

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "Model")
W2V = os.path.join(HERE, "word2vec11.bin")
OUTPUT_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "results", "sota_external"))
SEQJSON = os.path.join(OUTPUT_DIR, "seqs_to_score.json")
OUTJSON = os.path.join(OUTPUT_DIR, "AMPLiT_scores.json")
WIN = 50
STD = "ACDEFGHIKLMNPQRSTVWY"
LD = {a: i for i, a in enumerate(STD)}

def prep_full(s):

    s = s.upper()
    return ''.join(c if c in STD else 'A' for c in s)

def prep_win(s):

    return prep_full(s)[:WIN]

def onehot(seq):
    M = np.zeros((WIN, 20), dtype=np.float32)
    for i, aa in enumerate(seq):
        M[i, LD[aa]] = 1.0
    return M

def w2vmat(seq, wv, vs):
    M = np.zeros((WIN, vs), dtype=np.float32)
    for i, aa in enumerate(seq):
        if aa in wv:
            M[i] = wv[aa]

    return M

def _phys_worker(seq):
    from propy.PyPro import GetProDes
    try:
        vals = list(GetProDes(seq).GetALL().values())
        arr = np.array(vals, dtype=np.float64).reshape(91, 17)
    except Exception:

        arr = np.zeros((91, 17), dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

def build_physico_parallel(seqs_full, n_workers=48):
    import multiprocessing as mp
    from propy.PyPro import GetProDes
    uniq = list(dict.fromkeys(seqs_full))
    print("physico: %d unique sequences, %d workers" % (len(uniq), n_workers), flush=True)
    results = []
    chunk = 3000
    with mp.Pool(n_workers) as pool:
        for i in range(0, len(uniq), chunk):
            part = pool.map(_phys_worker, uniq[i:i + chunk])
            results.extend(part)
            print("  physico progress %d/%d" % (min(i + chunk, len(uniq)), len(uniq)), flush=True)
    cache = {s: a for s, a in zip(uniq, results)}
    return np.stack([cache[s] for s in seqs_full]).astype(np.float32)

def build_model():
    sys.path.insert(0, HERE)
    from phos1_only import Phos1
    model, tt = Phos1(
        nb_classes=2, nb_layers=9,
        img_dim1=(50, 20), img_dim2=(50, 100), img_dim3=(91, 17),
        img_dim4=(91, 17), img_dim5=(91, 17), img_dim6=(91, 17),
        init_form="RandomUniform", nb_dense_block=9, growth_rate=16,
        filter_size_block1=15, filter_size_block2=75, filter_size_block3=15,
        filter_size_block4=0, filter_size_block5=0, filter_size_block6=0,
        nb_filter=16, filter_size_ori=1, dense_number=16,
        dropout_rate=0.2, dropout_dense=0.2, weight_decay=1e-6)
    return model

def main():
    import tensorflow as tf
    wv = __import__("gensim.models", fromlist=["KeyedVectors"]).KeyedVectors.load_word2vec_format(W2V, binary=True)
    vs = wv.vector_size
    print("word2vec vector_size", vs, flush=True)

    recs = json.load(open(SEQJSON))
    N = len(recs)
    seqs_full = [prep_full(r["sequence"]) for r in recs]
    seqs_win = [s[:WIN] for s in seqs_full]
    rids = [str(r["row_id"]) for r in recs]
    print("N", N, flush=True)

    X1 = np.stack([onehot(s) for s in seqs_win]).astype(np.float32)
    X2 = np.stack([w2vmat(s, wv, vs) for s in seqs_win]).astype(np.float32)
    print("X1,X2 built", X1.shape, X2.shape, flush=True)

    X3 = build_physico_parallel(seqs_full)
    print("X3 built", X3.shape, flush=True)

    model = build_model()
    print("model built; inputs", [i.shape for i in model.inputs], flush=True)

    preds = np.zeros((3, N), dtype=np.float32)
    for k in range(1, 4):
        model.load_weights(os.path.join(MODEL_DIR, f"G{k}.h5"))
        p = model.predict([X1, X2, X3], batch_size=256, verbose=0)[:, 1]
        preds[k - 1] = p
        print(f"fold G{k} done; mean P(AMP)={p.mean():.4f}", flush=True)
    avg = preds.mean(axis=0)
    out = {rids[i]: float(avg[i]) for i in range(N)}
    json.dump(out, open(OUTJSON, "w"), ensure_ascii=False)
    print("WROTE", OUTJSON, "N=", N, flush=True)

if __name__ == "__main__":
    main()
