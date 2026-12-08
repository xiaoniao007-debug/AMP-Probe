import os

import numpy as np
import torch

__all__ = ["clean", "embed", "embed_batch"]

OK = set("ACDEFGHIKLMNPQRSTVWY")

def clean(s):

    return "".join(c if c in OK else "X" for c in (s or ""))

def _batches(seqs, max_tok, max_len):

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

def _load(model_name, weight_dir):
    from torch.serialization import add_safe_globals
    add_safe_globals([__import__("argparse").Namespace])
    from esm.pretrained import load_model_and_alphabet_core
    ckpt = os.path.join(weight_dir, f"{model_name}.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"缺少权重 {ckpt}")
    sd = torch.load(ckpt, map_location="cpu")
    return load_model_and_alphabet_core(model_name, sd, None)

def embed(seqs, tag, model_name="esm2_t6_8M_UR50D",
          cache_dir=None, weight_dir=None,
          batch_tokens=None, max_len=1022, device=None, fp16=True):

    base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cache_dir = cache_dir or os.path.join(base, "data", "emb")
    weight_dir = weight_dir or os.path.join(base, "models")
    os.makedirs(cache_dir, exist_ok=True)

    p = os.path.join(cache_dir, f"_{tag}.{model_name}.npy")
    if os.path.exists(p):
        old = np.load(p)
        if old.shape[0] == len(seqs):
            return old.astype(np.float32)

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if batch_tokens is None:
        batch_tokens = 65536 if device.startswith("cuda") else 4096

    model, alphabet = _load(model_name, weight_dir)
    model.eval().to(device)
    conv = alphabet.get_batch_converter()
    L, D = model.num_layers, model.embed_dim
    ss = [clean(x)[:max_len] for x in seqs]
    out = np.zeros((len(ss), D), dtype=np.float32)
    use_amp = fp16 and device.startswith("cuda")

    for bidx in _batches(ss, batch_tokens, max_len):
        _, _, toks = conv([(f"p{i}", ss[i]) for i in bidx])
        toks = toks.to(device, non_blocking=True)
        with torch.no_grad():
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    r = model(toks, repr_layers=[L])["representations"][L]
            else:
                r = model(toks, repr_layers=[L])["representations"][L]
        r = r.float()
        for k, i in enumerate(bidx):
            out[i] = r[k, 1:len(ss[i]) + 1].mean(0).cpu().numpy()

    np.save(p, out)
    return out

def embed_batch(tags, model_name="esm2_t6_8M_UR50D", **kw):

    return {tag: embed(seqs, tag, model_name, **kw) for tag, seqs in tags}
