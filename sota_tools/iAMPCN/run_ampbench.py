import os, sys, json
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import model as M

OUTPUT_DIR = os.path.abspath(os.path.join(HERE, "..", "..", "results", "sota_external"))
SEQJSON = os.path.join(OUTPUT_DIR, "seqs_to_score.json")
OUTJSON = os.path.join(OUTPUT_DIR, "iAMPCN_scores.json")
MODEL_DIR = os.path.join(HERE, "models", "AMP_1st")
SEQ_LEN = 200
BATCH = 1024
CHUNK = 2000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _pad(te, dim, max_len, s):
    if max_len > len(s):
        return np.vstack([te, np.zeros((max_len - len(s), dim))])
    if max_len == len(s):
        return np.array(te)
    return np.array(te[:max_len])

def AAI_embedding(seq, max_len=200):
    f = open('data/AAindex.txt'); text = f.read(); f.close()
    text = text.split('\n')
    while '' in text: text.remove('')
    cha = text[0].split('\t')
    while '' in cha: cha.remove('')
    cha = cha[1:]
    index = []
    for i in range(1, len(text)):
        temp = text[i].split('\t')
        while '' in temp: temp.remove('')
        temp = temp[1:]
        for j in range(len(temp)): temp[j] = float(temp[j])
        index.append(temp)
    index = np.array(index)
    D = {cha[j]: index[:, j] for j in range(len(cha))}
    D['X'] = np.zeros(531)
    out = []
    for s in seq:
        te = [D.get(c, np.zeros(531)) for c in s]
        out.append(_pad(te, 531, max_len, s))
    return torch.from_numpy(np.array(out)).float()

def BLOSUM62_embedding(seq, max_len=200):
    f = open('data/blosum62.txt'); text = f.read(); f.close()
    text = text.split('\n')
    while '' in text: text.remove('')
    cha = text[0].split(' ')
    while '' in cha: cha.remove('')
    index = []
    for i in range(1, len(text)):
        temp = text[i].split(' ')
        while '' in temp: temp.remove('')
        for j in range(len(temp)): temp[j] = float(temp[j])
        index.append(temp)
    index = np.array(index)
    D = {cha[j]: index[:, j] for j in range(len(cha))}
    out = []
    for s in seq:
        te = [D.get(c, np.zeros(23)) for c in s]
        out.append(_pad(te, 23, max_len, s))
    return torch.from_numpy(np.array(out)).float()

def PAAC_embedding(seq, max_len=200):
    f = open('data/PAAC.txt'); text = f.read(); f.close()
    text = text.split('\n')
    while '' in text: text.remove('')
    cha = text[0].split('\t')
    while '' in cha: cha.remove('')
    cha = cha[1:]
    index = []
    for i in range(1, len(text)):
        temp = text[i].split('\t')
        while '' in temp: temp.remove('')
        temp = temp[1:]
        for j in range(len(temp)): temp[j] = float(temp[j])
        index.append(temp)
    index = np.array(index)
    D = {cha[j]: index[:, j] for j in range(len(cha))}
    D['X'] = np.zeros(3)
    out = []
    for s in seq:
        te = [D.get(c, np.zeros(3)) for c in s]
        out.append(_pad(te, 3, max_len, s))
    return torch.from_numpy(np.array(out)).float()

def onehot_embedding(seq, max_len=200):
    char_list = 'ARNDCQEGHILKMFPSTWYVX'
    char_dict = {char_list[i]: i for i in range(len(char_list))}
    out = []
    for s in seq:
        te = []
        for c in s:
            codings = np.zeros(21)
            if c in char_dict:
                codings[char_dict[c]] = 1
            else:
                codings[20] = 1
            te.append(codings)
        out.append(_pad(te, 21, max_len, s))
    return torch.from_numpy(np.array(out)).float()

def main():
    recs = json.load(open(SEQJSON))
    seqs = [str(r["sequence"]).upper() for r in recs]
    rids = [str(r["row_id"]) for r in recs]
    N = len(seqs)
    print("device", DEVICE, "N", N, flush=True)

    AAI_all, OH_all, BL_all, PA_all = [], [], [], []
    for start in range(0, N, CHUNK):
        end = min(start + CHUNK, N)
        AAI_all.append(AAI_embedding(seqs[start:end], SEQ_LEN).to(DEVICE))
        OH_all.append(onehot_embedding(seqs[start:end], SEQ_LEN).to(DEVICE))
        BL_all.append(BLOSUM62_embedding(seqs[start:end], SEQ_LEN).to(DEVICE))
        PA_all.append(PAAC_embedding(seqs[start:end], SEQ_LEN).to(DEVICE))
    print("embeddings done", flush=True)

    net = M.SequenceMultiTypeMultiCNN_1(
        d_input=[531, 21, 23, 3], vocab_size=21, seq_len=SEQ_LEN,
        dropout=0.1, d_another_h=128, k_cnn=[2, 3, 4, 5, 6], d_output=1).to(DEVICE)
    preds = np.zeros((10, N), dtype=np.float32)
    for cv in range(10):
        sd = torch.load(os.path.join(MODEL_DIR, f"textcnn_cdhit_40_{cv}.pth.tar"),
                        map_location="cpu")["state_dict"]
        net.load_state_dict(sd)
        net.eval()
        with torch.no_grad():
            for i, start in enumerate(range(0, N, CHUNK)):
                end = min(start + CHUNK, N)
                dl = torch.utils.data.DataLoader(
                    torch.utils.data.TensorDataset(
                        AAI_all[i], OH_all[i], BL_all[i], PA_all[i]),
                    batch_size=BATCH, shuffle=False)
                pv = []
                for a, o, b, p in dl:
                    pv.append(net(a, o, b, p).cpu().numpy().reshape(-1))
                preds[cv, start:end] = np.concatenate(pv)
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        print(f"fold {cv} done", flush=True)
    avg = preds.mean(axis=0)
    out = {rids[i]: float(avg[i]) for i in range(N)}
    json.dump(out, open(OUTJSON, "w"), ensure_ascii=False)
    print("WROTE", OUTJSON, "N=", N, flush=True)

if __name__ == "__main__":
    main()
