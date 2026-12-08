import re

RES_MASS = {"G": 57.0519, "A": 71.0788, "S": 87.0782, "P": 97.1167, "V": 99.1326, "T": 101.1051,
            "C": 103.1388, "L": 113.1594, "I": 113.1594, "N": 114.1038, "D": 115.0886,
            "Q": 128.1307, "K": 128.1741, "E": 129.1155, "M": 131.1926, "H": 137.1411,
            "F": 147.1766, "R": 156.1875, "Y": 163.1760, "W": 186.2132}
WATER = 18.01528

KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5, "G": -0.4,
      "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8,
      "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2}

HYDROPHOBIC = set("AVILMFCW")
AROMATIC = set("FWYH")
POSITIVE = set("KR")
NEGATIVE = set("DE")

STD20 = set(RES_MASS)

def clean(seq):

    return re.sub(r"[^A-Z]", "", (seq or "").upper())

def molecular_weight(seq):
    s = clean(seq)
    if not s: return None
    m = sum(RES_MASS.get(c, 110.0) for c in s) + WATER
    return round(m, 2)

def net_charge(seq, ph=7.0):

    s = clean(seq)
    return round(sum(1.0 for c in s if c in POSITIVE)
                 - sum(1.0 for c in s if c in NEGATIVE)
                 + 0.1 * sum(1.0 for c in s if c == "H"), 2)

def gravy(seq):
    s = clean(seq)
    return round(sum(KD.get(c, 0.0) for c in s) / max(1, len(s)), 3)

def hydrophobic_ratio(seq):
    s = clean(seq)
    return round(sum(1 for c in s if c in HYDROPHOBIC) / max(1, len(s)), 3)

def aromatic_ratio(seq):
    s = clean(seq)
    return round(sum(1 for c in s if c in AROMATIC) / max(1, len(s)), 3)

def charge_density(seq):
    s = clean(seq)
    return round(net_charge(s) / max(1, len(s)), 4)

def kmers(seq, k=3):
    s = clean(seq)
    if len(s) < k: return frozenset([s]) if s else frozenset()
    return frozenset(s[i:i + k] for i in range(len(s) - k + 1))

def features(seq):
    s = clean(seq)
    return {"length": len(s), "molecular_weight": molecular_weight(s), "net_charge": net_charge(s),
            "gravy": gravy(s), "hydrophobic_ratio": hydrophobic_ratio(s),
            "aromatic_ratio": aromatic_ratio(s), "charge_density": charge_density(s),
            "nonstandard": "".join(sorted({c for c in s if c not in STD20}))}

def to_uM(value, unit, mw):

    if value is None or unit is None or value <= 0: return None
    u = unit.strip().lower()
    if u == "um": return value
    if u in ("mm", "umol/ml"): return value * 1000.0
    if u in ("nm", "pmol/ml"): return value / 1000.0
    if u == "ug/ml":
        if not mw: return None
        return value * 1000.0 / mw
    if u == "ug/l":
        if not mw: return None
        return value / mw
    if u == "ng/ml":
        if not mw: return None
        return value / mw
    if u == "mg/ml":
        if not mw: return None
        return value * 1e6 / mw
    return None

def greedy_clusters(seqs, threshold=0.5, k=3, max_n=12000):

    if len(seqs) > max_n:
        return list(range(len(seqs)))
    import math
    items = [(i, kmers(s, k), len(s)) for i, s in enumerate(seqs)]
    order = sorted(range(len(items)), key=lambda i: -items[i][1].__len__())
    labels = [-1] * len(items)
    reps = []
    cid = 0
    for idx in order:
        _, ks, L = items[idx]
        best, bestj = None, -1
        for j, (c, rks, rL) in enumerate(reps):
            if abs(L - rL) > max(L, rL) * 0.5: continue
            inter = len(ks & rks)
            if not inter: continue
            jac = inter / float(len(ks) + len(rks) - inter)
            if jac >= threshold and (best is None or jac > best):
                best, bestj = jac, c
        if best is None:
            reps.append((cid, ks, L)); labels[idx] = cid; cid += 1
        else:
            labels[idx] = bestj
    return labels

if __name__ == "__main__":
    s = "GLWSKIKEVGKEAAKAAAKAAGKAALGAVSEAV"
    print("seq", s, len(s))
    print("features", features(s))
    print("MW  ->  换算检验：1 ug/ml 的该肽 =", round(to_uM(1, "ug/ml", features(s)["molecular_weight"]), 4), "uM")
    print("µM  ->  1 ug/ml ÷ MW ×1000 =", round(1000 / features(s)["molecular_weight"], 4))
    print("cluster demo", greedy_clusters([s, s[:-3], s[::-1], "ACDEFGHIKLMNPQRSTVWY"]))
