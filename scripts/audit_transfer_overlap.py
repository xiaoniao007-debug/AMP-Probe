from collections import Counter, defaultdict
import csv, json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

p=Path("data")
d=pq.read_table(p/"modeling_ready/classification_realneg.parquet",
                columns=["sequence","label","split_homology"]).to_pydict()
bench={part: {s for s,k in zip(d["sequence"],d["split_homology"]) if k==part} for part in ("train","val","test")}
def fasta(f,want):
    label, buf = None,[]
    for line in f.read_text().splitlines() + [">"]:
        if line.startswith(">"):
            if label==want and buf:
                yield "".join(buf).upper()
            label=line[1:2]
            buf=[]
        else:
            buf.append(line.strip())
report={}
for name,pf,nf in (
    ("AMPlify","AMPlify_AMPlify.fasta","amplify_neg_clean.fasta"),
    ("DAMP","AMPScanner_AMPScanner.fasta","ampscanner_neg_clean.fasta")):
    pos=list(fasta(p/"benchmarks"/pf,"1")); neg=list(fasta(p/"benchmarks"/nf,"0"))
    seq=pos+neg
    y=np.r_[np.ones(len(pos)),np.zeros(len(neg))]
    runs=[]
    for seed in range(5):
        tr,held=train_test_split(np.arange(len(seq)),test_size=.4,stratify=y,random_state=seed)
        va,te=train_test_split(held,test_size=.5,stratify=y[held],random_state=seed)
        train={seq[i] for i in tr}; val={seq[i] for i in va}
        seen = train | val
        runs.append({"seed":seed,
                     "external_test_rows_seen_in_external_train_or_val":sum(seq[i] in seen for i in te),
                     "ampbench_test_rows_seen_in_external_train_or_val":sum(s in seen for s,k in zip(d["sequence"],d["split_homology"]) if k=="test")})
    amp_seen = bench["train"] | bench["val"]
    report[name]={"external_rows_seen_in_ampbench_train_or_val":sum(s in amp_seen for s in seq),
                  "seeds":runs}
with (p/"ampcard/ampcards.csv").open() as f:
    reader=csv.DictReader(f)
    names=reader.fieldnames or []
    seqfield=next((n for n in names if n.lower()=="sequence"),None)
    pmfield=next((n for n in names if n.lower() in ("pmid","pubmed_id")),None)
    if seqfield and pmfield:
        table=pq.read_table(p/"modeling_ready/classification_realneg.parquet",
                columns=["sequence","label","split_temporal"]).to_pydict()
        split_by_pos={s:part for s,lab,part in zip(table["sequence"],table["label"],table["split_temporal"]) if lab==1}
        parts=defaultdict(set)
        for r in reader:
            s=r[seqfield].upper()
            pm=r[pmfield].strip()
            if s in split_by_pos and pm.isdigit() and int(pm)>0:
                parts[pm].add(split_by_pos[s])
        report["all_numeric_source_pmids"]={"n":len(parts),"cross_partition":sum(len(v)>1 for v in parts.values()),
                 "train_test":sum({"train","test"}<=v for v in parts.values())}
    else:
        report["pmid_audit"]={"available_fields":names}
Path("results/transfer_overlap.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
