from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq
import json
p=Path("data/modeling_ready")
result={}
for table in ("classification_realneg","classification_shuffle"):
    f=p/(table+".parquet")
    cols=pq.read_table(f).to_pydict()
    labels=cols["label"]
    seqs=cols["sequence"]
    result[table]={}
    for split in ("random","homology","species","temporal"):
        parts=cols["split_"+split]
        ids=cols.get("pair_id")
        train=[i for i,k in enumerate(parts) if k=="train"]
        t=[i for i,k in enumerate(parts) if k=="test" and len(seqs[i] or "")>=10]
        train_seqs={seqs[i] for i in train}
        entry={"labels":dict(Counter(int(labels[i]) for i in t)),
               "exact_test_rows_seen_in_train":sum(seqs[i] in train_seqs for i in t)}
        if ids:
            by_pair={}
            for i in t:
                if ids[i] is not None:
                    by_pair.setdefault(ids[i],[]).append(int(labels[i]))
            train_pairs={ids[i] for i in train if ids[i] is not None}
            entry.update(clean_test_pairs=len(by_pair), complete_pairs=sum(sorted(v)==[0,1] for v in by_pair.values()),
                         cross_train_test_pair_ids=len(train_pairs & set(by_pair)))
        a,b=(Counter("".join(sorted(seqs[i])) for i in t if int(labels[i])==lab) for lab in (0,1))
        entry["exact_composition_multisets_equal"]=a==b
        result[table][split]=entry
out=Path("results/split_decoy_audit.json")
out.write_text(json.dumps(result,indent=2))
print(out.read_text())
