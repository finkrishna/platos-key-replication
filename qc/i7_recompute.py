#!/usr/bin/env python3
"""Independent arithmetic audit of the committed I7 per-fact output."""
import json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/i7/stage1_v2.json"
OUT = ROOT / "results/qc/i7-recompute.json"

def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n = n10+n01
    p = 1.0 if n == 0 else min(1.0, 2*sum(math.comb(n,k) for k in range(min(n10,n01)+1))*0.5**n)
    return {"n10":n10,"n01":n01,"n_discordant":n,"p":p}

def paired_bootstrap(a,b,groups,seed=20261229,n_boot=1000,c=None):
    a,b,g=np.asarray(a,float),np.asarray(b,float),np.asarray(groups)
    c=None if c is None else np.asarray(c,float)
    cells=[np.where(g==v)[0] for v in sorted(set(g.tolist()))]
    rng=np.random.default_rng(seed); values=[]
    for _ in range(n_boot):
        idx=np.concatenate([rng.choice(cell,size=len(cell),replace=True) for cell in cells])
        if c is not None:
            den=a[idx].mean()-c[idx].mean()
            if abs(den)<1e-12: continue
            values.append((b[idx].mean()-c[idx].mean())/den)
        else: values.append(a[idx].mean()-b[idx].mean())
    return {"n":len(values),"low":float(np.percentile(values,2.5)),"high":float(np.percentile(values,97.5)),"mean":float(np.mean(values))}

def cluster_ratio(a,b,subjects,seed=70,n_boot=1000):
    clusters={s:np.where(np.asarray(subjects)==s)[0] for s in sorted(set(subjects))}
    names=list(clusters); a,b=np.asarray(a,float),np.asarray(b,float)
    rng=np.random.default_rng(seed); vals=[]
    for _ in range(n_boot):
        idx=np.concatenate([clusters[names[int(k)]] for k in rng.choice(len(names),len(names),replace=True)])
        den=b[idx].sum()
        if den: vals.append(float(a[idx].sum()/den))
    return {"point":float(a.sum()/b.sum()),"n":len(vals),"low":float(np.percentile(vals,2.5)),"high":float(np.percentile(vals,97.5)),"mean":float(np.mean(vals))}

def main():
    root=json.loads(DATA.read_text())
    out={"source":"results/i7/stage1_v2.json", "independent_recompute":True,"directions":{},"limits":[]}
    for direction,d in root["directions"].items():
        arms=d["test"]
        ref=arms["FULL"]
        arrays={a:np.asarray(v["hits"],dtype=bool) for a,v in arms.items()}
        dark=np.asarray(ref["dark_mask"],dtype=bool)
        batch=np.asarray(ref["batch_ids"])
        row={"n":len(ref["ids"]),"arm_counts":{},"mcnemar":{},"absent_full_hit_rows":[],"preservation_counts":{},"reported_comparisons":d["comparisons"]}
        for a,h in arrays.items():
            row["arm_counts"][a]={"k":int(h.sum()),"n":len(h),"dark_k":int(h[dark].sum()),"dark_n":int(dark.sum()),"absent_k":int(h[~dark].sum()),"absent_n":int((~dark).sum())}
        for x,y in [("FULL","SHUF"),("FULL","RAND-DIR"),("FULL","BARE-D"),("BARE-D","RAND-DIR")]:
            row["mcnemar"][x+"_vs_"+y]=mcnemar(arrays[x],arrays[y])
        row["mcnemar"]["FULL_vs_SHUF_absent"]=mcnemar(arrays["FULL"][~dark],arrays["SHUF"][~dark])
        row["absent_full_hit_rows"]=[{"test_row":int(i),"dataset_index":int(ref["ids"][i]),"bare_d_hit":bool(arrays["BARE-D"][i])} for i in np.where((~dark)&arrays["FULL"])[0]]
        row["preservation_counts"]={a:[(int(x["k"]),int(x["n"])) for x in v["preservation_batches"]] for a,v in arms.items()}
        # Recompute the report's pooled share directly from paired hit vectors.
        f,b,r=(arrays[z].mean() for z in ("FULL","BARE-D","RAND-DIR"))
        row["share_point"]=(float(b-r)/float(f-r)) if f!=r else None
        row["recomputed_bootstrap"]={
            "FULL_minus_RAND-DIR":paired_bootstrap(arrays["FULL"],arrays["RAND-DIR"],batch),
            "BARE-D_minus_RAND-DIR":paired_bootstrap(arrays["BARE-D"],arrays["RAND-DIR"],batch),
            "bare_share":paired_bootstrap(arrays["FULL"],arrays["BARE-D"],batch,c=arrays["RAND-DIR"]),
        }
        # Swap ratios use subject cluster resampling. The report carries source
        # subjects, so this resamples the same identity unit independently.
        sw=d["swap"]
        row["swap_recompute"]={}
        for numerator,denominator,key in [("rotation","self_swap","rotation_over_self_swap"),("B-lex(nl)","self_swap","blex_nl_over_self_swap")]:
            row["swap_recompute"][key]=cluster_ratio(sw["arms"][numerator]["hits"],sw["arms"][denominator]["hits"],sw["source_subjects"])
        row["direction_status"]=d["status"]
        out["directions"][direction]=row
    s0=json.loads((ROOT/"results/i7/stage0_v2.json").read_text())
    out["stage0"]={"full_k":s0["FULL"]["transfer_all"]["k"],"full_n":s0["FULL"]["transfer_all"]["n"],"shuf_k":s0["SHUF"]["transfer_all"]["k"],"shuf_n":s0["SHUF"]["transfer_all"]["n"],"full_preserve_k":s0["FULL"]["preserve"]["k"],"preserve_n":s0["FULL"]["preserve"]["n"],"gate":s0["gate"]}
    out["limits"]=["Artifacts omit per-fact prompt text, subject, relation, answer and case_id; absent successes can only be listed by serialized dataset row index.","Stage 1 omits VAL, fit, background and preserve row IDs; exact independent kernel replay cannot be derived from saved IDs alone.","Unrelated-prompt target-token base rates cannot be computed from current artifacts."]
    OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(out,indent=2)+"\n")
    print(OUT)

if __name__=="__main__": main()
