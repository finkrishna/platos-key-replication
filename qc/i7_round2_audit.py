"""Independent checks over the frozen I7c artifacts; no model loading."""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "results/i7/manifest.json").read_text())
recall = json.loads((ROOT / "results/i7/recall_vectors.json").read_text())
stage = json.loads((ROOT / "results/i7/stage1_v2.json").read_text())
wrong = json.loads((ROOT / "results/i7/i7c_results.json").read_text())
facts = json.loads((ROOT / "results/i7/test_facts.json").read_text())

def pair(a, b):
    n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b))
    return n10, n01

def exact_mcnemar(n10, n01):
    n=n10+n01
    if not n: return 1.0
    return min(1.0, 2.0*sum(math.comb(n,k) for k in range(min(n10,n01)+1))/(2**n))

out = {"split_checks": {}, "disjointness": {}, "wrong_mcnemar": {}, "absent_target_controls": {}}
for name, d in manifest["directions"].items():
    pools = {k: d["ids"][k] for k in ("val", "fit", "bg", "preserve", "dkn", "swap_fit")}
    pools["test"] = d["ids"]["test"]
    # bg is intentionally a subset of fit; all other pools must be disjoint.
    dis = {}
    keys = list(pools)
    for i, a in enumerate(keys):
        for b in keys[i+1:]:
            ids_a, ids_b = set(pools[a]), set(pools[b])
            same_case = len(ids_a & ids_b)
            same_subj = len({manifest["directions"][name][a][j]["subject"] for j in ()} & set()) if False else 0
            # Manifest fact records provide subjects by pool, while bg subset fit is expected.
            def recs(key):
                if key=="test": return [r for batch in d["test_batches"] for r in batch]
                v=d[key]
                return v
            sa={r["subject"] for r in recs(a)}; sb={r["subject"] for r in recs(b)}
            dis[f"{a}/{b}"]={"case_id_overlap":same_case,"subject_overlap":len(sa&sb),"expected_subset":(a,b)==("fit","bg") or (a,b)==("bg","fit")}
    extra_ids=d["ids_wrong_subj_extras"]
    base={i for k in pools for i in pools[k]}
    extra_records=d["wrong_subj_extras"]
    all_pool_subjects={r['subject'] for k in pools for r in ([r for batch in d['test_batches'] for r in batch] if k=='test' else d[k])}
    out["disjointness"][name]={"pool_pairs":dis,"wrong_extra_case_overlap":len(base & set(extra_ids)),"wrong_extra_subject_overlap":len({r['subject'] for r in extra_records}&all_pool_subjects)}
    # Frozen TEST id comparison against Stage 1 vectors.
    saved=stage["directions"][name]["test"]
    match=saved["FULL"]["ids"]==d["ids"]["test"]
    out["split_checks"][name]={"manifest_test_index_match":d["test_index_match"],"stage1_test_match":match,"batch_sizes":[len(x) for x in d["test_batches"]]}
    new=wrong["directions"][name]
    full=stage["directions"][name]["test"]["FULL"]["hits"]
    wh=new["test"]["WRONG-SUBJ-DONOR"]["hits"]
    n10,n01=pair(full,wh)
    out["wrong_mcnemar"][name]={"FULL_vs_new_WRONG_n10_n01":[n10,n01],"recomputed_exact_p":exact_mcnemar(n10,n01),"reported":new["comparisons"]["mcnemar_FULL_vs_WRONG-SUBJ-DONOR"]}

# Same-target control rates among the 28 full-absent cases.
dm=manifest["directions"]["mistral_to_qwen"]
absent_ids=set()
for batch in dm["test_batches"]:
    for rec in batch:
        idx=rec["dataset_index"]
        if rec["target_true_first_token_id"] not in (None,-1):
            # Cross-check absent membership using the recipient's saved recall rank.
            if int(recall["ranks_qwen"][idx])>10 and stage["directions"]["mistral_to_qwen"]["test"]["FULL"]["hits"][sum(len(x) for x in dm["test_batches"][:dm["test_batches"].index(batch)])+batch.index(rec)]:
                absent_ids.add(idx)
rows={r["dataset_index"]:r for b in dm["test_batches"] for r in b}
tf=facts["directions"]["mistral_to_qwen"]
target_counts={}
for idx in sorted(absent_ids):
    target=rows[idx]["target_true_first_token_str"].strip()
    target_counts[target]=target_counts.get(target,0)+1
arms=stage["directions"]["mistral_to_qwen"]["test"]
new_wrong=wrong["directions"]["mistral_to_qwen"]["test"]["WRONG-SUBJ-DONOR"]["hits"]
for target in target_counts:
    ids=[r["dataset_index"] for b in dm["test_batches"] for r in b if r["target_true_first_token_str"].strip()==target and int(recall["ranks_qwen"][r["dataset_index"]])>10]
    pos=[j for j,r in enumerate([r for b in dm["test_batches"] for r in b]) if r["dataset_index"] in set(ids)]
    out["absent_target_controls"][target]={"n_absent_with_target":len(ids),"FULL_hits":sum(arms["FULL"]["hits"][j] for j in pos),"RAND-DIR_hits":sum(arms["RAND-DIR"]["hits"][j] for j in pos),"SHUF_hits":sum(arms["SHUF"]["hits"][j] for j in pos),"new_WRONG-SUBJ_hits":sum(new_wrong[j] for j in pos)}
out["absent_target_fact_count"] = len(absent_ids)
(ROOT/"results/qc/i7-round2-audit.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))
