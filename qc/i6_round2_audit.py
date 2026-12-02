"""Independent round-two I6 cache audit and CPU fp32 swap rerun."""
import json, math, resource, sys, random
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
C = ROOT / "results" / "i6" / "cache"
OUT=ROOT/'results/qc/i6-round2.json'
def load(n): return json.loads((C/n).read_text())
def bootstrap(subjects, a, b, reps=1000, seed=70):
    groups={}
    for i,s in enumerate(subjects): groups.setdefault(s,[]).append(i)
    names=sorted(groups); rng=np.random.default_rng(seed); ratios=[]
    for _ in range(reps):
        draw=rng.choice(len(names),size=len(names),replace=True)
        ix=[j for k in draw for j in groups[names[int(k)]]]
        ma=sum(a[i] for i in ix)/len(ix)
        mb=sum(b[i] for i in ix)/len(ix)
        if ma>0: ratios.append(mb/ma)
    return {'n':len(ratios),'low':float(np.percentile(ratios,2.5)),'high':float(np.percentile(ratios,97.5)),'mean':float(np.mean(ratios))}
def main():
    d=load('eval_q15_to_smol.json'); trials=load('trials_q15_to_smol_test.json')['trials']
    meta=load('q15_meta.json'); idx={x['id']:i for i,x in enumerate(meta['items'])}
    keys=np.load(C/'q15_keys.npz',mmap_mode='r')['keys']
    rng=random.Random(6); sample=rng.sample(range(len(trials)),20)
    inspections=[]; cos=[]; nr=[]
    for i in sample:
        t=trials[i]; a=meta['items'][t['matched_row']]; b=meta['items'][t['mismatched_row']]
        # prompt text is reproducible from the committed probe record and sink prefix; ids are cached verbatim.
        cos.append(float(np.dot(keys[t['matched_row'],23].astype('f8'),keys[t['mismatched_row'],23].astype('f8'))/(np.linalg.norm(keys[t['matched_row'],23])*np.linalg.norm(keys[t['mismatched_row'],23]))))
        nr.append(float(np.linalg.norm(keys[t['mismatched_row'],23])/np.linalg.norm(keys[t['matched_row'],23])))
        inspections.append({'trial':i,'source':t['source'],'target':t['target'],'relation_s':t['relation_s'],'relation_t':t['relation_t'],'matched_id':a['id'],'mismatched_id':b['id'],'matched_subject':a['subject'],'mismatched_subject':b['subject'],'matched_answer':a['answer_id'],'mismatched_answer':b['answer_id'],'matched_pos':a['last_pos'],'mismatched_pos':b['last_pos'],'matched_tokens':a['input_ids'],'mismatched_tokens':b['input_ids'],'target_pos':t['target_pos'],'target_tokens':t['target_input_ids']})
    cells=[]
    for c in d['test_cells']:
        if 'arms' not in c: continue
        x=c['arms']['MATCHED']['HIT']['hits']; y=c['arms']['MISMATCHED']['HIT']['hits']
        subjects=[t['source'] for t in trials]
        cells.append({'cell':c['label'],'layers':[c['l_A'],c['l_B']],'bootstrap':bootstrap(subjects,x,y),'saved':next((r['ratio_bootstrap'] for r in d['readings'] if r['label_cell']==c['label']),None)})
    # Independent CPU fp32 rerun, constructing the Procrustes map and residual hook here.
    import os
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.set_num_threads(4)
    dstmeta=load('smol_meta.json'); dstkeys=np.load(C/'smol_keys.npz')['keys']
    split=json.loads((ROOT/'interp/data/split_v2.json').read_text()); fitset=set(split['fit_subjects'])
    srcidx={x['id']:i for i,x in enumerate(meta['items'])}; dstidx={x['id']:i for i,x in enumerate(dstmeta['items'])}
    fitids=[x['id'] for x in dstmeta['items'] if x['subject'] in fitset and x['id'] in srcidx]
    A=np.asarray([keys[srcidx[k],23] for k in fitids],dtype=np.float64); B=np.asarray([dstkeys[dstidx[k],10] for k in fitids],dtype=np.float64)
    ma=A.mean(0); mb=B.mean(0); ac=A-ma; bc=B-mb
    U,_,Vt=np.linalg.svd(bc.T@ac,full_matrices=False); R=U@Vt; scale=np.linalg.norm(bc)/np.linalg.norm(ac)
    tok=AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-1.7B',revision='effd688a12921b4cc83e3312b6feb579f70f9c71',local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained('HuggingFaceTB/SmolLM2-1.7B',revision='effd688a12921b4cc83e3312b6feb579f70f9c71',local_files_only=True,torch_dtype=torch.float32,low_cpu_mem_usage=True).to('cpu').eval()
    def score(raw,t):
        v=scale*(np.asarray(raw,dtype=np.float64)-ma)@R.T+mb
        ids=torch.tensor([t['target_input_ids']],dtype=torch.long); pos=int(t['target_pos'])
        def hook(_m,_i,out):
            h=out[0] if isinstance(out,tuple) else out; h=h.clone(); h[0,pos]=torch.as_tensor(v,dtype=h.dtype); return (h,)+out[1:] if isinstance(out,tuple) else h
        h=model.model.layers[10].register_forward_hook(hook)
        try:
            with torch.inference_mode(): pred=int(model(input_ids=ids,use_cache=False).logits[0,-1].argmax())
        finally: h.remove()
        return pred
    evalcell=next(c for c in d['test_cells'] if c.get('label')=='i2b')
    pred_out={}
    for arm,rowkey in [('MATCHED','matched_row'),('MISMATCHED','mismatched_row')]:
        preds=[]
        for t in trials:
            raw=keys[t[rowkey],23]
            preds.append(score(raw,t))
        pred_out[arm]=preds
    del model; import gc; gc.collect()
    # Distinct prompt-key geometry by cell at the tested cross-model source layer.
    part=load('part_b.json'); z=np.load(C/'part_b_donor.npz',mmap_mode='r')
    def kappa(x,y):
        n=len(x); po=sum(int(a==b) for a,b in zip(x,y))/n; p1=sum(x)/n; p2=sum(y)/n; pe=p1*p2+(1-p1)*(1-p2); return (po-pe)/(1-pe) if pe<1 else 1.0
    producer={a:evalcell['arms'][a]['preds'] for a in ('MATCHED','MISMATCHED')}
    agreement={}
    for arm,preds in pred_out.items():
        gold=[int(int(p)==t['hit_id']) for p,t in zip(producer[arm],trials)]; own=[int(int(p)==t['hit_id']) for p,t in zip(preds,trials)]
        agreement[arm]={'kappa':kappa(gold,own),'exact_prediction_agreement':sum(a==b for a,b in zip(producer[arm],preds))/len(preds),'producer_hit_count':sum(gold),'rerun_hit_count':sum(own)}
    result={'samples':inspections,'geometry':{'n':len(cos),'mean_cosine_L23':float(np.mean(cos)),'mean_norm_ratio_L23':float(np.mean(nr))},'bootstraps':cells,'rerun':agreement,'part_b_state_shape':list(z['states'].shape),'part_b_layers':z['layers'].tolist(),'rss_ru_maxrss':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
    OUT.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({'output':str(OUT),'mean_cosine':result['geometry']['mean_cosine_L23'],'mean_norm_ratio':result['geometry']['mean_norm_ratio_L23'],'bootstrap':cells,'rss':result['rss_ru_maxrss']}))
if __name__=='__main__': main()
