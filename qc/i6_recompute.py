"""Independent checks of saved I6 outcome counts and binomial bounds.

Uses only the committed results artifact. It intentionally does not import run_i6.
Memory high-water RSS is measured in this process with resource.getrusage.
"""
import json, math, resource
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / 'results/i6/results.json'
OUT = ROOT / 'results/qc/i6-recompute.json'

def sf(k, n, p):
    if k <= 0: return 1.0
    if k > n or p <= 0: return 0.0
    if p >= 1: return 1.0
    logs = [math.lgamma(n+1)-math.lgamma(i+1)-math.lgamma(n-i+1)+i*math.log(p)+(n-i)*math.log1p(-p) for i in range(k,n+1)]
    peak=max(logs)
    return min(1.0, math.exp(peak)*sum(math.exp(x-peak) for x in logs))

def cp_lower(k,n,alpha=.05):
    if not k or not n: return 0.0
    lo,hi=0.0,1.0
    for _ in range(80):
        mid=(lo+hi)/2
        if sf(k,n,mid)>alpha: hi=mid
        else: lo=mid
    return lo

src=json.loads(IN.read_text())
rows=[]; mismatches=[]
for name,d in src['directions'].items():
  for c in d['test_cells']:
    if 'arms' not in c: continue
    n=None
    for arm,a in c['arms'].items():
      flags=a['HIT']['hits']; n=len(flags)
      expected={'HIT':a['HIT']['k'],'LEAK':a['LEAK']['k'],'STAY':a['STAY']['k']}
      got={key:sum(int(v) for v in a[key]['hits']) for key in expected}
      for key in expected:
        if got[key] != expected[key]: mismatches.append(f'{name}/{c["label"]}/{arm}/{key}: {got[key]} != {expected[key]}')
      if any(len(a[key]['hits']) != n for key in expected): mismatches.append(f'{name}/{c["label"]}/{arm}: vector length mismatch')
    mm=c['arms']['MATCHED']['HIT']['k']; mu=c['arms']['MISMATCHED']['HIT']['k']; lk=c['arms']['MISMATCHED']['LEAK']['k']; ck=c['arms']['OTHER']['LEAK']['k']
    reading=next((r for r in d['readings'] if r.get('label_cell')==c['label']),None)
    rows.append({'direction':name,'cell':c['label'],'layers':[c['l_A'],c['l_B']],'n':n,
      'MATCHED_HIT':mm,'MISMATCHED_HIT':mu,'MISMATCHED_LEAK':lk,'OTHER_LEAK':ck,
      'ratio':mu/mm if mm else None,'leak_rate':lk/n if n else None,
      'CP95_one_sided_lower':cp_lower(lk,n) if n else None,
      'saved_reading':reading})
# arithmetic checks for metadata rates and the report's ratio/CP values
for row in rows:
  d=src['directions'][row['direction']]
  c=next(c for c in d['test_cells'] if c.get('label')==row['cell'] and 'arms' in c)
  for a in c['arms'].values():
    for k in ('HIT','LEAK','STAY'):
      if abs(a[k]['rate']-a[k]['k']/a[k]['n'])>1e-12: mismatches.append(f"{row['direction']}/{row['cell']}: {k} rate mismatch")
  r=row['saved_reading']
  if r:
    for k,v in [('ratio',row['ratio']),('leak_rate',row['leak_rate']),('leak_cp_lower',row['CP95_one_sided_lower'])]:
      if abs(r[k]-v)>1e-10: mismatches.append(f"{row['direction']}/{row['cell']}: saved {k} differs")
# Same-ID Part B paired comparisons, stratified by donor-source type.
i6=json.loads(IN.read_text()); i4=json.loads((ROOT/'results/i4/results.json').read_text())
pb=i6['part_b']; i4d=i4['directions']['smol_to_q15']['test_pooled']; rand=i4['i4d']['test']['arms']['RAND-DIR']
lookup={int(v):i for i,v in enumerate(i4d['FULL']['ids'])}
order=[lookup[int(v)] for v in pb['ids']]
source_names=[s['source'] for s in pb['sources']]
def exact_mcnemar(a,b,idx):
    n01=sum(not bool(a[i]) and bool(b[i]) for i in idx)
    n10=sum(bool(a[i]) and not bool(b[i]) for i in idx)
    n=n01+n10
    if not n: return {'n01':n01,'n10':n10,'discordant':n,'p_two_sided':1.0}
    k=min(n01,n10); tail=sum(math.comb(n,j) for j in range(k+1))/2**n
    return {'n01':n01,'n10':n10,'discordant':n,'p_two_sided':min(1.,2*tail)}
part_b_strata={}
for label,source in [('counterfact_other','counterfact_other'),('template_X_is','template_X_is')]:
  ix=[j for j,s in enumerate(source_names) if s==source]
  h=[bool(v) for v in pb['hits']]
  comps={}
  for arm, vals in [('FULL',i4d['FULL']['hits']),('BARE-D',i4d['BARE-D']['hits']),('RAND-DIR',rand['hits'])]:
    aligned=[bool(vals[k]) for k in order]
    comps[arm]={'hits':sum(h[j] for j in ix),'rate':sum(h[j] for j in ix)/len(ix),'mcnemar':exact_mcnemar(h,aligned,ix)}
  part_b_strata[label]={'n':len(ix),'DONOR-OTHER-REL_hits':sum(h[j] for j in ix),'DONOR-OTHER-REL_rate':sum(h[j] for j in ix)/len(ix),'comparators':comps}
result={'input':str(IN.relative_to(ROOT)),'rows':rows,'mismatches':mismatches,'part_b_strata':part_b_strata,
 'bootstrap_recomputed':False,
 'bootstrap_blocker':'Saved result omits trial source-subject IDs and bootstrap draw statistics; results/i6/cache with trial manifests is absent.',
 'rss_ru_maxrss_bytes':int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
 'rss_measurement':'resource.getrusage(RUSAGE_SELF).ru_maxrss in this Python process; macOS reports bytes.'}
OUT.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'rows':len(rows),'mismatches':len(mismatches),'rss_ru_maxrss_bytes':result['rss_ru_maxrss_bytes'],'output':str(OUT)}))
if mismatches: raise SystemExit(1)
