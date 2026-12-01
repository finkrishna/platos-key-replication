"""Independent, no-model Phase A checks for I3/I4. Run with project interp venv."""
import json, math, sys, importlib.util
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
VENDOR=ROOT/'interp/vendor_imprint/stage2.py'
UP=Path(__import__('os').environ.get('UPSTREAM_RUN_H60', ROOT/'upstream-run_h60.py'))
sys.path.insert(0,str(ROOT/'interp'))
from vendor_imprint.stage2 import WhitenedProcrustesMap, woodbury_consolidation_apply

def load(path,name):
 s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m
up=load(UP,'upstream_h60')
# Upstream hard-codes CUDA; redirect tensor.cuda() to CPU for synthetic math-only comparison.
torch.Tensor.cuda = lambda self, *a, **k: self.cpu()

rng=np.random.default_rng(434)
# Known transform: centered, isotropic scaled orthogonal fit in rank-4 subspace.
x=rng.normal(size=(80,7)); q,_=np.linalg.qr(rng.normal(size=(7,7))); scale=1.7
mu_x=rng.normal(size=7); mu_y=rng.normal(size=7)
y=(x-mu_x)@q*scale+mu_y
# independent centered full-rank fit
def proc(x,y):
 mx=x.mean(0); my=y.mean(0); xc=x-mx; yc=y-my
 u,_,vt=np.linalg.svd(xc.T@yc,full_matrices=False); r=u@vt
 sc=np.linalg.norm(yc)/(np.linalg.norm(xc)+1e-8); m=sc*r
 return mx,my,m
mx,my,m=proc(x,y); pred=my+(x-mx)@m
vendor=WhitenedProcrustesMap(torch.tensor(x,dtype=torch.float64),torch.tensor(y,dtype=torch.float64),alpha=0)
# upstream class identical math, cuda-free
upmap=up.WhitenedProcrustesMap(torch.tensor(x),torch.tensor(y),alpha=0)
def rel(a,b): return float(np.linalg.norm(a-b)/(np.linalg.norm(a)+1e-12))
print('centred scaled procrustes known-transform relerr',rel(pred,y))
print('centred scaled procrustes vendor-vs-independent',rel(pred,vendor.map_full(torch.tensor(x)).numpy()))
print('centred scaled procrustes upstream-vs-independent',rel(pred,upmap.map_full(torch.tensor(x)).numpy()))
# whitened α fit re-derived using numpy SVD, prescribed alpha/gamma
def white(x,y,alpha=.5,gf=.05):
 mx=x.mean(0); my=y.mean(0); xc=x-mx; yc=y-my
 _,sa,vat=np.linalg.svd(xc,full_matrices=False); _,sb,vbt=np.linalg.svd(yc,full_matrices=False); r=min(len(sa),len(sb),len(xc)-1)
 va=vat[:r].T; vb=vbt[:r].T; sa=sa[:r]; sb=sb[:r]
 ga=gf*np.mean(sa**2); gb=gf*np.mean(sb**2); wa=(sa**2+ga)**(-alpha/2); wbi=(sb**2+gb)**(-alpha/2); wbf=(sb**2+gb)**(alpha/2)
 aw=(xc@va)*wa; bw=(yc@vb)*wbi; u,_,vt=np.linalg.svd(aw.T@bw,full_matrices=False); rot=u@vt
 raw=((va*wa)@rot)@(vb*wbf).T; sc=np.linalg.norm(yc)/(np.linalg.norm(xc@raw)+1e-8)
 return mx,my,sc*raw
x2=rng.normal(size=(90,11))@np.diag(np.geomspace(3,.12,11)); y2=x2@rng.normal(size=(11,9))+rng.normal(size=(90,9))*.3
mx,my,m=white(x2,y2); p=my+(x2-mx)@m
vm=WhitenedProcrustesMap(torch.tensor(x2),torch.tensor(y2),alpha=.5,gamma_frac=.05)
um=up.WhitenedProcrustesMap(torch.tensor(x2),torch.tensor(y2),alpha=.5,gamma_frac=.05)
print('whitened α=.5 γ_frac=.05 vendor-vs-numpy max rel',rel(p,vm.map_full(torch.tensor(x2)).numpy()))
print('whitened α=.5 γ_frac=.05 upstream-vs-numpy max rel',rel(p,um.map_full(torch.tensor(x2)).numpy()))
# independent sequential Woodbury update, against vendored/upstream on equivalent dummy model
m,d,n=5,8,13; Ke=rng.normal(size=(m,d)); H=rng.normal(size=(m,6)); T=rng.normal(size=(m,6)); Kbg=rng.normal(size=(n,d)); lam=2.0; beta=.8; eye=.05
R=(beta*(T-H)).T; ke=Ke.T; kb=Kbg.T; bm=kb/np.sqrt(n); bg=(bm**2).sum()/d+1e-6; mu=max(1e-4,lam*bg*eye); A=np.concatenate([ke,np.sqrt(lam)*bm],axis=1); G=A.T@A+mu*np.eye(A.shape[1]); z=(ke-A@np.linalg.solve(G,A.T@ke))/mu; dw=R@z.T
class Mod:
 def __init__(self): self.weight=torch.nn.Parameter(torch.zeros((6,d)))
class MLP: pass
class Block: pass
class Dummy:
 def __init__(self):
  self.blocks=[Block()]; self.blocks[0].mlp=MLP(); self.blocks[0].mlp.down_proj=Mod()
 def extract_layer_key_and_resid(self,p,l): return torch.tensor(Ke,dtype=torch.float32),torch.tensor(H,dtype=torch.float32)
class B(Dummy): pass
for fn,name in [(woodbury_consolidation_apply,'vendor'),(up.woodbury_consolidation_apply,'upstream')]:
 b=B(); fn(b,list(range(m)),{0:torch.tensor(T,dtype=torch.float32)},{0:torch.tensor(Kbg,dtype=torch.float32)},[0],lam=lam,beta=beta,eye_frac=eye)
 got=b.blocks[0].mlp.down_proj.weight.detach().numpy()
 print('Woodbury sequential ΔW',name,'vs numpy rel',rel(dw,got),'max_abs',float(np.max(np.abs(dw-got))))
# I4 result arrays, independent stats + subject uniqueness across all split subsets
res=json.load(open(ROOT/'results/i4/results.json')); print('I4 directions',list(res['directions']))
for name,d in res['directions'].items():
 split=d['split']; tp=d['test_pooled']; batches={a:v['batches'] for a,v in tp.items()}; base=batches['FULL']
 ids=[q for b in base for q in b['ids']]; subs=[q for b in base for q in b['subjects']]; batch_ids=[bi for bi,b in enumerate(base) for _ in b['ids']]
 print('\n',name,'batch subject overlaps',len(subs)-len(set(subs)),'ID overlaps',len(ids)-len(set(ids)))
 for a,bs in batches.items():
  hits=np.array([h for b in bs for h in b['hits']],int); print(a,int(hits.sum()),len(hits),hits.mean())
 # all eval/fit/preserve subject disjointness as serialized ids and pool indices are in split metadata
 print('split fields',split)
# Independent I4 exact paired statistics and stratified paired bootstrap.
def exact_mcnemar(a,b):
 a=np.asarray(a,dtype=bool); b=np.asarray(b,dtype=bool); n10=int((a&~b).sum()); n01=int((~a&b).sum()); n=n10+n01
 return n10,n01,(1.0 if not n else min(1.0,2*sum(math.comb(n,i) for i in range(min(n10,n01)+1))*0.5**n))
for name,d in res['directions'].items():
 pools={a:[h for batch in v['batches'] for h in batch['hits']] for a,v in d['test_pooled'].items()}
 print('\nI4 exact / paired bootstrap',name)
 for arm,h in pools.items(): print(arm,int(sum(h)),len(h),float(np.mean(h)))
 for arm in ('SHUF','BARE-D','BARE-D-FULLMAP','SELF-BARE'):
  n10,n01,p=exact_mcnemar(pools['FULL'],pools[arm]); print('McNemar FULL vs',arm,'n10/n01/p',n10,n01,p)
 batch_ids=np.repeat(np.arange(3),100); full=np.asarray(pools['FULL'],dtype=float)
 for arm in ('BARE-D','SELF-BARE'):
  other=np.asarray(pools[arm],dtype=float); groups=[np.where(batch_ids==g)[0] for g in range(3)]; gen=np.random.default_rng(20261130+99); diffs=[]
  for _ in range(1000):
   ix=np.concatenate([gen.choice(g,size=len(g),replace=True) for g in groups]); diffs.append(float(full[ix].mean()-other[ix].mean()))
  print('bootstrap FULL minus',arm,'mean, CI',float(np.mean(diffs)),np.percentile(diffs,[2.5,97.5]).tolist())
# Independent I3 raw-rate and source-subject clustered-bootstrap recalculation.
i3=json.load(open(ROOT/'results/i3/results.json'))
for name,d in i3['directions'].items():
 print('\nI3 raw/clustered',name)
 for arm in ('rotation','self_swap','b_lex_none','b_lex_nl','b_lex_eot'):
  vals=np.asarray(d[arm]['hits'],dtype=np.int8); print(arm,int(vals.sum()),len(vals),float(vals.mean()))
 delta=np.asarray(d['rotation']['hits'],float)-np.asarray(d['b_lex_nl']['hits'],float)
 subjects=[p['source_subject'] for p in d['pairs']]; clusters={s:np.flatnonzero(np.asarray(subjects)==s) for s in sorted(set(subjects))}; gen=np.random.default_rng(int(i3['seed'])+70); vals=[]
 for _ in range(1000):
  draw=gen.choice(len(clusters),size=len(clusters),replace=True); ix=np.concatenate([clusters[sorted(clusters)[int(j)]] for j in draw]); vals.append(float(delta[ix].mean()))
 print('rotation-minus-Blexnl cluster bootstrap mean/CI/ncluster',float(np.mean(vals)),np.percentile(vals,[2.5,97.5]).tolist(),len(clusters))
