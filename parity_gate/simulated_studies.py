"""Batched re-implementation of simulated_studies_reference.py (same cohorts, folds, partitions, hyper-parameters)."""
import sys,time,os
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from paths import RUNS
import fedbench as fb
from simulated_studies_reference import X,Y,BS
from multiprocessing import Pool
from sklearn.model_selection import StratifiedKFold
OUT=RUNS; os.makedirs(OUT,exist_ok=True)
LR,WD,DROP=5e-3,1e-3,0.2
def ap(y,p):
    o=np.argsort(-p,kind='mergesort'); y=y[o];p=p[o]; tp=np.cumsum(y); k=np.r_[np.where(np.diff(p))[0],len(p)-1]
    tpk=tp[k]; return float(np.sum(np.diff(np.r_[0,tpk])*tpk/(k+1))/tp[-1])
G=np.round(np.arange(.01,1,.01),2)
def mcc_at(y,p,t):
    pr=p[None]>=np.atleast_1d(t)[:,None]; P=y.sum();N=len(y)-P; tp=(pr&(y==1)).sum(1).astype(float);fp=pr.sum(1)-tp; fn=P-tp;tn=N-fp
    den=np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)); return np.where(den>0,(tp*tn-fp*fn)/np.where(den>0,den,1),0)
def thr(y,p):
    m=mcc_at(y,p,G); c=np.where(m>=m.max()-1e-12)[0]; return G[c[np.argmin(abs(G[c]-.5))]]
SH=[(21,64),(64,),(64,32),(32,),(32,1),(1,)]; SZ=[int(np.prod(s)) for s in SH]
def split(w): return [q.reshape((w.shape[0],)+s) for q,s in zip(torch.split(w,SZ,1),SH)]
def fwd(w,x,gen=None):
    W1,b1,W2,b2,W3,b3=split(w)
    h=torch.relu(torch.baddbmm(b1[:,None],x,W1))
    if gen is not None: h=h*(torch.rand(h.shape,generator=gen)>=DROP)/(1-DROP)
    h=torch.relu(torch.baddbmm(b2[:,None],h,W2))
    if gen is not None: h=h*(torch.rand(h.shape,generator=gen)>=DROP)/(1-DROP)
    return torch.baddbmm(b3[:,None],h,W3).squeeze(-1)
def from_flat(v):  # torch Linear layout (out,in) -> ours (in,out)
    o=[];i=0
    for a,b in((21,64),(64,32),(32,1)):
        o+= [v[i:i+a*b].view(b,a).t().reshape(-1),v[i+a*b:i+a*b+b]]; i+=a*b+b
    return torch.cat(o)
class Stack:
    def __init__(s,xs,ys,bs):
        s.n=torch.tensor([len(q) for q in ys]); M=int(s.n.max()); B=len(xs); s.X=torch.zeros(B,M,21); s.Y=torch.zeros(B,M)
        for i,(a,b) in enumerate(zip(xs,ys)): s.X[i,:len(b)]=torch.from_numpy(a); s.Y[i,:len(b)]=torch.from_numpy(b.astype(np.float32))
        s.bs=bs; s.B=B; s.M=M
def epochs(S,w,E,gen,st=None):
    """E epochs of Adam (L2 wd, per-model grad clip at 1) on every stacked model. st keeps Adam state."""
    if st is None: st=[torch.zeros_like(w),torch.zeros_like(w),torch.zeros(S.B,1)]
    ar=torch.arange(S.M)[None]
    for _ in range(E):
        key=torch.rand(S.B,S.M,generator=gen); key[ar>=S.n[:,None]]=2.; perm=key.argsort(1)
        for a in range(0,S.M,S.bs):
            act=torch.where(S.n>a)[0]
            ix=perm[act,a:a+S.bs]; mk=(torch.arange(a,a+ix.shape[1])[None]<S.n[act][:,None]).float()
            xb=S.X[act[:,None],ix]; yb=S.Y[act[:,None],ix]
            wa=w[act].detach().requires_grad_(True)
            l=(F.binary_cross_entropy_with_logits(fwd(wa,xb,gen),yb,reduction='none')*mk).sum(1)/mk.sum(1)
            g,=torch.autograd.grad(l.sum(),wa)
            with torch.no_grad():
                g=g*torch.clamp(1./(g.norm(dim=1,keepdim=True)+1e-6),max=1.)+WD*wa
                m=st[0][act]*.9+.1*g; v=st[1][act]*.999+.001*g*g; t=st[2][act]+1
                st[0][act]=m;st[1][act]=v;st[2][act]=t
                w[act]=wa-LR*(m/(1-.9**t))/((v/(1-.999**t)).sqrt()+1e-8)
    return w,st
@torch.no_grad()
def pred(w,x): return torch.sigmoid(fwd(w,x)).numpy().astype(float)
def job(a):
    n,rep=a; f=f'{OUT}/{n}_{rep}.csv'
    if os.path.exists(f): return
    torch.set_num_threads(1)
    rng=np.random.default_rng(fb.stable_seed('cohort',n,rep)); npos=int(round(n*Y.mean()))
    idx=np.concatenate([rng.choice(np.where(Y==1)[0],npos,False),rng.choice(np.where(Y==0)[0],n-npos,False)]); x,y=X[idx],Y[idx]
    gen=torch.Generator().manual_seed(fb.stable_seed('fast',n,rep)); U=[]
    for r in range(2):
        for fo,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fb.stable_seed('cv',n,rep,r)%(2**31)).split(x,y)):
            s=fb.stable_seed(n,rep,r,fo); torch.manual_seed(s); init=from_flat(fb._flat(fb.MLP(21)))
            for al in(.5,.1):
                parts,_=fb.dirichlet_label_partition(y[tr],5,al,fb.stable_seed(s,al),5,5,20,1000)
                cs=[fb.stratified_client_split(p,y[tr],.2,fb.stable_seed(s,al,k)) for k,p in enumerate(parts)]
                utr=np.concatenate([tr[a] for a,_ in cs]);uva=np.concatenate([tr[b] for _,b in cs])
                mu,sd=x[utr].mean(0),x[utr].std(0);sd[sd==0]=1; z=(x-mu)/sd
                U.append(dict(r=r,fold=fo,al=al,init=init,ctr=[(z[tr[a]],y[tr[a]]) for a,_ in cs],tr=(z[utr],y[utr]),va=(z[uva],y[uva]),te=(z[te],y[te])))
    nu=len(U); W0=torch.stack([u['init'] for u in U]); rows=[]
    def ev(name,u,w):
        zv,yv=u['va'];zt,yt=u['te']; th=thr(yv,pred(w[None],torch.from_numpy(zv)[None])[0]); pt=pred(w[None],torch.from_numpy(zt)[None])[0]
        rows.append(dict(n=n,rep=rep,r=u['r'],fold=u['fold'],model=name,PR_AUC=ap(yt,pt),MCC=float(mcc_at(yt,pt,th)[0])))
    Va=torch.stack([torch.from_numpy(u['va'][0]) for u in U]) if len({len(u['va'][1]) for u in U})==1 else None
    def vaps(w):
        if Va is not None: P=pred(w,Va); return [ap(u['va'][1],P[i]) for i,u in enumerate(U)]
        return [ap(u['va'][1],pred(w[i:i+1],torch.from_numpy(u['va'][0])[None])[0]) for i,u in enumerate(U)]
    # federated, all splits/alphas at once
    S=Stack([c[0] for u in U for c in u['ctr']],[c[1] for u in U for c in u['ctr']],BS[n])
    pk=S.n.view(nu,5).float(); pk=pk/pk.sum(1,keepdim=True)
    agg=lambda w:(w.view(nu,5,-1)*pk[...,None]).sum(1)
    g=W0.clone(); best=[-1]*nu; bw=g.clone()
    for t in range(20):
        w,_=epochs(S,g.repeat_interleave(5,0),5,gen); g=agg(w)
        for i,v in enumerate(vaps(g)):
            if v>best[i]+1e-12: best[i]=v;bw[i]=g[i]
    w1,_=epochs(S,W0.repeat_interleave(5,0),1,gen); w1=agg(w1)
    # centralized with early stopping
    C=Stack([u['tr'][0] for u in U],[u['tr'][1] for u in U],BS[n]); c=W0.clone(); st=None; cb=[-1]*nu; cw=c.clone(); bad=np.zeros(nu); live=np.ones(nu,bool)
    for e in range(100):
        c,st=epochs(C,c,1,gen,st)
        for i,v in enumerate(vaps(c)):
            if not live[i]: continue
            if v>cb[i]+1e-6: cb[i]=v;cw[i]=c[i];bad[i]=0
            else:
                bad[i]+=1; live[i]=bad[i]<10
        if not live.any(): break
    for i,u in enumerate(U):
        ev(f"FedAvg_a{u['al']}",u,bw[i]); ev(f"CMLP_a{u['al']}",u,cw[i])
        if u['al']==.5: ev('FedAvg_1r',u,w1[i])
    pd.DataFrame(rows).to_csv(f,index=False)
if __name__=='__main__':
    R0,R1=int(sys.argv[1]),int(sys.argv[2]); ns=[int(v) for v in sys.argv[3].split(',')]; t=time.time()
    with Pool(4) as p:
        for _ in p.imap_unordered(job,[(n,r) for r in range(R0,R1) for n in ns]): pass
    print(ns,R0,R1,round(time.time()-t,1),flush=True)
