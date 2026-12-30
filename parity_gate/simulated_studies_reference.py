"""Verdict-audit experiment: draw many cohorts of size n from BRFSS, run 2x5-fold CV
with matched C-MLP / FedAvg variants, store per-split metrics. Truth = mean gap over cohorts at each n."""
import sys,time,os
import numpy as np, pandas as pd, torch
from dataclasses import replace
from multiprocessing import Pool
from paths import BRFSS_CSV,RUNS
import fedbench as fb
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import average_precision_score
d=pd.read_csv(BRFSS_CSV); Y=d.Diabetes_binary.values.astype(int); X=d.drop(columns='Diabetes_binary')[fb.CDC_DIABETES_FEATURES].values.astype(np.float32); del d
BS={500:32,1000:32,2000:32,5000:128,10000:256,20000:512,40000:1024}
def job(a):
    n,rep=a; f=f'{RUNS}/{n}_{rep}.csv'
    if os.path.exists(f): return
    torch.set_num_threads(1)
    rng=np.random.default_rng(fb.stable_seed('cohort',n,rep))
    # stratified draw keeps prevalence fixed at the BRFSS value
    npos=int(round(n*Y.mean())); idx=np.concatenate([rng.choice(np.where(Y==1)[0],npos,False),rng.choice(np.where(Y==0)[0],n-npos,False)])
    x,y=X[idx],Y[idx]
    base=fb.Config(batch_size=BS[n],lr=5e-3,weight_decay=1e-3,loss='bce',num_clients=5,min_client_size=20)
    rows=[]
    for r in range(2):
        skf=StratifiedKFold(5,shuffle=True,random_state=fb.stable_seed('cv',n,rep,r)%(2**31))
        for fo,(tr,te) in enumerate(skf.split(x,y)):
            s=fb.stable_seed(n,rep,r,fo)
            torch.manual_seed(s); init=fb._flat(fb.MLP(21)).clone()
            m={}
            for al in (0.5,0.1):
                parts,_=fb.dirichlet_label_partition(y[tr],5,al,fb.stable_seed(s,al),5,5,20,1000)
                cs=[fb.stratified_client_split(p,y[tr],0.2,fb.stable_seed(s,al,k)) for k,p in enumerate(parts)]
                utr=np.concatenate([tr[a] for a,_ in cs]); uva=np.concatenate([tr[b] for _,b in cs])
                mu,sd=x[utr].mean(0),x[utr].std(0); sd[sd==0]=1
                T=lambda i:torch.tensor((x[i]-mu)/sd)
                L=lambda i:torch.tensor(y[i],dtype=torch.float32)
                cl=[fb.Client(T(tr[a]),L(tr[a]),T(tr[b]),L(tr[b]),fb.make_loss('bce',y[tr[a]])) for a,b in cs]
                Xte,yte=T(te),y[te]
                def score(name,mod,yv,pv):
                    pt=fb._predict(mod,Xte); th=fb.select_threshold(yv,pv,base.threshold_grid)
                    pred=pt>=th; tp=(pred&(yte==1)).sum();fp=(pred&(yte==0)).sum();fn=(~pred&(yte==1)).sum();tn=(~pred&(yte==0)).sum()
                    den=np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)); 
                    m[name]=(average_precision_score(yte,pt),(float(tp)*tn-float(fp)*fn)/den if den>0 else 0.)
                mod,_,_=fb.run_federated('FedAvg',cl,21,init,base,s,log_rounds=False); pv,yv=fb.federated_val_probs(mod,cl); score(f'FedAvg_a{al}',mod,yv,pv)
                if al==0.5:
                    c1=replace(base,rounds=1,local_epochs=1,select_best_round=False)
                    mod,_,_=fb.run_federated('FedAvg',cl,21,init,c1,s,log_rounds=False); pv,yv=fb.federated_val_probs(mod,cl); score('FedAvg_1r',mod,yv,pv)
                mod,_=fb.train_central_mlp(T(utr),L(utr),T(uva),L(uva),21,init,base,s); score(f'CMLP_a{al}',mod,y[uva],fb._predict(mod,T(uva)))
            rows+= [dict(n=n,rep=rep,r=r,fold=fo,model=k,PR_AUC=v[0],MCC=v[1]) for k,v in m.items()]
    pd.DataFrame(rows).to_csv(f,index=False)
if __name__=='__main__':
    os.makedirs(RUNS,exist_ok=True)
    R0,R1=int(sys.argv[1]),int(sys.argv[2]); ns=[int(v) for v in sys.argv[3].split(',')]
    t=time.time()
    with Pool(4) as p:
        for _ in p.imap_unordered(job,[(n,r) for r in range(R0,R1) for n in ns]): pass
    print(ns,R0,R1,time.time()-t)
