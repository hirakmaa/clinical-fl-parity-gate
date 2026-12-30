from paths import CSV_DIR,OUTPUTS
import pandas as pd,numpy as np
R=CSV_DIR+'/'
import sys
from scipy import stats
s=pd.read_csv(R+'stats_main_paired.csv'); ds=pd.read_csv(R+'dataset_reproducibility_table.csv').set_index('Dataset'); m=pd.read_csv(R+'main_summary_ci.csv').set_index(['Dataset','Model'])
P=['heart_4site','stroke','diabetes_130','cdc_diabetes']; D={'PR_AUC':.02,'MCC':.03}
def holm(p):
    p=np.asarray(p);o=np.argsort(p);a=np.empty(len(p));c=0
    for i,k in enumerate(o): c=max(c,min(1,(len(p)-i)*p[k])); a[k]=c
    return a
def tost(d,se,df,mg): return max(stats.t.sf((d+mg)/se,df),stats.t.sf((mg-d)/se,df))
out=[]
for k in P:
  for me in D:
    g=s[(s.Dataset==k)&(s.Metric==me)].copy(); ref=m.loc[(k,'CentralizedMLP-Parity'),me+'_mean']; base=ds.loc[k,'Prevalence'] if me=='PR_AUC' else 0
    lift=ref-base; ms=min(D[me],.2*lift)
    g['margin_star']=ms; g['lift']=lift
    g['pt_star']=holm([tost(d,se,J-1,ms) for d,se,J in zip(g.MeanDiff,g.SE_corr,g.J)])
    g['pt_abs']=holm([tost(d,se,J-1,D[me]) for d,se,J in zip(g.MeanDiff,g.SE_corr,g.J)])
    t=g.MeanDiff/(g.SD_diff/np.sqrt(g.J)); g['p_naive']=2*stats.t.sf(abs(t),g.J-1)
    out.append(g)
g=pd.concat(out)
g['naive_ns']=g.p_naive>=.05; g['nb_ns']=g.p_raw>=.05; g['pt']=g.MeanDiff.abs()<g.Margin; g['tost']=g.pt_abs<.05
g['verdict']=np.where(g.pt_star<.05,'PARITY',np.where(g.p_holm<.05,'GAP','UNRESOLVED'))
g.to_csv(OUTPUTS+'/verdicts_64_comparisons.csv',index=False)
print(g.groupby(['Dataset','Metric'])[['margin_star','lift']].first())
print(g[['naive_ns','nb_ns','pt','tost']].sum(), g.verdict.value_counts()); print(g.groupby(['Dataset','Metric']).agg(ns=('nb_ns','sum'),pt=('pt','sum'),tost=('tost','sum')).join(g.groupby(['Dataset','Metric']).verdict.value_counts().unstack(fill_value=0)))
print(((g.p_holm>=.05)).sum(), abs(g.pt_abs-g.p_tost_holm).max())
print(g[(g.nb_ns)&(g.verdict!='PARITY')][['Dataset','Metric','A','B','MeanDiff','pt_star']].to_string())
