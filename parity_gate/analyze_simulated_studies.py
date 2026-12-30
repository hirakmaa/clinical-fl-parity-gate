"""Verdict-audit analysis. usage: analyze_simulated_studies.py <per-split csv, or folder of run files> <out dir> <figure dir>"""
import os,sys,glob,re,json,numpy as np,pandas as pd
from scipy import stats
D,O,F=sys.argv[1:4]
os.makedirs(O,exist_ok=True); os.makedirs(F,exist_ok=True)
d=pd.read_csv(D) if D.endswith('.csv') else pd.concat(map(pd.read_csv,sorted(glob.glob(D+'/*.csv'))))
PREV=0.139333; MG={'PR_AUC':.02,'MCC':.03}
con=[('CMLP_a0.5','FedAvg_a0.5','Tuned FedAvg, moderate skew'),('CMLP_a0.1','FedAvg_a0.1','Tuned FedAvg, severe skew'),('CMLP_a0.5','FedAvg_1r','One-round FedAvg')]
rows=[]
for me,mg in MG.items():
    p=d.pivot_table(index=['n','rep','r','fold'],columns='model',values=me)
    for A,B,l in con:
        q=(p[A]-p[B]).groupby(level=['n','rep']).agg(['mean','std','size']); ref=p[A].groupby(level=['n','rep']).mean()
        q['ref']=ref; q['metric']=me;q['contrast']=l;q['mg']=mg; rows.append(q.reset_index())
q=pd.concat(rows); J=q['size']; df=J-1
q['se']=q['std']*np.sqrt(1/J+.25); q['ms']=np.minimum(q.mg,.2*np.maximum(q.ref-np.where(q.metric=='PR_AUC',PREV,0),.01))
t0=q['mean']/(q['std']/np.sqrt(J)); q['R1']=2*stats.t.sf(abs(t0),df)>=.05
q['R2']=2*stats.t.sf(abs(q['mean']/q.se),df)>=.05
q['R3']=abs(q['mean'])<q.mg
to=lambda m:np.maximum(stats.t.sf((q['mean']+m)/q.se,df),stats.t.sf((m-q['mean'])/q.se,df))<.05
q['R4']=to(q.mg); q['R5']=to(q.ms)
q['gap']=(2*stats.t.sf(abs(q['mean']/q.se),df)<.05)&~q.R5
tr=q.groupby(['metric','contrast','n'])['mean'].agg(['mean','sem','size']); q=q.join(tr['mean'].rename('truth'),on=['metric','contrast','n'])
z=stats.t.ppf(.975,df); q['cov_nb']=abs(q['mean']-q.truth)<=z*q.se; q['cov_naive']=abs(q['mean']-q.truth)<=z*q['std']/np.sqrt(J)
s=q.groupby(['metric','contrast','n'])[['R1','R2','R3','R4','R5','gap','cov_nb','cov_naive','se','ms']].mean().join(tr.rename(columns={'mean':'truth','size':'cohorts'})).reset_index()
s['mg']=s.metric.map(MG); s['false_cell']=s.truth.abs()>=s.mg
s.to_csv(O+'/simulated_studies_summary.csv',index=False); q.to_csv(O+'/simulated_studies_per_cohort.csv',index=False)
fc=s[s.false_cell]; print(s.round(3).to_string())
def pool(x): 
    w=x.cohorts; return {k:float((x[k]*w).sum()/w.sum()) for k in['R1','R2','R3','R4','R5','cov_nb','cov_naive']}
print('false cells',len(fc),{m:pool(fc[fc.metric==m]) for m in MG},pool(fc)); tc=s[~s.false_cell]; print('true cells',len(tc),pool(tc)); print('all',pool(s))
print('excluding one-round',pool(fc[~fc.contrast.str.contains('One')]))
import matplotlib as mpl; mpl.use('Agg'); import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman'],'mathtext.fontset':'stix','font.size':8,'axes.titlesize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999999','axes.linewidth':.6,'grid.color':'#e8e8e8','grid.linewidth':.5,'axes.axisbelow':True,'legend.frameon':False,'savefig.bbox':'tight','savefig.pad_inches':.02})
f,ax=plt.subplots(2,3,figsize=(7.1,3.9),sharex=True,gridspec_kw=dict(wspace=.24,hspace=.32,height_ratios=[1,1.25]))
B,OR,AQ='#257de0','#f47230','#00b894'
for j,(_,_,l) in enumerate(con):
    a=ax[0,j]
    for me,c,m,nm in(('PR_AUC',B,'o','PR-AUC'),('MCC',OR,'s','MCC')):
        v=s[(s.metric==me)&(s.contrast==l)]; a.errorbar(v.n,v.truth,yerr=1.96*v['sem'],color=c,marker=m,ms=4.5,lw=1.5,mec='w',mew=.5,elinewidth=1,label=nm); a.axhline(MG[me],color=c,lw=.8,ls=(0,(3,2)))
    a.set_xscale('log');a.set_title(l);a.grid(axis='y');a.set_ylim(0,.095 if j==0 else (.16 if j==1 else .31))
    a=ax[1,j]
    for R,c,m,nm in(('R2',OR,'s','p ≥ 0.05 read as parity'),('R3',B,'o','Mean gap inside margin'),('R5',AQ,'D','Parity gate')):
        v=s[(s.metric=='MCC')&(s.contrast==l)]; a.plot(v.n,100*v[R],color=c,marker=m,ms=4.5,lw=1.5,mec='w',mew=.5,label=nm,clip_on=False)
        fz=v[v.false_cell]
    if len(fz): 
        hi=fz.n.max(); lo=fz.n.min(); a.axvspan(lo/1.25,hi*1.25,color='#f3f3f3',lw=0,zorder=0); a.text(np.sqrt(lo*hi),103,'true gap at or above margin',ha='center',va='bottom',fontsize=6.8,color='#666')
    a.set_ylim(0,100);a.grid(axis='y');a.set_xticks([500,2000,10000,40000],['500','2k','10k','40k']);a.xaxis.set_minor_locator(mpl.ticker.NullLocator());a.set_xlabel('Cohort size (records)');a.set_xlim(400,50000)
ax[0,0].set_ylabel('True gap, C-MLP − FedAvg');ax[1,0].set_ylabel('Studies that claim\nMCC parity (%)');ax[0,0].legend(loc='upper right')
h,l=ax[1,0].get_legend_handles_labels();f.legend(h,l,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.07));f.savefig(F+'/fig_audit.pdf');f.savefig(F+'/fig_audit.png',dpi=200)
# ---- LaTeX macros
tf=s[~s.contrast.str.contains('One')]; fz=tf[tf.false_cell]; ok=tf[~tf.false_cell]
def pc(v): return f'{100*v:.0f}\\%' if v>=.005 or v==0 else f'{100*v:.1f}\\%'
M={}
Pf,Pt,Pa,P1=pool(fz),pool(ok),pool(s),pool(s[s.contrast.str.contains('One')])
for k,nm in(('R1','Naive'),('R2','Corr'),('R3','Point'),('R4','Tost'),('R5','Gate')): M['AFp'+nm]=pc(Pf[k]);M['ATp'+nm]=pc(Pt[k]);M['AWk'+nm]=pc(P1[k])
M['ACells']=str(len(fz));M['AOkCells']=str(len(ok));M['AStudies']=f'{int(d.groupby("n").rep.nunique().sum()):,}'.replace(',','{,}');M['AClaims']=f'{int(fz.cohorts.sum()):,}'.replace(',','{,}');M['AOkClaims']=f'{int(ok.cohorts.sum()):,}'.replace(',','{,}')
M['ACovCorr']=pc(Pa['cov_nb']);M['ACovNaive']=pc(Pa['cov_naive'])
W={500:'A',1000:'B',2000:'C',5000:'D',10000:'E',20000:'F',40000:'G'}
for _,r in s.iterrows():
    k={'Tuned FedAvg, moderate skew':'M','Tuned FedAvg, severe skew':'S','One-round FedAvg':'W'}[r.contrast]+('P' if r.metric=='PR_AUC' else 'C')+W[r.n]
    M['AT'+k]=f'{r.truth:.3f}';M['AG'+k]=pc(r.R5);M['AN'+k]=pc(r.R2);M['AI'+k]=pc(r.R3);M['AQ'+k]=pc(r.gap);M['AO'+k]=pc(r.R4);M['AU'+k]=pc(r.R1)
open(O+'/audit_numbers.tex','w').write(''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k,v in M.items()))
print({k:v for k,v in M.items() if k[:3] in('AFp','ATp','AWk','ACe','AOk','ASt','ACl','ACo')})
