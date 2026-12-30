"""Redraws every data figure from the released per-split and summary CSV files.
usage: make_figures.py <results_v2/csv dir> <gate table csv> <out dir>"""
import sys,numpy as np,pandas as pd,matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
C,GT,O=sys.argv[1:4]; C+='/'; O+='/'; __import__('os').makedirs(O,exist_ok=True)
B,OR,AQ,INK,MUT,GR='#257de0','#f47230','#00b894','#191919','#666666','#d9d9d9'
mpl.rcParams.update({'font.family':'serif','font.serif':['Nimbus Roman','Times New Roman','Liberation Serif','DejaVu Serif'],'mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,'axes.titlesize':8.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#999999','axes.linewidth':.6,'grid.color':'#e8e8e8','grid.linewidth':.5,'axes.axisbelow':True,'legend.frameon':False,'xtick.color':INK,'ytick.color':INK,'savefig.bbox':'tight','savefig.pad_inches':.02})
P=['heart_4site','stroke','diabetes_130','cdc_diabetes']; NM=['Heart (4-site)','Stroke','Diabetes 130-US','CDC BRFSS']
def save(f,n): f.savefig(O+n+'.pdf'); f.savefig(O+n+'.png',dpi=200); plt.close(f)
# ---- benchmark
m=pd.read_csv(C+'main_summary_ci.csv')
order=[('CentralizedMLP-Parity','C-MLP',B),('LogisticRegression-Parity','LR',B),('RandomForest-Parity','RF',B),('XGBoost-Parity','XGBoost',B),('TabPFN-v2-Parity','TabPFN-v2',B),('LocalOnly-Weighted','Local (pooled test)',OR),('LocalOnly-SiteWeighted','Local (own-site test)',OR)]+[(a,a.replace('Adaptive','Adapt.'),AQ) for a in['FedAvg','FedProx','FedAdam','FedYogi','FedAvg-SGD','SCAFFOLD','FedNova','AdaptiveFedProx','FedXGBoost']]
f,ax=plt.subplots(1,4,figsize=(7.1,3.25),sharey=True,gridspec_kw=dict(wspace=.1))
ypos=[i+(.6 if i>4 else 0)+(.6 if i>6 else 0) for i in range(len(order))]
for a,k,n in zip(ax,P,NM):
    q=m[m.Dataset==k].set_index('Model')
    for y,(mod,_,c) in zip(ypos,order):
        if mod not in q.index: a.text(.5,y,'not run',transform=a.get_yaxis_transform(),ha='center',va='center',fontsize=6.5,color=MUT); continue
        r=q.loc[mod]; a.plot([r.PR_AUC_ci95_low,r.PR_AUC_ci95_high],[y,y],color=c,lw=1.3); a.plot(r.PR_AUC_mean,y,{B:'o',OR:'s',AQ:'D'}[c],color=c,ms=4,mec='white',mew=.5)
    a.axvline(q.loc['CentralizedMLP-Parity'].PR_AUC_mean,color='#999',lw=.7,ls=(0,(3,2))); a.set_title(n); a.grid(axis='x'); a.set_xlabel('PR-AUC'); a.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3)); a.tick_params(axis='y',length=0)
ax[0].set_yticks(ypos,[o[1] for o in order]); ax[0].invert_yaxis()
f.legend(handles=[Line2D([],[],marker=k,color=c,lw=1.3,ms=4,label=l) for k,c,l in(('o',B,'Centralized, same records'),('s',OR,'Local only'),('D',AQ,'Federated'))],loc='upper center',ncol=3,bbox_to_anchor=(.5,1.04))
save(f,'fig_benchmark')
# ---- verdict map
g=pd.read_csv(GT); pairs=[('CentralizedMLP-Parity','FedAvg','C-MLP − FedAvg'),('FedAvg','LocalOnly-Weighted','FedAvg − Local (pooled)'),('FedProx','FedAvg','FedProx − FedAvg'),('FedAdam','FedAvg','FedAdam − FedAvg'),('FedNova','FedAvg','FedNova − FedAvg'),('SCAFFOLD','FedAvg-SGD','SCAFFOLD − FedAvg-SGD'),('FedXGBoost','FedAvg','FedXGBoost − FedAvg'),('XGBoost-Parity','FedXGBoost','XGBoost − FedXGBoost')]
f,a=plt.subplots(figsize=(7.1,2.75)); col={'PARITY':('#bfeee3','='),'GAP':('#fbc7ab','≠'),'UNRESOLVED':('#ececec','?')}
for j,(k,me) in enumerate((k,me) for k in P for me in('PR_AUC','MCC')):
    x=j+.18*(j//2)
    for i,(A,Bm,_) in enumerate(pairs):
        r=g[(g.Dataset==k)&(g.Metric==me)&(g.A==A)&(g.B==Bm)].iloc[0]; c,s=col[r.verdict]
        a.add_patch(plt.Rectangle((x+.02,i+.04),.96,.92,fc=c,ec='none')); a.text(x+.5,i+.5,f"{s}  {r.MeanDiff:+.3f}".replace('-','−'),ha='center',va='center',fontsize=7.5,color=INK,family=['Nimbus Roman','DejaVu Serif'])
    a.text(x+.5,-.18,'PR-AUC' if me=='PR_AUC' else 'MCC',ha='center',va='bottom',fontsize=7.5,color=MUT)
    if j%2==0: a.text(x+1,-.82,NM[j//2],ha='center',va='bottom',fontsize=8.5)
a.set_xlim(0,8.56);a.set_ylim(8,-1.4);a.set_yticks(np.arange(8)+.5,[p[2].replace('-SGD','-SGD') for p in pairs]);a.set_xticks([]);a.tick_params(length=0);[s.set_visible(False) for s in a.spines.values()]
a.legend(handles=[Patch(fc=col[v][0],label=f'{col[v][1]}  {t}') for v,t in(('PARITY','Parity'),('GAP','Gap'),('UNRESOLVED','Unresolved'))],loc='upper center',bbox_to_anchor=(.5,0),ncol=3,prop=mpl.font_manager.FontProperties(family=['Nimbus Roman','DejaVu Serif'],size=7.5)); save(f,'fig_verdicts')
# ---- calibration
c=pd.read_csv(C+'calibration_arms_summary.csv'); ml=['CentralizedMLP-Parity','LogisticRegression-Parity','RandomForest-Parity','XGBoost-Parity','FedAvg','FedProx','FedAdam','SCAFFOLD','FedXGBoost']; lab=['C-MLP','LR','RF','XGBoost','FedAvg','FedProx','FedAdam','SCAFFOLD','FedXGBoost']
f,ax=plt.subplots(1,3,figsize=(7.1,2.35),sharey=True,sharex=True,gridspec_kw=dict(wspace=.08))
for a,k,n in zip(ax,P[1:],NM[1:]):
    for i,mo in enumerate(ml):
        w=c[(c.Dataset==k)&(c.Model==mo)].set_index('Arm'); u,v=w.loc['unweighted_bce'],w.loc['weighted_wbce']; a.plot([v.ECE_Cal_mean,v.ECE_mean],[i,i],color=GR,lw=1.2,zorder=1)
        a.plot(v.ECE_mean,i,'s',color=OR,ms=5,mec='w',mew=.5);a.plot(u.ECE_mean,i,'o',color=B,ms=5,mec='w',mew=.5);a.plot(v.ECE_Cal_mean,i,'D',color=AQ,ms=4.5,mec='w',mew=.5)
    a.set_xscale('log');a.set_xlim(.002,.6);a.set_xticks([.003,.01,.03,.1,.3],['.003','.01','.03','.1','.3']);a.xaxis.set_minor_locator(mpl.ticker.NullLocator());a.grid(axis='x');a.set_title(n);a.set_xlabel('ECE (log scale)');a.tick_params(axis='y',length=0)
ax[0].set_yticks(range(9),lab);ax[0].invert_yaxis()
f.legend(handles=[Line2D([],[],marker=k,color=q,lw=0,ms=5,label=l) for k,q,l in(('o',B,'Unweighted loss'),('s',OR,'Class-weighted loss'),('D',AQ,'Class-weighted + Platt scaling'))],loc='upper center',ncol=3,bbox_to_anchor=(.5,1.08));save(f,'fig_calibration')
# ---- site + skew
s=pd.read_csv(C+'site_eval_heart_per_site.csv').set_index(['Site','Model']); r=pd.read_csv(C+'realism_cmlp_fedavg_gaps.csv')
f,ax=plt.subplots(1,3,figsize=(7.1,2.35),gridspec_kw=dict(wspace=.3,width_ratios=[1,1,1.05]))
si=['cleveland','hungarian','switzerland','va']
for a,me,t in((ax[0],'PR_AUC','(a) Own-site PR-AUC'),(ax[1],'MCC','(b) Own-site MCC')):
    for d,mo,q,mk,l in((-.2,'LocalOnly',OR,'s','Local only'),(0,'FedAvg',AQ,'D','FedAvg'),(.2,'CentralizedMLP-Parity',B,'o','C-MLP')):
        for i,z in enumerate(si):
            w=s.loc[(z,mo)];a.plot([i+d]*2,[w[me+'_ci95_low'],w[me+'_ci95_high']],color=q,lw=1.2);a.plot(i+d,w[me+'_mean'],mk,color=q,ms=4.5,mec='w',mew=.5,label=l if i==0 else None)
    a.set_xticks(range(4),['Cleve-\nland','Hun-\ngarian','Switz-\nerland','VA']);a.grid(axis='y');a.set_title(t);a.tick_params(axis='x',length=0)
ax[0].set_ylim(.755,1.0);ax[0].legend(loc='lower left',handletextpad=.3,borderpad=.1)
a=ax[2]; bb=a.get_position(); a.set_position([bb.x0+.075,bb.y0,bb.width-.03,bb.height]); sw=['K=5, f=1.0, a=1.0','K=5, f=1.0, a=0.5','K=10, f=1.0, a=0.5','K=10, f=0.5, a=0.5','K=20, f=1.0, a=0.5','K=5, f=1.0, a=0.1'];tl=['5 sites, α=1.0','5 sites, α=0.5','10 sites, α=0.5','10 sites, half join','20 sites, α=0.5','5 sites, α=0.1']
a.axvspan(-.02,.02,color='#f0f0f0',lw=0)
for d,k,q,mk,l in((-.15,'diabetes_130',OR,'s','Diabetes 130-US'),(.15,'cdc_diabetes',B,'o','CDC BRFSS')):
    for i,z in enumerate(sw):
        w=r[(r.Dataset==k)&(r.SweepLabel==z)&(r.Metric=='PR_AUC')].iloc[0];a.plot([w.CI95_low,w.CI95_high],[i+d]*2,color=q,lw=1.2);a.plot(w.MeanDiff,i+d,mk,color=q,ms=4.5,mec='w',mew=.5,label=l if i==0 else None)
a.axvline(0,color='#999',lw=.6);a.set_yticks(range(6),tl);a.set_ylim(5.6,-1.7);a.grid(axis='x');a.set_xlabel('C-MLP − FedAvg, PR-AUC');a.set_title('(c) Gap under scale and skew');a.legend(loc='upper right',handletextpad=.3,borderpad=.1);a.tick_params(axis='y',length=0);save(f,'fig_sites')
# ---- leakage
k=pd.read_csv(C+'pitfall_rank_shifts.csv');q=pd.read_csv(C+'pitfall_p1_scaling_points.csv');fi=pd.read_csv(C+'pitfall_p1_scaling_fit.csv');oo=pd.read_csv(C+'p1_oos_pima_validation.csv').iloc[0]
pr=[('clean_null','Seed change only (null)'),('pitfall_p1_thr_test','P1 Threshold on test'),('pitfall_p2_prep_all','P2 Preprocess on all rows'),('pitfall_p3_prep_trainval','P3 Preprocess on train+val'),('pitfall_p4_round_test','P4 Round picked on test'),('pitfall_p_all_leaky','P1+P2+P4 combined'),('pitfall_p6_tune_eval','P6 Tune on evaluation rows')]
f,ax=plt.subplots(1,2,figsize=(7.1,2.75),gridspec_kw=dict(wspace=.28,width_ratios=[1.15,1]));a=ax[0]; st=[(B,'o'),(OR,'s'),(AQ,'D'),('#6a4ce2','^')]
for j,(d,n) in enumerate(zip(P,NM)):
    for i,(z,_) in enumerate(pr):
        w=k[(k.Dataset==d)&(k.Preset==z)&(k.Metric=='MCC')].iloc[0];y=i+(j-1.5)*.19;a.plot([w.MeanInfl_NB_lo,w.MeanInfl_NB_hi],[y,y],color=st[j][0],lw=1.1);a.plot(w.MeanInfl,y,st[j][1],color=st[j][0],ms=4,mec='w',mew=.4,label=n if i==0 else None)
a.axvline(0,color='#999',lw=.6);a.set_yticks(range(7),[p[1] for p in pr]);a.set_ylim(6.6,-.6);a.grid(axis='x');a.set_xlabel('Change in MCC against the clean pipeline');a.set_title('(a) Inflation by leakage mode');a.set_xlim(-.025,.135);a.legend(loc='center right',bbox_to_anchor=(1,.56),fontsize=7,handletextpad=.3,borderpad=.1);a.tick_params(axis='y',length=0)
a=ax[1];w=fi[(fi.XVar.str.contains('pos')|fi.XVar.str.contains('minor'))].iloc[0];xx=np.geomspace(30,8000,50);a.plot(xx,np.exp(w.Intercept)*xx**w.Slope,color='#999',lw=1)
for d,n,(cc,mk) in zip(P,NM,st):
    v=q[q.Dataset==d];a.errorbar(v.n_pos_mean,v.Delta_MCC_mean,yerr=[v.Delta_MCC_mean-v.Boot_CI95_low,v.Boot_CI95_high-v.Delta_MCC_mean],fmt=mk,color=cc,ms=4.5,mec='w',mew=.4,elinewidth=1,label=n)
a.errorbar(oo.n_pos_mean,oo.Obs_Delta_MCC,yerr=[[oo.Obs_Delta_MCC-oo.Boot_CI95_low],[oo.Boot_CI95_high-oo.Obs_Delta_MCC]],fmt='*',color=INK,ms=8,mec='w',mew=.4,elinewidth=1,label='PIMA (not in fit)')
a.set_xscale('log');a.set_yscale('log');a.set_yticks([.002,.005,.01,.02,.05,.1],['.002','.005','.01','.02','.05','.1']);a.yaxis.set_minor_locator(mpl.ticker.NullLocator());a.grid();a.set_xlabel('Positive test records per fold');a.set_ylabel('MCC optimism');a.set_title(f'(b) Threshold optimism, slope {w.Slope:.2f}'.replace('-','−'));a.legend(loc='lower left',fontsize=7,handletextpad=.3);save(f,'fig_leakage')

